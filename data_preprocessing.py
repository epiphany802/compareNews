import warnings
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=FutureWarning)
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import SiglipModel, SiglipProcessor
from config import Config


class MultiModalPreprocessor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(self.cfg.seed)
        self._init_models()
        self._init_attention_params()

    def _init_models(self):
        self.clip_proc = SiglipProcessor.from_pretrained(self.cfg.IMAGE_MODEL_NAME)
        self.clip_model = SiglipModel.from_pretrained(self.cfg.IMAGE_MODEL_NAME).to(self.device)

    def _init_attention_params(self):
        self.attention_query = torch.randn(self.cfg.PROJ_DIM, device=self.device) * 0.1

    @staticmethod
    def _to_proj(vec: torch.Tensor, out_dim: int) -> torch.Tensor:
        v = vec.float().view(1, 1, -1)
        return F.adaptive_avg_pool1d(v, out_dim).view(-1).cpu()

    @staticmethod
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return F.cosine_similarity(a.view(1, -1), b.view(1, -1)).item()

    def _img_dir(self, split: str) -> str:
        return self.cfg.TRAIN_IMG_DIR if split == "train" else (self.cfg.VAL_IMG_DIR if split == "val" else self.cfg.TEST_IMG_DIR)

    def _clip_text_features(self, text: str, max_length: int) -> torch.Tensor:
        tok = self.clip_proc(text=[text], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.clip_model.get_text_features(**tok).squeeze(0)
        return feats

    def encode_text(self, text: str) -> torch.Tensor:
        feats = self._clip_text_features(text, self.cfg.TEXT_MAX_LEN)
        return self._to_proj(feats, self.cfg.PROJ_DIM)

    def encode_image(self, img_file: str, split: str, return_clip: bool = False):
        path = os.path.join(self._img_dir(split), img_file)
        image = Image.open(path).convert("RGB")
        inp = self.clip_proc(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.clip_model.get_image_features(**inp).squeeze(0)
        proj = self._to_proj(feats, self.cfg.PROJ_DIM)
        clip_feat = feats.detach().cpu()
        if return_clip:
            return proj, clip_feat
        return proj

    def encode_clip_text(self, text: str) -> torch.Tensor:
        feats = self._clip_text_features(text, self.cfg.CLIP_TEXT_MAX_LEN)
        return feats.detach().cpu()

    def fuse_post(self, z_text: torch.Tensor, z_img: torch.Tensor) -> torch.Tensor:
        z_text = z_text.to(self.device)
        z_img = z_img.to(self.device)
        text_score = torch.dot(z_text, self.attention_query)
        img_score = torch.dot(z_img, self.attention_query)
        scores = torch.stack([text_score, img_score])
        alpha = torch.softmax(scores, dim=0)
        result = alpha[0] * z_text + alpha[1] * z_img
        return result.cpu()

    def build_main_graph(self, pid, group, z_post, evid_embs, evid_df):
        edges, weights = [], []
        if self.cfg.enable_evidence:
            for j, (_, er) in enumerate(evid_df.iterrows()):
                e = evid_embs[j]
                stance = float(er[self.cfg.EVID_STANCE])
                sim = max(0.0, self._cos(z_post, e))
                if stance >= self.cfg.STANCE_POS_TH:
                    edges.append((f"P-{pid}", f"E-{pid}-{j}", self.cfg.REL_SUPPORT))
                    weights.append(stance * sim)
                elif stance < self.cfg.STANCE_NEG_TH:
                    edges.append((f"P-{pid}", f"E-{pid}-{j}", self.cfg.REL_REFUTE))
                    weights.append((1.0 - stance) * sim)
                elif abs(stance - self.cfg.STANCE_NEUTRAL_TH) < 0.01:
                    edges.append((f"P-{pid}", f"E-{pid}-{j}", self.cfg.REL_NEUTRAL))
                    weights.append(sim * 0.5)
            ev_source = evid_df[self.cfg.EVID_SOURCE].iloc[0] if len(evid_df) > 0 else None
            if ev_source is not None:
                for j in range(len(evid_embs)):
                    edges.append((f"E-{pid}-{j}", f"S-{ev_source}", self.cfg.REL_EVID_SOURCE)); weights.append(1.0)
        edges.append((f"P-{pid}", f"G-{group}", self.cfg.REL_POST_GROUP)); weights.append(1.0)
        return edges, weights

    def process_split(self, post_csv: str, evid_csv: str, cache_path: str, split: str):
        posts = pd.read_csv(post_csv)
        if self.cfg.enable_evidence:
            evids = pd.read_csv(evid_csv)
        else:
            evids = pd.DataFrame()  # 空 DataFrame
        samples = []
        for _, row in tqdm(posts.iterrows(), total=len(posts), desc=f"Preprocess[{split}]"):
            pid = row["post_id"]
            group = row[self.cfg.COL_GROUP]
            text_content = row[self.cfg.COL_POST_TEXT]
            image_name = row[self.cfg.COL_IMAGE]
            z_text = self.encode_text(text_content)
            z_img, clip_img_feat = self.encode_image(image_name, split, return_clip=True)
            clip_text_feat = self.encode_clip_text(text_content)
            z_post = self.fuse_post(z_text, z_img)
            if self.cfg.enable_evidence:
                ev_df = evids[evids[self.cfg.EVID_POST_ID] == pid]
                evid_embs = [self.encode_text(t) for t in ev_df[self.cfg.EVID_TEXT].tolist()]
            else:
                ev_df = pd.DataFrame()
                evid_embs = []
            main_edges, main_w = self.build_main_graph(pid, group, z_post, evid_embs, ev_df)
            samples.append({
                "post_id": pid,
                "post_emb": z_post,
                "text_emb": z_text,
                "img_emb": z_img,
                "clip_text": clip_text_feat,
                "clip_img": clip_img_feat,
                "evidence_embs": evid_embs,
                "main_edges": main_edges,
                "main_weights": main_w,
                "group": group,
                "harm": float(row[self.cfg.COL_HARM]),
                "label": float(row[self.cfg.COL_LABEL]),
            })
        torch.save(samples, cache_path)
        print(f"Saved {len(samples)} samples -> {cache_path}")

    def run(self):
        self.process_split(self.cfg.TRAIN_POST_PATH, self.cfg.TRAIN_EVIDENCE_PATH, self.cfg.PROC_TRAIN_CACHE, split="train")
        self.process_split(self.cfg.VAL_POST_PATH, self.cfg.VAL_EVIDENCE_PATH, self.cfg.PROC_VAL_CACHE, split="val")
        self.process_split(self.cfg.TEST_POST_PATH, self.cfg.TEST_EVIDENCE_PATH, self.cfg.PROC_TEST_CACHE, split="test")


if __name__ == "__main__":
    cfg = Config()
    pre = MultiModalPreprocessor(cfg)
    pre.run()
