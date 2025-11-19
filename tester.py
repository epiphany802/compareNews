import os
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from config import Config
from graph import collate_graphs


class Tester:
    def __init__(self, model, test_loader, cfg: Config):
        self.model = model
        self.test_loader = test_loader
        self.cfg = cfg

    @torch.no_grad()
    def run(self, save_results=True):
        ckpt = os.path.join(self.cfg.CKPT_DIR, "best_model.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"未找到模型: {ckpt}")
        
        self.model.load_state_dict(torch.load(ckpt, map_location=self.cfg.device))
        self.model.to(self.cfg.device)
        self.model.eval()
        
        all_labels, all_preds = [], []
        all_post_ids = []
        
        for batch in tqdm(self.test_loader, desc="Testing"):
            graphs = collate_graphs(batch, self.cfg)
            graphs = {k: v.to(self.cfg.device) if hasattr(v, "to") else v for k, v in graphs.items()}
            labels = graphs["labels"].to(self.cfg.device)
            logits, probs, alpha, reps = self.model(graphs)
            preds = (probs >= 0.5).float()
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            for item in batch:
                all_post_ids.append(item['post_id'])
        
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        print("=== Test Results ===")
        print(f"总体准确率: {acc:.4f}")
        target_names = ['real', 'fake']
        report = classification_report(all_labels, all_preds, target_names=target_names, digits=4, zero_division=0)
        print(report)
        
        if save_results:
            self._save_results_csv(all_post_ids, all_labels, all_preds)
        
        return {"acc": acc, "precision": prec, "recall": rec, "f1": f1}
    
    def _save_results_csv(self, post_ids, true_labels, predictions):
        try:
            original_csv_path = os.path.join(self.cfg.DATA_DIR, "test", "post.csv")
            original_df = pd.read_csv(original_csv_path, encoding='utf-8')
            results_df = pd.DataFrame({
                'post_id': post_ids,
                'prediction': [int(pred) for pred in predictions]
            })
            merged_df = original_df.merge(results_df, on='post_id', how='left')
            desired_columns = ['post_id', 'image', 'post', 'group', 'harm_score', 'label', 'prediction']
            available_columns = [col for col in desired_columns if col in merged_df.columns]
            final_df = merged_df[available_columns]
            output_dir = os.path.join(self.cfg.OUTPUT_DIR)
            os.makedirs(output_dir, exist_ok=True)
            result_csv_path = os.path.join(output_dir, "result.csv")
            final_df.to_csv(result_csv_path, index=False, encoding='utf-8')
            return result_csv_path
        except Exception as e:
            print(f"保存结果CSV文件时出错: {e}")
            return None
