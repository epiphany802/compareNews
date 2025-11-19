import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, GATv2Conv, global_mean_pool
from torch_geometric.data import Batch
from config import Config
from graph import build_cons_graph_from_features


class GraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, heads: int, layers: int, dropout: float, edge_dim: int = 1):
        super().__init__()
        self.conv1 = TransformerConv(
            in_channels=in_dim,
            out_channels=hidden,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
            beta=False
        )
        self.norm1 = nn.LayerNorm(hidden * heads)
        self.has_second_layer = layers >= 2
        if self.has_second_layer:
            self.conv2 = GATv2Conv(
                in_channels=hidden * heads,
                out_channels=hidden,
                heads=heads,
                dropout=dropout,
                edge_dim=edge_dim,
                share_weights=True
            )
        else:
            self.conv2 = None
        self.out_dim = hidden * heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        if data.edge_attr is None:
            eattr = torch.ones(edge_index.size(1), 1, device=x.device)
        else:
            e = data.edge_attr
            eattr = e.view(-1, 1) if e.dim() == 1 else e

        h = self.conv1(x, edge_index, edge_attr=eattr)
        h = self.norm1(h)
        h = F.gelu(h)
        x = self.dropout(h)

        if self.has_second_layer and self.conv2 is not None:
            h = self.conv2(x, edge_index, edge_attr=eattr)
            h = F.gelu(h)
            x = self.dropout(h)

        g = global_mean_pool(x, data.batch) if hasattr(data, "batch") else x.mean(dim=0, keepdim=True)
        return g


class GateFuse(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2)
        )

    def forward(self, h_main, h_cons):
        z = torch.cat([h_main, h_cons], dim=-1)
        logit = self.proj(z)
        alpha = F.softmax(logit, dim=-1)
        h = alpha[:, :1] * h_main + alpha[:, 1:] * h_cons
        return h, alpha


class DualGraphModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.main_enc = GraphEncoder(
            in_dim=cfg.PROJ_DIM,
            hidden=cfg.TRANSFORMER_HIDDEN,
            heads=cfg.TRANSFORMER_HEADS,
            layers=cfg.TRANSFORMER_LAYERS,
            dropout=cfg.TRANSFORMER_DROPOUT,
            edge_dim=1
        )
        if cfg.enable_consistency_subgraph:
            self.cons_enc = GraphEncoder(
                in_dim=cfg.PROJ_DIM,
                hidden=cfg.CONS_TRANSFORMER_HIDDEN,
                heads=cfg.CONS_TRANSFORMER_HEADS,
                layers=cfg.CONS_TRANSFORMER_LAYERS,
                dropout=cfg.CONS_TRANSFORMER_DROPOUT,
                edge_dim=cfg.CONS_EDGE_DIM
            )
            self.cons_project = nn.Linear(self.cons_enc.out_dim, self.main_enc.out_dim)
            self.weak_classifier = nn.Sequential(
                nn.Linear(cfg.PROJ_DIM, cfg.WEAK_HIDDEN),
                nn.GELU(),
                nn.Linear(cfg.WEAK_HIDDEN, 1),
            )
            self.text_style_head = nn.Sequential(
                nn.Linear(cfg.PROJ_DIM, cfg.STYLE_HIDDEN),
                nn.GELU(),
                nn.Linear(cfg.STYLE_HIDDEN, cfg.STYLE_DIM),
            )
            self.img_style_head = nn.Sequential(
                nn.Linear(cfg.PROJ_DIM, cfg.STYLE_HIDDEN),
                nn.GELU(),
                nn.Linear(cfg.STYLE_HIDDEN, cfg.STYLE_DIM),
            )
            # 一致性特征投影层：将低维特征扩展到32维
            self.modal_proj = nn.Sequential(
                nn.Linear(2, 32),
                nn.GELU()
            )
            self.style_proj = nn.Linear(1, 32)
            self.logic_proj = nn.Linear(1, 32)
        else:
            self.cons_enc = None
            self.cons_project = None
            self.weak_classifier = None
            self.text_style_head = None
            self.img_style_head = None
            self.modal_proj = None
            self.style_proj = None
            self.logic_proj = None
            
        enc_out = self.main_enc.out_dim
        
        if cfg.enable_consistency_subgraph:
            self.fuse = GateFuse(dim=enc_out, hidden=cfg.FUSE_HIDDEN, dropout=cfg.FUSE_DROPOUT)
        else:
            self.fuse = None
            
        self.cls = nn.Sequential(
            nn.Linear(enc_out, cfg.FUSE_HIDDEN),
            nn.GELU(),
            nn.Dropout(cfg.CLS_DROPOUT),
            nn.Linear(cfg.FUSE_HIDDEN, 1)
        )

    def forward(self, batch_graphs):
        g_main = self.main_enc(batch_graphs["main"])
        if self.cfg.enable_consistency_subgraph and self.cons_enc is not None:
            cons_batch = self._build_consistency_batch(batch_graphs.get("cons_inputs"), g_main.device)
            g_cons = self.cons_enc(cons_batch)
            if self.cons_project is not None:
                g_cons = self.cons_project(g_cons)
            g_fused, alpha = self.fuse(g_main, g_cons)
            final_rep = g_fused
        else:
            g_cons = torch.zeros_like(g_main) 
            alpha = torch.zeros(g_main.size(0), 2, device=g_main.device)
            alpha[:, 0] = 1.0
            final_rep = g_main
        logits = self.cls(final_rep)
        probs = torch.sigmoid(logits / self.cfg.LOGIT_TEMPERATURE).squeeze(-1)
        reps = {
            "h_main": g_main, 
            "h_cons": g_cons, 
            "h_fused": final_rep, 
            "alpha": alpha
        }
        return logits.squeeze(-1), probs, alpha, reps

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_consistency_batch(self, cons_inputs, device):
        if not cons_inputs:
            raise ValueError("Consistency subgraph is enabled but no inputs were provided.")
        graphs = []
        for item in cons_inputs:
            text_emb = item["text_emb"].to(device)
            img_emb = item["img_emb"].to(device)
            clip_text = item["clip_text"].to(device)
            clip_img = item["clip_img"].to(device)

            modal_feat = self._compute_modal_features(text_emb, img_emb)
            style_feat = self._compute_style_features(text_emb, img_emb)
            logic_feat = self._compute_logic_features(clip_text, clip_img)

            graph = build_cons_graph_from_features(text_emb, img_emb, modal_feat, style_feat, logic_feat, self.cfg)
            graphs.append(graph)
        return Batch.from_data_list(graphs)

    def _compute_modal_features(self, text_emb, img_emb):
        cos_sim = F.cosine_similarity(text_emb.view(1, -1), img_emb.view(1, -1)).squeeze(0)
        weak_text = torch.sigmoid(self.weak_classifier(text_emb)).squeeze(-1)
        weak_img = torch.sigmoid(self.weak_classifier(img_emb)).squeeze(-1)
        diff = weak_text - weak_img
        # 将2维特征投影到32维
        feat_2d = torch.stack([cos_sim, diff])
        feat_32d = self.modal_proj(feat_2d.view(1, -1)).squeeze(0)
        return feat_32d

    def _compute_style_features(self, text_emb, img_emb):
        t_style = self.text_style_head(text_emb)
        i_style = self.img_style_head(img_emb)
        sim = F.cosine_similarity(t_style.view(1, -1), i_style.view(1, -1)).squeeze(0)
        # 将1维特征投影到32维
        feat_1d = sim.view(1, -1)
        feat_32d = self.style_proj(feat_1d).squeeze(0)
        return feat_32d

    def _compute_logic_features(self, text_clip, img_clip):
        t = F.normalize(text_clip.view(1, -1), dim=-1)
        i = F.normalize(img_clip.view(1, -1), dim=-1)
        score = torch.matmul(t, i.t()).squeeze(0)
        # 将1维特征投影到32维
        feat_1d = score.view(1, -1)
        feat_32d = self.logic_proj(feat_1d).squeeze(0)
        return feat_32d
