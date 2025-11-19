import torch
from torch_geometric.data import Data, Batch
import torch.nn.functional as F
from config import Config


def build_main_graph(sample, cfg: Config):
    node_features = {}
    node_types = {}
    edges, edge_attrs = [], []

    pid = sample["post_id"]
    node_features[f"P-{pid}"] = sample["post_emb"]
    node_types[f"P-{pid}"] = "post"

    if cfg.enable_evidence:
        for i, e_emb in enumerate(sample["evidence_embs"]):
            eid = f"E-{pid}-{i}"
            node_features[eid] = e_emb
            node_types[eid] = "evidence"

        source_nodes = set()
        for src, dst, rel in sample["main_edges"]:
            if rel == cfg.REL_EVID_SOURCE and dst.startswith("S-"):
                source_nodes.add(dst)
        
        for sid in source_nodes:
            node_features[sid] = torch.zeros(cfg.PROJ_DIM)
            node_types[sid] = "source"

    gid = f"G-{sample['group']}"
    node_features[gid] = torch.zeros(cfg.PROJ_DIM)
    node_types[gid] = "group"

    for (src, dst, rel), w in zip(sample["main_edges"], sample["main_weights"]):
        if src in node_features and dst in node_features:
            edges.append((src, dst))
            edge_attrs.append(w)

    node_list = list(node_features.keys())
    node2id = {n: i for i, n in enumerate(node_list)}
    x = torch.stack([node_features[n] for n in node_list])
    edge_index = torch.tensor([[node2id[s], node2id[d]] for (s, d) in edges], dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_cons_graph_from_features(text_emb: torch.Tensor, img_emb: torch.Tensor, modal_feat: torch.Tensor, style_feat: torch.Tensor, logic_feat: torch.Tensor, cfg: Config):
    device = text_emb.device

    def pad_node(vec: torch.Tensor):
        flat = vec.view(-1)
        if flat.numel() >= cfg.PROJ_DIM:
            return flat[:cfg.PROJ_DIM]
        return F.pad(flat, (0, cfg.PROJ_DIM - flat.numel()))

    def pad_edge(vec: torch.Tensor):
        flat = vec.view(-1)
        if flat.numel() >= cfg.CONS_EDGE_DIM:
            return flat[:cfg.CONS_EDGE_DIM]
        return F.pad(flat, (0, cfg.CONS_EDGE_DIM - flat.numel()))

    node_features = {
        "T-sem": text_emb,
        "I-sem": img_emb,
        "C-modal": pad_node(modal_feat),
        "C-style": pad_node(style_feat),
        "C-logic": pad_node(logic_feat),
    }

    edges, edge_attrs = [], []

    def connect(cons_node: str, attr_vec: torch.Tensor):
        attr = pad_edge(attr_vec)
        edges.extend([
            ("T-sem", cons_node),
            (cons_node, "T-sem"),
            (cons_node, "I-sem"),
            ("I-sem", cons_node),
        ])
        edge_attrs.extend([attr.clone() for _ in range(4)])

    connect("C-modal", modal_feat)
    connect("C-style", style_feat)
    connect("C-logic", logic_feat)

    node_list = list(node_features.keys())
    node2id = {n: i for i, n in enumerate(node_list)}
    x = torch.stack([node_features[n] for n in node_list])

    edge_index = torch.tensor([[node2id[s], node2id[d]] for (s, d) in edges], dtype=torch.long, device=device).t().contiguous()
    edge_attr = torch.stack(edge_attrs) if edge_attrs else torch.empty((0, cfg.CONS_EDGE_DIM), dtype=torch.float, device=device)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def collate_graphs(batch, cfg: Config):
    main_graphs = [build_main_graph(s, cfg) for s in batch]
    
    if cfg.enable_consistency_subgraph:
        cons_inputs = [{
            "text_emb": s["text_emb"],
            "img_emb": s["img_emb"],
            "clip_text": s["clip_text"],
            "clip_img": s["clip_img"],
        } for s in batch]
    else:
        cons_inputs = None
    
    return {
        "main": Batch.from_data_list(main_graphs),
        "cons_inputs": cons_inputs,
        "labels": torch.stack([torch.tensor(s["label"]) for s in batch]),
        "harms": torch.stack([torch.tensor(s["harm"]) for s in batch]),
        "groups": [s["group"] for s in batch],
    }
