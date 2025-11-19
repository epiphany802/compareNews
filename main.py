import torch
import argparse
from config import Config
from dataset import create_dataloader
from models import DualGraphModel
from trainer import Trainer
from tester import Tester


def setup_ablation_config(cfg, args):
    if hasattr(args, 'disable_group_fairness') and args.disable_group_fairness:
        cfg.enable_group_fairness = False
    
    if hasattr(args, 'disable_harm_diversity') and args.disable_harm_diversity:
        cfg.enable_harm_diversity = False 
        
    if hasattr(args, 'disable_consistency_subgraph') and args.disable_consistency_subgraph:
        cfg.enable_consistency_subgraph = False
    
    if hasattr(args, 'disable_evidence') and args.disable_evidence:
        cfg.enable_evidence = False
    

def train_mode(cfg):
    print("=== Training Mode ===")
    train_loader = create_dataloader(cfg, split="train")
    val_loader = create_dataloader(cfg, split="val")
    model = DualGraphModel(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    trainer = Trainer(model, optimizer, train_loader, val_loader, cfg)
    trainer.run()


def test_mode(cfg):
    print("=== Testing Mode ===")
    test_loader = create_dataloader(cfg, split="test")
    model = DualGraphModel(cfg).to(cfg.device)
    tester = Tester(model, test_loader, cfg)
    try:
        results = tester.run()
        return results
    except FileNotFoundError as e:
        print("Please run training mode first to generate the model.")
        return None


def ablation_mode(cfg):
    print("=== Ablation Study Mode ===")
    print(f"群体公平性: {'✓' if cfg.enable_group_fairness else '✗'}")
    print(f"危害差异性: {'✓' if cfg.enable_harm_diversity else '✗'}")
    print(f"一致性子图: {'✓' if cfg.enable_consistency_subgraph else '✗'}")
    print(f"Evidence 节点和边: {'✓' if cfg.enable_evidence else '✗'}")
    train_mode(cfg)
    results = test_mode(cfg)
    return results


def main():
    parser = argparse.ArgumentParser(description="SSS-2 Model")
    parser.add_argument("--mode", type=str, default="test", choices=["train", "test", "ablation"], help="选择运行模式")
    parser.add_argument("--disable-group-fairness", action="store_true", help="禁用群体公平性组件")
    parser.add_argument("--disable-harm-diversity", action="store_true", help="禁用危害差异性组件") 
    parser.add_argument("--disable-consistency-subgraph", action="store_true", help="禁用一致性子图组件")
    parser.add_argument("--disable-evidence", action="store_true", help="禁用 Evidence 节点和边")
    args = parser.parse_args()
    cfg = Config()

    setup_ablation_config(cfg, args)
    
    if args.mode == "train":
        train_mode(cfg)
    elif args.mode == "test":
        test_mode(cfg)
    elif args.mode == "ablation":
        ablation_mode(cfg)


if __name__ == "__main__":
    main()
