import os
import torch
import torch.nn as nn
import json
from tqdm import tqdm
from config import Config
from graph import collate_graphs
from losses import compute_total_loss
from sklearn.metrics import classification_report


class Trainer:
    def __init__(self, model: nn.Module, optimizer, train_loader, val_loader, cfg: Config):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.best_acc = 0.0
        self.epoch_log_file = os.path.join(cfg.LOG_DIR, f"training_log.txt")
        self.best_log_file = os.path.join(cfg.LOG_DIR, f"best_accuracy.txt")
        self.log_ablation_config()

    def log_ablation_config(self):
        ablation_info = {
            "群体公平性": self.cfg.enable_group_fairness,
            "危害差异性": self.cfg.enable_harm_diversity, 
            "一致性子图": self.cfg.enable_consistency_subgraph,
        }
        
        with open(self.epoch_log_file, "a", encoding="utf-8") as f:
            f.write("\n=== 消融实验配置 ===\n")
            for component, enabled in ablation_info.items():
                f.write(f"{component}: {'✓ 启用' if enabled else '✗ 禁用'}\n")
            f.write("=" * 20 + "\n")

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        total_bce_loss = 0
        total_fair_loss = 0
        total_harm_loss = 0
        correct, total = 0, 0
        alpha_sum = torch.zeros(2, device=self.cfg.device)
        alpha_count = 0
        
        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]"):
            self.optimizer.zero_grad()
            graphs = collate_graphs(batch, self.cfg)
            graphs = {k: v.to(self.cfg.device) if hasattr(v, "to") else v for k, v in graphs.items()}
            labels = graphs["labels"].to(self.cfg.device)
            harms = graphs["harms"].to(self.cfg.device)
            groups = graphs["groups"]
            logits, probs, alpha, reps = self.model(graphs)
            loss, parts = compute_total_loss(probs, labels, groups, harms, self.cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_bce_loss += parts["bce"]
            total_fair_loss += parts["fair"]
            total_harm_loss += parts["harm"]
            
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            if alpha is not None:
                alpha_sum += alpha.detach().sum(dim=0)
                alpha_count += alpha.size(0)
            
        avg_loss = total_loss / len(self.train_loader)
        avg_bce_loss = total_bce_loss / len(self.train_loader)
        avg_fair_loss = total_fair_loss / len(self.train_loader)
        avg_harm_loss = total_harm_loss / len(self.train_loader)
        train_acc = correct / total if total > 0 else 0
        if alpha_count > 0:
            avg_alpha = (alpha_sum / alpha_count).tolist()
        else:
            avg_alpha = [0.0, 0.0]
        
        return train_acc, avg_loss, avg_bce_loss, avg_fair_loss, avg_harm_loss, avg_alpha

    @torch.no_grad()
    def evaluate(self, epoch):
        self.model.eval()
        correct, total = 0, 0
        all_preds = []
        all_labels = []
        for batch in tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]"):
            graphs = collate_graphs(batch, self.cfg)
            graphs = {k: v.to(self.cfg.device) if hasattr(v, "to") else v for k, v in graphs.items()}
            labels = graphs["labels"].to(self.cfg.device)
            logits, probs, alpha, reps = self.model(graphs)
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy().astype(int))
            all_labels.extend(labels.cpu().numpy().astype(int))
        acc = correct / total if total > 0 else 0
        class_report = classification_report(all_labels, all_preds, digits=4)
        return acc, class_report

    def log_epoch_results(self, epoch, train_acc, total_loss, bce_loss, fair_loss, harm_loss, val_acc, class_report, avg_alpha):
        epoch_info = {
            "epoch": epoch,
            "train Acc": round(train_acc, 4),
            "total_loss": round(total_loss, 4),
            "bce_loss": round(bce_loss, 4),
            "fair_loss": round(fair_loss, 4),
            "harm_loss": round(harm_loss, 4),
            "alpha_main": round(avg_alpha[0], 4),
            "alpha_cons": round(avg_alpha[1], 4)
        }
        print(json.dumps(epoch_info))
        print(class_report)
        with open(self.epoch_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n=== Epoch {epoch} ===\n")
            f.write(json.dumps(epoch_info) + "\n")
            f.write(class_report + "\n")

    def update_best_accuracy(self, epoch, val_acc):
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            best_info = {"epoch": epoch, "Acc": round(val_acc, 4)}
            with open(self.best_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(best_info) + "\n")
            save_path = os.path.join(self.cfg.CKPT_DIR, "best_model.pt")
            torch.save(self.model.state_dict(), save_path)
            print(f"Best model updated at epoch {epoch}, Acc={val_acc:.4f}")
            return True
        return False

    def run(self):
        for epoch in range(1, self.cfg.num_epochs + 1):
            train_acc, avg_loss, bce_loss, fair_loss, harm_loss, avg_alpha = self.train_one_epoch(epoch)
            val_acc, class_report = self.evaluate(epoch)
            self.log_epoch_results(epoch, train_acc, avg_loss, bce_loss, fair_loss, harm_loss, val_acc, class_report, avg_alpha)
            self.update_best_accuracy(epoch, val_acc)
