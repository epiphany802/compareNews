import torch
import torch.nn.functional as F
from config import Config


def bce_loss(probs, labels):
    return F.binary_cross_entropy(probs, labels)


def fairness_loss(probs, labels, groups, cfg: Config):
    pi = torch.sigmoid((probs - cfg.FAIR_THRESHOLD) / cfg.FAIR_TAU)
    tpr_list, fpr_list = [], []
    group_ids = list(set(groups))
    for g in group_ids:
        mask = torch.tensor([gi == g for gi in groups], device=probs.device)
        if mask.sum() == 0: 
            continue
        y_g = labels[mask]
        pi_g = pi[mask]
        tpr = (pi_g * y_g).sum() / (y_g.sum() + cfg.EPS)
        fpr = (pi_g * (1 - y_g)).sum() / ((1 - y_g).sum() + cfg.EPS)
        tpr_list.append(tpr)
        fpr_list.append(fpr)
    if not tpr_list: 
        return torch.tensor(0.0, device=probs.device)
    mean_tpr = torch.stack(tpr_list).mean()
    mean_fpr = torch.stack(fpr_list).mean()
    loss = 0
    for tpr, fpr in zip(tpr_list, fpr_list):
        loss += (tpr - mean_tpr).pow(2) + (fpr - mean_fpr).pow(2)
    return loss


def harm_loss(probs, labels, harms, cfg: Config):
    pi = torch.sigmoid((probs - cfg.HARM_THRESHOLD) / cfg.HARM_TAU)
    c_fn = 1 + cfg.HARM_ALPHA * harms
    c_fp = torch.ones_like(harms)
    loss = (c_fn * labels * (1 - pi) + c_fp * (1 - labels) * pi).mean()
    return loss

def compute_total_loss(probs, labels, groups, harms, cfg: Config):
    l_bce = bce_loss(probs, labels)
    if cfg.enable_group_fairness:
        l_fair = fairness_loss(probs, labels, groups, cfg)
    else:
        l_fair = torch.tensor(0.0, device=probs.device)
    if cfg.enable_harm_diversity:
        l_harm = harm_loss(probs, labels, harms, cfg)
    else:
        l_harm = torch.tensor(0.0, device=probs.device)
    lambda_fair = cfg.LAMBDA_FAIR if cfg.enable_group_fairness else 0.0
    lambda_harm = cfg.LAMBDA_HARM if cfg.enable_harm_diversity else 0.0
    total = (cfg.LAMBDA_BCE * l_bce + lambda_fair * l_fair + lambda_harm * l_harm)
    return total, {"bce": l_bce.item(), "fair": l_fair.item(), "harm": l_harm.item()}
