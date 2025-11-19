import torch
from torch.utils.data import Dataset, DataLoader
from config import Config


class NewsGraphDataset(Dataset):
    def __init__(self, cache_path: str):
        self.samples = torch.load(cache_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def identity_collate(batch):
    return batch


def create_dataloader(cfg: Config, split: str):
    if split == "train":
        dataset = NewsGraphDataset(cfg.PROC_TRAIN_CACHE)
    elif split == "val":
        dataset = NewsGraphDataset(cfg.PROC_VAL_CACHE)
    elif split == "test":
        dataset = NewsGraphDataset(cfg.PROC_TEST_CACHE)
    else:
        raise ValueError(f"未知 split: {split}")

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=(split == "train"),
        num_workers=0,
        pin_memory=cfg.pin_memory,
        collate_fn=identity_collate,
    )