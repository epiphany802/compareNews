import os
from dataclasses import dataclass, field
import torch

@dataclass
class Config:
    experiment_name: str = "SSS-2"
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据路径
    DATA_DIR: str = "SSS-2/data"
    TRAIN_POST_PATH: str = field(init=False)
    TRAIN_EVIDENCE_PATH: str = field(init=False)
    VAL_POST_PATH: str = field(init=False)
    VAL_EVIDENCE_PATH: str = field(init=False)
    TEST_POST_PATH: str = field(init=False)
    TEST_EVIDENCE_PATH: str = field(init=False)

    # 图片路径
    TRAIN_IMG_DIR: str = field(init=False)
    VAL_IMG_DIR: str = field(init=False)
    TEST_IMG_DIR: str = field(init=False)

    # 预处理缓存
    PROC_DIR: str = field(init=False)
    PROC_TRAIN_CACHE: str = field(init=False)
    PROC_VAL_CACHE: str = field(init=False)
    PROC_TEST_CACHE: str = field(init=False)

    # 输出目录
    OUTPUT_DIR: str = field(init=False)
    CKPT_DIR: str = field(init=False)
    LOG_DIR: str = field(init=False)

    # 模型
    TEXT_MAX_LEN: int = 64
    CLIP_TEXT_MAX_LEN: int = 64
    TEXT_MODEL_NAME: str = "google/siglip-base-patch16-256-multilingual"
    TEXT_HIDDEN: int = 768
    IMAGE_MODEL_NAME: str = "google/siglip-base-patch16-256-multilingual"
    IMAGE_HIDDEN: int = 768

    # 投影维度
    PROJ_DIM: int = 512
    STYLE_DIM: int = 32
    STYLE_HIDDEN: int = 64
    WEAK_HIDDEN: int = 128
    CONS_EDGE_DIM: int = 2

    # 图结构参数
    STANCE_POS_TH: float = 0.7
    STANCE_NEG_TH: float = 0.3
    STANCE_NEUTRAL_TH: float = 0.5
    
    # TransformerConv参数
    TRANSFORMER_LAYERS: int = 2
    TRANSFORMER_HEADS: int = 4
    TRANSFORMER_HIDDEN: int = 256
    TRANSFORMER_DROPOUT: float = 0.1

    CONS_TRANSFORMER_LAYERS: int = 2
    CONS_TRANSFORMER_HEADS: int = 4
    CONS_TRANSFORMER_HIDDEN: int = 64
    CONS_TRANSFORMER_DROPOUT: float = 0.1

    # 融合层
    FUSE_HIDDEN: int = 512
    FUSE_DROPOUT: float = 0.1

    # 训练参数
    batch_size: int = 32
    num_epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    pin_memory: bool = True
    metric_name: str = "val_acc"

    # 推断
    LOGIT_TEMPERATURE: float = 1.0

    # 损失权重
    LAMBDA_BCE: float = 1.0
    LAMBDA_FAIR: float = 0.1
    LAMBDA_HARM: float = 0.1

    # 公平性
    FAIR_THRESHOLD: float = 0.5
    FAIR_TAU: float = 0.1
    EPS: float = 1e-6

    # 危害差异性
    HARM_THRESHOLD: float = 0.5
    HARM_TAU: float = 0.1
    HARM_ALPHA: float = 1.0

    # 正则
    PROJ_DROPOUT: float = 0.1
    CLS_DROPOUT: float = 0.1

    # 消融实验参数
    enable_evidence: bool = True                # Evidence 节点和边
    enable_consistency_subgraph: bool = True    # 一致性子图
    enable_group_fairness: bool = False          # 群体公平性
    enable_harm_diversity: bool = True          # 危害差异性  


    # 数据集字段
    COL_GROUP: str = "group"
    COL_HARM: str = "harm_score"
    COL_LABEL: str = "label"
    COL_POST_TEXT: str = "post"
    COL_IMAGE: str = "image"
    EVID_POST_ID: str = "post_id"
    EVID_TEXT: str = "evidence"
    EVID_SOURCE: str = "source"
    EVID_STANCE: str = "stance"

    def __post_init__(self):
        self.TRAIN_POST_PATH = os.path.join(self.DATA_DIR, "train", "post.csv")
        self.TRAIN_EVIDENCE_PATH = os.path.join(self.DATA_DIR, "train", "evidence.csv")
        self.VAL_POST_PATH = os.path.join(self.DATA_DIR, "val", "post.csv")
        self.VAL_EVIDENCE_PATH = os.path.join(self.DATA_DIR, "val", "evidence.csv")
        self.TEST_POST_PATH = os.path.join(self.DATA_DIR, "test", "post.csv")
        self.TEST_EVIDENCE_PATH = os.path.join(self.DATA_DIR, "test", "evidence.csv")

        self.TRAIN_IMG_DIR = os.path.join(self.DATA_DIR, "train", "images")
        self.VAL_IMG_DIR = os.path.join(self.DATA_DIR, "val", "images")
        self.TEST_IMG_DIR = os.path.join(self.DATA_DIR, "test", "images")

        self.PROC_DIR = os.path.join("SSS-2", "processed")
        self.PROC_TRAIN_CACHE = os.path.join(self.PROC_DIR, "train_cache.pt")
        self.PROC_VAL_CACHE = os.path.join(self.PROC_DIR, "val_cache.pt")
        self.PROC_TEST_CACHE = os.path.join(self.PROC_DIR, "test_cache.pt")

        self.OUTPUT_DIR = os.path.join("SSS-2", "outputs")
        self.CKPT_DIR = os.path.join(self.OUTPUT_DIR, "checkpoints")
        self.LOG_DIR = os.path.join(self.OUTPUT_DIR, "logs")

        for p in [self.PROC_DIR, self.CKPT_DIR, self.LOG_DIR]:
            os.makedirs(p, exist_ok=True)

    @property
    def REL_SUPPORT(self): return "P-E+"
    @property
    def REL_REFUTE(self): return "P-E-"
    @property
    def REL_NEUTRAL(self): return "P-E0"
    @property
    def REL_POST_GROUP(self): return "P-G"
    @property
    def REL_EVID_SOURCE(self): return "E-S"

