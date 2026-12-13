"""
Configuration for Fine-Tuning ArSL Transformer (saraaedan).

Architecture: Transformer Encoder (3 layers, 4 heads, d_model=128)
Pretrained on: KArSL-502 dataset (39 Arabic alphabet signs) from HuggingFace.
Fine-tuned on: 56 Egyptian Sign Language video classes.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ArSLTransformerFTConfig:
    # Model parameters
    repo_id: str = "saraaedan/arsl-alphabet-transformer-loso"
    input_dim: int = 126
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_ff: int = 256
    max_seq_len: int = 300
    num_classes: int = 56
    dropout: float = 0.4

    # Layer freezing & unfreezing strategy
    freeze_backbone: bool = True     # Freeze input_proj, pos_enc, encoder layers initially
    unfreeze_last_layer: bool = True # Unfreeze encoder layer 2 during late epochs
    augment: bool = False            # Temporally consistent per-video augmentation (train only)

    # Training parameters
    batch_size: int = 16
    lr_head: float = 1e-3
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    epochs: int = 40
    val_split: float = 0.2
    seed: int = 42

    # Paths
    cache_path: Path = Path("data/cache/raw_hands_cache_300.pt")
    dataset_dir: Path = Path("data/videos")
    output_dir: Path = Path("models/arsl_transformer_sara/weights")
    checkpoint_name: str = "arsl_transformer_finetuned.pt"
