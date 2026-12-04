"""
Configuration for Fine-Tuning BSL-1K / WLASL Inception-I3D.

Pretrained on: BSL-1K (1,064 signs) + WLASL (2,000 signs) by Oxford VGG.
Fine-tuned on: 56 Egyptian Sign Language video classes.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BSL1KI3DFTConfig:
    # Model parameters
    base_checkpoint: Path = Path("models/bsl1k_i3d/weights/wlasl_i3d_pbsl1k.pth.tar")
    target_frames: int = 32
    spatial_size: int = 224
    embedding_dim: int = 1024
    num_classes: int = 56
    dropout: float = 0.5

    # Training parameters
    augment: bool = False            # Temporally consistent per-video geometric augmentation
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    val_split: float = 0.2
    seed: int = 42

    # Paths
    dataset_dir: Path = Path("data/videos")
    embeddings_cache: Path = Path("data/cache/bsl1k_embeddings_cache.pt")
    output_dir: Path = Path("models/bsl1k_i3d/weights")
    checkpoint_name: str = "bsl1k_i3d_finetuned.pt"
