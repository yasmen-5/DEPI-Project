"""
Configuration for Fine-Tuning torchvision S3D on Egyptian Sign Language.

Pretrained on: Kinetics-400 (400 action classes) via official PyTorch weights.
Fine-tuned on: 56 Egyptian Sign Language video classes.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class S3DFTConfig:
    # Model parameters
    target_frames: int = 32
    spatial_size: int = 224
    num_classes: int = 56
    dropout: float = 0.3

    # Layer freezing & unfreezing
    freeze_backbone: bool = True     # Freeze 3D conv blocks initially
    unfreeze_block5: bool = False    # Optionally unfreeze top spatiotemporal block
    augment: bool = False            # Temporally consistent per-video geometric augmentation

    # Training parameters
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    val_split: float = 0.2
    seed: int = 42

    # Paths
    dataset_dir: Path = Path("data/videos")
    output_dir: Path = Path("models/s3d_wlasl/weights")
    checkpoint_name: str = "s3d_wlasl_finetuned.pt"
