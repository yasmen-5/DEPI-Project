"""
Configuration for Fine-Tuning SignVLM (CLIP ViT-B/16 + Temporal EVL Decoder) on ESL.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SignVLMFTConfig:
    backbone_name: str = "ViT-B/16-lnpre"
    backbone_path: Path = Path("models/signvlm/weights/ViT-B-16.pt")
    num_frames: int = 16
    spatial_size: int = 224
    decoder_num_layers: int = 4
    num_classes: int = 56
    freeze_backbone: bool = True

    augment: bool = False
    batch_size: int = 4           # Sized for NVIDIA Quadro RTX 3000 (6 GB VRAM)
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 25
    patience: int = 8
    val_split: float = 0.2
    seed: int = 42

    dataset_dir: Path = Path("data/videos")
    output_dir: Path = Path("models/signvlm/weights")
    checkpoint_name: str = "signvlm_finetuned.pt"
