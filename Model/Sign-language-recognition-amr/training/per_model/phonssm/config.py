"""
Configuration for Training PhonSSM (AGAN + PDM + BiSSM + HPC) on ESL.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PhonSSMTrainConfig:
    input_mode: str = "pose_hands"
    num_landmarks: int = 75
    num_frames: int = 30
    num_classes: int = 56

    augment: bool = False
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    patience: int = 12
    val_split: float = 0.2
    seed: int = 42

    dataset_dir: Path = Path("data/videos")
    cache_path: Path = Path("data/cache/phonssm_holistic_cache_30.pt")
    output_dir: Path = Path("models/phonssm/weights")
    checkpoint_name: str = "phonssm_finetuned.pt"
