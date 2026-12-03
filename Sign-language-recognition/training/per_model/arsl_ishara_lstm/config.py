"""
Configuration for Fine-Tuning Ishara Dhad Arabic Sign LSTM.

Pretrained on: 20 everyday Arabic word-level signs from HuggingFace (alanoood494).
Fine-tuned on: 56 Egyptian Sign Language video classes.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class IsharaLSTMFTConfig:
    # Model parameters
    repo_id: str = "alanoood494/ishara-dhad-arabic-sign-language"
    input_size: int = 126
    hidden_size: int = 128
    num_layers: int = 2
    num_classes: int = 56
    dropout: float = 0.3

    # Layer freezing
    freeze_lstm: bool = True
    unfreeze_layer2: bool = True
    augment: bool = False

    # Training parameters
    batch_size: int = 16
    learning_rate: float = 1e-3
    lr_lstm: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 40
    val_split: float = 0.2
    seed: int = 42

    # Paths
    cache_path: Path = Path("data/cache/raw_hands_cache_300.pt")
    dataset_dir: Path = Path("data/videos")
    output_dir: Path = Path("models/arsl_ishara_lstm/weights")
    checkpoint_name: str = "arsl_ishara_finetuned.pt"
