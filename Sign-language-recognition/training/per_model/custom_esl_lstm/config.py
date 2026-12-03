"""
Configuration for Custom ESL Bidirectional LSTM with Attention.

Trained completely from scratch on Egyptian Sign Language landmark sequences.
Supports both Mode 1 (absolute normalized coordinates) and Mode 2 (relative + temporal-difference).
"""
from dataclasses import dataclass
from pathlib import Path

from training.core.landmark_features import MODE_ABSOLUTE, feature_dim_for_hand_mode
from backend.config.storage import DATASETS_ROOT, CACHE_ROOT, MODELS_ROOT


@dataclass
class ESLLSTMConfig:
    # Feature representation
    feature_mode: str = MODE_ABSOLUTE
    augment: bool = False

    # Model Architecture
    input_dim: int = 126       # Automatically synced with feature_mode in __post_init__
    hidden_dim: int = 128      # LSTM hidden units
    num_layers: int = 2        # Stacked LSTM layers
    bidirectional: bool = True # Bidirectional temporal context
    num_classes: int = 56      # Egyptian Sign Language classes
    dropout: float = 0.3       # Dropout probability
    attention: bool = True     # Temporal self-attention over sequence

    # Data & Sequence
    max_seq_len: int = 100     # Maximum sequence length in frames
    min_seq_len: int = 8       # Minimum sequence length
    val_split: float = 0.2     # Validation ratio
    seed: int = 42

    # Training Hyperparameters
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    patience: int = 12         # Early stopping patience
    grad_clip: float = 1.0     # Gradient norm clipping

    # Paths (saves directly to models/ for automatic backend discovery)
    dataset_dir: Path = DATASETS_ROOT
    cache_path: Path = CACHE_ROOT / "raw_hands_cache_300.pt"
    output_dir: Path = MODELS_ROOT / "custom_esl_lstm" / "weights"
    checkpoint_name: str = "esl_custom_lstm_best.pt"

    def __post_init__(self):
        self.input_dim = feature_dim_for_hand_mode(self.feature_mode)
