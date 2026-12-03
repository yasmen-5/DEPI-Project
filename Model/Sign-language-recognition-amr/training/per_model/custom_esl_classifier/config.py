"""
Configuration for Custom ESL Feature Classifier (SVM / Random Forest / MLP).

Trained from scratch on MediaPipe hand landmark sequences from Egyptian Sign Language videos.
Supports both Mode 1 (absolute normalized coordinates) and Mode 2 (relative + temporal-difference).
"""
from dataclasses import dataclass
from pathlib import Path

from training.core.landmark_features import MODE_ABSOLUTE
from backend.config.storage import DATASETS_ROOT, CACHE_ROOT, MODELS_ROOT


@dataclass
class ESLClassifierConfig:
    # Model type: "svm" (Support Vector Machine), "rf" (Random Forest), "mlp" (Multi-Layer Perceptron)
    classifier_type: str = "svm"

    # Landmark feature representation: MODE_ABSOLUTE or MODE_RELATIVE_DIFF
    feature_mode: str = MODE_ABSOLUTE

    # Temporally consistent data augmentation (applied to training split only)
    augment: bool = False
    augment_copies: int = 2

    # Hyperparameters
    n_estimators: int = 150
    max_depth: int = 20
    svm_c: float = 10.0
    svm_kernel: str = "rbf"
    knn_neighbors: int = 5
    mlp_hidden: tuple = (256, 128)
    mlp_max_iter: int = 300

    # Data split
    max_seq_len: int = 300
    val_split: float = 0.2
    seed: int = 42

    # Paths (saves directly to models/ for automatic backend discovery)
    dataset_dir: Path = DATASETS_ROOT
    cache_path: Path = CACHE_ROOT / "raw_hands_cache_300.pt"
    output_dir: Path = MODELS_ROOT / "custom_esl_classifier" / "weights"
    model_filename: str = "custom_esl_classifier.joblib"
