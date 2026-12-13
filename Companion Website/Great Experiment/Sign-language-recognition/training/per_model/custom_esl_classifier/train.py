"""
Training Pipeline for Custom ESL Feature Classifier (SVM / Random Forest / MLP).

Trains from scratch on MediaPipe hand landmark features, saves the .joblib pipeline,
class list (classes.json), and feature configuration (metadata.json) directly into
models/custom_esl_classifier/weights/ so the backend loads it automatically.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from training.core.checkpoint_utils import resolve_run_seed
from training.core.landmark_features import (
    feature_dim_for_hand_mode,
    save_model_metadata,
)
from training.per_model.custom_esl_classifier.config import ESLClassifierConfig
from training.per_model.custom_esl_classifier.dataset import load_classifier_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_pipeline(cfg: ESLClassifierConfig) -> Pipeline:
    """Build scikit-learn pipeline with standard scaler and classifier."""
    if cfg.classifier_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            random_state=cfg.seed,
            n_jobs=-1,
        )
    elif cfg.classifier_type == "svm":
        clf = SVC(
            C=cfg.svm_c,
            kernel=cfg.svm_kernel,
            probability=True,
            random_state=cfg.seed,
        )
    elif cfg.classifier_type == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=cfg.mlp_hidden,
            max_iter=cfg.mlp_max_iter,
            random_state=cfg.seed,
        )
    elif cfg.classifier_type == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=max(1, cfg.knn_neighbors),
            weights="distance",
            metric="minkowski",
        )
    else:
        raise ValueError(f"Unknown classifier type: {cfg.classifier_type}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])


def train_custom_esl_classifier(
    config: Optional[ESLClassifierConfig] = None,
) -> Dict[str, Any]:
    cfg = config or ESLClassifierConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    run_seed = resolve_run_seed(cfg.seed, cfg.output_dir / cfg.model_filename)

    X_train, X_val, y_train, y_val, class_names = load_classifier_data(
        cache_path=cfg.cache_path,
        dataset_dir=cfg.dataset_dir,
        feature_mode=cfg.feature_mode,
        max_seq_len=cfg.max_seq_len,
        augment=cfg.augment,
        augment_copies=cfg.augment_copies,
        val_split=cfg.val_split,
        seed=run_seed,
    )

    logger.info(
        f"Training {cfg.classifier_type.upper()} (mode={cfg.feature_mode}, augment={cfg.augment}) "
        f"on {len(X_train)} train / {len(X_val)} val samples..."
    )
    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    train_preds = pipe.predict(X_train)
    val_preds = pipe.predict(X_val)

    train_acc = float(accuracy_score(y_train, train_preds))
    val_acc = float(accuracy_score(y_val, val_preds))
    logger.info(f"Train Accuracy: {train_acc*100:.2f}% | Validation Accuracy: {val_acc*100:.2f}%")

    model_path = cfg.output_dir / cfg.model_filename
    joblib.dump(pipe, model_path)

    classes_path = cfg.output_dir / "classes.json"
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    save_model_metadata(
        cfg.output_dir,
        {
            "model_id": "custom_esl_classifier",
            "classifier_type": cfg.classifier_type,
            "feature_mode": cfg.feature_mode,
            "frame_feature_dim": feature_dim_for_hand_mode(cfg.feature_mode),
            "tabular_dim": int(X_train.shape[1]),
            "num_classes": len(class_names),
            "augment": cfg.augment,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "algorithm_parameters": {
                "n_estimators": cfg.n_estimators if cfg.classifier_type == "rf" else None,
                "max_depth": cfg.max_depth if cfg.classifier_type == "rf" else None,
                "svm_c": cfg.svm_c if cfg.classifier_type == "svm" else None,
                "svm_kernel": cfg.svm_kernel if cfg.classifier_type == "svm" else None,
                "knn_neighbors": cfg.knn_neighbors if cfg.classifier_type == "knn" else None,
                "mlp_hidden": cfg.mlp_hidden if cfg.classifier_type == "mlp" else None,
                "mlp_max_iter": cfg.mlp_max_iter if cfg.classifier_type == "mlp" else None,
            },
        },
    )
    logger.info(f"Saved model, classes, and metadata to {cfg.output_dir}")

    return {
        "status": "COMPLETED",
        "classifier_type": cfg.classifier_type,
        "feature_mode": cfg.feature_mode,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "model_path": str(model_path),
        "num_classes": len(class_names),
    }


if __name__ == "__main__":
    train_custom_esl_classifier()
