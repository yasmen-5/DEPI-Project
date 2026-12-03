"""
Joblib Model Trainer & Builder.

Allows training, testing, and exporting new sign recognition models from labeled landmark data.
Outputs:
  - model.joblib (trained scikit-learn classifier)
  - labels.json (class label mappings to Arabic text)
  - model.py (ready-to-run RecognitionModel adapter)
"""
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SequenceSimilarityClassifier(ClassifierMixin, BaseEstimator):
    """Nearest-example cosine matcher over the ordered landmark-vector bank."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SequenceSimilarityClassifier":
        self.samples_ = np.asarray(X, dtype=np.float32)
        self.labels_ = np.asarray(y, dtype=np.int32)
        self.classes_ = np.unique(self.labels_)
        self.sample_norms_ = np.maximum(np.linalg.norm(self.samples_, axis=1), 1e-8)
        self.n_features_in_ = self.samples_.shape[1]
        return self

    def predict_similarity(self, X: np.ndarray) -> np.ndarray:
        queries = np.asarray(X, dtype=np.float32)
        query_norms = np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)
        similarities = (queries @ self.samples_.T) / (query_norms * self.sample_norms_[None, :])
        class_scores = np.zeros((len(queries), len(self.classes_)), dtype=np.float32)
        for class_index, class_label in enumerate(self.classes_):
            class_scores[:, class_index] = np.maximum(
                np.max(similarities[:, self.labels_ == class_label], axis=1),
                0.0,
            )
        return class_scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_similarity(X)
        return self.classes_[np.argmax(scores, axis=1)]


def normalize_landmarks_63(landmarks: Union[List, np.ndarray]) -> np.ndarray:
    """Normalize 21x3 hand landmarks: wrist at origin, scaled by palm distance."""
    P = np.array(landmarks, dtype=np.float32).reshape(21, 3)
    P = P - P[0]
    palm_dist = np.linalg.norm(P[9])
    if palm_dist > 1e-6:
        P = P / palm_dist
    return P.flatten()


def _load_training_rows(
    data_source: Union[str, Path, List[Dict[str, Any]]],
    target_frames: int = 30,
) -> Tuple[np.ndarray, np.ndarray, List[str], str]:
    """
    Load landmark dataset from JSON, CSV, NPZ, or in-memory list.

    Expected JSON structures:
      [
        {"label": "أ", "landmarks": [x0, y0, z0, ..., x20, y20, z20]},
        {"label": "أ", "sequence": [[...75x3...], ...]},
        ...
      ]
    """
    X_list: List[np.ndarray] = []
    y_raw: List[str] = []
    feature_modes = set()

    if isinstance(data_source, (str, Path)):
        p = Path(data_source)
        if not p.exists():
            raise FileNotFoundError(f"Training data file not found: {data_source}")

        if p.is_dir():
            raise ValueError("Directory training data must be loaded through the evaluation API.")
        if p.suffix.lower() == ".json":
            with open(p, "r", encoding="utf-8") as f:
                items = json.load(f)
        elif p.suffix.lower() == ".npz":
            with np.load(str(p), allow_pickle=False) as data:
                if {"sequences", "labels"}.issubset(data.files):
                    items = [
                        {"label": str(label), "sequence": sequence}
                        for label, sequence in zip(data["labels"], data["sequences"])
                    ]
                elif {"X", "y"}.issubset(data.files):
                    X = np.asarray(data["X"], dtype=np.float32)
                    y_raw_np = np.asarray(data["y"]).astype(str)
                    labels = sorted(set(y_raw_np.tolist()))
                    label_to_id = {label: index for index, label in enumerate(labels)}
                    y = np.asarray([label_to_id[label] for label in y_raw_np], dtype=np.int32)
                    mode = (
                        "temporal_landmark_sequence_v1"
                        if X.shape[1] == target_frames * 75 * 3
                        else "mode2_hand_63_wrist_palm"
                    )
                    if X.ndim != 2 or not np.isfinite(X).all():
                        raise ValueError("NPZ feature matrix must be finite and two-dimensional.")
                    return X, y, labels, mode
                else:
                    raise ValueError("NPZ must contain either X/y or sequences/labels arrays.")
        else:
            raise ValueError(f"Unsupported data file extension: {p.suffix}. Supported: .json, .npz")
    elif isinstance(data_source, list):
        items = data_source
    else:
        raise ValueError("Invalid data source type.")

    for item in items:
        lbl = str(item.get("label", ""))
        sequence = item.get("sequence")
        if sequence is not None:
            from backend.learning.prototype_learner import fit_landmark_sequence, sequence_to_temporal_features

            resized = fit_landmark_sequence(np.asarray(sequence, dtype=np.float32), target_frames)
            vector = sequence_to_temporal_features(resized)
            X_list.append(vector)
            y_raw.append(lbl)
            feature_modes.add("temporal_landmark_sequence_v1")
            continue
        lms = item.get("landmarks", None)
        if lms is not None and len(lms) >= 63:
            norm_vec = normalize_landmarks_63(lms[:63])
            X_list.append(norm_vec)
            y_raw.append(lbl)
            feature_modes.add("mode2_hand_63_wrist_palm")

    if not X_list:
        raise ValueError("No valid landmark or temporal-sequence samples found in dataset.")
    if len(feature_modes) != 1:
        raise ValueError("Training data cannot mix individual-frame and temporal-sequence features.")

    unique_labels = sorted(list(set(y_raw)))
    label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
    y_ids = np.array([label_to_id[lbl] for lbl in y_raw], dtype=np.int32)
    X = np.array(X_list, dtype=np.float32)

    return X, y_ids, unique_labels, feature_modes.pop()


def load_training_data(
    data_source: Union[str, Path, List[Dict[str, Any]]],
    target_frames: int = 30,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X, y, labels, _ = _load_training_rows(data_source, target_frames=target_frames)
    return X, y, labels


def train_joblib_classifier(
    data_source: Union[str, Path, List[Dict[str, Any]]],
    output_dir: Union[str, Path],
    model_name: str = "custom_joblib_model",
    classifier_type: str = "rf",
    test_size: float = 0.2,
    random_state: int = 42,
    n_neighbors: int = 5,
    svm_c: float = 10.0,
    svm_kernel: str = "rbf",
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    mlp_hidden: tuple = (128, 64),
    mlp_max_iter: int = 300,
    target_frames: int = 30,
    display_name: Optional[str] = None,
    confidence_threshold: float = 0.05,
) -> Dict[str, Any]:
    """
    Train a Scikit-Learn classifier on landmark data and save artifacts.

    Supported classifier_type:
      - 'rf' / 'random_forest': RandomForestClassifier
      - 'svm': Support Vector Classifier (RBF kernel, probabilistic)
      - 'mlp': Multi-Layer Perceptron (128x64)
      - 'knn': K-Nearest Neighbors
      - 'decision_tree': DecisionTreeClassifier
      - 'similarity': nearest-example cosine similarity
    """
    out_p = Path(output_dir)
    if not 1 <= target_frames <= 30:
        raise ValueError("Temporal classifier windows must use between 1 and 30 frames.")
    X, y, labels, feature_mode = _load_training_rows(data_source, target_frames=target_frames)
    if len(X) < 2:
        if not (classifier_type.lower() == "similarity" and len(labels) == 1):
            raise ValueError("At least two labeled samples are required for classifier training.")

    clf_type_lower = classifier_type.lower()
    if len(labels) < 2 and clf_type_lower != "similarity":
        raise ValueError("At least two labeled classes are required for supervised classification.")
    parameters: Dict[str, Any]
    if clf_type_lower in ("rf", "random_forest"):
        clf_type_lower = "rf"
        parameters = {
            "n_estimators": int(n_estimators),
            "max_depth": max_depth,
            "random_state": random_state,
            "n_jobs": -1,
        }
        classifier = RandomForestClassifier(**parameters)
    elif clf_type_lower == "svm":
        parameters = {
            "C": float(svm_c),
            "kernel": svm_kernel,
            "probability": True,
            "random_state": random_state,
        }
        classifier = SVC(**parameters)
    elif clf_type_lower == "mlp":
        parameters = {
            "hidden_layer_sizes": tuple(mlp_hidden),
            "max_iter": int(mlp_max_iter),
            "random_state": random_state,
            "early_stopping": False,
        }
        classifier = MLPClassifier(**parameters)
    elif clf_type_lower == "knn":
        usable_neighbors = len(X) - len(labels) if min(np.bincount(y)) >= 2 else len(X)
        parameters = {
            "n_neighbors": min(max(1, int(n_neighbors)), max(1, usable_neighbors)),
            "weights": "distance",
            "metric": "minkowski",
        }
        classifier = KNeighborsClassifier(**parameters)
    elif clf_type_lower in ("decision_tree", "dt"):
        clf_type_lower = "decision_tree"
        parameters = {
            "max_depth": max_depth,
            "min_samples_leaf": int(min_samples_leaf),
            "random_state": random_state,
        }
        classifier = DecisionTreeClassifier(**parameters)
    elif clf_type_lower == "similarity":
        parameters = {"metric": "cosine", "comparison": "nearest_saved_example"}
        classifier = SequenceSimilarityClassifier()
    else:
        raise ValueError(
            f"Unknown classifier type: {classifier_type}. Options: "
            "'knn', 'svm', 'mlp', 'similarity', 'decision_tree'."
        )

    steps = []
    if clf_type_lower in {"knn", "svm", "mlp"}:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    classifier_pipeline = classifier if clf_type_lower == "similarity" else Pipeline(steps)

    class_counts = np.bincount(y)
    min_class_count = int(class_counts.min())
    if min_class_count >= 2:
        folds = min(5, min_class_count)
        cross_validation = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        test_acc: Optional[float] = float(
            cross_val_score(classifier_pipeline, X, y, cv=cross_validation, scoring="accuracy").mean()
        )
        evaluation_method = f"{folds}-fold stratified cross-validation"
    else:
        test_acc = None
        evaluation_method = "unavailable: each class needs at least two videos for held-out evaluation"

    clf = classifier_pipeline.fit(X, y)
    train_acc = float(accuracy_score(y, clf.predict(X)))

    if feature_mode == "temporal_landmark_sequence_v1":
        preprocessing = {
            "input": f"{target_frames} ordered frames at 15 FPS from a {target_frames / 15.0:.3f}-second centered window",
            "landmarks": "33 pose + 21 left-hand + 21 right-hand landmarks, xyz",
            "extractor": "MediaPipe persistent VIDEO-mode tracker in training and live streams",
            "normalization": "per-frame shoulder midpoint and shoulder-width normalization; frame-center fallback",
            "features": f"all {target_frames} normalized landmark frames in temporal order; no temporal averaging",
            "feature_dimension": int(X.shape[1]),
            "feature_order": "frame-major, landmark-major, xyz",
            "window_frames": target_frames,
            "window_seconds": round(target_frames / 15.0, 3),
            "sampling_fps": 15,
        }
    else:
        preprocessing = {
            "landmarks": "21x3 hand landmarks",
            "normalization": "wrist_origin_then_palm_index9_scale",
            "feature_dimension": int(X.shape[1]),
            "feature_order": "21 landmarks x (x,y,z), wrist-relative",
        }

    out_p.mkdir(parents=True, exist_ok=True)
    from training.core.landmark_features import save_model_metadata
    save_model_metadata(out_p, {
        "model_id": model_name,
        "display_name": display_name or model_name,
        "model_family": "custom_video_classifier",
        "classifier_type": clf_type_lower,
        "confidence_threshold": float(confidence_threshold),
        "feature_mode": feature_mode,
        "preprocessing": preprocessing,
        "algorithm_parameters": parameters,
        "num_classes": len(labels),
        "classes": labels,
        "training_samples": int(len(X)),
        "train_acc": train_acc,
        "test_acc": test_acc,
        "test_accuracy": test_acc,
        "evaluation_method": evaluation_method,
    })

    # Save artifacts
    model_file = out_p / "model.joblib"
    labels_file = out_p / "labels.json"
    joblib.dump(clf, str(model_file))

    with open(labels_file, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    if feature_mode == "temporal_landmark_sequence_v1":
        feature_dimension = target_frames * 75 * 3
        input_spec_code = (
            f'return ModelInputSpec(input_type="landmark_window", min_frames={target_frames}, '
            f'target_frames={target_frames}, extra_dims={{"features": {feature_dimension}}})'
        )
        feature_extraction_code = f'''            window = model_input.get("window") if isinstance(model_input, dict) else model_input
            if not isinstance(window, (list, tuple)) or len(window) < {target_frames}:
                return Prediction.not_detected(self.MODEL_ID, ts)
            from backend.learning.prototype_learner import (
                extract_landmarks_sequence_representation,
                sequence_to_temporal_features,
            )
            representation = extract_landmarks_sequence_representation(list(window), target_frames={target_frames})
            sequence = np.asarray(representation["sequence"], dtype=np.float32)
            if not np.any(np.abs(sequence) > 1e-6):
                return Prediction.not_detected(self.MODEL_ID, ts)
            feat = sequence_to_temporal_features(sequence).reshape(1, -1)
'''
    else:
        input_spec_code = (
            'return ModelInputSpec(input_type="individual_frame", min_frames=1, '
            'target_frames=1, extra_dims={"features": 63})'
        )
        feature_extraction_code = '''            hand = getattr(model_input, "right_hand", None)
            if hand is None:
                hand = getattr(model_input, "left_hand", None)
            if hand is None and hasattr(model_input, "hands") and model_input.hands:
                hand = model_input.hands[0].get("landmarks")
            if hand is None:
                return Prediction.not_detected(self.MODEL_ID, ts)
            P = np.asarray(hand, dtype=np.float32).reshape(21, 3)
            P = P - P[0]
            palm_dist = np.linalg.norm(P[9])
            if palm_dist > 1e-6:
                P = P / palm_dist
            feat = P.flatten().reshape(1, -1)
'''

    # Generate model.py adapter
    adapter_code = f'''"""
Auto-generated RecognitionModel adapter for {model_name}.
"""
import time
import json
import joblib
import numpy as np
from pathlib import Path
from typing import Any, Optional, Dict
from backend.registry.interface import RecognitionModel, Prediction, ModelInputSpec
from backend.registry.interface import top_candidates_from_scores

CURRENT_DIR = Path(__file__).parent
MODEL_FILE = CURRENT_DIR / "model.joblib"
LABELS_FILE = CURRENT_DIR / "labels.json"

class CustomSignModel(RecognitionModel):
    MODEL_ID = "{model_name}"

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.threshold: float = float(self.config.get("threshold", 0.05))
        self._clf = joblib.load(str(MODEL_FILE))
        with open(LABELS_FILE, "r", encoding="utf-8") as f:
            self._labels = json.load(f)

    @property
    def model_id(self) -> str:
        return self.MODEL_ID

    @property
    def input_spec(self) -> ModelInputSpec:
        {input_spec_code}

    def predict(self, model_input: Any) -> Prediction:
        ts = time.time()
        try:
            if model_input is None:
                return Prediction.not_detected(self.MODEL_ID, ts)
            
{feature_extraction_code.rstrip()}
            if hasattr(self._clf, "predict_similarity"):
                scores = self._clf.predict_similarity(feat)[0]
                idx = int(np.argmax(scores))
                conf = float(scores[idx])
                top_candidates = top_candidates_from_scores(self._labels, scores)
            elif hasattr(self._clf, "predict_proba"):
                probs = self._clf.predict_proba(feat)[0]
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                top_candidates = top_candidates_from_scores(self._labels, probs)
            else:
                idx = int(self._clf.predict(feat)[0])
                conf = 0.85
                top_candidates = [
                    {{"label": self._labels[idx] if idx < len(self._labels) else f"Class_{{idx}}",
                      "confidence": conf, "rank": 1}}
                ]
            
            if conf < self.threshold:
                return Prediction.not_detected(
                    self.MODEL_ID, ts,
                    top_candidate=self._labels[idx] if idx < len(self._labels) else f"Class_{{idx}}",
                    raw_confidence=conf,
                    top_candidates=top_candidates,
                )
            
            label = self._labels[idx] if idx < len(self._labels) else f"Class_{{idx}}"
            return Prediction.detected(
                self.MODEL_ID, label, conf, ts,
                top_candidates=top_candidates,
            )
        except Exception as e:
            return Prediction.error(self.MODEL_ID, str(e), ts)
'''
    with open(out_p / "model.py", "w", encoding="utf-8") as f:
        f.write(adapter_code)

    return {
        "status": "SUCCESS",
        "model_name": model_name,
        "classifier_type": clf_type_lower,
        "total_samples": len(X),
        "train_samples": len(X),
        "test_samples": len(X) if test_acc is not None else 0,
        "test_accuracy": round(test_acc, 4) if test_acc is not None else None,
        "train_accuracy": round(train_acc, 4),
        "evaluation_method": evaluation_method,
        "input_type": "landmark_window" if feature_mode == "temporal_landmark_sequence_v1" else "individual_frame",
        "target_frames": target_frames if feature_mode == "temporal_landmark_sequence_v1" else 1,
        "feature_mode": feature_mode,
        "num_classes": len(labels),
        "classes": labels,
        "model_path": str(model_file),
        "output_directory": str(out_p),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Joblib Sign Recognition Model from Landmark Data")
    parser.add_argument("--data", required=True, help="Path to JSON or NPZ dataset")
    parser.add_argument("--out", required=True, help="Directory to save model artifacts")
    parser.add_argument("--name", default="custom_joblib_model", help="Unique model identifier")
    parser.add_argument("--type", default="rf", choices=["rf", "svm", "mlp", "knn"], help="Classifier architecture")
    args = parser.parse_args()

    res = train_joblib_classifier(
        data_source=args.data,
        output_dir=args.out,
        model_name=args.name,
        classifier_type=args.type,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
