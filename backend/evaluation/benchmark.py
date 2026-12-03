"""
Model Benchmark & Evaluation Engine.

Allows running labeled test datasets against any registered model through the backend.
Supports:
  1. Image dataset directory: <dataset_path>/<class_name>/<image_file>
  2. Video dataset directory: <dataset_path>/<class_name>/<video_file>
  3. Landmark JSON dataset: [{"label": "...", "landmarks": [...]}, ...]
  4. Feature NPZ dataset: X: (N, ...), y: (N,) labels
"""
import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from backend.media.video_decoder import decode_video_file
from backend.media.landmark_extractor import LandmarkResult
from backend.processing.graph import ProcessingGraph
from backend.registry.interface import PredictionStatus

logger = logging.getLogger(__name__)


def _load_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


class DatasetLoader:
    """Discovers and yields labeled samples from various storage formats."""

    @staticmethod
    def load_from_directory(dir_path: Union[str, Path], max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        dir_p = Path(dir_path)
        if not dir_p.is_dir():
            raise ValueError(f"Path is not a valid directory: {dir_path}")

        samples = []
        # Class subdirectories
        subdirs = [d for d in dir_p.iterdir() if d.is_dir()]
        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        vid_exts = {".mp4", ".avi", ".webm", ".mov", ".mkv"}

        for class_dir in subdirs:
            label = class_dir.name
            for file_p in class_dir.iterdir():
                if file_p.is_file():
                    ext = file_p.suffix.lower()
                    if ext in img_exts:
                        samples.append({"type": "image", "path": str(file_p), "label": label})
                    elif ext in vid_exts:
                        samples.append({"type": "video", "path": str(file_p), "label": label})
                if max_samples and len(samples) >= max_samples:
                    return samples
        return samples

    @staticmethod
    def load_from_json(json_path: Union[str, Path], max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Dataset JSON must contain a list of items.")
        if max_samples:
            return data[:max_samples]
        return data


def run_benchmark(
    model_id: str,
    dataset: List[Dict[str, Any]],
    model_instance: Any,
    model_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate a model instance against a labeled dataset.

    Returns:
        Structured evaluation metrics dict with accuracy, precision, recall, F1,
        per-class metrics, confusion matrix, and average latency.
    """
    graph = ProcessingGraph(model_cfg, model_instance=model_instance)

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies: List[float] = []
    errors: List[str] = []

    for item in dataset:
        target_label = str(item.get("label", ""))
        item_type = item.get("type", "image")

        try:
            t0 = time.perf_counter()
            pred_label = None

            if "landmarks" in item:
                # Direct landmark evaluation
                lm_data = item["landmarks"]
                if isinstance(lm_data, dict):
                    lr = LandmarkResult(detected=True, hands=[lm_data])
                elif isinstance(lm_data, list):
                    lr = LandmarkResult(
                        detected=True,
                        right_hand=np.array(lm_data, dtype=np.float32).reshape(21, 3) if len(lm_data) == 63 or (len(lm_data) == 21 and len(lm_data[0]) == 3) else None
                    )
                else:
                    lr = LandmarkResult(detected=False)

                # Feed through graph or predict directly
                if graph.input_type in ("video_window", "frame_sequence", "original_video"):
                    logger.warning(
                        f"Skipping landmark-only sample '{target_label}' for video model '{model_id}'."
                    )
                    continue
                model_inp = lr
                pred = model_instance.predict(model_inp if model_inp is not None else lr)
                if pred.status == PredictionStatus.DETECTED and pred.label:
                    pred_label = pred.label

            elif item_type == "image":
                img_arr = _load_image(item["path"])
                graph.reset()
                model_inp = graph.process_frame(img_arr)
                if model_inp is None:
                    # Flush if needed
                    model_inp = graph.flush()
                if model_inp is not None:
                    pred = model_instance.predict(model_inp)
                    if pred.status == PredictionStatus.DETECTED and pred.label:
                        pred_label = pred.label

            elif item_type == "video":
                frames = decode_video_file(item["path"], max_dimension=640)
                graph.reset()
                preds = []
                for f in frames:
                    model_inp = graph.process_frame(f.data, timestamp_s=f.timestamp_s)
                    if model_inp is not None:
                        p = model_instance.predict(model_inp)
                        if p.status == PredictionStatus.DETECTED and p.label:
                            preds.append(p.label)
                if not preds:
                    flushed = graph.flush()
                    if flushed is not None:
                        p = model_instance.predict(flushed)
                        if p.status == PredictionStatus.DETECTED and p.label:
                            preds.append(p.label)
                if preds:
                    # Majority vote or last prediction
                    pred_label = max(set(preds), key=preds.count)

            lat = (time.perf_counter() - t0) * 1000.0  # ms
            latencies.append(lat)

            y_true.append(target_label)
            y_pred.append(pred_label if pred_label is not None else "__NO_DETECTION__")

        except Exception as e:
            errors.append(f"Sample error on '{item.get('path', item.get('label'))}': {e}")
            y_true.append(target_label)
            y_pred.append("__ERROR__")

    total = len(y_true)
    if total == 0:
        return {"error": "Empty dataset evaluated.", "total_samples": 0}

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / total

    unique_classes = sorted(list(set(y_true)))
    per_class: Dict[str, Dict[str, Any]] = {}

    for c in unique_classes:
        c_total = sum(1 for yt in y_true if yt == c)
        c_correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        per_class[c] = {
            "total": c_total,
            "correct": c_correct,
            "accuracy": round(c_correct / c_total, 4) if c_total > 0 else 0.0,
        }

    # Precision, recall, f1
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    avg_lat = float(np.mean(latencies)) if latencies else 0.0

    return {
        "model_id": model_id,
        "total_samples": total,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "avg_latency_ms": round(avg_lat, 2),
        "per_class": per_class,
        "errors_count": len(errors),
        "errors_sample": errors[:5],
    }
