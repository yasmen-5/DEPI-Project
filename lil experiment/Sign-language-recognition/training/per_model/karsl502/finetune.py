"""Train a small supervised output adapter over the frozen KArSL-502 ONNX model."""

import json
import random
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as functional

from backend.media.karsl_preprocessing import KArSLFeatureExtractor, build_model_input

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models" / "karsl502"
WEIGHTS_DIR = MODEL_DIR / "weights"
BASE_MODEL_PATH = WEIGHTS_DIR / "karsl502.onnx"
SIGNS_PATH = WEIGHTS_DIR / "signs.json"
ADAPTER_PATH = WEIGHTS_DIR / "karsl502_adapter.json"
ASSETS_DIR = MODEL_DIR / "assets"


def _normalize_label(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _resolve_class_dirs(data_dir: Path, signs: Sequence[Dict]) -> List[Tuple[int, List[Path]]]:
    labels: Dict[str, int] = {}
    for sign in signs:
        for value in (sign["id"], sign["ar"], sign["label"], sign["en"], *sign.get("aliases", [])):
            labels[_normalize_label(str(value))] = int(sign["id"])

    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    resolved: List[Tuple[int, List[Path]]] = []
    seen_ids = set()
    for class_dir in class_dirs:
        normalized = _normalize_label(class_dir.name)
        if normalized not in labels:
            raise ValueError(
                f"Unknown KArSL class folder '{class_dir.name}'. Use a model ID, Arabic/English "
                "label, or an alias from models/karsl502/weights/signs.json."
            )
        class_id = labels[normalized]
        if class_id in seen_ids:
            raise ValueError(f"Multiple folders map to KArSL model ID {class_id}.")
        videos = sorted(class_dir.glob("*.mp4"))
        if len(videos) < 2:
            raise ValueError(
                f"Class '{class_dir.name}' needs at least two .mp4 files for a train/validation split."
            )
        seen_ids.add(class_id)
        resolved.append((class_id, videos))

    if len(resolved) < 2:
        raise ValueError("KArSL adapter training requires at least two sign classes.")
    return resolved


def _load_video_logits(
    path: Path,
    extractor: KArSLFeatureExtractor,
    session: ort.InferenceSession,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open training video: {path}")

    features = []
    found_hand = False
    try:
        while True:
            ok, bgr_frame = capture.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            raw = extractor.extract(rgb_frame)
            found_hand = found_hand or bool(raw["hands"])
            features.append(extractor.features(raw))
    finally:
        capture.release()

    if not features:
        raise ValueError(f"Training video contains no decodable frames: {path}")
    if not found_hand:
        raise ValueError(f"No hand landmarks were found in training video: {path}")

    model_input = build_model_input(np.stack(features, axis=0))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return np.asarray(session.run([output_name], {input_name: model_input})[0][0], dtype=np.float32)


def _apply_adapter(
    logits: np.ndarray,
    class_ids: Sequence[int],
    scale: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    adjusted = logits.copy()
    adjusted[:, class_ids] = logits[:, class_ids] * scale + bias
    return adjusted


def _accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == targets))


def finetune_karsl502(
    dataset_dir: Path,
    quick_run: bool = False,
    seed: int = 42,
    warnings_acknowledged: bool = False,
) -> Dict:
    if not warnings_acknowledged:
        raise ValueError("All three KArSL fine-tuning warnings must be acknowledged first.")
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise ValueError(f"KArSL training directory not found: {dataset_dir}")

    signs = json.loads(SIGNS_PATH.read_text(encoding="utf-8"))
    class_dirs = _resolve_class_dirs(dataset_dir, signs)
    session = ort.InferenceSession(str(BASE_MODEL_PATH), providers=["CPUExecutionProvider"])
    extractor = KArSLFeatureExtractor(ASSETS_DIR, num_hands=1)

    logits: List[np.ndarray] = []
    targets: List[int] = []
    train_indices: List[int] = []
    validation_indices: List[int] = []
    video_counts = {}
    rng = random.Random(seed)
    index = 0
    try:
        for class_id, videos in class_dirs:
            ordered_videos = list(videos)
            rng.shuffle(ordered_videos)
            train_count = max(1, min(len(ordered_videos) - 1, int(len(ordered_videos) * 0.8)))
            video_counts[str(class_id)] = len(ordered_videos)
            for position, video_path in enumerate(ordered_videos):
                print(f"[karsl502] Extracting class {class_id}: {video_path.name}")
                logits.append(_load_video_logits(video_path, extractor, session))
                targets.append(class_id)
                if position < train_count:
                    train_indices.append(index)
                else:
                    validation_indices.append(index)
                index += 1
    finally:
        extractor.close()

    x = np.stack(logits).astype(np.float32)
    y = np.asarray(targets, dtype=np.int64)
    train_idx = np.asarray(train_indices, dtype=np.int64)
    validation_idx = np.asarray(validation_indices, dtype=np.int64)
    class_ids = sorted({int(target) for target in y})
    base_accuracy = _accuracy(x[validation_idx], y[validation_idx])

    torch.manual_seed(seed)
    x_train = torch.from_numpy(x[train_idx])
    y_train = torch.from_numpy(y[train_idx])
    x_validation = torch.from_numpy(x[validation_idx])
    y_validation = torch.from_numpy(y[validation_idx])
    selected_ids = torch.tensor(class_ids, dtype=torch.long)
    scale = torch.nn.Parameter(torch.ones(len(class_ids), dtype=torch.float32))
    bias = torch.nn.Parameter(torch.zeros(len(class_ids), dtype=torch.float32))
    optimizer = torch.optim.Adam([scale, bias], lr=0.01)
    epochs = 3 if quick_run else 30
    best_accuracy = -1.0
    best_loss = float("inf")
    best_scale = scale.detach().numpy().copy()
    best_bias = bias.detach().numpy().copy()

    for _epoch in range(epochs):
        optimizer.zero_grad()
        adjusted = x_train.clone()
        adjusted[:, selected_ids] = x_train[:, selected_ids] * scale + bias
        loss = functional.cross_entropy(adjusted, y_train)
        loss = loss + 1e-3 * ((scale - 1).square().mean() + bias.square().mean())
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            validation_adjusted = x_validation.clone()
            validation_adjusted[:, selected_ids] = (
                x_validation[:, selected_ids] * scale + bias
            )
            validation_loss = float(functional.cross_entropy(validation_adjusted, y_validation))
            validation_accuracy = float(
                (validation_adjusted.argmax(dim=1) == y_validation).float().mean()
            )

        if validation_accuracy > best_accuracy or (
            validation_accuracy == best_accuracy and validation_loss < best_loss
        ):
            best_accuracy = validation_accuracy
            best_loss = validation_loss
            best_scale = scale.detach().numpy().copy()
            best_bias = bias.detach().numpy().copy()

    adjusted_validation = _apply_adapter(x[validation_idx], np.asarray(class_ids), best_scale, best_bias)
    adapter = {
        "format_version": 1,
        "training_method": "frozen_karsl_logits_affine_adapter",
        "base_model_sha256": _sha256(BASE_MODEL_PATH),
        "class_ids": class_ids,
        "scale": [float(value) for value in np.ones(len(signs), dtype=np.float32)],
        "bias": [float(value) for value in np.zeros(len(signs), dtype=np.float32)],
        "seed": seed,
        "epochs": epochs,
        "validation_accuracy_before": base_accuracy,
        "validation_accuracy_after": _accuracy(adjusted_validation, y[validation_idx]),
        "video_counts": video_counts,
    }
    for offset, class_id in enumerate(class_ids):
        adapter["scale"][class_id] = float(best_scale[offset])
        adapter["bias"][class_id] = float(best_bias[offset])

    if ADAPTER_PATH.exists():
        backup = ADAPTER_PATH.with_name(
            f"karsl502_adapter.{time.strftime('%Y%m%d-%H%M%S')}.bak.json"
        )
        shutil.copy2(ADAPTER_PATH, backup)
        print(f"[karsl502] Existing adapter backed up to {backup}")

    temporary_path = ADAPTER_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(adapter, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(ADAPTER_PATH)
    return {
        "status": "COMPLETED",
        "checkpoint_path": str(ADAPTER_PATH),
        "best_val_acc": adapter["validation_accuracy_after"],
        "baseline_val_acc": base_accuracy,
        "trained_class_count": len(class_ids),
        "training_method": adapter["training_method"],
    }


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
