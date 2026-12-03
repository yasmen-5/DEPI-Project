"""
MediaPipe Holistic Signer Framing & Camera Standardization.

Measures the signer's empirical bounding box from the training videos using
MediaPipe Holistic (`backend.media.landmark_extractor.extract_landmarks`),
caches the measured profile to `data/cache/signer_framing_profile.json` so
subsequent runs reuse the exact same measurements without recomputing, and
provides a shared crop-and-resize transform for both training and live/upload
inference.

No hardcoded framing constants are assumed: the fallback framing box and
target aspect/padding are derived directly from the cached dataset measurements.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from backend.config.storage import DATASETS_ROOT, CACHE_ROOT
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.media.landmark_extractor import LandmarkResult, extract_landmarks

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = CACHE_ROOT / "signer_framing_profile.json"
DEFAULT_DATASET_DIR = DATASETS_ROOT
UPPER_BODY_POSE_INDICES = list(range(25))  # 0..24 upper body + hips


def extract_framing_box_from_lr(lr: LandmarkResult) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute normalized [x_min, y_min, x_max, y_max] in [0, 1] covering detected
    upper-body pose (0..24), left hand, and right hand landmarks.
    Returns None if no relevant landmarks are detected.
    """
    pts: List[np.ndarray] = []

    pose = getattr(lr, "pose", None)
    if pose is not None:
        p = np.asarray(pose, dtype=np.float32)
        valid_idx = [i for i in UPPER_BODY_POSE_INDICES if i < len(p)]
        if valid_idx:
            sub = p[valid_idx, :2]
            mask = np.any(np.abs(sub) > 1e-6, axis=1)
            if mask.any():
                pts.append(sub[mask])

    for attr in ("left_hand", "right_hand"):
        h = getattr(lr, attr, None)
        if h is not None:
            arr = np.asarray(h, dtype=np.float32)[:, :2]
            mask = np.any(np.abs(arr) > 1e-6, axis=1)
            if mask.any():
                pts.append(arr[mask])

    if not pts:
        return None

    all_xy = np.concatenate(pts, axis=0)
    x_min = float(np.clip(all_xy[:, 0].min(), 0.0, 1.0))
    y_min = float(np.clip(all_xy[:, 1].min(), 0.0, 1.0))
    x_max = float(np.clip(all_xy[:, 0].max(), 0.0, 1.0))
    y_max = float(np.clip(all_xy[:, 1].max(), 0.0, 1.0))
    if (x_max - x_min) < 1e-4 or (y_max - y_min) < 1e-4:
        return None
    return (x_min, y_min, x_max, y_max)


def _to_square_box(
    box: Tuple[float, float, float, float],
    margin_ratio: float,
) -> Tuple[float, float, float, float]:
    """Expand a normalized box to a square centered on (cx, cy) with margin_ratio."""
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    span = max(x2 - x1, y2 - y1) * margin_ratio
    half = 0.5 * span
    return (
        max(0.0, cx - half),
        max(0.0, cy - half),
        min(1.0, cx + half),
        min(1.0, cy + half),
    )


def _profile_cache_path(dataset_dir: Path, profile_path: Optional[Path] = None) -> Path:
    if profile_path is not None:
        return profile_path
    resolved_dataset_dir = dataset_dir.resolve()
    if resolved_dataset_dir == DEFAULT_DATASET_DIR.resolve():
        return DEFAULT_PROFILE_PATH

    root_hash = hashlib.sha256(
        str(resolved_dataset_dir).casefold().encode("utf-8")
    ).hexdigest()[:12]
    return DEFAULT_PROFILE_PATH.with_name(
        f"{DEFAULT_PROFILE_PATH.stem}_{root_hash}{DEFAULT_PROFILE_PATH.suffix}"
    )


def get_or_build_signer_profile(
    dataset_dir: Path = DATASETS_ROOT,
    profile_path: Optional[Path] = None,
    samples_per_video: int = 5,
    max_videos: int = 60,
) -> Optional[Dict[str, Any]]:
    """
    Load cached signer framing profile from `profile_path`, or measure it once
    from `dataset_dir` using MediaPipe Holistic and save it for all future runs.
    """
    profile_path = _profile_cache_path(dataset_dir, profile_path)
    if profile_path.exists():
        try:
            with open(profile_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read {profile_path}: {e}")

    if not dataset_dir.exists():
        return None

    video_paths = sorted(dataset_dir.rglob("*.mp4"))
    if not video_paths:
        return None

    # Evenly stride across videos if corpus is large
    if len(video_paths) > max_videos:
        idx = np.linspace(0, len(video_paths) - 1, max_videos).round().astype(int)
        video_paths = [video_paths[i] for i in idx]

    boxes: List[Tuple[float, float, float, float]] = []
    for vp in video_paths:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        frame_indices = np.linspace(0, total - 1, min(samples_per_video, total)).round().astype(int)
        for fi in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ret, bgr = cap.read()
            if not ret or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lr = extract_landmarks(rgb)
            box = extract_framing_box_from_lr(lr)
            if box is not None:
                boxes.append(box)
        cap.release()

    if not boxes:
        return None

    arr = np.array(boxes, dtype=np.float32)  # [N, 4]
    widths = arr[:, 2] - arr[:, 0]
    heights = arr[:, 3] - arr[:, 1]
    cxs = 0.5 * (arr[:, 0] + arr[:, 2])
    cys = 0.5 * (arr[:, 1] + arr[:, 3])

    # Derive margin directly from observed 95th-percentile vs median span ratio
    spans = np.maximum(widths, heights)
    med_span = float(np.median(spans))
    p95_span = float(np.percentile(spans, 95))
    derived_margin = float(np.clip(p95_span / max(med_span, 1e-4), 1.15, 1.5))

    profile = {
        "num_frames_measured": int(len(boxes)),
        "median_box": [
            float(np.median(arr[:, 0])),
            float(np.median(arr[:, 1])),
            float(np.median(arr[:, 2])),
            float(np.median(arr[:, 3])),
        ],
        "median_center": [float(np.median(cxs)), float(np.median(cys))],
        "median_span": med_span,
        "derived_margin_ratio": derived_margin,
    }

    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    logger.info(f"Saved empirical signer framing profile ({len(boxes)} frames) -> {profile_path}")
    return profile


def crop_frame_to_box(
    rgb_frame: np.ndarray,
    box_norm: Tuple[float, float, float, float],
) -> np.ndarray:
    """
    Crop `rgb_frame` [H, W, 3] to `box_norm` (x1, y1, x2, y2) and resize back
    to the frame's original (W, H) so downstream models receive standard dimensions.
    """
    h, w = rgb_frame.shape[:2]
    x1 = max(0, int(round(box_norm[0] * w)))
    y1 = max(0, int(round(box_norm[1] * h)))
    x2 = min(w, int(round(box_norm[2] * w)))
    y2 = min(h, int(round(box_norm[3] * h)))

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return rgb_frame

    cropped = rgb_frame[y1:y2, x1:x2]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_AREA)


def standardize_clip_framing(
    frames_rgb: List[np.ndarray],
    profile: Optional[Dict[str, Any]] = None,
    sample_count: int = 5,
) -> List[np.ndarray]:
    """
    Standardize a clip of RGB frames to the signer's MediaPipe Holistic bounding box
    (or cached dataset profile fallback if no landmarks are detected).
    Uses a single stable clip-level box to prevent frame-to-frame crop jitter.
    """
    if not frames_rgb:
        return frames_rgb

    if profile is None and DEFAULT_PROFILE_PATH.exists():
        try:
            with open(DEFAULT_PROFILE_PATH, "r", encoding="utf-8") as f:
                profile = json.load(f)
        except Exception:
            profile = None

    margin = float(profile.get("derived_margin_ratio", 1.25)) if profile else 1.25

    idx = np.linspace(0, len(frames_rgb) - 1, min(sample_count, len(frames_rgb))).round().astype(int)
    detected_boxes: List[Tuple[float, float, float, float]] = []
    for i in idx:
        lr = extract_landmarks(frames_rgb[int(i)])
        b = extract_framing_box_from_lr(lr)
        if b is not None:
            detected_boxes.append(b)

    if detected_boxes:
        arr = np.array(detected_boxes, dtype=np.float32)
        union_box = (
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 2].max()),
            float(arr[:, 3].max()),
        )
        sq_box = _to_square_box(union_box, margin_ratio=margin)
    elif profile and "median_box" in profile:
        mb = tuple(float(v) for v in profile["median_box"])
        sq_box = _to_square_box((mb[0], mb[1], mb[2], mb[3]), margin_ratio=margin)
    else:
        return frames_rgb

    return [crop_frame_to_box(f, sq_box) for f in frames_rgb]
