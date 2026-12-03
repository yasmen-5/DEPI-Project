"""
Shared dataset integrity, video decoding, and stratified video-level splitting.

Used across all training scripts so that:
  - Corrupt videos are detected and explicitly reported (never silently ignored).
  - Train/validation splits are strictly at the video level (no window leakage).
  - Every class is represented in both train and validation splits where possible.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from backend.media.video_decoder import resize_rgb_max_dimension

logger = logging.getLogger(__name__)


def check_video_readable(video_path: Path) -> bool:
    """Return True if video_path is non-empty and decodable by OpenCV."""
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count > 0


def build_video_split(
    dataset_dir: Path,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """
    Build a deterministic, stratified, video-level train/validation split.

    Returns:
        train_items: list of {"path": Path, "label": str, "label_idx": int}
        val_items:   list of {"path": Path, "label": str, "label_idx": int}
        class_names: sorted list of class names
        corrupt_videos: list of unreadable video paths (reported, not silently ignored)
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    rng = random.Random(seed)
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
    class_names = [d.name for d in class_dirs]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []
    corrupt_videos: List[str] = []

    for c_dir in class_dirs:
        label = c_dir.name
        idx = class_to_idx[label]
        raw_videos = sorted(c_dir.glob("*.mp4"))
        valid_videos: List[Path] = []
        for vp in raw_videos:
            if check_video_readable(vp):
                valid_videos.append(vp)
            else:
                corrupt_videos.append(str(vp))
                logger.warning(f"[dataset] Corrupt or unreadable video skipped: {vp}")

        if not valid_videos:
            logger.warning(f"[dataset] Class '{label}' has 0 readable videos.")
            continue

        shuffled = list(valid_videos)
        rng.shuffle(shuffled)

        n_val = max(1, int(round(len(shuffled) * val_split)))
        if len(shuffled) - n_val < 1:
            n_val = 0

        for vp in shuffled[:n_val]:
            val_items.append({"path": vp, "label": label, "label_idx": idx})
        for vp in shuffled[n_val:]:
            train_items.append({"path": vp, "label": label, "label_idx": idx})

    if corrupt_videos:
        logger.warning(
            f"[dataset] Total corrupt/unreadable videos excluded: {len(corrupt_videos)}: {corrupt_videos}"
        )

    return train_items, val_items, class_names, corrupt_videos


def decode_video_rgb(
    video_path: Path | str,
    max_dim: int = 640,
    standardize_framing: bool = False,
    grayscale: bool = False,
    target_frames: Optional[int] = None,
) -> List[np.ndarray]:
    """
    Decode all frames of a video to RGB uint8 arrays, matching backend upload/camera
    resolution standardization (max dimension <= 640).
    When standardize_framing=True, applies MediaPipe Holistic signer-centered cropping.
    When grayscale=True, converts frames to 3-channel replicated grayscale for RGB-vs-Gray ablations.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: List[np.ndarray] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if max_dim > 0:
                frame = resize_rgb_max_dimension(frame, max_dimension=max_dim)
            if grayscale:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
            else:
                frames.append(frame)
    finally:
        cap.release()
    if standardize_framing and frames:
        from training.core.signer_framing import standardize_clip_framing
        frames = standardize_clip_framing(frames)
    if target_frames is not None and frames:
        indices = sample_indices_uniform(len(frames), target_frames)
        frames = [frames[i] for i in indices]
    return frames


def sample_indices_uniform(total_frames: int, target_frames: int) -> List[int]:
    """Uniformly sample target_frames indices from [0, total_frames)."""
    if total_frames <= 0:
        return []
    if total_frames == 1:
        return [0] * target_frames
    idx = np.linspace(0, total_frames - 1, target_frames)
    return np.clip(np.round(idx).astype(int), 0, total_frames - 1).tolist()
