"""
Raw MediaPipe Hand Landmark Cache & Video-Level Loader.

Extracts raw [0, 1] hand landmarks with the persistent VIDEO-mode tracker used by
live streams, caches them once per video, and computes Mode 1 / Mode 2 features +
optional temporally consistent augmentation on the fly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from backend.config.storage import CACHE_ROOT

from backend.media.landmark_tracker import PersistentLandmarkTracker
from training.core.augmentation import augment_normalized_keypoints_2d
from training.core.dataset_utils import (
    build_video_split,
    decode_video_rgb,
    sample_indices_uniform,
)
from training.core.landmark_features import (
    MODE_ABSOLUTE,
    build_hand_sequence_from_raw,
    extract_raw_hands_from_lr,
)

logger = logging.getLogger(__name__)

PREPROCESSING_VERSION = "video_tracking_v1"


def _extract_raw_hands_for_video(video_path: Path, max_frames: int = 300) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode video, sample up to `max_frames` uniformly if longer, and extract
    raw [max_frames, 21, 3] left/right hand landmarks + [max_frames] mask.
    """
    frames = decode_video_rgb(video_path, max_dim=640)
    lh_out = np.zeros((max_frames, 21, 3), dtype=np.float32)
    rh_out = np.zeros((max_frames, 21, 3), dtype=np.float32)
    mask_out = np.zeros((max_frames,), dtype=np.float32)

    if not frames:
        return lh_out, rh_out, mask_out

    cap = cv2.VideoCapture(str(video_path))
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    finally:
        cap.release()
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0

    indices = (
        sample_indices_uniform(len(frames), max_frames)
        if len(frames) > max_frames
        else list(range(len(frames)))
    )
    tracker = PersistentLandmarkTracker()
    try:
        for t, frame_index in enumerate(indices):
            lr = tracker.process(
                frames[frame_index],
                timestamp_ms=frame_index * 1000.0 / source_fps,
            )
            lh, rh = extract_raw_hands_from_lr(lr)
            lh_out[t] = lh
            rh_out[t] = rh
            if np.any(np.abs(lh) > 1e-7) or np.any(np.abs(rh) > 1e-7):
                mask_out[t] = 1.0
    finally:
        tracker.close()

    return lh_out, rh_out, mask_out


def get_or_build_raw_hands_cache(
    dataset_dir: Path,
    cache_path: Path = CACHE_ROOT / "raw_hands_cache_300.pt",
    max_frames: int = 300,
) -> Dict[str, Any]:
    """
    Load or build `raw_hands_cache_300.pt` keyed by relative video path.
    Validates that all readable videos in `dataset_dir` are present.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Any] = {}
    cache_needs_write = not cache_path.exists()
    if cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            isinstance(loaded, dict)
            and loaded.get("preprocessing_version") == PREPROCESSING_VERSION
            and "by_path" in loaded
        ):
            cached = loaded["by_path"]
        else:
            cache_needs_write = True
            logger.info(
                "[raw_hands_cache] Rebuilding cache for preprocessing version %s.",
                PREPROCESSING_VERSION,
            )

    train_items, val_items, class_names, corrupt = build_video_split(dataset_dir, val_split=0.2, seed=42)
    all_items = train_items + val_items
    updated = False

    missing = [it for it in all_items if str(it["path"].relative_to(dataset_dir)) not in cached]
    if missing:
        logger.info(
            f"[raw_hands_cache] Extracting raw MediaPipe hand landmarks for {len(missing)} videos "
            f"(using backend.media.landmark_extractor)..."
        )
        for idx, it in enumerate(missing, 1):
            rel_key = str(it["path"].relative_to(dataset_dir))
            lh, rh, mask = _extract_raw_hands_for_video(it["path"], max_frames=max_frames)
            cached[rel_key] = {
                "lh": torch.from_numpy(lh),
                "rh": torch.from_numpy(rh),
                "mask": torch.from_numpy(mask),
            }
            if idx % 25 == 0 or idx == len(missing):
                logger.info(f"  Extracted {idx}/{len(missing)} videos")
        updated = True

    if updated or cache_needs_write:
        torch.save({
            "by_path": cached,
            "max_frames": max_frames,
            "preprocessing_version": PREPROCESSING_VERSION,
        }, cache_path)
        logger.info(f"[raw_hands_cache] Saved cache to {cache_path}")

    return {"by_path": cached, "corrupt_videos": corrupt, "class_names": class_names}


class RawHandsSequenceDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset yielding ([T, D] features, [T] mask, label) from raw hand landmarks,
    supporting Mode 1 / Mode 2 and temporally consistent per-video augmentation.
    """

    def __init__(
        self,
        items: List[Dict[str, Any]],
        dataset_dir: Path,
        raw_cache_by_path: Dict[str, Any],
        feature_mode: str = MODE_ABSOLUTE,
        max_seq_len: int = 300,
        augment: bool = False,
        normalize_hands: bool = True,
        seed: int = 42,
    ):
        self.items = items
        self.dataset_dir = dataset_dir
        self.raw_cache = raw_cache_by_path
        self.feature_mode = feature_mode
        self.max_seq_len = max_seq_len
        self.augment = augment
        self.normalize_hands = normalize_hands
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        it = self.items[idx]
        rel_key = str(it["path"].relative_to(self.dataset_dir))
        entry = self.raw_cache[rel_key]

        lh = entry["lh"].numpy()[: self.max_seq_len].copy()
        rh = entry["rh"].numpy()[: self.max_seq_len].copy()

        if self.augment:
            # Sample ONE geometric transform per video and apply identically to both hands across all frames
            from training.core.augmentation import sample_augment_params

            params = sample_augment_params(self.rng)
            lh = augment_normalized_keypoints_2d(lh, params=params)
            rh = augment_normalized_keypoints_2d(rh, params=params)

        feats, mask = build_hand_sequence_from_raw(
            lh, rh, mode=self.feature_mode, normalize_hands=self.normalize_hands
        )
        return (
            torch.from_numpy(feats),
            torch.from_numpy(mask),
            torch.tensor(it["label_idx"], dtype=torch.long),
        )
