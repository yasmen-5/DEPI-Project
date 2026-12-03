"""
Dataset loader for Custom ESL Feature Classifier (SVM / RF / MLP).

Uses the shared raw MediaPipe hand cache, video-level stratified split,
shared Mode 1 / Mode 2 feature construction, and optional temporally consistent
per-video augmentation on the training split only.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from training.core.augmentation import augment_normalized_keypoints_2d, sample_augment_params
from training.core.dataset_utils import build_video_split
from training.core.landmark_cache import get_or_build_raw_hands_cache
from training.core.landmark_features import (
    MODE_ABSOLUTE,
    build_hand_sequence_from_raw,
    build_tabular_vector,
)

logger = logging.getLogger(__name__)


def load_classifier_data(
    cache_path: Path,
    dataset_dir: Path,
    feature_mode: str = MODE_ABSOLUTE,
    max_seq_len: int = 300,
    augment: bool = False,
    augment_copies: int = 2,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Build fixed-length tabular feature matrices for train and validation splits.
    Augmentation is applied ONLY to training samples (never validation).
    """
    cache_bundle = get_or_build_raw_hands_cache(
        dataset_dir=dataset_dir,
        cache_path=cache_path,
        max_frames=max_seq_len,
    )
    raw_by_path = cache_bundle["by_path"]

    train_items, val_items, class_names, corrupt = build_video_split(
        dataset_dir=dataset_dir,
        val_split=val_split,
        seed=seed,
    )
    if corrupt:
        logger.warning(f"[classifier_data] Excluded {len(corrupt)} corrupt video(s): {corrupt}")

    rng = np.random.default_rng(seed)
    X_train_list: List[np.ndarray] = []
    y_train_list: List[int] = []

    for it in train_items:
        rel_key = str(it["path"].relative_to(dataset_dir))
        entry = raw_by_path[rel_key]
        lh = entry["lh"].numpy()[:max_seq_len].copy()
        rh = entry["rh"].numpy()[:max_seq_len].copy()

        seq_f, mask = build_hand_sequence_from_raw(lh, rh, mode=feature_mode)
        X_train_list.append(build_tabular_vector(seq_f, mask))
        y_train_list.append(it["label_idx"])

        if augment and augment_copies > 0:
            for _ in range(augment_copies):
                params = sample_augment_params(rng)
                lh_aug = augment_normalized_keypoints_2d(lh, params=params)
                rh_aug = augment_normalized_keypoints_2d(rh, params=params)
                seq_aug, mask_aug = build_hand_sequence_from_raw(lh_aug, rh_aug, mode=feature_mode)
                X_train_list.append(build_tabular_vector(seq_aug, mask_aug))
                y_train_list.append(it["label_idx"])

    X_val_list: List[np.ndarray] = []
    y_val_list: List[int] = []
    for it in val_items:
        rel_key = str(it["path"].relative_to(dataset_dir))
        entry = raw_by_path[rel_key]
        lh = entry["lh"].numpy()[:max_seq_len].copy()
        rh = entry["rh"].numpy()[:max_seq_len].copy()
        seq_f, mask = build_hand_sequence_from_raw(lh, rh, mode=feature_mode)
        X_val_list.append(build_tabular_vector(seq_f, mask))
        y_val_list.append(it["label_idx"])

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    X_val = np.array(X_val_list, dtype=np.float32)
    y_val = np.array(y_val_list, dtype=np.int64)

    logger.info(
        f"[classifier_data] mode={feature_mode}, augment={augment}, "
        f"X_train={X_train.shape}, X_val={X_val.shape}, classes={len(class_names)}"
    )
    return X_train, X_val, y_train, y_val, class_names
