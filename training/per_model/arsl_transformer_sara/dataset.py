"""
Dataset loader for ArSL Transformer fine-tuning.
Uses raw MediaPipe hand landmarks (Mode 1: 126-d wrist-normalized, matching pretrained
saraaedan backbone) with video-level splitting and optional temporally consistent
per-video geometric augmentation on the training split only.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

from torch.utils.data import DataLoader

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from training.core.dataset_utils import build_video_split
from training.core.landmark_cache import (
    RawHandsSequenceDataset,
    get_or_build_raw_hands_cache,
)
from training.core.landmark_features import MODE_ABSOLUTE

logger = logging.getLogger(__name__)


def load_finetune_data(
    cache_path: Path,
    dataset_dir: Path,
    batch_size: int = 16,
    augment: bool = False,
    max_seq_len: int = 300,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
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
        logger.warning(f"[arsl_transformer_data] Excluded {len(corrupt)} corrupt video(s): {corrupt}")

    train_ds = RawHandsSequenceDataset(
        items=train_items,
        dataset_dir=dataset_dir,
        raw_cache_by_path=raw_by_path,
        feature_mode=MODE_ABSOLUTE,
        max_seq_len=max_seq_len,
        augment=augment,
        seed=seed,
    )
    val_ds = RawHandsSequenceDataset(
        items=val_items,
        dataset_dir=dataset_dir,
        raw_cache_by_path=raw_by_path,
        feature_mode=MODE_ABSOLUTE,
        max_seq_len=max_seq_len,
        augment=False,
        seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    logger.info(
        f"[arsl_transformer_data] mode=mode1_absolute, augment={augment}, "
        f"train={len(train_ds)}, val={len(val_ds)}, classes={len(class_names)}"
    )
    return train_loader, val_loader, class_names
