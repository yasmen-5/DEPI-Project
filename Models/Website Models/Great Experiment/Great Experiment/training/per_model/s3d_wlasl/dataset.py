"""
Dataset loader for S3D video fine-tuning.
Decodes video files, performs uniform temporal resampling to 32 frames,
applies optional temporally consistent per-video geometric augmentation (train only),
and applies shared S3D spatial normalization.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from training.core.augmentation import augment_video_frames
from training.core.dataset_utils import (
    build_video_split,
    decode_video_rgb,
    sample_indices_uniform,
)
from training.core.video_preprocessing import (
    frames_to_clip_tensor,
    get_s3d_frame_transform,
)

logger = logging.getLogger(__name__)


class S3DVideoDataset(Dataset):
    """Loads video files from disk, samples target_frames uniformly, and optionally augments."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        target_frames: int = 32,
        augment: bool = False,
        seed: int = 42,
    ):
        self.samples = samples
        self.target_frames = target_frames
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.transform = get_s3d_frame_transform()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        video_path, label = self.samples[idx]
        frames = decode_video_rgb(video_path, max_dim=640, standardize_framing=True)
        if not frames:
            return torch.zeros(3, self.target_frames, 224, 224, dtype=torch.float32), label

        indices = sample_indices_uniform(len(frames), self.target_frames)
        sampled = [frames[i] for i in indices]

        if self.augment:
            sampled = augment_video_frames(sampled, rng=self.rng)

        clip = frames_to_clip_tensor(sampled, self.target_frames, self.transform)
        return clip, label


def load_s3d_data(
    dataset_dir: Path,
    target_frames: int = 32,
    batch_size: int = 8,
    augment: bool = False,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    from training.core.signer_framing import get_or_build_signer_profile
    get_or_build_signer_profile(dataset_dir)

    train_items, val_items, classes, corrupt = build_video_split(
        dataset_dir=dataset_dir,
        val_split=val_split,
        seed=seed,
    )
    if corrupt:
        logger.warning(f"[s3d_data] Excluded {len(corrupt)} corrupt video(s): {corrupt}")

    train_samples = [(str(it["path"]), it["label_idx"]) for it in train_items]
    val_samples = [(str(it["path"]), it["label_idx"]) for it in val_items]

    train_ds = S3DVideoDataset(train_samples, target_frames=target_frames, augment=augment, seed=seed)
    val_ds = S3DVideoDataset(val_samples, target_frames=target_frames, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(
        f"[s3d_data] augment={augment}, train={len(train_ds)}, val={len(val_ds)}, classes={len(classes)}"
    )
    return train_loader, val_loader, classes
