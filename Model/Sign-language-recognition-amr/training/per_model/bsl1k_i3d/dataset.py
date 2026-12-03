"""
Dataset and video clip processing for BSL-1K Inception-I3D fine-tuning.
Supports:
  - Fast cached 1024-d backbone embeddings when augment=False.
  - Live video decoding + temporally consistent per-video geometric augmentation
    (train split only) when augment=True, using shared I3D preprocessing.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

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
    get_i3d_frame_transform,
)

logger = logging.getLogger(__name__)


def get_video_transforms():
    return get_i3d_frame_transform()


class BSL1KVideoDataset(Dataset):
    """Raw RGB video dataset for I3D with optional temporally consistent per-video augmentation."""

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
        self.transform = get_i3d_frame_transform()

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


def load_cached_embeddings(
    cache_path: Path,
    dataset_dir: Path,
    val_split: float = 0.2,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Load pre-extracted 1024-d I3D representations (unaugmented)."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Embeddings cache not found at {cache_path}")

    logger.info(f"Loading cached I3D embeddings from {cache_path}...")
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    embeddings = data["embeddings"]
    labels = data["labels"]

    classes_file = Path("models/bsl1k_i3d/weights/classes.json")
    if classes_file.exists():
        with open(classes_file, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])

    dataset = TensorDataset(embeddings, labels)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    logger.info(
        f"I3D cached embeddings: {len(dataset)} samples ({train_size} train, {val_size} val) "
        f"across {len(class_names)} classes."
    )
    return train_loader, val_loader, class_names


def load_augmented_video_clips(
    dataset_dir: Path,
    target_frames: int = 32,
    batch_size: int = 8,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Load raw videos with temporally consistent augmentation on train split only."""
    from training.core.signer_framing import get_or_build_signer_profile
    get_or_build_signer_profile(dataset_dir)

    train_items, val_items, class_names, corrupt = build_video_split(
        dataset_dir=dataset_dir,
        val_split=val_split,
        seed=seed,
    )
    if corrupt:
        logger.warning(f"[bsl1k_i3d] Excluded {len(corrupt)} corrupt video(s): {corrupt}")

    train_samples = [(str(it["path"]), it["label_idx"]) for it in train_items]
    val_samples = [(str(it["path"]), it["label_idx"]) for it in val_items]

    train_ds = BSL1KVideoDataset(train_samples, target_frames=target_frames, augment=True, seed=seed)
    val_ds = BSL1KVideoDataset(val_samples, target_frames=target_frames, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(
        f"I3D augmented video mode: train={len(train_ds)}, val={len(val_ds)}, classes={len(class_names)}"
    )
    return train_loader, val_loader, class_names
