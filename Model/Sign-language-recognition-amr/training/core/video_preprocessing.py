"""
Shared RGB Video Preprocessing (Training & Inference).

Ensures that RGB video models (BSL1K-I3D, WLASL-I3D, S3D-WLASL) receive
identical spatial resizing, cropping, channel ordering, and normalization
during both training and inference.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torchvision.transforms as transforms


def get_i3d_frame_transform() -> transforms.Compose:
    """Standard Inception-I3D transform: Resize 256 -> CenterCrop 224 -> [-1, 1]."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_s3d_frame_transform() -> transforms.Compose:
    """Standard torchvision S3D transform: Resize 224 -> ImageNet normalization."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def frames_to_clip_tensor(
    frames: List[np.ndarray],
    target_frames: int,
    transform: transforms.Compose,
) -> torch.Tensor:
    """
    Uniformly sample `target_frames` from `frames` and return tensor [3, T, H, W].
    """
    if not frames:
        return torch.zeros(3, target_frames, 224, 224, dtype=torch.float32)

    curr_len = len(frames)
    if curr_len == 1:
        indices = [0] * target_frames
    else:
        idx = np.linspace(0, curr_len - 1, target_frames)
        indices = np.clip(np.round(idx).astype(int), 0, curr_len - 1).tolist()

    tensors = [transform(frames[i]) for i in indices]
    return torch.stack(tensors, dim=1)  # [C, T, H, W]
