"""
Temporally Consistent Geometric Data Augmentation for Sign Language Videos & Landmarks.

CRITICAL INVARIANTS:
  1. Augmentation parameters are sampled ONCE per video presentation and applied
     identically to EVERY frame in that video (preserving temporal motion consistency).
  2. Horizontal flipping is NEVER applied (sign handedness and direction are semantic).
  3. Augmentation is applied ONLY to training data, never validation or test splits.
  4. Original video files on disk are never modified.
  5. No synthetic videos, signers, or fabricated labels are created.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometricAugmentParams:
    """Parameters for a single video-level temporally consistent geometric transform."""
    zoom: float = 1.0        # >1 zooms in, <1 zooms out
    angle_deg: float = 0.0   # small in-plane rotation in degrees
    tx_frac: float = 0.0     # horizontal translation as fraction of width
    ty_frac: float = 0.0     # vertical translation as fraction of height
    warp_x: float = 1.0      # subtle horizontal aspect/scale factor
    warp_y: float = 1.0      # subtle vertical aspect/scale factor


def sample_augment_params(rng: np.random.Generator) -> GeometricAugmentParams:
    """
    Sample realistic, subtle geometric augmentation parameters once per video.

    Ranges are intentionally conservative so signs remain natural and legible:
      - Zoom: [0.90, 1.12] (slight zoom out / zoom in)
      - Rotation: [-8.0, +8.0] degrees
      - Translation: [-0.05, +0.05] of frame width/height
      - Subtle horizontal/vertical warping: [0.95, 1.05]
    """
    return GeometricAugmentParams(
        zoom=float(rng.uniform(0.90, 1.12)),
        angle_deg=float(rng.uniform(-8.0, 8.0)),
        tx_frac=float(rng.uniform(-0.05, 0.05)),
        ty_frac=float(rng.uniform(-0.05, 0.05)),
        warp_x=float(rng.uniform(0.95, 1.05)),
        warp_y=float(rng.uniform(0.95, 1.05)),
    )


def _build_affine_matrix_pixels(
    width: int,
    height: int,
    params: GeometricAugmentParams,
) -> np.ndarray:
    """Build 2x3 OpenCV affine matrix around frame center in pixel coordinates."""
    cx, cy = width * 0.5, height * 0.5
    rad = math.radians(params.angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    sx = params.zoom * params.warp_x
    sy = params.zoom * params.warp_y

    # Linear part: R * diag(sx, sy)
    a00 = cos_a * sx
    a01 = -sin_a * sy
    a10 = sin_a * sx
    a11 = cos_a * sy

    tx_px = params.tx_frac * width
    ty_px = params.ty_frac * height

    b0 = cx - (a00 * cx + a01 * cy) + tx_px
    b1 = cy - (a10 * cx + a11 * cy) + ty_px

    return np.array([[a00, a01, b0], [a10, a11, b1]], dtype=np.float32)


def augment_video_frames(
    frames: List[np.ndarray],
    rng: Optional[np.random.Generator] = None,
    params: Optional[GeometricAugmentParams] = None,
) -> List[np.ndarray]:
    """
    Apply ONE consistent geometric transformation across all frames of an RGB video.

    Args:
        frames: List of RGB uint8 arrays [H, W, 3].
        rng: Numpy random generator (used to sample params if params is None).
        params: Optional pre-sampled GeometricAugmentParams.

    Returns:
        Transformed list of RGB uint8 arrays [H, W, 3].
    """
    if not frames:
        return frames
    if params is None:
        rng = rng if rng is not None else np.random.default_rng()
        params = sample_augment_params(rng)

    h, w = frames[0].shape[:2]
    mat = _build_affine_matrix_pixels(w, h, params)

    out: List[np.ndarray] = []
    for frame in frames:
        warped = cv2.warpAffine(
            frame,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        out.append(warped)
    return out


def augment_normalized_keypoints_2d(
    kpts: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    params: Optional[GeometricAugmentParams] = None,
    zero_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply ONE consistent 2D geometric transformation (zoom, rotation, translation,
    subtle x/y warp) to normalized [0, 1] landmark coordinates across an entire video.

    Args:
        kpts: Array of shape [T, K, D] where D >= 2 (first two dims are x, y in [0, 1]).
              Works for [T, 42, 3], [T, 55, 2], etc.
        rng: Numpy random generator.
        params: Optional pre-sampled GeometricAugmentParams.
        zero_mask: Optional boolean mask [T, K] where True indicates missing/undetected
                   keypoints that must stay 0.0. If None, points where x==0 and y==0 are preserved as 0.

    Returns:
        Augmented array of same shape [T, K, D], dtype float32.
    """
    if kpts.size == 0:
        return kpts.astype(np.float32)

    if params is None:
        rng = rng if rng is not None else np.random.default_rng()
        params = sample_augment_params(rng)

    out = kpts.astype(np.float32).copy()
    if zero_mask is None:
        zero_mask = (np.abs(out[..., 0]) < 1e-7) & (np.abs(out[..., 1]) < 1e-7)

    # Center at (0.5, 0.5)
    x = out[..., 0] - 0.5
    y = out[..., 1] - 0.5

    # Subtle warp + zoom
    x_s = x * (params.zoom * params.warp_x)
    y_s = y * (params.zoom * params.warp_y)

    # Small rotation
    rad = math.radians(params.angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    x_r = cos_a * x_s - sin_a * y_s
    y_r = sin_a * x_s + cos_a * y_s

    # Re-center + translation
    out[..., 0] = x_r + 0.5 + params.tx_frac
    out[..., 1] = y_r + 0.5 + params.ty_frac

    # Keep missing landmarks strictly zero
    out[zero_mask] = 0.0
    return out
