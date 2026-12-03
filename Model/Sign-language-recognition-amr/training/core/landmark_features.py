"""
Shared MediaPipe Holistic Landmark Feature Construction (Training & Inference).

Single source of truth for:
  - Mode 1 ("mode1_absolute"): Absolute normalized landmark sequences.
  - Mode 2 ("mode2_relative_diff"): Relative spatial + temporal-difference representations.
  - Fixed-length tabular pooling for SVM / Random Forest / MLP.
  - TGCN 55-keypoint graph tensor construction (Mode 1 & Mode 2).
  - Feature metadata persistence (metadata.json).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MODE_ABSOLUTE = "mode1_absolute"
MODE_RELATIVE_DIFF = "mode2_relative_diff"
VALID_MODES = (MODE_ABSOLUTE, MODE_RELATIVE_DIFF)

# Upper-body pose indices from MediaPipe's 33 pose landmarks (matching TGCN convention)
POSE_INDICES = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]  # 13 indices
NUM_BODY = len(POSE_INDICES)  # 13
NUM_HAND = 21
NUM_TGCN_KEYPOINTS = NUM_BODY + 2 * NUM_HAND  # 55


def feature_dim_for_hand_mode(mode: str) -> int:
    """Return per-frame feature dimensionality for hand-sequence models."""
    if mode == MODE_ABSOLUTE:
        return 126  # 21*3 (left) + 21*3 (right)
    if mode == MODE_RELATIVE_DIFF:
        return 258  # 126 (norm coords) + 126 (delta coords) + 3 (inter-wrist) + 3 (delta inter-wrist)
    raise ValueError(f"Unknown landmark feature mode: '{mode}'. Expected one of {VALID_MODES}.")


def normalize_hand_wrist_palm(hand_xyz: Optional[np.ndarray]) -> np.ndarray:
    """
    Normalize a single [21, 3] hand landmark array:
      1. Translate so wrist (index 0) is at (0, 0, 0).
      2. Divide by palm length ||landmark[9] - landmark[0]|| if > 1e-6.
    Returns zeros [21, 3] if hand_xyz is None.
    """
    if hand_xyz is None:
        return np.zeros((21, 3), dtype=np.float32)
    arr = np.asarray(hand_xyz, dtype=np.float32)
    if arr.shape != (21, 3) or np.allclose(arr, 0.0):
        return np.zeros((21, 3), dtype=np.float32)
    centered = arr - arr[0:1, :]
    palm_len = float(np.linalg.norm(centered[9]))
    if palm_len > 1e-6:
        centered = centered / palm_len
    return centered.astype(np.float32)


def extract_raw_hands_from_lr(lr: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract raw [21, 3] left_hand and right_hand arrays (in normalized [0,1] image coords)
    from a LandmarkResult. Missing hands are returned as zeros [21, 3].
    """
    lh = np.zeros((21, 3), dtype=np.float32)
    rh = np.zeros((21, 3), dtype=np.float32)

    raw_lh = getattr(lr, "left_hand", None)
    if raw_lh is not None:
        arr = np.asarray(raw_lh, dtype=np.float32)
        if arr.shape == (21, 3):
            lh = arr

    raw_rh = getattr(lr, "right_hand", None)
    if raw_rh is not None:
        arr = np.asarray(raw_rh, dtype=np.float32)
        if arr.shape == (21, 3):
            rh = arr

    return lh, rh


def build_hand_sequence_from_raw(
    lh_seq: np.ndarray,
    rh_seq: np.ndarray,
    mode: str = MODE_ABSOLUTE,
    normalize_hands: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build [T, D] feature sequence and [T] validity mask from raw [T, 21, 3] hand arrays.

    Args:
        lh_seq: [T, 21, 3] raw MediaPipe coordinates (zeros if undetected).
        rh_seq: [T, 21, 3] raw MediaPipe coordinates (zeros if undetected).
        mode: MODE_ABSOLUTE (126-d) or MODE_RELATIVE_DIFF (258-d).
        normalize_hands: If True, apply wrist-origin + palm-length scaling per hand.
                         Set False for models expecting raw [0, 1] MediaPipe coords (e.g., arsl_ishara_lstm).

    Returns:
        features: [T, D] float32
        mask:     [T] float32 (1.0 where at least one hand detected, else 0.0)
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")

    T = lh_seq.shape[0]
    norm_seq = np.zeros((T, 126), dtype=np.float32)
    mask = np.zeros((T,), dtype=np.float32)

    lh_present = np.any(np.abs(lh_seq) > 1e-7, axis=(1, 2))
    rh_present = np.any(np.abs(rh_seq) > 1e-7, axis=(1, 2))

    for t in range(T):
        if normalize_hands:
            lh_n = normalize_hand_wrist_palm(lh_seq[t] if lh_present[t] else None).flatten()
            rh_n = normalize_hand_wrist_palm(rh_seq[t] if rh_present[t] else None).flatten()
        else:
            lh_n = (lh_seq[t] if lh_present[t] else np.zeros((21, 3), dtype=np.float32)).flatten()
            rh_n = (rh_seq[t] if rh_present[t] else np.zeros((21, 3), dtype=np.float32)).flatten()
        norm_seq[t, :63] = lh_n
        norm_seq[t, 63:] = rh_n
        if lh_present[t] or rh_present[t]:
            mask[t] = 1.0

    if mode == MODE_ABSOLUTE:
        return norm_seq, mask

    # Mode 2: Relative + Temporal-Difference
    # 1) Frame-to-frame temporal velocity of normalized hand coordinates
    vel_seq = np.zeros_like(norm_seq)
    if T > 1:
        vel_seq[1:] = norm_seq[1:] - norm_seq[:-1]
        # Zero out velocity across frames where a hand just appeared/disappeared
        for t in range(1, T):
            if not (lh_present[t] and lh_present[t - 1]):
                vel_seq[t, :63] = 0.0
            if not (rh_present[t] and rh_present[t - 1]):
                vel_seq[t, 63:] = 0.0

    # 2) Inter-hand relative wrist vector (in raw [0,1] space) + its temporal delta
    inter_wrist = np.zeros((T, 3), dtype=np.float32)
    both_present = lh_present & rh_present
    inter_wrist[both_present] = rh_seq[both_present, 0, :] - lh_seq[both_present, 0, :]

    delta_inter = np.zeros((T, 3), dtype=np.float32)
    if T > 1:
        both_consec = both_present[1:] & both_present[:-1]
        delta_inter[1:][both_consec] = inter_wrist[1:][both_consec] - inter_wrist[:-1][both_consec]

    features = np.concatenate([norm_seq, vel_seq, inter_wrist, delta_inter], axis=-1)
    return features.astype(np.float32), mask


def build_hand_sequence_from_lr_list(
    landmarks_list: List[Any],
    mode: str = MODE_ABSOLUTE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inference helper: convert List[LandmarkResult] directly into (features [T, D], mask [T])."""
    T = len(landmarks_list)
    if T == 0:
        return np.zeros((0, feature_dim_for_hand_mode(mode)), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    lh_seq = np.zeros((T, 21, 3), dtype=np.float32)
    rh_seq = np.zeros((T, 21, 3), dtype=np.float32)
    for t, lr in enumerate(landmarks_list):
        lh_seq[t], rh_seq[t] = extract_raw_hands_from_lr(lr)
    return build_hand_sequence_from_raw(lh_seq, rh_seq, mode=mode)


def build_tabular_vector(seq_features: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Convert a [T, D] sequence into a fixed-length [5 * D] vector for SVM / RF / MLP:
      [mean, std, max_abs, vel_mean, vel_std]
    """
    T, D = seq_features.shape
    if mask is not None:
        valid_indices = np.where(mask > 0.5)[0]
        if len(valid_indices) > 0:
            seq = seq_features[valid_indices]
        else:
            seq = seq_features[:1]
    else:
        seq = seq_features

    if len(seq) == 0:
        return np.zeros((5 * D,), dtype=np.float32)

    mean_f = np.mean(seq, axis=0)
    std_f = np.std(seq, axis=0)
    max_f = np.max(np.abs(seq), axis=0)

    if len(seq) > 1:
        vel = np.diff(seq, axis=0)
        vel_mean = np.mean(vel, axis=0)
        vel_std = np.std(vel, axis=0)
    else:
        vel_mean = np.zeros((D,), dtype=np.float32)
        vel_std = np.zeros((D,), dtype=np.float32)

    return np.concatenate([mean_f, std_f, max_f, vel_mean, vel_std]).astype(np.float32)


def extract_tgcn_keypoints_from_lr(lr: Any) -> np.ndarray:
    """
    Extract 55 (x, y) keypoints [55, 2] in [0, 1] from a LandmarkResult:
      - 13 upper-body pose keypoints
      - 21 left-hand keypoints
      - 21 right-hand keypoints
    """
    kpts = np.zeros((NUM_TGCN_KEYPOINTS, 2), dtype=np.float32)

    pose = getattr(lr, "pose", None)
    if pose is not None:
        pose_arr = np.asarray(pose, dtype=np.float32)
        for out_idx, mp_idx in enumerate(POSE_INDICES):
            if mp_idx < len(pose_arr):
                kpts[out_idx, 0] = pose_arr[mp_idx, 0]
                kpts[out_idx, 1] = pose_arr[mp_idx, 1]

    lh = getattr(lr, "left_hand", None)
    if lh is not None:
        lh_arr = np.asarray(lh, dtype=np.float32)
        count = min(len(lh_arr), NUM_HAND)
        kpts[NUM_BODY : NUM_BODY + count, 0] = lh_arr[:count, 0]
        kpts[NUM_BODY : NUM_BODY + count, 1] = lh_arr[:count, 1]

    rh = getattr(lr, "right_hand", None)
    if rh is not None:
        rh_arr = np.asarray(rh, dtype=np.float32)
        count = min(len(rh_arr), NUM_HAND)
        offset = NUM_BODY + NUM_HAND
        kpts[offset : offset + count, 0] = rh_arr[:count, 0]
        kpts[offset : offset + count, 1] = rh_arr[:count, 1]

    return kpts


def tgcn_input_dim_for_mode(num_samples: int, mode: str) -> int:
    """Return TGCN input_feature dimension for Mode 1 (2*T) or Mode 2 (4*T)."""
    if mode == MODE_ABSOLUTE:
        return num_samples * 2
    if mode == MODE_RELATIVE_DIFF:
        return num_samples * 4
    raise ValueError(f"Unknown mode: {mode}")


def build_tgcn_tensor_array(kpts_seq: np.ndarray, mode: str = MODE_ABSOLUTE) -> np.ndarray:
    """
    Convert [T, 55, 2] raw [0,1] keypoints into TGCN graph input:
      - Mode 1: [55, T*2] scaled to [-1, 1]
      - Mode 2: [55, T*4] (shoulder-centered & scaled coords + frame-to-frame deltas)
    """
    T = kpts_seq.shape[0]
    if mode == MODE_ABSOLUTE:
        scaled = kpts_seq * 2.0 - 1.0
        x_t = scaled[:, :, 0].T  # [55, T]
        y_t = scaled[:, :, 1].T  # [55, T]
        return np.concatenate([x_t, y_t], axis=1).astype(np.float32)

    if mode == MODE_RELATIVE_DIFF:
        # Center around shoulder midpoint (indices 7 & 8 in POSE_INDICES -> pose 11 & 12)
        rel = kpts_seq.copy()
        present = (np.abs(rel[:, :, 0]) > 1e-7) | (np.abs(rel[:, :, 1]) > 1e-7)
        for t in range(T):
            l_sh = rel[t, 7]
            r_sh = rel[t, 8]
            if present[t, 7] and present[t, 8]:
                center = 0.5 * (l_sh + r_sh)
                scale = float(np.linalg.norm(l_sh - r_sh))
                scale = scale if scale > 1e-4 else 1.0
            else:
                center = np.array([0.5, 0.5], dtype=np.float32)
                scale = 1.0
            rel[t, present[t]] = (rel[t, present[t]] - center) / scale

        # Temporal differences
        diff = np.zeros_like(rel)
        if T > 1:
            consec = present[1:] & present[:-1]
            diff[1:][consec] = rel[1:][consec] - rel[:-1][consec]

        x_rel = rel[:, :, 0].T
        y_rel = rel[:, :, 1].T
        x_dif = diff[:, :, 0].T
        y_dif = diff[:, :, 1].T
        return np.concatenate([x_rel, y_rel, x_dif, y_dif], axis=1).astype(np.float32)

    raise ValueError(f"Unsupported TGCN mode: '{mode}'.")


def save_model_metadata(output_dir: Path, metadata: Dict[str, Any]) -> Path:
    """Save training metadata (feature_mode, input_dim, num_classes, etc.) next to checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return meta_path


def load_model_metadata(weights_dir: Path) -> Dict[str, Any]:
    """Load metadata.json from weights_dir if present, otherwise return empty dict."""
    meta_path = weights_dir / "metadata.json"
    if not meta_path.exists():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)
