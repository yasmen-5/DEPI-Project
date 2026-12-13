#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train/Fine-tune the WLASL TGCN (GCN_muti_att) model on the Egyptian Sign Language dataset.

Supports:
  - Mode 1 ("mode1_absolute"): [55, T*2] normalized coordinates
  - Mode 2 ("mode2_relative_diff"): [55, T*4] shoulder-relative coords + temporal deltas
  - Optional temporally consistent per-video geometric augmentation (train split only)

Outputs:
  models/wlasl_tgcn/weights/wlasl_tgcn_finetuned.pt
  models/wlasl_tgcn/weights/classes.json
  models/wlasl_tgcn/weights/metadata.json
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.media.landmark_extractor import extract_landmarks
from models.wlasl_tgcn.tgcn_model import GCN_muti_att
from training.core.augmentation import augment_normalized_keypoints_2d
from training.core.checkpoint_utils import resolve_run_seed, resume_model_weights
from training.core.dataset_utils import build_video_split, sample_indices_uniform
from training.core.landmark_features import (
    MODE_ABSOLUTE,
    NUM_TGCN_KEYPOINTS,
    build_tgcn_tensor_array,
    extract_tgcn_keypoints_from_lr,
    save_model_metadata,
    tgcn_input_dim_for_mode,
)

DATASET_DIR = PROJECT_ROOT / "data" / "videos"
WEIGHTS_DIR = PROJECT_ROOT / "models" / "wlasl_tgcn" / "weights"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / ".cache_wlasl_tgcn_raw"

NUM_SAMPLES = 25
HIDDEN_FEATURE = 256
P_DROPOUT = 0.3
NUM_STAGE = 2

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_raw_tgcn_keypoints(video_path: str) -> Optional[np.ndarray]:
    """
    Extract raw [NUM_SAMPLES, 55, 2] normalized [0, 1] keypoints from a video file
    using backend.media.landmark_extractor.extract_landmarks.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    sample_indices = sample_indices_uniform(total, NUM_SAMPLES)
    all_kpts: List[np.ndarray] = []
    frame_idx = 0
    sample_ptr = 0

    while sample_ptr < len(sample_indices):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx == sample_indices[sample_ptr]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lr = extract_landmarks(rgb)
            kpts = extract_tgcn_keypoints_from_lr(lr)
            all_kpts.append(kpts)
            sample_ptr += 1
            while sample_ptr < len(sample_indices) and sample_indices[sample_ptr] == frame_idx:
                all_kpts.append(kpts.copy())
                sample_ptr += 1
        frame_idx += 1

    cap.release()
    while len(all_kpts) < NUM_SAMPLES:
        all_kpts.append(np.zeros((NUM_TGCN_KEYPOINTS, 2), dtype=np.float32))

    return np.stack(all_kpts[:NUM_SAMPLES], axis=0).astype(np.float32)  # [T, 55, 2]


def _video_cache_key(video_path: str) -> str:
    stat = os.stat(video_path)
    raw = f"{video_path}|{stat.st_size}|{stat.st_mtime_ns}|{NUM_SAMPLES}"
    return hashlib.md5(raw.encode()).hexdigest()


def _load_or_extract_raw(video_path: str) -> Optional[np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{_video_cache_key(video_path)}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    raw_kpts = extract_raw_tgcn_keypoints(video_path)
    if raw_kpts is not None:
        with open(cache_file, "wb") as f:
            pickle.dump(raw_kpts, f)
    return raw_kpts


class TGCNDataset(Dataset):
    def __init__(
        self,
        raw_samples: List[np.ndarray],
        labels: List[int],
        feature_mode: str = MODE_ABSOLUTE,
        augment: bool = False,
        seed: int = 42,
    ):
        self.raw_samples = raw_samples
        self.labels = labels
        self.feature_mode = feature_mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.raw_samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        kpts = self.raw_samples[idx].copy()  # [T, 55, 2]
        if self.augment:
            kpts = augment_normalized_keypoints_2d(kpts, rng=self.rng)
        tensor_arr = build_tgcn_tensor_array(kpts, mode=self.feature_mode)
        return (
            torch.from_numpy(tensor_arr),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def train_wlasl_tgcn(
    feature_mode: str = MODE_ABSOLUTE,
    augment: bool = False,
    quick_run: bool = False,
    epochs: int = EPOCHS,
    seed: int = 42,
    resume: bool = True,
    dataset_dir: Path = DATASET_DIR,
) -> Dict[str, Any]:
    input_feature = tgcn_input_dim_for_mode(NUM_SAMPLES, feature_mode)
    run_epochs = 3 if quick_run else epochs

    print("=" * 60)
    print("WLASL TGCN Training on Egyptian Sign Language Dataset")
    print("=" * 60)
    print(f"Device: {DEVICE} | Mode: {feature_mode} | Augment: {augment} | Resume: {resume}")
    print(f"Epochs: {run_epochs} | Batch size: {BATCH_SIZE} | Input dim: {input_feature}")

    ckpt_path = WEIGHTS_DIR / "wlasl_tgcn_finetuned.pt"
    run_seed = resolve_run_seed(seed, ckpt_path, vary_on_retrain=resume)

    train_items, val_items, class_names, corrupt = build_video_split(
        dataset_dir, val_split=0.2, seed=run_seed
    )
    if corrupt:
        print(f"Excluded {len(corrupt)} corrupt video(s): {corrupt}")
    num_classes = len(class_names)

    def _collect(items: List[Dict[str, Any]], tag: str):
        raws, lbls = [], []
        for it in items:
            raw = _load_or_extract_raw(str(it["path"]))
            if raw is not None:
                raws.append(raw)
                lbls.append(it["label_idx"])
            else:
                print(f"  WARNING: could not extract keypoints from {it['path'].name}")
        if not raws:
            raise RuntimeError(f"No features extracted for {tag} split.")
        return raws, lbls

    print("\nExtracting / loading raw keypoints...")
    train_raws, train_lbls = _collect(train_items, "train")
    val_raws, val_lbls = _collect(val_items, "val")

    train_loader = DataLoader(
        TGCNDataset(train_raws, train_lbls, feature_mode=feature_mode, augment=augment, seed=seed),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TGCNDataset(val_raws, val_lbls, feature_mode=feature_mode, augment=False, seed=seed),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = GCN_muti_att(
        input_feature=input_feature,
        hidden_feature=HIDDEN_FEATURE,
        num_class=num_classes,
        p_dropout=P_DROPOUT,
        num_stage=NUM_STAGE,
    ).to(DEVICE)

    resumed, prev_best = (
        resume_model_weights(model, ckpt_path, DEVICE)
        if resume
        else (False, 0.0)
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)

    best_val_acc = prev_best if resumed else 0.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()} if resumed else None

    for epoch in range(1, run_epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)
            correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total += batch_x.size(0)
        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                logits = model(batch_x)
                val_correct += (logits.argmax(dim=1) == batch_y).sum().item()
                val_total += batch_x.size(0)

        train_acc = correct / max(1, total)
        val_acc = val_correct / max(1, val_total)
        epoch_loss = running_loss / max(1, total)

        star = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            star = " ★"

        if epoch % 5 == 0 or epoch == 1 or star:
            print(
                f"Epoch {epoch:>3}/{run_epochs} | Loss: {epoch_loss:.4f} | "
                f"Train: {train_acc*100:.1f}% | Val: {val_acc*100:.1f}%{star}"
            )

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = WEIGHTS_DIR / "wlasl_tgcn_finetuned.pt"
    classes_path = WEIGHTS_DIR / "classes.json"

    state_to_save = best_state if best_state is not None else model.state_dict()
    torch.save(state_to_save, str(weights_path))
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    save_model_metadata(
        WEIGHTS_DIR,
        {
            "model_id": "wlasl_tgcn",
            "feature_mode": feature_mode,
            "input_feature": input_feature,
            "num_samples": NUM_SAMPLES,
            "num_classes": num_classes,
            "augment": augment,
            "best_val_acc": float(best_val_acc),
        },
    )
    print(f"Saved weights, classes, and metadata to {WEIGHTS_DIR} (Best Val Acc: {best_val_acc*100:.2f}%)")
    return {
        "status": "COMPLETED",
        "feature_mode": feature_mode,
        "best_val_acc": float(best_val_acc),
        "checkpoint_path": str(weights_path),
    }


def train():
    train_wlasl_tgcn()


if __name__ == "__main__":
    train()
