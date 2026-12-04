"""
Training Pipeline for PhonSSM on Egyptian Sign Language (75 Holistic landmarks × 30 frames).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import cv2
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from backend.media.landmark_extractor import extract_landmarks
from models.phonssm.model import _import_phonssm_classes, extract_phonssm_75_landmarks
from training.core.checkpoint_utils import resolve_run_seed, resume_model_weights
from training.core.dataset_utils import build_video_split, sample_indices_uniform
from training.core.device_utils import get_best_device
from training.core.landmark_features import save_model_metadata
from training.per_model.phonssm.config import PhonSSMTrainConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _extract_video_75(video_path: str, num_frames: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = sample_indices_uniform(total, num_frames)
    seq: List[np.ndarray] = []
    idx = 0
    ptr = 0
    while ptr < len(indices):
        ret, frame = cap.read()
        if not ret:
            break
        if idx == indices[ptr]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            kpts = extract_phonssm_75_landmarks(extract_landmarks(rgb))
            seq.append(kpts)
            ptr += 1
            while ptr < len(indices) and indices[ptr] == idx:
                seq.append(kpts.copy())
                ptr += 1
        idx += 1
    cap.release()

    while len(seq) < num_frames:
        seq.append(np.zeros((75, 3), dtype=np.float32))
    return np.stack(seq[:num_frames], axis=0).astype(np.float32)  # [T, 75, 3]


def _load_or_build_cache(
    cache_path: Path,
    items: List[Dict[str, Any]],
    num_frames: int,
) -> Dict[str, np.ndarray]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, np.ndarray] = {}
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)

    updated = False
    for it in items:
        key = str(it["path"])
        if key not in cache:
            arr = _extract_video_75(key, num_frames)
            if arr is not None:
                cache[key] = arr
                updated = True

    if updated:
        torch.save(cache, cache_path)
    return cache


class PhonSSMDataset(Dataset):
    def __init__(self, samples: List[np.ndarray], labels: List[int], augment: bool = False):
        self.samples = samples
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        arr = self.samples[idx].copy()
        if self.augment:
            # Temporally consistent small scale & translation jitter (preserves zeroed missing landmarks)
            present = np.any(np.abs(arr) > 1e-7, axis=-1, keepdims=True)
            scale = float(np.random.uniform(0.92, 1.08))
            shift = np.random.uniform(-0.03, 0.03, size=(1, 1, 3)).astype(np.float32)
            noise = np.random.normal(0.0, 0.005, size=arr.shape).astype(np.float32)
            arr = np.where(present, (arr - 0.5) * scale + 0.5 + shift + noise, 0.0)
        return (
            torch.from_numpy(arr.astype(np.float32)),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def train_phonssm(
    config: Optional[PhonSSMTrainConfig] = None,
    quick_run: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    cfg = config or PhonSSMTrainConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"[phonssm] Using device: {device}")

    ckpt_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, ckpt_path, vary_on_retrain=resume)

    train_items, val_items, class_names, corrupt = build_video_split(
        cfg.dataset_dir, val_split=cfg.val_split, seed=run_seed
    )
    if corrupt:
        logger.warning(f"[phonssm] Excluded {len(corrupt)} corrupt video(s).")
    cfg.num_classes = len(class_names)

    with open(cfg.output_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    cache = _load_or_build_cache(cfg.cache_path, train_items + val_items, cfg.num_frames)

    def _gather(items: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], List[int]]:
        xs, ys = [], []
        for it in items:
            arr = cache.get(str(it["path"]))
            if arr is not None:
                xs.append(arr)
                ys.append(it["label_idx"])
        return xs, ys

    tr_x, tr_y = _gather(train_items)
    va_x, va_y = _gather(val_items)
    if not tr_x or not va_x:
        return {"status": "FAILED", "reason": "No Holistic landmarks extracted from dataset."}

    train_loader = DataLoader(PhonSSMDataset(tr_x, tr_y, augment=cfg.augment), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(PhonSSMDataset(va_x, va_y), batch_size=cfg.batch_size, shuffle=False)

    PhonSSM, PhonSSMConfig = _import_phonssm_classes()
    model_cfg = PhonSSMConfig.for_wlasl(num_signs=cfg.num_classes, num_frames=cfg.num_frames)
    model = PhonSSM(model_cfg).to(device)

    resumed, prev_best = (
        resume_model_weights(model, ckpt_path, device)
        if resume
        else (False, 0.0)
    )

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    epochs = 3 if quick_run else cfg.epochs

    best_val_acc = prev_best if resumed else 0.0
    patience_counter = 0

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            losses = model.compute_loss(outputs, y)
            loss = losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (outputs["logits"].argmax(dim=-1) == y).sum().item()
            total += y.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                val_correct += (outputs["logits"].argmax(dim=-1) == y).sum().item()
                val_total += y.size(0)

        val_acc = val_correct / max(1, val_total)
        scheduler.step(val_acc)
        logger.info(
            f"[phonssm] Epoch {epoch+1:02d}/{epochs:02d} [{time.time()-t0:.1f}s] "
            f"loss={total_loss/max(1,total):.4f} train_acc={correct/max(1,total)*100:.1f}% val_acc={val_acc*100:.1f}%"
        )

        if val_acc > best_val_acc or (not resume and epoch == 0 and val_acc >= best_val_acc):
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": float(val_acc),
                    "num_classes": cfg.num_classes,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience and not quick_run:
                logger.info(f"[phonssm] Early stopping at epoch {epoch+1}.")
                break

    save_model_metadata(
        cfg.output_dir,
        {
            "model_id": "phonssm",
            "input_mode": cfg.input_mode,
            "num_landmarks": cfg.num_landmarks,
            "num_frames": cfg.num_frames,
            "num_classes": cfg.num_classes,
            "best_val_acc": float(best_val_acc),
        },
    )
    return {
        "status": "COMPLETED",
        "best_val_acc": float(best_val_acc),
        "checkpoint_path": str(ckpt_path),
    }


if __name__ == "__main__":
    train_phonssm()
