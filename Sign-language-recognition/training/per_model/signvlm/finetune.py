"""
Fine-tuning Pipeline for SignVLM (CLIP ViT-B/16 + EVL Temporal Decoder) on ESL.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from models.signvlm.model import _import_signvlm_classes
from training.core.checkpoint_utils import resolve_run_seed, resume_model_weights
from training.core.dataset_utils import build_video_split, decode_video_rgb
from training.core.device_utils import get_best_device
from training.core.landmark_features import save_model_metadata
from training.core.signer_framing import get_or_build_signer_profile
from training.per_model.signvlm.config import SignVLMFTConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class SignVLMDataset(Dataset):
    def __init__(
        self,
        items: List[Dict[str, Any]],
        num_frames: int = 16,
        spatial_size: int = 224,
        augment: bool = False,
    ):
        self.items = items
        self.num_frames = num_frames
        self.spatial_size = spatial_size
        self.augment = augment
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((spatial_size, spatial_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        frames = decode_video_rgb(
            str(it["path"]),
            target_frames=self.num_frames,
            standardize_framing=True,
        )
        if not frames:
            clip = torch.zeros((3, self.num_frames, self.spatial_size, self.spatial_size), dtype=torch.float32)
        else:
            tensors = [self.transform(f) for f in frames]
            clip = torch.stack(tensors, dim=1)  # [3, T, H, W]
            if self.augment:
                # Temporally consistent random crop + color jitter across all frames in clip
                i, j, h, w = transforms.RandomResizedCrop.get_params(
                    clip[:, 0], scale=(0.85, 1.0), ratio=(0.9, 1.1)
                )
                clip = torch.stack(
                    [transforms.functional.resized_crop(clip[:, t], i, j, h, w, [self.spatial_size, self.spatial_size]) for t in range(clip.shape[1])],
                    dim=1,
                )
        return clip, torch.tensor(it["label_idx"], dtype=torch.long)


def finetune_signvlm(
    config: Optional[SignVLMFTConfig] = None,
    quick_run: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    cfg = config or SignVLMFTConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"[signvlm] Using device: {device}")

    if not cfg.backbone_path.exists():
        return {
            "status": "FAILED",
            "reason": f"Missing CLIP backbone weights at {cfg.backbone_path}.",
        }

    get_or_build_signer_profile(cfg.dataset_dir)
    ckpt_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, ckpt_path, vary_on_retrain=resume)

    train_items, val_items, class_names, corrupt = build_video_split(
        cfg.dataset_dir, val_split=cfg.val_split, seed=run_seed
    )
    if corrupt:
        logger.warning(f"[signvlm] Excluded {len(corrupt)} corrupt video(s).")
    cfg.num_classes = len(class_names)

    with open(cfg.output_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    train_loader = DataLoader(
        SignVLMDataset(train_items, num_frames=cfg.num_frames, spatial_size=cfg.spatial_size, augment=cfg.augment),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SignVLMDataset(val_items, num_frames=cfg.num_frames, spatial_size=cfg.spatial_size, augment=False),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    EVLTransformer = _import_signvlm_classes()
    backbone_mode = "finetune" if not cfg.freeze_backbone else ("freeze_fp16" if device.type == "cuda" else "freeze_fp32")
    model = EVLTransformer(
        num_frames=cfg.num_frames,
        backbone_name=cfg.backbone_name,
        backbone_type="clip",
        backbone_path=str(cfg.backbone_path),
        backbone_mode=backbone_mode,
        decoder_num_layers=cfg.decoder_num_layers,
        num_classes=cfg.num_classes,
    ).to(device)

    resumed, prev_best = (
        resume_model_weights(model, ckpt_path, device)
        if resume
        else (False, 0.0)
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    epochs = 3 if quick_run else cfg.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()

    best_val_acc = prev_best if resumed else 0.0
    patience_counter = 0

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_correct += (logits.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)

        train_acc = correct / max(1, total)
        val_acc = val_correct / max(1, val_total)
        logger.info(
            f"[signvlm] Epoch {epoch+1:02d}/{epochs:02d} [{time.time()-t0:.1f}s] "
            f"loss={train_loss/max(1,total):.4f} train_acc={train_acc*100:.1f}% val_acc={val_acc*100:.1f}%"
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
                logger.info(f"[signvlm] Early stopping at epoch {epoch+1}.")
                break

    save_model_metadata(
        cfg.output_dir,
        {
            "model_id": "signvlm",
            "backbone_name": cfg.backbone_name,
            "num_frames": cfg.num_frames,
            "spatial_size": cfg.spatial_size,
            "decoder_num_layers": cfg.decoder_num_layers,
            "num_classes": cfg.num_classes,
            "freeze_backbone": cfg.freeze_backbone,
            "best_val_acc": float(best_val_acc),
        },
    )
    return {
        "status": "COMPLETED",
        "best_val_acc": float(best_val_acc),
        "checkpoint_path": str(ckpt_path),
    }


if __name__ == "__main__":
    finetune_signvlm()
