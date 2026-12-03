"""
Fine-tuning Pipeline for torchvision S3D on Egyptian Sign Language.

Loads official Kinetics-400 pretrained weights, freezes 3D convolutional blocks,
replaces the classifier with 56 ESL classes, trains on video clips, and saves weights.
"""
import os
import sys
import json
import time
import logging
from pathlib import Path

# Bootstrap project root so script runs standalone via python training/per_model/s3d_wlasl/finetune.py
_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.models.video import s3d, S3D_Weights

from training.core.checkpoint_utils import resolve_run_seed, resume_model_weights
from training.core.device_utils import get_best_device
from training.per_model.s3d_wlasl.config import S3DFTConfig
from training.per_model.s3d_wlasl.dataset import load_s3d_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_finetune_s3d(cfg: S3DFTConfig, device: torch.device) -> nn.Module:
    logger.info("Loading official PyTorch S3D Kinetics-400 pretrained weights...")
    weights = S3D_Weights.DEFAULT
    model = s3d(weights=weights)

    # Freeze backbone
    if cfg.freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        logger.info("Froze S3D spatiotemporal backbone.")

    # Replace classifier: (0): Dropout, (1): Conv3d(1024, 400, (1,1,1))
    in_features = model.classifier[1].in_channels
    model.classifier[1] = nn.Conv3d(in_features, cfg.num_classes, kernel_size=(1, 1, 1), stride=(1, 1, 1))

    # Enable gradients on new classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model.to(device)


def finetune_s3d(
    config: Optional[S3DFTConfig] = None,
    quick_run: bool = False,
) -> Dict[str, Any]:
    cfg = config or S3DFTConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"Using device: {device}")

    checkpoint_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, checkpoint_path)

    # Load dataset
    train_loader, val_loader, class_names = load_s3d_data(
        dataset_dir=cfg.dataset_dir,
        target_frames=cfg.target_frames,
        batch_size=cfg.batch_size,
        augment=cfg.augment,
        val_split=cfg.val_split,
        seed=run_seed,
    )
    cfg.num_classes = len(class_names)

    # Save class list
    classes_file = cfg.output_dir / "classes.json"
    with open(classes_file, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # Build model & resume existing weights if present
    model = build_finetune_s3d(cfg, device)
    resumed, prev_best = resume_model_weights(model, checkpoint_path, device)

    # Trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = prev_best if resumed else 0.0
    epochs = 2 if quick_run else cfg.epochs

    history = []
    logger.info(f"Starting S3D fine-tuning for {epochs} epochs...")

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # Run on subset if CPU quick-run
        batch_limit = 5 if quick_run else None

        for batch_i, (clips, targets) in enumerate(train_loader):
            if batch_limit and batch_i >= batch_limit:
                break
            clips, targets = clips.to(device), targets.to(device)
            optimizer.zero_grad()

            logits = model(clips)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(targets)
            train_correct += (logits.argmax(dim=-1) == targets).sum().item()
            train_total += len(targets)

        train_acc = train_correct / max(1, train_total)
        train_loss /= max(1, train_total)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_i, (clips, targets) in enumerate(val_loader):
                if batch_limit and batch_i >= batch_limit:
                    break
                clips, targets = clips.to(device), targets.to(device)
                logits = model(clips)
                loss = criterion(logits, targets)

                val_loss += loss.item() * len(targets)
                val_correct += (logits.argmax(dim=-1) == targets).sum().item()
                val_total += len(targets)

        val_acc = val_correct / max(1, val_total)
        val_loss /= max(1, val_total)
        scheduler.step(val_acc)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch+1:02d}/{epochs:02d} [{elapsed:.1f}s] - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"--> Saved best S3D fine-tuned model to {checkpoint_path}")

    return {
        "status": "COMPLETED",
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }


if __name__ == "__main__":
    finetune_s3d()
