"""
Fine-tuning Pipeline for BSL-1K / WLASL Inception-I3D.

Loads official Oxford pretrained weights (BSL-1K + WLASL), freezes feature backbone,
trains the 56-class sign recognition head on Egyptian Sign Language video representations,
and saves the ready-to-use fine-tuned model.
"""
import os
import sys
import json
import time
import logging
from pathlib import Path

# Bootstrap project root
_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from training.core.checkpoint_utils import resolve_run_seed
from training.core.device_utils import get_best_device
from training.per_model.bsl1k_i3d.config import BSL1KI3DFTConfig
from training.per_model.bsl1k_i3d.dataset import (
    load_augmented_video_clips,
    load_cached_embeddings,
)
from models.bsl1k_i3d.i3d import InceptionI3d

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class I3DClassifierHead(nn.Module):
    """Classification head for 1024-d Inception-I3D pooled features (maps 1:1 to logits.conv3d)."""
    def __init__(self, in_features: int = 1024, num_classes: int = 56, dropout: float = 0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(x))


def _extract_i3d_embeddings(backbone: InceptionI3d, batch: torch.Tensor) -> torch.Tensor:
    return backbone(batch)["embds"].flatten(start_dim=1)


def finetune_bsl1k_i3d(
    config: Optional[BSL1KI3DFTConfig] = None,
    quick_run: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    cfg = config or BSL1KI3DFTConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"Using device: {device}")

    # Check base pretrained weights exist
    if not cfg.base_checkpoint.exists():
        raise FileNotFoundError(
            f"Pretrained base checkpoint not found at {cfg.base_checkpoint}. "
            f"Please ensure wlasl_i3d_pbsl1k.pth.tar is present."
        )

    run_seed = resolve_run_seed(cfg.seed, cfg.output_dir / cfg.checkpoint_name)

    # Load dataset
    backbone = None
    if cfg.augment:
        logger.info("Augmentation ENABLED: using live video decoding + frozen I3D backbone feature extraction.")
        train_loader, val_loader, class_names = load_augmented_video_clips(
            dataset_dir=cfg.dataset_dir,
            target_frames=cfg.target_frames,
            batch_size=8,
            val_split=cfg.val_split,
            seed=run_seed,
        )
        backbone = InceptionI3d(
            num_classes=2000,
            spatiotemporal_squeeze=True,
            final_endpoint="Logits",
            name="inception_i3d",
            in_channels=3,
            dropout_keep_prob=0.5,
            num_in_frames=cfg.target_frames,
            include_embds=True,
        )
        b_state = torch.load(cfg.base_checkpoint, map_location="cpu", weights_only=False)
        if "state_dict" in b_state:
            b_state = b_state["state_dict"]
        backbone.load_state_dict({k.replace("module.", ""): v for k, v in b_state.items()}, strict=False)
        backbone.to(device).eval()
        for p in backbone.parameters():
            p.requires_grad = False
    else:
        train_loader, val_loader, class_names = load_cached_embeddings(
            cache_path=cfg.embeddings_cache,
            dataset_dir=cfg.dataset_dir,
            val_split=cfg.val_split,
            batch_size=cfg.batch_size,
            seed=run_seed,
        )
    cfg.num_classes = len(class_names)

    # Save class list
    classes_file = cfg.output_dir / "classes.json"
    with open(classes_file, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # Instantiate head
    head = I3DClassifierHead(
        in_features=cfg.embedding_dim,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = AdamW(head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_val_acc = 0.0
    best_head_state = None
    checkpoint_path = cfg.output_dir / cfg.checkpoint_name

    # Resume from existing fine-tuned head if present and class count matches
    if resume and checkpoint_path.exists():
        try:
            prev_state = torch.load(checkpoint_path, map_location="cpu")
            if "state_dict" in prev_state:
                prev_state = prev_state["state_dict"]
            w_key = next((k for k in prev_state if k.replace("module.", "") == "logits.conv3d.weight"), None)
            b_key = next((k for k in prev_state if k.replace("module.", "") == "logits.conv3d.bias"), None)
            if w_key and b_key and prev_state[w_key].shape[0] == cfg.num_classes:
                head.fc.weight.data.copy_(prev_state[w_key].squeeze(-1).squeeze(-1).squeeze(-1).to(device))
                head.fc.bias.data.copy_(prev_state[b_key].to(device))
                head.eval()
                init_correct, init_total = 0, 0
                with torch.no_grad():
                    for batch_x, targets in val_loader:
                        batch_x, targets = batch_x.to(device), targets.to(device)
                        embs = _extract_i3d_embeddings(backbone, batch_x) if backbone is not None else batch_x
                        init_correct += (head(embs).argmax(dim=-1) == targets).sum().item()
                        init_total += len(targets)
                best_val_acc = init_correct / max(1, init_total)
                best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
                logger.info(f"Resumed existing fine-tuned head from {checkpoint_path} (Val Acc: {best_val_acc*100:.2f}%)")
        except Exception as e:
            logger.warning(f"Could not resume from {checkpoint_path}: {e}")
    epochs = 3 if quick_run else cfg.epochs

    history = []
    logger.info(f"Starting fine-tuning for {epochs} epochs...")

    for epoch in range(epochs):
        t0 = time.time()
        head.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, targets in train_loader:
            batch_x, targets = batch_x.to(device), targets.to(device)
            if backbone is not None:
                with torch.no_grad():
                    embs = _extract_i3d_embeddings(backbone, batch_x)
            else:
                embs = batch_x
            optimizer.zero_grad()
            logits = head(embs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(targets)
            train_correct += (logits.argmax(dim=-1) == targets).sum().item()
            train_total += len(targets)

        train_acc = train_correct / max(1, train_total)
        train_loss /= max(1, train_total)

        head.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_x, targets in val_loader:
                batch_x, targets = batch_x.to(device), targets.to(device)
                embs = _extract_i3d_embeddings(backbone, batch_x) if backbone is not None else batch_x
                logits = head(embs)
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

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            logger.info(f"--> New best Val Acc: {val_acc*100:.2f}%")

    if best_head_state is None:
        best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    # Assemble full model checkpoint with pretrained backbone + trained head
    logger.info("Assembling complete full-model checkpoint for deployment...")
    full_i3d = InceptionI3d(
        num_classes=cfg.num_classes,
        spatiotemporal_squeeze=True,
        final_endpoint="Logits",
        name="inception_i3d",
        in_channels=3,
        dropout_keep_prob=0.5,
        num_in_frames=cfg.target_frames,
    )
    base_state = torch.load(cfg.base_checkpoint, map_location="cpu")
    if "state_dict" in base_state:
        base_state = base_state["state_dict"]
    clean_base = {}
    for k, v in base_state.items():
        clean_k = k.replace("module.", "")
        if not clean_k.startswith("logits"):
            clean_base[clean_k] = v
    full_i3d.load_state_dict(clean_base, strict=False)

    # Copy trained classification head weights into InceptionI3d's logits.conv3d layer
    trained_w = best_head_state["fc.weight"].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    trained_b = best_head_state["fc.bias"]
    full_i3d.logits.conv3d.weight.data.copy_(trained_w)
    full_i3d.logits.conv3d.bias.data.copy_(trained_b)

    # Save fine-tuned checkpoint
    torch.save(full_i3d.state_dict(), checkpoint_path)
    logger.info(f"--> Saved best complete model ({best_val_acc*100:.2f}%) to {checkpoint_path}")

    return {
        "status": "COMPLETED",
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }


if __name__ == "__main__":
    finetune_bsl1k_i3d()
