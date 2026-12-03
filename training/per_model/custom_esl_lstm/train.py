"""
Complete Training Pipeline for Custom ESL Bidirectional LSTM with Temporal Attention.

Trains our custom sequence architecture completely from scratch on Egyptian Sign Language landmarks.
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
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from training.core.checkpoint_utils import resolve_run_seed
from training.core.landmark_features import save_model_metadata
from training.per_model.custom_esl_lstm.config import ESLLSTMConfig
from training.per_model.custom_esl_lstm.dataset import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TemporalAttention(nn.Module):
    """
    Computes learnable temporal attention weights across sequence frames.
    Masks out padded frames so they do not contaminate the sequence representation.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )

    def forward(self, rnn_out: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # rnn_out: (B, T, H)
        # mask: (B, T) with 1 for valid, 0 for pad
        scores = self.attn_net(rnn_out).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        context = torch.sum(rnn_out * weights, dim=1)      # (B, H)
        return context


class ESLBiLSTMAttention(nn.Module):
    """
    Custom Deep Sequence Model for Egyptian Sign Language.
    
    Architecture:
      1. Spatial Projection: (B, T, 126) -> (B, T, hidden_dim)
      2. Bidirectional LSTM: processes entire temporal video sequence forward & backward
      3. Temporal Attention: aggregates all frames dynamically according to visual importance
      4. Fully Connected Head with Dropout: classifies into 56 ESL signs
    """
    def __init__(self, config: ESLLSTMConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            bidirectional=config.bidirectional,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        out_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.attention = TemporalAttention(out_dim) if config.attention else None
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, 126)
        # mask: (B, T)
        feat = self.proj(x)
        out, _ = self.lstm(feat)  # (B, T, 2*H)

        if self.attention is not None:
            rep = self.attention(out, mask)  # (B, 2*H)
        else:
            if mask is not None:
                # Masked average pooling
                mask_expanded = mask.unsqueeze(-1)
                rep = (out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            else:
                rep = out.mean(dim=1)

        logits = self.classifier(rep)  # (B, num_classes)
        return logits


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        optimizer.zero_grad()

        logits = model(x, mask)
        loss = criterion(logits, y)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += len(y)

    return total_loss / max(1, total), correct / max(1, total)


def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, mask, y in loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            logits = model(x, mask)
            loss = criterion(logits, y)

            total_loss += loss.item() * len(y)
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += len(y)

    return total_loss / max(1, total), correct / max(1, total)


def train_custom_esl_lstm(
    config: Optional[ESLLSTMConfig] = None,
    resume: bool = True,
    quick_run: bool = False,
) -> Dict[str, Any]:
    """
    Main training execution function.
    """
    cfg = config or ESLLSTMConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    best_ckpt_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, best_ckpt_path, vary_on_retrain=resume)

    # Load dataset
    train_loader, val_loader, class_names = load_dataset(
        cache_path=cfg.cache_path,
        dataset_dir=cfg.dataset_dir,
        feature_mode=cfg.feature_mode,
        max_seq_len=cfg.max_seq_len,
        batch_size=cfg.batch_size,
        augment=cfg.augment,
        val_split=cfg.val_split,
        seed=run_seed,
    )
    cfg.num_classes = len(class_names)

    # Save class mapping
    classes_file = cfg.output_dir / "classes.json"
    with open(classes_file, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # Initialize model
    model = ESLBiLSTMAttention(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_ckpt_path = cfg.output_dir / cfg.checkpoint_name
    if resume and best_ckpt_path.exists():
        try:
            ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            ckpt_in_dim = ckpt["model_state_dict"]["proj.0.weight"].shape[1]
            if ckpt_in_dim == cfg.input_dim and ckpt.get("num_classes") == cfg.num_classes:
                model.load_state_dict(ckpt["model_state_dict"])
                best_val_acc = float(ckpt.get("val_acc", 0.0))
                logger.info(f"Resumed weights from {best_ckpt_path} (best val acc: {best_val_acc*100:.2f}%)")
            else:
                logger.info("Existing checkpoint has different input_dim/num_classes; starting fresh.")
        except Exception as e:
            logger.warning(f"Could not resume checkpoint {best_ckpt_path}: {e}")

    epochs = 3 if quick_run else cfg.epochs
    logger.info(f"Starting training for {epochs} epochs (mode={cfg.feature_mode}, augment={cfg.augment})...")

    history = []
    patience_counter = 0

    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, cfg.grad_clip
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch+1:03d}/{epochs:03d} [{elapsed:.1f}s] - "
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

        # Save best checkpoint (use >= on first epoch if training from scratch so checkpoint always matches new metadata)
        if val_acc > best_val_acc or (not resume and epoch == 0 and val_acc >= best_val_acc):
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "config": vars(cfg),
                "num_classes": cfg.num_classes,
            }, best_ckpt_path)
            logger.info(f"--> Saved new best checkpoint (Val Acc: {val_acc*100:.2f}%) to {best_ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience and not quick_run:
                logger.info(f"Early stopping triggered after {epoch+1} epochs.")
                break

    # Save training metadata for inference adapter
    save_model_metadata(
        cfg.output_dir,
        {
            "model_id": "custom_esl_lstm",
            "feature_mode": cfg.feature_mode,
            "input_dim": cfg.input_dim,
            "hidden_dim": cfg.hidden_dim,
            "num_layers": cfg.num_layers,
            "bidirectional": cfg.bidirectional,
            "attention": cfg.attention,
            "dropout": cfg.dropout,
            "max_seq_len": cfg.max_seq_len,
            "num_classes": cfg.num_classes,
            "augment": cfg.augment,
            "best_val_acc": float(best_val_acc),
        },
    )

    return {
        "status": "COMPLETED",
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(best_ckpt_path),
        "history": history,
        "classes": class_names,
    }


if __name__ == "__main__":
    train_custom_esl_lstm()
