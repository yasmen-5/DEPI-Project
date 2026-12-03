"""
Fine-tuning Pipeline for Ishara Dhad Arabic Sign LSTM.

Loads official HuggingFace pretrained weights (best_model.pth), freezes LSTM layers,
replaces classifier with 56 ESL classes, trains on Egyptian Sign Language landmarks,
and saves the fine-tuned model checkpoint.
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
from huggingface_hub import hf_hub_download

from training.core.checkpoint_utils import resolve_run_seed, resume_model_weights
from training.core.device_utils import get_best_device
from training.per_model.arsl_ishara_lstm.config import IsharaLSTMFTConfig
from training.per_model.arsl_ishara_lstm.dataset import load_ishara_finetune_data
from models.arsl_ishara_lstm.model import _IsharaLSTM, REPO_ID

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_finetune_ishara(cfg: IsharaLSTMFTConfig, device: torch.device) -> nn.Module:
    logger.info("Loading pretrained Ishara LSTM weights from HuggingFace...")
    ckpt_path = hf_hub_download(repo_id=REPO_ID, filename="best_model.pth")
    state = torch.load(ckpt_path, map_location="cpu")

    # Instantiate base model
    base_model = _IsharaLSTM(
        input_size=state.get("input_size", 126),
        hidden_size=state.get("hidden_size", 128),
        num_layers=state.get("num_layers", 2),
        num_classes=state.get("num_classes", 20),
    )
    base_model.load_state_dict(state["model_state_dict"])
    logger.info("Successfully loaded pretrained 2-layer LSTM state dict.")

    # Freeze LSTM backbone
    if cfg.freeze_lstm:
        for param in base_model.lstm.parameters():
            param.requires_grad = False
        logger.info("Froze pretrained LSTM layers.")

    # Replace classifier with 56 classes
    base_model.classifier = nn.Sequential(
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden_size, cfg.num_classes),
    )

    return base_model.to(device)


def finetune_ishara_lstm(
    config: Optional[IsharaLSTMFTConfig] = None,
    quick_run: bool = False,
) -> Dict[str, Any]:
    cfg = config or IsharaLSTMFTConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"Using device: {device}")

    checkpoint_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, checkpoint_path)

    # Load dataset
    train_loader, val_loader, class_names = load_ishara_finetune_data(
        cache_path=cfg.cache_path,
        dataset_dir=cfg.dataset_dir,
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
    model = build_finetune_ishara(cfg, device)
    resumed, prev_best = resume_model_weights(model, checkpoint_path, device)

    # Optimizer
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = prev_best if resumed else 0.0
    epochs = 3 if quick_run else cfg.epochs

    history = []
    logger.info(f"Starting Ishara LSTM fine-tuning for {epochs} epochs...")

    for epoch in range(epochs):
        t0 = time.time()

        # Gradual unfreezing at epoch 12
        if cfg.unfreeze_layer2 and epoch == 12 and not quick_run:
            logger.info("--> Unfreezing LSTM layer 2...")
            # lstm parameters are named: weight_ih_l1, weight_hh_l1, bias_ih_l1, bias_hh_l1
            for name, param in model.lstm.named_parameters():
                if "l1" in name:
                    param.requires_grad = True
                    optimizer.add_param_group({"params": [param], "lr": cfg.lr_lstm})

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, mask, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=-1) == y).sum().item()
            train_total += len(y)

        train_acc = train_correct / max(1, train_total)
        train_loss /= max(1, train_total)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, mask, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (logits.argmax(dim=-1) == y).sum().item()
                val_total += len(y)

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
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": class_names,
                "input_size": 126,
                "hidden_size": cfg.hidden_size,
                "num_layers": cfg.num_layers,
                "num_classes": cfg.num_classes,
                "val_acc": val_acc,
            }, checkpoint_path)
            logger.info(f"--> Saved best Ishara model ({val_acc*100:.2f}%) to {checkpoint_path}")

    return {
        "status": "COMPLETED",
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }


if __name__ == "__main__":
    finetune_ishara_lstm()
