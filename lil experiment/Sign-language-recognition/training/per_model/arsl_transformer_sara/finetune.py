"""
Fine-tuning Pipeline for ArSL Transformer (saraaedan).

Loads official pretrained weights, selectively freezes the transformer backbone,
fine-tunes the temporal classification head for 56 ESL classes, and supports gradual unfreezing.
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
from training.per_model.arsl_transformer_sara.config import ArSLTransformerFTConfig
from training.per_model.arsl_transformer_sara.dataset import load_finetune_data
from models.arsl_transformer_sara.model import _ArSLTransformer, _load_assets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_finetune_model(cfg: ArSLTransformerFTConfig, device: torch.device) -> _ArSLTransformer:
    """
    Load official pretrained transformer and swap classification head.
    Transfers pretrained input projection and transformer encoder weights.
    """
    logger.info("Loading pretrained weights from HuggingFace...")
    weights_path = hf_hub_download(repo_id=cfg.repo_id, filename="pytorch_model.bin", local_dir=str(cfg.output_dir))
    pretrained_dict = torch.load(weights_path, map_location="cpu")

    # Create new model in temporal_flatten mode with max_seq_len frames and num_classes
    model = _ArSLTransformer(
        num_classes=cfg.num_classes,
        temporal_flatten=True,
        max_seq=cfg.max_seq_len,
    )

    # Transfer pretrained encoder weights
    model_dict = model.state_dict()

    # Copy input_proj and encoder layers (skip pos_enc because sequence length may differ)
    transferred = 0
    for k, v in pretrained_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape and not k.startswith("classifier"):
            model_dict[k] = v
            transferred += 1

    model.load_state_dict(model_dict)
    logger.info(f"Successfully transferred {transferred} pretrained weight tensors from HuggingFace backbone.")

    # Freeze backbone if requested
    if cfg.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = False
        logger.info("Froze transformer backbone. Only classification head will update.")

    return model.to(device)


def finetune_arsl_transformer(
    config: Optional[ArSLTransformerFTConfig] = None,
    quick_run: bool = False,
) -> Dict[str, Any]:
    cfg = config or ArSLTransformerFTConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_best_device()
    logger.info(f"Running on device: {device}")

    checkpoint_path = cfg.output_dir / cfg.checkpoint_name
    run_seed = resolve_run_seed(cfg.seed, checkpoint_path)

    # Load dataset
    train_loader, val_loader, class_names = load_finetune_data(
        cache_path=cfg.cache_path,
        dataset_dir=cfg.dataset_dir,
        batch_size=cfg.batch_size,
        augment=cfg.augment,
        max_seq_len=cfg.max_seq_len,
        val_split=cfg.val_split,
        seed=run_seed,
    )
    cfg.num_classes = len(class_names)

    # Save class list
    classes_file = cfg.output_dir / "classes.json"
    with open(classes_file, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # Build model & resume existing weights if present
    model = build_finetune_model(cfg, device)
    resumed, prev_best = resume_model_weights(model, checkpoint_path, device)

    # Separate parameter groups for differential learning rates
    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier") and p.requires_grad]
    optimizer = AdamW(head_params, lr=cfg.lr_head, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = prev_best if resumed else 0.0
    epochs = 3 if quick_run else cfg.epochs

    history = []

    logger.info(f"Starting fine-tuning for {epochs} epochs...")
    for epoch in range(epochs):
        t0 = time.time()

        # Gradual unfreezing: unfreeze top encoder layer at epoch 15
        if cfg.unfreeze_last_layer and epoch == 15 and not quick_run:
            logger.info("--> Gradual Unfreezing: Enabling gradients for encoder layer 2...")
            for name, param in model.encoder.layers[2].named_parameters():
                param.requires_grad = True
            optimizer.add_param_group({"params": model.encoder.layers[2].parameters(), "lr": cfg.lr_backbone})

        # Train epoch
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, mask, y in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, mask)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=-1) == y).sum().item()
            train_total += len(y)

        train_acc = train_correct / max(1, train_total)
        train_loss /= max(1, train_total)

        # Validation epoch
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, mask, y in val_loader:
                x, mask, y = x.to(device), mask.to(device), y.to(device)
                logits = model(x, mask)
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
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"--> Saved best fine-tuned model ({val_acc*100:.2f}%) to {checkpoint_path}")

    return {
        "status": "COMPLETED",
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }


if __name__ == "__main__":
    finetune_arsl_transformer()
