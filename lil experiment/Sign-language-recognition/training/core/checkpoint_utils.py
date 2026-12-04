"""
Shared Checkpoint Resume & Dynamic Split Seed Utilities.

Guarantees:
  1. Singular model representation: every model trains, saves, resumes, and
     serves from one canonical checkpoint under `models/<id>/weights/`.
  2. Continual retraining: when a canonical checkpoint already exists, retraining
     resumes from those learned weights instead of resetting to an untrained state.
  3. Varied splits on retrain: when retraining an existing model, a fresh random
     split seed is chosen so train/val membership and ordering vary each run.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def resolve_run_seed(
    base_seed: int,
    checkpoint_path: Optional[Path] = None,
    vary_on_retrain: bool = True,
) -> int:
    """
    Return `base_seed` on initial training, or a fresh random seed when
    retraining an existing checkpoint so the train/val split varies every run.
    """
    if vary_on_retrain and checkpoint_path is not None and checkpoint_path.exists():
        new_seed = random.SystemRandom().randint(1, 1_000_000_000)
        logger.info(
            f"Retraining existing checkpoint {checkpoint_path.name}: "
            f"using varied split seed={new_seed} (was {base_seed})."
        )
        return new_seed
    return base_seed


def resume_model_weights(
    model: nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[bool, float]:
    """
    Load weights from `checkpoint_path` into `model` if it exists and tensor shapes match.

    Returns:
        (resumed: bool, previous_best_metric: float)
    """
    if not checkpoint_path.exists():
        return False, 0.0

    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        prev_best = 0.0
        if isinstance(ckpt, dict):
            prev_best = float(ckpt.get("val_acc", ckpt.get("best_val_acc", ckpt.get("best_val_macro_f1", 0.0))))
            if "model_state_dict" in ckpt:
                state = ckpt["model_state_dict"]
            elif "state_dict" in ckpt:
                state = ckpt["state_dict"]
            else:
                state = ckpt
        else:
            state = ckpt

        clean_state = {k.replace("module.", ""): v for k, v in state.items()}
        model_dict = model.state_dict()
        compatible = {
            k: v for k, v in clean_state.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        if not compatible or len(compatible) < max(1, len(model_dict) // 2):
            logger.warning(
                f"Existing checkpoint {checkpoint_path} incompatible with current architecture "
                f"({len(compatible)}/{len(model_dict)} tensors matched); starting fresh."
            )
            return False, 0.0

        model.load_state_dict(compatible, strict=False)
        logger.info(
            f"Resumed {len(compatible)}/{len(model_dict)} weight tensors from {checkpoint_path} "
            f"(previous best metric={prev_best:.4f})."
        )
        return True, prev_best
    except Exception as e:
        logger.warning(f"Could not resume from {checkpoint_path}: {e}")
        return False, 0.0
