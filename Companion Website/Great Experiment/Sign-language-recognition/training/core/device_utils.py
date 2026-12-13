"""
Shared GPU / Accelerator Device Selection Utility.

Supports:
  1. NVIDIA CUDA (verified with a quick kernel smoke-test so driver/arch mismatches
     fail cleanly instead of crashing mid-epoch).
     Note: NVIDIA Quadro RTX 3000 (Turing, sm_75) is fully supported by PyTorch
     cu121 / cu124 wheels on Windows.
  2. DirectML (`torch-directml`) on Windows if installed when CUDA is unavailable.
  3. Safe fallback to CPU.
"""
from __future__ import annotations

import logging
import torch

logger = logging.getLogger(__name__)
_LOGGED_ONCE = False


def get_best_device(prefer_gpu: bool = True) -> torch.device:
    """Return the best verified compute device (CUDA -> DirectML -> CPU)."""
    global _LOGGED_ONCE

    if prefer_gpu and torch.cuda.is_available():
        try:
            dev = torch.device("cuda")
            # Smoke-test kernel execution (catches sm_XX mismatch or bad driver)
            a = torch.ones((2, 2), device=dev)
            _ = (a @ a).sum().item()
            torch.backends.cudnn.benchmark = True
            if not _LOGGED_ONCE:
                name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                logger.info(f"Using CUDA GPU: {name} ({vram_gb:.1f} GB VRAM)")
                _LOGGED_ONCE = True
            return dev
        except Exception as e:
            logger.warning(f"CUDA reported available but kernel test failed ({e}); falling back.")

    if prefer_gpu:
        try:
            import torch_directml  # type: ignore

            dev = torch_directml.device()
            if not _LOGGED_ONCE:
                logger.info("Using DirectML GPU accelerator.")
                _LOGGED_ONCE = True
            return dev
        except ImportError:
            pass

    if not _LOGGED_ONCE:
        logger.info(
            "Using CPU (torch.cuda.is_available()=False). "
            "For NVIDIA Quadro RTX 3000, install CUDA-enabled PyTorch: "
            "pip install --upgrade --force-reinstall torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu124"
        )
        _LOGGED_ONCE = True
    return torch.device("cpu")
