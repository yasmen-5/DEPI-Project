"""
Application health and diagnostic endpoint.
"""
import sys
import platform
import logging
from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


@router.get("/api/health")
def health_check():
    """Returns application status, version, and platform diagnostics."""
    gpu_available = False
    device_name = "CPU"
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            device_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "status": "healthy",
        "service": "ESL Processing Platform",
        "version": "2.0.0",
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "hardware": {
            "gpu_available": gpu_available,
            "device": device_name,
            "processor": platform.processor(),
        },
    }
