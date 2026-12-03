"""Central paths for project data and artifacts."""
from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _configured_path(environment_name: str, default: Path) -> Path:
    configured = os.environ.get(environment_name)
    if not configured:
        return default
    path = Path(configured).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


DATA_ROOT = _configured_path("ESL_DATA_DIR", PROJECT_ROOT / "data")
DATASETS_ROOT = DATA_ROOT / "videos"
KARSL_DATASETS_ROOT = DATA_ROOT / "karsl502" / "training"
TRAINING_SAMPLES_ROOT = DATA_ROOT / "training_samples"
CACHE_ROOT = DATA_ROOT / "cache"
MODELS_ROOT = _configured_path("ESL_MODELS_DIR", PROJECT_ROOT / "models")
LOGS_ROOT = _configured_path("ESL_LOG_DIR", PROJECT_ROOT / "logs")
UPLOADS_ROOT = DATA_ROOT / "uploads"
PROTOTYPE_REFERENCES_PATH = DATA_ROOT / "video_learning" / "references.json"
FRONTEND_DIST_ROOT = PROJECT_ROOT / "frontend" / "dist"
KARSL_ASSET_DIR = DATA_ROOT / "karsl502" / "assets"

