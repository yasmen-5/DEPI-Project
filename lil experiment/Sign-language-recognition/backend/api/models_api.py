"""
Model information API.
Returns loaded model metadata or empty list if no models are configured.
Includes GET/POST /api/models/active for active model set management.
"""
import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
router = APIRouter(prefix="/api/models", tags=["Models"])


class ActiveModelRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_ids: List[str]


@router.get("")
def list_models(request: Request):
    """List all currently loaded recognition models with their config details and input_spec."""
    registry = request.app.state.model_registry
    configs = getattr(request.app.state, "model_configs", {})
    models = registry.all()
    active_ids = getattr(request.app.state, "active_model_ids", set())

    result = []
    for mid, model in models.items():
        cfg = configs.get(mid, {})
        is_ready = bool(getattr(model, "is_ready", True))
        load_status = getattr(
            model,
            "load_status",
            "ready" if is_ready else "unavailable",
        )

        # Dynamically read the model's declared input spec
        spec_dict = None
        if load_status != "not_loaded":
            try:
                spec = model.input_spec
                spec_dict = {
                    "input_type": spec.input_type,
                    "min_frames": spec.min_frames,
                    "target_frames": spec.target_frames,
                    "spatial_size": list(spec.spatial_size) if spec.spatial_size else None,
                    "extra_dims": spec.extra_dims,
                }
            except Exception:
                spec_dict = None

        load_error = getattr(model, "load_error", None)
        failure_type = getattr(model, "failure_type", None)
        dev_obj = getattr(model, "device", None)
        device_str = str(dev_obj) if dev_obj is not None else "cpu"
        checkpoint_exists = None
        if is_ready or failure_type == "incompatible_checkpoint":
            checkpoint_exists = True
        elif failure_type == "missing_checkpoint":
            checkpoint_exists = False

        meta_cfg = {}
        cfg_rel = cfg.get("path")
        if cfg_rel:
            cfg_json = PROJECT_ROOT / cfg_rel / "config.json"
            if cfg_json.exists():
                try:
                    with open(cfg_json, "r", encoding="utf-8") as mf:
                        meta_cfg = json.load(mf)
                except Exception:
                    meta_cfg = {}

        input_type = cfg.get("input", "unknown")
        landmarks = cfg.get("landmarks", [])
        if input_type in ("video_window", "frame_sequence", "original_video"):
            data_type = "raw_video"
        elif "pose" in landmarks and "hands" in landmarks:
            data_type = "hand_and_body_landmarks"
        elif "hands" in landmarks:
            data_type = "hand_landmarks"
        elif "pose" in landmarks:
            data_type = "full_body_landmarks"
        else:
            data_type = "extracted_features"
        task = cfg.get("task", "word" if "word" in str(cfg.get("name", "")).lower() else "sign")
        architecture = meta_cfg.get("architecture") or cfg.get("architecture") or type(model).__name__
        hardware = cfg.get("device", "cpu")
        if isinstance(hardware, (list, tuple)):
            hardware = list(hardware)
        elif hardware not in ("cpu", "gpu", "cpu_or_gpu"):
            hardware = "cpu"

        result.append({
            "id": mid,
            "name": cfg.get("name", mid),
            "input": cfg.get("input", "unknown"),
            "supports_sliding_window": "sliding_window" in cfg.get("processing", []),
            "sliding_window_enabled": "sliding_window" in cfg.get("processing", []),
            "continuous_input": cfg.get("continuous_input"),
            "supports_overlay": (
                cfg.get("input") in ("video_window", "frame_sequence", "individual_frame")
                and "landmark_extraction" not in cfg.get("processing", [])
                and cfg.get("overlay") is True
            ),
            "landmarks": cfg.get("landmarks", ["all"]),
            "processing": cfg.get("processing", []),
            "window": cfg.get("window", {}),
            "class": type(model).__name__,
            "loaded": is_ready,
            "status": load_status,
            "checkpoint_exists": checkpoint_exists,
            "load_duration_ms": getattr(model, "load_duration_ms", None),
            "device": device_str,
            "architecture": meta_cfg.get("architecture"),
            "modality": meta_cfg.get("modality"),
            "parameter_count": meta_cfg.get("parameter_count"),
            "datasets": meta_cfg.get("datasets"),
            "supported_operations": meta_cfg.get("supported_operations"),
            "error": load_error,
            "failure_type": failure_type,
            "config": getattr(model, "config", {}),
            "input_spec": spec_dict,
            "model_id": mid,
            "version": meta_cfg.get("version", cfg.get("version", "1")),
            "architecture": architecture,
            "input_type": input_type,
            "data_type": data_type,
            "device": hardware,
            "required_dependencies": cfg.get("dependencies", meta_cfg.get("required_dependencies", [])),
            "recognition_task": task,
            "runtime_status": (
                "active"
                if mid in active_ids and is_ready
                else "loaded"
                if is_ready and load_status == "ready"
                else load_status
            ),
        })

    return {"count": len(models), "models": result}


@router.get("/active")
def get_active_models(request: Request):
    """Return the currently active model IDs (empty = all active)."""
    active_ids: set = getattr(request.app.state, "active_model_ids", set())
    return {
        "active_model_ids": sorted(active_ids),
        "all_active": len(active_ids) == 0,
    }


@router.post("/active")
def set_active_models(body: ActiveModelRequest, request: Request):
    """
    Load and activate selected models. An empty list explicitly requests all models.
    """
    registry = request.app.state.model_registry
    requested_ids = list(dict.fromkeys(body.model_ids or registry.ids()))
    unknown_ids = sorted(set(requested_ids) - set(registry.ids()))
    if unknown_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model ID(s): {', '.join(unknown_ids)}",
        )

    ready_ids = []
    load_errors = []
    for model_id in requested_ids:
        model = registry.ensure_loaded(model_id)
        if model is not None and getattr(model, "is_ready", True):
            ready_ids.append(model_id)
        else:
            load_errors.append({
                "model_id": model_id,
                "error": getattr(model, "load_error", "Model could not be loaded."),
                "failure_type": getattr(model, "failure_type", None),
            })

    if not ready_ids:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "None of the requested models could be loaded.",
                "load_errors": load_errors,
            },
        )

    # Preserve the empty-set convention only when all requested models loaded.
    new_set = set() if not body.model_ids and not load_errors else set(ready_ids)
    request.app.state.active_model_ids = new_set
    return {
        "active_model_ids": sorted(new_set),
        "all_active": len(new_set) == 0,
        "load_errors": load_errors,
    }
