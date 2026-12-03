"""
Evaluation & Model Training API.

Provides backend endpoints to:
  1. Benchmark models on labeled test datasets (accuracy, precision, recall, F1, confusion matrix).
  2. Train and export new Scikit-Learn/Joblib models on landmark data.
  3. Hot-register trained models into the running application.
"""
import os
import json
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from fastapi import APIRouter, Request, HTTPException, UploadFile, File, Form
import numpy as np

from backend.evaluation.benchmark import DatasetLoader, run_benchmark
from backend.learning.prototype_learner import extract_video_representation
from training.scripts.joblib_trainer import train_joblib_classifier
from backend.registry.loader import load_models
from backend.config.storage import (
    PROJECT_ROOT as STORAGE_PROJECT_ROOT,
    MODELS_ROOT,
    TRAINING_SAMPLES_ROOT,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/evaluation", tags=["Evaluation & Training"])

PROJECT_ROOT = STORAGE_PROJECT_ROOT
TEMPORAL_SEQUENCE_SHAPE = (30, 75, 3)


def _load_saved_video_sequences(root: Path, label_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load model-independent temporal landmark sequences saved by video learning."""
    if not root.is_dir():
        raise FileNotFoundError(f"Training-sample directory does not exist: {root}")

    records: List[Dict[str, Any]] = []
    for metadata_path in sorted(root.glob("*/.metadata/*.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid training sample metadata: {metadata_path}")
            label = str(metadata.get("label", "")).strip()
            if label_filter and label != label_filter:
                continue
            feature_name = metadata["features_file"]
            feature_path = (root / feature_name).resolve()
            if not feature_path.is_relative_to(root.resolve()):
                raise ValueError(f"Feature path escapes the dataset directory: {feature_name}")

            feature_info = metadata.get("feature_extraction")
            if not isinstance(feature_info, dict):
                feature_info = {}
            if feature_info.get("pipeline") != "temporal_landmarks_75_v3":
                video_name = metadata.get("training_video")
                if not isinstance(video_name, str):
                    raise ValueError(
                        f"Saved sample {metadata_path} uses an outdated feature pipeline and has no source video for migration."
                    )
                video_path = (root / video_name).resolve()
                if not video_path.is_relative_to(root.resolve()) or not video_path.is_file():
                    raise ValueError(
                        f"Saved sample {metadata_path} uses an outdated feature pipeline and its source video is unavailable."
                    )
                representation = extract_video_representation(str(video_path))
                sequence_to_save = np.asarray(representation["sequence"], dtype=np.float32)
                feature_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="wb", suffix=".npz", dir=feature_path.parent, delete=False
                ) as temporary_features:
                    temporary_feature_path = Path(temporary_features.name)
                    np.savez_compressed(
                        temporary_features,
                        sequence=sequence_to_save,
                        embedding=np.asarray(representation["embedding"], dtype=np.float32),
                    )
                os.replace(temporary_feature_path, feature_path)
                metadata["feature_extraction"] = {
                    "pipeline": "temporal_landmarks_75_v3",
                    "extractor": "persistent_mediapipe_video_mode",
                    "target_frames": 30,
                    "sampling_fps": 15,
                    "window_seconds": 2,
                    "landmark_shape": list(sequence_to_save.shape),
                    "classifier_feature_dimension": int(sequence_to_save.size),
                    "classifier_features": "ordered_normalized_landmark_positions",
                }
                metadata["sampled_frames"] = int(representation["sampled_frames"])
                metadata["source_frames"] = int(representation["total_source_frames"])
                metadata["landmark_stats"] = representation["landmark_stats"]
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".json", dir=metadata_path.parent, delete=False
                ) as temporary_metadata:
                    temporary_metadata.write(json.dumps(metadata, ensure_ascii=False, indent=2))
                    temporary_metadata_path = Path(temporary_metadata.name)
                os.replace(temporary_metadata_path, metadata_path)

            with np.load(feature_path, allow_pickle=False) as feature_data:
                sequence = np.asarray(feature_data["sequence"], dtype=np.float32)
            if sequence.shape != TEMPORAL_SEQUENCE_SHAPE or not label or not np.isfinite(sequence).all():
                logger.warning("Skipping invalid temporal sample metadata: %s", metadata_path)
                continue
            expected_feature_info = {
                "pipeline": "temporal_landmarks_75_v3",
                "extractor": "persistent_mediapipe_video_mode",
                "target_frames": 30,
                "sampling_fps": 15,
                "window_seconds": 2,
                "landmark_shape": list(sequence.shape),
                "classifier_feature_dimension": int(sequence.size),
                "classifier_features": "ordered_normalized_landmark_positions",
            }
            current_feature_info = metadata.get("feature_extraction")
            if not isinstance(current_feature_info, dict):
                current_feature_info = {}
            if any(current_feature_info.get(key) != value for key, value in expected_feature_info.items()):
                metadata["feature_extraction"] = expected_feature_info
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".json", dir=metadata_path.parent, delete=False
                ) as temporary_metadata:
                    temporary_metadata.write(json.dumps(metadata, ensure_ascii=False, indent=2))
                    temporary_metadata_path = Path(temporary_metadata.name)
                os.replace(temporary_metadata_path, metadata_path)
            records.append({"label": label, "sequence": sequence})
        except (OSError, KeyError, json.JSONDecodeError):
            logger.exception("Could not load saved temporal sample: %s", metadata_path)
            continue

    if not records:
        raise ValueError(f"No valid labeled temporal landmark samples were found in {root}.")
    return records


class BenchmarkRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str = Field(default="all", description="Model ID to evaluate, or 'all'")
    dataset_path: str = Field(..., description="Absolute or relative path to labeled dataset folder or JSON file")
    max_samples: Optional[int] = Field(default=None, description="Max samples to evaluate")


class TrainJoblibRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str = Field(..., description="Unique model identifier")
    display_name: Optional[str] = Field(default=None, description="Human readable display name")
    data_path: Optional[str] = Field(default=None, description="Path to labeled landmark JSON/NPZ on disk")
    samples: Optional[List[Dict[str, Any]]] = Field(default=None, description="Inline list of {'label': '...', 'landmarks': [...]}")
    label: Optional[str] = Field(default=None, description="Optional saved-video class filter")
    classifier_type: str = Field(default="svm", description="Custom video algorithm: knn, svm, mlp, similarity, decision_tree")
    register_live: bool = Field(default=True, description="Hot-register the newly trained model immediately")
    target_frames: int = Field(default=30, ge=15, le=30)
    confidence_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    n_neighbors: Optional[int] = Field(default=5, ge=1, le=50)
    svm_c: Optional[float] = Field(default=10.0, gt=0)
    svm_kernel: Optional[str] = Field(default="rbf")
    n_estimators: Optional[int] = Field(default=100, ge=10, le=1000)
    max_depth: Optional[int] = Field(default=None, ge=1, le=100)
    min_samples_leaf: int = Field(default=1, ge=1, le=50)
    mlp_hidden: Optional[List[int]] = Field(default=[128, 64], min_length=1, max_length=3)
    mlp_max_iter: Optional[int] = Field(default=300, ge=50, le=3000)


@router.get("/models")
def list_evaluable_models(request: Request):
    """List all registered models eligible for evaluation."""
    registry = request.app.state.model_registry
    configs = request.app.state.model_configs

    result = []
    for mid in registry.ids():
        m = registry.get(mid)
        cfg = configs.get(mid, {})
        is_ready = m is not None and bool(getattr(m, "is_ready", True))
        load_status = getattr(m, "load_status", "ready" if is_ready else "unavailable")
        spec = m.input_spec if m is not None and load_status != "not_loaded" else None
        result.append({
            "id": mid,
            "name": cfg.get("name", mid),
            "family": cfg.get("model_family", "production"),
            "input_type": spec.input_type if spec else cfg.get("input", "unknown"),
            "target_frames": spec.target_frames if spec else None,
            "spatial_size": spec.spatial_size if spec else None,
            "status": load_status,
        })
    return {"models": result}


@router.post("/benchmark")
def benchmark_models(request: Request, body: BenchmarkRequest):
    """
    Run benchmark evaluation on labeled data through the backend.
    Accepts dataset folder (with class subfolders) or JSON dataset file.
    """
    registry = request.app.state.model_registry
    configs = request.app.state.model_configs

    # Resolve dataset path
    ds_path = Path(body.dataset_path)
    if not ds_path.is_absolute():
        ds_path = PROJECT_ROOT / ds_path

    if not ds_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset path does not exist: {body.dataset_path}")

    # Load dataset
    try:
        if ds_path.is_dir():
            dataset = DatasetLoader.load_from_directory(ds_path, max_samples=body.max_samples)
        elif ds_path.suffix.lower() == ".json":
            dataset = DatasetLoader.load_from_json(ds_path, max_samples=body.max_samples)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported dataset format: {ds_path.suffix}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load dataset: {e}")

    if not dataset:
        raise HTTPException(status_code=400, detail="Dataset is empty or contains no valid samples.")

    target_ids = registry.ids() if body.model_id == "all" else [body.model_id]
    valid_ids = []
    load_errors = []
    for model_id in target_ids:
        if model_id not in registry.ids():
            continue
        model = registry.ensure_loaded(model_id)
        if model is not None and getattr(model, "is_ready", True):
            valid_ids.append(model_id)
        else:
            load_errors.append({
                "model_id": model_id,
                "error": getattr(model, "load_error", "Model could not be loaded."),
            })

    if not valid_ids:
        if load_errors:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": f"No usable model is available for '{body.model_id}'.",
                    "load_errors": load_errors,
                },
            )
        raise HTTPException(status_code=400, detail=f"No matching active models found for id '{body.model_id}'.")

    results = {}
    for mid in valid_ids:
        model = registry.get(mid)
        cfg = configs.get(mid, {"id": mid})
        res = run_benchmark(mid, dataset, model, cfg)
        results[mid] = res

    return {
        "dataset_path": str(ds_path),
        "total_evaluated_samples": len(dataset),
        "results": results,
        "load_errors": load_errors,
    }


@router.post("/train-joblib")
def train_joblib_endpoint(request: Request, body: TrainJoblibRequest):
    """
    Train a Scikit-Learn / Joblib classifier from landmark data directly in the backend.
    Saves artifacts to models/<model_id>/ and optionally registers it into the live app.
    """
    if not body.data_path and not body.samples:
        body.data_path = str(getattr(request.app.state, "training_samples_dir", TRAINING_SAMPLES_ROOT))

    model_id = body.model_id.strip()
    if not model_id or not model_id[0].isalnum() or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in model_id
    ):
        raise HTTPException(status_code=400, detail="Model ID may contain only letters, numbers, underscores, and hyphens.")

    data_source = body.samples if body.samples is not None else body.data_path
    if isinstance(data_source, str):
        p = Path(data_source)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_dir():
            try:
                data_source = _load_saved_video_sequences(p, label_filter=body.label)
            except (FileNotFoundError, ValueError) as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        else:
            data_source = p

    model_dir = MODELS_ROOT / model_id
    if model_dir.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Model ID '{model_id}' already has saved artifacts. Choose a new ID to preserve model independence.",
        )
    try:
        train_res = train_joblib_classifier(
            data_source=data_source,
            output_dir=model_dir,
            model_name=model_id,
            classifier_type=body.classifier_type,
            n_neighbors=int(body.n_neighbors or 5),
            svm_c=float(body.svm_c or 10.0),
            svm_kernel=body.svm_kernel or "rbf",
            n_estimators=int(body.n_estimators or 100),
            max_depth=body.max_depth,
            min_samples_leaf=body.min_samples_leaf,
            mlp_hidden=tuple(body.mlp_hidden or [128, 64]),
            mlp_max_iter=int(body.mlp_max_iter or 300),
            target_frames=body.target_frames,
            display_name=body.display_name,
            confidence_threshold=body.confidence_threshold,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Training failed: {e}")

    # Hot-load into running application if requested
    if body.register_live:
        try:
            import importlib.util
            entry_file = model_dir / "model.py"
            module_name = f"user_model_{model_id}"
            spec = importlib.util.spec_from_file_location(module_name, str(entry_file))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                # Find RecognitionModel subclass
                from backend.registry.interface import RecognitionModel
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if isinstance(attr, type) and issubclass(attr, RecognitionModel) and attr is not RecognitionModel:
                        instance = attr({"threshold": body.confidence_threshold})
                        request.app.state.model_registry.register(instance)
                        temporal_input = train_res.get("input_type") == "landmark_window"
                        target_frames = int(train_res.get("target_frames") or body.target_frames)
                        request.app.state.model_configs[model_id] = {
                            "id": model_id,
                            "name": body.display_name or f"Custom Joblib ({model_id})",
                            "model_family": "custom_video_classifier",
                            "enabled": True,
                            "path": f"models/{model_id}",
                            "input": "landmark_window" if temporal_input else "individual_frame",
                            "landmarks": ["pose", "hands"] if temporal_input else ["hands"],
                            "processing": (
                                ["frame_sampling", "landmark_extraction", "sliding_window"]
                                if temporal_input
                                else ["frame_sampling", "landmark_extraction"]
                            ),
                            "window": {"fps": 15, "size": target_frames, "stride": 4} if temporal_input else {},
                            "min_window_frames": target_frames if temporal_input else 1,
                            "resample_short_windows": False,
                            "config": {"threshold": body.confidence_threshold, "sampling_interval": 1},
                        }
                        train_res["registered_live"] = True
                        if body.register_live:
                            active_ids = set(getattr(request.app.state, "active_model_ids", set()) or set())
                            active_ids.add(model_id)
                            request.app.state.active_model_ids = active_ids
                        break
        except Exception as e:
            logger.warning(f"Failed to hot-register model '{model_id}': {e}")
            train_res["registered_live"] = False
            train_res["registration_warning"] = str(e)

    return train_res


def _read_custom_model_metadata(model_id: str) -> tuple[Path, Dict[str, Any]]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", model_id):
        raise HTTPException(status_code=400, detail="Invalid custom model ID.")
    root = MODELS_ROOT.resolve()
    model_dir = (MODELS_ROOT / model_id).resolve()
    if not model_dir.is_relative_to(root) or not model_dir.is_dir():
        raise HTTPException(status_code=404, detail="Custom classifier not found.")
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.is_file():
        raise HTTPException(status_code=404, detail="Custom classifier metadata not found.")
    try:
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=500, detail=f"Could not read custom classifier metadata: {error}") from error
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=500, detail="Custom classifier metadata must be a JSON object.")
    if metadata.get("model_id") != model_id:
        raise HTTPException(status_code=500, detail="Custom classifier metadata does not match its directory.")
    if metadata.get("model_family") != "custom_video_classifier":
        raise HTTPException(status_code=404, detail="This model is not a user-trained video classifier.")
    return model_dir, metadata


@router.get("/custom-models")
def list_custom_video_models() -> Dict[str, Any]:
    """List only independently trained video classifiers, never production models."""
    models = []
    if not MODELS_ROOT.is_dir():
        return {"models": models}
    for metadata_path in sorted(MODELS_ROOT.glob("*/metadata.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Skipping unreadable model metadata: %s", metadata_path)
            continue
        if not isinstance(metadata, dict):
            logger.warning("Skipping non-object model metadata: %s", metadata_path)
            continue
        if metadata.get("model_family") != "custom_video_classifier":
            continue
        model_id = metadata.get("model_id")
        if not isinstance(model_id, str) or metadata_path.parent.name != model_id:
            logger.warning("Skipping custom classifier with mismatched model ID: %s", metadata_path)
            continue
        preprocessing = metadata.get("preprocessing")
        if not isinstance(preprocessing, dict):
            preprocessing = {}
        models.append({
            "id": model_id,
            "name": metadata.get("display_name", model_id),
            "algorithm": metadata.get("classifier_type", "unknown"),
            "classes": metadata.get("classes", []),
            "num_classes": metadata.get("num_classes", 0),
            "training_samples": metadata.get("training_samples", 0),
            "target_frames": preprocessing.get("window_frames", 30),
            "confidence_threshold": metadata.get("confidence_threshold", 0.05),
            "train_accuracy": metadata.get("train_acc"),
            "evaluation_accuracy": metadata.get("test_acc"),
            "evaluation_method": metadata.get("evaluation_method"),
        })
    return {"models": models}


@router.delete("/custom-models/{model_id}")
def delete_custom_video_model(model_id: str, request: Request) -> Dict[str, Any]:
    """Remove a user-trained classifier only after verifying its metadata marker."""
    model_dir, _ = _read_custom_model_metadata(model_id)
    registry = request.app.state.model_registry
    registry.unregister(model_id)
    request.app.state.model_configs.pop(model_id, None)
    active_ids = set(getattr(request.app.state, "active_model_ids", set()) or set())
    active_ids.discard(model_id)
    request.app.state.active_model_ids = active_ids
    shutil.rmtree(model_dir)
    return {"deleted_model_id": model_id}


@router.post("/custom-models/{model_id}/predict")
async def predict_video_with_custom_model(
    model_id: str,
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None, ge=0.0, le=1.0),
) -> Dict[str, Any]:
    """Run a video through the exact temporal adapter saved with a custom classifier."""
    model_dir, metadata = _read_custom_model_metadata(model_id)
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo", "video/x-matroska"}:
        raise HTTPException(status_code=400, detail="Upload an MP4, WebM, MOV, or AVI video.")
    suffix = Path(file.filename or "sample.mp4").suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
        suffix = ".mp4"
    payload = await file.read(500 * 1024 * 1024 + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(payload) > 500 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds the 500 MB upload limit.")

    import importlib.util
    from backend.registry.interface import RecognitionModel

    entry_file = model_dir / "model.py"
    spec = importlib.util.spec_from_file_location(f"user_model_{model_id}_video_test", entry_file)
    if spec is None or spec.loader is None:
        raise HTTPException(status_code=500, detail="Could not load the saved custom classifier adapter.")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        model_class = next(
            attr
            for attr in vars(module).values()
            if isinstance(attr, type) and issubclass(attr, RecognitionModel) and attr is not RecognitionModel
        )
    except (OSError, StopIteration, ImportError, AttributeError) as error:
        raise HTTPException(status_code=500, detail=f"Could not load custom classifier: {error}") from error

    saved_threshold = float(metadata.get("confidence_threshold", 0.05))
    model = model_class({"threshold": saved_threshold if threshold is None else threshold})
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_video:
            temporary_video.write(payload)
            temporary_path = Path(temporary_video.name)
        representation = extract_video_representation(
            str(temporary_path),
            target_frames=30,
            include_landmarks=True,
        )
        prediction = model.predict(representation["landmark_window"])
        return {
            "model_id": model_id,
            "algorithm": metadata.get("classifier_type"),
            "label": prediction.label,
            "confidence": prediction.confidence,
            "status": prediction.status,
            "error_message": prediction.error_message,
            "top_candidates": prediction.top_candidates,
            "video_frames": representation["sampled_frames"],
            "window_frames": metadata.get("preprocessing", {}).get("window_frames", 30),
        }
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=f"Video inference failed: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
