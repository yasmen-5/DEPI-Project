"""
Video-Based Learning / Custom Model Training API.

Provides endpoints for:
- Multi-example class learning (adding examples to classes, centroid updates)
- Listing classes and individual examples
- Deleting classes or examples
- Testing query videos against learned custom classes
- Toggling the custom model in the main Recognition Platform
"""
from __future__ import annotations

import os
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
import numpy as np
import cv2

from backend.learning.prototype_learner import (
    CustomVideoModelRecognizer,
    PrototypeLearner,
    extract_video_representation,
)
from backend.config.storage import TRAINING_SAMPLES_ROOT, DATASETS_ROOT
from training.core.dataset_utils import check_video_readable

router = APIRouter(prefix="/api/learning", tags=["Video-Based Learning"])
logger = logging.getLogger(__name__)

ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/avi", "video/quicktime", "video/x-matroska"}
MAX_TRAINING_SAMPLE_BYTES = 500 * 1024 * 1024
DEFAULT_TRAINING_SAMPLE_ROOT = TRAINING_SAMPLES_ROOT


def _get_learner(request: Request) -> PrototypeLearner:
    app = getattr(request, "app", request)
    learner = getattr(app.state, "prototype_learner", None)
    if learner is None:
        learner = PrototypeLearner()
        app.state.prototype_learner = learner
    return learner


def _get_training_sample_root(request: Request) -> Path:
    app = getattr(request, "app", request)
    root = getattr(app.state, "training_samples_dir", DEFAULT_TRAINING_SAMPLE_ROOT)
    return Path(root).expanduser().resolve()


def _validate_training_label(label: str) -> str:
    clean_label = label.strip()
    windows_device_name = clean_label.split(".", 1)[0].upper()
    if (
        not clean_label
        or clean_label in {".", ".."}
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', clean_label)
        or clean_label.endswith((".", " "))
        or windows_device_name in {"CON", "PRN", "AUX", "NUL"}
        or re.fullmatch(r"(COM|LPT)[1-9]", windows_device_name) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="Label must be a non-empty class name without filesystem-reserved characters.",
        )
    if len(clean_label) > 100:
        raise HTTPException(status_code=400, detail="Label must be 100 characters or fewer.")
    return clean_label


def _transcode_training_video(source: Path, target: Path) -> None:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="FFmpeg is required to prepare training samples as MP4.",
        ) from error

    try:
        result = subprocess.run(
            [
                get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(target),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired as error:
        raise HTTPException(
            status_code=422,
            detail="Video conversion exceeded the 180-second processing limit.",
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Could not start the video transcoder: {error}",
        ) from error
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        message = result.stderr.strip() or "FFmpeg produced no MP4 output."
        raise HTTPException(status_code=422, detail=f"Could not convert video to training MP4: {message}")


def _feature_summary(rep: Dict[str, Any]) -> Dict[str, Any]:
    sequence = np.asarray(rep["sequence"], dtype=np.float32)
    embedding = np.asarray(rep["embedding"], dtype=np.float32)
    return {
        "pipeline": "temporal_landmarks_75_v3",
        "extractor": "persistent_mediapipe_video_mode",
        "target_frames": int(sequence.shape[0]),
        "sampling_fps": 15,
        "window_seconds": 2,
        "landmark_shape": list(sequence.shape),
        "embedding_dimension": int(embedding.size),
        "classifier_feature_dimension": int(sequence.size),
        "classifier_features": "ordered_normalized_landmark_positions",
    }


def _video_properties(path: Path) -> Dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise HTTPException(status_code=422, detail="Training MP4 could not be opened for metadata inspection.")
    try:
        values = {
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "frame_count": float(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": float(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()
    fps = values["fps"] if np.isfinite(values["fps"]) and values["fps"] > 0 else None
    frame_count = int(values["frame_count"]) if np.isfinite(values["frame_count"]) else 0
    width = int(values["width"]) if np.isfinite(values["width"]) else 0
    height = int(values["height"]) if np.isfinite(values["height"]) else 0
    return {
        "fps": fps,
        "duration_seconds": frame_count / fps if fps is not None and frame_count > 0 else None,
        "frame_count": frame_count,
        "width": width or None,
        "height": height or None,
    }


def _load_training_samples(root: Path) -> List[Dict[str, Any]]:
    samples = []
    for metadata_path in sorted(root.glob("*/.metadata/*.json")):
        try:
            sample = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("Could not read training sample metadata: %s", metadata_path)
            continue
        if isinstance(sample, dict):
            samples.append(sample)
    return sorted(samples, key=lambda sample: float(sample.get("created_at") or 0), reverse=True)


def _load_sample_features(root: Path, sample: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    feature_name = sample.get("features_file")
    if not isinstance(feature_name, str):
        raise HTTPException(status_code=500, detail="Saved training sample metadata is invalid.")
    feature_path = (root / feature_name).resolve()
    if not feature_path.is_relative_to(root):
        raise HTTPException(status_code=500, detail="Saved training sample feature path is invalid.")
    try:
        with np.load(feature_path) as feature_data:
            embedding = np.asarray(feature_data["embedding"], dtype=np.float32)
            sequence = np.asarray(feature_data["sequence"], dtype=np.float32)
    except (OSError, KeyError, ValueError) as error:
        logger.exception("Could not load saved training features: %s", feature_path)
        raise HTTPException(
            status_code=500,
            detail=f"Could not load features for saved sample {sample.get('sample_id', 'unknown')}.",
        ) from error
    return embedding, sequence


def _index_training_sample(request: Request, sample: Dict[str, Any]) -> None:
    root = _get_training_sample_root(request)
    label = sample.get("label")
    sample_id = sample.get("sample_id")
    if not isinstance(label, str) or not isinstance(sample_id, str):
        raise HTTPException(status_code=500, detail="Saved training sample metadata is invalid.")
    embedding, sequence = _load_sample_features(root, sample)
    learner = _get_learner(request)
    try:
        learner.add_training_reference(
            sample_id=sample_id,
            label=label,
            filename=str(sample.get("original_filename") or ""),
            embedding=embedding,
            sequence=sequence,
            created_at=float(sample.get("created_at") or time.time()),
        )
    except ValueError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not prepare saved video for continuous recognition: {error}",
        ) from error


def _sync_training_samples_to_learner(request: Request) -> int:
    samples = _load_training_samples(_get_training_sample_root(request))
    for sample in samples:
        _index_training_sample(request, sample)
    return len(samples)


def _store_training_sample(
    root: Path,
    label: str,
    filename: str,
    content: bytes,
    algorithm: str = "svm",
    model_id: str = "custom_esl_classifier",
) -> Dict[str, Any]:
    sample_id = uuid.uuid4().hex
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".webm", ".avi", ".mov", ".mkv"}:
        suffix = ".mp4"

    root.mkdir(parents=True, exist_ok=True)
    staging_parent = root.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".esl-training-sample-{sample_id}-", dir=staging_parent))
    source_path = staging / f"source{suffix}"
    canonical_path = staging / "canonical.mp4"
    try:
        source_path.write_bytes(content)
        _transcode_training_video(source_path, canonical_path)
        if not check_video_readable(canonical_path):
            raise HTTPException(
                status_code=422,
                detail="Video was converted but cannot be decoded by the training pipeline.",
            )
        video_info = _video_properties(canonical_path)
        try:
            rep = extract_video_representation(str(canonical_path))
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=f"Could not extract diagnostic features from video: {error}",
            ) from error
        sequence = np.asarray(rep["sequence"], dtype=np.float32)
        embedding = np.asarray(rep["embedding"], dtype=np.float32)

        class_root = Path(label)
        relative_video = class_root / f"{sample_id}.mp4"
        relative_original = class_root / ".originals" / f"{sample_id}{suffix}"
        relative_features = class_root / ".features" / f"{sample_id}.npz"
        relative_metadata = class_root / ".metadata" / f"{sample_id}.json"
        video_target = root / relative_video
        original_target = root / relative_original
        feature_target = root / relative_features
        metadata_target = root / relative_metadata

        for directory in (
            video_target.parent,
            original_target.parent,
            feature_target.parent,
            metadata_target.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        npz_temp = staging / "features.npz"
        with npz_temp.open("wb") as feature_file:
            np.savez_compressed(
                feature_file,
                sequence=sequence,
                embedding=embedding,
            )
        feature_info = _feature_summary(rep)
        metadata = {
            "sample_id": sample_id,
            "label": label,
            "model_id": model_id,
            "algorithm": algorithm,
            "created_at": time.time(),
            "original_filename": Path(filename).name,
            "source_video": relative_original.as_posix(),
            "training_video": relative_video.as_posix(),
            "features_file": relative_features.as_posix(),
            "metadata_file": relative_metadata.as_posix(),
            "source_bytes": len(content),
            "source_frames": int(rep["total_source_frames"]),
            "sampled_frames": int(rep["sampled_frames"]),
            "video": video_info,
            "landmark_stats": rep["landmark_stats"],
            "feature_extraction": feature_info,
            "training_note": (
                "The saved landmark sequence is model-independent. KNN, SVM, MLP, "
                "cosine similarity, and Decision Tree use ordered per-frame positions without temporal averaging."
            ),
        }
        metadata_temp = staging / "metadata.json"
        metadata_temp.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        installed_paths = []
        try:
            dataset_class_dir = DATASETS_ROOT / label
            dataset_class_dir.mkdir(parents=True, exist_ok=True)
            dataset_video_target = dataset_class_dir / f"{sample_id}.mp4"
            shutil.copy2(canonical_path, dataset_video_target)
            installed_paths.append(dataset_video_target)
            os.replace(source_path, original_target)
            installed_paths.append(original_target)
            os.replace(canonical_path, video_target)
            installed_paths.append(video_target)
            os.replace(npz_temp, feature_target)
            installed_paths.append(feature_target)
            os.replace(metadata_temp, metadata_target)
            installed_paths.append(metadata_target)
        except OSError:
            for installed_path in installed_paths:
                installed_path.unlink(missing_ok=True)
            raise

        return metadata
    finally:
        try:
            shutil.rmtree(staging)
        except FileNotFoundError:
            pass
        except OSError:
            logger.exception("Could not remove temporary training sample directory: %s", staging)


class PlatformToggleRequest(BaseModel):
    enabled: bool
    threshold: Optional[float] = Field(0.60, ge=0.0, le=1.0)


class TrainVideoClassifierRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str
    algorithm: str = "svm"
    label: Optional[str] = None


@router.post("/train")
def train_video_classifier(payload: TrainVideoClassifierRequest, request: Request) -> Dict[str, Any]:
    """Train from saved temporal landmark sequences through the shared classifier pipeline."""
    algorithm = payload.algorithm.lower()
    if algorithm not in {"knn", "svm", "rf", "mlp"}:
        raise HTTPException(status_code=400, detail="Algorithm must be knn, svm, rf, or mlp.")
    from backend.api.evaluation_api import TrainJoblibRequest, train_joblib_endpoint

    result = train_joblib_endpoint(
        request,
        TrainJoblibRequest(
            model_id=payload.model_id,
            data_path=str(_get_training_sample_root(request)),
            classifier_type=algorithm,
            label=payload.label,
            register_live=True,
        ),
    )
    result["hot_registered"] = bool(result.get("registered_live"))
    return result


@router.get("/classes")
def list_learned_classes(request: Request) -> Dict[str, Any]:
    """List all learned sign classes and their associated examples."""
    learner = _get_learner(request)
    classes = learner.get_classes()
    total_examples = sum(c["example_count"] for c in classes)
    return {
        "class_count": len(classes),
        "total_examples": total_examples,
        "classes": classes,
    }


@router.get("/references")
def list_learned_references(request: Request) -> Dict[str, Any]:
    """List flat view of all individual reference sign video examples."""
    learner = _get_learner(request)
    refs = learner.list_references()
    return {"count": len(refs), "references": refs}


@router.get("/samples")
def list_training_samples(request: Request) -> Dict[str, Any]:
    """List labeled video samples saved for explicit training runs."""
    root = _get_training_sample_root(request)
    samples = _load_training_samples(root)
    counts: Dict[str, int] = {}
    for sample in samples:
        label = sample.get("label")
        if isinstance(label, str):
            counts[label] = counts.get(label, 0) + 1
    return {
        "dataset_root": str(root),
        "sample_count": len(samples),
        "classes": [
            {"label": label, "sample_count": count}
            for label, count in sorted(counts.items(), key=lambda item: item[0].casefold())
        ],
        "samples": samples,
    }


def _delete_saved_training_sample(request: Request, sample: Dict[str, Any]) -> str:
    root = _get_training_sample_root(request)
    sample_id = sample.get("sample_id")
    label = sample.get("label")
    if not isinstance(sample_id, str) or not re.fullmatch(r"[a-fA-F0-9-]{16,64}", sample_id):
        raise HTTPException(status_code=500, detail="Saved training sample ID is invalid.")
    if not isinstance(label, str):
        raise HTTPException(status_code=500, detail="Saved training sample label is invalid.")
    try:
        clean_label = _validate_training_label(label)
    except HTTPException as error:
        raise HTTPException(status_code=500, detail="Saved training sample label is invalid.") from error

    sample_paths = []
    for key in ("training_video", "source_video", "features_file", "metadata_file"):
        relative_path = sample.get(key)
        if not isinstance(relative_path, str):
            raise HTTPException(status_code=500, detail=f"Saved training sample is missing its {key} path.")
        resolved_path = (root / relative_path).resolve()
        if not resolved_path.is_relative_to(root):
            raise HTTPException(status_code=500, detail=f"Saved training sample {key} path is invalid.")
        sample_paths.append(resolved_path)

    dataset_video = (DATASETS_ROOT / clean_label / f"{sample_id}.mp4").resolve()
    if dataset_video.is_relative_to(DATASETS_ROOT.resolve()):
        sample_paths.append(dataset_video)

    for path in sample_paths:
        path.unlink(missing_ok=True)

    learner = _get_learner(request)
    learner.delete_reference(f"sample_{sample_id}")
    return sample_id


@router.delete("/samples/{sample_id}")
def delete_training_sample(sample_id: str, request: Request) -> Dict[str, Any]:
    """Delete one saved video and all feature/metadata copies used by training."""
    sample = next(
        (item for item in _load_training_samples(_get_training_sample_root(request))
         if item.get("sample_id") == sample_id),
        None,
    )
    if sample is None:
        raise HTTPException(status_code=404, detail="Saved training video not found.")
    deleted_id = _delete_saved_training_sample(request, sample)
    return {"deleted_sample_id": deleted_id}


@router.delete("/samples")
def delete_all_training_samples(request: Request) -> Dict[str, Any]:
    """Clear the shared, model-independent saved-video dataset."""
    samples = _load_training_samples(_get_training_sample_root(request))
    deleted_ids = [_delete_saved_training_sample(request, sample) for sample in samples]
    return {"deleted_samples": len(deleted_ids)}


@router.delete("/samples/classes/{label}")
def delete_training_dataset(label: str, request: Request) -> Dict[str, Any]:
    """Delete all saved video examples for one dataset class."""
    clean_label = _validate_training_label(label)
    samples = [
        sample
        for sample in _load_training_samples(_get_training_sample_root(request))
        if sample.get("label") == clean_label
    ]
    if not samples:
        raise HTTPException(status_code=404, detail=f"No saved videos found for class '{clean_label}'.")

    deleted_ids = [_delete_saved_training_sample(request, sample) for sample in samples]
    return {"deleted_class": clean_label, "deleted_samples": len(deleted_ids)}


@router.post("/samples")
async def save_training_sample(
    request: Request,
    file: UploadFile = File(...),
    label: str = Form(...),
    algorithm: str = Form("dataset"),
    model_id: str = Form("shared_training_dataset"),
) -> Dict[str, Any]:
    """Persist an uploaded or webcam-recorded labeled video example."""
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type and content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file.content_type}")
    clean_label = _validate_training_label(label)
    content = await file.read(MAX_TRAINING_SAMPLE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file.")
    if len(content) > MAX_TRAINING_SAMPLE_BYTES:
        raise HTTPException(status_code=413, detail="Training video must be 500 MB or smaller.")

    allowed_algorithms = {"knn", "svm", "rf", "mlp", "prototype", "dataset"}
    if algorithm.lower() not in allowed_algorithms:
        raise HTTPException(status_code=400, detail="Unsupported sample collection mode.")
    sample = _store_training_sample(
        _get_training_sample_root(request),
        clean_label,
        file.filename or "recording.mp4",
        content,
        algorithm=algorithm.lower(),
        model_id=model_id.strip() or "custom_esl_classifier",
    )
    registry = getattr(request.app.state, "model_registry", None)
    prototype_updated = bool(registry and registry.get("custom_video_model"))
    if prototype_updated:
        _index_training_sample(request, sample)
    return {
        "status": "SAVED",
        "sample": sample,
        "dataset_root": str(_get_training_sample_root(request)),
        "prototype_updated": prototype_updated,
        "production_weights_updated": False,
    }


@router.post("/match")
async def match_training_examples(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(0.60, ge=0.0, le=1.0),
) -> Dict[str, Any]:
    """Compare an uploaded video against the labeled training-video examples."""
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type and content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file.content_type}")

    content = await file.read(MAX_TRAINING_SAMPLE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file.")
    if len(content) > MAX_TRAINING_SAMPLE_BYTES:
        raise HTTPException(status_code=413, detail="Test video must be 500 MB or smaller.")

    suffix = Path(file.filename or "test.mp4").suffix.lower()
    if suffix not in {".mp4", ".webm", ".avi", ".mov", ".mkv"}:
        suffix = ".mp4"
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        representation = extract_video_representation(temp_path)
        root = _get_training_sample_root(request)
        examples: List[Dict[str, Any]] = []
        for sample in _load_training_samples(root):
            label = sample.get("label")
            if not isinstance(label, str):
                raise HTTPException(status_code=500, detail="Saved training sample metadata is invalid.")
            embedding, sequence = _load_sample_features(root, sample)
            if (
                embedding.shape != np.asarray(representation["embedding"]).shape
                or sequence.shape != np.asarray(representation["sequence"]).shape
                or not np.isfinite(embedding).all()
                or not np.isfinite(sequence).all()
            ):
                raise HTTPException(
                    status_code=500,
                    detail=f"Saved sample {sample.get('sample_id', 'unknown')} has incompatible features.",
                )
            examples.append({
                "id": sample.get("sample_id"),
                "label": label,
                "filename": sample.get("original_filename"),
                "embedding": embedding,
                "sequence": sequence,
            })

        result = _get_learner(request).match_examples(representation, examples, threshold)
        result["training_examples_compared"] = len(examples)
        result["matched_label"] = result["best_match"]["label"] if result["matched"] else None
        result["test_stats"] = representation["landmark_stats"]
        return result
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.exception("Could not remove temporary matching video: %s", temp_path)


@router.post("/learn")
async def learn_from_video(
    request: Request,
    file: UploadFile = File(...),
    label: str = Form(...),
):
    """
    Upload a video example and associate it with a class label.
    Supports multi-example training: subsequent uploads for the same label
    update the class centroid without forgetting prior representations.
    """
    if file.content_type and file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file.content_type}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file.")

    suffix = os.path.splitext(file.filename or "ref.mp4")[1] or ".mp4"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        learner = _get_learner(request)
        entry = learner.add_reference(label=label, video_path=tmp_path, filename=file.filename or "")

        # If custom model is currently registered in platform, keep its learner in sync
        registry = getattr(request.app.state, "model_registry", None)
        if registry and registry.get("custom_video_model"):
            registry.get("custom_video_model").learner = learner

        return {"status": "LEARNED", "reference": entry}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@router.post("/test")
async def test_against_references(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(0.60),
):
    """Test a new video against all stored custom model classes."""
    if file.content_type and file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file.content_type}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file.")

    suffix = os.path.splitext(file.filename or "test.mp4")[1] or ".mp4"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        learner = _get_learner(request)
        return learner.match_video(tmp_path, threshold=threshold)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@router.delete("/references/{ref_id}")
def delete_learned_reference(ref_id: str, request: Request):
    """Remove a single learned reference video example."""
    learner = _get_learner(request)
    if not learner.delete_reference(ref_id):
        raise HTTPException(status_code=404, detail="Reference not found.")
    return {"deleted": ref_id}


@router.delete("/classes/{label}")
def delete_learned_class(label: str, request: Request):
    """Remove an entire learned class and all its examples."""
    learner = _get_learner(request)
    if not learner.delete_class(label):
        raise HTTPException(status_code=404, detail="Class not found.")
    return {"deleted_class": label}


@router.get("/platform-status")
def get_platform_integration_status(request: Request) -> Dict[str, Any]:
    """Check whether the custom model is currently enabled in the Recognition Platform."""
    _sync_training_samples_to_learner(request)
    registry = getattr(request.app.state, "model_registry", None)
    learner = _get_learner(request)
    classes = learner.get_classes()
    total_examples = sum(c["example_count"] for c in classes)

    is_registered = bool(registry and registry.get("custom_video_model") is not None)
    registered_model = registry.get("custom_video_model") if is_registered else None
    active_ids = getattr(request.app.state, "active_model_ids", set())
    is_active = is_registered and ("custom_video_model" in active_ids or len(active_ids) == 0)

    return {
        "registered": is_registered,
        "active": is_active,
        "model_id": "custom_video_model",
        "class_count": len(classes),
        "total_examples": total_examples,
        "classes": [c["label"] for c in classes],
        "threshold": getattr(registered_model, "threshold", 0.60),
    }


def register_custom_video_model(
    app: Any,
    threshold: float = 0.60,
    activate: bool = True,
) -> bool:
    """Register the example matcher with the live landmark-window pipeline."""
    _sync_training_samples_to_learner(app)
    learner = _get_learner(app)
    if not learner.get_classes():
        return False

    registry = getattr(app.state, "model_registry", None)
    model_configs = getattr(app.state, "model_configs", None)
    if registry is None or model_configs is None:
        raise RuntimeError("The live model registry is not initialized.")

    model_id = "custom_video_model"
    recognizer = CustomVideoModelRecognizer(
        learner=learner,
        config={"threshold": threshold},
    )
    registry.register(recognizer)
    model_configs[model_id] = {
        "id": model_id,
        "name": "Custom Video Example Matcher",
        "enabled": True,
        "input": "landmark_window",
        "landmarks": ["hands", "pose"],
        "processing": ["frame_sampling", "landmark_extraction", "sliding_window"],
        "min_window_frames": 10,
        "resample_short_windows": False,
        "window": {
            "size": 30,
            "displacement": 4,
            "stride": 4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": threshold,
            "sampling_interval": 1,
        },
        "task": "sign",
        "architecture": "One-shot spatio-temporal landmark matcher",
        "device": "cpu",
        "description": "Compares continuous live 30-frame hand/body landmark windows against saved labeled training videos.",
    }

    active_ids = getattr(app.state, "active_model_ids", set())
    if activate and active_ids:
        active_ids = set(active_ids)
        active_ids.add(model_id)
        app.state.active_model_ids = active_ids
    return True


def restore_custom_video_model(app: Any) -> bool:
    """Restore the saved-video matcher during startup when references exist."""
    try:
        if not register_custom_video_model(app, activate=False):
            return False
        logger.info("Restored custom video matcher from saved training examples.")
        return True
    except Exception:
        logger.exception("Could not restore the custom video matcher from saved examples.")
        return False


@router.post("/platform-toggle")
def toggle_platform_integration(payload: PlatformToggleRequest, request: Request) -> Dict[str, Any]:
    """
    Enable or disable the custom model in the main Recognition Platform.
    When enabled, 'custom_video_model' is dynamically registered in ModelRegistry
    and model_configs so it appears in live inference and model selectors.
    """
    registry = getattr(request.app.state, "model_registry", None)
    model_configs = getattr(request.app.state, "model_configs", {})
    active_ids = getattr(request.app.state, "active_model_ids", set())

    model_id = "custom_video_model"

    if payload.enabled:
        try:
            registered = register_custom_video_model(
                request.app,
                threshold=payload.threshold if payload.threshold is not None else 0.60,
                activate=True,
            )
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if not registered:
            raise HTTPException(
                status_code=400,
                detail="Save at least one labeled video example before enabling continuous recognition.",
            )
        msg = "Custom video model successfully enabled in Recognition Platform."
    else:
        if registry is not None:
            registry.unregister(model_id)
        if model_id in model_configs:
            del model_configs[model_id]
        if model_id in active_ids:
            active_ids.remove(model_id)
        msg = "Custom video model unregistered from Recognition Platform."

    return {
        "message": msg,
        "registered": payload.enabled,
        "active": payload.enabled,
        "threshold": payload.threshold if payload.threshold is not None else 0.60,
        "model_id": model_id,
    }
