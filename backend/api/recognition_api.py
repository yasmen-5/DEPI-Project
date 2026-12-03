"""
Recognition API — Image, video upload, and live WebSocket streaming endpoints.

Standardized response behavior:
  - When no recognition model is registered/trained:
    - HTTP requests return 400 with detail "No model yet trained."
    - WebSocket streaming emits JSON with {"status": "NO_MODEL", "message": "No model yet trained."}
"""
import io
import os
import json
import base64
import hashlib
import logging
import tempfile
import time
from collections import Counter, defaultdict, deque
from typing import Optional, List, Dict, Any, Set, Tuple, Callable

import numpy as np
from fastapi import (
    APIRouter,
    Request,
    UploadFile,
    File,
    Form,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from starlette.concurrency import run_in_threadpool
from PIL import Image

from backend.media.video_decoder import decode_video_file
from backend.media.landmark_extractor import LandmarkResult, extract_landmarks
from backend.media.landmark_tracker import PersistentLandmarkTracker
from backend.processing.prediction_smoother import LivePredictionSmoother
from backend.registry.interface import Prediction, PredictionStatus
from backend.media.draw_landmarks import draw_landmarks_on_frame
from backend.processing.landmark_smoother import (
    OneEuroLandmarkSmoother,
    TemporalLandmarkSmoother,
)
from backend.processing.sequence_controller import EventDrivenSequenceController
from backend.processing.gesture_segmentation import (
    GestureFrame,
    GestureSegmentationController,
    GestureSequenceBuffer,
    GestureThresholds,
    GestureUpdate,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/recognition", tags=["Recognition"])

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/avi", "video/quicktime", "video/x-matroska"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024   # 20 MB
MAX_VIDEO_BYTES = 500 * 1024 * 1024  # 500 MB

NO_MODEL_DETAIL = "No model yet trained."


async def _predict_model_nonblocking(model: Any, model_input: Any) -> Prediction:
    """Run synchronous model inference without blocking the ASGI event loop."""
    return await run_in_threadpool(model.predict, model_input)


def _decode_image_bytes(data: bytes) -> np.ndarray:
    """Safely decode raw image bytes into an RGB uint8 numpy array."""
    try:
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        return np.array(pil_img, dtype=np.uint8)
    except Exception as e:
        raise ValueError(f"Unable to decode image data: {e}")


def _decode_live_frame(data: bytes) -> np.ndarray:
    """Decode and bound a camera frame using the live-stream resolution policy."""
    frame = _decode_image_bytes(data)
    height, width = frame.shape[:2]
    if max(height, width) > 640:
        import cv2 as _cv2

        scale = 640.0 / max(height, width)
        new_width = int(round(width * scale))
        new_height = int(round(height * scale))
        frame = _cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=_cv2.INTER_AREA,
        )
    return frame


def _decode_live_frames(payloads: List[bytes]) -> List[np.ndarray]:
    return [_decode_live_frame(payload) for payload in payloads]


def _snapshot_landmarks(result: Optional[LandmarkResult]) -> Optional[LandmarkResult]:
    """Keep immutable frame landmarks without retaining tracker-owned native results."""
    if result is None:
        return None

    def copy_part(part: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return np.array(part, copy=True) if part is not None else None

    hands = [
        {
            "handedness": str(hand.get("handedness") or "Unknown"),
            "landmarks": copy_part(
                np.asarray(hand["landmarks"])
                if hand.get("landmarks") is not None
                else None
            ),
        }
        for hand in result.hands
        if hand.get("landmarks") is not None
    ]
    return LandmarkResult(
        detected=bool(result.detected),
        right_hand=copy_part(result.right_hand),
        left_hand=copy_part(result.left_hand),
        pose=copy_part(result.pose),
        face=copy_part(result.face),
        hands=hands,
        extraction_error=result.extraction_error,
    )


def _sample_video_frames(
    decoded_frames: List[Any],
    target_fps: float,
    *,
    include_sequence_boundaries: bool = False,
) -> tuple[Any, ...]:
    """Uniformly sample decoded frames to match the live stream cadence."""
    if not decoded_frames:
        # Callers unpack three values when sequence boundaries are requested.
        return ([], [], []) if include_sequence_boundaries else ([], [])

    source_times = np.asarray(
        [frame.timestamp_s for frame in decoded_frames], dtype=np.float64
    )
    start_time = float(source_times[0])
    duration = max(0.0, float(source_times[-1] - source_times[0]))
    target_times = np.arange(
        0.0,
        duration + 1e-9,
        1.0 / target_fps,
        dtype=np.float64,
    )
    right = np.clip(
        np.searchsorted(source_times, start_time + target_times, side="left"),
        0,
        len(decoded_frames) - 1,
    )
    left = np.maximum(0, right - 1)
    choose_right = (
        np.abs(source_times[right] - (start_time + target_times))
        < np.abs(source_times[left] - (start_time + target_times))
    )
    indices = np.where(choose_right, right, left)
    sampled_frames = (
        [decoded_frames[int(index)].data for index in indices],
        [float(start_time + timestamp) for timestamp in target_times],
    )
    if not include_sequence_boundaries:
        return sampled_frames
    sampled_boundaries = [
        bool(getattr(decoded_frames[int(index)], "sequence_boundary", False))
        for index in indices
    ]
    return sampled_frames[0], sampled_frames[1], sampled_boundaries


def _model_config_for_window_mode(
    model_id: str,
    model_config: Dict[str, Any],
    sliding_window_enabled: Optional[bool],
) -> Dict[str, Any]:
    if sliding_window_enabled is not False:
        return model_config

    if "sliding_window" not in model_config.get("processing", []):
        raise ValueError(f"Model '{model_id}' does not use sliding-window processing.")

    continuous_input = model_config.get("continuous_input")
    if continuous_input not in ("original_video", "frame_sequence", "landmark_sequence"):
        raise ValueError(
            f"Model '{model_id}' requires its configured fixed-length sliding windows "
            "and cannot accept continuous-video input."
        )

    effective_config = dict(model_config)
    effective_config["input"] = continuous_input
    effective_config["processing"] = [
        node for node in model_config.get("processing", []) if node != "sliding_window"
    ]
    return effective_config


def _parse_sliding_window_overrides(
    raw_overrides: Optional[str],
    model_configs: Dict[str, Dict[str, Any]],
) -> Dict[str, bool]:
    if raw_overrides is None or not raw_overrides.strip():
        return {}
    try:
        parsed = json.loads(raw_overrides)
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=422,
            detail="sliding_window_overrides must be a JSON object of model IDs and booleans.",
        ) from error
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=422,
            detail="sliding_window_overrides must be a JSON object of model IDs and booleans.",
        )

    overrides: Dict[str, bool] = {}
    for model_id, enabled in parsed.items():
        if model_id not in model_configs:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown model ID in sliding_window_overrides: '{model_id}'.",
            )
        if not isinstance(enabled, bool):
            raise HTTPException(
                status_code=422,
                detail=f"Sliding-window setting for '{model_id}' must be true or false.",
            )
        model_config = model_configs[model_id]
        try:
            _model_config_for_window_mode(model_id, model_config, enabled)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        overrides[model_id] = enabled
    return overrides


def _validate_continuous_model_spec(
    model_id: str,
    model: Any,
    continuous_input: str,
) -> None:
    if continuous_input == "original_video":
        return
    try:
        input_spec = model.input_spec
    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail=f"Model '{model_id}' does not expose a verifiable input specification.",
        ) from error
    if input_spec.target_frames is not None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Model '{model_id}' requires exactly {input_spec.target_frames} "
                "frames and cannot bypass its sliding window."
            ),
        )


def _resolve_active_ids(app_active: Set[str], ws_models_param: Optional[str] = None) -> Optional[Set[str]]:
    """
    Resolve the effective set of active model IDs.

    Combines app-level active_model_ids with an optional per-request filter
    (from query param). Returns None to mean "run all".

    Priority:
      - If ws_models_param is provided and non-empty, intersect with app-level set
        (or use it directly if app-level is empty / all-active).
      - If app_active is non-empty, restrict to that set.
      - Otherwise (both empty) return None → run all.
    """
    ws_ids: Optional[Set[str]] = None
    if ws_models_param:
        ids = {m.strip() for m in ws_models_param.split(",") if m.strip()}
        if ids:
            ws_ids = ids

    if not app_active and ws_ids is None:
        return None  # all active

    if app_active and ws_ids is not None:
        return ws_ids

    return app_active or ws_ids  # whichever is non-empty


def _is_rgb_model(cfg: Dict[str, Any]) -> bool:
    """Return True when the model explicitly opts into rendered landmark RGB input."""
    return (
        cfg.get("input") in ("video_window", "frame_sequence", "individual_frame")
        and "landmark_extraction" not in cfg.get("processing", [])
        and cfg.get("overlay") is True
    )


def _apply_overlay_to_frame(rgb_frame: np.ndarray, lr: Any) -> np.ndarray:
    """Render MediaPipe landmark visualization onto an RGB frame."""
    import cv2 as _cv2
    bgr = _cv2.cvtColor(rgb_frame, _cv2.COLOR_RGB2BGR)
    bgr_drawn = draw_landmarks_on_frame(bgr, lr)
    return _cv2.cvtColor(bgr_drawn, _cv2.COLOR_BGR2RGB)


def _describe_model_input(value: Any) -> Dict[str, Any]:
    """Describe the exact Python input passed to predict() without serializing arrays."""
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "type": type(value).__name__,
            "shape": [int(dimension) for dimension in shape],
            "dtype": str(getattr(value, "dtype", "unknown")),
        }
    if isinstance(value, list):
        return {
            "type": "list",
            "length": len(value),
            "first_item": _describe_model_input(value[0]) if value else None,
        }
    if isinstance(value, dict):
        return {key: _describe_model_input(item) for key, item in value.items()}
    if hasattr(value, "detected") and hasattr(value, "hands"):
        parts = {}
        for name in ("left_hand", "right_hand", "pose", "face"):
            part = getattr(value, name, None)
            parts[name] = list(part.shape) if isinstance(part, np.ndarray) else None
        return {
            "type": type(value).__name__,
            "detected": bool(value.detected),
            "hands": len(value.hands),
            "parts": parts,
        }
    return {"type": type(value).__name__}


def _raw_prediction_details(prediction: Prediction) -> Dict[str, Any]:
    extra = prediction.extra or {}
    confidence = prediction.confidence
    if confidence is None:
        confidence = extra.get("raw_confidence")
    label = prediction.label or extra.get("top_candidate")
    candidates = prediction.top_candidates or extra.get("top_candidates") or []
    candidates = list(candidates[:5]) if isinstance(candidates, list) else []
    return {
        "status": prediction.status,
        "label": label,
        "confidence": float(confidence) if confidence is not None else None,
        "top_candidates": candidates,
        "top_five_available": len(candidates) >= 5,
        "model_input_shape": extra.get("model_input_shape"),
        "model_expected_input_shape": extra.get("model_expected_input_shape"),
        "temporal_resampling": extra.get("temporal_resampling"),
        "frame_count": extra.get("frame_count"),
        "frames_with_hands": extra.get("frames_with_hands"),
        "frames_with_pose": extra.get("frames_with_pose"),
        "frames_with_face": extra.get("frames_with_face"),
        "frames_with_any_landmark": extra.get("frames_with_any_landmark"),
    }


def _sequence_interpreter_payload(prediction: Prediction) -> Dict[str, Any]:
    """Use the same user-facing label in backend text as the frontend accumulator."""
    payload = prediction.to_dict()
    arabic_label = prediction.extra.get("arabic_label")
    if prediction.model_id == "karsl502" and isinstance(arabic_label, str) and arabic_label:
        payload["label"] = arabic_label
    return payload


def _has_live_hand(landmark_result: Any) -> bool:
    """Require a hand in the current camera frame before live inference."""
    return bool(landmark_result is not None and getattr(landmark_result, "hands", None))


def _query_int(
    websocket: WebSocket,
    name: str,
    default: int,
    minimum: int = 1,
    maximum: Optional[int] = None,
) -> int:
    value = websocket.query_params.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
        if parsed >= minimum and (maximum is None or parsed <= maximum):
            return parsed
    except ValueError:
        pass
    logger.warning("Ignoring invalid WebSocket query parameter %s=%r", name, value)
    return default


def _query_float(
    websocket: WebSocket,
    name: str,
    default: Optional[float] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> Optional[float]:
    value = websocket.query_params.get(name)
    if value is None:
        return default
    try:
        parsed = float(value)
        if not np.isfinite(parsed):
            raise ValueError("non-finite value")
        if (minimum is None or parsed >= minimum) and (maximum is None or parsed <= maximum):
            return parsed
    except ValueError:
        pass
    logger.warning("Ignoring invalid WebSocket query parameter %s=%r", name, value)
    return default


def _update_live_prediction_counts(
    counts: Counter,
    raw_prediction: Prediction,
    smoothing: Dict[str, Any],
    confidence_threshold: Optional[float],
) -> None:
    status = raw_prediction.status
    raw_details = _raw_prediction_details(raw_prediction)
    if status == PredictionStatus.DETECTED:
        if smoothing["suppressed"]:
            counts["suppressed"] += 1
        elif smoothing["reason"] == "confidence_threshold_met":
            counts["accepted_directly"] += 1
        else:
            counts["accepted_after_smoothing"] += 1
    elif status == PredictionStatus.NOT_DETECTED:
        confidence = raw_details["confidence"]
        if (
            confidence_threshold is not None
            and confidence is not None
            and confidence < confidence_threshold
        ):
            counts["rejected_by_confidence_threshold"] += 1
        else:
            counts["not_detected_other"] += 1
    elif status == PredictionStatus.ERROR:
        counts["inference_errors"] += 1


def _execute_model_pipeline(
    app: Any,
    session_id: str,
    frames: List[np.ndarray],
    raw_video_bytes: Optional[bytes] = None,
    ws_models_param: Optional[str] = None,
    overlay: bool = False,
    frame_timestamps: Optional[List[float]] = None,
    overlay_model_id: Optional[str] = None,
    landmark_tracker: Optional[PersistentLandmarkTracker] = None,
    landmark_smoothing_config: Optional[Dict[str, Any]] = None,
    sliding_window_overrides: Optional[Dict[str, bool]] = None,
    precomputed_landmarks: Optional[List[Optional[LandmarkResult]]] = None,
    sequence_boundaries: Optional[List[bool]] = None,
    lifecycle_config: Optional[Dict[str, Any]] = None,
    prediction_processor: Optional[
        Callable[[Prediction, Any, Dict[str, Any]], Dict[str, Any]]
    ] = None,
) -> List[Dict[str, Any]]:
    """
    Execute registered model graphs for a sequence of frames or raw video,
    filtered by the active model set.
    """
    registry = app.state.model_registry
    session_mgr = app.state.session_manager
    model_configs = app.state.model_configs
    app_active: Set[str] = getattr(app.state, "active_model_ids", set())

    effective_ids = _resolve_active_ids(app_active, ws_models_param)

    session = session_mgr.get_or_create_session(session_id)
    predictions: List[Dict[str, Any]] = []

    # Extract landmarks once per clean frame if any active model needs landmarks or overlay=True
    active_cfgs = [
        _model_config_for_window_mode(
            mid,
            model_configs.get(mid, {"id": mid}),
            (sliding_window_overrides or {}).get(mid),
        )
        for mid in registry.ids()
        if effective_ids is None or mid in effective_ids
    ]
    overlay_supported = (
        overlay
        and overlay_model_id is not None
        and _is_rgb_model(model_configs.get(overlay_model_id, {}))
    )
    if overlay and not overlay_supported:
        logger.warning(
            "[LIVE-DIAG] ignoring landmark overlay for unsupported model_id=%s",
            overlay_model_id,
        )
    lifecycle_needs_lm = bool(
        lifecycle_config
        and (
            lifecycle_config.get("hand_visibility_enabled")
            or lifecycle_config.get("movement_detection_enabled")
        )
    )
    any_needs_lm = lifecycle_needs_lm or overlay_supported or any(
        "landmark_extraction" in c.get("processing", [])
        or c.get("input") in ("landmark_sequence", "landmark_window")
        or bool(c.get("overlay", False))
        for c in active_cfgs
    )
    if precomputed_landmarks is not None:
        if len(precomputed_landmarks) != len(frames):
            raise ValueError("precomputed_landmarks must match the frame count.")
        shared_lrs = list(precomputed_landmarks)
    elif any_needs_lm and frames:
        if landmark_tracker is None:
            shared_lrs = [extract_landmarks(frame) for frame in frames]
        else:
            shared_lrs = [
                landmark_tracker.process(
                    frame,
                    timestamp_ms=(
                        frame_timestamps[index] * 1000.0
                        if frame_timestamps is not None
                        and index < len(frame_timestamps)
                        else None
                    ),
                )
                for index, frame in enumerate(frames)
            ]
    else:
        shared_lrs = [None] * len(frames)
    overlaid_frames = (
        [_apply_overlay_to_frame(f, lr) for f, lr in zip(frames, shared_lrs)]
        if overlay_supported and frames
        else None
    )

    def prediction_payload(prediction: Prediction, graph: Any, model_cfg: Dict[str, Any]) -> Dict[str, Any]:
        payload = prediction.to_dict()
        if graph.last_window_metadata is not None:
            payload["window_metadata"] = dict(graph.last_window_metadata)
        elif model_cfg.get("input") in (
            "original_video",
            "frame_sequence",
            "landmark_sequence",
        ):
            start_timestamp = (
                frame_timestamps[0]
                if frame_timestamps and len(frame_timestamps) == len(frames)
                else None
            )
            end_timestamp = (
                frame_timestamps[-1]
                if frame_timestamps and len(frame_timestamps) == len(frames)
                else None
            )
            payload["window_metadata"] = {
                "input_mode": "continuous_video"
                if model_cfg.get("input") == "original_video"
                else "continuous_sequence",
                "source_frame_count": len(frames),
                "start_timestamp_seconds": start_timestamp,
                "end_timestamp_seconds": end_timestamp,
                "window_duration_seconds": (
                    max(0.0, end_timestamp - start_timestamp)
                    if start_timestamp is not None and end_timestamp is not None
                    else None
                ),
            }
        return payload

    for model_id in registry.ids():
        # Filter by active model set (None = all pass)
        if effective_ids is not None and model_id not in effective_ids:
            continue

        model = registry.ensure_loaded(model_id)
        if not model:
            continue

        if not getattr(model, "is_ready", True):
            if effective_ids is not None:
                predictions.append(model.predict(None).to_dict())
            continue

        if (sliding_window_overrides or {}).get(model_id) is False:
            _validate_continuous_model_spec(
                model_id,
                model,
                model_configs.get(model_id, {}).get("continuous_input"),
            )

        cfg = _model_config_for_window_mode(
            model_id,
            model_configs.get(model_id, {"id": model_id}),
            (sliding_window_overrides or {}).get(model_id),
        )
        graph = session.get_graph(model_id, cfg, model_instance=model)

        # Check if model takes raw encoded video directly
        if cfg.get("input") == "original_video" and raw_video_bytes is not None:
            try:
                pred = model.predict(raw_video_bytes)
                predictions.append(prediction_payload(pred, graph, cfg))
            except Exception as e:
                logger.error(f"Error in model '{model_id}' predict(original_video): {e}")
                predictions.append(Prediction.error(model_id, str(e)).to_dict())
            continue

        frames_for_model = (
            overlaid_frames
            if overlaid_frames is not None
            and model_id == overlay_model_id
            and _is_rgb_model(cfg)
            else frames
        )
        smoothing_config = landmark_smoothing_config or {}
        model_uses_landmarks = (
            "landmark_extraction" in cfg.get("processing", [])
            or cfg.get("input") in ("landmark_sequence", "landmark_window")
        )
        model_smoother = None
        smoothing_method = str(smoothing_config.get("method", "one_euro"))
        if (
            smoothing_config.get("enabled")
            and model_id == smoothing_config.get("model_id")
            and model_uses_landmarks
        ):
            if smoothing_method == "one_euro":
                model_smoother = OneEuroLandmarkSmoother(
                    min_cutoff=float(smoothing_config.get("min_cutoff", 1.0)),
                    beta=float(smoothing_config.get("beta", 0.007)),
                    derivative_cutoff=float(
                        smoothing_config.get("derivative_cutoff", 1.0)
                    ),
                )
            elif smoothing_method == "ema":
                model_smoother = TemporalLandmarkSmoother(
                    alpha=float(smoothing_config.get("alpha", 0.6))
                )
        if lifecycle_config is not None:
            graph.configure_lifecycle(**lifecycle_config)
        upload_sequence_controller = None
        if (
            lifecycle_config is not None
            and lifecycle_config.get("movement_detection_enabled")
        ):
            upload_sequence_controller = EventDrivenSequenceController(
                start_threshold=float(
                    lifecycle_config.get("movement_threshold", 0.001)
                ),
                stop_threshold=float(
                    lifecycle_config.get("movement_stop_threshold", 0.0005)
                ),
                inactivity_timeout_seconds=float(
                    lifecycle_config.get("inactivity_seconds", 0.5)
                ),
                start_frames=int(lifecycle_config.get("start_frames", 2)),
                static_pose_recognition=bool(
                    cfg.get("static_pose_recognition", False)
                    and lifecycle_config.get("static_pose_recognition", True)
                ),
                reference_fps=float(
                    lifecycle_config.get("reference_fps", 15.0)
                ),
            )
        for frame_index, (frame, lr) in enumerate(zip(frames_for_model, shared_lrs)):
            timestamp_s = (
                frame_timestamps[frame_index]
                if frame_timestamps is not None and frame_index < len(frame_timestamps)
                else 0.0
            )
            model_lr = lr
            smoothing_details: Dict[str, Any] = {}
            if model_smoother is not None:
                model_lr, smoothing_details = (
                    model_smoother.smooth(lr, timestamp_s=timestamp_s)
                    if smoothing_method == "one_euro"
                    else model_smoother.smooth(lr)
                )
            effective_lifecycle = dict(lifecycle_config or {})
            if upload_sequence_controller is not None:
                effective_lifecycle["movement_status"] = (
                    upload_sequence_controller.update(model_lr, timestamp_s)
                )
            is_sequence_boundary = bool(
                sequence_boundaries is not None
                and frame_index < len(sequence_boundaries)
                and sequence_boundaries[frame_index]
            )
            if is_sequence_boundary:
                boundary_input = graph.apply_sequence_boundary(
                    boundary_id=f"{model_id}:generated-freeze",
                    finalize=True,
                )
                if boundary_input is not None:
                    try:
                        boundary_pred = model.predict(boundary_input)
                        payload = prediction_payload(
                            boundary_pred,
                            graph,
                            cfg,
                        )
                        payload["intentional_sequence_boundary"] = True
                        predictions.append(payload)
                    except Exception as e:
                        logger.error(
                            "Boundary finalization inference failed for model '%s': %s",
                            model_id,
                            e,
                        )
                        predictions.append(
                            Prediction.error(
                                model_id,
                                f"Boundary finalization failed: {e}",
                            ).to_dict()
                        )
                continue
            try:
                model_input = graph.process_frame(
                    frame,
                    timestamp_s=timestamp_s,
                    precomputed_lr=model_lr,
                    landmark_smoothing=smoothing_details,
                    lifecycle=effective_lifecycle,
                )
            except Exception as e:
                logger.exception("Preprocessing failed for model '%s'", model_id)
                predictions.append(Prediction.error(model_id, f"Preprocessing failed: {e}").to_dict())
                graph.reset()
                break
            if model_input is not None:
                try:
                    inference_started = time.perf_counter()
                    pred = model.predict(model_input)
                    if prediction_processor is not None:
                        payload = prediction_processor(pred, graph, cfg)
                        diagnostics = payload.setdefault("diagnostics", {})
                        if isinstance(diagnostics, dict):
                            diagnostics["inference_duration_ms"] = (
                                time.perf_counter() - inference_started
                            ) * 1000.0
                            diagnostics["inference_policy"] = (
                                "one_buffered_sequence_submission_model_specific_windows_preserved"
                            )
                        predictions.append(payload)
                    else:
                        predictions.append(prediction_payload(pred, graph, cfg))
                        is_detected = (
                            pred.status == PredictionStatus.DETECTED
                            and pred.label not in (None, "", "No signs detected in video")
                        )
                        graph.notify_detection(verified=is_detected)
                except Exception as e:
                    logger.error(f"Error in model '{model_id}' predict(frame/window): {e}")
                    error_payload = Prediction.error(model_id, str(e)).to_dict()
                    if prediction_processor is not None:
                        error_payload["diagnostics"] = {
                            "inference_duration_ms": (
                                time.perf_counter() - inference_started
                            )
                            * 1000.0,
                            "inference_policy": (
                                "one_buffered_sequence_submission_model_specific_windows_preserved"
                            ),
                        }
                    predictions.append(error_payload)

        # Flush full-sequence inputs or trailing window frames
        try:
            flushed_input = graph.flush()
        except Exception as e:
            logger.exception("Flush preprocessing failed for model '%s'", model_id)
            predictions.append(Prediction.error(model_id, f"Preprocessing failed: {e}").to_dict())
            graph.reset()
            continue
        if flushed_input is not None:
            try:
                inference_started = time.perf_counter()
                pred = model.predict(flushed_input)
                if prediction_processor is not None:
                    payload = prediction_processor(pred, graph, cfg)
                    diagnostics = payload.setdefault("diagnostics", {})
                    if isinstance(diagnostics, dict):
                        diagnostics["inference_duration_ms"] = (
                            time.perf_counter() - inference_started
                        ) * 1000.0
                        diagnostics["inference_policy"] = (
                            "one_buffered_sequence_submission_model_specific_windows_preserved"
                        )
                    predictions.append(payload)
                else:
                    predictions.append(prediction_payload(pred, graph, cfg))
            except Exception as e:
                logger.error(f"Error in model '{model_id}' predict(flush): {e}")
                error_payload = Prediction.error(model_id, str(e)).to_dict()
                if prediction_processor is not None:
                    error_payload["diagnostics"] = {
                        "inference_duration_ms": (
                            time.perf_counter() - inference_started
                        )
                        * 1000.0,
                        "inference_policy": (
                            "one_buffered_sequence_submission_model_specific_windows_preserved"
                        ),
                    }
                predictions.append(error_payload)

    return predictions


def aggregate_video_predictions(
    predictions: List[Dict[str, Any]],
    total_frames: int = 0,
    duration_s: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Consolidates window-level prediction sequences into sequence-level,
    whole-video understandings. Preserves all temporal evidence from every window.
    """
    if not predictions:
        return []

    # Group predictions by model_id
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for p in predictions:
        m_id = p.get("model_id", "unknown")
        by_model.setdefault(m_id, []).append(p)

    aggregated_results: List[Dict[str, Any]] = []

    for m_id, model_preds in by_model.items():
        detected_preds = [
            p for p in model_preds
            if p.get("status") == PredictionStatus.DETECTED and p.get("label")
        ]

        if not detected_preds:
            errors = [p for p in model_preds if p.get("status") == PredictionStatus.ERROR]
            if errors:
                aggregated_results.append(errors[0])
            else:
                aggregated_results.append(
                    Prediction.not_detected(
                        model_id=m_id,
                        total_windows_evaluated=len(model_preds),
                        total_frames=total_frames,
                        duration_seconds=duration_s,
                    ).to_dict()
                )
            continue

        # Accumulate soft confidence scores across all windows
        label_scores: Dict[str, float] = {}
        label_counts: Dict[str, int] = {}
        label_peak: Dict[str, float] = {}

        for p in detected_preds:
            lbl = p["label"]
            conf = float(p.get("confidence") or 0.0)
            label_scores[lbl] = label_scores.get(lbl, 0.0) + conf
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
            label_peak[lbl] = max(label_peak.get(lbl, 0.0), conf)

        best_label = None
        best_score = -1.0
        best_conf = 0.0

        for lbl, total_score in label_scores.items():
            count = label_counts[lbl]
            mean_conf = total_score / count
            peak_conf = label_peak[lbl]
            combined = 0.6 * peak_conf + 0.4 * mean_conf
            if combined > best_score:
                best_score = combined
                best_label = lbl
                best_conf = combined

        cand_list = [
            {"label": k, "confidence": round(label_peak[k], 4)}
            for k in sorted(label_peak, key=label_peak.get, reverse=True)[:5]
        ]

        preserved_model_details: Dict[str, Any] = {}
        if m_id == "karsl502":
            best_window = max(
                detected_preds,
                key=lambda prediction: float(prediction.get("confidence") or 0.0),
            )
            window_candidates = best_window.get("top_candidates") or (
                best_window.get("extra") or {}
            ).get("top_candidates")
            if isinstance(window_candidates, list) and window_candidates:
                cand_list = window_candidates[:5]
            best_extra = best_window.get("extra") or {}
            for key in (
                "arabic_label",
                "full_label",
                "category",
                "sign_id",
                "adapter_applied",
                "model_input_shape",
                "frames_with_hands",
                "frame_count",
            ):
                if key in best_extra:
                    preserved_model_details[key] = best_extra[key]

        top_pred = Prediction.detected(
            model_id=m_id,
            label=best_label,
            confidence=round(best_conf, 4),
            top_candidates=cand_list,
            temporal_aggregation="confidence_weighted_pooling",
            total_windows_evaluated=len(model_preds),
            windows_with_detection=len(detected_preds),
            peak_confidence=round(label_peak[best_label], 4),
            window_count_for_label=label_counts[best_label],
            all_candidates={
                k: round(label_peak[k], 4) for k in sorted(label_peak, key=label_peak.get, reverse=True)[:5]
            },
            total_frames=total_frames,
            duration_seconds=round(duration_s, 2),
            **preserved_model_details,
        ).to_dict()

        aggregated_results.append(top_pred)

    return aggregated_results


@router.post("/predict-image")
async def predict_image(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
):
    """Predict from an uploaded still image."""
    registry = request.app.state.model_registry
    if not registry.ids():
        raise HTTPException(status_code=400, detail=NO_MODEL_DETAIL)

    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format: {file.content_type}. Allowed: JPEG, PNG, WEBP, BMP.",
        )

    content = await file.read()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image size exceeds 20MB limit.")

    try:
        rgb_frame = await run_in_threadpool(_decode_image_bytes, content)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))

    session_mgr = request.app.state.session_manager
    session = session_mgr.get_or_create_session(session_id)

    predictions = await run_in_threadpool(
        _execute_model_pipeline,
        request.app,
        session.session_id,
        [rgb_frame],
    )

    return {
        "session_id": session.session_id,
        "predictions": predictions,
    }


@router.post("/predict-video")
async def predict_video(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    overlay: bool = Form(False),
    overlay_model_id: Optional[str] = Form(None),
    model_id: Optional[str] = Form(None),
    sampling_fps: Optional[float] = Form(None),
    landmark_smoothing_enabled: bool = Form(False),
    landmark_smoothing_method: str = Form("one_euro"),
    landmark_smoothing_model_id: Optional[str] = Form(None),
    landmark_smoothing_alpha: float = Form(0.6),
    landmark_min_cutoff: float = Form(1.0),
    landmark_beta: float = Form(0.007),
    landmark_derivative_cutoff: float = Form(1.0),
    sliding_stabilization_enabled: bool = Form(False),
    sliding_window_overrides: Optional[str] = Form(None),
    sequence_boundaries: Optional[str] = Form(None),
    hand_visibility_enabled: bool = Form(False),
    movement_detection_enabled: bool = Form(False),
    gesture_control_enabled: bool = Form(False),
    sequence_start_threshold: float = Form(0.001),
    sequence_stop_threshold: Optional[float] = Form(None),
    sequence_inactivity_seconds: float = Form(0.5),
    sequence_start_frames: int = Form(2),
    static_pose_recognition: bool = Form(True),
    maximum_window_seconds: float = Form(4.0),
    early_boundary_enabled: bool = Form(True),
):
    """
    Predict from an uploaded video file.

    overlay=true — request a rendered landmark overlay for the selected RGB model.
                   The model must explicitly enable overlay support in its config.
    sampling_fps — uniform temporal sampling rate; defaults to the live UI rate of 15 FPS.
    sliding_window_overrides — per-model booleans; disabling requires an explicitly
                               declared continuous input and a variable-length model spec.
    """
    registry = request.app.state.model_registry
    if not registry.ids():
        raise HTTPException(status_code=400, detail=NO_MODEL_DETAIL)
    parsed_window_overrides = _parse_sliding_window_overrides(
        sliding_window_overrides,
        request.app.state.model_configs,
    )

    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {file.content_type}. Allowed: MP4, WebM, AVI, MOV, MKV.",
        )

    content = await file.read()
    if len(content) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=400, detail="Video size exceeds 500MB limit.")
    if sampling_fps is None:
        sampling_fps = 15.0
    if not np.isfinite(maximum_window_seconds) or maximum_window_seconds <= 0:
        raise HTTPException(
            status_code=422,
            detail="maximum_window_seconds must be finite and positive.",
        )
    if not np.isfinite(sampling_fps) or not 1.0 <= sampling_fps <= 60.0:
        raise HTTPException(
            status_code=400,
            detail="sampling_fps must be between 1 and 60.",
        )
    if (
        not np.isfinite(sequence_start_threshold)
        or not 0.0001 <= sequence_start_threshold <= 0.2
        or not np.isfinite(sequence_inactivity_seconds)
        or not 0.1 <= sequence_inactivity_seconds <= 30.0
        or not 1 <= sequence_start_frames <= 30
    ):
        raise HTTPException(
            status_code=422,
            detail="Sequence controller settings are outside their supported ranges.",
        )
    if sequence_stop_threshold is None:
        sequence_stop_threshold = min(0.0005, sequence_start_threshold * 0.5)
    if (
        not np.isfinite(sequence_stop_threshold)
        or sequence_stop_threshold <= 0
        or sequence_stop_threshold >= sequence_start_threshold
    ):
        raise HTTPException(
            status_code=422,
            detail="sequence_stop_threshold must be positive and lower than sequence_start_threshold.",
        )
    if landmark_smoothing_method not in ("ema", "one_euro"):
        raise HTTPException(
            status_code=400,
            detail="landmark_smoothing_method must be 'ema' or 'one_euro'.",
        )
    if (
        not np.isfinite(landmark_smoothing_alpha)
        or not 0.01 <= landmark_smoothing_alpha <= 1.0
        or not np.isfinite(landmark_min_cutoff)
        or not 0.1 <= landmark_min_cutoff <= 10.0
        or not np.isfinite(landmark_beta)
        or not 0.0 <= landmark_beta <= 1.0
        or not np.isfinite(landmark_derivative_cutoff)
        or not 0.1 <= landmark_derivative_cutoff <= 10.0
    ):
        raise HTTPException(
            status_code=400,
            detail="Landmark smoothing values are outside their supported ranges.",
        )

    # Determine file extension
    suffix = ".mp4"
    if file.filename:
        _, ext = os.path.splitext(file.filename)
        if ext.lower() in (".mp4", ".webm", ".avi", ".mov", ".mkv"):
            suffix = ext.lower()

    temp_path: Optional[str] = None
    video_tracker: Optional[PersistentLandmarkTracker] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            temp_path = tmp.name

        try:
            decoded_frames = await run_in_threadpool(
                decode_video_file,
                temp_path,
                max_dimension=640,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err))

        session_mgr = request.app.state.session_manager
        session = session_mgr.get_or_create_session(session_id)

        # Inspect native video FPS for exact temporal synchronization
        native_fps = 30.0
        try:
            import cv2
            cap_meta = cv2.VideoCapture(temp_path)
            if cap_meta.isOpened():
                read_fps = cap_meta.get(cv2.CAP_PROP_FPS)
                if read_fps and read_fps > 0 and not np.isnan(read_fps):
                    native_fps = float(read_fps)
                cap_meta.release()
        except Exception:
            pass

        duration_s = len(decoded_frames) / max(1.0, native_fps)
        video_tracker = PersistentLandmarkTracker()

        if sequence_boundaries:
            try:
                explicit_boundaries = json.loads(sequence_boundaries)
            except json.JSONDecodeError as err:
                raise HTTPException(
                    status_code=422,
                    detail="sequence_boundaries must be a JSON array of timestamps.",
                ) from err
            if not isinstance(explicit_boundaries, list) or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value)
                and value >= 0
                for value in explicit_boundaries
            ):
                raise HTTPException(
                    status_code=422,
                    detail="sequence_boundaries must contain finite, non-negative timestamps.",
                )
            explicit_boundary_times = [float(value) for value in explicit_boundaries]
        else:
            explicit_boundary_times = []

        if explicit_boundary_times:
            decoded_frame_boundaries = []
            for frame in decoded_frames:
                timestamp = float(getattr(frame, "timestamp_s", 0.0))
                decoded_frame_boundaries.append(
                    any(
                        abs(timestamp - boundary) <= 0.5 / max(native_fps, 1.0)
                        for boundary in explicit_boundary_times
                    )
                )
            for frame, is_boundary in zip(decoded_frames, decoded_frame_boundaries):
                setattr(frame, "sequence_boundary", is_boundary)

        rgb_frames, sampled_timestamps, sampled_boundaries = _sample_video_frames(
            decoded_frames,
            sampling_fps,
            include_sequence_boundaries=True,
        )
        overlay_applied = (
            overlay
            and overlay_model_id is not None
            and _is_rgb_model(
                request.app.state.model_configs.get(overlay_model_id, {})
            )
        )

        for m_id in request.app.state.model_registry.ids():
            m_cfg = request.app.state.model_configs.get(m_id, {"id": m_id})
            m_inst = request.app.state.model_registry.get(m_id)
            g = session.get_graph(m_id, m_cfg, model_instance=m_inst)
            g.reset()

        window_predictions = await run_in_threadpool(
            _execute_model_pipeline,
            request.app,
            session.session_id,
            rgb_frames,
            raw_video_bytes=content,
            overlay=overlay,
            frame_timestamps=sampled_timestamps,
            overlay_model_id=overlay_model_id,
            landmark_tracker=video_tracker,
            ws_models_param=model_id,
            landmark_smoothing_config={
                "enabled": landmark_smoothing_enabled,
                "method": landmark_smoothing_method,
                "model_id": landmark_smoothing_model_id,
                "alpha": landmark_smoothing_alpha,
                "min_cutoff": landmark_min_cutoff,
                "beta": landmark_beta,
                "derivative_cutoff": landmark_derivative_cutoff,
            },
            sliding_window_overrides=parsed_window_overrides,
            sequence_boundaries=sampled_boundaries,
            lifecycle_config={
                "hand_visibility_enabled": hand_visibility_enabled,
                "movement_detection_enabled": movement_detection_enabled,
                "gesture_control_enabled": gesture_control_enabled,
                "movement_threshold": sequence_start_threshold,
                "movement_stop_threshold": sequence_stop_threshold,
                "inactivity_seconds": sequence_inactivity_seconds,
                "start_frames": sequence_start_frames,
                "reference_fps": 15.0,
                "static_pose_recognition": static_pose_recognition,
                "maximum_window_seconds": maximum_window_seconds,
                "early_boundary_enabled": early_boundary_enabled,
                "sliding_stabilization_enabled": sliding_stabilization_enabled,
            },
        )

        aggregated = aggregate_video_predictions(
            window_predictions,
            total_frames=len(decoded_frames),
            duration_s=duration_s,
        )

        final_preds = window_predictions if window_predictions else aggregated
        seq_interpreter = getattr(request.app.state, "sequence_interpreter", None)
        interpreted_seq = None
        if seq_interpreter is not None:
            for p in final_preds:
                interpreted_seq = seq_interpreter.ingest(session.session_id, p)

        return {
            "session_id": session.session_id,
            "total_frames": len(decoded_frames),
            "native_fps": round(native_fps, 2),
            "sampling_fps": round(sampling_fps, 2),
            "sampled_frames": len(rgb_frames),
            "duration_seconds": round(duration_s, 2),
            "overlay_applied": overlay_applied,
            "predictions": final_preds,
            "aggregated_predictions": aggregated,
            "window_predictions": window_predictions,
            "interpreted_sequence": interpreted_seq,
        }
    finally:
        if video_tracker is not None:
            video_tracker.close()
        # Guarantee cleanup of temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as err:
                logger.warning(f"Could not remove temporary video file: {err}")


async def _emit_final_sequence_windows(
    websocket: WebSocket,
    session: Any,
    registry: Any,
    model_configs: Dict[str, Any],
    effective_ids: Optional[Set[str]],
    smoother: LivePredictionSmoother,
    model_counts: Dict[str, Counter],
    motion_details: Dict[str, Any],
    sequence_segment_id: int,
    last_prediction_by_model: Dict[str, tuple[int, str]],
    deduplicate: bool,
) -> int:
    """Infer only pending tail windows, avoiding a duplicate of the last emitted window."""
    emitted = 0
    seq_interpreter = getattr(websocket.app.state, "sequence_interpreter", None)
    for model_id in registry.ids():
        if effective_ids is not None and model_id not in effective_ids:
            continue
        model = registry.get(model_id)
        if model is None or not getattr(model, "is_ready", True):
            continue
        cfg = model_configs.get(model_id, {"id": model_id})
        graph = session.get_graph(model_id, cfg, model_instance=model)
        if not graph.has_pending_window:
            continue
        try:
            model_input = graph.flush()
            if model_input is None:
                continue
            try:
                raw_pred = await _predict_model_nonblocking(model, model_input)
            except Exception as error:
                logger.exception("Final-window inference failed for model %s.", model_id)
                raw_pred = Prediction.error(model_id, str(error))
            prediction, smoothing = smoother.smooth_with_diagnostics(raw_pred)
            _clear_rearmed_duplicate_state(
                model_id,
                smoothing,
                last_prediction_by_model,
                seq_interpreter,
                session.session_id,
            )
            prediction, duplicate = _suppress_duplicate_prediction(
                prediction,
                sequence_segment_id,
                last_prediction_by_model,
                enabled=deduplicate,
            )
            if duplicate:
                smoothing = {
                    **smoothing,
                    "suppressed": True,
                    "reason": "duplicate_prediction_in_sequence",
                }
                model_counts[model_id]["duplicate_predictions_suppressed"] += 1
            model_counts[model_id]["inference_windows"] += 1
            model_counts[model_id]["final_sequence_windows"] += 1
            _update_live_prediction_counts(
                model_counts[model_id],
                raw_pred,
                smoothing,
                getattr(model, "threshold", None),
            )
            payload = prediction.to_dict()
            payload["diagnostics"] = {
                "model_id": model_id,
                "sequence_segment_id": sequence_segment_id,
                "final_sequence_window": True,
                "raw_prediction": _raw_prediction_details(raw_pred),
                "smoothed_prediction": _raw_prediction_details(prediction),
                "smoothing": {
                    **smoothing,
                    "configuration": {
                        "mode": smoother.confirmation_mode,
                        "confirmation_windows": smoother.confirmation_windows,
                        "confidence_threshold": smoother.confidence_threshold,
                    },
                },
                "motion_gate": motion_details,
                "source_frame_count": graph.last_window_metadata.get(
                    "source_frame_count", 0
                ) if graph.last_window_metadata else 0,
                "model_input_frame_count": (
                    graph.last_window_metadata.get("model_input_frame_count")
                    if graph.last_window_metadata
                    else None
                ),
                "model_input_dimensions": {
                    "predict_input": _describe_model_input(model_input)
                },
                "statistics": {"model": dict(model_counts[model_id])},
            }
            if seq_interpreter is not None and prediction.status == PredictionStatus.DETECTED:
                payload["interpreted_sequence"] = seq_interpreter.ingest(
                    session.session_id,
                    _sequence_interpreter_payload(prediction),
                )
            await websocket.send_json(payload)
            emitted += 1
        except Exception as error:
            logger.exception("Could not flush final window for model %s.", model_id)
            await websocket.send_json(
                Prediction.error(
                    model_id,
                    f"Final sequence flush failed: {error}",
                ).to_dict()
            )
    return emitted


def _suppress_duplicate_prediction(
    prediction: Prediction,
    sequence_segment_id: int,
    last_prediction_by_model: Dict[str, tuple[int, str]],
    enabled: bool = True,
) -> tuple[Prediction, bool]:
    """Suppress at most one adjacent repeated label, without indefinitely locking it out."""
    if not enabled or prediction.status != PredictionStatus.DETECTED or not prediction.label:
        return prediction, False

    import unicodedata

    normalized_label = (
        unicodedata.normalize("NFKC", prediction.label)
        .strip()
        .casefold()
        .replace("_", " ")
        .replace("-", " ")
    )
    normalized_label = " ".join(normalized_label.split())
    previous = last_prediction_by_model.get(prediction.model_id)
    if previous is not None:
        previous_segment, previous_label = previous
        if (
            previous_segment == sequence_segment_id
            and previous_label == normalized_label
        ):
            last_prediction_by_model[prediction.model_id] = (
                sequence_segment_id,
                "",
            )
            return (
                Prediction.not_detected(
                    prediction.model_id,
                    timestamp=prediction.timestamp,
                    reason="adjacent_duplicate_suppressed",
                    top_candidate=prediction.label,
                    raw_confidence=prediction.confidence,
                    top_candidates=prediction.top_candidates,
                ),
                True,
            )

    last_prediction_by_model[prediction.model_id] = (
        sequence_segment_id,
        normalized_label,
    )
    return prediction, False


def _clear_rearmed_duplicate_state(
    model_id: str,
    smoothing: Dict[str, Any],
    last_prediction_by_model: Dict[str, tuple[int, str]],
    sequence_interpreter: Any,
    session_id: str,
) -> None:
    labels = smoothing.get("rearmed_labels")
    if not isinstance(labels, list) or not labels:
        return

    previous = last_prediction_by_model.get(model_id)
    if previous is not None and previous[1] in labels:
        last_prediction_by_model.pop(model_id, None)

    reset_guard = getattr(sequence_interpreter, "reset_duplicate_guard", None)
    if callable(reset_guard):
        for label in labels:
            if isinstance(label, str):
                reset_guard(session_id, model_id=model_id, label=label)


def _reset_sequence_duplicate_guard(app: Any, session_id: str) -> None:
    sequence_interpreter = getattr(app.state, "sequence_interpreter", None)
    reset_guard = getattr(sequence_interpreter, "reset_duplicate_guard", None)
    if callable(reset_guard):
        reset_guard(session_id)


async def _emit_sequence_pause(
    websocket: WebSocket,
    registry: Any,
    effective_ids: Optional[Set[str]],
    model_counts: Dict[str, Counter],
    motion_details: Dict[str, Any],
    reason: str,
    timestamp: float,
    model_ids: Optional[Set[str]] = None,
) -> None:
    """Report a deliberate inference pause without submitting a model window."""
    for model_id in registry.ids():
        if model_ids is not None and model_id not in model_ids:
            continue
        if effective_ids is not None and model_id not in effective_ids:
            continue
        model = registry.get(model_id)
        if model is None or not getattr(model, "is_ready", True):
            continue
        model_counts[model_id]["motion_gate_suppressed_frames"] += 1
        payload = Prediction.not_detected(
            model_id,
            timestamp=timestamp,
            reason=reason,
        ).to_dict()
        payload["diagnostics"] = {
            "model_id": model_id,
            "window_timestamp": timestamp,
            "source_frame_count": 0,
            "raw_prediction": None,
            "smoothed_prediction": {
                "status": PredictionStatus.NOT_DETECTED,
                "label": None,
                "confidence": None,
            },
            "raw_rejection_reason": reason,
            "smoothing": {"suppressed": False, "reason": reason},
            "motion_gate": motion_details,
            "statistics": {"model": dict(model_counts[model_id])},
        }
        await websocket.send_json(payload)


@router.websocket("/ws/{session_id}")
async def websocket_recognition_endpoint(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for real-time camera streaming.

    Receives base64-encoded frame images or binary bytes.
    Streams back standardized prediction events.
    When no model is registered, returns status: 'NO_MODEL', message: 'No model yet trained.'

    Optional query param: ?models=id1,id2  — per-connection model filter.
    """
    await websocket.accept()

    registry = websocket.app.state.model_registry
    session_mgr = websocket.app.state.session_manager
    model_configs = websocket.app.state.model_configs

    # Read per-connection model filter and window overrides from query params
    ws_models_param: Optional[str] = websocket.query_params.get("models", None)
    ws_overlay: bool = websocket.query_params.get("overlay", "false").lower() in ("true", "1", "yes")
    overlay_model_id = websocket.query_params.get("overlay_model_id")
    overlay_enabled = (
        ws_overlay
        and overlay_model_id is not None
        and _is_rgb_model(model_configs.get(overlay_model_id, {}))
    )
    if ws_overlay and not overlay_enabled:
        logger.warning(
            "[LIVE-DIAG] ignoring landmark overlay for unsupported model_id=%s",
            overlay_model_id,
        )
    ws_jump: Optional[str] = websocket.query_params.get("jump", websocket.query_params.get("jump_on_detection", None))
    ws_displacement: Optional[str] = websocket.query_params.get("displacement", None)
    ws_window_seconds: Optional[str] = websocket.query_params.get("window_seconds", None)
    ws_fps: Optional[str] = websocket.query_params.get("fps", None)
    ws_maximum_window_seconds: Optional[str] = websocket.query_params.get(
        "maximum_window_seconds",
        None,
    )
    ws_early_boundary_enabled: Optional[str] = websocket.query_params.get(
        "early_boundary_enabled",
        None,
    )
    ws_window_model_id = websocket.query_params.get("window_model_id")
    ws_ignore_after_detection_frames = _query_int(
        websocket,
        "ignore_after_detection_frames",
        default=0,
        minimum=0,
        maximum=300,
    )

    session = session_mgr.get_or_create_session(session_id)

    # Apply any sliding window overrides from query params
    init_window_kwargs: Dict[str, Any] = {}
    if ws_jump is not None:
        init_window_kwargs["jump_on_detection"] = ws_jump.lower() in ("true", "1", "yes")
    if ws_displacement is not None:
        try:
            init_window_kwargs["displacement"] = max(1, int(ws_displacement))
        except ValueError:
            pass
    if ws_window_seconds is not None:
        try:
            init_window_kwargs["window_seconds"] = max(0.1, float(ws_window_seconds))
        except ValueError:
            pass
    if ws_fps is not None:
        try:
            init_window_kwargs["fps"] = max(1, int(ws_fps))
        except ValueError:
            pass
    if ws_maximum_window_seconds is not None:
        try:
            init_window_kwargs["maximum_window_seconds"] = max(
                0.1,
                float(ws_maximum_window_seconds),
            )
        except ValueError:
            pass
    if ws_early_boundary_enabled is not None:
        init_window_kwargs["early_boundary_enabled"] = (
            ws_early_boundary_enabled.lower() in ("true", "1", "yes")
        )
    if "ignore_after_detection_frames" in websocket.query_params:
        init_window_kwargs["ignore_after_detection_frames"] = (
            ws_ignore_after_detection_frames
        )

    if init_window_kwargs and ws_window_model_id in model_configs:
        session.update_window_params(model_id=ws_window_model_id, **init_window_kwargs)

    confirmation_mode = websocket.query_params.get(
        "prediction_confirmation_mode", "top5_consensus"
    ).lower()
    if confirmation_mode not in LivePredictionSmoother.MODES:
        logger.warning(
            "Ignoring invalid prediction_confirmation_mode=%r",
            confirmation_mode,
        )
        confirmation_mode = "top5_consensus"
    legacy_confirmation_windows = _query_int(
        websocket, "smoothing_votes", default=2, minimum=1, maximum=30
    )
    confirmation_windows = _query_int(
        websocket,
        "confirmation_windows",
        default=legacy_confirmation_windows,
        minimum=1,
        maximum=30,
    )
    prediction_confidence_threshold = _query_float(
        websocket,
        "prediction_confidence_threshold",
        default=0.75,
        minimum=0.0,
        maximum=1.0,
    )
    smoother = LivePredictionSmoother(
        confirmation_mode=confirmation_mode,
        confirmation_windows=confirmation_windows,
        confidence_threshold=float(prediction_confidence_threshold),
    )
    landmark_smoothing_method = websocket.query_params.get(
        "landmark_smoothing_method", "ema"
    ).lower()
    if landmark_smoothing_method not in ("ema", "one_euro"):
        logger.warning(
            "Ignoring invalid landmark_smoothing_method=%r",
            landmark_smoothing_method,
        )
        landmark_smoothing_method = "ema"
    landmark_smoothing_alpha = _query_float(
        websocket,
        "landmark_smoothing_alpha",
        default=0.6,
        minimum=0.01,
        maximum=1.0,
    )
    landmark_smoothing_enabled = (
        websocket.query_params.get("landmark_smoothing_enabled", "false").lower()
        in ("true", "1", "yes")
    )
    sliding_stabilization_enabled = (
        websocket.query_params.get("sliding_stabilization_enabled", "false").lower()
        in ("true", "1", "yes")
    )
    landmark_one_euro_min_cutoff = float(
        _query_float(websocket, "landmark_min_cutoff", default=1.0, minimum=0.1, maximum=10.0)
    )
    landmark_one_euro_beta = float(
        _query_float(websocket, "landmark_beta", default=0.007, minimum=0.0, maximum=1.0)
    )
    landmark_one_euro_derivative_cutoff = float(
        _query_float(
            websocket,
            "landmark_derivative_cutoff",
            default=1.0,
            minimum=0.1,
            maximum=10.0,
        )
    )
    landmark_smoothing_model_id = websocket.query_params.get(
        "landmark_smoothing_model_id"
    )
    landmark_smoothers: Dict[str, Any] = {}
    duplicate_prediction_suppression = (
        websocket.query_params.get("suppress_duplicate_predictions", "true").lower()
        not in ("false", "0", "no", "off")
    )
    if "sequence_controller_enabled" in websocket.query_params:
        sequence_controller_enabled = (
            websocket.query_params.get("sequence_controller_enabled", "true").lower()
            in ("true", "1", "yes")
        )
    elif "motion_gate_enabled" in websocket.query_params:
        sequence_controller_enabled = (
            websocket.query_params.get("motion_gate_enabled", "false").lower()
            in ("true", "1", "yes")
        )
    else:
        sequence_controller_enabled = True
    motion_threshold = float(
        _query_float(
            websocket,
            "sequence_start_threshold",
            default=_query_float(
                websocket, "motion_threshold", default=0.001,
                minimum=0.0001, maximum=0.2,
            ),
            minimum=0.0001,
            maximum=0.2,
        )
    )
    stop_threshold = float(
        _query_float(
            websocket,
            "sequence_stop_threshold",
            default=min(0.0005, motion_threshold * 0.5),
            minimum=1e-6,
            maximum=0.2,
        )
    )
    if stop_threshold >= motion_threshold:
        logger.warning(
            "Ignoring sequence stop threshold %.5f because it must be below start threshold %.5f.",
            stop_threshold,
            motion_threshold,
        )
        stop_threshold = motion_threshold * 0.5
    inactivity_timeout = float(
        _query_float(
            websocket,
            "sequence_inactivity_seconds",
            default=_query_float(
                websocket, "motion_inactivity_seconds", default=0.5,
                minimum=0.1, maximum=30.0,
            ),
            minimum=0.1,
            maximum=30.0,
        )
    )
    static_pose_recognition = (
        websocket.query_params.get("static_pose_recognition", "true").lower()
        in ("true", "1", "yes")
    )
    hand_visibility_enabled = (
        websocket.query_params.get("hand_visibility_enabled", "true").lower()
        in ("true", "1", "yes")
    )
    sequence_controller = EventDrivenSequenceController(
        start_threshold=motion_threshold,
        stop_threshold=stop_threshold,
        inactivity_timeout_seconds=inactivity_timeout,
        start_frames=_query_int(
            websocket,
            "sequence_start_frames",
            default=_query_int(
                websocket, "motion_start_frames", default=2,
                minimum=1, maximum=30,
            ),
            minimum=1,
            maximum=30,
        ),
        static_pose_recognition=False,
    )
    segmentation_mode = websocket.query_params.get("segmentation_mode", "automatic").lower()
    if segmentation_mode not in ("automatic", "gesture"):
        logger.warning("Ignoring invalid segmentation_mode=%r", segmentation_mode)
        segmentation_mode = "automatic"
    folded_finger_max_angle = float(
        _query_float(
            websocket,
            "gesture_folded_finger_max_angle",
            default=145.0,
            minimum=30.0,
            maximum=170.0,
        )
    )
    extended_finger_min_angle = float(
        _query_float(
            websocket,
            "gesture_extended_finger_min_angle",
            default=155.0,
            minimum=90.0,
            maximum=179.0,
        )
    )
    if folded_finger_max_angle >= extended_finger_min_angle:
        logger.warning("Using default gesture finger angles because thresholds overlap.")
        folded_finger_max_angle = 145.0
        extended_finger_min_angle = 155.0
    gesture_thresholds = GestureThresholds(
        thumb_extension_ratio=float(
            _query_float(
                websocket,
                "gesture_thumb_extension_ratio",
                default=0.55,
                minimum=0.1,
                maximum=4.0,
            )
        ),
        finger_extension_ratio=float(
            _query_float(
                websocket,
                "gesture_finger_extension_ratio",
                default=1.2,
                minimum=0.1,
                maximum=4.0,
            )
        ),
        folded_finger_max_angle=folded_finger_max_angle,
        extended_finger_min_angle=extended_finger_min_angle,
        thumb_joint_min_angle=float(
            _query_float(
                websocket,
                "gesture_thumb_joint_min_angle",
                default=145.0,
                minimum=90.0,
                maximum=179.0,
            )
        ),
    )
    gesture_controller = GestureSegmentationController(
        confirmation_frames=_query_int(
            websocket,
            "gesture_confirmation_frames",
            default=3,
            minimum=1,
            maximum=30,
        ),
        debounce_seconds=float(
            _query_float(
                websocket,
                "gesture_debounce_seconds",
                default=0.5,
                minimum=0.0,
                maximum=10.0,
            )
        ),
        max_recording_seconds=float(
            _query_float(
                websocket,
                "gesture_max_recording_seconds",
                default=10.0,
                minimum=1.0,
                maximum=30.0,
            )
        ),
        max_tracking_failures=_query_int(
            websocket,
            "gesture_max_tracking_failures",
            default=5,
            minimum=1,
            maximum=60,
        ),
        thresholds=gesture_thresholds,
    )
    gesture_buffer = GestureSequenceBuffer()
    motion_stabilizer = OneEuroLandmarkSmoother(
        min_cutoff=float(landmark_one_euro_min_cutoff),
        beta=float(landmark_one_euro_beta),
        derivative_cutoff=landmark_one_euro_derivative_cutoff,
    )
    landmark_diagnostics_enabled = (
        websocket.query_params.get("landmark_diagnostics_enabled", "false").lower()
        in ("true", "1", "yes")
    )
    requested_send_fps = _query_float(websocket, "fps", default=15.0, minimum=0.0)
    camera_track_fps = _query_float(websocket, "camera_fps", minimum=0.0)
    camera_width = _query_int(websocket, "camera_width", default=0, minimum=0)
    camera_height = _query_int(websocket, "camera_height", default=0, minimum=0)
    frame_arrivals: deque = deque(maxlen=32)
    camera_media_times: deque = deque(maxlen=32)
    stream_counts: Counter = Counter()
    model_counts: Dict[str, Counter] = defaultdict(Counter)
    last_frame_digest: Optional[bytes] = None
    client_time_offset: Optional[float] = None
    unavailable_models_notified: Set[str] = set()
    last_hand_presence: Optional[bool] = None
    sequence_segment_id = 0
    last_prediction_by_model: Dict[str, tuple[int, str]] = {}
    # Defined before the loop so control commands that arrive before the first
    # frame (e.g. manual_candidate_selection) never hit an unassigned local.
    effective_ids: Optional[Set[str]] = _resolve_active_ids(
        getattr(websocket.app.state, "active_model_ids", set()),
        ws_models_param,
    )

    def automatic_sequence_state() -> str:
        state = getattr(sequence_controller, "state", None)
        return str(getattr(state, "value", state or "IDLE"))

    async def emit_segmentation_status(
        event: Optional[str] = None,
        reason: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        await websocket.send_json(
            {
                "status": "SEGMENTATION_STATUS",
                "mode": segmentation_mode,
                "state": (
                    gesture_controller.state
                    if segmentation_mode == "gesture"
                    else automatic_sequence_state()
                ),
                "event": event,
                "reason": reason,
                "recorded_frames": gesture_buffer.frame_count,
                "excluded_start_frames": gesture_buffer.excluded_start_frames,
                "excluded_stop_frames": gesture_buffer.excluded_stop_frames,
                "elapsed_seconds": gesture_controller.elapsed_seconds(time.monotonic()),
                "max_recording_seconds": gesture_controller.max_recording_seconds,
                "tracking_failures": gesture_controller.tracking_failures,
                "max_tracking_failures": gesture_controller.max_tracking_failures,
                "error_message": error_message,
            }
        )

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                logger.info("WebSocket client disconnected for session: %s", session_id)
                break
            frame_bytes: Optional[bytes] = None
            client_video_timestamp_s: Optional[float] = None

            if "text" in msg:
                text_payload = msg["text"].strip()

                # Handle JSON control/configuration messages
                if text_payload.startswith("{") and '"type"' in text_payload:
                    cmd_type = None
                    try:
                        cmd = json.loads(text_payload)
                        cmd_type = cmd.get("type")
                        if cmd_type == "config":
                            config_model_id = cmd.get("model_id")
                            if not isinstance(config_model_id, str) or config_model_id not in model_configs:
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": "A valid model_id is required for window updates.",
                                })
                                continue
                            try:
                                session.update_window_params(
                                    model_id=config_model_id,
                                    window_seconds=cmd.get("window_seconds"),
                                    displacement=cmd.get("displacement"),
                                    jump_on_detection=cmd.get("jump_on_detection"),
                                    fps=cmd.get("fps"),
                                    ignore_after_detection_frames=cmd.get(
                                        "ignore_after_detection_frames"
                                    ),
                                    maximum_window_seconds=cmd.get(
                                        "maximum_window_seconds"
                                    ),
                                    early_boundary_enabled=cmd.get(
                                        "early_boundary_enabled"
                                    ),
                                )
                                confidence_threshold_value = cmd.get(
                                    "confidence_threshold"
                                )
                                if confidence_threshold_value is not None:
                                    parsed_threshold = float(confidence_threshold_value)
                                    if not np.isfinite(parsed_threshold) or not 0.0 <= parsed_threshold <= 1.0:
                                        raise ValueError(
                                            "confidence_threshold must be between 0 and 1."
                                        )
                                    smoother.confidence_threshold = parsed_threshold
                                    model_cfg = model_configs.get(config_model_id)
                                    if isinstance(model_cfg, dict):
                                        model_cfg.setdefault("config", {})[
                                            "threshold"
                                        ] = parsed_threshold
                            except (TypeError, ValueError) as e:
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": str(e),
                                })
                                continue
                            await websocket.send_json({
                                "status": "CONFIG_UPDATED",
                                "config": session.window_overrides,
                            })
                            continue
                        elif cmd_type == "set_segmentation_mode":
                            requested_mode = str(cmd.get("mode", "")).lower()
                            if requested_mode not in ("automatic", "gesture"):
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": "Segmentation mode must be 'automatic' or 'gesture'.",
                                })
                                continue
                            if requested_mode != segmentation_mode:
                                active_automatic = automatic_sequence_state() not in (
                                    "IDLE",
                                    "CLOSED",
                                )
                                active_gesture = gesture_controller.state != "IDLE"
                                cancelled = active_automatic or active_gesture
                                if active_gesture:
                                    cancelled_segment = gesture_buffer.snapshot()
                                    logger.info(
                                        "[GESTURE-LIFECYCLE] session=%s event=cancelled "
                                        "reason=mode_switch start_detected_at=%s "
                                        "recording_started_at=%s cancelled_at=%.6f "
                                        "recorded_frames=%d excluded_start_frames=%d "
                                        "excluded_stop_frames=%d",
                                        session_id,
                                        cancelled_segment.start_detected_at,
                                        cancelled_segment.recording_started_at,
                                        time.monotonic(),
                                        len(cancelled_segment.frames),
                                        cancelled_segment.excluded_start_frames,
                                        cancelled_segment.excluded_stop_frames,
                                    )
                                segmentation_mode = requested_mode
                                sequence_controller.reset()
                                gesture_controller.reset()
                                gesture_buffer.clear()
                                session.reset()
                                smoother.reset()
                                motion_stabilizer.reset()
                                last_prediction_by_model.clear()
                                last_hand_presence = None
                                sequence_segment_id += 1
                                _reset_sequence_duplicate_guard(websocket.app, session_id)
                                for model_smoother in landmark_smoothers.values():
                                    model_smoother.reset()
                                await emit_segmentation_status(
                                    event=(
                                        "cancelled_mode_switch"
                                        if cancelled
                                        else "mode_changed"
                                    ),
                                    reason=(
                                        "active_sequence_discarded"
                                        if cancelled
                                        else None
                                    ),
                                )
                            else:
                                await emit_segmentation_status(event="mode_unchanged")
                            continue
                        elif cmd_type == "set_gesture_config":
                            config = cmd.get("config")
                            if not isinstance(config, dict):
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": "Gesture config must be an object.",
                                })
                                continue
                            try:
                                thresholds = GestureThresholds(
                                    thumb_extension_ratio=float(config.get("thumb_extension_ratio", 0.55)),
                                    finger_extension_ratio=float(config.get("finger_extension_ratio", 1.2)),
                                    folded_finger_max_angle=float(config.get("folded_finger_max_angle", 145.0)),
                                    extended_finger_min_angle=float(config.get("extended_finger_min_angle", 155.0)),
                                    thumb_joint_min_angle=float(config.get("thumb_joint_min_angle", 145.0)),
                                )
                                gesture_controller.configure(
                                    confirmation_frames=int(config.get("confirmation_frames", 3)),
                                    debounce_seconds=float(config.get("debounce_seconds", 0.5)),
                                    max_recording_seconds=float(config.get("max_recording_seconds", 10.0)),
                                    thresholds=thresholds,
                                )
                            except (TypeError, ValueError, RuntimeError) as error:
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": str(error),
                                })
                                continue
                            await websocket.send_json({
                                "status": "GESTURE_CONFIG_UPDATED",
                                "config": config,
                            })
                            continue
                        elif cmd_type == "cancel_gesture_recording":
                            if segmentation_mode != "gesture" or gesture_controller.state != "RECORDING":
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "error_message": "There is no active gesture recording to cancel.",
                                })
                                continue
                            cancelled_at = time.monotonic()
                            update = gesture_controller.cancel(
                                "cancelled_by_user",
                                timestamp_s=cancelled_at,
                            )
                            cancelled_segment = gesture_buffer.snapshot()
                            logger.info(
                                "[GESTURE-LIFECYCLE] session=%s event=cancelled "
                                "reason=%s start_detected_at=%s "
                                "recording_started_at=%s cancelled_at=%.6f "
                                "recorded_frames=%d excluded_start_frames=%d "
                                "excluded_stop_frames=%d",
                                session_id,
                                update.reason,
                                cancelled_segment.start_detected_at,
                                cancelled_segment.recording_started_at,
                                cancelled_at,
                                len(cancelled_segment.frames),
                                cancelled_segment.excluded_start_frames,
                                cancelled_segment.excluded_stop_frames,
                            )
                            gesture_buffer.clear()
                            session.reset()
                            smoother.reset()
                            for model_smoother in landmark_smoothers.values():
                                model_smoother.reset()
                            await emit_segmentation_status(
                                event=update.event,
                                reason=update.reason,
                            )
                            continue
                        elif cmd_type == "reset":
                            session.reset()
                            smoother.reset()
                            sequence_controller.reset()
                            gesture_controller.reset()
                            gesture_buffer.clear()
                            motion_stabilizer.reset()
                            sequence_segment_id = 0
                            last_prediction_by_model.clear()
                            _reset_sequence_duplicate_guard(websocket.app, session_id)
                            for model_smoother in landmark_smoothers.values():
                                model_smoother.reset()
                            await websocket.send_json({"status": "SESSION_RESET"})
                            continue
                        elif cmd_type == "manual_candidate_selection":
                            model_id = cmd.get("model_id")
                            label = cmd.get("label")
                            sequence_interpreter = getattr(
                                websocket.app.state, "sequence_interpreter", None
                            )
                            if (
                                not isinstance(model_id, str)
                                or model_id not in model_configs
                                or (effective_ids is not None and model_id not in effective_ids)
                                or not isinstance(label, str)
                                or not label
                            ):
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "model_id": model_id if isinstance(model_id, str) else None,
                                    "manual_selection_error": True,
                                    "error_message": "A valid active model and candidate label are required.",
                                })
                                continue
                            if sequence_interpreter is None:
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "model_id": model_id,
                                    "manual_selection_error": True,
                                    "error_message": "Backend sequence interpreter is unavailable.",
                                })
                                continue

                            candidate = smoother.confirm_manual_candidate(model_id, label)
                            if candidate is None:
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "model_id": model_id,
                                    "manual_selection_error": True,
                                    "error_message": (
                                        "That candidate is no longer available from this "
                                        "model's recent consecutive top-five intersection."
                                    ),
                                })
                                continue

                            try:
                                confidence = float(candidate.get("confidence") or 0.0)
                            except (TypeError, ValueError):
                                confidence = 0.0
                            if not np.isfinite(confidence):
                                confidence = 0.0
                            arabic_label = candidate.get("arabic_label")
                            display_label = (
                                arabic_label
                                if model_id == "karsl502" and isinstance(arabic_label, str)
                                else label
                            )
                            timestamp = time.time()
                            prediction = Prediction.detected(
                                model_id=model_id,
                                label=label,
                                confidence=confidence,
                                timestamp=timestamp,
                                arabic_label=arabic_label,
                                manual_selection=True,
                                manually_selected_candidate=label,
                                top_candidates=[candidate],
                            )
                            sequence_payload = prediction.to_dict()
                            sequence_payload["label"] = display_label
                            interpreted_sequence = sequence_interpreter.ingest(
                                session_id,
                                sequence_payload,
                                manual_confirmed=True,
                            )
                            if not interpreted_sequence.get("accepted"):
                                await websocket.send_json({
                                    "status": "ERROR",
                                    "model_id": model_id,
                                    "manual_selection_error": True,
                                    "error_message": (
                                        "The backend did not accept the manual candidate: "
                                        f"{interpreted_sequence.get('reason', 'unknown reason')}."
                                    ),
                                })
                                continue

                            last_prediction_by_model[model_id] = (
                                sequence_segment_id,
                                label,
                            )
                            smoother.mark_emitted(model_id, label)
                            model_counts[model_id]["manual_confirmations"] += 1
                            payload = prediction.to_dict()
                            payload["interpreted_sequence"] = interpreted_sequence
                            await websocket.send_json(payload)
                            continue
                        elif cmd_type == "frame":
                            text_payload = str(cmd.get("image", ""))
                            try:
                                timestamp = float(cmd.get("video_time_s"))
                                if np.isfinite(timestamp) and timestamp >= 0:
                                    client_video_timestamp_s = timestamp
                            except (TypeError, ValueError):
                                logger.warning("Ignoring invalid frame video_time_s in session=%s", session_id)
                        else:
                            # Unknown command: report it instead of letting the JSON
                            # text fall through and be decoded as a base64 frame.
                            await websocket.send_json({
                                "status": "ERROR",
                                "error_message": f"Unknown control message type: {cmd_type!r}.",
                            })
                            continue
                    except WebSocketDisconnect:
                        raise
                    except Exception as e:
                        if cmd_type not in (None, "frame"):
                            # A recognized control command failed: report it rather
                            # than reparsing the JSON as a camera frame.
                            logger.exception("Control command '%s' failed", cmd_type)
                            await websocket.send_json({
                                "status": "ERROR",
                                "error_message": f"Control command '{cmd_type}' failed: {e}",
                            })
                            continue
                        logger.warning(f"Failed to parse control message: {e}")

                b64_str = text_payload.split(",", 1)[-1] if "," in text_payload else text_payload
                try:
                    frame_bytes = base64.b64decode(b64_str)
                except Exception:
                    stream_counts["frame_decode_errors"] += 1
                    logger.warning("[LIVE-DIAG] invalid base64 frame for session=%s", session_id)
                    continue
            elif "bytes" in msg:
                frame_bytes = msg["bytes"]

            if not frame_bytes:
                continue

            frame_received_monotonic = time.monotonic()
            frame_arrivals.append(frame_received_monotonic)
            try:
                rgb_frame = await run_in_threadpool(_decode_live_frame, frame_bytes)
                h, w = rgb_frame.shape[:2]
            except Exception:
                stream_counts["frame_decode_errors"] += 1
                logger.exception("[LIVE-DIAG] frame decode failed for session=%s", session_id)
                continue

            if client_video_timestamp_s is not None:
                camera_media_times.append(client_video_timestamp_s)
                if client_time_offset is None:
                    client_time_offset = frame_received_monotonic - client_video_timestamp_s

            frame_digest = hashlib.blake2b(rgb_frame.tobytes(), digest_size=8).digest()
            identical_to_previous_frame = frame_digest == last_frame_digest
            last_frame_digest = frame_digest
            if identical_to_previous_frame:
                stream_counts["identical_consecutive_frames"] += 1
            frame_timestamp_s = (
                client_video_timestamp_s + client_time_offset
                if client_video_timestamp_s is not None
                and client_time_offset is not None
                else frame_received_monotonic
            )

            # Check if models are available
            if not registry.ids():
                await websocket.send_json({
                    "status": "NO_MODEL",
                    "message": NO_MODEL_DETAIL,
                })
                continue

            # Resolve effective active model set
            app_active: Set[str] = getattr(websocket.app.state, "active_model_ids", set())
            effective_ids = _resolve_active_ids(app_active, ws_models_param)

            # Use the session-owned VIDEO tracker so successive frames retain state.
            need_landmarks = True
            raw_shared_lr = None
            try:
                raw_shared_lr = await run_in_threadpool(
                    session.extract_landmarks,
                    rgb_frame,
                    timestamp_ms=frame_received_monotonic * 1000.0,
                )
                if raw_shared_lr.extraction_error:
                    stream_counts["landmark_extraction_errors"] += 1
            except Exception:
                stream_counts["landmark_extraction_errors"] += 1
                logger.exception(
                    "[LIVE-DIAG] landmark extraction failed session=%s",
                    session_id,
                )

            hand_reentered = (
                segmentation_mode == "automatic"
                and last_hand_presence is False
                and _has_live_hand(raw_shared_lr)
            )
            if hand_reentered:
                # Keep VIDEO tracking alive, but never combine pre-occlusion frames
                # with a new signing segment.
                session.reset(preserve_transition_skip=True)
                smoother.reset()
                sequence_controller.reset()
                motion_stabilizer.reset()
                last_prediction_by_model.clear()
                sequence_segment_id += 1
                _reset_sequence_duplicate_guard(websocket.app, session_id)
                for model_smoother in landmark_smoothers.values():
                    model_smoother.reset()

            landmark_smoothing_details = {
                "applied": False,
                "reason": "disabled_by_default",
                "alpha": float(landmark_smoothing_alpha),
                "smoothed_parts": [],
                "mean_absolute_adjustment": None,
            }
            stream_counts["frames_processed"] += 1
            if segmentation_mode == "gesture":
                stabilized_shared_lr = raw_shared_lr
                motion_filter_details = {
                    "method": "not_run_in_gesture_mode",
                    "applied": False,
                    "mean_absolute_adjustment": None,
                }
            else:
                stabilized_shared_lr, motion_filter_details = motion_stabilizer.smooth(
                    raw_shared_lr,
                    timestamp_s=frame_received_monotonic,
                )
            gesture_update: Optional[GestureUpdate] = None
            if segmentation_mode == "gesture":
                gesture_update = gesture_controller.update(
                    raw_shared_lr,
                    timestamp_s=frame_received_monotonic,
                )
                motion_details = {
                    "enabled": False,
                    "state": gesture_update.state,
                    "transition": gesture_update.event or "none",
                    "reason": gesture_update.reason,
                    "movement_score": None,
                    "start_threshold": motion_threshold,
                    "stop_threshold": stop_threshold,
                    "inactivity_timeout_seconds": inactivity_timeout,
                    "inactive_for_seconds": 0.0,
                    "collected_frames": gesture_buffer.frame_count,
                    "static_pose_recognition": static_pose_recognition,
                    "should_collect": gesture_update.state == "RECORDING",
                    "should_infer": False,
                    "inference_status": (
                        "processing"
                        if gesture_update.state == "PROCESSING"
                        else "waiting_for_gesture"
                    ),
                }
            elif sequence_controller_enabled:
                motion_details = sequence_controller.update(
                    stabilized_shared_lr,
                    timestamp_s=frame_received_monotonic,
                )
            else:
                motion_details = {
                    "enabled": False,
                    "state": "DISABLED",
                    "transition": "none",
                    "reason": "sequence_controller_disabled",
                    "movement_score": None,
                    "start_threshold": motion_threshold,
                    "stop_threshold": stop_threshold,
                    "inactivity_timeout_seconds": inactivity_timeout,
                    "inactive_for_seconds": 0.0,
                    "collected_frames": 0,
                    "static_pose_recognition": static_pose_recognition,
                    "should_collect": True,
                    "should_infer": True,
                    "inference_status": "running",
                }
            motion_details["static_pose_recognition"] = static_pose_recognition
            motion_details["stabilization"] = {
                "method": motion_filter_details.get(
                    "method", "one_euro"
                ),
                "min_cutoff": motion_stabilizer.min_cutoff,
                "beta": motion_stabilizer.beta,
                "derivative_cutoff": motion_stabilizer.derivative_cutoff,
                "applied": motion_filter_details.get("applied", False),
                "mean_absolute_adjustment": motion_filter_details.get(
                    "mean_absolute_adjustment"
                ),
                "outlier_count": motion_details.get("outlier_count", 0),
            }

            motion_details["hand_reentry_reset"] = hand_reentered

            await websocket.send_json(
                {
                    "status": "SEQUENCE_DIAGNOSTICS",
                    "motion_gate": motion_details,
                    "tracking": session.landmark_tracking_diagnostics(),
                    "gesture_segmentation": {
                        "mode": segmentation_mode,
                        "state": (
                            gesture_update.state
                            if gesture_update is not None
                            else automatic_sequence_state()
                        ),
                        "event": gesture_update.event if gesture_update else None,
                        "reason": gesture_update.reason if gesture_update else None,
                        "recorded_frames": gesture_buffer.frame_count,
                        "excluded_start_frames": gesture_buffer.excluded_start_frames,
                        "excluded_stop_frames": gesture_buffer.excluded_stop_frames,
                        "max_recording_seconds": gesture_controller.max_recording_seconds,
                        "elapsed_seconds": gesture_controller.elapsed_seconds(
                            frame_received_monotonic
                        ),
                        "max_tracking_failures": gesture_controller.max_tracking_failures,
                        "tracking_failures": (
                            gesture_update.tracking_failures if gesture_update else 0
                        ),
                        "handedness": (
                            gesture_update.handedness
                            or gesture_controller.tracked_handedness
                            if gesture_update is not None
                            else None
                        ),
                    },
                }
            )

            if landmark_diagnostics_enabled:
                await websocket.send_json({
                    "status": "LANDMARK_DIAGNOSTICS",
                    "landmarks": {
                        "detected": bool(raw_shared_lr and raw_shared_lr.detected),
                        "hands": [
                            {
                                "handedness": hand.get("handedness", "Unknown"),
                                "landmarks": (
                                    np.asarray(hand["landmarks"]).tolist()
                                    if hand.get("landmarks") is not None
                                    else []
                                ),
                            }
                            for hand in (raw_shared_lr.hands if raw_shared_lr else [])
                        ],
                        "pose": (
                            raw_shared_lr.pose.tolist()
                            if raw_shared_lr and raw_shared_lr.pose is not None
                            else None
                        ),
                        "frame_width": int(w),
                        "frame_height": int(h),
                    },
                    "tracking": session.landmark_tracking_diagnostics(),
                    "motion_gate": motion_details,
                    "gesture_segmentation": {
                        "mode": segmentation_mode,
                        "state": gesture_update.state if gesture_update else None,
                        "event": gesture_update.event if gesture_update else None,
                        "reason": gesture_update.reason if gesture_update else None,
                    },
                })

            if segmentation_mode == "gesture" and gesture_update is not None:
                current_record = GestureFrame(
                    encoded_image=frame_bytes,
                    landmarks=(
                        _snapshot_landmarks(raw_shared_lr)
                        if gesture_update.state == "RECORDING"
                        and not gesture_update.exclude_frame
                        else None
                    ),
                    timestamp_s=frame_timestamp_s,
                )
                gesture_buffer.capture(current_record, gesture_update)
                if gesture_update.event == "started":
                    session.reset()
                    smoother.reset()
                    for model_smoother in landmark_smoothers.values():
                        model_smoother.reset()
                    sequence_segment_id += 1
                    last_prediction_by_model.clear()
                    _reset_sequence_duplicate_guard(websocket.app, session_id)
                    await emit_segmentation_status(
                        event="start_detected",
                        reason=gesture_update.reason,
                    )
                    continue

                if gesture_update.event == "cancelled":
                    cancelled_snapshot = gesture_buffer.snapshot()
                    logger.info(
                        "[GESTURE-LIFECYCLE] session=%s event=cancelled reason=%s "
                        "start_detected_at=%s recording_started_at=%s "
                        "cancelled_at=%s recorded_frames=%d "
                        "excluded_start_frames=%d excluded_stop_frames=%d",
                        session_id,
                        gesture_update.reason,
                        cancelled_snapshot.start_detected_at,
                        cancelled_snapshot.recording_started_at,
                        gesture_update.event_timestamp_s,
                        len(cancelled_snapshot.frames),
                        cancelled_snapshot.excluded_start_frames,
                        cancelled_snapshot.excluded_stop_frames,
                    )
                    gesture_buffer.clear()
                    session.reset()
                    smoother.reset()
                    for model_smoother in landmark_smoothers.values():
                        model_smoother.reset()
                    await emit_segmentation_status(
                        event="cancelled",
                        reason=gesture_update.reason,
                    )
                    continue

                if gesture_update.event == "stop_detected":
                    await emit_segmentation_status(
                        event="stop_detected",
                        reason=gesture_update.reason,
                    )
                    segment = gesture_buffer.snapshot()
                    if not segment.frames:
                        logger.warning(
                            "[GESTURE-LIFECYCLE] session=%s event=failed "
                            "reason=empty_sign_segment start_detected_at=%.6f "
                            "recording_started_at=%.6f stop_detected_at=%.6f "
                            "recording_ended_at=%.6f excluded_start_frames=%d "
                            "excluded_stop_frames=%d",
                            session_id,
                            segment.start_detected_at or 0.0,
                            segment.recording_started_at or 0.0,
                            segment.stop_detected_at or 0.0,
                            segment.recording_ended_at or 0.0,
                            segment.excluded_start_frames,
                            segment.excluded_stop_frames,
                        )
                        gesture_controller.complete_processing()
                        gesture_buffer.clear()
                        await emit_segmentation_status(
                            event="failed",
                            reason="empty_sign_segment",
                            error_message="No sign frames were recorded between the control gestures.",
                        )
                        continue

                    await emit_segmentation_status(event="processing")
                    completion_event = "completed"
                    completion_reason = "recognition_completed"
                    completion_error = None
                    pipeline_submitted_at: Optional[float] = None
                    pipeline_completed_at: Optional[float] = None
                    gesture_predictions: List[Dict[str, Any]] = []

                    def process_gesture_prediction(
                        raw_prediction: Prediction,
                        graph: Any,
                        model_config: Dict[str, Any],
                    ) -> Dict[str, Any]:
                        prediction, smoothing_decision = smoother.smooth_with_diagnostics(
                            raw_prediction
                        )
                        _clear_rearmed_duplicate_state(
                            prediction.model_id,
                            smoothing_decision,
                            last_prediction_by_model,
                            getattr(websocket.app.state, "sequence_interpreter", None),
                            session_id,
                        )
                        prediction, duplicate_prediction = _suppress_duplicate_prediction(
                            prediction,
                            sequence_segment_id,
                            last_prediction_by_model,
                            enabled=duplicate_prediction_suppression,
                        )
                        if duplicate_prediction:
                            smoothing_decision = {
                                **smoothing_decision,
                                "suppressed": True,
                                "reason": "duplicate_prediction_in_sequence",
                            }
                            model_counts[prediction.model_id][
                                "duplicate_predictions_suppressed"
                            ] += 1
                        verified = (
                            prediction.status == PredictionStatus.DETECTED
                            and prediction.label
                            not in (None, "", "No signs detected in video")
                        )
                        model_counts[prediction.model_id]["inference_windows"] += 1
                        threshold = model_config.get(
                            "threshold",
                            getattr(registry.get(prediction.model_id), "threshold", None),
                        )
                        try:
                            threshold_value = (
                                float(threshold) if threshold is not None else None
                            )
                        except (TypeError, ValueError):
                            threshold_value = None
                        _update_live_prediction_counts(
                            model_counts[prediction.model_id],
                            raw_prediction,
                            smoothing_decision,
                            threshold_value,
                        )
                        graph.notify_detection(verified=verified)
                        output = prediction.to_dict()
                        output["window_metadata"] = dict(
                            graph.last_window_metadata or {}
                        )
                        output["sequence_segment_id"] = sequence_segment_id
                        output["diagnostics"] = {
                            "model_id": prediction.model_id,
                            "sequence_segment_id": sequence_segment_id,
                            "window_timestamp": time.time(),
                            "window_duration_seconds": (
                                graph.last_window_metadata or {}
                            ).get("window_duration_seconds"),
                            "source_frame_count": (
                                graph.last_window_metadata or {}
                            ).get("source_frame_count"),
                            "raw_prediction": _raw_prediction_details(raw_prediction),
                            "smoothed_prediction": _raw_prediction_details(prediction),
                            "smoothing": {
                                **smoothing_decision,
                                "configuration": {
                                    "mode": smoother.confirmation_mode,
                                    "confirmation_windows": smoother.confirmation_windows,
                                    "confidence_threshold": smoother.confidence_threshold,
                                },
                            },
                            "motion_gate": motion_details,
                            "gesture_segmentation": {
                                "mode": "gesture",
                                "state": "PROCESSING",
                                "inference_policy": (
                                    "one_buffered_sequence_submission_model_specific_windows_preserved"
                                ),
                            },
                            "confidence_threshold": threshold_value,
                            "statistics": {
                                "model": dict(model_counts[prediction.model_id]),
                                "stream": dict(stream_counts),
                            },
                        }
                        return output

                    try:
                        buffered_frames = await run_in_threadpool(
                            _decode_live_frames,
                            [record.encoded_image for record in segment.frames],
                        )
                        buffered_landmarks = [
                            record.landmarks for record in segment.frames
                        ]
                        buffered_timestamps = [
                            record.timestamp_s for record in segment.frames
                        ]
                        pipeline_submitted_at = time.monotonic()
                        # Keyword arguments: the previous positional call put
                        # process_gesture_prediction into `sequence_boundaries`.
                        gesture_predictions = await run_in_threadpool(
                            _execute_model_pipeline,
                            websocket.app,
                            session_id,
                            buffered_frames,
                            raw_video_bytes=None,
                            ws_models_param=ws_models_param,
                            overlay=overlay_enabled,
                            frame_timestamps=buffered_timestamps,
                            overlay_model_id=overlay_model_id,
                            landmark_tracker=None,
                            landmark_smoothing_config={
                                "enabled": landmark_smoothing_enabled,
                                "method": landmark_smoothing_method,
                                "model_id": landmark_smoothing_model_id,
                                "alpha": landmark_smoothing_alpha,
                                "min_cutoff": landmark_one_euro_min_cutoff,
                                "beta": landmark_one_euro_beta,
                                "derivative_cutoff": landmark_one_euro_derivative_cutoff,
                            },
                            sliding_window_overrides=None,
                            precomputed_landmarks=buffered_landmarks,
                            sequence_boundaries=None,
                            lifecycle_config=None,
                            prediction_processor=process_gesture_prediction,
                        )
                        pipeline_completed_at = time.monotonic()
                        sequence_interpreter = getattr(
                            websocket.app.state, "sequence_interpreter", None
                        )
                        for prediction_payload in gesture_predictions:
                            prediction_payload["sequence_segment_id"] = sequence_segment_id
                            if (
                                sequence_interpreter is not None
                                and prediction_payload.get("status")
                                == PredictionStatus.DETECTED
                            ):
                                sequence_payload = dict(prediction_payload)
                                arabic_label = (
                                    prediction_payload.get("extra") or {}
                                ).get("arabic_label")
                                if (
                                    prediction_payload.get("model_id") == "karsl502"
                                    and isinstance(arabic_label, str)
                                    and arabic_label
                                ):
                                    sequence_payload["label"] = arabic_label
                                prediction_payload["interpreted_sequence"] = (
                                    sequence_interpreter.ingest(
                                        session_id,
                                        sequence_payload,
                                    )
                                )
                            await websocket.send_json(prediction_payload)
                        if not gesture_predictions:
                            completion_event = "failed"
                            completion_reason = "no_model_input_ready"
                            completion_error = (
                                "No active model produced a valid input for this sign sequence."
                            )
                        elif all(
                            prediction.get("status") == PredictionStatus.ERROR
                            for prediction in gesture_predictions
                        ):
                            completion_event = "failed"
                            completion_reason = "recognition_failed"
                            completion_error = (
                                "All active models returned inference errors."
                            )
                    except Exception as error:
                        logger.exception(
                            "Gesture-segment recognition failed for session=%s",
                            session_id,
                        )
                        completion_event = "failed"
                        completion_reason = "recognition_failed"
                        completion_error = str(error)
                    finally:
                        pipeline_completed_at = (
                            pipeline_completed_at or time.monotonic()
                        )
                        recording_duration_ms = (
                            (segment.recording_ended_at - segment.recording_started_at)
                            * 1000.0
                            if segment.recording_started_at is not None
                            and segment.recording_ended_at is not None
                            else None
                        )
                        recorded_sign_fps = (
                            len(segment.frames)
                            / (recording_duration_ms / 1000.0)
                            if recording_duration_ms
                            and recording_duration_ms > 0
                            else None
                        )
                        per_model_inference_ms: Dict[str, List[float]] = defaultdict(list)
                        for prediction in gesture_predictions:
                            diagnostics = prediction.get("diagnostics")
                            if not isinstance(diagnostics, dict):
                                continue
                            duration = diagnostics.get("inference_duration_ms")
                            if isinstance(duration, (int, float)):
                                per_model_inference_ms[
                                    str(prediction.get("model_id"))
                                ].append(float(duration))
                        logger.info(
                            "[GESTURE-LIFECYCLE] session=%s event=%s "
                            "start_detected_at=%.6f recording_started_at=%.6f "
                            "stop_detected_at=%.6f recording_ended_at=%.6f "
                            "recording_duration_ms=%s recorded_sign_fps=%s "
                            "confirmation_frames=%d target_send_fps=%.2f "
                            "pipeline_submitted_at=%s recognition_completed_at=%.6f "
                            "pipeline_duration_ms=%s collected_frames=%d "
                            "excluded_start_frames=%d excluded_stop_frames=%d "
                            "per_model_inference_ms=%s",
                            session_id,
                            completion_event,
                            segment.start_detected_at or 0.0,
                            segment.recording_started_at or 0.0,
                            segment.stop_detected_at or 0.0,
                            segment.recording_ended_at or 0.0,
                            (
                                f"{recording_duration_ms:.2f}"
                                if recording_duration_ms is not None
                                else "n/a"
                            ),
                            (
                                f"{recorded_sign_fps:.2f}"
                                if recorded_sign_fps is not None
                                else "n/a"
                            ),
                            gesture_controller.confirmation_frames,
                            requested_send_fps,
                            (
                                f"{pipeline_submitted_at:.6f}"
                                if pipeline_submitted_at is not None
                                else "not_submitted"
                            ),
                            pipeline_completed_at,
                            (
                                f"{(pipeline_completed_at - pipeline_submitted_at) * 1000.0:.2f}"
                                if pipeline_submitted_at is not None
                                else "n/a"
                            ),
                            len(segment.frames),
                            segment.excluded_start_frames,
                            segment.excluded_stop_frames,
                            per_model_inference_ms,
                        )
                        gesture_controller.complete_processing()
                        gesture_buffer.clear()
                        session.reset()
                        smoother.reset()
                        for model_smoother in landmark_smoothers.values():
                            model_smoother.reset()
                    await emit_segmentation_status(
                        event=completion_event,
                        reason=completion_reason,
                        error_message=completion_error,
                    )
                    continue

                continue

            if motion_details["transition"] == "starting":
                sequence_segment_id += 1
                _reset_sequence_duplicate_guard(websocket.app, session_id)

            if motion_details["transition"] == "starting":
                session.reset()
                smoother.reset()
                for model_smoother in landmark_smoothers.values():
                    model_smoother.reset()
            elif (
                motion_details["transition"] == "started"
                and motion_details.get("previous_state") == "IDLE"
            ):
                sequence_segment_id += 1
                _reset_sequence_duplicate_guard(websocket.app, session_id)
                session.reset()
                smoother.reset()
                for model_smoother in landmark_smoothers.values():
                    model_smoother.reset()
            elif motion_details["transition"] == "resumed":
                await _emit_final_sequence_windows(
                    websocket,
                    session,
                    registry,
                    model_configs,
                    effective_ids,
                    smoother,
                    model_counts,
                    motion_details,
                    sequence_segment_id,
                    last_prediction_by_model,
                    duplicate_prediction_suppression,
                )
                sequence_segment_id += 1
                _reset_sequence_duplicate_guard(websocket.app, session_id)
                smoother.rearm_emitted()
                session.reset()
                # Preserve candidate support across a short pause; this only
                # segments the frame window, not the same-model consensus history.
                for model_smoother in landmark_smoothers.values():
                    model_smoother.reset()
            elif motion_details["transition"] == "cancelled_start":
                session.reset()

            if motion_details["transition"] == "closed":
                emitted = await _emit_final_sequence_windows(
                    websocket,
                    session,
                    registry,
                    model_configs,
                    effective_ids,
                    smoother,
                    model_counts,
                    motion_details,
                    sequence_segment_id,
                    last_prediction_by_model,
                    duplicate_prediction_suppression,
                )
                session.reset()
                smoother.reset()
                for model_smoother in landmark_smoothers.values():
                    model_smoother.reset()
                sequence_segment_id += 1
                _reset_sequence_duplicate_guard(websocket.app, session_id)
                if emitted == 0:
                    await _emit_sequence_pause(
                        websocket,
                        registry,
                        effective_ids,
                        model_counts,
                        motion_details,
                        "motion_inactivity_timeout",
                        time.time(),
                    )
                continue

            if not _has_live_hand(raw_shared_lr):
                extraction_failed = (
                    raw_shared_lr is None
                    or bool(getattr(raw_shared_lr, "extraction_error", None))
                )
                gate_reason = (
                    "hand_landmark_extraction_failed"
                    if extraction_failed
                    else "no_hand_landmarks_in_current_frame"
                )
                if last_hand_presence is not False:
                    logger.info(
                        "[LIVE-DIAG] hand-presence gate stopped live inference "
                        "session=%s reason=%s",
                        session_id,
                        gate_reason,
                    )
                last_hand_presence = False
                stream_counts["hand_absent_frames"] += 1
                skip_model_ids = (
                    effective_ids if effective_ids is not None else set(registry.ids())
                )
                for skip_model_id in skip_model_ids:
                    skip_model = registry.get(skip_model_id)
                    if skip_model is not None:
                        skip_graph = session.get_graph(
                            skip_model_id,
                            model_configs.get(skip_model_id, {"id": skip_model_id}),
                            model_instance=skip_model,
                        )
                        skip_graph.consume_transition_skip_frame()
                if not sequence_controller_enabled:
                    session.reset(preserve_transition_skip=True)
                    smoother.reset()
                    for model_smoother in landmark_smoothers.values():
                        model_smoother.reset()
                await _emit_sequence_pause(
                    websocket,
                    registry,
                    effective_ids,
                    model_counts,
                    {
                        **motion_details,
                        "reason": gate_reason,
                        "inference_status": "paused_no_hands",
                    },
                    gate_reason,
                    time.time(),
                )
                continue

            if last_hand_presence is False:
                logger.info(
                    "[LIVE-DIAG] hand presence resumed; live inference restarted "
                    "with a clean window session=%s",
                    session_id,
                )
            last_hand_presence = True
            motion_gate_open = (
                not sequence_controller_enabled or bool(motion_details["should_infer"])
            )
            eligible_model_ids = {
                model_id
                for model_id in registry.ids()
                if effective_ids is None or model_id in effective_ids
            }
            static_pose_model_ids = {
                model_id
                for model_id in eligible_model_ids
                if static_pose_recognition
                and model_configs.get(model_id, {}).get("static_pose_recognition", False)
            }
            if not motion_gate_open:
                gated_model_ids = eligible_model_ids - static_pose_model_ids
                if gated_model_ids:
                    stream_counts["motion_gate_suppressed_frames"] += 1
                    await _emit_sequence_pause(
                        websocket,
                        registry,
                        effective_ids,
                        model_counts,
                        motion_details,
                        "motion_gate",
                        time.time(),
                        model_ids=gated_model_ids,
                    )
                if not static_pose_model_ids:
                    continue

            # Overlay toggle: render landmark visualization onto a copy for RGB models only
            overlaid_frame = None
            if overlay_enabled:
                try:
                    overlaid_frame = _apply_overlay_to_frame(rgb_frame, raw_shared_lr)
                except Exception:
                    overlaid_frame = None

            seq_interpreter = getattr(websocket.app.state, "sequence_interpreter", None)

            for model_id in registry.ids():
                # Filter by active model set (None = all pass)
                if effective_ids is not None and model_id not in effective_ids:
                    continue
                if not motion_gate_open and model_id not in static_pose_model_ids:
                    continue

                model = registry.get(model_id)
                if not model:
                    continue

                if not getattr(model, "is_ready", True):
                    if effective_ids is not None and model_id not in unavailable_models_notified:
                        await websocket.send_json(model.predict(None).to_dict())
                        unavailable_models_notified.add(model_id)
                    continue

                cfg = model_configs.get(model_id, {"id": model_id})
                graph = session.get_graph(model_id, cfg, model_instance=model)
                model_lr = raw_shared_lr
                model_landmark_smoothing = dict(landmark_smoothing_details)
                model_uses_landmarks = (
                    "landmark_extraction" in cfg.get("processing", [])
                    or cfg.get("input") in ("landmark_sequence", "landmark_window")
                )
                if (
                    raw_shared_lr is not None
                    and model_uses_landmarks
                    and landmark_smoothing_enabled
                    and model_id == landmark_smoothing_model_id
                ):
                    model_smoother = landmark_smoothers.get(model_id)
                    if model_smoother is None:
                        if landmark_smoothing_method == "one_euro":
                            model_smoother = OneEuroLandmarkSmoother(
                                min_cutoff=landmark_one_euro_min_cutoff,
                                beta=landmark_one_euro_beta,
                                derivative_cutoff=landmark_one_euro_derivative_cutoff,
                            )
                        else:
                            model_smoother = TemporalLandmarkSmoother(
                                alpha=float(landmark_smoothing_alpha)
                            )
                        landmark_smoothers[model_id] = model_smoother
                    if landmark_smoothing_method == "one_euro":
                        model_lr, model_landmark_smoothing = model_smoother.smooth(
                            raw_shared_lr,
                            timestamp_s=frame_received_monotonic,
                        )
                    else:
                        model_lr, model_landmark_smoothing = model_smoother.smooth(raw_shared_lr)
                    if model_landmark_smoothing["applied"]:
                        stream_counts["landmark_smoothing_applied_frames"] += 1
                elif not model_uses_landmarks:
                    model_landmark_smoothing["reason"] = "not_required_by_model"
                elif not landmark_smoothing_enabled:
                    model_landmark_smoothing["reason"] = "disabled_by_default"
                elif model_id != landmark_smoothing_model_id:
                    model_landmark_smoothing["reason"] = "disabled_for_model"
                frame_for_model = (
                    overlaid_frame
                    if overlaid_frame is not None
                    and model_id == overlay_model_id
                    and _is_rgb_model(cfg)
                    else rgb_frame
                )
                graph.configure_lifecycle(
                    sliding_stabilization_enabled=(
                        sliding_stabilization_enabled
                    ),
                )
                # The graph applies its own should_collect/should_infer gate. For
                # static-pose models that bypass the motion gate above, hand it a
                # status that is open, or it would reject every frame while idle.
                graph_movement_status = motion_details
                if model_id in static_pose_model_ids and not motion_gate_open:
                    graph_movement_status = {
                        **motion_details,
                        "should_collect": True,
                        "should_infer": True,
                        "static_pose_bypass": True,
                    }
                try:
                    model_input = graph.process_frame(
                        frame_for_model,
                        timestamp_s=frame_timestamp_s,
                        precomputed_lr=model_lr,
                        identical_to_previous_frame=identical_to_previous_frame,
                        landmark_smoothing=model_landmark_smoothing,
                        lifecycle={
                            "hand_visible": bool(
                                raw_shared_lr
                                and getattr(raw_shared_lr, "hands", None)
                            ),
                            "movement_status": graph_movement_status,
                            "sliding_stabilization_enabled": (
                                sliding_stabilization_enabled
                            ),
                        },
                    )
                except Exception as e:
                    model_counts[model_id]["preprocessing_errors"] += 1
                    logger.exception(
                        "[LIVE-DIAG] preprocessing failed model=%s session=%s",
                        model_id,
                        session_id,
                    )
                    error_payload = Prediction.error(model_id, str(e)).to_dict()
                    error_payload["diagnostics"] = {
                        "model_id": model_id,
                        "sequence_segment_id": sequence_segment_id,
                        "static_pose_bypass": model_id in static_pose_model_ids,
                        "window_timestamp": time.time(),
                        "raw_prediction": None,
                        "smoothed_prediction": None,
                        "smoothing": {"suppressed": False, "reason": "preprocessing_error"},
                        "statistics": {
                            "model": dict(model_counts[model_id]),
                            "stream": dict(stream_counts),
                        },
                    }
                    await websocket.send_json(error_payload)
                    continue

                if model_input is not None:
                    inference_started = time.perf_counter()
                    try:
                        raw_pred = await _predict_model_nonblocking(model, model_input)
                    except Exception as e:
                        logger.exception("[LIVE-DIAG] inference failed model=%s session=%s", model_id, session_id)
                        raw_pred = Prediction.error(model_id, str(e))
                    inference_duration_ms = (time.perf_counter() - inference_started) * 1000

                    if (
                        raw_pred.status == PredictionStatus.DETECTED
                        and raw_pred.confidence is not None
                        and raw_pred.confidence
                        < float(smoother.confidence_threshold)
                    ):
                        raw_pred = Prediction.not_detected(
                            model_id,
                            timestamp=raw_pred.timestamp,
                            top_candidate=raw_pred.label,
                            raw_confidence=raw_pred.confidence,
                            top_candidates=raw_pred.top_candidates,
                            reason="prediction_confidence_threshold",
                        )

                    pred, smoothing_decision = smoother.smooth_with_diagnostics(raw_pred)
                    _clear_rearmed_duplicate_state(
                        model_id,
                        smoothing_decision,
                        last_prediction_by_model,
                        seq_interpreter,
                        session_id,
                    )
                    pred, duplicate_prediction = _suppress_duplicate_prediction(
                        pred,
                        sequence_segment_id,
                        last_prediction_by_model,
                        enabled=duplicate_prediction_suppression,
                    )
                    if duplicate_prediction:
                        smoothing_decision = {
                            **smoothing_decision,
                            "suppressed": True,
                            "reason": "duplicate_prediction_in_sequence",
                        }
                        model_counts[model_id]["duplicate_predictions_suppressed"] += 1
                    verified_prediction = (
                        pred.status == PredictionStatus.DETECTED
                        and pred.label not in (None, "", "No signs detected in video")
                    )
                    model_counts[model_id]["inference_windows"] += 1
                    threshold_value = cfg.get("threshold", getattr(model, "threshold", None))
                    try:
                        confidence_threshold = (
                            float(threshold_value) if threshold_value is not None else None
                        )
                    except (TypeError, ValueError):
                        confidence_threshold = None
                    _update_live_prediction_counts(
                        model_counts[model_id],
                        raw_pred,
                        smoothing_decision,
                        confidence_threshold,
                    )
                    raw_rejection_reason = None
                    if raw_pred.status == PredictionStatus.NOT_DETECTED:
                        raw_confidence = _raw_prediction_details(raw_pred)["confidence"]
                        if (
                            confidence_threshold is not None
                            and raw_confidence is not None
                            and raw_confidence < confidence_threshold
                        ):
                            raw_rejection_reason = "model_confidence_threshold"
                        else:
                            raw_rejection_reason = "model_returned_not_detected"

                    graph_metadata = graph.last_window_metadata or {}
                    source_width = camera_width or w
                    source_height = camera_height or h
                    aspect_ratio_preserved = (
                        abs((source_width / source_height) - (w / h)) < 0.01
                        if source_width > 0 and source_height > 0 and h > 0
                        else None
                    )
                    arrival_fps = None
                    if len(frame_arrivals) > 1:
                        arrival_duration = frame_arrivals[-1] - frame_arrivals[0]
                        if arrival_duration > 0:
                            arrival_fps = (len(frame_arrivals) - 1) / arrival_duration
                    client_media_fps = None
                    if len(camera_media_times) > 1:
                        media_duration = camera_media_times[-1] - camera_media_times[0]
                        if media_duration > 0:
                            client_media_fps = (len(camera_media_times) - 1) / media_duration

                    raw_details = _raw_prediction_details(raw_pred)
                    model_input_dimensions: Dict[str, Any] = {
                        "predict_input": _describe_model_input(model_input)
                    }
                    if raw_details["model_input_shape"] is not None:
                        model_input_dimensions["network_tensor_shape"] = (
                            raw_details["model_input_shape"]
                        )
                    if raw_details["model_expected_input_shape"] is not None:
                        model_input_dimensions["expected_network_tensor_shape"] = (
                            raw_details["model_expected_input_shape"]
                        )
                    model_input_spec = None
                    try:
                        spec = model.input_spec
                        model_input_spec = {
                            "input_type": spec.input_type,
                            "target_frames": spec.target_frames,
                            "spatial_size": list(spec.spatial_size) if spec.spatial_size else None,
                        }
                    except Exception as e:
                        logger.warning(
                            "[LIVE-DIAG] model input spec unavailable for %s: %s",
                            model_id,
                            e,
                        )
                    temporal_resampling = dict(
                        graph_metadata.get("temporal_resampling") or {}
                    )
                    if raw_details["temporal_resampling"] is not None:
                        temporal_resampling["model_preprocessing"] = (
                            raw_details["temporal_resampling"]
                        )
                    landmark_diagnostics = graph_metadata.get("landmarks")
                    if (
                        model_id == "karsl502"
                        and raw_details["frame_count"] is not None
                        and raw_details["frames_with_hands"] is not None
                    ):
                        landmark_diagnostics = {
                            "observations": raw_details["frame_count"],
                            "extraction_result_frames": raw_details["frame_count"],
                            "detected_frames": raw_details["frames_with_any_landmark"] or 0,
                            "frames_with_hands": raw_details["frames_with_hands"] or 0,
                            "frames_with_pose": raw_details["frames_with_pose"] or 0,
                            "frames_with_face": raw_details["frames_with_face"] or 0,
                            "extraction_error_frames": 0,
                        }
                    diagnostics = {
                        "model_id": model_id,
                        "sequence_segment_id": sequence_segment_id,
                        "static_pose_bypass": model_id in static_pose_model_ids,
                        "window_timestamp": time.time(),
                        "window_duration_seconds": graph_metadata.get("window_duration_seconds"),
                        "source_frame_count": graph_metadata.get("source_frame_count", 1),
                        "identical_consecutive_frames": graph_metadata.get(
                            "identical_consecutive_frames",
                            int(identical_to_previous_frame),
                        ),
                        "model_input_frame_count": graph_metadata.get("model_input_frame_count"),
                        "model_input_dimensions": model_input_dimensions,
                        "model_declared_input_spec": model_input_spec,
                        "inference_duration_ms": inference_duration_ms,
                        "camera": {
                            "requested_send_fps": requested_send_fps,
                            "camera_track_fps": camera_track_fps,
                            "observed_client_media_fps": client_media_fps,
                            "observed_server_receive_fps": arrival_fps,
                            "camera_track_resolution": {
                                "width": camera_width or None,
                                "height": camera_height or None,
                            },
                            "received_frame_resolution": {"width": w, "height": h},
                            "aspect_ratio_preserved": aspect_ratio_preserved,
                        },
                        "temporal_resampling": temporal_resampling,
                        "landmarks": landmark_diagnostics or {
                            "observations": int(need_landmarks),
                            "extraction_result_frames": int(raw_shared_lr is not None),
                            "detected_frames": int(bool(getattr(raw_shared_lr, "detected", False))),
                            "frames_with_hands": int(bool(getattr(raw_shared_lr, "hands", None))),
                            "frames_with_pose": int(getattr(raw_shared_lr, "pose", None) is not None),
                            "extraction_error_frames": int(
                                bool(getattr(raw_shared_lr, "extraction_error", None))
                            ),
                        },
                        "landmark_smoothing": {
                            **model_landmark_smoothing,
                            "window_applied_frames": graph_metadata.get(
                                "landmark_smoothing", {}
                            ).get("applied_frames"),
                            "window_mean_absolute_adjustment": graph_metadata.get(
                                "landmark_smoothing", {}
                            ).get("mean_absolute_adjustment"),
                            "configuration": {
                                "method": landmark_smoothing_method,
                                "alpha": float(landmark_smoothing_alpha),
                                "min_cutoff": landmark_one_euro_min_cutoff,
                                "beta": landmark_one_euro_beta,
                                "derivative_cutoff": landmark_one_euro_derivative_cutoff,
                                "enabled": bool(
                                    landmark_smoothing_enabled
                                    and model_id == landmark_smoothing_model_id
                                    and model_uses_landmarks
                                ),
                                "coordinate_shapes_preserved": True,
                                "missing_parts_reused": False,
                            },
                        },
                        "raw_prediction": raw_details,
                        "raw_rejection_reason": raw_rejection_reason,
                        "smoothed_prediction": _raw_prediction_details(pred),
                        "smoothing": {
                            **smoothing_decision,
                            "configuration": {
                                "mode": smoother.confirmation_mode,
                                "confirmation_windows": smoother.confirmation_windows,
                                "confidence_threshold": smoother.confidence_threshold,
                            },
                        },
                        "motion_gate": motion_details,
                        "tracking": session.landmark_tracking_diagnostics(),
                        "confidence_threshold": confidence_threshold,
                        "statistics": {
                            "model": dict(model_counts[model_id]),
                            "stream": dict(stream_counts),
                        },
                    }
                    logger.info(
                        "[LIVE-DIAG] %s",
                        json.dumps(diagnostics, ensure_ascii=False, default=str),
                    )

                    is_detected = pred.status == PredictionStatus.DETECTED and pred.label is not None
                    graph.notify_detection(verified=verified_prediction)
                    if (
                        verified_prediction
                        and graph.ignore_after_detection_frames > 0
                    ):
                        smoother.reset(model_id)
                        last_prediction_by_model.pop(model_id, None)
                        reset_guard = getattr(
                            seq_interpreter, "reset_duplicate_guard", None
                        )
                        if callable(reset_guard):
                            reset_guard(
                                session_id, model_id=model_id, label=pred.label
                            )
                    out_payload = pred.to_dict()
                    out_payload["diagnostics"] = diagnostics
                    if seq_interpreter is not None and is_detected:
                        out_payload["interpreted_sequence"] = seq_interpreter.ingest(
                            session_id,
                            _sequence_interpreter_payload(pred),
                        )
                    await websocket.send_json(out_payload)

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected for session: {session_id}")
    except Exception as e:
        logger.exception(
            "WebSocket unhandled error in session %s: %s",
            session_id,
            e,
        )
        try:
            await websocket.close()
        except Exception:
            pass


@router.get("/config")
def get_default_processing_config(
    request: Request,
    model_id: Optional[str] = None,
    session_id: Optional[str] = None,
):
    """Return the configured window parameters for one registered model."""
    model_configs = getattr(request.app.state, "model_configs", {})
    if model_id is None:
        model_id = "karsl502" if "karsl502" in model_configs else next(iter(model_configs), None)
    cfg = model_configs.get(model_id, {}) if model_id else {}
    window = cfg.get("window", {})
    recognition_mode = cfg.get("config", {}).get("recognition_mode", "automatic")
    if model_id:
        model = getattr(request.app.state.model_registry, "get")(model_id)
        if model is not None:
            recognition_mode = str(getattr(model, "recognition_mode", recognition_mode))
    if model_id and session_id:
        session_mgr = getattr(request.app.state, "session_manager", None)
        session = session_mgr.get_session(session_id) if session_mgr else None
        if session is not None:
            window = {
                **window,
                **session.window_overrides.get(model_id, {}),
            }
    return {
        "model_id": model_id,
        "fps": window.get("fps", 15),
        "window_seconds": window.get("window_seconds", 1.07),
        "displacement": window.get("displacement", window.get("stride", 4)),
        "jump_on_detection": window.get("jump_on_detection", False),
        "ignore_after_detection_frames": window.get(
            "ignore_after_detection_frames", 0
        ),
        "maximum_window_seconds": window.get(
            "maximum_window_seconds",
            window.get("window_seconds", 4.0),
        ),
        "early_boundary_enabled": window.get(
            "early_boundary_enabled", True
        ),
        "recognition_mode": recognition_mode,
    }


@router.post("/config/{session_id}")
def update_processing_config(
    session_id: str,
    payload: Dict[str, Any],
    request: Request,
):
    """Update parameters for a single model graph in a given session."""
    session_mgr = request.app.state.session_manager
    session = session_mgr.get_or_create_session(session_id)
    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or model_id not in request.app.state.model_configs:
        raise HTTPException(status_code=400, detail="A valid model_id is required for window updates.")

    recognition_mode = payload.get("recognition_mode")
    if recognition_mode is not None:
        if model_id == "karsl502":
            model = request.app.state.model_registry.ensure_loaded(model_id)
            if model is None or not getattr(model, "is_ready", True):
                raise HTTPException(status_code=503, detail="KARSL/502 is not loaded.")
            if not hasattr(model, "set_recognition_mode"):
                raise HTTPException(status_code=503, detail="KARSL/502 does not support recognition modes.")
            try:
                normalized_mode = model.set_recognition_mode(recognition_mode)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            cfg = request.app.state.model_configs[model_id]
            cfg.setdefault("config", {})["recognition_mode"] = normalized_mode

    confidence_threshold = payload.get("confidence_threshold")
    if confidence_threshold is not None:
        if isinstance(confidence_threshold, bool):
            raise HTTPException(
                status_code=400,
                detail="confidence_threshold must be between 0 and 1.",
            )
        try:
            parsed_confidence = float(confidence_threshold)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="confidence_threshold must be between 0 and 1.",
            )
        if not np.isfinite(parsed_confidence) or not 0.0 <= parsed_confidence <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="confidence_threshold must be between 0 and 1.",
            )
        cfg = request.app.state.model_configs[model_id]
        cfg.setdefault("config", {})["threshold"] = parsed_confidence

    ignore_frames = payload.get("ignore_after_detection_frames")
    if ignore_frames is not None:
        if isinstance(ignore_frames, bool):
            raise HTTPException(
                status_code=400,
                detail="ignore_after_detection_frames must be an integer from 0 to 300.",
            )
        try:
            parsed_ignore_frames = int(ignore_frames)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="ignore_after_detection_frames must be an integer from 0 to 300.",
            )
        if parsed_ignore_frames < 0 or parsed_ignore_frames > 300:
            raise HTTPException(
                status_code=400,
                detail="ignore_after_detection_frames must be an integer from 0 to 300.",
            )
        if isinstance(ignore_frames, float) and not ignore_frames.is_integer():
            raise HTTPException(
                status_code=400,
                detail="ignore_after_detection_frames must be an integer from 0 to 300.",
            )

    session.update_window_params(
        model_id=model_id,
        window_seconds=payload.get("window_seconds"),
        displacement=payload.get("displacement"),
        jump_on_detection=payload.get("jump_on_detection"),
        fps=payload.get("fps"),
        maximum_window_seconds=payload.get("maximum_window_seconds"),
        early_boundary_enabled=payload.get("early_boundary_enabled"),
        ignore_after_detection_frames=(
            parsed_ignore_frames if ignore_frames is not None else None
        ),
    )
    return {
        "status": "CONFIG_UPDATED",
        "session_id": session_id,
        "model_id": model_id,
        "config": session.window_overrides[model_id],
        "recognition_mode": (
            request.app.state.model_configs.get(model_id, {})
            .get("config", {})
            .get("recognition_mode", "automatic")
        ),
    }


@router.get("/sequence/{session_id}")
def get_interpreted_sequence(session_id: str, request: Request):
    """Return the backend-interpreted gloss sequence and sentence for a session."""
    interp = getattr(request.app.state, "sequence_interpreter", None)
    if interp is None:
        return {"tokens": [], "text": "", "count": 0}
    return interp.get_sequence(session_id)


@router.delete("/sequence/{session_id}")
def reset_interpreted_sequence(session_id: str, request: Request):
    """Reset the backend-interpreted sequence for a session."""
    interp = getattr(request.app.state, "sequence_interpreter", None)
    if interp is not None:
        interp.reset(session_id)
    return {"status": "SEQUENCE_RESET", "session_id": session_id}


@router.get("/sequence-config")
def get_sequence_interpreter_config(request: Request):
    """Get backend sequence interpreter & downstream forwarding configuration."""
    interp = getattr(request.app.state, "sequence_interpreter", None)
    if interp is None:
        return {"enabled": False, "debounce_seconds": 1.5, "min_confidence": 0.0, "backend_url": None}
    return interp.get_config()


@router.post("/sequence-config")
def update_sequence_interpreter_config(payload: Dict[str, Any], request: Request):
    """Configure backend sequence interpreter & downstream forwarding."""
    interp = getattr(request.app.state, "sequence_interpreter", None)
    if interp is None:
        raise HTTPException(status_code=503, detail="Sequence interpreter unavailable.")
    try:
        return interp.configure(
            enabled=payload.get("enabled"),
            debounce_seconds=payload.get("debounce_seconds"),
            min_confidence=payload.get("min_confidence"),
            backend_url=payload.get("backend_url"),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))