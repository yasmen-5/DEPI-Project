"""
Processing graph executor.

Implements a configurable, modular processing graph for each registered model.
Nodes are independent, optional, and non-mandatory. A model only runs the operations
specified in its configuration.

Supported Input Types:
  - "original_video": Raw encoded video bytes. (Declared, NOT implemented here:
    this graph only consumes decoded frames; a warning is logged at construction.)
  - "frame_sequence": Full ordered list of decoded RGB frames.
  - "individual_frame": Single sampled RGB frame.
  - "video_window": Sliding window of RGB frames.
  - "landmark_sequence": Full ordered list of landmark results.
  - "landmark_window": Sliding window of landmark results.

Supported Processing Nodes:
  - "frame_sampling": Modulo-based downsampling.
  - "landmark_extraction": MediaPipe hand landmark extraction.
  - "sliding_window": Temporal buffer generating fixed-size windows with stride.
  - "feature_transform": Spatial or temporal motion transformations.

Dynamic Input Fitting:
  When a model exposes an `input_spec` (ModelInputSpec), the graph automatically
  resamples any produced window to exactly the temporal length the model requires,
  regardless of how many raw frames arrived. This prevents kernel-size mismatches
  in 3D CNNs (e.g. S3D AvgPool3d kT=2 on a 1-frame tensor) without touching any
  model-specific code.

Segmentation ("cutting") model
------------------------------
A *boundary* finalizes the buffered frames of this graph (emitting one
short/resampled window when enough frames exist) and starts a new segment with a
clean buffer, clean frame-sampling phase, clean max-duration timer and clean
stabilization history. Boundaries are triggered by:

  * ``sequence_boundary=True`` passed to ``process_frame``     -> "sequence_boundary"
  * a rising edge of an external "closed/ended/..." transition -> "early_boundary"
  * hands leaving the frame for longer than the debounce       -> "hand_lost"
  * the segment reaching ``maximum_window_seconds``            -> "maximum_duration"
  * a timestamp gap between two collected frames (opt-in)      -> "collection_gap"

The frame that *triggers* a boundary is never lost: it is processed normally and
becomes part of the new segment (unless the lifecycle gate rejects it). If a
boundary and a normal window are produced by the same call, the extra output is
queued and returned by the next ``process_frame`` / ``flush`` call, in order.

Timestamps: every time-based rule (max duration, collection gap, stabilization
history) needs real, increasing ``timestamp_s`` values. If callers never pass one
(default 0.0) those rules stay inert rather than misfire.
"""
import logging
import math
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np

from backend.media.frame_sampler import FrameSampler
from backend.media.landmark_extractor import extract_landmarks, LandmarkResult
from backend.processing.sliding_window import SlidingWindow
from backend.processing.feature_transform import (  # noqa: F401  (re-exported for compatibility)
    apply_transforms,
    velocity,
    acceleration,
    direction,
    AVAILABLE_TRANSFORMS,
)

if TYPE_CHECKING:
    from backend.registry.interface import RecognitionModel, ModelInputSpec

logger = logging.getLogger(__name__)

DEFAULT_SAMPLING_INTERVAL = 1
DEFAULT_WINDOW_SIZE = 16
DEFAULT_WINDOW_STRIDE = 4

_WINDOW_INPUT_TYPES = ("video_window", "landmark_window")
_SEQUENCE_INPUT_TYPES = ("frame_sequence", "landmark_sequence")
_KNOWN_INPUT_TYPES = (
    "original_video",
    "frame_sequence",
    "individual_frame",
    "video_window",
    "landmark_sequence",
    "landmark_window",
)
_KNOWN_NODES = ("frame_sampling", "landmark_extraction", "sliding_window", "feature_transform")
_TEMPORAL_FEATURES = ("velocity", "acceleration", "direction")
_EARLY_STOP_TRANSITIONS = frozenset({"closed", "ended", "finished", "boundary"})
_GAP_POLICIES = ("drop", "hold")
# Hard memory bound for the stabilization history when timestamps are unusable.
_STABILIZATION_MAX_OBSERVATIONS = 240

_Output = Tuple[Any, Optional[Dict[str, Any]]]


def _finite_number(value: Any) -> Optional[float]:
    """Return float(value) for real, finite numbers (bools excluded), else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class ProcessingGraph:
    """
    Stateful processing graph for a specific model within a session.
    Keeps isolated buffers and temporal state.

    If the associated model exposes an input_spec (ModelInputSpec), the graph
    automatically fits every emitted window to the model's exact temporal target
    before returning it, so models never see a clip shorter than their kernels.

    All public methods are serialized with a re-entrant lock, so configuration
    updates from another thread can no longer interleave with ``process_frame``.
    """

    def __init__(self, model_cfg: Dict[str, Any], model_instance: Optional[Any] = None):
        self._lock = threading.RLock()
        self.model_cfg: Dict[str, Any] = dict(model_cfg)
        self.model_id: str = model_cfg.get("id", "unknown")
        self.input_type: str = model_cfg.get("input", "individual_frame")
        self.nodes: List[str] = list(model_cfg.get("processing", []) or [])
        self.features: List[str] = list(model_cfg.get("features", []) or [])
        self.required_landmarks: Optional[List[str]] = model_cfg.get("landmarks", None)
        # overlay=True: draw red-dot + white-skeleton landmark overlay on each frame
        # before it reaches a video model, matching training data pixel distribution.
        self.overlay: bool = bool(model_cfg.get("overlay", False))
        self.standardize_framing: bool = bool(model_cfg.get("standardize_framing", False))
        # copy_frames=True: store private copies of frames so a decoder that reuses
        # its output buffer cannot alias every frame of a window.
        self.copy_frames: bool = bool(model_cfg.get("copy_frames", False))

        lifecycle_cfg = model_cfg.get("lifecycle", {}) or {}

        # ------------------------------------------------------------------
        # Window settings (validated; invalid values fall back with a warning)
        # ------------------------------------------------------------------
        window_cfg = model_cfg.get("window", {}) or {}

        fps_value = _finite_number(window_cfg.get("fps", 15))
        if fps_value is None or fps_value < 1:
            logger.warning(
                "%s: invalid window.fps=%r; using 15.", self.model_id, window_cfg.get("fps")
            )
            self.fps = 15
        else:
            # Store the validated number, not the raw config value: a numeric
            # string passes validation but breaks the arithmetic below.
            self.fps = int(fps_value) if float(fps_value).is_integer() else fps_value

        seconds_raw = window_cfg.get("window_seconds", None)
        self.window_seconds: Optional[float] = None
        if seconds_raw is not None:
            seconds_value = _finite_number(seconds_raw)
            if seconds_value is None or seconds_value <= 0:
                logger.warning(
                    "%s: invalid window.window_seconds=%r; ignoring.", self.model_id, seconds_raw
                )
            else:
                self.window_seconds = seconds_value

        size_value = _finite_number(window_cfg.get("size")) if window_cfg.get("size") is not None else None
        if window_cfg.get("size") is not None and (size_value is None or size_value < 1):
            logger.warning(
                "%s: invalid window.size=%r; ignoring.", self.model_id, window_cfg.get("size")
            )
            size_value = None
        if size_value is not None:
            self.window_size = int(size_value)
        elif self.window_seconds is not None:
            self.window_size = max(1, int(round(float(self.window_seconds) * self.fps)))
        else:
            self.window_size = DEFAULT_WINDOW_SIZE

        # Displacement (step size between windows when scanning)
        displacement_raw = window_cfg.get("displacement", window_cfg.get("stride", DEFAULT_WINDOW_STRIDE))
        displacement_value = _finite_number(displacement_raw)
        if displacement_value is None or displacement_value < 1:
            logger.warning(
                "%s: invalid window displacement=%r; using %d.",
                self.model_id,
                displacement_raw,
                DEFAULT_WINDOW_STRIDE,
            )
            displacement_value = DEFAULT_WINDOW_STRIDE
        self.displacement: int = int(displacement_value)
        self.window_stride: int = self.displacement
        self.jump_on_detection: bool = window_cfg.get("jump_on_detection", False)
        self.ignore_after_detection_frames = int(
            window_cfg.get("ignore_after_detection_frames", 0)
        )
        if not 0 <= self.ignore_after_detection_frames <= 300:
            raise ValueError(
                "ignore_after_detection_frames must be between 0 and 300."
            )
        self._ignored_frames_remaining = 0
        self.min_window_frames: int = max(1, int(model_cfg.get("min_window_frames", 1)))
        self.resample_short_windows: bool = bool(model_cfg.get("resample_short_windows", True))

        # Minimum number of real frames required for a *boundary* (pause/stop) window.
        # None -> same as min_window_frames. Raise it (e.g. 3) to stop 1-2 frame
        # fragments from being stretched into a full-length clip.
        min_boundary = model_cfg.get("min_boundary_frames", lifecycle_cfg.get("min_boundary_frames"))
        self.min_boundary_frames: Optional[int] = (
            max(1, int(min_boundary)) if _finite_number(min_boundary) is not None else None
        )

        # Sampling settings
        interval = (model_cfg.get("config", {}) or {}).get(
            "sampling_interval", DEFAULT_SAMPLING_INTERVAL
        )
        self._sampler = FrameSampler(interval=interval)

        # Sliding window buffer
        self._window: Optional[SlidingWindow] = None
        if "sliding_window" in self.nodes:
            self._window = SlidingWindow(
                size=self.window_size,
                displacement=self.displacement,
                jump_on_detection=self.jump_on_detection,
                window_seconds=self.window_seconds,
                fps=self.fps,
            )

        # Optional cap for full-sequence accumulation (None = unbounded, offline use).
        max_sequence = model_cfg.get("max_sequence_frames")
        self.max_sequence_frames: Optional[int] = (
            max(1, int(max_sequence)) if _finite_number(max_sequence) is not None else None
        )
        self._sequence_cap_warned = False

        gap_policy = str(model_cfg.get("landmark_gap_policy", "drop")).lower()
        if gap_policy not in _GAP_POLICIES:
            logger.warning(
                "%s: unknown landmark_gap_policy=%r; using 'drop'.", self.model_id, gap_policy
            )
            gap_policy = "drop"
        self.landmark_gap_policy: str = gap_policy

        # Frame buffers and counters
        self._frame_index: int = 0
        self._accumulated_frames: List[np.ndarray] = []
        self._accumulated_landmarks: List[Any] = []
        self._accumulated_timestamps: List[float] = []
        self._window_timestamps: List[float] = []
        self._window_landmark_states: List[Dict[str, bool]] = []
        self._window_duplicate_states: List[bool] = []
        self._window_landmark_smoothing: List[Dict[str, Any]] = []
        self.last_window_metadata: Optional[Dict[str, Any]] = None
        self._deferred_outputs: Deque[_Output] = deque()
        self._last_timestamp_seen: Optional[float] = None
        self._last_collected_timestamp: Optional[float] = None
        self._maximum_duration_start_timestamp: Optional[float] = None
        self._early_stop_active: bool = False
        self._hand_blocked_active: bool = False
        self._lifecycle_seen: bool = False

        # ------------------------------------------------------------------
        # Lifecycle settings
        # ------------------------------------------------------------------
        self.hand_visibility_enabled: bool = bool(
            lifecycle_cfg.get("hand_visibility_enabled", False)
        )
        self.movement_detection_enabled: bool = bool(
            lifecycle_cfg.get("movement_detection_enabled", False)
        )
        self.movement_threshold: float = 0.001
        self.movement_stop_threshold: float = 0.0005
        self.inactivity_seconds: float = 0.5
        self.start_frames: int = 2
        self.reference_fps: float = 15.0
        self.static_pose_recognition: bool = False
        self.gesture_control_enabled: bool = bool(
            lifecycle_cfg.get("gesture_control_enabled", False)
        )
        self._max_window_seconds_explicit: bool = (
            "maximum_window_seconds" in lifecycle_cfg or "maximum_window_seconds" in model_cfg
        )
        self.maximum_window_seconds: float = float(
            lifecycle_cfg.get(
                "maximum_window_seconds",
                model_cfg.get(
                    "maximum_window_seconds",
                    self.window_seconds if self.window_seconds is not None else 4.0,
                ),
            )
        )
        if not np.isfinite(self.maximum_window_seconds) or self.maximum_window_seconds <= 0:
            self.maximum_window_seconds = 4.0
        # None = automatic: the maximum-duration cut is only active when an adaptive
        # lifecycle is in play (explicit maximum_window_seconds, a lifecycle flag, or a
        # lifecycle dict supplied per frame). Plain sliding-window models are no longer
        # chopped into tumbling windows. True/False forces it.
        max_duration_enabled = lifecycle_cfg.get(
            "maximum_duration_enabled", model_cfg.get("maximum_duration_enabled")
        )
        self.maximum_duration_enabled: Optional[bool] = (
            None if max_duration_enabled is None else bool(max_duration_enabled)
        )
        self.early_boundary_enabled: bool = bool(
            lifecycle_cfg.get("early_boundary_enabled", True)
        )
        self.sliding_stabilization_enabled: bool = bool(
            lifecycle_cfg.get("sliding_stabilization_enabled", False)
        )
        stabilization_seconds = _finite_number(lifecycle_cfg.get("stabilization_seconds", 2.0))
        self.stabilization_seconds: float = (
            stabilization_seconds if stabilization_seconds and stabilization_seconds > 0 else 2.0
        )
        self._stabilization_observations: List[tuple] = []
        self.hand_visibility_misses_before_block: int = max(
            1, int(lifecycle_cfg.get("hand_visibility_misses_before_block", 3))
        )
        self._hand_visibility_missing_count: int = 0
        # When hands stay out of view past the debounce, finalize the buffered sign
        # instead of silently concatenating it with whatever comes next.
        self.hand_loss_boundary_enabled: bool = bool(
            lifecycle_cfg.get("hand_loss_boundary_enabled", True)
        )
        # Honor lifecycle["should_infer"]=False by withholding emitted windows.
        self.respect_should_infer: bool = bool(lifecycle_cfg.get("respect_should_infer", True))
        gap_seconds = _finite_number(lifecycle_cfg.get("collection_gap_seconds"))
        self.collection_gap_seconds: Optional[float] = (
            gap_seconds if gap_seconds is not None and gap_seconds > 0 else None
        )
        self.last_eligibility: Optional[Dict[str, Any]] = None
        self._lifecycle_sequence_controller: Optional[Any] = None
        self._lifecycle_gesture_controller: Optional[Any] = None
        self._lifecycle_gesture_buffer: Optional[Any] = None

        passthrough = {
            key: lifecycle_cfg[key]
            for key in (
                "movement_threshold",
                "movement_stop_threshold",
                "inactivity_seconds",
                "start_frames",
                "reference_fps",
                "static_pose_recognition",
            )
            if key in lifecycle_cfg
        }
        if passthrough:
            try:
                self.configure_lifecycle(**passthrough)
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "%s: ignoring invalid lifecycle config %s (%s).",
                    self.model_id,
                    passthrough,
                    exc,
                )

        # Live reference to the model, used to read input_spec for auto-fitting
        self._model_instance: Optional[Any] = model_instance
        self._validate_config()
        self._enforce_model_minimum()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Log (never raise) on configuration that would silently do nothing."""
        if self.input_type not in _KNOWN_INPUT_TYPES:
            logger.warning(
                "%s: unknown input type %r; this graph will never emit.",
                self.model_id,
                self.input_type,
            )
        elif self.input_type == "original_video":
            logger.warning(
                "%s: input 'original_video' is not implemented by ProcessingGraph; "
                "it consumes decoded frames only and will never emit.",
                self.model_id,
            )
        for node in self.nodes:
            if node not in _KNOWN_NODES:
                logger.warning("%s: unknown processing node %r ignored.", self.model_id, node)
        if self.input_type in _WINDOW_INPUT_TYPES and "sliding_window" not in self.nodes:
            logger.warning(
                "%s: input %r requires the 'sliding_window' node; this graph will never emit.",
                self.model_id,
                self.input_type,
            )
        for feature in self.features:
            if feature in _TEMPORAL_FEATURES:
                continue
            try:
                known = feature in AVAILABLE_TRANSFORMS
            except TypeError:
                known = True
            if not known:
                logger.warning("%s: unknown feature transform %r.", self.model_id, feature)

    def attach_model(self, model_instance: Any) -> None:
        """
        Bind the live model instance to this graph after construction.
        Called by the session manager once the model is loaded.
        """
        with self._lock:
            self._model_instance = model_instance
            self._enforce_model_minimum()

    def _enforce_model_minimum(self) -> None:
        if self._model_instance is None:
            return
        spec = self._model_instance.input_spec
        self.min_window_frames = max(self.min_window_frames, int(spec.min_frames))
        if self._window is not None and self.window_size < self.min_window_frames:
            self.window_size = self.min_window_frames
            self._window.size = self.window_size

    # ------------------------------------------------------------------
    # Model-spec fitting
    # ------------------------------------------------------------------

    def _fit_to_spec(self, sequence: List[Any]) -> List[Any]:
        """
        Dynamically fit a sequence to the model's declared input_spec.

        Uses the model's own fit_sequence() helper (which does uniform temporal
        resampling) so the sequence length matches exactly what the model's
        architecture needs, before the data ever reaches predict().

        Always returns a new list (never the caller's / the window's own list).

        Works for:
          - video_window (List[np.ndarray])
          - landmark_window (List[LandmarkResult])
          - frame_sequence / landmark_sequence
        """
        if self._model_instance is None:
            return list(sequence)
        spec = self._model_instance.input_spec

        if len(sequence) < spec.min_frames:
            raise ValueError(
                f"{self.model_id} requires at least {spec.min_frames} source frames; "
                f"received {len(sequence)}."
            )

        target = spec.target_frames
        if target is not None:
            target = max(spec.min_frames, target)
        if target is None or len(sequence) == target:
            return list(sequence)

        fitted = self._model_instance.fit_sequence(sequence, target_len=target)
        if len(fitted) != target:
            raise ValueError(
                f"{self.model_id} returned {len(fitted)} fitted frames; expected {target}."
            )
        return fitted

    def _standardize_frames(self, frames: List[Any]) -> List[Any]:
        try:
            from training.core.signer_framing import standardize_clip_framing
        except ImportError as exc:
            raise RuntimeError(
                f"{self.model_id}: standardize_framing=True requires the "
                "'training.core.signer_framing' module, which could not be imported."
            ) from exc
        standardized = standardize_clip_framing(frames)
        if standardized is None:
            logger.warning(
                "%s: standardize_clip_framing returned None; using unstandardized frames.",
                self.model_id,
            )
            return list(frames)
        if len(standardized) != len(frames):
            logger.warning(
                "%s: standardize_clip_framing changed clip length %d -> %d.",
                self.model_id,
                len(frames),
                len(standardized),
            )
        return standardized

    @staticmethod
    def _input_frame_count(model_input: Any) -> Optional[int]:
        if isinstance(model_input, dict):
            window = model_input.get("window")
            return len(window) if isinstance(window, list) else None
        if isinstance(model_input, list):
            return len(model_input)
        return None

    # ------------------------------------------------------------------
    # Window metadata
    # ------------------------------------------------------------------

    def _track_window_item(
        self,
        timestamp_s: float,
        landmark_result: Optional[LandmarkResult],
        identical_to_previous_frame: bool,
        landmark_smoothing: Optional[Dict[str, Any]],
    ) -> None:
        self._window_timestamps.append(timestamp_s)
        self._window_duplicate_states.append(identical_to_previous_frame)
        self._window_landmark_smoothing.append(landmark_smoothing or {})
        self._window_landmark_states.append({
            "result_available": landmark_result is not None,
            "detected": bool(landmark_result and landmark_result.detected),
            "hands": bool(landmark_result and landmark_result.hands),
            "pose": bool(landmark_result and landmark_result.pose is not None),
            "extraction_error": bool(
                landmark_result and landmark_result.extraction_error
            ),
        })
        keep = max(1, int(self.window_size))
        del self._window_timestamps[:-keep]
        del self._window_duplicate_states[:-keep]
        del self._window_landmark_smoothing[:-keep]
        del self._window_landmark_states[:-keep]

    def _clear_window_tracking(self) -> None:
        self._window_timestamps.clear()
        self._window_duplicate_states.clear()
        self._window_landmark_smoothing.clear()
        self._window_landmark_states.clear()

    def _resampling_info(self, source_count: int, model_input_count: Optional[int]) -> Dict[str, Any]:
        method = getattr(
            self._model_instance,
            "temporal_resampling_method",
            "uniform_nearest_index",
        )
        interpolated = getattr(self._model_instance, "temporal_resampling_interpolated", None)
        if interpolated is None:
            interpolated = any(
                token in str(method).lower() for token in ("interp", "linear")
            )
        return {
            "applied": model_input_count is not None and model_input_count != source_count,
            "method": method,
            "duplicates_possible": (
                method == "uniform_nearest_index"
                and model_input_count is not None
                and model_input_count > 1
                and source_count > 0
                and model_input_count > source_count
            ),
            "interpolated": bool(interpolated),
        }

    def _describe_window(
        self,
        source_window: List[Any],
        model_input: Any,
        model_input_frame_count: Optional[int] = None,
        source_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Describe an emitted window.

        ``source_count`` is the number of REAL frames behind the window. It differs
        from ``len(source_window)`` when the window buffer already stretched a short
        remainder up to full size; metadata is always sliced by the real count.
        """
        if source_count is None:
            source_count = len(source_window)
        source_count = max(0, int(source_count))
        if source_count > 0:
            timestamps = self._window_timestamps[-source_count:]
            landmark_states = self._window_landmark_states[-source_count:]
            smoothing_states = self._window_landmark_smoothing[-source_count:]
            duplicate_states = self._window_duplicate_states[-source_count:]
        else:
            timestamps, landmark_states, smoothing_states, duplicate_states = [], [], [], []
        have_timestamps = source_count > 0 and len(timestamps) == source_count
        duration = (
            max(0.0, timestamps[-1] - timestamps[0])
            if have_timestamps and source_count > 1
            else None
        )
        model_input_count = model_input_frame_count
        if model_input_count is None:
            model_input_count = self._input_frame_count(model_input)
        adjustments = [
            state["mean_absolute_adjustment"]
            for state in smoothing_states
            if isinstance(state.get("mean_absolute_adjustment"), (int, float))
        ]
        return {
            "input_mode": "sliding_window",
            "window_size": self.window_size,
            "window_stride": self.displacement,
            "window_fps": self.fps,
            "source_frame_count": source_count,
            "start_timestamp_seconds": timestamps[0] if have_timestamps else None,
            "end_timestamp_seconds": timestamps[-1] if have_timestamps else None,
            "identical_consecutive_frames": sum(duplicate_states),
            "model_input_frame_count": model_input_count,
            "window_duration_seconds": duration,
            "sampled_fps": (
                (source_count - 1) / duration
                if duration is not None and duration > 0
                else None
            ),
            "temporal_resampling": self._resampling_info(source_count, model_input_count),
            "landmarks": {
                "observations": len(landmark_states),
                "extraction_result_frames": sum(state["result_available"] for state in landmark_states),
                "detected_frames": sum(state["detected"] for state in landmark_states),
                "frames_with_hands": sum(state["hands"] for state in landmark_states),
                "frames_with_pose": sum(state["pose"] for state in landmark_states),
                "extraction_error_frames": sum(
                    state["extraction_error"] for state in landmark_states
                ),
            },
            "landmark_smoothing": {
                "applied_frames": sum(bool(state.get("applied")) for state in smoothing_states),
                "alpha": next(
                    (state.get("alpha") for state in reversed(smoothing_states) if "alpha" in state),
                    None,
                ),
                "mean_absolute_adjustment": (
                    float(np.mean(adjustments)) if adjustments else None
                ),
            },
        }

    def _describe_sequence(
        self,
        source_count: int,
        model_input: Any,
        timestamps: List[float],
    ) -> Dict[str, Any]:
        have_timestamps = len(timestamps) == source_count and source_count > 0
        duration = (
            max(0.0, timestamps[-1] - timestamps[0])
            if have_timestamps and source_count > 1
            else None
        )
        model_count = self._input_frame_count(model_input)
        return {
            "input_mode": self.input_type,
            "source_frame_count": source_count,
            "model_input_frame_count": model_count,
            "start_timestamp_seconds": timestamps[0] if have_timestamps else None,
            "end_timestamp_seconds": timestamps[-1] if have_timestamps else None,
            "window_duration_seconds": duration,
            "sampled_fps": (
                (source_count - 1) / duration
                if duration is not None and duration > 0
                else None
            ),
            "temporal_resampling": self._resampling_info(source_count, model_count),
        }

    # ------------------------------------------------------------------
    # Detection feedback / parameter updates
    # ------------------------------------------------------------------

    def notify_detection(self, verified: bool) -> None:
        """Apply an optional transition skip; otherwise preserve fixed stride."""
        with self._lock:
            if verified and self.ignore_after_detection_frames > 0:
                self.reset()
                self._ignored_frames_remaining = self.ignore_after_detection_frames
                return
            if self._window is not None:
                self._window.on_detection(verified)

    def update_window_params(
        self,
        window_seconds: Optional[float] = None,
        displacement: Optional[int] = None,
        jump_on_detection: Optional[bool] = None,
        fps: Optional[int] = None,
        size: Optional[int] = None,
        ignore_after_detection_frames: Optional[int] = None,
        maximum_window_seconds: Optional[float] = None,
        early_boundary_enabled: Optional[bool] = None,
        sliding_stabilization_enabled: Optional[bool] = None,
    ) -> None:
        """Dynamically update window parameters for this graph."""
        with self._lock:
            if all(
                value is None
                for value in (
                    window_seconds,
                    displacement,
                    jump_on_detection,
                    fps,
                    size,
                    ignore_after_detection_frames,
                    maximum_window_seconds,
                    early_boundary_enabled,
                    sliding_stabilization_enabled,
                )
            ):
                # Nothing to change: do not discard the buffered frames.
                return
            # Validate everything that can raise BEFORE mutating anything.
            if ignore_after_detection_frames is not None and not (
                0 <= ignore_after_detection_frames <= 300
            ):
                raise ValueError(
                    "ignore_after_detection_frames must be between 0 and 300."
                )
            if maximum_window_seconds is not None and (
                not np.isfinite(maximum_window_seconds) or maximum_window_seconds <= 0
            ):
                raise ValueError("maximum_window_seconds must be finite and positive.")

            if fps is not None and np.isfinite(fps) and fps >= 1:
                self.fps = fps
            if window_seconds is not None and np.isfinite(window_seconds) and window_seconds > 0:
                self.window_seconds = window_seconds
                self.window_size = max(1, int(round(window_seconds * self.fps)))
                if not self._max_window_seconds_explicit:
                    self.maximum_window_seconds = float(window_seconds)
            elif size is not None and size >= 1:
                self.window_size = int(size)
                # A stale window_seconds would disagree with the explicit size.
                self.window_seconds = None
            elif fps is not None and self.window_seconds is not None:
                # fps changed but the duration is the source of truth: re-derive frames.
                self.window_size = max(1, int(round(float(self.window_seconds) * self.fps)))
            self.window_size = max(self.window_size, self.min_window_frames)

            if displacement is not None and displacement >= 1:
                self.displacement = int(displacement)
                self.window_stride = self.displacement

            if jump_on_detection is not None:
                self.jump_on_detection = bool(jump_on_detection)

            if ignore_after_detection_frames is not None:
                self.ignore_after_detection_frames = int(ignore_after_detection_frames)
            if maximum_window_seconds is not None:
                self.maximum_window_seconds = float(maximum_window_seconds)
                self._max_window_seconds_explicit = True
            if early_boundary_enabled is not None:
                self.early_boundary_enabled = bool(early_boundary_enabled)
            if sliding_stabilization_enabled is not None:
                self.sliding_stabilization_enabled = bool(sliding_stabilization_enabled)

            if self._window is not None:
                self._window.size = self.window_size
                self._window.displacement = self.displacement
                self._window.stride = self.displacement
                self._window.jump_on_detection = self.jump_on_detection
                self._window.fps = self.fps
                self._window.window_seconds = self.window_seconds
                self._window.reset()

            self._clear_segment_state()
            self._deferred_outputs.clear()
            self._early_stop_active = False
            self.last_window_metadata = None
            self._ignored_frames_remaining = 0

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _clear_segment_state(self) -> None:
        """Forget everything that belongs to the segment currently being collected.

        Does not touch lifecycle gate state, the pending transition skip, queued
        outputs or ``last_window_metadata``.
        """
        self._sampler.reset()
        if self._window is not None:
            self._window.reset()
        self._frame_index = 0
        self._accumulated_frames.clear()
        self._accumulated_landmarks.clear()
        self._accumulated_timestamps.clear()
        self._clear_window_tracking()
        self._stabilization_observations.clear()
        self._maximum_duration_start_timestamp = None
        self._last_collected_timestamp = None

    def reset(self, preserve_transition_skip: bool = False) -> None:
        """Reset internal buffers and frame counters between sessions or videos."""
        with self._lock:
            ignored_frames_remaining = (
                self._ignored_frames_remaining if preserve_transition_skip else 0
            )
            self._clear_segment_state()
            self._deferred_outputs.clear()
            self._early_stop_active = False
            self.last_window_metadata = None
            self._ignored_frames_remaining = ignored_frames_remaining

    def consume_transition_skip_frame(self) -> bool:
        """Consume one incoming frame without adding it to this model's input."""
        with self._lock:
            if self._ignored_frames_remaining <= 0:
                return False

            self._ignored_frames_remaining -= 1
            self._frame_index += 1
            self.last_window_metadata = {
                "transition_frame_ignored": True,
                "ignored_frames_remaining": self._ignored_frames_remaining,
            }
            if self._ignored_frames_remaining == 0:
                self._frame_index = 0
                self._sampler.reset()
            return True

    @property
    def current_window_size(self) -> int:
        if self._window is None:
            return 0
        return int(self._window.current_size)

    @property
    def has_pending_window(self) -> bool:
        """Return whether a final flush would contain a not-yet-emitted window."""
        with self._lock:
            if self._deferred_outputs:
                return True
            if self.input_type in _SEQUENCE_INPUT_TYPES:
                return bool(self._accumulated_frames or self._accumulated_landmarks)
            if self._window is None or not self._window.has_unemitted_data:
                return False
            return self._window.current_size >= self.min_window_frames

    # ------------------------------------------------------------------
    # Lifecycle configuration / status
    # ------------------------------------------------------------------

    def configure_lifecycle(
        self,
        *,
        hand_visibility_enabled: Optional[bool] = None,
        movement_detection_enabled: Optional[bool] = None,
        gesture_control_enabled: Optional[bool] = None,
        movement_threshold: Optional[float] = None,
        movement_stop_threshold: Optional[float] = None,
        inactivity_seconds: Optional[float] = None,
        start_frames: Optional[int] = None,
        reference_fps: Optional[float] = None,
        static_pose_recognition: Optional[bool] = None,
        hand_visibility_misses_before_block: Optional[int] = None,
        maximum_window_seconds: Optional[float] = None,
        early_boundary_enabled: Optional[bool] = None,
        sliding_stabilization_enabled: Optional[bool] = None,
        maximum_duration_enabled: Optional[bool] = None,
        hand_loss_boundary_enabled: Optional[bool] = None,
        respect_should_infer: Optional[bool] = None,
        collection_gap_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Configure frame eligibility for this model graph without mutating other graphs.

        The update is atomic: every value is validated first, and nothing is changed
        if any of them is invalid.
        """
        with self._lock:
            next_movement_threshold = (
                float(movement_threshold)
                if movement_threshold is not None
                else self.movement_threshold
            )
            next_movement_stop_threshold = (
                float(movement_stop_threshold)
                if movement_stop_threshold is not None
                else self.movement_stop_threshold
            )
            if (
                not np.isfinite(next_movement_threshold)
                or next_movement_threshold <= 0
                or not np.isfinite(next_movement_stop_threshold)
                or next_movement_stop_threshold < 0
                or next_movement_stop_threshold >= next_movement_threshold
            ):
                raise ValueError(
                    "Movement stop threshold must be non-negative and lower than the positive start threshold."
                )
            next_inactivity = self.inactivity_seconds
            if inactivity_seconds is not None:
                if not np.isfinite(inactivity_seconds) or inactivity_seconds <= 0:
                    raise ValueError("inactivity_seconds must be finite and positive.")
                next_inactivity = float(inactivity_seconds)
            next_start_frames = self.start_frames
            if start_frames is not None:
                if int(start_frames) < 1:
                    raise ValueError("start_frames must be positive.")
                next_start_frames = int(start_frames)
            next_reference_fps = self.reference_fps
            if reference_fps is not None:
                if not np.isfinite(reference_fps) or reference_fps <= 0:
                    raise ValueError("reference_fps must be finite and positive.")
                next_reference_fps = float(reference_fps)

            next_maximum = self.maximum_window_seconds
            maximum_explicit = self._max_window_seconds_explicit
            if maximum_window_seconds is not None:
                if np.isfinite(maximum_window_seconds) and maximum_window_seconds > 0:
                    next_maximum = float(maximum_window_seconds)
                    maximum_explicit = True
                else:
                    logger.warning(
                        "%s: ignoring invalid maximum_window_seconds=%r.",
                        self.model_id,
                        maximum_window_seconds,
                    )
            next_gap = self.collection_gap_seconds
            if collection_gap_seconds is not None:
                gap_value = _finite_number(collection_gap_seconds)
                next_gap = gap_value if gap_value is not None and gap_value > 0 else None

            # ---- apply (nothing below can raise) ----
            if hand_visibility_enabled is not None:
                self.hand_visibility_enabled = bool(hand_visibility_enabled)
            if movement_detection_enabled is not None:
                self.movement_detection_enabled = bool(movement_detection_enabled)
            if gesture_control_enabled is not None:
                self.gesture_control_enabled = bool(gesture_control_enabled)
            self.movement_threshold = next_movement_threshold
            self.movement_stop_threshold = next_movement_stop_threshold
            self.inactivity_seconds = next_inactivity
            self.start_frames = next_start_frames
            self.reference_fps = next_reference_fps
            if static_pose_recognition is not None:
                self.static_pose_recognition = bool(static_pose_recognition)
            if hand_visibility_misses_before_block is not None:
                self.hand_visibility_misses_before_block = max(
                    1,
                    int(hand_visibility_misses_before_block),
                )
            self.maximum_window_seconds = next_maximum
            self._max_window_seconds_explicit = maximum_explicit
            if maximum_duration_enabled is not None:
                self.maximum_duration_enabled = bool(maximum_duration_enabled)
            if early_boundary_enabled is not None:
                self.early_boundary_enabled = bool(early_boundary_enabled)
            if sliding_stabilization_enabled is not None:
                self.sliding_stabilization_enabled = bool(sliding_stabilization_enabled)
                if not self.sliding_stabilization_enabled:
                    self._stabilization_observations.clear()
            if hand_loss_boundary_enabled is not None:
                self.hand_loss_boundary_enabled = bool(hand_loss_boundary_enabled)
            if respect_should_infer is not None:
                self.respect_should_infer = bool(respect_should_infer)
            self.collection_gap_seconds = next_gap

            return self.lifecycle_status()

    def lifecycle_status(self) -> Dict[str, Any]:
        gesture_state = (
            getattr(self._lifecycle_gesture_controller, "state", "DISABLED")
            if self.gesture_control_enabled
            else "DISABLED"
        )
        return {
            "hand_visibility_enabled": self.hand_visibility_enabled,
            "movement_detection_enabled": self.movement_detection_enabled,
            "movement_threshold": self.movement_threshold,
            "movement_stop_threshold": self.movement_stop_threshold,
            "inactivity_seconds": self.inactivity_seconds,
            "start_frames": self.start_frames,
            "reference_fps": self.reference_fps,
            "static_pose_recognition": self.static_pose_recognition,
            "gesture_control_enabled": self.gesture_control_enabled,
            "gesture_state": str(gesture_state),
            "maximum_window_seconds": self.maximum_window_seconds,
            "maximum_duration_enabled": self.maximum_duration_enabled,
            "maximum_duration_active": self._max_duration_active(),
            "early_boundary_enabled": self.early_boundary_enabled,
            "sliding_stabilization_enabled": self.sliding_stabilization_enabled,
            "hand_visibility_misses_before_block": self.hand_visibility_misses_before_block,
            "hand_loss_boundary_enabled": self.hand_loss_boundary_enabled,
            "respect_should_infer": self.respect_should_infer,
            "collection_gap_seconds": self.collection_gap_seconds,
        }

    def _hand_visible(self, landmark_result: Optional[LandmarkResult]) -> bool:
        if not self.hand_visibility_enabled:
            return True
        if landmark_result is None:
            return False
        if getattr(landmark_result, "hands", None):
            return True
        if getattr(landmark_result, "left_hand", None) is not None:
            return True
        if getattr(landmark_result, "right_hand", None) is not None:
            return True
        return False

    # ------------------------------------------------------------------
    # Landmark stabilization
    # ------------------------------------------------------------------

    @staticmethod
    def _mean_part(observations: List[Any], name: str) -> Optional[np.ndarray]:
        """Mean of one landmark part across observations; None stays None.

        Only same-shaped, non-empty (not all-zero) arrays are averaged, so a part
        that was missing in earlier frames (None, or encoded as zeros) cannot drag
        the average toward the origin.
        """
        latest = getattr(observations[-1], name, None)
        if latest is None:
            return None
        latest_array = np.asarray(latest, dtype=np.float32)
        if not np.any(latest_array):
            return latest_array
        arrays = []
        for observation in observations:
            value = getattr(observation, name, None)
            if value is None:
                continue
            array = np.asarray(value, dtype=np.float32)
            if array.shape == latest_array.shape and np.any(array):
                arrays.append(array)
        if not arrays:
            return latest_array
        return np.mean(np.stack(arrays, axis=0), axis=0).astype(np.float32)

    @staticmethod
    def _stabilize_hands(observations: List[Any]) -> List[Dict[str, Any]]:
        """Stabilize the `hands` list consistently with right_hand/left_hand."""
        latest_hands = getattr(observations[-1], "hands", None) or []
        stabilized: List[Dict[str, Any]] = []
        for position, hand in enumerate(latest_hands):
            new_hand = dict(hand)
            landmarks = hand.get("landmarks")
            if landmarks is None:
                stabilized.append(new_hand)
                continue
            latest_array = np.asarray(landmarks, dtype=np.float32)
            if not np.any(latest_array):
                stabilized.append(new_hand)
                continue
            handedness = hand.get("handedness")
            # Which occurrence of this handedness label is this hand in the frame?
            occurrence = sum(
                1 for earlier in latest_hands[:position] if earlier.get("handedness") == handedness
            )
            arrays = []
            for observation in observations:
                same_label = [
                    candidate
                    for candidate in (getattr(observation, "hands", None) or [])
                    if candidate.get("handedness") == handedness
                ]
                if occurrence < len(same_label):
                    candidate_landmarks = same_label[occurrence].get("landmarks")
                    if candidate_landmarks is None:
                        continue
                    array = np.asarray(candidate_landmarks, dtype=np.float32)
                    if array.shape == latest_array.shape and np.any(array):
                        arrays.append(array)
            if arrays:
                new_hand["landmarks"] = np.mean(np.stack(arrays, axis=0), axis=0).astype(np.float32)
            stabilized.append(new_hand)
        return stabilized

    def stabilize_landmark_result(
        self,
        landmark_result: Optional[LandmarkResult],
        timestamp_s: float,
    ) -> Optional[LandmarkResult]:
        """Temporal-mean stabilization for landmark windows (default 2 s history).

        Averages only identical landmark parts (right_hand, left_hand, pose, face and
        the `hands` list). RGB frames are never passed through this method. A part
        that is None in the current frame stays None; no temporal sign boundary is
        inferred. History is cleared on every boundary / reset, bounded by both time
        and a hard observation cap, and restarted if timestamps go backwards.
        """
        with self._lock:
            if not self.sliding_stabilization_enabled or landmark_result is None:
                return landmark_result
            timestamp = _finite_number(timestamp_s)
            if timestamp is None:
                timestamp = (
                    self._stabilization_observations[-1][0]
                    if self._stabilization_observations
                    else 0.0
                )

            history = self._stabilization_observations
            if history and timestamp < history[-1][0]:
                history = []  # clock went backwards: a new stream started
            cutoff = timestamp - self.stabilization_seconds
            history = [(t, o) for t, o in history if t >= cutoff]
            history.append((timestamp, landmark_result))
            history = history[-_STABILIZATION_MAX_OBSERVATIONS:]
            self._stabilization_observations = history
            observations = [item[1] for item in history]

            return LandmarkResult(
                detected=landmark_result.detected,
                right_hand=self._mean_part(observations, "right_hand"),
                left_hand=self._mean_part(observations, "left_hand"),
                pose=self._mean_part(observations, "pose"),
                face=self._mean_part(observations, "face"),
                hands=self._stabilize_hands(observations),
                raw=landmark_result.raw,
                extraction_error=landmark_result.extraction_error,
            )

    # ------------------------------------------------------------------
    # Lifecycle evaluation
    # ------------------------------------------------------------------

    def evaluate_lifecycle(
        self,
        landmark_result: Optional[LandmarkResult],
        timestamp_s: float,
        lifecycle: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Central frame eligibility decision for this model's sliding window.

        Movement and gesture state are supplied by the existing backend
        SequenceController/GestureSegmentation components. This graph does not
        instantiate or compete with either state machine.
        """
        with self._lock:
            visible = self._hand_visible(landmark_result)
            if visible:
                self._hand_visibility_missing_count = 0
            else:
                self._hand_visibility_missing_count += 1

            hand_visible = (
                visible
                or self._hand_visibility_missing_count < self.hand_visibility_misses_before_block
            )

            movement_status: Dict[str, Any] = {
                "enabled": self.movement_detection_enabled,
                "should_collect": True,
                "should_infer": True,
                "reason": (
                    "movement_status_unavailable"
                    if self.movement_detection_enabled
                    else "movement_detection_disabled"
                ),
            }
            if lifecycle is not None:
                supplied_movement = lifecycle.get("movement_status")
                if isinstance(supplied_movement, dict):
                    movement_status = dict(supplied_movement)
                elif isinstance(lifecycle.get("movement"), dict):
                    movement_status = dict(lifecycle["movement"])
                elif "should_collect" in lifecycle or "should_infer" in lifecycle:
                    movement_status = {
                        "enabled": self.movement_detection_enabled,
                        "should_collect": bool(lifecycle.get("should_collect", True)),
                        "should_infer": bool(lifecycle.get("should_infer", True)),
                        "reason": lifecycle.get("reason", "movement_status"),
                        "transition": lifecycle.get("transition", "none"),
                    }
            # A supplied status may be partial; missing flags default to permissive.
            should_collect_movement = bool(movement_status.get("should_collect", True))
            should_infer_movement = bool(movement_status.get("should_infer", True))

            should_collect = bool(hand_visible and should_collect_movement)
            should_infer = bool(hand_visible and should_infer_movement)
            return {
                "eligible": should_collect,
                "should_collect": should_collect,
                "should_infer": should_infer,
                "hand_visible": visible,
                "hand_blocked": not hand_visible,
                "hand_visibility_missing_count": self._hand_visibility_missing_count,
                "movement": movement_status,
            }

    def _max_duration_active(self) -> bool:
        if self.maximum_duration_enabled is not None:
            return bool(self.maximum_duration_enabled)
        return bool(
            self._max_window_seconds_explicit
            or self.hand_visibility_enabled
            or self.movement_detection_enabled
            or self.gesture_control_enabled
            or self._lifecycle_seen
        )

    def maximum_duration_reached(self, timestamp_s: float) -> bool:
        """Return whether this model's current source segment has reached its maximum.

        The first call after a reset/boundary starts the segment clock at that
        timestamp. The clock is restarted by every boundary, so it can no longer
        stay expired and fire on every following frame.
        """
        with self._lock:
            timestamp = _finite_number(timestamp_s)
            if timestamp is None:
                return False
            if self._maximum_duration_start_timestamp is None:
                self._maximum_duration_start_timestamp = timestamp
            duration = max(
                0.0,
                timestamp - self._maximum_duration_start_timestamp,
            )
            return duration >= self.maximum_window_seconds

    def lifecycle_requests_early_stop(self, lifecycle: Optional[Dict[str, Any]]) -> bool:
        if not self.early_boundary_enabled or lifecycle is None:
            return False
        status = lifecycle.get("movement_status")
        if not isinstance(status, dict):
            status = lifecycle.get("movement")
        if not isinstance(status, dict):
            status = lifecycle
        transition = str(status.get("transition", "none")).lower()
        return transition in _EARLY_STOP_TRANSITIONS

    # ------------------------------------------------------------------
    # Boundaries
    # ------------------------------------------------------------------

    def _boundary_min_frames(self) -> int:
        if self.min_boundary_frames is not None:
            return max(self.min_window_frames, int(self.min_boundary_frames))
        return self.min_window_frames

    def _emit_remainder(self, min_frames: int) -> Optional[Any]:
        """Emit whatever the sliding window still holds, if there is enough of it.

        Sets ``last_window_metadata`` on success. Does not clear any buffers.
        Returns None when nothing new is buffered, the remainder is too short, or the
        remainder cannot be fitted to the model (logged, never raised).
        """
        if self._window is None:
            return None
        if not getattr(self._window, "has_unemitted_data", True):
            return None
        # flush() returns at most `size` items, so the real count is capped too;
        # otherwise the metadata slices (timestamps, landmarks) no longer match.
        real_count = min(int(self._window.current_size), int(self._window.size))
        min_frames = max(1, int(min_frames))
        if real_count < min_frames:
            return None
        remainder = self._window.flush(
            min_items=min_frames,
            resample=self.resample_short_windows,
        )
        if remainder is None:
            return None
        try:
            source_window = remainder
            if self.input_type == "video_window" and self.standardize_framing:
                remainder = self._standardize_frames(remainder)
            fitted = self._fit_to_spec(remainder)
            model_input: Any = fitted
            if self.input_type == "landmark_window" and "feature_transform" in self.nodes:
                model_input = self._transform_landmark_window(fitted)
        except ValueError as exc:
            logger.warning("%s: discarding unusable window remainder: %s", self.model_id, exc)
            return None
        self.last_window_metadata = self._describe_window(
            source_window,
            model_input,
            model_input_frame_count=len(fitted),
            source_count=real_count,
        )
        return model_input

    def apply_sequence_boundary(
        self,
        boundary_id: Optional[str] = None,
        finalize: bool = True,
    ) -> Optional[Any]:
        """Finalize only this graph at an intentional generated-sequence boundary.

        Emits the buffered remainder (if it is long enough and has not already been
        emitted), then restarts the segment: buffers, sampling phase, max-duration
        clock and stabilization history are all cleared. ``last_window_metadata``
        keeps the real description of the emitted window plus boundary markers.
        """
        with self._lock:
            boundary_input = None
            described: Optional[Dict[str, Any]] = None
            if finalize:
                if self.input_type in _SEQUENCE_INPUT_TYPES:
                    boundary_input = self._flush_buffers()
                elif self._window is not None:
                    boundary_input = self._emit_remainder(self._boundary_min_frames())
                if boundary_input is not None and self.last_window_metadata:
                    described = dict(self.last_window_metadata)
            self._clear_segment_state()
            metadata: Dict[str, Any] = described or {}
            metadata["intentional_sequence_boundary"] = True
            metadata["boundary_id"] = boundary_id
            metadata.setdefault("source_frame_count", 0)
            metadata.setdefault(
                "model_input_frame_count", self._input_frame_count(boundary_input)
            )
            self.last_window_metadata = metadata
            return boundary_input

    def _collect_boundary(
        self,
        outputs: List[_Output],
        reason: str,
        boundary_id: str,
    ) -> bool:
        output = self.apply_sequence_boundary(boundary_id=boundary_id, finalize=True)
        metadata = dict(self.last_window_metadata or {})
        metadata["boundary_reason"] = reason
        if reason == "sequence_boundary":
            metadata["boundary_finalized"] = output is not None
        self.last_window_metadata = metadata
        if output is not None:
            outputs.append((output, metadata))
            return True
        return False

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def _clean_timestamp(self, value: Any) -> float:
        timestamp = _finite_number(value)
        if timestamp is None:
            return self._last_timestamp_seen if self._last_timestamp_seen is not None else 0.0
        self._last_timestamp_seen = timestamp
        return timestamp

    def _draw_overlay(self, frame: np.ndarray, landmark_result: LandmarkResult) -> np.ndarray:
        import cv2 as _cv2
        from backend.media.draw_landmarks import draw_landmarks_on_frame
        bgr = _cv2.cvtColor(frame, _cv2.COLOR_RGB2BGR)
        bgr_drawn = draw_landmarks_on_frame(bgr, landmark_result)
        return _cv2.cvtColor(bgr_drawn, _cv2.COLOR_BGR2RGB)

    def _cap_sequence(self) -> None:
        cap = self.max_sequence_frames
        if cap is None:
            return
        overflow = max(len(self._accumulated_frames), len(self._accumulated_landmarks)) - cap
        if overflow <= 0:
            return
        if not self._sequence_cap_warned:
            logger.warning(
                "%s: sequence buffer exceeded max_sequence_frames=%d; dropping oldest frames.",
                self.model_id,
                cap,
            )
            self._sequence_cap_warned = True
        del self._accumulated_frames[:-cap]
        del self._accumulated_landmarks[:-cap]
        del self._accumulated_timestamps[:-cap]

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_s: float = 0.0,
        precomputed_lr: Optional[LandmarkResult] = None,
        identical_to_previous_frame: bool = False,
        landmark_smoothing: Optional[Dict[str, Any]] = None,
        sequence_boundary: bool = False,
        lifecycle: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """
        Process a single RGB frame through this model's active processing path.

        Args:
            frame: RGB uint8 numpy array [H, W, 3].
            timestamp_s: Optional frame timestamp (seconds, increasing). Time-based
                         rules are inert without it.
            precomputed_lr: Optional shared LandmarkResult extracted once per frame
                            across all models to avoid redundant MediaPipe calls.
                            If omitted and landmarks are needed, they are extracted
                            exactly once per frame and reused by every consumer.
            identical_to_previous_frame: Metadata flag for duplicate frames.
            landmark_smoothing: Metadata about caller-side smoothing.
            sequence_boundary: Finalize this graph's segment before this frame.
            lifecycle: Optional lifecycle/movement status dict from the controller.

        Returns:
            The prepared model input (if a window/frame is ready for inference),
            or None if more data is needed (e.g. accumulating windows or full
            sequences). When one call produces two outputs (a boundary window and a
            normal window) the second is returned by the next call.
        """
        with self._lock:
            self.last_window_metadata = None
            outputs = self._process_frame_core(
                frame,
                timestamp_s,
                precomputed_lr,
                identical_to_previous_frame,
                landmark_smoothing,
                sequence_boundary,
                lifecycle,
            )
            self._deferred_outputs.extend(outputs)
            if self._deferred_outputs:
                model_input, metadata = self._deferred_outputs.popleft()
                self.last_window_metadata = metadata
                return model_input
            return None

    def _process_frame_core(
        self,
        frame: np.ndarray,
        timestamp_s: float,
        precomputed_lr: Optional[LandmarkResult],
        identical_to_previous_frame: bool,
        landmark_smoothing: Optional[Dict[str, Any]],
        sequence_boundary: bool,
        lifecycle: Optional[Dict[str, Any]],
    ) -> List[_Output]:
        outputs: List[_Output] = []
        timestamp = self._clean_timestamp(timestamp_s)

        if lifecycle is not None:
            self._lifecycle_seen = True
            if "sliding_stabilization_enabled" in lifecycle:
                self.sliding_stabilization_enabled = bool(
                    lifecycle["sliding_stabilization_enabled"]
                )
                if not self.sliding_stabilization_enabled:
                    self._stabilization_observations.clear()

        # --- 1. Explicit and lifecycle-requested boundaries -------------------
        # The current frame is NOT consumed by a boundary: it continues below and
        # becomes the first frame of the new segment (if the gate accepts it).
        if sequence_boundary:
            self._collect_boundary(
                outputs, "sequence_boundary", f"{self.model_id}:intentional-freeze"
            )
        early_stop = self.lifecycle_requests_early_stop(lifecycle)
        if early_stop and not self._early_stop_active:  # rising edge only
            self._collect_boundary(
                outputs, "early_boundary", f"{self.model_id}:lifecycle-stop"
            )
        self._early_stop_active = early_stop

        # --- 2. Landmarks needed by the eligibility gate ----------------------
        landmark_nodes = (
            "landmark_extraction" in self.nodes or self.input_type in ("landmark_sequence", "landmark_window")
        )
        wants_overlay = (
            self.overlay and self.input_type == "video_window" and self._window is not None
        )
        landmarks_raw = precomputed_lr
        eligibility: Optional[Dict[str, Any]] = None
        if lifecycle is not None or self.hand_visibility_enabled:
            if landmarks_raw is None and self.hand_visibility_enabled:
                landmarks_raw = extract_landmarks(frame)
            # Visibility is judged on the raw result, never on a stabilized one.
            eligibility = self.evaluate_lifecycle(landmarks_raw, timestamp, lifecycle)
            self.last_eligibility = eligibility

            hand_blocked = bool(eligibility.get("hand_blocked", False))
            if (
                hand_blocked
                and not self._hand_blocked_active
                and self.hand_visibility_enabled
                and self.hand_loss_boundary_enabled
            ):
                self._collect_boundary(outputs, "hand_lost", f"{self.model_id}:hand-lost")
            self._hand_blocked_active = hand_blocked

            if not eligibility["should_collect"]:
                # Time still passes for the sampler even when a frame is rejected,
                # so the sampling phase no longer drifts across pauses.
                self._frame_index += 1
                if not outputs:
                    self.last_window_metadata = {
                        "frame_rejected_by_lifecycle": True,
                        "lifecycle": eligibility,
                    }
                return outputs

        if self.consume_transition_skip_frame():
            return outputs

        # --- 3. Node: frame_sampling ------------------------------------------
        if "frame_sampling" in self.nodes:
            if not self._sampler.should_sample(self._frame_index):
                self._frame_index += 1
                return outputs
        self._frame_index += 1

        # --- 4. Landmarks (resolved once per frame, then stabilized) ----------
        data_needed = landmark_nodes and self.required_landmarks != []
        if landmarks_raw is None and (data_needed or wants_overlay):
            landmarks_raw = extract_landmarks(frame)
        landmarks = landmarks_raw
        if landmarks_raw is not None and (data_needed or wants_overlay):
            landmarks = self.stabilize_landmark_result(landmarks_raw, timestamp)

        landmark_data = None
        if landmark_nodes:
            if self.required_landmarks == []:
                landmark_data = LandmarkResult(detected=False)
            else:
                landmark_data = landmarks.filter(self.required_landmarks)

        # --- 5. Direct single-frame delivery ----------------------------------
        if self.input_type == "individual_frame":
            if "landmark_extraction" in self.nodes:
                if "feature_transform" in self.nodes and landmark_data.detected and landmark_data.hands:
                    single: Any = self._transform_single_landmark(landmark_data)
                else:
                    single = landmark_data
            else:
                single = frame
            self._append_produced(outputs, single, None, eligibility)
            return outputs

        # --- 6. Full-sequence accumulation ------------------------------------
        if self.input_type == "frame_sequence":
            self._accumulated_frames.append(frame.copy() if self.copy_frames else frame)
            self._accumulated_timestamps.append(timestamp)
            self._cap_sequence()
            return outputs
        if self.input_type == "landmark_sequence":
            self._accumulated_landmarks.append(landmark_data)
            self._accumulated_timestamps.append(timestamp)
            self._cap_sequence()
            return outputs

        # --- 7. Node: sliding_window -------------------------------------------
        if (
            "sliding_window" in self.nodes
            and self._window is not None
            and self.input_type in _WINDOW_INPUT_TYPES
        ):
            self._cut_before_add(outputs, timestamp)

            if self.input_type == "video_window":
                # overlay=True: paint red-dot + white-skeleton landmarks onto the frame
                # so the model sees pixels matching its training data distribution.
                if self.overlay:
                    frame_to_buffer = self._draw_overlay(frame, landmarks)
                elif self.copy_frames:
                    frame_to_buffer = frame.copy()
                else:
                    frame_to_buffer = frame
                self._track_window_item(
                    timestamp, landmarks, identical_to_previous_frame, landmark_smoothing
                )
                window = self._window.add(frame_to_buffer)
                self._last_collected_timestamp = timestamp
                if window is not None:
                    if self.standardize_framing:
                        window = self._standardize_frames(window)
                    model_input = self._fit_to_spec(window)
                    metadata = self._describe_window(
                        window,
                        model_input,
                        model_input_frame_count=len(model_input),
                    )
                    self._append_produced(outputs, model_input, metadata, eligibility)
            else:  # landmark_window
                self._track_window_item(
                    timestamp, landmarks, identical_to_previous_frame, landmark_smoothing
                )
                window = self._window.add(landmark_data)
                self._last_collected_timestamp = timestamp
                if window is not None:
                    fitted = self._fit_to_spec(window)
                    if "feature_transform" in self.nodes:
                        model_input = self._transform_landmark_window(fitted)
                    else:
                        model_input = fitted
                    metadata = self._describe_window(
                        window,
                        model_input,
                        model_input_frame_count=len(fitted),
                    )
                    self._append_produced(outputs, model_input, metadata, eligibility)

        return outputs

    def _cut_before_add(self, outputs: List[_Output], timestamp: float) -> None:
        """Segment-level cuts evaluated BEFORE the current frame joins the buffer.

        The current frame belongs to the NEW segment, so it is never lost.
        """
        gap = self.collection_gap_seconds
        if (
            gap is not None
            and self._last_collected_timestamp is not None
            and self._window is not None
            and self._window.current_size > 0
            and timestamp - self._last_collected_timestamp > gap
        ):
            self._collect_boundary(
                outputs, "collection_gap", f"{self.model_id}:collection-gap"
            )
        if self._max_duration_active() and self.maximum_duration_reached(timestamp):
            self._collect_boundary(
                outputs, "maximum_duration", f"{self.model_id}:adaptive-stop"
            )
            # Start the new segment's clock at this frame.
            self.maximum_duration_reached(timestamp)

    def _append_produced(
        self,
        outputs: List[_Output],
        model_input: Any,
        metadata: Optional[Dict[str, Any]],
        eligibility: Optional[Dict[str, Any]],
    ) -> None:
        """Queue a normally produced input unless the lifecycle forbids inference."""
        if (
            eligibility is not None
            and self.respect_should_infer
            and not eligibility.get("should_infer", True)
        ):
            self.last_window_metadata = {
                "window_suppressed_by_lifecycle": True,
                "lifecycle": eligibility,
            }
            return
        outputs.append((model_input, metadata))

    # ------------------------------------------------------------------
    # Flush
    # ------------------------------------------------------------------

    def flush(self) -> Optional[Any]:
        """
        Emit accumulated results when all frames have finished.
        Covers full sequences as well as trailing/incomplete windows. Remainders
        shorter than ``min_window_frames`` are dropped (and logged at debug level).
        Queued outputs from earlier boundaries are returned first, one per call.
        """
        with self._lock:
            if self._deferred_outputs:
                model_input, metadata = self._deferred_outputs.popleft()
                self.last_window_metadata = metadata
                return model_input
            return self._flush_buffers()

    def _flush_buffers(self) -> Optional[Any]:
        if self.input_type == "frame_sequence":
            return self._flush_frame_sequence()
        if self.input_type == "landmark_sequence":
            return self._flush_landmark_sequence()
        if self.input_type in _WINDOW_INPUT_TYPES and self._window is not None:
            return self._flush_window()
        return None

    def _flush_frame_sequence(self) -> Optional[Any]:
        if not self._accumulated_frames:
            return None
        frames = list(self._accumulated_frames)
        timestamps = list(self._accumulated_timestamps)
        # Clear first: a sequence that cannot be fitted must not raise forever.
        self._accumulated_frames.clear()
        self._accumulated_timestamps.clear()
        try:
            source = self._standardize_frames(frames) if self.standardize_framing else frames
            result = self._fit_to_spec(source)
        except ValueError as exc:
            logger.warning("%s: discarding unusable frame sequence: %s", self.model_id, exc)
            return None
        self.last_window_metadata = self._describe_sequence(len(frames), result, timestamps)
        return result

    def _flush_landmark_sequence(self) -> Optional[Any]:
        if not self._accumulated_landmarks:
            return None
        landmarks = list(self._accumulated_landmarks)
        timestamps = list(self._accumulated_timestamps)
        self._accumulated_landmarks.clear()
        self._accumulated_timestamps.clear()
        try:
            fitted = self._fit_to_spec(landmarks)
        except ValueError as exc:
            logger.warning("%s: discarding unusable landmark sequence: %s", self.model_id, exc)
            return None
        result: Any = fitted
        if "feature_transform" in self.nodes:
            result = self._transform_landmark_window(fitted)
        self.last_window_metadata = self._describe_sequence(len(landmarks), result, timestamps)
        return result

    def _flush_window(self) -> Optional[Any]:
        if not getattr(self._window, "has_unemitted_data", True):
            # Nothing new; keep a pending transition skip alive.
            self.reset(preserve_transition_skip=True)
            return None
        model_input = self._emit_remainder(self.min_window_frames)
        if model_input is None:
            logger.debug(
                "%s: trailing window below min_window_frames=%d dropped on flush.",
                self.model_id,
                self.min_window_frames,
            )
        # Whether emitted or dropped, the buffers (including metadata tracking
        # lists) are now stale and must not leak into a later window.
        self._clear_segment_state()
        return model_input

    # ------------------------------------------------------------------
    # Feature transforms
    # ------------------------------------------------------------------

    def _transform_single_landmark(self, lm_result: LandmarkResult) -> Any:
        """Apply spatial feature transforms to a single frame's detected hand landmarks."""
        if not lm_result.detected or not lm_result.hands:
            return lm_result

        transformed_hands = []
        for hand in lm_result.hands:
            coords = hand["landmarks"].copy()
            coords = apply_transforms(coords, self.features)
            transformed_hands.append({
                "handedness": hand.get("handedness", "Unknown"),
                "landmarks": coords,
            })

        # Rebuild a LandmarkResult preserving holistic data, with updated hands list.
        # "Right"/"Left" map to their slots; unlabeled hands take the first free slot
        # so two "Unknown" hands no longer overwrite each other.
        new_right = None
        new_left = None
        for transformed in transformed_hands:
            label = transformed.get("handedness")
            if label == "Right" and new_right is None:
                new_right = transformed["landmarks"]
            elif label == "Left" and new_left is None:
                new_left = transformed["landmarks"]
            elif new_right is None:
                new_right = transformed["landmarks"]
            elif new_left is None:
                new_left = transformed["landmarks"]
        return LandmarkResult(
            detected=True,
            right_hand=new_right,
            left_hand=new_left,
            pose=lm_result.pose,
            face=lm_result.face,
            hands=transformed_hands,
            raw=lm_result.raw,
            extraction_error=lm_result.extraction_error,
        )

    @staticmethod
    def _select_primary_hand(
        hands: List[Dict[str, Any]],
        preferred_handedness: Optional[str],
    ) -> Dict[str, Any]:
        """Pick the same physical hand across frames when possible, else hands[0]."""
        if preferred_handedness is not None:
            for hand in hands:
                if hand.get("handedness") == preferred_handedness:
                    return hand
        return hands[0]

    def _transform_landmark_window(self, window: List[Any]) -> Dict[str, Any]:
        """
        Apply spatial and temporal feature transformations to a window of landmarks.

        The tracked hand is kept consistent across frames (same handedness label,
        falling back to the first hand). Frames without a detected hand are dropped
        (landmark_gap_policy="drop", default) or filled with the last valid hand
        ("hold"). Gaps are reported so consumers can see when velocity was computed
        across missing frames.
        """
        window_list = list(window)
        valid_coords: List[np.ndarray] = []
        valid_indices: List[int] = []
        last_coords: Optional[np.ndarray] = None
        preferred: Optional[str] = None
        switches = 0
        held = 0
        hold = self.landmark_gap_policy == "hold"

        for index, item in enumerate(window_list):
            coords = None
            if isinstance(item, LandmarkResult) and item.detected and item.hands:
                hand = self._select_primary_hand(item.hands, preferred)
                handedness = hand.get("handedness")
                if preferred is None and handedness not in (None, "Unknown"):
                    preferred = handedness
                elif preferred is not None and handedness != preferred:
                    switches += 1
                # Apply per-frame spatial transforms
                coords = apply_transforms(hand["landmarks"], self.features)
            if coords is not None:
                valid_coords.append(coords)
                valid_indices.append(index)
                last_coords = coords
            elif hold and last_coords is not None:
                valid_coords.append(last_coords)
                held += 1

        result: Dict[str, Any] = {
            "window": window_list,
            "landmarks": valid_coords,
            "valid_frame_indices": valid_indices,
            "valid_frame_count": len(valid_indices),
            "window_frame_count": len(window_list),
            "held_frames": held,
            "has_gaps": len(valid_indices) < len(window_list),
            "handedness_switches": switches,
        }

        if not valid_coords:
            return result

        if "velocity" in self.features and len(valid_coords) >= 2:
            result["velocity"] = velocity(valid_coords)

        if "acceleration" in self.features and len(valid_coords) >= 3:
            result["acceleration"] = acceleration(valid_coords)

        if "direction" in self.features and len(valid_coords) >= 2:
            result["direction"] = direction(valid_coords)

        return result