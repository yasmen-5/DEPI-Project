"""
Standardized model interface and prediction representations.

Every user-supplied recognition model inherits from `RecognitionModel`
and implements `predict()`.

Predictions must return a standardized `Prediction` object:
  - DETECTED: A recognized sign/class with label, confidence, and timestamp.
  - NOT_DETECTED: No recognized sign detected in this input window or frame.
  - ERROR: An inference or processing failure.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Dict, List, Tuple, Sequence
import time
import numpy as np


@dataclass
class ModelInputSpec:
    """
    Dimensional specification and sizing contract for a recognition model.
    Enables dynamic adaptation: the system automatically inspects the model's
    required temporal length and spatial resolution, and dynamically fits the data.
    """
    input_type: str = "individual_frame"
    min_frames: int = 1
    target_frames: Optional[int] = None
    spatial_size: Optional[Tuple[int, int]] = None  # (Height, Width), e.g. (224, 224)
    extra_dims: Dict[str, Any] = field(default_factory=dict)


def top_candidates_from_scores(
    labels: Sequence[str],
    scores: Any,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Return ranked class scores without changing the model's score values."""
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(labels) != score_array.size:
        raise ValueError(
            f"Class-label count ({len(labels)}) does not match score count "
            f"({score_array.size})."
        )
    if not np.isfinite(score_array).all():
        raise ValueError("Class scores contain non-finite values.")
    count = min(max(0, int(top_k)), score_array.size)
    indices = np.argsort(-score_array, kind="stable")[:count]
    return [
        {
            "label": str(labels[int(index)]),
            "confidence": float(score_array[index]),
            "rank": rank,
        }
        for rank, index in enumerate(indices, start=1)
    ]


class PredictionStatus:
    """Standardized prediction status categories."""
    DETECTED = "DETECTED"
    NOT_DETECTED = "NOT_DETECTED"
    ERROR = "ERROR"


class Prediction:
    """Standardized prediction result emitted by models."""

    def __init__(
        self,
        status: str,
        model_id: str,
        label: Optional[str] = None,
        confidence: Optional[float] = None,
        timestamp: float = 0.0,
        error_message: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        if status not in (PredictionStatus.DETECTED, PredictionStatus.NOT_DETECTED, PredictionStatus.ERROR):
            raise ValueError(f"Invalid Prediction status: '{status}'")

        self.status: str = status
        self.model_id: str = model_id
        self.label: Optional[str] = label
        self.confidence: Optional[float] = confidence
        self.timestamp: float = float(timestamp) if timestamp else time.time()
        self.error_message: Optional[str] = error_message
        self.extra: Dict[str, Any] = extra or {}
        # Structured top-5 candidates list [{"label": str, "confidence": float}, ...]
        self.top_candidates: List[Dict[str, Any]] = self.extra.get("top_candidates", [])

    @classmethod
    def detected(
        cls,
        model_id: str,
        label: str,
        confidence: float,
        timestamp: float = 0.0,
        **extra: Any,
    ) -> "Prediction":
        """Factory for a successful sign detection."""
        return cls(
            status=PredictionStatus.DETECTED,
            model_id=model_id,
            label=str(label),
            confidence=float(confidence),
            timestamp=timestamp,
            extra=extra,
        )

    @classmethod
    def not_detected(
        cls,
        model_id: str,
        timestamp: float = 0.0,
        **extra: Any,
    ) -> "Prediction":
        """Factory for when no sign was recognized in the input."""
        return cls(
            status=PredictionStatus.NOT_DETECTED,
            model_id=model_id,
            label=None,
            confidence=None,
            timestamp=timestamp,
            extra=extra,
        )

    @classmethod
    def error(
        cls,
        model_id: str,
        error_message: str,
        timestamp: float = 0.0,
        **extra: Any,
    ) -> "Prediction":
        """Factory for an error during model inference."""
        return cls(
            status=PredictionStatus.ERROR,
            model_id=model_id,
            label=None,
            confidence=None,
            timestamp=timestamp,
            error_message=str(error_message),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert prediction to JSON-serializable dictionary."""
        candidates = list(self.top_candidates)
        if not candidates and self.label is not None and self.confidence is not None:
            candidates = [{"label": self.label, "confidence": round(float(self.confidence), 4)}]

        return {
            "status": self.status,
            "model_id": self.model_id,
            "label": self.label,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "error_message": self.error_message,
            "top_candidates": candidates,
            "extra": self.extra,
        }

    def __repr__(self) -> str:
        return (
            f"Prediction(status='{self.status}', model='{self.model_id}', "
            f"label={self.label!r}, conf={self.confidence})"
        )


class RecognitionModel(ABC):
    """
    Abstract base class for all user-supplied recognition models.

    Implement this class in your model's `model.py` entry point.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Model constructor.
        Receives model-specific parameters from `backend/config/models.py`.
        """
        self.config: Dict[str, Any] = config or {}

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique model identifier matching the ID in `backend/config/models.py`."""
        pass

    @property
    def input_spec(self) -> ModelInputSpec:
        """
        Dimensional and architectural specification of this model.
        Subclasses override to specify min_frames, target_frames, or spatial_size.
        Defaults to inferring from self.config.
        """
        cfg_target = self.config.get("target_frames")
        cfg_min = self.config.get("min_frames", 1)
        cfg_spatial = self.config.get("spatial_size")
        if cfg_spatial is None:
            spatial_size = None
        elif isinstance(cfg_spatial, int) and not isinstance(cfg_spatial, bool):
            spatial_size = (cfg_spatial, cfg_spatial)
        elif (
            isinstance(cfg_spatial, (tuple, list))
            and len(cfg_spatial) == 2
            and all(isinstance(dimension, int) and not isinstance(dimension, bool) for dimension in cfg_spatial)
        ):
            spatial_size = tuple(cfg_spatial)
        else:
            raise ValueError(
                "spatial_size must be a positive integer or a two-integer (height, width) pair."
            )
        if spatial_size is not None and any(dimension <= 0 for dimension in spatial_size):
            raise ValueError("spatial_size dimensions must be positive.")

        return ModelInputSpec(
            min_frames=int(cfg_min),
            target_frames=int(cfg_target) if cfg_target is not None else None,
            spatial_size=spatial_size,
        )

    def fit_sequence(self, sequence: List[Any], target_len: Optional[int] = None) -> List[Any]:
        """
        Dynamically fit/resample any sequence of frames or landmarks to the exact
        temporal length required by the model.
        Uses continuous uniform temporal interpolation so any input size (1 to N)
        seamlessly adapts without dimensional mismatch errors.
        """
        if not sequence:
            return []

        target = target_len or self.input_spec.target_frames or self.input_spec.min_frames
        curr = len(sequence)
        if target is None or curr == target or target <= 0:
            return sequence

        if curr == 1:
            return [sequence[0] for _ in range(target)]

        indices = np.linspace(0, curr - 1, target)
        resolved = np.clip(np.round(indices).astype(int), 0, curr - 1)
        return [sequence[i] for i in resolved]

    @abstractmethod
    def predict(self, model_input: Any) -> Prediction:
        """
        Execute inference on the prepared model input.

        Args:
            model_input: Data representation determined by the model's processing graph:
              - `original_video`: bytes
              - `frame_sequence`: List[np.ndarray]
              - `individual_frame`: np.ndarray [H, W, 3]
              - `video_window`: List[np.ndarray]
              - `landmark_sequence`: List[LandmarkResult]
              - `landmark_window`: List[LandmarkResult] or Dict containing features

        Returns:
            A `Prediction` instance (DETECTED, NOT_DETECTED, or ERROR).
        """
        pass
