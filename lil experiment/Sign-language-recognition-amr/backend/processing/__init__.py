"""Processing graph and temporal transformations package.

Public classes and functions are re-exported lazily (PEP 562), so
``from backend.processing import EventDrivenSequenceController`` works, while
importing the package itself stays free: no MediaPipe/OpenCV import, no import cycles,
and no startup cost for code that only needs one submodule.

Submodule imports (``from backend.processing import feature_transform``,
``import backend.processing.sliding_window``) behave exactly as before.
"""
from importlib import import_module
from typing import Any, Dict, List

_EXPORTS: Dict[str, str] = {
    # feature_transform
    "relative_to_wrist": "feature_transform",
    "scale_normalize": "feature_transform",
    "velocity": "feature_transform",
    "acceleration": "feature_transform",
    "magnitude": "feature_transform",
    "direction": "feature_transform",
    "flatten_landmarks": "feature_transform",
    "apply_transforms": "feature_transform",
    "apply_temporal_transforms": "feature_transform",
    "validate_transform_names": "feature_transform",
    "AVAILABLE_TRANSFORMS": "feature_transform",
    # sequence_controller
    "EventDrivenSequenceController": "sequence_controller",
    "SequenceState": "sequence_controller",
    # gesture_segmentation
    "GestureSegmentationController": "gesture_segmentation",
    "GestureSequenceBuffer": "gesture_segmentation",
    "HandGestureDetector": "gesture_segmentation",
    "GestureThresholds": "gesture_segmentation",
    "GestureUpdate": "gesture_segmentation",
    "GestureFrame": "gesture_segmentation",
    "GestureBufferSnapshot": "gesture_segmentation",
    "HandGesture": "gesture_segmentation",
    # sliding_window
    "SlidingWindow": "sliding_window",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        # Must be AttributeError so `from package import submodule` falls back to
        # the normal submodule import.
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_EXPORTS))