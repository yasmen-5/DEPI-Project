"""
Feature transformation and motion normalization for hand landmarks.

Provides optional transformations to reduce sensitivity to:
  - Person position within the image
  - Body proportions and hand size
  - Camera distance
  - Signing speed variations (temporal transforms accept an optional ``dt``)

Numerical behavior of every transform is intentionally unchanged: trained models
depend on these exact values. Only validation, error messages and robustness were
improved.

Composition rules
-----------------
Transforms are split in two families:

  * PER-FRAME (act on one ``[21, 3]`` hand): ``relative_to_wrist``,
    ``scale_normalize``, ``magnitude``, ``flatten``.
  * TEMPORAL (act on a sequence of frames): ``velocity``, ``acceleration``,
    ``direction``. ``apply_transforms`` skips them; use ``apply_temporal_transforms``.

``magnitude`` (-> ``[21]``) and ``flatten`` (-> ``[63]``) change the array shape, so
no other per-frame transform may follow them (``flatten`` after them is allowed).
The whole name list is validated BEFORE any computation, so an invalid chain fails
immediately with a clear message instead of half-way through.

Known, deliberately preserved properties
----------------------------------------
* ``scale_normalize`` divides absolute coordinates by the wrist->middle-MCP distance
  without centering them. Use it after ``relative_to_wrist`` unless position should
  stay coupled to scale.
* That distance is 3D, so it shrinks when the hand points toward the camera.
* ``velocity`` is per FRAME unless ``dt`` is given, so it depends on the sampling rate.
"""
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "NUM_HAND_LANDMARKS",
    "relative_to_wrist",
    "scale_normalize",
    "velocity",
    "acceleration",
    "magnitude",
    "direction",
    "flatten_landmarks",
    "PER_FRAME_TRANSFORMS",
    "TEMPORAL_TRANSFORMS",
    "SHAPE_CHANGING_TRANSFORMS",
    "AVAILABLE_TRANSFORMS",
    "has_finite_landmarks",
    "split_transform_names",
    "validate_transform_names",
    "apply_transforms",
    "apply_temporal_transforms",
]

NUM_HAND_LANDMARKS = 21
_EXPECTED_SHAPE = (NUM_HAND_LANDMARKS, 3)
_DIRECTION_EPSILON = 1e-8
_MIN_HAND_SIZE = 1e-6

LandmarkSequence = Union[Sequence[np.ndarray], np.ndarray]


def _require_hand(landmarks) -> np.ndarray:
    array = np.asarray(landmarks)
    if array.shape != _EXPECTED_SHAPE:
        raise ValueError(f"Expected landmarks array of shape (21, 3), got {array.shape}")
    return array


def has_finite_landmarks(landmarks) -> bool:
    """True when the array contains no NaN/inf (callers should skip such hands)."""
    try:
        return bool(np.all(np.isfinite(np.asarray(landmarks, dtype=np.float64))))
    except (TypeError, ValueError):
        return False


def _validate_dt(dt: Optional[float]) -> Optional[float]:
    if dt is None:
        return None
    value = float(dt)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("dt must be finite and positive.")
    return value


def _frame_list(landmark_sequence: LandmarkSequence) -> List[np.ndarray]:
    return [np.asarray(item) for item in landmark_sequence]


def _stack_frames(frames: List[np.ndarray]) -> np.ndarray:
    shapes = {frame.shape for frame in frames}
    if len(shapes) != 1:
        raise ValueError(
            "All landmark frames in a sequence must have the same shape; "
            f"got {sorted(shapes)}."
        )
    return np.stack(frames, axis=0)


def relative_to_wrist(landmarks: np.ndarray) -> np.ndarray:
    """
    Spatial normalization: Expresses 3D coordinates relative to wrist (landmark 0).

    Args:
        landmarks: Array of shape [21, 3] representing one hand's landmarks.

    Returns:
        Array of shape [21, 3] with wrist positioned at [0.0, 0.0, 0.0].
    """
    array = _require_hand(landmarks)
    wrist = array[0:1, :]  # shape [1, 3]
    return (array - wrist).astype(np.float32)


def scale_normalize(landmarks: np.ndarray) -> np.ndarray:
    """
    Scale normalization: Normalizes hand size by distance between wrist (0)
    and middle finger MCP (9). A degenerate (tiny or non-finite) hand size leaves
    the coordinates unscaled instead of producing inf/NaN.
    """
    array = _require_hand(landmarks)
    hand_size = np.linalg.norm(array[9] - array[0])
    if not np.isfinite(hand_size) or hand_size < _MIN_HAND_SIZE:
        return array.copy().astype(np.float32)
    return (array / hand_size).astype(np.float32)


def velocity(landmark_sequence: LandmarkSequence, dt: Optional[float] = None) -> np.ndarray:
    """
    Temporal normalization: First-order frame-to-frame displacement.
    ΔP(t) = P(t) - P(t-1)   (divided by ``dt`` seconds when given)

    Args:
        landmark_sequence: List of [21, 3] landmark arrays of length T.
        dt: Optional seconds between frames; makes the result frame-rate independent.

    Returns:
        Array of shape [T-1, 21, 3] representing velocities.
        If T < 2, returns an empty array of shape [0, 21, 3].
    """
    step = _validate_dt(dt)
    frames = _frame_list(landmark_sequence)
    if len(frames) < 2:
        shape = tuple(frames[0].shape) if frames else _EXPECTED_SHAPE
        return np.zeros((0,) + shape, dtype=np.float32)

    result = np.diff(_stack_frames(frames), axis=0).astype(np.float32)
    if step is not None:
        result = (result / step).astype(np.float32)
    return result


def acceleration(landmark_sequence: LandmarkSequence, dt: Optional[float] = None) -> np.ndarray:
    """
    Second-order temporal difference (acceleration):
    Δ²P(t) = ΔP(t) - ΔP(t-1)   (divided by ``dt`` twice when given)

    Returns:
        Array of shape [T-2, 21, 3]. If T < 3, returns empty array of shape [0, 21, 3].
    """
    step = _validate_dt(dt)
    frames = _frame_list(landmark_sequence)
    if len(frames) < 3:
        shape = tuple(frames[0].shape) if frames else _EXPECTED_SHAPE
        return np.zeros((0,) + shape, dtype=np.float32)

    vel = velocity(frames, dt=step)
    result = np.diff(vel, axis=0)
    if step is not None:
        result = result / step
    return result.astype(np.float32)


def magnitude(landmarks: np.ndarray) -> np.ndarray:
    """
    Euclidean norm / distance of each landmark from the origin.

    Args:
        landmarks: Array of shape [N, 3] (normally [21, 3]).

    Returns:
        Array of shape [N] containing magnitudes.
    """
    array = np.asarray(landmarks)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {array.shape}")
    return np.linalg.norm(array, axis=1).astype(np.float32)


def direction(landmark_sequence: LandmarkSequence) -> np.ndarray:
    """
    Unit direction vectors for frame-to-frame movements:
    Unit(ΔP(t)) = ΔP(t) / (||ΔP(t)|| + ε)

    Returns:
        Array of shape [T-1, 21, 3]. Zero motion yields a zero vector.
    """
    vel = velocity(landmark_sequence)
    norms = np.linalg.norm(vel, axis=-1, keepdims=True)
    return (vel / (norms + _DIRECTION_EPSILON)).astype(np.float32)


def flatten_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Flatten a [21, 3] landmark array into a 1D vector of length 63.
    """
    return np.asarray(landmarks).flatten().astype(np.float32)


# Registries. Key order of AVAILABLE_TRANSFORMS matches the original module.
PER_FRAME_TRANSFORMS: Dict[str, Callable] = {
    "relative_to_wrist": relative_to_wrist,
    "scale_normalize": scale_normalize,
    "magnitude": magnitude,
    "flatten": flatten_landmarks,
}
TEMPORAL_TRANSFORMS: Dict[str, Callable] = {
    "velocity": velocity,
    "acceleration": acceleration,
    "direction": direction,
}
SHAPE_CHANGING_TRANSFORMS = frozenset({"magnitude", "flatten"})

AVAILABLE_TRANSFORMS: Dict[str, Callable] = {
    "relative_to_wrist": relative_to_wrist,
    "scale_normalize": scale_normalize,
    "velocity": velocity,
    "acceleration": acceleration,
    "magnitude": magnitude,
    "direction": direction,
    "flatten": flatten_landmarks,
}


def split_transform_names(transform_names: Optional[Iterable[str]]) -> Tuple[List[str], List[str]]:
    """Split names into (per_frame, temporal); unknown names raise ValueError."""
    per_frame: List[str] = []
    temporal: List[str] = []
    for name in transform_names or []:
        if name in TEMPORAL_TRANSFORMS:
            temporal.append(name)
        elif name in PER_FRAME_TRANSFORMS:
            per_frame.append(name)
        else:
            raise ValueError(
                f"Unknown feature transform: '{name}'. Available: {list(AVAILABLE_TRANSFORMS.keys())}"
            )
    return per_frame, temporal


def validate_transform_names(transform_names: Optional[Iterable[str]]) -> None:
    """Fail fast on unknown names and on per-frame chains that cannot compose."""
    per_frame, _ = split_transform_names(transform_names)
    shape_changed_by: Optional[str] = None
    for name in per_frame:
        if shape_changed_by is not None and name != "flatten":
            raise ValueError(
                f"Transform '{name}' cannot follow '{shape_changed_by}', which changes the "
                "landmark array shape; place shape-changing transforms (magnitude, flatten) last."
            )
        if name in SHAPE_CHANGING_TRANSFORMS:
            shape_changed_by = name


def apply_transforms(landmarks: np.ndarray, transform_names: Optional[Iterable[str]]) -> np.ndarray:
    """
    Sequentially apply named per-frame transformations to a [21, 3] array.

    Temporal names (velocity, acceleration, direction) are skipped here because they
    need a sequence; use ``apply_temporal_transforms`` for those. The full list is
    validated before anything is computed.
    """
    names = list(transform_names or [])
    validate_transform_names(names)
    result = np.array(landmarks, copy=True)
    for name in names:
        if name in TEMPORAL_TRANSFORMS:
            continue
        result = PER_FRAME_TRANSFORMS[name](result)
    return result


def apply_temporal_transforms(
    landmark_sequence: LandmarkSequence,
    transform_names: Optional[Iterable[str]],
    dt: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Compute the requested temporal transforms (velocity, acceleration, direction)."""
    _, temporal = split_transform_names(transform_names)
    frames = _frame_list(landmark_sequence)
    results: Dict[str, np.ndarray] = {}
    for name in temporal:
        if name == "direction":
            results[name] = direction(frames)
        else:
            results[name] = TEMPORAL_TRANSFORMS[name](frames, dt=dt)
    return results