"""Temporal coordinate smoothing for live MediaPipe landmarks."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from backend.media.landmark_extractor import LandmarkResult


_LANDMARK_PARTS = ("right_hand", "left_hand", "pose", "face")
_HAND_PREFIX = "hand:"


def _hand_key(hand: Dict[str, object], counts: Dict[str, int]) -> str:
    """Stable per-hand state key: handedness label + occurrence in the frame."""
    label = str(hand.get("handedness") or "Unknown")
    occurrence = counts.get(label, 0)
    counts[label] = occurrence + 1
    return f"{_HAND_PREFIX}{label}:{occurrence}"


def _smoothing_items(result: LandmarkResult) -> Dict[str, Optional[np.ndarray]]:
    """Everything to smooth: the four landmark parts plus each entry of `hands`.

    `hands` must be smoothed too: downstream code (feature transforms, hand
    visibility, window metadata) reads `result.hands`, not only right/left_hand.
    """
    items: Dict[str, Optional[np.ndarray]] = {
        name: getattr(result, name) for name in _LANDMARK_PARTS
    }
    counts: Dict[str, int] = {}
    for hand in getattr(result, "hands", None) or []:
        key = _hand_key(hand, counts)
        if hand.get("landmarks") is not None:
            items[key] = hand["landmarks"]
    return items


def _rebuild_hands(result: LandmarkResult, smoothed: Dict[str, np.ndarray]) -> list:
    rebuilt = []
    counts: Dict[str, int] = {}
    for hand in getattr(result, "hands", None) or []:
        key = _hand_key(hand, counts)
        new_hand = dict(hand)
        if key in smoothed:
            new_hand["landmarks"] = smoothed[key]
        rebuilt.append(new_hand)
    return rebuilt


class TemporalLandmarkSmoother:
    """Apply an exponential moving average without changing landmark shapes."""

    def __init__(self, alpha: float = 0.6):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("Landmark smoothing alpha must be in (0, 1].")
        self.alpha = alpha
        self._previous: Dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._previous.clear()

    def smooth(
        self,
        result: Optional[LandmarkResult],
    ) -> Tuple[Optional[LandmarkResult], Dict[str, object]]:
        if result is None:
            self.reset()
            return None, {
                "applied": False,
                "reason": "landmark_result_unavailable",
                "alpha": self.alpha,
                "smoothed_parts": [],
                "mean_absolute_adjustment": None,
            }

        if not result.detected:
            self.reset()
            return result, {
                "applied": False,
                "reason": "no_landmarks_detected",
                "alpha": self.alpha,
                "smoothed_parts": [],
                "mean_absolute_adjustment": 0.0,
            }

        smoothed_parts: Dict[str, Optional[np.ndarray]] = {}
        adjusted_values = []
        smoothed_names = []

        items = _smoothing_items(result)
        for name, current in items.items():
            if current is None:
                self._previous.pop(name, None)
                smoothed_parts[name] = None
                continue

            current_array = np.asarray(current, dtype=np.float32)
            if not np.all(np.isfinite(current_array)):
                # A NaN/inf coordinate would poison the filter state permanently.
                self._previous.pop(name, None)
                smoothed_parts[name] = current_array.copy()
                continue
            previous = self._previous.get(name)
            if previous is not None and previous.shape == current_array.shape:
                smoothed = self.alpha * current_array + (1.0 - self.alpha) * previous
                if name in _LANDMARK_PARTS:
                    adjusted_values.append(np.abs(smoothed - current_array).reshape(-1))
                    smoothed_names.append(name)
            else:
                smoothed = current_array.copy()

            self._previous[name] = smoothed.copy()
            smoothed_parts[name] = smoothed

        for stale in [key for key in self._previous if key not in items]:
            del self._previous[stale]

        adjustment = (
            float(np.mean(np.concatenate(adjusted_values)))
            if adjusted_values
            else 0.0
        )
        smoothed_result = LandmarkResult(
            detected=result.detected,
            right_hand=smoothed_parts["right_hand"],
            left_hand=smoothed_parts["left_hand"],
            pose=smoothed_parts["pose"],
            face=smoothed_parts["face"],
            hands=_rebuild_hands(result, smoothed_parts),
            raw=result.raw,
            extraction_error=result.extraction_error,
        )
        return smoothed_result, {
            "applied": bool(smoothed_names),
            "reason": "temporal_ema" if smoothed_names else "initialized",
            "alpha": self.alpha,
            "smoothed_parts": smoothed_names,
            "mean_absolute_adjustment": adjustment,
        }


class OneEuroLandmarkSmoother:
    """Apply a speed-adaptive One Euro filter to landmark coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        derivative_cutoff: float = 1.0,
    ):
        if (
            not np.isfinite(min_cutoff)
            or not np.isfinite(beta)
            or not np.isfinite(derivative_cutoff)
            or min_cutoff <= 0
            or beta < 0
            or derivative_cutoff <= 0
        ):
            raise ValueError("One Euro filter cutoffs must be positive and beta non-negative.")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._previous_raw: Dict[str, np.ndarray] = {}
        self._previous_filtered: Dict[str, np.ndarray] = {}
        self._previous_derivative: Dict[str, np.ndarray] = {}
        self._previous_timestamp: Optional[float] = None

    def reset(self) -> None:
        self._previous_raw.clear()
        self._previous_filtered.clear()
        self._previous_derivative.clear()
        self._previous_timestamp = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def smooth(
        self,
        result: Optional[LandmarkResult],
        timestamp_s: float,
    ) -> Tuple[Optional[LandmarkResult], Dict[str, object]]:
        if result is None or not result.detected:
            self.reset()
            return result, {
                "applied": False,
                "reason": "landmark_result_unavailable" if result is None else "no_landmarks_detected",
                "method": "one_euro",
                "min_cutoff": self.min_cutoff,
                "beta": self.beta,
                "smoothed_parts": [],
                "mean_absolute_adjustment": 0.0 if result is not None else None,
            }

        timestamp = float(timestamp_s)
        dt = (
            timestamp - self._previous_timestamp
            if self._previous_timestamp is not None
            else 0.0
        )
        if not np.isfinite(dt) or dt <= 0.0 or dt > 1.0:
            self.reset()
            dt = 0.0

        smoothed_parts: Dict[str, Optional[np.ndarray]] = {}
        adjusted_values = []
        smoothed_names = []

        items = _smoothing_items(result)
        for name, current in items.items():
            if current is None:
                self._previous_raw.pop(name, None)
                self._previous_filtered.pop(name, None)
                self._previous_derivative.pop(name, None)
                smoothed_parts[name] = None
                continue

            current_array = np.asarray(current, dtype=np.float32)
            if not np.all(np.isfinite(current_array)):
                # A NaN/inf coordinate would poison the filter state permanently.
                self._previous_raw.pop(name, None)
                self._previous_filtered.pop(name, None)
                self._previous_derivative.pop(name, None)
                smoothed_parts[name] = current_array.copy()
                continue
            previous_raw = self._previous_raw.get(name)
            previous_filtered = self._previous_filtered.get(name)
            if (
                dt == 0.0
                or previous_raw is None
                or previous_filtered is None
                or previous_raw.shape != current_array.shape
                or previous_filtered.shape != current_array.shape
            ):
                filtered = current_array.copy()
                derivative = np.zeros_like(current_array)
            else:
                raw_derivative = (current_array - previous_raw) / dt
                previous_derivative = self._previous_derivative.get(name)
                if previous_derivative is None or previous_derivative.shape != current_array.shape:
                    previous_derivative = np.zeros_like(current_array)
                derivative_alpha = self._alpha(self.derivative_cutoff, dt)
                filtered_derivative = (
                    derivative_alpha * raw_derivative
                    + (1.0 - derivative_alpha) * previous_derivative
                )
                cutoff = self.min_cutoff + self.beta * np.abs(filtered_derivative)
                value_alpha = self._alpha(cutoff, dt)
                filtered = (
                    value_alpha * current_array
                    + (1.0 - value_alpha) * previous_filtered
                ).astype(np.float32)
                derivative = filtered_derivative.astype(np.float32)
                if name in _LANDMARK_PARTS:
                    adjusted_values.append(np.abs(filtered - current_array).reshape(-1))
                    smoothed_names.append(name)

            self._previous_raw[name] = current_array.copy()
            self._previous_filtered[name] = filtered.copy()
            self._previous_derivative[name] = derivative.copy()
            smoothed_parts[name] = filtered

        for state in (
            self._previous_raw,
            self._previous_filtered,
            self._previous_derivative,
        ):
            for stale in [key for key in state if key not in items]:
                del state[stale]
        # A non-finite timestamp must not be remembered as the previous one.
        self._previous_timestamp = timestamp if np.isfinite(timestamp) else None
        adjustment = (
            float(np.mean(np.concatenate(adjusted_values)))
            if adjusted_values
            else 0.0
        )
        smoothed_result = LandmarkResult(
            detected=result.detected,
            right_hand=smoothed_parts["right_hand"],
            left_hand=smoothed_parts["left_hand"],
            pose=smoothed_parts["pose"],
            face=smoothed_parts["face"],
            hands=_rebuild_hands(result, smoothed_parts),
            raw=result.raw,
            extraction_error=result.extraction_error,
        )
        return smoothed_result, {
            "applied": bool(smoothed_names),
            "reason": "one_euro" if smoothed_names else "initialized",
            "method": "one_euro",
            "min_cutoff": self.min_cutoff,
            "beta": self.beta,
            "smoothed_parts": smoothed_names,
            "mean_absolute_adjustment": adjustment,
        }