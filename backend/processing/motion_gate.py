"""Time-aware hand-motion gate for live inference windows."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from backend.media.landmark_extractor import LandmarkResult


class LiveMotionGate:
    """Require sustained hand movement and reset windows after inactivity."""

    def __init__(
        self,
        motion_threshold: float = 0.012,
        inactivity_seconds: float = 1.0,
        start_frames: int = 2,
    ):
        if not np.isfinite(motion_threshold) or motion_threshold <= 0:
            raise ValueError("motion_threshold must be positive and finite.")
        if not np.isfinite(inactivity_seconds) or inactivity_seconds <= 0:
            raise ValueError("inactivity_seconds must be positive and finite.")
        if start_frames < 1:
            raise ValueError("start_frames must be at least one.")
        self.motion_threshold = float(motion_threshold)
        self.release_threshold = self.motion_threshold * 0.5
        self.inactivity_seconds = float(inactivity_seconds)
        self.start_frames = int(start_frames)
        self.reset()

    def reset(self) -> None:
        self._previous_hands: Dict[str, np.ndarray] = {}
        self._active = False
        self._last_motion_at: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._consecutive_motion_frames = 0

    @staticmethod
    def _hands(result: LandmarkResult) -> Dict[str, np.ndarray]:
        """x/y landmarks per hand; malformed or non-finite hands count as absent."""
        hands: Dict[str, np.ndarray] = {}
        for name in ("left_hand", "right_hand"):
            points = getattr(result, name, None)
            if points is None:
                continue
            array = np.asarray(points, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 2:
                continue
            xy = array[:, :2]
            if not np.all(np.isfinite(xy)):
                continue
            hands[name] = xy
        return hands

    def update(self, result: Optional[LandmarkResult], timestamp_s: float) -> Dict[str, object]:
        now = float(timestamp_s)
        if not np.isfinite(now):
            raise ValueError("timestamp_s must be finite.")

        if self._last_timestamp is not None and now < self._last_timestamp:
            # Clock went backwards: re-anchor on the new timeline so the
            # inactivity timer cannot stay frozen until the old time is reached,
            # and do not measure displacement across the discontinuity.
            self._previous_hands.clear()
            if self._last_motion_at is not None:
                self._last_motion_at = now
        self._last_timestamp = now

        if result is None or not result.hands:
            was_active = self._active
            self.reset()
            return self._details(
                movement_score=0.0,
                transition="stopped" if was_active else "none",
                reason="no_hand",
            )

        current_hands = self._hands(result)

        # The most active hand decides, so a still hand does not dilute a moving one.
        hand_scores = []
        for name, current in current_hands.items():
            previous = self._previous_hands.get(name)
            if previous is not None and previous.shape == current.shape:
                hand_scores.append(
                    float(np.mean(np.linalg.norm(current - previous, axis=1)))
                )
        self._previous_hands = {
            name: landmarks.copy() for name, landmarks in current_hands.items()
        }
        movement_score = max(hand_scores) if hand_scores else 0.0
        transition = "none"
        reason = "waiting_for_motion"

        if movement_score >= self.motion_threshold:
            self._consecutive_motion_frames += 1
            self._last_motion_at = now
            if not self._active and self._consecutive_motion_frames >= self.start_frames:
                self._active = True
                transition = "started"
            if self._active:
                reason = "motion_active"
        elif self._active and movement_score >= self.release_threshold:
            self._last_motion_at = now
            reason = "motion_active_hysteresis"
        else:
            self._consecutive_motion_frames = 0
            if (
                self._active
                and self._last_motion_at is not None
                and now - self._last_motion_at >= self.inactivity_seconds
            ):
                self._active = False
                self._last_motion_at = None
                transition = "stopped"
                reason = "inactivity_timeout"
            elif self._active:
                reason = "motion_grace_period"

        return self._details(movement_score, transition, reason, now)

    def _details(
        self,
        movement_score: float,
        transition: str,
        reason: str,
        timestamp_s: Optional[float] = None,
    ) -> Dict[str, object]:
        inactive_seconds = None
        if self._active and self._last_motion_at is not None and timestamp_s is not None:
            inactive_seconds = max(0.0, float(timestamp_s) - self._last_motion_at)
        return {
            "enabled": True,
            "active": self._active,
            "state": "active" if self._active else "waiting_for_motion",
            "movement_score": movement_score,
            "motion_threshold": self.motion_threshold,
            "release_threshold": self.release_threshold,
            "inactivity_seconds": self.inactivity_seconds,
            "inactive_for_seconds": inactive_seconds,
            "consecutive_motion_frames": self._consecutive_motion_frames,
            "start_frames": self.start_frames,
            "transition": transition,
            "reason": reason,
        }