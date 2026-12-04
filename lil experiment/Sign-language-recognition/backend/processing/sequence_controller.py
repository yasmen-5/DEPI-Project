"""Event-driven sequence lifecycle for live recognition."""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.media.landmark_extractor import LandmarkResult


class SequenceState(str, Enum):
    IDLE = "IDLE"
    STARTING = "STARTING"
    ACTIVE = "ACTIVE"
    ENDING = "ENDING"
    CLOSED = "CLOSED"


class EventDrivenSequenceController:
    """Detect stable hand movement and delimit inference sequences.

    Snapshot contract (returned by ``update``): every key of the original dict is
    still present. Added keys: ``has_hands`` and ``discard_collected`` (True on the
    ``cancelled_start`` transition, meaning the 1-2 frames collected while STARTING
    did not become a sequence and the consumer should drop them).

    Integration note: the ``closed`` transition appears on exactly ONE snapshot (the
    frame that closes the sequence), so consumers must treat it as an edge, not a level.
    """

    # A single landmark whose displacement is this many times larger than the
    # next-largest one in the same hand is treated as an isolated glitch.
    _GLITCH_RATIO = 5.0
    _GLITCH_FLOOR = 1e-4
    # If assigning the two hands to each other crosswise explains the frame much better
    # than the same-label assignment, MediaPipe flipped their left/right labels.
    _SWAP_IMPROVEMENT = 0.5
    _MIN_HAND_SIZE = 1e-3

    def __init__(
        self,
        start_threshold: float = 0.001,
        stop_threshold: float = 0.0005,
        inactivity_timeout_seconds: float = 0.5,
        start_frames: int = 2,
        static_pose_recognition: bool = False,
        reference_fps: float = 15.0,
        min_elapsed_seconds: float = 0.005,
        normalize_by_hand_size: bool = False,
    ):
        (
            start_threshold,
            stop_threshold,
            inactivity_timeout_seconds,
            start_frames,
            reference_fps,
            min_elapsed_seconds,
        ) = self._validated(
            start_threshold,
            stop_threshold,
            inactivity_timeout_seconds,
            start_frames,
            reference_fps,
            min_elapsed_seconds,
        )
        self.start_threshold = start_threshold
        self.stop_threshold = stop_threshold
        self.inactivity_timeout_seconds = inactivity_timeout_seconds
        self.start_frames = start_frames
        self.static_pose_recognition = bool(static_pose_recognition)
        self.reference_fps = reference_fps
        self.min_elapsed_seconds = min_elapsed_seconds
        # When True the score is divided by the hand's own size (wrist->middle MCP), so
        # a far-away (small) hand and a close (large) hand are judged alike. The
        # thresholds then become dimensionless and must be re-tuned.
        self.normalize_by_hand_size = bool(normalize_by_hand_size)
        self.reset()

    @staticmethod
    def _validated(
        start_threshold: float,
        stop_threshold: float,
        inactivity_timeout_seconds: float,
        start_frames: int,
        reference_fps: float,
        min_elapsed_seconds: float,
    ) -> Tuple[float, float, float, int, float, float]:
        numbers = (
            start_threshold,
            stop_threshold,
            inactivity_timeout_seconds,
            reference_fps,
            min_elapsed_seconds,
        )
        if not all(np.isfinite(n) for n in numbers):
            raise ValueError("All numeric parameters must be finite.")
        if start_threshold <= 0 or stop_threshold <= 0:
            raise ValueError("start_threshold and stop_threshold must be > 0.")
        if stop_threshold >= start_threshold:
            raise ValueError("stop_threshold must be lower than start_threshold.")
        if (
            inactivity_timeout_seconds <= 0
            or start_frames < 1
            or reference_fps <= 0
            or min_elapsed_seconds <= 0
        ):
            raise ValueError(
                "Timeout, start_frames, reference_fps and min_elapsed_seconds "
                "must be positive."
            )
        if isinstance(start_frames, bool) or int(start_frames) != start_frames:
            raise ValueError("start_frames must be a whole number.")
        return (
            float(start_threshold),
            float(stop_threshold),
            float(inactivity_timeout_seconds),
            int(start_frames),
            float(reference_fps),
            float(min_elapsed_seconds),
        )

    def configure(
        self,
        *,
        start_threshold: Optional[float] = None,
        stop_threshold: Optional[float] = None,
        inactivity_timeout_seconds: Optional[float] = None,
        start_frames: Optional[int] = None,
        static_pose_recognition: Optional[bool] = None,
        reference_fps: Optional[float] = None,
        min_elapsed_seconds: Optional[float] = None,
        normalize_by_hand_size: Optional[bool] = None,
    ) -> None:
        """Change settings in place (atomic: nothing changes if any value is invalid).

        The running state is kept, so this is safe to call mid-session.
        """
        validated = self._validated(
            self.start_threshold if start_threshold is None else start_threshold,
            self.stop_threshold if stop_threshold is None else stop_threshold,
            self.inactivity_timeout_seconds
            if inactivity_timeout_seconds is None
            else inactivity_timeout_seconds,
            self.start_frames if start_frames is None else start_frames,
            self.reference_fps if reference_fps is None else reference_fps,
            self.min_elapsed_seconds if min_elapsed_seconds is None else min_elapsed_seconds,
        )
        (
            self.start_threshold,
            self.stop_threshold,
            self.inactivity_timeout_seconds,
            self.start_frames,
            self.reference_fps,
            self.min_elapsed_seconds,
        ) = validated
        if static_pose_recognition is not None:
            self.static_pose_recognition = bool(static_pose_recognition)
        if normalize_by_hand_size is not None:
            self.normalize_by_hand_size = bool(normalize_by_hand_size)

    def reset(self) -> None:
        self.state = SequenceState.IDLE
        self.sequence_id = 0
        self.collected_frames = 0
        self._previous_hands: Dict[str, np.ndarray] = {}
        self._start_count = 0
        self._inactive_since: Optional[float] = None
        self._last_timestamp: Optional[float] = None

    @staticmethod
    def _valid_xy(points) -> Optional[np.ndarray]:
        try:
            array = np.asarray(points, dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if array.ndim != 2 or array.shape[1] < 2 or array.shape[0] == 0:
            return None
        xy = array[:, :2]
        # A hand with NaN/inf coordinates is treated as not detected.
        if not np.all(np.isfinite(xy)):
            return None
        return xy

    @classmethod
    def _hands(cls, result: Optional[LandmarkResult]) -> Dict[str, np.ndarray]:
        if result is None:
            return {}
        hands: Dict[str, np.ndarray] = {}
        for name in ("left_hand", "right_hand"):
            points = getattr(result, name, None)
            if points is None:
                continue
            xy = cls._valid_xy(points)
            if xy is not None:
                hands[name] = xy
        if not hands:
            # Results that only carry the generic `hands` list (e.g. after filtering).
            for index, hand in enumerate(getattr(result, "hands", None) or []):
                if not isinstance(hand, dict) or hand.get("landmarks") is None:
                    continue
                xy = cls._valid_xy(hand["landmarks"])
                if xy is not None:
                    hands[f"hand_{index}"] = xy
        return hands

    def _hand_score(self, displacements: np.ndarray) -> tuple[float, int]:
        """Mean displacement of one hand, dropping one isolated glitch."""
        values = np.sort(displacements)
        dropped = 0
        if values.size >= 3:
            top, second = float(values[-1]), float(values[-2])
            if top > self._GLITCH_FLOOR and top >= self._GLITCH_RATIO * second:
                values = values[:-1]
                dropped = 1
        return float(np.mean(values)), dropped

    @staticmethod
    def _centroid_distance(first: np.ndarray, second: np.ndarray) -> float:
        return float(np.linalg.norm(first.mean(axis=0) - second.mean(axis=0)))

    def _pair_with_previous(
        self, current: Dict[str, np.ndarray]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Pair each current hand with its previous-frame self.

        Same-label pairing is the default. Two protections against MediaPipe label
        flips (which otherwise look like a huge, fake movement):
          * both hands present and a crosswise pairing fits far better -> use it;
          * a hand whose label vanished is paired with the unmatched previous hand
            that is nearest to it.
        """
        previous = self._previous_hands
        common = [
            name
            for name in current
            if name in previous and previous[name].shape == current[name].shape
        ]
        if len(common) == 2:
            first, second = common
            if current[first].shape == previous[second].shape:
                straight = self._centroid_distance(
                    current[first], previous[first]
                ) + self._centroid_distance(current[second], previous[second])
                swapped = self._centroid_distance(
                    current[first], previous[second]
                ) + self._centroid_distance(current[second], previous[first])
                if swapped < self._SWAP_IMPROVEMENT * straight:
                    return [
                        (current[first], previous[second]),
                        (current[second], previous[first]),
                    ]
            return [
                (current[first], previous[first]),
                (current[second], previous[second]),
            ]

        pairs = [(current[name], previous[name]) for name in common]
        free_current = [name for name in current if name not in common]
        free_previous = [name for name in previous if name not in common]
        candidates = sorted(
            (
                (self._centroid_distance(current[c], previous[p]), c, p)
                for c in free_current
                for p in free_previous
                if current[c].shape == previous[p].shape
            ),
            key=lambda item: item[0],
        )
        used_current, used_previous = set(), set()
        for _, c, p in candidates:
            if c in used_current or p in used_previous:
                continue
            used_current.add(c)
            used_previous.add(p)
            pairs.append((current[c], previous[p]))
        return pairs

    def _hand_size(self, points: np.ndarray) -> float:
        if points.shape[0] > 9:
            size = float(np.linalg.norm(points[9] - points[0]))
        else:
            size = 0.0
        return max(size, self._MIN_HAND_SIZE)

    def _movement(
        self,
        result: Optional[LandmarkResult],
        elapsed_s: Optional[float],
    ) -> tuple[float, int, bool]:
        current = self._hands(result)
        if not current:
            self._previous_hands.clear()
            return 0.0, 0, False

        hand_scores = []
        outliers = 0
        for points, previous in self._pair_with_previous(current):
            score, dropped = self._hand_score(np.linalg.norm(points - previous, axis=1))
            if self.normalize_by_hand_size:
                score /= self._hand_size(points)
            hand_scores.append(score)
            outliers += dropped
        self._previous_hands = {
            name: points.copy() for name, points in current.items()
        }
        if not hand_scores:
            return 0.0, 0, True

        # The most active hand decides, so a still hand does not dilute it.
        score = max(hand_scores)
        if elapsed_s is not None:
            effective = max(elapsed_s, self.min_elapsed_seconds)
            score /= effective * self.reference_fps
        return float(score), outliers, True

    def _snapshot(
        self,
        previous_state: SequenceState,
        transition: str,
        reason: str,
        movement_score: float,
        outlier_count: int,
        has_hands: bool,
        now: float,
    ) -> Dict[str, object]:
        inactivity_duration = (
            max(0.0, now - self._inactive_since)
            if self._inactive_since is not None
            else 0.0
        )
        is_collecting = self.state in (
            SequenceState.STARTING,
            SequenceState.ACTIVE,
            SequenceState.ENDING,
        )
        should_infer = (
            self.static_pose_recognition and has_hands
        ) or self.state in (SequenceState.ACTIVE, SequenceState.ENDING)

        if should_infer:
            inference_status = "running"
        elif self.static_pose_recognition:
            inference_status = "static_pose_enabled"  # waiting for hands
        elif self.state == SequenceState.CLOSED:
            inference_status = "paused_inactivity"
        else:
            inference_status = "waiting_for_motion"

        return {
            "enabled": True,
            "state": self.state.value,
            "previous_state": previous_state.value,
            "transition": transition,
            "reason": reason,
            "sequence_id": self.sequence_id,
            "movement_score": movement_score,
            "start_threshold": self.start_threshold,
            "stop_threshold": self.stop_threshold,
            "reference_fps": self.reference_fps,
            "inactivity_timeout_seconds": self.inactivity_timeout_seconds,
            "inactive_for_seconds": inactivity_duration,
            "collected_frames": self.collected_frames,
            "outlier_count": outlier_count,
            "static_pose_recognition": self.static_pose_recognition,
            "should_collect": is_collecting
            or (self.static_pose_recognition and has_hands),
            "should_infer": should_infer,
            "inference_status": inference_status,
            "has_hands": has_hands,
            # Frames gathered while STARTING that never became a sequence.
            "discard_collected": transition == "cancelled_start",
        }

    def update(
        self,
        result: Optional[LandmarkResult],
        timestamp_s: float,
    ) -> Dict[str, object]:
        now = float(timestamp_s)
        if not np.isfinite(now):
            raise ValueError("timestamp_s must be finite.")

        elapsed_s: Optional[float]
        if self._last_timestamp is None:
            elapsed_s = None
        elif now == self._last_timestamp:
            # Duplicate timestamp: not a new observation. Change nothing, so
            # the previous frame's landmarks and counters are not corrupted.
            return self._snapshot(
                self.state,
                "none",
                "duplicate_timestamp",
                0.0,
                0,
                bool(self._hands(result)),
                now,
            )
        elif now < self._last_timestamp:
            # Clock went backwards (reset/discontinuity): re-anchor on the new
            # timeline instead of freezing time until the old clock is caught.
            elapsed_s = None
            self._previous_hands.clear()
            if self._inactive_since is not None:
                self._inactive_since = now
        else:
            elapsed_s = now - self._last_timestamp
        self._last_timestamp = now

        movement_score, outlier_count, has_hands = self._movement(result, elapsed_s)
        moving = has_hands and movement_score >= self.start_threshold
        previous_state = self.state
        transition = "none"
        reason = "waiting_for_motion"

        if self.state in (SequenceState.IDLE, SequenceState.CLOSED):
            if moving:
                self.sequence_id += 1
                # In static mode frames were already being collected.
                self.collected_frames = (
                    self.collected_frames + 1 if self.static_pose_recognition else 1
                )
                self._start_count = 1
                self.state = SequenceState.STARTING
                self._inactive_since = None
                transition = "starting"
                reason = "start_threshold_crossed"
                if self.start_frames == 1:
                    self.state = SequenceState.ACTIVE
                    transition = "started"
                    reason = "motion_confirmed"
            else:
                self._start_count = 0
                if self.static_pose_recognition and has_hands:
                    self.collected_frames += 1
                    reason = "static_pose_enabled"
                else:
                    self.collected_frames = 0
                    reason = (
                        "sequence_closed"
                        if self.state == SequenceState.CLOSED
                        else "waiting_for_motion"
                    )

        elif self.state == SequenceState.STARTING:
            self.collected_frames += 1
            if moving:
                self._start_count += 1
                if self._start_count >= self.start_frames:
                    self.state = SequenceState.ACTIVE
                    transition = "started"
                    reason = "motion_confirmed"
                else:
                    reason = "confirming_motion"
            else:
                self.state = SequenceState.IDLE
                self._start_count = 0
                # Give the unconfirmed id back so ids stay contiguous.
                self.sequence_id -= 1
                if not (self.static_pose_recognition and has_hands):
                    self.collected_frames = 0
                transition = "cancelled_start"
                reason = "motion_not_sustained"

        elif self.state == SequenceState.ACTIVE:
            self.collected_frames += 1
            if not has_hands or movement_score < self.stop_threshold:
                self.state = SequenceState.ENDING
                self._inactive_since = now
                transition = "ending"
                reason = "inactivity_grace_period"
            else:
                reason = "motion_active"

        elif self.state == SequenceState.ENDING:
            self.collected_frames += 1
            # Same threshold ACTIVE uses to stay alive, so the hysteresis band
            # is consistent: motion that keeps ACTIVE alive also rescues ENDING.
            if has_hands and movement_score >= self.stop_threshold:
                self.state = SequenceState.ACTIVE
                self._inactive_since = None
                transition = "resumed"
                reason = "motion_resumed_before_close"
            elif (
                self._inactive_since is not None
                and now - self._inactive_since >= self.inactivity_timeout_seconds
            ):
                self.state = SequenceState.CLOSED
                transition = "closed"
                reason = "inactivity_timeout"
            else:
                reason = "inactivity_grace_period"

        return self._snapshot(
            previous_state,
            transition,
            reason,
            movement_score,
            outlier_count,
            has_hands,
            now,
        )
