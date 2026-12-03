"""Deterministic hand-gesture boundaries for live sign segmentation.

Flow: thumbs-up (confirmed) starts a recording, open palm (confirmed) stops it, the
caller recognizes the sign and calls ``complete_processing``. The state machine is
IDLE -> RECORDING -> PROCESSING -> IDLE; ``cancel`` returns to IDLE from anywhere.

Time semantics: everything driven by the stream (debounce, max duration, processing
timeout) uses the ``timestamp_s`` values passed to ``update``. If the clock jumps
backwards, all stored anchors are re-anchored to the new timeline. In
``GestureSequenceBuffer`` the ``*_detected_at`` fields are STREAM timestamps while
``recording_started_at`` / ``recording_ended_at`` are wall-clock (``time.monotonic``).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees
from typing import Dict, List, Optional, Tuple
import time

import numpy as np

from backend.media.landmark_extractor import LandmarkResult

_UNSET = object()


@dataclass(frozen=True)
class GestureThresholds:
    thumb_extension_ratio: float = 0.55
    finger_extension_ratio: float = 1.2
    folded_finger_max_angle: float = 145.0
    extended_finger_min_angle: float = 155.0
    thumb_joint_min_angle: float = 145.0
    # Optional orientation check for "thumbs up": the thumb (wrist -> tip) must point
    # within this many degrees of straight up in the image. None keeps the previous
    # behavior (any fist with an extended thumb counts), which also matches sideways
    # or downward thumbs and many fist-shaped sign letters. ~60 is a sensible value.
    thumb_up_max_tilt_degrees: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0 < self.thumb_extension_ratio <= 4 or not 0 < self.finger_extension_ratio <= 4:
            raise ValueError("Gesture distance ratios must be between 0 and 4.")
        if not 0 < self.folded_finger_max_angle < 180:
            raise ValueError("folded_finger_max_angle must be between 0 and 180.")
        if not 0 < self.extended_finger_min_angle < 180:
            raise ValueError("extended_finger_min_angle must be between 0 and 180.")
        if not 0 < self.thumb_joint_min_angle < 180:
            raise ValueError("thumb_joint_min_angle must be between 0 and 180.")
        if self.folded_finger_max_angle >= self.extended_finger_min_angle:
            raise ValueError("Folded and extended finger angle thresholds must not overlap.")
        if self.thumb_up_max_tilt_degrees is not None and not (
            0 < self.thumb_up_max_tilt_degrees <= 180
        ):
            raise ValueError("thumb_up_max_tilt_degrees must be between 0 and 180.")


@dataclass(frozen=True)
class HandGesture:
    handedness: str
    wrist: Tuple[float, float, float]
    thumbs_up: bool
    open_palm: bool
    # Angle between the thumb direction and straight up (0 = up, 180 = down).
    thumb_tilt_degrees: Optional[float] = None


@dataclass(frozen=True)
class GestureUpdate:
    state: str
    event: Optional[str] = None
    reason: Optional[str] = None
    hold_frame: bool = False
    release_pending: bool = False
    handedness: Optional[str] = None
    tracking_failures: int = 0
    exclude_frame: bool = False
    excluded_control_frames: int = 0
    event_timestamp_s: Optional[float] = None


@dataclass(frozen=True)
class GestureFrame:
    encoded_image: bytes
    landmarks: Optional[LandmarkResult]
    timestamp_s: float


@dataclass(frozen=True)
class GestureBufferSnapshot:
    frames: List[GestureFrame]
    start_detected_at: Optional[float]
    recording_started_at: Optional[float]
    stop_detected_at: Optional[float]
    recording_ended_at: Optional[float]
    excluded_start_frames: int
    excluded_stop_frames: int
    # True when the frame cap was hit and later frames were not stored.
    truncated: bool = False


class GestureSequenceBuffer:
    """Own frame inclusion and control-gesture exclusion for one sign segment.

    The buffer is wiped on ``cancelled`` and ``completed`` events so a cancelled or
    already-recognized recording can never be read back, and encoded images do not
    stay in memory until the next recording. Take ``snapshot()`` after the
    ``stop_detected`` event, before completing.
    """

    def __init__(self, max_frames: Optional[int] = 3600) -> None:
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive or None.")
        self.max_frames = None if max_frames is None else int(max_frames)
        self.clear()

    def clear(self) -> None:
        self._frames: List[GestureFrame] = []
        self._pending_stop_frames: List[GestureFrame] = []
        self._active = False
        self.truncated = False
        self.start_detected_at: Optional[float] = None
        self.recording_started_at: Optional[float] = None
        self.stop_detected_at: Optional[float] = None
        self.recording_ended_at: Optional[float] = None
        self.excluded_start_frames = 0
        self.excluded_stop_frames = 0

    @property
    def frame_count(self) -> int:
        return len(self._frames) + len(self._pending_stop_frames)

    def _store(self, target: List[GestureFrame], frame: GestureFrame) -> None:
        if self.max_frames is not None and self.frame_count >= self.max_frames:
            self.truncated = True
            return
        target.append(frame)

    def capture(self, frame: GestureFrame, update: GestureUpdate) -> None:
        if update.event == "started":
            self.clear()
            self._active = True
            self.start_detected_at = update.event_timestamp_s
            self.recording_started_at = time.monotonic()
            self.excluded_start_frames = update.excluded_control_frames
            return
        if update.event in ("cancelled", "completed"):
            self.clear()
            return
        if not self._active:
            return
        if update.exclude_frame:
            self.excluded_start_frames += 1
            return

        if update.release_pending:
            self._frames.extend(self._pending_stop_frames)
            self._pending_stop_frames.clear()
        if update.hold_frame:
            self._store(self._pending_stop_frames, frame)
        elif update.state == "RECORDING":
            self._store(self._frames, frame)

        if update.event == "stop_detected":
            self.stop_detected_at = update.event_timestamp_s
            self.recording_ended_at = time.monotonic()
            self.excluded_stop_frames += len(self._pending_stop_frames)
            self._pending_stop_frames.clear()
            self._active = False

    def snapshot(self) -> GestureBufferSnapshot:
        return GestureBufferSnapshot(
            frames=list(self._frames),
            start_detected_at=self.start_detected_at,
            recording_started_at=self.recording_started_at,
            stop_detected_at=self.stop_detected_at,
            recording_ended_at=self.recording_ended_at,
            excluded_start_frames=self.excluded_start_frames,
            excluded_stop_frames=self.excluded_stop_frames,
            truncated=self.truncated,
        )


class HandGestureDetector:
    """Classify thumbs-up and open-palm poses from normalized hand landmarks.

    ``aspect_ratio`` (frame width / height) un-distorts landmarks that MediaPipe
    normalizes per axis, so joint angles and distances are measured in isotropic
    units. 1.0 (default) keeps the previous behavior.
    """

    _FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))

    def __init__(
        self,
        thresholds: Optional[GestureThresholds] = None,
        aspect_ratio: float = 1.0,
    ):
        if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
            raise ValueError("aspect_ratio must be finite and positive.")
        self.thresholds = thresholds or GestureThresholds()
        self.aspect_ratio = float(aspect_ratio)

    @staticmethod
    def _angle(first: np.ndarray, vertex: np.ndarray, last: np.ndarray) -> float:
        left = first - vertex
        right = last - vertex
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-9:
            return 0.0
        cosine = float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))
        return degrees(acos(cosine))

    @staticmethod
    def _hand_array(hand: Dict[str, object]) -> Optional[np.ndarray]:
        try:
            points = np.asarray(hand.get("landmarks"), dtype=np.float64)
        except (TypeError, ValueError, AttributeError):
            return None
        if points.ndim != 2 or points.shape[0] != 21 or points.shape[1] < 2:
            return None
        if points.shape[1] == 2:
            points = np.column_stack((points, np.zeros(21, dtype=np.float64)))
        points = points[:, :3]
        if not np.isfinite(points).all():
            return None
        return points

    def detect(self, result: Optional[LandmarkResult]) -> List[HandGesture]:
        if result is None:
            return []
        detected: List[HandGesture] = []
        for hand in getattr(result, "hands", None) or []:
            if not isinstance(hand, dict):
                continue
            original = self._hand_array(hand)
            if original is None:
                continue
            points = original
            if self.aspect_ratio != 1.0:
                points = original.copy()
                points[:, 0] *= self.aspect_ratio
                points[:, 2] *= self.aspect_ratio  # MediaPipe z shares the x scale

            raw_scale = max(
                float(np.linalg.norm(points[9] - points[0])),
                float(np.linalg.norm(points[5] - points[17])),
            )
            if raw_scale < 1e-6:
                continue  # collapsed / all-zero hand: no meaningful pose
            palm_scale = raw_scale
            palm_center = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
            thumb_angles = (
                self._angle(points[1], points[2], points[3]),
                self._angle(points[2], points[3], points[4]),
            )
            thumb_tip_distance = float(np.linalg.norm(points[4] - palm_center)) / palm_scale
            thumb_to_index_distance = float(np.linalg.norm(points[4] - points[5])) / palm_scale
            thumb_extended = (
                min(thumb_angles) >= self.thresholds.thumb_joint_min_angle
                and max(thumb_tip_distance, thumb_to_index_distance)
                >= self.thresholds.thumb_extension_ratio
            )

            thumb_vector = points[4, :2] - points[0, :2]
            thumb_norm = float(np.linalg.norm(thumb_vector))
            if thumb_norm < 1e-9:
                tilt = 180.0
            else:
                # Image y grows downward, so "up" is -y.
                tilt = degrees(acos(float(np.clip(-thumb_vector[1] / thumb_norm, -1.0, 1.0))))

            folded_fingers = 0
            extended_fingers = 0
            for mcp, pip, dip, tip in self._FINGERS:
                pip_angle = self._angle(points[mcp], points[pip], points[dip])
                dip_angle = self._angle(points[pip], points[dip], points[tip])
                tip_reach = float(np.linalg.norm(points[tip] - points[0])) / palm_scale
                if (
                    pip_angle <= self.thresholds.folded_finger_max_angle
                    and tip_reach < self.thresholds.finger_extension_ratio
                ):
                    folded_fingers += 1
                if (
                    pip_angle >= self.thresholds.extended_finger_min_angle
                    and dip_angle >= self.thresholds.extended_finger_min_angle
                    and tip_reach >= self.thresholds.finger_extension_ratio
                ):
                    extended_fingers += 1

            tilt_limit = self.thresholds.thumb_up_max_tilt_degrees
            pointing_up = tilt_limit is None or tilt <= tilt_limit
            handedness = str(hand.get("handedness") or "Unknown").strip().title()
            detected.append(
                HandGesture(
                    handedness=handedness if handedness in ("Left", "Right") else "Unknown",
                    wrist=tuple(float(value) for value in original[0]),
                    thumbs_up=thumb_extended and folded_fingers == 4 and pointing_up,
                    open_palm=thumb_extended and extended_fingers == 4,
                    thumb_tilt_degrees=float(tilt),
                )
            )
        return detected


class GestureSegmentationController:
    """Debounced IDLE → RECORDING → PROCESSING boundary state machine.

    Additions over the original (all optional, defaults keep the old behavior except
    where noted):
      * ``processing_timeout_seconds`` (default 60): if ``complete_processing`` is never
        called, the controller no longer stays in PROCESSING forever; it cancels with
        reason ``processing_timeout``. ``None`` disables it.
      * ``min_confirmation_seconds``: require the start/stop gesture to also last this
        long, so confirmation does not depend on the frame rate.
      * ``tracked_hand_max_distance``: wrist distance used to follow an unlabeled hand.
      * ``aspect_ratio``: see ``HandGestureDetector``.
      * ``cancel(timestamp_s=...)`` now starts the debounce window, so a cancelled
        recording cannot instantly restart from a still-visible thumbs-up.
    """

    def __init__(
        self,
        confirmation_frames: int = 3,
        debounce_seconds: float = 0.5,
        max_recording_seconds: float = 10.0,
        max_tracking_failures: int = 5,
        thresholds: Optional[GestureThresholds] = None,
        *,
        processing_timeout_seconds: Optional[float] = 60.0,
        min_confirmation_seconds: float = 0.0,
        tracked_hand_max_distance: float = 0.25,
        aspect_ratio: float = 1.0,
    ):
        settings = self._validated(
            confirmation_frames,
            debounce_seconds,
            max_recording_seconds,
            max_tracking_failures,
            processing_timeout_seconds,
            min_confirmation_seconds,
            tracked_hand_max_distance,
        )
        (
            self.confirmation_frames,
            self.debounce_seconds,
            self.max_recording_seconds,
            self.max_tracking_failures,
            self.processing_timeout_seconds,
            self.min_confirmation_seconds,
            self.tracked_hand_max_distance,
        ) = settings
        self.aspect_ratio = float(aspect_ratio)
        self.detector = HandGestureDetector(thresholds, aspect_ratio=self.aspect_ratio)
        self.reset()

    @staticmethod
    def _validated(
        confirmation_frames,
        debounce_seconds,
        max_recording_seconds,
        max_tracking_failures,
        processing_timeout_seconds,
        min_confirmation_seconds,
        tracked_hand_max_distance,
    ):
        if not 1 <= confirmation_frames <= 30:
            raise ValueError("confirmation_frames must be between 1 and 30.")
        if not 0 <= debounce_seconds <= 10 or not 1 <= max_recording_seconds <= 30:
            raise ValueError("Debounce must be 0–10 seconds and max duration 1–30 seconds.")
        if max_tracking_failures < 1:
            raise ValueError("max_tracking_failures must be positive.")
        if processing_timeout_seconds is not None and not (
            np.isfinite(processing_timeout_seconds) and processing_timeout_seconds > 0
        ):
            raise ValueError("processing_timeout_seconds must be positive or None.")
        if not 0 <= min_confirmation_seconds <= 5:
            raise ValueError("min_confirmation_seconds must be between 0 and 5.")
        if not (np.isfinite(tracked_hand_max_distance) and tracked_hand_max_distance > 0):
            raise ValueError("tracked_hand_max_distance must be positive.")
        return (
            int(confirmation_frames),
            float(debounce_seconds),
            float(max_recording_seconds),
            int(max_tracking_failures),
            None if processing_timeout_seconds is None else float(processing_timeout_seconds),
            float(min_confirmation_seconds),
            float(tracked_hand_max_distance),
        )

    def configure(
        self,
        confirmation_frames: Optional[int] = None,
        debounce_seconds: Optional[float] = None,
        max_recording_seconds: Optional[float] = None,
        thresholds: Optional[GestureThresholds] = None,
        *,
        max_tracking_failures: Optional[int] = None,
        processing_timeout_seconds=_UNSET,
        min_confirmation_seconds: Optional[float] = None,
        tracked_hand_max_distance: Optional[float] = None,
    ) -> None:
        """Change settings while waiting for START. Atomic: all-or-nothing."""
        if self.state != "IDLE":
            raise RuntimeError("Gesture settings can only change while waiting for START.")
        validated = self._validated(
            self.confirmation_frames if confirmation_frames is None else confirmation_frames,
            self.debounce_seconds if debounce_seconds is None else debounce_seconds,
            self.max_recording_seconds if max_recording_seconds is None else max_recording_seconds,
            self.max_tracking_failures if max_tracking_failures is None else max_tracking_failures,
            self.processing_timeout_seconds
            if processing_timeout_seconds is _UNSET
            else processing_timeout_seconds,
            self.min_confirmation_seconds
            if min_confirmation_seconds is None
            else min_confirmation_seconds,
            self.tracked_hand_max_distance
            if tracked_hand_max_distance is None
            else tracked_hand_max_distance,
        )
        new_detector = (
            HandGestureDetector(thresholds, aspect_ratio=self.aspect_ratio)
            if thresholds is not None
            else None
        )
        (
            self.confirmation_frames,
            self.debounce_seconds,
            self.max_recording_seconds,
            self.max_tracking_failures,
            self.processing_timeout_seconds,
            self.min_confirmation_seconds,
            self.tracked_hand_max_distance,
        ) = validated
        if new_detector is not None:
            self.detector = new_detector

    def reset(self) -> None:
        self.state = "IDLE"
        self.tracked_handedness: Optional[str] = None
        self._tracked_wrist: Optional[np.ndarray] = None
        self._start_candidate: Optional[str] = None
        self._start_count = 0
        self._start_first_at: Optional[float] = None
        self._stop_count = 0
        self._stop_first_at: Optional[float] = None
        self._recording_started_at: Optional[float] = None
        self._processing_started_at: Optional[float] = None
        self._last_control_at: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._tracking_failures = 0
        self._start_gesture_latched = False

    def _reanchor_clock(self, now: float) -> None:
        """If the stream clock went backwards, move every stored time to the new timeline."""
        last = self._last_timestamp
        self._last_timestamp = now
        if last is None or now >= last:
            return
        for name in (
            "_last_control_at",
            "_recording_started_at",
            "_processing_started_at",
            "_start_first_at",
            "_stop_first_at",
        ):
            if getattr(self, name) is not None:
                setattr(self, name, now)

    def _update(
        self,
        result: Optional[LandmarkResult],
        timestamp_s: float,
    ) -> GestureUpdate:
        now = float(timestamp_s)
        if not np.isfinite(now):
            raise ValueError("timestamp_s must be finite.")
        self._reanchor_clock(now)

        if self.state == "PROCESSING":
            if (
                self.processing_timeout_seconds is not None
                and self._processing_started_at is not None
                and now - self._processing_started_at >= self.processing_timeout_seconds
            ):
                return self.cancel("processing_timeout", timestamp_s=now)
            return GestureUpdate(self.state, reason="processing_previous_sign")

        hands = self.detector.detect(result)

        if self.state == "IDLE":
            if (
                self._last_control_at is not None
                and now - self._last_control_at < self.debounce_seconds
            ):
                self._start_candidate = None
                self._start_count = 0
                self._start_first_at = None
                return GestureUpdate(self.state, reason="debouncing")
            thumbs = [hand for hand in hands if hand.thumbs_up]
            if not thumbs:
                self._start_candidate = None
                self._start_count = 0
                self._start_first_at = None
                return GestureUpdate(self.state, reason="waiting_for_thumbs_up")
            # Keep following the hand already being confirmed; do not flip between
            # two thumbs-up hands just because the detector listed them differently.
            candidate = None
            if self._start_candidate is not None:
                candidate = next(
                    (hand for hand in thumbs if hand.handedness == self._start_candidate),
                    None,
                )
            if candidate is None:
                candidate = thumbs[0]
            if candidate.handedness != self._start_candidate:
                self._start_candidate = candidate.handedness
                self._start_count = 1
                self._start_first_at = now
            else:
                self._start_count += 1
            if (
                self._start_count >= self.confirmation_frames
                and now - (self._start_first_at if self._start_first_at is not None else now)
                >= self.min_confirmation_seconds
            ):
                confirmed_frames = self._start_count
                self.state = "RECORDING"
                self.tracked_handedness = candidate.handedness
                self._tracked_wrist = np.asarray(candidate.wrist, dtype=np.float64)
                self._recording_started_at = now
                self._tracking_failures = 0
                self._start_gesture_latched = True
                self._start_candidate = None
                self._start_count = 0
                self._start_first_at = None
                self._last_control_at = now
                return GestureUpdate(
                    self.state,
                    event="started",
                    reason="thumbs_up_confirmed",
                    handedness=self.tracked_handedness,
                    exclude_frame=True,
                    excluded_control_frames=confirmed_frames,
                    event_timestamp_s=now,
                )
            return GestureUpdate(
                self.state,
                reason="confirming_thumbs_up",
                handedness=candidate.handedness,
            )

        if self._recording_started_at is not None and (
            now - self._recording_started_at >= self.max_recording_seconds
        ):
            return self.cancel("maximum_recording_duration", timestamp_s=now)

        tracked_hand = self._find_tracked_hand(hands)
        if tracked_hand is None:
            self._tracking_failures += 1
            release_pending = self._stop_count > 0
            self._stop_count = 0
            self._stop_first_at = None
            if self._tracking_failures >= self.max_tracking_failures:
                handedness = self.tracked_handedness
                failures = self._tracking_failures
                update = self.cancel("tracking_unreliable", timestamp_s=now)
                return GestureUpdate(
                    update.state,
                    event=update.event,
                    reason=update.reason,
                    release_pending=False,
                    handedness=handedness,
                    tracking_failures=failures,
                    event_timestamp_s=now,
                )
            return GestureUpdate(
                self.state,
                reason="temporarily_missing_tracked_hand",
                release_pending=release_pending,
                handedness=self.tracked_handedness,
                tracking_failures=self._tracking_failures,
                exclude_frame=self._start_gesture_latched,
            )

        self._tracking_failures = 0
        if self._start_gesture_latched and tracked_hand.thumbs_up:
            return GestureUpdate(
                self.state,
                reason="waiting_for_thumbs_up_release",
                exclude_frame=True,
                handedness=self.tracked_handedness,
            )
        self._start_gesture_latched = False
        release_pending = self._stop_count > 0 and not tracked_hand.open_palm
        if tracked_hand.open_palm:
            if self._stop_count == 0:
                self._stop_first_at = now
            self._stop_count += 1
            if (
                self._stop_count >= self.confirmation_frames
                and now - (self._stop_first_at if self._stop_first_at is not None else now)
                >= self.min_confirmation_seconds
            ):
                confirmed_frames = self._stop_count
                self.state = "PROCESSING"
                self._last_control_at = now
                self._processing_started_at = now
                self._stop_count = 0
                self._stop_first_at = None
                return GestureUpdate(
                    self.state,
                    event="stop_detected",
                    reason="open_palm_confirmed",
                    hold_frame=True,
                    handedness=self.tracked_handedness,
                    excluded_control_frames=confirmed_frames,
                    event_timestamp_s=now,
                )
            return GestureUpdate(
                self.state,
                reason="confirming_open_palm",
                hold_frame=True,
                handedness=self.tracked_handedness,
            )

        self._stop_count = 0
        self._stop_first_at = None
        self._tracked_wrist = np.asarray(tracked_hand.wrist, dtype=np.float64)
        return GestureUpdate(
            self.state,
            reason="recording_sign",
            release_pending=release_pending,
            handedness=self.tracked_handedness,
        )

    def _wrist_distance(self, hand: HandGesture) -> float:
        return float(
            np.linalg.norm(np.asarray(hand.wrist, dtype=np.float64) - self._tracked_wrist)
        )

    def _find_tracked_hand(self, hands: List[HandGesture]) -> Optional[HandGesture]:
        if self.tracked_handedness in ("Left", "Right"):
            matches = [hand for hand in hands if hand.handedness == self.tracked_handedness]
            if not matches:
                return None
            if self._tracked_wrist is None:
                return matches[0]
            # Two hands carrying the same label (a MediaPipe mislabel): follow the
            # one that is closest to where the tracked hand was.
            return min(matches, key=self._wrist_distance)
        candidates = [hand for hand in hands if hand.handedness == "Unknown"]
        if not candidates or self._tracked_wrist is None:
            return None
        nearest = min(candidates, key=self._wrist_distance)
        return nearest if self._wrist_distance(nearest) <= self.tracked_hand_max_distance else None

    def update(self, result: Optional[LandmarkResult], timestamp_s: float) -> GestureUpdate:
        return self._update(result, timestamp_s)

    def elapsed_seconds(self, timestamp_s: float) -> float:
        if self._recording_started_at is None:
            return 0.0
        return max(0.0, float(timestamp_s) - self._recording_started_at)

    @property
    def tracking_failures(self) -> int:
        return self._tracking_failures

    def cancel(
        self,
        reason: str = "cancelled_by_user",
        timestamp_s: Optional[float] = None,
    ) -> GestureUpdate:
        previous_state = self.state
        self.reset()
        if timestamp_s is not None and np.isfinite(timestamp_s):
            # Debounce from the cancellation, so a thumbs-up that is still on screen
            # does not immediately start a new recording.
            self._last_control_at = float(timestamp_s)
            self._last_timestamp = float(timestamp_s)
        return GestureUpdate(
            self.state,
            event="cancelled" if previous_state != "IDLE" else None,
            reason=reason,
            event_timestamp_s=timestamp_s,
        )

    def complete_processing(self, timestamp_s: Optional[float] = None) -> GestureUpdate:
        """Finish PROCESSING. Passing ``timestamp_s`` (stream time) restarts the debounce."""
        if self.state != "PROCESSING":
            raise RuntimeError("Gesture segmentation is not processing a completed sign.")
        self.state = "IDLE"
        self.tracked_handedness = None
        self._tracked_wrist = None
        self._recording_started_at = None
        self._processing_started_at = None
        self._start_candidate = None
        self._start_count = 0
        self._start_first_at = None
        self._stop_count = 0
        self._stop_first_at = None
        self._tracking_failures = 0
        self._start_gesture_latched = False
        if timestamp_s is not None and np.isfinite(timestamp_s):
            self._last_control_at = float(timestamp_s)
        return GestureUpdate(self.state, event="completed", reason="recognition_completed")
