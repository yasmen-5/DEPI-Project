"""Persistent, stream-scoped MediaPipe VIDEO-mode landmark extraction."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import numpy as np

from backend.media.landmark_extractor import (
    CURRENT_DIR,
    LandmarkResult,
    _lm_to_array,
)

logger = logging.getLogger(__name__)

TASK_HOLISTIC_PATH = os.path.join(CURRENT_DIR, "holistic_landmarker.task")
TASK_HAND_PATH = os.path.join(CURRENT_DIR, "hand_landmarker.task")


class PersistentLandmarkTracker:
    """Keep one VIDEO-mode detector and monotonic timestamp stream per session."""

    def __init__(
        self,
        detector: Any = None,
        backend_mode: Optional[str] = None,
        mediapipe_module: Any = None,
    ):
        self._detector = detector
        self._backend_mode = backend_mode
        self._mp = mediapipe_module
        self._last_timestamp_ms: Optional[int] = None
        self.last_diagnostics: dict[str, Any] = {
            "running_mode": "VIDEO",
            "backend": backend_mode,
            "timestamp_ms": None,
            "timestamp_adjusted": False,
        }

    @property
    def backend_mode(self) -> Optional[str]:
        return self._backend_mode

    def _ensure_detector(self) -> bool:
        if self._detector is not None:
            return True

        try:
            import mediapipe as mp

            tasks = getattr(mp, "tasks", None)
            vision = None
            options_base = None
            if tasks is not None:
                try:
                    from mediapipe.tasks import python as mp_python
                    from mediapipe.tasks.python import vision as mp_vision

                    vision = mp_vision
                    options_base = mp_python.BaseOptions
                except (ImportError, AttributeError):
                    logger.info("MediaPipe Tasks API is unavailable; trying Solutions.")

            if vision is not None and options_base is not None and os.path.isfile(TASK_HOLISTIC_PATH):
                video_mode = vision.RunningMode.VIDEO
                try:
                    options = vision.HolisticLandmarkerOptions(
                        base_options=options_base(model_asset_path=TASK_HOLISTIC_PATH),
                        running_mode=video_mode,
                    )
                    self._detector = vision.HolisticLandmarker.create_from_options(options)
                    self._backend_mode = "tasks_holistic_video"
                except Exception:
                    logger.exception("Could not initialize Tasks Holistic VIDEO tracker.")

            if (
                self._detector is None
                and vision is not None
                and options_base is not None
                and os.path.isfile(TASK_HAND_PATH)
            ):
                try:
                    options = vision.HandLandmarkerOptions(
                        base_options=options_base(model_asset_path=TASK_HAND_PATH),
                        running_mode=video_mode,
                        num_hands=2,
                        min_hand_detection_confidence=0.5,
                    )
                    self._detector = vision.HandLandmarker.create_from_options(options)
                    self._backend_mode = "tasks_hands_video"
                except Exception:
                    logger.exception("Could not initialize Tasks Hands VIDEO tracker.")

            solutions = getattr(mp, "solutions", None)
            if self._detector is None and solutions is not None:
                if hasattr(solutions, "holistic"):
                    try:
                        self._detector = solutions.holistic.Holistic(
                            static_image_mode=False,
                            min_detection_confidence=0.5,
                            min_tracking_confidence=0.5,
                        )
                        self._backend_mode = "solutions_holistic_video"
                    except Exception:
                        logger.exception("Could not initialize Solutions Holistic tracker.")
                if self._detector is None and hasattr(solutions, "hands"):
                    self._detector = solutions.hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self._backend_mode = "solutions_hands_video"

            self._mp = mp
            if self._detector is None:
                logger.warning("No compatible persistent MediaPipe tracker is available.")
                return False
            logger.info("Initialized persistent MediaPipe tracker: %s", self._backend_mode)
            return True
        except ImportError:
            logger.warning("MediaPipe is unavailable; persistent tracking cannot run.")
            return False

    def _resolve_timestamp(self, timestamp_ms: Optional[float]) -> int:
        candidate_value = (
            time.monotonic() * 1000.0
            if timestamp_ms is None
            else float(timestamp_ms)
        )
        if not np.isfinite(candidate_value):
            candidate_value = time.monotonic() * 1000.0
        candidate = max(0, int(round(candidate_value)))
        adjusted = (
            self._last_timestamp_ms is not None
            and candidate <= self._last_timestamp_ms
        )
        if adjusted:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        self.last_diagnostics = {
            "running_mode": "VIDEO",
            "backend": self._backend_mode,
            "timestamp_ms": candidate,
            "timestamp_adjusted": adjusted,
        }
        return candidate

    def process(
        self,
        frame_rgb: np.ndarray,
        timestamp_ms: Optional[float] = None,
    ) -> LandmarkResult:
        if (
            not isinstance(frame_rgb, np.ndarray)
            or frame_rgb.ndim != 3
            or frame_rgb.shape[2] != 3
            or frame_rgb.dtype != np.uint8
        ):
            raise ValueError("Expected RGB uint8 frame shaped [height, width, 3].")
        if not self._ensure_detector():
            return LandmarkResult(
                detected=False,
                extraction_error="No compatible persistent MediaPipe tracker is available.",
            )

        timestamp = self._resolve_timestamp(timestamp_ms)
        self.last_diagnostics["backend"] = self._backend_mode
        try:
            if self._backend_mode.startswith("tasks_"):
                image = self._mp.Image(
                    image_format=self._mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(frame_rgb),
                )
                results = self._detector.detect_for_video(image, timestamp)
            else:
                results = self._detector.process(frame_rgb)

            if self._backend_mode.endswith("holistic_video"):
                right_hand = _lm_to_array(results.right_hand_landmarks, 21)
                left_hand = _lm_to_array(results.left_hand_landmarks, 21)
                pose = _lm_to_array(results.pose_landmarks, 33)
                face = _lm_to_array(results.face_landmarks, 468)
                return LandmarkResult(
                    detected=any(
                        value is not None
                        for value in (right_hand, left_hand, pose, face)
                    ),
                    right_hand=right_hand,
                    left_hand=left_hand,
                    pose=pose,
                    face=face,
                    raw=results,
                )

            if self._backend_mode == "tasks_hands_video":
                hand_landmarks = results.hand_landmarks or []
                handedness_results = results.handedness or []
            else:
                hand_landmarks = results.multi_hand_landmarks or []
                handedness_results = results.multi_handedness or []
            hands = []
            right_hand = None
            left_hand = None
            for index, landmarks in enumerate(hand_landmarks):
                coords = _lm_to_array(landmarks, 21)
                handedness = "Unknown"
                if index < len(handedness_results):
                    if self._backend_mode == "tasks_hands_video":
                        categories = handedness_results[index]
                        if categories:
                            handedness = (
                                categories[0].category_name
                                or categories[0].display_name
                                or "Unknown"
                            )
                    else:
                        classifications = handedness_results[index].classification
                        if classifications:
                            handedness = classifications[0].label or "Unknown"
                hands.append({"landmarks": coords, "handedness": handedness})
                if handedness.lower() == "right":
                    right_hand = coords
                elif handedness.lower() == "left":
                    left_hand = coords
                elif right_hand is None:
                    right_hand = coords
                else:
                    left_hand = coords
            return LandmarkResult(
                detected=bool(hands),
                right_hand=right_hand,
                left_hand=left_hand,
                hands=hands,
                raw=results,
            )
        except Exception as error:
            logger.exception("Persistent MediaPipe extraction failed.")
            return LandmarkResult(
                detected=False,
                extraction_error=str(error),
            )

    def close(self) -> None:
        detector = self._detector
        self._detector = None
        self._backend_mode = None
        if detector is not None:
            try:
                detector.close()
            except Exception:
                logger.exception("Could not close persistent MediaPipe tracker.")
