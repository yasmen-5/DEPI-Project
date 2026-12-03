"""
Stateless, single-frame MediaPipe landmark extraction.

Extracts full-body landmarks (hands, pose, face) from RGB frames. It prefers
MediaPipe Tasks Holistic in IMAGE mode, then falls back to Tasks Hands and
legacy Solutions modes.

Persistent live streams use `PersistentLandmarkTracker` from
`backend.media.landmark_tracker` instead of this IMAGE-mode helper.

Supports:
  - MediaPipe Tasks HolisticLandmarker (IMAGE mode)
  - MediaPipe Tasks HandLandmarker
  - MediaPipe Solutions Holistic or Hands

LandmarkResult exposes:
  - right_hand : np.ndarray [21, 3] or None
  - left_hand  : np.ndarray [21, 3] or None
  - pose       : np.ndarray [33, 3] or None
  - face       : np.ndarray [468, 3] or None
  - detected   : bool — True if at least one body part detected
  - hands      : List[Dict] — backward-compat list derived from right_hand/left_hand
  - raw        : Any — raw MediaPipe result object

Coordinates are image-normalized x/y/z values. This helper processes each frame
independently; it does not preserve tracking state or accept video timestamps.
"""
import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_HOLISTIC_PATH = os.path.join(CURRENT_DIR, "holistic_landmarker.task")
TASK_HAND_PATH = os.path.join(CURRENT_DIR, "hand_landmarker.task")

_detector = None
_backend_mode = None  # "tasks_holistic" | "tasks_hands" | "solutions_holistic" | "solutions_hands" | None


class LandmarkResult:
    """Holds structured full-body landmark data for a single frame."""

    __slots__ = (
        "detected",
        "right_hand",
        "left_hand",
        "pose",
        "face",
        "hands",
        "raw",
        "extraction_error",
    )

    def __init__(
        self,
        detected: bool,
        right_hand: Optional[np.ndarray] = None,
        left_hand: Optional[np.ndarray] = None,
        pose: Optional[np.ndarray] = None,
        face: Optional[np.ndarray] = None,
        hands: Optional[List[Dict[str, Any]]] = None,
        raw: Any = None,
        extraction_error: Optional[str] = None,
    ):
        self.detected: bool = detected
        self.right_hand: Optional[np.ndarray] = right_hand   # [21, 3] or None
        self.left_hand: Optional[np.ndarray] = left_hand     # [21, 3] or None
        self.pose: Optional[np.ndarray] = pose               # [33, 3] or None
        self.face: Optional[np.ndarray] = face               # [468, 3] or None
        self.raw: Any = raw
        self.extraction_error = extraction_error

        # Backward-compat: build `hands` list from right_hand / left_hand or accept hands
        if hands is not None:
            self.hands = list(hands)
            if self.right_hand is None:
                for h in self.hands:
                    if h.get("handedness", "").lower() == "right" and "landmarks" in h:
                        self.right_hand = h["landmarks"]
                        break
            if self.left_hand is None:
                for h in self.hands:
                    if h.get("handedness", "").lower() == "left" and "landmarks" in h:
                        self.left_hand = h["landmarks"]
                        break
        else:
            self.hands: List[Dict[str, Any]] = []
            if right_hand is not None:
                self.hands.append({"landmarks": right_hand, "handedness": "Right"})
            if left_hand is not None:
                self.hands.append({"landmarks": left_hand, "handedness": "Left"})

    def filter(self, required: Optional[List[str]]) -> "LandmarkResult":
        """
        Filter this LandmarkResult so only the required parts are kept.
        If required is None or 'all' in required, returns self.
        Supported keywords: 'hands', 'pose', 'face', 'right_hand', 'left_hand'.
        If required is empty list [], returns an empty non-detected LandmarkResult.
        """
        if required is None or "all" in required:
            return self
        if not required:
            return LandmarkResult(
                detected=False,
                raw=self.raw,
                extraction_error=self.extraction_error,
            )

        req_set = set(p.lower() for p in required)
        keep_right = "right_hand" in req_set or "hands" in req_set
        keep_left = "left_hand" in req_set or "hands" in req_set
        keep_pose = "pose" in req_set
        keep_face = "face" in req_set

        rh = self.right_hand if keep_right else None
        lh = self.left_hand if keep_left else None
        p = self.pose if keep_pose else None
        f = self.face if keep_face else None

        det = any(x is not None for x in (rh, lh, p, f))
        hands_list = []
        if keep_right and self.right_hand is not None:
            hands_list.append({"landmarks": self.right_hand, "handedness": "Right"})
        if keep_left and self.left_hand is not None:
            hands_list.append({"landmarks": self.left_hand, "handedness": "Left"})

        return LandmarkResult(
            detected=det,
            right_hand=rh,
            left_hand=lh,
            pose=p,
            face=f,
            hands=hands_list,
            raw=self.raw,
            extraction_error=self.extraction_error,
        )

    def to_dict(self) -> dict:
        return {
            "detected": self.detected,
            "hands": [
                {
                    "handedness": h.get("handedness", "Unknown"),
                    "landmarks": h["landmarks"].tolist()
                    if isinstance(h.get("landmarks"), np.ndarray)
                    else h.get("landmarks"),
                }
                for h in self.hands
            ],
            "pose": self.pose.tolist() if self.pose is not None else None,
            "face": self.face.tolist() if self.face is not None else None,
            "extraction_error": self.extraction_error,
        }

    def __repr__(self) -> str:
        return (
            f"LandmarkResult(detected={self.detected}, "
            f"right_hand={'yes' if self.right_hand is not None else 'no'}, "
            f"left_hand={'yes' if self.left_hand is not None else 'no'}, "
            f"pose={'yes' if self.pose is not None else 'no'}, "
            f"face={'yes' if self.face is not None else 'no'})"
        )


def _lm_to_array(landmark_list, expected_len: int) -> Optional[np.ndarray]:
    """Convert a MediaPipe NormalizedLandmarkList or list of landmarks to a [N, 3] float32 array."""
    if not landmark_list:
        return None
    lms = landmark_list.landmark if hasattr(landmark_list, "landmark") else landmark_list
    arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    return arr


def _initialize_detector():
    """Initialize MediaPipe Holistic or Tasks detector lazily."""
    global _detector, _backend_mode
    if _detector is not None:
        return True

    try:
        import mediapipe as mp

        # 1. MediaPipe Tasks HolisticLandmarker (Full Body: hands + pose + face)
        if hasattr(mp, "tasks") and os.path.exists(TASK_HOLISTIC_PATH):
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                base_options = mp_python.BaseOptions(model_asset_path=TASK_HOLISTIC_PATH)
                options = mp_vision.HolisticLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.IMAGE,
                )
                _detector = mp_vision.HolisticLandmarker.create_from_options(options)
                _backend_mode = "tasks_holistic"
                logger.info("MediaPipe Tasks HolisticLandmarker initialized successfully.")
                return True
            except Exception as e:
                logger.warning(f"Could not initialize MediaPipe Tasks HolisticLandmarker: {e}")

        # 2. MediaPipe Tasks HandLandmarker (Fallback hands-only)
        if hasattr(mp, "tasks") and os.path.exists(TASK_HAND_PATH):
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                base_options = mp_python.BaseOptions(model_asset_path=TASK_HAND_PATH)
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                )
                _detector = mp_vision.HandLandmarker.create_from_options(options)
                _backend_mode = "tasks_hands"
                logger.info("MediaPipe Tasks HandLandmarker initialized successfully.")
                return True
            except Exception as e:
                logger.warning(f"Could not initialize MediaPipe Tasks HandLandmarker: {e}")

        # 3. MediaPipe Solutions Holistic (legacy)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
            try:
                _detector = mp.solutions.holistic.Holistic(
                    static_image_mode=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                _backend_mode = "solutions_holistic"
                logger.info("MediaPipe Solutions Holistic initialized successfully.")
                return True
            except Exception as e:
                logger.warning(f"Could not initialize MediaPipe Solutions Holistic: {e}")

        # 4. MediaPipe Solutions Hands (legacy fallback)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                _detector = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                _backend_mode = "solutions_hands"
                logger.info("MediaPipe Solutions Hands initialized successfully.")
                return True
            except Exception as e:
                logger.warning(f"Could not initialize MediaPipe Solutions Hands: {e}")

        logger.warning("No compatible MediaPipe backend could be initialized.")
        return False

    except ImportError:
        logger.warning("MediaPipe is not installed. Landmark extraction will return detected=False.")
        return False


def extract_landmarks(frame_rgb: np.ndarray) -> LandmarkResult:
    """
    Extract holistic landmarks (hands, pose, face) from a single RGB uint8 image array.

    Args:
        frame_rgb: Numpy array [H, W, 3] of dtype uint8 in RGB format.

    Returns:
        LandmarkResult with right_hand, left_hand, pose, face arrays and backward-compat hands list.
    """
    if not _initialize_detector():
        return LandmarkResult(
            detected=False,
            extraction_error="No compatible MediaPipe detector is available.",
        )

    try:
        import mediapipe as mp

        if _backend_mode == "tasks_holistic":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = _detector.detect(mp_image)

            right_hand = _lm_to_array(results.right_hand_landmarks, 21)
            left_hand = _lm_to_array(results.left_hand_landmarks, 21)
            pose = _lm_to_array(results.pose_landmarks, 33)
            face = _lm_to_array(results.face_landmarks, 468)

            detected = any(x is not None for x in (right_hand, left_hand, pose, face))

            return LandmarkResult(
                detected=detected,
                right_hand=right_hand,
                left_hand=left_hand,
                pose=pose,
                face=face,
                raw=results,
            )

        elif _backend_mode == "tasks_hands":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            detection_result = _detector.detect(mp_image)

            if not detection_result.hand_landmarks:
                return LandmarkResult(detected=False, raw=detection_result)

            right_hand = None
            left_hand = None
            hands = []
            for idx, hand_lms in enumerate(detection_result.hand_landmarks):
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
                handedness = "Unknown"
                if detection_result.handedness and idx < len(detection_result.handedness):
                    cat_list = detection_result.handedness[idx]
                    if cat_list:
                        handedness = cat_list[0].category_name or cat_list[0].display_name or "Unknown"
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
                detected=True,
                right_hand=right_hand,
                left_hand=left_hand,
                hands=hands,
                raw=detection_result,
            )

        elif _backend_mode == "solutions_holistic":
            results = _detector.process(frame_rgb)

            right_hand = _lm_to_array(results.right_hand_landmarks, 21)
            left_hand = _lm_to_array(results.left_hand_landmarks, 21)
            pose = _lm_to_array(results.pose_landmarks, 33)
            face = _lm_to_array(results.face_landmarks, 468)

            detected = any(x is not None for x in (right_hand, left_hand, pose, face))

            return LandmarkResult(
                detected=detected,
                right_hand=right_hand,
                left_hand=left_hand,
                pose=pose,
                face=face,
                raw=results,
            )

        elif _backend_mode == "solutions_hands":
            results = _detector.process(frame_rgb)

            if not results.multi_hand_landmarks:
                return LandmarkResult(detected=False, raw=results)

            right_hand = None
            left_hand = None
            multi_handedness = results.multi_handedness or []

            for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                coords = _lm_to_array(hand_lms, 21)
                handedness = "Unknown"
                if idx < len(multi_handedness):
                    handedness = multi_handedness[idx].classification[0].label

                if handedness == "Right":
                    right_hand = coords
                else:
                    left_hand = coords

            detected = right_hand is not None or left_hand is not None
            return LandmarkResult(
                detected=detected,
                right_hand=right_hand,
                left_hand=left_hand,
                raw=results,
            )

    except Exception as e:
        logger.error(f"Error during landmark extraction: {e}")
        return LandmarkResult(detected=False, raw=None, extraction_error=str(e))

    return LandmarkResult(detected=False, raw=None)


def close_detector():
    """Release backend detector resources."""
    global _detector, _backend_mode
    if _detector is not None:
        try:
            if hasattr(_detector, "close"):
                _detector.close()
        except Exception:
            pass
        _detector = None
        _backend_mode = None
