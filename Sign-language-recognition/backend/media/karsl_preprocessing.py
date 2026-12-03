"""KArSL-502 landmark extraction and temporal sampling."""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

POSE_IDX = (11, 12, 13, 14, 15, 16)
POSE_NUM, FACE_NUM, HAND_NUM = 6, 136, 21
FEATURE_COUNT = POSE_NUM + FACE_NUM + (2 * HAND_NUM)
FEATURE_DIM = 4
SEQUENCE_LENGTH = 50
POSE_SCALE = (11, 12)
FACE_SCALE = (474, 469)
HAND_SCALE = (2, 17)


def _distance(points: Sequence[Sequence[float]], pair: Sequence[int]) -> float:
    first, second = points[pair[0]], points[pair[1]]
    return max(float(np.hypot(first[0] - second[0], first[1] - second[1])), 1e-6)


def frame_features(raw: Dict[str, Any], face_indices: Sequence[int]) -> np.ndarray:
    """Convert one MediaPipe Tasks result to the model's normalized 184x4 layout."""
    out = np.zeros((FEATURE_COUNT, FEATURE_DIM), dtype=np.float64)

    pose_landmarks = raw["pose"]
    if pose_landmarks:
        pose = np.asarray([pose_landmarks[index] for index in POSE_IDX], dtype=np.float64)
        pose[:, :3] -= pose[0, :3]
        pose[:, :3] /= _distance(pose_landmarks, POSE_SCALE)
        out[:POSE_NUM] = pose

    face_landmarks = raw["face"]
    if face_landmarks:
        face = np.asarray(
            [[*face_landmarks[index], 1.0] for index in face_indices],
            dtype=np.float64,
        )
        face[:, :3] -= face[1, :3]
        face[:, :3] /= _distance(face_landmarks, FACE_SCALE)
        out[POSE_NUM:POSE_NUM + FACE_NUM] = face

    right_offset = POSE_NUM + FACE_NUM
    left_offset = right_offset + HAND_NUM
    for hand in raw["hands"]:
        points = hand["landmarks"]
        normalized = np.asarray([[*point, 1.0] for point in points], dtype=np.float64)
        normalized[:, :3] -= normalized[0, :3]
        normalized[:, :3] /= _distance(points, HAND_SCALE)
        offset = left_offset if hand["label"] == "Left" else right_offset
        out[offset:offset + HAND_NUM] = normalized

    return out


def tsn_sample(sequence: np.ndarray, target_len: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Evaluation-mode TSN sampling: bin centres with linear interpolation."""
    if sequence.ndim != 3 or sequence.shape[1:] != (FEATURE_COUNT, FEATURE_DIM):
        raise ValueError(
            f"Expected frame features shaped (N, {FEATURE_COUNT}, {FEATURE_DIM}), "
            f"got {sequence.shape}."
        )
    if sequence.shape[0] == 0:
        raise ValueError("Cannot sample an empty KArSL sequence.")

    ticks = np.linspace(0, sequence.shape[0], target_len + 1)
    indices = ticks[:-1] + (ticks[1:] - ticks[:-1]) / 2.0
    indices = np.clip(indices, 0, sequence.shape[0] - 1 - 1e-6)
    lower = np.floor(indices).astype(int)
    upper = np.ceil(indices).astype(int)
    alpha = (indices - lower)[:, None, None]
    return (1 - alpha) * sequence[lower] + alpha * sequence[upper]


def build_model_input(frame_feature_sequence: np.ndarray) -> np.ndarray:
    """Build the exact float32 ONNX input: (1, 50, 736)."""
    sampled = tsn_sample(frame_feature_sequence)
    return sampled.reshape(1, SEQUENCE_LENGTH, FEATURE_COUNT * FEATURE_DIM).astype(np.float32)


class KArSLFeatureExtractor:
    def __init__(self, assets_dir: Path, num_hands: int = 1):
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = __import__("mediapipe")
        self._face_indices = json.loads(
            (assets_dir / "face_idx.json").read_text(encoding="utf-8")
        )["face"]
        model_dir = assets_dir / "mediapipe"

        def options(name: str):
            return BaseOptions(model_asset_path=str(model_dir / f"{name}_landmarker.task"))

        image_mode = vision.RunningMode.IMAGE
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=options("pose"), running_mode=image_mode)
        )
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=options("face"),
                running_mode=image_mode,
                num_faces=1,
            )
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=options("hand"),
                running_mode=image_mode,
                num_hands=num_hands,
            )
        )

    def extract(self, rgb_frame: np.ndarray) -> Dict[str, Any]:
        if (
            not isinstance(rgb_frame, np.ndarray)
            or rgb_frame.ndim != 3
            or rgb_frame.shape[2] != 3
            or rgb_frame.dtype != np.uint8
        ):
            raise ValueError("KArSL expects RGB uint8 frames shaped [height, width, 3].")

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        pose_result = self.pose.detect(image)
        face_result = self.face.detect(image)
        hand_result = self.hands.detect(image)

        pose = (
            [[point.x, point.y, point.z, point.visibility] for point in pose_result.pose_landmarks[0]]
            if pose_result.pose_landmarks
            else None
        )
        face = (
            [[point.x, point.y, point.z] for point in face_result.face_landmarks[0]]
            if face_result.face_landmarks
            else None
        )
        hands = [
            {
                "label": handedness[0].category_name,
                "landmarks": [[point.x, point.y, point.z] for point in landmarks],
            }
            for handedness, landmarks in zip(hand_result.handedness, hand_result.hand_landmarks)
        ]
        return {"pose": pose, "face": face, "hands": hands}

    def features(self, raw: Dict[str, Any]) -> np.ndarray:
        return frame_features(raw, self._face_indices)

    def close(self) -> None:
        self.pose.close()
        self.face.close()
        self.hands.close()


def close_feature_extractors(extractors: List[KArSLFeatureExtractor]) -> None:
    for extractor in extractors:
        extractor.close()
