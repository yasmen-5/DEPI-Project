"""
Video decoder — converts encoded video files and raw bytes into ordered RGB frames.

Preserves:
- Sequential frame ordering
- Frame indices (zero-based)
- Accurate presentation timestamps (in seconds)
- Cleanup of temporary files created during bytes decoding
"""
import os
import tempfile
import logging
import json
import math
import subprocess
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class DecodedFrame:
    """Represents a single decoded video frame with index and timestamp."""
    __slots__ = ("index", "timestamp_s", "data", "sequence_boundary")

    def __init__(
        self,
        index: int,
        timestamp_s: float,
        data: np.ndarray,
        sequence_boundary: bool = False,
    ):
        self.index = index
        self.timestamp_s = timestamp_s
        self.data = data  # RGB uint8 array [H, W, 3]
        self.sequence_boundary = bool(sequence_boundary)

    def __repr__(self) -> str:
        return f"DecodedFrame(index={self.index}, timestamp_s={self.timestamp_s:.3f}, shape={self.data.shape})"


def resize_rgb_max_dimension(frame: np.ndarray, max_dimension: int = 640) -> np.ndarray:
    """Resize an RGB frame without changing its aspect ratio."""
    if max_dimension < 1:
        raise ValueError(f"max_dimension must be positive, got {max_dimension}")
    height, width = frame.shape[:2]
    largest_dimension = max(height, width)
    if largest_dimension <= max_dimension:
        return frame

    import cv2

    scale = max_dimension / float(largest_dimension)
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def read_sequence_boundary_metadata(video_path: str) -> dict:
    """Read explicit sign-sequence boundaries written by the composer."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return {"boundaries_seconds": [], "freeze_duration": None}

    try:
        result = subprocess.run(
            [
                get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-f",
                "ffmetadata",
                "-",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"boundaries_seconds": [], "freeze_duration": None}
    if result.returncode != 0:
        return {"boundaries_seconds": [], "freeze_duration": None}

    metadata: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        metadata[key.strip().casefold()] = value.strip()

    boundaries: List[float] = []
    raw_boundaries = metadata.get("sign_sequence_boundaries")
    if raw_boundaries:
        try:
            parsed = json.loads(raw_boundaries)
            if isinstance(parsed, list):
                boundaries = [
                    float(value)
                    for value in parsed
                    if isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ]
        except (json.JSONDecodeError, TypeError, ValueError):
            boundaries = []

    freeze_duration = None
    raw_freeze = metadata.get("sign_freeze_duration")
    if raw_freeze:
        try:
            candidate = float(raw_freeze)
            if math.isfinite(candidate) and candidate >= 0.0:
                freeze_duration = candidate
        except (TypeError, ValueError):
            freeze_duration = None

    return {
        "boundaries_seconds": boundaries,
        "freeze_duration": freeze_duration,
    }


def decode_video_file(
    video_path: str,
    max_dimension: Optional[int] = None,
    sequence_boundaries: Optional[List[float]] = None,
) -> List[DecodedFrame]:
    """
    Decode all frames from a video file path into RGB numpy arrays.

    Args:
        video_path: Absolute or relative path to a video file.

    Returns:
        List of DecodedFrame in chronological order.

    Raises:
        FileNotFoundError: If the video path does not exist.
        ValueError: If the video format is unsupported or contains zero valid frames.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    try:
        import cv2
    except ImportError:
        raise RuntimeError("OpenCV (cv2) is required for video decoding: pip install opencv-python")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file or unsupported format: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0

    frames: List[DecodedFrame] = []
    frame_idx = 0
    if sequence_boundaries is None:
        boundary_metadata = read_sequence_boundary_metadata(video_path)
        sequence_boundaries = boundary_metadata["boundaries_seconds"]
    remaining_boundaries = sorted(set(float(value) for value in sequence_boundaries or []))

    try:
        while True:
            ret, bgr_frame = cap.read()
            if not ret or bgr_frame is None:
                break

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            if max_dimension is not None:
                rgb_frame = resize_rgb_max_dimension(rgb_frame, max_dimension)
            timestamp_s = frame_idx / fps

            sequence_boundary = False
            timestamp_s = frame_idx / fps
            if remaining_boundaries:
                boundary = remaining_boundaries[0]
                if timestamp_s + 1e-6 >= boundary:
                    sequence_boundary = True
                    remaining_boundaries.pop(0)

            frames.append(DecodedFrame(
                index=frame_idx,
                timestamp_s=float(timestamp_s),
                data=rgb_frame,
                sequence_boundary=sequence_boundary,
            ))
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Video file contains no readable frames: {video_path}")

    logger.debug(f"Decoded {len(frames)} frames from {video_path} (source FPS: {fps:.2f})")
    return frames


def decode_video_bytes(video_bytes: bytes, file_suffix: str = ".mp4") -> List[DecodedFrame]:
    """
    Decode video bytes into ordered RGB frames using a temporary file.
    Guarantees cleanup of temporary storage even on decoding errors.

    Args:
        video_bytes: Raw binary video stream.
        file_suffix: Suffix for temporary file (e.g. .mp4, .webm, .avi).

    Returns:
        List of DecodedFrame in chronological order.
    """
    if not video_bytes:
        raise ValueError("Cannot decode empty video bytes.")

    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as tmp_file:
            tmp_file.write(video_bytes)
            temp_path = tmp_file.name

        return decode_video_file(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as err:
                logger.warning(f"Failed to remove temporary video file {temp_path}: {err}")
