"""
Draw MediaPipe-style landmarks onto a video frame, matching the exact
visual style burned into the training dataset:
  - Landmark dots: red  RGB (247, 8, 21)
  - Skeleton lines: white RGB (255, 255, 255)
  - Dot radius: ~6px at 640x480

This module is used by the inference API when the user enables the
"Match training overlay" toggle. It runs AFTER MediaPipe extracts
landmarks, then paints them back onto the frame before sending it
to the frontend, so the model sees pixels that look like its training data.

The toggle is OFF by default — clean video goes straight to the model.
"""
import cv2
import numpy as np
from typing import Optional

# Exact colors sampled from training data frames
DOT_COLOR_BGR = (21, 8, 247)      # OpenCV is BGR; this is red (247,8,21) in RGB
LINE_COLOR_BGR = (255, 255, 255)  # white
DOT_RADIUS = 6
LINE_THICKNESS = 2

# MediaPipe hand skeleton: pairs of landmark indices to connect
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),      # middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (5, 9), (9, 13), (13, 17),                # palm
]

# MediaPipe Pose upper-body connections (33-landmark MediaPipe Holistic layout)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),     # left eye/ear
    (0, 4), (4, 5), (5, 6), (6, 8),     # right eye/ear
    (9, 10),                            # mouth
    (11, 12),                           # shoulders
    (11, 13), (13, 15),                 # left arm
    (12, 14), (14, 16),                 # right arm
    (11, 23), (12, 24),                 # torso sides
    (23, 24),                           # hips
]
UPPER_BODY_POSE_INDICES = list(range(25))


def _to_pixel(coord, w, h):
    """Convert normalized [0,1] MediaPipe coord to pixel (x, y)."""
    return int(coord[0] * w), int(coord[1] * h)


def draw_landmarks_on_frame(
    frame_bgr: np.ndarray,
    landmark_result,
) -> np.ndarray:
    """
    Draw skeleton + dots onto a BGR frame using a LandmarkResult.
    Returns a new frame (does not modify in place).

    Args:
        frame_bgr: OpenCV BGR uint8 frame.
        landmark_result: LandmarkResult from backend.media.landmark_extractor.

    Returns:
        Frame with overlay drawn.
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    def draw_hand(landmarks_21x3):
        if landmarks_21x3 is None:
            return
        pts = [(int(landmarks_21x3[i, 0] * w), int(landmarks_21x3[i, 1] * h))
               for i in range(21)]
        for a, b in HAND_CONNECTIONS:
            if (landmarks_21x3[a, 0] > 0 or landmarks_21x3[a, 1] > 0) and (
                landmarks_21x3[b, 0] > 0 or landmarks_21x3[b, 1] > 0
            ):
                cv2.line(out, pts[a], pts[b], LINE_COLOR_BGR, LINE_THICKNESS)
        for i, pt in enumerate(pts):
            if landmarks_21x3[i, 0] > 0 or landmarks_21x3[i, 1] > 0:
                cv2.circle(out, pt, DOT_RADIUS, DOT_COLOR_BGR, -1)

    def draw_pose(landmarks_33x3):
        if landmarks_33x3 is None:
            return
        pts = [(int(landmarks_33x3[i, 0] * w), int(landmarks_33x3[i, 1] * h))
               for i in range(len(landmarks_33x3))]
        for a, b in POSE_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                if (landmarks_33x3[a, 0] > 0 or landmarks_33x3[a, 1] > 0) and (
                    landmarks_33x3[b, 0] > 0 or landmarks_33x3[b, 1] > 0
                ):
                    cv2.line(out, pts[a], pts[b], LINE_COLOR_BGR, LINE_THICKNESS)
        for i in UPPER_BODY_POSE_INDICES:
            if i < len(pts) and (landmarks_33x3[i, 0] > 0 or landmarks_33x3[i, 1] > 0):
                cv2.circle(out, pts[i], DOT_RADIUS, DOT_COLOR_BGR, -1)

    if landmark_result is not None:
        draw_hand(getattr(landmark_result, "right_hand", None))
        draw_hand(getattr(landmark_result, "left_hand", None))
        draw_pose(getattr(landmark_result, "pose", None))

    return out
