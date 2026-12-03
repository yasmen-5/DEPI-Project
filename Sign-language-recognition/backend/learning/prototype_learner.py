"""
Prototype-Based One-Shot / Few-Shot Video Sign Learner and Custom Model Recognizer.

Extracts standardized frames (<=640px) and MediaPipe Holistic 75-landmark
temporal sequences (30 frames) using the same preprocessing pipeline as
training/inference, and matches test videos against saved temporal examples by
cosine similarity over ordered landmark positions without temporal averaging.

Features:
- Multi-example per class: Aggregates multiple video examples into class centroids
  while retaining individual instance representations for nearest-neighbor fallback.
- Dynamic Vocabulary Management: Add/remove classes and examples over time.
- Integrated `CustomVideoModelRecognizer`: Pluggable `RecognitionModel` compatible
  with the ESL recognition platform pipelines and top-5 candidate evaluation.
"""
from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.config.storage import PROTOTYPE_REFERENCES_PATH

from backend.media.draw_landmarks import draw_landmarks_on_frame
from backend.media.landmark_extractor import LandmarkResult, extract_landmarks
from backend.media.video_decoder import decode_video_file
from backend.registry.interface import ModelInputSpec, Prediction, RecognitionModel

logger = logging.getLogger(__name__)

DEFAULT_STORE_PATH = PROTOTYPE_REFERENCES_PATH
TARGET_FRAMES = 30
TARGET_FPS = 15
WINDOW_SECONDS = TARGET_FRAMES / TARGET_FPS
NUM_LANDMARKS = 75  # 33 pose + 21 left_hand + 21 right_hand


def _lr_to_75x3(lr: Optional[LandmarkResult]) -> np.ndarray:
    """Extract [75, 3] coordinates from a LandmarkResult."""
    arr = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    if lr is None or not getattr(lr, "detected", False):
        return arr
    if getattr(lr, "pose", None) is not None:
        p = np.asarray(lr.pose, dtype=np.float32)
        n = min(33, p.shape[0])
        arr[:n, :3] = p[:n, :3]
    if getattr(lr, "left_hand", None) is not None:
        lh = np.asarray(lr.left_hand, dtype=np.float32)
        n = min(21, lh.shape[0])
        arr[33:33 + n, :3] = lh[:n, :3]
    if getattr(lr, "right_hand", None) is not None:
        rh = np.asarray(lr.right_hand, dtype=np.float32)
        n = min(21, rh.shape[0])
        arr[54:54 + n, :3] = rh[:n, :3]
    return arr


def _normalize_sequence_75(seq: np.ndarray) -> np.ndarray:
    """
    Normalize [T, 75, 3] sequence relative to shoulder midpoint & shoulder width
    (falling back to frame center if pose shoulders are absent) while keeping
    zeroed missing landmarks at 0.
    """
    out = seq.copy()
    present = np.any(np.abs(out) > 1e-6, axis=-1, keepdims=True)  # [T, 75, 1]

    # Shoulder landmarks in MediaPipe Pose: 11 (left), 12 (right)
    l_sh = out[:, 11:12, :2]
    r_sh = out[:, 12:13, :2]
    has_shoulders = (
        np.any(np.abs(l_sh) > 1e-6, axis=-1, keepdims=True)
        & np.any(np.abs(r_sh) > 1e-6, axis=-1, keepdims=True)
    )
    center_xy = np.where(has_shoulders, 0.5 * (l_sh + r_sh), 0.5)
    span = np.where(
        has_shoulders,
        np.maximum(np.linalg.norm(l_sh - r_sh, axis=-1, keepdims=True), 0.1),
        0.5,
    )
    out[:, :, :2] = np.where(present, (out[:, :, :2] - center_xy) / span, 0.0)
    out[:, :, 2:3] = np.where(present, out[:, :, 2:3] / span, 0.0)
    return out


def _compute_embedding(norm_seq: np.ndarray) -> np.ndarray:
    """Build L2-normalized spatio-temporal embedding from [T, 75, 3]."""
    T = norm_seq.shape[0]
    flat = norm_seq.reshape(T, -1)  # [T, 225]
    vel = np.diff(flat, axis=0) if T > 1 else np.zeros_like(flat[:1])
    feat = np.concatenate(
        [
            flat.mean(axis=0),
            flat.std(axis=0),
            flat[0],
            flat[T // 2],
            flat[-1],
            np.abs(vel).mean(axis=0),
        ],
        axis=0,
    ).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-8:
        feat = feat / norm
    return feat


def sequence_to_temporal_features(sequence: np.ndarray) -> np.ndarray:
    """Flatten normalized landmarks in frame-major order without temporal averaging."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[1:] != (NUM_LANDMARKS, 3) or sequence.shape[0] < 1:
        raise ValueError(f"Expected landmark sequence shape [T, {NUM_LANDMARKS}, 3], got {sequence.shape}.")
    if not np.isfinite(sequence).all():
        raise ValueError("Landmark sequence contains non-finite values.")

    return sequence.reshape(-1).astype(np.float32)


def fit_landmark_sequence(sequence: np.ndarray, target_frames: int) -> np.ndarray:
    """Fit a stored sequence to a shorter centered window without averaging."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[1:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"Expected landmark sequence shape [T, {NUM_LANDMARKS}, 3], got {sequence.shape}.")
    if target_frames < 1:
        raise ValueError("Target frame count must be positive.")
    if sequence.shape[0] == target_frames:
        return sequence
    if sequence.shape[0] > target_frames:
        start = (sequence.shape[0] - target_frames) // 2
        return sequence[start:start + target_frames]
    indices = np.linspace(0, sequence.shape[0] - 1, target_frames).round().astype(int)
    return sequence[indices]


def _encode_preview_jpeg(rgb_frame: np.ndarray, lr: LandmarkResult, max_w: int = 320) -> str:
    h, w = rgb_frame.shape[:2]
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    bgr_drawn = draw_landmarks_on_frame(bgr, lr)
    if w > max_w:
        scale = max_w / float(w)
        bgr_drawn = cv2.resize(bgr_drawn, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr_drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def extract_video_representation(
    video_path: str,
    target_frames: int = TARGET_FRAMES,
    include_landmarks: bool = False,
) -> Dict[str, Any]:
    """Decode video, standardize resolution, extract landmarks, and compute prototype features."""
    decoded = decode_video_file(video_path)
    total = len(decoded)
    if total == 0:
        raise ValueError(f"No valid frames decoded from video {video_path}")

    timestamps = np.asarray([frame.timestamp_s for frame in decoded], dtype=np.float64)
    frame_intervals = np.diff(timestamps)
    source_interval = float(np.median(frame_intervals)) if len(frame_intervals) else 1.0 / TARGET_FPS
    duration = float(timestamps[-1] + source_interval)
    window_seconds = target_frames / TARGET_FPS
    if duration >= window_seconds:
        start_time = (duration - window_seconds) / 2.0
        target_times = start_time + np.arange(target_frames, dtype=np.float64) / TARGET_FPS
    else:
        target_times = np.linspace(timestamps[0], timestamps[-1], target_frames)
    indices = np.abs(timestamps[:, None] - target_times[None, :]).argmin(axis=0)

    sampled_rgb: List[np.ndarray] = []
    lrs: List[LandmarkResult] = []
    pose_hits, lh_hits, rh_hits = 0, 0, 0

    from backend.media.landmark_tracker import PersistentLandmarkTracker

    tracker = PersistentLandmarkTracker()
    try:
        for sample_index, idx in enumerate(indices):
            img = decoded[int(idx)].data
            h, w = img.shape[:2]
            if max(h, w) > 640:
                scale = 640.0 / max(h, w)
                img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            sampled_rgb.append(img)
            lr = tracker.process(img, timestamp_ms=float(target_times[sample_index] * 1000.0))
            lrs.append(lr)
            if lr.pose is not None:
                pose_hits += 1
            if lr.left_hand is not None:
                lh_hits += 1
            if lr.right_hand is not None:
                rh_hits += 1
    finally:
        tracker.close()

    seq_raw = np.stack([_lr_to_75x3(lr) for lr in lrs], axis=0)  # [T, 75, 3]
    seq_norm = _normalize_sequence_75(seq_raw)
    embedding = _compute_embedding(seq_norm)

    preview_idxs = np.linspace(0, len(sampled_rgb) - 1, min(4, len(sampled_rgb))).round().astype(int)
    previews = [_encode_preview_jpeg(sampled_rgb[int(i)], lrs[int(i)]) for i in preview_idxs]

    representation = {
        "total_source_frames": total,
        "sampled_frames": len(sampled_rgb),
        "landmark_stats": {
            "pose_detection_rate": round(pose_hits / max(1, len(sampled_rgb)), 3),
            "left_hand_detection_rate": round(lh_hits / max(1, len(sampled_rgb)), 3),
            "right_hand_detection_rate": round(rh_hits / max(1, len(sampled_rgb)), 3),
        },
        "embedding": embedding.tolist(),
        "sequence": seq_norm.tolist(),
        "preview_frames": [p for p in previews if p],
    }
    if include_landmarks:
        representation["landmark_window"] = lrs
    return representation


def extract_landmarks_sequence_representation(landmarks: List[Any], target_frames: int = TARGET_FRAMES) -> Dict[str, Any]:
    """Convert a sequence of LandmarkResult into normalized sequence and embedding."""
    curr = len(landmarks)
    if curr == 0:
        raise ValueError("Empty landmarks sequence")

    if curr > target_frames:
        start = (curr - target_frames) // 2
        sampled = landmarks[start:start + target_frames]
    elif curr < target_frames:
        indices = np.linspace(0, curr - 1, target_frames).round().astype(int)
        sampled = [landmarks[i] for i in indices]
    else:
        sampled = landmarks

    seq_raw = np.stack([_lr_to_75x3(lr) for lr in sampled], axis=0)
    seq_norm = _normalize_sequence_75(seq_raw)
    embedding = _compute_embedding(seq_norm)

    return {
        "sampled_frames": len(sampled),
        "embedding": embedding.tolist(),
        "sequence": seq_norm.tolist(),
    }


class PrototypeLearner:
    """
    Stores reference sign prototypes, aggregates multiple examples into class centroids,
    and performs similarity-based matching without modifying or forgetting any base weights.
    """

    def __init__(self, store_path: Path = DEFAULT_STORE_PATH):
        self.store_path = store_path
        # Schema: Dict[label, Dict[str, Any]] where each entry has:
        # { "label": str, "created_at": float, "updated_at": float,
        #   "examples": List[Dict], "centroid_embedding": List[float], "centroid_sequence": List[List[float]] }
        self._classes: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict) and "classes" in data:
                self._classes = data["classes"]
            elif isinstance(data, list):
                # Legacy flat list of references migration: group by label
                logger.info(f"[PrototypeLearner] Migrating {len(data)} legacy flat references to class structure.")
                self._classes = {}
                for ref in data:
                    label = str(ref.get("label", "")).strip()
                    if not label:
                        continue
                    if label not in self._classes:
                        self._classes[label] = {
                            "label": label,
                            "created_at": ref.get("created_at", time.time()),
                            "updated_at": ref.get("created_at", time.time()),
                            "examples": [],
                        }
                    self._classes[label]["examples"].append(ref)
                for label in self._classes:
                    self._recompute_class_centroid(label)
                self._save()
        except Exception as exc:
            logger.warning(f"[PrototypeLearner] Failed to load {self.store_path}: {exc}")

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        # We also save a flattened references list for backward compatibility
        flat_refs = []
        for c in self._classes.values():
            for ex in c.get("examples", []):
                flat_refs.append(ex)

        payload = {
            "version": "2.0.0",
            "classes": self._classes,
            "references": flat_refs,
        }
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def _recompute_class_centroid(self, label: str) -> None:
        cls_data = self._classes.get(label)
        if not cls_data or not cls_data.get("examples"):
            return

        examples = cls_data["examples"]
        embeddings = [np.array(ex["embedding"], dtype=np.float32) for ex in examples if "embedding" in ex]
        if embeddings:
            mean_emb = np.mean(embeddings, axis=0)
            norm = float(np.linalg.norm(mean_emb))
            if norm > 1e-8:
                mean_emb = mean_emb / norm
            cls_data["centroid_embedding"] = mean_emb.tolist()

        sequences = [np.array(ex["sequence"], dtype=np.float32) for ex in examples if "sequence" in ex]
        if sequences:
            mean_seq = np.mean(sequences, axis=0)
            cls_data["centroid_sequence"] = mean_seq.round(5).tolist()

        cls_data["updated_at"] = time.time()

    def get_classes(self) -> List[Dict[str, Any]]:
        """Return high-level summary of all learned classes and their examples."""
        summaries = []
        for label, cls_data in self._classes.items():
            ex_list = cls_data.get("examples", [])
            previews = []
            for ex in ex_list:
                for p in ex.get("preview_frames", []):
                    if p and len(previews) < 6:
                        previews.append(p)
            summaries.append({
                "label": label,
                "example_count": len(ex_list),
                "created_at": cls_data.get("created_at"),
                "updated_at": cls_data.get("updated_at"),
                "preview_frames": previews,
                "examples": [
                    {
                        "id": ex["id"],
                        "filename": ex.get("filename"),
                        "created_at": ex.get("created_at"),
                        "landmark_stats": ex.get("landmark_stats"),
                        "preview_frames": ex.get("preview_frames", [])[:2],
                    }
                    for ex in ex_list
                ],
            })
        summaries.sort(key=lambda s: s["label"].lower())
        return summaries

    def list_references(self) -> List[Dict[str, Any]]:
        """List flat view of all individual reference examples."""
        flat = []
        for cls_data in self._classes.values():
            for ex in cls_data.get("examples", []):
                flat.append({
                    "id": ex["id"],
                    "label": ex["label"],
                    "filename": ex.get("filename"),
                    "created_at": ex.get("created_at"),
                    "total_source_frames": ex.get("total_source_frames"),
                    "sampled_frames": ex.get("sampled_frames"),
                    "landmark_stats": ex.get("landmark_stats"),
                    "preview_frames": ex.get("preview_frames", []),
                })
        return flat

    def add_reference(self, label: str, video_path: str, filename: str = "") -> Dict[str, Any]:
        """Add a video example to a class label (creates class if new)."""
        clean_label = label.strip()
        if not clean_label:
            raise ValueError("Class label cannot be empty.")

        rep = extract_video_representation(video_path)
        ex_id = f"ref_{uuid.uuid4().hex[:10]}"
        now = time.time()

        entry = {
            "id": ex_id,
            "label": clean_label,
            "filename": filename,
            "created_at": now,
            **rep,
        }

        if clean_label not in self._classes:
            self._classes[clean_label] = {
                "label": clean_label,
                "created_at": now,
                "updated_at": now,
                "examples": [],
            }

        self._classes[clean_label]["examples"].append(entry)
        self._recompute_class_centroid(clean_label)
        self._save()

        return {
            "id": ex_id,
            "label": clean_label,
            "filename": filename,
            "created_at": now,
            "example_count_in_class": len(self._classes[clean_label]["examples"]),
            "landmark_stats": rep["landmark_stats"],
            "preview_frames": rep["preview_frames"],
        }

    def add_training_reference(
        self,
        sample_id: str,
        label: str,
        filename: str,
        embedding: np.ndarray,
        sequence: np.ndarray,
        created_at: Optional[float] = None,
    ) -> None:
        """Index saved training features for continuous recognition."""
        clean_label = label.strip()
        if not sample_id or not clean_label:
            raise ValueError("A sample ID and sign label are required.")
        expected_embedding_size = 6 * NUM_LANDMARKS * 3
        if embedding.shape != (expected_embedding_size,):
            raise ValueError(f"Expected a {expected_embedding_size}-value video embedding.")
        if sequence.shape != (TARGET_FRAMES, NUM_LANDMARKS, 3):
            raise ValueError(
                f"Expected a {TARGET_FRAMES}x{NUM_LANDMARKS}x3 landmark sequence."
            )
        if not np.isfinite(embedding).all() or not np.isfinite(sequence).all():
            raise ValueError("Training example features must contain only finite values.")

        reference_id = f"sample_{sample_id}"
        normalized_embedding = embedding.astype(np.float32)
        normalized_sequence = sequence.astype(np.float32)
        existing_reference = next(
            (
                example
                for class_data in self._classes.values()
                for example in class_data.get("examples", [])
                if example.get("id") == reference_id
            ),
            None,
        )
        if (
            existing_reference is not None
            and existing_reference.get("label") == clean_label
            and np.array_equal(
                np.asarray(existing_reference.get("embedding"), dtype=np.float32),
                normalized_embedding,
            )
            and np.array_equal(
                np.asarray(existing_reference.get("sequence"), dtype=np.float32),
                normalized_sequence,
            )
        ):
            return

        for existing_label, class_data in list(self._classes.items()):
            previous_size = len(class_data.get("examples", []))
            class_data["examples"] = [
                example
                for example in class_data.get("examples", [])
                if example.get("id") != reference_id
            ]
            if not class_data["examples"]:
                del self._classes[existing_label]
            elif len(class_data["examples"]) != previous_size:
                self._recompute_class_centroid(existing_label)

        timestamp = created_at or time.time()
        class_data = self._classes.setdefault(
            clean_label,
            {
                "label": clean_label,
                "created_at": timestamp,
                "updated_at": timestamp,
                "examples": [],
            },
        )
        class_data["examples"].append({
            "id": reference_id,
            "label": clean_label,
            "filename": filename,
            "created_at": timestamp,
            "embedding": normalized_embedding.tolist(),
            "sequence": normalized_sequence.tolist(),
            "landmark_stats": {},
            "preview_frames": [],
        })
        self._recompute_class_centroid(clean_label)
        self._save()

    def delete_reference(self, ref_id: str) -> bool:
        """Delete an individual example by its ID."""
        for label, cls_data in list(self._classes.items()):
            before = len(cls_data.get("examples", []))
            cls_data["examples"] = [ex for ex in cls_data["examples"] if ex["id"] != ref_id]
            if len(cls_data["examples"]) < before:
                if len(cls_data["examples"]) == 0:
                    del self._classes[label]
                else:
                    self._recompute_class_centroid(label)
                self._save()
                return True
        return False

    def delete_class(self, label: str) -> bool:
        """Delete an entire class and all its examples."""
        if label in self._classes:
            del self._classes[label]
            self._save()
            return True
        return False

    def _score_representation(
        self,
        test_emb: np.ndarray,
        test_seq: np.ndarray,
        classes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Compare complete ordered landmark-and-motion vectors to saved examples."""
        test_vector = sequence_to_temporal_features(test_seq)
        test_norm = max(float(np.linalg.norm(test_vector)), 1e-8)

        class_scores: List[Dict[str, Any]] = []

        for label, cls_data in (classes if classes is not None else self._classes).items():
            examples = cls_data.get("examples", [])
            if not examples:
                continue

            best_ex_sim = 0.0
            best_ex_info = None
            for ex in examples:
                ex_seq = np.asarray(ex["sequence"], dtype=np.float32)
                ex_vector = sequence_to_temporal_features(ex_seq)
                ex_norm = max(float(np.linalg.norm(ex_vector)), 1e-8)
                similarity = float(np.clip(np.dot(test_vector, ex_vector) / (test_norm * ex_norm), -1.0, 1.0))
                if similarity > best_ex_sim:
                    best_ex_sim = max(0.0, similarity)
                    best_ex_info = {"id": ex["id"], "filename": ex.get("filename")}

            final_class_score = best_ex_sim
            class_scores.append({
                "label": label,
                "confidence": round(float(final_class_score), 4),
                "centroid_score": 0.0,
                "nearest_example_score": round(float(best_ex_sim), 4),
                "nearest_example": best_ex_info,
                "example_count": len(examples),
            })

        class_scores.sort(key=lambda s: s["confidence"], reverse=True)
        for rank, s in enumerate(class_scores, 1):
            s["rank"] = rank
        return class_scores

    def match_examples(
        self,
        representation: Dict[str, Any],
        examples: List[Dict[str, Any]],
        threshold: float = 0.60,
    ) -> Dict[str, Any]:
        """Match a video representation against saved labeled examples."""
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for example in examples:
            label = str(example["label"])
            grouped.setdefault(label, []).append(example)

        classes: Dict[str, Dict[str, Any]] = {}
        for label, label_examples in grouped.items():
            embeddings = [
                np.asarray(example["embedding"], dtype=np.float32)
                for example in label_examples
            ]
            sequences = [
                np.asarray(example["sequence"], dtype=np.float32)
                for example in label_examples
            ]
            mean_embedding = np.mean(embeddings, axis=0)
            norm = float(np.linalg.norm(mean_embedding))
            if norm > 1e-8:
                mean_embedding /= norm
            classes[label] = {
                "centroid_embedding": mean_embedding.tolist(),
                "centroid_sequence": np.mean(sequences, axis=0).tolist(),
                "examples": label_examples,
            }

        if not classes:
            return {
                "matched": False,
                "threshold": threshold,
                "best_match": None,
                "scores": [],
                "top_candidates": [],
                "message": "No labeled training videos are saved yet.",
            }

        test_embedding = np.asarray(representation["embedding"], dtype=np.float32)
        test_sequence = np.asarray(representation["sequence"], dtype=np.float32)
        scores = self._score_representation(test_embedding, test_sequence, classes)
        best = scores[0] if scores else None
        return {
            "matched": bool(best and best["confidence"] >= threshold),
            "threshold": threshold,
            "best_match": best,
            "scores": scores,
            "top_candidates": [
                {"label": score["label"], "confidence": score["confidence"], "rank": score["rank"]}
                for score in scores[:5]
            ],
            "message": None if best and best["confidence"] >= threshold else "No sign matched the saved examples above the confidence threshold.",
        }

    def match_video(self, video_path: str, threshold: float = 0.60) -> Dict[str, Any]:
        """Match a test video against all stored classes."""
        rep = extract_video_representation(video_path)
        if not self._classes:
            return {
                "matched": False,
                "best_match": None,
                "scores": [],
                "top_candidates": [],
                "test_stats": rep["landmark_stats"],
                "preview_frames": rep["preview_frames"],
                "message": "No learned sign classes stored yet. Add reference videos first.",
            }

        test_emb = np.array(rep["embedding"], dtype=np.float32)
        test_seq = np.array(rep["sequence"], dtype=np.float32)
        class_scores = self._score_representation(test_emb, test_seq)

        top_candidates = [
            {"label": s["label"], "confidence": s["confidence"], "rank": s["rank"]}
            for s in class_scores[:5]
        ]
        best = class_scores[0] if class_scores else None

        return {
            "matched": bool(best and best["confidence"] >= threshold),
            "threshold": threshold,
            "best_match": best,
            "scores": class_scores,
            "top_candidates": top_candidates,
            "test_stats": rep["landmark_stats"],
            "preview_frames": rep["preview_frames"],
            "generalization_note": (
                "Multi-example prototype matching aggregates spatio-temporal Holistic landmarks "
                "into class centroids and nearest-neighbor exemplars without retraining existing base models."
            ),
        }

    def predict_from_landmarks(self, landmarks: List[Any], threshold: float = 0.60) -> Tuple[Optional[str], float, List[Dict[str, Any]]]:
        """
        Predict sign from a sliding window or sequence of LandmarkResult.
        Returns (best_label, best_confidence, top_5_candidates).
        """
        if not self._classes or not landmarks:
            return None, 0.0, []

        try:
            rep = extract_landmarks_sequence_representation(landmarks, target_frames=TARGET_FRAMES)
            test_emb = np.array(rep["embedding"], dtype=np.float32)
            test_seq = np.array(rep["sequence"], dtype=np.float32)
            scores = self._score_representation(test_emb, test_seq)
            if not scores:
                return None, 0.0, []

            top_candidates = [
                {"label": s["label"], "confidence": s["confidence"], "rank": s["rank"]}
                for s in scores[:5]
            ]
            best = scores[0]
            label = best["label"] if best["confidence"] >= threshold else None
            return label, best["confidence"], top_candidates
        except Exception as exc:
            logger.warning(f"[PrototypeLearner] Landmark inference error: {exc}")
            return None, 0.0, []


class CustomVideoModelRecognizer(RecognitionModel):
    """
    Platform RecognitionModel adapter for the independent PrototypeLearner.
    Enables custom video-learned classes to run directly inside the main
    Recognition Platform alongside existing models.
    """

    def __init__(self, learner: PrototypeLearner, config: Optional[Dict[str, Any]] = None):
        super().__init__(config or {})
        self.learner = learner
        self.threshold = float(self.config.get("threshold", 0.60))

    @property
    def model_id(self) -> str:
        return "custom_video_model"

    @property
    def input_spec(self) -> ModelInputSpec:
        return ModelInputSpec(
            input_type="landmark_window",
            min_frames=10,
            target_frames=30,
        )

    def predict(self, model_input: Any) -> Prediction:
        """Execute inference from landmark sequence or window."""
        if not isinstance(model_input, list):
            return Prediction.not_detected(self.model_id)

        # Handle list of frames vs list of LandmarkResult
        if model_input and hasattr(model_input[0], "shape"):
            # It's a list of image frames: extract landmarks
            lrs = [extract_landmarks(f) for f in model_input]
        else:
            lrs = model_input

        best_label, best_conf, top_5 = self.learner.predict_from_landmarks(lrs, threshold=self.threshold)

        if best_label is not None:
            return Prediction.detected(
                model_id=self.model_id,
                label=best_label,
                confidence=best_conf,
                top_candidates=top_5,
            )
        else:
            return Prediction.not_detected(
                model_id=self.model_id,
                top_candidates=top_5,
            )
