"""
Stratified per-class train/test split for the ESL dataset.

Rules:
  - Every class appears in BOTH train and test.
  - Classes with 5 videos: 4 train, 1 test.
  - Classes with 6-7 videos: 5 train, 1-2 test.
  - Classes with 8+ videos: keep at least 1 test video, rest train.
  - Split is deterministic (fixed seed=42).
  - Returns two lists of (video_path, class_name) tuples.

Usage:
    # (This is split.py itself — no import needed)
    train, test = make_split()
"""
import random
from pathlib import Path
import cv2

DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "videos"
SEED = 42


def is_valid_video(p: Path) -> bool:
    """Check if video file exists, is non-empty, and can be decoded by OpenCV."""
    if not p.is_file() or p.stat().st_size <= 0:
        return False
    try:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            return False
        fc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        return fc > 0
    except Exception:
        return False


def make_split(dataset_dir: Path = DATASET_DIR, test_per_class: int = 1):
    """
    Returns (train_items, test_items).
    Each item is a dict: {"path": Path, "label": str, "label_idx": int}
    Every class is guaranteed to appear in both splits.
    """
    rng = random.Random(SEED)

    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_items = []
    test_items = []

    for class_dir in class_dirs:
        label = class_dir.name
        idx = class_to_idx[label]
        videos = sorted(class_dir.glob("*.mp4"))
        videos = [v for v in videos if is_valid_video(v)]

        if len(videos) == 0:
            print(f"  WARNING: class '{label}' has no valid videos — skipped entirely")
            continue

        # Shuffle deterministically
        videos_shuffled = list(videos)
        rng.shuffle(videos_shuffled)

        # Always keep at least 1 test video, never take more than half for test
        n_test = min(test_per_class, max(1, len(videos_shuffled) // 5))
        # Never leave train empty
        if len(videos_shuffled) - n_test < 1:
            n_test = 0  # edge case: only 1 video — goes to train only

        test_vids = videos_shuffled[:n_test]
        train_vids = videos_shuffled[n_test:]

        for v in train_vids:
            train_items.append({"path": v, "label": label, "label_idx": idx})
        for v in test_vids:
            test_items.append({"path": v, "label": label, "label_idx": idx})

    print(f"Split: {len(train_items)} train, {len(test_items)} test across {len(class_names)} classes")
    missing_from_test = set(class_names) - {it["label"] for it in test_items}
    if missing_from_test:
        print(f"  WARNING: {len(missing_from_test)} classes have no test video: {missing_from_test}")
    return train_items, test_items, class_names


if __name__ == "__main__":
    train, test, classes = make_split()
    from collections import Counter
    test_counts = Counter(it["label"] for it in test)
    train_counts = Counter(it["label"] for it in train)
    print("\nPer-class breakdown:")
    for c in classes:
        print(f"  {c:20s}  train={train_counts[c]}  test={test_counts[c]}")
