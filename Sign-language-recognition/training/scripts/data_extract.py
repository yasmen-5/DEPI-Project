"""
Extract videos from the nested dataset folder structure.

Structure:
    <dataset_root>/<class_name>/<video>.mp4

For each video:
  - Checks it is a valid, non-empty .mp4 file.
  - Copies it to: <output_root>/<class_name>/<video>.mp4
  - Logs skipped / corrupt files to extract_videos.log

Usage:
    python extract_videos.py
    python extract_videos.py --src "C:/path/to/dataset" --dst "C:/path/to/output"
"""

import os
import shutil
import logging
import argparse
from pathlib import Path

# ── config ────────────────────────────────────────────────────────────────────
DEFAULT_SRC = (Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "dataset - rebirth" / "dataset - rebirth")
DEFAULT_DST = (Path(__file__).resolve().parent.parent.parent / "data" / "videos")
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    filename="extract_videos.log",
    filemode="w",
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger().addHandler(console)
log = logging.getLogger(__name__)


def is_valid_video(path: Path) -> bool:
    """Basic check: file exists, extension is .mp4, size > 0."""
    return path.is_file() and path.suffix.lower() == ".mp4" and path.stat().st_size > 0


def extract(src_root: Path, dst_root: Path) -> None:
    copied = skipped = 0

    for class_dir in sorted(src_root.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        out_dir = dst_root / class_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for video in sorted(class_dir.glob("*.mp4")):
            if not is_valid_video(video):
                log.warning("SKIP (invalid/empty): %s", video)
                skipped += 1
                continue

            dst_file = out_dir / video.name
            shutil.copy2(video, dst_file)
            log.info("OK  %s -> %s", video.name, class_name)
            copied += 1

    log.info("\nDone. Copied: %d  |  Skipped: %d", copied, skipped)


def main():
    parser = argparse.ArgumentParser(description="Extract dataset videos.")
    parser.add_argument("--src", default=DEFAULT_SRC, help="Source dataset root")
    parser.add_argument("--dst", default=DEFAULT_DST, help="Destination root")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        log.error("Source not found: %s", src)
        return



if __name__ == "__main__":
    main()