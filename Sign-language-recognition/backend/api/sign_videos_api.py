"""Word-first lookup for the platform's bundled sign-video datasets.

Three responsibilities:

1. ``POST /resolve``   - map words / sign IDs to a source clip.
2. ``GET  /playback``  - serve any corpus clip as browser-safe H.264/MP4 (cached).
3. ``POST /compose``   - stitch several clips into one seekable video, with a frozen
                         pause between signs and exact sign-boundary timestamps.

Design notes
------------
* The clip index is built once, under a lock, and refreshed cheaply when the dataset
  folders change (checked at most every ``INDEX_RECHECK_SECONDS``).
* Matching is precise: a folder name matches the whole class (all its clips), while a
  filename alias matches only the clips that carry that filename. Sign aliases never
  feed back into the shared alias maps, so results do not depend on ``signs.json``
  ordering.
* Transcoding is de-duplicated per clip, parallel across clips, bounded by a slot
  limit, and uses unique temp files plus atomic replace (safe with several workers).
* Composition renders from the cached H.264 intermediates, because MP4 containers
  expose an exact frame count; every clip is forced to an exact number of frames, so
  the boundary timestamps are computed, not estimated.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, TypedDict
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/sign-videos", tags=["Sign videos"])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_DATASET_ROOTS: Tuple[Tuple[str, Path], ...] = (
    ("videos", PROJECT_ROOT / "data" / "videos"),
    (
        "rebirth",
        PROJECT_ROOT / "data" / "raw" / "dataset - rebirth" / "dataset - rebirth",
    ),
)
KARSL_ASSET_ROOT = PROJECT_ROOT / "data" / "karsl502" / "assets"
VIDEO_EXTENSIONS = {".mp4", ".webm"}
TRANSCODE_CACHE_DIR = Path(tempfile.gettempdir()) / "esl-platform-sign-video-cache"

# ---- limits -----------------------------------------------------------------
INDEX_RECHECK_SECONDS = 30.0
MAX_FREEZE_SECONDS = 5.0
MAX_COMPOSITION_SECONDS = 900.0
MAX_CLIP_URL_LENGTH = 2048
MAX_CACHE_BYTES = 2 * 1024 ** 3
STALE_TEMP_FILE_SECONDS = 3600.0
PRUNE_INTERVAL_SECONDS = 600.0
TRANSCODE_SLOTS = max(1, min(4, (os.cpu_count() or 2) // 2))
COMPOSE_SLOTS = 2
TRANSCODE_WAIT_SECONDS = 120.0
COMPOSE_WAIT_SECONDS = 30.0
_MAX_INLINE_COMMAND_CHARS = 20000  # Windows CreateProcess limit is ~32k
_CACHE_VERSION = "libx264-ffmpeg-v1"
PLAYBACK_SUFFIX = ".h264.mp4"
BOUNDARY_HEADER = "X-Sign-Sequence-Boundaries"
FREEZE_HEADER = "X-Sign-Sequence-Freeze-Duration"

_transcode_slots = threading.BoundedSemaphore(TRANSCODE_SLOTS)
_compose_slots = threading.BoundedSemaphore(COMPOSE_SLOTS)
_key_locks: Dict[str, List[Any]] = {}
_key_locks_guard = threading.Lock()
_prune_lock = threading.Lock()
_last_prune = 0.0
_probe_cache: Dict[Tuple[str, int, int], "_ClipProbe"] = {}
_probe_cache_lock = threading.Lock()


# ---- request / response models ---------------------------------------------
class ResolveItem(BaseModel):
    term: str = Field(min_length=1, max_length=160)
    sign_id: Optional[int] = Field(default=None, ge=0)


class ResolveRequest(BaseModel):
    items: List[ResolveItem] = Field(min_length=1, max_length=500)
    # True -> always return the first candidate in a stable order (reproducible).
    deterministic: bool = False


class ResolvedClip(BaseModel):
    term: str
    clip_url: str
    dataset: str
    class_name: str
    transliteration: str
    filename: str
    sign_id: Optional[int] = None  # echo of the requested sign_id (kept for compatibility)
    resolved_sign_id: Optional[int] = None  # sign the chosen clip actually belongs to, if known


class ResolveResponse(BaseModel):
    results: List[Optional[ResolvedClip]]


class ComposeRequest(BaseModel):
    clip_urls: List[str] = Field(min_length=1, max_length=200)
    freeze_duration: float = Field(default=0.5, ge=0.0, le=MAX_FREEZE_SECONDS)

    @field_validator("freeze_duration")
    @classmethod
    def validate_freeze_duration(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("freeze_duration must be finite and non-negative.")
        return float(value)

    @field_validator("clip_urls")
    @classmethod
    def validate_clip_urls(cls, value: List[str]) -> List[str]:
        if any(len(url) > MAX_CLIP_URL_LENGTH for url in value):
            raise ValueError(f"clip URLs must be at most {MAX_CLIP_URL_LENGTH} characters.")
        return value


@dataclass(frozen=True)
class Clip:
    dataset: str
    class_name: str
    transliteration: str
    filename: str
    url: str
    sign_id: Optional[int] = None


class VideoIndex(TypedDict):
    groups: Dict[str, List[Clip]]
    # Class level only: normalized folder name -> {itself}. Kept for compatibility.
    aliases_to_groups: Dict[str, Set[str]]
    # Clip level: normalized filename alias -> clips carrying that filename.
    stem_clips: Dict[str, List[Clip]]
    sign_clips: Dict[int, List[Clip]]
    sign_ids_by_alias: Dict[str, Set[int]]


# ---- text normalization -----------------------------------------------------
_ARABIC_FOLDING = str.maketrans(
    {
        "\u0623": "\u0627",  # alef with hamza above
        "\u0625": "\u0627",  # alef with hamza below
        "\u0622": "\u0627",  # alef with madda
        "\u0671": "\u0627",  # alef wasla
        "\u0649": "\u064a",  # alef maqsura -> ya
        "\u0629": "\u0647",  # ta marbuta -> ha
        "\u0640": None,      # tatweel
    }
)


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = "".join(
        character
        for character in value
        if not (
            "\u064b" <= character <= "\u065f"
            or character == "\u0670"
            or unicodedata.category(character) == "Cf"  # zero-width / bidi marks
        )
    )
    value = value.translate(_ARABIC_FOLDING)
    value = value.replace("_", " ").replace("-", " ")
    return " ".join(value.split()).casefold()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _url_for(dataset: str, relative_path: Path) -> str:
    browser_path = f"{relative_path.as_posix()}{PLAYBACK_SUFFIX}"
    return (
        f"{router.prefix}/playback/{dataset}/"
        f"{quote(browser_path, safe='/')}"
    )


def _stem_aliases(stem: str) -> Tuple[str, Set[str]]:
    """Return (display transliteration, normalized alias keys) for a filename stem.

    ``hello_03`` -> "hello". Digits glued to a word (``covid19``) are kept as part of
    the full-stem alias instead of being destroyed, while the stripped form is still
    registered so ``hello03``-style indices keep matching ``hello``.
    """
    legacy = re.sub(r"[_\-\s]*\d+$", "", stem)
    separated = re.sub(r"[_\-\s]+\d+$", "", stem)
    transliteration = " ".join(legacy.replace("_", " ").split())
    keys = {_normalize(variant) for variant in (legacy, separated, stem) if variant}
    keys = {key for key in keys if key and not key.isdigit()}
    return transliteration, keys


# ---- index building ---------------------------------------------------------
def _build_video_index() -> VideoIndex:
    groups: Dict[str, List[Clip]] = {}
    aliases_to_groups: Dict[str, Set[str]] = {}
    stem_clips: Dict[str, List[Clip]] = {}
    # (relative path, size) -> [path, digest-or-None]; digests are computed lazily,
    # only when a second file with the same relative path and size shows up.
    seen_relative_files: Dict[Tuple[str, int], List[List[Any]]] = {}

    for dataset, dataset_root in VIDEO_DATASET_ROOTS:
        if not dataset_root.is_dir():
            logger.warning("Sign-video dataset directory is unavailable: %s", dataset_root)
            continue
        for class_dir in sorted(dataset_root.iterdir(), key=lambda path: path.name.casefold()):
            if not class_dir.is_dir():
                continue
            group_key = _normalize(class_dir.name)
            if not group_key:
                continue
            group_assets = groups.setdefault(group_key, [])
            aliases_to_groups.setdefault(group_key, set()).add(group_key)

            for path in sorted(class_dir.rglob("*"), key=lambda item: item.as_posix().casefold()):
                try:
                    if not path.is_file() or path.suffix.casefold() not in VIDEO_EXTENSIONS:
                        continue
                    size = path.stat().st_size
                    relative_path = path.relative_to(dataset_root)
                    entries = seen_relative_files.setdefault(
                        (relative_path.as_posix().casefold(), size), []
                    )
                    digest: Optional[str] = None
                    if entries:
                        digest = _file_digest(path)
                        duplicate = False
                        for entry in entries:
                            if entry[1] is None:
                                entry[1] = _file_digest(entry[0])
                            if entry[1] == digest:
                                duplicate = True
                                break
                        if duplicate:
                            continue
                    entries.append([path, digest])
                except OSError as error:
                    logger.warning("Skipping unreadable sign-video file %s: %s", path, error)
                    continue

                transliteration, alias_keys = _stem_aliases(path.stem)
                clip = Clip(
                    dataset=dataset,
                    class_name=class_dir.name,
                    transliteration=transliteration,
                    filename=path.name,
                    url=_url_for(dataset, relative_path),
                )
                group_assets.append(clip)
                for alias_key in alias_keys:
                    stem_clips.setdefault(alias_key, []).append(clip)

    sign_clips: Dict[int, List[Clip]] = {}
    sign_ids_by_alias: Dict[str, Set[int]] = {}

    for sign in _load_signs():
        try:
            sign_id = int(sign["id"])
        except (KeyError, TypeError, ValueError):
            logger.warning("Skipping sign entry without a valid id: %r", sign)
            continue
        raw_aliases = sign.get("aliases") or []
        if isinstance(raw_aliases, str):
            raw_aliases = [raw_aliases]
        aliases = [
            value
            for value in (sign.get("ar"), sign.get("label"), sign.get("en"), *raw_aliases)
            if isinstance(value, str) and value.strip()
        ]
        alias_keys = {_normalize(alias) for alias in aliases}
        alias_keys.discard("")

        # Candidates come only from the folder/filename maps built above, never from
        # other signs, so the outcome is independent of the order of signs.json.
        candidates: Dict[str, Clip] = {}
        for alias_key in alias_keys:
            for group_key in aliases_to_groups.get(alias_key, ()):
                for clip in groups.get(group_key, ()):
                    candidates[clip.url] = clip
            for clip in stem_clips.get(alias_key, ()):
                candidates[clip.url] = clip

        clip_path = KARSL_ASSET_ROOT / "clips" / f"{sign_id + 1:04d}.mp4"
        if clip_path.is_file():
            karsl_clip = Clip(
                dataset="KArSL-502",
                class_name=str(sign.get("ar") or sign.get("label") or sign_id),
                transliteration=str(sign.get("en") or ""),
                filename=clip_path.name,
                url=_url_for("karsl502", Path("clips") / clip_path.name),
                sign_id=sign_id,
            )
            candidates[karsl_clip.url] = karsl_clip
        if candidates:
            sign_clips[sign_id] = sorted(candidates.values(), key=lambda clip: clip.url)

        for alias_key in alias_keys:
            sign_ids_by_alias.setdefault(alias_key, set()).add(sign_id)

    return {
        "groups": groups,
        "aliases_to_groups": aliases_to_groups,
        "stem_clips": stem_clips,
        "sign_clips": sign_clips,
        "sign_ids_by_alias": sign_ids_by_alias,
    }


def _load_signs() -> List[dict]:
    """Read signs.json; a missing or malformed file degrades to folder-only matching."""
    signs_path = KARSL_ASSET_ROOT / "signs.json"
    try:
        data = json.loads(signs_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        logger.warning("signs.json not found at %s; using folder-based matching only.", signs_path)
        return []
    except (OSError, ValueError) as error:
        logger.error("signs.json at %s is unreadable (%s); using folder-based matching only.", signs_path, error)
        return []
    if isinstance(data, dict):
        data = data.get("signs", [])
    if not isinstance(data, list):
        logger.error("signs.json at %s has an unexpected structure.", signs_path)
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def _dataset_signature() -> Tuple[Any, ...]:
    """Cheap fingerprint of the dataset folders (top level + class folders + signs.json)."""

    def mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    parts: List[Any] = []
    for dataset, root in VIDEO_DATASET_ROOTS:
        entries: List[Any] = []
        if root.is_dir():
            try:
                for child in sorted(root.iterdir(), key=lambda item: item.name):
                    if child.is_dir():
                        entries.append((child.name, mtime(child)))
            except OSError:
                pass
        parts.append((dataset, mtime(root), tuple(entries)))
    parts.append(("signs", mtime(KARSL_ASSET_ROOT / "signs.json")))
    parts.append(("karsl-clips", mtime(KARSL_ASSET_ROOT / "clips")))
    return tuple(parts)


_index_lock = threading.Lock()
_index_state: Dict[str, Any] = {"index": None, "signature": None, "checked_at": 0.0}


def _get_video_index() -> VideoIndex:
    """Return the clip index, building it once (under a lock) and refreshing on change."""
    index = _index_state["index"]
    if index is not None and time.monotonic() - _index_state["checked_at"] < INDEX_RECHECK_SECONDS:
        return index
    with _index_lock:
        index = _index_state["index"]
        now = time.monotonic()
        if index is not None and now - _index_state["checked_at"] < INDEX_RECHECK_SECONDS:
            return index
        signature = _dataset_signature()
        if index is None or signature != _index_state["signature"]:
            try:
                index = _build_video_index()
            except Exception as error:  # noqa: BLE001 - keep serving the old index if any
                logger.exception("Building the sign-video index failed.")
                if _index_state["index"] is None:
                    raise HTTPException(
                        status_code=503,
                        detail="The sign-video index could not be built.",
                    ) from error
                index = _index_state["index"]
            else:
                _index_state["index"] = index
                _index_state["signature"] = signature
        _index_state["checked_at"] = now
        return index


def _clear_video_index_cache() -> None:
    with _index_lock:
        _index_state.update(index=None, signature=None, checked_at=0.0)


# Compatibility with the former functools.lru_cache-decorated function.
_get_video_index.cache_clear = _clear_video_index_cache  # type: ignore[attr-defined]


def warm_video_index() -> None:
    """Build the index eagerly (call from an app startup hook to avoid a slow first request)."""
    _get_video_index()


# ---- resolving ---------------------------------------------------------------
def resolve_clip(
    term: str,
    sign_id: Optional[int] = None,
    *,
    exclude_urls: Optional[Set[str]] = None,
    deterministic: bool = False,
) -> Optional[dict]:
    """Choose one source clip for a word and/or sign ID.

    * If ``sign_id`` is given and that sign has clips, only that sign's clips are used.
      Otherwise the term decides.
    * A term matches whole folders (class names) and individual filename aliases.
    * ``exclude_urls`` are avoided when any alternative exists.
    * Selection is random unless ``deterministic`` is set (then: first in URL order).
    """
    index = _get_video_index()
    alias_key = _normalize(term)
    candidates: Dict[str, Tuple[Clip, Optional[int]]] = {}

    def add(clip: Clip, owner_sign: Optional[int]) -> None:
        existing = candidates.get(clip.url)
        if existing is None or (existing[1] is None and owner_sign is not None):
            candidates[clip.url] = (clip, owner_sign)

    sign_clips = index["sign_clips"]
    if sign_id is not None and sign_id in sign_clips:
        for clip in sign_clips[sign_id]:
            add(clip, sign_id)
    elif alias_key:
        groups = index["groups"]
        for group_key in index["aliases_to_groups"].get(alias_key, ()):
            for clip in groups.get(group_key, ()):
                add(clip, None)
        for clip in index["stem_clips"].get(alias_key, ()):
            add(clip, None)
        for resolved_sign_id in index["sign_ids_by_alias"].get(alias_key, ()):
            for clip in sign_clips.get(resolved_sign_id, ()):
                add(clip, resolved_sign_id)

    if not candidates:
        return None

    ordered = sorted(candidates.values(), key=lambda item: item[0].url)
    pool = ordered
    if exclude_urls:
        fresh = [item for item in ordered if item[0].url not in exclude_urls]
        pool = fresh or ordered
    chosen, owner_sign = pool[0] if deterministic else random.choice(pool)
    return {
        "term": term,
        "clip_url": chosen.url,
        "dataset": chosen.dataset,
        "class_name": chosen.class_name,
        "transliteration": chosen.transliteration,
        "filename": chosen.filename,
        "sign_id": sign_id,
        "resolved_sign_id": owner_sign if owner_sign is not None else chosen.sign_id,
    }


@router.post("/resolve", response_model=ResolveResponse)
def resolve_sign_videos(payload: ResolveRequest) -> dict:
    """Choose one source clip per requested word or sign ID.

    Within one request, repeated words get different clips whenever alternatives exist.
    """
    used: Set[str] = set()
    results: List[Optional[dict]] = []
    for item in payload.items:
        resolved = resolve_clip(
            item.term,
            sign_id=item.sign_id,
            exclude_urls=used,
            deterministic=payload.deterministic,
        )
        if resolved is not None:
            used.add(resolved["clip_url"])
        results.append(resolved)
    return {"results": results}


# ---- path safety -------------------------------------------------------------
def _source_path_for(dataset: str, relative_path: str) -> Path:
    roots = dict(VIDEO_DATASET_ROOTS)
    if dataset == "karsl502":
        root = KARSL_ASSET_ROOT
    elif dataset in roots:
        root = roots[dataset]
    else:
        raise HTTPException(status_code=404, detail="Sign-video dataset was not found.")

    try:
        source = (root / relative_path).resolve()
        source.relative_to(root.resolve())
        valid = source.suffix.casefold() in VIDEO_EXTENSIONS and source.is_file()
    except (ValueError, OSError) as error:  # traversal, NUL bytes, unreadable paths
        raise HTTPException(status_code=404, detail="Sign-video clip was not found.") from error
    if not valid:
        raise HTTPException(status_code=404, detail="Sign-video clip was not found.")
    return source


def _source_from_playback_url(clip_url: str) -> Path:
    parsed = urlsplit(clip_url)
    if parsed.scheme or parsed.netloc:
        raise HTTPException(status_code=400, detail="Only local sign-video clips can be composed.")

    route_prefix = f"{router.prefix}/playback/"
    if not parsed.path.startswith(route_prefix):
        raise HTTPException(status_code=400, detail="The sign-video URL is not supported.")

    dataset, separator, encoded_relative_path = parsed.path[len(route_prefix):].partition("/")
    if not separator or not encoded_relative_path.casefold().endswith(PLAYBACK_SUFFIX):
        raise HTTPException(status_code=400, detail="The sign-video URL is not supported.")
    source_relative_path = unquote(encoded_relative_path[:-len(PLAYBACK_SUFFIX)])
    return _source_path_for(dataset, source_relative_path)


# ---- ffmpeg helpers ----------------------------------------------------------
def _ffmpeg_exe(purpose: str = "browser-compatible sign clips") -> str:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"FFmpeg is required to prepare {purpose}.",
        ) from error
    return get_ffmpeg_exe()


def _run_ffmpeg(
    command: List[str],
    *,
    timeout: float,
    timeout_detail: str,
    missing_detail: str,
) -> "subprocess.CompletedProcess[str]":
    try:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=missing_detail) from error
    except subprocess.TimeoutExpired as error:
        raise HTTPException(status_code=504, detail=timeout_detail) from error


def _unlink_quietly(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        logger.debug("Could not remove %s: %s", path, error)


@contextmanager
def _slot(semaphore: threading.BoundedSemaphore, timeout: float, status: int, detail: str) -> Iterator[None]:
    if not semaphore.acquire(timeout=timeout):
        raise HTTPException(status_code=status, detail=detail)
    try:
        yield
    finally:
        semaphore.release()


@contextmanager
def _keyed_lock(key: str) -> Iterator[None]:
    """One lock per cache key, so unrelated clips convert in parallel."""
    with _key_locks_guard:
        entry = _key_locks.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _key_locks_guard:
            entry[1] -= 1
            if entry[1] <= 0:
                _key_locks.pop(key, None)


def _cache_hit(path: Path) -> bool:
    try:
        if path.is_file() and path.stat().st_size:
            os.utime(path, None)  # keep recently used files for LRU pruning
            return True
    except OSError:
        pass
    return False


def _prune_cache() -> None:
    """Remove orphaned temp files and trim the cache to MAX_CACHE_BYTES (oldest first)."""
    global _last_prune
    now = time.time()
    with _prune_lock:
        if now - _last_prune < PRUNE_INTERVAL_SECONDS:
            return
        _last_prune = now
    try:
        cached: List[Tuple[float, int, Path]] = []
        for path in TRANSCODE_CACHE_DIR.iterdir():
            if not path.is_file():
                continue
            stat = path.stat()
            transient = (
                ".partial" in path.name
                or path.name.startswith("composition-")
                or path.name.endswith(".ffscript.txt")
            )
            if transient:
                if now - stat.st_mtime > STALE_TEMP_FILE_SECONDS:
                    _unlink_quietly(path)
                continue
            cached.append((stat.st_mtime, stat.st_size, path))
        total = sum(size for _, size, _ in cached)
        for _, size, path in sorted(cached):
            if total <= MAX_CACHE_BYTES:
                break
            _unlink_quietly(path)
            total -= size
    except OSError as error:
        logger.debug("Sign-video cache pruning skipped: %s", error)


# ---- transcoding for playback --------------------------------------------------
def _transcode_clip(source: Path) -> Path:
    ffmpeg = _ffmpeg_exe()
    source_stat = source.stat()
    cache_key = hashlib.sha256(
        f"{_CACHE_VERSION}:{source.resolve()}:{source_stat.st_size}:{source_stat.st_mtime_ns}".encode(
            "utf-8"
        )
    ).hexdigest()
    cached_path = TRANSCODE_CACHE_DIR / f"{cache_key}.mp4"
    if _cache_hit(cached_path):
        return cached_path

    with _keyed_lock(cache_key):
        if _cache_hit(cached_path):  # another request finished it while we waited
            return cached_path

        TRANSCODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Unique temp name: concurrent workers/processes can never clobber each other.
        temporary_path = TRANSCODE_CACHE_DIR / f"{cache_key}.{uuid4().hex}.partial.mp4"
        try:
            with _slot(
                _transcode_slots,
                TRANSCODE_WAIT_SECONDS,
                503,
                "The sign-video converter is busy; please retry shortly.",
            ):
                result = _run_ffmpeg(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-nostdin",
                        "-y",
                        "-i",
                        str(source),
                        "-map",
                        "0:v:0",
                        "-map_metadata",
                        "-1",
                        "-map_chapters",
                        "-1",
                        "-an",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-f",
                        "mp4",
                        str(temporary_path),
                    ],
                    timeout=180,
                    timeout_detail="Converting this sign clip took too long.",
                    missing_detail="The FFmpeg executable for sign-video playback is unavailable.",
                )
            if result.returncode != 0:
                logger.error("Sign-video conversion failed for %s: %s", source, result.stderr.strip()[-2000:])
                raise HTTPException(
                    status_code=415,
                    detail="The selected sign clip could not be converted for browser playback.",
                )
            if not temporary_path.is_file() or not temporary_path.stat().st_size:
                raise HTTPException(
                    status_code=415,
                    detail="The selected sign clip could not be converted for browser playback.",
                )
            os.replace(temporary_path, cached_path)  # atomic, also across workers
        finally:
            _unlink_quietly(temporary_path)  # no-op after a successful replace
    _prune_cache()
    return cached_path


# ---- composition -------------------------------------------------------------
@dataclass(frozen=True)
class _ClipProbe:
    fps: float
    frames: int


@dataclass(frozen=True)
class CompositionResult:
    path: Path
    boundaries: List[float]
    freeze_duration: float
    fps: float
    duration: float


def _probe_clip(source: Path) -> _ClipProbe:
    """Frame rate and exact frame count of a (transcoded, MP4) clip. Cached per file state."""
    try:
        import cv2
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="OpenCV is required to preserve source timing while composing sign clips.",
        ) from error

    stat = source.stat()
    cache_key = (str(source), stat.st_size, stat.st_mtime_ns)
    with _probe_cache_lock:
        cached = _probe_cache.get(cache_key)
    if cached is not None:
        return cached

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise HTTPException(
                status_code=415,
                detail="A selected sign clip could not be inspected for composition.",
            )
        frame_rate = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if not math.isfinite(frame_rate) or not 1.0 <= frame_rate <= 120.0:
        raise HTTPException(
            status_code=415,
            detail="A selected sign clip has an unsupported frame rate.",
        )
    if frame_count <= 0:
        raise HTTPException(
            status_code=415,
            detail="A selected sign clip has no readable frames.",
        )
    probe = _ClipProbe(fps=frame_rate, frames=frame_count)
    with _probe_cache_lock:
        if len(_probe_cache) > 2048:
            _probe_cache.clear()
        _probe_cache[cache_key] = probe
    return probe


def _plan_composition(
    probes: List[_ClipProbe],
    output_fps: float,
    freeze_duration: float,
) -> Tuple[List[int], int, List[float], float]:
    """Exact frame plan: (frames per clip, freeze frames, start time of each next sign, total seconds).

    Every clip is forced to exactly ``clip_frames[i]`` frames and every pause to exactly
    ``freeze_frames`` frames, so boundary times are computed rather than estimated.
    """
    clip_frames = [
        max(1, int(round(probe.frames * output_fps / probe.fps))) for probe in probes
    ]
    freeze_frames = int(round(freeze_duration * output_fps)) if freeze_duration > 0 else 0
    boundaries: List[float] = []
    cumulative_frames = 0
    for index, frames in enumerate(clip_frames):
        cumulative_frames += frames
        if index < len(clip_frames) - 1:
            cumulative_frames += freeze_frames
            boundaries.append(round(cumulative_frames / output_fps, 6))
    total_frames = sum(clip_frames) + freeze_frames * max(0, len(clip_frames) - 1)
    return clip_frames, freeze_frames, boundaries, total_frames / output_fps


def _composition_frame_rate(sources: List[Path]) -> float:
    return min(_probe_clip(source).fps for source in sources)


def _compose_boundary_times(
    sources: List[Path],
    output_fps: float,
    freeze_duration: float,
) -> List[float]:
    probes = [_probe_clip(source) for source in sources]
    return _plan_composition(probes, output_fps, freeze_duration)[2]


def _render_composition(
    sources: List[Path],
    freeze_duration: float = 0.5,
) -> CompositionResult:
    ffmpeg = _ffmpeg_exe("a continuous sign video")
    probes = [_probe_clip(source) for source in sources]
    output_fps = min(probe.fps for probe in probes)
    clip_frames, freeze_frames, boundaries, total_duration = _plan_composition(
        probes, output_fps, freeze_duration
    )
    if total_duration > MAX_COMPOSITION_SECONDS:
        raise HTTPException(
            status_code=413,
            detail=(
                "The requested sign sequence is too long "
                f"(limit {MAX_COMPOSITION_SECONDS:g} seconds)."
            ),
        )
    actual_freeze = freeze_frames / output_fps

    filters: List[str] = []
    for index, frames in enumerate(clip_frames):
        # fps -> pad 2 clones -> trim: the clip ends up with EXACTLY `frames` frames.
        clip_filter = (
            f"[{index}:v:0]scale=640:480:force_original_aspect_ratio=decrease,"
            f"pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={output_fps:.6f},"
            f"format=yuv420p,setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop=2,trim=end_frame={frames},setpts=PTS-STARTPTS"
        )
        if freeze_frames > 0 and index < len(clip_frames) - 1:
            clip_filter += f",tpad=stop_mode=clone:stop={freeze_frames}"
        filters.append(f"{clip_filter}[v{index}]")
    joined = "".join(f"[v{index}]" for index in range(len(sources)))
    filters.append(f"{joined}concat=n={len(sources)}:v=1:a=0[outv]")
    filter_graph = ";".join(filters)

    TRANSCODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TRANSCODE_CACHE_DIR / f"composition-{uuid4().hex}.mp4"
    script_path: Optional[Path] = None

    def build_command(graph_args: List[str]) -> List[str]:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
        for source in sources:
            command.extend(["-i", str(source)])
        command.extend(graph_args)
        command.extend(
            [
                "-map",
                "[outv]",
                "-an",
                "-metadata",
                f"sign_sequence_boundaries={json.dumps(boundaries, separators=(',', ':'))}",
                "-metadata",
                f"sign_freeze_duration={actual_freeze:.6f}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart+use_metadata_tags",
                "-f",
                "mp4",
                str(output_path),
            ]
        )
        return command

    try:
        command = build_command(["-filter_complex", filter_graph])
        if sum(len(part) + 1 for part in command) > _MAX_INLINE_COMMAND_CHARS:
            # Very long sequences would overflow the OS command-line limit.
            script_path = TRANSCODE_CACHE_DIR / f"composition-{uuid4().hex}.ffscript.txt"
            script_path.write_text(filter_graph, encoding="utf-8")
            command = build_command(["-filter_complex_script", str(script_path)])

        with _slot(
            _compose_slots,
            COMPOSE_WAIT_SECONDS,
            429,
            "Too many sign videos are being created; please retry shortly.",
        ):
            result = _run_ffmpeg(
                command,
                timeout=600,
                timeout_detail="Creating the continuous sign video took too long.",
                missing_detail="The FFmpeg executable for sign-video composition is unavailable.",
            )
        if result.returncode != 0:
            logger.error("Sign-video composition failed: %s", result.stderr.strip()[-2000:])
            raise HTTPException(
                status_code=415,
                detail="The selected sign clips could not be combined into one video.",
            )
        if not output_path.is_file() or not output_path.stat().st_size:
            raise HTTPException(status_code=500, detail="The continuous sign video was empty.")
    except BaseException:
        _unlink_quietly(output_path)  # never leak a partial composition
        raise
    finally:
        _unlink_quietly(script_path)

    return CompositionResult(
        path=output_path,
        boundaries=boundaries,
        freeze_duration=actual_freeze,
        fps=output_fps,
        duration=total_duration,
    )


def _compose_video(
    sources: List[Path],
    freeze_duration: float = 0.5,
) -> Path:
    return _render_composition(sources, freeze_duration).path


# ---- routes ------------------------------------------------------------------
@router.get("/playback/{dataset}/{relative_path:path}")
def playback_sign_video(dataset: str, relative_path: str) -> FileResponse:
    """Transcode corpus clips to browser-compatible H.264/MP4 for playback."""
    if not relative_path.casefold().endswith(PLAYBACK_SUFFIX):
        raise HTTPException(status_code=404, detail="Sign-video clip was not found.")
    source_relative_path = relative_path[:-len(PLAYBACK_SUFFIX)]
    source = _source_path_for(dataset, source_relative_path)
    converted = _transcode_clip(source)
    return FileResponse(
        converted,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/compose")
def compose_sign_video(payload: ComposeRequest) -> FileResponse:
    """Render selected local sign clips into one seekable H.264/MP4 video."""
    sources = [_source_from_playback_url(clip_url) for clip_url in payload.clip_urls]

    # Convert each distinct clip once, in parallel (bounded by the transcode slots).
    unique_sources = list(dict.fromkeys(sources))
    workers = max(1, min(len(unique_sources), TRANSCODE_SLOTS))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        converted_by_source = dict(zip(unique_sources, executor.map(_transcode_clip, unique_sources)))
    converted_sources = [converted_by_source[source] for source in sources]

    result = _render_composition(converted_sources, freeze_duration=payload.freeze_duration)
    return FileResponse(
        result.path,
        media_type="video/mp4",
        filename="sign-sequence.mp4",
        background=BackgroundTask(_unlink_quietly, result.path),
        headers={
            BOUNDARY_HEADER: json.dumps(result.boundaries, separators=(",", ":")),
            FREEZE_HEADER: f"{result.freeze_duration:.6f}",
            # Without this a cross-origin browser cannot read the custom headers.
            "Access-Control-Expose-Headers": f"{BOUNDARY_HEADER}, {FREEZE_HEADER}",
        },
    )