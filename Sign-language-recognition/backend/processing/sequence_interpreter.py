"""
Backend Sequence Interpreter & Prediction Forwarder.

Receives verified recognition predictions (class label, confidence, model_id,
timestamp) in temporal order, deduplicates repeated detections within a
configurable debounce window, builds an ordered gloss/Arabic sentence per
session, and optionally forwards events to a configured downstream backend
interpretation/language service with graceful failure handling.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def _finite_float(value: Any, default: float) -> float:
    """float(value), or `default` for missing/invalid/non-finite input."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _non_negative_float(name: str, value: Any) -> float:
    """Strict config parser: negatives clamp to 0, invalid/non-finite raise."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return max(0.0, number)


def _validate_backend_url(url: Optional[str]) -> Optional[str]:
    """Allow only absolute http(s) URLs; urlopen would also accept file:// and ftp://."""
    if url is None:
        return None
    url = url.strip()
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("backend_url must be an absolute http:// or https:// URL.")
    return url


@dataclass
class SequenceToken:
    label: str
    confidence: float
    model_id: str
    timestamp: float


@dataclass
class SessionSequenceState:
    tokens: List[SequenceToken] = field(default_factory=list)
    last_label: Optional[str] = None
    last_model_id: Optional[str] = None
    last_time: float = 0.0

    def to_text(self) -> str:
        out = ""
        previous: Optional[str] = None
        for tok in self.tokens:
            # Single characters (fingerspelling) join each other; a separator is
            # needed whenever either neighbour is a whole word.
            needs_space = (
                previous is not None
                and not out.endswith(" ")
                and (len(tok.label) > 1 or len(previous) > 1)
            )
            out += (" " if needs_space else "") + tok.label
            previous = tok.label
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tokens": [
                {
                    "label": t.label,
                    "confidence": round(t.confidence, 4),
                    "model_id": t.model_id,
                    "timestamp": t.timestamp,
                }
                for t in self.tokens
            ],
            "text": self.to_text(),
            "count": len(self.tokens),
        }


class SequenceInterpreter:
    """Per-session sequence accumulator and downstream backend forwarder."""

    # Forwards waiting for the background worker; beyond this they are dropped.
    MAX_PENDING_FORWARDS = 20

    def __init__(
        self,
        debounce_seconds: float = 1.5,
        min_confidence: float = 0.0,
        backend_url: Optional[str] = None,
        max_tokens: int = 200,
        max_sessions: int = 1000,
        forward_async: bool = True,
    ):
        self.debounce_seconds = _non_negative_float("debounce_seconds", debounce_seconds)
        self.min_confidence = _non_negative_float("min_confidence", min_confidence)
        if backend_url:
            self.backend_url = _validate_backend_url(backend_url)
        else:
            try:
                self.backend_url = _validate_backend_url(
                    os.environ.get("SEQUENCE_BACKEND_URL", "")
                )
            except ValueError:
                logger.warning(
                    "[SequenceInterpreter] Ignoring invalid SEQUENCE_BACKEND_URL."
                )
                self.backend_url = None
        self.max_tokens = max(1, int(max_tokens))
        self.max_sessions = max(1, int(max_sessions))
        self.forward_async = bool(forward_async)
        self._sessions: "OrderedDict[str, SessionSequenceState]" = OrderedDict()
        self._sessions_lock = threading.RLock()
        self._forward_lock = threading.Lock()
        self._pending_forwards = 0
        self._executor: Optional[ThreadPoolExecutor] = None
        self.enabled: bool = True

    def configure(
        self,
        enabled: Optional[bool] = None,
        debounce_seconds: Optional[float] = None,
        min_confidence: Optional[float] = None,
        backend_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Validate everything first so a bad value changes nothing.
        new_debounce = (
            _non_negative_float("debounce_seconds", debounce_seconds)
            if debounce_seconds is not None
            else None
        )
        new_min_confidence = (
            _non_negative_float("min_confidence", min_confidence)
            if min_confidence is not None
            else None
        )
        new_backend_url = (
            _validate_backend_url(backend_url) if backend_url is not None else None
        )
        if enabled is not None:
            self.enabled = bool(enabled)
        if new_debounce is not None:
            self.debounce_seconds = new_debounce
        if new_min_confidence is not None:
            self.min_confidence = new_min_confidence
        if backend_url is not None:
            self.backend_url = new_backend_url
        return self.get_config()

    def get_config(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "debounce_seconds": self.debounce_seconds,
            "min_confidence": self.min_confidence,
            "backend_url": self.backend_url,
        }

    def _state_for(self, session_id: str) -> SessionSequenceState:
        """Get or create a session, evicting the least recently used when over the cap."""
        with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionSequenceState()
                self._sessions[session_id] = state
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return state

    def reset(self, session_id: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    def reset_duplicate_guard(
        self,
        session_id: str,
        model_id: Optional[str] = None,
        label: Optional[str] = None,
    ) -> None:
        """Allow a new occurrence without clearing the accumulated sign sequence."""
        state = self._sessions.get(session_id)
        if state is None:
            return
        if model_id is not None and state.last_model_id != model_id:
            return
        if label is not None and state.last_label != label:
            return
        state.last_label = None
        state.last_model_id = None
        state.last_time = 0.0

    def get_sequence(self, session_id: str) -> Dict[str, Any]:
        state = self._sessions.get(session_id)
        return state.to_dict() if state else {"tokens": [], "text": "", "count": 0}

    def ingest(
        self,
        session_id: str,
        pred: Dict[str, Any],
        manual_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Ingest a prediction; explicit user selections bypass automatic gates."""
        state = self._state_for(session_id)
        if not self.enabled and not manual_confirmed:
            return {"accepted": False, "reason": "disabled", **state.to_dict()}

        status = pred.get("status")
        label = pred.get("label")
        conf = _finite_float(pred.get("confidence"), 0.0)
        model_id = str(pred.get("model_id") or "unknown")
        ts = _finite_float(pred.get("timestamp"), 0.0) or time.time()

        if status != "DETECTED" or not label or label == "No signs detected in video":
            return {"accepted": False, "reason": "not_detected", **state.to_dict()}
        if not isinstance(label, str):
            label = str(label)

        if not manual_confirmed and conf < self.min_confidence:
            return {"accepted": False, "reason": "below_min_confidence", **state.to_dict()}

        # Deduplicate consecutive identical signs within debounce window.
        # abs(): a timestamp that jumps backwards must not be debounced forever.
        if (
            not manual_confirmed
            and state.last_label == label
            and abs(ts - state.last_time) < self.debounce_seconds
        ):
            return {"accepted": False, "reason": "duplicate_debounced", **state.to_dict()}

        token = SequenceToken(label=label, confidence=conf, model_id=model_id, timestamp=ts)
        state.tokens.append(token)
        if len(state.tokens) > self.max_tokens:
            state.tokens = state.tokens[-self.max_tokens:]
        state.last_label = label
        state.last_model_id = model_id
        state.last_time = ts

        forwarded = False
        forward_queued = False
        forward_error: Optional[str] = None
        backend_url = self.backend_url
        if backend_url:
            payload = self._build_payload(session_id, token, state)
            if self.forward_async:
                # Never block the caller (often the ASGI event loop) on network I/O.
                forward_queued = self._enqueue_forward(backend_url, payload)
                if not forward_queued:
                    forward_error = "forward queue full"
            else:
                forwarded, forward_error = self._post(backend_url, payload)

        return {
            "accepted": True,
            "forwarded": forwarded,
            "forward_queued": forward_queued,
            "forward_error": forward_error,
            **state.to_dict(),
        }

    def _build_payload(
        self,
        session_id: str,
        token: SequenceToken,
        state: SessionSequenceState,
    ) -> bytes:
        return json.dumps({
            "session_id": session_id,
            "label": token.label,
            "confidence": token.confidence,
            "model_id": token.model_id,
            "timestamp": token.timestamp,
            "sequence": [t.label for t in state.tokens],
            "text": state.to_text(),
        }).encode("utf-8")

    def _post(self, url: str, payload: bytes) -> tuple[bool, Optional[str]]:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return 200 <= resp.status < 300, None
        except Exception as exc:
            logger.warning(f"[SequenceInterpreter] Downstream forward failed: {exc}")
            return False, str(exc)

    def _forward_downstream(
        self,
        session_id: str,
        token: SequenceToken,
        state: SessionSequenceState,
    ) -> tuple[bool, Optional[str]]:
        """Synchronous forward (kept for callers that need the result immediately)."""
        return self._post(self.backend_url, self._build_payload(session_id, token, state))

    def _enqueue_forward(self, url: str, payload: bytes) -> bool:
        with self._forward_lock:
            if self._pending_forwards >= self.MAX_PENDING_FORWARDS:
                logger.warning("[SequenceInterpreter] Forward queue full; dropping event.")
                return False
            self._pending_forwards += 1
            if self._executor is None:
                # One worker keeps events in order.
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="sequence-forward"
                )
            executor = self._executor
        executor.submit(self._forward_worker, url, payload)
        return True

    def _forward_worker(self, url: str, payload: bytes) -> None:
        try:
            self._post(url, payload)
        finally:
            with self._forward_lock:
                self._pending_forwards -= 1

    def close(self) -> None:
        """Release the background forwarding thread."""
        with self._forward_lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False)