"""
Session manager — strict isolation of temporal processing state across sessions.

Ensures that different camera streams and uploaded videos have completely independent:
  - Sliding-window buffers
  - Frame counters and downsamplers
  - Processing graphs for each model
  - Temporal state and caches
"""
import time
import uuid
import logging
import threading
import math
from typing import Dict, Optional, Any

from backend.processing.graph import ProcessingGraph

logger = logging.getLogger(__name__)


class ProcessingSession:
    """Encapsulates isolated state for an active user or streaming session."""

    def __init__(self, session_id: str):
        self.session_id: str = session_id
        self.created_at: float = time.time()
        self.last_active_at: float = time.time()
        self._graphs: Dict[str, ProcessingGraph] = {}
        self._graph_configs: Dict[str, Dict[str, Any]] = {}
        self.window_overrides: Dict[str, Dict[str, Any]] = {}
        self._landmark_tracker: Optional[Any] = None
        self._landmark_tracker_lock = threading.RLock()

    def touch(self) -> None:
        """Update last active timestamp."""
        self.last_active_at = time.time()

    def get_graph(self, model_id: str, model_cfg: Dict[str, Any], model_instance: Optional[Any] = None) -> ProcessingGraph:
        """
        Get or initialize the isolated ProcessingGraph instance for a given model in this session.
        When model_instance is provided, the graph is bound to it for dynamic input-spec fitting.
        """
        self.touch()
        effective_cfg = dict(model_cfg)
        model_overrides = self.window_overrides.get(model_id)
        if model_overrides:
            win_cfg = dict(effective_cfg.get("window", {}))
            if "window_seconds" in model_overrides:
                win_cfg.pop("size", None)
            win_cfg.update(model_overrides)
            effective_cfg["window"] = win_cfg

        graph = self._graphs.get(model_id)
        if graph is None or self._graph_configs.get(model_id) != effective_cfg:
            if graph is not None:
                graph.reset()
            graph = ProcessingGraph(effective_cfg, model_instance=model_instance)
            self._graphs[model_id] = graph
            self._graph_configs[model_id] = dict(effective_cfg)
        elif model_instance is not None and graph._model_instance is None:
            # Bind model retroactively if graph was created before model was available
            graph.attach_model(model_instance)
        elif (
            model_instance is not None
            and graph._model_instance is not model_instance
        ):
            # A lazily loaded/replaced model must not inherit another model's buffer.
            graph.reset()
            graph.attach_model(model_instance)
        return graph

    def update_window_params(
        self,
        model_id: str,
        window_seconds: Optional[float] = None,
        displacement: Optional[int] = None,
        jump_on_detection: Optional[bool] = None,
        fps: Optional[int] = None,
        ignore_after_detection_frames: Optional[int] = None,
        maximum_window_seconds: Optional[float] = None,
        early_boundary_enabled: Optional[bool] = None,
    ) -> None:
        """Apply sliding window parameter updates to one model graph in this session."""
        self.touch()
        updates = {}
        if window_seconds is not None:
            updates["window_seconds"] = window_seconds
        if displacement is not None:
            updates["displacement"] = displacement
        if jump_on_detection is not None:
            updates["jump_on_detection"] = jump_on_detection
        if fps is not None:
            updates["fps"] = fps
        if ignore_after_detection_frames is not None:
            if not 0 <= ignore_after_detection_frames <= 300:
                raise ValueError(
                    "ignore_after_detection_frames must be between 0 and 300."
                )
            updates["ignore_after_detection_frames"] = int(ignore_after_detection_frames)
        if maximum_window_seconds is not None:
            if not math.isfinite(maximum_window_seconds) or maximum_window_seconds <= 0:
                raise ValueError("maximum_window_seconds must be finite and positive.")
            updates["maximum_window_seconds"] = float(maximum_window_seconds)
        if early_boundary_enabled is not None:
            updates["early_boundary_enabled"] = bool(early_boundary_enabled)

        self.window_overrides.setdefault(model_id, {}).update(updates)
        graph = self._graphs.get(model_id)
        if graph is not None:
            graph.update_window_params(**updates)

    def reset(self, preserve_transition_skip: bool = False) -> None:
        """Reset inference windows without discarding the stream's tracking state."""
        for graph in self._graphs.values():
            graph.reset(preserve_transition_skip=preserve_transition_skip)
        self.touch()

    def extract_landmarks(
        self,
        frame_rgb,
        timestamp_ms: Optional[float] = None,
    ):
        """Extract a frame with this session's persistent VIDEO-mode tracker."""
        from backend.media.landmark_tracker import PersistentLandmarkTracker

        self.touch()
        with self._landmark_tracker_lock:
            if self._landmark_tracker is None:
                self._landmark_tracker = PersistentLandmarkTracker()
            return self._landmark_tracker.process(frame_rgb, timestamp_ms)

    def landmark_tracking_diagnostics(self) -> Dict[str, Any]:
        with self._landmark_tracker_lock:
            if self._landmark_tracker is None:
                return {
                    "running_mode": "VIDEO",
                    "backend": None,
                    "timestamp_ms": None,
                    "timestamp_adjusted": False,
                }
            return dict(self._landmark_tracker.last_diagnostics)

    def cleanup(self) -> None:
        """Release session resources."""
        self.reset()
        self._graphs.clear()
        self._graph_configs.clear()
        with self._landmark_tracker_lock:
            if self._landmark_tracker is not None:
                self._landmark_tracker.close()
                self._landmark_tracker = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "last_active_at": self.last_active_at,
            "active_graphs": list(self._graphs.keys()),
        }


class SessionManager:
    """Manages active processing sessions with lifecycle and expiration handling."""

    def __init__(self, max_idle_seconds: int = 3600):
        self._sessions: Dict[str, ProcessingSession] = {}
        self.max_idle_seconds: int = max_idle_seconds

    def create_session(self) -> str:
        """Create a new isolated session and return its ID."""
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        self._sessions[session_id] = ProcessingSession(session_id)
        logger.info(f"Created session: {session_id}")
        return session_id

    def get_session(self, session_id: str) -> Optional[ProcessingSession]:
        """Retrieve an existing session by ID, or None if expired/not found."""
        session = self._sessions.get(session_id)
        if session:
            session.touch()
        return session

    def get_or_create_session(self, session_id: Optional[str]) -> ProcessingSession:
        """Retrieve existing session or create a new one if missing."""
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session
        new_id = self.create_session()
        return self._sessions[new_id]

    def terminate_session(self, session_id: str) -> bool:
        """Explicitly end and clean up a session."""
        if session_id in self._sessions:
            self._sessions[session_id].cleanup()
            del self._sessions[session_id]
            logger.info(f"Terminated session: {session_id}")
            return True
        return False

    def cleanup_expired(self) -> int:
        """Purge sessions exceeding max idle time."""
        now = time.time()
        expired_ids = [
            sid for sid, s in self._sessions.items()
            if (now - s.last_active_at) > self.max_idle_seconds
        ]
        for sid in expired_ids:
            self.terminate_session(sid)
        return len(expired_ids)

    def close_all(self) -> None:
        """Release every session during application shutdown."""
        for session in list(self._sessions.values()):
            session.cleanup()
        self._sessions.clear()
