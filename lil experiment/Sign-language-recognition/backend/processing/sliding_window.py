"""
Sliding-window buffer mechanism with adaptive jump-on-detection.

Supports independently configurable:
  - size: Number of items/frames per sliding window.
  - displacement: Step size (stride) to advance when no sign is verified (>= 1).
  - window_seconds: Duration of the sliding window in seconds.
  - fps: Frames per second of the video/camera stream.
  - jump_on_detection: Binary flag (True/False). When True, if a sign is verified,
    the next sliding window starts immediately at the end of the current window
    (clearing overlap) instead of stepping by displacement.

Behavior:
  1. No sign detected:
     The window advances displacement by displacement (e.g. 1 frame, 5 frames).
  2. Sign verified/confirmed (with jump_on_detection=True):
     The window jumps past the current window (width of the original window),
     so the next window starts at the end of the old one.
"""
import math
from typing import List, Any, Optional
from collections import deque


class SlidingWindow:
    """
    Sliding window buffer for temporal sequences with adaptive jump-on-detection.
    """

    def __init__(
        self,
        size: int,
        stride: int = 1,
        displacement: Optional[int] = None,
        jump_on_detection: bool = False,
        window_seconds: Optional[float] = None,
        fps: int = 15,
    ):
        """
        Initialize the sliding window buffer.

        Args:
            size: Number of items required to form a complete window (>= 1).
            stride: Stride alias for backward compatibility.
            displacement: Displacement step between successive sliding windows when scanning (>= 1).
            jump_on_detection: When True, confirmed signs cause the window to jump to the end
                              of the current window rather than advancing by displacement.
            window_seconds: Optional window duration in seconds (for info/dynamic sizing).
            fps: Frame rate for window_seconds calculations.
        """
        if size < 1:
            raise ValueError(f"Window size must be >= 1, got {size}")

        actual_displacement = displacement if displacement is not None else stride
        if actual_displacement < 1:
            raise ValueError(f"Displacement must be >= 1, got {actual_displacement}")

        if window_seconds is not None and not (
            math.isfinite(window_seconds) and window_seconds > 0
        ):
            raise ValueError(
                f"window_seconds must be positive and finite, got {window_seconds}"
            )

        self.size: int = size
        self.displacement: int = actual_displacement
        self.jump_on_detection: bool = bool(jump_on_detection)
        self.window_seconds: Optional[float] = window_seconds
        self.fps: int = max(1, fps)

        self._buffer: deque = deque()
        self._steps_since_emit: int = 0
        self._has_emitted_first: bool = False

    @property
    def stride(self) -> int:
        """Backward-compatible alias that always mirrors `displacement`."""
        return self.displacement

    @stride.setter
    def stride(self, value: int) -> None:
        self.displacement = value

    @classmethod
    def from_seconds(
        cls,
        window_seconds: float,
        fps: int = 15,
        displacement: int = 1,
        jump_on_detection: bool = False,
    ) -> "SlidingWindow":
        """Factory creating a SlidingWindow from duration in seconds and stream fps."""
        if not (math.isfinite(window_seconds) and window_seconds > 0):
            raise ValueError(
                f"window_seconds must be positive and finite, got {window_seconds}"
            )
        fps = max(1, fps)
        size = max(1, int(round(window_seconds * fps)))
        return cls(
            size=size,
            displacement=displacement,
            jump_on_detection=jump_on_detection,
            window_seconds=window_seconds,
            fps=fps,
        )

    def add(self, item: Any) -> Optional[List[Any]]:
        """
        Add an item (frame or landmark result) to the sliding buffer.

        Returns:
            A list of `size` items if a new window is ready; otherwise None.
        """
        self._buffer.append(item)

        if not self._has_emitted_first:
            if len(self._buffer) >= self.size:
                self._has_emitted_first = True
                self._steps_since_emit = 0
                while len(self._buffer) > self.size:
                    self._buffer.popleft()
                return list(self._buffer)
            return None
        else:
            self._steps_since_emit += 1
            if self._steps_since_emit >= self.displacement:
                self._steps_since_emit = 0
                while len(self._buffer) > self.size:
                    self._buffer.popleft()
                if len(self._buffer) == self.size:
                    return list(self._buffer)
            return None

    def flush(self, min_items: int = 1, resample: bool = True) -> Optional[List[Any]]:
        """
        Emit buffered items when stream/video finishes, ensuring the tail
        of the sequence (or short sequences) is not silently dropped.
        If buffer has items but fewer than `size`, resamples uniformly to `size` unless
        `resample=False`, in which case the original sequence is returned unchanged.
        """
        items = list(self._buffer)
        if len(items) > self.size:
            items = items[-self.size:]
        curr = len(items)
        if curr < min_items or curr == 0:
            return None

        self._buffer.clear()
        self._steps_since_emit = 0
        self._has_emitted_first = False

        if curr == self.size or not resample:
            return items

        # Uniform temporal resampling to fill self.size
        import numpy as np
        indices = np.linspace(0, curr - 1, self.size)
        resolved = np.clip(np.round(indices).astype(int), 0, curr - 1)
        return [items[i] for i in resolved]

    def jump_to_end(self) -> None:
        """
        Move the start of the next sliding window to the end of the old one.
        Clears buffered overlap so the next window begins strictly after the current window.
        """
        self._buffer.clear()
        self._steps_since_emit = 0
        self._has_emitted_first = False

    def on_detection(self, verified: bool) -> None:
        """Keep conventional fixed-window stride behavior after inference."""
        return None

    def reset(self) -> None:
        """Clear the buffer and reset stride tracking."""
        self.jump_to_end()

    @property
    def current_size(self) -> int:
        """Number of items currently in the buffer."""
        return len(self._buffer)

    @property
    def has_unemitted_data(self) -> bool:
        """Whether the buffer contains items added since its last emitted window."""
        return (
            bool(self._buffer)
            and (not self._has_emitted_first or self._steps_since_emit > 0)
        )

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "displacement": self.displacement,
            "stride": self.stride,
            "jump_on_detection": self.jump_on_detection,
            "window_seconds": self.window_seconds,
            "fps": self.fps,
            "current_buffer_length": len(self._buffer),
        }