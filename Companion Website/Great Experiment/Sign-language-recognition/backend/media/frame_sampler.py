"""
Frame sampler — modulo-based downsampling.

Preserves the existing modulo-based frame-sampling algorithm while making
its interval completely configurable.

Sampling relationship:
    actual_sampled_fps = source_fps / interval

Examples:
    - source_fps = 30, interval = 2 -> actual_sampled_fps = 15.0 fps
    - source_fps = 30, interval = 3 -> actual_sampled_fps = 10.0 fps
    - source_fps = 24, interval = 2 -> actual_sampled_fps = 12.0 fps
    - source_fps = 60, interval = 5 -> actual_sampled_fps = 12.0 fps

The default interval targets approximately 12 sampled frames per second
on typical 24-30 fps input video sources.
"""


class FrameSampler:
    """
    Modulo-based frame downsampler.
    
    Filters frame streams by retaining every `interval`-th frame.
    """

    def __init__(self, interval: int = 2):
        """
        Initialize the frame sampler.

        Args:
            interval: Keep every `interval`-th frame (1 = keep all, 2 = keep every 2nd frame, etc.).
        """
        if interval < 1:
            raise ValueError(f"Sampling interval must be >= 1, got {interval}")
        self.interval = interval
        self._counter: int = 0

    def should_sample(self, frame_index: int) -> bool:
        """
        Determine whether a frame at index `frame_index` should be sampled.

        Uses modulo-based sampling: `frame_index % interval == 0`.
        """
        return (frame_index % self.interval) == 0

    def step(self) -> bool:
        """
        Convenience method for streaming frames without explicit index tracking.
        Advances internal frame counter and returns whether current frame is sampled.
        """
        sampled = self.should_sample(self._counter)
        self._counter += 1
        return sampled

    def reset(self) -> None:
        """Reset internal frame counter."""
        self._counter = 0

    @property
    def frame_count(self) -> int:
        return self._counter
