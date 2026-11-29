"""CPU downsampled separable box blur video effect."""

from __future__ import annotations

import numpy as np

from ..base import ComputeDevice, FrameContext, FrameEffect
from ...pixels import channels_to_frame, frame_to_channels, is_yuv422


class FastBlurEffect(FrameEffect):
    """Fast CPU downsampled separable box blur (useful baseline before NPU blur)."""

    effect_name = "fast_blur"

    def __init__(self, scale: int = 4, passes: int = 10, **kwargs: object) -> None:
        if scale < 1 or passes < 1:
            raise ValueError("scale and passes must be >= 1")
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.scale = scale
        self.passes = passes
        self._y_up: np.ndarray | None = None
        self._x_up: np.ndarray | None = None

    def setup(self, width: int, height: int, fps: float) -> None:
        super().setup(width, height, fps)
        sh = max(1, height // self.scale)
        sw = max(1, width // self.scale)
        self._y_up = (np.arange(height, dtype=np.int64) * sh) // height
        self._x_up = (np.arange(width, dtype=np.int64) * sw) // width

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        pixel_format = ctx.pixel_format if ctx else ("YUYV" if frame.ndim == 3 and frame.shape[2] == 4 else "RGB3")
        from ...kivy_compositor import get_kivy_compositor

        return get_kivy_compositor().composite_fast_blur(frame, pixel_format, passes=max(1, self.passes))

    def teardown(self) -> None:
        self._y_up = None
        self._x_up = None
        super().teardown()
