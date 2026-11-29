"""CPU horizontal mirror video effect."""

from __future__ import annotations

import numpy as np

from ..base import ComputeDevice, FrameContext, FrameEffect
from ...pixels import is_yuv422


class MirrorEffect(FrameEffect):
    """Horizontally mirror the frame (natural webcam self-view)."""

    effect_name = "mirror"

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        pixel_format = ctx.pixel_format if ctx else ("YUYV" if frame.ndim == 3 and frame.shape[2] == 4 else "RGB3")
        from ...kivy_compositor import get_kivy_compositor

        return get_kivy_compositor().composite_mirror(frame, pixel_format, horizontal=True, vertical=False)
