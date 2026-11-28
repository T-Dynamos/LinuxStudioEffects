"""Vulkan GPU backend for depth-aware Portrait Blur using Video Depth Anything on ncnn."""

from ..base import ComputeDevice
from .cpu import PortraitBlurEffect as _CpuPortraitBlurEffect


class PortraitBlurEffect(_CpuPortraitBlurEffect):
    """Runs streaming Video Depth Anything on Vulkan GPU via ncnn with depth-aware portrait bokeh."""

    effect_name = "portrait_blur"

    def __init__(self, *, device: ComputeDevice | str = ComputeDevice.GPU, **kwargs: object) -> None:
        super().__init__(device=device, **kwargs)  # type: ignore[arg-type]
