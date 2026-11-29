"""Vulkan GPU (ncnn) backend for combined Background Segmentation + Automatic Framing."""

from ..base import ComputeDevice
from .cpu import BackgroundSegmentationAutoFramingEffect as _CpuBackgroundSegmentationAutoFramingEffect


class BackgroundSegmentationAutoFramingEffect(_CpuBackgroundSegmentationAutoFramingEffect):
    """Runs one shared MODNet model on Vulkan GPU (ncnn) for segmentation and framing."""

    effect_name = "background_segmentation_auto_framing"

    def __init__(self, *, device: ComputeDevice | str = ComputeDevice.GPU, **kwargs: object) -> None:
        super().__init__(device=device, **kwargs)  # type: ignore[arg-type]
