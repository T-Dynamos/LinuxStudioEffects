"""Vulkan GPU (ncnn) backend for MODNet portrait background segmentation."""

from ..base import ComputeDevice
from .cpu import BackgroundSegmentationEffect as _CpuBackgroundSegmentationEffect


class BackgroundSegmentationEffect(_CpuBackgroundSegmentationEffect):
    """Runs MODNet inference on Vulkan GPU via ncnn."""

    effect_name = "background_segmentation"

    def __init__(self, *, device: ComputeDevice | str = ComputeDevice.GPU, **kwargs: object) -> None:
        super().__init__(device=device, **kwargs)  # type: ignore[arg-type]
