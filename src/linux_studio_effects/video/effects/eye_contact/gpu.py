"""GPU Eye Contact effect backed by ncnn Vulkan compute and Kivy GLSL warp."""

from __future__ import annotations

from ..base import ComputeDevice
from .cpu import EyeContactEffect as _CpuEyeContactEffect


class EyeContactEffect(_CpuEyeContactEffect):
    """GPU-accelerated Eye Contact effect using ncnn Vulkan + GLSL shader."""

    supported_device = ComputeDevice.GPU

    def __init__(self, *, device: ComputeDevice | str = ComputeDevice.GPU, **kwargs: object) -> None:
        super().__init__(device=device, **kwargs)  # type: ignore[arg-type]
