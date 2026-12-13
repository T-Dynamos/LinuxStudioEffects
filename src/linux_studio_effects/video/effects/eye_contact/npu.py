"""NPU Eye Contact effect backed by 100% NPU1 BlazeFace + IrisLandmark and GLSL warp."""

from __future__ import annotations

from ..base import ComputeDevice
from .cpu import EyeContactEffect as _CpuEyeContactEffect


class EyeContactEffect(_CpuEyeContactEffect):
    """NPU-accelerated Eye Contact effect using 100% NPU1 MediaPipe models + GLSL warp."""

    supported_device = ComputeDevice.NPU

    def __init__(
        self,
        *,
        device: ComputeDevice | str = ComputeDevice.NPU,
        use_real_weights: bool = True,
        **kwargs: object,
    ) -> None:
        super().__init__(device=device, use_real_weights=use_real_weights, **kwargs)  # type: ignore[arg-type]
