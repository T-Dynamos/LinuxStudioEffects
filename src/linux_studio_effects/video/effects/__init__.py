"""Video effect interfaces and lazy exports for concrete effect backends."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from ..backend import (
    available_effect_backends,
    create_effect,
    is_device_available,
    load_effect_backend,
    resolve_compute_device,
)
from .base import (
    CallableEffect,
    ComputeDevice,
    DeviceUnavailableError,
    EffectChain,
    FrameGraph,
    FrameContext,
    FrameEffect,
    as_frame_effect,
)

_LAZY_EFFECTS = {
    "AestheticLightEffect": ("aesthetic_light.cpu", "AestheticLightEffect"),
    "AestheticLutEffect": ("aesthetic_lut.cpu", "AestheticLutEffect"),
    "AutomaticFramingEffect": ("automatic_framing.cpu", "AutomaticFramingEffect"),
    "BackgroundSegmentationAutoFramingEffect": (
        "background_segmentation_auto_framing.cpu",
        "BackgroundSegmentationAutoFramingEffect",
    ),
    "BackgroundSegmentationEffect": ("background_segmentation.cpu", "BackgroundSegmentationEffect"),
    "EyeContactEffect": ("eye_contact.cpu", "EyeContactEffect"),
    "FastBlurEffect": ("fast_blur.cpu", "FastBlurEffect"),
    "GreyscaleEffect": ("greyscale.npu", "GreyscaleEffect"),
    "MirrorEffect": ("mirror.cpu", "MirrorEffect"),
    "PassthroughEffect": ("passthrough.cpu", "PassthroughEffect"),
    "PortraitBlurEffect": ("portrait_blur.cpu", "PortraitBlurEffect"),
    "PortraitLightEffect": ("portrait_light.cpu", "PortraitLightEffect"),
}


def _factory(effect_name: str, device: str = "auto") -> Callable[[], FrameEffect]:
    """Defer backend resolution and effect imports until a preset is selected."""
    return lambda: create_effect(effect_name, device=device)


BUILTIN_EFFECTS: dict[str, Callable[[], FrameEffect]] = {
    "none": _factory("passthrough"),
    "mirror": _factory("mirror"),
    "blur": _factory("fast_blur"),
    "greyscale": _factory("greyscale"),
    "portrait_blur": _factory("portrait_blur"),
    "portrait_blur_cpu": _factory("portrait_blur", "cpu"),
    "portrait_blur_npu": _factory("portrait_blur", "npu"),
    "portrait_light": _factory("portrait_light"),
    "portrait_light_cpu": _factory("portrait_light", "cpu"),
    "portrait_light_npu": _factory("portrait_light", "npu"),
    "aesthetic_light": _factory("aesthetic_light"),
    "aesthetic_light_cpu": _factory("aesthetic_light", "cpu"),
    "aesthetic_lut": _factory("aesthetic_lut"),
    "aesthetic_lut_cpu": _factory("aesthetic_lut", "cpu"),
    "aesthetic_light_npu": _factory("aesthetic_light", "npu"),
    "background_segmentation": _factory("background_segmentation"),
    "background_segmentation_cpu": _factory("background_segmentation", "cpu"),
    "background_segmentation_npu": _factory("background_segmentation", "npu"),
    "background_segmentation_auto_framing": _factory("background_segmentation_auto_framing"),
    "background_segmentation_auto_framing_cpu": _factory("background_segmentation_auto_framing", "cpu"),
    "background_segmentation_auto_framing_gpu": _factory("background_segmentation_auto_framing", "gpu"),
    "background_segmentation_auto_framing_npu": _factory("background_segmentation_auto_framing", "npu"),
    "automatic_framing": _factory("automatic_framing"),
    "automatic_framing_cpu": _factory("automatic_framing", "cpu"),
    "automatic_framing_npu": _factory("automatic_framing", "npu"),
    "eye_contact": _factory("eye_contact"),
    "eye_contact_cpu": _factory("eye_contact", "cpu"),
    "eye_contact_gpu": _factory("eye_contact", "gpu"),
}


def __getattr__(name: str) -> Any:
    """Import a concrete effect only when its public class is requested."""
    target = _LAZY_EFFECTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, class_name = target
    value = getattr(import_module(f".{module_name}", __name__), class_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EFFECTS})


__all__ = [
    "BUILTIN_EFFECTS",
    "AestheticLightEffect",
    "AestheticLutEffect",
    "AutomaticFramingEffect",
    "BackgroundSegmentationAutoFramingEffect",
    "BackgroundSegmentationEffect",
    "EyeContactEffect",
    "create_effect",
    "available_effect_backends",
    "load_effect_backend",
    "CallableEffect",
    "ComputeDevice",
    "PortraitBlurEffect",
    "PortraitLightEffect",
    "DeviceUnavailableError",
    "EffectChain",
    "FrameGraph",
    "FastBlurEffect",
    "FrameContext",
    "FrameEffect",
    "GreyscaleEffect",
    "MirrorEffect",
    "PassthroughEffect",
    "as_frame_effect",
    "is_device_available",
    "resolve_compute_device",
]
