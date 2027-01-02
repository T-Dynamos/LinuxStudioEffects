"""Audio effect interfaces and lazy exports for concrete audio effect backends."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from ..backend import (
    available_audio_effect_backends,
    create_audio_effect,
    is_audio_device_available,
    load_audio_effect_backend,
    resolve_audio_compute_device,
)
from .base import (
    AudioContext,
    AudioEffect,
    AudioEffectChain,
    ComputeDevice,
    DeviceUnavailableError,
)

_LAZY_EFFECTS = {
    "SpeechEnhanceEffect": ("speech_enhance.gpu", "SpeechEnhanceEffect"),
}


def __getattr__(name: str) -> Any:
    """Import a concrete audio effect only when its public class is requested."""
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
    "AudioContext",
    "AudioEffect",
    "AudioEffectChain",
    "ComputeDevice",
    "DeviceUnavailableError",
    "SpeechEnhanceEffect",
    "available_audio_effect_backends",
    "create_audio_effect",
    "is_audio_device_available",
    "load_audio_effect_backend",
    "resolve_audio_compute_device",
]
