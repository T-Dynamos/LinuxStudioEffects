"""Audio effects and PipeWire virtual microphone support for LinuxStudioEffects."""

from __future__ import annotations

from .backend import (
    available_audio_effect_backends,
    create_audio_effect,
    is_audio_device_available,
    load_audio_effect_backend,
    resolve_audio_compute_device,
)
from .effects import (
    AudioContext,
    AudioEffect,
    AudioEffectChain,
    ComputeDevice,
    DeviceUnavailableError,
)
from .io import (
    AudioDeviceInfo,
    PipeWireAudioPipeline,
    VirtualMic,
    get_default_audio_source,
    list_audio_sources,
    pick_physical_mic,
    set_default_audio_source,
)

__all__ = [
    "AudioContext",
    "AudioDeviceInfo",
    "AudioEffect",
    "AudioEffectChain",
    "ComputeDevice",
    "DeviceUnavailableError",
    "PipeWireAudioPipeline",
    "VirtualMic",
    "available_audio_effect_backends",
    "create_audio_effect",
    "get_default_audio_source",
    "is_audio_device_available",
    "list_audio_sources",
    "load_audio_effect_backend",
    "pick_physical_mic",
    "resolve_audio_compute_device",
    "set_default_audio_source",
]
