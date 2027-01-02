"""Device-agnostic audio block-in -> block-out effect interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...video.effects.base import ComputeDevice, DeviceUnavailableError


@dataclass(frozen=True)
class AudioContext:
    """Per-block audio metadata passed to audio effects."""

    frame_index: int
    timestamp_s: float
    sample_rate: int = 48000
    channels: int = 1
    block_size: int = 480
    shared_data: dict[str, Any] = field(default_factory=dict)


class AudioEffect(ABC):
    """Base interface for an audio block processor."""

    effect_name: str | None = None

    def __init__(
        self,
        *,
        name: str | None = None,
        device: ComputeDevice | str = ComputeDevice.AUTO,
        enabled: bool = True,
    ) -> None:
        self.name = name or self.effect_name or type(self).__name__
        self.requested_device = (
            ComputeDevice(device.lower()) if isinstance(device, str) else device
        )
        from ..backend import resolve_audio_compute_device

        self.active_device = ComputeDevice(
            resolve_audio_compute_device(
                self.effect_name,
                self.requested_device.value,
                implementation_module=type(self).__module__,
            )
        )
        self.enabled = enabled
        self._is_setup = False
        self._sample_rate = 48000
        self._channels = 1
        self._block_size = 480

    def setup(self, sample_rate: int, channels: int, block_size: int) -> None:
        """Allocate backend buffers/models for the negotiated audio stream."""
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._block_size = int(block_size)
        self._is_setup = True

    @abstractmethod
    def process(
        self, samples: np.ndarray, ctx: AudioContext | None = None
    ) -> np.ndarray:
        """Transform a float32 audio block while preserving its shape."""

    def teardown(self) -> None:
        """Release backend buffers/models when streaming stops."""
        self._is_setup = False

    def set_params(self, **params: Any) -> None:
        """Update live effect parameters. Subclasses override as needed."""

    def __call__(
        self, samples: np.ndarray, ctx: AudioContext | None = None
    ) -> np.ndarray:
        if not self.enabled:
            return samples
        return self.process(samples, ctx)


class AudioEffectChain(AudioEffect):
    """Compose multiple AudioEffects sequentially with shared lifecycle management."""

    def __init__(
        self,
        effects: Iterable[AudioEffect] = (),
        *,
        name: str = "AudioEffectChain",
    ) -> None:
        self.name = name
        self.requested_device = ComputeDevice.AUTO
        self.active_device = ComputeDevice.CPU
        self.enabled = True
        self._is_setup = False
        self._sample_rate = 48000
        self._channels = 1
        self._block_size = 480
        self._effects: list[AudioEffect] = list(effects)

    @property
    def effects(self) -> tuple[AudioEffect, ...]:
        return tuple(self._effects)

    def add(self, effect: AudioEffect) -> AudioEffectChain:
        self._effects.append(effect)
        return self

    def setup(self, sample_rate: int, channels: int, block_size: int) -> None:
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._block_size = int(block_size)
        for eff in self._effects:
            eff.setup(sample_rate, channels, block_size)
        self._is_setup = True

    def process(
        self, samples: np.ndarray, ctx: AudioContext | None = None
    ) -> np.ndarray:
        cur = samples
        for eff in self._effects:
            if eff.enabled:
                cur = eff.process(cur, ctx)
        return cur

    def set_params(self, **params: Any) -> None:
        for eff in self._effects:
            eff.set_params(**params)

    def teardown(self) -> None:
        for eff in reversed(self._effects):
            eff.teardown()
        self._is_setup = False


__all__ = [
    "AudioContext",
    "AudioEffect",
    "AudioEffectChain",
    "ComputeDevice",
    "DeviceUnavailableError",
]
