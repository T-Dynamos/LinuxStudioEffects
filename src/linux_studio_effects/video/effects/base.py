"""Device-agnostic frame-in -> frame-out effect interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class ComputeDevice(str, Enum):
    """Execution backend for a frame effect."""

    AUTO = "auto"
    CPU = "cpu"
    NPU = "npu"
    GPU = "gpu"


class DeviceUnavailableError(RuntimeError):
    """Raised when an effect cannot run on the requested compute device."""


@dataclass(frozen=True)
class FrameContext:
    """Per-frame metadata, including the unchanged native V4L2 pixel format."""

    frame_index: int
    timestamp_s: float
    width: int
    height: int
    fps: float
    pixel_format: str = "RGB3"
    shared_data: dict[str, Any] = field(default_factory=dict)


class FrameEffect(ABC):
    """Base interface for a frame-in -> frame-out video processor on CPU, NPU, or GPU."""

    effect_name: str | None = None

    def __init__(
        self,
        *,
        name: str | None = None,
        device: ComputeDevice | str = ComputeDevice.AUTO,
        enabled: bool = True,
    ) -> None:
        self.name = name or self.effect_name or type(self).__name__
        self.requested_device = ComputeDevice(device.lower()) if isinstance(device, str) else device
        from ..backend import resolve_compute_device

        self.active_device = ComputeDevice(
            resolve_compute_device(
                self.effect_name,
                self.requested_device.value,
                implementation_module=type(self).__module__,
            )
        )
        self.enabled = enabled
        self._is_setup = False

    def setup(self, width: int, height: int, fps: float) -> None:
        """Allocate backend buffers/models for the negotiated input stream dimensions."""
        self._is_setup = True

    @abstractmethod
    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        """Transform a packed uint8 frame while preserving its pixel format."""

    def teardown(self) -> None:
        """Release backend buffers/models when streaming stops."""
        self._is_setup = False

    def __call__(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        if not self.enabled:
            return frame
        return self.process(frame, ctx)


class CallableEffect(FrameEffect):
    """Wrap any plain ``fn(frame) -> frame`` callable into a FrameEffect."""

    def __init__(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        *,
        name: str | None = None,
        enabled: bool = True,
    ) -> None:
        super().__init__(
            name=name or getattr(fn, "__name__", "callable_effect"),
            device=ComputeDevice.CPU,
            enabled=enabled,
        )
        self._fn = fn

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        out = self._fn(frame)
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(out)


class EffectChain(FrameEffect):
    """Compose multiple FrameEffects sequentially with shared lifecycle management."""

    def __init__(
        self,
        effects: Iterable[FrameEffect | Callable[[np.ndarray], np.ndarray]] = (),
        *,
        name: str = "EffectChain",
    ) -> None:
        self.name = name
        self.requested_device = ComputeDevice.AUTO
        self.active_device = ComputeDevice.CPU
        self.enabled = True
        self._is_setup = False
        self._effects: list[FrameEffect] = [as_frame_effect(e) for e in effects]

    @property
    def effects(self) -> tuple[FrameEffect, ...]:
        return tuple(self._effects)

    def add(self, effect: FrameEffect | Callable[[np.ndarray], np.ndarray]) -> EffectChain:
        self._effects.append(as_frame_effect(effect))
        return self

    def set_enabled(self, name: str, enabled: bool) -> bool:
        for eff in self._effects:
            if eff.name == name:
                eff.enabled = enabled
                return True
        return False

    def toggle(self, name: str) -> bool | None:
        for eff in self._effects:
            if eff.name == name:
                eff.enabled = not eff.enabled
                return eff.enabled
        return None

    def setup(self, width: int, height: int, fps: float) -> None:
        for eff in self._effects:
            eff.setup(width, height, fps)
        self._is_setup = True

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        cur = frame
        for eff in self._effects:
            if eff.enabled:
                cur = eff.process(cur, ctx)
        return cur

    def teardown(self) -> None:
        for eff in reversed(self._effects):
            eff.teardown()
        self._is_setup = False


class FrameGraph(FrameEffect):
    """A named, acyclic graph of frame effects with selectable upstream inputs.

    Each node receives either the original source frame (``source="input"``)
    or the output of an earlier node. The selected output node is returned.
    Nodes execute in insertion order, which makes forward references invalid.
    """

    def __init__(self, *, output: str | None = None, name: str = "FrameGraph") -> None:
        self.name = name
        self.requested_device = ComputeDevice.AUTO
        self.active_device = ComputeDevice.CPU
        self.enabled = True
        self._is_setup = False
        self._nodes: list[tuple[str, str, FrameEffect]] = []
        self._output = output

    @property
    def nodes(self) -> tuple[tuple[str, str, FrameEffect], ...]:
        return tuple(self._nodes)

    def add(self, name: str, effect: FrameEffect | Callable[[np.ndarray], np.ndarray], *, source: str = "input") -> FrameGraph:
        if not name or name == "input" or any(n == name for n, _, _ in self._nodes):
            raise ValueError(f"Invalid or duplicate graph node name: {name!r}")
        available = {"input", *(n for n, _, _ in self._nodes)}
        if source not in available:
            raise ValueError(f"Unknown source {source!r}; nodes can only use earlier outputs")
        self._nodes.append((name, source, as_frame_effect(effect)))
        if self._output is None:
            self._output = name
        return self

    def set_output(self, name: str) -> FrameGraph:
        if name != "input" and name not in {n for n, _, _ in self._nodes}:
            raise ValueError(f"Unknown graph output {name!r}")
        self._output = name
        return self

    def setup(self, width: int, height: int, fps: float) -> None:
        for _, _, effect in self._nodes:
            effect.setup(width, height, fps)
        self._is_setup = True

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        outputs: dict[str, np.ndarray] = {"input": frame}
        for name, source, effect in self._nodes:
            outputs[name] = effect(outputs[source], ctx) if effect.enabled else outputs[source]
        if self._output is None:
            return frame
        return outputs[self._output]

    def teardown(self) -> None:
        for _, _, effect in reversed(self._nodes):
            effect.teardown()
        self._is_setup = False


def as_frame_effect(
    processor: FrameEffect | Callable[[np.ndarray], np.ndarray],
) -> FrameEffect:
    """Normalize a FrameEffect or plain callable into a FrameEffect instance."""
    if isinstance(processor, FrameEffect):
        return processor
    if callable(processor):
        return CallableEffect(processor)
    raise TypeError(f"Expected FrameEffect or callable, got {type(processor).__name__}")
