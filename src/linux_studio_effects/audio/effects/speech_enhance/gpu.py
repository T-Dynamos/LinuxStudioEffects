"""GPU-only speech enhancement effect wrapping ReUseModel with overlap-add streaming."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ..base import AudioContext, AudioEffect, ComputeDevice


def _resample_1d(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a 1D float32 signal between sample rates using NumPy."""
    if src_sr == dst_sr or samples.size == 0:
        return np.asarray(samples, dtype=np.float32)

    n_in = samples.shape[0]
    n_out = max(1, int(round(n_in * dst_sr / src_sr)))

    work = np.asarray(samples, dtype=np.float32)
    # Apply a light boxcar anti-alias filter when downsampling.
    if dst_sr < src_sr:
        ratio = src_sr / dst_sr
        k = max(1, int(round(ratio)))
        if k > 1 and n_in >= k:
            kernel = np.ones(k, dtype=np.float32) / np.float32(k)
            work = np.convolve(work, kernel, mode="same")

    x_in = np.linspace(0.0, 1.0, n_in, endpoint=False, dtype=np.float64)
    x_out = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
    return np.interp(x_out, x_in, work).astype(np.float32, copy=False)


class SpeechEnhanceEffect(AudioEffect):
    """GPU-only speech enhancement effect using bidirectional overlap-add streaming.

    Wraps ``ReUseModel`` lazily so importing this module does not require
    model weights to be downloaded yet.
    """

    effect_name = "speech_enhance"

    def __init__(
        self,
        *,
        name: str | None = None,
        device: ComputeDevice | str = ComputeDevice.AUTO,
        enabled: bool = True,
        strength: float = 1.0,
        chunk_ms: float = 320.0,
        target_sr: int = 8000,
        weights_path: str | None = None,
    ) -> None:
        super().__init__(name=name, device=device, enabled=enabled)
        self._lock = threading.RLock()
        self._strength = float(np.clip(strength, 0.0, 1.0))
        self._chunk_ms = max(20.0, float(chunk_ms))
        self._target_sr = max(1000, int(target_sr))
        self._weights_path = weights_path
        self._model: Any | None = None

        # Streaming ring/overlap-add buffers (in target_sr domain)
        self._chunk_len = 0
        self._hop_len = 0
        self._window = np.empty(0, dtype=np.float32)
        self._in_buf = np.empty(0, dtype=np.float32)
        self._ola_buf = np.empty(0, dtype=np.float32)
        self._out_queue = np.empty(0, dtype=np.float32)
        self._reset_buffers()

    @property
    def strength(self) -> float:
        return self._strength

    @property
    def chunk_ms(self) -> float:
        return self._chunk_ms

    @property
    def target_sr(self) -> int:
        return self._target_sr

    def _reset_buffers(self) -> None:
        chunk_len = max(4, int(round(self._target_sr * (self._chunk_ms / 1000.0))))
        if chunk_len % 2 != 0:
            chunk_len += 1
        hop_len = chunk_len // 2
        # Periodic Hann window satisfies exact COLA (w[n] + w[n + N/2] == 1)
        idx = np.arange(chunk_len, dtype=np.float32)
        window = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / np.float32(chunk_len)))
        self._chunk_len = chunk_len
        self._hop_len = hop_len
        self._window = window.astype(np.float32, copy=False)
        self._in_buf = np.empty(0, dtype=np.float32)
        self._ola_buf = np.zeros(chunk_len, dtype=np.float32)
        self._out_queue = np.empty(0, dtype=np.float32)

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ....models.re_use.model import ReUseModel

            self._model = ReUseModel(weights_path=self._weights_path)
        return self._model

    def setup(self, sample_rate: int, channels: int, block_size: int) -> None:
        with self._lock:
            super().setup(sample_rate, channels, block_size)
            self._reset_buffers()
            self._ensure_model()

    def set_params(
        self,
        *,
        strength: float | None = None,
        chunk_ms: float | None = None,
        target_sr: int | None = None,
        **_: Any,
    ) -> None:
        with self._lock:
            if strength is not None:
                self._strength = float(np.clip(strength, 0.0, 1.0))
            rebuild = False
            if chunk_ms is not None:
                new_chunk_ms = max(20.0, float(chunk_ms))
                if new_chunk_ms != self._chunk_ms:
                    self._chunk_ms = new_chunk_ms
                    rebuild = True
            if target_sr is not None:
                new_target_sr = max(1000, int(target_sr))
                if new_target_sr != self._target_sr:
                    self._target_sr = new_target_sr
                    rebuild = True
            if rebuild:
                self._reset_buffers()

    def _run_model_chunk(self, chunk: np.ndarray) -> np.ndarray:
        model = self._ensure_model()
        if hasattr(model, "enhance_chunk"):
            out = model.enhance_chunk(chunk, sample_rate=self._target_sr)
        elif hasattr(model, "enhance"):
            out = model.enhance(chunk)
        elif hasattr(model, "process"):
            out = model.process(chunk)
        else:
            out = model(chunk)
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if out.shape[0] < chunk.shape[0]:
            out = np.pad(out, (0, chunk.shape[0] - out.shape[0]))
        elif out.shape[0] > chunk.shape[0]:
            out = out[: chunk.shape[0]]
        return out

    def _process_mono(self, mono_in: np.ndarray, stream_sr: int) -> np.ndarray:
        n_orig = mono_in.shape[0]
        if n_orig == 0:
            return mono_in.copy()

        # Resample input block to target_sr
        target_in = _resample_1d(mono_in, stream_sr, self._target_sr)
        n_target = target_in.shape[0]

        if self._in_buf.size == 0:
            self._in_buf = target_in.copy()
        else:
            self._in_buf = np.concatenate((self._in_buf, target_in))

        ready_chunks: list[np.ndarray] = []
        while self._in_buf.shape[0] >= self._chunk_len:
            chunk = self._in_buf[: self._chunk_len]
            enhanced = self._run_model_chunk(chunk)
            windowed = enhanced * self._window
            self._ola_buf += windowed
            ready_chunks.append(self._ola_buf[: self._hop_len].copy())
            self._ola_buf[: self._hop_len] = self._ola_buf[self._hop_len :]
            self._ola_buf[self._hop_len :] = 0.0
            self._in_buf = self._in_buf[self._hop_len :]

        if ready_chunks:
            new_out = np.concatenate(ready_chunks)
            if self._out_queue.size == 0:
                self._out_queue = new_out
            else:
                self._out_queue = np.concatenate((self._out_queue, new_out))

        if self._out_queue.shape[0] >= n_target:
            target_out = self._out_queue[:n_target]
            self._out_queue = self._out_queue[n_target:]
        else:
            # Initial warm-up before the first chunk finishes: emit zeros for missing tail.
            pad = n_target - self._out_queue.shape[0]
            target_out = np.concatenate(
                (self._out_queue, np.zeros(pad, dtype=np.float32))
            )
            self._out_queue = np.empty(0, dtype=np.float32)

        # Resample back to stream_sr and enforce exact output length.
        stream_out = _resample_1d(target_out, self._target_sr, stream_sr)
        if stream_out.shape[0] < n_orig:
            stream_out = np.pad(stream_out, (0, n_orig - stream_out.shape[0]))
        elif stream_out.shape[0] > n_orig:
            stream_out = stream_out[:n_orig]
        return stream_out

    def process(
        self, samples: np.ndarray, ctx: AudioContext | None = None
    ) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32)
        orig_shape = arr.shape
        stream_sr = ctx.sample_rate if ctx is not None else self._sample_rate

        with self._lock:
            strength = self._strength
            if strength <= 0.0:
                return arr.copy()

            if arr.ndim == 1:
                mono_in = arr
            elif arr.ndim == 2:
                mono_in = np.mean(arr, axis=1, dtype=np.float32)
            else:
                raise ValueError(
                    f"Expected 1D or 2D audio block, got shape {arr.shape}"
                )

            enhanced_mono = self._process_mono(mono_in, stream_sr)
            if strength < 1.0:
                mixed_mono = (1.0 - strength) * mono_in + strength * enhanced_mono
            else:
                mixed_mono = enhanced_mono

            if arr.ndim == 1:
                return np.ascontiguousarray(mixed_mono, dtype=np.float32)
            out = np.repeat(mixed_mono[:, np.newaxis], orig_shape[1], axis=1)
            return np.ascontiguousarray(out, dtype=np.float32)

    def teardown(self) -> None:
        with self._lock:
            model = self._model
            self._model = None
            if model is not None and hasattr(model, "close"):
                try:
                    model.close()
                except Exception:
                    pass
            self._reset_buffers()
            super().teardown()


__all__ = ["SpeechEnhanceEffect"]
