"""High-level RE-USE speech enhancement wrapper backed by ROCm HIP."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from .config import ReUseConfig
from .hip_engine import ReUseHipEngine
from .stft import mag_phase_istft, mag_phase_stft, scaled_stft_params
from .weights import download_weights, load_safetensors


class ReUseModel:
    """End-to-end ``nvidia/NVIDIA-NemotronLabs-RE-USE`` inference on ROCm HIP."""

    def __init__(
        self,
        cfg: ReUseConfig | None = None,
        *,
        weights_path: str | Path | None = None,
        weights: Mapping[str, np.ndarray] | None = None,
        suppress_sweep_artifact: bool = True,
        force_rebuild: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else ReUseConfig()
        self.suppress_sweep_artifact = suppress_sweep_artifact

        if weights is None:
            path = download_weights(local_path=weights_path)
            weights = load_safetensors(path, dtype=np.float32)

        self.engine = ReUseHipEngine(self.cfg, weights, force_rebuild=force_rebuild)

    def enhance_chunk(self, wav: np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """Enhance a single audio chunk.

        Args:
            wav: Waveform of shape ``[N]`` or ``[B, N]`` (float32).
            sample_rate: Sample rate in Hz (defaults to ``cfg.sampling_rate``).
        Returns:
            Enhanced waveform with the same shape as ``wav`` (float32).
        """
        sr = self.cfg.sampling_rate if sample_rate is None else int(sample_rate)
        n_fft, hop_size, win_size = scaled_stft_params(
            sr,
            base_n_fft=self.cfg.n_fft,
            base_hop_size=self.cfg.hop_size,
            base_win_size=self.cfg.win_size,
            base_sample_rate=self.cfg.sampling_rate,
        )

        arr = np.asarray(wav, dtype=np.float32)
        squeezed = arr.ndim == 1
        if squeezed:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")

        target_len = arr.shape[1]
        noisy_mag, noisy_pha, _ = mag_phase_stft(
            arr,
            n_fft=n_fft,
            hop_size=hop_size,
            win_size=win_size,
            compress_factor=self.cfg.compress_factor,
            center=True,
            addeps=False,
        )

        amp_g, pha_g = self.engine.forward(noisy_mag, noisy_pha)

        if self.suppress_sweep_artifact:
            # Match upstream inference_chunk.py: mute frames where >50% of bins are zero
            mag_lin = np.expm1(np.maximum(amp_g, 0.0))
            zero_portion = np.sum(mag_lin == 0.0, axis=1) / float(mag_lin.shape[1])
            for b in range(amp_g.shape[0]):
                amp_g[b, :, zero_portion[b] > 0.5] = 0.0

        audio_g = mag_phase_istft(
            amp_g,
            pha_g,
            n_fft=n_fft,
            hop_size=hop_size,
            win_size=win_size,
            compress_factor=self.cfg.compress_factor,
            center=True,
        )

        # Pad or trim to match input chunk length
        cur_len = audio_g.shape[1]
        if cur_len > target_len:
            audio_g = audio_g[:, :target_len]
        elif cur_len < target_len:
            pad = np.full((audio_g.shape[0], target_len - cur_len), 1e-8, dtype=np.float32)
            audio_g = np.concatenate([audio_g, pad], axis=1)

        if squeezed:
            return audio_g[0].astype(np.float32, copy=False)
        return audio_g.astype(np.float32, copy=False)

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> ReUseModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
