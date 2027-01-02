"""Pure-NumPy STFT / iSTFT matching RE-USE ``models/stfts.py``."""

from __future__ import annotations

import numpy as np


def make_even(value: float) -> int:
    """Round ``value`` to the nearest integer, incrementing by 1 if odd."""
    iv = int(round(value))
    return iv if iv % 2 == 0 else iv + 1


def scaled_stft_params(
    sample_rate: int,
    base_n_fft: int = 320,
    base_hop_size: int = 40,
    base_win_size: int = 320,
    base_sample_rate: int = 8000,
) -> tuple[int, int, int]:
    """Scale STFT parameters proportionally to ``sample_rate`` (SFI mode)."""
    scale = sample_rate // base_sample_rate
    if scale <= 0:
        raise ValueError(f"sample_rate ({sample_rate}) must be >= base_sample_rate ({base_sample_rate})")
    return (
        make_even(base_n_fft * sample_rate // base_sample_rate),
        make_even(base_hop_size * sample_rate // base_sample_rate),
        make_even(base_win_size * sample_rate // base_sample_rate),
    )


def _hann_periodic(win_size: int) -> np.ndarray:
    """Periodic Hann window matching ``torch.hann_window(win_size)``."""
    n = np.arange(win_size, dtype=np.float32)
    return 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(win_size))


def _decompress_signed_log1p(y: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.expm1(np.abs(y))


def mag_phase_stft(
    y: np.ndarray,
    n_fft: int,
    hop_size: int,
    win_size: int,
    compress_factor: str | float = "relu_log1p",
    center: bool = True,
    addeps: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute magnitude, phase, and compressed complex STFT matching PyTorch.

    Args:
        y: Audio waveform of shape ``[B, N]`` or ``[N]``.
    Returns:
        ``(mag, pha, com)`` with shapes ``[B, F, T]``, ``[B, F, T]``, ``[B, F, T, 2]``.
    """
    arr = np.asarray(y, dtype=np.float32)
    squeezed = arr.ndim == 1
    if squeezed:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")

    if center:
        pad = n_fft // 2
        if arr.shape[1] <= pad:
            arr = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
        else:
            arr = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect")

    n_samples = arr.shape[1]
    if n_samples < n_fft:
        raise ValueError(f"Padded signal length {n_samples} < n_fft {n_fft}")

    n_frames = 1 + (n_samples - n_fft) // hop_size
    window = _hann_periodic(win_size)
    if win_size < n_fft:
        pad_left = (n_fft - win_size) // 2
        win_full = np.zeros((n_fft,), dtype=np.float32)
        win_full[pad_left : pad_left + win_size] = window
    else:
        win_full = window

    # Frame matrix: [B, T, n_fft]
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    frames = arr[:, idx] * win_full[None, None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=-1).transpose(0, 2, 1)  # [B, F, T]

    eps = 1e-10
    if not addeps:
        mag = np.abs(spec).astype(np.float32)
        pha = np.angle(spec).astype(np.float32)
    else:
        re = spec.real.astype(np.float32)
        im = spec.imag.astype(np.float32)
        mag = np.sqrt(re * re + im * im + eps).astype(np.float32)
        pha = np.arctan2(im + eps, re + eps).astype(np.float32)

    if compress_factor in ("log1p", "relu_log1p", "signed_log1p"):
        mag = np.log1p(mag).astype(np.float32)
    else:
        mag = np.power(mag, float(compress_factor)).astype(np.float32)

    com = np.stack((mag * np.cos(pha), mag * np.sin(pha)), axis=-1).astype(np.float32)
    if squeezed:
        return mag[0], pha[0], com[0]
    return mag, pha, com


def mag_phase_istft(
    mag: np.ndarray,
    pha: np.ndarray,
    n_fft: int,
    hop_size: int,
    win_size: int,
    compress_factor: str | float = "relu_log1p",
    center: bool = True,
) -> np.ndarray:
    """Inverse STFT reconstructing waveform ``[B, N]`` (or ``[N]``) matching PyTorch."""
    m = np.asarray(mag, dtype=np.float32)
    p = np.asarray(pha, dtype=np.float32)
    squeezed = m.ndim == 2
    if squeezed:
        m = m[None, :, :]
        p = p[None, :, :]
    elif m.ndim != 3:
        raise ValueError(f"Expected 2D or 3D mag/pha, got shape {m.shape}")

    if compress_factor == "log1p":
        m = np.expm1(m)
    elif compress_factor == "signed_log1p":
        m = _decompress_signed_log1p(m)
    elif compress_factor == "relu_log1p":
        m = np.expm1(np.maximum(m, 0.0))
    else:
        m = np.power(np.maximum(m, 0.0), 1.0 / float(compress_factor))

    spec = (m * np.cos(p) + 1j * m * np.sin(p)).transpose(0, 2, 1)  # [B, T, F]
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32)

    window = _hann_periodic(win_size)
    if win_size < n_fft:
        pad_left = (n_fft - win_size) // 2
        win_full = np.zeros((n_fft,), dtype=np.float32)
        win_full[pad_left : pad_left + win_size] = window
    else:
        win_full = window

    batch, n_frames, _ = frames.shape
    out_len = n_fft + (n_frames - 1) * hop_size
    out = np.zeros((batch, out_len), dtype=np.float32)
    win_sq = np.zeros((out_len,), dtype=np.float32)
    win_full_sq = win_full * win_full

    for t in range(n_frames):
        pos = t * hop_size
        out[:, pos : pos + n_fft] += frames[:, t, :] * win_full[None, :]
        win_sq[pos : pos + n_fft] += win_full_sq

    if center:
        pad = n_fft // 2
        out = out[:, pad : out_len - pad]
        win_sq = win_sq[pad : out_len - pad]

    valid = win_sq > 1e-11
    out[:, valid] /= win_sq[None, valid]
    if squeezed:
        return out[0]
    return out
