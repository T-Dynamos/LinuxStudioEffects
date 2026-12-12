"""Weights container and synthetic weight generator for EyeContactModel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import EyeContactConfig


@dataclass
class EyeContactWeights:
    """Compact conv + MLP weights for face/eye landmark and gaze estimation."""

    conv1_w: np.ndarray  # (16, 3, 3, 3)
    conv1_b: np.ndarray  # (16,)
    conv2_w: np.ndarray  # (32, 16, 3, 3)
    conv2_b: np.ndarray  # (32,)
    conv3_w: np.ndarray  # (48, 32, 3, 3)
    conv3_b: np.ndarray  # (48,)
    head_w: np.ndarray   # (14, 48)
    head_b: np.ndarray   # (14,)


def create_synthetic_weights(cfg: EyeContactConfig, *, seed: int = 41) -> EyeContactWeights:
    """Create deterministic synthetic weights for unit tests and offline verification."""
    del cfg
    rng = np.random.default_rng(seed)

    def _conv(out_c: int, in_c: int, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        scale = np.float32(np.sqrt(2.0 / max(1, in_c * k * k)) * 0.35)
        w = rng.normal(0.0, scale, size=(out_c, in_c, k, k)).astype(np.float32)
        b = np.zeros((out_c,), dtype=np.float32)
        return w, b

    c1_w, c1_b = _conv(16, 3)
    c2_w, c2_b = _conv(32, 16)
    c3_w, c3_b = _conv(48, 32)
    head_w = rng.normal(0.0, 0.05, size=(14, 48)).astype(np.float32)
    # Bias head toward plausible neutral centered face/eye defaults before small delta offsets.
    head_b = np.array(
        [
            0.40, 0.38, 0.10, 0.05,  # left eye: cx, cy, rx, ry
            0.60, 0.38, 0.10, 0.05,  # right eye: cx, cy, rx, ry
            0.0, 0.0,                # gaze offset (gx, gy)
            2.0, 2.0,                # left/right openness logits -> sigmoid(~0.88)
            0.0, 0.0,                # head yaw, pitch
        ],
        dtype=np.float32,
    )
    return EyeContactWeights(
        conv1_w=c1_w,
        conv1_b=c1_b,
        conv2_w=c2_w,
        conv2_b=c2_b,
        conv3_w=c3_w,
        conv3_b=c3_b,
        head_w=head_w,
        head_b=head_b,
    )
