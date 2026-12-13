"""EyeContact-specific conv weight packing (re-exports shared NPU1 packers)."""

from __future__ import annotations

import numpy as np

from ....npu import (
    align_up,
    pack_b_tiles_mm32,
    pack_dense_weights,
    pack_dw_weights,
)


def pack_conv_weights(w_okhkwc: np.ndarray, bias: np.ndarray | None) -> tuple[np.ndarray, int, int]:
    """Reorder TFLite Conv2D (O, kh, kw, C) into (O, K_in) with K_pad and N_pad."""
    co, kh, kw, ci = w_okhkwc.shape
    if kh == 1 and kw == 1:
        return w_okhkwc.reshape(co, ci), align_up(ci, 32), align_up(co, 32)
    if ci == 3 and kh in (3, 5):
        return w_okhkwc.reshape(co, kh * kw * 3), align_up(kh * kw * 3, 32), align_up(co, 32)
    ci_pad = align_up(ci, 32)
    w_pad = np.zeros((co, kh, kw, ci_pad), dtype=np.float32)
    w_pad[:, :, :, :ci] = w_okhkwc.astype(np.float32, copy=False)
    w_flat = w_pad.reshape(co, -1)
    return w_flat, align_up(w_flat.shape[1], 32), align_up(co, 32)


__all__ = [
    "align_up",
    "pack_b_tiles_mm32",
    "pack_conv_weights",
    "pack_dense_weights",
    "pack_dw_weights",
]
