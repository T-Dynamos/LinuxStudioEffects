"""Shared AIE2 NPU1 geometry constants, weight packing, and DMA extent helpers."""

from __future__ import annotations

from ml_dtypes import bfloat16
import numpy as np

COLS = 4
ROWS = 4
CORES = COLS * ROWS
TILE_ELEMS = 1024
TM = 32
TK = 32
TN = 32
M_BLOCK = 128
DUMMY_TAIL_ELEMS = 16384


def align_up(x: int, align: int) -> int:
    """Round ``x`` up to the nearest multiple of ``align``."""
    return ((x + align - 1) // align) * align


def tap_end(offset: int, sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    """Return 1 + maximum element index touched by a TensorAccessPattern."""
    return offset + sum((sz - 1) * st for sz, st in zip(sizes, strides)) + 1


def pack_b_tiles_mm32(w_nk: np.ndarray, k_pad: int, n_pad: int) -> np.ndarray:
    """Pack dense weight matrix W (N_out, K_in) into AIE2 dims.B bf16 order."""
    n_out, k_in = w_nk.shape
    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_out, :k_in] = w_nk.astype(np.float32, copy=False)
    bt = w_pad.T
    kd = k_pad // TK
    nd = n_pad // TN
    tiles = bt.reshape(kd, TK, nd, TN).transpose(2, 0, 1, 3)
    packed = tiles.reshape(nd, kd, 4, 8, 8, 4).transpose(0, 1, 2, 4, 3, 5).reshape(-1)
    return np.ascontiguousarray(packed, dtype=bfloat16)


def pack_dense_weights(
    w_nk: np.ndarray,
    bias: np.ndarray | None,
    *,
    k_pad: int,
    n_pad: int,
) -> tuple[np.ndarray, int]:
    """Pack (N_out, K_in) weights + optional bias into unified OP_MM B-buffer layout."""
    wt = pack_b_tiles_mm32(w_nk, k_pad, n_pad)
    b_pad = np.zeros((2048,), dtype=np.float32)
    if bias is not None:
        b_pad[: len(bias)] = bias.astype(np.float32, copy=False)
    return np.concatenate([wt, np.ascontiguousarray(b_pad, dtype=bfloat16)]), 1


def pack_dw_weights(w_1khkwc: np.ndarray, bias: np.ndarray | None, c_pad: int) -> np.ndarray:
    """Pack 3x3 depthwise weights (1, 3, 3, C) + bias into (c_pad // 64) * 1024 bf16 quads."""
    _, kh, kw, c_out = w_1khkwc.shape
    if kh != 3 or kw != 3:
        raise ValueError(f"Expected 3x3 depthwise kernel, got {(kh, kw)}")
    w_o9 = w_1khkwc[0].transpose(2, 0, 1).reshape(c_out, 9).astype(np.float32, copy=False)
    b = bias.astype(np.float32, copy=False) if bias is not None else np.zeros((c_out,), dtype=np.float32)
    n_quads = c_pad // 64
    buf = np.zeros((n_quads, TILE_ELEMS), dtype=np.float32)
    for c_idx in range(0, c_out, 16):
        cg = c_idx // 16
        q, r = divmod(cg, 4)
        c1 = min(c_out, c_idx + 16)
        w_len = c1 - c_idx
        off = r * 160
        buf[q, off : off + w_len] = b[c_idx:c1]
        for tap_idx in range(9):
            t_off = off + (tap_idx + 1) * 16
            buf[q, t_off : t_off + w_len] = w_o9[c_idx:c1, tap_idx]
    return np.ascontiguousarray(buf.reshape(-1), dtype=bfloat16)
