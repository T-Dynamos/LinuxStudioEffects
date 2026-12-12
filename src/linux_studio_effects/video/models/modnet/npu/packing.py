"""Weight packing and NHWC layout helpers for AIE2 MODNet bfloat16 execution."""

from __future__ import annotations

from ml_dtypes import bfloat16
import numpy as np

from ..weights import ConvLayerWeights
from .constants import TILE_ELEMS, TK, TN


def align_up(x: int, align: int) -> int:
    """Round x up to the nearest multiple of align."""
    return ((x + align - 1) // align) * align


def act_mode_int(relu_mode: str | None) -> int:
    """Map activation string to unified C++ op activation mode integer."""
    if relu_mode == "relu":
        return 1
    if relu_mode == "relu6":
        return 2
    return 0


def pack_b_tiles_mm32(w_nk: np.ndarray, k_pad: int, n_pad: int) -> np.ndarray:
    """Pack dense weight matrix W (N_out, K_in) into AIE2 dims.B bf16 order."""
    n_out, k_in = w_nk.shape
    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_out, :k_in] = w_nk.astype(np.float32, copy=False)
    bt = w_pad.T  # (K_pad, N_pad)
    kd = k_pad // TK
    nd = n_pad // TN
    tiles = bt.reshape(kd, TK, nd, TN).transpose(2, 0, 1, 3)
    # Match AIE2 mmul(4x8x4) bf16 B-tile layout: (4_kb, 8_k, 8_nb, 4_n) -> (nd, kd, 4_kb, 8_nb, 8_k, 4_n)
    packed = tiles.reshape(nd, kd, 4, 8, 8, 4).transpose(0, 1, 2, 4, 3, 5).reshape(-1)
    return np.ascontiguousarray(packed, dtype=bfloat16)


def pack_dense_weights(
    w_nk: np.ndarray,
    bias: np.ndarray | None,
    *,
    k_pad: int,
    n_pad: int,
) -> tuple[np.ndarray, int]:
    """Pack dense weights + optional bias (2048 bf16 tail) into flat bf16."""
    wt = pack_b_tiles_mm32(w_nk, k_pad, n_pad)
    if bias is not None:
        b_pad = np.zeros((2048,), dtype=np.float32)
        b_pad[: len(bias)] = bias.astype(np.float32, copy=False)
        return np.concatenate([wt, np.ascontiguousarray(b_pad, dtype=bfloat16)]), 1
    return wt, 0


def pack_dw_weights(dw: ConvLayerWeights, c_pad: int) -> np.ndarray:
    """Pack DWConv 3x3 weights into (c_pad // 64) * 1024 bf16 quads."""
    c_out = dw.weight_2d.shape[0]
    w_o9 = dw.weight_2d.astype(np.float32, copy=False)
    b = (
        dw.bias.astype(np.float32, copy=False)
        if dw.bias is not None
        else np.zeros((c_out,), dtype=np.float32)
    )
    n_cg_valid = c_out // 16
    n_quads = c_pad // 64
    buf = np.zeros((n_quads, TILE_ELEMS), dtype=np.float32)
    for cg in range(n_cg_valid):
        q, r = divmod(cg, 4)
        c0, c1 = cg * 16, (cg + 1) * 16
        off = r * 160
        buf[q, off : off + 16] = b[c0:c1]
        for tap_idx in range(9):
            t_off = off + (tap_idx + 1) * 16
            buf[q, t_off : t_off + 16] = w_o9[c0:c1, tap_idx]
    return np.ascontiguousarray(buf.reshape(-1), dtype=bfloat16)


def permute_conv_weights(layer: ConvLayerWeights, layout_kind: str) -> tuple[np.ndarray, int]:
    """Reorder K columns of spatial convs from (O, C, KY, KX) so im2col chunks land contiguously."""
    w_raw = layer.weight_2d.astype(np.float32, copy=False)
    n_out = w_raw.shape[0]
    k_total = layer.kh * layer.kw
    c_in_total = w_raw.shape[1] // k_total
    w4 = w_raw.reshape(n_out, c_in_total, layer.kh, layer.kw).transpose(0, 2, 3, 1)
    if layout_kind == "conv0":
        w_out = np.zeros((n_out, 32), dtype=np.float32)
        w_out[:, :27] = w4.reshape(n_out, 27)
        return w_out, 32
    if layout_kind == "conv_enc2x":
        w_enc = w4[:, :, :, 3:35].reshape(n_out, 288)
        w_img = np.zeros((n_out, 32), dtype=np.float32)
        w_img[:, :27] = w4[:, :, :, 0:3].reshape(n_out, 27)
        return np.concatenate([w_enc, w_img], axis=1), 320
    if layout_kind == "conv_hr4x0":
        w_hr0 = w4[:, :, :, 0:32].reshape(n_out, 288)
        w_hr1 = w4[:, :, :, 32:64].reshape(n_out, 288)
        w_lr4 = w4[:, :, :, 64:96].reshape(n_out, 288)
        w_img = np.zeros((n_out, 32), dtype=np.float32)
        w_img[:, :27] = w4[:, :, :, 96:99].reshape(n_out, 27)
        return np.concatenate([w_hr0, w_hr1, w_lr4, w_img], axis=1), 896
    if layout_kind == "conv_f0":
        w_f = w4[:, :, :, 0:32].reshape(n_out, 288)
        w_img = np.zeros((n_out, 32), dtype=np.float32)
        w_img[:, :27] = w4[:, :, :, 32:35].reshape(n_out, 27)
        return np.concatenate([w_f, w_img], axis=1), 320
    if layout_kind == "concat2_32":
        w_a = w4[:, :, :, 0:32].reshape(n_out, 288)
        w_b = w4[:, :, :, 32:64].reshape(n_out, 288)
        return np.concatenate([w_a, w_b], axis=1), 576
    if c_in_total <= 32:
        w_flat = w4.reshape(n_out, -1)
        return w_flat, align_up(w_flat.shape[1], 32)
    w_chunks = w4.reshape(n_out, k_total, c_in_total // 32, 32)
    w_perm = w_chunks.transpose(0, 2, 1, 3).reshape(n_out, -1)
    return w_perm, align_up(w_perm.shape[1], 32)
