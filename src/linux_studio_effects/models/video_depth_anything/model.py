"""From-scratch streaming Video Depth Anything (Small / Base / Large) across CPU, NPU1, and PyTorch GPU."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import host_ops
from .config import VideoDepthConfig
from .npu_ops import NpuExecStats, NpuMatMulExecutor
from .weights import MotionModuleWeights, TemporalAttentionWeights, VideoDepthWeights

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Upstream VideoDepthAnything streaming window schedule
_INFER_LEN = 32
_OVERLAP = 10
_INTERP_LEN = 8
_GAP = (_INFER_LEN - _OVERLAP) * 2 - 1 - (_OVERLAP - _INTERP_LEN)  # 41

# Crossover thresholds for NPU1 (4x4 bf16->f32 with narrow N=64 and standard N=128) vs AVX-512 OpenBLAS.
_NPU_LINEAR_MIN_MACS = 2_000_000
_NPU_CONV_MIN_MACS = 8_000_000


@dataclass(frozen=True)
class InferenceResult:
    """Predicted video depth map and per-stage timing breakdown."""

    depth: np.ndarray  # (H_in, W_in) float32
    total_ms: float
    backbone_ms: float
    neck_head_ms: float
    frame_index: int = 0
    npu_stats: NpuExecStats | None = None


@dataclass
class _TemporalAttnCtx:
    w_q_t: np.ndarray  # (C, C)
    q_bias: np.ndarray  # (C,) precomputed pe[-1] @ W_q^T
    w_kv_t: np.ndarray  # (C, 2*C) fused K/V linear weight (no bias)
    w_out_t: np.ndarray  # (C, C)
    b_out: np.ndarray  # (C,)
    pe: np.ndarray  # (T_max, C)
    k_pe: np.ndarray  # (T_max, C) precomputed pe @ W_k^T
    v_pe: np.ndarray  # (T_max, C) precomputed pe @ W_v^T


@dataclass
class _MotionCtx:
    norm_weight: np.ndarray
    norm_bias: np.ndarray
    proj_in_wt: np.ndarray
    proj_in_b: np.ndarray
    attn0_nw: np.ndarray
    attn0_nb: np.ndarray
    attn0: _TemporalAttnCtx
    attn1_nw: np.ndarray
    attn1_nb: np.ndarray
    attn1: _TemporalAttnCtx
    ff_nw: np.ndarray
    ff_nb: np.ndarray
    ff_proj_wt: np.ndarray
    ff_proj_b: np.ndarray
    ff_out_wt: np.ndarray
    ff_out_b: np.ndarray
    proj_out_wt: np.ndarray
    proj_out_b: np.ndarray


def _bilinear_resize_nchw(x: np.ndarray, out_h: int, out_w: int, *, align_corners: bool = True) -> np.ndarray:
    """AVX-512 / two-pass separable bilinear interpolation matching torch.nn.functional.interpolate."""
    return host_ops.bilinear_resize_nchw(x, out_h, out_w, align_corners=align_corners)


def _bicubic_keys_weights(t: np.ndarray, a: float = -0.75) -> np.ndarray:
    abs_t = np.abs(t)
    w = np.zeros_like(abs_t, dtype=np.float32)
    m1 = abs_t <= 1.0
    m2 = (abs_t > 1.0) & (abs_t < 2.0)
    t1 = abs_t[m1]
    t2 = abs_t[m2]
    w[m1] = (a + 2.0) * (t1**3) - (a + 3.0) * (t1**2) + 1.0
    w[m2] = a * (t2**3) - 5.0 * a * (t2**2) + 8.0 * a * t2 - 4.0 * a
    return w


def _bicubic_resize_hwc(
    arr: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    offset: float = 0.1,
) -> np.ndarray:
    """Bicubic resize for DINOv2 positional embeddings matching interpolate_offset."""
    in_h, in_w, c = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr

    sx = (out_w + offset) / in_w
    sy = (out_h + offset) / in_h

    gx = (np.arange(out_w, dtype=np.float32) + 0.5) / sx - 0.5
    ix = np.floor(gx).astype(np.int64)
    fx = gx - ix
    tmp = np.zeros((in_h, out_w, c), dtype=np.float32)
    for k in range(-1, 3):
        idx = np.clip(ix + k, 0, in_w - 1)
        tmp += arr[:, idx, :] * _bicubic_keys_weights(fx - k)[None, :, None]

    gy = (np.arange(out_h, dtype=np.float32) + 0.5) / sy - 0.5
    iy = np.floor(gy).astype(np.int64)
    fy = gy - iy
    out = np.zeros((out_h, out_w, c), dtype=np.float32)
    for k in range(-1, 3):
        idx = np.clip(iy + k, 0, in_h - 1)
        out += tmp[idx, :, :] * _bicubic_keys_weights(fy - k)[:, None, None]
    return out


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    return host_ops.layer_norm(x, weight, bias, eps=eps)


def _group_norm_nchw(
    x: np.ndarray,
    num_groups: int,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    return host_ops.group_norm_nchw(x, num_groups, weight, bias, eps=eps)


def _gelu(x: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=np.float32, copy=True)
    return host_ops.gelu_inplace(out)


def _softmax(x: np.ndarray) -> np.ndarray:
    return host_ops.softmax_rows(x)


def _conv2d_nchw(
    x: np.ndarray,
    weight_2d_or_4d: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    c_out: int | None = None,
    kh: int = 1,
    kw: int = 1,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Im2col + OpenBLAS Conv2d for N=1 NCHW float32 tensors."""
    _, c_in, h, w = x.shape
    if weight_2d_or_4d.ndim == 4:
        c_out, _, kh, kw = weight_2d_or_4d.shape
        w_mat = weight_2d_or_4d.reshape(c_out, c_in * kh * kw)
    else:
        assert c_out is not None
        w_mat = weight_2d_or_4d

    if kh == 1 and kw == 1 and stride == 1 and padding == 0:
        out = (w_mat @ x.reshape(c_in, h * w)).reshape(1, c_out, h, w)
        if bias is not None:
            out = out + bias.reshape(1, c_out, 1, 1)
        return out

    if kh == 3 and kw == 3 and stride == 1 and padding == 1:
        return host_ops.conv2d_3x3_s1_p1(x, w_mat, bias)

    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant") if padding > 0 else x
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1

    _, s_c, s_h, s_w = x_pad.strides
    patches = np.ascontiguousarray(
        np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(c_in, kh, kw, oh, ow),
            strides=(s_c, s_h, s_w, s_h * stride, s_w * stride),
        ).reshape(c_in * kh * kw, oh * ow)
    )
    out = (w_mat @ patches).reshape(1, c_out, oh, ow)
    if bias is not None:
        out = out + bias.reshape(1, c_out, 1, 1)
    return out


def _conv_transpose2d_nchw(
    x: np.ndarray,
    weight_2d: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    c_out: int,
    stride: int,
) -> np.ndarray:
    """ConvTranspose2d for stride == kernel_size (4x4 stride 4, 2x2 stride 2) via col2im."""
    _, c_in, h, w = x.shape
    cols = (weight_2d @ x.reshape(c_in, h * w)).reshape(c_out, stride, stride, h, w)
    out = cols.transpose(0, 3, 1, 4, 2).reshape(1, c_out, h * stride, w * stride)
    if bias is not None:
        out = out + bias.reshape(1, c_out, 1, 1)
    return np.ascontiguousarray(out, dtype=np.float32)


def _build_temporal_attn_ctx(w: TemporalAttentionWeights) -> _TemporalAttnCtx:
    pe = np.ascontiguousarray(w.pe[0], dtype=np.float32)
    w_q_t = np.ascontiguousarray(w.to_q_weight.T)
    wt_k = np.ascontiguousarray(w.to_k_weight.T)
    wt_v = np.ascontiguousarray(w.to_v_weight.T)
    return _TemporalAttnCtx(
        w_q_t=w_q_t,
        q_bias=np.ascontiguousarray(pe[_INFER_LEN - 1] @ w_q_t, dtype=np.float32),
        w_kv_t=np.ascontiguousarray(np.concatenate([w.to_k_weight, w.to_v_weight], axis=0).T),
        w_out_t=np.ascontiguousarray(w.to_out_weight.T),
        b_out=w.to_out_bias,
        pe=pe,
        k_pe=np.ascontiguousarray(pe @ wt_k, dtype=np.float32),
        v_pe=np.ascontiguousarray(pe @ wt_v, dtype=np.float32),
    )


def _build_motion_ctx(m: MotionModuleWeights) -> _MotionCtx:
    return _MotionCtx(
        norm_weight=m.norm_weight,
        norm_bias=m.norm_bias,
        proj_in_wt=np.ascontiguousarray(m.proj_in_weight.T),
        proj_in_b=m.proj_in_bias,
        attn0_nw=m.attn0_norm_weight,
        attn0_nb=m.attn0_norm_bias,
        attn0=_build_temporal_attn_ctx(m.attn0),
        attn1_nw=m.attn1_norm_weight,
        attn1_nb=m.attn1_norm_bias,
        attn1=_build_temporal_attn_ctx(m.attn1),
        ff_nw=m.ff_norm_weight,
        ff_nb=m.ff_norm_bias,
        ff_proj_wt=np.ascontiguousarray(m.ff_proj_weight.T),
        ff_proj_b=m.ff_proj_bias,
        ff_out_wt=np.ascontiguousarray(m.ff_out_weight.T),
        ff_out_b=m.ff_out_bias,
        proj_out_wt=np.ascontiguousarray(m.proj_out_weight.T),
        proj_out_b=m.proj_out_bias,
    )


class VideoDepthAnythingModel:
    """Streaming Video Depth Anything inference across CPU, NPU1, and optional PyTorch GPU."""

    def __init__(
        self,
        config: VideoDepthConfig,
        weights: VideoDepthWeights,
        *,
        backend: str = "cpu",
    ) -> None:
        self.config = config
        self.weights = weights
        self.backend = backend.lower()
        if self.backend not in ("cpu", "npu", "gpu"):
            raise ValueError(f"Unsupported backend {backend!r}; choose 'cpu', 'npu', or 'gpu'")

        self._npu_mm: NpuMatMulExecutor | None = None
        self._pos_embed_cache: dict[tuple[int, int], np.ndarray] = {}
        self._wt_cache: dict[int, np.ndarray] = {}
        self._conv_wt_cache: dict[int, np.ndarray] = {}
        self._conv_kykxc_wt_cache: dict[int, np.ndarray] = {}
        self._deconv_wt_cache: dict[int, np.ndarray] = {}
        self._motion_ctxs: tuple[_MotionCtx, ...] = tuple(_build_motion_ctx(m) for m in weights.motion_modules)
        self._folded_blocks = tuple(
            (
                blk,
                np.ascontiguousarray(blk.proj_weight * blk.ls1[:, None], dtype=np.float32),
                np.ascontiguousarray(blk.proj_bias * blk.ls1, dtype=np.float32),
                np.ascontiguousarray(blk.fc2_weight * blk.ls2[:, None], dtype=np.float32),
                np.ascontiguousarray(blk.fc2_bias * blk.ls2, dtype=np.float32),
            )
            for blk in weights.blocks
        )
        self._ncnn_gpu: Any = None
        self._torch_ctx: dict[str, Any] | None = None

        # Streaming temporal KV-factorized history state (matches infer_video_depth_one)
        self._frame_id: int = -1
        self._frame_id_list: list[int] = []
        self._frame_cache_list: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
        # Preallocated rolling (d, 32, ch) K/V buffers per temporal attention slot
        self._kv_work: list[tuple[np.ndarray, np.ndarray]] = []
        self._slot1_id: int | None = None
        self._kv_ring_cursor: int = 2

        if self.backend == "npu":
            self._npu_mm = NpuMatMulExecutor(use_bf16_out=True, allow_narrow=False)
            self._prewarm_npu_weights()
        elif self.backend == "gpu":
            self._init_ncnn_gpu()

    def _prewarm_npu_weights(self) -> None:
        if self._npu_mm is None:
            return
        w = self.weights
        self._npu_mm.prewarm_weight(self._wt(self._conv_wt(w.patch_weight)))
        for blk, proj_w, _, fc2_w, _ in self._folded_blocks:
            self._npu_mm.prewarm_weight(self._wt(blk.qkv_weight))
            self._npu_mm.prewarm_weight(self._wt(proj_w))
            self._npu_mm.prewarm_weight(self._wt(blk.fc1_weight), bias=blk.fc1_bias)
            self._npu_mm.prewarm_weight(self._wt(fc2_w))
        for ra in w.reassemble:
            self._npu_mm.prewarm_weight(self._wt(self._conv_wt(ra.proj_weight)))
            if ra.resize_weight is not None and ra.resize_weight.shape[2] == 3:
                self._npu_mm.prewarm_weight(self._conv_kykxc_wt(ra.resize_weight))
        for rw in w.layer_rn_weights:
            self._npu_mm.prewarm_weight(self._conv_kykxc_wt(rw))
        for mctx in self._motion_ctxs:
            for mat in (mctx.proj_in_wt, mctx.attn0.w_kv_t, mctx.attn0.w_q_t, mctx.attn0.w_out_t, mctx.attn1.w_kv_t, mctx.attn1.w_q_t, mctx.attn1.w_out_t, mctx.ff_proj_wt, mctx.ff_out_wt, mctx.proj_out_wt):
                self._npu_mm.prewarm_weight(mat)
        for rf in w.refinenets:
            self._npu_mm.prewarm_weight(self._wt(self._conv_wt(rf.out_conv_weight)))
            for rcw in (rf.res1, rf.res2):
                self._npu_mm.prewarm_weight(self._conv_kykxc_wt(rcw.conv1_weight))
                self._npu_mm.prewarm_weight(self._conv_kykxc_wt(rcw.conv2_weight))
        self._npu_mm.prewarm_weight(self._conv_kykxc_wt(w.output_conv1_weight))
        self._npu_mm.prewarm_weight(self._conv_kykxc_wt(w.output_conv2_0_weight))

    def reset_temporal_state(self) -> None:
        """Clear streaming frame history while preserving compiled NPU kernels and weights."""
        self._frame_id = -1
        self._frame_id_list.clear()
        self._frame_cache_list.clear()
        self._kv_work.clear()
        self._slot1_id = None
        self._kv_ring_cursor = 2

    def _init_ncnn_gpu(self) -> None:
        from .ncnn_gpu import NcnnVdaRunner

        ph = self.config.input_size // self.config.patch_size
        pos_embed = self._get_pos_embed(ph, ph)
        self._ncnn_gpu = NcnnVdaRunner(self.config, self.weights, pos_embed)

    def _init_torch_gpu(self) -> None:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu")
        else:
            from ...video.effects.base import DeviceUnavailableError

            raise DeviceUnavailableError("PyTorch has neither CUDA/ROCm nor XPU GPU device active on this host.")
        self._torch_ctx = {"device": dev}

    def _get_pos_embed(self, ph: int, pw: int) -> np.ndarray:
        key = (ph, pw)
        cached = self._pos_embed_cache.get(key)
        if cached is not None:
            return cached

        pos = self.weights.pos_embed
        cls_pos = pos[:1, :]
        patch_pos = pos[1:, :]
        def_g = int(round(math.sqrt(patch_pos.shape[0])))
        if ph == def_g and pw == def_g:
            res = pos
        else:
            grid = patch_pos.reshape(def_g, def_g, self.config.embed_dim)
            resized = _bicubic_resize_hwc(grid, ph, pw).reshape(ph * pw, self.config.embed_dim)
            res = np.concatenate([cls_pos, resized], axis=0)
        self._pos_embed_cache[key] = res
        return res

    def _wt(self, weight_out_in: np.ndarray) -> np.ndarray:
        wid = id(weight_out_in)
        wt = self._wt_cache.get(wid)
        if wt is None:
            wt = np.ascontiguousarray(weight_out_in.T)
            self._wt_cache[wid] = wt
        return wt

    def _conv_wt(self, w4: np.ndarray) -> np.ndarray:
        wid = id(w4)
        w2 = self._conv_wt_cache.get(wid)
        if w2 is None:
            c_out = w4.shape[0]
            w2 = np.ascontiguousarray(w4.reshape(c_out, -1))
            self._conv_wt_cache[wid] = w2
        return w2

    def _conv_kykxc_wt(self, w4: np.ndarray) -> np.ndarray:
        wid = id(w4)
        w2 = self._conv_kykxc_wt_cache.get(wid)
        if w2 is None:
            c_out, c_in, kh, kw = w4.shape
            w2 = np.ascontiguousarray(w4.transpose(2, 3, 1, 0).reshape(kh * kw * c_in, c_out))
            self._conv_kykxc_wt_cache[wid] = w2
        return w2

    def _deconv_wt(self, w4: np.ndarray) -> np.ndarray:
        wid = id(w4)
        w2 = self._deconv_wt_cache.get(wid)
        if w2 is None:
            c_in, c_out, kh, kw = w4.shape
            w2 = np.ascontiguousarray(w4.reshape(c_in, c_out * kh * kw).T)
            self._deconv_wt_cache[wid] = w2
        return w2

    def _proj(
        self,
        x: np.ndarray,
        wt: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        activation: str | None = None,
    ) -> np.ndarray:
        """Linear projection taking pre-transposed weight (K, N), routing heavy layers to NPU."""
        m, k = x.shape
        _, n = wt.shape
        if self._npu_mm is not None and n >= 64 and m * k * n >= _NPU_LINEAR_MIN_MACS:
            return self._npu_mm.matmul(x, wt, bias=bias, activation=activation, cache_b=True)
        y = x @ wt
        if bias is not None:
            y = y + bias
        if activation == "gelu":
            return host_ops.gelu_inplace(y)
        return y

    def _conv2d(
        self,
        x: np.ndarray,
        w4: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        stride: int = 1,
        padding: int = 0,
        apply_relu: bool = False,
    ) -> np.ndarray:
        """Conv2d wrapper routing high-FLOP 3x3 s=1 p=1 (C_out >= 32) and 1x1 (C_out >= 48) convolutions to NPU."""
        _, c_in, h, w = x.shape
        c_out, _, kh, kw = w4.shape
        w_mat = self._conv_wt(w4)

        if self._npu_mm is not None and stride == 1:
            macs = c_out * c_in * kh * kw * h * w
            if kh == 3 and kw == 3 and padding == 1 and c_out >= 32 and macs >= _NPU_CONV_MIN_MACS:
                return self._npu_mm.conv2d_3x3_s1_p1_nchw(
                    x,
                    self._conv_kykxc_wt(w4),
                    self._wt(w_mat),
                    bias=bias,
                    apply_relu=apply_relu,
                )
            if kh == 1 and kw == 1 and padding == 0 and c_out >= 48 and macs >= _NPU_CONV_MIN_MACS:
                return self._npu_mm.matmul(
                    x.reshape(c_in, h * w),
                    self._wt(w_mat),
                    bias=bias,
                    activation="relu" if apply_relu else None,
                    cache_b=True,
                    transpose_a=True,
                    out_nchw_hw=(h, w),
                )

        out = _conv2d_nchw(x, w_mat, bias, c_out=c_out, kh=kh, kw=kw, stride=stride, padding=padding)
        if apply_relu:
            return np.maximum(out, np.float32(0.0))
        return out

    def _linear(
        self,
        x: np.ndarray,
        weight_out_in: np.ndarray,
        bias: np.ndarray,
        *,
        activation: str | None = None,
    ) -> np.ndarray:
        wt = self._wt(weight_out_in)
        if self._npu_mm is not None:
            return self._npu_mm.matmul(x, wt, bias=bias, activation=activation, cache_b=True)
        y = x @ wt + bias
        if activation == "gelu":
            return host_ops.gelu_inplace(y)
        return y

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Resize (H, W, 3) uint8 RGB frame to (1, 3, S, S) normalized float32."""
        s = self.config.input_size
        if rgb.dtype == np.uint8:
            return host_ops.preprocess_rgb_u8_to_nchw(rgb, s, s)
        h, w, _ = rgb.shape
        x = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, :, :, :]
        if h != s or w != s:
            x = _bilinear_resize_nchw(x, s, s, align_corners=False)
        return (x - _IMAGENET_MEAN) / _IMAGENET_STD

    def _forward_backbone(self, pixel_values: np.ndarray) -> tuple[list[np.ndarray], int, int]:
        cfg = self.config
        w = self.weights
        p = cfg.patch_size
        _, _, ih, iw = pixel_values.shape
        ph, pw = ih // p, iw // p

        if self._npu_mm is not None:
            patches_2d = np.ascontiguousarray(
                pixel_values[0].reshape(3, ph, p, pw, p).transpose(1, 3, 0, 2, 4).reshape(ph * pw, 3 * p * p),
                dtype=np.float32,
            )
            patch_tokens = self._npu_mm.matmul(
                patches_2d,
                self._wt(self._conv_wt(w.patch_weight)),
                bias=w.patch_bias,
                cache_b=True,
            )
        else:
            patches = _conv2d_nchw(
                pixel_values,
                self._conv_wt(w.patch_weight),
                w.patch_bias,
                c_out=cfg.embed_dim,
                kh=p,
                kw=p,
                stride=p,
                padding=0,
            )
            patch_tokens = patches[0].reshape(cfg.embed_dim, ph * pw).T
        x = np.concatenate([w.cls_token, patch_tokens], axis=0)
        x = x + self._get_pos_embed(ph, pw)

        taps: list[np.ndarray] = []
        tap_set = set(cfg.tap_indices)
        scale = np.float32(1.0 / math.sqrt(cfg.head_dim))
        n_tok = x.shape[0]

        for idx, (blk, proj_w, proj_b, fc2_w, fc2_b) in enumerate(self._folded_blocks):
            h_norm = _layer_norm(x, blk.norm1_weight, blk.norm1_bias, cfg.layer_norm_eps)

            # Fused QKV projection: 1 dispatch per block (weights already packed in .pth)
            qkv = np.ascontiguousarray(self._linear(h_norm, blk.qkv_weight, blk.qkv_bias), dtype=np.float32)
            ctx = host_ops.fused_mha_qkv(qkv, cfg.num_heads, cfg.head_dim, float(scale))
            x = x + self._linear(ctx, proj_w, proj_b)

            h_norm2 = _layer_norm(x, blk.norm2_weight, blk.norm2_bias, cfg.layer_norm_eps)
            if self._npu_mm is not None and self._npu_mm._use_bf16_out:
                x = x + self._npu_mm.matmul_mlp_gelu(
                    h_norm2,
                    self._wt(blk.fc1_weight),
                    blk.fc1_bias,
                    self._wt(fc2_w),
                    fc2_b,
                )
            else:
                mlp_hid = self._linear(h_norm2, blk.fc1_weight, blk.fc1_bias, activation="gelu")
                x = x + self._linear(mlp_hid, fc2_w, fc2_b)

            if idx in tap_set:
                tapped = _layer_norm(x, w.backbone_norm_weight, w.backbone_norm_bias, cfg.layer_norm_eps)
                taps.append(tapped[1:, :])  # drop CLS token (use_clstoken=False)

        return taps, ph, pw

    def _run_temporal_attn(
        self,
        slot: int,
        x_dc: np.ndarray,
        actx: _TemporalAttnCtx,
        has_history: bool,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Algebraically exact KV-factorized streaming temporal self-attention with rolling buffers."""
        d, ch = x_dc.shape
        n_heads = self.config.temporal_heads
        dh = ch // n_heads
        scale = float(1.0 / math.sqrt(dh))

        kv_cur = self._proj(x_dc, actx.w_kv_t)
        k_cur_raw = np.ascontiguousarray(kv_cur[:, :ch])
        v_cur_raw = np.ascontiguousarray(kv_cur[:, ch:])

        while len(self._kv_work) <= slot:
            self._kv_work.append(
                (
                    np.empty((d, _INFER_LEN, ch), dtype=np.float32),
                    np.empty((d, _INFER_LEN, ch), dtype=np.float32),
                )
            )
        k_buf, v_buf = self._kv_work[slot]
        if k_buf.shape[0] != d or k_buf.shape[2] != ch:
            k_buf = np.empty((d, _INFER_LEN, ch), dtype=np.float32)
            v_buf = np.empty((d, _INFER_LEN, ch), dtype=np.float32)
            self._kv_work[slot] = (k_buf, v_buf)

        if not has_history:
            attn_out = host_ops.temporal_attn_roll_ring(
                k_cur_raw,
                k_cur_raw,
                v_cur_raw,
                k_buf,
                v_buf,
                actx.k_pe,
                actx.v_pe,
                n_heads,
                scale,
                False,
                cursor=2,
            )
        else:
            q = np.ascontiguousarray(self._proj(x_dc, actx.w_q_t, actx.q_bias))
            attn_out = host_ops.temporal_attn_roll_ring(
                q,
                k_cur_raw,
                v_cur_raw,
                k_buf,
                v_buf,
                actx.k_pe,
                actx.v_pe,
                n_heads,
                scale,
                True,
                cursor=self._kv_ring_cursor,
            )

        out = self._proj(attn_out, actx.w_out_t, actx.b_out)
        return out, (k_cur_raw, v_cur_raw)

    def _run_motion_module(
        self,
        feat_nchw: np.ndarray,
        mctx: _MotionCtx,
        slot_offset: int,
        has_history: bool,
    ) -> tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]]:
        _, ch, h, w = feat_nchw.shape
        d = h * w
        eps = self.config.temporal_norm_eps

        residual = feat_nchw
        x = _group_norm_nchw(
            feat_nchw,
            self.config.temporal_norm_groups,
            mctx.norm_weight,
            mctx.norm_bias,
            eps=self.config.group_norm_eps,
        )
        tokens = np.ascontiguousarray(x[0].transpose(1, 2, 0).reshape(d, ch))
        hs = self._proj(tokens, mctx.proj_in_wt, mctx.proj_in_b)

        out0, kv0 = self._run_temporal_attn(slot_offset, _layer_norm(hs, mctx.attn0_nw, mctx.attn0_nb, eps), mctx.attn0, has_history)
        hs = hs + out0

        out1, kv1 = self._run_temporal_attn(slot_offset + 1, _layer_norm(hs, mctx.attn1_nw, mctx.attn1_nb, eps), mctx.attn1, has_history)
        hs = hs + out1

        ff_in = _layer_norm(hs, mctx.ff_nw, mctx.ff_nb, eps)
        ff_proj = self._proj(ff_in, mctx.ff_proj_wt, mctx.ff_proj_b)
        ff_val, ff_gate = np.split(ff_proj, 2, axis=-1)
        ff_in_out = np.ascontiguousarray(ff_val * _gelu(ff_gate))
        ff_out = self._proj(ff_in_out, mctx.ff_out_wt, mctx.ff_out_b)
        hs = hs + ff_out

        out_tokens = self._proj(hs, mctx.proj_out_wt, mctx.proj_out_b)
        out_nchw = out_tokens.reshape(1, h, w, ch).transpose(0, 3, 1, 2)
        return np.ascontiguousarray(out_nchw + residual, dtype=np.float32), (kv0, kv1)

    def _residual_unit(self, x: np.ndarray, rcw: Any) -> np.ndarray:
        h = np.maximum(x, np.float32(0.0))
        h = self._conv2d(h, rcw.conv1_weight, rcw.conv1_bias, stride=1, padding=1, apply_relu=True)
        h = self._conv2d(h, rcw.conv2_weight, rcw.conv2_bias, stride=1, padding=1)
        return x + h

    def _forward_temporal_dpt(
        self,
        taps: list[np.ndarray],
        ph: int,
        pw: int,
    ) -> tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], ...]]:
        cfg = self.config
        w = self.weights

        has_history = bool(self._frame_cache_list)
        if has_history:
            slot1 = self._frame_cache_list[1]
            if id(slot1) != self._slot1_id and len(self._kv_work) >= 8:
                for slot in range(8):
                    k_buf, v_buf = self._kv_work[slot]
                    k_buf[:, 1, :] = slot1[slot][0]
                    v_buf[:, 1, :] = slot1[slot][1]
                self._slot1_id = id(slot1)
        else:
            self._kv_ring_cursor = 2

        # 1. Projects + Resize
        reassembled: list[np.ndarray] = []
        for i, hidden in enumerate(taps):
            feat = np.ascontiguousarray(hidden.reshape(ph, pw, cfg.embed_dim).transpose(2, 0, 1)[None, :, :, :])
            rw = w.reassemble[i]
            c_mid = rw.proj_weight.shape[0]
            if self._npu_mm is not None:
                feat = self._npu_mm.conv2d_1x1_nchw(
                    feat,
                    self._wt(self._conv_wt(rw.proj_weight)),
                    bias=rw.proj_bias,
                )
            else:
                feat = _conv2d_nchw(feat, self._conv_wt(rw.proj_weight), rw.proj_bias, c_out=c_mid)
            factor = cfg.reassemble_factors[i]
            if rw.resize_weight is not None:
                if factor > 1.0:
                    feat = _conv_transpose2d_nchw(
                        feat,
                        self._deconv_wt(rw.resize_weight),
                        rw.resize_bias,
                        c_out=c_mid,
                        stride=int(factor),
                    )
                else:
                    if self._npu_mm is not None:
                        feat = self._npu_mm.conv2d_3x3_s2_p1_nchw(
                            feat,
                            self._conv_kykxc_wt(rw.resize_weight),
                            self._wt(self._conv_wt(rw.resize_weight)),
                            bias=rw.resize_bias,
                        )
                    else:
                        feat = _conv2d_nchw(
                            feat,
                            self._conv_wt(rw.resize_weight),
                            rw.resize_bias,
                            c_out=c_mid,
                            kh=3,
                            kw=3,
                            stride=2,
                            padding=1,
                        )
            reassembled.append(feat)

        layer_1, layer_2, layer_3, layer_4 = reassembled

        # 2. Temporal modules 0 and 1 on layer_3 and layer_4
        layer_3, kv_m0 = self._run_motion_module(layer_3, self._motion_ctxs[0], 0, has_history)
        layer_4, kv_m1 = self._run_motion_module(layer_4, self._motion_ctxs[1], 2, has_history)

        # 3. Scratch 3x3 projections (no bias)
        layer_1_rn = self._conv2d(layer_1, w.layer_rn_weights[0], None, padding=1)
        layer_2_rn = self._conv2d(layer_2, w.layer_rn_weights[1], None, padding=1)
        layer_3_rn = self._conv2d(layer_3, w.layer_rn_weights[2], None, padding=1)
        layer_4_rn = self._conv2d(layer_4, w.layer_rn_weights[3], None, padding=1)

        # 4. RefineNet4 + MotionModule 2
        rf4 = w.refinenets[3]
        path_4 = self._residual_unit(layer_4_rn, rf4.res2)
        path_4 = _bilinear_resize_nchw(path_4, layer_3_rn.shape[2], layer_3_rn.shape[3], align_corners=True)
        path_4 = self._conv2d(path_4, rf4.out_conv_weight, rf4.out_conv_bias)
        path_4, kv_m2 = self._run_motion_module(path_4, self._motion_ctxs[2], 4, has_history)

        # 5. RefineNet3 + MotionModule 3
        rf3 = w.refinenets[2]
        path_3 = self._residual_unit(path_4 + self._residual_unit(layer_3_rn, rf3.res1), rf3.res2)
        path_3 = _bilinear_resize_nchw(path_3, layer_2_rn.shape[2], layer_2_rn.shape[3], align_corners=True)
        path_3 = self._conv2d(path_3, rf3.out_conv_weight, rf3.out_conv_bias)
        path_3, kv_m3 = self._run_motion_module(path_3, self._motion_ctxs[3], 6, has_history)

        # 6. RefineNet2 & RefineNet1
        rf2 = w.refinenets[1]
        path_2 = self._residual_unit(path_3 + self._residual_unit(layer_2_rn, rf2.res1), rf2.res2)
        path_2 = _bilinear_resize_nchw(path_2, layer_1_rn.shape[2], layer_1_rn.shape[3], align_corners=True)
        path_2 = self._conv2d(path_2, rf2.out_conv_weight, rf2.out_conv_bias)

        rf1 = w.refinenets[0]
        path_1 = self._residual_unit(path_2 + self._residual_unit(layer_1_rn, rf1.res1), rf1.res2)
        path_1 = _bilinear_resize_nchw(path_1, path_1.shape[2] * 2, path_1.shape[3] * 2, align_corners=True)
        path_1 = self._conv2d(path_1, rf1.out_conv_weight, rf1.out_conv_bias)

        # 7. Output head
        out = self._conv2d(path_1, w.output_conv1_weight, w.output_conv1_bias, padding=1)
        out = _bilinear_resize_nchw(out, ph * cfg.patch_size, pw * cfg.patch_size, align_corners=True)
        out = self._conv2d(out, w.output_conv2_0_weight, w.output_conv2_0_bias, padding=1, apply_relu=True)
        out = np.maximum(
            _conv2d_nchw(out, self._conv_wt(w.output_conv2_2_weight), w.output_conv2_2_bias, c_out=1),
            0.0,
        )

        new_cache = kv_m0 + kv_m1 + kv_m2 + kv_m3
        if has_history:
            self._kv_ring_cursor = 2 + ((self._kv_ring_cursor - 2 + 1) % (_INFER_LEN - 3))
        return out[0, 0], new_cache

    def infer(self, rgb: np.ndarray) -> InferenceResult:
        """Run one streaming frame of Video Depth Anything and update temporal KV history."""
        if self._npu_mm is not None:
            self._npu_mm.reset_stats()

        t0 = time.perf_counter()
        pixel_values = self.preprocess(rgb)
        if self._ncnn_gpu is not None:
            l1_rn, l2_rn, l3, l4 = self._ncnn_gpu.run_backbone(pixel_values)
            t_bb = time.perf_counter()
            has_history = self._frame_id >= 0
            ring_fn = host_ops.temporal_attn_roll_ring
            l3, kv_m0 = self._ncnn_gpu.run_motion_module(0, l3, self._motion_ctxs[0], 0, has_history, self._kv_work, self._kv_ring_cursor, ring_fn)
            l4, kv_m1 = self._ncnn_gpu.run_motion_module(1, l4, self._motion_ctxs[1], 2, has_history, self._kv_work, self._kv_ring_cursor, ring_fn)
            l3_rn, p4 = self._ncnn_gpu.run_mid(l3, l4)
            p4, kv_m2 = self._ncnn_gpu.run_motion_module(2, p4, self._motion_ctxs[2], 4, has_history, self._kv_work, self._kv_ring_cursor, ring_fn)
            p3 = self._ncnn_gpu.run_rf3(p4, l3_rn)
            p3, kv_m3 = self._ncnn_gpu.run_motion_module(3, p3, self._motion_ctxs[3], 6, has_history, self._kv_work, self._kv_ring_cursor, ring_fn)
            depth = self._ncnn_gpu.run_tail(p3, l2_rn, l1_rn)
            new_cache = kv_m0 + kv_m1 + kv_m2 + kv_m3
            if has_history:
                self._kv_ring_cursor = 2 + ((self._kv_ring_cursor - 2 + 1) % (_INFER_LEN - 3))
        else:
            taps, ph, pw = self._forward_backbone(pixel_values)
            t_bb = time.perf_counter()
            depth, new_cache = self._forward_temporal_dpt(taps, ph, pw)

        # Update streaming window cache matching upstream video_depth_stream.py
        self._frame_id += 1
        if self._frame_id == 0:
            self._frame_cache_list = [new_cache] * _INFER_LEN
            self._frame_id_list = [0] * (_INFER_LEN - 1) + [0]
        else:
            self._frame_cache_list.append(new_cache)
            self._frame_id_list.append(self._frame_id)
            if self._frame_id + _INFER_LEN > _GAP + 1:
                del self._frame_id_list[1]
                del self._frame_cache_list[1]

        t_end = time.perf_counter()

        stats = None
        if self._npu_mm is not None:
            s = self._npu_mm.stats
            stats = NpuExecStats(dispatches=s.dispatches, npu_wall_s=s.npu_wall_s, host_copy_s=s.host_copy_s)

        return InferenceResult(
            depth=depth,
            total_ms=(t_end - t0) * 1000.0,
            backbone_ms=(t_bb - t0) * 1000.0,
            neck_head_ms=(t_end - t_bb) * 1000.0,
            frame_index=self._frame_id,
            npu_stats=stats,
        )

    def close(self) -> None:
        if self._npu_mm is not None:
            self._npu_mm.close()
        if self._ncnn_gpu is not None:
            self._ncnn_gpu.close()
            self._ncnn_gpu = None
        self.reset_temporal_state()
        self._torch_ctx = None
        self._wt_cache.clear()
        self._conv_wt_cache.clear()
        self._conv_kykxc_wt_cache.clear()
        self._deconv_wt_cache.clear()
        self._pos_embed_cache.clear()
