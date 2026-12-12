"""100% NPU1 execution engine for MODNet using a single unified 16-core XCLBIN."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from aie.utils import DefaultNPURuntime
from ml_dtypes import bfloat16
import numpy as np
import pyxrt

from .....npu import NPU_DISPATCH_LOCK, load_runlist_exec_fn, wait_for_npu_render_priority
from ..config import ModnetConfig
from ..weights import ConvLayerWeights, ModnetWeights
from .constants import (
    DUMMY_TAIL_ELEMS,
    M_BLOCK,
    OP_ADD,
    OP_DOWNSAMPLE,
    OP_DW3X3,
    OP_IBN_APPLY,
    OP_IBN_STATS,
    OP_IM2COL_3CH,
    OP_IM2COL_KY,
    OP_IM2COL_UNION,
    OP_MM,
    OP_MUL_C,
    OP_NAMES,
    OP_SE_GAP,
    OP_SIGMOID,
    OP_SIGMOID_COL0,
    OP_UP2X,
    TILE_ELEMS,
    TK,
    TN,
)
from .dma_bounds import step_dma_bounds
from .packing import (
    act_mode_int,
    align_up,
    pack_dense_weights,
    pack_dw_weights,
    permute_conv_weights,
)
from .spec import build_unified_modnet_spec


@dataclass
class _ActBufSpec:
    elems: int
    bo: pyxrt.bo | None = None



@dataclass
class _ResolvedStep:
    name: str
    op: int
    a_bo: pyxrt.bo
    b_bo: pyxrt.bo
    c_bo: pyxrt.bo
    insts_bo: pyxrt.bo
    n_insts: int
    xrt_run: pyxrt.run


@dataclass
class _ModnetPlan:
    th: int
    tw: int
    img_arr: np.ndarray
    img_bo: pyxrt.bo
    alpha_bo: pyxrt.bo
    steps: list[_ResolvedStep]
    runlist: pyxrt.runlist
    act_bos: list[pyxrt.bo]
    runs: list[pyxrt.run]


class ModnetNpuEngine:
    """Full-graph 100% NPU execution engine for MODNet on AMD NPU1 (AIE2)."""

    def __init__(self, weights: ModnetWeights) -> None:
        self.weights = weights
        self.spec = build_unified_modnet_spec()
        self._kernel_handle = None
        self._dispatch_kernel = None
        self._hw_ctx = None
        self._device = None
        self._xrt_kernel = None
        self._inst_cache: dict[tuple[int, tuple[int, ...]], tuple[pyxrt.bo, int]] = {}
        self._weight_bos: list[pyxrt.bo] = []
        self._plans: dict[tuple[int, int], _ModnetPlan] = {}
        self._runlist_exec_fn = load_runlist_exec_fn()
        self.last_stats: dict[str, Any] = {}
        self._init_runtime_and_weights()

    def _get_insts_bo(self, op: int, d: tuple[int, ...]) -> tuple[pyxrt.bo, int]:
        d12 = d + (0,) * (12 - len(d))
        key = (op, d12)
        cached = self._inst_cache.get(key)
        if cached is not None:
            return cached
        params = dict(op=op)
        for i in range(12):
            params[f"d{i}"] = d12[i]
        insts_u32 = np.ascontiguousarray(self._dispatch_kernel.instructions(**params), dtype=np.uint32)
        bo = pyxrt.bo(self._device, int(insts_u32.nbytes), pyxrt.bo.flags.cacheable, self._grp_inst)
        view = np.frombuffer(bo.map(), dtype=np.uint32)
        view[:] = insts_u32.reshape(-1)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        res = (bo, int(insts_u32.size))
        self._inst_cache[key] = res
        return res

    def _init_runtime_and_weights(self) -> None:
        # Compile unified XCLBIN & C++ dispatch library once without allocating dummy NPU buffers
        k0 = self.spec._compile_and_build_kernel(self.spec.compilable, None, None)
        self._dispatch_kernel = k0
        h = DefaultNPURuntime.load(k0)
        self._kernel_handle = h
        self._hw_ctx = h.context
        self._device = DefaultNPURuntime._device
        self._xrt_kernel = h.kernel
        self._grp_inst = self._xrt_kernel.group_id(1)
        self._grp_a = self._xrt_kernel.group_id(3)
        self._grp_b = self._xrt_kernel.group_id(4)
        self._grp_c = self._xrt_kernel.group_id(5)

        self._wt_map: dict[str, tuple[pyxrt.bo, int, int, int, int]] = {}
        w = self.weights
        self._pack_conv("conv0", w.conv0, layout_kind="conv0", n_pad_min=64)
        for idx, blk in enumerate(w.blocks):
            in_dw_pad = 64 if idx == 0 else align_up(blk.dw.weight_2d.shape[0], 64)
            if blk.pw is not None:
                k_in_p = align_up(blk.pw.weight_2d.shape[1], 32)
                self._pack_dense_raw(
                    f"b{idx}.pw",
                    blk.pw.weight_2d,
                    blk.pw.bias,
                    k_pad=k_in_p,
                    n_pad=in_dw_pad,
                    relu_mode=blk.pw.relu_mode,
                )
            dw_arr = pack_dw_weights(blk.dw, c_pad=in_dw_pad)
            self._wt_map[f"b{idx}.dw"] = (self._alloc_bf16_bo(dw_arr), 0, in_dw_pad, 0, 2)
            out_n_pad = align_up(blk.pw_linear.weight_2d.shape[0], 32)
            self._pack_dense_raw(
                f"b{idx}.pw_lin",
                blk.pw_linear.weight_2d,
                blk.pw_linear.bias,
                k_pad=in_dw_pad,
                n_pad=out_n_pad,
                relu_mode=blk.pw_linear.relu_mode,
            )

        self._pack_conv("conv_last", w.conv_last, n_pad_min=32)
        self._pack_dense_raw("se_fc1", w.se_fc1_t.T, None, k_pad=1280, n_pad=320, relu_mode="relu")
        self._pack_dense_raw("se_fc2", w.se_fc2_t.T, None, k_pad=320, n_pad=1280, relu_mode=None)

        self._pack_conv("conv_lr16x", w.conv_lr16x, n_pad_min=96)
        self._pack_conv("conv_lr8x", w.conv_lr8x, n_pad_min=32)
        self._pack_conv("tohr_enc2x", w.tohr_enc2x, n_pad_min=32)
        self._pack_conv("conv_enc2x", w.conv_enc2x, layout_kind="conv_enc2x", n_pad_min=32)
        self._pack_conv("tohr_enc4x", w.tohr_enc4x, n_pad_min=32)
        self._pack_conv("conv_enc4x", w.conv_enc4x, layout_kind="concat2_32", n_pad_min=64)
        self._pack_conv("conv_lr4x", w.conv_lr4x, n_pad_min=32)
        for j, lyr in enumerate(w.conv_hr4x):
            lk = "conv_hr4x0" if j == 0 else "single"
            self._pack_conv(f"conv_hr4x{j}", lyr, layout_kind=lk, n_pad_min=32)
        for j, lyr in enumerate(w.conv_hr2x):
            lk = "concat2_32" if j == 0 else "single"
            self._pack_conv(f"conv_hr2x{j}", lyr, layout_kind=lk, n_pad_min=32)
        self._pack_conv("conv_f2x", w.conv_f2x, layout_kind="concat2_32", n_pad_min=32)
        self._pack_conv("conv_f0", w.conv_f0, layout_kind="conv_f0", n_pad_min=32)
        self._pack_dense_raw("conv_f1", w.conv_f1.weight_2d, w.conv_f1.bias, k_pad=32, n_pad=32, relu_mode=None)

    def _alloc_bf16_bo(self, arr: np.ndarray, *, upload: bool = True) -> pyxrt.bo:
        n_bytes = int(arr.size * 2)
        bo = pyxrt.bo(self._device, n_bytes, pyxrt.bo.flags.host_only, self._grp_a)
        if upload:
            view = np.frombuffer(bo.map(), dtype=bfloat16)
            view[:] = arr.reshape(-1)
            bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self._weight_bos.append(bo)
        return bo

    def _alloc_act_bo(self, n_elems: int, pool: list[pyxrt.bo]) -> pyxrt.bo:
        total_elems = align_up(n_elems + DUMMY_TAIL_ELEMS, TILE_ELEMS)
        bo = pyxrt.bo(self._device, total_elems * 2, pyxrt.bo.flags.host_only, self._grp_a)
        view = np.frombuffer(bo.map(), dtype=bfloat16)
        view.fill(bfloat16(0.0))
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        pool.append(bo)
        return bo

    def _pack_conv(
        self,
        name: str,
        layer: ConvLayerWeights,
        *,
        layout_kind: str = "single",
        k_pad_override: int | None = None,
        n_pad_min: int = 32,
    ) -> None:
        w_nk, k_pad = permute_conv_weights(layer, layout_kind)
        if k_pad_override is not None and k_pad_override > k_pad:
            # Pad each 32-ch chunk of conv_lr8x (which had C_pad=128) cleanly:
            # conv_lr8x has C_in=96 (3 chunks) and C_pad=128 (4 chunks) -> 3*25*32=2400 -> 4*25*32=3200
            k_pad = k_pad_override
        n_pad = max(n_pad_min, align_up(w_nk.shape[0], 32))
        self._pack_dense_raw(name, w_nk, layer.bias, k_pad=k_pad, n_pad=n_pad, relu_mode=layer.relu_mode)

    def _pack_dense_raw(
        self,
        name: str,
        w_nk: np.ndarray,
        bias: np.ndarray | None,
        *,
        k_pad: int,
        n_pad: int,
        relu_mode: str | None,
    ) -> None:
        packed, has_bias = pack_dense_weights(w_nk, bias, k_pad=k_pad, n_pad=n_pad)
        bo = self._alloc_bf16_bo(packed)
        self._wt_map[name] = (bo, k_pad, n_pad, has_bias, act_mode_int(relu_mode))

    def _build_plan(self, th: int, tw: int) -> _ModnetPlan:
        act_specs: list[_ActBufSpec] = []
        steps: list[tuple[str, int, Any, Any, Any, tuple[int, ...]]] = []

        def act_buf(n_elems: int) -> _ActBufSpec:
            spec = _ActBufSpec(elems=n_elems)
            act_specs.append(spec)
            return spec

        def buf_nhwc(h: int, w_: int, c_pad: int) -> _ActBufSpec:
            m_pad = align_up(h * w_, M_BLOCK)
            return act_buf(m_pad * c_pad)

        def add_mm(name: str, wt_key: str, a_bo: Any, m_valid: int, out_bo: Any, inorm_override: bool = False) -> None:
            w_bo, k_pad, n_pad, has_bias, act_mode = self._wt_map[wt_key]
            nb = align_up(m_valid, M_BLOCK) // M_BLOCK
            kd = k_pad // TK
            nd = n_pad // TN
            bias_off = kd * nd * TILE_ELEMS
            eff_act = 0 if inorm_override else act_mode
            steps.append((name, OP_MM, a_bo, w_bo, out_bo, (nb, kd, nd, eff_act, has_bias, bias_off, k_pad, n_pad)))

        def add_ibnorm(name: str, bo: Any, stats_bo: Any, m_valid: int, c_out: int, c_pad: int) -> None:
            mt_valid = (m_valid + 31) // 32
            nb = align_up(m_valid, M_BLOCK) // M_BLOCK
            tp = c_pad // 32
            steps.append((f"{name}.ibn_stats", OP_IBN_STATS, bo, stats_bo, stats_bo, (mt_valid, nb, tp, c_pad, m_valid)))
            steps.append((f"{name}.ibn_apply", OP_IBN_APPLY, bo, stats_bo, bo, (nb, tp, c_pad, m_valid, c_out)))

        def add_dw(name: str, wt_key: str, in_bo: Any, out_bo: Any, h_in: int, w_in: int, stride: int) -> None:
            w_bo, _, c_pad, _, _ = self._wt_map[wt_key]
            out_h, out_w = h_in // stride, w_in // stride
            # Pick oh_count so oh_count*out_w*16 is clean multiple of 1024 and fits obuf(6144)/ibuf(12288)
            sub_strips = [(0, out_h)]
            if out_w == 20:
                if out_h > 16:
                    sub_strips = [(0, 16), (16, out_h - 16)]
                    oh_default = 16
                else:
                    sub_strips = [(0, out_h)]
                    oh_default = out_h
            elif out_w == 5:
                oh_default = out_h  # 5x5 -> M_pad=128 >= 64 px
            elif out_w == 10:
                oh_default = out_h  # 10x10 -> M_pad=128 == 128 px
            elif out_w == 12:
                oh_default = out_h  # 12x12 -> 192 <= M_pad=256 px
            elif out_w == 8:
                oh_default = out_h  # 8x8 -> 64 px
            elif out_w == 16:
                oh_default = 4
            elif out_w in (24, 32):
                oh_default = 2 if out_w == 32 else 8
            elif out_w == 40:
                oh_default = 8
            elif out_w == 48:
                oh_default = 4
            elif out_w in (64, 128):
                oh_default = 1
            elif out_w == 80:
                oh_default = 4
            elif out_w == 96:
                oh_default = 2
            else:  # 160 -> 4, 192 -> 1
                oh_default = 4 if out_w == 160 else 1

            for y_s, h_sub in sub_strips:
                oh_c = min(oh_default, h_sub)
                n_s = (h_sub + oh_c - 1) // oh_c
                max_in_rows = (oh_c - 1) * stride + 3
                nt_in = (max_in_rows * w_in * 16 + 1023) // 1024
                if out_w in (5, 8, 10, 12, 20) and n_s == 1:
                    # Tail/whole small plane: round up drain tiles cleanly within M_pad
                    valid_px = h_sub * out_w
                    nt_out = (align_up(valid_px, 64) * 16) // 1024
                else:
                    nt_out = (oh_c * out_w * 16 + 1023) // 1024
                n_cgq = c_pad // 64
                if nt_in <= 12:
                    steps.append(
                        (
                            name,
                            OP_DW3X3,
                            in_bo,
                            w_bo,
                            out_bo,
                            (h_in, w_in, out_h, out_w, stride, oh_c, n_cgq, n_s, c_pad, nt_in, nt_out, y_s),
                        )
                    )
                else:
                    oh_sub = 1
                    for cand in (4, 2, 1):
                        if oh_c % cand == 0:
                            nt_cand = (((cand - 1) * stride + 3) * w_in * 16 + 1023) // 1024
                            if nt_cand <= 12:
                                oh_sub = cand
                                nt_sub = nt_cand
                                break
                    else:
                        nt_sub = (((1 - 1) * stride + 3) * w_in * 16 + 1023) // 1024
                    n_rsub = oh_c // oh_sub
                    for cg in range(n_cgq):
                        steps.append(
                            (
                                name,
                                OP_DW3X3,
                                in_bo,
                                w_bo,
                                out_bo,
                                (h_in, w_in, out_h, out_w, stride, -oh_sub, n_rsub, n_s, c_pad, nt_sub, nt_out, (y_s << 4) + cg),
                            )
                        )

        def add_im2col(
            name: str,
            src_bo: pyxrt.bo,
            col_bo: pyxrt.bo,
            h_in: int,
            w_in: int,
            out_h: int,
            out_w: int,
            stride: int,
            pad: int,
            k_size: int,
            c_in: int,
            dst_k_off: int,
            dst_k_pad: int,
        ) -> None:
            nb = align_up(out_h * out_w, M_BLOCK) // M_BLOCK
            n_c_chunks = c_in // 32
            # Determine if union of rows fits in ibuf (12288 bf16)
            exact_rows = max(
                min(h_in, (min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w) * stride + k_size)
                for blk in range(nb)
            )
            if exact_rows * w_in * 32 <= 12288 and (exact_rows * w_in * 32) % 1024 == 0 and out_w >= 16:
                nt_in = (exact_rows * w_in * 32) // 1024
                steps.append(
                    (
                        name,
                        OP_IM2COL_UNION,
                        src_bo,
                        src_bo,
                        col_bo,
                        (h_in, w_in, out_w, out_h, stride, pad, k_size, nb, nt_in, n_c_chunks, dst_k_off, dst_k_pad),
                    )
                )
                return
            max_ky_rows = max(
                (min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w) * stride + 1
                for blk in range(nb)
            )
            nt_ky = (max_ky_rows * w_in * 32 + 1023) // 1024
            pad_arg = pad
            if nt_ky > 12 and stride > 1:
                max_ky_s = max(
                    min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w + 1
                    for blk in range(nb)
                )
                while (max_ky_s * w_in * 32) % 1024 != 0:
                    max_ky_s += 1
                nt_ky = (max_ky_s * w_in * 32) // 1024
                pad_arg = -pad
            steps.append(
                (
                    name,
                    OP_IM2COL_KY,
                    src_bo,
                    src_bo,
                    col_bo,
                    (h_in, w_in, out_w, out_h, stride, pad_arg, k_size, nb, nt_ky, n_c_chunks, dst_k_off, dst_k_pad),
                )
            )

        def add_im2col_3ch(
            name: str,
            src_bo: pyxrt.bo,
            col_bo: pyxrt.bo,
            h_in: int,
            w_in: int,
            out_h: int,
            out_w: int,
            stride: int,
            dst_k_off: int,
            dst_k_pad: int,
        ) -> None:
            nb = align_up(out_h * out_w, M_BLOCK) // M_BLOCK
            max_rows_full = max(
                (min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w) * stride + 3
                for blk in range(nb)
            )
            nt_full = (min(h_in, max_rows_full) * w_in * 16 + 1023) // 1024
            if nt_full <= 12:
                nt_in = nt_full
                mode_3ch = 0
            else:
                max_ky_rows = max(
                    (min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w) * stride + 1
                    for blk in range(nb)
                )
                nt_ky = (max_ky_rows * w_in * 16 + 1023) // 1024
                if nt_ky <= 12:
                    nt_in = nt_ky
                    mode_3ch = 1
                else:
                    max_ky_s2 = max(
                        min(out_h - 1, (blk * M_BLOCK + 127) // out_w) - (blk * M_BLOCK) // out_w + 1
                        for blk in range(nb)
                    )
                    while (max_ky_s2 * w_in * 16) % 1024 != 0:
                        max_ky_s2 += 1
                    nt_in = (max_ky_s2 * w_in * 16) // 1024
                    mode_3ch = -1
            steps.append(
                (
                    name,
                    OP_IM2COL_3CH,
                    src_bo,
                    src_bo,
                    col_bo,
                    (h_in, w_in, out_w, out_h, stride, nb, nt_in, mode_3ch, dst_k_off, dst_k_pad),
                )
            )

        def add_up2x(name: str, src_bo: pyxrt.bo, out_bo: pyxrt.bo, h_in: int, w_in: int, c_pad: int) -> None:
            out_h, out_w = h_in * 2, w_in * 2
            n_cg = c_pad // 16
            if out_w == 20:
                if out_h > 16:
                    sub = [(0, 16), (16, out_h - 16)]
                    oh_default = 16
                else:
                    sub = [(0, out_h)]
                    oh_default = out_h
            elif out_w in (10, 16, 24):
                oh_default = out_h if out_w == 10 else (4 if out_w == 16 else 8)
                sub = [(0, out_h)]
            elif out_w == 32:
                oh_default, sub = 4, [(0, out_h)]
            elif out_w == 40:
                oh_default, sub = 8, [(0, out_h)]
            elif out_w == 48:
                oh_default, sub = 4, [(0, out_h)]
            elif out_w in (64, 96):
                oh_default, sub = 2, [(0, out_h)]
            elif out_w == 80:
                oh_default, sub = 4, [(0, out_h)]
            elif out_w == 160:
                oh_default, sub = 2, [(0, out_h)]
            else:
                oh_default, sub = 1, [(0, out_h)]

            for ys_base, h_sub in sub:
                oh_c = min(oh_default, h_sub)
                n_s = (h_sub + oh_c - 1) // oh_c
                max_in_rows = oh_c // 2 + 2
                nt_in = (max_in_rows * w_in * 16 + 1023) // 1024
                if out_w in (10, 20) and n_s == 1:
                    nt_out = (align_up(h_sub * out_w, 64) * 16) // 1024
                else:
                    nt_out = (oh_c * out_w * 16 + 1023) // 1024
                mode_up = 1 if (n_cg % 4 == 0 and n_s < 4) or (n_cg % 4 == 0 and n_s >= 4 and c_pad >= 96) else 0
                steps.append(
                    (
                        name,
                        OP_UP2X,
                        src_bo,
                        src_bo,
                        out_bo,
                        (h_in, w_in, oh_c, n_cg, n_s, nt_in, nt_out, c_pad, ys_base, mode_up),
                    )
                )

        def add_downsample(name: str, src_bo: pyxrt.bo, out_bo: pyxrt.bo, scale: int) -> None:
            out_h, out_w = th // scale, tw // scale
            if out_w == 40:
                oh_c = 8
            elif out_w == 80:
                oh_c = 4
            elif out_w == 96:
                oh_c = 2
            else:
                oh_c = 1
            n_s = out_h // oh_c
            nt_row = (tw * 16 + 1023) // 1024
            nt_out = (oh_c * out_w * 16 + 1023) // 1024
            steps.append(
                (
                    name,
                    OP_DOWNSAMPLE,
                    src_bo,
                    src_bo,
                    out_bo,
                    (out_h, out_w, tw, scale, oh_c, n_s, nt_row, nt_out),
                )
            )

        def add_add(name: str, a_bo: pyxrt.bo, b_bo: pyxrt.bo, out_bo: pyxrt.bo, m_valid: int, c_pad: int) -> None:
            m_pad = align_up(m_valid, M_BLOCK)
            nb = (m_pad * c_pad) // 4096
            steps.append((name, OP_ADD, a_bo, b_bo, out_bo, (nb,)))

        # Allocate graph activation BOs (non-aliasing backbone ping-pong + branch buffers)
        img_bo = buf_nhwc(th + 4, tw, 16)
        img2x_bo = buf_nhwc(th // 2 + 4, tw // 2, 16)
        img4x_bo = buf_nhwc(th // 4, tw // 4, 16)
        cur_elems = max(
            align_up((th // 2) * (tw // 2), M_BLOCK) * 32,
            align_up((th // 4) * (tw // 4), M_BLOCK) * 64,
            align_up((th // 16) * (tw // 16), M_BLOCK) * 160,
            align_up((th // 32) * (tw // 32), M_BLOCK) * 320,
        )
        exp_elems = max(
            align_up((th // 2) * (tw // 2), M_BLOCK) * 128,
            align_up((th // 4) * (tw // 4), M_BLOCK) * 192,
            align_up((th // 16) * (tw // 16), M_BLOCK) * 576,
            align_up((th // 32) * (tw // 32), M_BLOCK) * 960,
        )
        cur_a = act_buf(cur_elems)
        cur_b = act_buf(cur_elems)
        exp_bo = act_buf(exp_elems)
        dw_bo = act_buf(exp_elems)
        x_a = act_buf(align_up(th * tw, 4096) * 32)
        x_b = buf_nhwc(th // 2, tw // 2, 64)
        x_tmp = buf_nhwc(th // 4, tw // 4, 960)
        enc2x_bo = buf_nhwc(th // 2, tw // 2, 32)
        enc4x_bo = buf_nhwc(th // 4, tw // 4, 32)
        enc2x_hr_bo = buf_nhwc(th // 2 + 4, tw // 2, 32)
        enc4x_hr_bo = buf_nhwc(th // 4, tw // 4, 32)
        enc32x_bo = buf_nhwc(th // 32, tw // 32, 1280)
        lr16x_up_bo = buf_nhwc(th // 16, tw // 16, 1280)
        lr16x_bo = buf_nhwc(th // 16, tw // 16, 96)
        lr8x_up_bo = buf_nhwc(th // 8, tw // 8, 96)
        lr8x_bo = buf_nhwc(th // 8, tw // 8, 32)
        lr4x_bo = buf_nhwc(th // 4, tw // 4, 32)
        lr2x_bo = buf_nhwc(th // 2, tw // 2, 32)
        hr4x_bo = buf_nhwc(th // 4, tw // 4, 64)
        hr2x_bo = buf_nhwc(th // 2, tw // 2, 64)
        f_bo = buf_nhwc(th, tw, 32)
        stats_bo = act_buf(16 * 1024)
        se_a_bo = buf_nhwc(32, 1, 1280)
        se_b_bo = buf_nhwc(32, 1, 320)
        se_sig_bo = buf_nhwc(32, 1, 1280)
        alpha_bo = act_buf(align_up(th * tw, 4096))

        # Max im2col scratch size
        col_elems = max(
            align_up((th // 16) * (tw // 16), M_BLOCK) * 32000,
            align_up((th // 8) * (tw // 8), M_BLOCK) * 3200,
            align_up((th // 4) * (tw // 4), M_BLOCK) * 896,
            align_up((th // 2) * (tw // 2), M_BLOCK) * 576,
            align_up(th * tw, M_BLOCK) * 320,
        )
        col_bo = act_buf(col_elems)

        # === Backbone ===
        h2, w2 = th // 2, tw // 2
        add_im2col_3ch("conv0.im2col", img_bo, col_bo, th, tw, h2, w2, 2, 0, 32)
        add_mm("conv0.mm", "conv0", col_bo, h2 * w2, exp_bo)

        # blk 0 (stride=1) -> enc2x (16 -> C_pad=32)
        add_dw("b0.dw", "b0.dw", exp_bo, dw_bo, h2, w2, 1)
        add_mm("b0.pw_lin", "b0.pw_lin", dw_bo, h2 * w2, enc2x_bo)

        # blk 1..16 (strict non-aliasing cur_a / cur_b ping-pong)
        cur = enc2x_bo
        ch_h, ch_w = h2, w2
        for idx, blk in enumerate(self.weights.blocks[1:], start=1):
            assert blk.pw is not None
            out_s = blk.dw.stride
            nxt_h, nxt_w = ch_h // out_s, ch_w // out_s
            add_mm(f"b{idx}.pw", f"b{idx}.pw", cur, ch_h * ch_w, exp_bo)
            add_dw(f"b{idx}.dw", f"b{idx}.dw", exp_bo, dw_bo, ch_h, ch_w, out_s)
            nxt_bo = enc4x_bo if idx == 2 else (cur_b if cur is cur_a else cur_a)
            if blk.use_res_connect:
                add_mm(f"b{idx}.pw_lin", f"b{idx}.pw_lin", dw_bo, nxt_h * nxt_w, exp_bo)
                out_pad = align_up(blk.pw_linear.weight_2d.shape[0], 32)
                add_add(f"b{idx}.add", cur, exp_bo, nxt_bo, nxt_h * nxt_w, out_pad)
            else:
                add_mm(f"b{idx}.pw_lin", f"b{idx}.pw_lin", dw_bo, nxt_h * nxt_w, nxt_bo)
            cur, ch_h, ch_w = nxt_bo, nxt_h, nxt_w

        # conv_last -> enc32x
        h32, w32 = ch_h, ch_w
        add_mm("conv_last", "conv_last", cur, h32 * w32, enc32x_bo)

        # === SE Attention ===
        steps.append(("se.gap", OP_SE_GAP, enc32x_bo, enc32x_bo, se_a_bo, (h32 * w32, (h32 * w32 * 32 + 1023) // 1024)))
        add_mm("se.fc1", "se_fc1", se_a_bo, 32, se_b_bo)
        add_mm("se.fc2", "se_fc2", se_b_bo, 32, se_a_bo)
        steps.append(("se.sigmoid", OP_SIGMOID, se_a_bo, se_a_bo, se_sig_bo, (1,)))
        m32_pad = align_up(h32 * w32, M_BLOCK)
        nb_mulc = (m32_pad * 1280) // 4096
        steps.append(("se.mul_c", OP_MUL_C, enc32x_bo, se_sig_bo, x_tmp, (nb_mulc, 1280)))

        # === LR Branch ===
        h16, w16 = th // 16, tw // 16
        add_up2x("lr16x.up", x_tmp, lr16x_up_bo, h32, w32, 1280)
        add_im2col("conv_lr16x.im2col", lr16x_up_bo, col_bo, h16, w16, h16, w16, 1, 2, 5, 1280, 0, 32000)
        add_mm("conv_lr16x.mm", "conv_lr16x", col_bo, h16 * w16, lr16x_bo, inorm_override=True)
        add_ibnorm("conv_lr16x", lr16x_bo, stats_bo, h16 * w16, 96, 96)

        h8, w8 = th // 8, tw // 8
        add_up2x("lr8x.up", lr16x_bo, lr8x_up_bo, h16, w16, 96)
        add_im2col("conv_lr8x.im2col", lr8x_up_bo, col_bo, h8, w8, h8, w8, 1, 2, 5, 96, 0, 2400)
        add_mm("conv_lr8x.mm", "conv_lr8x", col_bo, h8 * w8, lr8x_bo, inorm_override=True)
        add_ibnorm("conv_lr8x", lr8x_bo, stats_bo, h8 * w8, 32, 32)

        # === HR Branch ===
        add_downsample("img2x.ds", img_bo, img2x_bo, 2)
        add_downsample("img4x.ds", img_bo, img4x_bo, 4)

        add_mm("tohr_enc2x.mm", "tohr_enc2x", enc2x_bo, h2 * w2, enc2x_hr_bo, inorm_override=True)
        add_ibnorm("tohr_enc2x", enc2x_hr_bo, stats_bo, h2 * w2, 32, 32)

        h4, w4 = th // 4, tw // 4
        add_im2col("conv_enc2x.im_e", enc2x_hr_bo, col_bo, h2, w2, h4, w4, 2, 1, 3, 32, 0, 320)
        add_im2col_3ch("conv_enc2x.im_i", img2x_bo, col_bo, h2, w2, h4, w4, 2, 288, 320)
        add_mm("conv_enc2x.mm", "conv_enc2x", col_bo, h4 * w4, hr4x_bo, inorm_override=True)
        add_ibnorm("conv_enc2x", hr4x_bo, stats_bo, h4 * w4, 32, 32)

        add_mm("tohr_enc4x.mm", "tohr_enc4x", enc4x_bo, h4 * w4, enc4x_hr_bo, inorm_override=True)
        add_ibnorm("tohr_enc4x", enc4x_hr_bo, stats_bo, h4 * w4, 32, 32)

        add_im2col("conv_enc4x.im_h", hr4x_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 32, 0, 576)
        add_im2col("conv_enc4x.im_e", enc4x_hr_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 32, 288, 576)
        add_mm("conv_enc4x.mm", "conv_enc4x", col_bo, h4 * w4, hr4x_bo, inorm_override=True)
        add_ibnorm("conv_enc4x", hr4x_bo, stats_bo, h4 * w4, 64, 64)

        add_up2x("lr4x.up", lr8x_bo, lr4x_bo, h8, w8, 32)

        add_im2col("conv_hr4x0.im_h", hr4x_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 64, 0, 896)
        add_im2col("conv_hr4x0.im_l", lr4x_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 32, 576, 896)
        add_im2col_3ch("conv_hr4x0.im_i", img4x_bo, col_bo, h4, w4, h4, w4, 1, 864, 896)
        add_mm("conv_hr4x0.mm", "conv_hr4x0", col_bo, h4 * w4, hr4x_bo, inorm_override=True)
        add_ibnorm("conv_hr4x0", hr4x_bo, stats_bo, h4 * w4, 64, 64)

        add_im2col("conv_hr4x1.im", hr4x_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 64, 0, 576)
        add_mm("conv_hr4x1.mm", "conv_hr4x1", col_bo, h4 * w4, hr4x_bo, inorm_override=True)
        add_ibnorm("conv_hr4x1", hr4x_bo, stats_bo, h4 * w4, 64, 64)

        add_im2col("conv_hr4x2.im", hr4x_bo, col_bo, h4, w4, h4, w4, 1, 1, 3, 64, 0, 576)
        add_mm("conv_hr4x2.mm", "conv_hr4x2", col_bo, h4 * w4, x_a, inorm_override=True)
        add_ibnorm("conv_hr4x2", x_a, stats_bo, h4 * w4, 32, 32)

        add_up2x("hr2x.up", x_a, x_b, h4, w4, 32)
        add_im2col("conv_hr2x0.im_h", x_b, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 0, 576)
        add_im2col("conv_hr2x0.im_e", enc2x_hr_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 288, 576)
        add_mm("conv_hr2x0.mm", "conv_hr2x0", col_bo, h2 * w2, hr2x_bo, inorm_override=True)
        add_ibnorm("conv_hr2x0", hr2x_bo, stats_bo, h2 * w2, 64, 64)

        add_im2col("conv_hr2x1.im", hr2x_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 64, 0, 576)
        add_mm("conv_hr2x1.mm", "conv_hr2x1", col_bo, h2 * w2, hr2x_bo, inorm_override=True)
        add_ibnorm("conv_hr2x1", hr2x_bo, stats_bo, h2 * w2, 32, 32)

        add_im2col("conv_hr2x2.im", hr2x_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 0, 288)
        add_mm("conv_hr2x2.mm", "conv_hr2x2", col_bo, h2 * w2, hr2x_bo, inorm_override=True)
        add_ibnorm("conv_hr2x2", hr2x_bo, stats_bo, h2 * w2, 32, 32)

        add_im2col("conv_hr2x3.im", hr2x_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 0, 288)
        add_mm("conv_hr2x3.mm", "conv_hr2x3", col_bo, h2 * w2, hr2x_bo, inorm_override=True)
        add_ibnorm("conv_hr2x3", hr2x_bo, stats_bo, h2 * w2, 32, 32)

        # === Fusion Branch ===
        add_im2col("conv_lr4x.im", lr4x_bo, col_bo, h4, w4, h4, w4, 1, 2, 5, 32, 0, 800)
        add_mm("conv_lr4x.mm", "conv_lr4x", col_bo, h4 * w4, x_a, inorm_override=True)
        add_ibnorm("conv_lr4x", x_a, stats_bo, h4 * w4, 32, 32)

        add_up2x("lr2x.up", x_a, lr2x_bo, h4, w4, 32)
        add_im2col("conv_f2x.im_l", lr2x_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 0, 576)
        add_im2col("conv_f2x.im_h", hr2x_bo, col_bo, h2, w2, h2, w2, 1, 1, 3, 32, 288, 576)
        add_mm("conv_f2x.mm", "conv_f2x", col_bo, h2 * w2, x_b, inorm_override=True)
        add_ibnorm("conv_f2x", x_b, stats_bo, h2 * w2, 32, 32)

        add_up2x("f.up", x_b, f_bo, h2, w2, 32)
        add_im2col("conv_f0.im_f", f_bo, col_bo, th, tw, th, tw, 1, 1, 3, 32, 0, 320)
        add_im2col_3ch("conv_f0.im_i", img_bo, col_bo, th, tw, th, tw, 1, 288, 320)
        add_mm("conv_f0.mm", "conv_f0", col_bo, th * tw, f_bo, inorm_override=True)
        add_ibnorm("conv_f0", f_bo, stats_bo, th * tw, 16, 32)

        add_mm("conv_f1", "conv_f1", f_bo, th * tw, x_a, inorm_override=False)
        n_chunks = (th * tw + 1023) // 1024
        nb_sig = (n_chunks + 3) // 4
        steps.append(("alpha.sigmoid", OP_SIGMOID_COL0, x_a, x_a, alpha_bo, (nb_sig,)))

        # Expand activation BO sizes to exact DMA TAP upper bounds so no stride tail triggers IOMMU faults
        for _name, op, a_ref, b_ref, c_ref, params in steps:
            a_req, b_req, c_req = step_dma_bounds(op, params)
            for ref, req in ((a_ref, a_req), (b_ref, b_req), (c_ref, c_req)):
                if req <= 0:
                    continue
                if isinstance(ref, _ActBufSpec):
                    if req > ref.elems:
                        ref.elems = req
                elif req * 2 > ref.size():
                    raise RuntimeError(f"{_name} DMA bound {req * 2}B exceeds weight BO size {ref.size()}B")

        act_bos: list[pyxrt.bo] = []
        for spec in act_specs:
            spec.bo = self._alloc_act_bo(spec.elems, act_bos)

        def _unwrap_bo(ref: Any) -> pyxrt.bo:
            if isinstance(ref, _ActBufSpec):
                assert ref.bo is not None
                return ref.bo
            return ref

        # Compile/resolve all instructions and pack into ONE pyxrt.runlist!
        resolved_steps: list[_ResolvedStep] = []
        runs: list[pyxrt.run] = []
        runlist = pyxrt.runlist(self._hw_ctx)
        for name, op, a_ref, b_ref, c_ref, params in steps:
            a_bo = _unwrap_bo(a_ref)
            b_bo = _unwrap_bo(b_ref)
            c_bo = _unwrap_bo(c_ref)
            insts_bo, n_insts = self._get_insts_bo(op, params)
            r = pyxrt.run(self._xrt_kernel)
            r.set_arg(0, 3)
            r.set_arg(1, insts_bo)
            r.set_arg(2, n_insts)
            r.set_arg(3, a_bo)
            r.set_arg(4, b_bo)
            r.set_arg(5, c_bo)
            runlist.add(r)
            runs.append(r)
            resolved_steps.append(
                _ResolvedStep(
                    name=name,
                    op=op,
                    a_bo=a_bo,
                    b_bo=b_bo,
                    c_bo=c_bo,
                    insts_bo=insts_bo,
                    n_insts=n_insts,
                    xrt_run=r,
                )
            )

        real_img_bo = _unwrap_bo(img_bo)
        real_alpha_bo = _unwrap_bo(alpha_bo)
        img_arr = np.frombuffer(real_img_bo.map(), dtype=bfloat16)
        return _ModnetPlan(
            th=th,
            tw=tw,
            img_arr=img_arr,
            img_bo=real_img_bo,
            alpha_bo=real_alpha_bo,
            steps=resolved_steps,
            runlist=runlist,
            act_bos=act_bos,
            runs=runs,
        )

    def _get_plan(self, th: int, tw: int) -> _ModnetPlan:
        plan = self._plans.get((th, tw))
        if plan is None:
            plan = self._build_plan(th, tw)
            self._plans[(th, tw)] = plan
        return plan

    def warmup(self, th: int, tw: int) -> None:
        self._get_plan(th, tw)

    def infer(self, img_nchw: np.ndarray) -> np.ndarray:
        """Run full 100% NPU MODNet forward pass from preprocessed NCHW float32 (1, 3, th, tw)."""
        _, _, th, tw = img_nchw.shape
        plan = self._get_plan(th, tw)

        t0 = time.perf_counter()
        # Convert (1, 3, th, tw) NCHW float32 -> (th, tw, 16) NHWC bfloat16 directly in mapped BO
        m_valid = th * tw
        nhwc_view = plan.img_arr[: m_valid * 16].reshape(th, tw, 16)
        nhwc_view[:, :, :3] = np.transpose(img_nchw[0], (1, 2, 0)).astype(bfloat16, copy=False)
        plan.img_bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        t_up = time.perf_counter()

        wait_for_npu_render_priority()
        with NPU_DISPATCH_LOCK:
            t_exec0 = time.perf_counter()
            if self._runlist_exec_fn is not None:
                try:
                    self._runlist_exec_fn(plan.runlist)
                except RuntimeError as exc:
                    if "conduit returned None" not in str(exc):
                        raise
                    self._runlist_exec_fn = None
                    plan.runlist.execute()
                    plan.runlist.wait()
            else:
                plan.runlist.execute()
                plan.runlist.wait()
            t_exec1 = time.perf_counter()

        plan.alpha_bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        alpha = np.frombuffer(plan.alpha_bo.map(), dtype=bfloat16)[:m_valid].astype(np.float32).reshape(th, tw)
        t_end = time.perf_counter()

        self.last_stats = {
            "dispatches": len(plan.steps),
            "upload_ms": (t_up - t0) * 1000.0,
            "npu_ms": (t_exec1 - t_exec0) * 1000.0,
            "download_ms": (t_end - t_exec1) * 1000.0,
            "total_ms": (t_end - t0) * 1000.0,
        }
        return np.ascontiguousarray(alpha, dtype=np.float32)

    def benchmark_steps(self, th: int, tw: int, iters: int = 5) -> list[dict[str, Any]]:
        """Profile every individual op inside the unified NPU graph on hardware."""
        plan = self._get_plan(th, tw)
        timings = [0.0] * len(plan.steps)
        bench_runs = []
        for st in plan.steps:
            r = pyxrt.run(self._xrt_kernel)
            r.set_arg(0, 3)
            r.set_arg(1, st.insts_bo)
            r.set_arg(2, st.n_insts)
            r.set_arg(3, st.a_bo)
            r.set_arg(4, st.b_bo)
            r.set_arg(5, st.c_bo)
            bench_runs.append(r)
        with NPU_DISPATCH_LOCK:
            for it in range(iters + 1):
                for idx, r in enumerate(bench_runs):
                    t0 = time.perf_counter()
                    r.start()
                    r.wait()
                    dt = (time.perf_counter() - t0) * 1000.0
                    if it > 0:
                        timings[idx] += dt
        return [
            {
                "name": st.name,
                "op": OP_NAMES.get(st.op, str(st.op)),
                "ms": timings[idx] / iters,
            }
            for idx, st in enumerate(plan.steps)
        ]

    def close(self) -> None:
        for plan in self._plans.values():
            plan.img_arr = np.empty((0,), dtype=bfloat16)
            plan.runlist = None  # type: ignore[assignment]
            plan.runs.clear()
            plan.steps.clear()
            plan.img_bo = None  # type: ignore[assignment]
            plan.alpha_bo = None  # type: ignore[assignment]
            plan.act_bos.clear()
        self._plans.clear()
        self._inst_cache.clear()
        self._wt_map.clear()
        self._weight_bos.clear()
        self._xrt_kernel = None
        self._hw_ctx = None
        self._device = None
        self._dispatch_kernel = None
        self._kernel_handle = None
