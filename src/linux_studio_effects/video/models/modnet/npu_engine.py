"""100% NPU1 execution engine for MODNet using a single unified 16-core XCLBIN."""

# Do NOT enable `from __future__ import annotations` in this module because
# IRON's `@iron.jit` inspects runtime `In`/`Out`/`DispatchTime` annotations.

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile
import time
from typing import Any, Callable

import aie.iron as iron
import aie.iron.kernels as kernels
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    DispatchTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    WorkerRuntimeBarrier,
)
from aie.iron.controlflow import constant, else_, if_, range_
from aie.iron.device.tile import Tile
from aie.utils import DefaultNPURuntime
from ml_dtypes import bfloat16
import numpy as np
import pyxrt

from linux_studio_effects.video.models.modnet.config import ModnetConfig
from linux_studio_effects.video.models.modnet.weights import ConvLayerWeights, ModnetWeights
from linux_studio_effects.video.models.video_depth_anything.npu_ops import (
    NPU_DISPATCH_LOCK,
    wait_for_npu_render_priority,
)

# Unified op codes handled by the 16-core XCLBIN
OP_MM = 0
OP_DW3X3 = 1
OP_IM2COL_UNION = 2
OP_IM2COL_KY = 3
OP_IM2COL_3CH = 4
OP_IBN_STATS = 5
OP_IBN_APPLY = 6
OP_UP2X = 7
OP_DOWNSAMPLE = 8
OP_ADD = 9
OP_SE_GAP = 10
OP_MUL_C = 11
OP_SIGMOID = 12
OP_SIGMOID_COL0 = 13

_OP_NAMES = {
    OP_MM: "mm",
    OP_DW3X3: "dw3x3",
    OP_IM2COL_UNION: "im2col_union",
    OP_IM2COL_KY: "im2col_ky",
    OP_IM2COL_3CH: "im2col_3ch",
    OP_IBN_STATS: "ibn_stats",
    OP_IBN_APPLY: "ibn_apply",
    OP_UP2X: "up2x",
    OP_DOWNSAMPLE: "downsample",
    OP_ADD: "add",
    OP_SE_GAP: "se_gap",
    OP_MUL_C: "mul_c",
    OP_SIGMOID: "sigmoid",
    OP_SIGMOID_COL0: "sigmoid_col0",
}

_COLS = 4
_ROWS = 4
_CORES = _COLS * _ROWS
_TILE_ELEMS = 1024
_TM = 32
_TK = 32
_TN = 32
_M_BLOCK = 128  # 4 rows * 32 pixels per column block
_DUMMY_TAIL_ELEMS = 16384  # Safe sinkhole tail (32 KB) appended to activation BOs


@lru_cache(maxsize=1)
def _load_runlist_exec_fn() -> Callable[[Any], None] | None:
    """Compile and load a tiny GIL-releasing xrt::runlist execute+wait helper."""
    src_path = Path(__file__).resolve().parent / "kernels" / "xrt_runlist_exec.cc"
    gxx = shutil.which("g++")
    if not src_path.is_file() or gxx is None:
        return None
    xrt_root = Path(os.environ["XILINX_XRT"]) if os.environ.get("XILINX_XRT") else Path(pyxrt.__file__).resolve().parents[1]
    xrt_inc = xrt_root / "include"
    xrt_lib = xrt_root / "lib"
    py_inc = sysconfig.get_path("include")
    if not (xrt_inc / "xrt" / "experimental" / "xrt_kernel.h").is_file() or not xrt_lib.is_dir() or not py_inc:
        return None

    src_bytes = src_path.read_bytes()
    tag = hashlib.sha256(src_bytes + str(xrt_root).encode("utf-8")).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "linux_studio_effects"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "linux_studio_effects"
        cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"_xrt_runlist_exec_{tag}.so"
    if not so_path.is_file():
        tmp_so = cache_dir / f"_xrt_runlist_exec_{tag}.{os.getpid()}.tmp.so"
        cmd = [
            gxx,
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{py_inc}",
            f"-I{xrt_inc}",
            str(src_path),
            f"-L{xrt_lib}",
            "-lxrt_coreutil",
            f"-Wl,-rpath,{xrt_lib}",
            "-o",
            str(tmp_so),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not tmp_so.is_file():
                tmp_so.unlink(missing_ok=True)
                return None
            os.replace(tmp_so, so_path)
        except OSError:
            tmp_so.unlink(missing_ok=True)
            return None

    try:
        spec = importlib.util.spec_from_file_location("_xrt_runlist_exec", str(so_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "runlist_exec_wait", None)
        return fn if callable(fn) else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load_unified_kernel_src() -> str:
    kernel_path = Path(__file__).resolve().parent / "kernels" / "modnet_unified.cc"
    return kernel_path.read_text(encoding="utf-8")


def _align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _act_mode_int(relu_mode: str | None) -> int:
    if relu_mode == "relu":
        return 1
    if relu_mode == "relu6":
        return 2
    return 0


def _sub_clamp0(a, b):
    is_idx = hasattr(a, "type") and str(a.type) == "index"
    z = constant(0, index=True) if is_idx else constant(0)
    if isinstance(b, int):
        b = constant(b, index=True) if is_idx else constant(b)
    elif hasattr(a, "type") and hasattr(b, "type") and str(a.type) != str(b.type):
        from aie.extras.dialects.arith import ScalarValue
        b = ScalarValue(arith.index_cast(a.type, b))
    return arith.select(a < b, z, a - b)


def _clamp_max_idx(val, hi):
    if hasattr(val, "type") and hasattr(hi, "type") and str(val.type) != str(hi.type):
        from aie.extras.dialects.arith import ScalarValue
        hi = ScalarValue(arith.index_cast(val.type, hi))
    return arith.select(val > hi, hi, val)


def _select(cond, tval, fval):
    if hasattr(tval, "type") and hasattr(fval, "type") and str(tval.type) != str(fval.type):
        from aie.extras.dialects.arith import ScalarValue
        fval = ScalarValue(arith.index_cast(tval.type, fval))
    return arith.select(cond, tval, fval)


def _clamp0_i32(val):
    return _sub_clamp0(val, 0)


def _clamp_max_i32(val, hi):
    return _clamp_max_idx(val, hi)


def _pack_b_tiles_mm32(w_nk: np.ndarray, k_pad: int, n_pad: int) -> np.ndarray:
    """Pack dense weight matrix W (N_out, K_in) into AIE2 dims.B bf16 order."""
    n_out, k_in = w_nk.shape
    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_out, :k_in] = w_nk.astype(np.float32, copy=False)
    bt = w_pad.T  # (K_pad, N_pad)
    kd = k_pad // _TK
    nd = n_pad // _TN
    tiles = bt.reshape(kd, _TK, nd, _TN).transpose(2, 0, 1, 3)
    # Match AIE2 mmul(4x8x4) bf16 B-tile layout: (4_kb, 8_k, 8_nb, 4_n) -> (nd, kd, 4_kb, 8_nb, 8_k, 4_n)
    packed = tiles.reshape(nd, kd, 4, 8, 8, 4).transpose(0, 1, 2, 4, 3, 5).reshape(-1)
    return np.ascontiguousarray(packed, dtype=bfloat16)


def _pack_dense_weights(
    w_nk: np.ndarray,
    bias: np.ndarray | None,
    *,
    k_pad: int,
    n_pad: int,
) -> tuple[np.ndarray, int]:
    """Pack dense weights + optional bias (2048 bf16 tail) into flat bf16."""
    wt = _pack_b_tiles_mm32(w_nk, k_pad, n_pad)
    if bias is not None:
        b_pad = np.zeros((2048,), dtype=np.float32)
        b_pad[: len(bias)] = bias.astype(np.float32, copy=False)
        return np.concatenate([wt, np.ascontiguousarray(b_pad, dtype=bfloat16)]), 1
    return wt, 0


def _pack_dw_weights(dw: ConvLayerWeights, c_pad: int) -> np.ndarray:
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
    buf = np.zeros((n_quads, _TILE_ELEMS), dtype=np.float32)
    for cg in range(n_cg_valid):
        q, r = divmod(cg, 4)
        c0, c1 = cg * 16, (cg + 1) * 16
        off = r * 160
        buf[q, off : off + 16] = b[c0:c1]
        for tap_idx in range(9):
            t_off = off + (tap_idx + 1) * 16
            buf[q, t_off : t_off + 16] = w_o9[c0:c1, tap_idx]
    return np.ascontiguousarray(buf.reshape(-1), dtype=bfloat16)


def _permute_conv_weights(layer: ConvLayerWeights, layout_kind: str) -> tuple[np.ndarray, int]:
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
        return w_flat, _align_up(w_flat.shape[1], 32)
    w_chunks = w4.reshape(n_out, k_total, c_in_total // 32, 32)
    w_perm = w_chunks.transpose(0, 2, 1, 3).reshape(n_out, -1)
    return w_perm, _align_up(w_perm.shape[1], 32)


@lru_cache(maxsize=1)
def _build_unified_modnet_spec():
    """Compile and cache the single unified 16-core MODNet IRON CallableDesign."""
    iron.ensure_current_device()
    dev = iron.get_current_device()
    kernel_src = _load_unified_kernel_src()
    max_buf = 64 * 1024 * 1024

    @iron.jit
    def modnet_unified(
        A: In,
        B: In,
        C: Out,
        *,
        op: DispatchTime[np.int32],
        d0: DispatchTime[np.int32],
        d1: DispatchTime[np.int32],
        d2: DispatchTime[np.int32],
        d3: DispatchTime[np.int32],
        d4: DispatchTime[np.int32],
        d5: DispatchTime[np.int32],
        d6: DispatchTime[np.int32],
        d7: DispatchTime[np.int32],
        d8: DispatchTime[np.int32],
        d9: DispatchTime[np.int32],
        d10: DispatchTime[np.int32],
        d11: DispatchTime[np.int32],
    ):
        mm_k = kernels.mm(
            dim_m=_TM,
            dim_k=_TK,
            dim_n=_TN,
            input_dtype=bfloat16,
            output_dtype=np.float32,
            round_conv_even=True,
        )
        t1k = np.ndarray[(1024,), np.dtype[bfloat16]]
        t1kf = np.ndarray[(1024,), np.dtype[np.float32]]
        t4k = np.ndarray[(4096,), np.dtype[bfloat16]]
        t6k = np.ndarray[(6144,), np.dtype[bfloat16]]
        t12k = np.ndarray[(12288,), np.dtype[bfloat16]]
        t256f = np.ndarray[(512,), np.dtype[np.float32]]
        t128f = np.ndarray[(128,), np.dtype[np.float32]]
        rtp_ty = np.ndarray[(12,), np.dtype[np.int32]]

        cpy_k = ExternalFunction(
            "modnet_copy_1024_off",
            source_string=kernel_src,
            arg_types=[t1k, t12k, np.int32],
            compile_flags=["-Oz"],
        )
        obj = cpy_k.object_file
        zero_k = obj.bind("modnet_zero_1024f", [t1kf])
        cpy1_k = obj.bind("modnet_copy_1024", [t1k, t1k])
        drn_k = obj.bind("modnet_drain_1024_off", [t6k, np.int32, t1k])
        pk_k = obj.bind("modnet_pack_a_32x32", [t1k, t1k])
        ep_k = obj.bind(
            "modnet_bias_act_unpack_32x32",
            [t1kf, t12k, t1k, np.int32, np.int32, np.int32],
        )
        dw_k = obj.bind(
            "modnet_dw_strip",
            [t12k, t1k, t6k, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32],
        )
        ibz_k = obj.bind("modnet_ibn_stats_zero", [t256f])
        ibc_k = obj.bind("modnet_ibn_stats_chunk", [t12k, t256f, np.int32, np.int32])
        ibp_k = obj.bind("modnet_ibn_stats_pack", [t256f, t1k])
        iba_acc_k = obj.bind("modnet_ibn_stats_accum_tile", [t1k, t256f])
        ibf_k = obj.bind("modnet_ibn_finalize", [t256f, t128f, t128f, np.int32, np.int32, np.int32])
        stream_k = obj.bind(
            "modnet_stream_op",
            [np.int32, t12k, t6k, t128f, t128f, np.int32, np.int32, np.int32, np.int32],
        )
        im_op_k = obj.bind(
            "modnet_im2col_op",
            [
                np.int32,
                t12k,
                t1k,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
            ],
        )
        add_k = obj.bind("modnet_add_1024", [t12k, t1k, t6k])
        mul_k = obj.bind("modnet_mul_c_1024", [t1k, t12k, t1k, np.int32, np.int32])
        col0_k = obj.bind("modnet_extract_col0_32px", [t1k, t12k, np.int32])

        A_l3l2, B_l3l2, B_l2l1, C_l2l3 = [], [], [], []
        A_l2l1 = []
        C_l1l2 = [[] for _ in range(_ROWS)]
        for col in range(_COLS):
            mt = Tile(col, 1)
            af = ObjectFifo(t4k, name=f"A32_{col}", depth=2)
            A_l3l2.append(af)
            A_l2l1.append(
                af.cons().split(
                    [_TILE_ELEMS * i for i in range(_ROWS)],
                    tile=mt,
                    obj_types=[t1k] * _ROWS,
                    names=[f"A21_{col}_{i}" for i in range(_ROWS)],
                    depths=[2] * _ROWS,
                )
            )
            bf = ObjectFifo(t1k, name=f"B32_{col}", depth=2)
            B_l3l2.append(bf)
            B_l2l1.append(bf.cons().forward(tile=mt, obj_type=t1k, name=f"B21_{col}"))
            cf = ObjectFifo(t4k, name=f"C23_{col}", depth=2)
            C_l2l3.append(cf)
            ct = cf.prod().join(
                [_TILE_ELEMS * i for i in range(_ROWS)],
                tile=mt,
                obj_types=[t1k] * _ROWS,
                names=[f"C12_{col}_{i}" for i in range(_ROWS)],
                depths=[2] * _ROWS,
            )
            for r in range(_ROWS):
                C_l1l2[r].append(ct[r])

        rtps = [[Buffer(rtp_ty, name=f"r_{r}_{c}", use_write_rtp=True) for c in range(_COLS)] for r in range(_ROWS)]
        bars = [[WorkerRuntimeBarrier() for _ in range(_COLS)] for r in range(_ROWS)]
        accs = [[Buffer(t1kf, name=f"acc_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        apacks = [[Buffer(t1k, name=f"ap_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        ibufs = [[Buffer(t12k, name=f"ib_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        obufs = [[Buffer(t6k, name=f"ob_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        sbufs = [[Buffer(t256f, name=f"sb_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        scs = [[Buffer(t128f, name=f"sc_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]
        shs = [[Buffer(t128f, name=f"sh_{r}_{c}") for c in range(_COLS)] for r in range(_ROWS)]

        def core_fn(
            ain,
            bin_,
            cout,
            ac,
            ap,
            ib,
            ob,
            sb,
            scb,
            shb,
            r,
            b,
            zf,
            pkf,
            mmf,
            epf,
            cpyf,
            cpy1f,
            drnf,
            dwf,
            ibzf,
            ibcf,
            ibpf,
            ibaaccf,
            ibff,
            streamf,
            imopf,
            addf,
            mulf,
            col0f,
        ):
            b.wait_for_value(1)
            mode = r[0]
            p0 = r[1]
            p1 = r[2]
            p2 = r[3]
            p3 = r[4]
            p4 = r[5]
            p5 = r[6]
            p6 = r[7]
            p7 = r[8]
            p8 = r[9]
            p9 = r[10]
            p10 = r[11]
            b.release_with_value(1)

            # OP_MM (0)
            with if_(mode == OP_MM) as b0:
                with if_(p0 > 0):
                    with if_(p4 > 0):
                        for ti in range_(2):
                            be = bin_.acquire(1)
                            cpyf(be, ib, ti)
                            bin_.release(1)
                    for _ in range_(p0):
                        for ni in range_(p2):
                            zf(ac)
                            for _ in range_(p1):
                                ae = ain.acquire(1)
                                be = bin_.acquire(1)
                                pkf(ae, ap)
                                ain.release(1)
                                mmf(ap, be, ac)
                                bin_.release(1)
                            ce = cout.acquire(1)
                            epf(ac, ib, ce, ni * 32, p3, p4)
                            cout.release(1)
            with else_(b0):
                # OP_IM2COL_UNION (2), OP_IM2COL_KY (3), OP_IM2COL_3CH (4) unified in C++ mt_idx!
                with if_(arith.andi(mode >= OP_IM2COL_UNION, mode <= OP_IM2COL_3CH)) as bim:
                    is_3ch = mode == OP_IM2COL_3CH
                    is_ky = mode == OP_IM2COL_KY
                    n_c = _select(is_3ch, constant(1), p10)
                    n_ky_o = _select(is_3ch, _select(p8 == 0, constant(1), constant(3)), _select(is_ky, p7, constant(1)))
                    n_ky_i = _select(is_ky, constant(1), p7)
                    nt_b = _select(is_3ch, p6, p8)
                    mt0 = _select(is_3ch, p7, p9)
                    for wi in range_(p0):
                        mt_idx = mt0 + wi * 16
                        for _ in range_(n_c):
                            for kyo in range_(n_ky_o):
                                for ti in range_(nt_b):
                                    be = bin_.acquire(1)
                                    cpyf(be, ib, ti)
                                    bin_.release(1)
                                with if_(is_3ch) as b3ch:
                                    imopf(mode, ib, ap, p1, p2, p3, p4, p5, p8, mt_idx, kyo, 0, 0)
                                with else_(b3ch):
                                    ky_off = _select(is_ky, kyo, constant(0))
                                    for kyi in range_(n_ky_i):
                                        ky = _select(is_ky, kyo, kyi)
                                        for kx in range_(p7):
                                            ce = cout.acquire(1)
                                            imopf(mode, ib, ce, p1, p2, p3, p4, p5, p6, mt_idx, ky_off, ky, kx)
                                            cout.release(1)
                            with if_(is_3ch):
                                ce = cout.acquire(1)
                                cpy1f(ap, ce)
                                cout.release(1)
                with else_(bim):
                    # OP_MUL_C (11) - zero-copy stream
                    with if_(mode == OP_MUL_C) as b11:
                        with if_(p0 > 0):
                            for ti in range_(2):
                                be = bin_.acquire(1)
                                cpyf(be, ib, ti)
                                bin_.release(1)
                        for wi in range_(p0):
                            t_idx = p2 + wi * 16
                            ae = ain.acquire(1)
                            ce = cout.acquire(1)
                            mulf(ae, ib, ce, p1, t_idx)
                            ain.release(1)
                            cout.release(1)
                    with else_(b11):
                            # OP_IBN_STATS (5)
                            with if_(mode == OP_IBN_STATS) as b5:
                                ibzf(sb)
                                for wi in range_(p0):
                                    for ti in range_(p1):
                                        ae = ain.acquire(1)
                                        cpyf(ae, ib, ti)
                                        ain.release(1)
                                    ve = _select(wi < p0 - 1, p3, p4)
                                    ibcf(ib, sb, p2, ve)
                                ce = cout.acquire(1)
                                ibpf(sb, ce)
                                cout.release(1)
                            with else_(b5):
                                # Unified OP_STREAM: DW3X3(1), IBN_APPLY(6), UP2X(7), DOWNSAMPLE(8), ADD(9), SE_GAP(10), SIGMOID(12), SIGMOID_COL0(13)
                                with if_(mode == OP_IBN_APPLY):
                                    with if_(p0 > 0):
                                        ibzf(sb)
                                        for _ in range_(16):
                                            be = bin_.acquire(1)
                                            ibaaccf(be, sb)
                                            bin_.release(1)
                                        ibff(sb, scb, shb, p3, p4, p2)

                                # Shared outer loop p0, inner cg/sub loop n_sub (p9 for DW, p8 for UP2X, p5 for DOWNSAMPLE, else 1)
                                n_sub = _select(
                                    mode == OP_DW3X3,
                                    p9,
                                    _select(mode == OP_UP2X, p8, _select(mode == OP_DOWNSAMPLE, p5, constant(1))),
                                )
                                nt_in = _select(
                                    arith.ori(mode == OP_ADD, mode == OP_SIGMOID),
                                    constant(1),
                                    _select(
                                        mode == OP_SE_GAP,
                                        p2,
                                        _select(
                                            mode == OP_DOWNSAMPLE,
                                            p1 * 2,
                                            _select(mode == OP_SIGMOID_COL0, constant(0), p1),
                                        ),
                                    ),
                                )
                                nt_out = _select(
                                    mode >= OP_ADD,
                                    constant(1),
                                    _select(mode == OP_IBN_APPLY, p1, p2),
                                )

                                for wi in range_(p0):
                                    for sub_i in range_(n_sub):
                                        for ti in range_(nt_in):
                                            ae = ain.acquire(1)
                                            cpyf(ae, ib, ti)
                                            ain.release(1)
                                        with if_(mode == OP_DW3X3) as s1:
                                            oh_sub = constant(0) - p8
                                            ys_dw = _select(p8 < 0, p7 + wi * p10 + sub_i * oh_sub * 65537, p7 + wi * p10)
                                            be = bin_.acquire(1)
                                            dwf(ib, be, ob, p3, p4, p5, p6, ys_dw, p8)
                                            bin_.release(1)
                                        with else_(s1):
                                            with if_(mode == OP_ADD) as s5:
                                                a2 = ain.acquire(1)
                                                addf(ib, a2, ob)
                                                ain.release(1)
                                            with else_(s5):
                                                with if_(mode == OP_SIGMOID_COL0):
                                                    for t in range_(32):
                                                        ae = ain.acquire(1)
                                                        col0f(ae, ib, t)
                                                        ain.release(1)
                                                ys_up = p9 + (p6 + wi * p7) * p5
                                                sa0 = _select(mode == OP_UP2X, p3, p1)
                                                sa1 = _select(mode == OP_UP2X, p4, _select(mode == OP_DOWNSAMPLE, sub_i, p2))
                                                sa2 = _select(mode == OP_DOWNSAMPLE, p3, ys_up)
                                                sa3 = _select(mode == OP_DOWNSAMPLE, p4, p5)
                                                streamf(mode, ib, ob, scb, shb, sa0, sa1, sa2, sa3)
                                        skip_drain = arith.andi(
                                            arith.ori(mode == OP_DOWNSAMPLE, arith.andi(mode == OP_DW3X3, p8 < 0)),
                                            sub_i + 1 < n_sub,
                                        )
                                        n_drain = _select(skip_drain, constant(0), nt_out)
                                        for ti in range_(n_drain):
                                            ce = cout.acquire(1)
                                            drnf(ob, ti, ce)
                                            cout.release(1)

        workers = [
            Worker(
                core_fn,
                [
                    A_l2l1[c][r].cons(),
                    B_l2l1[c].cons(),
                    C_l1l2[r][c].prod(),
                    accs[r][c],
                    apacks[r][c],
                    ibufs[r][c],
                    obufs[r][c],
                    sbufs[r][c],
                    scs[r][c],
                    shs[r][c],
                    rtps[r][c],
                    bars[r][c],
                    zero_k,
                    pk_k,
                    mm_k,
                    ep_k,
                    cpy_k,
                    cpy1_k,
                    drn_k,
                    dw_k,
                    ibz_k,
                    ibc_k,
                    ibp_k,
                    iba_acc_k,
                    ibf_k,
                    stream_k,
                    im_op_k,
                    add_k,
                    mul_k,
                    col0_k,
                ],
                tile=Tile(c, r + 2),
                stack_size=0xD00,
            )
            for r in range(_ROWS)
            for c in range(_COLS)
        ]

        A_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(A_l3l2)]
        B_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(B_l3l2)]
        C_conses = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(C_l2l3)]

        def seq(Ah, Bh, Ch, opd, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, *handles):
            Ahs = handles[0:4]
            Bhs = handles[4:8]
            Chs = handles[8:12]

            def emit_wave_fn(n_items, depth, fn_step):
                n_full = n_items // 4
                tail = n_items % 4
                with if_(n_full > 0):
                    for mb, tg in TaskGroup.pipelined(n_full, depth=depth):
                        for c in range(_COLS):
                            fn_step(mb * 4 + c, c, tg)
                with if_(tail > 0):
                    for tval in (1, 2, 3):
                        with if_(tail == tval):
                            tg = TaskGroup()
                            for c in range(tval):
                                fn_step(n_full * 4 + c, c, tg)
                            tg.finish()

            def emit_loop_waves(n_items, fn_block):
                n_full = n_items // 4
                tail = n_items % 4
                with if_(n_full > 0):
                    for mb in range_(n_full):
                        fn_block(4, lambda c: mb * 4 + c)
                with if_(tail > 0):
                    for tval in (1, 2, 3):
                        with if_(tail == tval):
                            fn_block(tval, lambda c, nf=n_full: nf * 4 + c)

            # 0: OP_MM -> p0=NB, p1=Kd, p2=Nd, p3=act_mode, p4=has_bias, p5=bias_off, p6=K_pad, p7=N_pad
            with if_(opd == OP_MM) as o0:
                for r in range(_ROWS):
                    for c in range(_COLS):
                        rtps[r][c][0] = OP_MM
                        rtps[r][c][1] = (p0 - c + 3) // 4
                        rtps[r][c][2] = p1
                        rtps[r][c][3] = p2
                        rtps[r][c][4] = p3
                        rtps[r][c][5] = p4
                        bars[r][c].set(1)
                with if_(p4 > 0):
                    b_bias_tap = TensorAccessPattern((max_buf,), offset=p5, sizes=[2, 1024], strides=[1024, 1])
                    for tval in (1, 2, 3):
                        with if_(p0 == tval):
                            tg0 = TaskGroup()
                            for c in range(tval):
                                Bhs[c].fill(Bh, tap=b_bias_tap, wait=True, group=tg0)
                            tg0.finish()
                    with if_(p0 >= 4):
                        tg0 = TaskGroup()
                        for c in range(_COLS):
                            Bhs[c].fill(Bh, tap=b_bias_tap, wait=True, group=tg0)
                        tg0.finish()
                bt_tap = TensorAccessPattern((max_buf,), offset=0, sizes=[p2, p1, 1024], strides=[p1 * 1024, 1024, 1])

                def step_mm(blk, c, tg):
                    at_tap = TensorAccessPattern(
                        (max_buf,),
                        offset=blk * _M_BLOCK * p6,
                        sizes=[p2, p1, _M_BLOCK, 32],
                        strides=[0, 32, p6, 1],
                    )
                    ct_tap = TensorAccessPattern(
                        (max_buf,),
                        offset=blk * _M_BLOCK * p7,
                        sizes=[p2, _M_BLOCK, 32],
                        strides=[32, p7, 1],
                    )
                    Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                    Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)
                    Bhs[c].fill(Bh, tap=bt_tap, wait=True, group=tg)

                emit_wave_fn(p0, 2, step_mm)

            with else_(o0):
                # 1: OP_DW3X3
                with if_(opd == OP_DW3X3) as o1:
                    with if_(p5 < 0) as o1_rsub:
                        oh_sub = constant(0) - p5
                        n_rsub = p6
                        oh_full = oh_sub * n_rsub
                        cg0 = p11 % 16
                        ys0 = p11 // 16
                        for r in range(_ROWS):
                            for c in range(_COLS):
                                rtps[r][c][0] = OP_DW3X3
                                rtps[r][c][1] = (p7 - c + 3) // 4
                                rtps[r][c][2] = p9
                                rtps[r][c][3] = p10
                                rtps[r][c][4] = p0
                                rtps[r][c][5] = p1
                                rtps[r][c][6] = p3
                                rtps[r][c][7] = p4 + r * 4
                                rtps[r][c][8] = ys0 + c * oh_full
                                rtps[r][c][9] = p5
                                rtps[r][c][10] = n_rsub
                                rtps[r][c][11] = 4 * oh_full
                                bars[r][c].set(1)

                        def dw_rsub_strip(n_act, blk_fn):
                            tg_c = TaskGroup()
                            for c in range(n_act):
                                s_idx = blk_fn(c)
                                ys = ys0 + s_idx * oh_full
                                c_tap = TensorAccessPattern(
                                    (max_buf,),
                                    offset=ys * p3 * p8 + cg0 * 64,
                                    sizes=[p10, 4, 64, 16],
                                    strides=[64 * p8, 16, p8, 1],
                                )
                                Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg_c)
                            w_tap = TensorAccessPattern((max_buf,), offset=cg0 * 1024, sizes=[1024], strides=[1])
                            for rs, tg in TaskGroup.pipelined(n_rsub, depth=1):
                                for c in range(n_act):
                                    s_idx = blk_fn(c)
                                    ys_sub = ys0 + s_idx * oh_full + rs * oh_sub
                                    iy0 = _sub_clamp0(ys_sub * p4, 1)
                                    a_tap = TensorAccessPattern(
                                        (max_buf,),
                                        offset=iy0 * p1 * p8 + cg0 * 64,
                                        sizes=[p9, 4, 64, 16],
                                        strides=[64 * p8, 16, p8, 1],
                                    )
                                    Bhs[c].fill(Bh, tap=w_tap, wait=True, group=tg)
                                    Ahs[c].fill(Ah, tap=a_tap, wait=True, group=tg)
                            tg_c.finish()

                        emit_loop_waves(p7, dw_rsub_strip)
                    with else_(o1_rsub):
                        with if_(p7 >= 2) as o1_mode:
                            for r in range(_ROWS):
                                for c in range(_COLS):
                                    rtps[r][c][0] = OP_DW3X3
                                    rtps[r][c][1] = (p7 - c + 3) // 4
                                    rtps[r][c][2] = p9
                                    rtps[r][c][3] = p10
                                    rtps[r][c][4] = p0
                                    rtps[r][c][5] = p1
                                    rtps[r][c][6] = p3
                                    rtps[r][c][7] = p4 + r * 4
                                    rtps[r][c][8] = p11 + c * p5
                                    rtps[r][c][9] = p5
                                    rtps[r][c][10] = p6
                                    rtps[r][c][11] = 4 * p5
                                    bars[r][c].set(1)

                            def dw_block_strip(n_act, blk_fn):
                                for cg_q, tg in TaskGroup.pipelined(p6, depth=1):
                                    cg0 = cg_q * 4
                                    w_tap = TensorAccessPattern((max_buf,), offset=cg_q * 1024, sizes=[1024], strides=[1])
                                    for c in range(n_act):
                                        s_idx = blk_fn(c)
                                        ys = p11 + s_idx * p5
                                        iy0 = _sub_clamp0(ys * p4, 1)
                                        a_tap = TensorAccessPattern(
                                            (max_buf,),
                                            offset=iy0 * p1 * p8 + cg0 * 16,
                                            sizes=[p9, 4, 64, 16],
                                            strides=[64 * p8, 16, p8, 1],
                                        )
                                        c_tap = TensorAccessPattern(
                                            (max_buf,),
                                            offset=ys * p3 * p8 + cg0 * 16,
                                            sizes=[p10, 4, 64, 16],
                                            strides=[64 * p8, 16, p8, 1],
                                        )
                                        Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                        Bhs[c].fill(Bh, tap=w_tap, wait=True, group=tg)
                                        Ahs[c].fill(Ah, tap=a_tap, wait=True, group=tg)

                            emit_loop_waves(p7, dw_block_strip)
                        with else_(o1_mode):
                            for r in range(_ROWS):
                                for c in range(_COLS):
                                    rtps[r][c][0] = OP_DW3X3
                                    rtps[r][c][1] = (p6 - c + 3) // 4
                                    rtps[r][c][2] = p9
                                    rtps[r][c][3] = p10
                                    rtps[r][c][4] = p0
                                    rtps[r][c][5] = p1
                                    rtps[r][c][6] = p3
                                    rtps[r][c][7] = p4 + r * 4
                                    rtps[r][c][8] = p11
                                    rtps[r][c][9] = p5
                                    rtps[r][c][10] = 1
                                    rtps[r][c][11] = 0
                                    bars[r][c].set(1)

                            def step_dw_cg(cg_q, c, tg):
                                cg0 = cg_q * 4
                                w_tap = TensorAccessPattern((max_buf,), offset=cg_q * 1024, sizes=[1024], strides=[1])
                                iy0 = _sub_clamp0(p11 * p4, 1)
                                a_tap = TensorAccessPattern(
                                    (max_buf,),
                                    offset=iy0 * p1 * p8 + cg0 * 16,
                                    sizes=[p9, 4, 64, 16],
                                    strides=[64 * p8, 16, p8, 1],
                                )
                                c_tap = TensorAccessPattern(
                                    (max_buf,),
                                    offset=p11 * p3 * p8 + cg0 * 16,
                                    sizes=[p10, 4, 64, 16],
                                    strides=[64 * p8, 16, p8, 1],
                                )
                                Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                Bhs[c].fill(Bh, tap=w_tap, wait=True, group=tg)
                                Ahs[c].fill(Ah, tap=a_tap, wait=True, group=tg)

                            emit_wave_fn(p6, 1, step_dw_cg)
                with else_(o1):
                    # 2: OP_IM2COL_UNION
                    with if_(opd == OP_IM2COL_UNION) as o2:
                        src_c_pad = p9 * 32
                        n_taps = p6 * p6
                        for r in range(_ROWS):
                            for c in range(_COLS):
                                rtps[r][c][0] = OP_IM2COL_UNION
                                rtps[r][c][1] = (p7 - c + 3) // 4
                                rtps[r][c][2] = p0
                                rtps[r][c][3] = p1
                                rtps[r][c][4] = p2
                                rtps[r][c][5] = p3
                                rtps[r][c][6] = p4
                                rtps[r][c][7] = p5
                                rtps[r][c][8] = p6
                                rtps[r][c][9] = p8
                                rtps[r][c][10] = c * 4 + r
                                rtps[r][c][11] = p9
                                bars[r][c].set(1)

                        def im_union_block(n_act, blk_fn):
                            for cg, tg in TaskGroup.pipelined(p9, depth=1):
                                for c in range(n_act):
                                    blk = blk_fn(c)
                                    oy_blk = (blk * _M_BLOCK) // p2
                                    iy_base = _sub_clamp0(oy_blk * p4, p5)
                                    c_tap = TensorAccessPattern(
                                        (max_buf,),
                                        offset=blk * _M_BLOCK * p11 + p10 + cg * n_taps * 32,
                                        sizes=[n_taps, _M_BLOCK, 32],
                                        strides=[32, p11, 1],
                                    )
                                    b_tap = TensorAccessPattern(
                                        (max_buf,),
                                        offset=iy_base * p1 * src_c_pad + cg * 32,
                                        sizes=[p8, 32, 32],
                                        strides=[32 * src_c_pad, src_c_pad, 1],
                                    )
                                    Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                    Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)

                        emit_loop_waves(p7, im_union_block)
                    with else_(o2):
                        # 3: OP_IM2COL_KY
                        with if_(opd == OP_IM2COL_KY) as o3:
                            src_c_pad = p9 * 32
                            n_taps = p6 * p6
                            for r in range(_ROWS):
                                for c in range(_COLS):
                                    rtps[r][c][0] = OP_IM2COL_KY
                                    rtps[r][c][1] = (p7 - c + 3) // 4
                                    rtps[r][c][2] = p0
                                    rtps[r][c][3] = p1
                                    rtps[r][c][4] = p2
                                    rtps[r][c][5] = p3
                                    rtps[r][c][6] = p4
                                    rtps[r][c][7] = p5
                                    rtps[r][c][8] = p6
                                    rtps[r][c][9] = p8
                                    rtps[r][c][10] = c * 4 + r
                                    rtps[r][c][11] = p9
                                    bars[r][c].set(1)

                            def im_ky_block(n_act, blk_fn):
                                n_s_rows = (p8 * 1024) // (p1 * src_c_pad)
                                with if_(p5 < 0) as bs2:
                                    for cg in range_(p9):
                                        for ky, tg in TaskGroup.pipelined(p6, depth=2):
                                            for c in range(n_act):
                                                blk = blk_fn(c)
                                                oy_blk = (blk * _M_BLOCK) // p2
                                                raw_iy = oy_blk * p4 + ky
                                                iy_b_s2 = _select(raw_iy < 1, constant(1), _sub_clamp0(raw_iy, 1))
                                                c_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=blk * _M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32,
                                                    sizes=[p6, _M_BLOCK, 32],
                                                    strides=[32, p11, 1],
                                                )
                                                b_tap_s2 = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=iy_b_s2 * p1 * src_c_pad + cg * 32,
                                                    sizes=[n_s_rows, p1, 32],
                                                    strides=[p4 * p1 * src_c_pad, src_c_pad, 1],
                                                )
                                                Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                                Bhs[c].fill(Ah, tap=b_tap_s2, wait=True, group=tg)
                                with else_(bs2):
                                    for cg in range_(p9):
                                        for ky, tg in TaskGroup.pipelined(p6, depth=2):
                                            for c in range(n_act):
                                                blk = blk_fn(c)
                                                oy_blk = (blk * _M_BLOCK) // p2
                                                iy_base = _sub_clamp0(oy_blk * p4 + ky, p5)
                                                c_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=blk * _M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32,
                                                    sizes=[p6, _M_BLOCK, 32],
                                                    strides=[32, p11, 1],
                                                )
                                                b_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=iy_base * p1 * src_c_pad + cg * 32,
                                                    sizes=[p8, 32, 32],
                                                    strides=[32 * src_c_pad, src_c_pad, 1],
                                                )
                                                Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                                Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)

                            emit_loop_waves(p7, im_ky_block)
                        with else_(o3):
                            # 4: OP_IM2COL_3CH
                            with if_(opd == OP_IM2COL_3CH) as o4:
                                for r in range(_ROWS):
                                    for c in range(_COLS):
                                        rtps[r][c][0] = OP_IM2COL_3CH
                                        rtps[r][c][1] = (p5 - c + 3) // 4
                                        rtps[r][c][2] = p0
                                        rtps[r][c][3] = p1
                                        rtps[r][c][4] = p2
                                        rtps[r][c][5] = p3
                                        rtps[r][c][6] = p4
                                        rtps[r][c][7] = p6
                                        rtps[r][c][8] = c * 4 + r
                                        rtps[r][c][9] = p7
                                        bars[r][c].set(1)
                                with if_(p7 == 0) as o4_mode:
                                    def step_im3_full(blk, c, tg):
                                        oy_blk = (blk * _M_BLOCK) // p2
                                        iy_base = _sub_clamp0(oy_blk * p4, 1)
                                        c_tap = TensorAccessPattern((max_buf,), offset=blk * _M_BLOCK * p9 + p8, sizes=[_M_BLOCK, 32], strides=[p9, 1])
                                        b_tap = TensorAccessPattern((max_buf,), offset=iy_base * p1 * 16, sizes=[p6 * 1024], strides=[1])
                                        Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                        Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)

                                    emit_wave_fn(p5, 2, step_im3_full)
                                with else_(o4_mode):
                                    def im3_ky_block(n_act, blk_fn):
                                        n_s_rows = (p6 * 1024) // (p1 * 16)
                                        tg_c = TaskGroup()
                                        for c in range(n_act):
                                            blk = blk_fn(c)
                                            c_tap = TensorAccessPattern((max_buf,), offset=blk * _M_BLOCK * p9 + p8, sizes=[_M_BLOCK, 32], strides=[p9, 1])
                                            Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg_c)
                                        with if_(p7 < 0) as b3s2:
                                            for ky, tg in TaskGroup.pipelined(3, depth=2):
                                                for c in range(n_act):
                                                    blk = blk_fn(c)
                                                    oy_blk = (blk * _M_BLOCK) // p2
                                                    raw_iy = oy_blk * p4 + ky
                                                    iy_b_s2 = _select(raw_iy < 1, constant(1), _sub_clamp0(raw_iy, 1))
                                                    b_tap = TensorAccessPattern(
                                                        (max_buf,),
                                                        offset=iy_b_s2 * p1 * 16,
                                                        sizes=[n_s_rows, p1, 16],
                                                        strides=[p4 * p1 * 16, 16, 1],
                                                    )
                                                    Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)
                                        with else_(b3s2):
                                            for ky, tg in TaskGroup.pipelined(3, depth=2):
                                                for c in range(n_act):
                                                    blk = blk_fn(c)
                                                    oy_blk = (blk * _M_BLOCK) // p2
                                                    iy_base = _sub_clamp0(oy_blk * p4 + ky, 1)
                                                    b_tap = TensorAccessPattern((max_buf,), offset=iy_base * p1 * 16, sizes=[p6 * 1024], strides=[1])
                                                    Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)
                                        tg_c.finish()

                                    emit_loop_waves(p5, im3_ky_block)
                            with else_(o4):
                                # 5: OP_IBN_STATS: p0=Mt_valid, p1=NB, p2=tp, p3=C_pad, p4=M_valid
                                with if_(opd == OP_IBN_STATS) as o5:
                                    for r in range(_ROWS):
                                        for c in range(_COLS):
                                            n_blk_c = (p1 - c + 3) // 4
                                            mt_last = (c + (n_blk_c - 1) * 4) * 4 + r
                                            rem_px = _clamp_max_i32(_clamp0_i32(p4 - mt_last * 32), constant(32))
                                            rtps[r][c][0] = OP_IBN_STATS
                                            rtps[r][c][1] = n_blk_c
                                            rtps[r][c][2] = p2
                                            rtps[r][c][3] = p3
                                            rtps[r][c][4] = 32 * p3
                                            rtps[r][c][5] = rem_px * p3
                                            bars[r][c].set(1)
                                    tg_st = TaskGroup()
                                    for c in range(_COLS):
                                        c_tap = TensorAccessPattern((max_buf,), offset=c * 4096, sizes=[4096], strides=[1])
                                        Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg_st)

                                    def step_ibn_stats(blk, c, tg):
                                        a_tap = TensorAccessPattern(
                                            (max_buf,),
                                            offset=blk * 4 * p2 * 1024,
                                            sizes=[p2, 4, 1024],
                                            strides=[1024, p2 * 1024, 1],
                                        )
                                        Ahs[c].fill(Ah, tap=a_tap, wait=True, group=tg)

                                    emit_wave_fn(p1, 2, step_ibn_stats)
                                    tg_st.finish()
                                with else_(o5):
                                    # 6: OP_IBN_APPLY: p0=NB, p1=tp, p2=C_pad, p3=M_valid, p4=C_out
                                    with if_(opd == OP_IBN_APPLY) as o6:
                                        for r in range(_ROWS):
                                            for c in range(_COLS):
                                                rtps[r][c][0] = OP_IBN_APPLY
                                                rtps[r][c][1] = (p0 - c + 3) // 4
                                                rtps[r][c][2] = p1
                                                rtps[r][c][3] = p2
                                                rtps[r][c][4] = p3
                                                rtps[r][c][5] = p4
                                                bars[r][c].set(1)
                                        stats_tap = TensorAccessPattern((max_buf,), offset=0, sizes=[16, 1024], strides=[1024, 1])
                                        for tval in (1, 2, 3):
                                            with if_(p0 == tval):
                                                tg0 = TaskGroup()
                                                for c in range(tval):
                                                    Bhs[c].fill(Bh, tap=stats_tap, wait=True, group=tg0)
                                                tg0.finish()
                                        with if_(p0 >= 4):
                                            tg0 = TaskGroup()
                                            for c in range(_COLS):
                                                Bhs[c].fill(Bh, tap=stats_tap, wait=True, group=tg0)
                                            tg0.finish()

                                        def step_ibn_apply(blk, c, tg):
                                            io_tap = TensorAccessPattern(
                                                (max_buf,),
                                                offset=blk * 4 * p1 * 1024,
                                                sizes=[p1, 4, 1024],
                                                strides=[1024, p1 * 1024, 1],
                                            )
                                            Chs[c].drain(Ch, tap=io_tap, wait=True, group=tg)
                                            Ahs[c].fill(Ah, tap=io_tap, wait=True, group=tg)

                                        emit_wave_fn(p0, 2, step_ibn_apply)
                                    with else_(o6):
                                        # 7: OP_UP2X: p0=h_in, p1=w_in, p2=oh_count, p3=n_cg, p4=n_strips,
                                        # p5=nt_in, p6=nt_out, p7=C_pad, p8=ys_base, p9=mode_up (0=strips_across_4_rows, 1=cg_across_4_rows)
                                        # Note: mode_up==0 requires n_strips%4==0 (256px/384px C=32/96, 160px C=32 80/160);
                                        # mode_up==1 requires n_cg%4==0 (C=1280 or padded C=128).
                                        with if_(opd == OP_UP2X) as o7:
                                            ow = p1 * 2
                                            with if_(p9 == 1) as o7_mode:
                                                # r=0..3 process 4 cg's (cg0..3) for each strip s_idx!
                                                n_cgq = p3 // 4
                                                for r in range(_ROWS):
                                                    for c in range(_COLS):
                                                        rtps[r][c][0] = OP_UP2X
                                                        rtps[r][c][1] = (p4 - c + 3) // 4
                                                        rtps[r][c][2] = p5
                                                        rtps[r][c][3] = p6
                                                        rtps[r][c][4] = p0
                                                        rtps[r][c][5] = p1
                                                        rtps[r][c][6] = p2
                                                        rtps[r][c][7] = c
                                                        rtps[r][c][8] = 4
                                                        rtps[r][c][9] = n_cgq
                                                        rtps[r][c][10] = p8
                                                        bars[r][c].set(1)

                                                def up2x_cgq_block(n_act, blk_fn):
                                                    for cg_q, tg in TaskGroup.pipelined(n_cgq, depth=1):
                                                        cg0 = cg_q * 4
                                                        for c in range(n_act):
                                                            s_idx = blk_fn(c)
                                                            ys = p8 + s_idx * p2
                                                            iy0 = _select(ys > 0, (ys - 1) // 2, constant(0))
                                                            a_tap = TensorAccessPattern((max_buf,), offset=iy0 * p1 * p7 + cg0 * 16, sizes=[p5, 4, 64, 16], strides=[64 * p7, 16, p7, 1])
                                                            c_tap = TensorAccessPattern((max_buf,), offset=ys * ow * p7 + cg0 * 16, sizes=[p6, 4, 64, 16], strides=[64 * p7, 16, p7, 1])
                                                            Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg)
                                                            Ahs[c].fill(Ah, tap=a_tap, wait=True, group=tg)

                                                emit_loop_waves(p4, up2x_cgq_block)
                                            with else_(o7_mode):
                                                # mode_up == 0: r=0..3 process 4 strips per block (n_q_s = ceil(p4 / 4)), inner loop n_cg (p3)
                                                # Or split p4//4 strip-quads across cols! Note: Ahs fills per-row (4 BDs) while Chs drains 1 4D BD!
                                                n_sq = (p4 + 3) // 4
                                                dummy_out_off = _align_up(p0 * 2 * ow, _M_BLOCK) * p7
                                                rem_s = p4 % 4
                                                for r in range(_ROWS):
                                                    for c in range(_COLS):
                                                        rtps[r][c][0] = OP_UP2X
                                                        rtps[r][c][1] = (n_sq - c + 3) // 4
                                                        rtps[r][c][2] = p5
                                                        rtps[r][c][3] = p6
                                                        rtps[r][c][4] = p0
                                                        rtps[r][c][5] = p1
                                                        rtps[r][c][6] = p2
                                                        rtps[r][c][7] = c * 4 + r
                                                        rtps[r][c][8] = 16
                                                        rtps[r][c][9] = p3
                                                        rtps[r][c][10] = p8
                                                        bars[r][c].set(1)

                                                max_s = _sub_clamp0(p4, 1)
                                                def up2x_strip_block(n_act, blk_fn):
                                                    for cg in range_(p3):
                                                        # A phase: for ti in range(p5) fill 4 rows
                                                        for ti, tg_i in TaskGroup.pipelined(p5, depth=1):
                                                            for c in range(n_act):
                                                                sq = blk_fn(c)
                                                                for r in range(_ROWS):
                                                                    sr = _clamp_max_idx(sq * 4 + r, max_s)
                                                                    ys_r = p8 + sr * p2
                                                                    iy_b = _select(ys_r > 0, (ys_r - 1) // 2, constant(0))
                                                                    a_t = TensorAccessPattern((max_buf,), offset=iy_b * p1 * p7 + ti * 64 * p7 + cg * 16, sizes=[64, 16], strides=[p7, 1])
                                                                    Ahs[c].fill(Ah, tap=a_t, wait=(r == 3), group=tg_i)
                                                        # C phase: for to in range(p6) drain 4 rows cleanly!
                                                        for to, tg_o in TaskGroup.pipelined(p6, depth=1):
                                                            for c in range(n_act):
                                                                sq = blk_fn(c)
                                                                for r in range(_ROWS):
                                                                    sr = sq * 4 + r
                                                                    c_off = _select(
                                                                        sr < p4,
                                                                        (p8 + sr * p2) * ow * p7 + to * 64 * p7 + cg * 16,
                                                                        dummy_out_off,
                                                                    )
                                                                    c_t = TensorAccessPattern((max_buf,), offset=c_off, sizes=[64, 16], strides=[p7, 1])
                                                                    Chs[c].drain(Ch, tap=c_t, wait=(r == 3), group=tg_o)

                                                emit_loop_waves(n_sq, up2x_strip_block)
                                        with else_(o7):
                                            # 8: OP_DOWNSAMPLE: p0=out_h, p1=out_w, p2=w_in, p3=scale, p4=oh_count, p5=n_strips, p6=nt_row, p7=nt_out
                                            with if_(opd == OP_DOWNSAMPLE) as o8:
                                                n_sq = (p5 + 3) // 4
                                                for r in range(_ROWS):
                                                    for c in range(_COLS):
                                                        rtps[r][c][0] = OP_DOWNSAMPLE
                                                        rtps[r][c][1] = (n_sq - c + 3) // 4
                                                        rtps[r][c][2] = p6
                                                        rtps[r][c][3] = p7
                                                        rtps[r][c][4] = p1
                                                        rtps[r][c][5] = p3
                                                        rtps[r][c][6] = p4
                                                        bars[r][c].set(1)
                                                max_oy = _sub_clamp0(p0, 1)
                                                dummy_ds_off = _align_up(p0 * p1, _M_BLOCK) * 16
                                                x_in_off = constant(0, index=True)
                                                y_off_sc = arith.select(p3 == 4, constant(1, index=True), constant(0, index=True))

                                                def ds_block(n_act, blk_fn):
                                                    for oy_off in range_(p4):
                                                        for rp in range_(2):
                                                            for ti, tg_i in TaskGroup.pipelined(p6, depth=1):
                                                                for c in range(n_act):
                                                                    sq = blk_fn(c)
                                                                    for r in range(_ROWS):
                                                                        oy_r = _clamp_max_idx((sq * 4 + r) * p4 + oy_off, max_oy)
                                                                        iy_r = oy_r * p3 + y_off_sc + rp
                                                                        a_t = TensorAccessPattern((max_buf,), offset=iy_r * p2 * 16 + ti * 1024, sizes=[1024], strides=[1])
                                                                        Ahs[c].fill(Ah, tap=a_t, wait=(r == 3), group=tg_i)
                                                    for to, tg_o in TaskGroup.pipelined(p7, depth=1):
                                                        for c in range(n_act):
                                                            sq = blk_fn(c)
                                                            for r in range(_ROWS):
                                                                sr = sq * 4 + r
                                                                c_off = _select(sr < p5, (sr * p4 * p1 * 16) + to * 1024, dummy_ds_off)
                                                                c_t = TensorAccessPattern((max_buf,), offset=c_off, sizes=[1024], strides=[1])
                                                                Chs[c].drain(Ch, tap=c_t, wait=(r == 3), group=tg_o)

                                                emit_loop_waves(n_sq, ds_block)
                                            with else_(o8):
                                                # 9: OP_ADD: p0=NB (total 4096-elem quads)
                                                with if_(opd == OP_ADD) as o9:
                                                    for r in range(_ROWS):
                                                        for c in range(_COLS):
                                                            rtps[r][c][0] = OP_ADD
                                                            rtps[r][c][1] = (p0 - c + 3) // 4
                                                            bars[r][c].set(1)

                                                    def add_block(n_act, blk_fn):
                                                        tg1 = TaskGroup()
                                                        for c in range(n_act):
                                                            blk = blk_fn(c)
                                                            t = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                                            Ahs[c].fill(Ah, tap=t, wait=True, group=tg1)
                                                        tg1.finish()
                                                        tg2 = TaskGroup()
                                                        for c in range(n_act):
                                                            blk = blk_fn(c)
                                                            t = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                                            Chs[c].drain(Ch, tap=t, wait=True, group=tg2)
                                                            Ahs[c].fill(Bh, tap=t, wait=True, group=tg2)
                                                        tg2.finish()

                                                    emit_loop_waves(p0, add_block)
                                                with else_(o9):
                                                    # 10: OP_SE_GAP: p0=m_se, p1=nt_in (NB=10 for 40 32-ch slices)
                                                    with if_(opd == OP_SE_GAP) as o10:
                                                        for r in range(_ROWS):
                                                            for c in range(_COLS):
                                                                rtps[r][c][0] = OP_SE_GAP
                                                                rtps[r][c][1] = (10 - c + 3) // 4
                                                                rtps[r][c][2] = p0
                                                                rtps[r][c][3] = p1
                                                                bars[r][c].set(1)

                                                        def step_gap(blk, c, tg):
                                                            a_t = TensorAccessPattern(
                                                                (max_buf,),
                                                                offset=blk * 128,
                                                                sizes=[p1, 4, 32, 32],
                                                                strides=[32 * 1280, 32, 1280, 1],
                                                            )
                                                            c_t = TensorAccessPattern(
                                                                (max_buf,),
                                                                offset=blk * 128,
                                                                sizes=[4, 32, 32],
                                                                strides=[32, 1280, 1],
                                                            )
                                                            Chs[c].drain(Ch, tap=c_t, wait=True, group=tg)
                                                            Ahs[c].fill(Ah, tap=a_t, wait=True, group=tg)

                                                        emit_wave_fn(constant(10), 2, step_gap)
                                                    with else_(o10):
                                                        # 11: OP_MUL_C: p0=NB, p1=c_stride(1280)
                                                        with if_(opd == OP_MUL_C) as o11:
                                                            for r in range(_ROWS):
                                                                for c in range(_COLS):
                                                                    rtps[r][c][0] = OP_MUL_C
                                                                    rtps[r][c][1] = (p0 - c + 3) // 4
                                                                    rtps[r][c][2] = p1
                                                                    rtps[r][c][3] = c * 4 + r
                                                                    bars[r][c].set(1)
                                                            sc_tap = TensorAccessPattern((max_buf,), offset=0, sizes=[2, 1024], strides=[1024, 1])
                                                            for tval in (1, 2, 3):
                                                                with if_(p0 == tval):
                                                                    tg0 = TaskGroup()
                                                                    for c in range(tval):
                                                                        Bhs[c].fill(Bh, tap=sc_tap, wait=True, group=tg0)
                                                                    tg0.finish()
                                                            with if_(p0 >= 4):
                                                                tg0 = TaskGroup()
                                                                for c in range(_COLS):
                                                                    Bhs[c].fill(Bh, tap=sc_tap, wait=True, group=tg0)
                                                                tg0.finish()

                                                            def step_mulc(blk, c, tg):
                                                                t = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                                                Chs[c].drain(Ch, tap=t, wait=True, group=tg)
                                                                Ahs[c].fill(Ah, tap=t, wait=True, group=tg)

                                                            emit_wave_fn(p0, 2, step_mulc)
                                                        with else_(o11):
                                                            # 12: OP_SIGMOID: p0=NB (uses 1 quad = 4096 elems on row0 for SE 1280)
                                                            with if_(opd == OP_SIGMOID) as o12:
                                                                for r in range(_ROWS):
                                                                    for c in range(_COLS):
                                                                        rtps[r][c][0] = OP_SIGMOID
                                                                        rtps[r][c][1] = (p0 - c + 3) // 4
                                                                        bars[r][c].set(1)

                                                                def step_sig(blk, c, tg):
                                                                    t = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                                                    Chs[c].drain(Ch, tap=t, wait=True, group=tg)
                                                                    Ahs[c].fill(Ah, tap=t, wait=True, group=tg)

                                                                emit_wave_fn(p0, 2, step_sig)
                                                            with else_(o12):
                                                                # 13: OP_SIGMOID_COL0: p0=NB (1 chunk = 1024 px = 32 tiles of 1024; 1 quad = 4096 px)
                                                                for r in range(_ROWS):
                                                                    for c in range(_COLS):
                                                                        rtps[r][c][0] = OP_SIGMOID_COL0
                                                                        rtps[r][c][1] = (p0 - c + 3) // 4
                                                                        bars[r][c].set(1)

                                                                def step_sig0(blk, c, tg):
                                                                    a_t = TensorAccessPattern(
                                                                        (max_buf,),
                                                                        offset=blk * 4 * 32768,
                                                                        sizes=[32, 4, 1024],
                                                                        strides=[1024, 32768, 1],
                                                                    )
                                                                    c_t = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                                                    Chs[c].drain(Ch, tap=c_t, wait=True, group=tg)
                                                                    Ahs[c].fill(Ah, tap=a_t, wait=True, group=tg)

                                                                emit_wave_fn(p0, 2, step_sig0)

        rt = Runtime(
            seq,
            [A, B, C, op, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, *A_prods, *B_prods, *C_conses],
        )
        return Program(dev, rt, workers=workers).resolve_program()

    return modnet_unified.specialize(
        A=np.ndarray[(64 * 1024 * 1024,), np.dtype[bfloat16]],
        B=np.ndarray[(64 * 1024 * 1024,), np.dtype[bfloat16]],
        C=np.ndarray[(64 * 1024 * 1024,), np.dtype[bfloat16]],
        aiecc_flags=["--Xopt=-inline-threshold=0", "--Xopt=-unroll-threshold=0"],
    )


@dataclass
class _ActBufSpec:
    elems: int
    bo: pyxrt.bo | None = None


def _tap_end(offset: int, sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return offset + sum((sz - 1) * st for sz, st in zip(sizes, strides)) + 1


def _step_dma_bounds(op: int, d: tuple[int, ...]) -> tuple[int, int, int]:
    """Return exact minimum (a_elems, b_elems, c_elems) touched by one dispatched op step."""
    p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = d + (0,) * (12 - len(d))
    a_max = b_max = c_max = 0
    if op == OP_MM:
        if p0 > 0:
            a_max = p0 * _M_BLOCK * p6
            c_max = p0 * _M_BLOCK * p7
            b_max = _tap_end(0, (p2, p1, 1024), (p1 * 1024, 1024, 1))
            if p4 > 0:
                b_max = max(b_max, p5 + 2048)
    elif op == OP_DW3X3:
        if p5 < 0:
            oh_sub, n_rsub, n_s = -p5, p6, p7
            oh_full = oh_sub * n_rsub
            cg0, ys0 = p11 % 16, p11 // 16
            b_max = (cg0 + 1) * 1024
            if n_s > 0:
                ys = ys0 + (n_s - 1) * oh_full
                c_max = _tap_end(ys * p3 * p8 + cg0 * 64, (p10, 4, 64, 16), (64 * p8, 16, p8, 1))
                ys_sub = ys + (n_rsub - 1) * oh_sub
                iy0 = max(0, ys_sub * p4 - 1)
                a_max = _tap_end(iy0 * p1 * p8 + cg0 * 64, (p9, 4, 64, 16), (64 * p8, 16, p8, 1))
        elif p7 > 0:
            cg0 = max(0, p6 - 1) * 4
            b_max = p6 * 1024
            ys = p11 + ((p7 - 1) * p5 if p7 >= 2 else 0)
            iy0 = max(0, ys * p4 - 1)
            a_max = _tap_end(iy0 * p1 * p8 + cg0 * 16, (p9, 4, 64, 16), (64 * p8, 16, p8, 1))
            c_max = _tap_end(ys * p3 * p8 + cg0 * 16, (p10, 4, 64, 16), (64 * p8, 16, p8, 1))
    elif op == OP_IM2COL_UNION:
        if p7 > 0:
            src_c_pad, n_taps = p9 * 32, p6 * p6
            blk, cg = p7 - 1, p9 - 1
            oy_blk = (blk * _M_BLOCK) // p2
            iy_base = max(0, oy_blk * p4 - p5)
            c_max = _tap_end(blk * _M_BLOCK * p11 + p10 + cg * n_taps * 32, (n_taps, _M_BLOCK, 32), (32, p11, 1))
            a_max = _tap_end(iy_base * p1 * src_c_pad + cg * 32, (p8, 32, 32), (32 * src_c_pad, src_c_pad, 1))
    elif op == OP_IM2COL_KY:
        if p7 > 0:
            src_c_pad, n_taps = p9 * 32, p6 * p6
            n_s_rows = (p8 * 1024) // (p1 * src_c_pad)
            blk, cg, ky = p7 - 1, p9 - 1, p6 - 1
            oy_blk = (blk * _M_BLOCK) // p2
            c_max = _tap_end(blk * _M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32, (p6, _M_BLOCK, 32), (32, p11, 1))
            if p5 < 0:
                raw_iy = oy_blk * p4 + ky
                iy_b_s2 = 1 if raw_iy < 1 else max(0, raw_iy - 1)
                a_max = _tap_end(
                    iy_b_s2 * p1 * src_c_pad + cg * 32,
                    (n_s_rows, p1, 32),
                    (p4 * p1 * src_c_pad, src_c_pad, 1),
                )
            else:
                iy_base = max(0, oy_blk * p4 + ky - p5)
                a_max = _tap_end(iy_base * p1 * src_c_pad + cg * 32, (p8, 32, 32), (32 * src_c_pad, src_c_pad, 1))
    elif op == OP_IM2COL_3CH:
        if p5 > 0:
            blk = p5 - 1
            oy_blk = (blk * _M_BLOCK) // p2
            c_max = _tap_end(blk * _M_BLOCK * p9 + p8, (_M_BLOCK, 32), (p9, 1))
            if p7 == 0:
                iy_base = max(0, oy_blk * p4 - 1)
                a_max = iy_base * p1 * 16 + p6 * 1024
            elif p7 < 0:
                n_s_rows = (p6 * 1024) // (p1 * 16)
                raw_iy = oy_blk * p4 + 2
                iy_b_s2 = 1 if raw_iy < 1 else max(0, raw_iy - 1)
                a_max = _tap_end(iy_b_s2 * p1 * 16, (n_s_rows, p1, 16), (p4 * p1 * 16, 16, 1))
            else:
                iy_base = max(0, oy_blk * p4 + 1)
                a_max = iy_base * p1 * 16 + p6 * 1024
    elif op == OP_IBN_STATS:
        a_max = p1 * 4 * p2 * 1024
        c_max = 16384
    elif op == OP_IBN_APPLY:
        if p0 > 0:
            b_max = 16384
            a_max = c_max = p0 * 4 * p1 * 1024
    elif op == OP_UP2X:
        ow = p1 * 2
        if p9 == 1 and p4 > 0:
            cg0 = (p3 // 4 - 1) * 4
            ys = p8 + (p4 - 1) * p2
            iy0 = (ys - 1) // 2 if ys > 0 else 0
            a_max = _tap_end(iy0 * p1 * p7 + cg0 * 16, (p5, 4, 64, 16), (64 * p7, 16, p7, 1))
            c_max = _tap_end(ys * ow * p7 + cg0 * 16, (p6, 4, 64, 16), (64 * p7, 16, p7, 1))
        elif p4 > 0:
            cg = p3 - 1
            ys_r = p8 + (p4 - 1) * p2
            iy_b = (ys_r - 1) // 2 if ys_r > 0 else 0
            a_max = _tap_end(iy_b * p1 * p7 + (p5 - 1) * 64 * p7 + cg * 16, (64, 16), (p7, 1))
            dummy_out_off = _align_up(p0 * 2 * ow, _M_BLOCK) * p7
            c_data = _tap_end(ys_r * ow * p7 + (p6 - 1) * 64 * p7 + cg * 16, (64, 16), (p7, 1))
            c_dummy = _tap_end(dummy_out_off, (64, 16), (p7, 1)) if p4 % 4 != 0 else 0
            c_max = max(c_data, c_dummy)
    elif op == OP_DOWNSAMPLE:
        y_off_sc = 1 if p3 == 4 else 0
        iy_r = max(0, p0 - 1) * p3 + y_off_sc + 1
        a_max = iy_r * p2 * 16 + p6 * 1024
        c_data = max(0, p5 - 1) * p4 * p1 * 16 + p7 * 1024
        dummy_ds_off = _align_up(p0 * p1, _M_BLOCK) * 16
        c_dummy = dummy_ds_off + 1024 if p5 % 4 != 0 else 0
        c_max = max(c_data, c_dummy)
    elif op == OP_ADD:
        a_max = b_max = c_max = p0 * 4096
    elif op == OP_SE_GAP:
        a_max = _tap_end(9 * 128, (p1, 4, 32, 32), (32 * 1280, 32, 1280, 1))
        c_max = _tap_end(9 * 128, (4, 32, 32), (32, 1280, 1))
    elif op == OP_MUL_C:
        if p0 > 0:
            b_max = 2048
            a_max = c_max = p0 * 4096
    elif op == OP_SIGMOID:
        a_max = c_max = p0 * 4096
    elif op == OP_SIGMOID_COL0:
        if p0 > 0:
            a_max = _tap_end((p0 - 1) * 4 * 32768, (32, 4, 1024), (1024, 32768, 1))
            c_max = p0 * 4096
    return a_max, b_max, c_max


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
        self.spec = _build_unified_modnet_spec()
        self._kernel_handle = None
        self._dispatch_kernel = None
        self._hw_ctx = None
        self._device = None
        self._xrt_kernel = None
        self._inst_cache: dict[tuple[int, tuple[int, ...]], tuple[pyxrt.bo, int]] = {}
        self._weight_bos: list[pyxrt.bo] = []
        self._plans: dict[tuple[int, int], _ModnetPlan] = {}
        self._runlist_exec_fn = _load_runlist_exec_fn()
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
            in_dw_pad = 64 if idx == 0 else _align_up(blk.dw.weight_2d.shape[0], 64)
            if blk.pw is not None:
                k_in_p = _align_up(blk.pw.weight_2d.shape[1], 32)
                self._pack_dense_raw(
                    f"b{idx}.pw",
                    blk.pw.weight_2d,
                    blk.pw.bias,
                    k_pad=k_in_p,
                    n_pad=in_dw_pad,
                    relu_mode=blk.pw.relu_mode,
                )
            dw_arr = _pack_dw_weights(blk.dw, c_pad=in_dw_pad)
            self._wt_map[f"b{idx}.dw"] = (self._alloc_bf16_bo(dw_arr), 0, in_dw_pad, 0, 2)
            out_n_pad = _align_up(blk.pw_linear.weight_2d.shape[0], 32)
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
        total_elems = _align_up(n_elems + _DUMMY_TAIL_ELEMS, _TILE_ELEMS)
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
        w_nk, k_pad = _permute_conv_weights(layer, layout_kind)
        if k_pad_override is not None and k_pad_override > k_pad:
            # Pad each 32-ch chunk of conv_lr8x (which had C_pad=128) cleanly:
            # conv_lr8x has C_in=96 (3 chunks) and C_pad=128 (4 chunks) -> 3*25*32=2400 -> 4*25*32=3200
            k_pad = k_pad_override
        n_pad = max(n_pad_min, _align_up(w_nk.shape[0], 32))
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
        packed, has_bias = _pack_dense_weights(w_nk, bias, k_pad=k_pad, n_pad=n_pad)
        bo = self._alloc_bf16_bo(packed)
        self._wt_map[name] = (bo, k_pad, n_pad, has_bias, _act_mode_int(relu_mode))

    def _build_plan(self, th: int, tw: int) -> _ModnetPlan:
        act_specs: list[_ActBufSpec] = []
        steps: list[tuple[str, int, Any, Any, Any, tuple[int, ...]]] = []

        def act_buf(n_elems: int) -> _ActBufSpec:
            spec = _ActBufSpec(elems=n_elems)
            act_specs.append(spec)
            return spec

        def buf_nhwc(h: int, w_: int, c_pad: int) -> _ActBufSpec:
            m_pad = _align_up(h * w_, _M_BLOCK)
            return act_buf(m_pad * c_pad)

        def add_mm(name: str, wt_key: str, a_bo: Any, m_valid: int, out_bo: Any, inorm_override: bool = False) -> None:
            w_bo, k_pad, n_pad, has_bias, act_mode = self._wt_map[wt_key]
            nb = _align_up(m_valid, _M_BLOCK) // _M_BLOCK
            kd = k_pad // _TK
            nd = n_pad // _TN
            bias_off = kd * nd * _TILE_ELEMS
            eff_act = 0 if inorm_override else act_mode
            steps.append((name, OP_MM, a_bo, w_bo, out_bo, (nb, kd, nd, eff_act, has_bias, bias_off, k_pad, n_pad)))

        def add_ibnorm(name: str, bo: Any, stats_bo: Any, m_valid: int, c_out: int, c_pad: int) -> None:
            mt_valid = (m_valid + 31) // 32
            nb = _align_up(m_valid, _M_BLOCK) // _M_BLOCK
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
                    nt_out = (_align_up(valid_px, 64) * 16) // 1024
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
            nb = _align_up(out_h * out_w, _M_BLOCK) // _M_BLOCK
            n_c_chunks = c_in // 32
            # Determine if union of rows fits in ibuf (12288 bf16)
            exact_rows = max(
                min(h_in, (min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w) * stride + k_size)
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
                (min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w) * stride + 1
                for blk in range(nb)
            )
            nt_ky = (max_ky_rows * w_in * 32 + 1023) // 1024
            pad_arg = pad
            if nt_ky > 12 and stride > 1:
                max_ky_s = max(
                    min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w + 1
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
            nb = _align_up(out_h * out_w, _M_BLOCK) // _M_BLOCK
            max_rows_full = max(
                (min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w) * stride + 3
                for blk in range(nb)
            )
            nt_full = (min(h_in, max_rows_full) * w_in * 16 + 1023) // 1024
            if nt_full <= 12:
                nt_in = nt_full
                mode_3ch = 0
            else:
                max_ky_rows = max(
                    (min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w) * stride + 1
                    for blk in range(nb)
                )
                nt_ky = (max_ky_rows * w_in * 16 + 1023) // 1024
                if nt_ky <= 12:
                    nt_in = nt_ky
                    mode_3ch = 1
                else:
                    max_ky_s2 = max(
                        min(out_h - 1, (blk * _M_BLOCK + 127) // out_w) - (blk * _M_BLOCK) // out_w + 1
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
                    nt_out = (_align_up(h_sub * out_w, 64) * 16) // 1024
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
            m_pad = _align_up(m_valid, _M_BLOCK)
            nb = (m_pad * c_pad) // 4096
            steps.append((name, OP_ADD, a_bo, b_bo, out_bo, (nb,)))

        # Allocate graph activation BOs (non-aliasing backbone ping-pong + branch buffers)
        img_bo = buf_nhwc(th + 4, tw, 16)
        img2x_bo = buf_nhwc(th // 2 + 4, tw // 2, 16)
        img4x_bo = buf_nhwc(th // 4, tw // 4, 16)
        cur_elems = max(
            _align_up((th // 2) * (tw // 2), _M_BLOCK) * 32,
            _align_up((th // 4) * (tw // 4), _M_BLOCK) * 64,
            _align_up((th // 16) * (tw // 16), _M_BLOCK) * 160,
            _align_up((th // 32) * (tw // 32), _M_BLOCK) * 320,
        )
        exp_elems = max(
            _align_up((th // 2) * (tw // 2), _M_BLOCK) * 128,
            _align_up((th // 4) * (tw // 4), _M_BLOCK) * 192,
            _align_up((th // 16) * (tw // 16), _M_BLOCK) * 576,
            _align_up((th // 32) * (tw // 32), _M_BLOCK) * 960,
        )
        cur_a = act_buf(cur_elems)
        cur_b = act_buf(cur_elems)
        exp_bo = act_buf(exp_elems)
        dw_bo = act_buf(exp_elems)
        x_a = act_buf(_align_up(th * tw, 4096) * 32)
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
        alpha_bo = act_buf(_align_up(th * tw, 4096))

        # Max im2col scratch size
        col_elems = max(
            _align_up((th // 16) * (tw // 16), _M_BLOCK) * 32000,
            _align_up((th // 8) * (tw // 8), _M_BLOCK) * 3200,
            _align_up((th // 4) * (tw // 4), _M_BLOCK) * 896,
            _align_up((th // 2) * (tw // 2), _M_BLOCK) * 576,
            _align_up(th * tw, _M_BLOCK) * 320,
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
                out_pad = _align_up(blk.pw_linear.weight_2d.shape[0], 32)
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
        m32_pad = _align_up(h32 * w32, _M_BLOCK)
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
            a_req, b_req, c_req = _step_dma_bounds(op, params)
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
                "op": _OP_NAMES.get(st.op, str(st.op)),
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
