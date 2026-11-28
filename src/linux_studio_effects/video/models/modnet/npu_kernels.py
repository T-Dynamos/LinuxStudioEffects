"""Custom AIE2 IRON kernels for full-MODNet NPU1 bfloat16 execution."""

from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from ..video_depth_anything.npu_ops import NPU_DISPATCH_LOCK, wait_for_npu_render_priority

_TILE = 2048
_COLS = 4
_MAX_ELEMS = 8 * 1024 * 1024
_MAX_BIAS_ELEMS = 2048

_BIAS_ACT_SRC = r"""
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_bias_act_bf16(
    const bfloat16 *__restrict in_x,
    const bfloat16 *__restrict bias,
    bfloat16 *__restrict out_y,
    int32_t start_b,
    int32_t n_pad,
    int32_t act_mode
) {
    ::aie::vector<bfloat16, 16> vzero = ::aie::broadcast<bfloat16, 16>((bfloat16)0.0f);
    ::aie::vector<bfloat16, 16> vsix = ::aie::broadcast<bfloat16, 16>((bfloat16)6.0f);
    int32_t b = start_b;
    for (int i = 0; i < 2048; i += 16) {
        ::aie::vector<bfloat16, 16> vx = ::aie::load_v<16>(in_x + i);
        ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(bias + b);
        vx = ::aie::add(vx, vb);
        if (act_mode == 1) {
            vx = ::aie::max(vx, vzero);
        } else if (act_mode == 2) {
            vx = ::aie::max(vx, vzero);
            vx = ::aie::min(vx, vsix);
        }
        ::aie::store_v(out_y + i, vx);
        b += 16;
        if (b >= n_pad) b -= n_pad;
    }
}
"""

_ADD_BF16_SRC = r"""
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_add_bf16(
    const bfloat16 *__restrict in_a,
    const bfloat16 *__restrict in_b,
    bfloat16 *__restrict out_y
) {
    for (int i = 0; i < 2048; i += 16) {
        ::aie::vector<bfloat16, 16> va = ::aie::load_v<16>(in_a + i);
        ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(in_b + i);
        ::aie::store_v(out_y + i, ::aie::add(va, vb));
    }
}
"""


def _build_bias_act_design(max_elems: int) -> Any:
    import aie.iron as iron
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
    from aie.iron.controlflow import range_
    from aie.iron.device.tile import Tile

    iron.ensure_current_device()
    dev = iron.get_current_device()

    @iron.jit
    def _bias_act_design(
        X: In,
        B: In,
        Y: Out,
        *,
        total_elems: DispatchTime[np.int32],
        n_pad: DispatchTime[np.int32],
        act_mode: DispatchTime[np.int32],
    ):
        fn = ExternalFunction(
            "lse_bias_act_bf16",
            source_string=_BIAS_ACT_SRC,
            arg_types=[
                np.ndarray[(_TILE,), np.dtype[bfloat16]],
                np.ndarray[(_MAX_BIAS_ELEMS,), np.dtype[bfloat16]],
                np.ndarray[(_TILE,), np.dtype[bfloat16]],
                np.int32,
                np.int32,
                np.int32,
            ],
        )
        tile_ty = np.ndarray[(_TILE,), np.dtype[bfloat16]]
        bias_ty = np.ndarray[(_MAX_BIAS_ELEMS,), np.dtype[bfloat16]]
        rtp_ty = np.ndarray[(4,), np.dtype[np.int32]]

        x_fifos = [ObjectFifo(tile_ty, name=f"x_{c}", depth=2) for c in range(_COLS)]
        b_fifos = [ObjectFifo(bias_ty, name=f"b_{c}", depth=2) for c in range(_COLS)]
        y_fifos = [ObjectFifo(tile_ty, name=f"y_{c}", depth=2) for c in range(_COLS)]
        rtps = [Buffer(rtp_ty, name=f"rtp_{c}", use_write_rtp=True) for c in range(_COLS)]
        barriers = [WorkerRuntimeBarrier() for _ in range(_COLS)]

        def core_fn(xf, bf, yf, rtp, barrier, fn_k):
            barrier.wait_for_value(1)
            iters = rtp[0]
            n_p = rtp[1]
            act = rtp[2]
            sb = rtp[3]
            barrier.release_with_value(1)
            b_elem = bf.acquire(1)
            for _ in range_(iters):
                xe = xf.acquire(1)
                ye = yf.acquire(1)
                fn_k(xe, b_elem, ye, sb, n_p, act)
                xf.release(1)
                yf.release(1)
                sb = (sb + _COLS * _TILE) % n_p
            bf.release(1)

        workers = [
            Worker(
                core_fn,
                [x_fifos[c].cons(), b_fifos[c].cons(), y_fifos[c].prod(), rtps[c], barriers[c], fn],
                tile=Tile(c, 2),
            )
            for c in range(_COLS)
        ]
        x_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(x_fifos)]
        b_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(b_fifos)]
        y_conses = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(y_fifos)]

        def sequence(Xh, Bh, Yh, td, npd, ad, x_hs, b_hs, y_hs):
            chunks = td // (_TILE * _COLS)
            for c in range(_COLS):
                rtps[c][0] = chunks
                rtps[c][1] = npd
                rtps[c][2] = ad
                rtps[c][3] = (c * _TILE) % npd
                barriers[c].set(1)
            for _, tg0 in TaskGroup.pipelined(1, depth=1):
                for c in range(_COLS):
                    b_hs[c].fill(Bh, tap=TensorAccessPattern.full((_MAX_BIAS_ELEMS,)), wait=True, group=tg0)
            tiles = TensorAccessPattern.full((td,)).tile((_TILE,))
            for idx, tg in TaskGroup.pipelined(chunks, depth=2):
                for c in range(_COLS):
                    t = tiles[idx * _COLS + c]
                    y_hs[c].drain(Yh, tap=t, wait=True, group=tg)
                    x_hs[c].fill(Xh, tap=t, wait=True, group=tg)

        rt = Runtime(sequence, [X, B, Y, total_elems, n_pad, act_mode, x_prods, b_prods, y_conses])
        return Program(dev, rt, workers=workers).resolve_program()

    return _bias_act_design.specialize(
        X=np.ndarray[(max_elems,), np.dtype[bfloat16]],
        B=np.ndarray[(_MAX_BIAS_ELEMS,), np.dtype[bfloat16]],
        Y=np.ndarray[(max_elems,), np.dtype[bfloat16]],
    )


def _build_add_design(max_elems: int) -> Any:
    import aie.iron as iron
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
    from aie.iron.controlflow import range_
    from aie.iron.device.tile import Tile

    iron.ensure_current_device()
    dev = iron.get_current_device()

    @iron.jit
    def _add_design(A: In, B: In, Y: Out, *, total_elems: DispatchTime[np.int32]):
        fn = ExternalFunction(
            "lse_add_bf16",
            source_string=_ADD_BF16_SRC,
            arg_types=[
                np.ndarray[(_TILE,), np.dtype[bfloat16]],
                np.ndarray[(_TILE,), np.dtype[bfloat16]],
                np.ndarray[(_TILE,), np.dtype[bfloat16]],
            ],
        )
        tile_ty = np.ndarray[(_TILE,), np.dtype[bfloat16]]
        rtp_ty = np.ndarray[(1,), np.dtype[np.int32]]

        a_fifos = [ObjectFifo(tile_ty, name=f"a_{c}", depth=2) for c in range(_COLS)]
        b_fifos = [ObjectFifo(tile_ty, name=f"b_{c}", depth=2) for c in range(_COLS)]
        y_fifos = [ObjectFifo(tile_ty, name=f"y_{c}", depth=2) for c in range(_COLS)]
        rtps = [Buffer(rtp_ty, name=f"rtp_{c}", use_write_rtp=True) for c in range(_COLS)]
        barriers = [WorkerRuntimeBarrier() for _ in range(_COLS)]

        def core_fn(af, bf, yf, rtp, barrier, fn_k):
            barrier.wait_for_value(1)
            iters = rtp[0]
            barrier.release_with_value(1)
            for _ in range_(iters):
                ae = af.acquire(1)
                be = bf.acquire(1)
                ye = yf.acquire(1)
                fn_k(ae, be, ye)
                af.release(1)
                bf.release(1)
                yf.release(1)

        workers = [
            Worker(
                core_fn,
                [a_fifos[c].cons(), b_fifos[c].cons(), y_fifos[c].prod(), rtps[c], barriers[c], fn],
                tile=Tile(c, 2),
            )
            for c in range(_COLS)
        ]
        a_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(a_fifos)]
        b_prods = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(b_fifos)]
        y_conses = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(y_fifos)]

        def sequence(Ah, Bh, Yh, td, a_hs, b_hs, y_hs):
            chunks = td // (_TILE * _COLS)
            for c in range(_COLS):
                rtps[c][0] = chunks
                barriers[c].set(1)
            tiles = TensorAccessPattern.full((td,)).tile((_TILE,))
            for idx, tg in TaskGroup.pipelined(chunks, depth=2):
                for c in range(_COLS):
                    t = tiles[idx * _COLS + c]
                    y_hs[c].drain(Yh, tap=t, wait=True, group=tg)
                    a_hs[c].fill(Ah, tap=t, wait=True, group=tg)
                    b_hs[c].fill(Bh, tap=t, wait=True, group=tg)

        rt = Runtime(sequence, [A, B, Y, total_elems, a_prods, b_prods, y_conses])
        return Program(dev, rt, workers=workers).resolve_program()

    return _add_design.specialize(
        A=np.ndarray[(max_elems,), np.dtype[bfloat16]],
        B=np.ndarray[(max_elems,), np.dtype[bfloat16]],
        Y=np.ndarray[(max_elems,), np.dtype[bfloat16]],
    )


class NpuEltwiseRunner:
    """Runs bias+activation and elementwise residual add on NPU1 bfloat16 BOs."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime
        self._bias_kernel: Any = None
        self._bias_handle: Any = None
        self._add_kernel: Any = None
        self._add_handle: Any = None
        self._bias_cache: dict[tuple[int, int], Any] = {}
        self._insts_cache: dict[tuple[Any, ...], np.ndarray] = {}
        self._insts_bo_cache: dict[tuple[Any, ...], tuple[Any, int, Any]] = {}
        self._scratch_x: Any = None
        self._scratch_b: Any = None
        self._scratch_y: Any = None

    def _ensure_bias_act(self) -> None:
        if self._bias_kernel is not None:
            return
        import aie.iron as iron

        self._scratch_x = iron.zeros((_MAX_ELEMS,), dtype=bfloat16, device="npu")
        self._scratch_b = iron.zeros((_MAX_BIAS_ELEMS,), dtype=bfloat16, device="npu")
        self._scratch_y = iron.zeros((_MAX_ELEMS,), dtype=bfloat16, device="npu")
        design = _build_bias_act_design(_MAX_ELEMS)
        design(self._scratch_x, self._scratch_b, self._scratch_y, total_elems=_TILE * _COLS, n_pad=32, act_mode=0)
        self._bias_kernel = next(iter(design._kernel_cache.values()))
        self._bias_handle = self._runtime.load(self._bias_kernel)

    def _ensure_add(self) -> None:
        if self._add_kernel is not None:
            return
        self._ensure_bias_act()
        design = _build_add_design(_MAX_ELEMS)
        design(self._scratch_x, self._scratch_y, self._scratch_x, total_elems=_TILE * _COLS)
        self._add_kernel = next(iter(design._kernel_cache.values()))
        self._add_handle = self._runtime.load(self._add_kernel)

    def get_bias_bo(self, bias: np.ndarray | None, n_pad: int) -> Any:
        import aie.iron as iron

        key = (id(bias) if bias is not None else 0, n_pad)
        cached = self._bias_cache.get(key)
        if cached is not None:
            return cached[1]
        arr = np.zeros((_MAX_BIAS_ELEMS,), dtype=bfloat16)
        if bias is not None:
            b1d = np.ascontiguousarray(bias.reshape(-1), dtype=np.float32)
            arr[: b1d.size] = b1d.astype(bfloat16)
        bo = iron.tensor(arr, device="npu")
        self._bias_cache[key] = (bias, bo)
        return bo

    def _dispatch(self, handle: Any, bo_key: tuple[Any, ...], args: list[Any], insts: np.ndarray) -> None:
        import pyxrt
        from aie.utils.hostruntime.tensor_class import TensorRegion
        from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport

        for arg in args:
            owner = arg.tensor if isinstance(arg, TensorRegion) else arg
            owner.to("npu")
        buffers = [
            (
                arg.tensor.storage.binding_handle(arg.storage_offset, arg.nbytes)
                if isinstance(arg, TensorRegion)
                else arg.buffer_object()
            )
            for arg in args
        ]
        if hasattr(self._runtime, "_dispatched_context"):
            ctx = getattr(handle, "context", None)
            if ctx is not None and self._runtime._dispatched_context is not ctx:
                self._runtime._dispatched_context = ctx
        entry = self._insts_bo_cache.get(bo_key)
        if entry is None:
            insts_u8 = np.ascontiguousarray(insts).view(np.uint8).reshape(-1)
            insts_bytes = insts_u8.nbytes
            tr = XrtTransport(self._runtime._device, insts_bytes, pyxrt.bo.cacheable, handle.kernel.group_id(1))
            tr.host_bytes[:] = insts_u8
            tr.to_device(0, insts_bytes)
            ibo = tr.handle(0, insts_bytes)
            entry = (tr, insts_bytes, ibo)
            self._insts_bo_cache[bo_key] = entry
        else:
            _, insts_bytes, ibo = entry
        r, _ = handle.kernel_run.dispatch([3, ibo, insts_bytes, *buffers])
        if r != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU eltwise kernel failed with state {r}")

    def bias_act(self, x_bo: Any, bias_bo: Any, y_bo: Any, total_elems: int, n_pad: int, act_mode: int) -> int:
        aligned = ((total_elems + _TILE * _COLS - 1) // (_TILE * _COLS)) * (_TILE * _COLS)
        wait_for_npu_render_priority()
        with NPU_DISPATCH_LOCK:
            self._ensure_bias_act()
            key = ("bias_act", aligned, n_pad, act_mode)
            insts = self._insts_cache.get(key)
            if insts is None:
                insts = self._bias_kernel.instructions(total_elems=aligned, n_pad=n_pad, act_mode=act_mode)
                self._insts_cache[key] = insts
            self._dispatch(self._bias_handle, key, [x_bo, bias_bo, y_bo], insts)
        return aligned

    def add(self, a_bo: Any, b_bo: Any, y_bo: Any, total_elems: int) -> int:
        aligned = ((total_elems + _TILE * _COLS - 1) // (_TILE * _COLS)) * (_TILE * _COLS)
        wait_for_npu_render_priority()
        with NPU_DISPATCH_LOCK:
            self._ensure_add()
            key = ("add", aligned)
            insts = self._insts_cache.get(key)
            if insts is None:
                insts = self._add_kernel.instructions(total_elems=aligned)
                self._insts_cache[key] = insts
            self._dispatch(self._add_handle, key, [a_bo, b_bo, y_bo], insts)
        return aligned


_DW_SRC = r"""
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_dwconv3x3_tile_bf16(
    const bfloat16 *__restrict in_win,
    const bfloat16 *__restrict wb,
    bfloat16 *__restrict out_tile,
    int32_t stride,
    int32_t relu6
) {
    // in_win: (3, 18, 16), wb: (10, 16) [row 0 = bias, rows 1..9 = 3x3], out_tile: (8, 16)
    ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(wb + 0 * 16);
    ::aie::vector<bfloat16, 16> w00 = ::aie::load_v<16>(wb + 1 * 16);
    ::aie::vector<bfloat16, 16> w01 = ::aie::load_v<16>(wb + 2 * 16);
    ::aie::vector<bfloat16, 16> w02 = ::aie::load_v<16>(wb + 3 * 16);
    ::aie::vector<bfloat16, 16> w10 = ::aie::load_v<16>(wb + 4 * 16);
    ::aie::vector<bfloat16, 16> w11 = ::aie::load_v<16>(wb + 5 * 16);
    ::aie::vector<bfloat16, 16> w12 = ::aie::load_v<16>(wb + 6 * 16);
    ::aie::vector<bfloat16, 16> w20 = ::aie::load_v<16>(wb + 7 * 16);
    ::aie::vector<bfloat16, 16> w21 = ::aie::load_v<16>(wb + 8 * 16);
    ::aie::vector<bfloat16, 16> w22 = ::aie::load_v<16>(wb + 9 * 16);
    const bfloat16 *r0 = in_win;
    const bfloat16 *r1 = in_win + 18 * 16;
    const bfloat16 *r2 = in_win + 36 * 16;
    ::aie::vector<bfloat16, 16> vzero = ::aie::broadcast<bfloat16, 16>((bfloat16)0.0f);
    ::aie::vector<bfloat16, 16> vsix = ::aie::broadcast<bfloat16, 16>((bfloat16)6.0f);
    for (int x = 0; x < 8; ++x) {
        int ix = x * stride;
        ::aie::accum<accfloat, 16> acc;
        acc.from_vector(vb);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 0) * 16), w00);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 1) * 16), w01);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 2) * 16), w02);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 0) * 16), w10);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 1) * 16), w11);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 2) * 16), w12);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 0) * 16), w20);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 1) * 16), w21);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 2) * 16), w22);
        ::aie::vector<bfloat16, 16> vo = acc.template to_vector<bfloat16>();
        if (relu6) {
            vo = ::aie::max(vo, vzero);
            vo = ::aie::min(vo, vsix);
        }
        ::aie::store_v(out_tile + x * 16, vo);
    }
}
"""

