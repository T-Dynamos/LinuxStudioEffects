"""Single unified 16-core AIE2 IRON CallableDesign for 100% NPU1 EyeContact execution."""

# Do NOT enable `from __future__ import annotations` in this module because
# IRON's `@iron.jit` inspects runtime `In`/`Out`/`DispatchTime` annotations.

from functools import lru_cache
from pathlib import Path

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
from ml_dtypes import bfloat16
import numpy as np

from .constants import (
    COLS,
    M_BLOCK,
    OP_ADD,
    OP_DW3X3,
    OP_IM2COL_2X2,
    OP_IM2COL_3CH,
    OP_MAXPOOL2X2,
    OP_MM,
    OP_PAD64_128,
    OP_PRELU,
    ROWS,
    TILE_ELEMS,
    TK,
    TM,
    TN,
)
from .packing import align_up


@lru_cache(maxsize=1)
def _load_unified_kernel_src() -> str:
    kernel_path = Path(__file__).resolve().parent.parent / "kernels" / "eye_contact_unified.cc"
    return kernel_path.read_text(encoding="utf-8")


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
    if isinstance(tval, int):
        tval = constant(tval)
    if isinstance(fval, int):
        fval = constant(fval)
    if hasattr(tval, "type") and hasattr(fval, "type") and str(tval.type) != str(fval.type):
        from aie.extras.dialects.arith import ScalarValue

        fval = ScalarValue(arith.index_cast(tval.type, fval))
    return arith.select(cond, tval, fval)


@lru_cache(maxsize=1)
def build_unified_eye_contact_spec():
    """Compile and cache the single unified 16-core EyeContact IRON CallableDesign."""
    iron.ensure_current_device()
    dev = iron.get_current_device()
    kernel_src = _load_unified_kernel_src()
    max_buf = 16 * 1024 * 1024

    @iron.jit
    def eye_contact_unified(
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
            dim_m=TM,
            dim_k=TK,
            dim_n=TN,
            input_dtype=bfloat16,
            output_dtype=np.float32,
            round_conv_even=True,
        )
        t1k = np.ndarray[(1024,), np.dtype[bfloat16]]
        t1kf = np.ndarray[(1024,), np.dtype[np.float32]]
        t4k = np.ndarray[(4096,), np.dtype[bfloat16]]
        t12k = np.ndarray[(12288,), np.dtype[bfloat16]]

        zero_k = ExternalFunction("ec_zero_1024f", source_string=kernel_src, arg_types=[t1kf], compile_flags=["-Oz"])
        obj = zero_k.object_file
        pk_k = obj.bind("ec_pack_a_32x32", [t1k, t1k])
        ep_k = obj.bind("ec_bias_act_unpack_32x32", [t1kf, t12k, t1k, np.int32, np.int32, np.int32])
        cpy_k = obj.bind("ec_copy_1024_off", [t1k, t12k, np.int32])
        cpy1_k = obj.bind("ec_copy_1024", [t1k, t1k])
        drn_k = obj.bind("ec_drain_1024_off", [t4k, np.int32, t1k])
        dw_k = obj.bind(
            "ec_dw3x3_strip",
            [t12k, t1k, t4k, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32],
        )
        im_k = obj.bind(
            "ec_im2col_op",
            [
                np.int32, t12k, t4k,
                np.int32, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32, np.int32,
            ],
        )
        add_k = obj.bind("ec_add_1024", [t1k, t1k, t1k, np.int32])
        prelu_k = obj.bind("ec_prelu_1024", [t1k, t12k, t1k, np.int32, np.int32])
        pool_k = obj.bind("ec_maxpool2x2_row", [t12k, t4k, np.int32, np.int32, np.int32, np.int32, np.int32])
        pad_k = obj.bind("ec_pad64_to_128", [t1k, t4k])

        rtp_ty = np.ndarray[(12,), np.dtype[np.int32]]
        A_l3l2 = [ObjectFifo(t4k, name=f"Al32_{c}", depth=2) for c in range(COLS)]
        B_l3l2 = [ObjectFifo(t1k, name=f"Bl32_{c}", depth=2) for c in range(COLS)]
        A_l2l1 = [[None] * ROWS for _ in range(COLS)]
        B_l2l1 = [None] * COLS
        C_l1l2 = [[None] * COLS for _ in range(ROWS)]
        C_l2l3 = [ObjectFifo(t4k, name=f"Cl23_{c}", depth=2) for c in range(COLS)]

        for c in range(COLS):
            mt = Tile(c, 1)
            at = A_l3l2[c].cons().split(
                [TILE_ELEMS * i for i in range(ROWS)],
                tile=mt,
                obj_types=[t1k] * ROWS,
                names=[f"Al21_{c}_{r}" for r in range(ROWS)],
                depths=[2] * ROWS,
            )
            for r in range(ROWS):
                A_l2l1[c][r] = at[r]
            B_l2l1[c] = B_l3l2[c].cons().forward(tile=mt, obj_type=t1k, name=f"Bl21_{c}")
            ct = C_l2l3[c].prod().join(
                [TILE_ELEMS * i for i in range(ROWS)],
                tile=mt,
                obj_types=[t1k] * ROWS,
                names=[f"Cl12_{r}_{c}" for r in range(ROWS)],
                depths=[2] * ROWS,
            )
            for r in range(ROWS):
                C_l1l2[r][c] = ct[r]

        rtps = [[Buffer(rtp_ty, name=f"r_{r}_{c}", use_write_rtp=True) for c in range(COLS)] for r in range(ROWS)]
        bars = [[WorkerRuntimeBarrier() for _ in range(COLS)] for r in range(ROWS)]
        accs = [[Buffer(t1kf, name=f"acc_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        apacks = [[Buffer(t1k, name=f"ap_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        ibufs = [[Buffer(t12k, name=f"ib_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        obufs = [[Buffer(t4k, name=f"ob_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]

        def core_fn(ain, bin_, cout, ac, ap, ib, ob, r, b, zf, pkf, mmf, epf, cpyf, cpy1f, drnf, dwf, imf, addf, prelf, poolf, padf):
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
                with if_(mode == OP_DW3X3) as b1:
                    for wi in range_(p0):
                        for cg_i in range_(p8):
                            for ti in range_(p1):
                                ae = ain.acquire(1)
                                cpyf(ae, ib, ti)
                                ain.release(1)
                            be = bin_.acquire(1)
                            ys_dw = p6 + wi * p9
                            dwf(ib, be, ob, p3, p4, p5, constant(1024), p7, ys_dw, p10)
                            bin_.release(1)
                            for ti in range_(p2):
                                ce = cout.acquire(1)
                                drnf(ob, ti, ce)
                                cout.release(1)
                with else_(b1):
                    with if_(mode == OP_IM2COL_3CH) as b2:
                        for wi in range_(p0):
                            mt_idx = p7 + wi * 16
                            for ti in range_(p6):
                                be = bin_.acquire(1)
                                cpyf(be, ib, ti)
                                bin_.release(1)
                            imf(constant(0), ib, ob, p1, p2, p3, p4, p5, p8, mt_idx, constant(0), constant(0))
                            for ti in range_(p9):
                                ce = cout.acquire(1)
                                drnf(ob, ti, ce)
                                cout.release(1)
                    with else_(b2):
                        with if_(mode == OP_IM2COL_2X2) as b3:
                            for wi in range_(p0):
                                mt_idx = p7 + wi * 16
                                for _ in range_(p8):
                                    for ky in range_(2):
                                        for ti in range_(p6):
                                            be = bin_.acquire(1)
                                            cpyf(be, ib, ti)
                                            bin_.release(1)
                                        for kx in range_(2):
                                            ce = cout.acquire(1)
                                            imf(constant(1), ib, ob, p1, p2, p3, p4, p5, constant(2), mt_idx, ky, kx)
                                            drnf(ob, constant(0), ce)
                                            cout.release(1)
                        with else_(b3):
                            with if_(mode == OP_MAXPOOL2X2) as b4:
                                for wi in range_(p0):
                                    for ti in range_(p1):
                                        ae = ain.acquire(1)
                                        cpyf(ae, ib, ti)
                                        ain.release(1)
                                    oy = p7 + wi * p8
                                    poolf(ib, ob, p3, p4, p5, p6, oy)
                                    for ti in range_(p2):
                                        ce = cout.acquire(1)
                                        drnf(ob, ti, ce)
                                        cout.release(1)
                            with else_(b4):
                                with if_(mode == OP_ADD) as b5:
                                    for _ in range_(p0):
                                        a1 = ain.acquire(1)
                                        cpy1f(a1, ap)
                                        ain.release(1)
                                        a2 = ain.acquire(1)
                                        ce = cout.acquire(1)
                                        addf(ap, a2, ce, p1)
                                        ain.release(1)
                                        cout.release(1)
                                with else_(b5):
                                    with if_(mode == OP_PRELU) as b6:
                                        # OP_PRELU: p0=n_waves_col, p1=c_pad
                                        with if_(p0 > 0):
                                            be = bin_.acquire(1)
                                            cpyf(be, ib, constant(0))
                                            bin_.release(1)
                                        for _ in range_(p0):
                                            ae = ain.acquire(1)
                                            ce = cout.acquire(1)
                                            prelf(ae, ib, ce, p1, constant(0))
                                            ain.release(1)
                                            cout.release(1)
                                    with else_(b6):
                                        # OP_PAD64_128: p0=n_waves_col
                                        for _ in range_(p0):
                                            ae = ain.acquire(1)
                                            padf(ae, ob)
                                            ain.release(1)
                                            for ti in range_(2):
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
                    im_k,
                    add_k,
                    prelu_k,
                    pool_k,
                    pad_k,
                ],
                tile=Tile(c, r + 2),
                stack_size=0xD00,
            )
            for r in range(ROWS)
            for c in range(COLS)
        ]

        A_prods = [f.prod() for f in A_l3l2]
        B_prods = [f.prod() for f in B_l3l2]
        C_conses = [f.cons() for f in C_l2l3]

        def seq(Ah, Bh, Ch, opd, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, *handles):
            Ahs = handles[0:4]
            Bhs = handles[4:8]
            Chs = handles[8:12]

            def emit_wave_fn(n_items, depth, fn_step):
                n_full = n_items // 4
                tail = n_items % 4
                with if_(n_full == 1):
                    tg = TaskGroup()
                    for c in range(COLS):
                        fn_step(c, c, tg)
                    tg.finish()
                with if_(n_full >= 2):
                    for mb, tg in TaskGroup.pipelined(n_full, depth=depth):
                        for c in range(COLS):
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
                for r in range(ROWS):
                    for c in range(COLS):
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
                        for c in range(COLS):
                            Bhs[c].fill(Bh, tap=b_bias_tap, wait=True, group=tg0)
                        tg0.finish()
                bt_tap = TensorAccessPattern((max_buf,), offset=0, sizes=[p2, p1, 1024], strides=[p1 * 1024, 1024, 1])

                def step_mm(blk, c, tg):
                    at_tap = TensorAccessPattern((max_buf,), offset=blk * M_BLOCK * p6, sizes=[p2, p1, M_BLOCK, 32], strides=[0, 32, p6, 1])
                    ct_tap = TensorAccessPattern((max_buf,), offset=blk * M_BLOCK * p7, sizes=[p2, M_BLOCK, 32], strides=[32, p7, 1])
                    Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                    Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)
                    Bhs[c].fill(Bh, tap=bt_tap, wait=True, group=tg)

                emit_wave_fn(p0, 2, step_mm)

            with else_(o0):
                # 1: OP_DW3X3 -> p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=oh_c, p6=n_cgq, p7=n_strips, p8=c_pad, p9=nt_in, p10=nt_out
                with if_(opd == OP_DW3X3) as o1:
                    for r in range(ROWS):
                        for c in range(COLS):
                            rtps[r][c][0] = OP_DW3X3
                            rtps[r][c][1] = (p7 - c + 3) // 4
                            rtps[r][c][2] = p9
                            rtps[r][c][3] = p10
                            rtps[r][c][4] = p0
                            rtps[r][c][5] = p1
                            rtps[r][c][6] = p3
                            rtps[r][c][7] = c * p5
                            rtps[r][c][8] = p4 + r * 4
                            rtps[r][c][9] = p6
                            rtps[r][c][10] = 4 * p5
                            rtps[r][c][11] = p5
                            bars[r][c].set(1)

                    def block_dw(cnt, fn_idx):
                        for cg_i in range_(p6):
                            tg = TaskGroup()
                            for c in range(cnt):
                                s_idx = fn_idx(c)
                                ys = s_idx * p5
                                pad_dw = _select(p4 == 1, 1, 0)
                                iy0 = _select(ys * p4 > pad_dw, ys * p4 - pad_dw, 0)
                                at_tap = TensorAccessPattern((max_buf,), offset=iy0 * p1 * p8 + cg_i * 64, sizes=[p9, 4, 64, 16], strides=[64 * p8, 16, p8, 1])
                                bt_tap = TensorAccessPattern((max_buf,), offset=cg_i * 1024, sizes=[1024], strides=[1])
                                ct_tap = TensorAccessPattern((max_buf,), offset=ys * p3 * p8 + cg_i * 64, sizes=[p10, 4, 64, 16], strides=[64 * p8, 16, p8, 1])
                                Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                                Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)
                                Bhs[c].fill(Bh, tap=bt_tap, wait=True, group=tg)
                            tg.finish()

                    emit_loop_waves(p7, block_dw)

                with else_(o1):
                    # 2: OP_IM2COL_3CH -> p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=k_size, p6=NB, p7=nt_in, p8=n_k_tiles
                    with if_(opd == OP_IM2COL_3CH) as o2:
                        for r in range(ROWS):
                            for c in range(COLS):
                                rtps[r][c][0] = OP_IM2COL_3CH
                                rtps[r][c][1] = (p6 - c + 3) // 4
                                rtps[r][c][2] = p0
                                rtps[r][c][3] = p1
                                rtps[r][c][4] = p3
                                rtps[r][c][5] = p2
                                rtps[r][c][6] = p4
                                rtps[r][c][7] = p7
                                rtps[r][c][8] = c * 4 + r
                                rtps[r][c][9] = p5
                                rtps[r][c][10] = p8
                                bars[r][c].set(1)

                        def step_im3(blk, c, tg):
                            oy_blk = (blk * 4 * 32) // p3
                            pad_t = _select(p5 == 5, 1, 0)
                            iy0 = _select(oy_blk * p4 > pad_t, oy_blk * p4 - pad_t, 0)
                            bt_tap = TensorAccessPattern((max_buf,), offset=iy0 * p1 * 4, sizes=[p7, 1024], strides=[1024, 1])
                            ct_tap = TensorAccessPattern((max_buf,), offset=blk * M_BLOCK * (p8 * 32), sizes=[p8, M_BLOCK, 32], strides=[32, p8 * 32, 1])
                            Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                            Bhs[c].fill(Bh, tap=bt_tap, wait=True, group=tg)

                        emit_wave_fn(p6, 2, step_im3)

                    with else_(o2):
                        # 3: OP_IM2COL_2X2 -> p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=NB, p6=nt_in, p7=n_cg32, p8=c_in_pad, p9=n_oy_rows, p10=n_rep
                        with if_(opd == OP_IM2COL_2X2) as o3:
                            for r in range(ROWS):
                                for c in range(COLS):
                                    rtps[r][c][0] = OP_IM2COL_2X2
                                    rtps[r][c][1] = (p5 - c + 3) // 4
                                    rtps[r][c][2] = p0
                                    rtps[r][c][3] = p1
                                    rtps[r][c][4] = p3
                                    rtps[r][c][5] = p2
                                    rtps[r][c][6] = p4
                                    rtps[r][c][7] = p6
                                    rtps[r][c][8] = c * 4 + r
                                    rtps[r][c][9] = p7
                                    bars[r][c].set(1)

                            def block_im2(cnt, fn_idx):
                                for cg_32 in range_(p7):
                                    for ky in (0, 1):
                                        tg = TaskGroup()
                                        for c in range(cnt):
                                            blk = fn_idx(c)
                                            oy_blk = (blk * 4 * 32) // p3
                                            bt_tap = TensorAccessPattern(
                                                (max_buf,),
                                                offset=(oy_blk * p4 + ky) * p1 * p8 + cg_32 * 32,
                                                sizes=[p10, p9, p1, 32],
                                                strides=[0, p4 * p1 * p8, p8, 1],
                                            )
                                            Bhs[c].fill(Bh, tap=bt_tap, wait=True, group=tg)
                                            for kx in (0, 1):
                                                k_chunk = (ky * 2 + kx) * p7 + cg_32
                                                ct_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=blk * M_BLOCK * (4 * p8) + k_chunk * 32,
                                                    sizes=[M_BLOCK, 32],
                                                    strides=[4 * p8, 1],
                                                )
                                                Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                                        tg.finish()

                            emit_loop_waves(p5, block_im2)

                        with else_(o3):
                            # 4: OP_MAXPOOL2X2 -> p0=w_in, p1=out_w, p2=out_h, p3=c_pad, p4=rows_per_core, p5=n_waves, p6=nt_in, p7=nt_out
                            with if_(opd == OP_MAXPOOL2X2) as o4:
                                for r in range(ROWS):
                                    for c in range(COLS):
                                        rtps[r][c][0] = OP_MAXPOOL2X2
                                        rtps[r][c][1] = (p5 - c + 3) // 4
                                        rtps[r][c][2] = p6
                                        rtps[r][c][3] = p7
                                        rtps[r][c][4] = p0
                                        rtps[r][c][5] = p1
                                        rtps[r][c][6] = p2
                                        rtps[r][c][7] = p3
                                        rtps[r][c][8] = (c * 4 + r) * p4
                                        rtps[r][c][9] = 16 * p4
                                        bars[r][c].set(1)

                                def step_pool1(blk, c, tg):
                                    at_tap = TensorAccessPattern((max_buf,), offset=blk * 4 * p6 * 1024, sizes=[p6, 4, 1024], strides=[1024, p6 * 1024, 1])
                                    ct_tap = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                    Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                                    Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)

                                def step_pool2(blk, c, tg):
                                    at_tap = TensorAccessPattern((max_buf,), offset=blk * 4 * p6 * 1024, sizes=[p6, 4, 1024], strides=[1024, p6 * 1024, 1])
                                    ct_tap = TensorAccessPattern((max_buf,), offset=blk * 4 * p7 * 1024, sizes=[p7, 4, 1024], strides=[1024, p7 * 1024, 1])
                                    Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                                    Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)

                                with if_(p7 == 1):
                                    emit_wave_fn(p5, 2, step_pool1)
                                with if_(p7 >= 2):
                                    emit_wave_fn(p5, 2, step_pool2)

                            with else_(o4):
                                # 5: OP_ADD -> p0=n_waves, p1=act_mode
                                with if_(opd == OP_ADD) as o5:
                                    for r in range(ROWS):
                                        for c in range(COLS):
                                            rtps[r][c][0] = OP_ADD
                                            rtps[r][c][1] = (p0 - c + 3) // 4
                                            rtps[r][c][2] = p1
                                            bars[r][c].set(1)

                                    def block_add(cnt, fn_idx):
                                        tg1 = TaskGroup()
                                        for c in range(cnt):
                                            blk = fn_idx(c)
                                            ab_tap = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                            Ahs[c].fill(Ah, tap=ab_tap, wait=True, group=tg1)
                                        tg1.finish()
                                        tg2 = TaskGroup()
                                        for c in range(cnt):
                                            blk = fn_idx(c)
                                            ab_tap = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                            Chs[c].drain(Ch, tap=ab_tap, wait=True, group=tg2)
                                            Ahs[c].fill(Bh, tap=ab_tap, wait=True, group=tg2)
                                        tg2.finish()

                                    emit_loop_waves(p0, block_add)

                                with else_(o5):
                                    # 6: OP_PRELU -> p0=n_waves, p1=c_pad
                                    with if_(opd == OP_PRELU) as o6:
                                        for r in range(ROWS):
                                            for c in range(COLS):
                                                rtps[r][c][0] = OP_PRELU
                                                rtps[r][c][1] = (p0 - c + 3) // 4
                                                rtps[r][c][2] = p1
                                                bars[r][c].set(1)

                                        b_slope_tap = TensorAccessPattern((max_buf,), offset=0, sizes=[1024], strides=[1])
                                        for tval in (1, 2, 3):
                                            with if_(p0 == tval):
                                                tg0 = TaskGroup()
                                                for c in range(tval):
                                                    Bhs[c].fill(Bh, tap=b_slope_tap, wait=True, group=tg0)
                                                tg0.finish()
                                        with if_(p0 >= 4):
                                            tg0 = TaskGroup()
                                            for c in range(COLS):
                                                Bhs[c].fill(Bh, tap=b_slope_tap, wait=True, group=tg0)
                                            tg0.finish()

                                        def step_prelu(blk, c, tg):
                                            tap = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                            Chs[c].drain(Ch, tap=tap, wait=True, group=tg)
                                            Ahs[c].fill(Ah, tap=tap, wait=True, group=tg)

                                        emit_wave_fn(p0, 2, step_prelu)

                                    with else_(o6):
                                        # 7: OP_PAD64_128 -> p0=n_waves
                                        for r in range(ROWS):
                                            for c in range(COLS):
                                                rtps[r][c][0] = OP_PAD64_128
                                                rtps[r][c][1] = (p0 - c + 3) // 4
                                                bars[r][c].set(1)

                                        def step_pad(blk, c, tg):
                                            at_tap = TensorAccessPattern((max_buf,), offset=blk * 4096, sizes=[4096], strides=[1])
                                            ct_tap = TensorAccessPattern((max_buf,), offset=blk * 8192, sizes=[2, 4, 1024], strides=[1024, 2048, 1])
                                            Chs[c].drain(Ch, tap=ct_tap, wait=True, group=tg)
                                            Ahs[c].fill(Ah, tap=at_tap, wait=True, group=tg)

                                        emit_wave_fn(p0, 2, step_pad)

        return Program(dev, Runtime(seq, [A, B, C, op, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, *A_prods, *B_prods, *C_conses]), workers=workers).resolve_program()

    return eye_contact_unified.specialize(
        A=np.ndarray[(16 * 1024 * 1024,), np.dtype[bfloat16]],
        B=np.ndarray[(16 * 1024 * 1024,), np.dtype[bfloat16]],
        C=np.ndarray[(16 * 1024 * 1024,), np.dtype[bfloat16]],
        aiecc_flags=["--Xopt=-inline-threshold=0", "--Xopt=-unroll-threshold=0"],
    )
