"""Single unified 16-core AIE2 IRON CallableDesign for 100% NPU1 MODNet execution."""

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
    OP_DOWNSAMPLE,
    OP_DW3X3,
    OP_IBN_APPLY,
    OP_IBN_STATS,
    OP_IM2COL_3CH,
    OP_IM2COL_KY,
    OP_IM2COL_UNION,
    OP_MM,
    OP_MUL_C,
    OP_SE_GAP,
    OP_SIGMOID,
    OP_SIGMOID_COL0,
    OP_UP2X,
    ROWS,
    TILE_ELEMS,
    TK,
    TM,
    TN,
)
from .packing import align_up


@lru_cache(maxsize=1)
def _load_unified_kernel_src() -> str:
    kernel_path = Path(__file__).resolve().parent.parent / "kernels" / "modnet_unified.cc"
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
    if hasattr(tval, "type") and hasattr(fval, "type") and str(tval.type) != str(fval.type):
        from aie.extras.dialects.arith import ScalarValue
        fval = ScalarValue(arith.index_cast(tval.type, fval))
    return arith.select(cond, tval, fval)


def _clamp0_i32(val):
    return _sub_clamp0(val, 0)


def _clamp_max_i32(val, hi):
    return _clamp_max_idx(val, hi)




@lru_cache(maxsize=1)
def build_unified_modnet_spec():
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
        C_l1l2 = [[] for _ in range(ROWS)]
        for col in range(COLS):
            mt = Tile(col, 1)
            af = ObjectFifo(t4k, name=f"A32_{col}", depth=2)
            A_l3l2.append(af)
            A_l2l1.append(
                af.cons().split(
                    [TILE_ELEMS * i for i in range(ROWS)],
                    tile=mt,
                    obj_types=[t1k] * ROWS,
                    names=[f"A21_{col}_{i}" for i in range(ROWS)],
                    depths=[2] * ROWS,
                )
            )
            bf = ObjectFifo(t1k, name=f"B32_{col}", depth=2)
            B_l3l2.append(bf)
            B_l2l1.append(bf.cons().forward(tile=mt, obj_type=t1k, name=f"B21_{col}"))
            cf = ObjectFifo(t4k, name=f"C23_{col}", depth=2)
            C_l2l3.append(cf)
            ct = cf.prod().join(
                [TILE_ELEMS * i for i in range(ROWS)],
                tile=mt,
                obj_types=[t1k] * ROWS,
                names=[f"C12_{col}_{i}" for i in range(ROWS)],
                depths=[2] * ROWS,
            )
            for r in range(ROWS):
                C_l1l2[r].append(ct[r])

        rtps = [[Buffer(rtp_ty, name=f"r_{r}_{c}", use_write_rtp=True) for c in range(COLS)] for r in range(ROWS)]
        bars = [[WorkerRuntimeBarrier() for _ in range(COLS)] for r in range(ROWS)]
        accs = [[Buffer(t1kf, name=f"acc_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        apacks = [[Buffer(t1k, name=f"ap_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        ibufs = [[Buffer(t12k, name=f"ib_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        obufs = [[Buffer(t6k, name=f"ob_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        sbufs = [[Buffer(t256f, name=f"sb_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        scs = [[Buffer(t128f, name=f"sc_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]
        shs = [[Buffer(t128f, name=f"sh_{r}_{c}") for c in range(COLS)] for r in range(ROWS)]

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
            for r in range(ROWS)
            for c in range(COLS)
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
                    at_tap = TensorAccessPattern(
                        (max_buf,),
                        offset=blk * M_BLOCK * p6,
                        sizes=[p2, p1, M_BLOCK, 32],
                        strides=[0, 32, p6, 1],
                    )
                    ct_tap = TensorAccessPattern(
                        (max_buf,),
                        offset=blk * M_BLOCK * p7,
                        sizes=[p2, M_BLOCK, 32],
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
                        for r in range(ROWS):
                            for c in range(COLS):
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
                            for r in range(ROWS):
                                for c in range(COLS):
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
                            for r in range(ROWS):
                                for c in range(COLS):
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
                        for r in range(ROWS):
                            for c in range(COLS):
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
                                    oy_blk = (blk * M_BLOCK) // p2
                                    iy_base = _sub_clamp0(oy_blk * p4, p5)
                                    c_tap = TensorAccessPattern(
                                        (max_buf,),
                                        offset=blk * M_BLOCK * p11 + p10 + cg * n_taps * 32,
                                        sizes=[n_taps, M_BLOCK, 32],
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
                            for r in range(ROWS):
                                for c in range(COLS):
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
                                                oy_blk = (blk * M_BLOCK) // p2
                                                raw_iy = oy_blk * p4 + ky
                                                iy_b_s2 = _select(raw_iy < 1, constant(1), _sub_clamp0(raw_iy, 1))
                                                c_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=blk * M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32,
                                                    sizes=[p6, M_BLOCK, 32],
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
                                                oy_blk = (blk * M_BLOCK) // p2
                                                iy_base = _sub_clamp0(oy_blk * p4 + ky, p5)
                                                c_tap = TensorAccessPattern(
                                                    (max_buf,),
                                                    offset=blk * M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32,
                                                    sizes=[p6, M_BLOCK, 32],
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
                                for r in range(ROWS):
                                    for c in range(COLS):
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
                                        oy_blk = (blk * M_BLOCK) // p2
                                        iy_base = _sub_clamp0(oy_blk * p4, 1)
                                        c_tap = TensorAccessPattern((max_buf,), offset=blk * M_BLOCK * p9 + p8, sizes=[M_BLOCK, 32], strides=[p9, 1])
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
                                            c_tap = TensorAccessPattern((max_buf,), offset=blk * M_BLOCK * p9 + p8, sizes=[M_BLOCK, 32], strides=[p9, 1])
                                            Chs[c].drain(Ch, tap=c_tap, wait=True, group=tg_c)
                                        with if_(p7 < 0) as b3s2:
                                            for ky, tg in TaskGroup.pipelined(3, depth=2):
                                                for c in range(n_act):
                                                    blk = blk_fn(c)
                                                    oy_blk = (blk * M_BLOCK) // p2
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
                                                    oy_blk = (blk * M_BLOCK) // p2
                                                    iy_base = _sub_clamp0(oy_blk * p4 + ky, 1)
                                                    b_tap = TensorAccessPattern((max_buf,), offset=iy_base * p1 * 16, sizes=[p6 * 1024], strides=[1])
                                                    Bhs[c].fill(Ah, tap=b_tap, wait=True, group=tg)
                                        tg_c.finish()

                                    emit_loop_waves(p5, im3_ky_block)
                            with else_(o4):
                                # 5: OP_IBN_STATS: p0=Mt_valid, p1=NB, p2=tp, p3=C_pad, p4=M_valid
                                with if_(opd == OP_IBN_STATS) as o5:
                                    for r in range(ROWS):
                                        for c in range(COLS):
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
                                    for c in range(COLS):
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
                                        for r in range(ROWS):
                                            for c in range(COLS):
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
                                            for c in range(COLS):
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
                                                for r in range(ROWS):
                                                    for c in range(COLS):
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
                                                dummy_out_off = align_up(p0 * 2 * ow, M_BLOCK) * p7
                                                rem_s = p4 % 4
                                                for r in range(ROWS):
                                                    for c in range(COLS):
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
                                                                for r in range(ROWS):
                                                                    sr = _clamp_max_idx(sq * 4 + r, max_s)
                                                                    ys_r = p8 + sr * p2
                                                                    iy_b = _select(ys_r > 0, (ys_r - 1) // 2, constant(0))
                                                                    a_t = TensorAccessPattern((max_buf,), offset=iy_b * p1 * p7 + ti * 64 * p7 + cg * 16, sizes=[64, 16], strides=[p7, 1])
                                                                    Ahs[c].fill(Ah, tap=a_t, wait=(r == 3), group=tg_i)
                                                        # C phase: for to in range(p6) drain 4 rows cleanly!
                                                        for to, tg_o in TaskGroup.pipelined(p6, depth=1):
                                                            for c in range(n_act):
                                                                sq = blk_fn(c)
                                                                for r in range(ROWS):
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
                                                for r in range(ROWS):
                                                    for c in range(COLS):
                                                        rtps[r][c][0] = OP_DOWNSAMPLE
                                                        rtps[r][c][1] = (n_sq - c + 3) // 4
                                                        rtps[r][c][2] = p6
                                                        rtps[r][c][3] = p7
                                                        rtps[r][c][4] = p1
                                                        rtps[r][c][5] = p3
                                                        rtps[r][c][6] = p4
                                                        bars[r][c].set(1)
                                                max_oy = _sub_clamp0(p0, 1)
                                                dummy_ds_off = align_up(p0 * p1, M_BLOCK) * 16
                                                x_in_off = constant(0, index=True)
                                                y_off_sc = arith.select(p3 == 4, constant(1, index=True), constant(0, index=True))

                                                def ds_block(n_act, blk_fn):
                                                    for oy_off in range_(p4):
                                                        for rp in range_(2):
                                                            for ti, tg_i in TaskGroup.pipelined(p6, depth=1):
                                                                for c in range(n_act):
                                                                    sq = blk_fn(c)
                                                                    for r in range(ROWS):
                                                                        oy_r = _clamp_max_idx((sq * 4 + r) * p4 + oy_off, max_oy)
                                                                        iy_r = oy_r * p3 + y_off_sc + rp
                                                                        a_t = TensorAccessPattern((max_buf,), offset=iy_r * p2 * 16 + ti * 1024, sizes=[1024], strides=[1])
                                                                        Ahs[c].fill(Ah, tap=a_t, wait=(r == 3), group=tg_i)
                                                    for to, tg_o in TaskGroup.pipelined(p7, depth=1):
                                                        for c in range(n_act):
                                                            sq = blk_fn(c)
                                                            for r in range(ROWS):
                                                                sr = sq * 4 + r
                                                                c_off = _select(sr < p5, (sr * p4 * p1 * 16) + to * 1024, dummy_ds_off)
                                                                c_t = TensorAccessPattern((max_buf,), offset=c_off, sizes=[1024], strides=[1])
                                                                Chs[c].drain(Ch, tap=c_t, wait=(r == 3), group=tg_o)

                                                emit_loop_waves(n_sq, ds_block)
                                            with else_(o8):
                                                # 9: OP_ADD: p0=NB (total 4096-elem quads)
                                                with if_(opd == OP_ADD) as o9:
                                                    for r in range(ROWS):
                                                        for c in range(COLS):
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
                                                        for r in range(ROWS):
                                                            for c in range(COLS):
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
                                                            for r in range(ROWS):
                                                                for c in range(COLS):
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
                                                                for c in range(COLS):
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
                                                                for r in range(ROWS):
                                                                    for c in range(COLS):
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
                                                                for r in range(ROWS):
                                                                    for c in range(COLS):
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


