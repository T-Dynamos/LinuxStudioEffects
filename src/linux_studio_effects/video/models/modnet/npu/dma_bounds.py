"""Exact DMA TensorAccessPattern extent auditor for MODNet activation/weight BOs."""

from .constants import (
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
)
from .packing import align_up


def tap_end(offset: int, sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return offset + sum((sz - 1) * st for sz, st in zip(sizes, strides)) + 1


def step_dma_bounds(op: int, d: tuple[int, ...]) -> tuple[int, int, int]:
    """Return exact minimum (a_elems, b_elems, c_elems) touched by one dispatched op step."""
    p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = d + (0,) * (12 - len(d))
    a_max = b_max = c_max = 0
    if op == OP_MM:
        if p0 > 0:
            a_max = p0 * M_BLOCK * p6
            c_max = p0 * M_BLOCK * p7
            b_max = tap_end(0, (p2, p1, 1024), (p1 * 1024, 1024, 1))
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
                c_max = tap_end(ys * p3 * p8 + cg0 * 64, (p10, 4, 64, 16), (64 * p8, 16, p8, 1))
                ys_sub = ys + (n_rsub - 1) * oh_sub
                iy0 = max(0, ys_sub * p4 - 1)
                a_max = tap_end(iy0 * p1 * p8 + cg0 * 64, (p9, 4, 64, 16), (64 * p8, 16, p8, 1))
        elif p7 > 0:
            cg0 = max(0, p6 - 1) * 4
            b_max = p6 * 1024
            ys = p11 + ((p7 - 1) * p5 if p7 >= 2 else 0)
            iy0 = max(0, ys * p4 - 1)
            a_max = tap_end(iy0 * p1 * p8 + cg0 * 16, (p9, 4, 64, 16), (64 * p8, 16, p8, 1))
            c_max = tap_end(ys * p3 * p8 + cg0 * 16, (p10, 4, 64, 16), (64 * p8, 16, p8, 1))
    elif op == OP_IM2COL_UNION:
        if p7 > 0:
            src_c_pad, n_taps = p9 * 32, p6 * p6
            blk, cg = p7 - 1, p9 - 1
            oy_blk = (blk * M_BLOCK) // p2
            iy_base = max(0, oy_blk * p4 - p5)
            c_max = tap_end(blk * M_BLOCK * p11 + p10 + cg * n_taps * 32, (n_taps, M_BLOCK, 32), (32, p11, 1))
            a_max = tap_end(iy_base * p1 * src_c_pad + cg * 32, (p8, 32, 32), (32 * src_c_pad, src_c_pad, 1))
    elif op == OP_IM2COL_KY:
        if p7 > 0:
            src_c_pad, n_taps = p9 * 32, p6 * p6
            n_s_rows = (p8 * 1024) // (p1 * src_c_pad)
            blk, cg, ky = p7 - 1, p9 - 1, p6 - 1
            oy_blk = (blk * M_BLOCK) // p2
            c_max = tap_end(blk * M_BLOCK * p11 + p10 + (cg * n_taps + ky * p6) * 32, (p6, M_BLOCK, 32), (32, p11, 1))
            if p5 < 0:
                raw_iy = oy_blk * p4 + ky
                iy_b_s2 = 1 if raw_iy < 1 else max(0, raw_iy - 1)
                a_max = tap_end(
                    iy_b_s2 * p1 * src_c_pad + cg * 32,
                    (n_s_rows, p1, 32),
                    (p4 * p1 * src_c_pad, src_c_pad, 1),
                )
            else:
                iy_base = max(0, oy_blk * p4 + ky - p5)
                a_max = tap_end(iy_base * p1 * src_c_pad + cg * 32, (p8, 32, 32), (32 * src_c_pad, src_c_pad, 1))
    elif op == OP_IM2COL_3CH:
        if p5 > 0:
            blk = p5 - 1
            oy_blk = (blk * M_BLOCK) // p2
            c_max = tap_end(blk * M_BLOCK * p9 + p8, (M_BLOCK, 32), (p9, 1))
            if p7 == 0:
                iy_base = max(0, oy_blk * p4 - 1)
                a_max = iy_base * p1 * 16 + p6 * 1024
            elif p7 < 0:
                n_s_rows = (p6 * 1024) // (p1 * 16)
                raw_iy = oy_blk * p4 + 2
                iy_b_s2 = 1 if raw_iy < 1 else max(0, raw_iy - 1)
                a_max = tap_end(iy_b_s2 * p1 * 16, (n_s_rows, p1, 16), (p4 * p1 * 16, 16, 1))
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
            a_max = tap_end(iy0 * p1 * p7 + cg0 * 16, (p5, 4, 64, 16), (64 * p7, 16, p7, 1))
            c_max = tap_end(ys * ow * p7 + cg0 * 16, (p6, 4, 64, 16), (64 * p7, 16, p7, 1))
        elif p4 > 0:
            cg = p3 - 1
            ys_r = p8 + (p4 - 1) * p2
            iy_b = (ys_r - 1) // 2 if ys_r > 0 else 0
            a_max = tap_end(iy_b * p1 * p7 + (p5 - 1) * 64 * p7 + cg * 16, (64, 16), (p7, 1))
            dummy_out_off = align_up(p0 * 2 * ow, M_BLOCK) * p7
            c_data = tap_end(ys_r * ow * p7 + (p6 - 1) * 64 * p7 + cg * 16, (64, 16), (p7, 1))
            c_dummy = tap_end(dummy_out_off, (64, 16), (p7, 1)) if p4 % 4 != 0 else 0
            c_max = max(c_data, c_dummy)
    elif op == OP_DOWNSAMPLE:
        y_off_sc = 1 if p3 == 4 else 0
        iy_r = max(0, p0 - 1) * p3 + y_off_sc + 1
        a_max = iy_r * p2 * 16 + p6 * 1024
        c_data = max(0, p5 - 1) * p4 * p1 * 16 + p7 * 1024
        dummy_ds_off = align_up(p0 * p1, M_BLOCK) * 16
        c_dummy = dummy_ds_off + 1024 if p5 % 4 != 0 else 0
        c_max = max(c_data, c_dummy)
    elif op == OP_ADD:
        a_max = b_max = c_max = p0 * 4096
    elif op == OP_SE_GAP:
        a_max = tap_end(9 * 128, (p1, 4, 32, 32), (32 * 1280, 32, 1280, 1))
        c_max = tap_end(9 * 128, (4, 32, 32), (32, 1280, 1))
    elif op == OP_MUL_C:
        if p0 > 0:
            b_max = 2048
            a_max = c_max = p0 * 4096
    elif op == OP_SIGMOID:
        a_max = c_max = p0 * 4096
    elif op == OP_SIGMOID_COL0:
        if p0 > 0:
            a_max = tap_end((p0 - 1) * 4 * 32768, (32, 4, 1024), (1024, 32768, 1))
            c_max = p0 * 4096
    return a_max, b_max, c_max

