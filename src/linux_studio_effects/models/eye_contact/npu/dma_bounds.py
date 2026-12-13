"""Exact DMA TensorAccessPattern extent auditor for EyeContact activation/weight BOs."""

from ....npu import tap_end
from .constants import (
    M_BLOCK,
    OP_ADD,
    OP_DW3X3,
    OP_IM2COL_2X2,
    OP_IM2COL_3CH,
    OP_MAXPOOL2X2,
    OP_MM,
    OP_PAD64_128,
    OP_PRELU,
)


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
        # p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=oh_c, p6=n_cgq, p7=n_strips, p8=c_pad, p9=nt_in, p10=nt_out
        if p7 > 0:
            cg_i = max(0, p6 - 1)
            b_max = p6 * 1024
            ys = (p7 - 1) * p5
            iy0 = max(0, ys * p4 - 1)
            a_max = tap_end(iy0 * p1 * p8 + cg_i * 64, (p9, 4, 64, 16), (64 * p8, 16, p8, 1))
            c_max = tap_end(ys * p3 * p8 + cg_i * 64, (p10, 4, 64, 16), (64 * p8, 16, p8, 1))
    elif op == OP_IM2COL_3CH:
        # p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=k_size, p6=NB, p7=nt_in, p8=n_k_tiles
        if p6 > 0:
            blk = p6 - 1
            oy_blk = (blk * M_BLOCK) // p3
            pad_t = 1 if p5 == 5 else 0
            iy0 = max(0, oy_blk * p4 - pad_t)
            c_max = tap_end(blk * M_BLOCK * (p8 * 32), (p8, M_BLOCK, 32), (32, p8 * 32, 1))
            b_max = iy0 * p1 * 4 + p7 * 1024
    elif op == OP_IM2COL_2X2:
        # p0=h_in, p1=w_in, p2=out_h, p3=out_w, p4=stride, p5=NB, p6=nt_in, p7=n_cg32, p8=c_in_pad, p9=n_oy_rows, p10=n_rep
        if p5 > 0:
            blk = p5 - 1
            cg = p7 - 1
            oy_blk = (blk * M_BLOCK) // p3
            c_max = tap_end(blk * M_BLOCK * (4 * p8) + (3 * p7 + cg) * 32, (M_BLOCK, 32), (4 * p8, 1))
            b_max = tap_end((oy_blk * p4 + 1) * p1 * p8 + cg * 32, (p10, p9, p1, 32), (0, p4 * p1 * p8, p8, 1))
    elif op == OP_MAXPOOL2X2:
        # p0=w_in, p1=out_w, p2=out_h, p3=c_pad, p4=rows_per_core, p5=n_waves, p6=nt_in, p7=nt_out
        if p5 > 0:
            a_max = p5 * 4 * p6 * 1024
            c_max = p5 * 4 * p7 * 1024
    elif op == OP_ADD:
        a_max = b_max = c_max = p0 * 4096
    elif op == OP_PRELU:
        if p0 > 0:
            b_max = 1024
            a_max = c_max = p0 * 4096
    elif op == OP_PAD64_128:
        if p0 > 0:
            a_max = p0 * 4096
            c_max = p0 * 8192
    return a_max, b_max, c_max
