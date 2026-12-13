"""Shared constants and unified op codes for EyeContact 16-core NPU1 execution."""

from ....npu import (
    COLS,
    CORES,
    DUMMY_TAIL_ELEMS,
    M_BLOCK,
    ROWS,
    TILE_ELEMS,
    TK,
    TM,
    TN,
)

OP_MM = 0
OP_DW3X3 = 1
OP_IM2COL_3CH = 2
OP_IM2COL_2X2 = 3
OP_MAXPOOL2X2 = 4
OP_ADD = 5
OP_PRELU = 6
OP_PAD64_128 = 7

OP_NAMES = {
    OP_MM: "mm",
    OP_DW3X3: "dw3x3",
    OP_IM2COL_3CH: "im2col_3ch",
    OP_IM2COL_2X2: "im2col_2x2",
    OP_MAXPOOL2X2: "maxpool2x2",
    OP_ADD: "add",
    OP_PRELU: "prelu",
    OP_PAD64_128: "pad64_128",
}

__all__ = [
    "COLS",
    "CORES",
    "DUMMY_TAIL_ELEMS",
    "M_BLOCK",
    "OP_ADD",
    "OP_DW3X3",
    "OP_IM2COL_2X2",
    "OP_IM2COL_3CH",
    "OP_MAXPOOL2X2",
    "OP_MM",
    "OP_NAMES",
    "OP_PAD64_128",
    "OP_PRELU",
    "ROWS",
    "TILE_ELEMS",
    "TK",
    "TM",
    "TN",
]
