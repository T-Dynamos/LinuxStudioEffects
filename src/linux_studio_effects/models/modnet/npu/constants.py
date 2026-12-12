"""Shared constants and unified op codes for the 16-core AIE2 MODNet NPU engine."""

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

OP_NAMES = {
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

COLS = 4
ROWS = 4
CORES = COLS * ROWS
TILE_ELEMS = 1024
TM = 32
TK = 32
TN = 32
M_BLOCK = 128  # 4 rows * 32 pixels per column block
DUMMY_TAIL_ELEMS = 16384  # Minimum sinkhole tail (32 KB) appended to activation BOs
