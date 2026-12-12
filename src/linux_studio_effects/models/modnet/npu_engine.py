"""Compatibility re-export for the modular MODNet NPU1 engine."""

from .npu import ModnetNpuEngine
from .npu.constants import (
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

__all__ = [
    "ModnetNpuEngine",
    "OP_ADD",
    "OP_DOWNSAMPLE",
    "OP_DW3X3",
    "OP_IBN_APPLY",
    "OP_IBN_STATS",
    "OP_IM2COL_3CH",
    "OP_IM2COL_KY",
    "OP_IM2COL_UNION",
    "OP_MM",
    "OP_MUL_C",
    "OP_SE_GAP",
    "OP_SIGMOID",
    "OP_SIGMOID_COL0",
    "OP_UP2X",
]
