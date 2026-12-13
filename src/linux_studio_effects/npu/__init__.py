"""NPU runtime, dispatch scheduling, and hardware detection helpers."""

from .dispatch import (
    NPU_DISPATCH_LOCK,
    render_priority,
    set_npu_worker_thread,
    wait_for_npu_render_priority,
)
from .engine_base import ActBufSpec, ResolvedStep, UnifiedNpuEngineBase
from .packing import (
    COLS,
    CORES,
    DUMMY_TAIL_ELEMS,
    M_BLOCK,
    ROWS,
    TILE_ELEMS,
    TK,
    TM,
    TN,
    align_up,
    pack_b_tiles_mm32,
    pack_dense_weights,
    pack_dw_weights,
    tap_end,
)
from .runtime import NpuStatus, probe_npu
from .xrt_exec import load_runlist_exec_fn

__all__ = [
    "ActBufSpec",
    "COLS",
    "CORES",
    "DUMMY_TAIL_ELEMS",
    "M_BLOCK",
    "NPU_DISPATCH_LOCK",
    "NpuStatus",
    "ROWS",
    "ResolvedStep",
    "TILE_ELEMS",
    "TK",
    "TM",
    "TN",
    "UnifiedNpuEngineBase",
    "align_up",
    "load_runlist_exec_fn",
    "pack_b_tiles_mm32",
    "pack_dense_weights",
    "pack_dw_weights",
    "probe_npu",
    "render_priority",
    "set_npu_worker_thread",
    "tap_end",
    "wait_for_npu_render_priority",
]
