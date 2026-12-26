"""NPU runtime, dispatch scheduling, and hardware detection helpers."""

from .dispatch import (
    NPU_DISPATCH_LOCK,
    render_priority,
    set_npu_worker_thread,
    wait_for_npu_render_priority,
)
from .runtime import NpuStatus, probe_npu

_LAZY_EXPORTS: dict[str, str] = {
    "ActBufSpec": "engine_base",
    "ResolvedStep": "engine_base",
    "UnifiedNpuEngineBase": "engine_base",
    "COLS": "packing",
    "CORES": "packing",
    "DUMMY_TAIL_ELEMS": "packing",
    "M_BLOCK": "packing",
    "ROWS": "packing",
    "TILE_ELEMS": "packing",
    "TK": "packing",
    "TM": "packing",
    "TN": "packing",
    "align_up": "packing",
    "pack_b_tiles_mm32": "packing",
    "pack_dense_weights": "packing",
    "pack_dw_weights": "packing",
    "tap_end": "packing",
    "load_runlist_exec_fn": "xrt_exec",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        from importlib import import_module

        mod = import_module(f".{mod_name}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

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
