"""NPU runtime, dispatch scheduling, and hardware detection helpers."""

from .dispatch import (
    NPU_DISPATCH_LOCK,
    render_priority,
    set_npu_worker_thread,
    wait_for_npu_render_priority,
)
from .runtime import NpuStatus, probe_npu
from .xrt_exec import load_runlist_exec_fn

__all__ = [
    "NPU_DISPATCH_LOCK",
    "NpuStatus",
    "load_runlist_exec_fn",
    "probe_npu",
    "render_priority",
    "set_npu_worker_thread",
    "wait_for_npu_render_priority",
]
