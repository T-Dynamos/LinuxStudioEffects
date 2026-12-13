"""Shared XRT/IRON unified-XCLBIN runtime base for NPU1 neural-network engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aie.utils import DefaultNPURuntime
from ml_dtypes import bfloat16
import numpy as np
import pyxrt

from .dispatch import NPU_DISPATCH_LOCK, wait_for_npu_render_priority
from .packing import DUMMY_TAIL_ELEMS
from .xrt_exec import load_runlist_exec_fn


@dataclass
class ActBufSpec:
    """Deferred activation buffer sizing record resolved after DMA bounds audit."""

    elems: int
    bo: pyxrt.bo | None = None


@dataclass
class ResolvedStep:
    """One bound NPU runlist step with its instruction and operand BOs."""

    name: str
    op: int
    a_bo: pyxrt.bo
    b_bo: pyxrt.bo
    c_bo: pyxrt.bo
    insts_bo: pyxrt.bo
    n_insts: int
    xrt_run: pyxrt.run


class UnifiedNpuEngineBase:
    """Reusable XCLBIN loader, BO allocator, instruction cache, and runlist executor."""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self._kernel_handle: Any = None
        self._dispatch_kernel: Any = None
        self._hw_ctx: Any = None
        self._device: Any = None
        self._xrt_kernel: Any = None
        self._grp_inst: int = 0
        self._grp_buf: int = 0
        self._inst_cache: dict[tuple[int, tuple[int, ...]], tuple[pyxrt.bo, int]] = {}
        self._weight_bos: list[pyxrt.bo] = []
        self._runlist_exec_fn = load_runlist_exec_fn()
        self.last_stats: dict[str, Any] = {}
        self._init_runtime()

    def _init_runtime(self) -> None:
        k0 = self.spec._compile_and_build_kernel(self.spec.compilable, None, None)
        self._dispatch_kernel = k0
        h = DefaultNPURuntime.load(k0)
        self._kernel_handle = h
        self._hw_ctx = h.context
        self._device = DefaultNPURuntime._device
        self._xrt_kernel = h.kernel
        self._grp_inst = self._xrt_kernel.group_id(1)
        self._grp_buf = self._xrt_kernel.group_id(3)

    def make_bf16_bo(self, n_elems: int, data: np.ndarray | None = None) -> pyxrt.bo:
        """Allocate a host-only bfloat16 BO, optionally populate it, and sync to device."""
        nbytes = int(n_elems) * 2
        bo = pyxrt.bo(self._device, nbytes, pyxrt.bo.host_only, self._grp_buf)
        view = np.frombuffer(bo.map(), dtype=bfloat16)
        if data is not None:
            flat = np.ascontiguousarray(data, dtype=bfloat16).reshape(-1)
            view[: len(flat)] = flat
            if len(flat) < len(view):
                view[len(flat) :] = bfloat16(0.0)
        else:
            view[:] = bfloat16(0.0)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return bo

    def make_weight_bo(self, arr: np.ndarray) -> pyxrt.bo:
        """Allocate and track a weight/constant bfloat16 BO with DMA tail padding."""
        bo = self.make_bf16_bo(len(arr) + DUMMY_TAIL_ELEMS, arr)
        self._weight_bos.append(bo)
        return bo

    def get_insts_bo(self, op: int, d: tuple[int, ...]) -> tuple[pyxrt.bo, int]:
        """Compile or return cached NPU instruction BO for ``(op, d0..d11)``."""
        d12 = d + (0,) * (12 - len(d))
        key = (op, d12)
        cached = self._inst_cache.get(key)
        if cached is not None:
            return cached
        params = {"op": op}
        for i in range(12):
            params[f"d{i}"] = d12[i]
        insts_u32 = np.ascontiguousarray(self._dispatch_kernel.instructions(**params), dtype=np.uint32)
        bo = pyxrt.bo(self._device, int(insts_u32.nbytes), pyxrt.bo.flags.cacheable, self._grp_inst)
        view = np.frombuffer(bo.map(), dtype=np.uint32)
        view[:] = insts_u32.reshape(-1)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        res = (bo, int(insts_u32.size))
        self._inst_cache[key] = res
        return res

    def add_runlist_step(
        self,
        runlist: pyxrt.runlist,
        runs: list[pyxrt.run],
        step_name: str,
        op_code: int,
        d: tuple[int, ...],
        a_bo: pyxrt.bo,
        b_bo: pyxrt.bo,
        c_bo: pyxrt.bo,
    ) -> ResolvedStep:
        """Bind a deferred ``pyxrt.run`` (without starting it) and append to ``runlist``."""
        insts_bo, n_insts = self.get_insts_bo(op_code, d)
        run = pyxrt.run(self._xrt_kernel)
        run.set_arg(0, 3)
        run.set_arg(1, insts_bo)
        run.set_arg(2, n_insts)
        run.set_arg(3, a_bo)
        run.set_arg(4, b_bo)
        run.set_arg(5, c_bo)
        runlist.add(run)
        runs.append(run)
        return ResolvedStep(step_name, op_code, a_bo, b_bo, c_bo, insts_bo, n_insts, run)

    def exec_runlist(self, runlist: pyxrt.runlist) -> None:
        """Execute a compiled XRT runlist under the global NPU dispatch lock."""
        wait_for_npu_render_priority()
        with NPU_DISPATCH_LOCK:
            if self._runlist_exec_fn is not None:
                self._runlist_exec_fn(runlist)
            else:
                runlist.execute()
                runlist.wait()

    def close(self) -> None:
        """Release cached instructions, weights, and XRT handles."""
        self._inst_cache.clear()
        self._weight_bos.clear()
        self._xrt_kernel = None
        self._dispatch_kernel = None
        self._hw_ctx = None
        self._device = None
