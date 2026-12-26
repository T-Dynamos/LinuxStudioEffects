"""Shared GIL-releasing XRT runlist execution helper."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile
import time
from typing import Any, Callable

import pyxrt


def _runlist_exec_wait_poll(rl: Any) -> None:
    """Execute and wait on a pyxrt.runlist while periodically releasing the GIL."""
    rl.execute()
    try:
        import datetime

        zero = datetime.timedelta(milliseconds=0)
        # First probe whether wait(timedelta) is supported by this pyxrt binding.
        status = rl.wait(zero)
        while "timeout" in str(status).lower():
            time.sleep(0.001)
            status = rl.wait(zero)
        return
    except TypeError:
        pass
    try:
        status = rl.wait(0)
        while "timeout" in str(status).lower():
            time.sleep(0.001)
            status = rl.wait(0)
        return
    except TypeError:
        pass
    rl.wait()


@lru_cache(maxsize=1)
def load_runlist_exec_fn() -> Callable[[Any], None] | None:
    """Compile and load a tiny GIL-releasing xrt::runlist execute+wait helper."""
    if not hasattr(pyxrt.runlist, "_pybind11_conduit_v1_"):
        return _runlist_exec_wait_poll
    src_path = Path(__file__).resolve().parent / "kernels" / "xrt_runlist_exec.cc"
    gxx = shutil.which("g++")
    if not src_path.is_file() or gxx is None:
        return None
    xrt_root = Path(os.environ["XILINX_XRT"]) if os.environ.get("XILINX_XRT") else Path(pyxrt.__file__).resolve().parents[1]
    xrt_inc = xrt_root / "include"
    xrt_lib = xrt_root / "lib"
    py_inc = sysconfig.get_path("include")
    if not (xrt_inc / "xrt" / "experimental" / "xrt_kernel.h").is_file() or not xrt_lib.is_dir() or not py_inc:
        return None

    src_bytes = src_path.read_bytes()
    tag = hashlib.sha256(src_bytes + str(xrt_root).encode("utf-8")).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "linux_studio_effects"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "linux_studio_effects"
        cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"_xrt_runlist_exec_{tag}.so"
    if not so_path.is_file():
        tmp_so = cache_dir / f"_xrt_runlist_exec_{tag}.{os.getpid()}.tmp.so"
        cmd = [
            gxx,
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{py_inc}",
            f"-I{xrt_inc}",
            str(src_path),
            f"-L{xrt_lib}",
            "-lxrt_coreutil",
            f"-Wl,-rpath,{xrt_lib}",
            "-o",
            str(tmp_so),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not tmp_so.is_file():
                tmp_so.unlink(missing_ok=True)
                return None
            os.replace(tmp_so, so_path)
        except OSError:
            tmp_so.unlink(missing_ok=True)
            return None

    try:
        spec = importlib.util.spec_from_file_location("_xrt_runlist_exec", str(so_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "runlist_exec_wait", None)
        return fn if callable(fn) else None
    except Exception:
        return None
