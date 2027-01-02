"""ctypes wrapper around the standalone ROCm HIP RE-USE kernel library."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from typing import Mapping

import numpy as np

from .config import ReUseConfig

_KERNEL_SRC = Path(__file__).resolve().parent / "kernels" / "re_use_hip.cpp"
_DEFAULT_HIPCC = "/opt/rocm/bin/hipcc"
_CACHE_DIR = Path.home() / ".cache" / "linux_studio_effects"


def find_hipcc() -> str | None:
    """Return the path to ``hipcc`` if available, else ``None``."""
    env = os.environ.get("HIPCC")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    if os.path.isfile(_DEFAULT_HIPCC) and os.access(_DEFAULT_HIPCC, os.X_OK):
        return _DEFAULT_HIPCC
    return shutil.which("hipcc")


def is_hip_available() -> bool:
    """Return ``True`` if ``hipcc`` is present and a ROCm GPU device node exists."""
    if find_hipcc() is None:
        return False
    return Path("/dev/kfd").exists()


def _build_or_load_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    hipcc = find_hipcc()
    if hipcc is None:
        raise RuntimeError("ROCm hipcc not found (expected /opt/rocm/bin/hipcc or HIPCC env var)")
    if not _KERNEL_SRC.is_file():
        raise FileNotFoundError(f"HIP kernel source not found: {_KERNEL_SRC}")

    src_bytes = _KERNEL_SRC.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _CACHE_DIR / f"libre_use_hip_{digest}.so"

    if force_rebuild or not so_path.is_file():
        tmp_so = so_path.with_suffix(".so.tmp")
        cmd = [hipcc, "-O3", "-shared", "-fPIC", str(_KERNEL_SRC), "-o", str(tmp_so)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if tmp_so.exists():
                tmp_so.unlink()
            raise RuntimeError(
                f"Failed to compile RE-USE HIP kernel:\n"
                f"Command: {' '.join(cmd)}\n"
                f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
            )
        tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.reuse_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.reuse_create.restype = ctypes.c_void_p

    lib.reuse_last_error.argtypes = [ctypes.c_void_p]
    lib.reuse_last_error.restype = ctypes.c_char_p

    lib.reuse_load_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    lib.reuse_load_tensor.restype = ctypes.c_int

    lib.reuse_finalize.argtypes = [ctypes.c_void_p]
    lib.reuse_finalize.restype = ctypes.c_int

    lib.reuse_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.reuse_forward.restype = ctypes.c_int

    lib.reuse_destroy.argtypes = [ctypes.c_void_p]
    lib.reuse_destroy.restype = None
    return lib


class ReUseHipEngine:
    """Resident ROCm HIP GPU execution engine for RE-USE (SEMamba)."""

    def __init__(
        self,
        cfg: ReUseConfig,
        weights: Mapping[str, np.ndarray],
        *,
        force_rebuild: bool = False,
    ) -> None:
        self.cfg = cfg
        self._lib = _build_or_load_lib(force_rebuild=force_rebuild)
        self._handle = self._lib.reuse_create(
            cfg.hid_feature,
            cfg.num_tfmamba,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            cfg.input_channel,
            cfg.output_channel,
            ctypes.c_float(cfg.norm_epsilon),
        )
        if not self._handle:
            raise RuntimeError("reuse_create() failed (check d_state <= 16 and d_conv == 4)")

        try:
            self._load_weights(weights)
        except Exception:
            self.close()
            raise

    def _last_error(self) -> str:
        if not self._handle:
            return "engine closed"
        raw = self._lib.reuse_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def _load_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        for name, arr in weights.items():
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            ptr = f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = self._lib.reuse_load_tensor(self._handle, name.encode("utf-8"), ptr, f32.size)
            if rc != 0:
                raise RuntimeError(f"Failed loading tensor {name!r}: {self._last_error()}")
        if self._lib.reuse_finalize(self._handle) != 0:
            raise RuntimeError(f"reuse_finalize() failed: {self._last_error()}")

    def forward(self, mag: np.ndarray, pha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the full SEMamba network on GPU.

        Args:
            mag: Compressed magnitude spectrogram ``[B, F, T]`` (float32).
            pha: Phase spectrogram ``[B, F, T]`` (float32).
        Returns:
            ``(denoised_mag, denoised_pha)`` each of shape ``[B, F, T]`` (float32).
        """
        if not self._handle:
            raise RuntimeError("ReUseHipEngine has been closed")
        m = np.ascontiguousarray(mag, dtype=np.float32)
        p = np.ascontiguousarray(pha, dtype=np.float32)
        if m.ndim != 3 or p.shape != m.shape:
            raise ValueError(f"Expected matching 3D [B, F, T] arrays, got {m.shape} and {p.shape}")
        batch, freq, frames = m.shape

        out_m = np.empty_like(m)
        out_p = np.empty_like(p)
        rc = self._lib.reuse_forward(
            self._handle,
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch,
            freq,
            frames,
        )
        if rc != 0:
            raise RuntimeError(f"reuse_forward() failed: {self._last_error()}")
        return out_m, out_p

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.reuse_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> ReUseHipEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
