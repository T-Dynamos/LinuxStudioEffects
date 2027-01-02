"""Pure-NumPy safetensors loader, Hugging Face download helper, and synthetic weight generator."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .config import ReUseConfig

DEFAULT_REPO_ID = "nvidia/NVIDIA-NemotronLabs-RE-USE"
DEFAULT_WEIGHTS_FILENAME = "model.safetensors"

_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
}


def load_safetensors(path: str | Path, *, dtype: np.dtype[Any] | type[np.floating[Any]] | None = np.float32) -> dict[str, np.ndarray]:
    """Load tensors from a ``.safetensors`` file using only the stdlib and NumPy.

    If ``dtype`` is specified (default ``np.float32``), floating-point tensors
    are cast to that dtype as contiguous arrays. BF16 tensors are decoded cleanly
    even without ``ml_dtypes``.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
    header: dict[str, Any] = json.loads(raw[8:header_end].decode("utf-8"))
    header.pop("__metadata__", None)

    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        st_dtype = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = meta["data_offsets"]
        offset = header_end + int(start)
        nbytes = int(end) - int(start)

        if st_dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2", count=nbytes // 2, offset=offset)
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        elif st_dtype in _DTYPE_MAP:
            np_dt = _DTYPE_MAP[st_dtype]
            arr = np.frombuffer(raw, dtype=np_dt, count=nbytes // np_dt.itemsize, offset=offset).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for tensor {name!r}")

        if dtype is not None and np.issubdtype(arr.dtype, np.floating):
            arr = np.ascontiguousarray(arr, dtype=dtype)
        else:
            arr = np.ascontiguousarray(arr)
        out[name] = arr
    return out


def download_weights(
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_WEIGHTS_FILENAME,
    local_path: str | Path | None = None,
) -> Path:
    """Return ``local_path`` if provided, otherwise download from Hugging Face Hub."""
    if local_path is not None:
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weights file not found: {path}")
        return path

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(downloaded)


def _add_dense_block(
    weights: dict[str, np.ndarray],
    prefix: str,
    hid: int,
    rng: np.random.Generator,
    scale: float,
    depth: int = 4,
) -> None:
    for i in range(depth):
        p = f"{prefix}.{i}"
        in_ch = hid * (i + 1)
        weights[f"{p}.0.weight"] = rng.normal(0.0, scale / np.sqrt(in_ch * 9), (hid, in_ch, 3, 3)).astype(np.float32)
        weights[f"{p}.0.bias"] = np.zeros((hid,), dtype=np.float32)
        weights[f"{p}.1.weight"] = np.ones((hid,), dtype=np.float32)
        weights[f"{p}.1.bias"] = np.zeros((hid,), dtype=np.float32)
        weights[f"{p}.2.weight"] = np.full((hid,), 0.25, dtype=np.float32)


def _add_mamba(
    weights: dict[str, np.ndarray],
    prefix: str,
    cfg: ReUseConfig,
    rng: np.random.Generator,
    scale: float,
) -> None:
    d_model = cfg.hid_feature
    d_inner = cfg.d_inner
    d_state = cfg.d_state
    d_conv = cfg.d_conv
    dt_rank = cfg.dt_rank

    weights[f"{prefix}.in_proj.weight"] = rng.normal(0.0, scale / np.sqrt(d_model), (2 * d_inner, d_model)).astype(np.float32)
    weights[f"{prefix}.conv1d.weight"] = rng.normal(0.0, scale / np.sqrt(d_conv), (d_inner, 1, d_conv)).astype(np.float32)
    weights[f"{prefix}.conv1d.bias"] = np.zeros((d_inner,), dtype=np.float32)
    weights[f"{prefix}.x_proj.weight"] = rng.normal(0.0, scale / np.sqrt(d_inner), (dt_rank + 2 * d_state, d_inner)).astype(np.float32)
    weights[f"{prefix}.dt_proj.weight"] = rng.normal(0.0, scale / np.sqrt(dt_rank), (d_inner, dt_rank)).astype(np.float32)
    weights[f"{prefix}.dt_proj.bias"] = np.full((d_inner,), -2.0, dtype=np.float32)
    a_vals = np.broadcast_to(np.arange(1, d_state + 1, dtype=np.float32), (d_inner, d_state))
    weights[f"{prefix}.A_log"] = np.log(a_vals).copy()
    weights[f"{prefix}.D"] = np.ones((d_inner,), dtype=np.float32)
    weights[f"{prefix}.out_proj.weight"] = rng.normal(0.0, scale / np.sqrt(d_inner), (d_model, d_inner)).astype(np.float32)


def generate_synthetic_weights(cfg: ReUseConfig | None = None, *, seed: int = 0, scale: float = 0.2) -> dict[str, np.ndarray]:
    """Generate a full, validly-shaped synthetic weight dictionary for unit tests."""
    if cfg is None:
        cfg = ReUseConfig()
    rng = np.random.default_rng(seed)
    hid = cfg.hid_feature
    w: dict[str, np.ndarray] = {}

    # DenseEncoder
    w["dense_encoder.dense_conv_1.0.weight"] = rng.normal(0.0, scale / np.sqrt(cfg.input_channel), (hid, cfg.input_channel, 1, 1)).astype(np.float32)
    w["dense_encoder.dense_conv_1.0.bias"] = np.zeros((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_1.1.weight"] = np.ones((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_1.1.bias"] = np.zeros((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_1.2.weight"] = np.full((hid,), 0.25, dtype=np.float32)

    _add_dense_block(w, "dense_encoder.dense_block.dense_block", hid, rng, scale)

    w["dense_encoder.dense_conv_2.0.weight"] = rng.normal(0.0, scale / np.sqrt(hid * 3), (hid, hid, 1, 3)).astype(np.float32)
    w["dense_encoder.dense_conv_2.0.bias"] = np.zeros((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_2.1.weight"] = np.ones((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_2.1.bias"] = np.zeros((hid,), dtype=np.float32)
    w["dense_encoder.dense_conv_2.2.weight"] = np.full((hid,), 0.25, dtype=np.float32)

    # TFMambaBlocks
    for i in range(cfg.num_tfmamba):
        for axis in ("time_mamba", "freq_mamba"):
            bp = f"TSMamba.{i}.{axis}"
            _add_mamba(w, f"{bp}.forward_blocks", cfg, rng, scale)
            _add_mamba(w, f"{bp}.backward_blocks", cfg, rng, scale)
            w[f"{bp}.output_proj.weight"] = rng.normal(0.0, scale / np.sqrt(2 * hid), (hid, 2 * hid)).astype(np.float32)
            w[f"{bp}.output_proj.bias"] = np.zeros((hid,), dtype=np.float32)
            w[f"{bp}.norm.weight"] = np.ones((hid,), dtype=np.float32)
            w[f"{bp}.norm.bias"] = np.zeros((hid,), dtype=np.float32)

    # Decoders
    for dec in ("mask_decoder", "phase_decoder"):
        _add_dense_block(w, f"{dec}.dense_block.dense_block", hid, rng, scale)
        for up_name, r in (("up_conv1", 2), ("up_conv2", 4)):
            w[f"{dec}.{up_name}.0.conv.weight"] = rng.normal(0.0, scale / np.sqrt(hid * 3), (hid * r, hid, 1, 3)).astype(np.float32)
            w[f"{dec}.{up_name}.0.conv.bias"] = np.zeros((hid * r,), dtype=np.float32)
            w[f"{dec}.{up_name}.1.weight"] = np.ones((hid,), dtype=np.float32)
            w[f"{dec}.{up_name}.1.bias"] = np.zeros((hid,), dtype=np.float32)
            w[f"{dec}.{up_name}.2.weight"] = np.full((hid,), 0.25, dtype=np.float32)

    w["mask_decoder.final_conv.weight"] = rng.normal(0.0, scale / np.sqrt(hid), (cfg.output_channel, hid, 1, 1)).astype(np.float32)
    w["mask_decoder.final_conv.bias"] = np.zeros((cfg.output_channel,), dtype=np.float32)
    w["phase_decoder.phase_conv_r.weight"] = rng.normal(0.0, scale / np.sqrt(hid), (cfg.output_channel, hid, 1, 1)).astype(np.float32)
    w["phase_decoder.phase_conv_r.bias"] = np.zeros((cfg.output_channel,), dtype=np.float32)
    w["phase_decoder.phase_conv_i.weight"] = rng.normal(0.0, scale / np.sqrt(hid), (cfg.output_channel, hid, 1, 1)).astype(np.float32)
    w["phase_decoder.phase_conv_i.bias"] = np.zeros((cfg.output_channel,), dtype=np.float32)

    return w
