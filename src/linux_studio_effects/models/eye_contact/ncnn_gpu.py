"""Eye Contact landmark & gaze inference runner using ncnn Vulkan compute."""

from __future__ import annotations

import os
import struct
import tempfile
import time

import numpy as np

from ...video.effects.base import DeviceUnavailableError
from ...video.pixels import resize_native
from .config import EyeContactConfig
from .model import EyeContactPrediction, EyeRegion, _sigmoid
from .weights import EyeContactWeights


def _build_eye_contact_ncnn_graph(weights: EyeContactWeights) -> tuple[str, bytes]:
    """Serialize EyeContactModel's 3-conv + GAP + FC graph into ncnn .param and .bin."""
    chunks: list[bytes] = []

    def _append(*arrays: np.ndarray) -> None:
        chunks.append(struct.pack("<I", 0))
        for arr in arrays:
            chunks.append(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    _append(weights.conv1_w, weights.conv1_b)
    _append(weights.conv2_w, weights.conv2_b)
    _append(weights.conv3_w, weights.conv3_b)
    _append(weights.head_w, weights.head_b)

    lines = [
        "7767517",
        "7 7",
        "Input            img      0 1 img",
        f"Convolution      conv1    1 1 img c1 0=16 1=3 2=1 3=2 4=1 5=1 6={weights.conv1_w.size} 9=1",
        f"Convolution      conv2    1 1 c1 c2 0=32 1=3 2=1 3=2 4=1 5=1 6={weights.conv2_w.size} 9=1",
        f"Convolution      conv3    1 1 c2 c3 0=48 1=3 2=1 3=2 4=1 5=1 6={weights.conv3_w.size} 9=1",
        "Pooling          gap      1 1 c3 gp 0=1 4=1",
        f"InnerProduct     head     1 1 gp out 0=14 1=1 2={weights.head_w.size}",
        "Split            out_end  1 1 out out_blob",
    ]
    # Replace Split with direct output 'out' (6 layers, 6 blobs)
    lines = [
        "7767517",
        "6 6",
        "Input            img      0 1 img",
        f"Convolution      conv1    1 1 img c1 0=16 1=3 2=1 3=2 4=1 5=1 6={weights.conv1_w.size} 9=1",
        f"Convolution      conv2    1 1 c1 c2 0=32 1=3 2=1 3=2 4=1 5=1 6={weights.conv2_w.size} 9=1",
        f"Convolution      conv3    1 1 c2 c3 0=48 1=3 2=1 3=2 4=1 5=1 6={weights.conv3_w.size} 9=1",
        "Pooling          gap      1 1 c3 gp 0=1 4=1",
        f"InnerProduct     head     1 1 gp out 0=14 1=1 2={weights.head_w.size}",
    ]
    return "\n".join(lines) + "\n", b"".join(chunks)


class NcnnEyeContactRunner:
    """EyeContact inference runner backed by ncnn Vulkan compute."""

    def __init__(
        self,
        config: EyeContactConfig,
        weights: EyeContactWeights,
        *,
        use_fp16: bool = True,
        gpu_device: int = 0,
    ) -> None:
        try:
            import ncnn
        except ImportError as exc:
            raise DeviceUnavailableError(f"ncnn Python package is not available: {exc}") from exc

        if ncnn.get_gpu_count() <= 0:
            raise DeviceUnavailableError("No Vulkan GPU device found by ncnn")

        self.config = config
        self.weights = weights
        self._ncnn = ncnn

        param_text, bin_bytes = _build_eye_contact_ncnn_graph(weights)
        net = ncnn.Net()
        net.set_vulkan_device(int(gpu_device))
        net.opt.use_vulkan_compute = True
        net.opt.use_fp16_packed = bool(use_fp16)
        net.opt.use_fp16_storage = bool(use_fp16)
        net.opt.use_fp16_arithmetic = False

        with tempfile.TemporaryDirectory() as tmpdir:
            param_path = os.path.join(tmpdir, "eye_contact.param")
            bin_path = os.path.join(tmpdir, "eye_contact.bin")
            with open(param_path, "w", encoding="utf-8") as f:
                f.write(param_text)
            with open(bin_path, "wb") as f:
                f.write(bin_bytes)
            if net.load_param(param_path) != 0:
                raise RuntimeError("ncnn failed to load EyeContact .param")
            if net.load_model(bin_path) != 0:
                raise RuntimeError("ncnn failed to load EyeContact .bin")
        self._net = net

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        s = self.config.input_size
        resized = resize_native(rgb, s, s, pixel_format="RGB3") if rgb.shape[:2] != (s, s) else rgb
        return np.ascontiguousarray(resized.transpose(2, 0, 1).astype(np.float32) * np.float32(1.0 / 255.0))

    def infer(self, rgb: np.ndarray) -> EyeContactPrediction:
        if self._net is None:
            raise RuntimeError("NcnnEyeContactRunner has been closed")
        t0 = time.perf_counter()
        x = self.preprocess(rgb)
        mat_in = self._ncnn.Mat(x).clone()
        ex = self._net.create_extractor()
        if ex.input("img", mat_in) != 0:
            raise RuntimeError("ncnn extractor failed on input 'img'")
        ret, mat_out = ex.extract("out")
        if ret != 0:
            raise RuntimeError(f"ncnn extractor failed on output 'out' (code={ret})")
        raw = np.asarray(mat_out, dtype=np.float32).reshape(-1)

        l_cx = float(np.clip(raw[0], 0.15, 0.85))
        l_cy = float(np.clip(raw[1], 0.15, 0.85))
        l_rx = float(np.clip(raw[2], 0.03, 0.20))
        l_ry = float(np.clip(raw[3], 0.015, 0.12))

        r_cx = float(np.clip(raw[4], 0.15, 0.85))
        r_cy = float(np.clip(raw[5], 0.15, 0.85))
        r_rx = float(np.clip(raw[6], 0.03, 0.20))
        r_ry = float(np.clip(raw[7], 0.015, 0.12))

        gaze_x = float(np.clip(np.tanh(raw[8]) * 0.5, -0.5, 0.5))
        gaze_y = float(np.clip(np.tanh(raw[9]) * 0.5, -0.5, 0.5))
        l_open = _sigmoid(float(raw[10]))
        r_open = _sigmoid(float(raw[11]))
        yaw_deg = float(np.tanh(raw[12]) * 35.0)
        pitch_deg = float(np.tanh(raw[13]) * 30.0)

        left = EyeRegion(
            cx=l_cx,
            cy=l_cy,
            rx=l_rx,
            ry=l_ry,
            iris_x=float(np.clip(l_cx + gaze_x * l_rx, 0.0, 1.0)),
            iris_y=float(np.clip(l_cy + gaze_y * l_ry, 0.0, 1.0)),
            openness=l_open,
        )
        right = EyeRegion(
            cx=r_cx,
            cy=r_cy,
            rx=r_rx,
            ry=r_ry,
            iris_x=float(np.clip(r_cx + gaze_x * r_rx, 0.0, 1.0)),
            iris_y=float(np.clip(r_cy + gaze_y * r_ry, 0.0, 1.0)),
            openness=r_open,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return EyeContactPrediction(
            left_eye=left,
            right_eye=right,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            confidence=1.0,
            total_ms=total_ms,
        )

    def close(self) -> None:
        if self._net is not None:
            self._net.clear()
            self._net = None
