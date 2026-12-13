"""Eye Contact landmark, blink, head-pose, and gaze estimation model."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ...video.pixels import resize_native
from .config import EyeContactConfig
from .weights import EyeContactWeights


@dataclass(frozen=True)
class EyeRegion:
    """Normalized [0, 1] geometry for one eye in full-frame image coordinates."""

    cx: float
    cy: float
    rx: float
    ry: float
    iris_x: float
    iris_y: float
    openness: float
    iris_r: float = 0.0


@dataclass(frozen=True)
class EyeContactPrediction:
    """Predicted eye ROIs, gaze offset, blink openness, and head pose."""

    left_eye: EyeRegion
    right_eye: EyeRegion
    gaze_x: float
    gaze_y: float
    yaw_deg: float
    pitch_deg: float
    confidence: float
    total_ms: float


def _conv3x3_s2_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compact stride-2 3x3 convolution + ReLU in NCHW float32."""
    c_in, h, w_in = x.shape
    c_out = w.shape[0]
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    oh, ow = (h + 1) // 2, (w_in + 1) // 2
    cols = np.empty((c_in * 9, oh * ow), dtype=np.float32)
    idx = 0
    for c in range(c_in):
        for ky in range(3):
            for kx in range(3):
                cols[idx] = padded[c, ky : ky + 2 * oh : 2, kx : kx + 2 * ow : 2].reshape(-1)
                idx += 1
    out = w.reshape(c_out, -1) @ cols + b[:, None]
    np.maximum(out, 0.0, out=out)
    return out.reshape(c_out, oh, ow)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


class EyeContactModel:
    """CPU/GPU/NPU eye-landmark and gaze estimator."""

    def __init__(
        self,
        config: EyeContactConfig,
        weights: EyeContactWeights | None = None,
        *,
        backend: str = "cpu",
        use_real_weights: bool = False,
        local_files_only: bool = False,
    ) -> None:
        self.config = config
        self.backend = backend.lower().strip()
        self._mp_pipeline = None
        self._ncnn_gpu = None
        if weights is None and use_real_weights:
            from .mediapipe_eye import MediaPipeEyePipeline

            self._mp_pipeline = MediaPipeEyePipeline(
                config,
                backend=self.backend,
                local_files_only=local_files_only,
            )
            self.weights = None
            return

        if weights is None:
            from .weights import create_synthetic_weights

            weights = create_synthetic_weights(config)
        self.weights = weights
        if self.backend == "gpu":
            from .ncnn_gpu import NcnnEyeContactRunner

            self._ncnn_gpu = NcnnEyeContactRunner(config, weights)
        elif self.backend != "cpu":
            from ...video.effects.base import DeviceUnavailableError

            raise DeviceUnavailableError(f"EyeContactModel backend {backend!r} is not implemented yet")

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Resize RGB (H, W, 3) to (3, S, S) float32 in [0, 1]."""
        s = self.config.input_size
        resized = resize_native(rgb, s, s, pixel_format="RGB3") if rgb.shape[:2] != (s, s) else rgb
        return np.ascontiguousarray(resized.transpose(2, 0, 1).astype(np.float32) * np.float32(1.0 / 255.0))

    def infer(self, rgb: np.ndarray) -> EyeContactPrediction:
        """Estimate eye ROIs, iris offsets, blink openness, and head pose."""
        if self._mp_pipeline is not None:
            return self._mp_pipeline.infer(rgb)
        if self._ncnn_gpu is not None:
            return self._ncnn_gpu.infer(rgb)
        assert self.weights is not None
        t0 = time.perf_counter()
        x = self.preprocess(rgb)
        w = self.weights
        h1 = _conv3x3_s2_relu(x, w.conv1_w, w.conv1_b)
        h2 = _conv3x3_s2_relu(h1, w.conv2_w, w.conv2_b)
        h3 = _conv3x3_s2_relu(h2, w.conv3_w, w.conv3_b)
        gap = h3.mean(axis=(1, 2))
        raw = w.head_w @ gap + w.head_b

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
        if self._mp_pipeline is not None:
            self._mp_pipeline.close()
            self._mp_pipeline = None
        if self._ncnn_gpu is not None:
            self._ncnn_gpu.close()
            self._ncnn_gpu = None
