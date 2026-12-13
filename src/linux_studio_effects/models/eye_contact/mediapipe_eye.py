"""Real pretrained MediaPipe BlazeFace + Iris landmark pipeline (CPU NumPy, ncnn Vulkan GPU, and AMD NPU1)."""

from __future__ import annotations

import math
import time

import numpy as np

from ...video.pixels import resize_native
from .config import EyeContactConfig
from .model import EyeContactPrediction, EyeRegion
from .tflite_graph import (
    NcnnTfliteRunner,
    TfliteGraph,
    ensure_mediapipe_eye_models,
    load_tflite_graph,
)


def _blazeface_anchors() -> np.ndarray:
    """Generate the 896 (cx, cy) anchors for face_detection_short_range.tflite."""
    anchors: list[tuple[float, float]] = []
    for grid, count in ((16, 2), (8, 6)):
        for y in range(grid):
            cy = (y + 0.5) / grid
            for x in range(grid):
                cx = (x + 0.5) / grid
                for _ in range(count):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class MediaPipeEyePipeline:
    """Runs BlazeFace short-range + 2x Iris Landmark on CPU, ncnn Vulkan GPU, or AMD NPU1."""

    def __init__(
        self,
        config: EyeContactConfig,
        *,
        backend: str = "cpu",
        local_files_only: bool = False,
    ) -> None:
        self.config = config
        self.backend = backend.lower().strip()
        face_path, iris_path = ensure_mediapipe_eye_models(local_files_only=local_files_only)
        self._face_graph: TfliteGraph = load_tflite_graph(face_path)
        self._iris_graph: TfliteGraph = load_tflite_graph(iris_path)
        self._anchors = _blazeface_anchors()

        self._face_gpu: NcnnTfliteRunner | None = None
        self._iris_gpu: NcnnTfliteRunner | None = None
        self._npu: object | None = None
        if self.backend == "gpu":
            self._face_gpu = NcnnTfliteRunner(self._face_graph, use_fp16=True)
            self._iris_gpu = NcnnTfliteRunner(self._iris_graph, use_fp16=True)
        elif self.backend == "npu":
            from ...npu import probe_npu
            from ...video.effects.base import DeviceUnavailableError
            from .npu import EyeContactNpuEngine

            status = probe_npu()
            if not status.available:
                raise DeviceUnavailableError(status.detail or "AMD NPU is not available")
            self._npu = EyeContactNpuEngine(self._face_graph, self._iris_graph)
        elif self.backend != "cpu":
            from ...video.effects.base import DeviceUnavailableError

            raise DeviceUnavailableError(f"MediaPipeEyePipeline backend {backend!r} is not implemented")

    def _run_face(self, x_nhwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._npu is not None:
            outs = self._npu.run_face(x_nhwc)  # type: ignore[attr-defined]
        elif self._face_gpu is not None:
            outs = self._face_gpu.run(x_nhwc)
        else:
            outs = self._face_graph.run_cpu(x_nhwc)
        reg = np.asarray(outs[0], dtype=np.float32).reshape(896, 16)
        cls = np.asarray(outs[1], dtype=np.float32).reshape(896)
        return reg, cls

    def _run_iris(self, x_nhwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._npu is not None:
            outs = self._npu.run_iris(x_nhwc)  # type: ignore[attr-defined]
        elif self._iris_gpu is not None:
            outs = self._iris_gpu.run(x_nhwc)
        else:
            outs = self._iris_graph.run_cpu(x_nhwc)
        eye_lm = np.asarray(outs[0], dtype=np.float32).reshape(71, 3)
        iris_lm = np.asarray(outs[1], dtype=np.float32).reshape(5, 3)
        return eye_lm, iris_lm

    @staticmethod
    def _letterbox_128(rgb: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        """Resize RGB (H, W, 3) into 128x128 preserving aspect ratio; return tensor & unpad params."""
        h, w, _ = rgb.shape
        scale = min(128.0 / w, 128.0 / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = resize_native(rgb, nw, nh, pixel_format="RGB3") if (w, h) != (nw, nh) else rgb
        canvas = np.zeros((128, 128, 3), dtype=np.uint8)
        px = (128 - nw) // 2
        py = (128 - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        x = (canvas.astype(np.float32) * np.float32(1.0 / 127.5)) - np.float32(1.0)
        return x[None, ...], px / 128.0, py / 128.0, nw / 128.0, nh / 128.0

    @staticmethod
    def _crop_eye_64(rgb: np.ndarray, cx: float, cy: float, box_size_px: float, *, flip_h: bool) -> tuple[np.ndarray, float, float, float]:
        h, w, _ = rgb.shape
        half = max(8, int(round(box_size_px * 0.5)))
        cx_px = int(round(cx * w))
        cy_px = int(round(cy * h))
        x0 = cx_px - half
        y0 = cy_px - half
        side = half * 2
        crop = np.zeros((side, side, 3), dtype=np.uint8)

        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
        if flip_h:
            crop = np.ascontiguousarray(crop[:, ::-1, :])
        small = resize_native(crop, 64, 64, pixel_format="RGB3")
        x = (small.astype(np.float32) * np.float32(1.0 / 255.0))[None, ...]
        return x, x0 / float(w), y0 / float(h), side / float(w)

    def infer(self, rgb: np.ndarray) -> EyeContactPrediction:
        t0 = time.perf_counter()
        h, w, _ = rgb.shape
        x_face, pad_x, pad_y, valid_w, valid_h = self._letterbox_128(rgb)
        reg, cls = self._run_face(x_face)
        scores = _sigmoid_np(cls)
        best = int(np.argmax(scores))
        best_score = float(scores[best])

        if best_score < 0.45:
            neutral_l = EyeRegion(0.40, 0.40, 0.08, 0.04, 0.40, 0.40, 0.0)
            neutral_r = EyeRegion(0.60, 0.40, 0.08, 0.04, 0.60, 0.40, 0.0)
            return EyeContactPrediction(
                left_eye=neutral_l,
                right_eye=neutral_r,
                gaze_x=0.0,
                gaze_y=0.0,
                yaw_deg=0.0,
                pitch_deg=0.0,
                confidence=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ax, ay = float(self._anchors[best, 0]), float(self._anchors[best, 1])
        r = reg[best]

        def _unpad(dx: float, dy: float) -> tuple[float, float]:
            nx = (ax + dx / 128.0 - pad_x) / max(valid_w, 1e-4)
            ny = (ay + dy / 128.0 - pad_y) / max(valid_h, 1e-4)
            return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))

        # BlazeFace keypoints: 0=right_eye (viewer left), 1=left_eye (viewer right), 2=nose, 3=mouth
        re_x, re_y = _unpad(float(r[4]), float(r[5]))
        le_x, le_y = _unpad(float(r[6]), float(r[7]))
        nose_x, nose_y = _unpad(float(r[8]), float(r[9]))
        mouth_x, mouth_y = _unpad(float(r[10]), float(r[11]))

        eye_dx_px = (le_x - re_x) * w
        eye_dy_px = (le_y - re_y) * h
        eye_dist_px = max(16.0, math.hypot(eye_dx_px, eye_dy_px))
        crop_side_px = eye_dist_px * 1.15

        mid_x = 0.5 * (re_x + le_x)
        mid_y = 0.5 * (re_y + le_y)
        yaw_deg = float(np.clip((nose_x - mid_x) * w / eye_dist_px * 65.0, -45.0, 45.0))
        face_h_px = max(16.0, abs(mouth_y - mid_y) * h)
        pitch_ratio = (nose_y - mid_y) * h / face_h_px
        pitch_deg = float(np.clip((pitch_ratio - 0.50) * 65.0, -40.0, 40.0))

        def _predict_eye(cx: float, cy: float, *, flip_h: bool) -> EyeRegion:
            x_eye, x0_n, y0_n, side_w_n = self._crop_eye_64(rgb, cx, cy, crop_side_px, flip_h=flip_h)
            side_h_n = side_w_n * (w / float(h))
            eye_lm, iris_lm = self._run_iris(x_eye)

            # Eye contour landmarks (0..15) in [0..64] crop space
            contour = eye_lm[:16, :2]
            if flip_h:
                contour = contour.copy()
                contour[:, 0] = 64.0 - contour[:, 0]
            min_x, min_y = float(contour[:, 0].min()), float(contour[:, 1].min())
            max_x, max_y = float(contour[:, 0].max()), float(contour[:, 1].max())
            ew = max(4.0, max_x - min_x)
            eh = max(1.0, max_y - min_y)
            openness = float(np.clip((eh / ew - 0.12) / 0.28, 0.0, 1.0))

            c_x64 = 0.5 * (min_x + max_x)
            c_y64 = 0.5 * (min_y + max_y)
            ix64 = float(64.0 - iris_lm[0, 0]) if flip_h else float(iris_lm[0, 0])
            iy64 = float(iris_lm[0, 1])
            iris_r64 = float(np.mean(np.linalg.norm(iris_lm[1:5, :2] - iris_lm[0, :2], axis=-1)))

            return EyeRegion(
                cx=float(np.clip(x0_n + (c_x64 / 64.0) * side_w_n, 0.0, 1.0)),
                cy=float(np.clip(y0_n + (c_y64 / 64.0) * side_h_n, 0.0, 1.0)),
                rx=float(np.clip((ew * 0.52 / 64.0) * side_w_n, 0.01, 0.25)),
                ry=float(np.clip((max(eh * 0.55, ew * 0.24) / 64.0) * side_h_n, 0.008, 0.18)),
                iris_x=float(np.clip(x0_n + (ix64 / 64.0) * side_w_n, 0.0, 1.0)),
                iris_y=float(np.clip(y0_n + (iy64 / 64.0) * side_h_n, 0.0, 1.0)),
                openness=openness,
                iris_r=float(np.clip((iris_r64 / 64.0) * side_w_n, 0.004, 0.12)),
            )

        left_eye = _predict_eye(re_x, re_y, flip_h=False)
        right_eye = _predict_eye(le_x, le_y, flip_h=True)
        gaze_x = 0.5 * (
            (left_eye.iris_x - left_eye.cx) / max(left_eye.rx, 1e-4)
            + (right_eye.iris_x - right_eye.cx) / max(right_eye.rx, 1e-4)
        )
        gaze_y = 0.5 * (
            (left_eye.iris_y - left_eye.cy) / max(left_eye.ry, 1e-4)
            + (right_eye.iris_y - right_eye.cy) / max(right_eye.ry, 1e-4)
        )

        return EyeContactPrediction(
            left_eye=left_eye,
            right_eye=right_eye,
            gaze_x=float(gaze_x),
            gaze_y=float(gaze_y),
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            confidence=best_score,
            total_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def close(self) -> None:
        if self._npu is not None:
            self._npu.close()  # type: ignore[attr-defined]
            self._npu = None
        if self._face_gpu is not None:
            self._face_gpu.close()
            self._face_gpu = None
        if self._iris_gpu is not None:
            self._iris_gpu.close()
            self._iris_gpu = None
