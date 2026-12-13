"""CPU Eye Contact effect with blink/head-angle gating and GLSL iris redirection."""

from __future__ import annotations

import time

import numpy as np

from ....models.eye_contact import (
    EYE_CONTACT_MODES,
    AsyncEyeContactWorker,
    EyeContactConfig,
    EyeContactModel,
    EyeContactPrediction,
    EyeContactWeights,
    create_synthetic_weights,
    get_eye_contact_config,
)
from ...pixels import NATIVE_PIXEL_FORMATS, is_yuv422
from ..base import ComputeDevice, FrameContext, FrameEffect


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _compute_eye_redirect(
    pred: EyeContactPrediction,
    cfg: EyeContactConfig,
    strength: float,
) -> tuple[tuple[float, float], tuple[float, float], float, float]:
    """Compute per-eye UV shifts and blink/head-angle attenuated gains."""
    if strength <= 0.0:
        return (0.0, 0.0), (0.0, 0.0), 0.0, 0.0

    # Smoothly fade out correction on large head turns so extreme angles stay natural.
    yaw_gate = 1.0 - _smoothstep(cfg.max_yaw_deg * 0.65, cfg.max_yaw_deg, abs(pred.yaw_deg))
    pitch_gate = 1.0 - _smoothstep(cfg.max_pitch_deg * 0.65, cfg.max_pitch_deg, abs(pred.pitch_deg))
    pose_gate = yaw_gate * pitch_gate * max(0.0, min(1.0, pred.confidence))

    # Gate off during blinks using per-eye openness.
    l_blink = _smoothstep(cfg.blink_openness_min, cfg.blink_openness_min + 0.18, pred.left_eye.openness)
    r_blink = _smoothstep(cfg.blink_openness_min, cfg.blink_openness_min + 0.18, pred.right_eye.openness)

    l_gain = float(strength) * pose_gate * l_blink
    r_gain = float(strength) * pose_gate * r_blink

    def _eye_shift(eye_cx: float, eye_cy: float, rx: float, ry: float, ix: float, iy: float) -> tuple[float, float]:
        # Natural camera-facing iris target sits slightly above vertical eye midpoint.
        dx = eye_cx - ix
        dy = (eye_cy - 0.05 * ry) - iy
        # Apply deadzone normalized by eye radius
        norm = float(np.hypot(dx / max(rx, 1e-4), dy / max(ry, 1e-4)))
        if norm <= cfg.gaze_deadzone:
            return (0.0, 0.0)
        if cfg.gaze_deadzone > 0.0:
            scale = max(0.0, (norm - cfg.gaze_deadzone) / max(norm, 1e-5))
            dx *= scale
            dy *= scale
        # Clamp maximum UV displacement relative to eye box
        max_dx = rx * cfg.max_shift_ratio
        max_dy = ry * cfg.max_shift_ratio
        dx = max(-max_dx, min(max_dx, dx))
        dy = max(-max_dy, min(max_dy, dy))
        return (dx, dy)

    l_shift = _eye_shift(
        pred.left_eye.cx, pred.left_eye.cy, pred.left_eye.rx, pred.left_eye.ry, pred.left_eye.iris_x, pred.left_eye.iris_y
    )
    r_shift = _eye_shift(
        pred.right_eye.cx,
        pred.right_eye.cy,
        pred.right_eye.rx,
        pred.right_eye.ry,
        pred.right_eye.iris_x,
        pred.right_eye.iris_y,
    )
    return l_shift, r_shift, l_gain, r_gain


class EyeContactEffect(FrameEffect):
    """Real-time Eye Contact redirection supporting 'standard' and 'teleprompter' modes."""

    effect_name = "eye_contact"
    supported_device = ComputeDevice.CPU

    def __init__(
        self,
        *,
        device: ComputeDevice | str = ComputeDevice.CPU,
        mode: str = "standard",
        strength: float | None = None,
        input_size: int = 128,
        weights: EyeContactWeights | None = None,
        use_real_weights: bool = False,
        local_files_only: bool = False,
        async_eye: bool = True,
        eye_interval_s: float = 0.05,
    ) -> None:
        super().__init__(device=device)
        self.input_size = int(input_size)
        self._explicit_weights = weights
        self.use_real_weights = bool(use_real_weights)
        self.local_files_only = bool(local_files_only)
        self._worker = AsyncEyeContactWorker(interval_s=eye_interval_s)
        self._model: EyeContactModel | None = None
        self._frame_shape: tuple[int, int] | None = None
        self.last_prediction: EyeContactPrediction | None = None
        self._smooth_state: tuple[tuple[float, float], tuple[float, float], float, float] | None = None
        self._last_composite_t: float | None = None

        cfg = get_eye_contact_config(mode, input_size=self.input_size)
        self.eye_config = cfg
        resolved_strength = cfg.default_strength if strength is None else float(strength)
        self.set_params(
            mode=cfg.mode,
            strength=resolved_strength,
            async_eye=async_eye,
            eye_interval_s=eye_interval_s,
        )

    def set_params(self, **params: object) -> EyeContactEffect:
        """Validate and update live eye-contact mode, strength, and async cadence."""
        if "mode" in params:
            m = str(params["mode"]).lower().strip()
            if m not in EYE_CONTACT_MODES:
                raise ValueError(f"mode must be one of {EYE_CONTACT_MODES}, got {params['mode']!r}")
            self.mode = m
            self.eye_config = get_eye_contact_config(m, input_size=self.input_size)
            if self._model is not None:
                self._model.config = self.eye_config
            if "strength" not in params and hasattr(self, "strength"):
                self.strength = self.eye_config.default_strength
        if "strength" in params:
            val = float(params["strength"])  # type: ignore[arg-type]
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"strength must be in [0, 1], got {val}")
            self.strength = val
        if "async_eye" in params:
            new_async = bool(params["async_eye"])
            if getattr(self, "async_eye", False) and not new_async:
                self._worker.stop()
                self._smooth_state = None
                self._last_composite_t = None
            self.async_eye = new_async
        if "eye_interval_s" in params:
            val = float(params["eye_interval_s"])  # type: ignore[arg-type]
            if val < 0.0:
                raise ValueError(f"eye_interval_s must be >= 0, got {val}")
            self.eye_interval_s = val
            self._worker.interval_s = val

        unknown = set(params) - {"mode", "strength", "async_eye", "eye_interval_s"}
        if unknown:
            raise ValueError(f"Unknown or non-live parameter(s): {sorted(unknown)}")
        return self

    def setup(self, width: int, height: int, fps: float) -> None:
        super().setup(width, height, fps)
        self._worker.stop()
        self._smooth_state = None
        self._last_composite_t = None
        if self._model is None:
            if self._explicit_weights is not None:
                self._model = EyeContactModel(
                    self.eye_config,
                    self._explicit_weights,
                    backend=self.active_device.value,
                )
            elif self.use_real_weights:
                self._model = EyeContactModel(
                    self.eye_config,
                    None,
                    backend=self.active_device.value,
                    use_real_weights=True,
                    local_files_only=self.local_files_only,
                )
            else:
                self._model = EyeContactModel(
                    self.eye_config,
                    create_synthetic_weights(self.eye_config),
                    backend=self.active_device.value,
                )
        self._frame_shape = (height, width)

    @property
    def eye_updates(self) -> int:
        return self._worker.updates

    def apply_eye_prediction(
        self,
        frame: np.ndarray,
        pred: EyeContactPrediction,
        *,
        pixel_format: str | None = None,
    ) -> np.ndarray:
        """Apply gaze redirection for an explicit EyeContactPrediction in native format."""
        fmt = (pixel_format or ("YUYV" if frame.ndim == 3 and frame.shape[-1] == 4 else "RGB3")).upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {fmt!r}; expected one of {NATIVE_PIXEL_FORMATS}")
        self.last_prediction = pred

        if self.strength <= 0.0:
            return frame

        l_shift, r_shift, l_gain, r_gain = _compute_eye_redirect(pred, self.eye_config, self.strength)

        if self.async_eye:
            now = time.perf_counter()
            dt = (now - self._last_composite_t) if self._last_composite_t is not None else 0.0
            self._last_composite_t = now
            alpha = 1.0 if dt <= 0.0 or self._smooth_state is None else float(np.clip(1.0 - np.exp(-dt / 0.06), 0.15, 0.95))
            if alpha < 1.0 and self._smooth_state is not None:
                prev_ls, prev_rs, prev_lg, prev_rg = self._smooth_state
                l_shift = (prev_ls[0] + alpha * (l_shift[0] - prev_ls[0]), prev_ls[1] + alpha * (l_shift[1] - prev_ls[1]))
                r_shift = (prev_rs[0] + alpha * (r_shift[0] - prev_rs[0]), prev_rs[1] + alpha * (r_shift[1] - prev_rs[1]))
                l_gain = prev_lg + alpha * (l_gain - prev_lg)
                r_gain = prev_rg + alpha * (r_gain - prev_rg)
            self._smooth_state = (l_shift, r_shift, l_gain, r_gain)

        if l_gain <= 0.001 and r_gain <= 0.001:
            return frame

        from ...kivy_compositor import get_kivy_compositor

        l_ir = pred.left_eye.iris_r if pred.left_eye.iris_r > 0.0 else pred.left_eye.ry * 0.72
        r_ir = pred.right_eye.iris_r if pred.right_eye.iris_r > 0.0 else pred.right_eye.ry * 0.72

        return get_kivy_compositor().composite_eye_contact(
            frame,
            fmt,
            left_eye=(pred.left_eye.cx, pred.left_eye.cy, pred.left_eye.rx, pred.left_eye.ry),
            right_eye=(pred.right_eye.cx, pred.right_eye.cy, pred.right_eye.rx, pred.right_eye.ry),
            left_shift=l_shift,
            right_shift=r_shift,
            left_gain=l_gain,
            right_gain=r_gain,
            iris_radii=(l_ir, r_ir),
        )

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        pixel_format = (
            ctx.pixel_format.upper()
            if ctx is not None
            else ("YUYV" if frame.ndim == 3 and frame.shape[-1] == 4 else "RGB3")
        )
        if pixel_format not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {pixel_format!r}; expected one of {NATIVE_PIXEL_FORMATS}")

        h = frame.shape[0]
        if is_yuv422(pixel_format):
            if frame.ndim != 3 or frame.shape[2] != 4:
                raise ValueError(f"Expected packed {pixel_format} pairs, got {frame.shape}")
            pair_w = frame.shape[1]
            w = ctx.width if ctx is not None else pair_w * 2
            if pair_w * 2 != w:
                raise ValueError(f"Packed {pixel_format} width mismatch ({pair_w * 2} != {w})")
        else:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Expected {pixel_format} frame shaped (H, W, 3), got {frame.shape}")
            w = frame.shape[1]
            if ctx is not None and ctx.width != w:
                raise ValueError(f"{pixel_format} frame width mismatch ({w} != {ctx.width})")
        if ctx is not None and ctx.height != h:
            raise ValueError(f"{pixel_format} frame height mismatch ({h} != {ctx.height})")

        if self._model is None or self._frame_shape != (h, w):
            self.setup(w, h, ctx.fps if ctx else 30.0)
        assert self._model is not None

        pred = self._worker.step(
            self._model,
            frame,
            pixel_format,
            async_enabled=self.async_eye,
        )
        return self.apply_eye_prediction(frame, pred, pixel_format=pixel_format)

    def teardown(self) -> None:
        self._worker.stop()
        self._smooth_state = None
        self._last_composite_t = None
        self._frame_shape = None
        if self._model is not None:
            self._model.close()
            self._model = None
        super().teardown()
