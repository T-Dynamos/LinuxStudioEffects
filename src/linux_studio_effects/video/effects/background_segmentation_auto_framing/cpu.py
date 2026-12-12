"""CPU backend for combined Background Segmentation + Automatic Framing sharing one MODNet pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ....models.modnet import ModnetWeights
from ....models.modnet.host_ops import bilinear_resize_clamp01
from ...pixels import NATIVE_PIXEL_FORMATS, is_yuv422
from ..automatic_framing.cpu import _FRAMING_PARAM_KEYS, _FramingTracker
from ..background_segmentation.cpu import BackgroundSegmentationEffect
from ..base import ComputeDevice, FrameContext


class BackgroundSegmentationAutoFramingEffect(BackgroundSegmentationEffect):
    """Single-model portrait background segmentation with automatic pan/crop/zoom framing.

    Shares one ``ModnetModel`` and ``AsyncModnetWorker`` instance per update so
    both matte compositing and subject tracking use the exact same prediction.
    """

    effect_name = "background_segmentation_auto_framing"

    def __init__(
        self,
        *,
        quality: str = "balanced",
        variant: str = "webcam",
        max_size: int | None = None,
        use_real_weights: bool = True,
        local_files_only: bool = False,
        weights: ModnetWeights | None = None,
        mode: str = "blur",
        background_image: str | Path | np.ndarray | None = None,
        background_color: tuple[int, int, int] = (0, 255, 0),
        blur_strength: float = 1.0,
        blur_passes: tuple[int, int, int] | None = None,
        alpha_gamma: float = 1.0,
        matte_threshold: tuple[float, float] = (0.0, 1.0),
        temporal_alpha: float = 0.65,
        async_matte: bool = True,
        matte_interval_s: float = 0.0,
        min_zoom: float = 1.0,
        max_zoom: float = 2.0,
        zoom_bias: float = 1.0,
        headroom: float = 0.08,
        side_margin: float = 0.10,
        pan_smoothing: float = 0.14,
        zoom_smoothing: float = 0.10,
        deadzone: float = 0.025,
        min_subject_ratio: float = 0.015,
        lost_hold_frames: int = 30,
        async_tracking: bool | None = None,
        track_interval_s: float | None = None,
        name: str | None = None,
        device: ComputeDevice | str = ComputeDevice.CPU,
        enabled: bool = True,
    ) -> None:
        self._framing = _FramingTracker(
            min_zoom=min_zoom,
            max_zoom=max_zoom,
            zoom_bias=zoom_bias,
            headroom=headroom,
            side_margin=side_margin,
            pan_smoothing=pan_smoothing,
            zoom_smoothing=zoom_smoothing,
            deadzone=deadzone,
            min_subject_ratio=min_subject_ratio,
            lost_hold_frames=lost_hold_frames,
        )
        self._cached_framed_alpha_key: tuple[object, ...] | None = None
        self._cached_framed_alpha: np.ndarray | None = None
        resolved_async = async_matte if async_tracking is None else bool(async_tracking)
        resolved_interval = matte_interval_s if track_interval_s is None else float(track_interval_s)

        super().__init__(
            quality=quality,
            variant=variant,
            max_size=max_size,
            use_real_weights=use_real_weights,
            local_files_only=local_files_only,
            weights=weights,
            mode=mode,
            background_image=background_image,
            background_color=background_color,
            blur_strength=blur_strength,
            blur_passes=blur_passes,
            alpha_gamma=alpha_gamma,
            matte_threshold=matte_threshold,
            temporal_alpha=temporal_alpha,
            async_matte=resolved_async,
            matte_interval_s=resolved_interval,
            name=name,
            device=device,
            enabled=enabled,
        )
        # Validate initial framing bounds eagerly via set_params.
        self._framing.set_params(
            {
                "min_zoom": min_zoom,
                "max_zoom": max_zoom,
                "zoom_bias": zoom_bias,
                "headroom": headroom,
                "side_margin": side_margin,
                "pan_smoothing": pan_smoothing,
                "zoom_smoothing": zoom_smoothing,
                "deadzone": deadzone,
                "min_subject_ratio": min_subject_ratio,
                "lost_hold_frames": lost_hold_frames,
            }
        )

    @property
    def last_box(self) -> tuple[float, float, float, float] | None:
        return self._framing.last_box

    @property
    def last_crop(self) -> tuple[int, int, int, int] | None:
        return self._framing.last_crop

    @property
    def tracker_updates(self) -> int:
        return self._worker.updates

    @property
    def tracker_lag_frames(self) -> int:
        return self._worker.lag_frames

    @property
    def tracker_lag_ms(self) -> float:
        return self._worker.lag_ms

    def reset_tracking(self) -> None:
        """Reset pan/zoom smoothing state back to the full uncropped frame."""
        self._framing.reset()
        self._cached_framed_alpha_key = None
        self._cached_framed_alpha = None

    def update_framing_from_alpha(self, alpha: np.ndarray) -> tuple[float, float, float]:
        """Update smoothed normalized framing (cx, cy, zoom) from a predicted alpha matte."""
        return self._framing.update_from_alpha(alpha)

    def set_params(self, **params: object) -> BackgroundSegmentationAutoFramingEffect:
        """Validate and update both background segmentation and framing parameters."""
        framing_params = {k: v for k, v in params.items() if k in _FRAMING_PARAM_KEYS}
        if framing_params:
            self._framing.set_params(framing_params)

        seg_params = {k: v for k, v in params.items() if k not in _FRAMING_PARAM_KEYS}
        if "async_tracking" in seg_params:
            val = seg_params.pop("async_tracking")
            seg_params.setdefault("async_matte", val)
        if "track_interval_s" in seg_params:
            val = seg_params.pop("track_interval_s")
            seg_params.setdefault("matte_interval_s", val)
        if seg_params:
            super().set_params(**seg_params)
        return self

    def setup(self, width: int, height: int, fps: float) -> None:
        super().setup(width, height, fps)
        self.reset_tracking()

    def apply_alpha_background(
        self,
        frame: np.ndarray,
        alpha_raw: np.ndarray,
        *,
        pixel_format: str | None = None,
    ) -> np.ndarray:
        """Apply smoothed framing and background segmentation using the same MODNet matte."""
        fmt = (pixel_format or ("YUYV" if frame.ndim == 3 and frame.shape[-1] == 4 else "RGB3")).upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {fmt!r}; expected one of {NATIVE_PIXEL_FORMATS}")

        alpha_full = self._refine_alpha(alpha_raw, frame, fmt)
        cx, cy, zoom = self._framing.update_from_alpha(alpha_raw)
        yuv = is_yuv422(fmt)
        h = int(frame.shape[0])
        w = int(frame.shape[1] * 2) if yuv else int(frame.shape[1])

        x0, y0, crop_w, crop_h = self._framing.compute_crop(w, h, cx, cy, zoom)
        if crop_w < w or crop_h < h:
            from ...kivy_compositor import get_kivy_compositor

            framed = get_kivy_compositor().composite_crop_resize(frame, fmt, x0, y0, crop_w, crop_h, w, h)
            cache_key = (id(alpha_full), x0, y0, crop_w, crop_h, h, w)
            if self._cached_framed_alpha is not None and self._cached_framed_alpha_key == cache_key:
                alpha_out = self._cached_framed_alpha
            else:
                alpha_crop = np.ascontiguousarray(alpha_full[y0 : y0 + crop_h, x0 : x0 + crop_w], dtype=np.float32)
                alpha_out = bilinear_resize_clamp01(alpha_crop, h, w)
                self._cached_framed_alpha_key = cache_key
                self._cached_framed_alpha = alpha_out
            return self._composite_refined_alpha(framed, alpha_out, fmt)

        return self._composite_refined_alpha(frame, alpha_full, fmt)

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        return super().process(frame, ctx)

    def teardown(self) -> None:
        self.reset_tracking()
        super().teardown()
