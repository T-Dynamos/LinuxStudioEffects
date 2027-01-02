"""Interactive Textual TUI control panel for live LinuxStudioEffects."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Footer, Header, Input, LoadingIndicator, RadioButton, RadioSet, RichLog, Static

from .npu import probe_npu
from .video.effects.aesthetic_lut.cpu import BUILTIN_LUT_PRESETS
from .video import (
    ComputeDevice,
    EffectChain,
    FrameContext,
    FrameEffect,
    PipelineConfig,
    PipelinePlan,
    PipelineStats,
    VideoPipeline,
    available_effect_backends,
    create_effect,
    pick_default_camera,
    pick_default_loopback,
    plan_effect_pipeline,
    query_video_device,
)
from .video.pixels import NATIVE_PIXEL_FORMATS
from .video.io.v4l2 import create_loopback_device


_BLUR_QUALITY_LEVELS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("low", (1, 2, 4)),
    ("med", (2, 3, 6)),
    ("high", (3, 6, 12)),
)


def _parse_size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Expected WIDTHxHEIGHT, e.g. 1280x720") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Width and height must be positive")
    return width, height


def _fmt_elapsed(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:02d}:{mins:02d}:{rem:02d}" if hrs else f"{mins:02d}:{rem:02d}"


def _score_camera_mode(
    mode: Any,
    target_size: tuple[int, int] = (1920, 1080),
    target_fps: float = 30.0,
) -> tuple[Any, ...]:
    """Score a camera mode: prefer exact target_size @ target_fps, else downgrade cleanly."""
    tw, th = target_size
    target_pixels = tw * th
    pixels = mode.width * mode.height
    max_fps = max(mode.fps_options, default=0.0)
    meets_fps = max_fps >= (target_fps - 0.5)
    within_budget = pixels <= target_pixels
    exact_res = (mode.width, mode.height) == (tw, th)
    effective_pixels = pixels if within_budget else target_pixels - (pixels - target_pixels)
    aspect_diff = abs((mode.width / max(mode.height, 1)) - (tw / max(th, 1)))
    capped_fps = round(min(max_fps, target_fps), 1)
    is_native_raw = mode.pixel_format != "MJPG"
    return (
        int(exact_res and meets_fps),
        int(meets_fps),
        int(within_budget),
        capped_fps,
        effective_pixels,
        -round(aspect_diff, 3),
        int(is_native_raw),
        max_fps,
    )


def _select_camera_mode(
    modes: Any,
    target_size: tuple[int, int] = (1920, 1080),
    target_fps: float = 30.0,
) -> tuple[Any, float] | None:
    """Pick the highest-scoring raw or MJPG camera mode and negotiated target FPS."""
    compatible = [
        m
        for m in modes
        if m.pixel_format in NATIVE_PIXEL_FORMATS or m.pixel_format == "MJPG"
    ]
    if not compatible:
        return None
    best = max(compatible, key=lambda m: _score_camera_mode(m, target_size, target_fps))
    max_fps = max(best.fps_options, default=target_fps)
    chosen_fps = target_fps if max_fps >= (target_fps - 0.5) or max_fps <= 0.0 else max_fps
    return best, chosen_fps


def _ensure_loopback_device(
    device: str,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, Callable[[], None] | None]:
    """Resolve an existing accessible loopback device or create one without sudo."""

    def require_accessible(path_str: str) -> None:
        if not os.access(path_str, os.R_OK | os.W_OK):
            raise RuntimeError(
                f"{path_str} exists but is not readable/writable; ensure udev/video permissions allow non-root access."
            )

    if not device:
        existing = pick_default_loopback()
        if existing is not None:
            return existing.path, None
        video_nr = -1
        target_hint = "auto-assigned /dev/videoN"
    else:
        device_path = pathlib.Path(device)
        if device_path.exists():
            require_accessible(device)
            return device, None
        number = device_path.name.removeprefix("video")
        if device_path.parent != pathlib.Path("/dev") or not device_path.name.startswith("video") or not number.isdigit():
            raise RuntimeError(f"Cannot create {device}: expected /dev/videoN")
        video_nr = int(number)
        target_hint = device

    ctrl_path = pathlib.Path("/dev/v4l2loopback")
    cleanup: Callable[[], None] | None = None
    created_path: str | None = None

    if ctrl_path.exists() and os.access(ctrl_path, os.R_OK | os.W_OK):
        if log_fn is not None:
            log_fn(f"[yellow]Creating virtual camera ({target_hint}) without root...[/]")
        created_path, cleanup = create_loopback_device(video_nr=video_nr, card_label="LinuxStudioEffects Camera")
    elif os.geteuid() == 0:
        modprobe = shutil.which("modprobe") or "/usr/bin/modprobe"
        nr_args = [f"video_nr={video_nr}"] if video_nr >= 0 else []
        res = subprocess.run(
            [modprobe, "v4l2loopback", *nr_args, "card_label=LinuxStudioEffects Camera", "exclusive_caps=1"],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"modprobe v4l2loopback failed ({res.returncode})")
        if video_nr >= 0:
            created_path = f"/dev/video{video_nr}"
        cleanup = lambda: subprocess.run([modprobe, "-r", "v4l2loopback"], check=False)
    else:
        elevator = shutil.which("pkexec") or shutil.which("sudo")
        if elevator is None:
            raise RuntimeError("Could not initialize v4l2loopback virtual camera automatically (no pkexec or sudo found).")
        if log_fn is not None:
            log_fn(f"[yellow]Initializing virtual camera ({target_hint}) via {pathlib.Path(elevator).name}...[/]")
        nr_opt = f" video_nr={video_nr}" if video_nr >= 0 else ""
        setup_cmd = (
            f"modprobe v4l2loopback devices=1{nr_opt} card_label='LinuxStudioEffects Camera' exclusive_caps=1 && "
            "printf 'KERNEL==\"v4l2loopback\", TAG+=\"uaccess\"\\n"
            "SUBSYSTEM==\"video4linux\", KERNEL==\"video*\", DRIVERS==\"v4l2loopback\", TAG+=\"uaccess\"\\n' "
            "> /etc/udev/rules.d/99-v4l2loopback.rules && "
            "udevadm control --reload-rules && "
            "(test -e /dev/v4l2loopback && udevadm trigger /dev/v4l2loopback || true)"
        )
        res = subprocess.run([elevator, "sh", "-c", setup_cmd], check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Automatic v4l2loopback virtual camera initialization failed (exit code {res.returncode}).")
        if video_nr >= 0:
            created_path = f"/dev/video{video_nr}"

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        resolved = created_path or (existing.path if (existing := pick_default_loopback()) is not None else None)
        if resolved and pathlib.Path(resolved).exists() and os.access(resolved, os.R_OK | os.W_OK):
            if log_fn is not None:
                log_fn(f"[green]Ready virtual camera {resolved}[/]")
            return resolved, cleanup
        time.sleep(0.05)

    if cleanup is not None:
        try:
            cleanup()
        except Exception:
            pass
    raise RuntimeError(
        f"Loopback node created ({created_path or target_hint}) is not user-accessible without root. "
        "Add a udev rule granting `TAG+=\"uaccess\"` on v4l2loopback video nodes."
    )

_EFFECT_CHOICES = (
    "background_segmentation",
    "automatic_framing",
    "aesthetic_lut",
    "eye_contact",
    "mirror",
)

_LIGHT_SOURCES = ("left", "right", "top_left", "top_right", "bottom_left", "bottom_right")
_COLOR_PRESETS = ("warm_white", "golden", "candle", "soft_white", "cool_fill")
_BG_MODES = ("blur", "color", "matte")
_EYE_MODES = ("standard", "teleprompter")


class LiveControllerEffect(FrameEffect):
    """Thread-safe hot-swappable effect wrapper driving live TUI parameter and effect changes."""

    def __init__(self, primary: FrameEffect, mirror_enabled: bool = False) -> None:
        self._lock = threading.RLock()
        self._primary = primary
        self._mirror: FrameEffect = create_effect("mirror", device="cpu")
        self._mirror.enabled = bool(mirror_enabled)
        self._pending_teardown: list[FrameEffect] = []
        self._dims: tuple[int, int, float] | None = None
        super().__init__(name=primary.name, device=ComputeDevice.CPU, enabled=True)
        self.requested_device = primary.requested_device
        self.active_device = primary.active_device
        self.render_times_ms: deque[float] = deque(maxlen=120)
        self.first_frame_ms: float | None = None
        self.ema_render_ms: float = 0.0
        self.effect_lag_ms: float = 0.0
        self.ema_effect_lag_ms: float = 0.0
        self.effect_lag_frames: int = 0
        self.total_frames: int = 0

    def setup(self, width: int, height: int, fps: float) -> None:
        with self._lock:
            self._dims = (width, height, fps)
            self._mirror.setup(width, height, fps)
            self._primary.setup(width, height, fps)

    def swap_primary(self, new_effect: FrameEffect) -> None:
        with self._lock:
            old = self._primary
            if self._dims is not None:
                new_effect.setup(*self._dims)
            self._primary = new_effect
            self.name = new_effect.name
            self.requested_device = new_effect.requested_device
            self.active_device = new_effect.active_device
            self.render_times_ms.clear()
            self.first_frame_ms = None
            self.ema_render_ms = 0.0
            self.effect_lag_ms = 0.0
            self.ema_effect_lag_ms = 0.0
            self.effect_lag_frames = 0
            old.teardown()

    def set_mirror(self, enabled: bool) -> None:
        with self._lock:
            self._mirror.enabled = bool(enabled)

    def update_params(self, **params: object) -> None:
        with self._lock:
            targets = list(self._primary.effects) if isinstance(self._primary, EffectChain) else [self._primary]
            for eff in targets:
                fn = getattr(eff, "set_params", None)
                if not callable(fn):
                    continue
                try:
                    fn(**params)
                except (TypeError, ValueError):
                    # Chain may contain multiple effects; apply only supported params per effect.
                    for k, v in params.items():
                        try:
                            fn(**{k: v})
                        except (TypeError, ValueError):
                            pass

    @staticmethod
    def _read_effect_lag(eff: FrameEffect, fallback_ms: float) -> tuple[float, int]:
        targets = list(eff.effects) if isinstance(eff, EffectChain) else [eff]
        for target in targets:
            for ms_attr, fr_attr in (
                ("depth_lag_ms", "depth_lag_frames"),
                ("matte_lag_ms", "matte_lag_frames"),
                ("tracker_lag_ms", "tracker_lag_frames"),
                ("eye_lag_ms", "eye_lag_frames"),
            ):
                if hasattr(target, ms_attr):
                    return float(getattr(target, ms_attr)), int(getattr(target, fr_attr, 0))
        return fallback_ms, 0

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            eff = self._primary
            targets = list(eff.effects) if isinstance(eff, EffectChain) else [eff]
            samples = list(self.render_times_ms)
            med = float(np.median(samples)) if samples else (self.first_frame_ms or 0.0)
            p95 = float(np.percentile(samples, 95)) if samples else med
            stage_updates: list[int] = []
            model_ms: float | None = None
            for t in targets:
                u = int(
                    getattr(
                        t,
                        "matte_updates",
                        getattr(t, "tracker_updates", getattr(t, "eye_updates", 0)),
                    )
                )
                if u > 0:
                    stage_updates.append(u)
                res = getattr(t, "last_result", None)
                if res is not None and hasattr(res, "total_ms"):
                    model_ms = (model_ms or 0.0) + float(res.total_ms)
            updates = max(stage_updates, default=0)
            return {
                "effect": eff.name,
                "device": eff.active_device.value,
                "mirror": bool(self._mirror.enabled),
                "ema_ms": self.ema_render_ms,
                "med_ms": med,
                "p95_ms": p95,
                "frames": self.total_frames,
                "model_ms": model_ms,
                "updates": updates,
                "effect_lag_ms": self.effect_lag_ms,
                "ema_lag_ms": self.ema_effect_lag_ms,
                "effect_lag_frames": self.effect_lag_frames,
            }

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        with self._lock:
            cur = self._mirror.process(frame, ctx) if self._mirror.enabled else frame
            out = self._primary.process(cur, ctx)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lag_ms, lag_frames = self._read_effect_lag(self._primary, dt_ms)
        self.total_frames += 1
        self.effect_lag_ms = lag_ms
        self.effect_lag_frames = lag_frames
        self.ema_effect_lag_ms = lag_ms if self.ema_effect_lag_ms == 0.0 else (0.2 * lag_ms + 0.8 * self.ema_effect_lag_ms)
        if self.first_frame_ms is None:
            self.first_frame_ms = dt_ms
        else:
            self.render_times_ms.append(dt_ms)
            self.ema_render_ms = dt_ms if self.ema_render_ms == 0.0 else (0.2 * dt_ms + 0.8 * self.ema_render_ms)
        return out

    def teardown(self) -> None:
        with self._lock:
            self._primary.teardown()
            self._mirror.teardown()
            self._dims = None


_QUALITY_LEVELS: tuple[tuple[str, str, int, int], ...] = (
    ("ultra-fast", "fast", 160, 140),
    ("fast", "fast", 256, 196),
    ("balanced", "balanced", 256, 252),
    ("high", "high", 384, 336),
    ("ultra", "high", 512, 392),
)


class QualitySlider(Static):
    """Clickable/draggable unified Quality + Model Resolution slider."""

    _BAR_W = 20

    def __init__(self, level: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._level = max(0, min(len(_QUALITY_LEVELS) - 1, level))
        self._dragging = False

    def set_level(self, level: int) -> None:
        self._level = max(0, min(len(_QUALITY_LEVELS) - 1, level))
        self.update(self._render_slider())

    def _render_slider(self) -> Text:
        label, _, m_sz, v_sz = _QUALITY_LEVELS[self._level]
        filled = int(round(((self._level + 1) / len(_QUALITY_LEVELS)) * self._BAR_W))
        bar = "█" * filled + "░" * (self._BAR_W - filled)
        return Text.from_markup(f"[bold cyan][{bar}][/] [bold]{label}[/] (model={m_sz}px)")

    def on_mount(self) -> None:
        self.update(self._render_slider())

    def _set_from_event(self, event: events.MouseEvent) -> None:
        idx = int(round(np.clip((event.x - 1) / max(self._BAR_W - 1, 1), 0.0, 1.0) * (len(_QUALITY_LEVELS) - 1)))
        app = self.app
        if isinstance(app, StudioEffectsApp):
            app._set_quality_level(idx)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self._dragging = True
        self.capture_mouse()
        self._set_from_event(event)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging:
            self._set_from_event(event)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._dragging:
            self._dragging = False
            self.release_mouse()


class LightBallPad(Static):
    """Interactive 2D pad for moving the light ball direction (click or drag)."""

    _PAD_W = 21
    _PAD_H = 4

    def __init__(self, pos: tuple[float, float, float], enabled: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pos = pos
        self._enabled = enabled
        self._dragging = False

    def set_state(self, pos: tuple[float, float, float], enabled: bool) -> None:
        self._pos = pos
        self._enabled = enabled
        self.update(self._render_pad())

    def _render_pad(self) -> Text:
        lx, ly, lz = self._pos
        # Map [-0.5, 1.5] -> [0, W-1] / [0, H-1]
        gx = int(round(np.clip((lx + 0.5) / 2.0, 0.0, 1.0) * (self._PAD_W - 1)))
        gy = int(round(np.clip((ly + 0.5) / 2.0, 0.0, 1.0) * (self._PAD_H - 1)))
        ball_ch = "◉" if self._enabled else "○"
        lines: list[str] = []
        for y in range(self._PAD_H):
            row: list[str] = []
            for x in range(self._PAD_W):
                if x == gx and y == gy:
                    row.append(ball_ch)
                elif x == self._PAD_W // 2 and y == self._PAD_H // 2:
                    row.append("+")
                else:
                    row.append("·")
            lines.append("".join(row))
        status = "ON" if self._enabled else "OFF"
        hdr = f"Light Ball [{status}] x={lx:+.2f} y={ly:+.2f} z={lz:.2f}"
        color = "bold yellow" if self._enabled else "dim"
        return Text.from_markup(f"[{color}]{hdr}[/]\n" + "\n".join(lines))

    def on_mount(self) -> None:
        self.update(self._render_pad())

    def _move_from_event(self, event: events.MouseEvent) -> None:
        # Row 0 is the header label; pad rows start at y=1.
        px = int(event.x)
        py = int(event.y) - 1
        if py < 0:
            return
        nx = float(np.clip(px / max(self._PAD_W - 1, 1), 0.0, 1.0)) * 2.0 - 0.5
        ny = float(np.clip(py / max(self._PAD_H - 1, 1), 0.0, 1.0)) * 2.0 - 0.5
        app = self.app
        if isinstance(app, StudioEffectsApp):
            app._set_light_pos((round(nx, 2), round(ny, 2), self._pos[2]))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self._dragging = True
        self.capture_mouse()
        self._move_from_event(event)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging:
            self._move_from_event(event)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._dragging:
            self._dragging = False
            self.release_mouse()


class LoadingModal(ModalScreen[None]):
    """Non-blocking modal overlay shown while rebuilding the effect graph pipeline."""

    CSS = """
    LoadingModal {
        align: center middle;
        background: $background 60%;
    }
    #loading_box {
        width: 52;
        height: 9;
        padding: 1 2;
        border: round $accent;
        background: $surface;
        align: center middle;
    }
    #loading_msg {
        text-align: center;
        margin-bottom: 1;
    }
    """

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="loading_box"):
            yield Static(Text.from_markup(f"[bold cyan]{self._message}[/]"), id="loading_msg")
            yield LoadingIndicator()


class StudioEffectsApp(App[None]):
    """Interactive Textual studio control UI for LinuxStudioEffects."""

    TITLE = "LinuxStudioEffects Studio UI"
    SUB_TITLE = "NPU-Accelerated Camera Effects"

    CSS = """
    Screen {
        layout: vertical;
    }
    #stats_banner {
        height: 4;
        padding: 0 2;
        border: round $accent;
        background: $surface;
        content-align: left middle;
    }
    #main_row {
        height: 1fr;
    }
    #left_panel {
        width: 38;
        border: round $panel;
        padding: 0 1;
    }
    #effect_checks {
        height: auto;
        margin-bottom: 1;
    }
    #effect_checks Checkbox {
        height: 1;
        margin: 0;
        padding: 0 1;
        border: none;
        background: transparent;
    }
    #device_radio {
        height: auto;
        margin-bottom: 0;
        border: none;
        background: transparent;
    }
    #pipeline_panel {
        height: auto;
        padding: 1 1;
        margin-top: 1;
        border: round $accent;
        background: $surface;
    }
    #params_readout {
        height: auto;
        padding: 0 1;
        margin-top: 1;
        color: $text-muted;
    }
    #controls_panel {
        width: 1fr;
        border: round $panel;
        padding: 0 1;
    }
    .control_card {
        height: auto;
        border: round $panel;
        background: $surface;
        padding: 0 1;
        margin-bottom: 1;
    }
    .section_title {
        text-style: bold;
        color: $accent;
        margin-top: 0;
        margin-bottom: 0;
    }
    .btn_row {
        height: auto;
        align: left middle;
        margin-top: 0;
        margin-bottom: 1;
    }
    .btn_row Button {
        margin-right: 1;
        min-width: 9;
    }
    .val_badge {
        width: auto;
        min-width: 7;
        height: 3;
        padding: 0 1;
        margin-right: 1;
        content-align: center middle;
        color: $warning;
        text-style: bold;
    }
    #lut_path_input {
        width: 1fr;
        margin-right: 1;
    }
    #log_panel {
        height: 6;
        border: round $panel;
    }
    #quality_slider {
        height: 1;
        width: 1fr;
        content-align: left middle;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("m", "toggle_mirror", "Mirror"),
        Binding("l", "toggle_log", "Log"),
        Binding("c", "clear_log", "Clear"),
        Binding("1", "select_effect('background_segmentation')", "BGSeg"),
        Binding("2", "select_effect('automatic_framing')", "Framing"),
        Binding("3", "select_effect('aesthetic_lut')", "LUT"),
        Binding("4", "select_effect('eye_contact')", "Eye"),
    ]

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        raw_effects = getattr(args, "effects", None)
        if raw_effects:
            self._active_effects: list[str] = [e.strip() for e in str(raw_effects).split(",") if e.strip()]
        else:
            self._active_effects = [args.effect]
        self._device: str = args.device
        self._current_plan: PipelinePlan = plan_effect_pipeline(self._active_effects, requested_device=self._device)
        self._effect_name: str = "+".join(self._current_plan.effect_names) or "passthrough"
        self._quality: str = args.quality
        self._model_size: int | None = getattr(args, "input_size", None)
        _default_lvl = {"fast": 1, "balanced": 2, "high": 3}.get(self._quality, 2)
        self._quality_level: int = _default_lvl
        self._in_size: tuple[int, int] = (int(args.in_size[0]), int(args.in_size[1]))
        self._mirror: bool = bool(args.mirror)
        self._light_source: str = getattr(args, "light_source", "left")
        self._light_pos: tuple[float, float, float] = (0.35, 0.25, 1.15)
        self._show_light_ball: bool = False
        self._color_preset: str = getattr(args, "light_color_preset", "warm_white")
        self._intensity: float = float(args.light_intensity) if args.light_intensity is not None else 2.25
        self._blur_strength: float = float(args.blur_strength)
        self._blur_quality_idx: int = 1  # "med" -> (2, 3, 6)
        self._dof_range: float = float(args.dof_range)
        self._bg_mode: str = getattr(args, "bg_mode", "blur")
        self._max_zoom: float = float(getattr(args, "max_zoom", 2.0))
        self._lut: str = str(getattr(args, "lut", "warm_film"))
        self._lut_strength: float = float(getattr(args, "lut_strength", 1.0))
        self._eye_mode: str = str(getattr(args, "eye_mode", "standard"))
        self._eye_strength: float = float(getattr(args, "eye_strength", 0.72))

        self._audio_enabled: bool = bool(getattr(args, "audio", False))
        self._audio_enhance: bool = True
        self._audio_strength: float = float(getattr(args, "audio_strength", 1.0))
        self._audio_pipeline: Any = None
        self._audio_effect: Any = None

        self._stop_event = threading.Event()
        self._stream_restart_event = threading.Event()
        self._pipeline: VideoPipeline | None = None
        self._controller: LiveControllerEffect | None = None
        self._last_pipe_stats: PipelineStats | None = None
        self._stream_start_t = time.perf_counter()
        self._update_samples: deque[tuple[float, int]] = deque(maxlen=8)
        self._stats_timer: Any = None
        self._loading_modal: LoadingModal | None = None
        self._rebuild_gen: int = 0
        self._cleanup_lock = threading.Lock()
        self._cleaned_up: bool = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(Text.from_markup("[bold cyan]● READY[/] Starting pipeline..."), id="stats_banner")
        with Horizontal(id="main_row"):
            with VerticalScroll(id="left_panel"):
                yield Static("Effects (Multi-Select)", classes="section_title")
                with VerticalScroll(id="effect_checks"):
                    for name in _EFFECT_CHOICES:
                        yield Checkbox(name, id=f"eff_{name}", value=(name in self._active_effects))
                yield Static("Backend", classes="section_title")
                with RadioSet(id="device_radio"):
                    for dev in ("auto", "npu", "gpu", "cpu"):
                        yield RadioButton(dev.upper(), id=f"dev_{dev}", value=(dev == self._device))
                yield Static(Text.from_markup(self._pipeline_markup()), id="pipeline_panel")
                yield Static(Text.from_markup(self._params_summary()), id="params_readout")
            with VerticalScroll(id="controls_panel"):
                with VerticalScroll(classes="control_card"):
                    yield Static("Quality & Input Resolution", classes="section_title")
                    with Horizontal(classes="btn_row"):
                        yield Button("Qual -", id="qual_dec")
                        yield QualitySlider(self._quality_level, id="quality_slider")
                        yield Button("Qual +", id="qual_inc")
                    with Horizontal(classes="btn_row"):
                        res_choices: list[tuple[int, int]] = [(1920, 1080), (1280, 720), (640, 480)]
                        if self._in_size not in res_choices:
                            res_choices.insert(0, self._in_size)
                        for rw, rh in res_choices:
                            yield Button(f"{rw}x{rh}", id=f"res_{rw}x{rh}", variant="primary" if (rw, rh) == self._in_size else "default")
                with VerticalScroll(classes="control_card"):
                    yield Static("Background Segmentation & Framing", classes="section_title")
                    with Horizontal(classes="btn_row"):
                        for m in _BG_MODES:
                            yield Button(f"bg:{m}", id=f"bg_{m}", variant="primary" if m == self._bg_mode else "default")
                    with Horizontal(classes="btn_row"):
                        yield Button("Blur -", id="blur_dec")
                        yield Static(f"{self._blur_strength:.2f}", id="blur_val", classes="val_badge")
                        yield Button("Blur +", id="blur_inc")
                        yield Button("Zoom -", id="zoom_dec")
                        yield Static(f"{self._max_zoom:.2f}x", id="zoom_val", classes="val_badge")
                        yield Button("Zoom +", id="zoom_inc")
                    with Horizontal(classes="btn_row"):
                        yield Button("BlurQ -", id="blurq_dec")
                        yield Static(_BLUR_QUALITY_LEVELS[self._blur_quality_idx][0], id="blur_q_val", classes="val_badge")
                        yield Button("BlurQ +", id="blurq_inc")
                with VerticalScroll(classes="control_card"):
                    yield Static("Aesthetic LUT (.cube)", classes="section_title")
                    for row_start in range(0, len(BUILTIN_LUT_PRESETS), 4):
                        with Horizontal(classes="btn_row"):
                            for preset in BUILTIN_LUT_PRESETS[row_start : row_start + 4]:
                                yield Button(preset, id=f"lut_{preset}", variant="primary" if preset == self._lut else "default")
                    with Horizontal(classes="btn_row"):
                        yield Button("LUT -", id="lut_str_dec")
                        yield Static(f"{self._lut_strength:.2f}", id="lut_val", classes="val_badge")
                        yield Button("LUT +", id="lut_str_inc")
                        yield Input(
                            value="" if self._lut in BUILTIN_LUT_PRESETS else self._lut,
                            placeholder="/path/to/custom.cube",
                            id="lut_path_input",
                        )
                        yield Button("Load .cube", id="lut_load_btn")
                with VerticalScroll(classes="control_card"):
                    yield Static("Eye Contact", classes="section_title")
                    with Horizontal(classes="btn_row"):
                        for em in _EYE_MODES:
                            yield Button(f"eye:{em}", id=f"eye_{em}", variant="primary" if em == self._eye_mode else "default")
                        yield Button("Eye -", id="eye_str_dec")
                        yield Static(f"{self._eye_strength:.2f}", id="eye_val", classes="val_badge")
                        yield Button("Eye +", id="eye_str_inc")
                with VerticalScroll(classes="control_card"):
                    yield Static("Audio Studio (GPU / RE-USE)", classes="section_title")
                    with Horizontal(classes="btn_row"):
                        yield Button(
                            f"Virtual Mic: {'ON' if self._audio_enabled else 'OFF'}",
                            id="audio_toggle",
                            variant="primary" if self._audio_enabled else "default",
                        )
                        yield Checkbox("speech_enhance", id="audio_eff_speech_enhance", value=self._audio_enhance)
                    with Horizontal(classes="btn_row"):
                        yield Button("Enh -", id="audio_str_dec")
                        yield Static(f"{self._audio_strength:.2f}", id="audio_str_val", classes="val_badge")
                        yield Button("Enh +", id="audio_str_inc")
                        yield Static("[dim]Audio: OFF[/]", id="audio_status_readout")
        yield RichLog(id="log_panel", markup=True, highlight=False)
        yield Footer()

    def _pipeline_markup(self) -> str:
        plan = self._current_plan
        if not plan.stages:
            return "[bold cyan]Graph Pipeline:[/] passthrough (no effects selected)"
        shared = f" | [green]shared: {', '.join(plan.shared_models)}[/]" if plan.shared_models else ""
        lines = [
            f"[bold cyan]Graph Pipeline[/] (score=[bold]{plan.total_score:.1f}[/], est=[yellow]{plan.estimated_ms:.1f}ms[/]{shared}):"
        ]
        for idx, st in enumerate(plan.stages, 1):
            badge = f"{st.backend.upper()}+SHARED" if st.shared_from else st.backend.upper()
            note = f" [dim]({st.reason})[/]" if st.reason else ""
            lines.append(f"  {idx}. [bold]{st.effect_name}[/] [{badge}] {st.score:.0f}pt ~{st.estimated_ms:.1f}ms{note}")
        return "\n".join(lines)

    def _params_summary(self) -> str:
        ms_txt = f"{self._model_size}px" if self._model_size is not None else "preset"
        return (
            f"[bold]{self._device.upper()}[/] · {self._quality} ({ms_txt}) · {self._in_size[0]}x{self._in_size[1]}\n"
            f"bg={self._bg_mode} blur={self._blur_strength:.2f}({_BLUR_QUALITY_LEVELS[self._blur_quality_idx][0]}) zoom<={self._max_zoom:.2f}\n"
            f"lut={pathlib.Path(self._lut).name}@{self._lut_strength:.2f}\n"
            f"eye={self._eye_mode}@{self._eye_strength:.2f}"
        )

    def _build_single_effect(self, eff: str, backend: str) -> FrameEffect:
        is_offline = bool(self.args.image or self.args.frames)
        use_real = False if self.args.synthetic_weights else (self.args.real_weights or not (self.args.frames and not self.args.image))
        if not is_offline and not self.args.synthetic_weights:
            use_real = True
        use_async = not self.args.sync
        opts: dict[str, Any] = {}
        if eff in ("background_segmentation", "automatic_framing"):
            _, _, modnet_sz, _ = _QUALITY_LEVELS[self._quality_level]
            opts.update(
                quality=self._quality,
                max_size=self._model_size if self._model_size is not None else modnet_sz,
                use_real_weights=use_real,
                local_files_only=self.args.local_only,
            )
            if eff == "background_segmentation":
                opts.update(
                    mode=self._bg_mode,
                    blur_strength=self._blur_strength,
                    blur_passes=_BLUR_QUALITY_LEVELS[self._blur_quality_idx][1],
                    async_matte=use_async,
                )
            else:
                opts.update(max_zoom=self._max_zoom, async_tracking=use_async)
        elif eff == "aesthetic_lut":
            opts.update(lut=self._lut, strength=self._lut_strength)
        elif eff == "eye_contact":
            use_real = getattr(self.args, "real_weights", False) or (not getattr(self.args, "synthetic_weights", False))
            opts.update(
                mode=self._eye_mode,
                strength=self._eye_strength,
                use_real_weights=use_real,
                local_files_only=self.args.local_only,
                async_eye=not self.args.sync,
            )
        return create_effect(eff, device=backend, **opts)

    def _build_current_effect(self) -> FrameEffect:
        self._current_plan = plan_effect_pipeline(self._active_effects, requested_device=self._device)
        self._effect_name = "+".join(self._current_plan.effect_names) or "passthrough"
        if not self._current_plan.stages:
            return create_effect("passthrough", device="cpu")
        if len(self._current_plan.stages) == 1:
            st = self._current_plan.stages[0]
            return self._build_single_effect(st.effect_name, st.backend)
        built = [self._build_single_effect(st.effect_name, st.backend) for st in self._current_plan.stages]
        chain = EffectChain(built, name=self._effect_name)
        chain.active_device = built[0].active_device
        chain.requested_device = built[0].requested_device
        return chain

    def _log(self, msg: str) -> None:
        if not self.is_running:
            return
        logs = self.query("#log_panel")
        if logs:
            logs.first(RichLog).write(msg)

    def _show_loading_modal(self, msg: str) -> None:
        if self._stop_event.is_set() or not self.is_running:
            return
        if self._loading_modal is None:
            modal = LoadingModal(msg)
            self._loading_modal = modal
            self.push_screen(modal)
        else:
            try:
                self._loading_modal.query_one("#loading_msg", Static).update(Text.from_markup(f"[bold cyan]{msg}[/]"))
            except Exception:
                pass

    def on_mount(self) -> None:
        npu = probe_npu()
        self._log(f"[cyan]NPU probe:[/] available={npu.available} ({npu.reason or 'ready'})")
        self._stats_timer = self.set_interval(0.25, self._refresh_stats)
        if not getattr(self.args, "no_stream", False):
            self._show_loading_modal("Initializing & compiling pipeline...")
            self._run_stream_worker()
            if self._audio_enabled:
                self._start_audio_pipeline_worker()

    def _refresh_stats(self) -> None:
        if not self.is_running or self._stop_event.is_set() or self._controller is None:
            return
        banners = self.query("#stats_banner")
        if not banners:
            return
        banner = banners.first(Static)
        st = self._controller.snapshot_stats()
        now = time.perf_counter()
        elapsed = _fmt_elapsed(now - self._stream_start_t)
        cur_updates = int(st["updates"])
        if self._update_samples and cur_updates < self._update_samples[-1][1]:
            self._update_samples.clear()
        self._update_samples.append((now, cur_updates))
        if len(self._update_samples) >= 2:
            t_old, u_old = self._update_samples[0]
            updates_per_s = (cur_updates - u_old) / max(now - t_old, 1e-6)
        else:
            updates_per_s = 0.0
        ps = self._last_pipe_stats
        video_lag_ms = ps.avg_lag_ms if ps is not None else st["ema_ms"]
        fps_txt = (
            f"in={ps.input_fps:4.1f} out={ps.output_fps:4.1f} fps | drop={ps.dropped_in} | cpu={ps.cpu_percent:4.1f}%"
            if ps is not None
            else f"frames={st['frames']}"
        )
        m_txt = f"{st['model_ms']:.0f}ms" if st["model_ms"] is not None else "inline"
        lag_frames = st["effect_lag_frames"]
        lag_ms = st["effect_lag_ms"]
        line1 = (
            f"[bold green]● LIVE[/] [bold]{st['effect']}:{st['device']}[/]  "
            f"{fps_txt}  |  video_lag=[cyan]{video_lag_ms:.1f}ms[/] "
            f"(render=[yellow]{st['ema_ms']:.1f}ms[/], p95={st['p95_ms']:.1f}ms)  |  {elapsed}"
        )
        line2 = (
            f"[dim]Effect lag vs video:[/] [bold yellow]{lag_ms:.0f}ms[/] ([cyan]{lag_frames}f[/], ema={st['ema_lag_ms']:.0f}ms)  |  "
            f"[dim]Model:[/] [magenta]{m_txt}[/] ({updates_per_s:.1f} updates/s)"
        )
        if self._audio_pipeline is not None:
            try:
                ast = self._audio_pipeline.snapshot_stats()
                a_txt = (
                    f"[green]● MIC LIVE[/] {ast['virtual_mic']} · "
                    f"{ast['avg_process_ms']:.1f}ms/blk · blk={ast['blocks_processed']}"
                    if ast.get("running")
                    else "[dim]Audio: stopped[/]"
                )
                self._update_badge("audio_status_readout", a_txt)
            except Exception:
                pass
        banner.update(Text.from_markup(f"{line1}\n{line2}"))

    @work(thread=True, exclusive=True)
    def _run_stream_worker(self) -> None:
        try:
            eff = self._build_current_effect()
        except Exception as exc:
            self.call_from_thread(self._dismiss_loading_modal)
            self.call_from_thread(self._log, f"[red]Init error:[/] {exc}")
            return
        ctrl = LiveControllerEffect(eff, mirror_enabled=self._mirror)
        self._controller = ctrl
        self.call_from_thread(self._log, f"[green]Active effect:[/] {ctrl.name} on {ctrl.active_device.value}")

        # Offline image / synthetic mode or live V4L2 fallback if no camera exists
        use_image = bool(self.args.image)
        camera_info = None if (use_image or self.args.frames) else (
            query_video_device(self.args.input_device) if self.args.input_device else pick_default_camera()
        )
        if camera_info is not None:
            self._run_live_camera_loop(camera_info, ctrl)
            return
        self._run_offline_loop(ctrl)

    def _run_live_camera_loop(self, camera_info: Any, ctrl: LiveControllerEffect) -> None:
        picked = _select_camera_mode(camera_info.modes, self._in_size, self.args.fps)
        if picked is None:
            self.call_from_thread(self._log, "[yellow]No raw/MJPG camera mode found; switching to offline frames.[/]")
            self._run_offline_loop(ctrl)
            return
        mode, chosen_fps = picked
        out_fmt = self.args.pixel_format or ("YUYV" if mode.pixel_format == "MJPG" else mode.pixel_format)
        try:
            out_device, cleanup = _ensure_loopback_device(
                self.args.output_device,
                log_fn=lambda m: self.call_from_thread(self._log, m),
            )
        except Exception as exc:
            self.call_from_thread(self._dismiss_loading_modal)
            self.call_from_thread(self._log, f"[red]Loopback error:[/] {exc}")
            ctrl.teardown()
            return

        if self._stop_event.is_set() or self._stream_restart_event.is_set():
            self.call_from_thread(self._dismiss_loading_modal)
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
            ctrl.teardown()
            return

        cfg = PipelineConfig(
            input_device=camera_info.path,
            input_width=mode.width,
            input_height=mode.height,
            input_format=mode.pixel_format,
            output_device=out_device,
            output_width=mode.width,
            output_height=mode.height,
            output_format=out_fmt,
            input_fps=chosen_fps,
            output_fps=chosen_fps,
        )
        pipe = VideoPipeline(cfg, effect=ctrl)
        self._pipeline = pipe
        self._stream_start_t = time.perf_counter()
        self.call_from_thread(
            self._log,
            f"[cyan]Streaming[/] {camera_info.path} ({mode.width}x{mode.height} {mode.pixel_format} @ {chosen_fps:g}fps -> {out_fmt}) -> {out_device}",
        )
        def _on_pipe_stats(st: PipelineStats) -> None:
            self._last_pipe_stats = st
            if self._loading_modal is not None and not self._stop_event.is_set():
                self.call_from_thread(self._dismiss_loading_modal)

        try:
            pipe.run(
                duration_s=self.args.duration or None,
                stats_interval_s=0.25,
                on_stats=_on_pipe_stats,
            )
        except Exception as exc:
            self.call_from_thread(self._dismiss_loading_modal)
            self.call_from_thread(self._log, f"[red]Pipeline error:[/] {exc}")
        finally:
            self._pipeline = None
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
            try:
                ctrl.teardown()
            except Exception:
                pass

    def _run_offline_loop(self, ctrl: LiveControllerEffect) -> None:
        w, h = self._in_size
        fmt = (self.args.pixel_format or "RGB3").upper()
        if self.args.image:
            import av

            with av.open(str(self.args.image)) as cont:
                rgb = next(cont.decode(video=0)).to_ndarray(format="rgb24")
            if (rgb.shape[1], rgb.shape[0]) != (w, h):
                rgb = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(width=w, height=h).to_ndarray(format="rgb24")
            frame = np.ascontiguousarray(rgb, dtype=np.uint8)
            fmt = "RGB3"
        else:
            yy, xx = np.indices((h, w), dtype=np.uint16)
            frame = np.stack([(xx * 2) % 256, (yy * 2) % 256, (xx + yy) % 256], axis=2).astype(np.uint8)
            fmt = "RGB3"

        fps = float(self.args.fps or 30.0)
        ctrl.setup(w, h, fps)
        self._stream_start_t = time.perf_counter()
        self.call_from_thread(self._dismiss_loading_modal)
        idx = 0
        period = 1.0 / fps
        next_t = time.perf_counter()
        self.call_from_thread(self._log, f"[cyan]Offline stream[/] {w}x{h} {fmt} @ {fps:g} fps")
        try:
            while not self._stop_event.is_set() and not self._stream_restart_event.is_set():
                now = time.perf_counter()
                if next_t > now:
                    self._stop_event.wait(min(next_t - now, 0.05))
                    if self._stop_event.is_set() or self._stream_restart_event.is_set():
                        break
                ctrl.process(frame, FrameContext(idx + 1, idx / fps, w, h, fps, pixel_format=fmt))
                idx += 1
                next_t += period
        finally:
            ctrl.teardown()

    def _dismiss_loading_modal(self, gen: int | None = None) -> None:
        if gen is not None and gen != self._rebuild_gen:
            return
        modal = self._loading_modal
        if modal is not None:
            self._loading_modal = None
            try:
                if self.screen is modal:
                    self.pop_screen()
            except Exception:
                pass

    def _rebuild_effect(self) -> None:
        self._current_plan = plan_effect_pipeline(self._active_effects, requested_device=self._device)
        self._effect_name = "+".join(self._current_plan.effect_names) or "passthrough"
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))
        panels = self.query("#pipeline_panel")
        if panels:
            panels.first(Static).update(Text.from_markup(self._pipeline_markup()))
        if self._controller is None or self._stop_event.is_set():
            return
        self._rebuild_gen += 1
        gen = self._rebuild_gen
        msg = f"Rebuilding pipeline: {self._effect_name}..."
        self._show_loading_modal(msg)
        self._rebuild_effect_worker(gen)

    @work(thread=True, exclusive=True, group="rebuild")
    def _rebuild_effect_worker(self, gen: int) -> None:
        try:
            if self._stop_event.is_set() or gen != self._rebuild_gen:
                return
            ctrl = self._controller
            if ctrl is None:
                return
            new_eff = self._build_current_effect()
            if self._stop_event.is_set() or gen != self._rebuild_gen:
                try:
                    new_eff.teardown()
                except Exception:
                    pass
                return
            ctrl.swap_primary(new_eff)
            self._update_samples.clear()
            self.call_from_thread(self._after_rebuild_success, new_eff.name, new_eff.active_device.value)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.call_from_thread(self._log, f"[red]Failed switch:[/] {exc}")
        finally:
            if not self._stop_event.is_set():
                self.call_from_thread(self._dismiss_loading_modal, gen)

    def _after_rebuild_success(self, eff_name: str, dev_name: str) -> None:
        panels = self.query("#pipeline_panel")
        if panels:
            panels.first(Static).update(Text.from_markup(self._pipeline_markup()))
        self._log(f"[green]Pipeline updated:[/] {eff_name}:{dev_name}")

    def _restart_stream(self) -> None:
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))
        if getattr(self.args, "no_stream", False):
            return
        self._stream_restart_event.set()
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        if self._controller is not None:
            self._controller.teardown()
            self._controller = None

        def _relaunch() -> None:
            if self._stop_event.is_set():
                return
            self._stream_restart_event.clear()
            self._run_stream_worker()

        self.set_timer(0.15, _relaunch)

    def _set_quality_level(self, level: int) -> None:
        self._quality_level = max(0, min(len(_QUALITY_LEVELS) - 1, level))
        _, q_name, _, _ = _QUALITY_LEVELS[self._quality_level]
        self._quality = q_name
        self._model_size = None
        sliders = self.query("#quality_slider")
        if sliders:
            sliders.first(QualitySlider).set_level(self._quality_level)
        self._rebuild_effect()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "audio_eff_speech_enhance":
            self._audio_enhance = bool(event.value)
            if self._audio_effect is not None:
                self._audio_effect.enabled = self._audio_enhance
            self._log(f"Audio speech_enhance -> {'ON' if self._audio_enhance else 'OFF'}")
            return
        cid = event.checkbox.id or ""
        if not cid.startswith("eff_"):
            return
        name = cid.removeprefix("eff_")
        if event.value:
            if name not in self._active_effects:
                self._active_effects.append(name)
        else:
            if name in self._active_effects:
                self._active_effects.remove(name)
        self._rebuild_effect()

    def on_radio_set_changed(self, event: RadioSet.Changed) -> None:
        rid = event.radio_set.id
        bid = event.pressed.id or ""
        if rid == "device_radio" and bid.startswith("dev_"):
            self._device = bid.removeprefix("dev_")
        else:
            return
        self._rebuild_effect()

    def _set_light_pos(self, pos: tuple[float, float, float]) -> None:
        lx = round(float(np.clip(pos[0], -1.5, 1.5)), 2)
        ly = round(float(np.clip(pos[1], -1.5, 1.5)), 2)
        lz = round(float(np.clip(pos[2], 0.35, 2.5)), 2)
        self._light_pos = (lx, ly, lz)
        if self._controller and self._effect_name in ("aesthetic_light", "portrait_light"):
            self._controller.update_params(light_pos=self._light_pos)
        pads = self.query("#light_pad")
        if pads:
            pads.first(LightBallPad).set_state(self._light_pos, self._show_light_ball)
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))

    def action_toggle_light_ball(self) -> None:
        self._show_light_ball = not self._show_light_ball
        if self._controller and self._effect_name in ("aesthetic_light", "portrait_light"):
            self._controller.update_params(show_light_ball=self._show_light_ball)
        btns = self.query("#light_ball_toggle")
        if btns:
            b = btns.first(Button)
            b.label = f"Ball: {'ON' if self._show_light_ball else 'OFF'}"
            b.variant = "primary" if self._show_light_ball else "default"
        pads = self.query("#light_pad")
        if pads:
            pads.first(LightBallPad).set_state(self._light_pos, self._show_light_ball)
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))
        self._log(f"Light ball -> {'ON' if self._show_light_ball else 'OFF'}")

    def _set_btn_group_active(self, prefix: str, active_id: str) -> None:
        for btn in self.query("Button"):
            if (btn.id or "").startswith(prefix):
                btn.variant = "primary" if btn.id == active_id else "default"

    def _update_badge(self, widget_id: str, text: str) -> None:
        matches = self.query(f"#{widget_id}")
        if matches:
            matches.first(Static).update(text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in ("qual_dec", "qual_inc"):
            self._set_quality_level(self._quality_level + (-1 if bid == "qual_dec" else 1))
            return
        if bid in ("blur_dec", "blur_inc"):
            max_blur = 2.0 if "background_segmentation" in self._active_effects else 1.0
            self._blur_strength = round(max(0.0, min(max_blur, self._blur_strength + (-0.1 if bid == "blur_dec" else 0.1))), 2)
            self._update_badge("blur_val", f"{self._blur_strength:.2f}")
            if self._controller and "background_segmentation" in self._active_effects:
                self._controller.update_params(blur_strength=self._blur_strength)
        elif bid in ("blurq_dec", "blurq_inc"):
            self._blur_quality_idx = max(0, min(len(_BLUR_QUALITY_LEVELS) - 1, self._blur_quality_idx + (-1 if bid == "blurq_dec" else 1)))
            bq_name, bq_passes = _BLUR_QUALITY_LEVELS[self._blur_quality_idx]
            self._update_badge("blur_q_val", bq_name)
            if self._controller and "background_segmentation" in self._active_effects:
                self._controller.update_params(blur_passes=bq_passes)
                self._log(f"Blur quality -> {bq_name} {bq_passes}")
        elif bid.startswith("bg_"):
            self._bg_mode = bid.removeprefix("bg_")
            self._set_btn_group_active("bg_", bid)
            if self._controller and "background_segmentation" in self._active_effects:
                self._controller.update_params(mode=self._bg_mode)
                self._log(f"Segmentation mode -> {self._bg_mode}")
        elif bid in ("zoom_dec", "zoom_inc"):
            self._max_zoom = round(max(1.0, min(3.0, self._max_zoom + (-0.2 if bid == "zoom_dec" else 0.2))), 2)
            self._update_badge("zoom_val", f"{self._max_zoom:.2f}x")
            if self._controller and "automatic_framing" in self._active_effects:
                self._controller.update_params(max_zoom=self._max_zoom)
        elif bid == "lut_load_btn":
            self._apply_lut_selection(self.query_one("#lut_path_input", Input).value.strip())
            return
        elif bid in ("lut_str_dec", "lut_str_inc"):
            self._lut_strength = round(max(0.0, min(1.0, self._lut_strength + (-0.1 if bid == "lut_str_dec" else 0.1))), 2)
            self._update_badge("lut_val", f"{self._lut_strength:.2f}")
            if self._controller and "aesthetic_lut" in self._active_effects:
                self._controller.update_params(strength=self._lut_strength)
        elif bid.startswith("lut_"):
            self._apply_lut_selection(bid.removeprefix("lut_"))
            return
        elif bid in ("eye_str_dec", "eye_str_inc"):
            self._eye_strength = round(max(0.0, min(1.0, self._eye_strength + (-0.1 if bid == "eye_str_dec" else 0.1))), 2)
            self._update_badge("eye_val", f"{self._eye_strength:.2f}")
            if self._controller and "eye_contact" in self._active_effects:
                self._controller.update_params(strength=self._eye_strength)
        elif bid.startswith("eye_"):
            self._eye_mode = bid.removeprefix("eye_")
            self._set_btn_group_active("eye_", bid)
            if self._controller and "eye_contact" in self._active_effects:
                self._controller.update_params(mode=self._eye_mode, strength=self._eye_strength)
                self._log(f"Eye Contact mode -> {self._eye_mode}")
        elif bid == "audio_toggle":
            self._toggle_audio_pipeline()
            return
        elif bid in ("audio_str_dec", "audio_str_inc"):
            self._audio_strength = round(max(0.0, min(1.0, self._audio_strength + (-0.1 if bid == "audio_str_dec" else 0.1))), 2)
            self._update_badge("audio_str_val", f"{self._audio_strength:.2f}")
            if self._audio_effect is not None:
                self._audio_effect.set_params(strength=self._audio_strength)
            self._log(f"Audio strength -> {self._audio_strength:.2f}")
            return
        elif bid.startswith("res_"):
            self._in_size = _parse_size(bid.removeprefix("res_"))
            self.args.in_size = self._in_size
            self._set_btn_group_active("res_", bid)
            self._log(f"[cyan]Input resolution ->[/] {self._in_size[0]}x{self._in_size[1]}")
            self._restart_stream()
            return
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))

    def _apply_lut_selection(self, lut_value: str) -> None:
        if not lut_value:
            return
        try:
            from .video.effects.aesthetic_lut.cpu import load_cube_lut, resolve_lut_path

            resolved = resolve_lut_path(lut_value)
            load_cube_lut(str(resolved.resolve()))
            self._lut = lut_value
            for preset in BUILTIN_LUT_PRESETS:
                btns = self.query(f"#lut_{preset}")
                if btns:
                    btns.first(Button).variant = "primary" if preset == lut_value else "default"
            if self._controller and "aesthetic_lut" in self._active_effects:
                self._controller.update_params(lut=self._lut)
            self._log(f"Aesthetic LUT -> {pathlib.Path(lut_value).name}")
        except Exception as exc:
            self._log(f"[red]Invalid LUT {lut_value!r}:[/] {exc}")
        self.query_one("#params_readout", Static).update(Text.from_markup(self._params_summary()))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "lut_path_input":
            self._apply_lut_selection(event.value.strip())

    def action_toggle_mirror(self) -> None:
        self.action_select_effect("mirror")

    def action_toggle_log(self) -> None:
        log = self.query_one("#log_panel", RichLog)
        log.display = not log.display

    def action_clear_log(self) -> None:
        self.query_one("#log_panel", RichLog).clear()

    def action_select_effect(self, name: str) -> None:
        chk = self.query_one(f"#eff_{name}", Checkbox)
        chk.value = not chk.value

    def _toggle_audio_pipeline(self) -> None:
        self._audio_enabled = not self._audio_enabled
        btns = self.query("#audio_toggle")
        if btns:
            b = btns.first(Button)
            b.label = f"Virtual Mic: {'ON' if self._audio_enabled else 'OFF'}"
            b.variant = "primary" if self._audio_enabled else "default"
        if self._audio_enabled:
            self._update_badge("audio_status_readout", "[yellow]Starting Virtual Mic...[/]")
            self._start_audio_pipeline_worker()
        else:
            self._stop_audio_pipeline()
            self._update_badge("audio_status_readout", "[dim]Audio: OFF[/]")
            self._log("Audio virtual mic stopped (default source restored).")

    @work(thread=True, exclusive=True, group="audio")
    def _start_audio_pipeline_worker(self) -> None:
        try:
            from .audio import PipeWireAudioPipeline, create_audio_effect

            eff = create_audio_effect(
                "speech_enhance",
                device="gpu",
                strength=self._audio_strength,
                enabled=self._audio_enhance,
            )
            pipe = PipeWireAudioPipeline(effect=eff, sample_rate=48000, channels=1, block_size=480)
            pipe.start()
            if self._stop_event.is_set() or not self._audio_enabled:
                pipe.stop()
                return
            self._audio_effect = eff
            self._audio_pipeline = pipe
            self.call_from_thread(self._log, "[green]Audio virtual mic active:[/] lse_virtual_mic (default source, GPU RE-USE)")
        except Exception as exc:
            self._audio_enabled = False
            self.call_from_thread(self._log, f"[red]Audio error:[/] {exc}")
            self.call_from_thread(self._update_badge, "audio_status_readout", f"[red]Audio error[/]")
            btns = self.query("#audio_toggle")
            if btns:
                def _reset_btn() -> None:
                    b = btns.first(Button)
                    b.label = "Virtual Mic: OFF"
                    b.variant = "default"
                self.call_from_thread(_reset_btn)

    def _stop_audio_pipeline(self) -> None:
        pipe = self._audio_pipeline
        self._audio_pipeline = None
        self._audio_effect = None
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass

    def _cleanup_resources(self) -> None:
        with self._cleanup_lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
        self._stop_event.set()
        self._stream_restart_event.set()
        self._stop_audio_pipeline()
        if self._stats_timer is not None:
            try:
                self._stats_timer.stop()
            except Exception:
                pass
            self._stats_timer = None
        pipe = self._pipeline
        self._pipeline = None
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass
        ctrl = self._controller
        self._controller = None
        if ctrl is not None:
            try:
                ctrl.teardown()
            except Exception:
                pass

    async def action_quit(self) -> None:
        self._dismiss_loading_modal()
        self._cleanup_resources()
        self.workers.cancel_all()
        self.exit()

    def on_unmount(self) -> None:
        self._cleanup_resources()
        self.workers.cancel_all()


def main(argv: list[str] | None = None) -> int:
    catalog = available_effect_backends()
    parser = argparse.ArgumentParser(prog="lse", description="Textual interactive UI for LinuxStudioEffects")
    parser.add_argument("--effect", choices=sorted(catalog), default="background_segmentation")
    parser.add_argument("--effects", default="", help="Comma-separated effects to compose into a scored graph pipeline")
    parser.add_argument("--device", choices=("auto", "cpu", "npu"), default="auto")
    parser.add_argument("--quality", choices=("fast", "balanced", "high"), default="balanced")
    parser.add_argument("--variant", choices=("small", "base", "large"))
    parser.add_argument("--input-size", type=int)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--in-size", type=_parse_size, default=(1920, 1080))
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--pixel-format", choices=NATIVE_PIXEL_FORMATS)
    parser.add_argument("--input-device", default="")
    parser.add_argument("--output-device", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--image")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--real-weights", action="store_true")
    parser.add_argument("--blur-strength", type=float, default=0.6)
    parser.add_argument("--dof-range", type=float, default=0.25)
    parser.add_argument("--light-source", default="left")
    parser.add_argument("--light-color-preset", default="warm_white")
    parser.add_argument("--light-intensity", type=float)
    parser.add_argument("--bg-mode", default="blur")
    parser.add_argument("--max-zoom", type=float, default=2.0)
    parser.add_argument("--lut", default="warm_film")
    parser.add_argument("--lut-strength", type=float, default=1.0)
    parser.add_argument("--eye-mode", choices=_EYE_MODES, default="standard")
    parser.add_argument("--eye-strength", type=float, default=0.72)
    parser.add_argument("--cpu-composite", action="store_true")
    parser.add_argument("--audio", action="store_true", help="Enable PipeWire virtual mic with GPU RE-USE speech enhancement")
    parser.add_argument("--audio-strength", type=float, default=1.0, help="Audio speech enhancement wet/dry mix (0.0-1.0)")
    args = parser.parse_args(argv)
    StudioEffectsApp(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
