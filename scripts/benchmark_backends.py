#!/usr/bin/env python3
"""Benchmark CPU, GPU (ncnn Vulkan + Kivy FBO), and NPU backends across effects and quality presets.

Measures model updates/sec (inference throughput) and end-to-end 720p YUYV effect FPS,
verifies quality switching (fast -> balanced -> high), and plots comparison charts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import pathlib
import sys
import time
from typing import Any

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linux_studio_effects.video import FrameContext, create_effect, is_device_available
from linux_studio_effects.video.models.modnet.config import get_modnet_config
from linux_studio_effects.video.models.modnet.model import ModnetModel
from linux_studio_effects.video.models.modnet.weights import create_synthetic_weights as create_modnet_weights
from linux_studio_effects.video.models.video_depth_anything.config import get_video_depth_config
from linux_studio_effects.video.models.video_depth_anything.model import VideoDepthAnythingModel
from linux_studio_effects.video.models.video_depth_anything.weights import create_synthetic_weights as create_vda_weights

_BACKENDS = ("gpu", "cpu", "npu")
_MODNET_QUALITIES = (("fast", 160), ("balanced", 256), ("high", 384))
_VDA_QUALITIES = (("fast", "small", 196), ("balanced", "base", 252), ("high", "base", 336))


@dataclass
class BenchRow:
    category: str  # "model" or "effect"
    name: str
    quality: str
    backend: str
    median_ms: float
    rate_per_s: float  # updates/s for models, FPS for effects


def _bench_modnet_models(rgb: np.ndarray, *, warmup: int, iters: int) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for q_name, max_size in _MODNET_QUALITIES:
        cfg = get_modnet_config("webcam", max_size=max_size)
        weights = create_modnet_weights(cfg)
        for backend in _BACKENDS:
            if not is_device_available(backend):
                continue
            model = ModnetModel(cfg, weights, backend=backend)
            try:
                for _ in range(warmup):
                    model.infer(rgb)
                times: list[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    res = model.infer(rgb)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    assert np.isfinite(res.alpha).all()
                med_ms = float(np.median(times))
                ups = 1000.0 / med_ms if med_ms > 0 else 0.0
                rows.append(BenchRow("model", "MODNet", f"{q_name} ({max_size}px)", backend, med_ms, ups))
                print(f"[Model ] MODNet          {q_name:8s} ({max_size}px) {backend:3s}: {med_ms:7.2f} ms | {ups:6.1f} updates/s", flush=True)
            finally:
                model.close()
    return rows


def _bench_vda_models(rgb: np.ndarray, *, warmup: int, iters: int) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for q_name, variant, input_size in _VDA_QUALITIES:
        cfg = get_video_depth_config(variant, input_size=input_size)
        weights = create_vda_weights(cfg)
        for backend in _BACKENDS:
            if not is_device_available(backend):
                continue
            model = VideoDepthAnythingModel(cfg, weights, backend=backend)
            try:
                for _ in range(warmup):
                    model.infer(rgb)
                times: list[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    res = model.infer(rgb)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    assert np.isfinite(res.depth).all()
                med_ms = float(np.median(times))
                ups = 1000.0 / med_ms if med_ms > 0 else 0.0
                rows.append(BenchRow("model", "VideoDepthAnything", f"{q_name} ({variant}@{input_size})", backend, med_ms, ups))
                print(f"[Model ] VDA             {q_name:8s} ({variant}@{input_size}) {backend:3s}: {med_ms:7.2f} ms | {ups:6.1f} updates/s", flush=True)
            finally:
                model.close()
    return rows


def _bench_effects(yuyv: np.ndarray, w: int, h: int, *, warmup: int, iters: int) -> list[BenchRow]:
    rows: list[BenchRow] = []
    # 1. MODNet-driven effects: switch max_size across fast/balanced/high
    for eff_name, async_key in (("background_segmentation", "async_matte"), ("automatic_framing", "async_tracking")):
        for backend in _BACKENDS:
            if not is_device_available(backend):
                continue
            for q_name, max_size in _MODNET_QUALITIES:
                fx = create_effect(eff_name, device=backend, max_size=max_size, use_real_weights=False, **{async_key: False})
                try:
                    fx.setup(w, h, 30.0)
                    for i in range(warmup):
                        fx.process(yuyv, FrameContext(i + 1, i / 30.0, w, h, 30.0, pixel_format="YUYV"))
                    times: list[float] = []
                    for i in range(iters):
                        t0 = time.perf_counter()
                        out = fx.process(yuyv, FrameContext(i + 10, (i + 10) / 30.0, w, h, 30.0, pixel_format="YUYV"))
                        times.append((time.perf_counter() - t0) * 1000.0)
                        assert out.shape == yuyv.shape and out.dtype == np.uint8
                    med_ms = float(np.median(times))
                    fps = 1000.0 / med_ms if med_ms > 0 else 0.0
                    rows.append(BenchRow("effect", eff_name, q_name, backend, med_ms, fps))
                    print(f"[Effect] {eff_name:23s} {q_name:8s} {backend:3s}: {med_ms:7.2f} ms | {fps:5.1f} FPS", flush=True)
                finally:
                    fx.teardown()

    # 2. VDA-driven effects: verify quality switching fast -> balanced -> high
    for eff_name in ("portrait_blur", "portrait_light", "aesthetic_light"):
        for backend in _BACKENDS:
            if not is_device_available(backend):
                continue
            for q_name, variant, input_size in _VDA_QUALITIES:
                fx = create_effect(eff_name, device=backend, quality=q_name, async_depth=False, use_real_weights=False)
                try:
                    fx.setup(w, h, 30.0)
                    assert fx.depth_config.variant == variant and fx.depth_config.input_size == input_size
                    for i in range(warmup):
                        fx.process(yuyv, FrameContext(i + 1, i / 30.0, w, h, 30.0, pixel_format="YUYV"))
                    times: list[float] = []
                    for i in range(iters):
                        t0 = time.perf_counter()
                        out = fx.process(yuyv, FrameContext(i + 10, (i + 10) / 30.0, w, h, 30.0, pixel_format="YUYV"))
                        times.append((time.perf_counter() - t0) * 1000.0)
                        assert out.shape == yuyv.shape and out.dtype == np.uint8
                    med_ms = float(np.median(times))
                    fps = 1000.0 / med_ms if med_ms > 0 else 0.0
                    rows.append(BenchRow("effect", eff_name, q_name, backend, med_ms, fps))
                    print(f"[Effect] {eff_name:23s} {q_name:8s} {backend:3s}: {med_ms:7.2f} ms | {fps:5.1f} FPS", flush=True)
                finally:
                    fx.teardown()
    return rows


def _plot_results(model_rows: list[BenchRow], effect_rows: list[BenchRow], out_path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9.5), constrained_layout=True)
    colors = {"gpu": "#22c55e", "cpu": "#38bdf8", "npu": "#f59e0b"}

    # Top: Model updates/sec
    ax0 = axes[0]
    m_labels = []
    for r in model_rows:
        lbl = f"{r.name}\n{r.quality}"
        if lbl not in m_labels:
            m_labels.append(lbl)
    x = np.arange(len(m_labels))
    width = 0.25
    for idx, backend in enumerate(_BACKENDS):
        vals = [
            next((r.rate_per_s for r in model_rows if f"{r.name}\n{r.quality}" == lbl and r.backend == backend), 0.0)
            for lbl in m_labels
        ]
        bars = ax0.bar(x + (idx - 1) * width, vals, width, label=backend.upper(), color=colors[backend], alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax0.set_title("Model Throughput (updates/s) — GPU (ncnn Vulkan) vs CPU (AVX-512) vs NPU (Ryzen AI)", fontsize=12, pad=10)
    ax0.set_ylabel("Model Updates / sec")
    ax0.set_xticks(x)
    ax0.set_xticklabels(m_labels, fontsize=9)
    ax0.grid(axis="y", alpha=0.2)
    ax0.legend()

    # Bottom: Effect 720p YUYV FPS (using Kivy FBO offscreen compositing)
    ax1 = axes[1]
    e_labels = []
    for r in effect_rows:
        lbl = f"{r.name}\n({r.quality})"
        if lbl not in e_labels:
            e_labels.append(lbl)
    x1 = np.arange(len(e_labels))
    for idx, backend in enumerate(_BACKENDS):
        vals = [
            next((r.rate_per_s for r in effect_rows if f"{r.name}\n({r.quality})" == lbl and r.backend == backend), 0.0)
            for lbl in e_labels
        ]
        bars = ax1.bar(x1 + (idx - 1) * width, vals, width, label=backend.upper(), color=colors[backend], alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax1.set_title("End-to-End 720p YUYV Effect FPS (Inference + Kivy FBO Offscreen Compositing)", fontsize=12, pad=10)
    ax1.set_ylabel("Effect FPS")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(e_labels, fontsize=8, rotation=20, ha="right")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved benchmark plot to {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per configuration")
    parser.add_argument("--iters", type=int, default=5, help="Measured iterations per configuration")
    parser.add_argument("--out", type=pathlib.Path, default=_ROOT / "scripts" / "benchmark_backends.png", help="Output PNG path")
    args = parser.parse_args()

    w, h = 1280, 720
    rng = np.random.RandomState(42)
    rgb = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)
    yuyv = rng.randint(0, 255, (h, w // 2, 4), dtype=np.uint8)

    model_rows = _bench_modnet_models(rgb, warmup=args.warmup, iters=args.iters) + _bench_vda_models(
        rgb, warmup=args.warmup, iters=args.iters
    )
    effect_rows = _bench_effects(yuyv, w, h, warmup=args.warmup, iters=args.iters)
    _plot_results(model_rows, effect_rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
