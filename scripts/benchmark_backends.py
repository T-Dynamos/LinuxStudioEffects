#!/usr/bin/env python3
"""Benchmark CPU, GPU (ncnn Vulkan), and NPU (Ryzen AI) model updates/sec across quality presets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import pathlib
import sys
import time

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linux_studio_effects.video import is_device_available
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
    name: str
    quality: str
    backend: str
    median_ms: float
    updates_per_s: float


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
                rows.append(BenchRow("MODNet", f"{q_name} ({max_size}px)", backend, med_ms, ups))
                print(f"[Model] MODNet {q_name:8s} ({max_size}px) {backend:3s}: {med_ms:7.2f} ms | {ups:6.1f} updates/s", flush=True)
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
                rows.append(BenchRow("VDA", f"{q_name} ({variant}@{input_size})", backend, med_ms, ups))
                print(f"[Model] VDA    {q_name:8s} ({variant}@{input_size}) {backend:3s}: {med_ms:7.2f} ms | {ups:6.1f} updates/s", flush=True)
            finally:
                model.close()
    return rows


def _plot_results(model_rows: list[BenchRow], out_path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    colors = {"gpu": "#22c55e", "cpu": "#38bdf8", "npu": "#f59e0b"}

    labels: list[str] = []
    for r in model_rows:
        lbl = f"{r.name}\n{r.quality}"
        if lbl not in labels:
            labels.append(lbl)

    x = np.arange(len(labels))
    width = 0.25
    for idx, backend in enumerate(_BACKENDS):
        vals = [
            next((r.updates_per_s for r in model_rows if f"{r.name}\n{r.quality}" == lbl and r.backend == backend), 0.0)
            for lbl in labels
        ]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=backend.upper(), color=colors[backend], alpha=0.92)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_title("Model Throughput (updates/s) — GPU (ncnn Vulkan) vs CPU (AVX-512) vs NPU (Ryzen AI)", fontsize=12, pad=10)
    ax.set_ylabel("Model Updates / sec")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved benchmark plot to {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per configuration")
    parser.add_argument("--iters", type=int, default=5, help="Measured iterations per configuration")
    parser.add_argument("--out", type=pathlib.Path, default=_ROOT / "scripts" / "benchmark_backends.png", help="Output PNG path")
    args = parser.parse_args()

    rng = np.random.RandomState(42)
    rgb = rng.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    model_rows = _bench_modnet_models(rgb, warmup=args.warmup, iters=args.iters) + _bench_vda_models(
        rgb, warmup=args.warmup, iters=args.iters
    )
    _plot_results(model_rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
