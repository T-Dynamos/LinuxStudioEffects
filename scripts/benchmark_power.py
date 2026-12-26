#!/usr/bin/env python3
"""Measure real-time battery & amdgpu APU power for individual effects and stacked combinations."""

from __future__ import annotations

import argparse
import glob
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linux_studio_effects.video import EffectChain, FrameContext, create_effect, plan_effect_pipeline


def _read_uw(path: pathlib.Path | None) -> float | None:
    if path is None or not path.is_file():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip()) / 1e6
    except (OSError, ValueError):
        return None


def _find_sensors() -> tuple[pathlib.Path | None, pathlib.Path | None]:
    bats = sorted(glob.glob("/sys/class/power_supply/BAT*/power_now"))
    bat_p = pathlib.Path(bats[0]) if bats else None
    gpu_p: pathlib.Path | None = None
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_f = pathlib.Path(hw) / "name"
        if name_f.is_file() and name_f.read_text(encoding="utf-8").strip() == "amdgpu":
            for cand in ("power1_average", "power1_input"):
                cf = pathlib.Path(hw) / cand
                if cf.is_file():
                    gpu_p = cf
                    break
    return bat_p, gpu_p


@dataclass
class PowerRow:
    label: str
    backend: str
    fps: float
    avg_ms: float
    cpu_pct: float
    bat_w: float | None
    apu_w: float | None
    delta_bat_w: float | None
    delta_apu_w: float | None


def _sample_idle(bat_p: pathlib.Path | None, gpu_p: pathlib.Path | None, duration_s: float) -> tuple[float | None, float | None]:
    bat_s: list[float] = []
    apu_s: list[float] = []
    t_end = time.perf_counter() + duration_s
    while time.perf_counter() < t_end:
        if (v := _read_uw(bat_p)) is not None:
            bat_s.append(v)
        if (v := _read_uw(gpu_p)) is not None:
            apu_s.append(v)
        time.sleep(0.15)
    return (float(np.median(bat_s)) if bat_s else None, float(np.median(apu_s)) if apu_s else None)


def _build_config(effects: tuple[str, ...], device: str, *, use_real: bool, blur_passes: tuple[int, int, int] = (2, 3, 6)):
    plan = plan_effect_pipeline(list(effects), requested_device=device)
    stages = []
    for st in plan.stages:
        opts: dict[str, object] = {}
        if st.effect_name == "background_segmentation":
            opts.update(mode="blur", blur_strength=0.6, blur_passes=blur_passes, max_size=256, async_matte=True, use_real_weights=use_real, local_files_only=True)
        elif st.effect_name == "automatic_framing":
            opts.update(max_size=256, async_tracking=True, use_real_weights=use_real, local_files_only=True)
        elif st.effect_name == "eye_contact":
            opts.update(async_eye=True, use_real_weights=use_real, local_files_only=True)
        elif st.effect_name == "aesthetic_lut":
            opts.update(lut="warm_film", strength=1.0)
        stages.append(create_effect(st.effect_name, device=st.backend, **opts))
    eff = stages[0] if len(stages) == 1 else EffectChain(stages, name="+".join(effects))
    return eff, "+".join(sorted({st.backend for st in plan.stages}))


def _bench_one(
    label: str,
    effects: tuple[str, ...],
    device: str,
    frame: np.ndarray,
    *,
    warmup_s: float,
    measure_s: float,
    target_fps: float,
    bat_p: pathlib.Path | None,
    gpu_p: pathlib.Path | None,
    base_bat: float | None,
    base_apu: float | None,
    use_real: bool,
    blur_passes: tuple[int, int, int] = (2, 3, 6),
) -> PowerRow:
    h, w = frame.shape[:2]
    eff, backend_lbl = _build_config(effects, device, use_real=use_real, blur_passes=blur_passes)
    eff.setup(w, h, target_fps)
    period = 1.0 / target_fps
    try:
        # Warmup
        idx = 0
        t_end = time.perf_counter() + warmup_s
        while time.perf_counter() < t_end:
            eff.process(frame, FrameContext(idx + 1, idx / target_fps, w, h, target_fps, pixel_format="RGB3"))
            idx += 1

        # Timed measurement paced to target_fps
        bat_s: list[float] = []
        apu_s: list[float] = []
        frame_times: list[float] = []
        t0 = time.perf_counter()
        c0 = time.process_time()
        next_t = t0
        last_poll = 0.0
        frames = 0
        while (now := time.perf_counter()) < t0 + measure_s:
            tf0 = time.perf_counter()
            eff.process(frame, FrameContext(idx + 1, idx / target_fps, w, h, target_fps, pixel_format="RGB3"))
            frame_times.append((time.perf_counter() - tf0) * 1000.0)
            idx += 1
            frames += 1
            if now - last_poll >= 0.15:
                if (v := _read_uw(bat_p)) is not None:
                    bat_s.append(v)
                if (v := _read_uw(gpu_p)) is not None:
                    apu_s.append(v)
                last_poll = now
            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        cpu_pct = 100.0 * (time.process_time() - c0) / elapsed
    finally:
        eff.teardown()

    bat_w = float(np.median(bat_s)) if bat_s else None
    apu_w = float(np.median(apu_s)) if apu_s else None
    return PowerRow(
        label=label,
        backend=backend_lbl,
        fps=frames / elapsed,
        avg_ms=float(np.mean(frame_times)) if frame_times else 0.0,
        cpu_pct=cpu_pct,
        bat_w=bat_w,
        apu_w=apu_w,
        delta_bat_w=(bat_w - base_bat) if (bat_w is not None and base_bat is not None) else None,
        delta_apu_w=(apu_w - base_apu) if (apu_w is not None and base_apu is not None) else None,
    )


def _fmt(v: float | None, fmt: str = ".2f", suffix: str = "W") -> str:
    return f"{v:{fmt}}{suffix}" if v is not None else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--warmup", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic weights (default: cached real weights)")
    args = parser.parse_args()

    bat_p, gpu_p = _find_sensors()
    print(f"Sensors: battery={bat_p}, amdgpu={gpu_p}")
    print(f"Measuring idle baseline for {args.duration:.1f}s...", flush=True)
    base_bat, base_apu = _sample_idle(bat_p, gpu_p, args.duration)
    print(f"Idle baseline: BAT={_fmt(base_bat)} | APU={_fmt(base_apu)}\n", flush=True)

    rng = np.random.RandomState(42)
    frame = rng.randint(0, 255, (args.height, args.width, 3), dtype=np.uint8)

    configs: list[tuple[str, tuple[str, ...], str, tuple[int, int, int]]] = [
        # Single effects across backends
        ("mirror", ("mirror",), "cpu", (2, 3, 6)),
        ("mirror", ("mirror",), "npu", (2, 3, 6)),
        ("aesthetic_lut", ("aesthetic_lut",), "cpu", (2, 3, 6)),
        ("bg_seg (blur=low)", ("background_segmentation",), "npu", (1, 2, 4)),
        ("bg_seg (blur=med)", ("background_segmentation",), "npu", (2, 3, 6)),
        ("bg_seg (blur=high)", ("background_segmentation",), "npu", (3, 6, 12)),
        ("bg_seg (blur=med)", ("background_segmentation",), "gpu", (2, 3, 6)),
        ("bg_seg (blur=med)", ("background_segmentation",), "cpu", (2, 3, 6)),
        ("auto_framing", ("automatic_framing",), "npu", (2, 3, 6)),
        ("auto_framing", ("automatic_framing",), "gpu", (2, 3, 6)),
        ("auto_framing", ("automatic_framing",), "cpu", (2, 3, 6)),
        ("eye_contact", ("eye_contact",), "npu", (2, 3, 6)),
        ("eye_contact", ("eye_contact",), "gpu", (2, 3, 6)),
        ("eye_contact", ("eye_contact",), "cpu", (2, 3, 6)),
        # Key multi-effect combinations (auto-planned)
        ("bg_seg + auto_framing (shared)", ("background_segmentation", "automatic_framing"), "auto", (2, 3, 6)),
        ("bg_seg + aesthetic_lut", ("background_segmentation", "aesthetic_lut"), "auto", (2, 3, 6)),
        ("bg_seg + eye_contact", ("background_segmentation", "eye_contact"), "auto", (2, 3, 6)),
        ("bg_seg + frame + lut", ("background_segmentation", "automatic_framing", "aesthetic_lut"), "auto", (2, 3, 6)),
        ("ALL 5 TUI effects", ("background_segmentation", "automatic_framing", "aesthetic_lut", "eye_contact", "mirror"), "auto", (2, 3, 6)),
    ]

    hdr = f"{'Config':34s} {'Back':11s} {'FPS':>5s} {'ms':>6s} {'CPU%':>6s} {'BAT W':>7s} {'dBAT':>7s} {'APU W':>7s} {'dAPU':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for label, effs, dev, bp in configs:
        try:
            r = _bench_one(
                label,
                effs,
                dev,
                frame,
                warmup_s=args.warmup,
                measure_s=args.duration,
                target_fps=args.fps,
                bat_p=bat_p,
                gpu_p=gpu_p,
                base_bat=base_bat,
                base_apu=base_apu,
                use_real=not args.synthetic,
                blur_passes=bp,
            )
            print(
                f"{r.label:34s} {r.backend:11s} {r.fps:5.1f} {r.avg_ms:6.1f} {r.cpu_pct:5.1f}% "
                f"{_fmt(r.bat_w):>7s} {_fmt(r.delta_bat_w, '+.2f'):>7s} {_fmt(r.apu_w):>7s} {_fmt(r.delta_apu_w, '+.2f'):>7s}",
                flush=True,
            )
        except Exception as exc:
            print(f"{label:34s} {dev:11s} ERROR: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
