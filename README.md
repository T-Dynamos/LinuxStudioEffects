# LinuxStudioEffects

Real-time camera AI effects for Linux, accelerated on **AMD Ryzen AI NPUs** via [MLIR-AIE / IRON](https://github.com/Xilinx/mlir-aie) and standalone XRT.

![LinuxStudioEffects Studio TUI](media/tui.png)

## Effects

All compositing effects render through an offscreen Kivy FBO / GLSL shader pipeline (`gpu` inference uses `ncnn` Vulkan on AMD Radeon 780M). Multiple effects can be stacked together — the pipeline planner automatically scores backends and shares models (e.g., reusing a single MODNet matte across `background_segmentation` and `automatic_framing`).

| Effect | Description | Backends | Demo |
| --- | --- | --- | --- |
| `background_segmentation` | MODNet portrait matting for linear-light background blur, image, color, or matte output | `cpu` / `gpu` / `npu` | _Coming soon (`media/background_segmentation.gif`)_ |
| `automatic_framing` | MODNet portrait tracking with smooth pan, crop, and zoom | `cpu` / `gpu` / `npu` | _Coming soon (`media/automatic_framing.gif`)_ |
| `eye_contact` | MediaPipe BlazeFace + IrisLandmark whole-eye gaze redirection (Standard & Teleprompter) | `cpu` / `gpu` / `npu` | _Coming soon (`media/eye_contact.gif`)_ |
| `aesthetic_lut` | 3D `.cube` film LUT color grading (12 built-in presets + custom `.cube` files) | `cpu` | _Coming soon (`media/aesthetic_lut.gif`)_ |
| `mirror` | Horizontal camera flip | `cpu` / `npu` | — |

### Built-in LUT Presets (`aesthetic_lut`)

12 `17x17x17` `.cube` presets are bundled under `src/linux_studio_effects/video/effects/aesthetic_lut/luts/`:

- **Original:** `warm_film`, `teal_orange`, `vintage_matte`, `noir_contrast`, `pastel_glow`
- **Film emulations** (MIT License, from [YahiaAngelo/Film-Luts](https://github.com/YahiaAngelo/Film-Luts)): `classic_chrome`, `velvia`, `astia`, `acros_bw`, `portra_160`, `ektar_100`, `fuji_400h`

For NPU offload details, see [MODNet NPU Offload](src/linux_studio_effects/models/modnet/NPU_OFFLOAD.md).

## Audio

LinuxStudioEffects focuses strictly on video/camera effects. For real-time microphone noise suppression, echo/reverb reduction, gating, compression, and other audio effects on Linux (PipeWire), use **[EasyEffects](https://github.com/wwmm/easyeffects)**.

## Benchmarks

![Backend Benchmark](scripts/benchmark_backends.png)

Reproduce with:

```bash
.ironenv/bin/python scripts/benchmark_backends.py
```

## Quickstart

### 1. One-Line Install & Update (`/opt/lse/` + `/usr/bin/lse`)

Requires Linux (`x86_64`, kernel `>= 6.14` with `amdxdna` `/dev/accel/accel*` for NPU acceleration), `git`, `python3`, `uv`, and `curl`. Run the same command anytime to **install or update**:

```bash
curl -fsSL https://raw.githubusercontent.com/T-Dynamos/LinuxStudioEffects/main/install.sh | sudo bash
```

Or from a local checkout:

```bash
sudo python3 install.py
```

`install.py` provisions a private **Python 3.12** venv at `/opt/lse/.venv` (matching the `ubuntu-24.04` GitHub Actions XRT release build), installs NPU packages + `ryzen-ai-xrt-npu1-linux-x86_64.tar` only when an AMD NPU is detected (otherwise installs the CPU/GPU runtime cleanly), reuses any existing `/opt/lse/` venv and XRT bundle on updates, configures `v4l2loopback`/udev rules, and creates `/usr/bin/lse`. Pass `--xrt-bundle PATH_OR_URL` to use a local tarball or mirror.

### 2. Virtual Camera Setup (`v4l2loopback`)

Create a labeled virtual camera device (`LinuxStudioEffects Camera`) with non-root access:

```bash
./cam_setup.sh
```

### 3. Launch Studio TUI (`lse`)

Streams your webcam to `v4l2loopback` with live multi-effect composition, backend/quality/resolution controls, and FPS/latency telemetry:

```bash
lse
lse --effects background_segmentation,automatic_framing --bg-mode blur --quality balanced
lse --effect eye_contact --device npu
lse --effect aesthetic_lut --lut classic_chrome
```

**Keybindings:** `1`–`4` toggle effects · `m` mirror · `l` toggle log · `c` clear log · `q` quit

### 4. Tests & NPU Usage

```bash
PYTHONPATH=src .ironenv/bin/python -m unittest discover -s tests -v
python3 scripts/npu_usage.py --watch --interval 0.5
```

## Roadmap

### NPU Runtime & Core Pipeline
- [x] Self-contained `.ironenv` setup (`mlir_aie`, `llvm-aie`, standalone XRT, `pyxrt`, `xclbinutil`)
- [x] `/dev/accel/accel*` & `amdxdna` preflight detection and NPU smoke test
- [ ] Validate across NPU generations (Phoenix/Hawk Point NPU1, Strix Point/Krackan NPU2)
- [ ] Zero-copy / persistent DMA ring buffer pipeline for real-time video frames
- [ ] Custom AIE2 / AIE2p vectorized C++ kernels for image convolutions, resize/warp, and FFT/DSP

### Video & Camera Effects
- [x] **Background Blur & Replacement (`background_segmentation`):** MODNet real-time portrait matting (`cpu`, `gpu`, `npu`)
- [x] **Automatic Framing (`automatic_framing`):** Real-time person/head localization with smooth pan, crop, and zoom (`cpu`, `gpu`, `npu`)
- [x] **Eye Contact (`eye_contact`):** Whole-eye + eyelid-aware gaze redirection in Standard & Teleprompter modes (`cpu`, `gpu`, `npu`)
- [x] **Aesthetic LUT (`aesthetic_lut`):** 3D `.cube` film LUT color grading (`cpu`)
- [ ] **Creative Filters:** Stylized real-time filters (*Illustrated*, *Animated*, *Watercolor*)

### Linux Desktop & System Integration
- [x] **Studio TUI (`lse`):** Interactive Textual studio panel with live streaming, scored multi-effect pipeline planning, and lag telemetry
- [ ] Virtual webcam output (PipeWire / `v4l2loopback`) compatibility testing across OBS, Zoom, Google Meet, Teams, Discord
- [ ] Desktop Quick Settings / system tray UI
- [ ] Support for both built-in laptop webcams and external USB cameras
