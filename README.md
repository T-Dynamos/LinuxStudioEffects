# LinuxStudioEffects

Real-time camera AI effects for Linux, accelerated on **AMD Ryzen AI NPUs** via [MLIR-AIE / IRON](https://github.com/Xilinx/mlir-aie) and standalone XRT.

## Effects

- `portrait_blur`: depth-aware bokeh blur (Video Depth Anything, `cpu` / `gpu` / `npu`)
- `portrait_light`: 3D virtual key-light & exposure balancing with movable light ball (`cpu` / `gpu` / `npu`)
- `aesthetic_light`: warm-white side/split key light & cool shadow fill with movable light ball (`cpu` / `gpu` / `npu`)
- `background_segmentation`: MODNet portrait matting for blur, image, color, or matte output (`cpu` / `gpu` / `npu`)
- `automatic_framing`: MODNet portrait tracking with smooth pan, crop, and zoom (`cpu` / `gpu` / `npu`)

All compositing effects render through an offscreen Kivy FBO / GLSL shader pipeline (`gpu` inference uses `ncnn` Vulkan on AMD Radeon 780M).

For NPU offload details, see [MODNet NPU Offload](src/linux_studio_effects/video/models/modnet/NPU_OFFLOAD.md) and [Video Depth Anything NPU Offload](src/linux_studio_effects/video/models/video_depth_anything/README.md).

## Benchmarks

![Backend Benchmark](scripts/benchmark_backends.png)

Reproduce with:

```bash
.ironenv/bin/python scripts/benchmark_backends.py
```

## Quickstart

### 1. Setup `.ironenv`

Requires Linux (`x86_64`, kernel `>= 6.14` with `amdxdna` `/dev/accel/accel*`) and Python 3.14.

```bash
python3 setup_ironenv.py
source .ironenv/bin/activate
```

Pass `--xrt-bundle PATH_OR_URL` if your XRT tarball is not at the default path.

### 2. Launch Studio TUI (`lse-ui`)

Streams your webcam to `v4l2loopback` (`/dev/video4`) with live effect/backend/quality/resolution controls, interactive movable Light Ball, and FPS/latency telemetry:

```bash
lse-ui
lse-ui --effect background_segmentation --bg-mode blur --quality fast
lse-ui --effect automatic_framing --quality balanced
lse-ui --effect aesthetic_light --light-source right --mirror
```

### 3. Tests & NPU Usage

```bash
PYTHONPATH=src .ironenv/bin/python -m unittest discover -s tests -v
python3 scripts/npu_usage.py --watch --interval 0.5
```

## TODO

### NPU Runtime & Core Pipeline
- [x] Self-contained `.ironenv` setup (`mlir_aie`, `llvm-aie`, standalone XRT, `pyxrt`, `xclbinutil`)
- [x] `/dev/accel/accel*` & `amdxdna` preflight detection and NPU smoke test
- [ ] Validate across NPU generations (Phoenix/Hawk Point NPU1, Strix Point/Krackan NPU2)
- [ ] Zero-copy / persistent DMA ring buffer pipeline for real-time video & audio frames
- [ ] Custom AIE2 / AIE2p vectorized C++ kernels for image convolutions, resize/warp, and FFT/DSP

### Video & Camera Effects
- [x] **Background Blur & Replacement (`background_segmentation`):** MODNet real-time portrait matting for background blur, virtual image replacement, solid color, or matte output (`cpu`, `npu`)
- [x] **Portrait Blur (`portrait_blur`):** Smooth depth/edge-aware bokeh background blur via Video Depth Anything (`cpu`, `npu`)
- [x] **Automatic Framing (`automatic_framing`):** Real-time person/head localization with smooth pan, crop, and zoom tracking (`cpu`, `npu`)
- [ ] **Eye Contact (Standard):** Subtle gaze redirection toward the camera
- [ ] **Eye Contact (Teleprompter):** Continuous gaze correction while reading across the screen
- [x] **Portrait Light (`portrait_light`):** Depth-guided 3D virtual key-light simulation for low-light face illumination and exposure balancing (`cpu`, `npu`)
- [x] **Aesthetic Light (`aesthetic_light`):** Cinematic directional warm-white side/split key light with configurable source presets and moody contrast (`cpu`, `npu`)
- [ ] **Creative Filters:** Stylized real-time filters (*Illustrated*, *Animated*, *Watercolor*)

### Audio Effects
- [ ] **Voice Focus:** Real-time microphone noise suppression and voice isolation on the NPU

### Linux Desktop & System Integration
- [ ] Virtual webcam output (PipeWire / `v4l2loopback`) compatible with OBS, Zoom, Google Meet, Teams, Discord
- [ ] Virtual microphone filter node (PipeWire audio filter chain)
- [ ] Support for both built-in laptop webcams and external USB cameras
- [x] **Studio TUI (`lse` / `lse-ui`):** Interactive Textual studio panel with live camera/virtual-camera streaming, hot-swapped effects, and lag telemetry (`src/linux_studio_effects/tui.py`); desktop Quick Settings / system tray UI still planned
