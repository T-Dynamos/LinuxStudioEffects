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

## Audio (GPU / ROCm HIP)

LinuxStudioEffects includes real-time AI speech enhancement powered by **[NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE)** (9.6M-param Mamba speech enhancement model, `OpenMDW-1.1`), running end-to-end on the **AMD Radeon GPU via ROCm HIP** (`src/linux_studio_effects/models/re_use/`).

- **GPU-only backend (`speech_enhance`):** `available_audio_effect_backends()` exposes `{"speech_enhance": ("gpu",)}` only. On the AMD Radeon 780M (`gfx1103`), the NPU1 AIE2 prototype ran `ssm_scan` at `5.59 ms/dir` (`~2.8× RTF`, slower than real time), whereas ROCm HIP runs the same scan in **`0.188 ms/dir`** (`~30×` faster than NPU1). Full 30-block `RE-USE` achieves **`172.3 ms` per `320 ms` chunk (`RTF = 0.538×`, ~1.9× faster than real time)** at 8 kHz with **`cos_sim = 1.0000000`** parity vs. the pure-NumPy reference.
- **PipeWire virtual microphone (`lse_virtual_mic`):** `VirtualMic(set_default=True)` creates `"LinuxStudioEffects Microphone"` via `pactl`, automatically sets it as the **default PipeWire input source** while active, and restores your previous default microphone and unloads the module on exit.
- **Studio TUI controls:** Toggle the virtual mic with `Virtual Mic: ON/OFF`, enable/disable `speech_enhance`, and adjust wet/dry strength live (`Enh -` / `Enh +`) — or launch directly with `lse --audio`.
- Requires `/opt/rocm/bin/hipcc` for auto-compiling `re_use_hip.cpp` into `~/.cache/linux_studio_effects/`. Weights (`36.8 MB` `model.safetensors`) are downloaded automatically via `huggingface_hub`.
- For general-purpose audio FX (EQ, compression, limiter, gating), **[EasyEffects](https://github.com/wwmm/easyeffects)** pairs cleanly alongside the virtual mic.

| Device (SSM scan, `B=81, L=16, C=256, S=16`) | Time / dir | vs NPU1 | Full 30-block `320 ms` chunk |
| --- | --- | --- | --- |
| **GPU — ROCm HIP (`gfx1103`, fp32)** | **`0.188 ms`** | **29.7× faster** | **`172.3 ms` (`RTF = 0.538×`)** |
| CPU — native C++ (`-O3 -march=native -fopenmp`) | `2.90–4.04 ms` | ~1.5× faster | — |
| NPU1 — AIE2 C++ (experimental prototype) | `5.59–6.02 ms` | 1.0× | `~2.65–2.80× RTF` (not real-time) |
| CPU — NumPy reference | `33.25 ms` | 0.17× | `4,361.5 ms` (`RTF = 13.63×`) |

## Benchmarks

### Power Efficiency (NPU vs GPU vs CPU)

Running `background_segmentation` on the AMD Ryzen AI NPU cuts added APU power by **>2×** and CPU usage by **~20×** compared to CPU (`+2.19 W` / `74%` vs `+4.54 W` / `1474%` at 1080p30):

![Power Efficiency Benchmark](media/power_benchmark.png)

Reproduce with:

```bash
/opt/lse/.venv/bin/python scripts/benchmark_power.py --synthetic
```

### Model Throughput

![Backend Benchmark](scripts/benchmark_backends.png)

Reproduce with:

```bash
.ironenv/bin/python scripts/benchmark_backends.py
```

## Quickstart

### 1. One-Line Install & Update (`/opt/lse/` + `/usr/bin/lse`)

Run the same command anytime to **install or update** (requires only `curl`, `tar`, `zstd`, and `sha256sum`):

```bash
curl -fsSL https://raw.githubusercontent.com/T-Dynamos/LinuxStudioEffects/main/install.sh | sudo bash
```

The installer lets you choose between two standalone relocatable `/opt/lse` bundles from the [latest GitHub Release](https://github.com/T-Dynamos/LinuxStudioEffects/releases/latest):

- **`lse-npu-linux-x86_64.tar.zst`** (`--npu`) — full AMD Ryzen AI NPU + GPU + CPU runtime (includes bundled Python 3.12, XRT, `mlir_aie`, and `llvm-aie`).
- **`lse-no_npu-linux-x86_64.tar.zst`** (`--no-npu`) — lightweight GPU + CPU bundle (no NPU runtime; **112.6 MiB** compressed / **403 MiB** unpacked).

Native distro packages are also attached to every release for both `npu` and `no_npu` variants:

- **Debian / Ubuntu:** `linux-studio-effects-<variant>_<ver>_amd64.deb` (`sudo apt install ./linux-studio-effects-*.deb`)
- **Fedora / RHEL / openSUSE:** `linux-studio-effects-<variant>-<ver>-1.x86_64.rpm` (`sudo dnf install ./linux-studio-effects-*.rpm`)
- **Arch Linux:** `linux-studio-effects-<variant>-<ver>-1-x86_64.pkg.tar.zst` (`sudo pacman -U ./linux-studio-effects-*.pkg.tar.zst`)

To build bundles locally instead (requires `uv`), use `python3 scripts/build_bundle.py`.

### 2. Launch Studio TUI (`lse`)

Streams your webcam to `v4l2loopback` with live multi-effect composition, backend/quality/resolution controls, and FPS/latency telemetry:

```bash
lse
lse --effects background_segmentation,automatic_framing --bg-mode blur --quality balanced
lse --effect eye_contact --device npu
lse --effect aesthetic_lut --lut classic_chrome
```

**Keybindings:** `1`–`4` toggle effects · `m` mirror · `l` toggle log · `c` clear log · `q` quit

### 3. Tests & NPU Usage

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
