# LinuxStudioEffects

Real-time camera AI effects for Linux, accelerated on **AMD Ryzen AI NPUs** via [MLIR-AIE / IRON](https://github.com/Xilinx/mlir-aie) and standalone XRT.

## Effects

- `portrait_blur`: depth-aware bokeh blur (Video Depth Anything, `cpu` / `npu`)
- `portrait_light`: 3D virtual key-light & exposure balancing with movable light ball (`cpu` / `npu`)
- `aesthetic_light`: warm-white side/split key light & cool shadow fill with movable light ball (`cpu` / `npu`)
- `background_segmentation`: MODNet portrait matting for blur, image, color, or matte output (`cpu` / `npu`)
- `automatic_framing`: MODNet portrait tracking with smooth pan, crop, and zoom (`cpu` / `npu`)

For NPU offload details, see [MODNet NPU Offload](src/linux_studio_effects/video/models/modnet/NPU_OFFLOAD.md) and [Video Depth Anything NPU Offload](src/linux_studio_effects/video/models/video_depth_anything/README.md).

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
