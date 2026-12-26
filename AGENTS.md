# Project guidance

## Effect architecture

- Effects live in `src/linux_studio_effects/video/effects/<effect>/`.
- A backend exists only when its file exists (`cpu.py`, `gpu.py`, or `npu.py`).
  Backend availability is discovered by `video/backend.py`; do not add a
  `supported_devices` list or duplicate backend registry.
- Every backend for one effect defines the same public class name. For example,
  mirror backends both define `MirrorEffect`; the module path identifies the
  backend. Backend files should have only their effect's implementation, not
  shared generic CPU/GPU/NPU directories.
- Keep effect imports lazy. `video/effects/__init__.py` should not import every
  implementation at package import time.
- `FrameEffect.setup(width, height, fps)` is called before per-frame context is
  available. Native-format backend allocations should therefore be deferred
  until `process(frame, ctx)` when the implementation needs `ctx.pixel_format`.
- Preserve effect names (`effect_name`) across implementations so automatic
  backend selection and `FrameGraph` composition work consistently.

## Live video formats

- The live `VideoPipeline` path supports native `YUYV`, `UYVY`, `RGB3`, and
  `BGR3` capture and output. Native input/output FourCC, colorspace, YCbCr
  encoding, and quantization range must match after resolving V4L2 default
  values. Drivers may canonicalize transfer-function metadata to DEFAULT.
  Capture and output negotiation must preserve requested dimensions; fail
  instead of silently accepting a different size.
- Compressed `MJPG` camera modes are decoded and reformatted through PyAV
  (FFmpeg) into a supported native output format. Do not add hand-written
  MJPEG, YUV, or RGB conversion routines. Keep the requested capture and output
  dimensions equal unless a user explicitly requests a resize.
- Use `video/pixels.py` for packed-frame layout, YUYV/UYVY plane access, and
  same-format resizing. A YUYV/UYVY array has shape `(height, width // 2, 4)`;
  RGB3/BGR3 has shape `(height, width, 3)`. Packed 4:2:2 widths must be even.
- Effects must preserve their processing FourCC and packed layout. If a backend
  needs a model-friendly view of YUYV/UYVY, use luma directly instead of
  decoding to RGB. Keep optional RGB decode/encode helpers out of the live
  capture-to-loopback path.
- Keep examples and hardware tests from silently mismatching native input and
  output formats. For effects that only accept RGB, select RGB3 or use the
  PyAV path when the camera exposes MJPG instead.

## NPU and XRT

- NPU execution uses MLIR-AIE / IRON with the standalone XRT bundle installed
  by `scripts/build_bundle.py` into `/opt/lse/.venv/xrt` (or `.ironenv/xrt` for local dev); the expected runtime is XRT, not
  HRX or system XRT. The setup script's default bundle path is documented in
  `README.md` and can be overridden with `--xrt-bundle`.
- Use `aie.iron` tensors and `aie.utils.DefaultNPURuntime` as the existing NPU
  effect does. Do not silently fall back to CPU in an NPU implementation.
- IRON's `@iron.jit` inspects `In`, `Out`, and `CompileTime` annotations when
  decorating nested kernel functions. If those marker types are imported
  inside a kernel builder, avoid postponed annotations in that module so the
  markers are actual types rather than unresolved strings.
- Make NPU kernels preserve the complete native pixel layout. Account for row
  boundaries when partitioning image work across workers; format conversion
  is not a kernel's responsibility in the live pipeline.
- Hardware-dependent checks should probe for an accessible AMD NPU and skip
  cleanly when it is unavailable. Likewise, camera/loopback integration tests
  should skip if the required V4L2 devices are absent.

## In-progress model effects

- Video Depth and Portrait Blur are in progress. Keep changes to their model
  code and implementations scoped to an explicit request to work on those
  effects; do not use them as a reason to change the stable native-frame
  contract for other effects.

## Tests and examples

- Tests use Python `unittest` discovery. Run the suite with:
  `PYTHONPATH=src .ironenv/bin/python -m unittest discover -s tests -v`.
- The `.ironenv` is local and may not exist on every machine. A system Python
  can run the CPU-only tests if NumPy is installed, but the NPU tests require
  the configured environment and hardware.
- `examples/09_run_effect.py` is the general live-camera-to-loopback runner;
  `examples/04_virtual_camera_passthrough.py` is the format-preserving
  passthrough runner. Both should require or select matching native formats.
- `examples/10_benchmark_effect_backends.py` benchmarks discovered effect and
  backend pairs using real camera frames; keep its measurements on the effect
  processing path distinct from capture timing.

## Kivy compositor and shaders

- Offscreen GL compositing lives in `src/linux_studio_effects/video/kivy_compositor.py`.
- Keep all GLSL fragment shaders in standalone `.frag` files under
  `src/linux_studio_effects/video/shaders/`, loaded via `_load_shader(name)`.
- For FBO readback in `_read_fbo_bytes`, use Kivy's Cython
  `kivy.graphics.opengl.glReadPixels(0, y, w, h, gl_fmt, GL_UNSIGNED_BYTE)`
  (6 arguments; `gl_fmt` in `(GL_RGB, GL_RGBA)`). It sets `GL_PACK_ALIGNMENT = 1`
  and frees its C buffer internally without RSS growth. Do not reintroduce
  `ctypes`/`libGL` wrappers or `fbo.texture.pixels` readbacks.
- 3D LUTs (`aesthetic_lut`) are packed as a `uint8` 2D atlas `(N, N * N, 3)`
  with linear texture filtering and trilinear slice blending in
  `shaders/aesthetic_lut.frag`.

## NPU C++ kernels and packaging

- Keep AIE2 C++ kernel sources in standalone `kernels/*.cc` files alongside
  their Python modules (`effects/mirror/kernels/`, `effects/greyscale/kernels/`,
  `effects/portrait_blur/kernels/`, and `models/modnet/kernels/`), loaded via
  `@lru_cache` helpers.
- `tests/test_npu_mirror.py` imports `_RGB_MIRROR_C_SRC` from
  `effects/mirror/npu.py`; preserve that module-level binding.
- Ensure non-Python assets (`video/shaders/*.frag`, `video/**/*.cc`,
  `video/effects/aesthetic_lut/luts/*.cube`) remain declared under
  `[tool.setuptools.package-data]` in `pyproject.toml`.

## Effects, TUI, and live parameters

- `background_segmentation` is the default startup effect in
  `src/linux_studio_effects/tui.py`. `background_segmentation_auto_framing`, `spotlight`, and `zoom_crop` have been removed.
- `LiveControllerEffect.update_params(**params)` forwards live TUI control
  changes to `self._primary.set_params(**params)`. Effects that support live
  parameter updates in the TUI must implement `set_params(...)`.
- `aesthetic_lut` provides 5 built-in `17x17x17` `.cube` presets
  (`warm_film`, `teal_orange`, `vintage_matte`, `noir_contrast`, `pastel_glow`)
  in `video/effects/aesthetic_lut/luts/` and supports custom `.cube` file paths
  via `--lut` or the TUI `#lut_path_input` / `#lut_load_btn` controls.
- In Textual TUI tests (`pilot.click(...)`), controls inside `#controls_panel`
  (`VerticalScroll`) can be below the default `80x24` viewport; use
  `size=(120, 48)` and `widget.scroll_visible(animate=False)` + `await pilot.pause()`
  before clicking.

## MODNet NPU offload status

- **100% NPU1 end-to-end execution**: `ModnetModel` (`video/models/modnet/model.py`)
  runs the entire MODNet neural network in `bfloat16` on NPU1 via
  `ModnetNpuEngine` (`video/models/modnet/npu_engine.py`) and
  `kernels/modnet_unified.cc` inside one unified XCLBIN compiled to a single
  147-step `pyxrt.runlist` per `(H, W)` with zero CPU op fallback.
- All 14 op classes execute across the 4x4 AIE2 array: dense convs (all 52 +
  `conv_f1`), NHWC `im2col` (3x3 s=1/2, 5x5 s=1, 3ch s=1/2), 17 DWConv `3x3`s,
  16 two-pass `IBNorm`s (`stats` + `apply`), 6 bilinear `2x` upsamples, `2x`/`4x`
  image downsamples, SE Attention (`GAP + fc1 + fc2 + Sigmoid + mul_c`), 10
  residual adds, and final `Sigmoid` -> `alpha_bo`.
