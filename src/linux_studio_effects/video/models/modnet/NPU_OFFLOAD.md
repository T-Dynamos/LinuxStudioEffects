# MODNet 100% AMD RyzenAI-npu1 Offload Architecture

This document describes the full-graph **100% NPU1** execution engine (`ModnetNpuEngine` in `src/linux_studio_effects/video/models/modnet/npu_engine.py` and AIE2 kernels in `src/linux_studio_effects/video/models/modnet/kernels/modnet_unified.cc`) used by `ModnetModel` (`src/linux_studio_effects/video/models/modnet/model.py`) on **AMD RyzenAI-npu1 (4x4 = 16-core AIE2)** via MLIR-AIE / IRON and `pyxrt.runlist`.

---

## 1. End-to-End 100% NPU1 Unified Pipeline

Every neural network operation in MODNet runs in `bfloat16` (with `float32` MatMul accumulators and `float32` IBNorm reduction statistics) inside a single unified XCLBIN compiled into one `pyxrt.runlist` per `(H_net, W_net)` resolution (~147 steps with zero CPU fallback).

```mermaid
flowchart TD
    RGB["Input uint8 RGB (H, W, 3)"] --> PREP["preprocess(): host_ops.resize_hwc_u8 -> NHWC bf16 into mapped img_bo"]
    PREP --> RUNLIST

    subgraph RUNLIST["Single Unified 16-Core AIE2 pyxrt.runlist (~147 steps, zero CPU fallback)"]
        direction TB
        C0["conv0: OP_IM2COL_3CH (img 3x3 s=2) -> OP_MM (bf16)"]
        BB["Backbone (17 InvertedResiduals + conv_last): OP_MM (pw / pw_lin) + OP_DW3X3 (ReLU6) + OP_ADD"]
        SE["SE Attention: OP_SE_GAP -> OP_MM (fc1/fc2) -> OP_SIGMOID -> OP_MUL_C"]
        LR["LRBranch: OP_UP2X (bilinear 2x) -> OP_IM2COL_UNION (5x5 s=1) -> OP_MM -> OP_IBN_STATS / OP_IBN_APPLY"]
        HR["HRBranch: OP_DOWNSAMPLE (2x/4x) + tohr 1x1 + OP_IM2COL_* + OP_MM + OP_IBN_STATS / OP_IBN_APPLY"]
        FUS["FusionBranch: OP_UP2X -> OP_IM2COL_* (conv_f2x, conv_f0) -> OP_MM + IBNorm -> OP_MM (conv_f1) -> OP_SIGMOID_COL0"]
        C0 --> BB --> SE --> LR --> HR --> FUS
    end

    FUS --> OUT["alpha_bo -> float32 matte (H_net, W_net)"]
```

### Unified NPU1 Op Inventory (`OP_MM` .. `OP_SIGMOID_COL0`)

| Op ID | Name | Role in MODNet |
| --- | --- | --- |
| `0` | `OP_MM` | All 52 dense `1x1` / `3x3` / `5x5` convolutions, `se_fc1`/`se_fc2`, and `conv_f1` (`kernels.mm(32,32,32, bfloat16, float32)` + `modnet_pack_a_32x32` + `modnet_bias_act_unpack_32x32`) |
| `1` | `OP_DW3X3` | All 17 depthwise `3x3 p=1` layers (`s=1,2`) with bias + ReLU6 (`modnet_dw_strip`) |
| `2` | `OP_IM2COL_UNION` | Single-load NHWC `im2col` when full input row window fits `t12k` (`12,288` bf16) |
| `3` | `OP_IM2COL_KY` | Row-per-`ky` & strided `s=2` NHWC `im2col` when row span exceeds 12 L1 tiles |
| `4` | `OP_IM2COL_3CH` | Packed 3-channel RGB -> 32-col `im2col` (`conv0`, `conv_enc2x.im_i`, `conv_hr4x0.im_i`, `conv_f0.im_i`) |
| `5` | `OP_IBN_STATS` | Pass 1 of IBNorm: `float32` `sum(x)` and `sum(x^2)` reduction across `NB` blocks |
| `6` | `OP_IBN_APPLY` | Pass 2 of IBNorm (`modnet_ibn_finalize` + chunked normalize/ReLU on second half of channels) |
| `7` | `OP_UP2X` | Bilinear `2x` upsample (`align_corners=False`, 16-ch SIMD `modnet_up2x_strip_16ch`) |
| `8` | `OP_DOWNSAMPLE` | Bilinear `2x`/`4x` image downsample (`img2x.ds`, `img4x.ds`) |
| `9` | `OP_ADD` | Residual elementwise add (`10` skip connections via `modnet_add_1024`) |
| `10` | `OP_SE_GAP` | Global average pool over `enc32x` (`modnet_se_gap_32ch`) |
| `11` | `OP_MUL_C` | Channelwise SE scaling (`modnet_mul_c_1024`) |
| `12` | `OP_SIGMOID` | Vectorized `exp2` + `aie::inv` sigmoid (`modnet_sigmoid_1024`) on SE gate |
| `13` | `OP_SIGMOID_COL0` | Extract `conv_f1` channel 0 across 32-pixel tiles + vectorized sigmoid -> `alpha_bo` |

---

## 2. Engineering Challenges & Fixes

Putting the entire MODNet graph inside one unified 16-core XCLBIN uncovered several AIE2 hardware, IRON/MLIR, layout, and XRT lifecycle issues:

1. **16 KB Per-Core Program Memory (`.text <= 16,384` B) Budget**:
   - **Challenge**: Linking all 14 op kernels + MM microkernel + runtime dispatch into every AIE2 core overflowed the 16,384-byte program memory (`ld.lld: section '.text' will not fit in region 'program'`).
   - **Fix**: Compiled `modnet_unified.cc` with `-Oz` and `aiecc_flags=["--Xopt=-inline-threshold=0", "--Xopt=-unroll-threshold=0"]`; consolidated stream and im2col entry points (`modnet_stream_op`, `modnet_im2col_op`); replaced `1.0f / x` software division (`__divsf3`) with `::aie::inv` / `::aie::invsqrt`; delegated `modnet_copy_1024`, `modnet_drain_1024_off`, and `modnet_ibn_stats_pack` to `modnet_copy_1024_off`; replaced external `kernels.zero(1024, float32)` (`zero_4e8a9e53.o`) with `-Oz` `modnet_zero_1024f` looping over `modnet_ibn_stats_zero`; and replaced index multiplies in inner vector loops with pointer bumps.

2. **MLIR `i1` Signed Comparison & Unsigned `index` Underflow**:
   - **Challenge**: In IRON's MLIR Python bindings, summing/comparing booleans such as `(a) + (b) > 0` operates on signed `i1` (`1_i1 == -1`, making `-1 > 0` always `False`), and `_clamp0_idx(a - b)` underflows when subtracting unsigned `index` values before clamping.
   - **Fix**: Replaced boolean sums with explicit `arith.andi` / `arith.ori` and ordered opcode range checks (`mode >= OP_ADD`), and introduced `_sub_clamp0(a, b)` comparing `a < b` prior to subtraction.

3. **AIE2 `mmul<4x8x4>` B-Tile Layout (`_pack_b_tiles_mm32`)**:
   - **Challenge**: `conv0.mm` produced spatially uncorrelated output (`corr = 0.0106`) even with exact `conv0.im2col` inputs (`0.999999`), masked in channel-wide checks by per-channel bias variance. `kernels.mm(32, 32, 32, bfloat16, np.float32)` on AIE2 uses micro-kernel `mac_dims = (4, 8, 4)` requiring `B` in `(nd, kd, 4_kb, 8_nb, 8_k, 4_n)`, whereas `_pack_b_tiles_mm32` had swapped `4_kb` and `8_nb` (`transpose(0, 1, 4, 2, 3, 5)`).
   - **Fix**: Changed `_pack_b_tiles_mm32` to `transpose(0, 1, 2, 4, 3, 5)`, immediately raising single-layer conv parity to `0.99998–0.999996`.

4. **Spatial Conv Weight Axis Order & `b1.pw` `K_pad` Alignment**:
   - **Challenge**: `ConvLayerWeights.weight_2d` stores weights as `(O, C, kh, kw)`, which did not match NHWC `im2col` ordering `(O, kh, kw, C)`. Additionally, on real pretrained weights, `b1.pw` read `K_pad = 64` while `enc2x_bo` used `c_pad = 32`, scrambling pixel strides after `b0.pw_lin`.
   - **Fix**: Permuted spatial conv weights via `.transpose(0, 2, 3, 1)` in `_permute_conv_weights`, and aligned `b1.pw` to `k_in_p = _align_up(16, 32) = 32`.

5. **Multi-Row Depthwise Channel-Group Weight Offset (`modnet_dw_strip`)**:
   - **Challenge**: Testing pretrained MODNet weights showed `b0.dw` `ch0..15` (`0.999`) matched while `ch16..31` correlated negatively (`-0.706`): the MemTile broadcast the `1024`-bf16 quad weight tile (`wb`) to all 4 core rows `r = 0..3`, but `modnet_dw_strip` always read `wb + 0` instead of `wb + r * 160`.
   - **Fix**: Packed `r * 4` into the `stride` parameter passed per worker (`rtps[r][c][7] = p4 + r * 4`) and offset `wb_r = wb + (stride >> 2) * 160` inside `modnet_dw_strip`.

6. **Depthwise `n_s < 4` Strip Execution & `out_w == 20` Tile Alignment**:
   - **Challenge**: Rectangular aspect ratios (`192x256` at `256px` and `288x384` at `384px`) produced `n_s = 3` strips in `b6..b12`, which fell into the `else` branch of `with if_(p7 >= 4)` (`step_dw_cg`) and executed only strip 0. Similarly, `(128, 160)` (`240x320` at `160px`) had `out_w == 20, out_h == 16`, missing the `out_w == 20 and out_h == 20` guard in `add_dw`/`add_up2x` and issuing unaligned `320`-element row transfers into `1024`-tile FIFOs.
   - **Fix**: Lowered the `OP_DW3X3` strip-parallel guard to `with if_(p7 >= 2):` (keeping `n_s == 1` quad-parallel) and generalized `out_w == 20` handling for both `out_h > 16` and `out_h <= 16`.

7. **L1 `ibuf` (`12` Tiles) Bounds & Stride-2 `s=2` Strided `ky`**:
   - **Challenge**: High resolutions (`384px`, `128x160`, `288x384`) exceeded 12 L1 `ibuf` tiles on `im2col` and `dw3x3` strips.
   - **Fix**: Added exact `max_ky_rows` checks, stride-2 strided `ky` row packing (`pad < 0` / `mode_3ch = -1` aligned to 1024 elements), DWConv row-substripping (`oh_arg < 0` + `dw_rsub_strip`), and `_DUMMY_TAIL_ELEMS = 16384` zeroed BO tails.

8. **XRT Multi-Engine Teardown Ordering (`SIGSEGV` in `libxrt_coreutil.so.2`)**:
   - **Challenge**: Creating and closing one `ModnetNpuEngine` and then running a second engine triggered a segmentation fault (`exit code 139`) in `libxrt_coreutil.so.2` inside `runlist.wait()`.
   - **Fix**: Enforced explicit teardown order in `ModnetNpuEngine.close()` (dropping `img_arr`, `runlist`, `runs`, and `steps` before clearing `act_bos`, `_inst_cache`, `_wt_map`, and `_weight_bos`).

9. **Async Streaming Stalled by Python GIL inside `pyxrt.runlist`**:
   - **Challenge**: With `async_matte=True`, live 30 FPS streaming dropped to the NPU model rate (~10 FPS / ~95–101 ms per `process()` call) even when `AsyncModnetWorker` ran in a background thread. Profiling with a background heartbeat thread showed `pyxrt.runlist.execute()` (~35 ms) and `pyxrt.runlist.wait()` (~37 ms) in `.ironenv`'s pybind11 bindings held the Python GIL for the entire hardware execution window, starving the render/UI thread.
   - **Fix**: Added a minimal cached C++ Python extension (`src/linux_studio_effects/video/models/modnet/kernels/xrt_runlist_exec.cc`, loaded via `_load_runlist_exec_fn()` with `_pybind11_conduit_v1_`) that executes `rl->execute(); rl->wait();` inside `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` (with automatic fallback if `g++` or XRT headers are unavailable). This cut background GIL pause from ~95 ms to `2.53 ms`, restoring full `30.00 FPS` live 1080p YUYV streaming (`process_med = 12.77 ms`, `cpu = 26.4%`, `matte_lag = 134.6 ms` vs CPU async `30.00 FPS`, `cpu = 103.2%`, `matte_lag = 167.6 ms`).

10. **AMD-Vi `IO_PAGE_FAULT` on Boundary-Row DMA Taps**:
    - **Challenge**: Under multi-test discovery (`unittest discover`), `OP_UP2X` (`lr16x.up` strip tail writing `+131 KB` beyond `18x24`) and boundary `OP_IM2COL_KY`/`OP_IM2COL_UNION` DMAs (`conv_lr16x.im2col`, `conv_hr2x1.im`) exceeded the fixed `_DUMMY_TAIL_ELEMS = 16384` tail by `+16 KB..+172 KB`, intermittently triggering `AMD-Vi: IO_PAGE_FAULT` and corrupted parity or `ERT_CMD_STATE_TIMEOUT` (`aie2_tdr_detect`) when neighboring userptr pages were unmapped.
    - **Fix**: Deferred activation BO allocation in `ModnetNpuEngine._build_plan` until `_step_dma_bounds(op, params)` audits exact `(a_elems, b_elems, c_elems)` TAP extents across all steps and expands every activation `_ActBufSpec` accordingly (and asserts weight BO bounds), eliminating all `IO_PAGE_FAULT`s across all tested presets and aspect ratios.

---

## 3. Optimization Experiments & Measured Performance

Four iterative optimizations on top of the working 100% NPU1 baseline improved `256x256` end-to-end runlist throughput by **1.36x** (`188.72 ms -> 139.08 ms`):

| Experiment | `160x160` | `256x256` | `384x384` | Key Win (`256x256` Step Breakdown) |
| --- | --- | --- | --- | --- |
| Baseline 100% NPU1 | `109.07 ms` (`9.2 FPS`) | `188.72 ms` (`5.3 FPS`) | `483.34 ms` (`2.1 FPS`) | `mm=80.75 ms`, `im2col=60.49 ms`, `conv_lr16x.mm=17.28 ms` |
| + `96`-ch unpadded LR (`Nd=3`), `aie::interleave_zip` `pack_a`, interior `im2col` fast-path | `83.55 ms` (`12.0 FPS`) | `154.03 ms` (`6.5 FPS`) | `397.58 ms` (`2.5 FPS`) | `conv_lr16x.mm`: `17.28 -> 7.90 ms` (`2.19x`); `mm`: `80.75 -> 58.13 ms` |
| + `exact_rows` `OP_IM2COL_UNION` (`w_in=128` 3x3 & `384px` `48x48`/`96x96`) | `87.23 ms` (`11.5 FPS`) | `140.55 ms` (`7.1 FPS`) | `404.78 ms` (`2.5 FPS`) | `im2col_ky + union`: `52.88 -> 38.76 ms` (`29%` faster) |
| + `depth=2` `TaskGroup` pipelining (`OP_IM2COL_KY`, `OP_IM2COL_3CH`) | **`78.89 ms` (`12.7 FPS`)** | **`139.08 ms` (`7.2 FPS`)** | **`376.59 ms` (`2.7 FPS`)** | `im2col_ky`: `13.67 -> 10.68 ms`; step sum `202.43 -> 153.82 ms` |

### Cross-Backend Benchmark & Parity (`1280x720` Input)

Measured with `scripts/benchmark_backends.py --warmup 2 --iters 5`:

| Quality Preset (Net Input on 16:9) | GPU (`ncnn` Vulkan) | CPU (`AVX-512`) | NPU1 (`100%` Unified) |
| --- | --- | --- | --- |
| **`fast` (`96x160`)** | `7.92 ms` (`126.2/s`) | `26.89 ms` (`37.2/s`) | **`59.78 ms` (`16.7/s`)** |
| **`balanced` (`128x256`)** | `10.45 ms` (`95.7/s`) | `57.10 ms` (`17.5/s`) | **`83.34 ms` (`12.0/s`)** |
| **`high` (`224x384`)** | `15.97 ms` (`62.6/s`) | `101.67 ms` (`9.8/s`) | **`218.51 ms` (`4.6/s`)** |

With pretrained HuggingFace webcam weights (`examples/11_benchmark_modnet_npu.py --max-size 256 --runs 5 --real-weights --local-only` on `1280x720 -> 128x256`):
- **NPU1**: `85.45 ms` (`npu_ms = 86.11 ms`, `copy_ms = 0.38 ms`, `147` runlist steps, **`pearson_r = 0.992399`, `mae = 0.00184`**) vs **CPU**: `91.31 ms`.
- **Hardware NPU Telemetry (`scripts/npu_usage.py` on continuous `128x256` loop)**: `84.28 ms/frame` (`11.87 FPS`), `allocated_columns = [1, 2, 3, 4]` (`80.0%` chip / full 4x4 AIE2 array), `pcie_runtime_active_pct = 99.99%`, `cmds_per_s = 83.5`, `total_errors = 0`.
- **1080p YUYV 30 FPS Async Streaming (`examples/11_benchmark_modnet_npu.py --max-size 256 --runs 3 --async-1080p`)**:
  - **NPU1 async**: `eff_fps = 30.00`, `process_med = 12.77 ms` (`p95 = 19.49 ms`), `cpu = 26.4%`, `matte_lag = 134.6 ms`.
  - **CPU async**: `eff_fps = 30.00`, `process_med = 11.67 ms` (`p95 = 17.53 ms`), `cpu = 103.2%`, `matte_lag = 167.6 ms`.
