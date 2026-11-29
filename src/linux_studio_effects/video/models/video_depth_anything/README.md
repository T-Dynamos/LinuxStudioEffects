# Video Depth Anything — AMD RyzenAI-npu1 Offload

This document explains how `VideoDepthAnythingModel` (`src/linux_studio_effects/video/models/video_depth_anything/model.py`) offloads the streaming DINOv2 + MotionModule + Temporal DPTHead pipeline onto the **AMD RyzenAI-npu1 (4×4 = 16-core AIE2)** via MLIR-AIE / IRON (`NpuMatMulExecutor` in `npu_ops.py`).

---

## 1. End-to-End Streaming Pipeline

`VideoDepthAnythingModel` initializes `NpuMatMulExecutor(use_bf16_out=True, allow_narrow=False)`, pre-folds per-channel `ls1`/`ls2` scales and `q_bias`, and prewarms persistent `bfloat16` weight buffers on NPU device memory (`_prewarm_npu_weights()`).

```mermaid
flowchart TD
    RGB["Input uint8 RGB (H, W, 3)"] --> PREP["preprocess_rgb_u8_to_nchw() -> (1, 3, S, S)"]
    PREP --> PE["patch_embed (14x14 s=14): matmul() on NPU1"]

    subgraph BB["DINOv2 ViT Backbone (12 Blocks)"]
        direction TB
        PE --> LN1["LayerNorm (AVX-512)"]
        LN1 --> QKV["qkv Linear: matmul() on NPU1 (12x)"]
        QKV --> MHA["fused_mha_qkv() (AVX-512)"]
        MHA --> PROJ["attn_out Linear (pre-folded ls1): matmul() on NPU1 (12x)"]
        PROJ --> RES1["+ Residual"]
        RES1 --> LN2["LayerNorm (AVX-512)"]
        LN2 --> MLP["ViT MLP (pre-folded ls2):\nmatmul_mlp_gelu() in-L1 GELU + resident BO chain (base)\nor split matmul() (small)"]
        MLP --> RES2["+ Residual -> 4 Taps"]
    end

    subgraph RE["Reassemble (4 Taps)"]
        direction LR
        TAPS["Tap 0..3"] --> RP["projects[0..3] 1x1: conv2d_1x1_nchw() on NPU1"]
        RP --> R01["resize[0,1] Deconv 4x4/2x2 (CPU AVX-512 / BLAS)"]
        RP --> R3["resize[3] 3x3 s=2 p=1: conv2d_3x3_s2_p1_nchw() on NPU1"]
    end

    subgraph MM["MotionModules (4 Modules x 2 TemporalAttn Slots)"]
        direction TB
        GN["GroupNorm(32) (AVX-512)"] --> PIN["proj_in: _proj() on NPU1"]
        PIN --> TA["TemporalAttn kv/q (pre-folded q_bias)/out: _proj() on NPU1 + temporal_attn_roll_ring()"]
        TA --> GEGLU["ff_proj + ff_out: _proj() on NPU1 + GEGLU"]
        GEGLU --> POUT["proj_out: _proj() on NPU1 + Residual"]
    end

    subgraph DPT["Temporal DPTHead & RefineNet"]
        direction TB
        RN["layer_rn[0..3] 3x3: _conv2d() on NPU1"] --> RF4["rf4..rf1 (res1, res2, out_conv): _conv2d() on NPU1"]
        RF4 --> OUT1["output_conv1 3x3: _conv2d() on NPU1"]
        OUT1 --> OUT2["output_conv2_0 3x3+ReLU: _conv2d() on NPU1"]
        OUT2 --> OUT3["output_conv2_2 1x1 (c_out=1 CPU) -> Depth (S, S)"]
    end

    RES2 --> TAPS
    R01 --> RN
    R3 --> MM
    MM --> RN
```

---

## 2. NPU Execution & Memory Optimizations (`npu_ops.py` & `model.py`)

- **Single `whole_array` `bfloat16`-out XCLBIN (`allow_narrow=False`, `use_bf16_out=True`)**: avoids `amdxdna` dual-context switching overhead between whole-array and narrow-N xclbins while accumulating in fp32 inside L1 and casting to `bfloat16` before DDR drain.
- **In-L1 Activation Epilogue + Resident BO Chaining (`matmul_mlp_gelu`)**: `_build_matmul_design` embeds `kernels.mm_activation_epilogue` with runtime `act_mode: DispatchTime[np.int32]` (`0=identity, 2=tanh-GELU, 3=ReLU`). For `base@252` and `base@336`, `fc1` augments `K` with `fc1_b`, applies in-L1 GELU, and feeds `fc2` directly from the resident NPU `bfloat16` BO with zero host intermediate round-trip.
- **Pre-folded Backbone Parameters & Weight Prewarming**: `ls1` is folded into `proj_weight`/`proj_bias`, `ls2` into `fc2_weight`/`fc2_bias`, and temporal `q_bias` into `w_q_t`; `_prewarm_npu_weights()` converts and uploads weights (including bias-augmented `fc1`) onto NPU BOs at init.
- **80 MiB Activation Scratchpad & Strip `im2col`**: `_MAX_A_ELEMS = 40 * 1024 * 1024` (`_MAX_C_ELEMS = 16 * 1024 * 1024`) keeps `252px` decoder convolutions single-dispatch; larger feature maps (`336px` `output_conv2_0`) stream direct spatial strips via `im2col_3x3_s1_p1_kykxc_bf16_pad_strip` / `im2col_kxk_kykxc_bf16_pad` without intermediate halo `np.copyto` double-copying.

### NPU Routing Table (`model.py`)

| Stage | Method | NPU Routing Condition | NPU1 Kernel Path |
| --- | --- | --- | --- |
| **ViT Patch Embed** | `_forward_backbone` | `self._npu_mm is not None` | `NpuMatMulExecutor.matmul` |
| **ViT Linear (`qkv`, `proj`)** | `_linear` | `self._npu_mm is not None` | `NpuMatMulExecutor.matmul` (`whole_array`) |
| **ViT MLP (`fc1 -> GELU -> fc2`)** | `_forward_backbone` | `self._npu_mm is not None` (`m * h >= 450k` or `k % 64 != 0`) | `NpuMatMulExecutor.matmul_mlp_gelu` (`act_mode=2`, resident BO) or split `matmul` |
| **Reassemble `projects[0..3]`** | `_forward_temporal_dpt` | `self._npu_mm is not None` | `NpuMatMulExecutor.conv2d_1x1_nchw` |
| **Reassemble `resize[3]` (`3x3 s=2`)** | `_forward_temporal_dpt` | `self._npu_mm is not None` | `NpuMatMulExecutor.conv2d_3x3_s2_p1_nchw` |
| **MotionModule `_proj`** | `_proj` | `n >= 64` and `m*k*n >= 2_000_000` | `NpuMatMulExecutor.matmul` (`whole_array`) |
| **DPTHead `3x3` Convs** | `_conv2d` | `c_out >= 32` and `macs >= 8_000_000` | `NpuMatMulExecutor.conv2d_3x3_s1_p1_nchw` |
| **DPTHead `1x1` (`out_conv`)** | `_conv2d` | `c_out >= 48` and `macs >= 8_000_000` | `NpuMatMulExecutor.matmul` (`transpose_a=True`) |

---

## 3. Measured Performance

Measured with `.ironenv/bin/python scripts/benchmark_backends.py --warmup 2 --iters 5` on AMD Ryzen AI Phoenix (`780M` Vulkan GPU via `ncnn`, `AVX-512` CPU, `RyzenAI-npu1` NPU):

| Quality Preset (Variant & Size) | GPU (`ncnn`) | CPU (`AVX-512`) | NPU1 | Pearson `r` (NPU vs CPU) |
| --- | --- | --- | --- | --- |
| **`fast` (`small@196`)** | `73.02 ms` (`13.7/s`) | `112.08 ms` (`8.9/s`) | `139.91 ms` (`7.1/s`) | `0.999941` |
| **`balanced` (`base@252`)** | `280.29 ms` (`3.6/s`) | `380.49 ms` (`2.6/s`) | **`383.70 ms` (`2.6/s`)** | `0.999945` |
| **`high` (`base@336`)** | `538.05 ms` (`1.9/s`) | `790.37 ms` (`1.3/s`) | **`684.54 ms` (`1.5/s`, 1.15x CPU)** | `0.999941` |
