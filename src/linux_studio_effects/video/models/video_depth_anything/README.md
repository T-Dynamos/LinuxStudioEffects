# Video Depth Anything — AMD RyzenAI-npu1 Offload

This document explains how `VideoDepthAnythingModel` (`src/linux_studio_effects/video/models/video_depth_anything/model.py`) offloads the streaming DINOv2 + MotionModule + Temporal DPTHead pipeline onto the **AMD RyzenAI-npu1 (4×4 = 16-core AIE2)** via MLIR-AIE / IRON (`NpuMatMulExecutor` in `npu_ops.py`).

---

## 1. End-to-End Streaming Pipeline

At the default `"balanced"` preset (`base@252`), **120 operations per frame** run on the 16-core NPU1 in `bfloat16` (`48.5%` real NPU wall time, **2.51× faster** than AVX-512 CPU):

```mermaid
flowchart TD
    RGB["Input uint8 RGB (H, W, 3)"] --> PREP["preprocess_rgb_u8_to_nchw() -> (1, 3, S, S)"]
    PREP --> PE["patch_embed (14x14 s=14): matmul() on NPU1"]

    subgraph BB["DINOv2 ViT Backbone (12 Blocks)"]
        direction TB
        PE --> LN1["LayerNorm (AVX-512)"]
        LN1 --> QKV["qkv Linear: matmul() on NPU1 (12x)"]
        QKV --> MHA["fused_mha_qkv() (AVX-512)"]
        MHA --> PROJ["attn_out Linear: matmul() on NPU1 (12x)"]
        PROJ --> LS1["+ Residual * ls1"]
        LS1 --> LN2["LayerNorm (AVX-512)"]
        LN2 --> FC1["fc1 + GELU: matmul(gelu) on NPU1 (12x)"]
        FC1 --> FC2["fc2 Linear: matmul() on NPU1 (12x)"]
        FC2 --> LS2["+ Residual * ls2 -> 4 Taps"]
    end

    subgraph RE["Reassemble (4 Taps)"]
        direction LR
        TAPS["Tap 0..3"] --> RP["projects[0..3] 1x1: conv2d_1x1_nchw() on NPU1"]
        RP --> R01["resize[0,1] Deconv 4x4/2x2 (CPU BLAS)"]
        RP --> R3["resize[3] 3x3 s=2 p=1: conv2d_3x3_s2_p1_nchw() on NPU1"]
    end

    subgraph MM["MotionModules (4 Modules x 2 TemporalAttn Slots)"]
        direction TB
        GN["GroupNorm(32) (AVX-512)"] --> PIN["proj_in: _proj() on NPU1"]
        PIN --> TA["TemporalAttn kv/q/out: _proj() on NPU1 + temporal_attn_roll_ring()"]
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

    LS2 --> TAPS
    R01 --> RN
    R3 --> MM
    MM --> RN
```

---

## 2. NPU Routing Thresholds (`model.py`)

| Stage | Method | NPU Routing Condition | NPU1 Kernel Path |
| --- | --- | --- | --- |
| **ViT Patch Embed** | `_forward_backbone` | `self._npu_mm is not None` | `NpuMatMulExecutor.matmul` |
| **ViT Linear (`qkv`, `proj`, `fc1`, `fc2`)** | `_linear` | `self._npu_mm is not None` (unconditional) | `NpuMatMulExecutor.matmul` (`whole_array`) |
| **Reassemble `projects[0..3]`** | `_forward_temporal_dpt` | `self._npu_mm is not None` | `NpuMatMulExecutor.conv2d_1x1_nchw` |
| **Reassemble `resize[3]` (`3x3 s=2`)** | `_forward_temporal_dpt` | `self._npu_mm is not None` | `NpuMatMulExecutor.conv2d_3x3_s2_p1_nchw` |
| **MotionModule `_proj`** | `_proj` | `n >= 64` and `m*k*n >= 2_000_000` | `NpuMatMulExecutor.matmul` (`narrow_n` / `whole_array`) |
| **DPTHead `3x3` Convs** | `_conv2d` | `c_out >= 32` and `macs >= 8_000_000` | `NpuMatMulExecutor.conv2d_3x3_s1_p1_nchw` |
| **DPTHead `1x1` (`out_conv`)** | `_conv2d` | `c_out >= 48` and `macs >= 8_000_000` | `NpuMatMulExecutor.matmul` (`transpose_a=True`) |

---

## 3. Measured Performance & NPU Utilization

Measured on **AMD RyzenAI-npu1 (`0000:c4:00.1`, 4/5 columns active)** on streaming frame 1 (`has_history=True`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LSE_THREADS=1`):

| Variant & Size | CPU (AVX-512) | NPU1 | Speedup | NPU Dispatches | NPU Kernel Time | Pearson `r` |
| --- | --- | --- | --- | --- | --- | --- |
| **`small@196`** (`fast`) | `296.0 ms` | **`261.3 ms`** | `1.13×` | `102` (up from `24`) | `132.2 ms` (`50.6%`) | `0.999964` |
| **`base@252`** (`balanced`) | `1533.5 ms` | **`610.8 ms`** | **`2.51×`** | `120` (up from `32`) | `296.2 ms` (`48.5%`) | `0.999960` |

Live `scripts/npu_usage.py` during continuous `base@252` inference:
- **Command Throughput**: `201.5 cmd/s` (`err=0`, `4/5` columns allocated)
- **Est. NPU Array Usage**: `24.2%` (`~30.2%` active-partition duty @ `1.50ms/cmd` estimate; actual measured kernel time is `48.5%` of total frame time).
