# MODNet AMD RyzenAI-npu1 Offload Architecture

This document explains how `ModnetModel` (`src/linux_studio_effects/video/models/modnet/model.py`) offloads MODNet portrait alpha matting onto the **AMD RyzenAI-npu1 (4x4 = 16-core AIE2)** via MLIR-AIE / IRON (`NpuMatMulExecutor`) paired with AVX-512 host-prep kernels (`_host_ops.c`, `_modnet_ops.c`).

---

## 1. End-to-End Inference Pipeline

At `max_size=256`, **51 of 52 dense convolutions** in `ModnetModel` execute on the 16-core NPU1 in `bfloat16`, while depthwise `3x3` convolutions, `IBNorm` (InstanceNorm2d), bilinear resizing, and SE/sigmoid run on the AVX-512 host path.

```mermaid
flowchart TD
    RGB["Input uint8 RGB (H, W, 3)"] --> PREP["preprocess(): PyAV/AVX-512 resize -> NCHW f32 [-1, 1]"]
    PREP --> CONV0["conv0: 3->32, 3x3 s=2 (CPU AVX-512, c_in=3)"]

    subgraph BB["MobileNetV2 Backbone (17 InvertedResidual Blocks + conv_last)"]
        direction TB
        CONV0 --> BLK_PW["pw 1x1 Conv (NPU1 bf16 MatMul)"]
        BLK_PW --> BLK_DW["dw 3x3 p=1 + ReLU6 (CPU AVX-512 dwconv_3x3_p1)"]
        BLK_DW --> BLK_PWL["pw_linear 1x1 Conv (NPU1 bf16 MatMul)"]
        BLK_PWL --> BLK_RES{"use_res_connect?"}
        BLK_RES -- yes --> ADD["x + h"]
        BLK_RES -- no --> SKIP["h"]
        ADD --> CONVLAST["conv_last: 320->1280, 1x1 (NPU1 bf16 MatMul)"]
        SKIP --> CONVLAST
    end

    CONVLAST --> SE["SE Attention: GlobalAvgPool + fc1 + ReLU + fc2 + Sigmoid (CPU)"]

    subgraph LR["LRBranch (Semantic)"]
        direction LR
        SE --> UP16["Bilinear 2x"] --> LR16["conv_lr16x: 1280->96, 5x5 (NPU1)"]
        LR16 --> UP8["Bilinear 2x"] --> LR8["conv_lr8x: 96->32, 5x5 + IBNorm (NPU1 + AVX-512)"]
    end

    subgraph HR["HRBranch (Detail)"]
        direction TB
        ENC2["enc2x -> tohr_enc2x 1x1 (NPU1)"] --> CENC2["conv_enc2x 3x3 s=2 (NPU1)"]
        ENC4["enc4x -> tohr_enc4x 1x1 (NPU1)"] --> CENC4["conv_enc4x 3x3 + IBNorm (NPU1)"]
        CENC2 --> CENC4
        CENC4 --> HR4["conv_hr4x 3x3s1 x3 + IBNorm (NPU1)"]
        HR4 --> UP_HR2["Bilinear 2x"] --> HR2["conv_hr2x 3x3s1 x2 + IBNorm (NPU1)"]
    end

    subgraph FUS["FusionBranch & Output"]
        direction LR
        LR8 --> UP_LR4["Bilinear 2x"] --> CLR4["conv_lr4x 5x5 (NPU1)"] --> UP_LR2["Bilinear 2x"]
        UP_LR2 --> F2X["conv_f2x 1x1 (NPU1)"]
        HR2 --> F2X
        F2X --> UP_F["Bilinear 2x"] --> CF0["conv_f0: 35->16, 3x3s1 (NPU1)"]
        CF0 --> CF1["conv_f1: 16->1, 3x3s1 (CPU c_out=1)"] --> SIG["Sigmoid -> alpha (H_net, W_net)"]
    end
```

---

## 2. Layer Dispatch Gating (`ModnetModel._conv`)

Every dense convolution passes through `ModnetModel._conv` (`src/linux_studio_effects/video/models/modnet/model.py`), which routes layers to `NpuMatMulExecutor` (`video_depth_anything/npu_ops.py`) or falls back to `host_ops.conv2d_nchw`:

```mermaid
flowchart TD
    IN["ConvLayerWeights: (c_in, c_out, kh, kw, stride, padding, has_inorm, relu_mode)"]
    IN --> CHK_NPU{"self._npu_mm is not None AND c_out >= 16?"}
    CHK_NPU -- No --> CPU["CPU: host_ops.conv2d_nchw (AVX-512 + OpenBLAS)"]

    CHK_NPU -- Yes --> CHK_1X1{"kh=1, kw=1, stride=1, pad=0?"}
    CHK_1X1 -- Yes --> GATE_1X1{"c_in >= 16 AND m >= 32 AND flops >= 500k?"}
    GATE_1X1 -- Yes --> NPU_1X1["NPU: conv2d_1x1_nchw() -> matmul(transpose_a=True)"]
    GATE_1X1 -- No --> CPU

    CHK_1X1 -- No --> CHK_KXK{"Kernel & Spatial Geometry?"}
    CHK_KXK -- "3x3 s=1 p=1 AND m >= 256" --> NPU_3S1["NPU: conv2d_3x3_s1_p1_nchw()"]
    CHK_KXK -- "5x5 s=1 p=2 AND m >= 64" --> NPU_5S1["NPU: conv2d_5x5_s1_p2_nchw()"]
    CHK_KXK -- "3x3 s=2 p=1 AND m >= 512" --> NPU_3S2["NPU: conv2d_3x3_s2_p1_nchw()"]
    CHK_KXK -- Other --> CPU

    NPU_1X1 --> TAIL{"has_inorm / relu6?"}
    NPU_3S1 --> TAIL
    NPU_5S1 --> TAIL
    NPU_3S2 --> TAIL
    TAIL -- "has_inorm=True" --> IBN["host_ops.ibnorm_tail_relu (AVX-512)"]
    TAIL -- "relu_mode='relu6'" --> R6["np.clip(y, 0, 6)"]
    TAIL -- "relu_mode='relu' or None" --> DONE["Return NCHW f32 (bias + ReLU fused on host epilogue)"]
```

---

## 3. Inside NPU1 Execution (`NpuMatMulExecutor`)

### 3.1 Dual 16-Core AIE2 MatMul Designs (`_build_matmul_design`)
`NpuMatMulExecutor` compiles and caches two 16-core `4x4` (`_NROWS=4, _NCOLS=4`, tile `_TM=32, _TK=64, _TN=32`) `DispatchTime[M, K, N]` IRON xclbins, selecting between them dynamically per layer:

```mermaid
flowchart LR
    SHAPE["Layer (M, K, N)"] --> COND{"N <= 96 AND M > 384?"}
    COND -- Yes --> NARROW["narrow_n XCLBIN: M_align=512, N_align=32\n(4 rows x 4 cols all work on M-tiles;\nideal for conv_f0 N=16->32, conv_hr*, conv_lr*)"]
    COND -- No --> WHOLE["whole_array XCLBIN: M_align=128, N_align=128\n(4x4 2D grid across M and N;\nideal for 1x1 N=144..1280)"]
```

### 3.2 Host-to-NPU Dataflow (`_conv2d_nchw` & `conv2d_1x1_nchw`)
```mermaid
flowchart LR
    X["NCHW f32 (1, C_in, H, W)"] --> PACK
    subgraph PACK["Host AVX-512 Prep (Uncached XRT BO Write)"]
        direction TB
        P1["1x1: f32_transpose_to_bf16_pad -> (M_pad, K_pad) bf16"]
        P2["3x3 s=1 p=1: im2col_3x3_s1_p1_kykxc_bf16_pad -> (M_pad, 9*C_in_pad) bf16"]
        P3["5x5 / 3x3 s=2: _im2col_kxk_kykxc_bf16_pad -> (M_pad, k*k*C_in_pad) bf16"]
    end
    PACK --> DMA["XRT BO Sync + Direct ERT Dispatch"]
    W["Cached Weight BO (K_pad, N_pad) bf16"] --> DMA
    DMA --> AIE["16-Core AIE2 MatMul (fp32 L1 accum -> bf16/f32 out)"]
    AIE --> UNPACK["bf16_unpad_transpose_bias_relu -> NCHW f32 (1, C_out, OH, OW)"]
```

### 3.3 Custom AIE2 C++ Kernels (`npu_kernels.py` & `npu_ops.py`)
Additional AIE2 SIMD kernels (`<aie_api/aie.hpp>`) and zero-copy BO primitives are implemented for resident `bfloat16` BO-to-BO chaining:
- `NpuMatMulExecutor.matmul_bo` (`npu_ops.py`): runs 16-core `bfloat16` `mm` directly from an input `iron.tensor` BO to an output `iron.tensor` BO with zero host copy.
- `NpuEltwiseRunner` (`npu_kernels.py`): 4-column AIE2 `bfloat16` kernels (`lse_bias_act_bf16` for fused bias + identity/ReLU/ReLU6, `lse_add_bf16` for residual skip connections).
- `_DW_SRC` (`lse_dwconv3x3_tile_bf16` in `npu_kernels.py`): vectorized 16-channel AIE2 depthwise `3x3` + bias + ReLU6 kernel.

---

## 4. Measured Performance & NPU Utilization

Measured on **AMD RyzenAI-npu1 (`0000:c4:00.1`, 4/5 columns active)** with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LSE_THREADS=1`:

| Metric | Value | Notes |
| --- | --- | --- |
| **Est. NPU Array Usage** (`scripts/npu_usage.py`) | **62.5%** | **~78.1% active-partition duty** across 4/5 columns |
| **NPU Command Throughput** | **520.9 cmd/s** | `+455` commands in `0.87s`, `err=0` |
| **MODNet `max_size=256` (NPU)** | **97.45 ms** | `51.0` dispatches/infer, `npu_ms=56.57`, `copy_ms=29.82`, `pearson_r=0.999104` |
| **MODNet `max_size=256` Decoder** | **44.41 ms** vs 85.04 ms CPU | **1.92x faster** than AVX-512 CPU decoder |
| **MODNet `max_size=384` (NPU)** | **216.35 ms** vs 252.98 ms CPU | `52.0` dispatches/infer, `npu_ms=86.97`, `pearson_r=0.999427` |
| **1080p YUYV `background_segmentation`** | **8.39 ms** | `119 FPS` frame compositing with async NPU matte |
