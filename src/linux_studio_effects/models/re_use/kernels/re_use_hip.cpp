// Standalone ROCm HIP GPU engine for nvidia/NVIDIA-NemotronLabs-RE-USE (SEMamba).
// Keeps all weights and intermediate activation buffers resident in GPU VRAM.
// Exposes a C ABI for ctypes loading with zero external BLAS dependencies.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define HIP_CHECK_RET(expr, ctx, retval)                                       \
    do {                                                                       \
        hipError_t _err = (expr);                                              \
        if (_err != hipSuccess) {                                              \
            (ctx)->set_error(std::string(#expr) + ": " +                       \
                             hipGetErrorString(_err));                         \
            return (retval);                                                   \
        }                                                                      \
    } while (0)

__device__ __forceinline__ float silu_d(float x) {
    x = fmaxf(-40.0f, fminf(40.0f, x));
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_d(float x) {
    return log1pf(__expf(-fabsf(x))) + fmaxf(x, 0.0f);
}

// ============================================================================
// Device Kernels
// ============================================================================

// Input: mag [B, F, T], pha [B, F, T]
// Output: out [B, 2, T+2, F+2] (zero-padded by 2 on T and F)
__global__ void pad_concat_mag_pha_kernel(
    const float* __restrict__ mag,
    const float* __restrict__ pha,
    float* __restrict__ out,
    int B, int F, int T
) {
    int Tp = T + 2;
    int Fp = F + 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * Tp * Fp;
    if (idx >= total) return;

    int f = idx % Fp;
    int tmp = idx / Fp;
    int t = tmp % Tp;
    int b = tmp / Tp;

    float mv = 0.0f;
    float pv = 0.0f;
    if (t < T && f < F) {
        int in_idx = (b * F + f) * T + t;
        mv = mag[in_idx];
        pv = pha[in_idx];
    }
    int plane = Tp * Fp;
    int out_base = b * 2 * plane + t * Fp + f;
    out[out_base] = mv;
    out[out_base + plane] = pv;
}

// Tiled shared-memory GEMM: C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (bias optional)
// Supports arbitrary row strides ldA, ldB, ldC and optional residual add into C.
template <int BM = 64, int BN = 64, int BK = 16, int TM = 4, int TN = 4>
__global__ void gemm_nt_tiled_kernel(
    const float* __restrict__ A,
    int ldA,
    const float* __restrict__ B,
    int ldB,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int ldC,
    int M, int N, int K,
    int add_residual
) {
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int row0 = blockIdx.y * BM + ty * TM;
    int col0 = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    int tid = ty * 16 + tx; // 0..255

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A tile [BM, BK] -> As[BK][BM] (1024 floats, 4 per thread)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int e = tid + l * 256;
            int r = e / BK;
            int c = e % BK;
            int gr = blockIdx.y * BM + r;
            int gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? A[gr * ldA + gc] : 0.0f;
        }
        // Load B tile [BN, BK] -> Bs[BK][BN] (1024 floats, 4 per thread)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int e = tid + l * 256;
            int r = e / BK;
            int c = e % BK;
            int gr = blockIdx.x * BN + r;
            int gc = k0 + c;
            Bs[c][r] = (gr < N && gc < K) ? B[gr * ldB + gc] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a_reg[TM];
            float b_reg[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a_reg[i] = As[k][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = row0 + i;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = col0 + j;
            if (gc >= N) continue;
            float val = acc[i][j];
            if (bias != nullptr) val += bias[gc];
            if (add_residual) val += C[gr * ldC + gc];
            C[gr * ldC + gc] = val;
        }
    }
}

// Fast GEMV-ish kernel for small K (e.g. dt_proj K=4)
__global__ void gemm_nt_smallk_kernel(
    const float* __restrict__ A,
    int ldA,
    const float* __restrict__ B,
    int ldB,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int ldC,
    int M, int N, int K
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float sum = bias ? bias[col] : 0.0f;
    const float* a_row = A + row * ldA;
    const float* b_row = B + col * ldB;
    for (int k = 0; k < K; ++k) {
        sum = fmaf(a_row[k], b_row[k], sum);
    }
    C[row * ldC + col] = sum;
}

// Direct 1x1 conv2d on NCHW: out[b, oc, s] = sum_ic w[oc, ic] * in[b, ic, s] + bias[oc]
__global__ void conv2d_1x1_nchw_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int C_in, int C_out, int HW
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y;
    int b = blockIdx.z;
    if (s >= HW || oc >= C_out || b >= B) return;

    const float* w_row = weight + oc * C_in;
    const float* in_b = in + b * C_in * HW + s;
    float sum = bias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < C_in; ++ic) {
        sum = fmaf(w_row[ic], in_b[ic * HW], sum);
    }
    out[(b * C_out + oc) * HW + s] = sum;
}

// Dilated 3x3 conv2d on NCHW with channel offset into contiguous DenseBlock buffer.
// Reads C_in channels starting at in_c_off inside in_buf[B, total_c, H, W].
// Writes C_out channels starting at out_c_off inside out_buf[B, total_c, H, W].
__global__ void conv2d_3x3_dil_dense_kernel(
    float* __restrict__ buf,
    int total_c,
    int in_c_off,
    int out_c_off,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int B, int C_in, int C_out, int H, int W,
    int dil_h, int dil_w
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y;
    int b = blockIdx.z;
    int HW = H * W;
    if (s >= HW || oc >= C_out || b >= B) return;

    int h = s / W;
    int w = s % W;
    int pad_h = dil_h;
    int pad_w = dil_w;

    const float* w_oc = weight + oc * C_in * 9;
    const float* in_b = buf + (b * total_c + in_c_off) * HW;

    float sum = bias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < C_in; ++ic) {
        const float* in_c = in_b + ic * HW;
        const float* wc = w_oc + ic * 9;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int ih = h + ky * dil_h - pad_h;
            if (ih >= 0 && ih < H) {
                int row_off = ih * W;
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    int iw = w + kx * dil_w - pad_w;
                    if (iw >= 0 && iw < W) {
                        sum = fmaf(in_c[row_off + iw], wc[ky * 3 + kx], sum);
                    }
                }
            }
        }
    }
    buf[(b * total_c + out_c_off + oc) * HW + s] = sum;
}

// Copy [B, C, H, W] into channel offset [dst_c_off .. dst_c_off + C) of dst[B, dst_total_c, H, W]
__global__ void copy_to_dense_slot_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int dst_total_c,
    int dst_c_off,
    int B, int C, int HW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * HW;
    if (idx >= total) return;
    int s = idx % HW;
    int tmp = idx / HW;
    int c = tmp % C;
    int b = tmp / C;
    dst[(b * dst_total_c + dst_c_off + c) * HW + s] = src[idx];
}

// Conv2d k=(1,3), stride=(sh, sw), padding=(0,0) on NCHW
__global__ void conv2d_1x3_stride_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int sh, int sw
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y;
    int b = blockIdx.z;
    int HW_out = H_out * W_out;
    if (s >= HW_out || oc >= C_out || b >= B) return;

    int oh = s / W_out;
    int ow = s % W_out;
    int ih = oh * sh;
    int iw0 = ow * sw;
    int HW_in = H_in * W_in;

    const float* w_oc = weight + oc * C_in * 3;
    const float* in_b = in + b * C_in * HW_in + ih * W_in + iw0;

    float sum = bias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < C_in; ++ic) {
        const float* p = in_b + ic * HW_in;
        const float* wc = w_oc + ic * 3;
        sum = fmaf(p[0], wc[0], sum);
        sum = fmaf(p[1], wc[1], sum);
        sum = fmaf(p[2], wc[2], sum);
    }
    out[(b * C_out + oc) * HW_out + s] = sum;
}

// Fused SPConvTranspose2d: ConstantPad2d((1,1,0,0)) + Conv2d(k=(1,3)) + subpixel shuffle along W.
// out[b, c, h, w * r + k] = conv(pad(in))[b, k * C_out + c, h, w]
__global__ void spconv_transpose2d_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int C_in, int C_out, int H, int W, int r
) {
    int W_out = W * r;
    int HW_out = H * W_out;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y;
    int b = blockIdx.z;
    if (s >= HW_out || oc >= C_out || b >= B) return;

    int h = s / W_out;
    int ow = s % W_out;
    int iw = ow / r;
    int k = ow % r;
    int conv_oc = k * C_out + oc;

    int HW_in = H * W;
    const float* w_oc = weight + conv_oc * C_in * 3;
    const float* in_b = in + b * C_in * HW_in + h * W;

    float sum = bias ? bias[conv_oc] : 0.0f;
    for (int ic = 0; ic < C_in; ++ic) {
        const float* row = in_b + ic * HW_in;
        const float* wc = w_oc + ic * 3;
        float v0 = (iw > 0) ? row[iw - 1] : 0.0f;
        float v1 = row[iw];
        float v2 = (iw + 1 < W) ? row[iw + 1] : 0.0f;
        sum = fmaf(v0, wc[0], sum);
        sum = fmaf(v1, wc[1], sum);
        sum = fmaf(v2, wc[2], sum);
    }
    out[(b * C_out + oc) * HW_out + s] = sum;
}

// InstanceNorm2d (affine=True, biased var) + PReLU in-place on slice [c_off .. c_off + C)
// One block per (b, c).
__global__ void instance_norm_prelu_kernel(
    float* __restrict__ buf,
    int total_c,
    int c_off,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ prelu_w,
    int B, int C, int HW,
    float eps
) {
    int c = blockIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    float* x = buf + (b * total_c + c_off + c) * HW;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (int i = threadIdx.x; i < HW; i += blockDim.x) {
        float v = x[i];
        lsum += v;
        lsq = fmaf(v, v, lsq);
    }
    s_sum[threadIdx.x] = lsum;
    s_sq[threadIdx.x] = lsq;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_hw = 1.0f / static_cast<float>(HW);
    float mean = s_sum[0] * inv_hw;
    float var = fmaxf(0.0f, s_sq[0] * inv_hw - mean * mean);
    float inv_std = rsqrtf(var + eps);
    float g = gamma[c];
    float bt = beta[c];
    float a = prelu_w[c];

    for (int i = threadIdx.x; i < HW; i += blockDim.x) {
        float y = (x[i] - mean) * inv_std * g + bt;
        x[i] = (y >= 0.0f) ? y : (a * y);
    }
}

// Add residual and store into left (half=0) or right (half=1) of [M, 2*D]
__global__ void add_to_half_kernel(
    const float* __restrict__ a,
    const float* __restrict__ res,
    float* __restrict__ dst_2d,
    int M, int D, int half
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    dst_2d[row * (2 * D) + half * D + col] = a[idx] + res[idx];
}

// LayerNorm over last dim D + residual add: dst = LayerNorm(proj) + res
// One block of 64 threads per row (for D=64) or generic loop.
__global__ void layer_norm_res_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ dst,
    int M, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* p = proj + row * D;
    const float* r = res + row * D;
    float* o = dst + row * D;

    __shared__ float s_sum[64];
    __shared__ float s_sq[64];

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = p[d];
        lsum += v;
        lsq = fmaf(v, v, lsq);
    }
    s_sum[threadIdx.x] = lsum;
    s_sq[threadIdx.x] = lsq;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_d = 1.0f / static_cast<float>(D);
    float mean = s_sum[0] * inv_d;
    float var = fmaxf(0.0f, s_sq[0] * inv_d - mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = (p[d] - mean) * inv_std * gamma[d] + beta[d];
        o[d] = y + r[d];
    }
}

// Fused Mamba conv1d(k=4) + SiLU + Selective SSM scan + gate.
// Reads xz [B, L, 2*C] (stride 2*C), dt_raw [B, L, C], x_dbl [B, L, ld_dbl] (B at +dt_rank, C at +dt_rank+S).
// When reverse=1, scans t = L-1 .. 0 (equivalent to flip(mamba(flip(x)))).
template <int S_MAX = 16>
__global__ void ssm_scan_fused_kernel(
    const float* __restrict__ A,
    const float* __restrict__ cw,
    const float* __restrict__ cb,
    const float* __restrict__ dtb,
    const float* __restrict__ D,
    const float* __restrict__ xz,
    const float* __restrict__ dt_raw,
    const float* __restrict__ x_dbl,
    int ld_dbl,
    int dt_rank,
    float* __restrict__ out,
    int B, int L, int C, int S,
    int reverse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * C) return;
    int b = tid / C;
    int c = tid % C;

    float h[S_MAX];
    float Ac[S_MAX];
    #pragma unroll
    for (int s = 0; s < S_MAX; ++s) {
        h[s] = 0.0f;
        Ac[s] = (s < S) ? A[c * S + s] : 0.0f;
    }

    float w0 = cw[c * 4 + 0];
    float w1 = cw[c * 4 + 1];
    float w2 = cw[c * 4 + 2];
    float w3 = cw[c * 4 + 3];
    float cbv = cb[c];
    float dtbv = dtb[c];
    float Dv = D[c];
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;

    int ld_xz = 2 * C;
    for (int step = 0; step < L; ++step) {
        int t = reverse ? (L - 1 - step) : step;
        int tok = b * L + t;
        int c_base = tok * C + c;
        int xz_base = tok * ld_xz + c;

        float x0 = xz[xz_base];
        float zv = xz[xz_base + C];
        float dtv = softplus_d(dt_raw[c_base] + dtbv);

        float conv = h0 * w0 + h1 * w1 + h2 * w2 + x0 * w3 + cbv;
        h0 = h1;
        h1 = h2;
        h2 = x0;

        float xa = silu_d(conv);
        float dx = dtv * xa;
        float acc = Dv * xa;

        const float* Bv = x_dbl + tok * ld_dbl + dt_rank;
        const float* Cv = Bv + S;

        if (S == 16) {
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                float nv = __expf(dtv * Ac[s]) * h[s] + dx * Bv[s];
                h[s] = nv;
                acc = fmaf(nv, Cv[s], acc);
            }
        } else {
            for (int s = 0; s < S; ++s) {
                float nv = __expf(dtv * Ac[s]) * h[s] + dx * Bv[s];
                h[s] = nv;
                acc = fmaf(nv, Cv[s], acc);
            }
        }
        out[c_base] = acc * silu_d(zv);
    }
}

// Standalone causal depthwise conv1d(k=4) + SiLU for computing x_act before x_proj.
// Reads x from xz[B, L, 2*C] (first C cols), writes x_act[B, L, C].
__global__ void mamba_conv1d_silu_kernel(
    const float* __restrict__ xz,
    const float* __restrict__ cw,
    const float* __restrict__ cb,
    float* __restrict__ x_act,
    int B, int L, int C,
    int reverse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * C) return;
    int b = tid / C;
    int c = tid % C;

    float w0 = cw[c * 4 + 0];
    float w1 = cw[c * 4 + 1];
    float w2 = cw[c * 4 + 2];
    float w3 = cw[c * 4 + 3];
    float cbv = cb[c];
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;

    int ld_xz = 2 * C;
    for (int step = 0; step < L; ++step) {
        int t = reverse ? (L - 1 - step) : step;
        int tok = b * L + t;
        float x0 = xz[tok * ld_xz + c];
        float conv = h0 * w0 + h1 * w1 + h2 * w2 + x0 * w3 + cbv;
        h0 = h1;
        h1 = h2;
        h2 = x0;
        x_act[tok * C + c] = silu_d(conv);
    }
}

// Fused SSM scan + gate consuming precomputed x_act[B, L, C] and z from xz[B, L, 2*C].
template <int S_MAX = 16>
__global__ void ssm_scan_from_xact_kernel(
    const float* __restrict__ A,
    const float* __restrict__ dtb,
    const float* __restrict__ D,
    const float* __restrict__ x_act,
    const float* __restrict__ xz,
    const float* __restrict__ dt_raw,
    const float* __restrict__ x_dbl,
    int ld_dbl,
    int dt_rank,
    float* __restrict__ out,
    int B, int L, int C, int S,
    int reverse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * C) return;
    int b = tid / C;
    int c = tid % C;

    float h[S_MAX];
    float Ac[S_MAX];
    #pragma unroll
    for (int s = 0; s < S_MAX; ++s) {
        h[s] = 0.0f;
        Ac[s] = (s < S) ? A[c * S + s] : 0.0f;
    }

    float dtbv = dtb[c];
    float Dv = D[c];
    int ld_xz = 2 * C;

    for (int step = 0; step < L; ++step) {
        int t = reverse ? (L - 1 - step) : step;
        int tok = b * L + t;
        int c_base = tok * C + c;

        float xa = x_act[c_base];
        float zv = xz[tok * ld_xz + C + c];
        float dtv = softplus_d(dt_raw[c_base] + dtbv);
        float dx = dtv * xa;
        float acc = Dv * xa;

        const float* Bv = x_dbl + tok * ld_dbl + dt_rank;
        const float* Cv = Bv + S;

        if (S == 16) {
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                float nv = __expf(dtv * Ac[s]) * h[s] + dx * Bv[s];
                h[s] = nv;
                acc = fmaf(nv, Cv[s], acc);
            }
        } else {
            for (int s = 0; s < S; ++s) {
                float nv = __expf(dtv * Ac[s]) * h[s] + dx * Bv[s];
                h[s] = nv;
                acc = fmaf(nv, Cv[s], acc);
            }
        }
        out[c_base] = acc * silu_d(zv);
    }
}

// Permute [B, C, T, F] -> [B*F, T, C]
__global__ void nctf_to_bftc_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int C, int T, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * T * F;
    if (idx >= total) return;
    int c = idx % C;
    int tmp = idx / C;
    int t = tmp % T;
    int tmp2 = tmp / T;
    int f = tmp2 % F;
    int b = tmp2 / F;
    out[idx] = in[((b * C + c) * T + t) * F + f];
}

// Permute [B*F, T, C] -> [B*T, F, C]
__global__ void bftc_to_btfc_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int C, int T, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * T * F;
    if (idx >= total) return;
    int c = idx % C;
    int tmp = idx / C;
    int f = tmp % F;
    int tmp2 = tmp / F;
    int t = tmp2 % T;
    int b = tmp2 / T;
    out[idx] = in[((b * F + f) * T + t) * C + c];
}

// Permute [B*T, F, C] -> [B, C, T, F]
__global__ void btfc_to_nctf_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int C, int T, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * T * F;
    if (idx >= total) return;
    int f = idx % F;
    int tmp = idx / F;
    int t = tmp % T;
    int tmp2 = tmp / T;
    int c = tmp2 % C;
    int b = tmp2 / C;
    out[idx] = in[((b * T + t) * F + f) * C + c];
}

// Permute [B, C, H, W] -> [B, C, W, H]
__global__ void permute_hw_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int C, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * H * W;
    if (idx >= total) return;
    int h = idx % H;
    int tmp = idx / H;
    int w = tmp % W;
    int bc = tmp / W;
    out[idx] = in[(bc * H + h) * W + w];
}

// Crop & transpose mag: [B, 1, H_dec, W_dec] -> [B, F, T]
__global__ void crop_transpose_mag_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int B, int H_dec, int W_dec, int F, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * F * T;
    if (idx >= total) return;
    int t = idx % T;
    int tmp = idx / T;
    int f = tmp % F;
    int b = tmp / F;
    out[idx] = in[(b * H_dec + t) * W_dec + f];
}

// Crop & transpose phase atan2(i, r): [B, 1, H_dec, W_dec] x 2 -> [B, F, T]
__global__ void crop_transpose_atan2_kernel(
    const float* __restrict__ in_r,
    const float* __restrict__ in_i,
    float* __restrict__ out,
    int B, int H_dec, int W_dec, int F, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * F * T;
    if (idx >= total) return;
    int t = idx % T;
    int tmp = idx / T;
    int f = tmp % F;
    int b = tmp / F;
    int src = (b * H_dec + t) * W_dec + f;
    out[idx] = atan2f(in_i[src], in_r[src]);
}

// ============================================================================
// Context & Weight Structures
// ============================================================================

struct ConvINPReLUW {
    float* conv_w = nullptr;
    float* conv_b = nullptr;
    float* in_w = nullptr;
    float* in_b = nullptr;
    float* prelu_w = nullptr;
};

struct DenseBlockW {
    ConvINPReLUW layers[4];
};

struct MambaW {
    float* in_proj_w = nullptr;
    float* conv_w = nullptr;
    float* conv_b = nullptr;
    float* x_proj_w = nullptr;
    float* dt_proj_w = nullptr;
    float* dt_proj_b = nullptr;
    float* A = nullptr;  // precomputed -exp(A_log)
    float* D = nullptr;
    float* out_proj_w = nullptr;
};

struct BiMambaW {
    MambaW fw;
    MambaW bw;
    float* out_proj_w = nullptr;
    float* out_proj_b = nullptr;
    float* norm_w = nullptr;
    float* norm_b = nullptr;
};

struct TFMambaW {
    BiMambaW time;
    BiMambaW freq;
};

struct DecoderW {
    DenseBlockW dense;
    ConvINPReLUW up1;
    ConvINPReLUW up2;
    float* out1_w = nullptr;
    float* out1_b = nullptr;
    float* out2_w = nullptr; // only used by phase decoder
    float* out2_b = nullptr;
};

struct DeviceBuf {
    float* ptr = nullptr;
    size_t cap = 0;

    int ensure(size_t n) {
        if (n <= cap) return 0;
        if (ptr) (void)hipFree(ptr);
        ptr = nullptr;
        hipError_t e = hipMalloc(&ptr, n * sizeof(float));
        if (e != hipSuccess) return -1;
        cap = n;
        return 0;
    }

    void release() {
        if (ptr) (void)hipFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
};

struct ReUseContext {
    int hid = 64;
    int num_blocks = 30;
    int d_state = 16;
    int d_conv = 4;
    int expand = 4;
    int d_inner = 256;
    int dt_rank = 4;
    int input_ch = 2;
    int output_ch = 1;
    float eps = 1e-5f;

    std::string last_error;
    std::unordered_map<std::string, float*> tensors;

    // Resolved weight pointers
    ConvINPReLUW enc_conv1;
    DenseBlockW enc_dense;
    ConvINPReLUW enc_conv2;
    std::vector<TFMambaW> blocks;
    DecoderW mag_dec;
    DecoderW phase_dec;
    bool finalized = false;

    // Persistent device workspace buffers (zero per-call mallocs)
    DeviceBuf d_mag_in;
    DeviceBuf d_pha_in;
    DeviceBuf d_mag_out;
    DeviceBuf d_pha_out;
    DeviceBuf d_pad;          // [B, 2, Tp, Fp]
    DeviceBuf d_enc1;         // [B, C, Tp, Fp]
    DeviceBuf d_dense_buf;    // [B, 5*C, max_HW]
    DeviceBuf d_feat;         // [B, C, Te, Fe]
    DeviceBuf d_seq_a;        // [B*F, T, C] or [B*T, F, C]
    DeviceBuf d_seq_b;        // alternate seq buffer
    DeviceBuf d_xz;           // [B_seq*L, 2*D_inner]
    DeviceBuf d_xact;         // [B_seq*L, D_inner]
    DeviceBuf d_xdbl;         // [B_seq*L, dt_rank + 2*S]
    DeviceBuf d_dt;           // [B_seq*L, D_inner]
    DeviceBuf d_ssm_out;      // [B_seq*L, D_inner]
    DeviceBuf d_mamba_fw;     // [B_seq*L, C]
    DeviceBuf d_mamba_bw;     // [B_seq*L, C]
    DeviceBuf d_mamba_cat;    // [B_seq*L, 2*C]
    DeviceBuf d_mamba_proj;   // [B_seq*L, C]
    DeviceBuf d_dec_up1;      // [B, C, Te, 2*Fe]
    DeviceBuf d_dec_up1_t;    // [B, C, 2*Fe, Te]
    DeviceBuf d_dec_up2_t;    // [B, C, 2*Fe, 4*Te]
    DeviceBuf d_dec_up2;      // [B, C, 4*Te, 2*Fe]
    DeviceBuf d_dec_out1;     // [B, 1, 4*Te, 2*Fe]
    DeviceBuf d_dec_out2;     // [B, 1, 4*Te, 2*Fe]

    void set_error(const std::string& msg) { last_error = msg; }

    float* get_w(const std::string& name) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            set_error("Missing required tensor: " + name);
            return nullptr;
        }
        return it->second;
    }

    ~ReUseContext() {
        for (auto& kv : tensors) {
            if (kv.second) (void)hipFree(kv.second);
        }
        d_mag_in.release();
        d_pha_in.release();
        d_mag_out.release();
        d_pha_out.release();
        d_pad.release();
        d_enc1.release();
        d_dense_buf.release();
        d_feat.release();
        d_seq_a.release();
        d_seq_b.release();
        d_xz.release();
        d_xact.release();
        d_xdbl.release();
        d_dt.release();
        d_ssm_out.release();
        d_mamba_fw.release();
        d_mamba_bw.release();
        d_mamba_cat.release();
        d_mamba_proj.release();
        d_dec_up1.release();
        d_dec_up1_t.release();
        d_dec_up2_t.release();
        d_dec_up2.release();
        d_dec_out1.release();
        d_dec_out2.release();
    }
};

// ============================================================================
// Launch Helpers
// ============================================================================

static inline void launch_gemm_nt(
    const float* A, int ldA,
    const float* B, int ldB,
    const float* bias,
    float* C, int ldC,
    int M, int N, int K,
    int add_residual = 0
) {
    if (K <= 8 && !add_residual) {
        dim3 block(32, 8);
        dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
        hipLaunchKernelGGL(gemm_nt_smallk_kernel, grid, block, 0, 0,
                           A, ldA, B, ldB, bias, C, ldC, M, N, K);
    } else {
        dim3 block(16, 16);
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        hipLaunchKernelGGL((gemm_nt_tiled_kernel<64, 64, 16, 4, 4>), grid, block, 0, 0,
                           A, ldA, B, ldB, bias, C, ldC, M, N, K, add_residual);
    }
}

static void run_instance_norm_prelu(
    float* buf, int total_c, int c_off,
    const ConvINPReLUW& w, int B, int C, int HW, float eps
) {
    dim3 block(256);
    dim3 grid(C, B);
    hipLaunchKernelGGL(instance_norm_prelu_kernel, grid, block, 0, 0,
                       buf, total_c, c_off, w.in_w, w.in_b, w.prelu_w, B, C, HW, eps);
}

static void run_dense_block(
    ReUseContext* ctx,
    const float* in_ptr,
    float* out_ptr,
    const DenseBlockW& w,
    int B, int H, int W
) {
    const int C = ctx->hid;
    const int HW = H * W;
    const int total_c = 5 * C; // slots: [x3, x2, x1, x0, input]

    // Copy input into slot 4 ([4*C .. 5*C))
    int total_in = B * C * HW;
    int t256 = 256;
    hipLaunchKernelGGL(copy_to_dense_slot_kernel,
                       dim3((total_in + t256 - 1) / t256), dim3(t256), 0, 0,
                       in_ptr, ctx->d_dense_buf.ptr, total_c, 4 * C, B, C, HW);

    dim3 conv_block(256);
    dim3 conv_grid((HW + 255) / 256, C, B);

    for (int i = 0; i < 4; ++i) {
        int dil = 1 << i;
        int in_c_off = (4 - i) * C;
        int out_c_off = (3 - i) * C;
        int c_in = (i + 1) * C;

        hipLaunchKernelGGL(conv2d_3x3_dil_dense_kernel, conv_grid, conv_block, 0, 0,
                           ctx->d_dense_buf.ptr, total_c, in_c_off, out_c_off,
                           w.layers[i].conv_w, w.layers[i].conv_b,
                           B, c_in, C, H, W, dil, 1);

        run_instance_norm_prelu(ctx->d_dense_buf.ptr, total_c, out_c_off,
                                w.layers[i], B, C, HW, ctx->eps);
    }

    // Output of dense block is slot 0 ([0 .. C))
    for (int b = 0; b < B; ++b) {
        (void)hipMemcpyAsync(out_ptr + static_cast<size_t>(b) * C * HW,
                       ctx->d_dense_buf.ptr + static_cast<size_t>(b) * total_c * HW,
                       static_cast<size_t>(C) * HW * sizeof(float),
                       hipMemcpyDeviceToDevice, 0);
    }
}

static void run_single_mamba(
    ReUseContext* ctx,
    const float* x,   // [B_seq, L, D]
    float* out,       // [B_seq, L, D]
    const MambaW& w,
    int B_seq, int L, int reverse
) {
    const int D = ctx->hid;
    const int Di = ctx->d_inner;
    const int R = ctx->dt_rank;
    const int S = ctx->d_state;
    const int M = B_seq * L;
    const int ld_dbl = R + 2 * S;

    // 1. in_proj: [M, D] -> xz [M, 2*Di]
    launch_gemm_nt(x, D, w.in_proj_w, D, nullptr, ctx->d_xz.ptr, 2 * Di, M, 2 * Di, D);

    // 2. causal depthwise conv1d + SiLU -> x_act [M, Di]
    int t256 = 256;
    int ssm_grid = (B_seq * Di + t256 - 1) / t256;
    hipLaunchKernelGGL(mamba_conv1d_silu_kernel, dim3(ssm_grid), dim3(t256), 0, 0,
                       ctx->d_xz.ptr, w.conv_w, w.conv_b, ctx->d_xact.ptr,
                       B_seq, L, Di, reverse);

    // 3. x_proj: x_act [M, Di] -> x_dbl [M, R + 2*S]
    launch_gemm_nt(ctx->d_xact.ptr, Di, w.x_proj_w, Di, nullptr,
                   ctx->d_xdbl.ptr, ld_dbl, M, ld_dbl, Di);

    // 4. dt_proj: x_dbl[:, :R] -> dt_raw [M, Di]
    launch_gemm_nt(ctx->d_xdbl.ptr, ld_dbl, w.dt_proj_w, R, nullptr,
                   ctx->d_dt.ptr, Di, M, Di, R);

    // 5. Selective SSM scan + gate -> ssm_out [M, Di]
    hipLaunchKernelGGL((ssm_scan_from_xact_kernel<16>), dim3(ssm_grid), dim3(t256), 0, 0,
                       w.A, w.dt_proj_b, w.D,
                       ctx->d_xact.ptr, ctx->d_xz.ptr, ctx->d_dt.ptr,
                       ctx->d_xdbl.ptr, ld_dbl, R,
                       ctx->d_ssm_out.ptr, B_seq, L, Di, S, reverse);

    // 6. out_proj: ssm_out [M, Di] -> out [M, D]
    launch_gemm_nt(ctx->d_ssm_out.ptr, Di, w.out_proj_w, Di, nullptr, out, D, M, D, Di);
}

static void run_bi_mamba(
    ReUseContext* ctx,
    const float* x,  // [B_seq, L, D]
    float* out,      // [B_seq, L, D] (can alias x? no, reads x for residual)
    const BiMambaW& w,
    int B_seq, int L
) {
    const int D = ctx->hid;
    const int M = B_seq * L;
    const int total = M * D;
    const int t256 = 256;
    const int g_tot = (total + t256 - 1) / t256;

    run_single_mamba(ctx, x, ctx->d_mamba_fw.ptr, w.fw, B_seq, L, 0);
    run_single_mamba(ctx, x, ctx->d_mamba_bw.ptr, w.bw, B_seq, L, 1);

    hipLaunchKernelGGL(add_to_half_kernel, dim3(g_tot), dim3(t256), 0, 0,
                       ctx->d_mamba_fw.ptr, x, ctx->d_mamba_cat.ptr, M, D, 0);
    hipLaunchKernelGGL(add_to_half_kernel, dim3(g_tot), dim3(t256), 0, 0,
                       ctx->d_mamba_bw.ptr, x, ctx->d_mamba_cat.ptr, M, D, 1);

    // output_proj: [M, 2*D] -> [M, D]
    launch_gemm_nt(ctx->d_mamba_cat.ptr, 2 * D, w.out_proj_w, 2 * D, w.out_proj_b,
                   ctx->d_mamba_proj.ptr, D, M, D, 2 * D);

    // LayerNorm + residual from TFMambaBlock
    hipLaunchKernelGGL(layer_norm_res_kernel, dim3(M), dim3(64), 0, 0,
                       ctx->d_mamba_proj.ptr, x, w.norm_w, w.norm_b, out, M, D, ctx->eps);
}

static void run_decoder_trunk(
    ReUseContext* ctx,
    const float* feat,  // [B, C, Te, Fe]
    const DecoderW& w,
    int B, int Te, int Fe
) {
    const int C = ctx->hid;
    // 1. DenseBlock -> d_dec_out1 temporarily? Use d_seq_a which is >= B*C*Te*Fe
    run_dense_block(ctx, feat, ctx->d_seq_a.ptr, w.dense, B, Te, Fe);

    // 2. up_conv1: SPConvTranspose2d(r=2) + IN + PReLU -> [B, C, Te, 2*Fe]
    int Fe2 = 2 * Fe;
    int HW1 = Te * Fe2;
    hipLaunchKernelGGL(spconv_transpose2d_kernel,
                       dim3((HW1 + 255) / 256, C, B), dim3(256), 0, 0,
                       ctx->d_seq_a.ptr, w.up1.conv_w, w.up1.conv_b,
                       ctx->d_dec_up1.ptr, B, C, C, Te, Fe, 2);
    run_instance_norm_prelu(ctx->d_dec_up1.ptr, C, 0, w.up1, B, C, HW1, ctx->eps);

    // 3. Permute [B, C, Te, Fe2] -> [B, C, Fe2, Te]
    int total1 = B * C * Te * Fe2;
    hipLaunchKernelGGL(permute_hw_kernel,
                       dim3((total1 + 255) / 256), dim3(256), 0, 0,
                       ctx->d_dec_up1.ptr, ctx->d_dec_up1_t.ptr, B, C, Te, Fe2);

    // 4. up_conv2: SPConvTranspose2d(r=4) + IN + PReLU -> [B, C, Fe2, 4*Te]
    int Te4 = 4 * Te;
    int HW2 = Fe2 * Te4;
    hipLaunchKernelGGL(spconv_transpose2d_kernel,
                       dim3((HW2 + 255) / 256, C, B), dim3(256), 0, 0,
                       ctx->d_dec_up1_t.ptr, w.up2.conv_w, w.up2.conv_b,
                       ctx->d_dec_up2_t.ptr, B, C, C, Fe2, Te, 4);
    run_instance_norm_prelu(ctx->d_dec_up2_t.ptr, C, 0, w.up2, B, C, HW2, ctx->eps);

    // 5. Permute [B, C, Fe2, Te4] -> [B, C, Te4, Fe2]
    int total2 = B * C * Te4 * Fe2;
    hipLaunchKernelGGL(permute_hw_kernel,
                       dim3((total2 + 255) / 256), dim3(256), 0, 0,
                       ctx->d_dec_up2_t.ptr, ctx->d_dec_up2.ptr, B, C, Fe2, Te4);
}

static bool bind_dense(ReUseContext* ctx, const std::string& prefix, DenseBlockW& db) {
    for (int i = 0; i < 4; ++i) {
        std::string p = prefix + "." + std::to_string(i);
        db.layers[i].conv_w = ctx->get_w(p + ".0.weight");
        db.layers[i].conv_b = ctx->get_w(p + ".0.bias");
        db.layers[i].in_w = ctx->get_w(p + ".1.weight");
        db.layers[i].in_b = ctx->get_w(p + ".1.bias");
        db.layers[i].prelu_w = ctx->get_w(p + ".2.weight");
        if (!db.layers[i].conv_w || !db.layers[i].conv_b ||
            !db.layers[i].in_w || !db.layers[i].in_b || !db.layers[i].prelu_w) {
            return false;
        }
    }
    return true;
}

static bool bind_mamba(ReUseContext* ctx, const std::string& prefix, MambaW& m) {
    m.in_proj_w = ctx->get_w(prefix + ".in_proj.weight");
    m.conv_w = ctx->get_w(prefix + ".conv1d.weight");
    m.conv_b = ctx->get_w(prefix + ".conv1d.bias");
    m.x_proj_w = ctx->get_w(prefix + ".x_proj.weight");
    m.dt_proj_w = ctx->get_w(prefix + ".dt_proj.weight");
    m.dt_proj_b = ctx->get_w(prefix + ".dt_proj.bias");
    m.A = ctx->get_w(prefix + ".A_log"); // transformed to -exp(A_log) on load
    m.D = ctx->get_w(prefix + ".D");
    m.out_proj_w = ctx->get_w(prefix + ".out_proj.weight");
    return m.in_proj_w && m.conv_w && m.conv_b && m.x_proj_w &&
           m.dt_proj_w && m.dt_proj_b && m.A && m.D && m.out_proj_w;
}

static bool bind_bimamba(ReUseContext* ctx, const std::string& prefix, BiMambaW& bm) {
    if (!bind_mamba(ctx, prefix + ".forward_blocks", bm.fw)) return false;
    if (!bind_mamba(ctx, prefix + ".backward_blocks", bm.bw)) return false;
    bm.out_proj_w = ctx->get_w(prefix + ".output_proj.weight");
    bm.out_proj_b = ctx->get_w(prefix + ".output_proj.bias");
    bm.norm_w = ctx->get_w(prefix + ".norm.weight");
    bm.norm_b = ctx->get_w(prefix + ".norm.bias");
    return bm.out_proj_w && bm.out_proj_b && bm.norm_w && bm.norm_b;
}

} // namespace

// ============================================================================
// C ABI
// ============================================================================

extern "C" {

void* reuse_create(
    int hid_feature,
    int num_tfmamba,
    int d_state,
    int d_conv,
    int expand,
    int input_channel,
    int output_channel,
    float norm_epsilon
) {
    if (d_state > 16 || d_conv != 4) {
        return nullptr;
    }
    auto* ctx = new ReUseContext();
    ctx->hid = hid_feature;
    ctx->num_blocks = num_tfmamba;
    ctx->d_state = d_state;
    ctx->d_conv = d_conv;
    ctx->expand = expand;
    ctx->d_inner = hid_feature * expand;
    ctx->dt_rank = (hid_feature + 15) / 16;
    ctx->input_ch = input_channel;
    ctx->output_ch = output_channel;
    ctx->eps = norm_epsilon;
    return ctx;
}

const char* reuse_last_error(void* handle) {
    if (!handle) return "null handle";
    return static_cast<ReUseContext*>(handle)->last_error.c_str();
}

int reuse_load_tensor(void* handle, const char* name, const float* data, int64_t numel) {
    if (!handle || !name || !data || numel <= 0) return -1;
    auto* ctx = static_cast<ReUseContext*>(handle);
    std::string key(name);

    // Precompute A = -exp(A_log) on host at load time
    std::vector<float> tmp;
    const float* src = data;
    if (key.size() >= 6 && key.compare(key.size() - 6, 6, ".A_log") == 0) {
        tmp.resize(static_cast<size_t>(numel));
        for (int64_t i = 0; i < numel; ++i) {
            tmp[static_cast<size_t>(i)] = -std::exp(data[i]);
        }
        src = tmp.data();
    }

    auto it = ctx->tensors.find(key);
    if (it != ctx->tensors.end()) {
        (void)hipFree(it->second);
        ctx->tensors.erase(it);
    }

    float* d_ptr = nullptr;
    HIP_CHECK_RET(hipMalloc(&d_ptr, static_cast<size_t>(numel) * sizeof(float)), ctx, -1);
    HIP_CHECK_RET(hipMemcpy(d_ptr, src, static_cast<size_t>(numel) * sizeof(float), hipMemcpyHostToDevice), ctx, -1);
    ctx->tensors[key] = d_ptr;
    return 0;
}

int reuse_finalize(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<ReUseContext*>(handle);

    ctx->enc_conv1.conv_w = ctx->get_w("dense_encoder.dense_conv_1.0.weight");
    ctx->enc_conv1.conv_b = ctx->get_w("dense_encoder.dense_conv_1.0.bias");
    ctx->enc_conv1.in_w = ctx->get_w("dense_encoder.dense_conv_1.1.weight");
    ctx->enc_conv1.in_b = ctx->get_w("dense_encoder.dense_conv_1.1.bias");
    ctx->enc_conv1.prelu_w = ctx->get_w("dense_encoder.dense_conv_1.2.weight");
    if (!ctx->enc_conv1.conv_w || !ctx->enc_conv1.conv_b ||
        !ctx->enc_conv1.in_w || !ctx->enc_conv1.in_b || !ctx->enc_conv1.prelu_w) return -1;

    if (!bind_dense(ctx, "dense_encoder.dense_block.dense_block", ctx->enc_dense)) return -1;

    ctx->enc_conv2.conv_w = ctx->get_w("dense_encoder.dense_conv_2.0.weight");
    ctx->enc_conv2.conv_b = ctx->get_w("dense_encoder.dense_conv_2.0.bias");
    ctx->enc_conv2.in_w = ctx->get_w("dense_encoder.dense_conv_2.1.weight");
    ctx->enc_conv2.in_b = ctx->get_w("dense_encoder.dense_conv_2.1.bias");
    ctx->enc_conv2.prelu_w = ctx->get_w("dense_encoder.dense_conv_2.2.weight");
    if (!ctx->enc_conv2.conv_w || !ctx->enc_conv2.conv_b ||
        !ctx->enc_conv2.in_w || !ctx->enc_conv2.in_b || !ctx->enc_conv2.prelu_w) return -1;

    ctx->blocks.resize(static_cast<size_t>(ctx->num_blocks));
    for (int i = 0; i < ctx->num_blocks; ++i) {
        std::string p = "TSMamba." + std::to_string(i);
        if (!bind_bimamba(ctx, p + ".time_mamba", ctx->blocks[i].time)) return -1;
        if (!bind_bimamba(ctx, p + ".freq_mamba", ctx->blocks[i].freq)) return -1;
    }

    auto bind_dec = [ctx](const std::string& p, DecoderW& dec, bool is_phase) -> bool {
        if (!bind_dense(ctx, p + ".dense_block.dense_block", dec.dense)) return false;
        dec.up1.conv_w = ctx->get_w(p + ".up_conv1.0.conv.weight");
        dec.up1.conv_b = ctx->get_w(p + ".up_conv1.0.conv.bias");
        dec.up1.in_w = ctx->get_w(p + ".up_conv1.1.weight");
        dec.up1.in_b = ctx->get_w(p + ".up_conv1.1.bias");
        dec.up1.prelu_w = ctx->get_w(p + ".up_conv1.2.weight");
        dec.up2.conv_w = ctx->get_w(p + ".up_conv2.0.conv.weight");
        dec.up2.conv_b = ctx->get_w(p + ".up_conv2.0.conv.bias");
        dec.up2.in_w = ctx->get_w(p + ".up_conv2.1.weight");
        dec.up2.in_b = ctx->get_w(p + ".up_conv2.1.bias");
        dec.up2.prelu_w = ctx->get_w(p + ".up_conv2.2.weight");
        if (!dec.up1.conv_w || !dec.up2.conv_w) return false;
        if (!is_phase) {
            dec.out1_w = ctx->get_w(p + ".final_conv.weight");
            dec.out1_b = ctx->get_w(p + ".final_conv.bias");
            return dec.out1_w && dec.out1_b;
        } else {
            dec.out1_w = ctx->get_w(p + ".phase_conv_r.weight");
            dec.out1_b = ctx->get_w(p + ".phase_conv_r.bias");
            dec.out2_w = ctx->get_w(p + ".phase_conv_i.weight");
            dec.out2_b = ctx->get_w(p + ".phase_conv_i.bias");
            return dec.out1_w && dec.out1_b && dec.out2_w && dec.out2_b;
        }
    };

    if (!bind_dec("mask_decoder", ctx->mag_dec, false)) return -1;
    if (!bind_dec("phase_decoder", ctx->phase_dec, true)) return -1;

    ctx->finalized = true;
    return 0;
}

int reuse_forward(
    void* handle,
    const float* mag_ptr,
    const float* pha_ptr,
    float* out_mag_ptr,
    float* out_pha_ptr,
    int B, int F, int T
) {
    if (!handle || !mag_ptr || !pha_ptr || !out_mag_ptr || !out_pha_ptr) return -1;
    auto* ctx = static_cast<ReUseContext*>(handle);
    if (!ctx->finalized) {
        ctx->set_error("reuse_finalize() must be called before reuse_forward()");
        return -1;
    }

    const int C = ctx->hid;
    const int Di = ctx->d_inner;
    const int R = ctx->dt_rank;
    const int S = ctx->d_state;
    const int Tp = T + 2;
    const int Fp = F + 2;
    const int Te = (Tp - 1) / 4 + 1;
    const int Fe = (Fp - 3) / 2 + 1;
    const int Fe2 = 2 * Fe;
    const int Te4 = 4 * Te;
    const size_t io_n = static_cast<size_t>(B) * F * T;
    const size_t enc_hw = static_cast<size_t>(Tp) * Fp;
    const size_t feat_tokens = static_cast<size_t>(B) * Te * Fe;
    const size_t dec_hw = static_cast<size_t>(Te4) * Fe2;

    if (ctx->d_mag_in.ensure(io_n) || ctx->d_pha_in.ensure(io_n) ||
        ctx->d_mag_out.ensure(io_n) || ctx->d_pha_out.ensure(io_n) ||
        ctx->d_pad.ensure(static_cast<size_t>(B) * 2 * enc_hw) ||
        ctx->d_enc1.ensure(static_cast<size_t>(B) * C * enc_hw) ||
        ctx->d_dense_buf.ensure(static_cast<size_t>(B) * 5 * C * enc_hw) ||
        ctx->d_feat.ensure(feat_tokens * C) ||
        ctx->d_seq_a.ensure(feat_tokens * C) ||
        ctx->d_seq_b.ensure(feat_tokens * C) ||
        ctx->d_xz.ensure(feat_tokens * 2 * Di) ||
        ctx->d_xact.ensure(feat_tokens * Di) ||
        ctx->d_xdbl.ensure(feat_tokens * (R + 2 * S)) ||
        ctx->d_dt.ensure(feat_tokens * Di) ||
        ctx->d_ssm_out.ensure(feat_tokens * Di) ||
        ctx->d_mamba_fw.ensure(feat_tokens * C) ||
        ctx->d_mamba_bw.ensure(feat_tokens * C) ||
        ctx->d_mamba_cat.ensure(feat_tokens * 2 * C) ||
        ctx->d_mamba_proj.ensure(feat_tokens * C) ||
        ctx->d_dec_up1.ensure(static_cast<size_t>(B) * C * Te * Fe2) ||
        ctx->d_dec_up1_t.ensure(static_cast<size_t>(B) * C * Te * Fe2) ||
        ctx->d_dec_up2_t.ensure(static_cast<size_t>(B) * C * dec_hw) ||
        ctx->d_dec_up2.ensure(static_cast<size_t>(B) * C * dec_hw) ||
        ctx->d_dec_out1.ensure(static_cast<size_t>(B) * dec_hw) ||
        ctx->d_dec_out2.ensure(static_cast<size_t>(B) * dec_hw)) {
        ctx->set_error("HIP malloc failed for activation workspace");
        return -1;
    }

    // Upload inputs once
    HIP_CHECK_RET(hipMemcpy(ctx->d_mag_in.ptr, mag_ptr, io_n * sizeof(float), hipMemcpyHostToDevice), ctx, -1);
    HIP_CHECK_RET(hipMemcpy(ctx->d_pha_in.ptr, pha_ptr, io_n * sizeof(float), hipMemcpyHostToDevice), ctx, -1);

    // 1. Pad & concat [B, F, T] x 2 -> [B, 2, Tp, Fp]
    int t256 = 256;
    int pad_total = B * Tp * Fp;
    hipLaunchKernelGGL(pad_concat_mag_pha_kernel,
                       dim3((pad_total + t256 - 1) / t256), dim3(t256), 0, 0,
                       ctx->d_mag_in.ptr, ctx->d_pha_in.ptr, ctx->d_pad.ptr, B, F, T);

    // 2. DenseEncoder
    hipLaunchKernelGGL(conv2d_1x1_nchw_kernel,
                       dim3((static_cast<int>(enc_hw) + 255) / 256, C, B), dim3(256), 0, 0,
                       ctx->d_pad.ptr, ctx->enc_conv1.conv_w, ctx->enc_conv1.conv_b,
                       ctx->d_enc1.ptr, B, ctx->input_ch, C, static_cast<int>(enc_hw));
    run_instance_norm_prelu(ctx->d_enc1.ptr, C, 0, ctx->enc_conv1, B, C, static_cast<int>(enc_hw), ctx->eps);

    run_dense_block(ctx, ctx->d_enc1.ptr, ctx->d_enc1.ptr, ctx->enc_dense, B, Tp, Fp);

    int feat_hw = Te * Fe;
    hipLaunchKernelGGL(conv2d_1x3_stride_kernel,
                       dim3((feat_hw + 255) / 256, C, B), dim3(256), 0, 0,
                       ctx->d_enc1.ptr, ctx->enc_conv2.conv_w, ctx->enc_conv2.conv_b,
                       ctx->d_feat.ptr, B, C, C, Tp, Fp, Te, Fe, 4, 2);
    run_instance_norm_prelu(ctx->d_feat.ptr, C, 0, ctx->enc_conv2, B, C, feat_hw, ctx->eps);

    // 3. 30 x TFMambaBlock
    int total_feat = B * C * Te * Fe;
    int g_feat = (total_feat + t256 - 1) / t256;
    hipLaunchKernelGGL(nctf_to_bftc_kernel, dim3(g_feat), dim3(t256), 0, 0,
                       ctx->d_feat.ptr, ctx->d_seq_a.ptr, B, C, Te, Fe);

    for (int i = 0; i < ctx->num_blocks; ++i) {
        // time_mamba on [B*Fe, Te, C] (seq_a -> seq_b)
        run_bi_mamba(ctx, ctx->d_seq_a.ptr, ctx->d_seq_b.ptr, ctx->blocks[i].time, B * Fe, Te);

        // Permute [B*Fe, Te, C] -> [B*Te, Fe, C] (seq_b -> seq_a)
        hipLaunchKernelGGL(bftc_to_btfc_kernel, dim3(g_feat), dim3(t256), 0, 0,
                           ctx->d_seq_b.ptr, ctx->d_seq_a.ptr, B, C, Te, Fe);

        // freq_mamba on [B*Te, Fe, C] (seq_a -> seq_b)
        run_bi_mamba(ctx, ctx->d_seq_a.ptr, ctx->d_seq_b.ptr, ctx->blocks[i].freq, B * Te, Fe);

        // Prepare for next block's time_mamba: if not last, permute back via btfc_to_nctf?
        // Actually reuse d_feat as temp: seq_b [B*Te, Fe, C] -> d_feat [B, C, Te, Fe] -> seq_a [B*Fe, Te, C]
        hipLaunchKernelGGL(btfc_to_nctf_kernel, dim3(g_feat), dim3(t256), 0, 0,
                           ctx->d_seq_b.ptr, ctx->d_feat.ptr, B, C, Te, Fe);
        if (i + 1 < ctx->num_blocks) {
            hipLaunchKernelGGL(nctf_to_bftc_kernel, dim3(g_feat), dim3(t256), 0, 0,
                               ctx->d_feat.ptr, ctx->d_seq_a.ptr, B, C, Te, Fe);
        }
    }

    // 4. MagDecoder
    run_decoder_trunk(ctx, ctx->d_feat.ptr, ctx->mag_dec, B, Te, Fe);
    hipLaunchKernelGGL(conv2d_1x1_nchw_kernel,
                       dim3((static_cast<int>(dec_hw) + 255) / 256, 1, B), dim3(256), 0, 0,
                       ctx->d_dec_up2.ptr, ctx->mag_dec.out1_w, ctx->mag_dec.out1_b,
                       ctx->d_dec_out1.ptr, B, C, 1, static_cast<int>(dec_hw));
    hipLaunchKernelGGL(crop_transpose_mag_kernel,
                       dim3((static_cast<int>(io_n) + 255) / 256), dim3(256), 0, 0,
                       ctx->d_dec_out1.ptr, ctx->d_mag_out.ptr, B, Te4, Fe2, F, T);

    // 5. PhaseDecoder
    run_decoder_trunk(ctx, ctx->d_feat.ptr, ctx->phase_dec, B, Te, Fe);
    hipLaunchKernelGGL(conv2d_1x1_nchw_kernel,
                       dim3((static_cast<int>(dec_hw) + 255) / 256, 1, B), dim3(256), 0, 0,
                       ctx->d_dec_up2.ptr, ctx->phase_dec.out1_w, ctx->phase_dec.out1_b,
                       ctx->d_dec_out1.ptr, B, C, 1, static_cast<int>(dec_hw));
    hipLaunchKernelGGL(conv2d_1x1_nchw_kernel,
                       dim3((static_cast<int>(dec_hw) + 255) / 256, 1, B), dim3(256), 0, 0,
                       ctx->d_dec_up2.ptr, ctx->phase_dec.out2_w, ctx->phase_dec.out2_b,
                       ctx->d_dec_out2.ptr, B, C, 1, static_cast<int>(dec_hw));
    hipLaunchKernelGGL(crop_transpose_atan2_kernel,
                       dim3((static_cast<int>(io_n) + 255) / 256), dim3(256), 0, 0,
                       ctx->d_dec_out1.ptr, ctx->d_dec_out2.ptr, ctx->d_pha_out.ptr,
                       B, Te4, Fe2, F, T);

    // Download outputs once
    HIP_CHECK_RET(hipMemcpy(out_mag_ptr, ctx->d_mag_out.ptr, io_n * sizeof(float), hipMemcpyDeviceToHost), ctx, -1);
    HIP_CHECK_RET(hipMemcpy(out_pha_ptr, ctx->d_pha_out.ptr, io_n * sizeof(float), hipMemcpyDeviceToHost), ctx, -1);
    return 0;
}

void reuse_destroy(void* handle) {
    if (handle) {
        delete static_cast<ReUseContext*>(handle);
    }
}

} // extern "C"
