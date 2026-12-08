#include <stdint.h>
#include <aie_api/aie.hpp>

// ============================================================================
// 1. Tile Copy & L1 Buffer Utilities
// ============================================================================

extern "C" void modnet_copy_1024_off(
    const bfloat16 *__restrict src,
    bfloat16 *__restrict dst,
    int32_t tile_idx
) {
    bfloat16 *__restrict d = dst + tile_idx * 1024;
    for (int i = 0; i < 1024; i += 32) {
        ::aie::store_v(d + i, ::aie::load_v<32>(src + i));
    }
}

extern "C" void modnet_drain_1024_off(
    const bfloat16 *__restrict src,
    int32_t tile_idx,
    bfloat16 *__restrict dst
) {
    modnet_copy_1024_off(src + tile_idx * 1024, dst, 0);
}

extern "C" void modnet_copy_1024(const bfloat16 *__restrict src, bfloat16 *__restrict dst) {
    modnet_copy_1024_off(src, dst, 0);
}

extern "C" void modnet_ibn_stats_zero(float *__restrict stats_buf);

extern "C" void modnet_zero_1024f(float *__restrict acc) {
    for (int i = 0; i < 1024; i += 256) {
        modnet_ibn_stats_zero(acc + i);
    }
}

// ============================================================================
// 2. MatMul (32x32x32) Pack-A & Fused Bias + Act + Unpack-C
// ============================================================================

extern "C" void modnet_pack_a_32x32(
    const bfloat16 *__restrict in_rm,
    bfloat16 *__restrict out_a
) {
    const bfloat16 *__restrict s = in_rm;
    bfloat16 *__restrict d = out_a;
    for (int rb = 0; rb < 8; ++rb) {
        auto r0 = ::aie::load_v<32>(s + 0);
        auto r1 = ::aie::load_v<32>(s + 32);
        auto r2 = ::aie::load_v<32>(s + 64);
        auto r3 = ::aie::load_v<32>(s + 96);
        auto ab = ::aie::interleave_zip(r0, r1, 8);
        auto cd = ::aie::interleave_zip(r2, r3, 8);
        auto z0 = ::aie::interleave_zip(ab.first, cd.first, 16);
        auto z1 = ::aie::interleave_zip(ab.second, cd.second, 16);
        ::aie::store_v(d + 0, z0.first);
        ::aie::store_v(d + 32, z0.second);
        ::aie::store_v(d + 64, z1.first);
        ::aie::store_v(d + 96, z1.second);
        s += 128;
        d += 128;
    }
}

extern "C" void modnet_bias_act_unpack_32x32(
    const float *__restrict acc,
    const bfloat16 *__restrict bias_all,
    bfloat16 *__restrict out_rm,
    int32_t bias_off,
    int32_t act_mode,
    int32_t has_bias
) {
    ::aie::vector<float, 16> vzero = ::aie::zeros<float, 16>();
    ::aie::vector<float, 16> vsix = ::aie::broadcast<float, 16>(6.0f);

    alignas(64) float b_arr[32];
    if (has_bias) {
        const bfloat16 *__restrict bptr = bias_all + bias_off;
        ::aie::accum<accfloat, 16> ab0, ab1;
        ab0.from_vector(::aie::load_v<16>(bptr));
        ab1.from_vector(::aie::load_v<16>(bptr + 16));
        ::aie::store_v(b_arr, ab0.template to_vector<float>());
        ::aie::store_v(b_arr + 16, ab1.template to_vector<float>());
    } else {
        ::aie::store_v(b_arr, vzero);
        ::aie::store_v(b_arr + 16, vzero);
    }

    uint32_t *__restrict dst32 = reinterpret_cast<uint32_t *>(out_rm);
    for (int cb = 0; cb < 8; ++cb) {
        float b0 = b_arr[cb * 4 + 0];
        float b1 = b_arr[cb * 4 + 1];
        float b2 = b_arr[cb * 4 + 2];
        float b3 = b_arr[cb * 4 + 3];
        alignas(64) float rep[16] = {
            b0, b1, b2, b3, b0, b1, b2, b3,
            b0, b1, b2, b3, b0, b1, b2, b3
        };
        ::aie::vector<float, 16> vb = ::aie::load_v<16>(rep);
        for (int rb = 0; rb < 8; ++rb) {
            int off = rb * 128 + cb * 16;
            ::aie::vector<float, 16> x = ::aie::add(::aie::load_v<16>(acc + off), vb);
            if (act_mode == 1) {
                x = ::aie::max(x, vzero);
            } else if (act_mode == 2) {
                x = ::aie::min(::aie::max(x, vzero), vsix);
            }
            ::aie::accum<accfloat, 16> a;
            a.from_vector(x);
            ::aie::vector<bfloat16, 16> vout = a.template to_vector<bfloat16>();
            ::aie::vector<int32_t, 8> vi = ::aie::vector_cast<int32_t>(vout);
            int base_row = rb * 4;
            dst32[(base_row + 0) * 16 + cb * 2 + 0] = (uint32_t)vi.get(0);
            dst32[(base_row + 0) * 16 + cb * 2 + 1] = (uint32_t)vi.get(1);
            dst32[(base_row + 1) * 16 + cb * 2 + 0] = (uint32_t)vi.get(2);
            dst32[(base_row + 1) * 16 + cb * 2 + 1] = (uint32_t)vi.get(3);
            dst32[(base_row + 2) * 16 + cb * 2 + 0] = (uint32_t)vi.get(4);
            dst32[(base_row + 2) * 16 + cb * 2 + 1] = (uint32_t)vi.get(5);
            dst32[(base_row + 3) * 16 + cb * 2 + 0] = (uint32_t)vi.get(6);
            dst32[(base_row + 3) * 16 + cb * 2 + 1] = (uint32_t)vi.get(7);
        }
    }
}

// ============================================================================
// 3. Depthwise 3x3 p=1 + Bias + ReLU6 (16-ch SIMD NHWC strip)
// ============================================================================

extern "C" void modnet_dw_strip(
    const bfloat16 *__restrict in_buf,
    const bfloat16 *__restrict wb,
    bfloat16 *__restrict out_buf,
    int32_t h_in,
    int32_t w_in,
    int32_t out_w,
    int32_t stride,
    int32_t y_start,
    int32_t oh_count
) {
    int32_t cg_r = stride >> 2;
    stride &= 3;
    int32_t ob_row_off = y_start >> 16;
    int32_t ys = y_start & 0xFFFF;
    int32_t oh_abs = (oh_count < 0) ? -oh_count : oh_count;
    int32_t iy_base = ys * stride - 1;
    if (iy_base < 0) iy_base = 0;

    const bfloat16 *__restrict wb_r = wb + cg_r * 160;
    const bfloat16 *__restrict w_ptr = wb_r + 16;
    ::aie::vector<bfloat16, 16> vb  = ::aie::load_v<16>(wb_r);
    ::aie::vector<bfloat16, 16> vzero = ::aie::zeros<bfloat16, 16>();
    ::aie::vector<bfloat16, 16> vsix  = ::aie::broadcast<bfloat16, 16>((bfloat16)6.0f);

    for (int oy_off = 0; oy_off < oh_abs; ++oy_off) {
        int32_t iy_c = (ys + oy_off) * stride;
        bfloat16 *dst_row = out_buf + (ob_row_off + oy_off) * out_w * 16;

        for (int ox = 0; ox < out_w; ++ox) {
            int32_t ix_c = ox * stride;
            ::aie::accum<accfloat, 16> acc;
            acc.from_vector(vb);
            for (int ky = 0; ky < 3; ++ky) {
                int32_t iy = iy_c + ky - 1;
                if (iy >= 0 && iy < h_in) {
                    const bfloat16 *row = in_buf + (iy - iy_base) * w_in * 16;
                    for (int kx = 0; kx < 3; ++kx) {
                        int32_t ix = ix_c + kx - 1;
                        if (ix >= 0 && ix < w_in) {
                            acc = ::aie::mac(acc, ::aie::load_v<16>(row + ix * 16), ::aie::load_v<16>(w_ptr + (ky * 3 + kx) * 16));
                        }
                    }
                }
            }
            ::aie::vector<bfloat16, 16> vo = ::aie::min(::aie::max(acc.template to_vector<bfloat16>(), vzero), vsix);
            ::aie::store_v(dst_row + ox * 16, vo);
        }
    }
}

// ============================================================================
// 4. IBNorm (2-Pass InstanceNorm2d on second half of channels + ReLU)
// ============================================================================

extern "C" void modnet_ibn_stats_zero(float *__restrict stats_buf) {
    ::aie::vector<float, 16> vz = ::aie::zeros<float, 16>();
    for (int i = 0; i < 256; i += 16) {
        ::aie::store_v(stats_buf + i, vz);
    }
}

extern "C" void modnet_ibn_stats_chunk(
    const bfloat16 *__restrict buf,
    float *__restrict stats_buf,
    int32_t c_pad,
    int32_t valid_elems
) {
    for (int i = 0; i < valid_elems; i += c_pad) {
        for (int c = 0; c < c_pad; c += 16) {
            ::aie::accum<accfloat, 16> ax;
            ax.from_vector(::aie::load_v<16>(buf + i + c));
            ::aie::vector<float, 16> fx = ax.template to_vector<float>();
            ::aie::store_v(stats_buf + c,       ::aie::add(::aie::load_v<16>(stats_buf + c), fx));
            ::aie::store_v(stats_buf + 128 + c, ::aie::add(::aie::load_v<16>(stats_buf + 128 + c), ::aie::mul(fx, fx).template to_vector<float>()));
        }
    }
}

extern "C" void modnet_ibn_stats_pack(const float *__restrict stats_buf, bfloat16 *__restrict out_tile) {
    modnet_copy_1024_off(reinterpret_cast<const bfloat16 *>(stats_buf), out_tile, 0);
}

extern "C" void modnet_ibn_stats_accum_tile(
    const bfloat16 *__restrict tile_in,
    float *__restrict stats_buf
) {
    const float *__restrict src = reinterpret_cast<const float *>(tile_in);
    for (int i = 0; i < 256; i += 16) {
        ::aie::store_v(stats_buf + i, ::aie::add(::aie::load_v<16>(stats_buf + i), ::aie::load_v<16>(src + i)));
    }
}

extern "C" void modnet_ibn_finalize(
    const float *__restrict stats_buf,
    float *__restrict scale_out,
    float *__restrict shift_out,
    int32_t m_total,
    int32_t c_out,
    int32_t c_pad
) {
    float inv_m = ::aie::inv(::aie::broadcast<float, 16>((float)m_total))[0];
    int32_t c_bn = c_out / 2;
    ::aie::vector<float, 16> vinv = ::aie::broadcast<float, 16>(inv_m);
    ::aie::vector<float, 16> veps = ::aie::broadcast<float, 16>(1e-5f);
    ::aie::vector<float, 16> vzero = ::aie::zeros<float, 16>();
    for (int c = 0; c < c_pad; c += 16) {
        ::aie::vector<float, 16> s = ::aie::load_v<16>(stats_buf + c);
        ::aie::vector<float, 16> q = ::aie::load_v<16>(stats_buf + 128 + c);
        ::aie::vector<float, 16> mean = ::aie::mul(s, vinv).template to_vector<float>();
        ::aie::vector<float, 16> ex2  = ::aie::mul(q, vinv).template to_vector<float>();
        ::aie::vector<float, 16> var  = ::aie::max(::aie::sub(ex2, ::aie::mul(mean, mean).template to_vector<float>()), vzero);
        ::aie::vector<float, 16> istd = ::aie::invsqrt(::aie::add(var, veps));
        ::aie::vector<float, 16> sh   = ::aie::neg(::aie::mul(mean, istd).template to_vector<float>());
        ::aie::store_v(scale_out + c, istd);
        ::aie::store_v(shift_out + c, sh);
    }
    for (int c = 0; c < c_bn; ++c) {
        scale_out[c] = 1.0f;
        shift_out[c] = 0.0f;
    }
}

static void modnet_ibn_apply_chunk(
    const bfloat16 *__restrict in_buf,
    const float *__restrict scale_arr,
    const float *__restrict shift_arr,
    bfloat16 *__restrict out_buf,
    int32_t c_pad,
    int32_t valid_elems
) {
    ::aie::vector<float, 16> vzero = ::aie::zeros<float, 16>();
    for (int i = 0; i < valid_elems; i += c_pad) {
        for (int c = 0; c < c_pad; c += 16) {
            ::aie::accum<accfloat, 16> ax;
            ax.from_vector(::aie::load_v<16>(in_buf + i + c));
            ::aie::vector<float, 16> fx = ax.template to_vector<float>();
            ::aie::vector<float, 16> sc = ::aie::load_v<16>(scale_arr + c);
            ::aie::vector<float, 16> sh = ::aie::load_v<16>(shift_arr + c);
            ::aie::vector<float, 16> fy = ::aie::max(::aie::add(::aie::mul(fx, sc).template to_vector<float>(), sh), vzero);
            ::aie::accum<accfloat, 16> ay;
            ay.from_vector(fy);
            ::aie::store_v(out_buf + i + c, ay.template to_vector<bfloat16>());
        }
    }
}

// ============================================================================
// 5. Bilinear Resize (2x Upsample & 2x/4x Downsample, align_corners=False)
// ============================================================================

static void modnet_up2x_strip_16ch(
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_buf,
    int32_t h_in,
    int32_t w_in,
    int32_t y_start,
    int32_t oh_count
) {
    int32_t ow = 2 * w_in;
    int32_t iy_base = (y_start > 0) ? ((y_start - 1) >> 1) : 0;
    ::aie::vector<bfloat16, 16> vw75 = ::aie::broadcast<bfloat16, 16>((bfloat16)0.75f);
    ::aie::vector<bfloat16, 16> vw25 = ::aie::broadcast<bfloat16, 16>((bfloat16)0.25f);
    for (int oy_off = 0; oy_off < oh_count; ++oy_off) {
        int32_t oy = y_start + oy_off;
        int32_t iy0 = (oy > 0) ? ((oy - 1) >> 1) : 0;
        int32_t iy1 = (oy + 1) >> 1;
        if (iy1 >= h_in) iy1 = h_in - 1;
        const bfloat16 *__restrict r0 = in_buf + (iy0 - iy_base) * w_in * 16;
        const bfloat16 *__restrict r1 = in_buf + (iy1 - iy_base) * w_in * 16;
        bfloat16 *__restrict out_row = out_buf + oy_off * ow * 16;
        ::aie::vector<bfloat16, 16> wy0 = (oy & 1) ? vw75 : vw25;
        ::aie::vector<bfloat16, 16> wy1 = (oy & 1) ? vw25 : vw75;
        for (int ox = 0; ox < ow; ++ox) {
            int32_t ix0 = (ox > 0) ? ((ox - 1) >> 1) : 0;
            int32_t ix1 = (ox + 1) >> 1;
            if (ix1 >= w_in) ix1 = w_in - 1;
            ::aie::vector<bfloat16, 16> wx0 = (ox & 1) ? vw75 : vw25;
            ::aie::vector<bfloat16, 16> wx1 = (ox & 1) ? vw25 : vw75;
            ::aie::vector<bfloat16, 16> vt = ::aie::mac(::aie::mul(::aie::load_v<16>(r0 + ix0 * 16), wx0), ::aie::load_v<16>(r0 + ix1 * 16), wx1).template to_vector<bfloat16>();
            ::aie::vector<bfloat16, 16> vb = ::aie::mac(::aie::mul(::aie::load_v<16>(r1 + ix0 * 16), wx0), ::aie::load_v<16>(r1 + ix1 * 16), wx1).template to_vector<bfloat16>();
            ::aie::store_v(out_row + ox * 16, ::aie::mac(::aie::mul(vt, wy0), vb, wy1).template to_vector<bfloat16>());
        }
    }
}

static void modnet_downsample_row_16ch(
    const bfloat16 *__restrict in_buf,
    int32_t r1_off,
    bfloat16 *__restrict out_buf,
    int32_t out_off,
    int32_t out_w,
    int32_t scale
) {
    const bfloat16 *__restrict r0 = in_buf;
    const bfloat16 *__restrict r1 = in_buf + r1_off;
    bfloat16 *__restrict out_row = out_buf + out_off;
    ::aie::vector<bfloat16, 16> v25 = ::aie::broadcast<bfloat16, 16>((bfloat16)0.25f);
    int32_t x_off = (scale == 4) ? 1 : 0;
    for (int ox = 0; ox < out_w; ++ox) {
        int ix0 = ox * scale + x_off;
        int ix1 = ix0 + 1;
        ::aie::vector<bfloat16, 16> s0 = ::aie::add(::aie::load_v<16>(r0 + ix0 * 16), ::aie::load_v<16>(r0 + ix1 * 16));
        ::aie::vector<bfloat16, 16> s1 = ::aie::add(::aie::load_v<16>(r1 + ix0 * 16), ::aie::load_v<16>(r1 + ix1 * 16));
        ::aie::accum<accfloat, 16> acc = ::aie::mul(::aie::add(s0, s1), v25);
        ::aie::store_v(out_row + ox * 16, acc.template to_vector<bfloat16>());
    }
}

// ============================================================================
// 6. NHWC im2col (3x3 s=1/2 p=1 and 5x5 s=1 p=2) -> (32, 32) output tiles
// ============================================================================

// Emits ONE (32, 32) tile for M-tile `mt_idx` (32 output pixels) at filter tap (ky, kx)
static void modnet_im2col_tap_32x32(
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_tile,
    int32_t h_in,
    int32_t w_in,
    int32_t out_w,
    int32_t out_h,
    int32_t stride,
    int32_t pad,
    int32_t iy_shift,
    int32_t iy_base,
    int32_t oy,
    int32_t ox,
    int32_t ky,
    int32_t kx
) {
    ::aie::vector<bfloat16, 32> vzero = ::aie::zeros<bfloat16, 32>();
    int32_t iy_s1 = oy - pad + ky;
    int32_t ix0 = ox - pad + kx;
    if (stride == 1 && oy < out_h && ox + 32 <= out_w && iy_s1 >= 0 && iy_s1 < h_in && ix0 >= 0 && ix0 + 32 <= w_in) {
        const bfloat16 *__restrict sp = in_buf + ((iy_s1 - iy_base) * w_in + ix0) * 32;
        bfloat16 *__restrict dp = out_tile;
        for (int p = 0; p < 32; ++p) {
            ::aie::store_v(dp, ::aie::load_v<32>(sp));
            sp += 32;
            dp += 32;
        }
        return;
    }
    bfloat16 *__restrict dp = out_tile;
    for (int p = 0; p < 32; ++p) {
        ::aie::vector<bfloat16, 32> vout = vzero;
        if (oy < out_h) {
            int32_t iy = oy * stride - pad + ky;
            int32_t ix = ox * stride - pad + kx;
            if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
                vout = ::aie::load_v<32>(in_buf + (((iy - iy_base) >> iy_shift) * w_in + ix) * 32);
            }
            if (++ox == out_w) {
                ox = 0;
                ++oy;
            }
        }
        ::aie::store_v(dp, vout);
        dp += 32;
    }
}

// Fast im2col for 3-channel RGB tensors padded to 16 ch (conv0 s=2, img2x s=2, img4x s=1, img s=1).
// Packs 9x3=27 filter cols + 5 zero cols into ONE (32, 32) tile for M-tile `mt_idx`.
static void modnet_im2col_3ch_32x32(
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_tile,
    int32_t h_in,
    int32_t w_in,
    int32_t out_w,
    int32_t out_h,
    int32_t stride,
    int32_t iy_shift,
    int32_t iy_base,
    int32_t oy,
    int32_t ox,
    int32_t ky_only
) {
    ::aie::vector<bfloat16, 32> vzero = ::aie::zeros<bfloat16, 32>();
    int32_t ky_lo = (ky_only < 0) ? 0 : ky_only;
    int32_t ky_hi = (ky_only < 0) ? 3 : (ky_only + 1);
    for (int p = 0; p < 32; ++p) {
        bfloat16 *dst = out_tile + p * 32;
        if (ky_only <= 0) {
            ::aie::store_v(dst, vzero);
        }
        if (oy < out_h) {
            int32_t iy0 = oy * stride - 1;
            int32_t ix0 = ox * stride - 1;
            for (int ky = ky_lo; ky < ky_hi; ++ky) {
                int32_t iy = iy0 + ky;
                if (iy >= 0 && iy < h_in) {
                    const bfloat16 *row = in_buf + ((iy - iy_base) >> iy_shift) * w_in * 16;
                    for (int kx = 0; kx < 3; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (ix >= 0 && ix < w_in) {
                            const bfloat16 *px = row + ix * 16;
                            int k = ky * 9 + kx * 3;
                            dst[k + 0] = px[0];
                            dst[k + 1] = px[1];
                            dst[k + 2] = px[2];
                        }
                    }
                }
            }
            if (++ox == out_w) {
                ox = 0;
                ++oy;
            }
        }
    }
}

extern "C" void modnet_im2col_op(
    int32_t mode,
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_tile,
    int32_t h_in,
    int32_t w_in,
    int32_t out_w,
    int32_t out_h,
    int32_t stride,
    int32_t pad,
    int32_t mt_idx,
    int32_t ky_off,
    int32_t ky,
    int32_t kx
) {
    int32_t oy_blk = ((mt_idx >> 2) << 7) / out_w;
    int32_t oy = (mt_idx << 5) / out_w;
    int32_t ox = (mt_idx << 5) - oy * out_w;
    int32_t ky_only = (pad == 0) ? -1 : ky_off;
    int32_t k_off = (mode == 4) ? ((ky_only < 0) ? 0 : ky_only) : ky_off;
    int32_t iy_shift = (pad < 0) ? 1 : 0;
    int32_t p_abs = (pad < 0) ? -pad : pad;
    int32_t p_val = (mode == 4) ? 1 : p_abs;
    int32_t iy_base = oy_blk * stride - p_val + k_off;
    if (iy_base < 0) iy_base = iy_shift;
    if (mode == 4) {
        modnet_im2col_3ch_32x32(in_buf, out_tile, h_in, w_in, out_w, out_h, stride, iy_shift, iy_base, oy, ox, ky_only);
    } else {
        modnet_im2col_tap_32x32(in_buf, out_tile, h_in, w_in, out_w, out_h, stride, p_abs, iy_shift, iy_base, oy, ox, ky, kx);
    }
}

// ============================================================================
// 7. Eltwise, Concat, SE Attention (GAP + GEMV + Scale), and Sigmoid
// ============================================================================

extern "C" void modnet_add_1024(
    const bfloat16 *__restrict a,
    const bfloat16 *__restrict b,
    bfloat16 *__restrict out
) {
    for (int i = 0; i < 1024; i += 32) {
        ::aie::store_v(out + i, ::aie::add(::aie::load_v<32>(a + i), ::aie::load_v<32>(b + i)));
    }
}

// Channelwise mul: out[i] = a[i] * scale[(tile_idx * 1024 + i) % c_stride]
extern "C" void modnet_mul_c_1024(
    const bfloat16 *__restrict a,
    const bfloat16 *__restrict scale,
    bfloat16 *__restrict out,
    int32_t c_stride,
    int32_t tile_idx
) {
    int c = (int32_t)(((uint32_t)tile_idx * 1024u) % (uint32_t)c_stride);
    for (int i = 0; i < 1024; i += 32) {
        ::aie::store_v(out + i, ::aie::mul(::aie::load_v<32>(a + i), ::aie::load_v<32>(scale + c)).template to_vector<bfloat16>());
        c += 32;
        if (c >= c_stride) c = 0;
    }
}

// Vectorized Sigmoid via exp2 polynomial + aie::inv (1024 bf16)
static void modnet_sigmoid_1024(
    const bfloat16 *__restrict in_x,
    bfloat16 *__restrict out_y
) {
    const auto vlog2e = ::aie::broadcast<float, 16>(-1.44269504089f);
    const auto vmagic = ::aie::broadcast<float, 16>(12582912.0f);
    const auto vmagic_i = vmagic.template cast_to<int32_t>();
    const auto vone_f = ::aie::broadcast<float, 16>(1.0f);
    const auto v127 = ::aie::broadcast<int32_t, 16>(127);
    const auto vclamp_lo = ::aie::broadcast<float, 16>(-20.0f);
    const auto vclamp_hi = ::aie::broadcast<float, 16>(20.0f);
    for (int i = 0; i < 1024; i += 16) {
        ::aie::accum<accfloat, 16> ax;
        ax.from_vector(::aie::load_v<16>(in_x + i));
        auto x = ::aie::min(::aie::max(ax.template to_vector<float>(), vclamp_lo), vclamp_hi);
        auto t = ::aie::mul(x, vlog2e).template to_vector<float>();
        auto xm = ::aie::add(t, vmagic);
        auto r = ::aie::sub(xm, vmagic);
        auto k = ::aie::sub(xm.template cast_to<int32_t>(), vmagic_i);
        auto f = ::aie::sub(t, r);
        auto p = ::aie::broadcast<float, 16>(0.2402265069f);
        p = ::aie::add(::aie::mul(p, f).template to_vector<float>(), ::aie::broadcast<float, 16>(0.6931471805f));
        p = ::aie::add(::aie::mul(p, f).template to_vector<float>(), vone_f);
        auto pow2k = ::aie::upshift(::aie::add(k, v127), 23).template cast_to<float>();
        auto denom = ::aie::add(vone_f, ::aie::mul(p, pow2k).template to_vector<float>());
        auto sig = ::aie::inv(denom);
        ::aie::accum<accfloat, 16> ay;
        ay.from_vector(sig);
        ::aie::store_v(out_y + i, ay.template to_vector<bfloat16>());
    }
}

// Extract col 0 from a 32-pixel x 32-ch tile into out_buf + px_chunk_idx * 32
extern "C" void modnet_extract_col0_32px(
    const bfloat16 *__restrict in_tile,
    bfloat16 *__restrict out_buf,
    int32_t px_chunk_idx
) {
    bfloat16 *dst = out_buf + px_chunk_idx * 32;
    for (int p = 0; p < 32; ++p) {
        dst[p] = in_tile[p * 32];
    }
}

// SE GlobalAvgPool over M_se rows of 32 channels -> writes row 0 = mean[0..31], rows 1..31 = 0 into (32, 32) tile
static void modnet_se_gap_32ch(
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_tile,
    int32_t m_se
) {
    ::aie::vector<float, 16> s0 = ::aie::zeros<float, 16>();
    ::aie::vector<float, 16> s1 = ::aie::zeros<float, 16>();
    for (int m = 0; m < m_se; ++m) {
        ::aie::accum<accfloat, 16> a0, a1;
        a0.from_vector(::aie::load_v<16>(in_buf + m * 32));
        a1.from_vector(::aie::load_v<16>(in_buf + m * 32 + 16));
        s0 = ::aie::add(s0, a0.template to_vector<float>());
        s1 = ::aie::add(s1, a1.template to_vector<float>());
    }
    ::aie::vector<float, 16> vinv = ::aie::inv(::aie::broadcast<float, 16>((float)m_se));
    ::aie::accum<accfloat, 16> o0, o1;
    o0.from_vector(::aie::mul(s0, vinv).template to_vector<float>());
    o1.from_vector(::aie::mul(s1, vinv).template to_vector<float>());
    ::aie::store_v(out_tile, o0.template to_vector<bfloat16>());
    ::aie::store_v(out_tile + 16, o1.template to_vector<bfloat16>());
    ::aie::vector<bfloat16, 32> vzero = ::aie::zeros<bfloat16, 32>();
    bfloat16 *__restrict zr = out_tile;
    for (int r = 1; r < 32; ++r) {
        zr += 32;
        ::aie::store_v(zr, vzero);
    }
}

// Unified -Oz dispatcher for single-input/single-output stream ops
// (OP_IBN_APPLY=6, OP_UP2X=7, OP_SE_GAP=10, OP_SIGMOID=12, OP_SIGMOID_COL0=13)
extern "C" void modnet_stream_op(
    int32_t mode,
    const bfloat16 *__restrict in_buf,
    bfloat16 *__restrict out_buf,
    const float *__restrict sc,
    const float *__restrict sh,
    int32_t a0,
    int32_t a1,
    int32_t a2,
    int32_t a3
) {
    if (mode == 6) {
        modnet_ibn_apply_chunk(in_buf, sc, sh, out_buf, a1, a0 * 1024);
    } else if (mode == 7) {
        modnet_up2x_strip_16ch(in_buf, out_buf, a0, a1, a2, a3);
    } else if (mode == 8) {
        modnet_downsample_row_16ch(in_buf, a0 * 1024, out_buf, a1 * a2 * 16, a2, a3);
    } else if (mode == 10) {
        modnet_se_gap_32ch(in_buf, out_buf, a0);
    } else {
        modnet_sigmoid_1024(in_buf, out_buf);
    }
}
