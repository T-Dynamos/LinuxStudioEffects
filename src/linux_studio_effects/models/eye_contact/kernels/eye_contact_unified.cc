#include <aie_api/aie.hpp>
#include <cstdint>

namespace {
constexpr int kTile = 1024;
constexpr int kDim = 32;

inline ::aie::vector<float, 16> bf16_to_f32(::aie::vector<bfloat16, 16> v) {
    ::aie::accum<accfloat, 16> a;
    a.from_vector(v);
    return a.template to_vector<float>();
}

inline ::aie::vector<bfloat16, 16> f32_to_bf16(::aie::vector<float, 16> v) {
    ::aie::accum<accfloat, 16> a;
    a.from_vector(v);
    return a.template to_vector<bfloat16>();
}
}

extern "C" {

void ec_zero_1024f(float *__restrict out) {
    ::aie::vector<float, 16> z = ::aie::zeros<float, 16>();
    for (int i = 0; i < kTile; i += 16) {
        ::aie::store_v(out + i, z);
    }
}

void ec_copy_1024_off(const bfloat16 *__restrict in, bfloat16 *__restrict out, int tile_idx) {
    const bfloat16 *src = in;
    bfloat16 *dst = out + tile_idx * kTile;
    for (int i = 0; i < kTile; i += 32) {
        ::aie::store_v(dst + i, ::aie::load_v<32>(src + i));
    }
}

void ec_copy_1024(const bfloat16 *__restrict in, bfloat16 *__restrict out) {
    ec_copy_1024_off(in, out, 0);
}

void ec_drain_1024_off(const bfloat16 *__restrict in, int tile_idx, bfloat16 *__restrict out) {
    const bfloat16 *src = in + tile_idx * kTile;
    bfloat16 *dst = out;
    for (int i = 0; i < kTile; i += 32) {
        ::aie::store_v(dst + i, ::aie::load_v<32>(src + i));
    }
}

void ec_pack_a_32x32(const bfloat16 *__restrict in, bfloat16 *__restrict out) {
    const bfloat16 *__restrict s = in;
    bfloat16 *__restrict d = out;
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

void ec_bias_act_unpack_32x32(
    const float *__restrict acc,
    const bfloat16 *__restrict bias_buf,
    bfloat16 *__restrict out,
    int n_off,
    int act_mode,
    int has_bias
) {
    ::aie::vector<float, 16> vzero = ::aie::zeros<float, 16>();
    alignas(64) float b_arr[32];
    if (has_bias) {
        const bfloat16 *__restrict bptr = bias_buf + n_off;
        ::aie::store_v(b_arr, bf16_to_f32(::aie::load_v<16>(bptr)));
        ::aie::store_v(b_arr + 16, bf16_to_f32(::aie::load_v<16>(bptr + 16)));
    } else {
        ::aie::store_v(b_arr, vzero);
        ::aie::store_v(b_arr + 16, vzero);
    }

    uint32_t *__restrict dst32 = reinterpret_cast<uint32_t *>(out);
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
            }
            ::aie::vector<bfloat16, 16> vout = f32_to_bf16(x);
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

void ec_dw3x3_strip(
    const bfloat16 *__restrict ibuf,
    const bfloat16 *__restrict wb,
    bfloat16 *__restrict obuf,
    int h_in,
    int w_in,
    int out_w,
    int out_h,
    int stride_r,
    int ys,
    int oh_count
) {
    const int stride = stride_r & 3;
    const int r_cg = stride_r >> 2;
    const int pad = (stride == 1) ? 1 : 0;
    const bfloat16 *wb_r = wb + r_cg * 160;
    const int iy0 = (ys * stride > pad) ? (ys * stride - pad) : 0;
    const ::aie::vector<float, 16> bias_v = bf16_to_f32(::aie::load_v<16>(wb_r));

    for (int dy = 0; dy < oh_count; ++dy) {
        const int oy = ys + dy;
        if (oy >= out_h) {
            break;
        }
        for (int ox = 0; ox < out_w; ++ox) {
            ::aie::accum<accfloat, 16> acc;
            acc.from_vector(bias_v);
            int tap = 0;
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = oy * stride + ky - pad;
                for (int kx = 0; kx < 3; ++kx) {
                    const int ix = ox * stride + kx - pad;
                    if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
                        const int slot = (iy - iy0) * w_in + ix;
                        const auto x_v = ::aie::load_v<16>(ibuf + slot * 16);
                        const auto w_v = ::aie::load_v<16>(wb_r + (tap + 1) * 16);
                        acc = ::aie::mac(acc, x_v, w_v);
                    }
                    ++tap;
                }
            }
            ::aie::store_v(obuf + (dy * out_w + ox) * 16, acc.template to_vector<bfloat16>());
        }
    }
}

void ec_add_1024(const bfloat16 *__restrict a, const bfloat16 *__restrict b, bfloat16 *__restrict c, int act_mode) {
    const ::aie::vector<float, 16> z16 = ::aie::zeros<float, 16>();
    for (int i = 0; i < kTile; i += 16) {
        auto va = bf16_to_f32(::aie::load_v<16>(a + i));
        auto vb = bf16_to_f32(::aie::load_v<16>(b + i));
        auto vs = ::aie::add(va, vb);
        if (act_mode == 1) {
            vs = ::aie::max(vs, z16);
        }
        ::aie::store_v(c + i, f32_to_bf16(vs));
    }
}

void ec_prelu_1024(
    const bfloat16 *__restrict a,
    const bfloat16 *__restrict slope_buf,
    bfloat16 *__restrict c,
    int c_pad,
    int c_off
) {
    const ::aie::vector<float, 16> z16 = ::aie::zeros<float, 16>();
    for (int i = 0; i < kTile; i += 16) {
        const int px_off = i % c_pad;
        const auto s_v = bf16_to_f32(::aie::load_v<16>(slope_buf + c_off + px_off));
        const auto x_v = bf16_to_f32(::aie::load_v<16>(a + i));
        const ::aie::vector<float, 16> neg_v = ::aie::mul(x_v, s_v).template to_vector<float>();
        const auto mask = ::aie::ge(x_v, z16);
        const auto out_v = ::aie::select(neg_v, x_v, mask);
        ::aie::store_v(c + i, f32_to_bf16(out_v));
    }
}

void ec_maxpool2x2_row(
    const bfloat16 *__restrict ibuf,
    bfloat16 *__restrict obuf,
    int w_in,
    int out_w,
    int out_h,
    int c_pad,
    int oy
) {
    const int out_row_elems = out_w * c_pad;
    const int rows_per_core = (out_row_elems < 1024) ? (1024 / out_row_elems) : 1;
    const int n_chunks = c_pad >> 5;
    for (int dy = 0; dy < rows_per_core; ++dy) {
        const int cur_oy = oy + dy;
        if (cur_oy >= out_h) {
            break;
        }
        const bfloat16 *in_row = ibuf + dy * 2 * w_in * c_pad;
        bfloat16 *out_row = obuf + dy * out_w * c_pad;
        for (int ox = 0; ox < out_w; ++ox) {
            for (int cg = 0; cg < n_chunks; ++cg) {
                const int i00 = (ox * 2 + 0) * c_pad + cg * 32;
                const int i01 = (ox * 2 + 1) * c_pad + cg * 32;
                const int i10 = (w_in + ox * 2 + 0) * c_pad + cg * 32;
                const int i11 = (w_in + ox * 2 + 1) * c_pad + cg * 32;
                auto v = ::aie::max(::aie::load_v<32>(in_row + i00), ::aie::load_v<32>(in_row + i01));
                v = ::aie::max(v, ::aie::load_v<32>(in_row + i10));
                v = ::aie::max(v, ::aie::load_v<32>(in_row + i11));
                ::aie::store_v(out_row + ox * c_pad + cg * 32, v);
            }
        }
    }
}

void ec_pad64_to_128(const bfloat16 *__restrict a, bfloat16 *__restrict ob) {
    const ::aie::vector<bfloat16, 32> z32 = ::aie::zeros<bfloat16, 32>();
    // a has 16 pixels x 64 ch (1024 bf16). Write 16 pixels x 128 ch into ob[0..2047].
    for (int p = 0; p < 16; ++p) {
        ::aie::store_v(ob + p * 128 + 0, ::aie::load_v<32>(a + p * 64 + 0));
        ::aie::store_v(ob + p * 128 + 32, ::aie::load_v<32>(a + p * 64 + 32));
        ::aie::store_v(ob + p * 128 + 64, z32);
        ::aie::store_v(ob + p * 128 + 96, z32);
    }
}

// Unified im2col for:
//   mode == 0: 3ch RGB kernel (k_size=3 or 5, stride=2, pad=SAME_TFLITE) -> writes n_k_tiles * 1024 to obuf
//   mode == 1: 2x2 VALID conv (stride=1 or 2) -> writes 1024 to obuf
void ec_im2col_op(
    int mode,
    const bfloat16 *__restrict ibuf,
    bfloat16 *__restrict obuf,
    int h_in,
    int w_in,
    int out_w,
    int out_h,
    int stride,
    int k_size,
    int mt_idx,
    int ky,
    int kx
) {
    if (mode == 0) {
        const int mt_base = mt_idx & ~3;
        const int oy_blk = (mt_base * 32) / out_w;
        const int pad_t = (k_size == 5) ? 1 : 0;
        const int iy0 = (oy_blk * stride > pad_t) ? (oy_blk * stride - pad_t) : 0;
        const int k_pad = (k_size == 5) ? 96 : 32;
        for (int p = 0; p < 32; ++p) {
            const int idx = mt_idx * 32 + p;
            const int oy = idx / out_w;
            const int ox = idx - oy * out_w;
            int col = 0;
            for (int r = 0; r < k_size; ++r) {
                const int iy = oy * stride + r - pad_t;
                for (int s = 0; s < k_size; ++s) {
                    const int ix = ox * stride + s - pad_t;
                    bfloat16 v0 = bfloat16(0.0f), v1 = bfloat16(0.0f), v2 = bfloat16(0.0f);
                    if (oy < out_h && iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
                        const bfloat16 *src = ibuf + ((iy - iy0) * w_in + ix) * 4;
                        v0 = src[0];
                        v1 = src[1];
                        v2 = src[2];
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        const int c_abs = col + ch;
                        const int chunk = c_abs >> 5;
                        const int c_sub = c_abs & 31;
                        obuf[chunk * 1024 + p * 32 + c_sub] = (ch == 0) ? v0 : ((ch == 1) ? v1 : v2);
                    }
                    col += 3;
                }
            }
            while (col < k_pad) {
                const int chunk = col >> 5;
                const int c_sub = col & 31;
                obuf[chunk * 1024 + p * 32 + c_sub] = bfloat16(0.0f);
                ++col;
            }
        }
        return;
    }

    // mode == 1: 2x2 VALID conv (stride=1 or 2) -> one (ky, kx) tap across 32 px
    const int mt_base = mt_idx & ~3;
    const int oy_blk = (mt_base * 32) / out_w;
    for (int p = 0; p < 32; ++p) {
        const int idx = mt_idx * 32 + p;
        const int oy = idx / out_w;
        const int ox = idx - oy * out_w;
        const int iy = oy * stride + ky;
        const int ix = ox * stride + kx;
        bfloat16 *dst = obuf + p * 32;
        if (oy < out_h && iy < h_in && ix < w_in) {
            const bfloat16 *src = ibuf + ((oy - oy_blk) * w_in + ix) * 32;
            for (int c = 0; c < 32; c += 16) {
                ::aie::store_v(dst + c, ::aie::load_v<16>(src + c));
            }
        } else {
            for (int c = 0; c < 32; c += 16) {
                ::aie::store_v(dst + c, ::aie::zeros<bfloat16, 16>());
            }
        }
    }
}

}  // extern "C"
