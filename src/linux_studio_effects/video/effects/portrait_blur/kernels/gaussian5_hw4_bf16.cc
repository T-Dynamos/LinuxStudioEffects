#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_gaussian5_hw4_bf16(
    const bfloat16 *__restrict in_tile,
    bfloat16 *__restrict out_tile,
    int32_t mode,
    int32_t op,
    int32_t in_idx,
    int32_t out_idx,
    int32_t inner_cnt,
    int32_t valid_tail
) {
    // 9-row circular buffer in core L1 (1,152 bytes, 64B-aligned).
    // Modes 0 & 2 use ring[0..2] for strips and ring[3..4] for edge clamp vectors.
    // Mode 1 uses ring[0..4] (5-tap vertical); Mode 3 uses ring[0..8] (9-tap binomial vertical).
    alignas(64) static bfloat16 ring[9][64];

    ::aie::set_rounding(::aie::rounding_mode::conv_even);

    // op: 0 = push input only, 1 = push input + emit output, 2 = emit output only.
    const bool is_horiz = (mode == 0 || mode == 2);
    if (op != 2) {
        const int mod_n = is_horiz ? 3 : ((mode == 3) ? 9 : 5);
        const int slot = in_idx % mod_n;
        bfloat16 *__restrict dst = ring[slot];
        const ::aie::vector<bfloat16, 64> v_in = ::aie::load_v<64>(in_tile);
        ::aie::store_v(dst, v_in);
        if (is_horiz && in_idx == inner_cnt - 1 && valid_tail < 16) {
            const int last_off = (valid_tail - 1) * 4;
            const bfloat16 c0 = dst[last_off + 0];
            const bfloat16 c1 = dst[last_off + 1];
            const bfloat16 c2 = dst[last_off + 2];
            const bfloat16 c3 = dst[last_off + 3];
            for (int p = valid_tail; p < 16; ++p) {
                dst[p * 4 + 0] = c0;
                dst[p * 4 + 1] = c1;
                dst[p * 4 + 2] = c2;
                dst[p * 4 + 3] = c3;
            }
        }
    }

    if (op == 0) {
        return;
    }

    if (mode == 0 || mode == 1) {
        const ::aie::vector<bfloat16, 64> wv0 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.0625f));
        const ::aie::vector<bfloat16, 64> wv1 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.25f));
        const ::aie::vector<bfloat16, 64> wv2 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.375f));

        if (mode == 0) {
            bfloat16 *__restrict p_cur = ring[out_idx % 3];
            const ::aie::vector<bfloat16, 64> v_cur = ::aie::load_v<64>(p_cur);

            ::aie::vector<bfloat16, 64> v_prev;
            if (out_idx == 0) {
                bfloat16 *__restrict pad_prev = ring[3];
                for (int ch = 0; ch < 4; ++ch) {
                    const bfloat16 v0 = p_cur[ch];
                    pad_prev[56 + ch] = v0;
                    pad_prev[60 + ch] = v0;
                }
                v_prev = ::aie::load_v<64>(pad_prev);
            } else {
                v_prev = ::aie::load_v<64>(ring[(out_idx - 1) % 3]);
            }

            ::aie::vector<bfloat16, 64> v_next;
            if (out_idx == inner_cnt - 1) {
                bfloat16 *__restrict pad_next = ring[4];
                const int last_off = (valid_tail - 1) * 4;
                for (int ch = 0; ch < 4; ++ch) {
                    const bfloat16 vlast = p_cur[last_off + ch];
                    pad_next[0 + ch] = vlast;
                    pad_next[4 + ch] = vlast;
                }
                v_next = ::aie::load_v<64>(pad_next);
            } else {
                v_next = ::aie::load_v<64>(ring[(out_idx + 1) % 3]);
            }

            const ::aie::vector<bfloat16, 64> v_m2 = ::aie::shuffle_up_fill(v_cur, v_prev, 8);
            const ::aie::vector<bfloat16, 64> v_m1 = ::aie::shuffle_up_fill(v_cur, v_prev, 4);
            const ::aie::vector<bfloat16, 64> v_p1 = ::aie::shuffle_down_fill(v_cur, v_next, 4);
            const ::aie::vector<bfloat16, 64> v_p2 = ::aie::shuffle_down_fill(v_cur, v_next, 8);

            ::aie::accum<accfloat, 64> acc = ::aie::mul(v_m2, wv0);
            acc = ::aie::mac(acc, v_m1, wv1);
            acc = ::aie::mac(acc, v_cur, wv2);
            acc = ::aie::mac(acc, v_p1, wv1);
            acc = ::aie::mac(acc, v_p2, wv0);
            ::aie::store_v(out_tile, acc.to_vector<bfloat16>());
        } else {
            const int y_m2 = (out_idx >= 2) ? (out_idx - 2) : 0;
            const int y_m1 = (out_idx >= 1) ? (out_idx - 1) : 0;
            const int y_0  = out_idx;
            const int y_p1 = (out_idx + 1 < inner_cnt) ? (out_idx + 1) : (inner_cnt - 1);
            const int y_p2 = (out_idx + 2 < inner_cnt) ? (out_idx + 2) : (inner_cnt - 1);

            ::aie::accum<accfloat, 64> acc = ::aie::mul(::aie::load_v<64>(ring[y_m2 % 5]), wv0);
            acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_m1 % 5]), wv1);
            acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_0  % 5]), wv2);
            acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p1 % 5]), wv1);
            acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p2 % 5]), wv0);
            ::aie::store_v(out_tile, acc.to_vector<bfloat16>());
        }
        return;
    }

    // 2-pass equivalent 9-tap binomial filter: [1, 8, 28, 56, 70, 56, 28, 8, 1] / 256.
    const ::aie::vector<bfloat16, 64> bw0 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.00390625f));
    const ::aie::vector<bfloat16, 64> bw1 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.03125f));
    const ::aie::vector<bfloat16, 64> bw2 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.109375f));
    const ::aie::vector<bfloat16, 64> bw3 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.21875f));
    const ::aie::vector<bfloat16, 64> bw4 = ::aie::broadcast<bfloat16, 64>(bfloat16(0.2734375f));

    if (mode == 2) {
        bfloat16 *__restrict p_cur = ring[out_idx % 3];
        const ::aie::vector<bfloat16, 64> v_cur = ::aie::load_v<64>(p_cur);

        ::aie::vector<bfloat16, 64> v_prev;
        if (out_idx == 0) {
            bfloat16 *__restrict pad_prev = ring[3];
            for (int ch = 0; ch < 4; ++ch) {
                const bfloat16 v0 = p_cur[ch];
                pad_prev[48 + ch] = v0;
                pad_prev[52 + ch] = v0;
                pad_prev[56 + ch] = v0;
                pad_prev[60 + ch] = v0;
            }
            v_prev = ::aie::load_v<64>(pad_prev);
        } else {
            v_prev = ::aie::load_v<64>(ring[(out_idx - 1) % 3]);
        }

        ::aie::vector<bfloat16, 64> v_next;
        if (out_idx == inner_cnt - 1) {
            bfloat16 *__restrict pad_next = ring[4];
            const int last_off = (valid_tail - 1) * 4;
            for (int ch = 0; ch < 4; ++ch) {
                const bfloat16 vlast = p_cur[last_off + ch];
                pad_next[0 + ch]  = vlast;
                pad_next[4 + ch]  = vlast;
                pad_next[8 + ch]  = vlast;
                pad_next[12 + ch] = vlast;
            }
            v_next = ::aie::load_v<64>(pad_next);
        } else {
            v_next = ::aie::load_v<64>(ring[(out_idx + 1) % 3]);
        }

        ::aie::accum<accfloat, 64> acc = ::aie::mul(::aie::shuffle_up_fill(v_cur, v_prev, 16), bw0);
        acc = ::aie::mac(acc, ::aie::shuffle_up_fill(v_cur, v_prev, 12), bw1);
        acc = ::aie::mac(acc, ::aie::shuffle_up_fill(v_cur, v_prev, 8), bw2);
        acc = ::aie::mac(acc, ::aie::shuffle_up_fill(v_cur, v_prev, 4), bw3);
        acc = ::aie::mac(acc, v_cur, bw4);
        acc = ::aie::mac(acc, ::aie::shuffle_down_fill(v_cur, v_next, 4), bw3);
        acc = ::aie::mac(acc, ::aie::shuffle_down_fill(v_cur, v_next, 8), bw2);
        acc = ::aie::mac(acc, ::aie::shuffle_down_fill(v_cur, v_next, 12), bw1);
        acc = ::aie::mac(acc, ::aie::shuffle_down_fill(v_cur, v_next, 16), bw0);
        ::aie::store_v(out_tile, acc.to_vector<bfloat16>());
    } else {
        const int y_m4 = (out_idx >= 4) ? (out_idx - 4) : 0;
        const int y_m3 = (out_idx >= 3) ? (out_idx - 3) : 0;
        const int y_m2 = (out_idx >= 2) ? (out_idx - 2) : 0;
        const int y_m1 = (out_idx >= 1) ? (out_idx - 1) : 0;
        const int y_0  = out_idx;
        const int y_p1 = (out_idx + 1 < inner_cnt) ? (out_idx + 1) : (inner_cnt - 1);
        const int y_p2 = (out_idx + 2 < inner_cnt) ? (out_idx + 2) : (inner_cnt - 1);
        const int y_p3 = (out_idx + 3 < inner_cnt) ? (out_idx + 3) : (inner_cnt - 1);
        const int y_p4 = (out_idx + 4 < inner_cnt) ? (out_idx + 4) : (inner_cnt - 1);

        ::aie::accum<accfloat, 64> acc = ::aie::mul(::aie::load_v<64>(ring[y_m4 % 9]), bw0);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_m3 % 9]), bw1);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_m2 % 9]), bw2);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_m1 % 9]), bw3);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_0  % 9]), bw4);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p1 % 9]), bw3);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p2 % 9]), bw2);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p3 % 9]), bw1);
        acc = ::aie::mac(acc, ::aie::load_v<64>(ring[y_p4 % 9]), bw0);
        ::aie::store_v(out_tile, acc.to_vector<bfloat16>());
    }
}
