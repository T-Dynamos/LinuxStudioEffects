#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_dwconv3x3_tile_bf16(
    const bfloat16 *__restrict in_win,
    const bfloat16 *__restrict wb,
    bfloat16 *__restrict out_tile,
    int32_t stride,
    int32_t relu6
) {
    // in_win: (3, 18, 16), wb: (10, 16) [row 0 = bias, rows 1..9 = 3x3], out_tile: (8, 16)
    ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(wb + 0 * 16);
    ::aie::vector<bfloat16, 16> w00 = ::aie::load_v<16>(wb + 1 * 16);
    ::aie::vector<bfloat16, 16> w01 = ::aie::load_v<16>(wb + 2 * 16);
    ::aie::vector<bfloat16, 16> w02 = ::aie::load_v<16>(wb + 3 * 16);
    ::aie::vector<bfloat16, 16> w10 = ::aie::load_v<16>(wb + 4 * 16);
    ::aie::vector<bfloat16, 16> w11 = ::aie::load_v<16>(wb + 5 * 16);
    ::aie::vector<bfloat16, 16> w12 = ::aie::load_v<16>(wb + 6 * 16);
    ::aie::vector<bfloat16, 16> w20 = ::aie::load_v<16>(wb + 7 * 16);
    ::aie::vector<bfloat16, 16> w21 = ::aie::load_v<16>(wb + 8 * 16);
    ::aie::vector<bfloat16, 16> w22 = ::aie::load_v<16>(wb + 9 * 16);
    const bfloat16 *r0 = in_win;
    const bfloat16 *r1 = in_win + 18 * 16;
    const bfloat16 *r2 = in_win + 36 * 16;
    ::aie::vector<bfloat16, 16> vzero = ::aie::broadcast<bfloat16, 16>((bfloat16)0.0f);
    ::aie::vector<bfloat16, 16> vsix = ::aie::broadcast<bfloat16, 16>((bfloat16)6.0f);
    for (int x = 0; x < 8; ++x) {
        int ix = x * stride;
        ::aie::accum<accfloat, 16> acc;
        acc.from_vector(vb);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 0) * 16), w00);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 1) * 16), w01);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r0 + (ix + 2) * 16), w02);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 0) * 16), w10);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 1) * 16), w11);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r1 + (ix + 2) * 16), w12);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 0) * 16), w20);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 1) * 16), w21);
        acc = ::aie::mac(acc, ::aie::load_v<16>(r2 + (ix + 2) * 16), w22);
        ::aie::vector<bfloat16, 16> vo = acc.template to_vector<bfloat16>();
        if (relu6) {
            vo = ::aie::max(vo, vzero);
            vo = ::aie::min(vo, vsix);
        }
        ::aie::store_v(out_tile + x * 16, vo);
    }
}
