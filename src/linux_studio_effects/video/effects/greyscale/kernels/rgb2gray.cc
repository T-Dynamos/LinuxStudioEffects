#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_rgb2gray_rgb(const uint8_t *__restrict in, uint8_t *__restrict out, int32_t num_pixels) {
    ::aie::vector<uint8_t, 32> r, g, b;
    ::aie::accum<acc32, 32> rnd;
    rnd.from_vector(::aie::broadcast<int32_t, 32>(128));
    const int steps = num_pixels / 32;
    _Pragma("clang loop unroll(disable)")
    for (int s = 0; s < steps; ++s) {
        const uint8_t *p = in + s * 96;
        for (int k = 0; k < 32; ++k) {
            r[k] = p[k * 3 + 0];
            g[k] = p[k * 3 + 1];
            b[k] = p[k * 3 + 2];
        }
        ::aie::accum<acc32, 32> acc =
            ::aie::mac(::aie::mac(::aie::mac(rnd, r, (int16_t)77), g, (int16_t)150), b, (int16_t)29);
        ::aie::vector<uint8_t, 32> y = acc.template to_vector<uint8_t>(8);
        uint8_t *q = out + s * 96;
        for (int k = 0; k < 32; ++k) {
            uint8_t v = y[k];
            q[k * 3 + 0] = v;
            q[k * 3 + 1] = v;
            q[k * 3 + 2] = v;
        }
    }
    for (int i = steps * 32; i < num_pixels; ++i) {
        int32_t rv = in[i * 3 + 0];
        int32_t gv = in[i * 3 + 1];
        int32_t bv = in[i * 3 + 2];
        uint8_t yv = (uint8_t)((77 * rv + 150 * gv + 29 * bv + 128) >> 8);
        out[i * 3 + 0] = yv;
        out[i * 3 + 1] = yv;
        out[i * 3 + 2] = yv;
    }
}
