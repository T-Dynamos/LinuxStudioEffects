#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_bias_act_bf16(
    const bfloat16 *__restrict in_x,
    const bfloat16 *__restrict bias,
    bfloat16 *__restrict out_y,
    int32_t start_b,
    int32_t n_pad,
    int32_t act_mode
) {
    ::aie::vector<bfloat16, 16> vzero = ::aie::broadcast<bfloat16, 16>((bfloat16)0.0f);
    ::aie::vector<bfloat16, 16> vsix = ::aie::broadcast<bfloat16, 16>((bfloat16)6.0f);
    int32_t b = start_b;
    for (int i = 0; i < 2048; i += 16) {
        ::aie::vector<bfloat16, 16> vx = ::aie::load_v<16>(in_x + i);
        ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(bias + b);
        vx = ::aie::add(vx, vb);
        if (act_mode == 1) {
            vx = ::aie::max(vx, vzero);
        } else if (act_mode == 2) {
            vx = ::aie::max(vx, vzero);
            vx = ::aie::min(vx, vsix);
        }
        ::aie::store_v(out_y + i, vx);
        b += 16;
        if (b >= n_pad) b -= n_pad;
    }
}
