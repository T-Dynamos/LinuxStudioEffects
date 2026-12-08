#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_add_bf16(
    const bfloat16 *__restrict in_a,
    const bfloat16 *__restrict in_b,
    bfloat16 *__restrict out_y
) {
    for (int i = 0; i < 2048; i += 16) {
        ::aie::vector<bfloat16, 16> va = ::aie::load_v<16>(in_a + i);
        ::aie::vector<bfloat16, 16> vb = ::aie::load_v<16>(in_b + i);
        ::aie::store_v(out_y + i, ::aie::add(va, vb));
    }
}
