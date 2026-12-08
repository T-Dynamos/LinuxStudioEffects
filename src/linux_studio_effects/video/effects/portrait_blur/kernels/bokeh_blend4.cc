#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void lse_bokeh_blend4(
    const uint8_t *__restrict in_a,
    const uint8_t *__restrict in_b,
    uint8_t *__restrict out,
    int32_t num_pixels
) {
    const ::aie::vector<int16_t, 32> c85 = ::aie::broadcast<int16_t, 32>(85);
    const ::aie::vector<int16_t, 32> c170 = ::aie::broadcast<int16_t, 32>(170);
    const ::aie::vector<int16_t, 32> c256 = ::aie::broadcast<int16_t, 32>(256);
    const ::aie::vector<int16_t, 32> c0 = ::aie::broadcast<int16_t, 32>(0);
    const ::aie::vector<int16_t, 32> c3 = ::aie::broadcast<int16_t, 32>(3);
    ::aie::accum<acc32, 32> rnd;
    rnd.from_vector(::aie::broadcast<int32_t, 32>(128));

    const int steps = num_pixels / 32;
    _Pragma("clang loop unroll(disable)")
    for (int s = 0; s < steps; ++s) {
        const uint8_t *__restrict pa = in_a + s * 128;
        const uint8_t *__restrict pb = in_b + s * 288;
        const ::aie::vector<int16_t, 32> r0  = ::aie::unpack(::aie::load_v<32>(pa + 0)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> g0  = ::aie::unpack(::aie::load_v<32>(pa + 32)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> b0  = ::aie::unpack(::aie::load_v<32>(pa + 64)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> coc = ::aie::unpack(::aie::load_v<32>(pa + 96)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> r1  = ::aie::unpack(::aie::load_v<32>(pb + 0)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> g1  = ::aie::unpack(::aie::load_v<32>(pb + 32)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> b1  = ::aie::unpack(::aie::load_v<32>(pb + 64)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> r2  = ::aie::unpack(::aie::load_v<32>(pb + 96)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> g2  = ::aie::unpack(::aie::load_v<32>(pb + 128)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> b2  = ::aie::unpack(::aie::load_v<32>(pb + 160)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> r3  = ::aie::unpack(::aie::load_v<32>(pb + 192)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> g3  = ::aie::unpack(::aie::load_v<32>(pb + 224)).template cast_to<int16_t>();
        const ::aie::vector<int16_t, 32> b3  = ::aie::unpack(::aie::load_v<32>(pb + 256)).template cast_to<int16_t>();

        auto m0 = ::aie::lt(coc, c85);
        auto m2 = ::aie::ge(coc, c170);
        auto m1 = (~m0) & (~m2);

        ::aie::vector<int16_t, 32> d1 = ::aie::sub(coc, c85);
        ::aie::vector<int16_t, 32> d2 = ::aie::sub(coc, c170);

        ::aie::vector<int16_t, 32> t0 = ::aie::mul(coc, c3).template to_vector<int16_t>(0);
        ::aie::vector<int16_t, 32> t1 = ::aie::mul(d1, c3).template to_vector<int16_t>(0);
        ::aie::vector<int16_t, 32> t2 = ::aie::add(
            ::aie::mul(d2, c3).template to_vector<int16_t>(0),
            ::aie::downshift(d2, 6)
        );

        ::aie::vector<int16_t, 32> w0 = ::aie::select(c0, ::aie::sub(c256, t0), m0);
        ::aie::vector<int16_t, 32> w1 = ::aie::select(::aie::select(c0, ::aie::sub(c256, t1), m1), t0, m0);
        ::aie::vector<int16_t, 32> w2 = ::aie::select(::aie::select(c0, ::aie::sub(c256, t2), m2), t1, m1);
        ::aie::vector<int16_t, 32> w3 = ::aie::select(c0, t2, m2);

        ::aie::accum<acc32, 32> ar = ::aie::mac(::aie::mac(::aie::mac(::aie::mac(rnd, r0, w0), r1, w1), r2, w2), r3, w3);
        ::aie::accum<acc32, 32> ag = ::aie::mac(::aie::mac(::aie::mac(::aie::mac(rnd, g0, w0), g1, w1), g2, w2), g3, w3);
        ::aie::accum<acc32, 32> ab = ::aie::mac(::aie::mac(::aie::mac(::aie::mac(rnd, b0, w0), b1, w1), b2, w2), b3, w3);

        ::aie::vector<uint8_t, 32> orv = ar.template to_vector<uint8_t>(8);
        ::aie::vector<uint8_t, 32> ogv = ag.template to_vector<uint8_t>(8);
        ::aie::vector<uint8_t, 32> obv = ab.template to_vector<uint8_t>(8);

        uint8_t *__restrict q = out + s * 96;
        for (int k = 0; k < 32; ++k) {
            q[k * 3 + 0] = orv[k];
            q[k * 3 + 1] = ogv[k];
            q[k * 3 + 2] = obv[k];
        }
    }
}
