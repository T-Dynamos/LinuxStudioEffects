#include <stdint.h>
extern "C" void lse_mirror_uyvy(const uint8_t *__restrict in, uint8_t *__restrict out, int32_t pairs) {
    for (int x = 0; x < pairs; ++x) {
        const uint8_t *src = in + (pairs - 1 - x) * 4;
        uint8_t *dst = out + x * 4;
        dst[0] = src[0]; dst[1] = src[3]; dst[2] = src[2]; dst[3] = src[1];
    }
}
