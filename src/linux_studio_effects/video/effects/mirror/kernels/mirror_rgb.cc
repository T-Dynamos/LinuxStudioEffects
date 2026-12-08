#include <stdint.h>
extern "C" void lse_mirror_rgb(const uint8_t *__restrict in, uint8_t *__restrict out, int32_t width) {
    for (int x = 0; x < width; ++x) {
        const uint8_t *src = in + (width - 1 - x) * 3;
        uint8_t *dst = out + x * 3;
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
    }
}
