#include <stdint.h>
extern "C" void lse_yuyv2gray(uint8_t *__restrict in, uint8_t *__restrict out, int32_t num_pairs) {
    for (int i = 0; i < num_pairs; ++i) {
        out[i * 4 + 0] = in[i * 4 + 0]; out[i * 4 + 1] = 128;
        out[i * 4 + 2] = in[i * 4 + 2]; out[i * 4 + 3] = 128;
    }
}
