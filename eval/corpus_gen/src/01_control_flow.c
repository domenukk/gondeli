/* Category: control_flow */
#include <stdint.h>
#include <stdio.h>

static uint32_t classify(uint32_t x, uint32_t y) {
    uint32_t acc = 0;
    if ((x & 1u) == 0u) {
        if (y > x) {
            acc += (y - x) * 3u;
        } else if (y == x) {
            return x ^ 0x5Au;
        } else {
            acc += (x - y) + 7u;
        }
    } else if (x > 100u && (y % 5u == 0u || (x ^ y) > 50u)) {
        acc += (x >> 1) + (y << 1);
    } else {
        acc += (y != 0u) ? (x / ((y & 7u) + 1u)) : 42u;
    }
    if ((acc & 0xFu) == 0xAu) {
        acc ^= 0x1357u;
    }
    return acc;
}

int main(void) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < 64u; ++i) {
        for (uint32_t j = 0; j < 32u; ++j) {
            sum = sum * 131u + classify(i * 3u, j * 5u);
        }
    }
    printf("01_control_flow:%016llx\n", (unsigned long long)sum);
    return 0;
}
