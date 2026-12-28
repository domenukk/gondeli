/* Category: obfuscation_cff */
#include <stdint.h>
#include <stdio.h>

static uint32_t reference_fn(uint32_t x, uint32_t y) {
    uint32_t acc = x ^ 0xA5A5A5A5u;
    for (uint32_t i = 0; i < (y & 15u) + 3u; ++i) {
        if ((acc & 1u) != 0u) {
            acc = (acc >> 1) ^ 0xEDB88320u;
        } else {
            acc = (acc * 3u) + i + 1u;
        }
    }
    return acc ^ y;
}

/* Control-flow-flattened equivalent of reference_fn. */
static uint32_t flattened_fn(uint32_t x, uint32_t y) {
    uint32_t acc = 0;
    uint32_t i = 0;
    uint32_t limit = 0;
    uint32_t state = 0x10u;
    while (state != 0xFFu) {
        switch (state) {
            case 0x10u:
                acc = x ^ 0xA5A5A5A5u;
                i = 0u;
                limit = (y & 15u) + 3u;
                state = 0x20u;
                break;
            case 0x20u:
                state = (i < limit) ? 0x30u : 0x60u;
                break;
            case 0x30u:
                state = ((acc & 1u) != 0u) ? 0x40u : 0x45u;
                break;
            case 0x40u:
                acc = (acc >> 1) ^ 0xEDB88320u;
                state = 0x50u;
                break;
            case 0x45u:
                acc = (acc * 3u) + i + 1u;
                state = 0x50u;
                break;
            case 0x50u:
                ++i;
                state = 0x20u;
                break;
            case 0x60u:
                acc ^= y;
                state = 0xFFu;
                break;
            default:
                return 0u;
        }
    }
    return acc;
}

int main(void) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 64u; ++i) {
        uint32_t r = reference_fn(i * 19u + 7u, i * 5u + 1u);
        uint32_t f = flattened_fn(i * 19u + 7u, i * 5u + 1u);
        if (r != f) {
            printf("MISMATCH:%u:%08x:%08x\n", i, r, f);
            return 1;
        }
        sum ^= f + i;
    }
    printf("13_cff_obfuscated:%08x\n", sum);
    return 0;
}
