/* Category: loops */
#include <stdint.h>
#include <stdio.h>

static uint32_t matrix_checksum(uint32_t n) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < n; ++r) {
        uint32_t c = 0;
        while (c < n) {
            if (((r + c) % 7u) == 0u) {
                ++c;
                continue;
            }
            if (r * c > 400u) {
                break;
            }
            total = (total * 33u) ^ (r * 31u + c * 17u + 1u);
            ++c;
        }
    }
    uint32_t k = n;
    do {
        total += k * k;
        k >>= 1;
    } while (k > 0u);
    return total;
}

int main(void) {
    uint32_t a = matrix_checksum(16u);
    uint32_t b = matrix_checksum(29u);
    printf("02_loops:%08x:%08x\n", a, b);
    return 0;
}
