/* Category: math */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t rotl64(uint64_t x, unsigned int k) {
    k &= 63u;
    return (k == 0u) ? x : ((x << k) | (x >> (64u - k)));
}

static uint64_t int_kernel(uint64_t x) {
    for (unsigned int i = 1u; i <= 16u; ++i) {
        x = rotl64(x ^ (x >> 13), i * 3u);
        x *= 0xBF58476D1CE4E5B9ULL;
        x += (uint64_t)(i * 0x9E3779B9u);
    }
    return x;
}

static uint64_t float_kernel_bits(void) {
    /* Exact binary-dyadic inputs and -ffp-contract=off for cross-opt determinism. */
    double acc = 1.5;
    for (int i = 1; i <= 12; ++i) {
        double step = (double)i * 0.25;
        acc = (acc + step) * 0.5;
        if ((i & 1) == 0) {
            acc += 0.125;
        }
    }
    uint64_t bits = 0;
    memcpy(&bits, &acc, sizeof(bits));
    return bits;
}

int main(void) {
    uint64_t ik = int_kernel(0x0123456789ABCDEFULL);
    uint64_t fb = float_kernel_bits();
    printf("11_math_int_float:%016llx:%016llx\n",
           (unsigned long long)ik, (unsigned long long)fb);
    return 0;
}
