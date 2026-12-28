/* Category: switches */
#include <stdint.h>
#include <stdio.h>

static uint32_t dense_switch(uint32_t op, uint32_t v) {
    uint32_t r = v;
    switch (op) {
        case 0: r += 11u; break;
        case 1: r ^= 0x33u; break;
        case 2: r *= 3u; /* fallthrough */
        case 3: r += 5u; break;
        case 4: r = (r << 2) | (r >> 30); break;
        case 5: r -= 19u; break;
        case 6: r ^= 0xA5A5u; break;
        case 7: r += v >> 3; break;
        case 8: r *= 7u; break;
        default: r ^= 0xDEADu; break;
    }
    return r;
}

static uint32_t sparse_switch(uint32_t code) {
    switch (code) {
        case 0x01u: return 10u;
        case 0x10u: return 25u;
        case 0x42u: return 99u;
        case 0x100u: return 404u;
        case 0x7FFu: return 1337u;
        case 0x1234u: return 9001u;
        default: return code & 0xFFu;
    }
}

int main(void) {
    uint32_t acc = 0x12345678u;
    static const uint32_t codes[] = {0x01u, 0x02u, 0x10u, 0x42u, 0x100u, 0x7FFu, 0x1234u, 0x999u};
    for (uint32_t i = 0; i < 40u; ++i) {
        acc = dense_switch(i % 10u, acc + i);
        acc ^= sparse_switch(codes[i % 8u]);
    }
    printf("03_switches:%08x\n", acc);
    return 0;
}
