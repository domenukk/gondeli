/* Category: func_ptrs */
#include <stdint.h>
#include <stdio.h>

typedef uint32_t (*binop_fn)(uint32_t, uint32_t);

struct OpsVtable {
    binop_fn combine;
    uint32_t seed;
};

static uint32_t op_add(uint32_t a, uint32_t b) { return a + b; }
static uint32_t op_sub(uint32_t a, uint32_t b) { return a - b; }
static uint32_t op_xor(uint32_t a, uint32_t b) { return a ^ b; }
static uint32_t op_mix(uint32_t a, uint32_t b) { return (a * 13u) ^ (b + 7u); }

static uint32_t fold(const uint32_t *vals, int n, const struct OpsVtable *vt) {
    uint32_t acc = vt->seed;
    for (int i = 0; i < n; ++i) {
        acc = vt->combine(acc, vals[i]);
    }
    return acc;
}

int main(void) {
    static const struct OpsVtable table[4] = {
        {op_add, 1u},
        {op_sub, 1000u},
        {op_xor, 0x55AAu},
        {op_mix, 0x13u},
    };
    uint32_t vals[8] = {3u, 11u, 19u, 29u, 43u, 59u, 71u, 83u};
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        out = (out * 257u) ^ fold(vals, 8, &table[i]);
    }
    printf("08_func_ptrs:%08x\n", out);
    return 0;
}
