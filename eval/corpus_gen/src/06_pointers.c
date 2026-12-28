/* Category: pointers */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

static void swap_i32(int32_t *a, int32_t *b) {
    int32_t tmp = *a;
    *a = *b;
    *b = tmp;
}

static void insertion_sort(int32_t *base, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        int32_t *p = base + i;
        while (p > base && *(p - 1) > *p) {
            swap_i32(p - 1, p);
            --p;
        }
    }
}

static void select_max_ptr(int32_t *base, size_t n, int32_t **out_ptr) {
    int32_t *best = base;
    for (size_t i = 1; i < n; ++i) {
        if (base[i] > *best) {
            best = &base[i];
        }
    }
    *out_ptr = best;
}

int main(void) {
    int32_t data[16] = {42, -7, 19, 0, 88, 13, -100, 5, 5, 27, -3, 64, 11, 9, -22, 31};
    int32_t *mx = NULL;
    select_max_ptr(data, 16, &mx);
    int32_t max_val = *mx;
    insertion_sort(data, 16);
    uint32_t acc = 0;
    for (size_t i = 0; i < 16; ++i) {
        acc = acc * 31u + (uint32_t)data[i];
    }
    printf("06_pointers:%d:%08x\n", max_val, acc);
    return 0;
}
