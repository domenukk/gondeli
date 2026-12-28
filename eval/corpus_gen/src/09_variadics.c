/* Category: variadics */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t tagged_fold(int count, ...) {
    va_list ap;
    va_start(ap, count);
    uint64_t acc = 0xCAFEBABEULL;
    for (int i = 0; i < count; ++i) {
        int tag = va_arg(ap, int);
        if (tag == 1) {
            uint32_t v = va_arg(ap, uint32_t);
            acc = acc * 31u + v;
        } else if (tag == 2) {
            uint64_t v = va_arg(ap, uint64_t);
            acc ^= v + 0x9E3779B97F4A7C15ULL;
        } else {
            const char *s = va_arg(ap, const char *);
            while (*s != '\0') {
                acc = (acc * 131u) ^ (unsigned char)*s;
                ++s;
            }
        }
    }
    va_end(ap);
    return acc;
}

int main(void) {
    uint64_t r = tagged_fold(
        5,
        1, (uint32_t)42u,
        2, (uint64_t)0x0102030405060708ULL,
        3, "gondeli",
        1, (uint32_t)999u,
        3, "v2"
    );
    printf("09_variadics:%016llx\n", (unsigned long long)r);
    return 0;
}
