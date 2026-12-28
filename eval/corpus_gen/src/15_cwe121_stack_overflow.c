/* Category: cwe_fixture | CWE-121: Stack-based Buffer Overflow */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t copy_and_sum_unsafe(const uint8_t *src, size_t n) {
    uint8_t buf[32];
    /* Intentional CWE-121 fixture sink when n > sizeof(buf). */
    void *(*volatile raw_copy)(void *, const void *, size_t) = memcpy;
    raw_copy(buf, src, n);
    uint32_t acc = 0;
    size_t bound = (n < sizeof(buf)) ? n : sizeof(buf);
    for (size_t i = 0; i < bound; ++i) {
        acc = acc * 31u + buf[i];
    }
    return acc;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--trigger") == 0) {
        const char *payload = argv[2];
        uint32_t s = copy_and_sum_unsafe((const uint8_t *)payload, strlen(payload));
        printf("cwe121:trigger:%08x\n", s);
        return 0;
    }
    static const uint8_t safe_input[] = "bounded-safe-16";
    uint32_t s = copy_and_sum_unsafe(safe_input, sizeof(safe_input) - 1u);
    printf("15_cwe121_stack_overflow:safe:%08x\n", s);
    return 0;
}
