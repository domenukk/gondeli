/* Category: cwe_fixture | CWE-190: Integer Overflow or Wraparound */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t alloc_size_vuln(uint32_t count, uint32_t elem_size) {
    /* Intentional CWE-190 fixture: unchecked 32-bit wraparound multiplication. */
    return count * elem_size + 16u;
}

static uint32_t process_items(uint32_t count, uint32_t elem_size) {
    uint32_t alloc_bytes = alloc_size_vuln(count, elem_size);
    uint32_t acc = alloc_bytes ^ (count << 3) ^ elem_size;
    return acc;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--trigger") == 0) {
        uint32_t count = (uint32_t)strtoul(argv[2], NULL, 0);
        uint32_t elem = (uint32_t)strtoul(argv[3], NULL, 0);
        printf("cwe190:trigger:%u\n", alloc_size_vuln(count, elem));
        return 0;
    }
    printf("16_cwe190_int_overflow:safe:%08x\n", process_items(12u, 24u));
    return 0;
}
