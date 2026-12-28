/* Category: cwe_fixture | CWE-416: Use After Free */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Session {
    uint32_t id;
    uint32_t role;
};

static uint32_t handle_session(int trigger_uaf) {
    struct Session *s = (struct Session *)malloc(sizeof(*s));
    if (s == NULL) {
        return 0u;
    }
    s->id = 0x10203040u;
    s->role = 1u;
    uint32_t token = s->id ^ s->role;
    free(s);
    if (trigger_uaf) {
        /* Intentional CWE-416 fixture: dangling read after free. */
        struct Session *volatile dangling = s;
        token ^= dangling->role;
    }
    return token;
}

int main(int argc, char **argv) {
    int trigger = (argc == 2 && strcmp(argv[1], "--trigger") == 0) ? 1 : 0;
    uint32_t tok = handle_session(trigger);
    printf("18_cwe416_uaf_pattern:%s:%08x\n", trigger ? "trigger" : "safe", tok);
    return 0;
}
