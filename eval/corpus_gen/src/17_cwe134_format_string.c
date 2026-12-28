/* Category: cwe_fixture | CWE-134: Externally-Controlled Format String */
#include <stdio.h>
#include <string.h>

static void emit_untrusted(const char *fmt) {
    /* Intentional CWE-134 fixture sink via indirect printf call. */
    int (*volatile raw_printf)(const char *, ...) = printf;
    raw_printf(fmt);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--trigger") == 0) {
        emit_untrusted(argv[2]);
        return 0;
    }
    emit_untrusted("17_cwe134_format_string:safe:ok\n");
    return 0;
}
