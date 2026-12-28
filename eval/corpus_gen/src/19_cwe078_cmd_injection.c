/* Category: cwe_fixture | CWE-078: OS Command Injection */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int sink_exec(const char *cmd) {
    /* Only invoke system() when both --trigger and explicit env opt-in are set. */
    const char *allow = getenv("GNDLI_ALLOW_UNSAFE_SINK");
    if (allow != NULL && strcmp(allow, "1") == 0) {
        return system(cmd);
    }
    printf("cwe078:dry_run:%s\n", cmd);
    return 0;
}

static int run_ping_wrapper(const char *host, int do_exec) {
    char cmd[128];
    /* Intentional CWE-078 fixture: unsanitized interpolation into shell command. */
    snprintf(cmd, sizeof(cmd), "echo host=%s", host);
    if (do_exec) {
        return sink_exec(cmd);
    }
    printf("19_cwe078_cmd_injection:safe:%s\n", cmd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--trigger") == 0) {
        return run_ping_wrapper(argv[2], 1);
    }
    return run_ping_wrapper("localhost", 0);
}
