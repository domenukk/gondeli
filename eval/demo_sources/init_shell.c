/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Minimal freestanding static Linux /init interactive shell (zero libc deps). */

#include <stddef.h>
#include <stdint.h>

#define AT_FDCWD (-100L)
#define O_RDONLY 0L
#define O_RDWR 2L
#if defined(__aarch64__) || defined(__arm__)
#define O_DIRECTORY 040000L
#else
#define O_DIRECTORY 0200000L
#endif

#define LINUX_REBOOT_MAGIC1 0xfee1deadUL
#define LINUX_REBOOT_MAGIC2 0x28121969UL
#define LINUX_REBOOT_CMD_RESTART 0x01234567UL
#define LINUX_REBOOT_CMD_POWER_OFF 0x4321fedcUL

void init_main(void) __attribute__((noreturn, used));

#if defined(__x86_64__)
#define SYS_read 0L
#define SYS_write 1L
#define SYS_close 3L
#define SYS_exit 60L
#define SYS_uname 63L
#define SYS_sysinfo 99L
#define SYS_sync 162L
#define SYS_mount 165L
#define SYS_reboot 169L
#define SYS_getdents64 217L
#define SYS_openat 257L
#define SYS_dup3 292L

static inline long sc6(long n, long a0, long a1, long a2, long a3, long a4, long a5) {
    long ret;
    register long r10 __asm__("r10") = a3;
    register long r8 __asm__("r8") = a4;
    register long r9 __asm__("r9") = a5;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(n), "D"(a0), "S"(a1), "d"(a2), "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    return ret;
}
__asm__(".text\n.globl _start\n_start:\n xor %rbp, %rbp\n and $-16, %rsp\n call init_main\n");

#elif defined(__aarch64__)
#define SYS_dup3 24L
#define SYS_mount 40L
#define SYS_openat 56L
#define SYS_close 57L
#define SYS_getdents64 61L
#define SYS_read 63L
#define SYS_write 64L
#define SYS_sync 81L
#define SYS_exit 93L
#define SYS_reboot 142L
#define SYS_uname 160L
#define SYS_sysinfo 179L

static inline long sc6(long n, long a0, long a1, long a2, long a3, long a4, long a5) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x2 __asm__("x2") = a2;
    register long x3 __asm__("x3") = a3;
    register long x4 __asm__("x4") = a4;
    register long x5 __asm__("x5") = a5;
    __asm__ volatile("svc #0"
                     : "+r"(x0)
                     : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                     : "memory");
    return x0;
}
__asm__(".text\n.globl _start\n_start:\n mov x29, xzr\n mov x30, xzr\n b init_main\n");

#elif defined(__riscv) && (__riscv_xlen == 64)
#define SYS_dup3 24L
#define SYS_mount 40L
#define SYS_openat 56L
#define SYS_close 57L
#define SYS_getdents64 61L
#define SYS_read 63L
#define SYS_write 64L
#define SYS_sync 81L
#define SYS_exit 93L
#define SYS_reboot 142L
#define SYS_uname 160L
#define SYS_sysinfo 179L

static inline long sc6(long n, long a0, long a1, long a2, long a3, long a4, long a5) {
    register long a7 __asm__("a7") = n;
    register long r0 __asm__("a0") = a0;
    register long r1 __asm__("a1") = a1;
    register long r2 __asm__("a2") = a2;
    register long r3 __asm__("a3") = a3;
    register long r4 __asm__("a4") = a4;
    register long r5 __asm__("a5") = a5;
    __asm__ volatile("ecall"
                     : "+r"(r0)
                     : "r"(a7), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
                     : "memory");
    return r0;
}
__asm__(".text\n.globl _start\n_start:\n li s0, 0\n tail init_main\n");

#elif defined(__arm__)
#define SYS_exit 1L
#define SYS_read 3L
#define SYS_write 4L
#define SYS_close 6L
#define SYS_mount 21L
#define SYS_sync 36L
#define SYS_reboot 88L
#define SYS_sysinfo 116L
#define SYS_uname 122L
#define SYS_getdents64 217L
#define SYS_openat 322L
#define SYS_dup3 358L

static inline long sc6(long n, long a0, long a1, long a2, long a3, long a4, long a5) {
    register long r7 __asm__("r7") = n;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    register long r4 __asm__("r4") = a4;
    register long r5 __asm__("r5") = a5;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
                     : "memory");
    return r0;
}
__asm__(".text\n.globl _start\n_start:\n mov fp, #0\n mov lr, #0\n b init_main\n");
#else
#error "unsupported architecture"
#endif

static inline long sc0(long n) { return sc6(n, 0, 0, 0, 0, 0, 0); }
static inline long sc1(long n, long a0) { return sc6(n, a0, 0, 0, 0, 0, 0); }
static inline long sc3(long n, long a0, long a1, long a2) { return sc6(n, a0, a1, a2, 0, 0, 0); }
static inline long sc4(long n, long a0, long a1, long a2, long a3) { return sc6(n, a0, a1, a2, a3, 0, 0); }
static inline long sc5(long n, long a0, long a1, long a2, long a3, long a4) { return sc6(n, a0, a1, a2, a3, a4, 0); }

void *memset(void *dst, int c, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    while (n--) *p++ = (unsigned char)c;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}

static size_t slen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

static int streq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        a++;
        b++;
    }
    return *a == *b;
}

static void write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        long r = sc3(SYS_write, fd, (long)(uintptr_t)(buf + off), (long)(len - off));
        if (r == -4) continue;
        if (r <= 0) break;
        off += (size_t)r;
    }
}

static void puts_s(const char *s) { write_all(1, s, slen(s)); }

static void put_u64(uint64_t v) {
    char tmp[32];
    size_t i = 0;
    if (v == 0) {
        tmp[i++] = '0';
    } else {
        while (v > 0) {
            uint64_t q = 0;
            uint64_t r = 0;
            for (int bit = 63; bit >= 0; bit--) {
                r = (r << 1) | ((v >> bit) & 1ULL);
                if (r >= 10ULL) {
                    r -= 10ULL;
                    q |= (1ULL << bit);
                }
            }
            tmp[i++] = (char)('0' + r);
            v = q;
        }
    }
    char out[32];
    for (size_t j = 0; j < i; j++) out[j] = tmp[i - 1 - j];
    write_all(1, out, i);
}

struct linux_utsname {
    char sysname[65];
    char nodename[65];
    char release[65];
    char version[65];
    char machine[65];
    char domainname[65];
};

struct linux_sysinfo {
    long uptime;
    unsigned long loads[3];
    unsigned long totalram;
    unsigned long freeram;
    unsigned long sharedram;
    unsigned long bufferram;
    unsigned long totalswap;
    unsigned long freeswap;
    uint16_t procs;
    uint16_t pad;
    unsigned long totalhigh;
    unsigned long freehigh;
    uint32_t mem_unit;
    char _f[32];
};

struct linux_dirent64 {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
};

static void do_power(unsigned long cmd, const char *msg) __attribute__((noreturn));
static void do_power(unsigned long cmd, const char *msg) {
    puts_s(msg);
    (void)sc0(SYS_sync);
    (void)sc4(SYS_reboot, (long)LINUX_REBOOT_MAGIC1, (long)LINUX_REBOOT_MAGIC2, (long)cmd, 0);
    (void)sc1(SYS_exit, 0);
    for (;;) {}
}

static void cmd_uname(int all) {
    struct linux_utsname u;
    memset(&u, 0, sizeof(u));
    if (sc1(SYS_uname, (long)(uintptr_t)&u) < 0) {
        puts_s("uname: failed\n");
        return;
    }
    puts_s(u.sysname);
    puts_s(" ");
    if (all) {
        puts_s(u.nodename);
        puts_s(" ");
    }
    puts_s(u.release);
    puts_s(" ");
    if (all) {
        puts_s(u.version);
        puts_s(" ");
    }
    puts_s(u.machine);
    puts_s("\n");
}

static void cmd_ls(const char *path) {
    static char dbuf[4096];
    long fd = sc4(SYS_openat, AT_FDCWD, (long)(uintptr_t)path, O_RDONLY | O_DIRECTORY, 0);
    if (fd < 0) {
        puts_s("ls: cannot open ");
        puts_s(path);
        puts_s("\n");
        return;
    }
    for (;;) {
        long n = sc3(SYS_getdents64, fd, (long)(uintptr_t)dbuf, (long)sizeof(dbuf));
        if (n <= 0) break;
        long pos = 0;
        while (pos < n) {
            struct linux_dirent64 *d = (struct linux_dirent64 *)(void *)(dbuf + pos);
            if (d->d_reclen == 0) break;
            if (!streq(d->d_name, ".") && !streq(d->d_name, "..")) {
                puts_s(d->d_name);
                if (d->d_type == 4) puts_s("/");
                puts_s("\n");
            }
            pos += d->d_reclen;
        }
    }
    (void)sc1(SYS_close, fd);
}

static void cmd_cat(const char *path) {
    static char fbuf[2048];
    long fd = sc4(SYS_openat, AT_FDCWD, (long)(uintptr_t)path, O_RDONLY, 0);
    if (fd < 0) {
        puts_s("cat: cannot open ");
        puts_s(path);
        puts_s("\n");
        return;
    }
    for (;;) {
        long n = sc3(SYS_read, fd, (long)(uintptr_t)fbuf, (long)sizeof(fbuf));
        if (n == -4) continue;
        if (n <= 0) break;
        write_all(1, fbuf, (size_t)n);
    }
    (void)sc1(SYS_close, fd);
}

static void cmd_uptime(void) {
    struct linux_sysinfo si;
    memset(&si, 0, sizeof(si));
    if (sc1(SYS_sysinfo, (long)(uintptr_t)&si) < 0) {
        puts_s("uptime: failed\n");
        return;
    }
    puts_s("up ");
    put_u64(si.uptime < 0 ? 0ULL : (uint64_t)si.uptime);
    puts_s("s, procs=");
    put_u64((uint64_t)si.procs);
    puts_s("\n");
}

static void cmd_mem(void) {
    struct linux_sysinfo si;
    memset(&si, 0, sizeof(si));
    if (sc1(SYS_sysinfo, (long)(uintptr_t)&si) < 0) {
        puts_s("mem: failed\n");
        return;
    }
    uint64_t unit = si.mem_unit ? (uint64_t)si.mem_unit : 1ULL;
    uint64_t total_kb = ((uint64_t)si.totalram * unit) >> 10;
    uint64_t free_kb = ((uint64_t)si.freeram * unit) >> 10;
    puts_s("total_kb=");
    put_u64(total_kb);
    puts_s(" free_kb=");
    put_u64(free_kb);
    puts_s(" unit=");
    put_u64(unit);
    puts_s("\n");
}

static uint64_t parse_u64(const char *s) {
    uint64_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10ULL + (uint64_t)(*s - '0');
        s++;
    }
    return v;
}

static void cmd_fib(const char *arg) {
    uint64_t n = arg ? parse_u64(arg) : 10ULL;
    if (n > 92ULL) n = 92ULL;
    uint64_t a = 0, b = 1;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t c = a + b;
        a = b;
        b = c;
    }
    puts_s("fib(");
    put_u64(n);
    puts_s(")=");
    put_u64(a);
    puts_s("\n");
}

static int read_line(char *buf, size_t cap) {
    size_t len = 0;
    for (;;) {
        char ch = 0;
        long r = sc3(SYS_read, 0, (long)(uintptr_t)&ch, 1);
        if (r == -4) continue;
        if (r <= 0) {
            if (len > 0) {
                buf[len] = '\0';
                return (int)len;
            }
            return -1;
        }
        if (ch == '\r' || ch == '\n') {
            buf[len] = '\0';
            return (int)len;
        }
        if (ch == 0x7f || ch == '\b') {
            if (len > 0) len--;
            continue;
        }
        if (len + 1 < cap) {
            buf[len++] = ch;
        }
    }
}

void init_main(void) {
    (void)sc5(SYS_mount, (long)(uintptr_t)"devtmpfs", (long)(uintptr_t)"/dev", (long)(uintptr_t)"devtmpfs", 0, 0);
    (void)sc5(SYS_mount, (long)(uintptr_t)"proc", (long)(uintptr_t)"/proc", (long)(uintptr_t)"proc", 0, 0);
    (void)sc5(SYS_mount, (long)(uintptr_t)"sysfs", (long)(uintptr_t)"/sys", (long)(uintptr_t)"sysfs", 0, 0);

    long cfd = sc4(SYS_openat, AT_FDCWD, (long)(uintptr_t)"/dev/console", O_RDWR, 0);
    if (cfd >= 0) {
        if (cfd != 0) (void)sc3(SYS_dup3, cfd, 0, 0);
        if (cfd != 1) (void)sc3(SYS_dup3, cfd, 1, 0);
        if (cfd != 2) (void)sc3(SYS_dup3, cfd, 2, 0);
        if (cfd > 2) (void)sc1(SYS_close, cfd);
    }

    puts_s("GONDELI_LINUX_BOOT_OK\n");
    puts_s("Gondeli interactive init shell (type 'help')\n");

    static char line[512];
    static char *argv[32];
    for (;;) {
        puts_s("gondeli# ");
        int n = read_line(line, sizeof(line));
        if (n < 0) {
            do_power(LINUX_REBOOT_CMD_POWER_OFF, "\nEOF; powering off...\n");
        }
        int argc = 0;
        char *p = line;
        while (*p && argc < 32) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            argv[argc++] = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
        }
        if (argc == 0) continue;
        if (streq(argv[0], "help")) {
            puts_s("Commands: help uname ls cat echo uptime mem fib poweroff reboot\n");
        } else if (streq(argv[0], "uname")) {
            cmd_uname(argc > 1 && streq(argv[1], "-a"));
        } else if (streq(argv[0], "ls")) {
            cmd_ls(argc > 1 ? argv[1] : "/");
        } else if (streq(argv[0], "cat")) {
            if (argc < 2) puts_s("usage: cat <path>\n");
            else cmd_cat(argv[1]);
        } else if (streq(argv[0], "echo")) {
            for (int i = 1; i < argc; i++) {
                if (i > 1) puts_s(" ");
                puts_s(argv[i]);
            }
            puts_s("\n");
        } else if (streq(argv[0], "uptime")) {
            cmd_uptime();
        } else if (streq(argv[0], "mem")) {
            cmd_mem();
        } else if (streq(argv[0], "fib")) {
            cmd_fib(argc > 1 ? argv[1] : "10");
        } else if (streq(argv[0], "poweroff") || streq(argv[0], "exit")) {
            do_power(LINUX_REBOOT_CMD_POWER_OFF, "Powering off...\n");
        } else if (streq(argv[0], "reboot")) {
            do_power(LINUX_REBOOT_CMD_RESTART, "Rebooting...\n");
        } else {
            puts_s("unknown command: ");
            puts_s(argv[0]);
            puts_s("\n");
        }
    }
}
