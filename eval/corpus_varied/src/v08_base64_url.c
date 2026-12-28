// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: encoding */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

static const char B64_ALPHA[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

NOINLINE int base64_encode(const uint8_t *src, size_t len, char *dst, size_t cap) {
    size_t need = ((len + 2u) / 3u) * 4u + 1u;
    if (cap < need) {
        return -1;
    }
    size_t sp = 0, dp = 0;
    while (sp + 3u <= len) {
        uint32_t v = ((uint32_t)src[sp] << 16) | ((uint32_t)src[sp + 1] << 8) | src[sp + 2];
        dst[dp++] = B64_ALPHA[(v >> 18) & 63u];
        dst[dp++] = B64_ALPHA[(v >> 12) & 63u];
        dst[dp++] = B64_ALPHA[(v >> 6) & 63u];
        dst[dp++] = B64_ALPHA[v & 63u];
        sp += 3u;
    }
    size_t rem = len - sp;
    if (rem == 1u) {
        uint32_t v = (uint32_t)src[sp] << 16;
        dst[dp++] = B64_ALPHA[(v >> 18) & 63u];
        dst[dp++] = B64_ALPHA[(v >> 12) & 63u];
        dst[dp++] = '=';
        dst[dp++] = '=';
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)src[sp] << 16) | ((uint32_t)src[sp + 1] << 8);
        dst[dp++] = B64_ALPHA[(v >> 18) & 63u];
        dst[dp++] = B64_ALPHA[(v >> 12) & 63u];
        dst[dp++] = B64_ALPHA[(v >> 6) & 63u];
        dst[dp++] = '=';
    }
    dst[dp] = '\0';
    return (int)dp;
}

NOINLINE int base64_decode(const char *src, size_t len, uint8_t *dst, size_t cap) {
    if ((len & 3u) != 0u) {
        return -1;
    }
    size_t dp = 0;
    for (size_t sp = 0; sp < len; sp += 4u) {
        int a = b64_val(src[sp]);
        int b = b64_val(src[sp + 1]);
        int pad1 = (src[sp + 2] == '=');
        int pad2 = (src[sp + 3] == '=');
        int c = pad1 ? 0 : b64_val(src[sp + 2]);
        int d = pad2 ? 0 : b64_val(src[sp + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0) {
            return -2;
        }
        if ((pad1 || pad2) && sp + 4u != len) {
            return -3;
        }
        if (pad1 && !pad2) {
            return -4;
        }
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
        size_t out_n = pad1 ? 1u : (pad2 ? 2u : 3u);
        if (dp + out_n > cap) {
            return -5;
        }
        dst[dp++] = (uint8_t)((v >> 16) & 0xFFu);
        if (out_n >= 2u) dst[dp++] = (uint8_t)((v >> 8) & 0xFFu);
        if (out_n >= 3u) dst[dp++] = (uint8_t)(v & 0xFFu);
    }
    return (int)dp;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

NOINLINE int url_decode(const char *src, size_t len, char *dst, size_t cap, int plus_space) {
    size_t dp = 0;
    for (size_t sp = 0; sp < len; sp++) {
        char c = src[sp];
        if (c == '%') {
            if (sp + 2u >= len) {
                return -1;
            }
            int hi = hex_val(src[sp + 1]);
            int lo = hex_val(src[sp + 2]);
            if (hi < 0 || lo < 0) {
                return -2;
            }
            c = (char)((hi << 4) | lo);
            sp += 2u;
        } else if (c == '+' && plus_space) {
            c = ' ';
        }
        if (dp + 1u >= cap) {
            return -3;
        }
        dst[dp++] = c;
    }
    if (cap == 0u) {
        return -3;
    }
    dst[dp] = '\0';
    return (int)dp;
}

int main(void) {
    static const char *const words[4] = {"", "f", "fo", "foobar!"};
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        char enc[64];
        uint8_t dec[64];
        size_t n = strlen(words[i]);
        int el = base64_encode((const uint8_t *)words[i], n, enc, sizeof(enc));
        int dl = (el >= 0) ? base64_decode(enc, (size_t)el, dec, sizeof(dec)) : -1;
        if (dl != (int)n || (n > 0 && memcmp(words[i], dec, n) != 0)) {
            ok = 0;
        }
        printf("b64[%d]=%s(%d)\n", i, enc, dl);
    }
    uint8_t tmp[16];
    int e1 = base64_decode("abc", 3, tmp, sizeof(tmp));
    int e2 = base64_decode("ab!d", 4, tmp, sizeof(tmp));
    int e3 = base64_decode("a=bc", 4, tmp, sizeof(tmp));
    char ubuf[64];
    int u0 = url_decode("hello+world%21%2Fok%3d42", 24, ubuf, sizeof(ubuf), 1);
    int u1 = url_decode("bad%2", 5, ubuf + 40, 16, 0);
    int u2 = url_decode("bad%ZZ", 6, ubuf + 40, 16, 0);
    printf("v08_base64_url:ok=%d:err=%d,%d,%d:u=%d:%s:uerr=%d,%d\n",
           ok, e1, e2, e3, u0, ubuf, u1, u2);
    return ok ? 0 : 1;
}
