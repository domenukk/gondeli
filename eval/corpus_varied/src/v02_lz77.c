// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: compression */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

#define LZ_WINDOW 64u
#define LZ_MIN_MATCH 3u
#define LZ_MAX_MATCH 18u

NOINLINE size_t lz77_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    size_t sp = 0;
    size_t dp = 0;
    while (sp < src_len) {
        size_t best_len = 0;
        size_t best_dist = 0;
        size_t max_dist = sp < LZ_WINDOW ? sp : LZ_WINDOW;
        size_t max_len = src_len - sp;
        if (max_len > LZ_MAX_MATCH) {
            max_len = LZ_MAX_MATCH;
        }
        for (size_t dist = 1; dist <= max_dist; dist++) {
            size_t mlen = 0;
            while (mlen < max_len && src[sp - dist + mlen] == src[sp + mlen]) {
                mlen++;
            }
            if (mlen > best_len) {
                best_len = mlen;
                best_dist = dist;
                if (best_len == max_len) {
                    break;
                }
            }
        }
        if (best_len >= LZ_MIN_MATCH) {
            if (dp + 2 > dst_cap) {
                return 0;
            }
            dst[dp++] = (uint8_t)best_len;
            dst[dp++] = (uint8_t)best_dist;
            sp += best_len;
        } else {
            if (dp + 2 > dst_cap) {
                return 0;
            }
            dst[dp++] = 0u;
            dst[dp++] = src[sp++];
        }
    }
    return dp;
}

NOINLINE size_t lz77_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    size_t sp = 0;
    size_t dp = 0;
    if ((src_len & 1u) != 0u) {
        return (size_t)-1;
    }
    while (sp + 1 < src_len) {
        uint8_t tag = src[sp++];
        uint8_t arg = src[sp++];
        if (tag == 0u) {
            if (dp >= dst_cap) {
                return (size_t)-1;
            }
            dst[dp++] = arg;
        } else {
            size_t dist = (size_t)arg;
            size_t mlen = (size_t)tag;
            if (dist == 0u || dist > dp || dp + mlen > dst_cap) {
                return (size_t)-1;
            }
            for (size_t i = 0; i < mlen; i++) {
                dst[dp] = dst[dp - dist];
                dp++;
            }
        }
    }
    return dp;
}

static uint32_t cksum32(const uint8_t *p, size_t n) {
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0; i < n; i++) {
        a = (a + p[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

int main(void) {
    uint8_t inputs[3][160];
    size_t lens[3] = {120, 144, 96};

    for (size_t i = 0; i < lens[0]; i++) {
        static const char pat[] = "ABRACADABRA_TEST_PATTERN_";
        inputs[0][i] = (uint8_t)pat[i % (sizeof(pat) - 1)];
    }
    for (size_t i = 0; i < lens[1]; i++) {
        inputs[1][i] = (uint8_t)((i < 48) ? ('A' + (i / 6)) : ('a' + ((i * 3u) & 7u)));
    }
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < lens[2]; i++) {
        rng = rng * 1664525u + 1013904223u;
        inputs[2][i] = (uint8_t)((rng >> 24) & 0x3Fu);
    }

    uint32_t agg = 0;
    int all_ok = 1;
    for (int k = 0; k < 3; k++) {
        uint8_t comp[512];
        uint8_t out[256];
        size_t clen = lz77_compress(inputs[k], lens[k], comp, sizeof(comp));
        size_t dlen = lz77_decompress(comp, clen, out, sizeof(out));
        int ok = (clen > 0 && dlen == lens[k] && memcmp(inputs[k], out, lens[k]) == 0);
        if (!ok) {
            all_ok = 0;
        }
        uint32_t h = cksum32(comp, clen);
        agg = (agg * 131u) ^ h ^ (uint32_t)clen;
        printf("c%d:%zu->%zu:%d:%08x\n", k, lens[k], clen, ok, h);
    }
    static const uint8_t bad[4] = {0u, 0x41u, 4u, 9u};
    uint8_t tmp[16];
    size_t bad_rc = lz77_decompress(bad, sizeof(bad), tmp, sizeof(tmp));
    printf("v02_lz77:ok=%d:bad=%d:%08x\n", all_ok, bad_rc == (size_t)-1 ? 1 : 0, agg);
    return all_ok ? 0 : 1;
}
