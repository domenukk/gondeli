#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Realistic workload benchmark suite for Gondeli vs live QEMU (user-mode, fuzz, hyp, fullsys).

Compiles clean-room C11 workloads with `-O2 -static` against glibc (or `--libc musl` on x86_64)
exercising `malloc`/`free`, `stdio`, recursion, pointer chasing, syscalls, crypto, compression,
parsing, sorting/hashing, IEEE-754 floating point, and B-trees across `x86_64` and `aarch64`.

Every user-mode benchmark is verified bit-for-bit on `(exit_code, stdout)` against live native
(`x86_64`) and live `qemu-<arch>`, and audited for zero RWX host mappings.

Ratio conventions (explicitly labeled in every printed table and JSON object):
  - `gndli_ms / qemu_ms`: wall-time ratio, **lower is better** (`< 1.00x` beats QEMU).
  - `qemu_ms / gndli_ms`: speedup ratio, **higher is better** (`> 1.00x` beats QEMU).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent

C_HDR = "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"

WORKLOAD_SOURCES: dict[str, str] = {
    "json_parse": C_HDR + r"""
typedef enum { JN, JB, JD, JS, JA, JO } JKind;
typedef struct JVal JVal;
typedef struct { char *k; JVal *v; } JPair;
struct JVal { JKind kind; int b; double d; char *s; JVal **items; JPair *pairs; size_t len, cap; };
typedef struct { const char *p; size_t i, n; } Cur;
typedef struct { char *b; size_t n, c; } Buf;
static void bput(Buf *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->c) {
        size_t nc = o->c ? o->c * 2 : 256;
        while (nc < o->n + n + 1) nc *= 2;
        char *nb = (char *)realloc(o->b, nc);
        if (!nb) return;
        o->b = nb; o->c = nc;
    }
    memcpy(o->b + o->n, s, n); o->n += n; o->b[o->n] = '\0';
}
static void skip(Cur *c) {
    while (c->i < c->n && (c->p[c->i]==' '||c->p[c->i]=='\t'||c->p[c->i]=='\n'||c->p[c->i]=='\r')) c->i++;
}
static JVal *jmk(JKind k) { JVal *v = (JVal *)calloc(1, sizeof(JVal)); if (v) v->kind = k; return v; }
static void jfree(JVal *v) {
    if (!v) return;
    if (v->kind == JS) free(v->s);
    else if (v->kind == JA) { for (size_t i = 0; i < v->len; ++i) jfree(v->items[i]); free(v->items); }
    else if (v->kind == JO) { for (size_t i = 0; i < v->len; ++i) { free(v->pairs[i].k); jfree(v->pairs[i].v); } free(v->pairs); }
    free(v);
}
static char *parse_str(Cur *c) {
    if (c->i >= c->n || c->p[c->i++] != '"') return NULL;
    Buf o = {0};
    while (c->i < c->n) {
        char ch = c->p[c->i++];
        if (ch == '"') return o.b ? o.b : (char *)calloc(1, 1);
        if (ch == '\\' && c->i < c->n) { char e = c->p[c->i++]; ch = e=='n'?'\n':e=='t'?'\t':e=='r'?'\r':e; }
        bput(&o, &ch, 1);
    }
    free(o.b); return NULL;
}
static JVal *parse_val(Cur *c, int depth) {
    if (depth > 32) return NULL;
    skip(c); if (c->i >= c->n) return NULL;
    char ch = c->p[c->i];
    if (ch == '"') { char *s = parse_str(c); if (!s) return NULL; JVal *v = jmk(JS); v->s = s; return v; }
    if (ch == '[') {
        c->i++; JVal *v = jmk(JA); skip(c);
        if (c->i < c->n && c->p[c->i] == ']') { c->i++; return v; }
        while (c->i < c->n) {
            JVal *it = parse_val(c, depth + 1); if (!it) break;
            if (v->len == v->cap) { v->cap = v->cap ? v->cap * 2 : 4; v->items = (JVal **)realloc(v->items, v->cap * sizeof(JVal *)); }
            v->items[v->len++] = it; skip(c);
            if (c->i < c->n && c->p[c->i] == ',') { c->i++; continue; }
            if (c->i < c->n && c->p[c->i] == ']') { c->i++; return v; }
            break;
        }
        jfree(v); return NULL;
    }
    if (ch == '{') {
        c->i++; JVal *v = jmk(JO); skip(c);
        if (c->i < c->n && c->p[c->i] == '}') { c->i++; return v; }
        while (c->i < c->n) {
            skip(c); char *k = parse_str(c); if (!k) break;
            skip(c); if (c->i >= c->n || c->p[c->i++] != ':') { free(k); break; }
            JVal *it = parse_val(c, depth + 1); if (!it) { free(k); break; }
            if (v->len == v->cap) { v->cap = v->cap ? v->cap * 2 : 4; v->pairs = (JPair *)realloc(v->pairs, v->cap * sizeof(JPair)); }
            v->pairs[v->len++] = (JPair){ k, it }; skip(c);
            if (c->i < c->n && c->p[c->i] == ',') { c->i++; continue; }
            if (c->i < c->n && c->p[c->i] == '}') { c->i++; return v; }
            break;
        }
        jfree(v); return NULL;
    }
    if (c->i + 4 <= c->n && !memcmp(c->p + c->i, "true", 4)) { c->i += 4; JVal *v = jmk(JB); v->b = 1; return v; }
    if (c->i + 5 <= c->n && !memcmp(c->p + c->i, "false", 5)) { c->i += 5; return jmk(JB); }
    if (c->i + 4 <= c->n && !memcmp(c->p + c->i, "null", 4)) { c->i += 4; return jmk(JN); }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        int neg = (ch == '-'); if (neg) c->i++;
        if (c->i >= c->n || c->p[c->i] < '0' || c->p[c->i] > '9') return NULL;
        int64_t iv = 0; while (c->i < c->n && c->p[c->i] >= '0' && c->p[c->i] <= '9') iv = iv * 10 + (c->p[c->i++] - '0');
        double dv = (double)iv;
        if (c->i < c->n && c->p[c->i] == '.') {
            c->i++; double f = 0.1;
            while (c->i < c->n && c->p[c->i] >= '0' && c->p[c->i] <= '9') { dv += (c->p[c->i++] - '0') * f; f *= 0.1; }
        }
        JVal *v = jmk(JD); v->d = neg ? -dv : dv; return v;
    }
    return NULL;
}
static void jser(const JVal *v, Buf *o) {
    char tmp[64];
    if (v->kind == JN) bput(o, "null", 4);
    else if (v->kind == JB) bput(o, v->b ? "true" : "false", v->b ? 4 : 5);
    else if (v->kind == JD) { int n = snprintf(tmp, sizeof(tmp), "%.4f", v->d); if (n > 0) bput(o, tmp, (size_t)n); }
    else if (v->kind == JS) { bput(o, "\"", 1); bput(o, v->s, strlen(v->s)); bput(o, "\"", 1); }
    else if (v->kind == JA) {
        bput(o, "[", 1); for (size_t i = 0; i < v->len; ++i) { if (i) bput(o, ",", 1); jser(v->items[i], o); } bput(o, "]", 1);
    } else {
        bput(o, "{", 1);
        for (size_t i = 0; i < v->len; ++i) {
            if (i) bput(o, ",", 1);
            bput(o, "\"", 1); bput(o, v->pairs[i].k, strlen(v->pairs[i].k)); bput(o, "\":", 2); jser(v->pairs[i].v, o);
        }
        bput(o, "}", 1);
    }
}
static uint64_t fnv(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
__attribute__((noinline, used)) uint64_t gndli_fuzz_target(const uint8_t *data, size_t len) {
    if (!data || len == 0 || len > 4096) return 0;
    Cur c = { (const char *)data, 0, len }; JVal *v = parse_val(&c, 0); if (!v) return 1;
    Buf o = {0}; jser(v, &o);
    uint64_t h = fnv((const uint8_t *)(o.b ? o.b : ""), o.n); free(o.b); jfree(v); return h;
}
static const char SEED[] = "{\"id\":42,\"ok\":true,\"name\":\"alpha\\nbeta\",\"tags\":[\"x\",\"y\",1,2.5,null,false],\"sub\":{\"a\":[10,20,30],\"b\":{\"k\":-7}}}";
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--fuzz-init")) { volatile uint64_t r = gndli_fuzz_target((const uint8_t *)SEED, sizeof(SEED)-1); return r == 0; }
    int reps = argc > 1 ? atoi(argv[1]) : 4000;
    Buf doc = {0}; bput(&doc, "{\"records\":[", 12);
    for (int i = 0; i < 8; ++i) { if (i) bput(&doc, ",", 1); bput(&doc, SEED, sizeof(SEED)-1); }
    bput(&doc, "]}", 2);
    uint64_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        Cur c = { doc.b, 0, doc.n }; JVal *v = parse_val(&c, 0); if (!v) return 2;
        Buf o = {0}; jser(v, &o); acc ^= fnv((const uint8_t *)o.b, o.n) + (uint64_t)r; free(o.b); jfree(v);
    }
    free(doc.b); printf("json_parse:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "lz_codec": C_HDR + r"""
typedef struct { uint32_t freq; int left, right, sym; } HNode;
typedef struct { uint32_t code; uint8_t bits; } HCode;
static size_t lz_comp(const uint8_t *src, size_t n, uint8_t *dst) {
    size_t i = 0, o = 0; int head[1024]; for (int k = 0; k < 1024; ++k) head[k] = -1;
    while (i < n) {
        size_t bl = 0, bd = 0;
        if (i + 3 <= n) {
            uint32_t h = (((uint32_t)src[i]<<8)^((uint32_t)src[i+1]<<4)^src[i+2]) & 1023u;
            int p = head[h]; head[h] = (int)i;
            if (p >= 0 && i - (size_t)p <= 2048) {
                size_t l = 0, lim = n - i < 18 ? n - i : 18;
                while (l < lim && src[(size_t)p + l] == src[i + l]) l++;
                if (l >= 3) { bl = l; bd = i - (size_t)p; }
            }
        }
        if (bl >= 3) {
            dst[o++] = (uint8_t)(0x80u | ((bl - 3) << 3) | ((bd >> 8) & 7u));
            dst[o++] = (uint8_t)(bd & 0xffu); i += bl;
        } else { uint8_t b = src[i++]; if (b >= 0x7eu) dst[o++] = 0x7fu; dst[o++] = b; }
    }
    return o;
}
static size_t lz_dec(const uint8_t *src, size_t n, uint8_t *dst, size_t cap) {
    size_t i = 0, o = 0;
    while (i < n && o < cap) {
        uint8_t t = src[i++];
        if (t == 0x7fu) { if (i >= n) break; dst[o++] = src[i++]; }
        else if (t & 0x80u) {
            if (i >= n) break;
            size_t len = ((t >> 3) & 0xfu) + 3, dist = (((size_t)(t & 7u)) << 8) | src[i++];
            if (!dist || dist > o) break;
            for (size_t k = 0; k < len && o < cap; ++k) { dst[o] = dst[o - dist]; o++; }
        } else dst[o++] = t;
    }
    return o;
}
static void build_codes(const HNode *nd, int idx, uint32_t code, uint8_t d, HCode *tbl) {
    if (nd[idx].sym >= 0) { tbl[nd[idx].sym] = (HCode){ code, d ? d : 1 }; return; }
    if (d >= 24) return;
    build_codes(nd, nd[idx].left, code << 1, (uint8_t)(d + 1), tbl);
    build_codes(nd, nd[idx].right, (code << 1) | 1u, (uint8_t)(d + 1), tbl);
}
static uint64_t huff_hash(const uint8_t *buf, size_t n) {
    uint32_t freq[256] = {0}; for (size_t i = 0; i < n; ++i) freq[buf[i]]++;
    HNode nd[512]; int act[256], na = 0, nn = 0;
    for (int s = 0; s < 256; ++s) if (freq[s]) { nd[nn] = (HNode){ freq[s], -1, -1, s }; act[na++] = nn++; }
    if (!na) return 0;
    while (na > 1) {
        int a = 0, b = 1; if (nd[act[b]].freq < nd[act[a]].freq) { a = 1; b = 0; }
        for (int k = 2; k < na; ++k) {
            if (nd[act[k]].freq < nd[act[a]].freq) { b = a; a = k; }
            else if (nd[act[k]].freq < nd[act[b]].freq) b = k;
        }
        nd[nn] = (HNode){ nd[act[a]].freq + nd[act[b]].freq, act[a], act[b], -1 };
        int lo = a < b ? a : b, hi = a > b ? a : b; act[lo] = nn++; act[hi] = act[--na];
    }
    HCode tbl[256] = {0}; build_codes(nd, act[0], 0, 0, tbl);
    uint64_t h = 0xcbf29ce484222325ULL; uint32_t bits = 0;
    for (size_t i = 0; i < n; ++i) { HCode c = tbl[buf[i]]; bits += c.bits; h ^= c.code ^ ((uint64_t)c.bits << 16); h *= 0x100000001b3ULL; }
    return h ^ bits;
}
__attribute__((noinline, used)) uint64_t gndli_fuzz_target(const uint8_t *data, size_t len) {
    if (!data || !len || len > 4096) return 0;
    uint8_t *c = (uint8_t *)malloc(len * 2 + 8), *o = (uint8_t *)malloc(len + 8);
    if (!c || !o) { free(c); free(o); return 0; }
    size_t cn = lz_comp(data, len, c), dn = lz_dec(c, cn, o, len);
    uint64_t h = (dn == len && !memcmp(data, o, len)) ? huff_hash(c, cn) : 0xdeadULL;
    free(c); free(o); return h ^ ((uint64_t)cn << 32);
}
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--fuzz-init")) {
        const uint8_t s[] = "abracadabra abracadabra 0123456789 abracadabra!";
        volatile uint64_t r = gndli_fuzz_target(s, sizeof(s)-1); return r == 0;
    }
    int reps = argc > 1 ? atoi(argv[1]) : 900; size_t n = 4096;
    uint8_t *raw = (uint8_t *)malloc(n), *c = (uint8_t *)malloc(n * 2 + 16), *d = (uint8_t *)malloc(n + 16);
    for (size_t i = 0; i < n; ++i) raw[i] = (uint8_t)("The quick brown fox jumps over 13 lazy dogs! "[i % 45] ^ ((i >> 8) & 3));
    uint64_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        raw[(size_t)r & (n - 1)] ^= (uint8_t)(r * 17 + 3);
        size_t cn = lz_comp(raw, n, c), dn = lz_dec(c, cn, d, n);
        if (dn != n || memcmp(raw, d, n)) return 3;
        acc ^= huff_hash(c, cn) ^ ((uint64_t)cn << 24);
    }
    free(raw); free(c); free(d); printf("lz_codec:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "chacha20_sha256": C_HDR + r"""
static inline uint32_t rl32(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }
static inline uint32_t rr32(uint32_t v, int n) { return (v >> n) | (v << (32 - n)); }
#define QR(a,b,c,d) do { a+=b; d=rl32(d^a,16); c+=d; b=rl32(b^c,12); a+=b; d=rl32(d^a,8); c+=d; b=rl32(b^c,7); } while (0)
static void chacha_blk(uint32_t out[16], const uint32_t k[8], uint32_t ctr, const uint32_t nc[3]) {
    uint32_t s[16] = { 0x61707865u,0x3320646eu,0x79622d32u,0x6b206574u,k[0],k[1],k[2],k[3],k[4],k[5],k[6],k[7],ctr,nc[0],nc[1],nc[2] };
    uint32_t x[16]; memcpy(x, s, sizeof(x));
    for (int i = 0; i < 10; ++i) {
        QR(x[0],x[4],x[8],x[12]); QR(x[1],x[5],x[9],x[13]); QR(x[2],x[6],x[10],x[14]); QR(x[3],x[7],x[11],x[15]);
        QR(x[0],x[5],x[10],x[15]); QR(x[1],x[6],x[11],x[12]); QR(x[2],x[7],x[8],x[13]); QR(x[3],x[4],x[9],x[14]);
    }
    for (int i = 0; i < 16; ++i) out[i] = x[i] + s[i];
}
static const uint32_t SK[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
static void sha256_64(const uint8_t in[64], uint8_t out[32]) {
    uint32_t h[8] = { 0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u }, w[64];
    for (int i = 0; i < 16; ++i) w[i] = ((uint32_t)in[i*4]<<24)|((uint32_t)in[i*4+1]<<16)|((uint32_t)in[i*4+2]<<8)|in[i*4+3];
    for (int i = 16; i < 64; ++i)
        w[i] = w[i-16] + (rr32(w[i-15],7)^rr32(w[i-15],18)^(w[i-15]>>3)) + w[i-7] + (rr32(w[i-2],17)^rr32(w[i-2],19)^(w[i-2]>>10));
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],k=h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = k + (rr32(e,6)^rr32(e,11)^rr32(e,25)) + ((e&f)^((~e)&g)) + SK[i] + w[i];
        uint32_t t2 = (rr32(a,2)^rr32(a,13)^rr32(a,22)) + ((a&b)^(a&c)^(b&c));
        k=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=k;
    for (int i = 0; i < 8; ++i) { out[i*4]=(uint8_t)(h[i]>>24); out[i*4+1]=(uint8_t)(h[i]>>16); out[i*4+2]=(uint8_t)(h[i]>>8); out[i*4+3]=(uint8_t)h[i]; }
}
int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 30; size_t leaves = 512;
    uint8_t *lvl = (uint8_t *)malloc(leaves * 32), *nxt = (uint8_t *)malloc(leaves * 32), bytes[64];
    uint32_t key[8] = {1,2,3,4,5,6,7,8}, nc[3] = {9,10,11}, blk[16];
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < leaves; ++i) {
            chacha_blk(blk, key, (uint32_t)(r * 1024 + (int)i), nc);
            for (int j = 0; j < 16; ++j) { bytes[j*4]=(uint8_t)blk[j]; bytes[j*4+1]=(uint8_t)(blk[j]>>8); bytes[j*4+2]=(uint8_t)(blk[j]>>16); bytes[j*4+3]=(uint8_t)(blk[j]>>24); }
            sha256_64(bytes, lvl + i * 32);
        }
        for (size_t n = leaves; n > 1; n /= 2) {
            for (size_t i = 0; i < n / 2; ++i) sha256_64(lvl + i * 64, nxt + i * 32);
            memcpy(lvl, nxt, (n / 2) * 32);
        }
        key[0] ^= ((uint32_t)lvl[0]<<24)|((uint32_t)lvl[1]<<16)|((uint32_t)lvl[2]<<8)|lvl[3];
    }
    uint64_t h = 0; for (int i = 0; i < 8; ++i) h = (h << 8) | lvl[i];
    free(lvl); free(nxt); printf("chacha20_sha256:%016llx\n", (unsigned long long)h); return 0;
}
""",
    "regex_nfa": C_HDR + r"""
enum { S_SPLIT = 256, S_MATCH = 257, S_ANY = 258 };
typedef struct { int c, out, out1; } State;
typedef struct { State *s; int n, cap; } Nfa;
typedef struct { int start, *outs, nout; } Frag;
static int add_st(Nfa *f, int c, int o, int o1) {
    if (f->n == f->cap) { f->cap = f->cap ? f->cap * 2 : 64; f->s = (State *)realloc(f->s, (size_t)f->cap * sizeof(State)); }
    f->s[f->n] = (State){ c, o, o1 }; return f->n++;
}
static int to_post(const char *re, char *out, int cap) {
    int na = 0, nt = 0, op = 0, sp = 0; struct { int na, nt; } st[32];
    for (; *re && op + 4 < cap; ++re) {
        if (*re == '(') { if (nt > 1) { --nt; out[op++] = 1; } st[sp].na = na; st[sp++].nt = nt; na = nt = 0; }
        else if (*re == '|') { while (--nt > 0) out[op++] = 1; na++; }
        else if (*re == ')') { while (--nt > 0) out[op++] = 1; while (na-- > 0) out[op++] = '|'; na = st[--sp].na; nt = st[sp].nt + 1; }
        else if (*re == '*' || *re == '+' || *re == '?') out[op++] = *re;
        else { if (nt > 1) { --nt; out[op++] = 1; } out[op++] = *re; nt++; }
    }
    while (--nt > 0) out[op++] = 1;
    while (na-- > 0) out[op++] = '|';
    out[op] = 0; return op;
}
static void patch(Nfa *f, Frag fr, int t) {
    for (int i = 0; i < fr.nout; ++i) { int id = fr.outs[i]; if (id >= 0) f->s[id].out = t; else f->s[-id-1].out1 = t; }
    free(fr.outs);
}
static Frag mk1(int s, int p) { int *a = (int *)malloc(sizeof(int)); a[0] = p; return (Frag){ s, a, 1 }; }
static int *cat(Frag a, Frag b, int *n) {
    *n = a.nout + b.nout; int *r = (int *)malloc((size_t)(*n) * sizeof(int));
    memcpy(r, a.outs, (size_t)a.nout * sizeof(int)); memcpy(r + a.nout, b.outs, (size_t)b.nout * sizeof(int));
    free(a.outs); free(b.outs); return r;
}
static int compile_re(const char *re, Nfa *f) {
    char post[256]; if (!to_post(re, post, sizeof(post))) return -1;
    Frag stk[64]; int sp = 0;
    for (const char *p = post; *p; ++p) {
        if (*p == 1) { Frag e2 = stk[--sp], e1 = stk[--sp]; patch(f, e1, e2.start); stk[sp++] = (Frag){ e1.start, e2.outs, e2.nout }; }
        else if (*p == '|') { Frag e2 = stk[--sp], e1 = stk[--sp]; int s = add_st(f, S_SPLIT, e1.start, e2.start), n = 0; stk[sp++] = (Frag){ s, cat(e1, e2, &n), n }; }
        else if (*p == '?') { Frag e = stk[--sp]; int s = add_st(f, S_SPLIT, e.start, -1), n = 0; stk[sp++] = (Frag){ s, cat(e, mk1(s, -s-1), &n), n }; }
        else if (*p == '*') { Frag e = stk[--sp]; int s = add_st(f, S_SPLIT, e.start, -1); patch(f, e, s); stk[sp++] = mk1(s, -s-1); }
        else if (*p == '+') { Frag e = stk[--sp]; int s = add_st(f, S_SPLIT, e.start, -1); patch(f, e, s); stk[sp++] = mk1(e.start, -s-1); }
        else { int s = add_st(f, *p == '.' ? S_ANY : (unsigned char)*p, -1, -1); stk[sp++] = mk1(s, s); }
    }
    int m = add_st(f, S_MATCH, -1, -1); Frag e = stk[--sp]; patch(f, e, m); return e.start;
}
static void add_lst(const Nfa *f, int s, uint32_t g, uint32_t *seen, int *lst, int *n) {
    if (s < 0 || seen[s] == g) return;
    seen[s] = g;
    if (f->s[s].c == S_SPLIT) { add_lst(f, f->s[s].out, g, seen, lst, n); add_lst(f, f->s[s].out1, g, seen, lst, n); }
    else lst[(*n)++] = s;
}
static int match_re(const Nfa *f, int start, const char *str) {
    uint32_t seen[128] = {0}, g = 1; int cl[128], nl[128], cn = 0, nn = 0;
    add_lst(f, start, g, seen, cl, &cn);
    for (; *str && cn > 0; ++str) {
        int ch = (unsigned char)*str; g++; nn = 0;
        for (int i = 0; i < cn; ++i) { State st = f->s[cl[i]]; if (st.c == ch || st.c == S_ANY) add_lst(f, st.out, g, seen, nl, &nn); }
        memcpy(cl, nl, (size_t)nn * sizeof(int)); cn = nn;
    }
    for (int i = 0; i < cn; ++i) if (f->s[cl[i]].c == S_MATCH) return 1;
    return 0;
}
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 4000;
    const char *pats[3] = { "(err|warn):..+(ok|fail)", "(GET|POST|PUT) /api/v./(users|items|orders)(/..+)?", "a+b*(c|de)+f?" };
    const char *lines[4] = { "GET /api/v2/users/42", "POST /api/v1/orders/99/ok", "aaabbbcdedef", "warn:disk0_fail" };
    Nfa nf[3] = {{0}}; int st[3]; for (int i = 0; i < 3; ++i) st[i] = compile_re(pats[i], &nf[i]);
    uint64_t acc = 0;
    for (int r = 0; r < reps; ++r)
        for (int p = 0; p < 3; ++p)
            for (int l = 0; l < 4; ++l)
                acc = acc * 131u + (uint64_t)match_re(&nf[p], st[p], lines[l]);
    for (int i = 0; i < 3; ++i) free(nf[i].s);
    printf("regex_nfa:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "sort_search": C_HDR + r"""
typedef struct { char key[20]; uint64_t val; } Rec;
typedef struct { char *k; uint64_t v; int used; } Slot;
static int cmp_rec(const void *a, const void *b) { return strcmp(((const Rec *)a)->key, ((const Rec *)b)->key); }
static uint32_t khash(const char *s) { uint32_t h = 2166136261u; while (*s) { h ^= (unsigned char)*s++; h *= 16777619u; } return h; }
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 25; size_t n = 4096, cap = 8192;
    Rec *arr = (Rec *)malloc(n * sizeof(Rec)); Slot *ht = (Slot *)calloc(cap, sizeof(Slot));
    uint64_t seed = 0x123456789abcdef0ULL, acc = 0;
    for (int r = 0; r < reps; ++r) {
        memset(ht, 0, cap * sizeof(Slot));
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            snprintf(arr[i].key, sizeof(arr[i].key), "k%08x_%04x", (unsigned)(seed >> 32), (unsigned)i);
            arr[i].val = seed;
        }
        qsort(arr, n, sizeof(Rec), cmp_rec);
        for (size_t i = 0; i < n; ++i) {
            size_t idx = khash(arr[i].key) & (cap - 1);
            while (ht[idx].used) idx = (idx + 1) & (cap - 1);
            ht[idx] = (Slot){ arr[i].key, arr[i].val, 1 };
        }
        for (size_t i = 0; i < n; i += 3) {
            Rec *f = (Rec *)bsearch(&arr[i], arr, n, sizeof(Rec), cmp_rec);
            size_t idx = khash(arr[i].key) & (cap - 1);
            while (ht[idx].used && strcmp(ht[idx].k, arr[i].key)) idx = (idx + 1) & (cap - 1);
            if (!f || !ht[idx].used) return 4;
            acc ^= f->val + ht[idx].v;
        }
    }
    free(arr); free(ht); printf("sort_search:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "mandelbrot_fp": C_HDR + r"""
int main(int argc, char **argv) {
    int sz = argc > 1 ? atoi(argv[1]) : 320, max_it = 128;
    uint16_t *g = (uint16_t *)malloc((size_t)sz * (size_t)sz * sizeof(uint16_t));
    for (int y = 0; y < sz; ++y) {
        double ci = -1.2 + (2.4 * (double)y) / (double)sz;
        for (int x = 0; x < sz; ++x) {
            double cr = -2.0 + (2.7 * (double)x) / (double)sz, zr = 0.0, zi = 0.0;
            int it = 0;
            while (it < max_it && zr * zr + zi * zi <= 4.0) { double nr = zr * zr - zi * zi + cr; zi = 2.0 * zr * zi + ci; zr = nr; it++; }
            g[(size_t)y * (size_t)sz + (size_t)x] = (uint16_t)it;
        }
    }
    uint64_t acc = 0; for (size_t i = 0; i < (size_t)sz * (size_t)sz; ++i) acc = acc * 31u + g[i];
    free(g); printf("mandelbrot_fp:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "dhrystone_like": C_HDR + r"""
typedef enum { I0, I1, I2, I3 } Kind;
typedef struct Node { struct Node *next; Kind k; int32_t a, b; char txt[32]; } Node;
static int mat[24][24];
static Kind step_k(Kind k) { switch (k) { case I0: return I1; case I1: return I2; case I2: return I3; default: return I0; } }
static int32_t eval_p(int32_t x, int32_t y) { int32_t z = x + 3; while (z < y) { x = x * 5 - y; z += 2; } return x ^ y; }
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 150000;
    Node *h = (Node *)calloc(1, sizeof(Node)), *t = (Node *)calloc(1, sizeof(Node));
    h->next = t; h->k = I1; strcpy(h->txt, "GONDELI-BENCH-RECORD-ALPHA"); strcpy(t->txt, "GONDELI-BENCH-RECORD-BETAA");
    uint64_t acc = 0; char s1[32], s2[32];
    for (int r = 0; r < reps; ++r) {
        strcpy(s1, h->txt); strcpy(s2, t->txt); s2[25] = (char)('A' + (r & 15));
        int cmp = strcmp(s1, s2); h->k = step_k(h->k);
        int32_t v = eval_p((r & 7) + 1, 12); int ix = r % 23, iy = (r * 7) % 23;
        mat[ix][iy] = v + cmp; mat[ix][iy + 1] = mat[ix][iy] + 1;
        h->a = mat[ix][iy]; h->next->b = h->a ^ (int32_t)h->k;
        acc ^= (uint64_t)(uint32_t)(h->next->b + cmp);
    }
    free(t); free(h); printf("dhrystone_like:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "btree_kv": C_HDR + r"""
#define T 4
typedef struct BNode { int n, leaf; uint64_t k[2*T-1], v[2*T-1]; struct BNode *c[2*T]; } BNode;
static BNode *bnew(int leaf) { BNode *x = (BNode *)calloc(1, sizeof(BNode)); x->leaf = leaf; return x; }
static void bfree(BNode *x) { if (!x) return; if (!x->leaf) for (int i = 0; i <= x->n; ++i) bfree(x->c[i]); free(x); }
static void bsplit(BNode *p, int i, BNode *y) {
    BNode *z = bnew(y->leaf); z->n = T - 1;
    memcpy(z->k, y->k + T, (T - 1) * sizeof(uint64_t)); memcpy(z->v, y->v + T, (T - 1) * sizeof(uint64_t));
    if (!y->leaf) memcpy(z->c, y->c + T, T * sizeof(BNode *));
    y->n = T - 1;
    memmove(p->c + i + 2, p->c + i + 1, (size_t)(p->n - i) * sizeof(BNode *)); p->c[i + 1] = z;
    memmove(p->k + i + 1, p->k + i, (size_t)(p->n - i) * sizeof(uint64_t));
    memmove(p->v + i + 1, p->v + i, (size_t)(p->n - i) * sizeof(uint64_t));
    p->k[i] = y->k[T - 1]; p->v[i] = y->v[T - 1]; p->n++;
}
static void bins_nf(BNode *x, uint64_t k, uint64_t v) {
    int i = x->n - 1;
    if (x->leaf) { while (i >= 0 && k < x->k[i]) { x->k[i+1]=x->k[i]; x->v[i+1]=x->v[i]; i--; } x->k[i+1]=k; x->v[i+1]=v; x->n++; }
    else { while (i >= 0 && k < x->k[i]) i--; i++; if (x->c[i]->n == 2*T-1) { bsplit(x, i, x->c[i]); if (k > x->k[i]) i++; } bins_nf(x->c[i], k, v); }
}
static BNode *bins(BNode *r, uint64_t k, uint64_t v) {
    if (r->n == 2*T - 1) { BNode *s = bnew(0); s->c[0] = r; bsplit(s, 0, r); bins_nf(s->c[s->k[0] < k], k, v); return s; }
    bins_nf(r, k, v); return r;
}
static int bget(const BNode *x, uint64_t k, uint64_t *o) {
    int i = 0; while (i < x->n && k > x->k[i]) i++;
    if (i < x->n && k == x->k[i]) { *o = x->v[i]; return 1; }
    return x->leaf ? 0 : bget(x->c[i], k, o);
}
static void bwalk(const BNode *x, uint64_t *acc) {
    for (int i = 0; i < x->n; ++i) { if (!x->leaf) bwalk(x->c[i], acc); *acc = (*acc ^ x->k[i]) * 1099511628211ULL ^ x->v[i]; }
    if (!x->leaf) bwalk(x->c[x->n], acc);
}
int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 6, n = 16384;
    uint64_t seed = 0xfeedfacecafebeefULL, acc = 0, *keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    for (int r = 0; r < rounds; ++r) {
        BNode *root = bnew(1);
        for (int i = 0; i < n; ++i) { seed ^= seed<<13; seed ^= seed>>7; seed ^= seed<<17; keys[i] = seed; root = bins(root, seed, seed ^ (uint64_t)i); }
        uint64_t got = 0; for (int i = 0; i < n; ++i) { if (!bget(root, keys[i], &got)) return 5; acc ^= got; }
        bwalk(root, &acc); bfree(root);
    }
    free(keys); printf("btree_kv:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "sys_trap_loop": "#define _GNU_SOURCE\n" + C_HDR + r"""
#include <sys/syscall.h>
#include <unistd.h>
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 200000;
    uint64_t acc = 0;
    for (int i = 0; i < reps; ++i) acc += (uint64_t)(syscall(SYS_getpid) > 0);
    printf("sys_trap_loop:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "vm_bytecode_interp": C_HDR + r"""
enum { OP_HALT, OP_IMM, OP_ADD, OP_SUB, OP_XOR, OP_SHL, OP_MUL, OP_LD, OP_ST, OP_JNZ, OP_CALL, OP_RET };
static uint32_t ins(uint32_t op, uint32_t a, uint32_t b, int16_t imm) {
    return (op << 26) | ((a & 7u) << 23) | ((b & 7u) << 20) | ((uint16_t)imm);
}
static uint64_t vm_run(const uint32_t *code, uint64_t *mem, uint64_t seed, int n) {
    uint64_t r[8] = { seed, (uint64_t)n, 0, 0, 0, 0, 0, 0 };
    uint32_t cs[16]; int sp = 0, pc = 0;
    for (;;) {
        uint32_t w = code[pc++], op = w >> 26, a = (w >> 23) & 7u, b = (w >> 20) & 7u;
        int16_t imm = (int16_t)(w & 0xffffu);
        switch (op) {
            case OP_HALT: return r[a];
            case OP_IMM:  r[a] = (uint64_t)(int64_t)imm; break;
            case OP_ADD:  r[a] += r[b] + (uint64_t)(int64_t)imm; break;
            case OP_SUB:  r[a] -= r[b] + (uint64_t)(int64_t)imm; break;
            case OP_XOR:  r[a] ^= r[b]; break;
            case OP_SHL:  r[a] = (r[a] << (imm & 31)) ^ (r[a] >> (32 - (imm & 31))); break;
            case OP_MUL:  r[a] *= (r[b] | 1ULL); break;
            case OP_LD:   r[a] = mem[(r[b] + (uint64_t)imm) & 63u]; break;
            case OP_ST:   mem[(r[b] + (uint64_t)imm) & 63u] = r[a]; break;
            case OP_JNZ:  if (r[a] != 0) pc += imm; break;
            case OP_CALL: cs[sp++ & 15] = (uint32_t)pc; pc = imm; break;
            case OP_RET:  pc = (int)cs[--sp & 15]; break;
            default:      return 0;
        }
    }
}
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 4000;
    uint32_t prog[16] = {
        ins(OP_IMM, 2, 0, 1337), ins(OP_IMM, 3, 0, 0),
        ins(OP_CALL, 0, 0, 9),   ins(OP_ST, 0, 3, 0),
        ins(OP_ADD, 2, 0, 7),    ins(OP_ADD, 3, 4, 1),
        ins(OP_SUB, 1, 4, 1),    ins(OP_JNZ, 1, 0, -6),
        ins(OP_HALT, 2, 0, 0),   ins(OP_LD, 5, 3, 3),
        ins(OP_XOR, 0, 5, 0),    ins(OP_SHL, 0, 0, 5),
        ins(OP_MUL, 0, 2, 0),    ins(OP_ADD, 0, 3, 19),
        ins(OP_RET, 0, 0, 0),    0,
    };
    uint64_t mem[64], acc = 0;
    for (int i = 0; i < 64; ++i) mem[i] = (uint64_t)i * 2654435761ULL + 17ULL;
    for (int r = 0; r < reps; ++r) acc ^= vm_run(prog, mem, acc ^ (uint64_t)(r + 1), 64);
    printf("vm_bytecode_interp:%016llx\n", (unsigned long long)acc); return 0;
}
""",
    "tar_crc": C_HDR + r"""
static uint32_t crc_tbl[256];
static void crc_init(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i; for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        crc_tbl[i] = c;
    }
}
static uint32_t crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu; for (size_t i = 0; i < n; ++i) c = crc_tbl[(c ^ p[i]) & 0xffu] ^ (c >> 8);
    return ~c;
}
static void wr_oct(uint8_t *d, size_t w, uint32_t v) {
    d[w - 1] = 0; for (size_t i = w - 1; i > 0; --i) { d[i - 1] = (uint8_t)('0' + (v & 7u)); v >>= 3; }
}
static uint32_t rd_oct(const uint8_t *s, size_t w) {
    uint32_t v = 0; for (size_t i = 0; i < w && s[i] >= '0' && s[i] <= '7'; ++i) v = (v << 3) | (uint32_t)(s[i] - '0');
    return v;
}
int main(int argc, char **argv) {
    crc_init();
    int reps = argc > 1 ? atoi(argv[1]) : 180;
    const int nfiles = 16; size_t cap = (size_t)(nfiles + 2) * 512u * 4u;
    uint8_t *arc = (uint8_t *)malloc(cap); if (!arc) return 1;
    uint64_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        size_t off = 0;
        for (int f = 0; f < nfiles; ++f) {
            uint8_t *h = arc + off; memset(h, 0, 512);
            uint32_t sz = (uint32_t)(128 + ((f * 97 + r * 31) & 1023));
            snprintf((char *)h, 100, "dir/entry_%02d_%03d.bin", f, r & 255);
            wr_oct(h + 100, 8, 0644u); wr_oct(h + 124, 12, sz); memcpy(h + 257, "ustar", 6);
            memset(h + 148, ' ', 8); uint32_t sum = 0; for (int i = 0; i < 512; ++i) sum += h[i];
            wr_oct(h + 148, 7, sum); h[155] = ' '; off += 512;
            uint8_t *b = arc + off; size_t blk = (sz + 511u) & ~511u;
            for (uint32_t i = 0; i < sz; ++i) b[i] = (uint8_t)((i * 13u + (uint32_t)f * 29u + (uint32_t)r) ^ 0x5au);
            if (blk > sz) memset(b + sz, 0, blk - sz);
            off += blk;
        }
        memset(arc + off, 0, 1024); size_t pos = 0;
        while (pos + 512 <= off && arc[pos] != 0) {
            uint8_t *h = arc + pos; uint32_t want = rd_oct(h + 148, 7), got = 0;
            for (int i = 0; i < 512; ++i) got += (i >= 148 && i < 156) ? (uint32_t)' ' : h[i];
            if (got != want) { free(arc); return 2; }
            uint32_t sz = rd_oct(h + 124, 12); pos += 512;
            acc = (acc * 1315423911ULL) ^ crc32(arc + pos, sz) ^ crc32(h, strlen((char *)h));
            pos += (sz + 511u) & ~511u;
        }
    }
    free(arc); printf("tar_crc:%016llx\n", (unsigned long long)acc); return 0;
}
""",
}

DEFAULT_REPS: dict[str, dict[str, int]] = {
    "x86_64": {"json_parse": 1000, "lz_codec": 600, "chacha20_sha256": 30, "regex_nfa": 4000, "sort_search": 10, "mandelbrot_fp": 320, "dhrystone_like": 150000, "btree_kv": 6, "sys_trap_loop": 150000, "vm_bytecode_interp": 4000, "tar_crc": 300},
    "aarch64": {"json_parse": 800, "lz_codec": 500, "chacha20_sha256": 24, "regex_nfa": 3000, "sort_search": 8, "mandelbrot_fp": 280, "dhrystone_like": 120000, "btree_kv": 5, "sys_trap_loop": 120000, "vm_bytecode_interp": 2500, "tar_crc": 240},
}
ARCH_SPEC: dict[str, dict[str, str]] = {
    "x86_64": {"cc": "gcc", "qemu": "qemu-x86_64", "lang": "x86:LE:64:default", "cspec": "gcc"},
    "aarch64": {"cc": "aarch64-linux-gnu-gcc", "qemu": "qemu-aarch64", "lang": "AARCH64:LE:64:v8A", "cspec": "default"},
}
FULLSYS_TARGETS = "x86_64-vmlinux,aarch64,aarch64-el2,aarch64-el2-pkvm,riscv64,arm"

RUST_RUNNER = r"""
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use gndli_core::{Address, ArchId, Perms};
use gndli_emu::{
    CpuState, DEFAULT_STACK_TOP, ElfAuxvInfo, EmuExit, Emulator, LinuxUserEnv, NondetSource,
    PagePerm, SoftMmu, SyscallHandler, SyscallKind,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};
use gndli_system::{Chip, ChipConfig, ChipId, DEFAULT_COVERAGE_MAP_SIZE, FuzzDriver, InputTarget};
use serde::Serialize;

struct SharedLinux(Arc<Mutex<LinuxUserEnv>>);
impl SyscallHandler for SharedLinux {
    fn handle_syscall(&mut self, cpu: &mut CpuState, mmu: &mut SoftMmu, isa: &IsaInfo, addr: Address, kind: SyscallKind, nondet: Option<&mut dyn NondetSource>) -> Result<Option<i32>, EmuExit> {
        self.0.lock().map_err(|e| EmuExit::HostTrap(format!("poisoned: {e}")))?.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}
#[derive(Serialize)]
struct RunRow { name: String, exit: String, exit_code: Option<i32>, all_runs_consistent: bool, insns: u64, exec_ms: f64, warm_exec_ms: f64, compile_ms: f64, total_ms: f64, mips: f64, stdout_hex: String, stderr_hex: String, compiles: u64, warm_compiles: u64, chain_links: u64, bailouts: u64, t0_insns: u64, t1_insns: u64, t2_insns: u64 }
#[derive(Serialize)]
struct FuzzRow { name: String, mode: String, iters: usize, elapsed_ms: f64, execs_per_sec: f64, med_restore_us: f64, unique_edges: usize, total_insns: u64, crashes: u64 }
#[derive(Serialize)]
struct PrivRow { name: String, iters: u64, elapsed_ms: f64, traps_per_sec: f64, exit: String }
#[derive(Serialize)]
struct Report { rwx_mappings: Vec<String>, runs: Vec<RunRow>, fuzz: Vec<FuzzRow>, fuzz_errors: Vec<String>, priv_rows: Vec<PrivRow> }

fn to_hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes { s.push(H[(b >> 4) as usize] as char); s.push(H[(b & 15) as usize] as char); }
    s
}
fn load_elf(bytes: &[u8], isa: Arc<CompiledIsa>, argv: &[&str]) -> (Emulator, Arc<Mutex<LinuxUserEnv>>, ArchId, Option<u64>, u64) {
    let aux = ElfAuxvInfo::parse(bytes);
    let mut opts = LoadOptions::new().with_load_dwarf(false).with_load_dwarf_lines(false);
    if let Some(info) = aux && info.is_pie && info.min_load_vaddr == 0 { opts = opts.with_base_addr(0x0040_0000); }
    let (db, rep) = load_bytes(bytes, &opts).expect("load elf");
    let view = db.view();
    let fuzz_sym = view.symbols_by_name("gndli_fuzz_target").into_iter().next().map(|s| s.addr.offset);
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut().load_from_program_view(&view).expect("map elf");
    let sp = emu.isa_info().default_space;
    let stack_size = 2 * 1024 * 1024u64;
    emu.mmu_mut().map_range(Address::new(sp, DEFAULT_STACK_TOP - stack_size), stack_size, PagePerm::RW | PagePerm::INIT).expect("stack");
    let mut max_end = 0x1000_0000u64;
    for seg in view.segments() { if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end { max_end = seg.range.end; } }
    let brk_base = max_end + 0x10000;
    let mut linux = LinuxUserEnv::new();
    linux.set_brk_base(brk_base);
    let extra = aux.map(|i| i.to_auxv_pairs(rep.base_addr.wrapping_sub(i.min_load_vaddr))).unwrap_or_default();
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    linux.setup_initial_stack(&mut cpu, emu.mmu_mut(), &info, DEFAULT_STACK_TOP - 0x1000, argv, &[], &extra).expect("setup stack");
    *emu.cpu_mut() = cpu;
    let entry = rep.entry_points.first().map(|a| a.offset).unwrap_or(rep.base_addr);
    let (norm, bctx, _) = gndli_lift::normalize_arm_interwork(emu.isa_info(), Address::new(sp, entry), emu.context());
    let (ectx, _, _) = gndli_lift::apply_context_paints(&view, norm, bctx);
    emu.set_context(ectx); emu.set_pc(norm);
    let shared = Arc::new(Mutex::new(linux));
    emu.set_syscall_handler(Some(Box::new(SharedLinux(Arc::clone(&shared)))));
    (emu, shared, rep.arch, fuzz_sym, brk_base)
}
fn jit_cfg(arch: ArchId) -> JitConfig {
    let mut c = JitConfig::default();
    let t1_all = env::var_os("GONDELI_BENCH_ENABLE_T1_ALL").is_some_and(|v| v == "1");
    c.enable_t1 = if t1_all { cfg!(target_arch = "x86_64") } else { matches!(arch, ArchId::X86_64) };
    c.enable_t2 = true; c.enable_chaining = true;
    c.arena_bytes = 64 * 1024 * 1024; c.slab_bytes = 256 * 1024;
    c.policy = TierPolicy::Deterministic { t1_threshold: if c.enable_t1 { 8 } else { u64::MAX }, t2_threshold: if c.enable_t1 { 64 } else { 16 } };
    c
}
fn bench_fuzz_one(name: &str, bytes: &[u8], isa: Arc<CompiledIsa>, iters: usize, use_jit: bool) -> Result<FuzzRow, String> {
    let (mut emu, _linux, arch, sym, _brk) = load_elf(bytes, isa, &[name, "--fuzz-init"]);
    let target_pc = sym.ok_or_else(|| "missing gndli_fuzz_target symbol".to_string())?;
    let sp = emu.isa_info().default_space;
    emu.add_breakpoint(Address::new(sp, target_pc));
    let mut init_jit = JitEngine::new(jit_cfg(arch)).map_err(|e| format!("{e}"))?;
    let init_ex = init_jit.run(&mut emu, 50_000_000).map_err(|e| format!("{e}"))?;
    if !matches!(init_ex, EmuExit::Breakpoint(_)) { return Err(format!("init stopped: {init_ex}")); }
    let removed = emu.remove_breakpoint(Address::new(sp, target_pc));
    if !removed { return Err("bp missing".to_string()); }
    let (scratch, ret_s) = (0x5555_0000_0000u64, 0x5555_0000_8000u64);
    emu.mmu_mut().map_range(Address::new(sp, scratch), 0x4000, PagePerm::RW | PagePerm::INIT).map_err(|e| format!("{e}"))?;
    emu.mmu_mut().map_range(Address::new(sp, ret_s), 0x1000, PagePerm::RX | PagePerm::INIT).map_err(|e| format!("{e}"))?;
    emu.add_breakpoint(Address::new(sp, ret_s));
    let len_reg = match arch {
        ArchId::X86_64 => {
            let rsp = emu.get_reg("RSP").map_err(|e| format!("{e}"))? as u64;
            emu.mmu_mut().write_bytes(Address::new(sp, rsp), &ret_s.to_le_bytes()).map_err(|e| format!("{e}"))?;
            emu.set_reg("RDI", u128::from(scratch)).map_err(|e| format!("{e}"))?;
            "RSI"
        }
        ArchId::Aarch64 => {
            emu.set_reg("x30", u128::from(ret_s)).map_err(|e| format!("{e}"))?;
            emu.set_reg("x0", u128::from(scratch)).map_err(|e| format!("{e}"))?;
            "x1"
        }
        _ => return Err("unsupported arch".to_string()),
    };
    let mut drv = FuzzDriver::from_emulator(
        &mut emu,
        InputTarget::Memory { addr: scratch, max_len: 1024, len_reg: Some(len_reg.to_string()), zero_terminate: true },
        2_000_000, DEFAULT_COVERAGE_MAP_SIZE, 0,
    );
    let mut jit = if use_jit { Some(init_jit) } else { None };
    let seed: &[u8] = if name == "json_parse" { br#"{"k":[1,true,"ab",{"z":9}],"v":null}"# } else { b"abracadabra abracadabra 0123456789 abracadabra!" };
    let mut buf = Vec::with_capacity(seed.len());
    let mut restores = Vec::with_capacity(iters);
    let t0 = Instant::now();
    for i in 0..iters {
        buf.clear(); buf.extend_from_slice(seed);
        let pos = i % buf.len(); buf[pos] = buf[pos].wrapping_add(((i / buf.len()) & 7) as u8);
        let res = match jit.as_mut() {
            Some(j) => drv.run_one_jit(&mut emu, j, &buf).map_err(|e| format!("{e}"))?,
            None => drv.run_one(&mut emu, &buf).map_err(|e| format!("{e}"))?,
        };
        restores.push(res.restore_ns);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    restores.sort_unstable();
    let st = drv.stats();
    Ok(FuzzRow {
        name: name.to_string(), mode: if use_jit { "jit".to_string() } else { "tier0_cov".to_string() },
        iters, elapsed_ms: dt * 1000.0, execs_per_sec: (iters as f64) / dt,
        med_restore_us: (restores[restores.len() / 2] as f64) / 1000.0,
        unique_edges: st.unique_edges, total_insns: st.total_insns, crashes: st.crashes,
    })
}
fn bench_x64_priv_trap(isa: Arc<CompiledIsa>, iters: u64) -> PrivRow {
    let mut cfg = ChipConfig::new(ChipId(0), "priv0");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, isa).expect("chip");
    chip.map_ram(0x10000, 0x10000, PagePerm::RWX | PagePerm::INIT).expect("ram");
    let mut code = vec![0xb9u8]; code.extend_from_slice(&(iters as u32).to_le_bytes());
    code.extend_from_slice(&[0xcd, 0x80, 0xff, 0xc9, 0x75, 0xfa, 0xf4]);
    chip.load_bytes(0x10000, &code).expect("load");
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x10000));
    let t0 = Instant::now();
    let (mut done, mut last) = (0u64, String::from("ok"));
    while done < iters {
        chip.set_priv_level(Some(3));
        let ex = chip.run_instructions(4).expect("run");
        chip.set_priv_level(Some(0));
        done += 1; last = format!("{ex}");
        if chip.emu().pc().offset == 0x10005 { chip.emu_mut().set_pc(Address::new(sp, 0x10007)); }
        if matches!(ex, gndli_system::SysExit::Halted) { break; }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    PrivRow { name: "x86_64_cpl3_cpl0_int".to_string(), iters: done, elapsed_ms: dt * 1000.0, traps_per_sec: (done as f64) / dt, exit: last }
}
fn main() {
    let a: Vec<String> = env::args().collect();
    let (sleigh_dir, cache_dir, lang, cspec) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]), &a[3], &a[4]);
    let (runs, fuzz_iters, run_priv, out_json) = (a[5].parse::<usize>().expect("runs"), a[6].parse::<usize>().expect("fi"), a[7] == "1", PathBuf::from(&a[8]));
    let isa = Arc::new(LanguageRegistry::load_or_refresh_cached(&sleigh_dir, &cache_dir, lang, Some(cspec)).expect("load isa"));
    let (mut rwx, mut run_rows, mut fuzz_rows, mut fuzz_errors) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for spec in &a[9..] {
        let mut p = spec.splitn(3, '|');
        let (name, path, rep_arg) = (p.next().expect("n"), Path::new(p.next().expect("p")), p.next().unwrap_or(""));
        let bytes = fs::read(path).expect("read");
        let argv: Vec<&str> = if rep_arg.is_empty() { vec![name] } else { vec![name, rep_arg] };
        let (mut ems, mut tms, mut last, mut consistent) = (Vec::new(), Vec::new(), None, true);
        let (mut wms, mut wcs) = (Vec::new(), Vec::new());
        let mut first_out: Option<(Option<i32>, String)> = None;
        for _r_idx in 0..runs {
            let tt = Instant::now();
            let (mut emu, shared, arch, _sym, brk_base) = load_elf(&bytes, Arc::clone(&isa), &argv);
            let mut jit = JitEngine::new(jit_cfg(arch)).expect("jit");
            let init_snap = emu.snapshot();
            let te = Instant::now();
            let ex = jit.run(&mut emu, 2_000_000_000).expect("run");
            ems.push(te.elapsed().as_secs_f64() * 1000.0);
            tms.push(tt.elapsed().as_secs_f64() * 1000.0);
            for m in jit.check_no_rwx() { if !rwx.contains(&m) { rwx.push(m); } }
            let (ec, oh, eh) = {
                let g = shared.lock().expect("lock");
                let ec = match ex { EmuExit::SyscallExit(c) => Some(c), _ => None };
                (ec, to_hex(g.stdout()), to_hex(g.stderr()))
            };
            match &first_out {
                None => first_out = Some((ec, oh.clone())),
                Some((pec, poh)) if *pec != ec || *poh != oh => consistent = false,
                _ => {}
            }
            let st_cold = jit.stats().clone();
            {
                emu.restore(&init_snap);
                let mut wlinux = LinuxUserEnv::new();
                wlinux.set_brk_base(brk_base);
                let wshared = Arc::new(Mutex::new(wlinux));
                emu.set_syscall_handler(Some(Box::new(SharedLinux(Arc::clone(&wshared)))));
                let _ = jit.flush_data_tlbs(&emu).expect("flush tlb");
                let tw = Instant::now();
                let wex = jit.run(&mut emu, 2_000_000_000).expect("warm run");
                wms.push(tw.elapsed().as_secs_f64() * 1000.0);
                let wg = wshared.lock().expect("lock");
                let wec = match wex { EmuExit::SyscallExit(c) => Some(c), _ => None };
                if wec != ec || to_hex(wg.stdout()) != oh { consistent = false; }
                let wst = jit.stats();
                wcs.push(
                    (wst.tier1_compiles + wst.tier2_compiles)
                        .saturating_sub(st_cold.tier1_compiles + st_cold.tier2_compiles),
                );
            }
            last = Some((ex, ec, emu.icount(), oh, eh, st_cold));
        }
        ems.sort_by(f64::total_cmp); tms.sort_by(f64::total_cmp);
        wms.sort_by(f64::total_cmp); wcs.sort_unstable();
        let (mex, mto) = (ems[ems.len() / 2], tms[tms.len() / 2]);
        let (warm_ms, warm_compiles) = (wms[wms.len() / 2], wcs[wcs.len() / 2]);
        let (ex, ec, ic, oh, eh, st) = last.expect("last");
        let cold_compiles = st.tier1_compiles + st.tier2_compiles;
        let compile_ms = (mex - warm_ms).max(0.0);
        run_rows.push(RunRow {
            name: name.to_string(), exit: format!("{ex}"), exit_code: ec, all_runs_consistent: consistent, insns: ic,
            exec_ms: mex, warm_exec_ms: warm_ms, compile_ms, total_ms: mto,
            mips: (ic as f64) / (mex / 1000.0).max(1e-9) / 1e6, stdout_hex: oh, stderr_hex: eh,
            compiles: cold_compiles, warm_compiles, chain_links: st.chain_links, bailouts: st.bailouts,
            t0_insns: st.tier0_insns, t1_insns: st.tier1_insns, t2_insns: st.tier2_insns,
        });
        if fuzz_iters > 0 && (name == "json_parse" || name == "lz_codec") {
            match bench_fuzz_one(name, &bytes, Arc::clone(&isa), fuzz_iters.min(200), false) {
                Ok(fr) => fuzz_rows.push(fr),
                Err(e) => fuzz_errors.push(format!("{name}/tier0_cov: {e}")),
            }
            match bench_fuzz_one(name, &bytes, Arc::clone(&isa), fuzz_iters, true) {
                Ok(fr) => fuzz_rows.push(fr),
                Err(e) => fuzz_errors.push(format!("{name}/jit: {e}")),
            }
        }
    }
    let mut priv_rows = Vec::new();
    if run_priv && lang.starts_with("x86:LE:64") { priv_rows.push(bench_x64_priv_trap(Arc::clone(&isa), 10_000)); }
    for m in check_no_rwx() { if !rwx.contains(&m) { rwx.push(m); } }
    fs::write(out_json, serde_json::to_string_pretty(&Report { rwx_mappings: rwx, runs: run_rows, fuzz: fuzz_rows, fuzz_errors, priv_rows }).expect("json")).expect("write");
}
"""


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key)
        if raw and Path(raw).expanduser().is_dir():
            return Path(raw).expanduser().resolve()
    raise SystemExit("[bench_realistic] error: set --sleigh-dir, GONDELI_SLEIGH_DIR, or GONDELI_GHIDRA_SLA_DIR")


def is_static_elf(path: Path) -> bool:
    readelf = shutil.which("readelf")
    if not readelf:
        return False
    res = subprocess.run([readelf, "-l", str(path)], text=True, capture_output=True, check=False)
    return res.returncode == 0 and "INTERP" not in res.stdout


def time_cmd(cmd: list[str], runs: int, timeout_s: float = 180.0) -> tuple[float, int, bytes]:
    times: list[float] = []
    rc, first_err_rc, out = -1, None, b""
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout_s)
        times.append((time.perf_counter() - t0) * 1000.0)
        rc, out = res.returncode, res.stdout
        if rc != 0 and first_err_rc is None:
            first_err_rc = rc
    return statistics.median(times), (first_err_rc if first_err_rc is not None else rc), out


def build_runner(repo: Path, target_dir: Path, work: Path, prebuilt: Path | None) -> Path:
    if prebuilt is not None:
        if not prebuilt.is_file():
            raise SystemExit(f"[bench_realistic] error: --runner-bin missing: {prebuilt}")
        return prebuilt.resolve()
    cdir = work / "runner"
    (cdir / "src").mkdir(parents=True)
    if (repo / "Cargo.lock").is_file():
        shutil.copy2(repo / "Cargo.lock", cdir / "Cargo.lock")
    crates = ["gndli-core", "gndli-loader", "gndli-sleigh", "gndli-lift", "gndli-emu", "gndli-system"]
    deps = "\n".join(f'{c} = {{ path = "{(repo / "crates" / c).as_posix()}" }}' for c in crates)
    (cdir / "Cargo.toml").write_text(
        f'[package]\nname = "gndli-bench-realistic-runner"\nversion = "0.1.0"\nedition = "2024"\n[workspace]\n'
        f'[dependencies]\n{deps}\n'
        f'gndli-jit = {{ path = "{(repo / "crates/gndli-jit").as_posix()}", default-features = false, features = ["cit-runtime", "cranelift"] }}\n'
        f'serde = {{ version = "1", features = ["derive"] }}\nserde_json = "1"\n[patch.crates-io]\n'
        f'wazabin-sleigh = {{ path = "{(repo / "third_party/wazabin-sleigh").as_posix()}" }}\n'
        f'uluru = {{ path = "{(repo / "third_party/uluru-mit").as_posix()}" }}\n',
        encoding="utf-8",
    )
    (cdir / "src" / "main.rs").write_text(RUST_RUNNER, encoding="utf-8")
    env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
    res = subprocess.run(
        ["cargo", "build", "--release", "--offline", "--quiet", "--manifest-path", str(cdir / "Cargo.toml")],
        env=env, text=True, capture_output=True,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit("[bench_realistic] error: failed to build runner crate")
    out = target_dir / "release" / "gndli-bench-realistic-runner"
    if not out.is_file():
        raise SystemExit(f"[bench_realistic] error: expected runner missing: {out}")
    return out


def compile_workloads(arch: str, names: list[str], scale: float, libc: str, work: Path) -> tuple[list[tuple[str, Path, str]], str | None]:
    if libc == "musl":
        musl_map = {"x86_64": "musl-gcc", "aarch64": "aarch64-linux-musl-gcc"}
        cc_name = musl_map.get(arch, f"{arch}-linux-musl-gcc")
    else:
        cc_name = ARCH_SPEC[arch]["cc"]
    cc = shutil.which(cc_name)
    if not cc:
        return [], f"compiler `{cc_name}` not found"
    adir = work / arch
    adir.mkdir(parents=True, exist_ok=True)
    built: list[tuple[str, Path, str]] = []
    for name in names:
        src, elf = adir / f"{name}.c", adir / f"{name}.elf"
        src.write_text(WORKLOAD_SOURCES[name], encoding="utf-8")
        res = subprocess.run([cc, "-O2", "-static", "-std=gnu11", "-Wall", "-Wextra", str(src), "-o", str(elf)], text=True, capture_output=True)
        if res.returncode != 0:
            sys.stderr.write(res.stderr)
            raise SystemExit(f"[bench_realistic] error: failed to compile {arch}/{name}")
        built.append((name, elf, str(max(1, int(round(DEFAULT_REPS[arch][name] * scale))))))
    return built, None


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v > 0.0 and math.isfinite(v)]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Realistic workload benchmark suite vs live QEMU.")
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--runner-bin", type=Path, default=None)
    ap.add_argument("--arches", default="x86_64,aarch64")
    ap.add_argument("--workloads", default=",".join(WORKLOAD_SOURCES.keys()))
    ap.add_argument("--libc", choices=("glibc", "musl"), default="glibc")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fuzz-iters", type=int, default=1000)
    ap.add_argument("--skip-fuzz", action="store_true")
    ap.add_argument("--skip-priv", action="store_true")
    ap.add_argument("--fullsys", action="store_true")
    ap.add_argument("--fullsys-targets", default=FULLSYS_TARGETS)
    ap.add_argument("--hypervisor", action="store_true")
    ap.add_argument("--kvm-unit-tests-dir", type=Path, default=None)
    ap.add_argument("--extra-elf", action="append", default=[], help="Extra static ELF as arch:path")
    ap.add_argument("--enable-t1-all", action="store_true", help="Enable host-x86_64 Tier-1 baseline JIT for all guest ISAs (matching JitConfig::default()).")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any arch is skipped, QEMU is missing, or any run/fuzz fails.")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    names = [n.strip() for n in args.workloads.split(",") if n.strip()]
    if any(a not in ARCH_SPEC for a in arches):
        raise SystemExit(f"[bench_realistic] unsupported arch in {arches}")
    if any(n not in WORKLOAD_SOURCES for n in names):
        raise SystemExit(f"[bench_realistic] unsupported workload in {names}")

    with tempfile.TemporaryDirectory(prefix="gndli-bench-real-") as td:
        work = Path(td)
        compiled: dict[str, list[tuple[str, Path, str]]] = {}
        skipped_arches: list[dict[str, str]] = []
        ref_meta: dict[str, dict[str, dict[str, Any]]] = {}
        for arch in arches:
            built, skip = compile_workloads(arch, names, args.scale, args.libc, work)
            if skip:
                print(f"=== {arch}: SKIP ({skip}) ===")
                skipped_arches.append({"arch": arch, "reason": skip})
                continue
            for extra in args.extra_elf:
                ea, ep = extra.split(":", 1)
                p = Path(ep).expanduser().resolve()
                if ea == arch and p.is_file() and is_static_elf(p):
                    built.append((f"host:{p.name}", p, ""))
            if arch == "x86_64":
                bb = shutil.which("busybox")
                if bb and not is_static_elf(Path(bb)):
                    print(f"[info] busybox at {bb} is dynamic (PT_INTERP); skipping")
            compiled[arch] = built
            qemu = shutil.which(ARCH_SPEC[arch]["qemu"])
            ref_meta[arch] = {}
            for name, elf, rep in built:
                tail = [rep] if rep else []
                nat = time_cmd([str(elf), *tail], args.runs) if (arch == "x86_64" and os.uname().machine == "x86_64") else None
                qm = time_cmd([qemu, str(elf), *tail], args.runs) if qemu else None
                if nat and qm and (nat[2] != qm[2] or nat[1] != qm[1]):
                    raise SystemExit(f"[bench_realistic] native vs qemu mismatch on {arch}/{name}")
                chosen = qm if qm else nat
                ref_meta[arch][name] = {
                    "nat_ms": nat[0] if nat else None, "qemu_ms": qm[0] if qm else None,
                    "ref_rc": chosen[1] if chosen else 0, "ref_out_hex": chosen[2].hex() if chosen else "",
                }
            if args.compile_only:
                print(f"=== {arch}: compiled & verified {len(built)} workloads ===")
                for name, _, _ in built:
                    rm = ref_meta[arch][name]
                    print(f"  {name:<18} nat_ms={rm['nat_ms'] or 0:7.2f}  qemu_ms={rm['qemu_ms'] or 0:7.2f}  rc={rm['ref_rc']}")
        if args.compile_only:
            return 1 if (args.strict and skipped_arches) else 0
        if not compiled:
            raise SystemExit(f"[bench_realistic] error: no arches compiled (skipped={skipped_arches})")

        sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
        target_dir = (args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR", REPO_ROOT / "target"))).expanduser().resolve()
        cache_dir = (args.isa_cache_dir or (work / "isa_cache")).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        runner = build_runner(REPO_ROOT, target_dir, work, args.runner_bin)

        ok = not (args.strict and bool(skipped_arches))
        summary: dict[str, Any] = {
            "ratio_conventions": {
                "wall_ratio": "gondeli_exec_ms / qemu_ms (lower is better; < 1.00x beats QEMU)",
                "speedup": "qemu_ms / gondeli_exec_ms (higher is better; > 1.00x beats QEMU)",
            },
            "enable_t1_all": args.enable_t1_all,
            "skipped_arches": skipped_arches,
            "arches": {}, "fuzz": [], "fuzz_errors": [], "priv": [], "fullsys": None, "kvm_unit_tests": [],
        }
        all_ratios: list[float] = []
        for arch, built in compiled.items():
            spec = ARCH_SPEC[arch]
            out_json = work / f"out_{arch}.json"
            fuzz_n = 0 if args.skip_fuzz else args.fuzz_iters
            run_priv = "0" if args.skip_priv else ("1" if arch == "x86_64" else "0")
            runner_env = {**os.environ, "GONDELI_BENCH_ENABLE_T1_ALL": "1" if args.enable_t1_all else "0"}
            subprocess.run(
                [str(runner), str(sleigh_dir), str(cache_dir), spec["lang"], spec["cspec"], str(args.runs), str(fuzz_n), run_priv, str(out_json), *[f"{n}|{p}|{r}" for n, p, r in built]],
                env=runner_env,
                check=True,
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            if rep["rwx_mappings"]:
                print(f"[FAIL] {arch} RWX mappings: {rep['rwx_mappings']}")
                ok = False
            print(f"\n=== {arch} realistic user-mode ({args.libc} -O2 -static, runs={args.runs}, rwx={len(rep['rwx_mappings'])}) ===")
            print(f"  {'workload':<18} {'insns':>10} {'g_ms':>8} {'warm':>8} {'cmp':>7} {'q_ms':>8} {'g/q(low)':>9} {'q/g(hi)':>8} {'g_MIPS':>8} {'t2%':>6} {'comp':>6} {'bail':>7} parity")
            arch_ratios, arch_rows = [], []
            for row in rep["runs"]:
                rm = ref_meta[arch][row["name"]]
                match = row["exit_code"] == rm["ref_rc"] and row["stdout_hex"] == rm["ref_out_hex"] and bool(row.get("all_runs_consistent", True))
                if not match:
                    ok = False
                q_ms, g_ms = rm["qemu_ms"], row["exec_ms"]
                if args.strict and (q_ms is None or q_ms <= 0):
                    ok = False
                wr = (g_ms / q_ms) if (match and q_ms and q_ms > 0) else None
                spd = (q_ms / g_ms) if (match and q_ms and g_ms > 0) else None
                if wr is not None:
                    arch_ratios.append(wr); all_ratios.append(wr)
                t2_pct = (100.0 * row["t2_insns"] / row["insns"]) if row["insns"] > 0 else 0.0
                print(
                    f"  {row['name']:<18} {row['insns']:>10d} {g_ms:>8.1f} {row['warm_exec_ms']:>8.1f} {row['compile_ms']:>7.1f} {f'{q_ms:.1f}' if q_ms else 'n/a':>8} "
                    f"{f'{wr:.2f}x' if wr else 'n/a':>9} {f'{spd:.2f}x' if spd else 'n/a':>8} "
                    f"{row['mips']:>8.1f} {t2_pct:>5.1f}% {row['compiles']:>6d} {row['bailouts']:>7d} "
                    f"{'OK' if match else 'FAIL(' + row['exit'] + ')'}"
                )
                arch_rows.append({**row, "qemu_ms": q_ms, "nat_ms": rm["nat_ms"], "parity_ok": match, "wall_ratio_lower_better": wr, "speedup_higher_better": spd})
            gm = geomean(arch_ratios)
            if gm is not None:
                print(f"  GEOMEAN ({arch}): gndli_ms/qemu_ms = {gm:.3f}x (lower is better) | qemu_ms/gndli_ms = {1.0/gm:.3f}x (higher is better)")
            summary["arches"][arch] = {"rwx_count": len(rep["rwx_mappings"]), "geomean_wall_ratio_lower_better": gm, "rows": arch_rows}
            summary["fuzz"].extend({**fr, "arch": arch} for fr in rep["fuzz"])
            for ferr in rep.get("fuzz_errors", []):
                msg = f"{arch}/{ferr}"
                summary["fuzz_errors"].append(msg)
                print(f"  [FAIL] fuzz {msg}")
                ok = False
            summary["priv"].extend({**pr, "arch": arch} for pr in rep["priv_rows"])

        if summary["fuzz"]:
            print("\n=== Snapshot-fuzzing throughput (dirty-page CoW restore + EdgeCoverageMap, higher execs/s is better) ===")
            for fr in summary["fuzz"]:
                print(f"  {fr['arch']}/{fr['name']:<12} mode={fr['mode']:<10} iters={fr['iters']:>5d} execs/s={fr['execs_per_sec']:>9.1f} med_restore={fr['med_restore_us']:>6.2f} us edges={fr['unique_edges']:>4d} crashes={fr['crashes']}")
        if summary["priv"]:
            print("\n=== Privilege-transition microbenchmark (higher traps/s is better) ===")
            for pr in summary["priv"]:
                print(f"  {pr['name']:<24} iters={pr['iters']:>6d} ms={pr['elapsed_ms']:>7.1f} traps/s={pr['traps_per_sec']:>9.1f} exit={pr['exit']}")
        if args.kvm_unit_tests_dir is not None:
            kut = args.kvm_unit_tests_dir.expanduser().resolve()
            flats = sorted((kut / "arm").glob("*.flat")) if (kut / "arm").is_dir() else []
            print(f"\n=== kvm-unit-tests staged under {kut}: {len(flats)} arm64 .flat images ===")
            summary["kvm_unit_tests"] = [f.name for f in flats]
        if args.fullsys or args.hypervisor:
            targets = args.fullsys_targets if args.fullsys else "aarch64-el2-pkvm"
            fs_json = work / "fullsys.json"
            fs_env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
            res = subprocess.run(
                [sys.executable, str(REPO_ROOT / "eval/bench_fullsys.py"), "--sleigh-dir", str(sleigh_dir), "--cache-dir", str(cache_dir), "--arches", targets, "--runs", str(args.runs), "--jit", "--fast-priv", "--out", str(fs_json)],
                env=fs_env,
                check=False,
            )
            if fs_json.is_file():
                summary["fullsys"] = json.loads(fs_json.read_text(encoding="utf-8"))
            if res.returncode != 0:
                ok = False

        gm_all = geomean(all_ratios)
        summary["overall_geomean_wall_ratio_lower_better"] = gm_all
        if gm_all is not None:
            print(f"\nOVERALL GEOMEAN: gndli_ms/qemu_ms = {gm_all:.3f}x (lower is better) | qemu_ms/gndli_ms = {1.0/gm_all:.3f}x (higher is better)")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
