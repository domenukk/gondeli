// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: parsing */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

typedef enum {
    TOK_EOF = 0,
    TOK_ERR = 1,
    TOK_LBRACE = 2,
    TOK_RBRACE = 3,
    TOK_LBRACKET = 4,
    TOK_RBRACKET = 5,
    TOK_COLON = 6,
    TOK_COMMA = 7,
    TOK_STRING = 8,
    TOK_INT = 9,
    TOK_BOOL = 10,
    TOK_NULL = 11
} JsonTokKind;

typedef struct {
    JsonTokKind kind;
    size_t start;
    size_t len;
    int64_t int_val;
    int bool_val;
} JsonToken;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
} JsonLexer;

static int is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static int is_digit(char c) {
    return c >= '0' && c <= '9';
}

NOINLINE JsonToken json_next_token(JsonLexer *lx) {
    JsonToken tok;
    memset(&tok, 0, sizeof(tok));
    while (lx->pos < lx->len && is_ws(lx->src[lx->pos])) {
        lx->pos++;
    }
    tok.start = lx->pos;
    if (lx->pos >= lx->len) {
        tok.kind = TOK_EOF;
        return tok;
    }
    char c = lx->src[lx->pos];
    if (c == '{') { lx->pos++; tok.kind = TOK_LBRACE; tok.len = 1; return tok; }
    if (c == '}') { lx->pos++; tok.kind = TOK_RBRACE; tok.len = 1; return tok; }
    if (c == '[') { lx->pos++; tok.kind = TOK_LBRACKET; tok.len = 1; return tok; }
    if (c == ']') { lx->pos++; tok.kind = TOK_RBRACKET; tok.len = 1; return tok; }
    if (c == ':') { lx->pos++; tok.kind = TOK_COLON; tok.len = 1; return tok; }
    if (c == ',') { lx->pos++; tok.kind = TOK_COMMA; tok.len = 1; return tok; }

    if (c == '"') {
        lx->pos++;
        tok.start = lx->pos;
        while (lx->pos < lx->len) {
            char ch = lx->src[lx->pos++];
            if (ch == '\\') {
                if (lx->pos >= lx->len) {
                    tok.kind = TOK_ERR;
                    return tok;
                }
                char esc = lx->src[lx->pos++];
                if (esc != '"' && esc != '\\' && esc != 'n' && esc != 't' && esc != 'r' && esc != '/') {
                    tok.kind = TOK_ERR;
                    return tok;
                }
            } else if (ch == '"') {
                tok.kind = TOK_STRING;
                tok.len = (lx->pos - 1) - tok.start;
                return tok;
            }
        }
        tok.kind = TOK_ERR;
        return tok;
    }

    if (c == '-' || is_digit(c)) {
        int neg = 0;
        if (c == '-') {
            neg = 1;
            lx->pos++;
            if (lx->pos >= lx->len || !is_digit(lx->src[lx->pos])) {
                tok.kind = TOK_ERR;
                return tok;
            }
        }
        uint64_t val = 0;
        while (lx->pos < lx->len && is_digit(lx->src[lx->pos])) {
            uint64_t d = (uint64_t)(lx->src[lx->pos] - '0');
            if (val > 900000000000000000ULL) {
                tok.kind = TOK_ERR;
                return tok;
            }
            val = val * 10u + d;
            lx->pos++;
        }
        tok.kind = TOK_INT;
        tok.len = lx->pos - tok.start;
        tok.int_val = neg ? -(int64_t)val : (int64_t)val;
        return tok;
    }

    if (lx->pos + 4 <= lx->len && memcmp(lx->src + lx->pos, "true", 4) == 0) {
        lx->pos += 4;
        tok.kind = TOK_BOOL;
        tok.len = 4;
        tok.bool_val = 1;
        return tok;
    }
    if (lx->pos + 5 <= lx->len && memcmp(lx->src + lx->pos, "false", 5) == 0) {
        lx->pos += 5;
        tok.kind = TOK_BOOL;
        tok.len = 5;
        tok.bool_val = 0;
        return tok;
    }
    if (lx->pos + 4 <= lx->len && memcmp(lx->src + lx->pos, "null", 4) == 0) {
        lx->pos += 4;
        tok.kind = TOK_NULL;
        tok.len = 4;
        return tok;
    }

    tok.kind = TOK_ERR;
    lx->pos++;
    return tok;
}

static uint32_t fnv1a_update(uint32_t h, const uint8_t *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h;
}

NOINLINE size_t json_unescape(const char *src, size_t len, char *dst, size_t cap) {
    size_t out = 0;
    for (size_t i = 0; i < len && out < cap; i++) {
        char c = src[i];
        if (c == '\\' && i + 1 < len) {
            i++;
            switch (src[i]) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                default: break;
            }
        }
        dst[out++] = c;
    }
    return out;
}

NOINLINE int json_extract_int(const char *src, const char *key, int64_t *out_val) {
    JsonLexer lx = {src, strlen(src), 0};
    size_t klen = strlen(key);
    int depth = 0;
    JsonToken prev;
    memset(&prev, 0, sizeof(prev));
    for (;;) {
        JsonToken t = json_next_token(&lx);
        if (t.kind == TOK_EOF || t.kind == TOK_ERR) {
            return 0;
        }
        if (t.kind == TOK_LBRACE) {
            depth++;
        } else if (t.kind == TOK_RBRACE) {
            depth--;
        } else if (t.kind == TOK_COLON && depth >= 1 && prev.kind == TOK_STRING) {
            char buf[64];
            size_t ulen = json_unescape(src + prev.start, prev.len, buf, sizeof(buf));
            JsonToken val = json_next_token(&lx);
            if (ulen == klen && memcmp(buf, key, klen) == 0 && val.kind == TOK_INT) {
                *out_val = val.int_val;
                return 1;
            }
            if (val.kind == TOK_LBRACE) {
                depth++;
            } else if (val.kind == TOK_RBRACE) {
                depth--;
            }
            prev = val;
            continue;
        }
        prev = t;
    }
}

NOINLINE uint32_t json_scan_digest(const char *src, int *out_count, int *out_max_depth) {
    JsonLexer lx = {src, strlen(src), 0};
    uint32_t h = 2166136261u;
    int count = 0;
    int depth = 0;
    int max_depth = 0;
    for (;;) {
        JsonToken t = json_next_token(&lx);
        uint8_t k = (uint8_t)t.kind;
        h = fnv1a_update(h, &k, 1);
        if (t.kind == TOK_EOF) {
            break;
        }
        count++;
        if (t.kind == TOK_LBRACE || t.kind == TOK_LBRACKET) {
            depth++;
            if (depth > max_depth) {
                max_depth = depth;
            }
        } else if (t.kind == TOK_RBRACE || t.kind == TOK_RBRACKET) {
            depth--;
        } else if (t.kind == TOK_STRING) {
            char buf[128];
            size_t n = json_unescape(src + t.start, t.len, buf, sizeof(buf));
            h = fnv1a_update(h, (const uint8_t *)buf, n);
        } else if (t.kind == TOK_INT) {
            uint64_t u = (uint64_t)t.int_val;
            for (int i = 0; i < 8; i++) {
                uint8_t b = (uint8_t)((u >> (i * 8)) & 0xFFu);
                h = fnv1a_update(h, &b, 1);
            }
        } else if (t.kind == TOK_BOOL) {
            uint8_t b = (uint8_t)t.bool_val;
            h = fnv1a_update(h, &b, 1);
        } else if (t.kind == TOK_ERR) {
            break;
        }
    }
    *out_count = count;
    *out_max_depth = max_depth;
    return h ^ (uint32_t)(depth & 0xFF);
}

int main(void) {
    static const char *const samples[3] = {
        "{\"name\":\"alpha\\n1\",\"port\":8080,\"ok\":true,\"meta\":{\"retry\":3,\"tag\":\"a\\\"b\"}}",
        "{\"items\":[10,-42,0,999],\"nested\":{\"flag\":false,\"empty\":null,\"code\":-7}}",
        "{\"bad\":\"unterminated\\x}"
    };
    uint32_t total = 0;
    for (int i = 0; i < 3; i++) {
        int cnt = 0, md = 0;
        uint32_t d = json_scan_digest(samples[i], &cnt, &md);
        total = (total * 33u) ^ d;
        printf("s%d:%d:%d:%08x\n", i, cnt, md, d);
    }
    int64_t port = 0, retry = 0, code = 0, missing = 123;
    int f0 = json_extract_int(samples[0], "port", &port);
    int f1 = json_extract_int(samples[0], "retry", &retry);
    int f2 = json_extract_int(samples[1], "code", &code);
    int f3 = json_extract_int(samples[1], "absent", &missing);
    printf("v01_json_lexer:%d:%lld:%d:%lld:%d:%lld:%d:%lld:%08x\n",
           f0, (long long)port, f1, (long long)retry,
           f2, (long long)code, f3, (long long)missing, total);
    return 0;
}
