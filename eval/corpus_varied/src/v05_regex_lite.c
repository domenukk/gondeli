// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: parsing */
#include <stdint.h>
#include <stdio.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

NOINLINE int regex_match_class(const char *pat, char ch, size_t *out_advance) {
    int negate = 0;
    size_t i = 0;
    if (pat[i] == '^') {
        negate = 1;
        i++;
    }
    int matched = 0;
    while (pat[i] != '\0' && pat[i] != ']') {
        if (pat[i + 1] == '-' && pat[i + 2] != '\0' && pat[i + 2] != ']') {
            unsigned char lo = (unsigned char)pat[i];
            unsigned char hi = (unsigned char)pat[i + 2];
            unsigned char c = (unsigned char)ch;
            if (lo <= hi && c >= lo && c <= hi) {
                matched = 1;
            }
            i += 3;
        } else {
            if (pat[i] == ch) {
                matched = 1;
            }
            i++;
        }
    }
    if (pat[i] != ']') {
        return -1;
    }
    *out_advance = i + 1;
    return negate ? !matched : matched;
}

NOINLINE int regex_match_atom(const char *pat, char ch, size_t *out_step) {
    if (ch == '\0') {
        return 0;
    }
    if (pat[0] == '.') {
        *out_step = 1;
        return 1;
    }
    if (pat[0] == '[') {
        size_t adv = 0;
        int r = regex_match_class(pat + 1, ch, &adv);
        if (r < 0) {
            return -1;
        }
        *out_step = 1 + adv;
        return r;
    }
    if (pat[0] == '\\' && pat[1] != '\0') {
        *out_step = 2;
        return pat[1] == ch ? 1 : 0;
    }
    *out_step = 1;
    return pat[0] == ch ? 1 : 0;
}

NOINLINE size_t regex_atom_len(const char *pat) {
    if (pat[0] == '\0') {
        return 0;
    }
    if (pat[0] == '\\' && pat[1] != '\0') {
        return 2;
    }
    if (pat[0] == '[') {
        size_t i = 1;
        if (pat[i] == '^') {
            i++;
        }
        while (pat[i] != '\0' && pat[i] != ']') {
            i++;
        }
        return pat[i] == ']' ? i + 1 : 0;
    }
    return 1;
}

NOINLINE int regex_match_here(const char *pat, const char *text, int depth) {
    if (depth > 128) {
        return 0;
    }
    if (pat[0] == '\0') {
        return 1;
    }
    if (pat[0] == '$' && pat[1] == '\0') {
        return text[0] == '\0';
    }
    size_t alen = regex_atom_len(pat);
    if (alen == 0) {
        return 0;
    }
    char q = pat[alen];
    if (q == '*' || q == '+') {
        const char *rest = pat + alen + 1;
        size_t count = 0;
        size_t step = 0;
        while (text[count] != '\0') {
            int r = regex_match_atom(pat, text[count], &step);
            if (r <= 0) {
                break;
            }
            count++;
        }
        size_t min_c = (q == '+') ? 1u : 0u;
        for (size_t k = count + 1u; k > min_c; k--) {
            if (regex_match_here(rest, text + (k - 1u), depth + 1)) {
                return 1;
            }
        }
        return 0;
    }
    if (q == '?') {
        const char *rest = pat + alen + 1;
        size_t step = 0;
        if (text[0] != '\0' && regex_match_atom(pat, text[0], &step) == 1) {
            if (regex_match_here(rest, text + 1, depth + 1)) {
                return 1;
            }
        }
        return regex_match_here(rest, text, depth + 1);
    }
    size_t step = 0;
    if (text[0] != '\0' && regex_match_atom(pat, text[0], &step) == 1) {
        return regex_match_here(pat + step, text + 1, depth + 1);
    }
    return 0;
}

NOINLINE int regex_match(const char *pat, const char *text) {
    if (pat[0] == '^') {
        return regex_match_here(pat + 1, text, 0);
    }
    const char *p = text;
    for (;;) {
        if (regex_match_here(pat, p, 0)) {
            return 1;
        }
        if (*p == '\0') {
            break;
        }
        p++;
    }
    return 0;
}

int main(void) {
    static const struct { const char *pat; const char *txt; int exp; } cases[16] = {
        {"^abc$", "abc", 1},
        {"^abc$", "abcd", 0},
        {"a.c", "xxaxcyy", 1},
        {"a.*c", "abbbbbc", 1},
        {"a+b+", "aaab", 1},
        {"a+b+", "b", 0},
        {"colou?r", "color", 1},
        {"colou?r", "colour", 1},
        {"^[a-z]+[0-9]*$", "item42", 1},
        {"^[a-z]+[0-9]*$", "Item42", 0},
        {"^[^0-9]+$", "hello!", 1},
        {"^[^0-9]+$", "he1lo", 0},
        {"a\\.b", "a.b", 1},
        {"a\\.b", "axb", 0},
        {"^a*a*b$", "aaaaab", 1},
        {"^a*a*b$", "aaaaac", 0}
    };
    uint32_t mask = 0;
    int ok = 1;
    for (int i = 0; i < 16; i++) {
        int got = regex_match(cases[i].pat, cases[i].txt);
        if (got != cases[i].exp) {
            ok = 0;
        }
        if (got) {
            mask |= (1u << i);
        }
    }
    printf("v05_regex_lite:ok=%d:mask=%04x\n", ok, mask);
    return ok ? 0 : 1;
}
