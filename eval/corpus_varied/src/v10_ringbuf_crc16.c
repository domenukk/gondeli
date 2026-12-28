// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: protocol */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

#define RB_CAP 128u
#define FRAME_SYNC 0xAAu
#define WIN_CAP 8u

typedef struct {
    uint8_t data[RB_CAP];
    size_t head;
    size_t tail;
    size_t count;
} RingBuf;

typedef struct {
    int32_t samples[WIN_CAP];
    size_t pos;
    size_t count;
    int64_t sum;
    int32_t min_val;
    int32_t max_val;
} WindowStats;

NOINLINE uint16_t crc16_ccitt(const uint8_t *buf, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)((uint16_t)buf[i] << 8);
        for (int b = 0; b < 8; b++) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

NOINLINE int rb_push(RingBuf *rb, uint8_t byte) {
    if (rb->count >= RB_CAP) {
        return 0;
    }
    rb->data[rb->tail] = byte;
    rb->tail = (rb->tail + 1u) % RB_CAP;
    rb->count++;
    return 1;
}

NOINLINE int rb_pop(RingBuf *rb, uint8_t *out) {
    if (rb->count == 0u) {
        return 0;
    }
    *out = rb->data[rb->head];
    rb->head = (rb->head + 1u) % RB_CAP;
    rb->count--;
    return 1;
}

static uint8_t rb_peek(const RingBuf *rb, size_t offset) {
    return rb->data[(rb->head + offset) % RB_CAP];
}

NOINLINE size_t frame_encode(const uint8_t *payload, uint8_t plen, uint8_t *out, size_t cap) {
    if ((size_t)plen + 4u > cap) {
        return 0;
    }
    out[0] = FRAME_SYNC;
    out[1] = plen;
    if (plen > 0u) {
        memcpy(out + 2, payload, plen);
    }
    uint16_t crc = crc16_ccitt(out + 1, (size_t)plen + 1u);
    out[2u + plen] = (uint8_t)(crc >> 8);
    out[3u + plen] = (uint8_t)(crc & 0xFFu);
    return (size_t)plen + 4u;
}

NOINLINE int frame_extract(RingBuf *rb, uint8_t *payload, size_t cap) {
    while (rb->count >= 4u) {
        if (rb_peek(rb, 0u) != FRAME_SYNC) {
            uint8_t discard = 0;
            (void)rb_pop(rb, &discard);
            continue;
        }
        uint8_t plen = rb_peek(rb, 1u);
        size_t need = (size_t)plen + 4u;
        if (plen > cap || need > RB_CAP) {
            uint8_t discard = 0;
            (void)rb_pop(rb, &discard);
            continue;
        }
        if (rb->count < need) {
            return 0;
        }
        uint8_t tmp[68];
        if ((size_t)plen + 1u > sizeof(tmp)) {
            uint8_t discard = 0;
            (void)rb_pop(rb, &discard);
            continue;
        }
        tmp[0] = plen;
        for (size_t i = 0; i < plen; i++) {
            tmp[1u + i] = rb_peek(rb, 2u + i);
        }
        uint16_t got_crc = (uint16_t)(((uint16_t)rb_peek(rb, 2u + plen) << 8) |
                                      (uint16_t)rb_peek(rb, 3u + plen));
        uint16_t calc = crc16_ccitt(tmp, (size_t)plen + 1u);
        if (got_crc != calc) {
            uint8_t discard = 0;
            (void)rb_pop(rb, &discard);
            continue;
        }
        for (size_t i = 0; i < need; i++) {
            uint8_t b = 0;
            (void)rb_pop(rb, &b);
            if (i >= 2u && i < 2u + plen) {
                payload[i - 2u] = b;
            }
        }
        return (int)plen;
    }
    return 0;
}

NOINLINE void window_stats_update(WindowStats *ws, int32_t sample) {
    if (ws->count == WIN_CAP) {
        ws->sum -= ws->samples[ws->pos];
    } else {
        ws->count++;
    }
    ws->samples[ws->pos] = sample;
    ws->pos = (ws->pos + 1u) % WIN_CAP;
    ws->sum += sample;
    int32_t mn = ws->samples[0];
    int32_t mx = ws->samples[0];
    for (size_t i = 1u; i < ws->count; i++) {
        if (ws->samples[i] < mn) mn = ws->samples[i];
        if (ws->samples[i] > mx) mx = ws->samples[i];
    }
    ws->min_val = mn;
    ws->max_val = mx;
}

int main(void) {
    static const char *const msgs[3] = {"alpha", "beta-42", "gamma_end!"};
    RingBuf rb;
    memset(&rb, 0, sizeof(rb));

    /* Inject garbage bytes before valid frames to test resync */
    static const uint8_t noise[3] = {0x13u, 0xAAu, 0x05u};
    for (size_t i = 0; i < sizeof(noise); i++) {
        (void)rb_push(&rb, noise[i]);
    }
    for (int i = 0; i < 3; i++) {
        uint8_t enc[64];
        size_t n = frame_encode((const uint8_t *)msgs[i], (uint8_t)strlen(msgs[i]), enc, sizeof(enc));
        for (size_t j = 0; j < n; j++) {
            (void)rb_push(&rb, enc[j]);
        }
    }

    int decoded = 0;
    int ok = 1;
    uint8_t out[64];
    int rlen = 0;
    while ((rlen = frame_extract(&rb, out, sizeof(out))) > 0) {
        if (decoded >= 3 || (size_t)rlen != strlen(msgs[decoded]) ||
            memcmp(out, msgs[decoded], (size_t)rlen) != 0) {
            ok = 0;
        }
        decoded++;
    }
    if (decoded != 3) {
        ok = 0;
    }

    WindowStats ws;
    memset(&ws, 0, sizeof(ws));
    int64_t digest = 0;
    for (int32_t i = 0; i < 20; i++) {
        int32_t v = ((i * 37 + 11) % 53) - 20;
        window_stats_update(&ws, v);
        digest = digest * 31 + ws.sum + ws.min_val * 7 + ws.max_val * 13;
    }
    uint16_t check = crc16_ccitt((const uint8_t *)"123456789", 9u);
    printf("v10_ringbuf_crc16:ok=%d:dec=%d:crc=%04x:min=%d:max=%d:sum=%lld:d=%lld\n",
           ok, decoded, check, ws.min_val, ws.max_val, (long long)ws.sum, (long long)digest);
    return (ok && check == 0x29B1u) ? 0 : 1;
}
