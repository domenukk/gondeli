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

#define IMG_MAGIC 0x474E444Cu

typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint16_t sh_count;
    uint16_t sh_off;
    uint32_t checksum;
} ImgHeader;

typedef struct {
    uint16_t kind;
    uint16_t perms;
    uint32_t offset;
    uint32_t size;
} ImgSection;

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t read_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

NOINLINE uint32_t xor_fold32(const uint8_t *buf, size_t len) {
    uint32_t acc = 0xA5A55A5Au;
    for (size_t i = 0; i < len; i++) {
        acc = ((acc << 5) | (acc >> 27)) ^ (uint32_t)buf[i];
    }
    return acc;
}

NOINLINE int parse_header(const uint8_t *buf, size_t len, ImgHeader *out) {
    if (len < 16u) {
        return -1;
    }
    out->magic = read_u32_be(buf + 0);
    out->version = read_u16_le(buf + 4);
    out->flags = read_u16_le(buf + 6);
    out->sh_count = read_u16_le(buf + 8);
    out->sh_off = read_u16_le(buf + 10);
    out->checksum = read_u32_le(buf + 12);
    if (out->magic != IMG_MAGIC || out->version != 1u) {
        return -2;
    }
    if ((size_t)out->sh_off > len) {
        return -3;
    }
    size_t table_bytes = (size_t)out->sh_count * 12u;
    if (table_bytes > len - (size_t)out->sh_off) {
        return -4;
    }
    uint32_t calc = xor_fold32(buf + 16u, len - 16u);
    if (calc != out->checksum) {
        return -5;
    }
    return 0;
}

NOINLINE int parse_sections(const uint8_t *buf, size_t len, const ImgHeader *hdr,
                            ImgSection *secs, size_t max_secs) {
    if ((size_t)hdr->sh_count > max_secs) {
        return -1;
    }
    for (uint16_t i = 0; i < hdr->sh_count; i++) {
        const uint8_t *p = buf + hdr->sh_off + (size_t)i * 12u;
        secs[i].kind = read_u16_le(p + 0);
        secs[i].perms = read_u16_le(p + 2);
        secs[i].offset = read_u32_le(p + 4);
        secs[i].size = read_u32_le(p + 8);
        if ((size_t)secs[i].offset > len || (size_t)secs[i].size > len - (size_t)secs[i].offset) {
            return -2;
        }
    }
    return (int)hdr->sh_count;
}

NOINLINE int parse_tlv_stream(const uint8_t *buf, size_t len, uint32_t *out_digest) {
    size_t pos = 0;
    int count = 0;
    uint32_t d = 1u;
    while (pos < len) {
        if (pos + 2u > len) {
            return -1;
        }
        uint8_t tag = buf[pos];
        uint8_t vlen = buf[pos + 1u];
        pos += 2u;
        if ((size_t)vlen > len - pos) {
            return -2;
        }
        d = (d * 257u) ^ tag ^ ((uint32_t)vlen << 8);
        for (uint8_t i = 0; i < vlen; i++) {
            d = (d * 31u) + buf[pos + i];
        }
        pos += vlen;
        count++;
    }
    *out_digest = d;
    return count;
}

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int main(void) {
    uint8_t img[64];
    memset(img, 0, sizeof(img));
    img[0] = 'G'; img[1] = 'N'; img[2] = 'D'; img[3] = 'L';
    write_u16_le(img + 4, 1u);
    write_u16_le(img + 6, 0x0005u);
    write_u16_le(img + 8, 2u);
    write_u16_le(img + 10, 16u);
    /* Section 0: code */
    write_u16_le(img + 16, 1u);
    write_u16_le(img + 18, 5u);
    write_u32_le(img + 20, 40u);
    write_u32_le(img + 24, 8u);
    /* Section 1: TLV metadata */
    write_u16_le(img + 28, 2u);
    write_u16_le(img + 30, 4u);
    write_u32_le(img + 32, 48u);
    write_u32_le(img + 36, 11u);
    /* Payloads */
    for (int i = 0; i < 8; i++) {
        img[40 + i] = (uint8_t)(0x90 + i);
    }
    static const uint8_t tlv[11] = {0x01, 3, 'a', 'b', 'c', 0x02, 4, 1, 2, 3, 4};
    memcpy(img + 48, tlv, sizeof(tlv));
    uint32_t ck = xor_fold32(img + 16, 48u);
    write_u32_le(img + 12, ck);

    ImgHeader hdr;
    ImgSection secs[4];
    int r_hdr = parse_header(img, sizeof(img), &hdr);
    int r_sec = (r_hdr == 0) ? parse_sections(img, sizeof(img), &hdr, secs, 4u) : -9;
    uint32_t td = 0;
    int r_tlv = (r_sec == 2) ? parse_tlv_stream(img + secs[1].offset, secs[1].size, &td) : -9;

    /* Negative tests */
    int r_short = parse_header(img, 8u, &hdr);
    uint8_t bad_ck[64];
    memcpy(bad_ck, img, sizeof(img));
    bad_ck[50] ^= 0xFFu;
    int r_ck = parse_header(bad_ck, sizeof(bad_ck), &hdr);
    uint32_t td_bad = 0;
    int r_tlv_bad = parse_tlv_stream(tlv, 9u, &td_bad);

    printf("v07_bin_parser:h=%d:s=%d:t=%d:td=%08x:neg=%d,%d,%d:ck=%08x\n",
           r_hdr, r_sec, r_tlv, td, r_short, r_ck, r_tlv_bad, ck);
    return (r_hdr == 0 && r_sec == 2 && r_tlv == 2 && r_short == -1 && r_ck == -5 && r_tlv_bad == -2) ? 0 : 1;
}
