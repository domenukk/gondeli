/* Category: bitfields */
#include <stdint.h>
#include <stdio.h>

struct PacketHdr {
    unsigned int version : 3;
    unsigned int kind : 5;
    unsigned int priority : 2;
    unsigned int encrypted : 1;
    unsigned int seq : 12;
    unsigned int length : 9;
};

static uint32_t digest_hdr(const struct PacketHdr *h) {
    uint32_t v = 0;
    v ^= h->version * 0x101u;
    v ^= h->kind * 0x401u;
    v ^= h->priority * 0x1001u;
    v ^= h->encrypted * 0x8000u;
    v ^= h->seq * 17u;
    v ^= h->length * 29u;
    return v;
}

int main(void) {
    uint32_t acc = 0;
    for (unsigned int i = 0; i < 32u; ++i) {
        struct PacketHdr h;
        h.version = i & 7u;
        h.kind = (i * 3u) & 31u;
        h.priority = (i >> 2) & 3u;
        h.encrypted = i & 1u;
        h.seq = (i * 197u + 11u) & 4095u;
        h.length = (i * 23u + 5u) & 511u;
        acc = (acc << 5) - acc + digest_hdr(&h);
    }
    printf("07_bitfields:%08x\n", acc);
    return 0;
}
