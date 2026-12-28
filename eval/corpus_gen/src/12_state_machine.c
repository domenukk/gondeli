/* Category: state_machine */
#include <stdint.h>
#include <stdio.h>

enum State { ST_IDLE = 0, ST_HDR = 1, ST_LEN = 2, ST_BODY = 3, ST_ERR = 4 };

static uint32_t run_fsm(const uint8_t *buf, int n) {
    enum State st = ST_IDLE;
    uint32_t rem = 0;
    uint32_t frames = 0;
    uint32_t checksum = 0;
    for (int i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        switch (st) {
            case ST_IDLE:
                if (b == 0xAAu) {
                    st = ST_HDR;
                }
                break;
            case ST_HDR:
                st = (b == 0x55u) ? ST_LEN : ST_ERR;
                break;
            case ST_LEN:
                if (b > 0u && b <= 8u) {
                    rem = b;
                    st = ST_BODY;
                } else {
                    st = ST_ERR;
                }
                break;
            case ST_BODY:
                checksum = (checksum * 33u) ^ b;
                --rem;
                if (rem == 0u) {
                    ++frames;
                    st = ST_IDLE;
                }
                break;
            case ST_ERR:
                checksum ^= 0xFF00u;
                st = (b == 0xAAu) ? ST_HDR : ST_IDLE;
                break;
        }
    }
    return (frames << 24) ^ checksum;
}

int main(void) {
    static const uint8_t stream[] = {
        0x00, 0xAA, 0x55, 0x03, 0x10, 0x20, 0x30,
        0xAA, 0x00, 0xAA, 0x55, 0x02, 0xFE, 0x01,
        0xAA, 0x55, 0x09, 0xAA, 0x55, 0x01, 0x77
    };
    uint32_t res = run_fsm(stream, (int)sizeof(stream));
    printf("12_state_machine:%08x\n", res);
    return 0;
}
