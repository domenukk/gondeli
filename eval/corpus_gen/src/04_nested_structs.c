/* Category: structs */
#include <stdint.h>
#include <stdio.h>

struct Vec3 {
    int32_t x;
    int32_t y;
    int32_t z;
};

struct Meta {
    uint16_t tag;
    uint8_t flags;
    uint8_t level;
    uint32_t weight;
};

struct Record {
    struct Vec3 pos;
    struct Meta meta;
    int16_t samples[4];
};

static uint64_t score_record(const struct Record *rec) {
    int64_t s = (int64_t)rec->pos.x * 3 + (int64_t)rec->pos.y * 5 - (int64_t)rec->pos.z * 2;
    for (int i = 0; i < 4; ++i) {
        s += (int64_t)rec->samples[i] * (i + 1);
    }
    uint64_t u = (uint64_t)s ^ ((uint64_t)rec->meta.tag << 16);
    u += (uint64_t)rec->meta.flags * 17u + (uint64_t)rec->meta.level * 257u + rec->meta.weight;
    return u;
}

static struct Record transform(struct Record r, int32_t delta) {
    r.pos.x += delta;
    r.pos.y -= delta / 2;
    r.meta.flags ^= 0x5u;
    r.meta.weight += (uint32_t)(delta & 0xFF);
    return r;
}

int main(void) {
    struct Record arr[8];
    uint64_t total = 0;
    for (int i = 0; i < 8; ++i) {
        arr[i].pos.x = i * 10 - 15;
        arr[i].pos.y = i * 7 + 3;
        arr[i].pos.z = -i * 4;
        arr[i].meta.tag = (uint16_t)(0x100 + i * 13);
        arr[i].meta.flags = (uint8_t)(i & 0xF);
        arr[i].meta.level = (uint8_t)(i % 3);
        arr[i].meta.weight = (uint32_t)(100u + (uint32_t)i * 29u);
        for (int j = 0; j < 4; ++j) {
            arr[i].samples[j] = (int16_t)(i * 11 - j * 9);
        }
        struct Record t = transform(arr[i], i + 4);
        total = total * 17u + score_record(&t);
    }
    printf("04_nested_structs:%016llx\n", (unsigned long long)total);
    return 0;
}
