// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: data_structures */
#include <stdint.h>
#include <stdio.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

#define HEAP_CAP 64u

typedef struct {
    uint32_t priority;
    uint32_t id;
    int32_t delta;
    uint32_t tag;
} HeapItem;

typedef struct {
    HeapItem items[HEAP_CAP];
    size_t len;
} MinHeap;

static int item_less(const HeapItem *a, const HeapItem *b) {
    if (a->priority != b->priority) {
        return a->priority < b->priority;
    }
    return a->id < b->id;
}

NOINLINE void heap_sift_up(MinHeap *h, size_t idx) {
    while (idx > 0u) {
        size_t parent = (idx - 1u) / 2u;
        if (!item_less(&h->items[idx], &h->items[parent])) {
            break;
        }
        HeapItem tmp = h->items[parent];
        h->items[parent] = h->items[idx];
        h->items[idx] = tmp;
        idx = parent;
    }
}

NOINLINE void heap_sift_down(MinHeap *h, size_t idx) {
    for (;;) {
        size_t left = idx * 2u + 1u;
        size_t right = left + 1u;
        size_t smallest = idx;
        if (left < h->len && item_less(&h->items[left], &h->items[smallest])) {
            smallest = left;
        }
        if (right < h->len && item_less(&h->items[right], &h->items[smallest])) {
            smallest = right;
        }
        if (smallest == idx) {
            break;
        }
        HeapItem tmp = h->items[idx];
        h->items[idx] = h->items[smallest];
        h->items[smallest] = tmp;
        idx = smallest;
    }
}

NOINLINE int heap_push(MinHeap *h, HeapItem item) {
    if (h->len >= HEAP_CAP) {
        return 0;
    }
    size_t idx = h->len++;
    h->items[idx] = item;
    heap_sift_up(h, idx);
    return 1;
}

NOINLINE int heap_pop(MinHeap *h, HeapItem *out) {
    if (h->len == 0u) {
        return 0;
    }
    *out = h->items[0];
    h->len--;
    if (h->len > 0u) {
        h->items[0] = h->items[h->len];
        heap_sift_down(h, 0u);
    }
    return 1;
}

NOINLINE void heap_heapify(MinHeap *h, const HeapItem *src, size_t n) {
    if (n > HEAP_CAP) {
        n = HEAP_CAP;
    }
    for (size_t i = 0; i < n; i++) {
        h->items[i] = src[i];
    }
    h->len = n;
    for (size_t i = n / 2u; i > 0u; i--) {
        heap_sift_down(h, i - 1u);
    }
}

int main(void) {
    MinHeap h1 = {.len = 0};
    HeapItem batch[48];
    uint32_t rng = 0x9e3779b9u;
    for (size_t i = 0; i < 48u; i++) {
        rng = rng * 1664525u + 1013904223u;
        HeapItem it;
        it.priority = (rng >> 16) % 23u;
        it.id = (uint32_t)(i + 1u);
        it.delta = (int32_t)(i % 7u) - 3;
        it.tag = rng ^ (uint32_t)i;
        batch[i] = it;
        (void)heap_push(&h1, it);
    }

    MinHeap h2 = {.len = 0};
    heap_heapify(&h2, batch, 48u);

    uint64_t acc = 0;
    int match = 1;
    uint32_t prev_p = 0;
    HeapItem a, b;
    while (heap_pop(&h1, &a)) {
        int ok = heap_pop(&h2, &b);
        if (!ok || a.id != b.id || a.priority != b.priority || a.priority < prev_p) {
            match = 0;
        }
        prev_p = a.priority;
        acc = acc * 131u + ((uint64_t)a.priority << 8) + a.id + (uint32_t)(a.delta + 10);
    }
    if (h2.len != 0u) {
        match = 0;
    }
    printf("v04_min_heap:match=%d:%016llx\n", match, (unsigned long long)acc);
    return match ? 0 : 1;
}
