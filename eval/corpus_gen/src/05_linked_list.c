/* Category: linked_list */
#include <stdint.h>
#include <stdio.h>

struct Node {
    uint32_t value;
    struct Node *next;
};

static struct Node *reverse_list(struct Node *head) {
    struct Node *prev = NULL;
    struct Node *cur = head;
    while (cur != NULL) {
        struct Node *nxt = cur->next;
        cur->next = prev;
        prev = cur;
        cur = nxt;
    }
    return prev;
}

static struct Node *filter_odd(struct Node *head) {
    struct Node dummy;
    dummy.value = 0;
    dummy.next = head;
    struct Node *cur = &dummy;
    while (cur->next != NULL) {
        if ((cur->next->value & 1u) == 0u) {
            cur->next = cur->next->next;
        } else {
            cur = cur->next;
        }
    }
    return dummy.next;
}

int main(void) {
    struct Node pool[24];
    for (uint32_t i = 0; i < 24u; ++i) {
        pool[i].value = (i * 7u + 3u) % 31u;
        pool[i].next = (i + 1u < 24u) ? &pool[i + 1u] : NULL;
    }
    struct Node *head = reverse_list(&pool[0]);
    head = filter_odd(head);
    uint64_t hash = 1469598103934665603ULL;
    for (struct Node *p = head; p != NULL; p = p->next) {
        hash ^= p->value;
        hash *= 1099511628211ULL;
    }
    printf("05_linked_list:%016llx\n", (unsigned long long)hash);
    return 0;
}
