/* Category: recursion */
#include <stdint.h>
#include <stdio.h>

static uint32_t is_even_rec(uint32_t n);
static uint32_t is_odd_rec(uint32_t n);

static uint32_t is_even_rec(uint32_t n) {
    return (n == 0u) ? 1u : is_odd_rec(n - 1u);
}

static uint32_t is_odd_rec(uint32_t n) {
    return (n == 0u) ? 0u : is_even_rec(n - 1u);
}

static uint64_t fib_memo(uint32_t n, uint64_t *memo) {
    if (n <= 1u) {
        return n;
    }
    if (memo[n] != 0u) {
        return memo[n];
    }
    memo[n] = fib_memo(n - 1u, memo) + fib_memo(n - 2u, memo);
    return memo[n];
}

struct TreeNode {
    uint32_t key;
    const struct TreeNode *left;
    const struct TreeNode *right;
};

static uint32_t tree_sum(const struct TreeNode *t, uint32_t depth) {
    if (t == NULL) {
        return 0u;
    }
    return t->key * (depth + 1u) + tree_sum(t->left, depth + 1u) + tree_sum(t->right, depth + 1u);
}

int main(void) {
    uint64_t memo[48] = {0};
    uint64_t f = fib_memo(40u, memo);
    uint32_t parity = 0;
    for (uint32_t i = 0; i < 20u; ++i) {
        parity = (parity << 1) | is_even_rec(i);
    }
    struct TreeNode n3 = {7u, NULL, NULL};
    struct TreeNode n4 = {11u, NULL, NULL};
    struct TreeNode n1 = {3u, &n3, &n4};
    struct TreeNode n2 = {5u, NULL, NULL};
    struct TreeNode root = {2u, &n1, &n2};
    printf("10_recursion:%llu:%05x:%u\n", (unsigned long long)f, parity, tree_sum(&root, 0u));
    return 0;
}
