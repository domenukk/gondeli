// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: graphs */
#include <stdint.h>
#include <stdio.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

#define GRAPH_N 10
#define DIST_INF 0x3fffffffu

NOINLINE void dijkstra_run(const uint32_t adj[GRAPH_N][GRAPH_N], int src,
                           uint32_t dist[GRAPH_N], int prev[GRAPH_N]) {
    uint8_t visited[GRAPH_N];
    for (int i = 0; i < GRAPH_N; i++) {
        dist[i] = DIST_INF;
        prev[i] = -1;
        visited[i] = 0;
    }
    if (src < 0 || src >= GRAPH_N) {
        return;
    }
    dist[src] = 0;
    for (int iter = 0; iter < GRAPH_N; iter++) {
        int u = -1;
        uint32_t best = DIST_INF;
        for (int i = 0; i < GRAPH_N; i++) {
            if (!visited[i] && dist[i] < best) {
                best = dist[i];
                u = i;
            }
        }
        if (u < 0) {
            break;
        }
        visited[u] = 1;
        for (int v = 0; v < GRAPH_N; v++) {
            uint32_t w = adj[u][v];
            if (!visited[v] && w > 0u && w < DIST_INF) {
                uint32_t cand = dist[u] + w;
                if (cand < dist[v]) {
                    dist[v] = cand;
                    prev[v] = u;
                }
            }
        }
    }
}

NOINLINE int reconstruct_path(const int prev[GRAPH_N], int dst, int out[GRAPH_N]) {
    int rev[GRAPH_N];
    int len = 0;
    int cur = dst;
    while (cur >= 0 && cur < GRAPH_N && len < GRAPH_N) {
        rev[len++] = cur;
        cur = prev[cur];
    }
    for (int i = 0; i < len; i++) {
        out[i] = rev[len - 1 - i];
    }
    return len;
}

int main(void) {
    static const uint32_t adj[GRAPH_N][GRAPH_N] = {
        {0, 4, 2, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 5, 1, 0, 0, 0, 0, 0},
        {0, 1, 0, 8, 0, 10, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 2, 6, 0, 0, 0},
        {0, 0, 0, 2, 0, 0, 0, 9, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0, 3, 0},
        {0, 0, 0, 0, 0, 0, 0, 1, 0, 7},
        {0, 0, 0, 0, 0, 0, 0, 0, 2, 4},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    };
    uint32_t dist[GRAPH_N];
    int prev[GRAPH_N];
    uint32_t hash = 2166136261u;
    int sources[2] = {0, 2};
    for (int s = 0; s < 2; s++) {
        dijkstra_run(adj, sources[s], dist, prev);
        for (int i = 0; i < GRAPH_N; i++) {
            uint32_t d = (dist[i] == DIST_INF) ? 9999u : dist[i];
            hash = (hash ^ d) * 16777619u;
        }
        int path[GRAPH_N];
        int plen = reconstruct_path(prev, 9, path);
        printf("src%d:d9=%u:path=", sources[s], dist[9]);
        for (int i = 0; i < plen; i++) {
            printf("%s%d", i ? "->" : "", path[i]);
            hash = (hash ^ (uint32_t)path[i]) * 16777619u;
        }
        putchar('\n');
    }
    printf("v06_dijkstra:%08x\n", hash);
    return 0;
}
