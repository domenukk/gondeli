/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Minimal bare-metal VirtioGpu + VirtioInput + SimpleFb + UART graphical demo. */

#include <stdint.h>

#define VIO_MAGIC 0x000U
#define VIO_VERSION 0x004U
#define VIO_DEVICE_ID 0x008U
#define VIO_DRIVER_FEAT 0x020U
#define VIO_DRIVER_FEAT_SEL 0x024U
#define VIO_QUEUE_SEL 0x030U
#define VIO_QUEUE_NUM 0x038U
#define VIO_QUEUE_READY 0x044U
#define VIO_QUEUE_NOTIFY 0x050U
#define VIO_IRQ_STATUS 0x060U
#define VIO_IRQ_ACK 0x064U
#define VIO_STATUS 0x070U
#define VIO_DESC_LO 0x080U
#define VIO_DESC_HI 0x084U
#define VIO_DRV_LO 0x090U
#define VIO_DRV_HI 0x094U
#define VIO_DEV_LO 0x0A0U
#define VIO_DEV_HI 0x0A4U
#define VIO_CFG_BASE 0x100U

#define VIO_MAGIC_VAL 0x74726976U
#define VIO_DEV_GPU 16U
#define VIO_DEV_INPUT 18U

#define GPU_GET_DISPLAY_INFO 0x0100U
#define GPU_RESOURCE_CREATE_2D 0x0101U
#define GPU_SET_SCANOUT 0x0103U
#define GPU_RESOURCE_FLUSH 0x0104U
#define GPU_TRANSFER_TO_HOST_2D 0x0105U
#define GPU_RESOURCE_ATTACH_BACKING 0x0106U
#define GPU_FMT_R8G8B8A8 67U
#define GPU_RESP_DISPLAY_INFO 0x1101U

#define EV_KEY 1U
#define EV_REL 2U
#define EV_ABS 3U

#define Q_NUM 16U
#define DESC_F_NEXT 1U
#define DESC_F_WRITE 2U

#define MAX_W 640U
#define MAX_H 480U
#define BOX_SZ 20U

#ifndef SIMPLEFB_BASE
#define SIMPLEFB_BASE (RAM_BASE + 0x00800000ULL)
#endif

struct vq_desc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
};

struct vq_avail {
    uint16_t flags;
    uint16_t idx;
    uint16_t ring[Q_NUM];
};

struct vq_used_elem {
    uint32_t id;
    uint32_t len;
};

struct vq_used {
    uint16_t flags;
    uint16_t idx;
    struct vq_used_elem ring[Q_NUM];
};

struct input_ev {
    uint16_t type;
    uint16_t code;
    int32_t value;
};

struct virtq_mem {
    struct vq_desc desc[Q_NUM] __attribute__((aligned(16)));
    struct vq_avail avail __attribute__((aligned(2)));
    uint8_t pad[64];
    struct vq_used used __attribute__((aligned(4)));
};

static struct virtq_mem g_gpu_q __attribute__((aligned(4096)));
static struct virtq_mem g_kbd_q __attribute__((aligned(4096)));
static struct virtq_mem g_ptr_q __attribute__((aligned(4096)));
static struct input_ev g_kbd_evs[Q_NUM] __attribute__((aligned(64)));
static struct input_ev g_ptr_evs[Q_NUM] __attribute__((aligned(64)));
static uint8_t g_cmd_req[256] __attribute__((aligned(64)));
static uint8_t g_cmd_resp[512] __attribute__((aligned(64)));
static uint16_t g_gpu_used_idx;
static uint16_t g_kbd_used_idx;
static uint16_t g_ptr_used_idx;
static uint32_t g_ptr_abs_max_x = 32767U;
static uint32_t g_ptr_abs_max_y = 32767U;

static inline uint32_t mmio_r32(uint64_t base, uint32_t off) {
    return *(volatile uint32_t *)(uintptr_t)(base + (uint64_t)off);
}

static inline void mmio_w32(uint64_t base, uint32_t off, uint32_t val) {
    *(volatile uint32_t *)(uintptr_t)(base + (uint64_t)off) = val;
}

static inline void barrier(void) {
#if defined(__aarch64__)
    __asm__ volatile("dmb sy" ::: "memory");
#elif defined(__riscv)
    __asm__ volatile("fence rw, rw" ::: "memory");
#endif
}

static void uart_putc(char c) {
#if UART_KIND == 1
    *(volatile uint32_t *)(uintptr_t)(UART_BASE + 0x00ULL) = (uint32_t)(uint8_t)c;
#else
    *(volatile uint8_t *)(uintptr_t)(UART_BASE + 0x00ULL) = (uint8_t)c;
#endif
}

static void uart_puts(const char *s) {
    while (*s) uart_putc(*s++);
}

static int uart_getc_nonblock(void) {
#if UART_KIND == 1
    uint32_t fr = mmio_r32(UART_BASE, 0x18U);
    if (fr & (1U << 4)) return -1;
    return (int)(mmio_r32(UART_BASE, 0x00U) & 0xFFU);
#else
    uint8_t lsr = *(volatile uint8_t *)(uintptr_t)(UART_BASE + 5ULL);
    if ((lsr & 1U) == 0U) return -1;
    return (int)(*(volatile uint8_t *)(uintptr_t)(UART_BASE + 0ULL));
#endif
}

static void zero_mem(void *p, uint32_t n) {
    uint8_t *b = (uint8_t *)p;
    for (uint32_t i = 0; i < n; i++) b[i] = 0;
}

static void w_u32(uint8_t *p, uint32_t off, uint32_t v) {
    p[off] = (uint8_t)v;
    p[off + 1] = (uint8_t)(v >> 8);
    p[off + 2] = (uint8_t)(v >> 16);
    p[off + 3] = (uint8_t)(v >> 24);
}

static void w_u64(uint8_t *p, uint32_t off, uint64_t v) {
    w_u32(p, off, (uint32_t)v);
    w_u32(p, off + 4, (uint32_t)(v >> 32));
}

static uint32_t r_u32(const uint8_t *p, uint32_t off) {
    return (uint32_t)p[off] | ((uint32_t)p[off + 1] << 8) |
           ((uint32_t)p[off + 2] << 16) | ((uint32_t)p[off + 3] << 24);
}

static int virtio_init_q0(uint64_t base, uint32_t want_dev, struct virtq_mem *vq) {
    if (mmio_r32(base, VIO_MAGIC) != VIO_MAGIC_VAL) return 0;
    if (mmio_r32(base, VIO_VERSION) != 2U) return 0;
    if (mmio_r32(base, VIO_DEVICE_ID) != want_dev) return 0;
    mmio_w32(base, VIO_STATUS, 0U);
    mmio_w32(base, VIO_STATUS, 3U);
    mmio_w32(base, VIO_DRIVER_FEAT_SEL, 0U);
    mmio_w32(base, VIO_DRIVER_FEAT, 0U);
    mmio_w32(base, VIO_DRIVER_FEAT_SEL, 1U);
    mmio_w32(base, VIO_DRIVER_FEAT, 1U);
    mmio_w32(base, VIO_STATUS, 11U);

    zero_mem(vq, (uint32_t)sizeof(*vq));
    mmio_w32(base, VIO_QUEUE_SEL, 0U);
    mmio_w32(base, VIO_QUEUE_NUM, Q_NUM);
    uint64_t da = (uint64_t)(uintptr_t)&vq->desc[0];
    uint64_t aa = (uint64_t)(uintptr_t)&vq->avail;
    uint64_t ua = (uint64_t)(uintptr_t)&vq->used;
    mmio_w32(base, VIO_DESC_LO, (uint32_t)da);
    mmio_w32(base, VIO_DESC_HI, (uint32_t)(da >> 32));
    mmio_w32(base, VIO_DRV_LO, (uint32_t)aa);
    mmio_w32(base, VIO_DRV_HI, (uint32_t)(aa >> 32));
    mmio_w32(base, VIO_DEV_LO, (uint32_t)ua);
    mmio_w32(base, VIO_DEV_HI, (uint32_t)(ua >> 32));
    mmio_w32(base, VIO_QUEUE_READY, 1U);
    mmio_w32(base, VIO_STATUS, 15U);
    return 1;
}

static void gpu_send(uint32_t req_len, uint32_t resp_len) {
    g_gpu_q.desc[0].addr = (uint64_t)(uintptr_t)g_cmd_req;
    g_gpu_q.desc[0].len = req_len;
    g_gpu_q.desc[0].flags = DESC_F_NEXT;
    g_gpu_q.desc[0].next = 1;
    g_gpu_q.desc[1].addr = (uint64_t)(uintptr_t)g_cmd_resp;
    g_gpu_q.desc[1].len = resp_len;
    g_gpu_q.desc[1].flags = DESC_F_WRITE;
    g_gpu_q.desc[1].next = 0;

    uint16_t slot = g_gpu_q.avail.idx & (Q_NUM - 1U);
    g_gpu_q.avail.ring[slot] = 0;
    barrier();
    g_gpu_q.avail.idx++;
    barrier();
    mmio_w32(GPU_BASE, VIO_QUEUE_NOTIFY, 0U);

    volatile uint16_t *uidx = &g_gpu_q.used.idx;
    for (uint32_t spin = 0; spin < 4096U; spin++) {
        if (*uidx != g_gpu_used_idx) {
            g_gpu_used_idx = *uidx;
            break;
        }
        barrier();
    }
    uint32_t isr = mmio_r32(GPU_BASE, VIO_IRQ_STATUS);
    if (isr) mmio_w32(GPU_BASE, VIO_IRQ_ACK, isr);
}

static uint32_t input_read_abs_max(uint64_t base, uint8_t axis) {
    *(volatile uint8_t *)(uintptr_t)(base + VIO_CFG_BASE + 0ULL) = 0x12U;
    *(volatile uint8_t *)(uintptr_t)(base + VIO_CFG_BASE + 1ULL) = axis;
    uint8_t sz = *(volatile uint8_t *)(uintptr_t)(base + VIO_CFG_BASE + 2ULL);
    if (sz < 8U) return 32767U;
    uint32_t mx = mmio_r32(base, VIO_CFG_BASE + 12U);
    return mx > 0U ? mx : 32767U;
}

static void input_prime(uint64_t base, struct virtq_mem *vq, struct input_ev *evs) {
    for (uint16_t i = 0; i < Q_NUM; i++) {
        vq->desc[i].addr = (uint64_t)(uintptr_t)&evs[i];
        vq->desc[i].len = (uint32_t)sizeof(struct input_ev);
        vq->desc[i].flags = DESC_F_WRITE;
        vq->desc[i].next = 0;
        vq->avail.ring[i] = i;
    }
    barrier();
    vq->avail.idx = Q_NUM;
    barrier();
    mmio_w32(base, VIO_QUEUE_NOTIFY, 0U);
}

static uint32_t rgba(uint8_t r, uint8_t g, uint8_t b) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | 0xFF000000U;
}

static uint32_t bg_pixel(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (x < 2U || y < 2U || x + 2U >= w || y + 2U >= h) {
        return rgba(235, 226, 208);
    }
    if (y < (h >> 1)) {
        static const uint32_t bars[8] = {
            0xFFD8E6F2U, 0xFF4CC6E8U, 0xFFD9C93CU, 0xFF54C072U,
            0xFFD264B8U, 0xFF565CE0U, 0xFFD6783AU, 0xFF2E2A26U,
        };
        uint32_t idx = (x * 8U) / w;
        if (idx > 7U) idx = 7U;
        return bars[idx];
    }
    if (y + 12U >= h) {
        return rgba(32, 30, 28);
    }
    uint32_t chk = ((x >> 4) ^ (y >> 4)) & 1U;
    return chk ? rgba(48, 44, 40) : rgba(62, 57, 52);
}

static void draw_background(uint32_t *fb, uint32_t w, uint32_t h) {
    static const uint32_t bars[8] = {
        0xFFD8E6F2U, 0xFF4CC6E8U, 0xFFD9C93CU, 0xFF54C072U,
        0xFFD264B8U, 0xFF565CE0U, 0xFFD6783AU, 0xFF2E2A26U,
    };
    uint32_t half_h = h >> 1;
    uint32_t c_border = rgba(235, 226, 208);
    uint32_t c_dark = rgba(48, 44, 40);
    uint32_t c_lite = rgba(62, 57, 52);
    uint32_t c_bar = rgba(32, 30, 28);
    uint32_t bw = w >> 3;
    if (bw == 0U) bw = 1U;

    for (uint32_t y = 0; y < h; y++) {
        uint32_t *row = fb + y * w;
        if (y < 2U || y + 2U >= h) {
            uint64_t pair = ((uint64_t)c_border << 32) | c_border;
            uint64_t *r64 = (uint64_t *)(void *)row;
            for (uint32_t i = 0; i < (w >> 1); i++) r64[i] = pair;
            continue;
        }
        if (y < half_h) {
            for (uint32_t b = 0; b < 8U; b++) {
                uint32_t x0 = b * bw;
                uint32_t x1 = (b == 7U) ? w : (x0 + bw);
                uint32_t px = bars[b];
                uint64_t pair = ((uint64_t)px << 32) | px;
                uint32_t x = x0;
                while (x + 2U <= x1) {
                    *(uint64_t *)(void *)(row + x) = pair;
                    x += 2U;
                }
                if (x < x1) row[x] = px;
            }
        } else if (y + 12U >= h) {
            uint64_t pair = ((uint64_t)c_bar << 32) | c_bar;
            uint64_t *r64 = (uint64_t *)(void *)row;
            for (uint32_t i = 0; i < (w >> 1); i++) r64[i] = pair;
        } else {
            uint32_t yblk = (y >> 4) & 1U;
            uint64_t p0 = ((uint64_t)(yblk ? c_lite : c_dark) << 32) | (yblk ? c_lite : c_dark);
            uint64_t p1 = ((uint64_t)(yblk ? c_dark : c_lite) << 32) | (yblk ? c_dark : c_lite);
            uint64_t *r64 = (uint64_t *)(void *)row;
            uint32_t pairs = w >> 1;
            for (uint32_t i = 0; i < pairs; i++) {
                r64[i] = ((i >> 3) & 1U) ? p0 : p1;
            }
        }
        row[0] = c_border;
        row[1] = c_border;
        row[w - 2U] = c_border;
        row[w - 1U] = c_border;
    }
}

static void restore_rect(uint32_t *fb, uint32_t w, uint32_t h, uint32_t rx, uint32_t ry, uint32_t rw, uint32_t rh) {
    for (uint32_t dy = 0; dy < rh; dy++) {
        uint32_t y = ry + dy;
        if (y >= h) break;
        uint32_t *row = fb + y * w;
        for (uint32_t dx = 0; dx < rw; dx++) {
            uint32_t x = rx + dx;
            if (x >= w) break;
            row[x] = bg_pixel(x, y, w, h);
        }
    }
}

static void draw_box(uint32_t *fb, uint32_t w, uint32_t h, uint32_t bx, uint32_t by, uint32_t frame) {
    uint32_t edge = rgba(255, 250, 240);
    uint32_t fill = (frame & 16U) ? rgba(236, 112, 58) : rgba(244, 152, 66);
    for (uint32_t dy = 0; dy < BOX_SZ; dy++) {
        uint32_t y = by + dy;
        if (y >= h) break;
        uint32_t *row = fb + y * w;
        for (uint32_t dx = 0; dx < BOX_SZ; dx++) {
            uint32_t x = bx + dx;
            if (x >= w) break;
            row[x] = (dx < 2U || dy < 2U || dx + 2U >= BOX_SZ || dy + 2U >= BOX_SZ) ? edge : fill;
        }
    }
}

static void poll_input(uint64_t base, struct virtq_mem *vq, struct input_ev *evs,
                       uint16_t *last_used, int32_t *bx, int32_t *by,
                       uint32_t w, uint32_t h, int *manual) {
    uint32_t isr = mmio_r32(base, VIO_IRQ_STATUS);
    if (isr) mmio_w32(base, VIO_IRQ_ACK, isr);
    barrier();
    uint16_t cur = *(volatile uint16_t *)&vq->used.idx;
    if (cur == *last_used) return;
    while (*last_used != cur) {
        uint16_t slot = *last_used & (Q_NUM - 1U);
        uint32_t id = vq->used.ring[slot].id & (Q_NUM - 1U);
        struct input_ev ev = evs[id];
        if (ev.type == EV_KEY && ev.value != 0) {
            *manual = 1;
            if (ev.code == 103U || ev.code == 17U) *by -= 8;
            if (ev.code == 108U || ev.code == 31U) *by += 8;
            if (ev.code == 105U || ev.code == 30U) *bx -= 8;
            if (ev.code == 106U || ev.code == 32U) *bx += 8;
        } else if (ev.type == EV_REL) {
            *manual = 1;
            if (ev.code == 0U) *bx += ev.value;
            if (ev.code == 1U) *by += ev.value;
        } else if (ev.type == EV_ABS) {
            *manual = 1;
            int32_t v = ev.value < 0 ? 0 : ev.value;
            uint32_t mx = (ev.code == 0U) ? g_ptr_abs_max_x : g_ptr_abs_max_y;
            uint32_t uv = (uint32_t)v;
            if (uv > mx) uv = mx;
            if (ev.code == 0U) *bx = (int32_t)((uint64_t)uv * (uint64_t)(w > 0U ? w - 1U : 0U) / (uint64_t)mx);
            if (ev.code == 1U) *by = (int32_t)((uint64_t)uv * (uint64_t)(h > 0U ? h - 1U : 0U) / (uint64_t)mx);
        }
        uint16_t aslot = vq->avail.idx & (Q_NUM - 1U);
        vq->avail.ring[aslot] = (uint16_t)id;
        barrier();
        vq->avail.idx++;
        (*last_used)++;
    }
    barrier();
    mmio_w32(base, VIO_QUEUE_NOTIFY, 0U);
}

static void clamp_box(int32_t *bx, int32_t *by, uint32_t w, uint32_t h) {
    int32_t max_x = (int32_t)(w - BOX_SZ - 4U);
    int32_t max_y = (int32_t)(h - BOX_SZ - 16U);
    if (max_x < 4) max_x = 4;
    if (max_y < 4) max_y = 4;
    if (*bx < 4) *bx = 4;
    if (*by < 4) *by = 4;
    if (*bx > max_x) *bx = max_x;
    if (*by > max_y) *by = max_y;
}

static void flush_gpu(uint32_t x, uint32_t y, uint32_t rw, uint32_t rh, uint32_t stride_px) {
    zero_mem(g_cmd_req, 56U);
    w_u32(g_cmd_req, 0, GPU_TRANSFER_TO_HOST_2D);
    w_u32(g_cmd_req, 24, x);
    w_u32(g_cmd_req, 28, y);
    w_u32(g_cmd_req, 32, rw);
    w_u32(g_cmd_req, 36, rh);
    w_u64(g_cmd_req, 40, (uint64_t)(y * stride_px + x) * 4ULL);
    w_u32(g_cmd_req, 48, 1U);
    gpu_send(56U, 24U);

    zero_mem(g_cmd_req, 48U);
    w_u32(g_cmd_req, 0, GPU_RESOURCE_FLUSH);
    w_u32(g_cmd_req, 24, x);
    w_u32(g_cmd_req, 28, y);
    w_u32(g_cmd_req, 32, rw);
    w_u32(g_cmd_req, 36, rh);
    w_u32(g_cmd_req, 40, 1U);
    gpu_send(48U, 24U);
}

void demo_main(void) __attribute__((noreturn, used));
void demo_main(void) {
    uart_puts("GONDELI_GUI_DEMO_OK\n");

    uint32_t w = 320U;
    uint32_t h = 240U;
    uint64_t fb_addr = (uint64_t)(RAM_BASE + 0x00300000ULL);
    int has_gpu = 0;
#if PROBE_VIRTIO
    has_gpu = virtio_init_q0(GPU_BASE, VIO_DEV_GPU, &g_gpu_q);
#endif
    if (has_gpu) {
        zero_mem(g_cmd_req, 24U);
        zero_mem(g_cmd_resp, 24U + 24U);
        w_u32(g_cmd_req, 0, GPU_GET_DISPLAY_INFO);
        gpu_send(24U, 24U + 16U * 24U);
        if (r_u32(g_cmd_resp, 0) == GPU_RESP_DISPLAY_INFO) {
            uint32_t dw = r_u32(g_cmd_resp, 24U + 8U);
            uint32_t dh = r_u32(g_cmd_resp, 24U + 12U);
            if (dw >= 64U && dw <= MAX_W && dh >= 64U && dh <= MAX_H) {
                w = dw & ~1U;
                h = dh & ~1U;
            }
        }
        zero_mem(g_cmd_req, 40U);
        w_u32(g_cmd_req, 0, GPU_RESOURCE_CREATE_2D);
        w_u32(g_cmd_req, 24, 1U);
        w_u32(g_cmd_req, 28, GPU_FMT_R8G8B8A8);
        w_u32(g_cmd_req, 32, w);
        w_u32(g_cmd_req, 36, h);
        gpu_send(40U, 24U);

        zero_mem(g_cmd_req, 48U);
        w_u32(g_cmd_req, 0, GPU_RESOURCE_ATTACH_BACKING);
        w_u32(g_cmd_req, 24, 1U);
        w_u32(g_cmd_req, 28, 1U);
        w_u64(g_cmd_req, 32, fb_addr);
        w_u32(g_cmd_req, 40, w * h * 4U);
        gpu_send(48U, 24U);

        zero_mem(g_cmd_req, 48U);
        w_u32(g_cmd_req, 0, GPU_SET_SCANOUT);
        w_u32(g_cmd_req, 24, 0U);
        w_u32(g_cmd_req, 28, 0U);
        w_u32(g_cmd_req, 32, w);
        w_u32(g_cmd_req, 36, h);
        w_u32(g_cmd_req, 40, 0U);
        w_u32(g_cmd_req, 44, 1U);
        gpu_send(48U, 24U);
    } else {
        fb_addr = (uint64_t)SIMPLEFB_BASE;
    }

    int has_kbd = 0;
    int has_ptr = 0;
#if PROBE_INPUT
    has_kbd = virtio_init_q0(KBD_BASE, VIO_DEV_INPUT, &g_kbd_q);
    if (has_kbd) input_prime(KBD_BASE, &g_kbd_q, g_kbd_evs);
    has_ptr = virtio_init_q0(PTR_BASE, VIO_DEV_INPUT, &g_ptr_q);
    if (has_ptr) {
        g_ptr_abs_max_x = input_read_abs_max(PTR_BASE, 0U);
        g_ptr_abs_max_y = input_read_abs_max(PTR_BASE, 1U);
        input_prime(PTR_BASE, &g_ptr_q, g_ptr_evs);
    }
#endif

    uint32_t *fb = (uint32_t *)(uintptr_t)fb_addr;
    draw_background(fb, w, h);

    int32_t bx = (int32_t)(w >> 1) - (int32_t)(BOX_SZ >> 1);
    int32_t by = (int32_t)(h >> 1) - (int32_t)(BOX_SZ >> 1);
    int32_t vx = 3;
    int32_t vy = 2;
    int manual = 0;
    uint32_t frame = 0;
    uint32_t prev_bx = (uint32_t)bx;
    uint32_t prev_by = (uint32_t)by;
    uint32_t prev_bar = 4U;

    draw_box(fb, w, h, prev_bx, prev_by, frame);
    if (has_gpu) flush_gpu(0U, 0U, w, h, w);
    uart_puts("GONDELI_GUI_FRAME_READY\n");

    for (;;) {
        frame++;
        if (!manual) {
            bx += vx;
            by += vy;
            if (bx <= 4 || bx >= (int32_t)(w - BOX_SZ - 4U)) vx = -vx;
            if (by <= 4 || by >= (int32_t)(h - BOX_SZ - 16U)) vy = -vy;
        }
        clamp_box(&bx, &by, w, h);

        restore_rect(fb, w, h, prev_bx, prev_by, BOX_SZ, BOX_SZ);
        draw_box(fb, w, h, (uint32_t)bx, (uint32_t)by, frame);

        uint32_t bar_span = (w > 16U) ? (w - 16U) : 1U;
        uint32_t bar_x = 4U + ((frame * 4U) % bar_span);
        uint32_t bar_y = h - 9U;
        uint32_t c_bg = rgba(32, 30, 28);
        uint32_t c_fg = rgba(102, 204, 138);
        for (uint32_t dy = 0; dy < 5U; dy++) {
            uint32_t *row = fb + (bar_y + dy) * w;
            for (uint32_t dx = 0; dx < 8U; dx++) {
                row[prev_bar + dx] = c_bg;
                row[bar_x + dx] = c_fg;
            }
        }
        prev_bx = (uint32_t)bx;
        prev_by = (uint32_t)by;
        prev_bar = bar_x;

        if (has_gpu) flush_gpu(0U, 0U, w, h, w);

        for (uint32_t tick = 0; tick < 8000U; tick++) {
            if ((tick & 63U) == 0U) {
                int ch = uart_getc_nonblock();
                if (ch >= 0) {
                    uart_putc((char)ch);
                    if (ch == 'w' || ch == 'W') { manual = 1; by -= 8; }
                    else if (ch == 's' || ch == 'S') { manual = 1; by += 8; }
                    else if (ch == 'a' || ch == 'A') { manual = 1; bx -= 8; }
                    else if (ch == 'd' || ch == 'D') { manual = 1; bx += 8; }
                    else if (ch == 'r' || ch == 'R') { manual = 0; }
                }
                if (has_kbd) poll_input(KBD_BASE, &g_kbd_q, g_kbd_evs, &g_kbd_used_idx, &bx, &by, w, h, &manual);
                if (has_ptr) poll_input(PTR_BASE, &g_ptr_q, g_ptr_evs, &g_ptr_used_idx, &bx, &by, w, h, &manual);
            }
        }
    }
}
