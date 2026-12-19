"""Offline host-compiled tests for RM-backed 0x00da semsurf waiters and signaling."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^;]*?\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is None:
        raise AssertionError(f"function not found: {signature_prefix}")
    return match.group(0)


class ModesetSemSurfRmTests(unittest.TestCase):
    def test_rm_backed_and_local_semsurf_lifecycle(self) -> None:
        source = MODESET_C.read_text(encoding="utf-8")
        fns = "\n\n".join(
            extract_function(source, sig)
            for sig in (
                "static void kms_semsurf_put(",
                "static void kms_semsurf_waiter_put(",
                "static u64 kms_semsurf_read_slot_io(",
                "static u64 kms_semsurf_read_slot_locked(",
                "static bool kms_semsurf_atomic_raise_u64(",
                "static void kms_semsurf_write_slot_io(",
                "static void kms_semsurf_write_slot_locked(",
                "static bool kms_semsurf_raise_slot_checked_io(",
                "static bool kms_semsurf_raise_slot_io(",
                "static bool kms_semsurf_advance_slot_checked_locked(",
                "static bool kms_semsurf_advance_slot_locked(",
                "static void kms_semsurf_link_local(",
                "static void kms_semsurf_unlink_local(",
                "static void kms_semsurf_fire_ready_locked(",
                "static void kms_semsurf_dispatch_ready(",
                "static void kms_semsurf_rm_callback_ex(",
                "static void kms_semsurf_release_unconfirmed_waiters(",
                "static bool kms_semsurf_queue_pending(",
                "static void kms_drain_pending_semsurfs(",
                "static void kms_settle_client_pending_semsurfs(",
                "static void kms_semsurf_destroy(",
                "static u64 kms_semsurf_read(",
                "static void kms_semsurf_publish_unlock(",
                "static int kms_semsurf_signal(",
                "static struct nv_rs_kms_semsurf_waiter *kms_semsurf_alloc_auto_update_waiter(",
                "static void kms_semsurf_release_rm_reservation(",
                "static struct nv_rs_kms_semsurf_waiter *\nkms_semsurf_reserve_auto_update_waiter(",
                "static void kms_semsurf_free_auto_update_waiter(",
                "static int kms_semsurf_auto_update_reserved(",
                "static void kms_semsurf_cancel_auto_updates(",
                "static int kms_semsurf_arm(",
                "int nv_rs_kms_semsurf_advance(",
                "static int kms_semsurf_register_waiter(",
                "static bool kms_semsurf_cancel_waiter(",
                "bool nv_rs_kms_semsurf_cancel_advances(",
            )
        )

        harness = (
            r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef void (*nv_rs_kms_semsurf_cb_t)(void *ctx, u32 status);

#define GFP_KERNEL 0
#define U32_MAX 0xffffffffU
#define U64_MAX (~0ULL)
#define NV_KMS_H_DEVICE    0x00080001U
#define NV_KMS_H_SUBDEVICE 0x00080002U
#define NV_SEMSURF_CMD_REGISTER_WAITER   0x00da0003U
#define NV_SEMSURF_CMD_SET_VALUE         0x00da0004U
#define NV_SEMSURF_CMD_UNREGISTER_WAITER 0x00da0005U
#define NV_ERR_BUSY_RETRY                0x00000003U
#define NV_ERR_INSUFFICIENT_RESOURCES    0x0000001aU
#define NV_ERR_NO_MEMORY                 0x00000051U
#define NV_ERR_OBJECT_NOT_FOUND          0x00000057U
#define NV_RM_STATUS_ALREADY_SIGNALLED   0x0000007bU
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define PTR_ERR(p) ((long)(intptr_t)(p))
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095L)
#define KMS_SEMSURF_STRIDE               32ULL
#define KMS_SEMSURF_MAX_SUBMITTED_OFF    0x18ULL
#define KMS_SEMSURF_MAX_WAITERS          256U
#define KMS_SEMSURF_MAX_SW_ADVANCES      32768U
#define KMS_SEMSURF_FIRE_PASS_BUDGET     16U
#define NV_RS_KMS_SEMSURF_READY_ONLY     ((struct nv_rs_kms_semsurf_waiter *)(unsigned long)1UL)

#define rmb() do { } while (0)
#define wmb() do { } while (0)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) do { (x) = (v); } while (0)
static int fail_cmpxchg32_count;
static inline u32 test_cmpxchg32(u32 *ptr, u32 o, u32 n)
{
    if (fail_cmpxchg32_count > 0) {
        fail_cmpxchg32_count--;
        return o ^ 1U;
    }
    return __sync_val_compare_and_swap(ptr, o, n);
}
#define cmpxchg(ptr, o, n) test_cmpxchg32((ptr), (o), (n))
#define cmpxchg64(ptr, o, n) __sync_val_compare_and_swap((ptr), (o), (n))

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->next = h; n->prev = h->prev; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_move_tail(struct list_head *e, struct list_head *h) {
    list_del_init(e); list_add_tail(e, h);
}
static inline void list_splice_init(struct list_head *l, struct list_head *h) {
    if (l->next == l) return;
    l->next->prev = h; l->prev->next = h->next;
    h->next->prev = l->prev; h->next = l->next;
    INIT_LIST_HEAD(l);
}
static inline void list_splice_tail(struct list_head *l, struct list_head *h) {
    if (l->next == l) return;
    l->next->prev = h->prev; h->prev->next = l->next;
    l->prev->next = h; h->prev = l->prev;
}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
static unsigned visits;
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, typeof(*pos), member), \
         n = container_of(pos->member.next, typeof(*pos), member); \
         &pos->member != (head) && (++visits, 1); \
         pos = n, n = container_of(n->member.next, typeof(*n), member))

typedef int spinlock_t;
#define spin_lock(l) do { (void)(l); } while (0)
#define spin_unlock(l) do { (void)(l); } while (0)
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)
typedef int mutex_t;
static mutex_t nv_rs_kms_lock;
static mutex_t nv_rs_kms_pending_semsurf_lock;
#define mutex_lock(l) do { (void)(l); } while (0)
#define mutex_unlock(l) do { (void)(l); } while (0)
static unsigned claimed_writes, retry_sleeps;
static inline void usleep_range(unsigned long min, unsigned long max) { (void)min; (void)max; retry_sleeps++; }
static unsigned long nv_rs_modeset_semsurf_io_lock(void) { return 0; }
static void nv_rs_modeset_semsurf_io_unlock(unsigned long flags) { (void)flags; }
struct page;
struct hrtimer { int dummy; };
struct delayed_work { int dummy; };
static struct delayed_work nv_rs_kms_semsurf_retry_work;
static int retry_work_scheduled;
static inline unsigned long msecs_to_jiffies(unsigned int m) { return m; }
static inline bool schedule_delayed_work(struct delayed_work *w, unsigned long delay) {
    (void)w; (void)delay; retry_work_scheduled++; return true;
}
static inline int hrtimer_cancel(struct hrtimer *t) { (void)t; return 0; }
static inline bool cancel_delayed_work_sync(struct delayed_work *w) { (void)w; return false; }
typedef struct { int v; } refcount_t;
static inline void refcount_set(refcount_t *r, int v) { r->v = v; }
static inline void refcount_inc(refcount_t *r) { r->v++; }
static inline bool refcount_dec_and_test(refcount_t *r) { assert(r->v > 0); return --r->v == 0; }
typedef struct { long v; } atomic_long_t;
#define ATOMIC_LONG_INIT(x) { (x) }
static inline long atomic_long_inc_return(atomic_long_t *a) { return ++a->v; }
static int live_allocs;
static int mod_refs;
static int dma_released_clients;
static u32 last_dma_released_gpu;
static u32 last_dma_released_client;
#define THIS_MODULE ((void *)0x1)
static inline bool try_module_get(void *m) { (void)m; mod_refs++; return true; }
static inline void module_put(void *m) { (void)m; assert(mod_refs > 0); mod_refs--; }
static void nv_rs_modeset_dma_release_client(u32 gpu_id, u32 h_client) {
    dma_released_clients++;
    last_dma_released_gpu = gpu_id;
    last_dma_released_client = h_client;
}
static void *kzalloc(size_t sz, int gfp) { (void)gfp; live_allocs++; return calloc(1, sz); }
static void kfree(void *p) { if (p) { live_allocs--; free(p); } }
static void kvfree(void *p) { free(p); }

struct nv_rs_kms_device { int dummy; };
struct nv_rs_kms_pending_semsurf {
    struct list_head link;
    u32 gpu_id;
    u32 rm_client;
    u32 rm_semsurf_handle;
    u32 rm_sem_mem_handle;
    u32 rm_max_mem_handle;
    struct list_head unconfirmed_waiters;
    u32 retries;
};
static LIST_HEAD(nv_rs_kms_pending_semsurfs);
struct nv_rs_rm_kernel_cb_ex {
    void (*func)(void *arg, void *data, u32 h_event, u32 data_val, u32 status);
    void *arg;
};
struct nv_rs_kms_semsurf_waiter {
    struct list_head link;
    struct nv_rs_kms_semsurf *ss;
    struct nv_rs_rm_kernel_cb_ex kcb;
    refcount_t refs;
    unsigned long id;
    u64 index;
    u64 wait_value;
    u64 post;
    u64 new_value;
    nv_rs_kms_semsurf_cb_t cb;
    void *ctx;
    bool has_new_value;
    bool armed;
    bool rm_backed;
    bool canceling;
    bool rm_ref_dropped;
    bool slot_reserved;
    bool rm_reserved;
    bool rm_mod_pinned;
};
static atomic_long_t nv_rs_kms_waiter_id_gen = ATOMIC_LONG_INIT(0);
struct nv_rs_kms_semsurf {
    spinlock_t lock;
    refcount_t refs;
    u64 *values;
    u64 count;
    struct nv_rs_kms_pending_semsurf *pending_free;
    u32 gpu_id;
    u32 rm_client;
    u32 rm_semsurf_handle;
    u32 rm_sem_mem_handle;
    u32 rm_max_mem_handle;
    struct page **sem_pages;
    u32 sem_page_count;
    u64 sem_size;
    u64 sem_pin_token;
    u8 *sem_va;
    struct page **max_pages;
    u32 max_page_count;
    u64 max_size;
    u64 max_pin_token;
    u8 *max_va;
    bool max_same_as_sem;
    bool is_64bit;
    bool destroying;
    u32 waiter_count;
    struct hrtimer poll_timer;
    struct delayed_work poll_work;
    struct list_head waiters;
    struct nv_rs_kms_semsurf_waiter *last_advance;
};

static int continuation_scheduled_count;
static void kms_semsurf_schedule_continuation_locked(struct nv_rs_kms_semsurf *ss)
{
    (void)ss;
    continuation_scheduled_count++;
}

static void kms_semsurf_arm_poll_locked(struct nv_rs_kms_semsurf *ss)
{
    (void)ss;
}

static int pages_released_count;
static void kms_semsurf_release_pages(struct page **pages, u32 page_count,
                                      u8 *va, u64 pin_token)
{
    if (pages || page_count || va || pin_token)
        pages_released_count++;
}

static u32 next_ctrl_rc;
static u32 next_free_rc;
static u32 fail_free_handle;
static u32 fail_free_rc;
static int next_read_rc;
static u64 rm_slots[8];
static u32 last_ctrl_cmd, last_ctrl_size;
static u64 last_ctrl_words[4];
static int ctrl_unreg_calls;
static u32 free_order[64];
static int free_count;
static int rm_handles_live;
static int root_client_frees;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size)
{
    assert(h_client == 0xc1d00001U && h_object == 0x000b0001U);
    last_ctrl_cmd = cmd;
    last_ctrl_size = size;
    if (cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER)
        ctrl_unreg_calls++;
    memset(last_ctrl_words, 0, sizeof(last_ctrl_words));
    memcpy(last_ctrl_words, params, size <= sizeof(last_ctrl_words) ? size : sizeof(last_ctrl_words));
    if (cmd == NV_SEMSURF_CMD_SET_VALUE && next_ctrl_rc == 0U && last_ctrl_words[0] < 8ULL)
        rm_slots[last_ctrl_words[0]] = last_ctrl_words[1];
    if (cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER && claimed_writes) {
        claimed_writes--;
        return NV_ERR_BUSY_RETRY;
    }
    return next_ctrl_rc;
}

static int nv_rs_modeset_read_semsurf(u32 h_client, u32 h_semsurf, u64 index, u64 *out_value)
{
    assert(h_client == 0xc1d00001U && h_semsurf == 0x000b0001U);
    if (next_read_rc != 0)
        return next_read_rc;
    if (index >= 8ULL)
        return -EINVAL;
    *out_value = rm_slots[index];
    return 0;
}

static u32 kms_rm_free_status(u32 h_client, u32 h_parent, u32 h_obj)
{
    u32 rc = (fail_free_handle != 0U && h_obj == fail_free_handle) ? fail_free_rc : next_free_rc;
    if (free_count < (int)(sizeof(free_order) / sizeof(free_order[0])))
        free_order[free_count++] = h_obj;
    if (h_parent == 0U && h_obj == h_client) {
        root_client_frees++;
        return 0U;
    }
    if (rc == 0U || rc == 0x57U)
        rm_handles_live--;
    return rc;
}

"""
            + fns
            + r"""

static int cb_fired;
static void *cb_ctx_seen;
static u32 cb_status_seen;
static void test_cb(void *ctx, u32 status) { cb_fired++; cb_ctx_seen = ctx; cb_status_seen = status; }

int main(void)
{
    struct nv_rs_kms_device dev = { 0 };
    struct nv_rs_kms_semsurf *ss = kzalloc(sizeof(*ss), GFP_KERNEL);
    refcount_set(&ss->refs, 1);
    ss->values = calloc(4, sizeof(u64));
    ss->count = 4;
    ss->rm_client = 0xc1d00001U;
    ss->rm_semsurf_handle = 0x000b0001U;
    ss->rm_sem_mem_handle = 0x000b0002U;
    ss->rm_max_mem_handle = 0x000b0003U;
    INIT_LIST_HEAD(&ss->waiters);

    /* 1. REGISTER_WAITER -> NV_OK (0) then simulated GPU IRQ fires kcb.func. */
    struct nv_rs_kms_semsurf_waiter *w = NULL;
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 2, 42, test_cb, (void *)0x1234, &w) == 0);
    assert(w != NULL);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER && last_ctrl_size == 32U);
    assert(last_ctrl_words[0] == 2ULL && last_ctrl_words[1] == 42ULL && last_ctrl_words[2] == 0ULL);
    struct nv_rs_rm_kernel_cb_ex *kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    assert(kcb && kcb->func == kms_semsurf_rm_callback_ex);
    kcb->func(kcb->arg, NULL, 0, 0, 0);
    assert(cb_fired == 1 && cb_ctx_seen == (void *)0x1234);

    /* 2. REGISTER_WAITER -> NV_ERR_ALREADY_SIGNALLED (0x7b) returns 1 and frees waiter. */
    w = (void *)0xdead;
    next_ctrl_rc = NV_RM_STATUS_ALREADY_SIGNALLED;
    assert(kms_semsurf_register_waiter(ss, 2, 42, test_cb, NULL, &w) == 1);
    assert(w == NULL);

    /* 3. REGISTER_WAITER -> NV_OK, then CANCEL succeeds via 0x00da0005. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 3, 99, test_cb, (void *)0x5678, &w) == 0);
    assert(kms_semsurf_cancel_waiter(ss, w) == true);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER && last_ctrl_size == 24U);
    assert(last_ctrl_words[0] == 3ULL && last_ctrl_words[1] == 99ULL);

    /* 4. CANCEL racing with in-flight callback (0x00da0005 returns 0x57): returns false,
     *    waiter stays alive until callback executes without UAF. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 1, 7, test_cb, (void *)0x9999, &w) == 0);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    next_ctrl_rc = 0x57U;
    assert(kms_semsurf_cancel_waiter(ss, w) == false);
    kcb->func(kcb->arg, NULL, 0, 0, 0x59U);
    assert(cb_fired == 2 && cb_ctx_seen == (void *)0x9999 && cb_status_seen == 0x59U);

    /* 5. SET_VALUE (0x00da0004) forwards to RM, kms_semsurf_read reads RM backing,
     *    and BUSY_RETRY maps to -EAGAIN. */
    next_ctrl_rc = 0U;
    next_read_rc = 0;
    assert(kms_semsurf_signal(ss, 2, 100) == 0);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_SET_VALUE && last_ctrl_size == 16U);
    assert(last_ctrl_words[0] == 2ULL && last_ctrl_words[1] == 100ULL);
    assert(kms_semsurf_read(ss, 2) == 100ULL);
    assert(kms_semsurf_read(ss, 0) == 0ULL);
    /* RM-backed read consults RM even past local ss->count (ss->count == 4). */
    rm_slots[6] = 777ULL;
    assert(kms_semsurf_read(ss, 6) == 777ULL);
    next_read_rc = -EAGAIN;
    assert(kms_semsurf_read(ss, 2) == 0ULL);
    next_read_rc = 0;
    next_ctrl_rc = NV_ERR_BUSY_RETRY;
    assert(kms_semsurf_signal(ss, 2, 101) == -EAGAIN);

    /* Imported waits must register the pair, even if the input fence is ready. */
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == -EAGAIN);
    next_ctrl_rc = 0U;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER && last_ctrl_size == 32U);
    assert(last_ctrl_words[0] == 2 && last_ctrl_words[1] == 101);
    assert(last_ctrl_words[2] == 102 && last_ctrl_words[3] != 0);
    u64 cookie = last_ctrl_words[3];
    next_ctrl_rc = 0x51;
    assert(!nv_rs_kms_semsurf_cancel_advances(ss));
    claimed_writes = 2;
    next_ctrl_rc = 0;
    assert(nv_rs_kms_semsurf_cancel_advances(ss));
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER);
    assert(last_ctrl_words[0] == 2 && last_ctrl_words[1] == 101);
    assert(last_ctrl_words[2] == cookie);
    assert(!claimed_writes && retry_sleeps == 2);

    /* A completed write may still have a callback in flight. */
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    claimed_writes = 1;
    next_ctrl_rc = 0x57U;
    assert(nv_rs_kms_semsurf_cancel_advances(ss));
    assert(!claimed_writes && retry_sleeps == 3);
    kcb->func(kcb->arg, NULL, 0, 0, 0);
    assert(ss->waiters.next == &ss->waiters);
    next_ctrl_rc = NV_ERR_NO_MEMORY;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == -ENOMEM);
    next_ctrl_rc = NV_RM_STATUS_ALREADY_SIGNALLED;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    next_ctrl_rc = 0;
    assert(rm_slots[2] == 100);
    assert(nv_rs_kms_semsurf_advance(ss, 2, 102, 102) == -EINVAL);
    assert(nv_rs_kms_semsurf_advance(ss, 2, 103, 102) == -EINVAL);

    /* 5b. Non-RM local surface continues to use ss->values directly. */
    struct nv_rs_kms_semsurf *local = kzalloc(sizeof(*local), GFP_KERNEL);
    refcount_set(&local->refs, 1);
    local->values = calloc(2, sizeof(u64));
    local->count = 2;
    INIT_LIST_HEAD(&local->waiters);
    assert(kms_semsurf_signal(local, 1, 55) == 0);
    assert(kms_semsurf_read(local, 1) == 55ULL);
    assert(kms_semsurf_read(local, 2) == 0ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 56, 57) == 0);
    assert(kms_semsurf_read(local, 1) == 55ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 55, 56) == 0);
    assert(kms_semsurf_read(local, 1) == 57ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 58, 59) == 0);
    assert(nv_rs_kms_semsurf_cancel_advances(local));
    assert(kms_semsurf_signal(local, 1, 58) == 0);
    assert(kms_semsurf_read(local, 1) == 58ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 55, 57) == 0);
    assert(kms_semsurf_read(local, 1) == 58ULL);
    visits = 0;
    for (u64 i = 20000; i; --i)
        assert(nv_rs_kms_semsurf_advance(local, 0, i, i + 1) == 0);
    assert(visits <= 20000);
    visits = 0;
    assert(nv_rs_kms_semsurf_advance(local, 0, 0, 1) == 0);
    assert(visits == 40000); /* once to publish and once to release */
    assert(kms_semsurf_read(local, 0) == 20001);
    assert(!local->last_advance);
    visits = 0;
    for (u64 i = 20002; i <= 40001; ++i)
        assert(nv_rs_kms_semsurf_advance(local, 0, i, i + 1) == 0);
    assert(visits == 0);
    assert(kms_semsurf_signal(local, 0, 20002) == 0);
    assert(kms_semsurf_read(local, 0) == 40002 && !local->last_advance);
    assert(nv_rs_kms_semsurf_advance(local, 0, 40003, 40004) == 0);
    assert(nv_rs_kms_semsurf_advance(local, 1, 60, 61) == 0);
    assert(kms_semsurf_signal(local, 0, 40003) == 0);
    assert(local->last_advance && local->last_advance->index == 1);
    assert(nv_rs_kms_semsurf_cancel_advances(local) && !local->last_advance);
    kms_semsurf_destroy(&dev, local);

    /* 5c. RM-backed auto-update passes unique &w->kcb cookie, retires on completion,
     *     frees immediately on ALREADY_SIGNALLED, preserves reserved waiter on BUSY_RETRY,
     *     and cancels by exact &w->kcb cookie without touching other waiters or UAFing. */
    struct nv_rs_kms_semsurf_waiter *res = kms_semsurf_alloc_auto_update_waiter();
    assert(res != NULL);
    next_ctrl_rc = NV_ERR_BUSY_RETRY;
    assert(kms_semsurf_auto_update_reserved(ss, 6, 10, 11, &res) == -EAGAIN);
    assert(res != NULL);
    next_ctrl_rc = 0U;
    assert(kms_semsurf_auto_update_reserved(ss, 6, 10, 11, &res) == 0);
    assert(res == NULL);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER && last_ctrl_size == 32U);
    assert(last_ctrl_words[0] == 6ULL && last_ctrl_words[1] == 10ULL && last_ctrl_words[2] == 11ULL);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    assert(kcb && kcb->func == kms_semsurf_rm_callback_ex);
    kcb->func(kcb->arg, NULL, 0, 0, 0); /* Retires and frees completed waiter. */

    res = kms_semsurf_alloc_auto_update_waiter();
    next_ctrl_rc = NV_RM_STATUS_ALREADY_SIGNALLED;
    assert(kms_semsurf_auto_update_reserved(ss, 6, 11, 12, &res) == 0);
    assert(res == NULL);

    next_ctrl_rc = 0U;
    assert(kms_semsurf_auto_update_reserved(ss, 6, 12, 13, NULL) == 0);
    u64 reg_cookie = last_ctrl_words[3];
    assert(reg_cookie != 0ULL);
    kms_semsurf_cancel_auto_updates(ss, 6);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER && last_ctrl_size == 24U);
    assert(last_ctrl_words[0] == 6ULL && last_ctrl_words[1] == 12ULL && last_ctrl_words[2] == reg_cookie);

    /* Racing in-flight callback during cancel_auto_updates (0x57): no UAF, freed on callback. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_auto_update_reserved(ss, 6, 13, 14, NULL) == 0);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    next_ctrl_rc = 0x57U;
    kms_semsurf_cancel_auto_updates(ss, 6);
    kcb->func(kcb->arg, NULL, 0, 0, 0);

    /* 5d. Multi-index cancel_auto_updates unregisters ONLY target index's cookie, leaving
     *     other index armed until its own callback fires. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_auto_update_reserved(ss, 5, 20, 21, NULL) == 0);
    u64 cookie_a = last_ctrl_words[3];
    assert(kms_semsurf_auto_update_reserved(ss, 7, 30, 31, NULL) == 0);
    u64 cookie_b = last_ctrl_words[3];
    assert(cookie_a != cookie_b);
    ctrl_unreg_calls = 0;
    kms_semsurf_cancel_auto_updates(ss, 5);
    assert(ctrl_unreg_calls == 1);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER);
    assert(last_ctrl_words[0] == 5ULL && last_ctrl_words[1] == 20ULL && last_ctrl_words[2] == cookie_a);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)cookie_b;
    kcb->func(kcb->arg, NULL, 0, 0, 0);

    /* 5e. Mapped 32-bit CAS exhaustion sets *out_ready = false so the waiter stays armed
     *     for a subsequent uncontested retry instead of retiring without raising the slot. */
    {
        u8 mapped_buf[64];
        memset(mapped_buf, 0, sizeof(mapped_buf));
        struct nv_rs_kms_semsurf *mapped = kzalloc(sizeof(*mapped), GFP_KERNEL);
        refcount_set(&mapped->refs, 1);
        mapped->values = calloc(2, sizeof(u64));
        mapped->count = 2;
        mapped->sem_va = mapped_buf;
        mapped->sem_size = sizeof(mapped_buf);
        mapped->max_va = mapped_buf;
        mapped->max_size = sizeof(mapped_buf);
        mapped->max_same_as_sem = true;
        mapped->is_64bit = false;
        INIT_LIST_HEAD(&mapped->waiters);
        *(u32 *)(mapped_buf + 0) = 10U;
        *(u64 *)(mapped_buf + KMS_SEMSURF_MAX_SUBMITTED_OFF) = 10ULL;

        /* Uncontested raise writes target and marks ready. */
        bool ready = false;
        fail_cmpxchg32_count = 0;
        assert(kms_semsurf_raise_slot_io(mapped, 0, 10ULL, 11ULL, &ready) == true);
        assert(ready == true && *(u32 *)(mapped_buf + 0) == 11U);

        /* Direct CAS exhaustion (16 attempts) sets *out_ready = false. */
        ready = true;
        fail_cmpxchg32_count = 16;
        assert(kms_semsurf_raise_slot_io(mapped, 0, 11ULL, 12ULL, &ready) == false);
        assert(ready == false && *(u32 *)(mapped_buf + 0) == 11U);

        /* Contested auto_update keeps waiter armed instead of retiring without writing. */
        fail_cmpxchg32_count = 32;
        assert(kms_semsurf_auto_update_reserved(mapped, 0, 11ULL, 12ULL, NULL) == 0);
        assert(*(u32 *)(mapped_buf + 0) == 11U);
        assert(mapped->waiters.next != &mapped->waiters);

        /* Later uncontested poll writes target and retires waiter. */
        LIST_HEAD(fired);
        fail_cmpxchg32_count = 0;
        kms_semsurf_fire_ready_locked(mapped, &fired);
        kms_semsurf_dispatch_ready(&fired);
        assert(*(u32 *)(mapped_buf + 0) == 12U);
        assert(mapped->waiters.next == &mapped->waiters);

        kms_semsurf_destroy(&dev, mapped);
    }

    /* 6. Destroy frees rm_semsurf_handle FIRST before memory handles and leaks 0 allocations. */
    rm_handles_live = 3;
    next_free_rc = 0U;
    kms_semsurf_destroy(&dev, ss);
    assert(free_count == 3);
    assert(free_order[0] == 0x000b0001U);
    assert(rm_handles_live == 0);
    assert(live_allocs == 0);

    /* 7. Failed 0x00da free (e.g. 0x65 timeout) releases KMS's own host page mappings/pins
     *    while leaving unconfirmed RM handles live (deferred to RM client teardown) and keeping
     *    armed waiter + ss alive until late RM callback completes without UAF. */
    {
        struct nv_rs_kms_semsurf *ss2 = kzalloc(sizeof(*ss2), GFP_KERNEL);
        refcount_set(&ss2->refs, 1);
        ss2->values = calloc(2, sizeof(u64));
        ss2->count = 2;
        ss2->rm_client = 0xc1d00001U;
        ss2->rm_semsurf_handle = 0x000b0001U;
        ss2->rm_sem_mem_handle = 0x000b0002U;
        ss2->sem_pin_token = 0x42ULL;
        INIT_LIST_HEAD(&ss2->waiters);

        next_ctrl_rc = 0U;
        assert(kms_semsurf_register_waiter(ss2, 1, 5, test_cb, (void *)0xbeef, &w) == 0);
        kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];

        free_count = 0;
        pages_released_count = 0;
        retry_work_scheduled = 0;
        rm_handles_live = 2;
        next_free_rc = 0x65U; /* RM free timeout: 0x00da stays alive */
        next_ctrl_rc = 0x57U; /* Unregister races with in-flight callback */
        kms_semsurf_destroy(&dev, ss2);
        assert(free_count == 1 && free_order[0] == 0x000b0001U);
        assert(retry_work_scheduled == 1);
        assert(pages_released_count == 1); /* KMS-owned pin/mapping released unconditionally. */
        assert(rm_handles_live == 2);      /* Unconfirmed RM handles queued for deferred retry. */
        assert(live_allocs == 3);          /* ss2, w (for late callback), and pending retry entry. */

        int prev_cb = cb_fired;
        kcb->func(kcb->arg, NULL, 0, 0, 0);
        assert(cb_fired == prev_cb); /* Destroyed waiter does not fire stale user callback. */
        assert(rm_handles_live == 2);
        assert(live_allocs == 3);    /* Pending record keeps waiter owner ref until confirmed FREE. */

        /* Deferred retry confirms 0x00da free, drops pending waiter ref, and releases alias. */
        next_free_rc = 0U;
        kms_drain_pending_semsurfs(false);
        assert(free_count == 3);
        assert(free_order[1] == 0x000b0001U && free_order[2] == 0x000b0002U);
        assert(rm_handles_live == 0);
        assert(live_allocs == 0);
    }

    /* 8. Confirmed deferred 0x00da FREE when RM purged the waiter without invoking callback
     *    releases the waiter & surface cleanly without leaking, and retries failed alias FREE. */
    {
        struct nv_rs_kms_semsurf *ss3 = kzalloc(sizeof(*ss3), GFP_KERNEL);
        refcount_set(&ss3->refs, 1);
        ss3->values = calloc(2, sizeof(u64));
        ss3->count = 2;
        ss3->rm_client = 0xc1d00001U;
        ss3->rm_semsurf_handle = 0x000b0001U;
        ss3->rm_sem_mem_handle = 0x000b0002U;
        INIT_LIST_HEAD(&ss3->waiters);

        next_ctrl_rc = 0U;
        assert(kms_semsurf_register_waiter(ss3, 1, 9, test_cb, (void *)0xcafe, &w) == 0);

        free_count = 0;
        rm_handles_live = 2;
        next_free_rc = 0x65U;
        next_ctrl_rc = 0x57U;
        kms_semsurf_destroy(&dev, ss3);
        assert(live_allocs == 3 && rm_handles_live == 2);

        /* First retry: 0x00da FREE succeeds (releasing w + ss3), but alias FREE fails (0x65)
         * so the pending record stays queued to retry the alias handle alone. */
        next_free_rc = 0U;
        fail_free_handle = 0x000b0002U;
        fail_free_rc = 0x65U;
        kms_drain_pending_semsurfs(false);
        assert(rm_handles_live == 1);
        assert(live_allocs == 1); /* Only pending record remains for alias retry. */

        /* Second retry: alias FREE succeeds and frees pending record. */
        fail_free_handle = 0U;
        kms_drain_pending_semsurfs(false);
        assert(rm_handles_live == 0);
        assert(live_allocs == 0);
    }

    /* 8b. Root client teardown settles pending entries for that client immediately. */
    {
        struct nv_rs_kms_semsurf *ss3b = kzalloc(sizeof(*ss3b), GFP_KERNEL);
        refcount_set(&ss3b->refs, 1);
        ss3b->values = calloc(2, sizeof(u64));
        ss3b->count = 2;
        ss3b->rm_client = 0xc1d00001U;
        ss3b->rm_semsurf_handle = 0x000b0001U;
        ss3b->rm_sem_mem_handle = 0x000b0002U;
        INIT_LIST_HEAD(&ss3b->waiters);

        next_ctrl_rc = 0U;
        assert(kms_semsurf_register_waiter(ss3b, 1, 11, test_cb, (void *)0xfeed, &w) == 0);

        free_count = 0;
        rm_handles_live = 2;
        next_free_rc = 0x65U;
        next_ctrl_rc = 0x57U;
        kms_semsurf_destroy(&dev, ss3b);
        assert(live_allocs == 3);

        kms_settle_client_pending_semsurfs(0xc1d00001U);
        assert(live_allocs == 0);
    }

    /* 8c. Module exit drain (drop_all=true) retries 0x00da FREE, unregisters remaining waiters,
     *     and falls back to freeing the owning root client so RM cannot invoke stale callbacks. */
    {
        struct nv_rs_kms_semsurf *ss3c = kzalloc(sizeof(*ss3c), GFP_KERNEL);
        refcount_set(&ss3c->refs, 1);
        ss3c->values = calloc(2, sizeof(u64));
        ss3c->count = 2;
        ss3c->gpu_id = 7U;
        ss3c->rm_client = 0xc1d00001U;
        ss3c->rm_semsurf_handle = 0x000b0001U;
        INIT_LIST_HEAD(&ss3c->waiters);

        next_ctrl_rc = 0U;
        assert(kms_semsurf_register_waiter(ss3c, 1, 13, test_cb, (void *)0xbabe, &w) == 0);
        assert(mod_refs == 1);

        free_count = 0;
        ctrl_unreg_calls = 0;
        root_client_frees = 0;
        dma_released_clients = 0;
        next_free_rc = 0x65U;
        next_ctrl_rc = 0x57U;
        kms_semsurf_destroy(&dev, ss3c);
        assert(live_allocs == 3);
        assert(mod_refs == 1); /* Module stays pinned while RM waiter is unconfirmed. */

        kms_drain_pending_semsurfs(true);
        assert(ctrl_unreg_calls >= 2);
        assert(root_client_frees == 1);
        assert(dma_released_clients == 1);
        assert(last_dma_released_gpu == 7U && last_dma_released_client == 0xc1d00001U);
        assert(mod_refs == 0);
        assert(live_allocs == 0);
    }

    /* 8d. Retained unconfirmed waiter pinning THIS_MODULE keeps retrying past 32 passes
     *     with bounded backoff and releases the pin once RM recovers. */
    {
        struct nv_rs_kms_semsurf *ss3d = kzalloc(sizeof(*ss3d), GFP_KERNEL);
        int pass;
        refcount_set(&ss3d->refs, 1);
        ss3d->values = calloc(2, sizeof(u64));
        ss3d->count = 2;
        ss3d->gpu_id = 3U;
        ss3d->rm_client = 0xc1d00001U;
        ss3d->rm_semsurf_handle = 0x000b0001U;
        INIT_LIST_HEAD(&ss3d->waiters);

        next_ctrl_rc = 0U;
        assert(kms_semsurf_register_waiter(ss3d, 1, 15, test_cb, (void *)0xd00d, &w) == 0);
        assert(mod_refs == 1);

        next_free_rc = 0x65U;
        next_ctrl_rc = 0x57U;
        kms_semsurf_destroy(&dev, ss3d);
        assert(mod_refs == 1);

        for (pass = 0; pass < 35; pass++) {
            int before = retry_work_scheduled;
            kms_drain_pending_semsurfs(false);
            assert(retry_work_scheduled == before + 1);
            assert(mod_refs == 1);
        }

        /* Once RM recovers, UNREGISTER_WAITER succeeds on regular retry and drops pin. */
        next_ctrl_rc = 0U;
        kms_drain_pending_semsurfs(false);
        assert(mod_refs == 0);
        next_free_rc = 0U;
        kms_drain_pending_semsurfs(false);
        assert(live_allocs == 0);
    }

    /* 9. Pre-reservation on unmapped RM-backed import admits the RM waiter slab slot
     *    before DRM acknowledges a deferred wait, rejects OOM immediately, and cleans up
     *    unused reservations on free or activation. */
    {
        struct nv_rs_kms_semsurf *ss4 = kzalloc(sizeof(*ss4), GFP_KERNEL);
        struct nv_rs_kms_semsurf_waiter *res;
        refcount_set(&ss4->refs, 1);
        ss4->values = calloc(2, sizeof(u64));
        ss4->count = 2;
        ss4->rm_client = 0xc1d00001U;
        ss4->rm_semsurf_handle = 0x000b0001U;
        INIT_LIST_HEAD(&ss4->waiters);

        /* 9a. RM slab OOM / per-client cap during pre-reservation rolls back KMS slot. */
        next_ctrl_rc = NV_ERR_NO_MEMORY;
        res = kms_semsurf_reserve_auto_update_waiter(ss4);
        assert(IS_ERR(res) && PTR_ERR(res) == -ENOMEM);
        assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER);
        assert(last_ctrl_words[0] == U64_MAX && last_ctrl_words[1] == 0ULL && last_ctrl_words[2] == 0ULL);
        assert(ss4->waiter_count == 0);
        assert(live_allocs == 1); /* Only ss4 */

        next_ctrl_rc = NV_ERR_INSUFFICIENT_RESOURCES;
        res = kms_semsurf_reserve_auto_update_waiter(ss4);
        assert(IS_ERR(res) && PTR_ERR(res) == -ENOSPC);
        assert(ss4->waiter_count == 0);
        assert(live_allocs == 1);

        /* 9b. Successful pre-reservation released unused issues UNREGISTER_WAITER(U64_MAX, 0, cookie). */
        next_ctrl_rc = 0U;
        res = kms_semsurf_reserve_auto_update_waiter(ss4);
        assert(!IS_ERR(res) && res->rm_reserved && res->slot_reserved);
        {
            u64 cookie = last_ctrl_words[3];
            assert(cookie == (u64)(uintptr_t)&res->kcb);
            assert(ss4->waiter_count == 1);
            kms_semsurf_free_auto_update_waiter(res);
            assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER);
            assert(last_ctrl_words[0] == U64_MAX && last_ctrl_words[1] == 0ULL);
            assert(last_ctrl_words[2] == cookie);
        }
        assert(ss4->waiter_count == 0);
        assert(live_allocs == 1);

        /* 9c. Successful pre-reservation consumed by auto_update_reserved releases placeholder with exact cookie. */
        next_ctrl_rc = 0U;
        res = kms_semsurf_reserve_auto_update_waiter(ss4);
        assert(!IS_ERR(res) && res->rm_reserved);
        {
            u64 cookie = last_ctrl_words[3];
            assert(cookie == (u64)(uintptr_t)&res->kcb);
            assert(kms_semsurf_auto_update_reserved(ss4, 1, 5, 6, &res) == 0);
            assert(res == NULL);
            assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER);
            assert(last_ctrl_words[0] == U64_MAX && last_ctrl_words[1] == 0ULL);
            assert(last_ctrl_words[2] == cookie);
        }

        next_free_rc = 0U;
        kms_semsurf_destroy(&dev, ss4);
        assert(live_allocs == 0);
    }
    return 0;
}
"""
        )

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_semsurf_rm"
            subprocess.run(
                ["cc", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
