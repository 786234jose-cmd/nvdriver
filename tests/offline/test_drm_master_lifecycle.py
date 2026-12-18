#!/usr/bin/env python3
"""Compiled-C regression tests for nvidia_rs_drm DRM master lifecycle (#1639, #1745).

Verifies:
1. Replacing a placeholder DRM device with a live GPU in nv_rs_drm_register_gpu()
   clears the placeholder's DRM master record before unplugging, so a delayed
   close/release of the old placeholder fd cannot wipe out the new device's master.
2. nv_rs_drm_cb_gpu_remove() clears the DRM master record before unplugging.
3. nv_rs_drm_atomic_commit() refuses to record a DRM master while removing == true.
4. nv_rs_drm_master_drop() clears the DRM master record and is wired on nv_rs_drm_driver.
"""

from pathlib import Path
import os
import re
import shlex
import subprocess
import tempfile
import unittest


DRM_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


def cc_cmd() -> list[str]:
    return shlex.split(os.environ.get("CC", "cc")) or ["cc"]


HARNESS_PREFIX = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;
typedef struct { int v; } atomic_t;
typedef struct { s64 v; } atomic64_t;
struct mutex { int dummy; };

#define GFP_KERNEL 0
#define unlikely(x) (x)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define NV_RS_KMS_MAX_HEADS 4U
struct work_struct { int dummy; };
struct delayed_work { struct work_struct work; };
#define INIT_WORK(w, fn) ((void)(w), (void)(fn))
#define INIT_DELAYED_WORK(w, fn) ((void)(w), (void)(fn))
static inline bool cancel_work_sync(struct work_struct *w) { (void)w; return false; }
static inline bool cancel_delayed_work(struct delayed_work *w) { (void)w; return false; }
static inline bool cancel_delayed_work_sync(struct delayed_work *w) { (void)w; return false; }
static inline void nv_rs_drm_evo_resume_work_fn(struct work_struct *w) { (void)w; }
static inline void nv_rs_drm_evo_hotplug_work_fn(struct work_struct *w) { (void)w; }
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095)
#define PTR_ERR(p) ((int)(intptr_t)(p))
#define pr_info(...) do { if (0) printf(__VA_ARGS__); } while (0)
#define pr_warn(...) do { if (0) printf(__VA_ARGS__); } while (0)

static inline void mutex_init(struct mutex *m) { m->dummy = 0; }
static inline void mutex_lock(struct mutex *m) { (void)m; }
static inline void mutex_unlock(struct mutex *m) { (void)m; }
static inline int atomic_read(const atomic_t *a) { return a->v; }
static inline void atomic_set(atomic_t *a, int v) { a->v = v; }
static inline int atomic_xchg(atomic_t *a, int v) { int old = a->v; a->v = v; return old; }
static inline s64 atomic64_read(const atomic64_t *a) { return a->v; }
static inline void atomic64_set(atomic64_t *a, s64 v) { a->v = v; }
static inline s64 atomic64_xchg(atomic64_t *a, s64 v) { s64 old = a->v; a->v = v; return old; }
static inline void *kzalloc(size_t sz, int flags) { (void)flags; return calloc(1, sz); }
static inline void kfree(void *p) { free(p); }

struct list_head {
    struct list_head *next, *prev;
};
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    struct list_head *p = h->prev;
    n->next = h;
    n->prev = p;
    p->next = n;
    h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next;
    e->next->prev = e->prev;
    INIT_LIST_HEAD(e);
}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, typeof(*pos), member))

struct file { int fd_id; };
struct files_struct { struct file *open_files[4]; int count; };
struct task_struct {
    void *mm;
    struct files_struct *files;
    int tgid;
    u64 start_boottime;
    struct task_struct *group_leader;
};
static struct task_struct fake_task;
static struct task_struct *current = &fake_task;
static inline int task_tgid_nr(struct task_struct *t) { return t->tgid; }
static inline void rcu_read_lock(void) {}
static inline void rcu_read_unlock(void) {}

static int iterate_fd(struct files_struct *files, unsigned n,
                      int (*f)(const void *, struct file *, unsigned),
                      const void *p) {
    for (int i = (int)n; i < files->count; i++) {
        int r = f(p, files->open_files[i], (unsigned)i);
        if (r != 0)
            return r;
    }
    return 0;
}

struct bus_type { int id; };
static struct bus_type pci_bus_type = { 1 };
struct device { struct bus_type *bus; };
struct pci_dev { struct device dev; int refs; };
struct platform_device { struct device dev; bool unregistered; };
static inline struct pci_dev *to_pci_dev(struct device *d) {
    return container_of(d, struct pci_dev, dev);
}
static inline struct pci_dev *pci_dev_get(struct pci_dev *p) { if (p) p->refs++; return p; }
static inline void pci_dev_put(struct pci_dev *p) { if (p) p->refs--; }
static inline struct platform_device *platform_device_register_simple(
    const char *name, int id, const void *res, unsigned int num) {
    (void)name; (void)id; (void)res; (void)num;
    return calloc(1, sizeof(struct platform_device));
}
static inline void platform_device_unregister(struct platform_device *p) {
    if (p) { p->unregistered = true; free(p); }
}

struct drm_file {
    struct file *filp;
    void *driver_priv;
};
struct drm_device;
struct drm_driver {
    const char *name;
    void (*release)(struct drm_device *dev);
};
struct drm_mode_config {
    struct mutex mutex;
    bool poll_enabled;
};
struct drm_device {
    void *dev_private;
    const struct drm_driver *driver;
    struct drm_mode_config mode_config;
    int refcount;
    bool unplugged;
};
typedef struct drm_atomic_state nv_rs_drm_atomic_state_t;

struct nv_rs_kms_gpu_caps {
    u64 os_device_ptr;
    bool display_present;
};

struct nv_rs_drm_crtc { int dummy; };
struct nv_rs_drm_device {
    struct list_head link;
    struct drm_device *dev;
    struct pci_dev *pdev;
    struct platform_device *plat_dev;
    void *kms_dev;
    u32 gpu_id;
    u32 num_heads;
    u32 num_connectors;
    struct nv_rs_kms_gpu_caps caps;
    bool is_placeholder;
    bool removing;
    bool poll_torn_down;
    bool mode_config_inited;
    bool evo_resume_committing;
    bool evo_rebuild_pending;
    u32 user_commit_gen;
    u32 evo_resume_retries;
    struct mutex suspend_lock;
    struct mutex evo_poll_lock;
    nv_rs_drm_atomic_state_t *suspend_state;
    struct delayed_work evo_resume_work;
    struct work_struct evo_hotplug_work;
    struct nv_rs_drm_crtc crtcs[NV_RS_KMS_MAX_HEADS];
    struct mutex master_lock;
    struct drm_file *active_master_file;
    struct file *active_master_filp;
    atomic_t master_pid;
    atomic64_t master_start_time;
};

static inline void nv_rs_drm_atomic_state_put(nv_rs_drm_atomic_state_t *s) { (void)s; }
static inline void nv_rs_drm_file_priv_put(void *fp) { free(fp); }
static inline void nv_rs_crtc_cancel_recovery(struct nv_rs_drm_crtc *c) { (void)c; }
static inline void nv_rs_crtc_set_active_fb(struct nv_rs_drm_crtc *c, void *fb) { (void)c; (void)fb; }
static inline void nv_rs_drm_release_active_fbs(struct nv_rs_drm_device *d) { (void)d; }

static inline struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *d) {
    return d ? (struct nv_rs_drm_device *)d->dev_private : NULL;
}
static inline u64 nv_rs_drm_issuer_id(struct drm_file *fp) { (void)fp; return 0; }

/* Event log to verify exact ordering of set_drm_master, poll stop/fini, and unplug calls. */
enum ev_kind { EV_SET_MASTER = 1, EV_UNPLUG = 2, EV_POLL_DISABLE = 3, EV_POLL_FINI = 4 };
struct ev {
    enum ev_kind kind;
    u32 gpu_id;
    u32 pid;
    u64 start_time;
    struct drm_device *dev;
};
static struct ev g_events[64];
static int g_event_count = 0;

static void record_set_master(u32 gpu_id, u32 pid, u64 start_time) {
    assert(g_event_count < 64);
    g_events[g_event_count++] = (struct ev){
        .kind = EV_SET_MASTER, .gpu_id = gpu_id, .pid = pid, .start_time = start_time
    };
}

static struct pci_dev g_live_pdev = { .dev = { .bus = &pci_bus_type }, .refs = 1 };
static bool g_next_open_is_live = false;

static int stub_open_device(u32 gpu_id, void **out_kms) {
    (void)gpu_id;
    *out_kms = malloc(8);
    return *out_kms ? 0 : -ENOMEM;
}
static void stub_close_device(void *kms) { free(kms); }
static int stub_get_gpu_caps(void *kms, struct nv_rs_kms_gpu_caps *caps) {
    (void)kms;
    memset(caps, 0, sizeof(*caps));
    if (g_next_open_is_live) {
        caps->os_device_ptr = (u64)(uintptr_t)&g_live_pdev.dev;
        caps->display_present = true;
    }
    return 0;
}

struct nv_kms_ops {
    int (*open_device)(u32 gpu_id, void **out);
    void (*close_device)(void *kms);
    int (*get_gpu_caps)(void *kms, struct nv_rs_kms_gpu_caps *caps);
    void (*set_drm_master)(u32 gpu_id, u32 pid, u64 start_time);
    void (*release_issuer_permissions)(u64 issuer_id);
};
static struct nv_kms_ops nv_kms = {
    .open_device = stub_open_device,
    .close_device = stub_close_device,
    .get_gpu_caps = stub_get_gpu_caps,
    .set_drm_master = record_set_master,
    .release_issuer_permissions = NULL,
};

static bool modeset = false;
static bool fbdev = false;
static bool nv_rs_drm_exiting = false;
static struct mutex nv_rs_drm_reg_lock;
static struct mutex nv_rs_drm_list_lock;
static struct list_head nv_rs_drm_devices = { &nv_rs_drm_devices, &nv_rs_drm_devices };

static void nv_rs_drm_release(struct drm_device *dev);
static struct drm_driver nv_rs_drm_driver = {
    .name = "nvidia-drm",
    .release = nv_rs_drm_release,
};

static struct drm_device *drm_dev_alloc(const struct drm_driver *drv, struct device *parent) {
    (void)parent;
    struct drm_device *d = calloc(1, sizeof(*d));
    if (!d)
        return (struct drm_device *)(intptr_t)-ENOMEM;
    d->driver = drv;
    d->refcount = 1;
    return d;
}
static void drm_dev_get(struct drm_device *d) { d->refcount++; }
static void drm_dev_put(struct drm_device *d) {
    assert(d->refcount > 0);
    if (--d->refcount == 0) {
        if (d->driver && d->driver->release)
            d->driver->release(d);
        free(d);
    }
}
static int drm_dev_register(struct drm_device *d, unsigned long flags) { (void)d; (void)flags; return 0; }
static void drm_dev_unplug(struct drm_device *d) {
    d->unplugged = true;
    assert(g_event_count < 64);
    g_events[g_event_count++] = (struct ev){ .kind = EV_UNPLUG, .dev = d };
}
static void drm_atomic_helper_shutdown(struct drm_device *d) { (void)d; }
static int nv_rs_wait_boot_commit(struct nv_rs_drm_device *d, nv_rs_drm_atomic_state_t *s, bool nb) {
    (void)d; (void)s; (void)nb; return 0;
}
static int drm_atomic_helper_commit(struct drm_device *d, nv_rs_drm_atomic_state_t *s, bool nb) {
    (void)d; (void)s; (void)nb; return 0;
}
static void drm_kms_helper_poll_fini(struct drm_device *d) {
    assert(d->dev_private != NULL);
    if (!d->mode_config.poll_enabled)
        return;
    d->mode_config.poll_enabled = false;
    assert(g_event_count < 64);
    g_events[g_event_count++] = (struct ev){ .kind = EV_POLL_FINI, .dev = d };
}
static void drm_mode_config_cleanup(struct drm_device *d) { (void)d; }
static int nv_rs_setup_kms_objects(struct nv_rs_drm_device *nv_dev) { (void)nv_dev; return 0; }
static void nv_rs_drm_remove_conflicting_fb(struct pci_dev *pdev) { (void)pdev; }
static void nv_rs_drm_setup_fbdev(struct drm_device *dev) { (void)dev; }
"""

HARNESS_MAIN = r"""
static void reset_events(void) { g_event_count = 0; }

static struct nv_rs_drm_device *find_device(u32 gpu_id) {
    struct nv_rs_drm_device *nv_dev;
    list_for_each_entry(nv_dev, &nv_rs_drm_devices, link) {
        if (nv_dev->gpu_id == gpu_id)
            return nv_dev;
    }
    return NULL;
}

static void test_placeholder_replacement_clears_master(void) {
    const u32 GPU_ID = 0x10de0001;
    struct file old_filp = { .fd_id = 10 };
    struct file new_filp = { .fd_id = 11 };
    struct drm_file old_fp = { .filp = &old_filp };
    struct drm_file new_fp = { .filp = &new_filp };
    struct files_struct files = { .open_files = { &old_filp, &new_filp }, .count = 2 };

    fake_task.mm = (void *)0x1;
    fake_task.files = &files;
    fake_task.tgid = 4242;
    fake_task.start_boottime = 99999;
    fake_task.group_leader = &fake_task;

    reset_events();
    g_next_open_is_live = false;
    assert(nv_rs_drm_register_gpu(GPU_ID, NULL) == 0);
    struct nv_rs_drm_device *ph = find_device(GPU_ID);
    assert(ph != NULL && ph->is_placeholder);
    struct drm_device *ph_dev = ph->dev;

    /* Simulate an open compositor fd holding a ref to the placeholder drm_device. */
    drm_dev_get(ph_dev);
    nv_rs_drm_master_set(ph_dev, &old_fp, false);
    assert(nv_rs_drm_atomic_commit(ph_dev, NULL, false) == 0);
    assert(g_event_count == 1);
    assert(g_events[0].kind == EV_SET_MASTER && g_events[0].pid == 4242);

    /* Now the real GPU binds and replaces the placeholder. */
    reset_events();
    g_next_open_is_live = true;
    assert(nv_rs_drm_register_gpu(GPU_ID, NULL) == 0);
    /* Must clear placeholder master BEFORE unplugging it. */
    assert(g_event_count == 2);
    assert(g_events[0].kind == EV_SET_MASTER && g_events[0].gpu_id == GPU_ID &&
           g_events[0].pid == 0 && g_events[0].start_time == 0);
    assert(g_events[1].kind == EV_UNPLUG && g_events[1].dev == ph_dev);

    /* Compositor opens the new live device, becomes master, and commits. */
    struct nv_rs_drm_device *live = find_device(GPU_ID);
    assert(live != NULL && !live->is_placeholder && live != ph);
    reset_events();
    nv_rs_drm_master_set(live->dev, &new_fp, false);
    assert(nv_rs_drm_atomic_commit(live->dev, NULL, false) == 0);
    assert(g_event_count == 1);
    assert(g_events[0].kind == EV_SET_MASTER && g_events[0].pid == 4242);

    /* Compositor finally closes the old placeholder fd: MUST NOT clear live master! */
    reset_events();
    nv_rs_drm_postclose(ph_dev, &old_fp);
    drm_dev_put(ph_dev); /* drops compositor fd ref -> nv_rs_drm_release */
    assert(g_event_count == 0);

    /* Clean up live device via gpu_remove and verify it clears master before unplug. */
    reset_events();
    nv_rs_drm_cb_gpu_remove(GPU_ID);
    assert(g_event_count == 2);
    assert(g_events[0].kind == EV_SET_MASTER && g_events[0].pid == 0);
    assert(g_events[1].kind == EV_UNPLUG);
}

static void test_removing_blocks_commit_master_and_master_drop_clears(void) {
    const u32 GPU_ID = 0x10de0002;
    struct file filp = { .fd_id = 20 };
    struct drm_file fp = { .filp = &filp };
    struct files_struct files = { .open_files = { &filp }, .count = 1 };

    fake_task.mm = (void *)0x1;
    fake_task.files = &files;
    fake_task.tgid = 5150;
    fake_task.start_boottime = 77777;
    fake_task.group_leader = &fake_task;

    reset_events();
    g_next_open_is_live = true;
    assert(nv_rs_drm_register_gpu(GPU_ID, NULL) == 0);
    struct nv_rs_drm_device *live = find_device(GPU_ID);
    assert(live != NULL);

    /* Set master, commit -> records master; master_drop -> clears master. */
    nv_rs_drm_master_set(live->dev, &fp, false);
    assert(nv_rs_drm_atomic_commit(live->dev, NULL, false) == 0);
    assert(g_event_count == 1 && g_events[0].pid == 5150);

    reset_events();
    nv_rs_drm_master_drop(live->dev, &fp);
    assert(g_event_count == 1 && g_events[0].kind == EV_SET_MASTER && g_events[0].pid == 0);

    /* Re-acquire master, then mark removing=true: commit must NOT record master. */
    reset_events();
    nv_rs_drm_master_set(live->dev, &fp, false);
    live->removing = true;
    assert(nv_rs_drm_atomic_commit(live->dev, NULL, false) == 0);
    assert(g_event_count == 0);

    /* Restore removing=false so cb_gpu_remove can clean up cleanly. */
    live->removing = false;
    nv_rs_drm_cb_gpu_remove(GPU_ID);
}

static void test_polling_stops_before_unplug_and_poll_fini_precedes_dev_private_clear(void) {
    const u32 GPU_ID = 0x10de0003;

    reset_events();
    g_next_open_is_live = true;
    assert(nv_rs_drm_register_gpu(GPU_ID, NULL) == 0);
    struct nv_rs_drm_device *live = find_device(GPU_ID);
    assert(live != NULL && live->dev != NULL);
    live->mode_config_inited = true;
    live->dev->mode_config.poll_enabled = true;

    /* GPU remove must finalize polling BEFORE unplugging (clearing poll_enabled so
     * concurrent probes cannot restart it), while dev_private is still non-NULL. */
    reset_events();
    nv_rs_drm_cb_gpu_remove(GPU_ID);
    assert(g_event_count == 2);
    assert(g_events[0].kind == EV_POLL_FINI);
    assert(g_events[1].kind == EV_UNPLUG);

    /* Destroy path (module exit) must also finalize polling BEFORE unplugging. */
    reset_events();
    assert(nv_rs_drm_register_gpu(GPU_ID, NULL) == 0);
    live = find_device(GPU_ID);
    assert(live != NULL && live->dev != NULL);
    live->mode_config_inited = true;
    live->dev->mode_config.poll_enabled = true;
    list_del_init(&live->link);
    reset_events();
    nv_rs_drm_destroy_device(live);
    assert(g_event_count == 2);
    assert(g_events[0].kind == EV_POLL_FINI);
    assert(g_events[1].kind == EV_UNPLUG);
}

int main(void) {
    test_placeholder_replacement_clears_master();
    test_removing_blocks_commit_master_and_master_drop_clears();
    test_polling_stops_before_unplug_and_poll_fini_precedes_dev_private_clear();
    return 0;
}
"""


class TestDrmMasterLifecycle(unittest.TestCase):
    def test_compiled_drm_master_lifecycle(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static u64 nv_rs_drm_current_start_time("),
                extract_function(source, "static void nv_rs_drm_clear_master_locked("),
                extract_function(source, "static int nv_rs_drm_match_master_filp("),
                extract_function(source, "static void nv_rs_drm_clear_master("),
                extract_function(source, "static int nv_rs_drm_atomic_commit("),
                extract_function(source, "static void nv_rs_drm_postclose("),
                extract_function(source, "static void nv_rs_drm_master_set("),
                extract_function(source, "static void nv_rs_drm_master_drop("),
                extract_function(source, "static void nv_rs_drm_release("),
                extract_function(source, "static void nv_rs_drm_fini_polling("),
                extract_function(source, "static void nv_rs_drm_unplug_locked("),
                "static void nv_rs_drm_destroy_device(struct nv_rs_drm_device *nv_dev);\n",
                extract_function(source, "static int nv_rs_drm_register_gpu("),
                extract_function(source, "static void nv_rs_drm_destroy_device("),
                extract_function(source, "static void nv_rs_drm_cb_gpu_remove("),
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_drm_master.c"
            bin_path = Path(tmpdir) / "test_drm_master"
            src_path.write_text(
                HARNESS_PREFIX + "\n" + funcs + "\n" + HARNESS_MAIN,
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(
                run_res.returncode,
                0,
                f"test binary failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}",
            )

    def test_master_drop_hook_wired_on_drm_driver(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        m = re.search(
            r"static struct drm_driver nv_rs_drm_driver\s*=\s*\{(.*?)\n\};",
            source,
            re.S,
        )
        self.assertIsNotNone(m, "nv_rs_drm_driver definition not found")
        body = m.group(1)
        self.assertRegex(body, r"\.master_set\s*=\s*nv_rs_drm_master_set\s*,")
        self.assertRegex(body, r"\.master_drop\s*=\s*nv_rs_drm_master_drop\s*,")

    def test_compiled_conn_detect_and_get_modes_teardown_guards(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static int nv_rs_conn_get_modes("),
                extract_function(source, "static enum drm_connector_status nv_rs_conn_detect("),
                extract_function(source, "static enum drm_mode_status nv_rs_conn_mode_valid("),
                extract_function(source, "static int nv_rs_conn_fill_modes("),
            ]
        )
        detect_harness = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
struct mutex { int dummy; };
#define GFP_KERNEL 0
#define READ_ONCE(x) (x)
#define NV_RS_KMS_MAX_CONNECTORS 8U
#define NV_RS_KMS_EDID_MAX_BYTES 512U
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
static unsigned long jiffies = 1000;
static inline unsigned long msecs_to_jiffies(unsigned int m) { return m; }
static inline bool time_before(unsigned long a, unsigned long b) { return (long)(a - b) < 0; }
static inline void mutex_lock(struct mutex *m) { (void)m; }
static inline void mutex_unlock(struct mutex *m) { (void)m; }
static inline void *kcalloc(size_t n, size_t sz, int f) { (void)f; return calloc(n, sz); }
static inline void *kzalloc(size_t sz, int f) { (void)f; return calloc(1, sz); }
static inline void kfree(void *p) { free(p); }

enum drm_connector_status {
    connector_status_connected = 1,
    connector_status_disconnected = 2,
    connector_status_unknown = 3,
};
enum drm_mode_status {
    MODE_OK = 0,
    MODE_CLOCK_HIGH = 1,
    MODE_CLOCK_LOW = 2,
    MODE_BAD = 3,
};
struct drm_display_mode { int clock; };
typedef const struct drm_display_mode nv_rs_drm_mode_valid_t;
struct nv_rs_kms_mode_timings { int dummy; };
struct edid { u8 raw[128]; };
struct drm_device { void *dev_private; bool unplugged; };
struct drm_connector { struct drm_device *dev; };
static inline bool drm_dev_is_unplugged(struct drm_device *d) { return d && d->unplugged; }
static inline void drm_connector_update_edid_property(struct drm_connector *c, const struct edid *e) { (void)c; (void)e; }
static inline int drm_add_edid_modes(struct drm_connector *c, struct edid *e) { (void)c; (void)e; return 1; }
static inline bool drm_detect_monitor_audio(const struct edid *e) { (void)e; return false; }
static inline int drm_add_modes_noedid(struct drm_connector *c, int w, int h) { (void)c; (void)w; (void)h; return 1; }
static inline void drm_set_preferred_mode(struct drm_connector *c, int w, int h) { (void)c; (void)w; (void)h; }
static int g_probe_single_calls = 0;
static inline int drm_helper_probe_single_connector_modes(struct drm_connector *c, uint32_t x, uint32_t y) {
    (void)c; (void)x; (void)y; g_probe_single_calls++; return 1;
}

struct nv_rs_kms_gpu_caps { u32 disp_class; };
struct nv_rs_kms_connector_info { u32 dpy_id; u32 sor_index; u32 type; u8 connected; };
struct nv_rs_drm_connector {
    struct drm_connector base;
    struct nv_rs_kms_connector_info info;
    bool edid_has_audio;
};
struct nv_rs_drm_device {
    void *kms_dev;
    struct nv_rs_kms_gpu_caps caps;
    bool removing;
    struct mutex evo_poll_lock;
    bool evo_poll_valid;
    unsigned long evo_poll_jiffies;
    u32 evo_poll_count;
    struct nv_rs_kms_connector_info evo_poll_conns[NV_RS_KMS_MAX_CONNECTORS];
};
static inline struct nv_rs_drm_connector *to_nv_conn(struct drm_connector *c) {
    return container_of(c, struct nv_rs_drm_connector, base);
}
static inline struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *d) {
    return d ? (struct nv_rs_drm_device *)d->dev_private : NULL;
}

static int g_kms_calls = 0;
static int stub_query_connectors(void *k, struct nv_rs_kms_connector_info *c, u32 m, u32 *out) {
    (void)k; (void)c; (void)m; (void)out; g_kms_calls++; return 0;
}
static int stub_get_edid(void *k, u32 dpy, u8 *b, u32 m, u32 *l) {
    (void)k; (void)dpy; (void)b; (void)m; (void)l; g_kms_calls++; return -1;
}
static int stub_validate_mode(void *k, u32 dpy, u32 type, u32 sor, const struct nv_rs_kms_mode_timings *tm, u32 f) {
    (void)k; (void)dpy; (void)type; (void)sor; (void)tm; (void)f; g_kms_calls++; return 0;
}
static inline bool nv_rs_drm_pclk_exceeds_31bit_limit(struct nv_rs_drm_device *d, int clk) {
    (void)d; (void)clk; return false;
}
static inline void nv_rs_drm_mode_to_kms_timings(nv_rs_drm_mode_valid_t *m, struct nv_rs_kms_mode_timings *tm) {
    (void)m; memset(tm, 0, sizeof(*tm));
}
struct nv_kms_ops {
    int (*query_connectors)(void *, struct nv_rs_kms_connector_info *, u32, u32 *);
    int (*query_connectors_poll)(void *, struct nv_rs_kms_connector_info *, u32, u32 *);
    int (*get_edid)(void *, u32, u8 *, u32, u32 *);
    int (*validate_mode)(void *, u32, u32, u32, const struct nv_rs_kms_mode_timings *, u32);
};
static struct nv_kms_ops nv_kms = {
    .query_connectors = stub_query_connectors,
    .query_connectors_poll = stub_query_connectors,
    .get_edid = stub_get_edid,
    .validate_mode = stub_validate_mode,
};
"""
        detect_main = r"""
int main(void) {
    struct nv_rs_drm_device nv_dev;
    struct drm_device dev;
    struct nv_rs_drm_connector conn;
    int dummy_kms = 1;

    memset(&nv_dev, 0, sizeof(nv_dev));
    memset(&dev, 0, sizeof(dev));
    memset(&conn, 0, sizeof(conn));
    nv_dev.kms_dev = &dummy_kms;
    nv_dev.caps.disp_class = 0x9570U;
    conn.base.dev = &dev;
    conn.info.dpy_id = 1;

    struct drm_display_mode mode = { .clock = 154000 };

    /* 1. Released device (dev_private == NULL): must not dereference NULL. */
    dev.dev_private = NULL;
    dev.unplugged = false;
    conn.info.connected = 1;
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected);
    conn.info.connected = 3;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    conn.info.connected = 0;
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_disconnected);
    conn.info.connected = 2;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_unknown);
    assert(nv_rs_conn_get_modes(&conn.base) == 0);
    assert(nv_rs_conn_fill_modes(&conn.base, 4096, 4096) == 0);
    assert(nv_rs_conn_mode_valid(&conn.base, &mode) == MODE_BAD);
    assert(g_kms_calls == 0 && g_probe_single_calls == 0);

    /* 2. Unplugged device: returns cached state without touching KMS or helper probe. */
    dev.dev_private = &nv_dev;
    dev.unplugged = true;
    conn.info.connected = 1;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    assert(nv_rs_conn_get_modes(&conn.base) == 0);
    assert(nv_rs_conn_fill_modes(&conn.base, 4096, 4096) == 0);
    assert(nv_rs_conn_mode_valid(&conn.base, &mode) == MODE_BAD);
    assert(g_kms_calls == 0 && g_probe_single_calls == 0);

    /* 3. Removing device: returns cached state without touching KMS or helper probe. */
    dev.unplugged = false;
    nv_dev.removing = true;
    conn.info.connected = 0;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_disconnected);
    assert(nv_rs_conn_get_modes(&conn.base) == 0);
    assert(nv_rs_conn_fill_modes(&conn.base, 4096, 4096) == 0);
    assert(nv_rs_conn_mode_valid(&conn.base, &mode) == MODE_BAD);
    assert(g_kms_calls == 0 && g_probe_single_calls == 0);

    /* 4. Live device: fill_modes delegates to drm_helper_probe_single_connector_modes. */
    nv_dev.removing = false;
    assert(nv_rs_conn_fill_modes(&conn.base, 4096, 4096) == 1);
    assert(g_probe_single_calls == 1);
    assert(nv_rs_conn_mode_valid(&conn.base, &mode) == MODE_OK);
    assert(g_kms_calls == 1);

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_conn_detect_teardown.c"
            bin_path = Path(tmpdir) / "test_conn_detect_teardown"
            src_path.write_text(
                detect_harness + "\n" + funcs + "\n" + detect_main,
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(
                run_res.returncode,
                0,
                f"test binary failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
