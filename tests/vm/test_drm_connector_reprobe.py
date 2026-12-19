"""Exercise the DRM detect callback against independently changing KMS snapshots."""

from pathlib import Path
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MOCK = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned int u32;
enum drm_connector_status { connector_status_connected, connector_status_disconnected, connector_status_unknown };
struct nv_rs_kms_connector_info { u32 dpy_id, connected, sor_index, type; };
#define NV_RS_KMS_MAX_CONNECTORS 2
static unsigned long jiffies = 1000;
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
#define time_before(a, b) ((long)((a) - (b)) < 0)
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define READ_ONCE(x) (x)
struct nv_rs_drm_device {
    void *kms_dev;
    struct { u32 disp_class; } caps;
    bool removing;
    bool unplugged;
    int evo_poll_lock;
    struct nv_rs_kms_connector_info evo_poll_conns[NV_RS_KMS_MAX_CONNECTORS];
    u32 evo_poll_count;
    unsigned long evo_poll_jiffies;
    bool evo_poll_valid;
};
static inline bool drm_dev_is_unplugged(const struct nv_rs_drm_device *d) { return d && d->unplugged; }
struct drm_connector { struct nv_rs_drm_device *dev; };
struct nv_rs_drm_connector { struct drm_connector base; struct nv_rs_kms_connector_info info; };
#define to_nv_conn(c) ((struct nv_rs_drm_connector *)(c))
#define to_nv_drm_dev(d) (d)
#define kcalloc(n, s, flags) calloc(n, s)
#define kfree free
static struct nv_rs_kms_connector_info listed[NV_RS_KMS_MAX_CONNECTORS];
static u32 count, calls, poll_calls;
static int query_error;
static int query(void *dev, struct nv_rs_kms_connector_info *out, u32 capacity, u32 *n) {
    assert(dev && count <= capacity);
    calls++;
    memcpy(out, listed, count * sizeof(*out));
    *n = count;
    return query_error;
}
static int query_poll(void *dev, struct nv_rs_kms_connector_info *out, u32 capacity, u32 *n) {
    assert(dev && count <= capacity);
    poll_calls++;
    memcpy(out, listed, count * sizeof(*out));
    *n = count;
    return query_error;
}
static const struct {
    __typeof__(&query) query_connectors;
    __typeof__(&query_poll) query_connectors_poll;
} nv_kms = { query, query_poll };
'''
CASES = r'''
int main(void) {
    struct nv_rs_drm_device dev = { .kms_dev = &dev };
    struct nv_rs_drm_connector conn = { .base.dev = &dev, .info = {8, 1, 0, 3} };
    listed[0] = (struct nv_rs_kms_connector_info){4, 1, 1, 2};
    count = 1;
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected && calls == 0);
    query_error = -1;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    query_error = 0;
    count = NV_RS_KMS_MAX_CONNECTORS; /* A full snapshot can omit further displays. */
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    count = 1;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_disconnected);
    listed[0] = (struct nv_rs_kms_connector_info){8, 1, 3, 5};
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    assert(conn.info.sor_index == 3 && conn.info.type == 5);
    count = 0;
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_disconnected);

    /* Unforced EVO detection (disp_class = 0x9570) must use query_connectors_poll once and reuse
     * that snapshot across connectors within the same poll window, while forced detect calls
     * query_connectors (full EDID refresh). */
    dev.caps.disp_class = 0x9570U;
    listed[0] = (struct nv_rs_kms_connector_info){8, 1, 2, 4};
    listed[1] = (struct nv_rs_kms_connector_info){4, 1, 1, 2};
    count = 2;
    u32 before_calls = calls;
    u32 before_poll = poll_calls;
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected);
    assert(poll_calls == before_poll + 1 && calls == before_calls);
    assert(conn.info.sor_index == 2 && conn.info.type == 4);
    struct nv_rs_drm_connector conn2 = { .base.dev = &dev, .info = {4, 0, 0, 0} };
    assert(nv_rs_conn_detect(&conn2.base, false) == connector_status_connected);
    assert(poll_calls == before_poll + 1 && calls == before_calls);
    assert(conn2.info.sor_index == 1 && conn2.info.type == 2);
    /* Forced detect always refreshes via full query_connectors instead of fast poll/cache. */
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_connected);
    assert(calls == before_calls + 1 && poll_calls == before_poll + 1);
    /* Uncertain connector status (connected == 2) maps to connector_status_unknown and is not cached. */
    listed[0] = (struct nv_rs_kms_connector_info){8, 2, 2, 4};
    jiffies += 1000;
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_unknown);
    assert(poll_calls == before_poll + 2);
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_unknown);
    assert(poll_calls == before_poll + 3);
    /* A forced uncertain result must invalidate an existing valid 500ms poll cache. */
    listed[0] = (struct nv_rs_kms_connector_info){8, 1, 2, 4};
    listed[1] = (struct nv_rs_kms_connector_info){4, 0, 1, 2};
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected);
    assert(poll_calls == before_poll + 4);
    listed[0] = (struct nv_rs_kms_connector_info){8, 2, 2, 4};
    assert(nv_rs_conn_detect(&conn.base, true) == connector_status_unknown);
    assert(calls == before_calls + 2);
    /* Next unforced detect within 500ms must re-query instead of returning stale connected. */
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_unknown);
    assert(poll_calls == before_poll + 5);
    /* Cached-connected with failed probe (connected == 3) stays connected without caching freshness. */
    listed[0] = (struct nv_rs_kms_connector_info){8, 3, 2, 4};
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected);
    assert(poll_calls == before_poll + 6);
    assert(nv_rs_conn_detect(&conn.base, false) == connector_status_connected);
    assert(poll_calls == before_poll + 7);
}
'''


class ConnectorReprobeTests(unittest.TestCase):
    def test_detect_reflects_completed_snapshots(self):
        source = SOURCE.read_text()
        start = source.index("static enum drm_connector_status nv_rs_conn_detect(")
        callback = source[start:source.index("\n}", start) + 2]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input="\n".join((MOCK, callback, CASES)), text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True)
