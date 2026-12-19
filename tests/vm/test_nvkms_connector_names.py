"""Exercise the connector indices and names returned by the standalone NVKMS query handlers."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset"
MOCK = r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
#define U32_MAX UINT32_MAX
#define __user
#define copy_from_user(d, s, n) (memcpy(d, s, n), 0)
#define copy_to_user copy_from_user
#define mutex_lock(l) ((void)0)
#define mutex_unlock(l) ((void)0)
#define nv_rs_nvkms_validate_query_dpy_dynamic_data(...) 0
#define nv_rs_nvkms_validate_query_connector_static_data(...) 0
#define GFP_KERNEL 0
#define kvzalloc(n,g) calloc(1,n)
#define kzalloc kvzalloc
#define kcalloc(n,s,g) calloc(n,s)
#define kfree free
#define kvfree free
#define kms_dev_get(x) (x)
#define kms_close_device(x) ((void)(x))
#define kms_get_edid(...) 0
#define kms_query_connectors(...) (-ENODEV)
#define strscpy(d,s,n) snprintf(d,n,"%s",s)
#define NV_RS_KMS_MAX_CONNECTORS 16
#define NV_RS_KMS_EDID_MAX_BYTES 2048
static size_t nv_rs_nvkms_edid_name(const u8 *edid, u32 len, u8 *name, size_t max) {
    return len >= 128 && edid[57] == 0xfc
        ? (size_t)snprintf((char *)name, max, "%.13s", (const char *)edid + 59) : 0;
}
'''
FIXTURE = r'''
struct nv_rs_kms_device {};
struct nv_rs_kms_device_slot { u32 num_disps, num_conns; struct nv_rs_kms_device *kms_dev; struct nv_rs_kms_connector_info conns[8]; };
struct nv_rs_modeset_file { struct nv_rs_kms_device_slot dev; };
struct nv_rs_kms_ioctl_params { uintptr_t address; u32 size; };
#define nv_rs_modeset_find_device_locked(f, h) ((h) == 1 ? &(f)->dev : NULL)
'''
CASES = r'''
int main(void) {
    struct nv_rs_modeset_file file = { .dev = { .num_disps = 1, .num_conns = 8 } };
    const u32 types[] = {NV_RS_KMS_CONN_HDMI, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_VGA,
                         NV_RS_KMS_CONN_EDP, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_DVI, NV_RS_KMS_CONN_HDMI};
    const u32 legacy[] = {0, 1, 2, 0, 3, 1, 4, 1}, index[] = {0, 0, 1, 0, 2, 0, 0, 1};
    const u32 physical[] = {2, 9, U32_MAX, 8, 10, 9, 12, 9};
    const char *names[] = {"HDMI-0", "DP-0", "DP-1", "VGA-0", "DP-2", "DP-0", "DVI-D-0", "HDMI-1"};
    for (u32 i = 0; i < 8; i++) {
        struct nv_rs_kms_connector_info *ci = &file.dev.conns[i];
        ci->dpy_id = 1u << i; ci->physical_index = physical[i]; ci->type = types[i]; ci->connected = 1;
    }
    for (u32 i = 0; i < 8; i++) {
        u32 static_buf[11] = {1, 1, i + 1};
        struct nv_rs_kms_ioctl_params s = {(uintptr_t)static_buf, sizeof(static_buf)};
        u8 dynamic_buf[37160] = {0}, *edid = dynamic_buf + 22;
        struct nv_rs_kms_ioctl_params d = {(uintptr_t)dynamic_buf, sizeof(dynamic_buf)};
        const char *name = (char *)dynamic_buf + 0x818;
        dynamic_buf[0] = 1; dynamic_buf[4] = 1; dynamic_buf[8] = 1u << i;
        assert(nv_rs_modeset_query_dpy_dynamic_data(&file, &d) == 0);
        assert(strcmp(name, names[i]) == 0);
        assert(nv_rs_modeset_query_connector_static_data(&file, &s) == 0);
        assert(static_buf[5] == legacy[i] && static_buf[7] == index[i] && static_buf[9] == (physical[i] == U32_MAX ? i : physical[i]));
        dynamic_buf[14] = 1; dynamic_buf[20] = 128;
        memset(edid + 1, 0xff, 6); edid[57] = 0xfc;
        memcpy(edid + 59, "ABCDEFGHIJKLM", 13);
        for (u32 j = 0; j < 127; j++) edid[127] -= edid[j];
        assert(nv_rs_modeset_query_dpy_dynamic_data(&file, &d) == 0);
        char expected[32];
        snprintf(expected, sizeof(expected), "ABCDEFGHIJKLM (%s)", names[i]);
        assert(strcmp(name, expected) == 0);
    }
}
'''


class ConnectorNamesTests(unittest.TestCase):
    def test_connector_ordinal_and_display_name(self):
        abi = (ROOT / "nv_rs_kms_abi.h").read_text()
        start = abi.index("enum nv_rs_kms_connector_type {")
        end = abi.index("};", abi.index("struct nv_rs_kms_connector_info {", start)) + 2
        code = (ROOT / "nvidia_rs_modeset.c").read_text()
        static_query = code.index("static long nv_rs_modeset_query_connector_static_data(")
        helper = code.find("struct nv_rs_connector_class {")
        dynamic_query = code.index("static long nv_rs_modeset_query_dpy_dynamic_data(")
        parts = [MOCK, abi[start:end], FIXTURE, code[helper:static_query],
                 code[static_query:code.index("\n}", static_query) + 2],
                 code[dynamic_query:code.index("\n}", dynamic_query) + 2], CASES]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input="\n".join(parts), text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True)
