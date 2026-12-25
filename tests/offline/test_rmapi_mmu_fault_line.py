"""Run nv_rs_rmapi_handle_rc_fault_ex for the records of the deferred worker and read its log line."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"
TEXT = (
    "MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. "
    "Fault is of type FAULT_PDE ACCESS_TYPE_WRITE"
)
TAIL = "notified=1 gr_st=0xa ctx=0xb eng=0xc)"


def handler() -> str:
    text = SOURCE.read_text()
    begin = text.index("static u32 nv_rs_rmapi_handle_rc_fault_ex(")
    return text[begin:text.index("\n}\n", begin) + 3]


class MmuFaultLine(unittest.TestCase):
    def test_lines_of_the_deferred_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "mmu_fault_line"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                check=True, text=True,
                input=FIXTURE.replace("HANDLER", handler()).replace("TEXT", f'"{TEXT}"'),
            )
            done = run_probe(exe, "rmapi_mmu_fault_line", capture_output=True, text=True)
        self.assertEqual(
            done.stdout.splitlines(),
            [
                "recover xid=31 info=0x10100",
                "NVRM: Xid (PCI:0000:0a:00.0): 31, Channel 00000008, TSG 3, "
                f"{TEXT} (info=0x10100 inst=0x12345000 {TAIL}",
                "recover xid=13 info=0x10100",
                "NVRM: Xid (PCI:0000:0a:00.0): 13, Channel 00000008, TSG 3, "
                f"ExDetail 0xdeadbe0000 warp_esr=0x10100 (inst=0x12345000 {TAIL}",
            ],
        )


FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define pr_err(...) printf(__VA_ARGS__)
#define mutex_unlock(lock) (locked = false)
#define task_pid_nr(task) ((task)->pid)
static struct { int pid; const char *comm; } task = {1, "worker"}, *current = &task;
static int state, *nv_rs_rmapi_state = &state;
static bool locked;
static void nv_rs_rmapi_lock_acquire(void) { locked = true; }
static bool nv_rs_pgraph_rc_inflight_is_stale(void) { return false; }
static u32 nv_rs_rmapi_rc_recover_fault(u32 gpu_id, u64 inst_ptr, u32 xid_code, bool cancelled,
                                        u32 *ch, u32 *tsg, u32 *diag, bool *retry)
{
    return 0;
}
static u32 nv_rs_rmapi_rc_recover_pgraph_fault(u32 gpu_id, u64 runtime_gen, u64 inst_ptr,
                                               u32 xid_code, u32 mmu_fault_info, u32 *ch,
                                               u32 *tsg, u32 *diag, bool *stale, bool *retry)
{
    assert(locked && gpu_id == 0xa00 && runtime_gen == 7 && inst_ptr == 0x12345000);
    printf("recover xid=%u info=0x%x\n", xid_code, mmu_fault_info);
    *ch = 8;
    *tsg = 3;
    diag[0] = 0xa;
    diag[1] = 0xb;
    diag[2] = 0xc;
    return 1;
}
static void nv_rs_rmapi_mmu_fault_text(u32 gpu_id, u64 va, u32 info, char *out, size_t len)
{
    assert(locked && gpu_id == 0xa00 && va == 0xdeadbe0000ull && info == 0x10100);
    assert((size_t)snprintf(out, len, "%s", TEXT) < len);
}

HANDLER

int main(void)
{
    static const u32 xids[] = {31, 13};
    bool retry = true;

    for (int i = 0; i < 2; i++) {
        assert(nv_rs_rmapi_handle_rc_fault_ex(0xa00, true, 7, 0x12345000, 0xdeadbe0000ull,
                                              xids[i], 0x10100, &retry) == 1);
        assert(!retry && !locked);
    }
    return 0;
}
"""


if __name__ == "__main__":
    unittest.main()
