"""s2idle_keep_gpu (pci_driver.c): when a suspend leaves the GPU running, and what resume does then."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
#define EIO 5
#define EBUSY 16
#define NV_RS_GATE_DRAIN_MS 12000u
#define ENOSYS 38
#define CONFIG_SUSPEND 1
#define PM_SUSPEND_TO_IDLE 1
#define PM_SUSPEND_MEM 3
#define NV_RS_PM_ACTION_STANDBY 1u
#define READ_ONCE(x) (x)
#define dev_info(d, ...) ((void)(d), (void)snprintf(NULL, 0, __VA_ARGS__))
#define dev_err dev_info
#define dev_warn dev_info
struct device { int unused; };
struct pci_dev { struct device dev; };
struct nv_rs_gpu_owner { int unused; };
#define to_pci_dev(d) ((struct pci_dev *)(d))
static struct nv_rs_gpu_owner owner;
static bool s2idle_keep_gpu, suspended, active, in_use, lost, stopped, bound;
static int supplied, pm_suspend_target_state, saves, save_error, teardowns, resumes;
static void *pci_get_drvdata(struct pci_dev *p) { (void)p; return bound ? &owner : NULL; }
static void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *o) { return o; }
static int gate_error;
static bool gate_closed;
static unsigned int nv_rs_pm_gate_timeouts, gate_timeouts;
static int nv_rs_gate_close(const void *d, unsigned int ms) { (void)d; (void)ms; gate_closed = !gate_error; return gate_error; }
static void nv_rs_gate_open(const void *d) { (void)d; gate_closed = false; }
static unsigned int nv_rs_gate_timeouts(void) { return gate_timeouts; }
static bool nv_rs_gpu_pm_is_suspended(const void *g) { (void)g; return suspended; }
static bool nv_rs_gpu_owner_runtime_active(struct nv_rs_gpu_owner *o) { (void)o; return active; }
static int power_supply_is_system_supplied(void) { return supplied; }
static u32 nv_rs_pdev_gpu_id(struct pci_dev *p) { (void)p; return 0x100; }
static bool nv_rs_uvm_gpu_in_use(u32 id) { assert(id == 0x100 && gate_closed); return in_use; }
static int nv_rs_gpu_pm_verify_alive(void *g) { (void)g; return lost ? -EIO : 0; }
static bool nv_rs_ga10x_gsp_alive(u32 id) { assert(id == 0x100); return !stopped; }
static int pci_save_state(struct pci_dev *p) { (void)p; ++saves; return save_error; }
static int teardown_error;
static int nv_rs_pm_do_suspend(struct device *d, u32 action) {
    (void)d; assert(action == NV_RS_PM_ACTION_STANDBY && gate_closed); ++teardowns; suspended = !teardown_error; return teardown_error;
}
static int nv_rs_pm_do_resume(struct device *d) { (void)d; assert(gate_closed); if (suspended) ++resumes; suspended = false; return 0; }
"""
MAIN = r"""
static void reset(void) {
    s2idle_keep_gpu = active = in_use = bound = true; supplied = 1; suspended = lost = stopped = false;
    pm_suspend_target_state = PM_SUSPEND_TO_IDLE; saves = save_error = teardowns = resumes = 0;
    gate_error = 0; gate_closed = false; gate_timeouts = nv_rs_pm_gate_timeouts;
}
#define TORN_DOWN(change) do { reset(); change; assert(nv_rs_pmops_suspend(&pdev.dev) == 0); \
    assert(teardowns == 1 && gate_closed); assert(nv_rs_pmops_resume(&pdev.dev) == 0 && !gate_closed); } while (0)
int main(void) {
    struct pci_dev pdev;
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && saves == 1 && teardowns == 0 && gate_closed);
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 0 && resumes == 0 && !gate_closed);
    /* a call is still inside, or another GPU gave up: the sleep is refused before the GPU is touched */
    reset(); gate_error = -EBUSY;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EBUSY && saves == 0 && teardowns == 0 && !gate_closed);
    reset(); ++gate_timeouts;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EBUSY && saves == 0 && teardowns == 0 && !gate_closed);
    TORN_DOWN(s2idle_keep_gpu = false);
    TORN_DOWN(pm_suspend_target_state = PM_SUSPEND_MEM);
    TORN_DOWN(active = false);
    TORN_DOWN(supplied = 0);
    TORN_DOWN(supplied = -ENOSYS); /* a kernel without CONFIG_POWER_SUPPLY cannot tell */
    TORN_DOWN(in_use = false);
    TORN_DOWN(lost = true);
    TORN_DOWN(stopped = true);
    TORN_DOWN(save_error = -EIO);
    /* it stayed on, but was lost while the system slept */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    lost = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1 && !gate_closed);
    /* it cannot be torn down: no success for a GPU whose GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
    stopped = true; teardown_error = -EIO;
    assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && resumes == 0 && !gate_closed);
    teardown_error = 0;
    /* the GPU answers, but its GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    stopped = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1 && !gate_closed);
    return 0;
}
"""


class S2idleKeepGpu(unittest.TestCase):
    def test_decision_and_resume(self) -> None:
        source = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text()
        functions = [
            re.search(rf"^static \w+ {name}\(.*?^}}\n", source, re.S | re.M).group(0)
            for name in (
                "nv_rs_pm_session_alive", "nv_rs_pm_stays_on", "nv_rs_pm_system_suspend", "nv_rs_pm_system_resume",
                "nv_rs_pmops_suspend", "nv_rs_pmops_resume")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text(PRELUDE + "\n".join(functions) + MAIN)
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror",
                 f"{directory}/test.c", "-o", program], check=True)
            run_probe(program, "s2idle_keep_gpu")


if __name__ == "__main__":
    unittest.main()
