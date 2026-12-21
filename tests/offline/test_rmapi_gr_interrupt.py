"""Exercise the kernel-only GR interrupt service with scripted PCI reads."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "src/nvidia/kernel/rmapi_engine.rs"

# The kernel module cannot be linked in a host test. Compile the production
# methods against a PCI stub and record every MMIO access they issue.
HARNESS = r"""
use std::collections::VecDeque;

// The engine shares its checked PCI reader with other engines. Keep its
// unit-test hooks inactive so all operations reach the scripted PCI stub.
use Pci as c_void;
type NvStatus = u32;
#[allow(non_snake_case)]
const fn NvStatus(raw: u32) -> NvStatus { raw }
unsafe fn nv_rs_bringup_note(_: *mut Pci, _: u32, _: u32) {}
const FECS_CURRENT_CTX: u32 = 0x0040_9b00;
mod status {
    pub const INVALID_STATE: u32 = 1;
}
mod nv_rs_core {
    pub mod gpu {
        pub mod hwpm {
            pub const NV_PGRAPH_PRI_GPCS_TPCS_SM_HWW_WARP_ESR: u32 = 0x0041_9e48;
            pub const NV_PGRAPH_PRI_GPCS_TPCS_SM_HWW_GLOBAL_ESR: u32 = 0x0041_9e50;
        }
        pub mod bar0_poll {
            pub fn is_pri_fault_word(v: u32) -> bool {
                v == u32::MAX || (v >> 20) == 0xbad
            }
        }
    }
}
mod tests {
    use super::{NvStatus, Pci};
    pub fn mock_pci_read32(_: *mut Pci, _: u64) -> Option<Result<u32, NvStatus>> { None }
    pub fn mock_pci_write32(_: *mut Pci, _: u64, _: u32) -> Option<Result<(), NvStatus>> { None }
}

/* PCI_READER */

struct Pci {
    status: VecDeque<Option<u32>>,
    trap_addr: u32,
    trap_data: u32,
    fifo_ctl: Option<u32>,
    fail_write_reg: Option<u64>,
    accesses: Vec<(char, u64, u32)>,
}

unsafe fn nv_rs_pci_read32(pci: *mut Pci, reg: u64, out: *mut u32) -> i32 {
    let pci = unsafe { &mut *pci };
    let value = match reg {
        0x40_0100 => pci.status.pop_front().unwrap_or(Some(0)),
        0x40_0704 => Some(pci.trap_addr),
        0x40_0708 => Some(pci.trap_data),
        0x40_0500 => pci.fifo_ctl,
        _ => Some(0),
    };
    pci.accesses.push(('r', reg, value.unwrap_or(0)));
    if let Some(value) = value {
        unsafe { *out = value };
        0
    } else {
        -5
    }
}

unsafe fn nv_rs_pci_write32(pci: *mut Pci, reg: u64, value: u32) -> i32 {
    let pci = unsafe { &mut *pci };
    pci.accesses.push(('w', reg, value));
    if pci.fail_write_reg == Some(reg) { -5 } else { 0 }
}

#[derive(Clone, Copy)]
struct ArchMode {
    maxwell: bool,
}

impl ArchMode {
    fn is_maxwell(self) -> bool { self.maxwell }
}

struct LiveEngine {
    active: bool,
    pci: *mut Pci,
    gpu_id: u32,
    runtime_gen: u64,
    arch_mode: ArchMode,
}

#[derive(Default)]
struct PgraphExceptionSummary {
    exception: u32,
    current_ctx: u32,
    gpc_detail: u32,
    warp_esr: u32,
}

impl PgraphExceptionSummary {
    fn fatal_xid_code(&self) -> Option<u32> { None }
    fn faulting_inst_ptr(&self) -> Option<u64> { None }
}

unsafe fn nv_rs_rmapi_pgraph_rc_reserve_slot(_: u32, _: bool) -> u64 { 1 }
unsafe fn nv_rs_rmapi_pgraph_rc_release_slots(_: u32, _: u64, _: u32) {}

unsafe fn nv_rs_rmapi_schedule_pgraph_rc_fault(
    _: u32,
    _: u64,
    _: u64,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u64,
) {}

fn clear_pgraph_exceptions_into(
    _: &mut LiveEngine,
    _: bool,
    _: &mut PgraphExceptionSummary,
) -> Result<(), NvStatus> {
    panic!("fixture has no PGRAPH exception interrupt");
}

#[allow(dead_code)]
enum PgraphClearPhaseError {
    CaptureFailed(NvStatus),
    CleanupFailed(NvStatus),
}

#[allow(dead_code)]
fn clear_pgraph_exceptions_capturing(
    _: &mut LiveEngine,
    _: bool,
    _: &mut PgraphExceptionSummary,
) -> Result<(), PgraphClearPhaseError> {
    panic!("fixture has no PGRAPH exception interrupt");
}

struct LiveIrqContext {
    pgraph_fifo_enable_pending: std::sync::atomic::AtomicBool,
}

use std::sync::atomic::Ordering;

impl LiveEngine {
    fn live_irq_ctx(&self) -> Option<&LiveIrqContext> {
        None
    }

    fn clear_pfifo_pbdma_intrs(&mut self) {
        panic!("fixture has no PFIFO interrupt");
    }

    /* ENGINE_METHODS */
}

fn service(status: Option<u32>) -> Vec<(char, u64, u32)> {
    let mut pci = Pci {
        status: [status, Some(0)].into(),
        trap_addr: 0,
        trap_data: 0,
        fifo_ctl: Some(0),
        fail_write_reg: None,
        accesses: Vec::new(),
    };
    LiveEngine {
        active: true,
        pci: &mut pci,
        gpu_id: 0,
        runtime_gen: 1,
        arch_mode: ArchMode { maxwell: false },
    }
    .service_interrupts();
    pci.accesses
}

#[test]
fn invalid_status_stops_before_any_trap_read_or_write() {
    for status in [Some(0xbad0_0200), Some(0xbad0_0010), Some(u32::MAX), Some(0), None] {
        assert_eq!(service(status), [
            ('r', 0x2100, 0),
            ('r', 0x40_0100, status.unwrap_or(0)),
        ], "status {status:x?}");
    }
}

#[test]
fn valid_interrupts_keep_the_ack_and_fifo_enable() {
    for status in [0x200, 0x10] {
        let accesses = service(Some(status));
        let writes: Vec<_> = accesses.iter().copied()
            .filter(|&(op, _, _)| op == 'w').collect();
        let mut expected = vec![('w', 0x40_0100, status), ('w', 0x40_0500, 1)];
        if status == 0x10 {
            assert!(accesses.contains(&('r', 0x40_0704, 0)));
            expected.insert(0, ('w', 0x40_0500, 0x1_0000));
        }
        assert_eq!(writes, expected);
    }
}

#[test]
fn maxwell_sw_method_withholds_ack_when_fifo_ctl_fails() {
    for (fifo_ctl, fail_write_reg) in [
        (Some(0xbad0_0001), None),
        (None, None),
        (Some(0), Some(0x40_0500)),
        (Some(0), Some(0x41_9e44)),
        (Some(0), Some(0x41_9e4c)),
    ] {
        let mut pci = Pci {
            status: [Some(0x10), Some(0)].into(),
            trap_addr: 0x1528,
            trap_data: 0x5,
            fifo_ctl,
            fail_write_reg,
            accesses: Vec::new(),
        };
        LiveEngine {
            active: true,
            pci: &mut pci,
            gpu_id: 0,
            runtime_gen: 1,
            arch_mode: ArchMode { maxwell: true },
        }
        .service_interrupts();
        assert!(!pci.accesses.contains(&('w', 0x40_0100, 0x10)));
    }
}

#[test]
fn maxwell_1528_trap_matches_between_poll_and_threaded_irq_paths() {
    for (trap_addr, trap_data, expected_mask) in [
        (0x1528, 1u32, u32::MAX),
        (0x5528, 1u32, u32::MAX), // bits 14/15 set (outside 0x3ffc method mask)
        (0xd528, 0u32, 0u32),
    ] {
        // Polled path (`LiveEngine::service_interrupts`)
        let mut poll_pci = Pci {
            status: [Some(0x10), Some(0)].into(),
            trap_addr,
            trap_data,
            fifo_ctl: Some(0),
            fail_write_reg: None,
            accesses: Vec::new(),
        };
        LiveEngine {
            active: true,
            pci: &mut poll_pci,
            gpu_id: 0,
            runtime_gen: 1,
            arch_mode: ArchMode { maxwell: true },
        }
        .service_interrupts();
        let poll_writes: Vec<_> = poll_pci
            .accesses
            .iter()
            .copied()
            .filter(|&(op, _, _)| op == 'w')
            .collect();
        assert_eq!(
            poll_writes,
            vec![
                ('w', 0x41_9e44, expected_mask),
                ('w', 0x41_9e4c, expected_mask),
                ('w', 0x40_0500, 0x1_0000),
                ('w', 0x40_0100, 0x10),
                ('w', 0x40_0500, 1),
            ]
        );

        // Threaded IRQ path helper (`service_maxwell_pgraph_sw_method`)
        let mut irq_writes: Vec<(u32, u32)> = Vec::new();
        let ok = service_maxwell_pgraph_sw_method(
            &mut irq_writes,
            |_, reg| match reg {
                0x40_0704 => Ok(trap_addr),
                0x40_0708 => Ok(trap_data),
                0x40_0500 => Ok(0),
                _ => Ok(0),
            },
            |writes, reg, val| {
                writes.push((reg, val));
                Ok(())
            },
        );
        assert!(ok);
        assert_eq!(
            irq_writes,
            vec![
                (0x41_9e44, expected_mask),
                (0x41_9e4c, expected_mask),
                (0x40_0500, 0x1_0000),
            ]
        );
    }
}
"""


class GrInterruptServiceTests(unittest.TestCase):
    def test_mmio_accesses(self):
        engine = ENGINE.read_text()
        # Both threaded IRQ (inside the bit 0x10 software-method branch) and polled paths
        # must share the exact Maxwell SW-method helper.
        self.assertGreaterEqual(engine.count("service_maxwell_pgraph_sw_method("), 2)
        threaded = engine.split("fn service_maxwell_thread(", 1)[1].split("\n    }", 1)[0]
        self.assertRegex(
            threaded,
            r"if\s*\(gr_intr\s*&\s*0x10\)\s*!=\s*0[\s\S]*?service_maxwell_pgraph_sw_method\(",
        )
        live = engine.split("impl LiveEngine {", 1)[1].split("\n}", 1)[0]
        methods = re.findall(
            r"^    (?:pub )?fn (?:rd32|wr32|pci_read32_checked|pci_write32_checked|"
            r"read_pci_checked|read_pri_register|service_interrupts)\(.*?^    \}",
            live, re.MULTILINE | re.DOTALL,
        )
        reader = re.search(
            r"^pub\(crate\) fn pci_read32_checked\(.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        writer = re.search(
            r"^pub\(crate\) fn pci_write32_checked\(.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        sw_method = re.search(
            r"^pub\(crate\) fn service_maxwell_pgraph_sw_method<.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        gpc_esr = re.search(
            r"^pub\(crate\) fn clear_maxwell_pgraph_gpc_esr<.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(reader)
        self.assertIsNotNone(writer)
        self.assertIsNotNone(sw_method)
        self.assertIsNotNone(gpc_esr)
        clear = re.search(
            r"^pub\(crate\) fn clear_maxwell_pgraph_exceptions<.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(clear)
        registers = re.findall(
            r"^const MAXWELL_(?:GPC_ESR_SUMMARY_REGS|GPC_ESR_SUBUNIT_REGS|PPCS_PES_HWW_ESR):.*?;$",
            engine, re.MULTILINE | re.DOTALL,
        )
        self.assertEqual(len(registers), 3)
        harness = HARNESS.replace(
            "/* PCI_READER */",
            reader.group() + "\n" + writer.group() + "\n" + sw_method.group() + "\n" + gpc_esr.group()
            + "\n" + "\n".join(registers) + "\n" + clear.group(),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "gr_interrupt.rs"
            runner = Path(directory) / "gr_interrupt"
            source.write_text(harness.replace("/* ENGINE_METHODS */", "\n".join(methods)))
            subprocess.run(
                ["rustc", "--edition=2024", "--test", source, "-o", runner],
                cwd=ROOT, check=True,
            )
            subprocess.run([runner], check=True)


if __name__ == "__main__":
    unittest.main()
