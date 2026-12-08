//! A kernel-internal GM200 GR channel that loads a copy of the golden context
//! and proves GR ran with it: SET_OBJECT MAXWELL_B, a GR semaphore release
//! (3D `SET_REPORT_SEMAPHORE`, executed by GR) and a host semaphore release.
//!
//! RAMFC from 580 `_nv028300rm` with the GM200 bodies of its KernelChannel
//! slots (setter `_nv005971rm`, chip word 0x1a). Shared with GV100
//! (`fifo::initialize_ramfc`): GPFIFO 0x48/0x4c, 0x10 = 0xface, 0x84 =
//! 0x20400000, 0x94 = 0x30000000 | device mask, 0x30 acquire, 0xf8 =
//! 0x10003080, 0xe8 = chid, 0xe4 = privileged. GM200 differences:
//! * +0x458 `_nv028000rm`: 0x9c = 0x100 (GV100 empty);
//! * +0x530 `_nv028016rm`: only 0xfc bit 0 (no VEID in 0xfc/0x218); the bit
//!   comes from slot +0x1c0 of the `gpu+0x22d0` object, not traced, written 0
//!   here (nouveau gk104 also leaves it clear);
//! * +0x560, +0x590, +0x5a0, +0x5b0, +0x5b8 empty: no 0xf4 flags, no method
//!   buffer (0x220/0x224), no 0xac CE-valid bit.
//!
//! USERD words (OBJFIFO +0x3a0, GM200 `_nv027748rm`) encode as on GV100
//! (`fifo::userd_words`). The instance block is MMU v1
//! (`pmu_vaspace_v1::Space`) with the engine pointer at 0x210/0x214.
//!
//! The space maps the context copy and the golden global buffers in the
//! golden order, so every VA the saved image holds stays valid, then one work
//! area: GPFIFO at +0, pushbuffer at +0x1000, semaphores at +0x2000.
//!
//! USERD through BAR1. A Maxwell host only binds a channel when 0x2254 (the
//! BAR1 address of the USERD area) is enabled: without it the bind fails
//! with code 2 in 0x252c (SNOOP_WITHOUT_BAR1, seen on the M40), and the host
//! learns of GP_PUT updates by snooping BAR1 writes to that area. 580 does
//! this in KernelFifo PostLoad (`_nv040427rm`: channels * 0x200 bytes of
//! USERD mapped in BAR1, 0x2254 = offset >> 12 | 1 << 28 through
//! `_nv040417rm`, `fifo::load::set_bar1_userd_base`). The legacy Maxwell path
//! has no BAR1 space, so the test channel builds a temporary one: an MMU v1
//! space (`pmu_vaspace_v1::Space`) mapping a USERD block of (chid + 1) *
//! 0x200 bytes, bound at 0x1704 as KernelBus `_nv039290rm` does (0x8000_0000
//! | target << 28 | inst >> 12, then 0x1710 & 3 polled to 0). The channel
//! USERD is block + chid * 0x200 and GP_PUT is written through PCI BAR1.
//! Teardown restores 0x2254 and 0x1704 to the values read before.
//!
//! Context header. After copying the golden image, 580 `_nv033190rm` (the
//! per-channel golden load) rewrites the header of the copy through GR slots
//! whose GM200 bodies are: 0x10f0 `_nv033191rm` (0xf4 = 0xf8 = 0), 0xde8
//! `_nv031765rm` (0x20 = zcull VA shifted right by 8), 0xdf0 `_nv031758rm`
//! (0x2c = PM VA shifted the same way), `_nv033828rm` (0x28 bit 3), 0xe40
//! `_nv033720rm` (0x28 bit 6); 0x1190,
//! 0x1198, 0xe08 and 0xe10 return 0. The function itself writes 0x14/0x18
//! (patch buffer VA), 0x10 (patch count), 0x1c (zcull mode 0/1/2) and 0x28
//! (PM mode). Field names from nvgpu gm20b `ctxsw_prog`; nouveau gf100 writes
//! the same offsets. Here: no zcull and no PM buffer, a zeroed patch buffer
//! of one page with count 0, and 0x1c = 1 (no zcull ctxsw, the value the
//! golden header gets before the save). Not traced: the default zcull mode of
//! 580's context object (+0x48).
//! Deviation, declared: 580 maps USERD from the top of BAR1 (flags 0x4a4,
//! downward); here it sits at the first address of the space.
use super::golden_channel_gm200::{engine_pointer, Backings, ENGINE_PTR_HI, ENGINE_PTR_LO};
use super::golden_run_gm200::Vram;
use super::golden_run_gm200::{checked_topology, KEYS};
use super::gr_golden::{is_pri_error, Io, GR_STATUS};
use super::gr_golden_gm200::{commit_global_buffers, Buffers, Sizes};
use super::legacy_hal::fifo as lfifo;
use super::legacy_hal::MmioOp;
use super::pmu_vaspace_v1::{directory_bytes, table_bytes, Backing, Layout, Space};
use crate::fifo::userd_words;
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;

pub const BIG_PAGE_SHIFT: u8 = super::golden_run_gm200::BIG_PAGE_SHIFT;
pub const MAXWELL_B: u32 = 0xb197;
pub const WORK_BYTES: u64 = 0x3000;
pub const GPFIFO_OFFSET: u64 = 0;
pub const GPFIFO_ENTRIES: u32 = 0x200;
pub const PUSH_OFFSET: u64 = 0x1000;
pub const GR_SEM_OFFSET: u64 = 0x2000;
pub const HOST_SEM_OFFSET: u64 = 0x2010;
pub const GR_PAYLOAD: u32 = 0xcafe_0001;
pub const HOST_PAYLOAD: u32 = 0xcafe_0002;
/// The GR runlist.
pub const RUNLIST: u32 = 0;
pub const PFIFO_PREEMPT: u32 = 0x2634;
pub const PFIFO_INTR: u32 = 0x2100;
pub const GR_INTR: u32 = 0x40_0100;
/// FIFO state read after the run attempt, before teardown (diagnostic only):
/// PMC enable, BAR1 block, PBDMA map 0, scheduler disable, 0x2254
/// (host load), bind error code, runlist 0 info, PFIFO intr enable.
pub const FIFO_REGS: [u32; 8] = [
    0x200, BAR1_BLOCK, 0x2390, 0x2630, 0x2254, 0x252c, 0x2284, 0x2140,
];
/// `FIFO_REGS` values, then the channel CCSR instance word.
pub const FIFO_WORDS: usize = FIFO_REGS.len() + 1;
/// KernelBus `_nv039290rm`: the BAR1 block register.
pub const BAR1_BLOCK: u32 = 0x1704;
/// Polled after the BAR1 bind until bits 0..1 clear.
pub const BAR1_BIND_STATUS: u32 = 0x1710;
/// `fifo::load::BAR1_USERD_BASE`.
pub const BAR1_USERD_BASE: u32 = crate::fifo::load::BAR1_USERD_BASE;
/// USERD bytes per channel (`_nv040366rm`).
pub const USERD_BYTES: u64 = 0x200;

/// The 0x1704 value that binds a BAR1 instance block in video memory.
pub const fn bar1_block(inst: u64) -> u32 {
    0x8000_0000 | ((inst >> 12) as u32 & 0x0fff_ffff)
}

/// The 0x2254 value for a USERD area at `bar1_offset`, enabled (what
/// `fifo::load::set_bar1_userd_base(io, 1, bar1_offset)` writes).
pub const fn userd_base_word(bar1_offset: u64) -> u32 {
    ((bar1_offset >> 12) as u32 & 0x0fff_ffff) | 1 << 28
}

/// Bytes of the USERD block that holds `chid`, rounded up to a page.
pub const fn userd_block_bytes(chid: u32) -> u64 {
    ((chid as u64 + 1) * USERD_BYTES).div_ceil(0x1000) * 0x1000
}

/// CPU access to PCI BAR1.
pub trait Bar1 {
    /// Maps `bytes` of BAR1 from `offset` for the CPU.
    fn bar1_map(&mut self, offset: u64, bytes: u64) -> bool;
    /// Writes a word at `offset` inside the mapping.
    fn bar1_write32(&mut self, offset: u64, value: u32) -> bool;
    fn bar1_unmap(&mut self);
}

/// GR and host error state read with `FIFO_REGS` (diagnostic only): GR
/// exception, FECS host interrupt status, FECS mailboxes 0, 1 and 6 (error
/// code), FECS current and new context, PBDMA 0 interrupts 0 and 1, PFIFO
/// MMU fault id, sched error code, engine 0 status, PBDMA 0 status, MMU fault
/// slot 0 (inst, address low/high, info), PFIFO intr.
pub const ERR_REGS: [u32; 18] = [
    0x40_0108, 0x40_9c18, 0x40_9800, 0x40_9804, 0x40_9818, 0x40_9b00, 0x40_9b04, 0x4_0108,
    0x4_0148, 0x2a00, 0x254c, 0x2640, 0x3080, 0x2800, 0x2804, 0x2808, 0x280c, 0x2100,
];
/// Read before anything is written (PFIFO intr, MMU fault id, GR engine status,
/// sched error), to tell errors left by an earlier open from this run.
pub const ENTRY_REGS: [u32; 4] = [0x2100, 0x2a00, 0x2640, 0x254c];
/// The context header words `_nv033190rm` rewrites, in this order.
pub const HEADER_WORDS: [u64; 9] = [0x10, 0x14, 0x18, 0x1c, 0x20, 0x28, 0x2c, 0xf4, 0xf8];
/// Patch buffer: one zeroed page, count 0.
pub const PATCH_BYTES: u64 = 0x1000;
/// Header +0x1c: zcull mode "no context switch".
pub const ZCULL_MODE_NO_CTXSW: u32 = 1;

/// Diagnostic values the run hands to [`Report`] as it reads them, by index:
/// `ERR_REGS` values from [`REPORT_ERR`], golden header words (at
/// `HEADER_WORDS`, before the rewrite) from [`REPORT_HEADER`]. Kept out of
/// [`Outcome`] so the kernel build moves no large struct (no memcpy).
pub const REPORT_ERR: usize = 0;
pub const REPORT_HEADER: usize = ERR_REGS.len();
pub const REPORT_ENTRY: usize = REPORT_HEADER + HEADER_WORDS.len();
/// Golden header words outside the rewrite (gm20b ctxsw_prog: context count,
/// GPC count, priv ctl, misc options, priv access map, context id, magic
/// 0x600dc0de at 0xfc), read from the golden image and then from the copy.
pub const PROBE_WORDS: [u64; 10] = [0x0, 0x4, 0x8, 0xc, 0x3c, 0xa0, 0xa4, 0xa8, 0xf0, 0xfc];
/// Bytes of the golden image scanned for nonzero words and copy mismatches.
pub const PROBE_SCAN_BYTES: u64 = 0x4000;
pub const REPORT_PROBE: usize = REPORT_ENTRY + ENTRY_REGS.len();
pub const REPORT_COPY: usize = REPORT_PROBE + PROBE_WORDS.len();
/// Nonzero golden words and golden/copy mismatches in the first
/// `PROBE_SCAN_BYTES`, as `nonzero | mismatches << 16`.
pub const REPORT_SCAN: usize = REPORT_COPY + PROBE_WORDS.len();
/// Interrupt status registers acknowledged at entry (PFIFO intr, GR intr, FECS
/// host intr through its clear register 0x409c20), as nouveau's handlers clear
/// them: an earlier run's error left pending (run 9: CTXSW_TIMEOUT sched error)
/// would stop this channel. The interrupt is not serviced while the legacy
/// runtime runs with live_pci_irq=0. Declared deviation: 580 clears these from
/// its interrupt handlers.
pub const ACK_REGS: [(u32, u32); 3] = [
    (0x2100, 0x2100),
    (0x40_0100, 0x40_0100),
    (0x40_9c18, 0x40_9c20),
];
/// Read on failure after `ERR_REGS`: CTXSW mailboxes 2..5 and 7, GR trapped
/// method address/data/code, subchannel 0 class, FECS and GPCCS CPUCTL.
pub const FAIL_REGS: [u32; 11] = [
    0x40_9808, 0x40_980c, 0x40_9810, 0x40_9814, 0x40_981c, 0x40_0704, 0x40_0708, 0x40_0110,
    0x40_4200, 0x40_9100, 0x41_a100,
];
/// `ACK_REGS` status values at entry, then `FAIL_REGS`.
pub const REPORT_ACK: usize = REPORT_SCAN + 1;
pub const REPORT_FAIL: usize = REPORT_ACK + ACK_REGS.len();
/// GR intr and FECS host intr when the host semaphore was seen.
pub const REPORT_AT_HOST: usize = REPORT_FAIL + FAIL_REGS.len();
/// Patch list entries written (0 when the topology check refused).
pub const REPORT_PATCH: usize = REPORT_AT_HOST + 2;
/// The two mark semaphores at the end of the run.
pub const REPORT_MARKS: usize = REPORT_PATCH + 1;
/// Context header magic (gm20b `ctxsw_prog` main and local headers, +0xfc).
pub const CTX_MAGIC: u32 = 0x600d_c0de;
/// Local (FECS and GPC segment) header magic, nvgpu gm20b
/// `ctxsw_prog_local_magic_value`.
pub const CTX_LOCAL_MAGIC: u32 = 0xad0b_ecab;
/// How many magic words the golden image holds, then the offsets of the first
/// `MAGIC_SLOTS` (main header, FECS and GPC local headers expected).
pub const MAGIC_SLOTS: usize = 12;
pub const REPORT_MAGIC: usize = REPORT_MARKS + MARK_PAYLOADS.len();
/// Per-GPC GPCCS state read at entry (GPC g at 0x502000 + g * 0x8000): falcon
/// CPUCTL (+0x100), falcon mailbox0/1 (+0x040/+0x044), CTXSW mailbox 0 and 6
/// (+0x800/+0x818). The golden image has no GPC local headers (run 18), so
/// GPCCS may not have taken part in the save.
pub const GPCCS_REGS: [u32; 5] = [0x100, 0x040, 0x044, 0x800, 0x818];
pub const GPCCS_GPCS: u32 = 6;
pub const REPORT_GPCCS: usize = REPORT_MAGIC + 1 + MAGIC_SLOTS;
/// Nonzero golden words in the first `HEADER_DUMP_BYTES` (main, FECS local and
/// the expected GPC local headers), as offset << 16 | low 16 bits and, next
/// slot, the full value; at most `HEADER_DUMP_SLOTS` pairs.
pub const HEADER_DUMP_BYTES: u64 = 0x800;
pub const HEADER_DUMP_SLOTS: usize = 40;
pub const REPORT_DUMP: usize = REPORT_GPCCS + GPCCS_REGS.len() * GPCCS_GPCS as usize;
/// GPC MMU and FB MMU registers at entry (after the golden run's
/// `init_gpc_mmu`).
pub const MMU_REGS: [u32; 10] = [
    0x41_8880, 0x41_8890, 0x41_8894, 0x41_88b0, 0x41_88b4, 0x41_88b8, 0x10_0c80, 0x10_0cc4,
    0x10_0cc8, 0x10_0ccc,
];
pub const REPORT_MMU: usize = REPORT_DUMP + 2 * HEADER_DUMP_SLOTS;
/// 0x400500 at entry (then set to 0x10001).
pub const REPORT_FIFO_ACCESS: usize = REPORT_MMU + MMU_REGS.len();
pub const GR_FIFO_ACCESS: u32 = 0x40_0500;
pub const REPORT_COUNT: usize = REPORT_FIFO_ACCESS + 1;
/// The TSG holding the test channel. 580 schedules every channel inside a TSG
/// (runlist TSG header, then the channel entries; preempt by TSG).
pub const TSG_ID: u32 = 0;
/// Maxwell 8-byte TSG header runlist entry, as nouveau `gk110_runl_insert_cgrp`
/// and nvgpu gm20b `ram_rl_entry` write it: id, type TSG (bit 13), timeslice
/// scale 3 (bits 14..17), timeout 128 (bits 18..25), channel count (bits 26..31).
/// The GM200 580 writer was not traced (the V100 one uses 16-byte entries with
/// the same scale 3 / timeout 0x80).
pub const fn tsg_header(tsg_id: u32, channels: u32) -> [u32; 2] {
    match lfifo::encode_runlist_tsg_gm200(tsg_id, channels as u8, 3, 128) {
        Some(words) => words,
        // Only evaluated in const context: an out-of-range header fails the build.
        None => panic!("test-channel TSG header out of range"),
    }
}
/// TSG preempt (`0x2634`, type TSG bit 24).
pub const PREEMPT_TSG: u32 = 0x0100_0000;

/// Collects register writes as patch list entries (address, value), the form
/// 580 `_nv033771rm` uses in patch mode for a channel's context (as nvgpu
/// `gr_gk20a_commit_global_ctx_buffers(patch = true)` and nouveau's mmio list).
struct PatchList<'a, E: Vram> {
    e: &'a mut E,
    base: u64,
    count: u32,
}

impl<E: Vram> Io for PatchList<'_, E> {
    fn read32(&mut self, _offset: u32) -> u32 {
        0
    }
    fn write32(&mut self, offset: u32, value: u32) {
        if u64::from(self.count + 1) * 8 <= PATCH_BYTES {
            let at = self.base + u64::from(self.count) * 8;
            Vram::write32(self.e, at, offset);
            Vram::write32(self.e, at + 4, value);
            self.count += 1;
        }
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

/// The global buffer commit for the channel's own buffer VAs, into the patch
/// buffer at `patch`, with the sizes and geometry the golden run used.
/// Returns the entry count (0 when the topology check refuses).
#[inline(never)]
pub fn write_patch<E: Io + Vram>(e: &mut E, patch: u64, buffers: &Buffers) -> u32 {
    let Ok(topo) = checked_topology(e) else {
        return 0;
    };
    let mut sizes = Sizes::gm200_defaults();
    sizes.clamp(u32::from(KEYS.tpc_per_pes_limit));
    let geometry = topo.geometry(&KEYS);
    let mut list = PatchList {
        e,
        base: patch,
        count: 0,
    };
    if !commit_global_buffers(&mut list, buffers, &sizes, &geometry) {
        return 0;
    }
    list.count
}

/// Receives diagnostic values (see [`REPORT_ERR`]).
pub trait Report {
    fn report(&mut self, index: usize, value: u32);
}

/// The header words written into the context copy, `HEADER_WORDS` order.
pub const fn header_values(patch_va: u64) -> [u32; 9] {
    [
        0,
        patch_va as u32,
        (patch_va >> 32) as u32,
        ZCULL_MODE_NO_CTXSW,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// `ACQUIRE` with no timeout (`fifo` `acquire_word` for 0 ms, disabled).
pub const RAMFC_ACQUIRE: u32 = 0x7fff_f902;
const POLLS: u32 = 200_000;

/// The GM200 RAMFC stores after the zero fill of 0x200 bytes, in 580's
/// slot order.
pub fn ramfc_words(chid: u32, gpfifo_va: u64, userd: u64) -> [(u32, u32); 12] {
    let [userd_lo, userd_hi] = userd_words(userd, Aperture::Video).unwrap_or([0, 0]);
    [
        (0x48, gpfifo_va as u32),
        (
            0x4c,
            ((gpfifo_va >> 32) as u32 & 0xff) | (GPFIFO_ENTRIES.trailing_zeros() << 16),
        ),
        (0x10, 0xface),
        (0x9c, 0x100),
        (0x84, 0x2040_0000),
        (0x94, 0x3000_0001),
        (0x30, RAMFC_ACQUIRE),
        (0xf8, 0x1000_3080),
        (0xe8, chid & 0xfff),
        (0xe4, 0),
        (0x08, userd_lo),
        (0x0c, userd_hi),
    ]
}

/// Incrementing method header (`SEC_OP_INC_METHOD`).
/// Host SEMAPHORED: release, 4-byte, RELEASE_WFI disabled (bit 20), so the
/// release does not wait for GR to go idle.
pub const HOST_RELEASE: u32 = 0x0110_0002;
/// The same release waiting for idle first.
pub const HOST_RELEASE_WFI: u32 = 0x0100_0002;
/// Pushbuffer words: host release (no WFI), mark 0 (host release with WFI:
/// GR idle with the channel's context, no GR method yet), SET_OBJECT, mark 1
/// (WFI), GR semaphore, mark 2 (WFI).
pub const PUSH_WORDS: usize = 27;
/// Marks 1 and 2 follow the host semaphore at this stride.
pub const MARK_STRIDE: u64 = 0x10;
pub const MARK_PAYLOADS: [u32; 3] = [0xcafe_0003, 0xcafe_0004, 0xcafe_0005];

pub const fn method(subch: u32, mthd: u32, count: u32) -> u32 {
    0x2000_0000 | (count << 16) | (subch << 13) | (mthd >> 2)
}

/// The pushbuffer: host semaphore release (4 bytes), SET_OBJECT, GR semaphore
/// release (one word). The host release comes first so a run tells whether the
/// channel was fetched before any GR method (FECS state at that moment is
/// reported, `REPORT_AT_HOST`).
pub fn push_words(gr_sem_va: u64, host_sem_va: u64) -> [u32; PUSH_WORDS] {
    let host = |va: u64, payload: u32, release: u32| {
        [
            method(0, 0x10, 4),
            (va >> 32) as u32 & 0xff,
            va as u32,
            payload,
            release,
        ]
    };
    let mark = |n: usize| {
        host(
            host_sem_va + (n as u64 + 1) * MARK_STRIDE,
            MARK_PAYLOADS[n],
            HOST_RELEASE_WFI,
        )
    };
    let mut words = [0u32; PUSH_WORDS];
    let mut at = 0;
    let mut put = |chunk: &[u32]| {
        words[at..at + chunk.len()].copy_from_slice(chunk);
        at += chunk.len();
    };
    put(&host(host_sem_va, HOST_PAYLOAD, HOST_RELEASE));
    put(&mark(0));
    put(&[method(0, 0, 1), MAXWELL_B]);
    put(&mark(1));
    put(&[
        method(0, 0x1b00, 4),
        (gr_sem_va >> 32) as u32 & 0xff,
        gr_sem_va as u32,
        GR_PAYLOAD,
        0x1000_0000,
    ]);
    put(&mark(2));
    words
}

/// One GPFIFO entry for `words` 32-bit words at `va`.
pub const fn gpfifo_entry(va: u64, words: u32) -> [u32; 2] {
    [(va as u32) & !3, ((va >> 32) as u32 & 0xff) | (words << 10)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub status: NvStatus,
    /// 0 prepare, 1 runlist submit, 2 host semaphore, 3 GR semaphore,
    /// 4 teardown, 5 done.
    pub step: u32,
    pub gr_sem: u32,
    pub host_sem: u32,
    pub ccsr: u32,
    pub pfifo_intr: u32,
    pub gr_intr: u32,
    pub gr_status: u32,
    /// `FIFO_REGS` values, then the CCSR instance word.
    pub fifo: [u32; FIFO_WORDS],
    /// 0x1704 and 0x2254 before the run, then GP_PUT read back through
    /// PRAMIN after the BAR1 write (1 when BAR1 reached the USERD block).
    pub bar1: [u32; 3],
    /// False when the channel reached PFIFO and its retirement (TSG preempt and empty
    /// runlist) was not confirmed: the channel stays bound and BAR1 keeps the USERD
    /// space, and the caller must not activate the runtime.
    pub retired: bool,
}

fn exec<I: Io>(io: &mut I, op: MmioOp) -> bool {
    match op {
        MmioOp::Write32 { reg, val } => {
            io.write32(reg, val);
            true
        }
        MmioOp::Read32 { reg } => {
            let _ = io.read32(reg);
            true
        }
        MmioOp::Poll32 { reg, mask, expect } => poll(io, reg, mask, expect),
    }
}

fn poll<I: Io>(io: &mut I, reg: u32, mask: u32, expect: u32) -> bool {
    for _ in 0..POLLS {
        let v = io.read32(reg);
        if is_pri_error(v) {
            return false;
        }
        if v & mask == expect {
            return true;
        }
        io.delay_us(1);
    }
    false
}

fn poll_vram<E: Vram + Io>(e: &mut E, phys: u64, expect: u32) -> (bool, u32) {
    let mut v = 0;
    for _ in 0..POLLS {
        v = Vram::read32(e, phys);
        if v == expect {
            return (true, v);
        }
        Io::delay_us(e, 1);
    }
    (false, v)
}

/// Unmaps the CPU view when this run mapped it, then puts 0x2254 and 0x1704
/// back.
fn bar1_restore<E: Io + Bar1>(e: &mut E, old: [u32; 2], mapped: bool) {
    if mapped {
        e.bar1_unmap();
    }
    Io::write32(e, BAR1_USERD_BASE, old[1]);
    Io::write32(e, BAR1_BLOCK, old[0]);
}

fn alloc_zeroed<V: Vram>(v: &mut V, bytes: u64) -> Option<u64> {
    let phys = v.alloc(bytes, 0x1000)?;
    v.zero(phys, bytes);
    Some(phys)
}

/// Builds the channel on `chid`, runs it and tears it down. `golden` is the
/// golden run's memory; its context is copied, the global buffers are shared.
pub fn run<E: Io + Vram + Bar1 + Report>(e: &mut E, chid: u32, golden: &Backings) -> Outcome {
    let mut out = Outcome {
        status: NvStatus::OK,
        step: 0,
        gr_sem: 0,
        host_sem: 0,
        ccsr: 0,
        pfifo_intr: 0,
        gr_intr: 0,
        gr_status: 0,
        fifo: [0; FIFO_WORDS],
        bar1: [0; 3],
        retired: true,
    };
    let mem = (|| {
        let inst = alloc_zeroed(e, 0x1000)?;
        let dir = alloc_zeroed(e, directory_bytes(BIG_PAGE_SHIFT))?;
        let table = alloc_zeroed(e, table_bytes(BIG_PAGE_SHIFT))?;
        let ctx = e.alloc(golden.ctx_bytes.div_ceil(0x1000) * 0x1000, 0x1000)?;
        let work = alloc_zeroed(e, WORK_BYTES)?;
        let block = alloc_zeroed(e, userd_block_bytes(chid))?;
        let runlist = alloc_zeroed(e, 0x1000)?;
        let b_inst = alloc_zeroed(e, 0x1000)?;
        let b_dir = alloc_zeroed(e, directory_bytes(BIG_PAGE_SHIFT))?;
        let b_table = alloc_zeroed(e, table_bytes(BIG_PAGE_SHIFT))?;
        let patch = alloc_zeroed(e, PATCH_BYTES)?;
        Some([
            inst, dir, table, ctx, work, block, runlist, b_inst, b_dir, b_table, patch,
        ])
    })();
    let Some([inst, dir, table, ctx, work, block, runlist, b_inst, b_dir, b_table, patch]) = mem
    else {
        out.status = crate::rmapi::status::NO_MEMORY;
        return out;
    };
    let userd = block + u64::from(chid) * USERD_BYTES;
    for (i, &reg) in ENTRY_REGS.iter().enumerate() {
        let value = Io::read32(e, reg);
        e.report(REPORT_ENTRY + i, value);
    }
    for (i, &off) in HEADER_WORDS.iter().enumerate() {
        let value = Vram::read32(e, golden.ctx + off);
        e.report(REPORT_HEADER + i, value);
    }
    for g in 0..GPCCS_GPCS {
        for (i, &reg) in GPCCS_REGS.iter().enumerate() {
            let value = Io::read32(e, 0x50_2000 + g * 0x8000 + reg);
            e.report(REPORT_GPCCS + g as usize * GPCCS_REGS.len() + i, value);
        }
    }
    // GR FIFO access on before the channel runs (gr_load leaves it to here).
    let fifo_access = Io::read32(e, GR_FIFO_ACCESS);
    e.report(REPORT_FIFO_ACCESS, fifo_access);
    Io::write32(e, GR_FIFO_ACCESS, 0x1_0001);
    for (i, &reg) in MMU_REGS.iter().enumerate() {
        let value = Io::read32(e, reg);
        e.report(REPORT_MMU + i, value);
    }
    for (i, &(status, clear)) in ACK_REGS.iter().enumerate() {
        let value = Io::read32(e, status);
        e.report(REPORT_ACK + i, value);
        if value != 0 && value != u32::MAX {
            Io::write32(e, clear, value);
        }
    }
    for (i, &off) in PROBE_WORDS.iter().enumerate() {
        let value = Vram::read32(e, golden.ctx + off);
        e.report(REPORT_PROBE + i, value);
    }
    e.copy(ctx, golden.ctx, golden.ctx_bytes);
    for (i, &off) in PROBE_WORDS.iter().enumerate() {
        let value = Vram::read32(e, ctx + off);
        e.report(REPORT_COPY + i, value);
    }
    let (mut nonzero, mut mismatches) = (0u32, 0u32);
    let mut off = 0;
    while off < PROBE_SCAN_BYTES.min(golden.ctx_bytes) {
        let a = Vram::read32(e, golden.ctx + off);
        nonzero += u32::from(a != 0);
        mismatches += u32::from(a != Vram::read32(e, ctx + off));
        off += 4;
    }
    e.report(REPORT_SCAN, nonzero | mismatches << 16);
    let mut found = 0u32;
    let mut off = 0;
    while off < golden.ctx_bytes {
        let word = Vram::read32(e, golden.ctx + off);
        if word == CTX_MAGIC || word == CTX_LOCAL_MAGIC {
            if (found as usize) < MAGIC_SLOTS {
                e.report(REPORT_MAGIC + 1 + found as usize, off as u32);
            }
            found += 1;
        }
        off += 4;
    }
    e.report(REPORT_MAGIC, found);
    let mut slot = 0;
    let mut off = 0;
    while off < HEADER_DUMP_BYTES.min(golden.ctx_bytes) && slot < HEADER_DUMP_SLOTS {
        let word = Vram::read32(e, golden.ctx + off);
        if word != 0 {
            e.report(REPORT_DUMP + 2 * slot, off as u32);
            e.report(REPORT_DUMP + 2 * slot + 1, word);
            slot += 1;
        }
        off += 4;
    }

    let Ok(mut space) = Space::new(Layout {
        big_page_shift: BIG_PAGE_SHIFT,
        instance_block: inst,
        directory: dir,
        table,
    }) else {
        out.status = NvStatus::INVALID_ARGUMENT;
        return out;
    };
    let maps = [
        (ctx, golden.ctx_bytes),
        (golden.bundle, golden.bundle_bytes),
        (golden.pagepool, golden.pagepool_bytes),
        (golden.attrib, golden.attrib_bytes),
        (work, WORK_BYTES),
        (patch, PATCH_BYTES),
    ];
    let mut vas = [0u64; 6];
    for (va, &(phys, bytes)) in vas.iter_mut().zip(maps.iter()) {
        match space.map(phys, bytes, Backing::Video) {
            Ok(v) => *va = v,
            Err(status) => {
                out.status = status;
                return out;
            }
        }
    }
    let (ctx_va, work_va, patch_va) = (vas[0], vas[4], vas[5]);
    for (&off, value) in HEADER_WORDS.iter().zip(header_values(patch_va)) {
        Vram::write32(e, ctx + off, value);
    }
    let buffers = Buffers {
        pagepool_va: vas[2],
        pagepool_bytes: golden.pagepool_bytes,
        bundle_va: vas[1],
        attrib_va: vas[3],
    };
    let patched = write_patch(e, patch, &buffers);
    e.report(REPORT_PATCH, patched);
    Vram::write32(e, ctx + 0x10, patched);
    if space
        .writes(|phys, value| {
            Vram::write32(e, phys, value);
            Ok(())
        })
        .is_err()
    {
        out.status = NvStatus::INVALID_ARGUMENT;
        return out;
    }
    for (phys, value) in space.instance_words() {
        Vram::write32(e, phys, value);
    }
    let (lo, hi) = engine_pointer(ctx_va);
    Vram::write32(e, inst + ENGINE_PTR_LO, lo);
    Vram::write32(e, inst + ENGINE_PTR_HI, hi);
    for (off, value) in ramfc_words(chid, work_va + GPFIFO_OFFSET, userd) {
        Vram::write32(e, inst + u64::from(off), value);
    }
    let push = push_words(work_va + GR_SEM_OFFSET, work_va + HOST_SEM_OFFSET);
    for (i, &w) in push.iter().enumerate() {
        Vram::write32(e, work + PUSH_OFFSET + 4 * i as u64, w);
    }
    let entry = gpfifo_entry(work_va + PUSH_OFFSET, push.len() as u32);
    Vram::write32(e, work + GPFIFO_OFFSET, entry[0]);
    Vram::write32(e, work + GPFIFO_OFFSET + 4, entry[1]);
    let tsg = const { tsg_header(TSG_ID, 1) };
    let rl = lfifo::encode_runlist_channel_v1(chid);
    for (i, w) in [tsg[0], tsg[1], rl[0], rl[1]].into_iter().enumerate() {
        Vram::write32(e, runlist + 4 * i as u64, w);
    }
    e.flush();
    // Maxwell TLB invalidate for the new directory (as in golden_run_gm200); the
    // runlist is not submitted unless it completed.
    if !super::golden_run_gm200::invalidate_tlb(e, dir) {
        out.status = super::gr_golden::TIMEOUT;
        return out;
    }

    // BAR1: a space mapping the USERD block, bound at 0x1704, 0x2254 set,
    // the block mapped for the CPU.
    let Ok(mut bar1) = Space::new(Layout {
        big_page_shift: BIG_PAGE_SHIFT,
        instance_block: b_inst,
        directory: b_dir,
        table: b_table,
    }) else {
        out.status = NvStatus::INVALID_ARGUMENT;
        return out;
    };
    let block_bytes = userd_block_bytes(chid);
    let userd_bar1 = match bar1.map(block, block_bytes, Backing::Video) {
        Ok(va) => va,
        Err(status) => {
            out.status = status;
            return out;
        }
    };
    if bar1
        .writes(|phys, value| {
            Vram::write32(e, phys, value);
            Ok(())
        })
        .is_err()
    {
        out.status = NvStatus::INVALID_ARGUMENT;
        return out;
    }
    for (phys, value) in bar1.instance_words() {
        Vram::write32(e, phys, value);
    }
    e.flush();
    // BAR1 is not bound unless its invalidate completed.
    if !super::golden_run_gm200::invalidate_tlb(e, b_dir) {
        out.status = super::gr_golden::TIMEOUT;
        return out;
    }
    let old = [Io::read32(e, BAR1_BLOCK), Io::read32(e, BAR1_USERD_BASE)];
    out.bar1[0] = old[0];
    out.bar1[1] = old[1];
    Io::write32(e, BAR1_BLOCK, bar1_block(b_inst));
    if !poll(e, BAR1_BIND_STATUS, 0x3, 0) {
        bar1_restore(e, old, false);
        out.status = super::gr_golden::TIMEOUT;
        return out;
    }
    Io::write32(e, BAR1_USERD_BASE, userd_base_word(userd_bar1));
    if !e.bar1_map(userd_bar1, block_bytes) {
        bar1_restore(e, old, false);
        out.status = NvStatus::NOT_SUPPORTED;
        return out;
    }

    // Bind, enable, schedule, kick.
    // `_nv027818rm` (FORCE_CTX_RELOAD, bit 8), then the enable `_nv040207rm`
    // (bit 10). The first run used only the former and the channel stayed
    // disabled.
    exec(e, lfifo::ccsr_bind_mmio(chid, inst, 0));
    let cur = Io::read32(e, lfifo::ccsr_status_reg(chid));
    exec(e, lfifo::ccsr_enable_mmio(chid, cur));
    let cur = Io::read32(e, lfifo::ccsr_status_reg(chid));
    exec(e, lfifo::ccsr_enable_set_mmio(chid, cur));
    let mut submitted = true;
    for op in lfifo::encode_runlist_submit_mmio((runlist >> 12) as u32, 0, 2, RUNLIST) {
        submitted &= exec(e, op);
    }
    if submitted {
        out.step = 2;
        let gp_put = u64::from(chid) * USERD_BYTES + u64::from(lfifo::USERD_GP_PUT_OFFSET);
        let _ = e.bar1_write32(gp_put, 1);
        e.flush();
        out.bar1[2] = Vram::read32(e, userd + u64::from(lfifo::USERD_GP_PUT_OFFSET));
        let (ok, v) = poll_vram(e, work + HOST_SEM_OFFSET, HOST_PAYLOAD);
        out.host_sem = v;
        if ok {
            let gr = Io::read32(e, GR_INTR);
            e.report(REPORT_AT_HOST, gr);
            let fecs = Io::read32(e, 0x40_9c18);
            e.report(REPORT_AT_HOST + 1, fecs);
            out.step = 3;
            let (ok, v) = poll_vram(e, work + GR_SEM_OFFSET, GR_PAYLOAD);
            out.gr_sem = v;
            if ok {
                out.step = 4;
            }
        } else {
            out.gr_sem = Vram::read32(e, work + GR_SEM_OFFSET);
        }
    } else {
        out.step = 1;
    }
    out.ccsr = Io::read32(e, lfifo::ccsr_status_reg(chid));
    out.pfifo_intr = Io::read32(e, PFIFO_INTR);
    out.gr_intr = Io::read32(e, GR_INTR);
    out.gr_status = Io::read32(e, GR_STATUS);
    for (slot, &reg) in out.fifo.iter_mut().zip(FIFO_REGS.iter()) {
        *slot = Io::read32(e, reg);
    }
    for (i, &reg) in ERR_REGS.iter().enumerate() {
        let value = Io::read32(e, reg);
        e.report(REPORT_ERR + i, value);
    }
    for (i, &reg) in FAIL_REGS.iter().enumerate() {
        let value = Io::read32(e, reg);
        e.report(REPORT_FAIL + i, value);
    }
    for i in 0..MARK_PAYLOADS.len() {
        let value = Vram::read32(e, work + HOST_SEM_OFFSET + (i as u64 + 1) * MARK_STRIDE);
        e.report(REPORT_MARKS + i, value);
    }
    out.fifo[FIFO_REGS.len()] = Io::read32(e, lfifo::NV_PCCSR_CHANNEL_INST_BASE + chid * 8);

    // Teardown: disable, preempt, empty runlist, unbind.
    let cur = Io::read32(e, lfifo::ccsr_status_reg(chid));
    exec(e, lfifo::ccsr_disable_mmio(chid, cur));
    Io::write32(e, PFIFO_PREEMPT, PREEMPT_TSG | TSG_ID);
    let preempted = poll(e, PFIFO_PREEMPT, 1 << 20, 0);
    let mut emptied = true;
    for op in lfifo::encode_runlist_submit_mmio((runlist >> 12) as u32, 0, 0, RUNLIST) {
        emptied &= exec(e, op);
    }
    if preempted && emptied {
        exec(e, lfifo::ccsr_unbind_mmio(chid));
        bar1_restore(e, old, true);
    } else {
        out.retired = false;
    }
    if out.step == 4 {
        if preempted && emptied {
            out.step = 5;
        } else {
            out.status = super::gr_golden::TIMEOUT;
        }
    } else {
        out.status = super::gr_golden::TIMEOUT;
    }
    out
}

#[cfg(test)]
#[path = "test_channel_gm200_tests.rs"]
mod tests;
