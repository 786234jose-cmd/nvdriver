//! GM200 golden context creation: `_nv031604rm` -> `_nv033275rm` with the
//! GM20X bodies of the Graphics slots it reaches (580.178.04, chip word 0x1a).
//!
//! Shared with GV100 (same function in both HAL tables, or a direct call):
//! idle wait `_nv033729rm`, ctxsw reset +0xf70 `_nv031734rm`, FECS bind
//! `_nv031605rm`, `sw_ctx_load`, `sw_bundle_init` and `sw_method_init`
//! replay, the 0x404154 save, golden save and unload.
//!
//! GM200 bodies:
//! * +0xbb0, +0x1148 (VEID bundles), +0x10a0, +0x10a8, +0x1140: no-ops
//!   (580 ignores the return values);
//! * global buffer commit (KernelGraphicsContext +0x168): `gr_golden_gm200`;
//! * +0xd48 `_nv031687rm`: [`commit_d48`];
//! * +0x1008 `_nv031591rm` (shared) with GM200 properties from `_nv005782rm`
//!   (gr+0x15a8 = 1, gr+0x15c5 = 1, gr+0x15c6 unset): [`post_init`].
//!
//! The byte `Graphics+0x160c` gates parts of the commit, +0xd48, +0x1008 and
//! the floorsweep; what sets it on GM200 is not traced. This flow takes it as
//! set, as it must be for the global buffers to be committed at all.
//!
//! The floorsweep +0xa48 is a caller hook; `floorsweep_gm200::floorsweep`
//! implements it.
//!
//! GM200 +0x1240 and +0x1248 are empty functions, so unlike GV100 there is
//! no FECS/GPCCS/BE force-clock step in the ctxsw reset ([`ctxsw_reset`]) and
//! no 0x400088 bit 17-18 toggle around the bundle replay.
//!
//! Assumed shared because the HAL simulation resolved them for neither chip:
//! +0x11a0 (the 0x409614 pulse), +0x1238, +0x1428, +0x14d8.
use super::gr_golden::{
    fecs_bind, fecs_golden_save, fecs_unload_ctx, is_pri_error, replay_bundle_list_lenient,
    replay_method_init, wait_gr_idle, GoldenOutcome, Io, FECS_CTXSW_RESET_CTL, FECS_MAILBOX0,
    FE_BUNDLE_CONFIG, FE_CTXSW_HALT_REG, FE_CTXSW_USER_STATE, GR_STATUS, MAX_POLLS, TIMEOUT,
};
use super::gr_golden_gm200::{commit_global_buffers, Buffers, Geometry, Sizes};
use nv_rs_abi::NvStatus;

/// What the GM200 replay needs besides the register window.
pub struct Inputs<'a> {
    /// Netlist region 5: 12-byte (addr, index, value) triples.
    pub sw_ctx_load: &'a [u8],
    /// Netlist region 4: 8-byte (addr, data) pairs.
    pub sw_bundle_init: &'a [u8],
    /// Netlist region 7: 8-byte (addr, data) pairs.
    pub sw_method_init: &'a [u8],
    pub buffers: Buffers,
    pub sizes: Sizes,
    pub geometry: Geometry,
}

fn set_bits<I: Io>(io: &mut I, reg: u32, bits: u32) {
    let v = io.read32(reg);
    io.write32(reg, v | bits);
}

/// +0xd48 `_nv031687rm`, with `Graphics+0x160c` set. Reads first, then
/// writes in 580's order.
pub fn commit_d48<I: Io>(io: &mut I) {
    let c6c = io.read32(0x41_8c6c);
    let c00 = io.read32(0x41_9c00);
    let pd = io.read32(0x40_64c0);
    let ds = io.read32(0x40_5800);
    let be08 = io.read32(0x41_be08);
    let t0c = io.read32(0x41_980c);
    io.write32(0x41_980c, t0c | 0x10);
    io.write32(0x41_be08, be08 | 4);
    io.write32(0x40_64c0, pd | 0x8000_0000);
    io.write32(0x40_5800, ds | 0x0800_0000);
    io.write32(0x41_8c6c, c6c | 1);
    io.write32(0x41_9c00, c00 | 8);
}

/// +0x1008 `_nv031591rm` on GM200: +0x1010 `_nv031585rm`, +0x1018
/// `_nv031582rm` (gr+0x15a8), +0xfe8 `_nv031800rm` (gr+0x15c5), +0x1030
/// `_nv031598rm`; +0x1028 `_nv031579rm` does nothing (gr+0x15c6 unset).
/// +0x1010 also needs GPU bytes +0x541b set and +0x993 clear, untraced on
/// GM200 and taken as on the GV100 trace.
pub fn post_init<I: Io>(io: &mut I) {
    set_bits(io, 0x41_8800, 0x20_0000);
    set_bits(io, 0x41_be10, 0x80_0000);
    let v = io.read32(0x41_8e94);
    io.write32(0x41_8e94, (v & 0xffff) | 0xc423_0000);
    set_bits(io, 0x41_8e4c, 0x7000_0000);
    let v = io.read32(0x41_9a3c);
    io.write32(0x41_9a3c, v & !0x14);
    set_bits(io, 0x40_8804, 0x400_0000);
}

fn restore<I: Io>(io: &mut I, saved_404154: u32) {
    io.write32(FE_CTXSW_HALT_REG, saved_404154);
}

fn fe_wait_unhalted<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if state & 0x10 == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// +0xf70 `_nv031734rm` on GM200: halt FE ctxsw, pulse the ctxsw reset
/// (+0x11a0: 0x409614 = 0x70, then 0x770, 3 us and a readback each), unhalt.
/// The force-clock slot +0x1240 is empty on GM200.
pub fn ctxsw_reset<I: Io>(io: &mut I) -> NvStatus {
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    if fe_wait_unhalted(io) != NvStatus::OK {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    let _ = io.read32(FECS_CTXSW_RESET_CTL);
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    let _ = io.read32(FECS_CTXSW_RESET_CTL);
    io.write32(FE_CTXSW_USER_STATE, 0x10);
    fe_wait_unhalted(io)
}

/// `_nv033275rm` with the GM200 slots. `floorsweep` stands in for +0xa48.
/// `replay_init_lists_at` without the failing point.
pub fn replay_init_lists<I: Io>(
    io: &mut I,
    inputs: &Inputs<'_>,
    floorsweep: &mut dyn FnMut(&mut I) -> NvStatus,
) -> NvStatus {
    replay_init_lists_at(io, inputs, floorsweep).0
}

/// `_nv033275rm` with the GM200 slots, also returning where it stopped: the
/// idle wait 1..5 (before sw_ctx_load, after it, after the floorsweep, after
/// the bundles, final), 0x10 commit refused, 0x11 floorsweep, 0x12 bundles.
pub fn replay_init_lists_at<I: Io>(
    io: &mut I,
    inputs: &Inputs<'_>,
    floorsweep: &mut dyn FnMut(&mut I) -> NvStatus,
) -> (NvStatus, u32) {
    // nouveau gf100_grctx_generate: "Init SCC RAM" after the FECS reset, and
    // PMC 0x260 cleared for the creation (gf100_mc_unk260, set back to 1
    // after the method list). Not seen in the 580 GM200 path: declared deviation.
    io.write32(0x40_802c, 1);
    io.write32(0x260, 0);
    let out = replay_with_unk260_clear(io, inputs, floorsweep);
    // The successful path re-enables 0x260 itself; every failure restores it here.
    if out.0 != NvStatus::OK {
        io.write32(0x260, 1);
    }
    out
}

fn replay_with_unk260_clear<I: Io>(
    io: &mut I,
    inputs: &Inputs<'_>,
    floorsweep: &mut dyn FnMut(&mut I) -> NvStatus,
) -> (NvStatus, u32) {
    let st = wait_gr_idle(io);
    let at = 1;
    if st != NvStatus::OK {
        return (st, at);
    }
    for chunk in inputs.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }
    let st = wait_gr_idle(io);
    let at = 2;
    if st != NvStatus::OK {
        return (st, at);
    }
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    let _ = io.read32(FE_CTXSW_HALT_REG);
    io.write32(FE_CTXSW_HALT_REG, 0);

    if !commit_global_buffers(io, &inputs.buffers, &inputs.sizes, &inputs.geometry) {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (NvStatus::INVALID_ARGUMENT, 0x10);
    }
    commit_d48(io);
    let st = floorsweep(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 0x11);
    }
    let st = wait_gr_idle(io);
    let at = 3;
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, at);
    }

    snapshot(io, 0);
    // nouveau gf100_gr_init enables FIFO access before any golden creation;
    // the legacy path left it 0 (M40 2026-12-05 run 35: GR busy from bundle 0).
    io.write32(0x40_0500, 0x0001_0001);
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let (st, misses, index) = replay_bundle_list_lenient(io, inputs.sw_bundle_init);
    snapshot(io, 1);
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st != NvStatus::OK {
        restore(io, saved_404154);
        // Bits 8.. carry the failing bundle index.
        return (st, 0x12 | index.min(0xffff) << 8);
    }
    let mut miss = 0;
    if misses != 0 {
        miss = misses.min(0xff) << 16 | index.min(0xffff);
    }
    GO_IDLE_MISS.store(miss, core::sync::atomic::Ordering::Relaxed);
    if misses != 0 {
        restore(io, saved_404154);
        return (TIMEOUT, 0x12 | index.min(0xffff) << 8);
    }
    let st = wait_gr_idle(io);
    let at = 4;
    if st != NvStatus::OK {
        restore(io, saved_404154);
        return (st, at);
    }
    restore(io, saved_404154);

    replay_method_init(io, inputs.sw_method_init);
    io.write32(0x260, 1);
    post_init(io);
    (wait_gr_idle(io), 5)
}

/// GR activity and status read before (row 0) and after (row 1) the bundle
/// replay: ACTIVITY0..4, STATUS, STATUS_1, STATUS_2, current context, GPC0
/// and BE0 activity, FE go-idle timeout (nvgpu gm20b register names), PFIFO
/// intr, MMU fault pending units, GR (unit 0) fault instance and type.
pub const SNAPSHOT_REGS: [u32; 16] = [
    0x40_0380, 0x40_0384, 0x40_0388, 0x40_038c, 0x40_0390, 0x40_0700, 0x40_0704, 0x40_0708,
    0x40_9b00, 0x50_2c80, 0x41_0200, 0x40_4154, 0x2100, 0x259c, 0x2800, 0x280c,
];

/// The values `snapshot` read, one row per call site.
pub static SNAPSHOT: [[core::sync::atomic::AtomicU32; 16]; 2] =
    [const { [const { core::sync::atomic::AtomicU32::new(0) }; 16] }; 2];

fn snapshot<I: Io>(io: &mut I, row: usize) {
    for (slot, &reg) in SNAPSHOT[row].iter().zip(SNAPSHOT_REGS.iter()) {
        slot.store(io.read32(reg), core::sync::atomic::Ordering::Relaxed);
    }
}

/// GO_IDLE timeouts in the last bundle replay: bits 0..15 first such bundle
/// index, 16..23 count (note 0x474f000a).
pub static GO_IDLE_MISS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Clears the bundle diagnostics (`SNAPSHOT`, `GO_IDLE_MISS`, `gr_golden::FIRST_BUSY`) at
/// the start of a golden attempt, so an attempt that stops early does not report the
/// values of an earlier one. Attempts are serialized (bring-up runs under the RM API lock).
pub fn reset_diagnostics() {
    use core::sync::atomic::Ordering::Relaxed;
    for row in SNAPSHOT.iter() {
        for slot in row.iter() {
            slot.store(0, Relaxed);
        }
    }
    GO_IDLE_MISS.store(0, Relaxed);
    for slot in super::gr_golden::FIRST_BUSY.iter() {
        slot.store(u32::MAX, Relaxed);
    }
}

/// The whole GM200 creation, with the same steps and outcome codes as
/// `gr_golden::create_golden_diag`.
pub fn create_golden<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    inputs: &Inputs<'_>,
    floorsweep: &mut dyn FnMut(&mut I) -> NvStatus,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32(FECS_MAILBOX0),
        gr_status: io.read32(GR_STATUS),
    };
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return finish(io, st, 1);
    }
    let st = ctxsw_reset(io);
    if st != NvStatus::OK {
        return finish(io, st, 2);
    }
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        return finish(io, st, 3);
    }
    let (st, at) = replay_init_lists_at(io, inputs, floorsweep);
    if st != NvStatus::OK {
        return finish(io, st, 4 | at << 8);
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        return finish(io, st, 5);
    }
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        return finish(io, st, 6);
    }
    let st = wait_gr_idle(io);
    finish(io, st, 7)
}

#[cfg(test)]
#[path = "golden_create_gm200_tests.rs"]
mod tests;
