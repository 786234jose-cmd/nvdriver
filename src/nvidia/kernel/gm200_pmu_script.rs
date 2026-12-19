//! Opt-in GM200 PMU sequencer script state and harmless smoke test
//! (`gm200_pmu_script_test` module parameter, default 0 = off).
//!
//! Keeps the DMEM INIT layout, sequence table, queue publisher, reply receiver,
//! inline command buffer (0x720 bytes), and reply frame buffer (255 bytes)
//! heap-allocated (`nv_rs_clock_store_alloc`, `kvzalloc`) so none of them sit on
//! the kernel stack and `Sequences` is never copied by value (`memcpy`).
//!
//! Modes:
//! - 0: off (default). Nothing is allocated, read, written, or logged.
//! - 1: after GM200 ACR/PMU/FECS bring-up completes, save the DMEM layout and
//!   send a single harmless delay+END script (`pmu_script_run::NOOP_DELAY_US` us,
//!   no register writes) through `pmu_script_run::run`.
//!
//! Refuses when the PMU is not running, command memory is smaller than `rpc::SIZE`,
//! a command is in flight (software sequence table, uncertain head, or hardware
//! HPQ/LPQ head != tail), or the script targets a PMU Falcon register (including
//! `0x10_a250`).
//!
//! Logs `MAXWELL-STAGE <decimal> detail=...` via `nv_rs_stage_mark` (`dev_alert`),
//! where stages `0x70..=0x76` and `0x7f` print as decimal `112..=118` and `127`.
use core::{ffi::c_void, mem::MaybeUninit, ptr};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    gm107_clock::live_mclk_khz,
    m40_memclk_script::MAX_WORDS,
    m40_memclk_up::{encode_down, encode_up, M40MemclkTarget},
    pmu_init::{rebuild, Init, Layout, MAX_FRAME},
    pmu_queue::{Publisher, GM200_QUEUES},
    pmu_reply::Receiver,
    pmu_script_run::{
        normalize_gm200_dmem_boundary, run_gate_smoke_route, run_noop_route,
        run_script_route_paced, Route, RouteMeta, SessionError, PMU_DMEM_BOUNDARY,
    },
    pmu_seq_script::rpc,
    pmu_sequence::Sequences,
    registers::RegisterIo,
};

use crate::gpu::LockedGpuRegisters;

unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_stage_mark(pci: *mut c_void, stage: u32, detail: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
}

const ST_ENTER: u32 = 0x70; // prints as MAXWELL-STAGE 112
const ST_QUEUES: u32 = 0x71; // prints as MAXWELL-STAGE 113
const ST_SIZES: u32 = 0x72; // prints as MAXWELL-STAGE 114
const ST_REPLY_HDR: u32 = 0x73; // prints as MAXWELL-STAGE 115
const ST_REPLY_STATUS: u32 = 0x74; // prints as MAXWELL-STAGE 116
const ST_REPLY_STOP: u32 = 0x75; // prints as MAXWELL-STAGE 117
const ST_REPLY_TIME: u32 = 0x76; // prints as MAXWELL-STAGE 118
const ST_ERROR: u32 = 0x7f; // prints as MAXWELL-STAGE 127

/// Matches the bounded reply-wait iteration count of `gm200_pmu_dmem_rpc` in `adapter_start.rs`.
const REPLY_WAIT_ITERS: u32 = 200_000;
/// Blind delay (no BAR0 reads!) right after `LPQ_HEAD` is written for any `GATE`-containing
/// script so non-posted CPU BAR0 reads do not collide with `BAR0 0x001620` bit 0 closing.
const GATE_BLIND_DELAY_US: u32 = 20_000;
/// Paced poll interval (us) after `GATE_BLIND_DELAY_US` for `GATE`-containing scripts.
const GATE_POLL_STEP_US: u32 = 500;
const GATE_POLL_ITERS: u32 = 400; // 400 * 500 us = 200 ms max after blind delay

struct Store {
    valid: bool,
    running: bool,
    layout: Layout,
    dmem_bytes: u32,
    init: MaybeUninit<Init>,
    /// All-zero bytes are a valid empty `Sequences` table (`Phase::Free = 0`, integers only).
    sequences: Sequences,
    publisher: MaybeUninit<Publisher>,
    replies: MaybeUninit<Receiver>,
    command: [u8; rpc::SIZE],
    frame: [u8; MAX_FRAME],
    words: [u32; MAX_WORDS],
}

/// Heap-owned GM200 PMU script state and scratch buffers; never placed on the kernel stack.
pub(crate) struct StoreGuard(*mut Store);

impl StoreGuard {
    pub(crate) const fn empty() -> Self {
        Self(ptr::null_mut())
    }

    /// Retains the INIT queue/pool layout reported by a completed GM200 DMEM PMU LS boot.
    /// Initializes every field directly in heap memory so `Sequences` is never copied on the
    /// stack. Returns `-12` on allocation failure and `-5` if `pmu_init::rebuild` rejects it.
    #[inline(never)]
    pub(crate) fn save_layout(&mut self, layout: Layout, dmem_bytes: u32) -> Result<(), i32> {
        let init = rebuild(layout, dmem_bytes).map_err(|_| -5)?;
        if self.0.is_null() {
            let raw =
                unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<Store>()) }.cast::<Store>();
            if raw.is_null() {
                return Err(-12);
            }
            self.0 = raw;
        }
        // `kvzalloc` zeroes `valid` (false), `running` (false), `sequences` (all `Phase::Free`),
        // `command`, and `frame`. Initialize `MaybeUninit` fields in place without assuming
        // `Option::None` is all-zero.
        let store_ref = unsafe { &mut *self.0 };
        if store_ref.valid {
            store_ref.running = false;
            unsafe {
                ptr::drop_in_place(store_ref.init.as_mut_ptr());
                ptr::drop_in_place(store_ref.publisher.as_mut_ptr());
                ptr::drop_in_place(store_ref.replies.as_mut_ptr());
            }
            store_ref.valid = false;
            store_ref.sequences.reset();
        }
        store_ref.layout = layout;
        store_ref.dmem_bytes = dmem_bytes;
        store_ref.init.write(init);
        store_ref.publisher.write(Publisher::new(GM200_QUEUES));
        store_ref.replies.write(Receiver::default());
        store_ref.running = true;
        store_ref.valid = true;
        Ok(())
    }

    /// Marks the retained session stopped before ACR unload or PMU reset.
    pub(crate) fn mark_stopped(&mut self) {
        if !self.0.is_null() {
            unsafe {
                (*self.0).running = false;
            }
        }
    }
}

impl Drop for StoreGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let store_ref = &mut *self.0;
                store_ref.running = false;
                if store_ref.valid {
                    ptr::drop_in_place(store_ref.init.as_mut_ptr());
                    ptr::drop_in_place(store_ref.publisher.as_mut_ptr());
                    ptr::drop_in_place(store_ref.replies.as_mut_ptr());
                    store_ref.valid = false;
                }
                let _ = nv_rs_clock_store_free(self.0.cast());
            }
            self.0 = ptr::null_mut();
        }
    }
}

struct Gm200Io<'a>(&'a mut LockedGpuRegisters);

impl RegisterIo for Gm200Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = self.0.read(offset).map_err(|_| NvStatus(0xffff))?;
        if offset == PMU_DMEM_BOUNDARY {
            return normalize_gm200_dmem_boundary(value);
        }
        // Do not reject `0xffff_ffff` / `0xbad0_xxxx` globally: `DMEM_DATA` (`0x10_a1c4`)
        // carries arbitrary DMEM payload words.
        Ok(value)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write(offset, value).map_err(|_| NvStatus(0xffff))
    }
}

fn mark(pci: *mut c_void, stage: u32, detail: u32) {
    unsafe { nv_rs_stage_mark(pci, stage, detail) };
}

/// Logs an error marker for a failed `save_layout` when `gm200_pmu_script_test` is enabled.
pub(crate) fn log_save_error(pci: *mut c_void, errno: i32) {
    mark(pci, ST_ERROR, 0x0002_0000 | (errno.unsigned_abs() & 0xffff));
}

/// Sends one harmless delay+END script (`mode == 1`) or `GATE(1,0) -> DELAY(1 ms) -> GATE(0,0) -> END`
/// script (`mode == 2`, with blind 20 ms pre-poll wait so CPU BAR0 reads never hit `0x1620` bit 0).
/// Returns `Ok(gate_uncertain)` (`true` only if `mode == 2` was sent and failed ambiguously).
#[inline(never)]
pub(crate) fn run_smoke_test(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
    mode: u32,
) -> Result<(), (i32, bool)> {
    if mode == 0 {
        return Ok(());
    }
    let pci = guard.pci_token();
    if mode != 1 && mode != 2 {
        mark(pci, ST_ERROR, 0x0001_0000 | (mode & 0xffff));
        return Err((-22, false));
    }
    if store.0.is_null() {
        mark(pci, ST_ERROR, SessionError::NotRunning.code());
        return Err((-5, false));
    }
    let store_ref = unsafe { &mut *store.0 };
    if !store_ref.valid {
        mark(pci, ST_ERROR, SessionError::NotRunning.code());
        return Err((-5, false));
    }
    let layout = store_ref.layout;
    mark(pci, ST_ENTER, (mode << 24) | u32::from(layout.pool_bytes));
    mark(
        pci,
        ST_QUEUES,
        (u32::from(layout.base) << 16) | u32::from(layout.pool_offset),
    );
    mark(
        pci,
        ST_SIZES,
        (u32::from(layout.queue_bytes[1]) << 16) | u32::from(layout.queue_bytes[2]),
    );
    let mut waited = 0u32;
    let mut io = Gm200Io(guard);
    let meta = RouteMeta {
        running: store_ref.running,
        dmem_bytes: store_ref.dmem_bytes,
    };
    let mut route = Route {
        init: unsafe { store_ref.init.assume_init_mut() },
        sequences: &mut store_ref.sequences,
        publisher: unsafe { store_ref.publisher.assume_init_mut() },
        replies: unsafe { store_ref.replies.assume_init_mut() },
    };
    let result = if mode == 1 {
        run_noop_route(
            meta,
            &mut route,
            &mut io,
            &mut || {
                waited = waited.saturating_add(1);
                if waited >= REPLY_WAIT_ITERS {
                    return true;
                }
                unsafe { nv_rs_os_busy_us(1) };
                false
            },
            &mut store_ref.command,
            &mut store_ref.frame,
        )
    } else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02e1, (2u32 << 16) | 10) };
        run_gate_smoke_route(
            meta,
            &mut route,
            &mut io,
            &mut || unsafe {
                nv_rs_os_busy_us(GATE_BLIND_DELAY_US);
            },
            &mut || {
                waited = waited.saturating_add(1);
                if waited >= GATE_POLL_ITERS {
                    return true;
                }
                unsafe { nv_rs_os_busy_us(GATE_POLL_STEP_US) };
                false
            },
            &mut store_ref.command,
            &mut store_ref.frame,
        )
    };
    match result {
        Ok(reply) => {
            mark(
                pci,
                ST_REPLY_HDR,
                (u32::from(reply.handler) << 24)
                    | (u32::from(reply.interpreter) << 16)
                    | u32::from(reply.code),
            );
            mark(pci, ST_REPLY_STATUS, reply.status);
            mark(pci, ST_REPLY_STOP, u32::from(reply.stopped_at));
            mark(pci, ST_REPLY_TIME, reply.timestamp);
            if reply.status != 0 {
                mark(pci, ST_ERROR, 0x0003_0000 | (reply.status & 0xffff));
                return Err((-5, false));
            }
            Ok(())
        }
        Err(err) => {
            if let SessionError::Run(nv_rs_core::gpu::pmu_script_run::Error::Firmware(r)) = err {
                mark(
                    pci,
                    ST_REPLY_HDR,
                    (u32::from(r.handler) << 24)
                        | (u32::from(r.interpreter) << 16)
                        | u32::from(r.code),
                );
                mark(pci, ST_REPLY_STATUS, r.status);
                mark(pci, ST_REPLY_STOP, u32::from(r.stopped_at));
                mark(pci, ST_REPLY_TIME, r.timestamp);
            }
            mark(pci, ST_ERROR, err.code());
            let uncertain = mode == 2 && session_error_gate_uncertain(err);
            Err((err.errno(), uncertain))
        }
    }
}

fn session_error_gate_uncertain(err: SessionError) -> bool {
    matches!(
        err,
        SessionError::Run(
            nv_rs_core::gpu::pmu_script_run::Error::Send(
                nv_rs_core::gpu::pmu_sequence::Error::HeadUncertain(..)
            ) | nv_rs_core::gpu::pmu_script_run::Error::Receive(..)
                | nv_rs_core::gpu::pmu_script_run::Error::Expired(_)
                | nv_rs_core::gpu::pmu_script_run::Error::Firmware(_)
        )
    )
}

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, detail: u32);
}

/// Structured outcome of a GM200 PMU MCLK sequencer script attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemclkRunError {
    /// Failed before publishing to `LPQ_HEAD`; DRAM traffic was NOT gated.
    PreSend(i32),
    /// Sent (or `HeadUncertain`) and failed/expired/halted; `GATE(1,0)` MAY still be held!
    /// Callers MUST NOT reset PMU or run ACR unload HS DMA.
    PostSendGateUncertain(i32),
    /// Script reached `END` (so `GATE(0,0)` ran), but a `POLL` timed out (`status != 0`).
    PollTimeout(u32),
}

#[inline(never)]
fn run_encoded_script(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
    tag: u32,
    is_up: bool,
    target: M40MemclkTarget,
) -> Result<(), MemclkRunError> {
    let pci = guard.pci_token();
    if store.0.is_null() {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02e0, (tag & 0xffff) | 0x8001_0000) };
        return Err(MemclkRunError::PreSend(-5));
    }
    let store_ref = unsafe { &mut *store.0 };
    if !store_ref.valid || !store_ref.running {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02e0, (tag & 0xffff) | 0x8002_0000) };
        return Err(MemclkRunError::PreSend(-5));
    }
    let enc_res = if is_up {
        encode_up(
            target,
            &mut |reg| {
                guard
                    .read(reg)
                    .ok()
                    .filter(|&v| v != u32::MAX && (v & 0xfff0_0000) != 0xbad0_0000)
            },
            &mut store_ref.words,
        )
    } else {
        encode_down(
            &mut |reg| {
                guard
                    .read(reg)
                    .ok()
                    .filter(|&v| v != u32::MAX && (v & 0xfff0_0000) != 0xbad0_0000)
            },
            &mut store_ref.words,
        )
    };
    let script_len = match enc_res {
        Ok(s) => s.len(),
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_02e0, (tag & 0xffff) | 0x8003_0000) };
            return Err(MemclkRunError::PreSend(-22));
        }
    };
    unsafe { nv_rs_bringup_note(pci, 0x4c47_02e1, (tag << 16) | (script_len as u32)) };
    let mut waited = 0u32;
    let mut io = Gm200Io(guard);
    let meta = RouteMeta {
        running: store_ref.running,
        dmem_bytes: store_ref.dmem_bytes,
    };
    let mut route = Route {
        init: unsafe { store_ref.init.assume_init_mut() },
        sequences: &mut store_ref.sequences,
        publisher: unsafe { store_ref.publisher.assume_init_mut() },
        replies: unsafe { store_ref.replies.assume_init_mut() },
    };
    let res = run_script_route_paced(
        meta,
        &mut route,
        &mut io,
        &store_ref.words[..script_len],
        &mut || unsafe {
            nv_rs_os_busy_us(GATE_BLIND_DELAY_US);
        },
        &mut || {
            waited = waited.saturating_add(1);
            if waited >= GATE_POLL_ITERS {
                return true;
            }
            unsafe { nv_rs_os_busy_us(GATE_POLL_STEP_US) };
            false
        },
        &mut store_ref.command,
        &mut store_ref.frame,
    );
    match res {
        Ok(reply) => {
            let hdr = (u32::from(reply.handler) << 24)
                | (u32::from(reply.interpreter) << 16)
                | u32::from(reply.code);
            let mclk = live_mclk_khz(|reg| guard.read(reg).ok()).unwrap_or(0);
            unsafe {
                nv_rs_bringup_note(pci, 0x4c47_02e2, hdr);
                nv_rs_bringup_note(pci, 0x4c47_02e3, reply.status);
                nv_rs_bringup_note(pci, 0x4c47_02e4, u32::from(reply.stopped_at));
                nv_rs_bringup_note(pci, 0x4c47_02e5, mclk);
            }
            if reply.status != 0 {
                return Err(MemclkRunError::PollTimeout(reply.status));
            }
            Ok(())
        }
        Err(err) => {
            let code = err.code();
            let uncertain = session_error_gate_uncertain(err);
            unsafe {
                nv_rs_bringup_note(pci, 0x4c47_02e0, (tag & 0xffff) | 0x8004_0000);
                nv_rs_bringup_note(pci, 0x4c47_02e6, code);
                if let SessionError::Run(nv_rs_core::gpu::pmu_script_run::Error::Firmware(r)) = err
                {
                    nv_rs_bringup_note(
                        pci,
                        0x4c47_02e2,
                        (u32::from(r.handler) << 24)
                            | (u32::from(r.interpreter) << 16)
                            | u32::from(r.code),
                    );
                    nv_rs_bringup_note(pci, 0x4c47_02e3, r.status);
                    nv_rs_bringup_note(pci, 0x4c47_02e4, u32::from(r.stopped_at));
                } else if matches!(
                    err,
                    SessionError::Run(nv_rs_core::gpu::pmu_script_run::Error::Receive(..))
                ) {
                    for (idx, reg) in [
                        0x10_a4c8u32,
                        0x10_a4cc,
                        0x10_a4a4,
                        0x10_a4b4,
                        0x10_a100,
                        0x00_1620,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        nv_rs_bringup_note(
                            pci,
                            0x4c47_02e8 + idx as u32,
                            guard.read(reg).unwrap_or(u32::MAX),
                        );
                    }
                }
            }
            if uncertain {
                Err(MemclkRunError::PostSendGateUncertain(err.errno()))
            } else {
                Err(MemclkRunError::PreSend(err.errno()))
            }
        }
    }
}

/// Switches Tesla M40 memory clock from `405` to `3004` or `3505 MHz` via the running GM200 PMU.
#[inline(never)]
pub(crate) fn run_memclk_up(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
    target: M40MemclkTarget,
) -> Result<(), MemclkRunError> {
    if target == M40MemclkTarget::Off {
        return Ok(());
    }
    run_encoded_script(guard, store, target.mhz(), true, target)
}

/// Restores Tesla M40 memory clock back to `405 MHz` via the running GM200 PMU on teardown.
#[inline(never)]
pub(crate) fn run_memclk_down(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
) -> Result<(), MemclkRunError> {
    run_encoded_script(guard, store, 405, false, M40MemclkTarget::Off)
}

/// Opt-in Tesla M40 (`gm200_pmu_script_test=3`) PMU LS `UNIT_SEQ` probe for PRIV-protected
/// `PMGR_I2C2` (`0x00d040..0x00d05c`, INA3221 at 7-bit addr `0x40`). Zero `GATE`, zero super-surface.
#[inline(never)]
pub(crate) fn probe_m40_ina3221_via_pmu_seq(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
) -> Result<(), i32> {
    use nv_rs_core::gpu::pmgr_i2c::ina3221_channel_mw_fxp8_8;
    use nv_rs_core::gpu::pmu_script_run::run_script_vars_route_paced;
    use nv_rs_core::gpu::pmu_seq_script::{rpc, Builder};

    let pci = guard.pci_token();
    if store.0.is_null() {
        return Err(-5);
    }
    let store_ref = unsafe { &mut *store.0 };
    if !store_ref.valid || !store_ref.running {
        return Err(-5);
    }

    // Step A: pure read-only snapshot of PMGR_I2C2 + I2C1 regs via PMU LS privilege level.
    let step_a_regs = [
        0x00_d040u32, // I2C2 CNTL
        0x00_d044,    // I2C2 ADDR
        0x00_d048,    // I2C2 TIMING
        0x00_d04c,    // I2C2 DATA
        0x00_d050,    // I2C2 POLL
        0x00_d054,    // I2C2 OVERRIDE
        0x00_d058,    // I2C2 HYB/MODE (+0x18)
        0x00_d020,    // I2C1 CNTL
        0x00_d028,    // I2C1 TIMING
        0x00_d034,    // I2C1 OVERRIDE
        0x00_d038,    // I2C1 HYB/MODE (+0x18)
    ];
    let len_a = {
        let mut b = Builder::new(&mut store_ref.words, step_a_regs.len() as u32);
        for (i, &r) in step_a_regs.iter().enumerate() {
            b.read(r).map_err(|_| -22)?;
            b.store_a(i as u8, false).map_err(|_| -22)?;
        }
        b.end().map_err(|_| -22)?;
        b.finish().map_err(|_| -22)?.len()
    };
    {
        let mut waited = 0u32;
        let mut io = Gm200Io(guard);
        let meta = RouteMeta {
            running: store_ref.running,
            dmem_bytes: store_ref.dmem_bytes,
        };
        let mut route = Route {
            init: unsafe { store_ref.init.assume_init_mut() },
            sequences: &mut store_ref.sequences,
            publisher: unsafe { store_ref.publisher.assume_init_mut() },
            replies: unsafe { store_ref.replies.assume_init_mut() },
        };
        let reply = run_script_vars_route_paced(
            meta,
            &mut route,
            &mut io,
            &store_ref.words[..len_a],
            step_a_regs.len() as u32,
            &mut || {},
            &mut || {
                waited = waited.saturating_add(1);
                if waited >= REPLY_WAIT_ITERS {
                    return true;
                }
                unsafe { nv_rs_os_busy_us(1) };
                false
            },
            &mut store_ref.command,
            &mut store_ref.frame,
        )
        .map_err(|e| {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_030f, e.code()) };
            e.errno()
        })?;
        unsafe { nv_rs_bringup_note(pci, 0x4c47_030e, reply.status) };
        for i in 0..step_a_regs.len() {
            let v = rpc::variable(&store_ref.command, i as u32).unwrap_or(u32::MAX);
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0300 + i as u32, v) };
        }
    }

    // Step B: read INA3221 mfg/die + ch1..3 shunt/bus via PMGR HW I2C2 (`0x00d040..0x00d04c`).
    // Per nv-kernel.o (`_nv048528rm`, `_nv014322rm`, `_nv048191rm`, `_nv014310rm`):
    //   - `0x00d048` TIMING default `0x0168_0050`
    //   - `0x00d040` CMD_RESET `0x0c`
    //   - `0x00d040` command requires bit 5 (`0x20`), so START|STOP|READ|GEN_RAB|bit5|(2<<6) = `0xb7`
    //   - `0x00d040` busy is bit 31 (`0x8000_0000`), status is bits `[30:29]` (0=OK, 1=NO_ACK, 2=TO, 3=BUSY)
    let ina_regs: [u8; 8] = [0xfe, 0xff, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
    let len_b = {
        let mut b = Builder::new(&mut store_ref.words, (ina_regs.len() * 2) as u32);
        // Ensure override bit 2 is cleared so HW FSM drives the pads (GM200 LS I2C helper writes 0x03).
        b.write(0x00_d054, 0x0000_0003).map_err(|_| -22)?;
        b.write(0x00_d048, 0x0168_0050).map_err(|_| -22)?;
        b.write(0x00_d040, 0x0000_000c).map_err(|_| -22)?;
        b.poll(0x00_d040, 0x8000_0000, 0x0000_0000, 50_000)
            .map_err(|_| -22)?;
        for (i, &reg) in ina_regs.iter().enumerate() {
            let addr = 0x0040u32 | (u32::from(reg) << 11);
            b.write(0x00_d044, addr).map_err(|_| -22)?;
            b.write(0x00_d040, 0x0000_00b7).map_err(|_| -22)?;
            b.poll(0x00_d040, 0x8000_0000, 0x0000_0000, 50_000)
                .map_err(|_| -22)?;
            b.read(0x00_d040).map_err(|_| -22)?;
            b.store_a((i * 2) as u8, false).map_err(|_| -22)?;
            b.read(0x00_d04c).map_err(|_| -22)?;
            b.store_a((i * 2 + 1) as u8, false).map_err(|_| -22)?;
        }
        b.end().map_err(|_| -22)?;
        b.finish().map_err(|_| -22)?.len()
    };
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0321, len_b as u32) };
    let mut waited = 0u32;
    let mut io = Gm200Io(guard);
    let meta = RouteMeta {
        running: store_ref.running,
        dmem_bytes: store_ref.dmem_bytes,
    };
    let mut route = Route {
        init: unsafe { store_ref.init.assume_init_mut() },
        sequences: &mut store_ref.sequences,
        publisher: unsafe { store_ref.publisher.assume_init_mut() },
        replies: unsafe { store_ref.replies.assume_init_mut() },
    };
    let reply = run_script_vars_route_paced(
        meta,
        &mut route,
        &mut io,
        &store_ref.words[..len_b],
        (ina_regs.len() * 2) as u32,
        &mut || {},
        &mut || {
            waited = waited.saturating_add(1);
            if waited >= REPLY_WAIT_ITERS {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
            false
        },
        &mut store_ref.command,
        &mut store_ref.frame,
    )
    .map_err(|e| {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_032f, e.code()) };
        e.errno()
    })?;
    unsafe { nv_rs_bringup_note(pci, 0x4c47_032e, reply.status) };
    let mut raw_data = [0u16; 8];
    for i in 0..8usize {
        let cntl = rpc::variable(&store_ref.command, (i * 2) as u32).unwrap_or(u32::MAX);
        let data = rpc::variable(&store_ref.command, (i * 2 + 1) as u32).unwrap_or(u32::MAX);
        raw_data[i] = data as u16;
        unsafe {
            nv_rs_bringup_note(pci, 0x4c47_0330 + i as u32, cntl);
            nv_rs_bringup_note(pci, 0x4c47_0310 + i as u32, data);
        }
    }
    // Accept TI INA3221 ID only (raw BE `0x5449`/`0x3220` expected on GM200, or swapped).
    let mfg = raw_data[0];
    let die = raw_data[1];
    let mw = if mfg == 0x5449 && die == 0x3220 {
        ina3221_channel_mw_fxp8_8(raw_data[2], raw_data[3], 0x0500)
            .saturating_add(ina3221_channel_mw_fxp8_8(raw_data[4], raw_data[5], 0x0500))
            .saturating_add(ina3221_channel_mw_fxp8_8(raw_data[6], raw_data[7], 0x0500))
    } else if mfg == 0x4954 && die == 0x2032 {
        ina3221_channel_mw_fxp8_8(raw_data[2].swap_bytes(), raw_data[3].swap_bytes(), 0x0500)
            .saturating_add(ina3221_channel_mw_fxp8_8(
                raw_data[4].swap_bytes(),
                raw_data[5].swap_bytes(),
                0x0500,
            ))
            .saturating_add(ina3221_channel_mw_fxp8_8(
                raw_data[6].swap_bytes(),
                raw_data[7].swap_bytes(),
                0x0500,
            ))
    } else {
        0
    };
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0320, mw) };
    Ok(())
}

/// Verifies a `0x3f` `UP_STEPS` poll status strictly matches the expected M40 Trigger 2
/// (`0xa40e_0000`) residual: PLLs locked, mode-2 DRAMPLL active, `0x10f200` post-UP,
/// `GATE(0,0)` released, and all 6 FBPA partitions reading exactly `0x0a`.
#[inline(never)]
pub(crate) fn is_verified_m40_trigger2_0x3f(
    status: u32,
    read_reg: &mut impl FnMut(u32) -> Option<u32>,
) -> bool {
    if status != 0x3f {
        return false;
    }
    let ok_pll_lock = read_reg(0x13_7390).is_some_and(|v| {
        v != u32::MAX && (v & 0x0002_0002) == 0x0002_0002
    });
    let ok_mux = read_reg(0x13_73f4) == Some(0x12);
    let ok_dram = read_reg(0x13_2000).is_some_and(|v| v != u32::MAX && (v & 1) != 0);
    let ok_refm = read_reg(0x13_2020).is_some_and(|v| v != u32::MAX && (v & 1) != 0);
    let ok_fbpa_cfg = read_reg(0x10_f200) == Some(0x3acf_1000);
    let ok_gate = read_reg(0x00_1620).is_some_and(|v| v != u32::MAX && (v & 1) != 0);
    if !(ok_pll_lock && ok_mux && ok_dram && ok_refm && ok_fbpa_cfg && ok_gate) {
        return false;
    }
    [
        0x11_0974u32,
        0x11_1974,
        0x11_2974,
        0x11_3974,
        0x11_4974,
        0x11_5974,
    ]
    .iter()
    .all(|&r| read_reg(r) == Some(0x0a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::pmu_sequence::Request;

    #[test]
    fn zeroed_sequences_is_empty_and_reset_clears_in_flight() {
        let mut seq: Sequences = unsafe { MaybeUninit::zeroed().assume_init() };
        assert!(!seq.has_in_flight());
        let publisher = Publisher::new(GM200_QUEUES);
        let _pending = seq
            .begin(
                &publisher,
                Request {
                    queue: 1,
                    payload: &[0x01, 0x02],
                    output_bytes: 0,
                },
            )
            .unwrap();
        assert!(seq.has_in_flight());
        seq.reset();
        assert!(!seq.has_in_flight());
    }

    #[test]
    fn stage_markers_match_unused_decimal_ids_and_empty_guard_stops_cleanly() {
        assert_eq!(ST_ENTER, 112);
        assert_eq!(ST_REPLY_TIME, 118);
        assert_eq!(ST_ERROR, 127);
        assert_eq!(REPLY_WAIT_ITERS, 200_000);
        let mut empty = StoreGuard::empty();
        empty.mark_stopped();
    }

    #[test]
    fn trigger2_0x3f_scoping_rejects_unrelated_timeouts_and_faults() {
        let valid = |r: u32| -> Option<u32> {
            Some(match r {
                0x13_7390 => 0x0002_0002,
                0x13_73f4 => 0x12,
                0x13_2000 => 0x9803_0001,
                0x13_2020 => 0x2003_0001,
                0x10_f200 => 0x3acf_1000,
                0x00_1620 => 0x0002_aaab,
                0x11_0974 | 0x11_1974 | 0x11_2974 | 0x11_3974 | 0x11_4974 | 0x11_5974 => 0x0a,
                _ => 0,
            })
        };
        assert!(is_verified_m40_trigger2_0x3f(0x3f, &mut |r| valid(r)));
        // Non-0x3f masks (e.g., Trigger 1 or PLL timeout) must be rejected.
        for bad_st in [0x00, 0x01, 0x7f, 0x103f, 0x3000, 0x3fff] {
            assert!(!is_verified_m40_trigger2_0x3f(bad_st, &mut |r| valid(r)));
        }
        // Any missing/faulted/wrong register must be rejected.
        for (override_reg, bad_val) in [
            (0x13_7390, Some(0x0002_0000)),
            (0x13_7390, Some(u32::MAX)),
            (0x13_73f4, Some(0x11)),
            (0x13_2000, Some(0x9803_0000)),
            (0x13_2020, Some(0x2003_0000)),
            (0x10_f200, Some(0x03cf_9800)),
            (0x00_1620, Some(0x0000_280a)),
            (0x11_0974, Some(0x0b)),
            (0x11_3974, Some(0x00)),
            (0x11_5974, None),
        ] {
            assert!(!is_verified_m40_trigger2_0x3f(0x3f, &mut |r| {
                if r == override_reg {
                    bad_val
                } else {
                    valid(r)
                }
            }));
        }
    }

    #[test]
    fn session_error_gate_uncertain_matrix_is_fail_closed() {
        use nv_rs_core::gpu::pmu_script_run::Error as RunError;
        use nv_rs_core::gpu::pmu_seq_script::rpc::Reply;
        use nv_rs_core::gpu::pmu_sequence::{Error as SeqError, Submitted, Ticket};
        let dummy_reply = Reply {
            handler: 6,
            interpreter: 0,
            timestamp: 0,
            code: 0,
            stopped_at: 0,
            status: 1,
        };
        let dummy_ticket = Ticket {
            sequence: 1,
            cookie: 0x1234_5678,
        };
        let dummy_sent = Submitted {
            ticket: dummy_ticket,
            offset: 0,
        };
        assert!(session_error_gate_uncertain(SessionError::Run(
            RunError::Send(SeqError::HeadUncertain(
                dummy_sent,
                nv_rs_abi::NvStatus(1),
            ))
        )));
        assert!(session_error_gate_uncertain(SessionError::Run(
            RunError::Receive(dummy_sent, nv_rs_abi::NvStatus(0xffff))
        )));
        assert!(session_error_gate_uncertain(SessionError::Run(
            RunError::Expired(dummy_sent)
        )));
        assert!(session_error_gate_uncertain(SessionError::Run(
            RunError::Firmware(dummy_reply)
        )));
        assert!(!session_error_gate_uncertain(SessionError::NotRunning));
        assert!(!session_error_gate_uncertain(SessionError::CommandInFlight));
    }
}
