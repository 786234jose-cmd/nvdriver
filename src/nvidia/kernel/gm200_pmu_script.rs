//! Opt-in GM200 PMU sequencer script state and harmless smoke test
//! (`gm200_pmu_script_test` module parameter, default 0 = off).
//!
//! Keeps the DMEM INIT layout, sequence table, queue publisher and reply receiver
//! heap-allocated (`nv_rs_clock_store_alloc`, `kvzalloc`) after GM200 PMU LS start
//! so the inline command buffer (0x720 bytes) and reply frame buffer (255 bytes)
//! never sit on the kernel stack.
//!
//! Modes:
//! - 0: off (default). State is still retained if the DMEM boot succeeded, with
//!   zero extra MMIO reads/writes, zero script sends, and zero log lines.
//! - 1: after GM200 ACR/PMU/FECS bring-up completes, send a single harmless
//!   delay+END script (`pmu_script_run::NOOP_DELAY_US` us, no register writes)
//!   through `pmu_script_run::run`.
//!
//! Refuses when the PMU is not running, command memory is smaller than `rpc::SIZE`,
//! a command is in flight (software sequence table, uncertain head, or hardware
//! HPQ/LPQ head != tail), or the script targets a PMU Falcon register (including
//! `0x10_a250`).
//!
//! Logs `MAXWELL-STAGE 0x7N detail=...` through `nv_rs_stage_mark` (`dev_alert`).
use core::{ffi::c_void, mem::MaybeUninit, ptr};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    pmu_init::{Layout, MAX_FRAME},
    pmu_script_run::{normalize_gm200_dmem_boundary, Session, SessionError, PMU_DMEM_BOUNDARY},
    pmu_seq_script::rpc,
    registers::RegisterIo,
};

use crate::gpu::LockedGpuRegisters;

unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_stage_mark(pci: *mut c_void, stage: u32, detail: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
}

const ST_ENTER: u32 = 0x70;
const ST_QUEUES: u32 = 0x71;
const ST_SIZES: u32 = 0x72;
const ST_REPLY_HDR: u32 = 0x73;
const ST_REPLY_STATUS: u32 = 0x74;
const ST_REPLY_STOP: u32 = 0x75;
const ST_REPLY_TIME: u32 = 0x76;
const ST_ERROR: u32 = 0x7f;

/// Matches the bounded reply-wait iteration count of `gm200_pmu_dmem_rpc` in `adapter_start.rs`.
const REPLY_WAIT_ITERS: u32 = 200_000;

struct Store {
    valid: bool,
    session: MaybeUninit<Session>,
    command: [u8; rpc::SIZE],
    frame: [u8; MAX_FRAME],
}

/// Heap-owned GM200 PMU script session and scratch buffers; never placed on the kernel stack.
pub(crate) struct StoreGuard(*mut Store);

impl StoreGuard {
    pub(crate) const fn empty() -> Self {
        Self(ptr::null_mut())
    }

    /// Retains the INIT queue/pool layout reported by a completed GM200 DMEM PMU LS boot.
    /// Returns `-12` on allocation failure and `-5` if `pmu_init::rebuild` rejects the layout.
    #[inline(never)]
    pub(crate) fn save_layout(&mut self, layout: Layout, dmem_bytes: u32) -> Result<(), i32> {
        if self.0.is_null() {
            let raw =
                unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<Store>()) }.cast::<Store>();
            if raw.is_null() {
                return Err(-12);
            }
            self.0 = raw;
        }
        // `kvzalloc` zeroes `valid` (false), `command` and `frame`.
        let store_ref = unsafe { &mut *self.0 };
        if store_ref.valid {
            unsafe {
                store_ref.session.assume_init_mut().mark_stopped();
                ptr::drop_in_place(store_ref.session.as_mut_ptr());
            }
            store_ref.valid = false;
        }
        store_ref
            .session
            .write(Session::from_layout(layout, dmem_bytes).map_err(|_| -5)?);
        store_ref.valid = true;
        Ok(())
    }

    /// Marks the retained session stopped before ACR unload or PMU reset.
    pub(crate) fn mark_stopped(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let store_ref = &mut *self.0;
                if store_ref.valid {
                    store_ref.session.assume_init_mut().mark_stopped();
                }
            }
        }
    }
}

impl Drop for StoreGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let store_ref = &mut *self.0;
                if store_ref.valid {
                    store_ref.session.assume_init_mut().mark_stopped();
                    ptr::drop_in_place(store_ref.session.as_mut_ptr());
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

/// Sends one harmless delay+END script through `pmu_script_run::run` when `mode == 1`.
/// Returns immediately with `Ok(())` when `mode == 0`.
#[inline(never)]
pub(crate) fn run_smoke_test(
    guard: &mut LockedGpuRegisters,
    store: &mut StoreGuard,
    mode: u32,
) -> Result<(), i32> {
    if mode == 0 {
        return Ok(());
    }
    let pci = guard.pci_token();
    if mode != 1 {
        mark(pci, ST_ERROR, 0x0001_0000 | (mode & 0xffff));
        return Err(-22);
    }
    if store.0.is_null() {
        mark(pci, ST_ERROR, SessionError::NotRunning.code());
        return Err(-5);
    }
    let store_ref = unsafe { &mut *store.0 };
    if !store_ref.valid {
        mark(pci, ST_ERROR, SessionError::NotRunning.code());
        return Err(-5);
    }
    let session = unsafe { store_ref.session.assume_init_mut() };
    let layout = session.layout;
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
    let result = session.run_noop_script(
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
    );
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
                return Err(-5);
            }
            Ok(())
        }
        Err(err) => {
            mark(pci, ST_ERROR, err.code());
            Err(err.errno())
        }
    }
}
