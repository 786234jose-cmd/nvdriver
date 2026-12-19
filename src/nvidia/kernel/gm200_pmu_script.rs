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
    pmu_init::{rebuild, Init, Layout, MAX_FRAME},
    pmu_queue::{Publisher, GM200_QUEUES},
    pmu_reply::Receiver,
    pmu_script_run::{
        normalize_gm200_dmem_boundary, run_noop_route, Route, RouteMeta, SessionError,
        PMU_DMEM_BOUNDARY,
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
    let result = run_noop_route(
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
}
