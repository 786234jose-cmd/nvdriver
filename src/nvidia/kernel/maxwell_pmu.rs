//! Opt-in GM200 PMU LS RTOS start (`maxwell_wpr=2`), after the ACR loaded a WPR composed
//! with the PMU RTOS (`wpr_blob::compose_gm200_rtos_into`).
//!
//! The 580 order: the PMU class Load (`pmu_ls_start::load_gm200`) binds the PMU address space
//! and starts the RTOS the ACR left at its boot vector; the RTOS posts INIT on the DMEM
//! message queue (`pmu_dmem::receive_init`); the host then sends the ACR unit's region request
//! and one bootstrap request per Falcon (FECS 2, GPCCS 3) on the low-priority command queue
//! (`pmu_sequence`, GM200 queue registers `pmu_queue::GM200_QUEUES`) and waits for each reply
//! (`pmu_reply`). The Falcons the PMU bootstrapped are then started through their CPUCTL
//! aliases.
//!
//! Declared deviations: the PMU memory (instance block, page tables, super surface) is a
//! fixed range after the WPR primary instead of a heap allocation, and it is written through
//! PRAMIN instead of BAR2 (`pmu_vaspace_v1`). The big page size is 64 KiB, the size the M40's
//! MMU control register 0x100c80 selects (bit 0 set, per-PDB size off). The PMU clock for the
//! argument block is not read from a clock domain: 540 MHz, the traced V100 value. All waits
//! are polled with a deadline while the register lock is held.
//!
//! Stage marks (dev_alert `MAXWELL-STAGE`): 0x60 start (PMU memory >> 16), 0x61 tables
//! written (surface VA >> 12), 0x62 Load (status | state << 16), 0x63 INIT received
//! (low queue offset | command memory blocks << 16), 0x64..0x66 replies (status | sequence
//! << 16), 0x67/0x68 FECS/GPCCS CPUCTL after the requests, 0x69 FECS mailbox 0 after the
//! start, 0x6a message queue head/tail when INIT is read (or on the wait's timeout), 0x6b
//! resume check (PMU CPUCTL << 24 | head << 12 | tail, low 12 bits each), 0x6f failure
//! (step << 24 | detail; step 6's detail is the `pmu_init::Error` kind),
//! 0x6c FECS main image size, 0x5c zcull size, 0x5d PM size, 0x6d a FECS query failure
//! (method << 24 | value).
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    fecs_mailbox::{self, Condition, Request as MailboxRequest, Submission, Timing},
    firmware_pack::Pack,
    firmware_unpack::Workspace,
    gp106_acr::WprRegion,
    golden_run_gm200, gr_fecs_start, gr_golden, pmu_dmem,
    pmu_fbq::{bootstrap_request, region_request},
    pmu_init::{self, Init},
    pmu_level,
    pmu_ls_start::{self, Inputs, Memory},
    pmu_queue::{Publisher, GM200_QUEUES},
    pmu_reply,
    pmu_sequence::{Request, Sequences},
    pmu_vaspace_v1::{Backing, Layout, Space},
    registers::RegisterIo,
};
use nv_rs_core::mmu::pramin;

use crate::{
    clock::LinuxClock,
    devinit_bringup::HeapBuf,
    gpu::LockedGpuRegisters,
    maxwell_wpr::{heap_zeroed, REGION_BYTES},
};

unsafe extern "C" {
    fn nv_rs_stage_mark(pci: *mut c_void, stage: u32, detail: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
}

const ST_START: u32 = 0x60;
const ST_TABLES: u32 = 0x61;
const ST_LOAD: u32 = 0x62;
const ST_INIT: u32 = 0x63;
const ST_REPLY: u32 = 0x64;
const ST_FECS_CPUCTL: u32 = 0x67;
const ST_GPCCS_CPUCTL: u32 = 0x68;
const ST_FECS_MAILBOX: u32 = 0x69;
const ST_FAIL: u32 = 0x6f;

/// PMU memory after the WPR primary: instance block, directory, the 64 KiB-page small table
/// (128 KiB), then the super surface.
const INSTANCE: u64 = 0;
const DIRECTORY: u64 = 0x1000;
const TABLE: u64 = 0x1_0000;
const SURFACE: u64 = 0x4_0000;
/// `pmu_surface_size::super_surface(0x1a)` (`_nv052176rm`).
const SURFACE_BYTES: u32 = 0x7_9500;
const PMU_MEMORY_BYTES: u64 = 0xc_0000;
const BIG_PAGE_SHIFT: u8 = 16;
/// `pmu_bringup::REGION`: the ACR region request of the GV100 level.
const ACR_REGION: (u32, u32) = (1, 0);
const FALCON_FECS: u32 = 2;
const FALCON_GPCCS: u32 = 3;
/// Not traced on GM200: this is the V100 value (580 transcript argument word
/// 0x202fbf00 Hz), reused for the M40 runs. This module is reached only on GM200
/// (`adapter_start` gates every call on `ChipId::Gm200`); GM204/GM206 need their own
/// traced value before they use it.
const PMU_CLOCK_KHZ: u32 = 540_000;
const WAIT_NS: u64 = 2_000_000_000;
const PMU_HWCFG: u32 = 0x10a108;
const PMU_CPUCTL: u32 = 0x10a100;
const PMU_MAILBOX0: u32 = 0x10a040;
const PMU_MESSAGE_HEAD: u32 = 0x10a4c8;
const PMU_MESSAGE_TAIL: u32 = 0x10a4cc;
/// The INIT frame's size (header plus body) the RTOS writes before it is read.
const INIT_FRAME_BYTES: u32 = 0x28;
const ST_INIT_QUEUE: u32 = 0x6a;
const ST_RESUME: u32 = 0x6b;
const ST_FECS_SIZE: u32 = 0x6c;
const ST_FECS_SIZE_FAIL: u32 = 0x6d;
const ST_FECS_ZCULL: u32 = 0x5c;
const ST_FECS_PM: u32 = 0x5d;
/// `recover_falcons`: FECS, PMU and message tail state at entry, then the result
/// (0 FECS answered, 1 FECS and GPCCS bootstrapped again).
const ST_RECOVER: u32 = 0x5e;
const ST_RECOVERED: u32 = 0x5f;
/// Bytes below the message tail searched for the consumed INIT frame.
const INIT_WINDOW: u32 = 0x400;
/// The layout the 580 GM20x RTOS announced in its INIT on the M40 (cold run
/// 2026-12-04 post-mortem: queues 0x9600/0x9680/0x9700, pool 0x9800 + 0x800).
/// Used only when no INIT frame is left in DMEM and the live message tail lies
/// in this message queue.
const GM200_RTOS_LAYOUT: pmu_init::Layout = pmu_init::Layout {
    base: 0x9600,
    queue_bytes: [0x80, 0x80, 0x100],
    pool_offset: 0x9800,
    pool_bytes: 0x800,
};
const PMC_ENABLE: u32 = 0x200;
/// PMC_ENABLE bit of PGRAPH.
const PMC_GR: u32 = 1 << 12;
/// PFIFO (`NV_PMC_ENABLE_PFIFO`, nouveau gk104 fifo reset mask 0x100). Reset with
/// GR on every open: a GR context load that never finished (CUDA on the M40,
/// 2026-12-05) left the host scheduler waiting on a stale TSG across module
/// reloads, so no channel was scheduled again (declared deviation; 580 resets
/// PFIFO in its own init).
const PMC_FIFO: u32 = 1 << 8;
const FECS_CPUCTL: u32 = 0x409100;
const FECS_CPUCTL_ALIAS: u32 = 0x409130;
const FECS_DMACTL: u32 = 0x40910c;
const FECS_MAILBOX0: u32 = 0x409800;
const GPCCS_CPUCTL: u32 = 0x41a100;
const GPCCS_CPUCTL_ALIAS: u32 = 0x41a130;
const GPCCS_DMACTL: u32 = 0x41a10c;
const FB_FLUSH: u32 = 0x7_0000;

fn mark(pci: *mut c_void, stage: u32, detail: u32) {
    unsafe { nv_rs_stage_mark(pci, stage, detail) };
}

fn fail(pci: *mut c_void, step: u32, detail: u32) -> Result<(), ()> {
    mark(pci, ST_FAIL, step << 24 | (detail & 0x00ff_ffff));
    Err(())
}

struct Pramin<'a> {
    guard: &'a mut LockedGpuRegisters,
}

impl pramin::Registers for Pramin<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

fn deadline() -> u64 {
    LinuxClock.monotonic_ns().saturating_add(WAIT_NS)
}

fn past(deadline: u64) -> bool {
    LinuxClock.monotonic_ns() >= deadline
}

/// One 32-bit framebuffer write through PRAMIN.
fn fb_write(guard: &mut LockedGpuRegisters, address: u64, value: u32) -> Result<(), NvStatus> {
    let mut window = pramin::Window::new();
    let mut io = Pramin { guard };
    let bytes = value.to_le_bytes();
    if window.write(&mut io, address, &bytes).is_err() {
        let _ = window.recover(&mut io);
        return Err(NvStatus(0x3f));
    }
    Ok(())
}

/// `_nv039553rm`-style framebuffer flush: 0x70000 = 1, wait for bit 1 to clear.
fn fb_flush(guard: &mut LockedGpuRegisters) -> Result<(), NvStatus> {
    guard.write(FB_FLUSH, 1).map_err(|_| NvStatus(0xffff))?;
    let until = deadline();
    loop {
        let value = guard.read(FB_FLUSH).map_err(|_| NvStatus(0xffff))?;
        if value & 2 == 0 {
            return Ok(());
        }
        if past(until) {
            return Err(pmu_ls_start::TIMEOUT);
        }
    }
}

/// The Load's services for the GM200 RTOS start.
struct StartIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    space: &'a Space,
    surface_va: u64,
}

impl StartIo<'_> {
    fn write_tables(&mut self) -> Result<(), NvStatus> {
        let guard = &mut *self.guard;
        self.space
            .writes(|address, value| fb_write(guard, address, value))?;
        for (address, value) in self.space.instance_words() {
            fb_write(self.guard, address, value)?;
        }
        Ok(())
    }
}

impl pmu_ls_start::Io for StartIo<'_> {
    type Timeout = u64;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
    fn timeout_start(&mut self) -> Result<u64, NvStatus> {
        Ok(deadline())
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(if past(*timeout) {
            pmu_ls_start::TIMEOUT
        } else {
            NvStatus::OK
        })
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    /// No feature record exists before the first start: state 0.
    fn feature_state(&mut self, _feature: u32, _engine: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn record_feature(&mut self, _feature: u32, _engine: u32, _on: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    /// OBJVBIOS+238 `_nv060173rm`: scratch register 0x1580 + 4 * index.
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        self.read32(0x1580 + 4 * argument)
    }
    /// Nothing without GPU+998 (`pmu_level::gcx_child_slot_30`).
    fn gcx_slot_30(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn page_size(&mut self, _memory: Memory) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn address_space_map(&mut self, memory: Memory) -> Result<Result<u64, NvStatus>, NvStatus> {
        Ok(match memory {
            Memory::Surface => Ok(self.surface_va),
            _ => Err(NvStatus::NOT_SUPPORTED),
        })
    }
    /// The instance block and, already, the page tables (all PRAMIN writes come before the
    /// flush and the bind).
    fn instance_block_init(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(match self.write_tables() {
            Ok(()) => NvStatus::OK,
            Err(status) => status,
        })
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        fb_flush(self.guard)
    }
    /// The surface's own framebuffer address at +0x10600 (two words), then a flush.
    fn surface_store_address(&mut self, address: u64) -> Result<bool, NvStatus> {
        let at = address + pmu_ls_start::SURFACE_ADDRESS_OFFSET;
        if fb_write(self.guard, at, address as u32).is_err()
            || fb_write(self.guard, at + 4, (address >> 32) as u32).is_err()
        {
            return Ok(false);
        }
        fb_flush(self.guard)?;
        Ok(true)
    }
    fn clock_frequency_khz(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
        Ok(Ok(PMU_CLOCK_KHZ))
    }
    fn fuse_slot_150(&mut self) -> Result<(NvStatus, bool), NvStatus> {
        Ok((NvStatus::NOT_SUPPORTED, false))
    }
    fn state_dump(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// The DMEM-route state of one boot epoch, kept on the heap (stack limit).
struct Route {
    sequences: Sequences,
    receiver: pmu_init::Receiver,
    replies: pmu_reply::Receiver,
    scratch: [u8; pmu_init::MAX_FRAME],
    reply: [u8; 64],
}

/// Zero-fills `bytes` of framebuffer at `base` through PRAMIN.
fn zero_fill(guard: &mut LockedGpuRegisters, base: u64, bytes: u64) -> Result<(), NvStatus> {
    let Some(zero) = HeapBuf::alloc(0x1_0000) else {
        return Err(NvStatus(0x51));
    };
    let mut window = pramin::Window::new();
    let mut io = Pramin { guard };
    let mut done = 0;
    while done < bytes {
        let take = (bytes - done).min(0x1_0000) as usize;
        if window
            .write(&mut io, base + done, &zero.as_slice()[..take])
            .is_err()
        {
            let _ = window.recover(&mut io);
            return Err(NvStatus(0x3f));
        }
        done += take as u64;
    }
    Ok(())
}

/// Starts the PMU RTOS and has it bootstrap FECS and GPCCS. `Err` after a failure mark.
#[inline(never)]
pub(crate) fn start(
    guard: &mut LockedGpuRegisters,
    pack: &Pack<'_>,
    region: &WprRegion,
) -> Result<(), ()> {
    let pci = guard.pci_token();
    let base = region.primary + u64::from(REGION_BYTES);
    mark(pci, ST_START, (base >> 16) as u32);

    // The RTOS boot words from its descriptor.
    let (Some(mut scratch), Some(mut ws)) = (
        HeapBuf::alloc(0x1000),
        HeapBuf::alloc(core::mem::size_of::<Workspace>() + 16),
    ) else {
        return fail(pci, 1, 0);
    };
    let Some(workspace) = heap_zeroed::<Workspace>(&mut ws) else {
        return fail(pci, 1, 1);
    };
    let Some(boot) = pmu_level::gm200_pmu_boot_words(pack, scratch.as_mut_slice(), workspace)
    else {
        return fail(pci, 1, 2);
    };

    // The address space.
    if let Err(status) = zero_fill(guard, base, PMU_MEMORY_BYTES) {
        return fail(pci, 2, status.0);
    }
    let Ok(mut space) = Space::new(Layout {
        big_page_shift: BIG_PAGE_SHIFT,
        instance_block: base + INSTANCE,
        directory: base + DIRECTORY,
        table: base + TABLE,
    }) else {
        return fail(pci, 2, 1);
    };
    let surface = base + SURFACE;
    let Ok(surface_va) = space.map(surface, u64::from(SURFACE_BYTES), Backing::Video) else {
        return fail(pci, 2, 2);
    };
    mark(pci, ST_TABLES, (surface_va >> 12) as u32);

    // The Load.
    let inputs = Inputs {
        instance_address: base + INSTANCE,
        surface_address: surface,
        surface_bytes: SURFACE_BYTES,
        buffer: false,
        boot_vector: boot.boot_vector,
        os_version: boot.os_version,
        gpu_90c: false,
        gpu_916: false,
        gpu_6d59: false,
        argument_cb0: 0,
        gcx: true,
        lpwr_gating: false,
        second_surface: false,
    };
    let outcome = {
        let mut io = StartIo {
            guard,
            space: &space,
            surface_va,
        };
        pmu_ls_start::load_gm200(&mut io, &inputs)
    };
    match outcome {
        Ok(outcome) => {
            mark(
                pci,
                ST_LOAD,
                outcome.status.0 & 0xffff | outcome.state << 16,
            );
            if outcome.status != NvStatus::OK {
                return fail(pci, 3, outcome.status.0);
            }
        }
        Err(status) => return fail(pci, 3, 0x10_0000 | status.0),
    }
    bootstrap_falcons(guard)
}

/// Picks up a PMU RTOS a previous open started: WPR1 is set, the PMU is running and its
/// INIT message is still on the queue. `Ok(false)` when it is not in that state (nothing
/// written), `Err` after a failure mark.
#[inline(never)]
pub(crate) fn resume(guard: &mut LockedGpuRegisters) -> Result<bool, ()> {
    let pci = guard.pci_token();
    let cpuctl = guard.read(PMU_CPUCTL).unwrap_or(u32::MAX);
    let head = guard.read(PMU_MESSAGE_HEAD).unwrap_or(0);
    let tail = guard.read(PMU_MESSAGE_TAIL).unwrap_or(0);
    mark(
        pci,
        ST_RESUME,
        (cpuctl & 0xff) << 24 | (head & 0xfff) << 12 | (tail & 0xfff),
    );
    if cpuctl == u32::MAX || cpuctl & 0x10 != 0 || head == tail || tail == 0 {
        return Ok(false);
    }
    bootstrap_falcons(guard).map(|()| true)
}

fn init_error_detail(error: pmu_init::Error) -> u32 {
    match error {
        pmu_init::Error::Read(status) => 1 | (status.0 & 0xffff) << 8,
        pmu_init::Error::InvalidFrame => 2,
        pmu_init::Error::InvalidDmem => 3,
        pmu_init::Error::CommandMemory(status) => 4 | (status.0 & 0xffff) << 8,
        pmu_init::Error::TailUncertain(status) => 5 | (status.0 & 0xffff) << 8,
        pmu_init::Error::AlreadyReceived => 6,
        pmu_init::Error::Firmware(code) => 0x100 | u32::from(code),
    }
}

/// Waits until the queue holds a whole INIT frame and its pointers have stopped moving:
/// the RTOS moves the head before the frame is in DMEM.
fn wait_for_init(guard: &mut LockedGpuRegisters) -> Result<(u32, u32), ()> {
    let pci = guard.pci_token();
    let until = deadline();
    let mut last = (0u32, 0u32);
    let mut settled_since = 0u64;
    loop {
        let head = guard.read(PMU_MESSAGE_HEAD).unwrap_or(0);
        let tail = guard.read(PMU_MESSAGE_TAIL).unwrap_or(0);
        let now = LinuxClock.monotonic_ns();
        if head != tail && head.wrapping_sub(tail) >= INIT_FRAME_BYTES && head > tail {
            if (head, tail) != last {
                last = (head, tail);
                settled_since = now;
            } else if now.saturating_sub(settled_since) >= 1_000_000 {
                mark(pci, ST_INIT_QUEUE, (head & 0xffff) << 16 | (tail & 0xffff));
                return Ok((head, tail));
            }
        }
        if past(until) {
            let cpuctl = guard.read(PMU_CPUCTL).unwrap_or(u32::MAX);
            let mailbox = guard.read(PMU_MAILBOX0).unwrap_or(u32::MAX);
            mark(pci, ST_INIT_QUEUE, (head & 0xffff) << 16 | (tail & 0xffff));
            mark(
                pci,
                ST_FAIL,
                5 << 24 | (cpuctl & 0xff) << 16 | (mailbox & 0xffff),
            );
            return Err(());
        }
    }
}

/// From the RTOS's INIT message to FECS answering: the ACR requests, then the alias start.
#[inline(never)]
fn bootstrap_falcons(guard: &mut LockedGpuRegisters) -> Result<(), ()> {
    let pci = guard.pci_token();
    // INIT on the message queue.
    let Some(mut state) = HeapBuf::alloc(core::mem::size_of::<Route>() + 16) else {
        return fail(pci, 4, 0);
    };
    let Some(route) = heap_zeroed::<Route>(&mut state) else {
        return fail(pci, 4, 1);
    };
    wait_for_init(guard)?;
    let hwcfg = guard.read(PMU_HWCFG).unwrap_or(0);
    let mut init: Init = match pmu_dmem::receive_init(
        &mut route.receiver,
        guard,
        pmu_ls_start::dmem_bytes(hwcfg),
        &mut route.scratch,
    ) {
        Ok(init) => init,
        Err(error) => return fail(pci, 6, init_error_detail(error)),
    };
    request_and_start(guard, route, &mut init)
}

/// An open after the first of an RTOS boot (WPR set, INIT already consumed, so
/// `resume` found nothing): asks FECS for its main context size, and when it does
/// not answer (left stuck by an earlier open, M40 2026-12-05) re-attaches to the
/// running PMU through the INIT frame still in DMEM (`pmu_dmem::locate_consumed_init`)
/// and has its ACR bootstrap FECS and GPCCS again (reset requested), then starts
/// them through their aliases, as the first open did. GR goes through a PMC reset
/// first (bit 12 off and on), so FECS starts on GR as the first open left it fresh
/// from reset; golden creation then sets GR up as it did on that first open.
/// Declared deviation: 580 never reloads over a running RTOS, so it never needs
/// the consumed INIT again.
#[inline(never)]
/// Waits until the PMU has consumed every command queue and the message queue head has
/// stopped moving, then consumes whatever the message queue still holds (tail = head).
/// `Err` carries the first queue still pending (`n`, or 4 for the message queue).
fn quiesce_queues(guard: &mut LockedGpuRegisters) -> Result<(), u32> {
    let until = deadline();
    for n in 0..4u32 {
        loop {
            let head = guard.read(GM200_QUEUES.head + 4 * n).unwrap_or(u32::MAX);
            let tail = guard.read(GM200_QUEUES.tail + 4 * n).unwrap_or(u32::MAX);
            if head == u32::MAX || tail == u32::MAX {
                return Err(n);
            }
            if head == tail {
                break;
            }
            if past(until) {
                return Err(n);
            }
        }
    }
    let mut last = guard.read(PMU_MESSAGE_HEAD).map_err(|_| 4u32)?;
    let mut stable = 0u32;
    while stable < 1000 {
        let head = guard.read(PMU_MESSAGE_HEAD).map_err(|_| 4u32)?;
        if head == last {
            stable += 1;
        } else {
            (last, stable) = (head, 0);
        }
        if past(until) {
            return Err(4);
        }
    }
    guard.write(PMU_MESSAGE_TAIL, last).map_err(|_| 4u32)?;
    Ok(())
}

pub(crate) fn recover_falcons(
    guard: &mut LockedGpuRegisters,
    non_ctx: Option<&[u8]>,
) -> Result<(), ()> {
    let pci = guard.pci_token();
    let cpuctl = guard.read(PMU_CPUCTL).unwrap_or(u32::MAX);
    let tail = guard.read(PMU_MESSAGE_TAIL).unwrap_or(0);
    let fecs = guard.read(FECS_CPUCTL).unwrap_or(u32::MAX);
    mark(
        pci,
        ST_RECOVER,
        (fecs & 0xff) << 24 | (cpuctl & 0xff) << 16 | (tail & 0xffff),
    );
    // With the non-context list, GR is always reset and loaded before the
    // falcons start again, as 580 loads GR before its ucode; without it, only
    // when FECS does not answer.
    if non_ctx.is_none() && fecs_answers(guard) {
        mark(pci, ST_RECOVERED, 0);
        return Ok(());
    }
    if cpuctl == u32::MAX || cpuctl & 0x10 != 0 {
        return fail(pci, 0x16, cpuctl & 0xff);
    }
    // The pool and the sequence cookies are rebuilt from zero below: first make sure no
    // earlier command still owns DMEM (every command queue consumed) and drop any reply
    // the RTOS already posted for one (a command that timed out on an earlier open), so
    // a late reply can neither land in a reused block nor match a new ticket.
    if let Err(detail) = quiesce_queues(guard) {
        return fail(pci, 0x16, 0x100 | detail);
    }
    let Some(mut state) = HeapBuf::alloc(core::mem::size_of::<Route>() + 16) else {
        return fail(pci, 0x17, 0);
    };
    let Some(route) = heap_zeroed::<Route>(&mut state) else {
        return fail(pci, 0x17, 1);
    };
    let hwcfg = guard.read(PMU_HWCFG).unwrap_or(0);
    let dmem_bytes = pmu_ls_start::dmem_bytes(hwcfg);
    let mut rebuilt = 0;
    let mut init: Init = match pmu_dmem::locate_consumed_init(
        guard,
        dmem_bytes,
        INIT_WINDOW,
        &mut route.scratch,
    ) {
        Ok(init) => init,
        Err(pmu_init::Error::InvalidFrame) if in_known_message_queue(tail) => {
            match pmu_init::rebuild(GM200_RTOS_LAYOUT, dmem_bytes) {
                Ok(init) => {
                    rebuilt = 1;
                    init
                }
                Err(error) => return fail(pci, 0x1b, init_error_detail(error)),
            }
        }
        Err(error) => return fail(pci, 0x18, init_error_detail(error)),
    };
    // GR back through reset, as the first open had it (adapter_start sets PMC bit 12
    // just before the ACR; nvgpu also resets GR before asking the PMU for FECS again).
    // With GR running the ACR refused FECS (M40 2026-12-05: reply status 0xffff).
    let pmc = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    if pmc == u32::MAX || pmc & PMC_GR == 0 {
        return fail(pci, 0x19, pmc);
    }
    if guard.write(PMC_ENABLE, pmc & !(PMC_GR | PMC_FIFO)).is_err() {
        return fail(pci, 0x1a, 0);
    }
    let off = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    if guard.write(PMC_ENABLE, pmc | PMC_FIFO).is_err() {
        return fail(pci, 0x1a, 1);
    }
    let on = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    mark(pci, ST_RECOVER, 0xa000_0000 | (off >> 12 & 1) << 1 | (on >> 12 & 1));
    if let Some(list) = non_ctx {
        let load = golden_run_gm200::gr_load(&mut GrIo { guard }, list);
        // 0xb: GR load: idle (bit 24), busy after the 0x400500 enable (bit 25),
        // first list entry leaving GR busy (bits 12..23, 0xfff none), entries.
        let entries = (list.len() / 8) as u32 & 0xfff;
        let first = load.first_busy.unwrap_or(0xfff) & 0xfff;
        mark(
            pci,
            ST_RECOVER,
            0xc000_0000
                | u32::from(load.zcull) << 28
                | (load.fbps & 0xf) << 24
                | (load.fifo_access & 0x00ff_ffff),
        );
        mark(
            pci,
            ST_RECOVER,
            0xb000_0000
                | u32::from(load.busy_after_enable) << 25
                | u32::from(load.idle) << 24
                | first << 12
                | entries,
        );
    }
    request_and_start(guard, route, &mut init)?;
    // 1: INIT found in DMEM, 2: rebuilt from GM200_RTOS_LAYOUT.
    mark(pci, ST_RECOVERED, 1 + rebuilt);
    Ok(())
}

/// Cold first open (no ACR yet this boot): GR through reset, then the netlist
/// non-context list, before the ACR loads FECS/GPCCS, as `recover_falcons` does
/// on later opens. Without it FECS failed every context load after a VM reset
/// (M40 2026-12-05: 0x409c18 = 1, mailbox6 = 1, test channel step 2).
/// Marks as `recover_falcons` (0x5e = 0xa.., 0xc.., 0xb..).
#[inline(never)]
pub(crate) fn cold_gr_load(guard: &mut LockedGpuRegisters, list: &[u8]) {
    let pci = guard.pci_token();
    let pmc = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    if pmc == u32::MAX {
        return;
    }
    let _ = guard.write(PMC_ENABLE, pmc & !(PMC_GR | PMC_FIFO));
    let off = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    let _ = guard.write(PMC_ENABLE, pmc | PMC_GR | PMC_FIFO);
    let on = guard.read(PMC_ENABLE).unwrap_or(u32::MAX);
    mark(pci, ST_RECOVER, 0xa000_0000 | (off >> 12 & 1) << 1 | (on >> 12 & 1));
    let load = golden_run_gm200::gr_load(&mut GrIo { guard }, list);
    let entries = (list.len() / 8) as u32 & 0xfff;
    let first = load.first_busy.unwrap_or(0xfff) & 0xfff;
    mark(
        pci,
        ST_RECOVER,
        0xc000_0000
            | u32::from(load.zcull) << 28
            | (load.fbps & 0xf) << 24
            | (load.fifo_access & 0x00ff_ffff),
    );
    mark(
        pci,
        ST_RECOVER,
        0xb000_0000
            | u32::from(load.busy_after_enable) << 25
            | u32::from(load.idle) << 24
            | first << 12
            | entries,
    );
}

/// The message tail lies in the message queue of `GM200_RTOS_LAYOUT`.
fn in_known_message_queue(tail: u32) -> bool {
    let [high, low, messages] = GM200_RTOS_LAYOUT.queue_bytes.map(u32::from);
    let start = u32::from(GM200_RTOS_LAYOUT.base) + high + low;
    (start..start + messages).contains(&tail)
}

/// GR registers for `golden_run_gm200::gr_load` (PRI errors read as all ones).
struct GrIo<'a> {
    guard: &'a mut LockedGpuRegisters,
}

impl gr_golden::Io for GrIo<'_> {
    fn read32(&mut self, offset: u32) -> u32 {
        self.guard.read(offset).unwrap_or(u32::MAX)
    }
    fn write32(&mut self, offset: u32, value: u32) {
        let _ = self.guard.write(offset, value);
    }
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

/// FECS answers the main context size query (the 2 s window of `fecs_size_query`).
fn fecs_answers(guard: &mut LockedGpuRegisters) -> bool {
    let pci = guard.pci_token();
    let mut io = MailboxIo { guard, deadline: 0 };
    let [main, ..] = gr_fecs_start::SIZE_METHODS;
    fecs_size_query(&mut io, pci, main, ST_FECS_SIZE).is_some()
}

/// The ACR requests for `init`'s queues, then the alias start of FECS and GPCCS.
#[inline(never)]
fn request_and_start(
    guard: &mut LockedGpuRegisters,
    route: &mut Route,
    init: &mut Init,
) -> Result<(), ()> {
    let pci = guard.pci_token();
    mark(
        pci,
        ST_INIT,
        init.queues[1].offset & 0xffff | (init.command_memory.largest_free_bytes() / 32) << 16,
    );

    // The ACR requests on the low-priority queue, one at a time.
    let mut publisher = Publisher::new(GM200_QUEUES);
    let region_req = region_request(ACR_REGION.0, ACR_REGION.1);
    let fecs_req = bootstrap_request(FALCON_FECS, true);
    let gpccs_req = bootstrap_request(FALCON_GPCCS, true);
    for (index, payload) in [&region_req[..], &fecs_req[..], &gpccs_req[..]]
        .into_iter()
        .enumerate()
    {
        let submitted = match route.sequences.submit(
            init,
            &mut publisher,
            guard,
            Request {
                queue: 1,
                payload,
                output_bytes: 0,
            },
        ) {
            Ok(submitted) => submitted,
            Err(_) => return fail(pci, 7, index as u32),
        };
        let sequence = submitted.ticket.sequence;
        let until = deadline();
        let (raw, status) = loop {
            let frame = match route
                .replies
                .receive(guard, init.queues[2], &mut route.scratch)
            {
                Ok(frame) => frame,
                Err(status) => return fail(pci, 8, index as u32 | status.0 << 8),
            };
            let Some(frame) = frame else {
                if past(until) {
                    return fail(pci, 9, index as u32);
                }
                continue;
            };
            let pmu_reply::Message::Command {
                sequence: got,
                flags,
            } = pmu_reply::classify(frame).map_err(|_| ())?
            else {
                // An event (for example a PMU notification): not for this request.
                continue;
            };
            if got != sequence {
                return fail(pci, 10, u32::from(got) << 8 | u32::from(sequence));
            }
            let (raw, status) = match route.sequences.read_reply(
                guard,
                &init.command_memory,
                got,
                flags,
                &mut route.reply,
            ) {
                Ok(reply) => (reply[5], pmu_reply::firmware_status(reply[5])),
                Err(status) => return fail(pci, 11, status.0),
            };
            if route
                .sequences
                .retire(&mut init.command_memory, got, |_| Ok(()))
                .is_err()
            {
                return fail(pci, 12, index as u32);
            }
            break (raw, status);
        };
        // Detail: mapped status (low 16 bits), sequence, raw firmware status byte.
        mark(
            pci,
            ST_REPLY + index as u32,
            status.0 & 0xffff | u32::from(sequence) << 16 | u32::from(raw) << 24,
        );
        if status != NvStatus::OK {
            return fail(pci, 13, index as u32 | status.0 << 8);
        }
    }
    mark(
        pci,
        ST_FECS_CPUCTL,
        guard.read(FECS_CPUCTL).unwrap_or(u32::MAX),
    );
    mark(
        pci,
        ST_GPCCS_CPUCTL,
        guard.read(GPCCS_CPUCTL).unwrap_or(u32::MAX),
    );

    // Start the bootstrapped Falcons through their aliases and wait for FECS to answer.
    for (register, value) in [
        (GPCCS_DMACTL, 0),
        (FECS_DMACTL, 0),
        (FECS_MAILBOX0, 0),
        (GPCCS_CPUCTL_ALIAS, 2),
        (FECS_CPUCTL_ALIAS, 2),
    ] {
        if guard.write(register, value).is_err() {
            return fail(pci, 14, register);
        }
    }
    let until = deadline();
    let mailbox = loop {
        // A failed read is a failure, not the nonzero completion value.
        let Ok(value) = guard.read(FECS_MAILBOX0) else {
            return fail(pci, 15, u32::MAX);
        };
        if value != 0 || past(until) {
            break value;
        }
    };
    mark(pci, ST_FECS_MAILBOX, mailbox);
    if mailbox == 0 {
        return fail(pci, 15, guard.read(FECS_CPUCTL).unwrap_or(u32::MAX));
    }
    Ok(())
}

/// The FECS mailbox route of `fecs_mailbox` (`_nv033685rm` submit, `_nv055403rm` wait) on
/// the kernel registers. Declared deviation: the wait window is a fixed 2 s on the Linux
/// monotonic clock (GPU+0x1e18 of a GM200 was not traced), and failures are stage marks.
struct MailboxIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    deadline: u64,
}

impl RegisterIo for MailboxIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl fecs_mailbox::SubmitIo for MailboxIo<'_> {
    type Unavailable = NvStatus;
    fn prepare_submit(&mut self, _raw_method: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl fecs_mailbox::WaitIo for MailboxIo<'_> {
    type Unavailable = NvStatus;
    fn reset_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn start_timer(&mut self, window: fecs_mailbox::Window) -> Result<(), NvStatus> {
        self.deadline = LinuxClock
            .monotonic_ns()
            .saturating_add(u64::from(window.interval) * 1000);
        Ok(())
    }
    fn check_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(if LinuxClock.monotonic_ns() >= self.deadline {
            fecs_mailbox::TIMEOUT
        } else {
            NvStatus::OK
        })
    }
    fn invalid_condition(&mut self, _side: fecs_mailbox::Side, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn extra_work_033180(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn yield_049819(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn report_failure(
        &mut self,
        _kind: fecs_mailbox::FailureKind,
        _tag: u32,
        _index: u32,
        _value: u32,
    ) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// 0x409800 = 0 and the method, as `gr_fecs_start` sends every one.
fn fecs_send(io: &mut MailboxIo<'_>, method: u32, data: u32) -> Result<(), NvStatus> {
    io.write32(FECS_MAILBOX0, 0)?;
    fecs_mailbox::submit(
        io,
        Submission {
            method,
            data,
            clear_index: 0,
            clear_value: 0,
        },
    )
    .map_err(|_| NvStatus(0xffff))
}

/// Sends `method` (0x409800 = 0 first) and waits for mailbox 0 != 0, as `gr_fecs_start`
/// step 9 asks for a context size. Marks `stage` with the value, or 0x6d with
/// method << 24 | value (0xffffff when the send failed, 0xfffffe on a register error).
fn fecs_size_query(
    io: &mut MailboxIo<'_>,
    pci: *mut c_void,
    method: u32,
    stage: u32,
) -> Option<u32> {
    if fecs_send(io, method, 0).is_err() {
        mark(pci, ST_FECS_SIZE_FAIL, method << 24 | 0xff_ffff);
        return None;
    }
    let completion = fecs_mailbox::wait(
        io,
        MailboxRequest {
            index: 0,
            success: Condition {
                operation: 1,
                value: 0,
            },
            failure: Condition {
                operation: 5,
                value: 0,
            },
            extra_work: false,
            // 4 * 500 000 us: the 2 s window.
            timing: Timing {
                field_1e18: 4,
                field_90e: false,
                field_4de2: false,
            },
        },
    );
    match completion {
        Ok(done) if done.status == NvStatus::OK => {
            mark(pci, stage, done.value);
            Some(done.value)
        }
        Ok(done) => {
            mark(
                pci,
                ST_FECS_SIZE_FAIL,
                method << 24 | (done.value & 0xff_ffff),
            );
            None
        }
        Err(_) => {
            mark(pci, ST_FECS_SIZE_FAIL, method << 24 | 0xff_fffe);
            None
        }
    }
}

/// What FECS reported; `None` where it did not answer.
#[derive(Clone, Copy, Default)]
pub(crate) struct FecsSizes {
    pub main: Option<u32>,
    pub zcull: Option<u32>,
    pub pm: Option<u32>,
}

/// The FECS context sizes after the PMU started FECS: the watchdog method (0x21,
/// 0x3fffffff, no wait), then the main (0x10), zcull (0x16) and PM (0x25) image sizes,
/// as `gr_fecs_start` steps 5 and 9 send them. Marks 0x6c main, 0x5c zcull, 0x5d PM.
/// Not sent: the preemption size (0x1a), which 580 asks for only with Graphics+160c set,
/// not traced on a GM200.
#[inline(never)]
pub(crate) fn fecs_context_sizes(guard: &mut LockedGpuRegisters) -> FecsSizes {
    let pci = guard.pci_token();
    let mut io = MailboxIo { guard, deadline: 0 };
    let mut sizes = FecsSizes::default();
    let watchdog = gr_fecs_start::METHOD_WATCHDOG;
    if fecs_send(&mut io, watchdog, gr_fecs_start::WATCHDOG_DATA).is_err() {
        mark(pci, ST_FECS_SIZE_FAIL, watchdog << 24 | 0xff_ffff);
        return sizes;
    }
    let [main, zcull, pm, _] = gr_fecs_start::SIZE_METHODS;
    sizes.main = fecs_size_query(&mut io, pci, main, ST_FECS_SIZE);
    if sizes.main.is_none() {
        return sizes;
    }
    sizes.zcull = fecs_size_query(&mut io, pci, zcull, ST_FECS_ZCULL);
    sizes.pm = fecs_size_query(&mut io, pci, pm, ST_FECS_PM);
    sizes
}
