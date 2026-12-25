//! Opt-in GM20x cold POST for the Maxwell pre-GSP path (`maxwell_devinit` module parameter).
//!
//! Not REA-derived; ported from nouveau (see `nv_rs_core::gpu::gm200_devinit`). Modes:
//! - 0: off (default), nothing is read or written.
//! - 1: dry run. Read `0x2240c`, shadow PROM through BAR0 and log the parsed plan. No writes
//!   except toggling the ROM-shadow bit off and back (`0x88050` bit 0), as nouveau does.
//! - 2: as 1, then if the GPU is not posted, run the VBIOS DEVINIT app on the PMU and
//!   log `0x2240c`, `0x10f20c` and `0x100ce0` afterwards.
//! - 3 (experimental): as 2, plus start the VBIOS PRE_OS app on the PMU (nouveau
//!   `gm200_devinit_preos`).
//!
//! In modes 2 and 3 a GPU that is still not posted afterwards fails the open: nothing that needs its
//! memory can work. A dry run never fails it.
//!
//! ROM shadow: the restore of `0x88050` is read back and retried once. If it still does not
//! read back, the original value is logged (`MAXWELL-STAGE 106`) and kept for this device; the
//! next nonzero-mode open restores it before anything else instead of saving the cleared value as
//! a new baseline. Mode 1 logs and carries on; modes 2 and 3 fail the open (`-EIO`).
//!
//! Unacknowledged DEVINIT: if a DEVINIT launch times out or faults, the device is remembered
//! until the module is unloaded. A later open in mode 2 or 3 that finds the GPU POSTED goes on
//! only if the memory controller looks trained (`0x10f20c` not a PRI fault word, `0x100ce0`
//! nonzero and not a fault word); otherwise it fails with `-EIO` instead of sizing VRAM.
//!
//! PRE_OS (mode 3) is fire-and-forget, as in nouveau: it is started once DEVINIT has completed
//! and never waited for. A PRE_OS reset/upload/start failure is logged (`MAXWELL-STAGE 108`) but
//! does not fail the open, because DEVINIT already completed and a retry would find the GPU
//! POSTED and skip PRE_OS anyway. Either way the PMU is left owned by PRE_OS, so the device is
//! remembered and [`reset_pmu_before_acr`] resets the PMU falcon before the legacy ACR upload
//! reuses it (nouveau does the same: `nvkm_falcon_fw_boot` -> `gm200_flcn_fw_reset` ->
//! `nvkm_falcon_reset`); the ACR loader in `adapter_start.rs` otherwise only waits for scrubbing.
//!
//! Every step logs `MAXWELL-STAGE <decimal> detail=...` through `nv_rs_stage_mark` (dev_alert).
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{gm200_devinit as dv, registers::RegisterIo};

use crate::{
    devinit_bringup::HeapBuf,
    gpu::{LockedGpuRegisters, PciIdentity},
};

unsafe extern "C" {
    fn nv_rs_stage_mark(pci: *mut c_void, stage: u32, detail: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
}

const ST_ENTER: u32 = 0x60;
const ST_POSTED: u32 = 0x61;
const ST_EXTENT: u32 = 0x62;
const ST_BIT: u32 = 0x63;
const ST_APP_CODE: u32 = 0x64;
const ST_SCRIPTS: u32 = 0x65;
const ST_EXEC: u32 = 0x66;
const ST_AFTER_2240C: u32 = 0x67;
const ST_AFTER_10F20C: u32 = 0x68;
const ST_AFTER_100CE0: u32 = 0x69;
/// `0x88050` did not read back after the restore; detail = the original value to restore.
const ST_SHADOW_PENDING: u32 = 0x6a;
const ST_PREOS_STARTED: u32 = 0x6b;
/// PRE_OS failed after DEVINIT completed (not fatal); detail = error code.
const ST_PREOS_FAILED: u32 = 0x6c;
/// The PMU was reset before the legacy ACR upload because PRE_OS had it.
const ST_PMU_RESET_FOR_ACR: u32 = 0x6d;
/// A posted GPU after an unacknowledged DEVINIT launch; detail 1 = memory ready, 0 = refused.
const ST_UNACKED_DEVINIT: u32 = 0x6e;
const ST_ERROR: u32 = 0x6f;

/// Devices with a ROM-shadow restore that did not read back (value = original `0x88050`).
static SHADOW_PENDING: dv::DeviceNotes = dv::DeviceNotes::new();
/// Devices whose DEVINIT launch was never acknowledged.
static DEVINIT_UNACKED: dv::DeviceNotes = dv::DeviceNotes::new();
/// Devices whose PMU was left owned by PRE_OS or an unacknowledged DEVINIT and not reset since.
static PMU_HELD_BY_PREOS: dv::DeviceNotes = dv::DeviceNotes::new();

struct Io<'a> {
    guard: &'a mut LockedGpuRegisters,
}

impl RegisterIo for Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

fn mark(pci: *mut c_void, stage: u32, detail: u32) {
    unsafe { nv_rs_stage_mark(pci, stage, detail) };
}

fn fail(pci: *mut c_void, step: u32, err: dv::Error) {
    mark(pci, ST_ERROR, (step << 16) | (err.code() & 0xffff));
}

/// Stable nonzero device key derived from full 32-bit PCI domain + bus/slot/function (survives
/// unbind/rebind, never collides across domains, and never aliases a freed adapter pointer).
pub(crate) const fn device_key(id: PciIdentity) -> usize {
    let bdf = ((id.domain as u64) << 16)
        | ((id.bus as u64) << 8)
        | (((id.slot as u64) & 0x1f) << 3)
        | ((id.function as u64) & 0x7);
    (bdf | (1u64 << 63)) as usize
}

#[inline(never)]
pub(crate) fn run(guard: &mut LockedGpuRegisters, dev_key: usize, mode: u32) -> Result<(), i32> {
    if mode == 0 {
        return Ok(());
    }
    if mode > 3 {
        return Err(-22);
    }
    attempt(guard, dev_key, mode)?;
    // All ones or a PRI error word also has the posted bit set.
    let posted = guard.read(dv::REG_POSTED).is_ok_and(dv::is_posted);
    if mode >= 2 && !posted {
        return Err(-5);
    }
    let pci = guard.pci_token();
    if mode >= 2 && DEVINIT_UNACKED.get(dev_key).is_some() {
        // An earlier DEVINIT launch on this device never completed; POSTED alone is not enough.
        let ready = dv::memory_controller_ready(&mut Io { guard });
        mark(pci, ST_UNACKED_DEVINIT, u32::from(ready));
        if !ready {
            fail(pci, 8, dv::Error::DevinitTimeout);
            return Err(-5);
        }
        DEVINIT_UNACKED.clear(dev_key);
    }
    Ok(())
}

/// Resets the PMU falcon before the legacy ACR upload if PRE_OS or an unacknowledged DEVINIT
/// may still own it on this device (nouveau `gm200_flcn_fw_reset`). No-op on a clean mode 0..=2
/// boot. `Err` means the PMU could not be reset and must not be reused.
#[inline(never)]
pub(crate) fn reset_pmu_before_acr(
    guard: &mut LockedGpuRegisters,
    dev_key: usize,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    if PMU_HELD_BY_PREOS.get(dev_key).is_none() {
        return Ok(());
    }
    let result = dv::pmu_falcon_reset(&mut Io { guard }, &mut |us| unsafe {
        nv_rs_os_busy_us(us)
    });
    if let Err(e) = result {
        fail(pci, 9, e);
        return Err(-5);
    }
    PMU_HELD_BY_PREOS.clear(dev_key);
    mark(pci, ST_PMU_RESET_FOR_ACR, 1);
    Ok(())
}

/// Attempts any pending ROM-shadow restore and resets the PMU falcon if PRE_OS or an
/// unacknowledged DEVINIT may still own it during device removal while BAR0 is still mapped.
/// Clears `SHADOW_PENDING` and `PMU_HELD_BY_PREOS` only on success so a failed restore or reset
/// keeps its recovery obligation, and preserves `DEVINIT_UNACKED` until module unload.
#[inline(never)]
pub(crate) fn teardown_device<I: RegisterIo>(io: &mut I, pci: *mut c_void, dev_key: usize) -> i32 {
    let mut rc = 0;
    if let Some(orig) = SHADOW_PENDING.get(dev_key) {
        match dv::restore_rom_shadow(io, orig) {
            Ok(()) => SHADOW_PENDING.clear(dev_key),
            Err(e) => {
                fail(pci, 7, e);
                mark(pci, ST_SHADOW_PENDING, orig);
                rc = -5;
            }
        }
    }
    if PMU_HELD_BY_PREOS.get(dev_key).is_some() {
        match dv::pmu_falcon_reset(io, &mut |us| unsafe { nv_rs_os_busy_us(us) }) {
            Ok(()) => {
                PMU_HELD_BY_PREOS.clear(dev_key);
                mark(pci, ST_PMU_RESET_FOR_ACR, 2);
            }
            Err(e) => {
                fail(pci, 9, e);
                rc = -5;
            }
        }
    }
    rc
}

/// Final GM200 `maxwell_devinit` cleanup during device teardown while the PCI operation mutex
/// is held and BAR0 is still mapped.
/// # Safety
/// `storage` is a live `KernelGpu` whose owner holds the serialized operation lock
/// before `nv_rs_pci_mark_removed` tears down register access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_cleanup_gm200_devinit(
    storage: *mut crate::gpu::KernelGpu,
) -> i32 {
    unsafe {
        crate::gpu::with_live_storage_io(storage, |io, pci, id| {
            teardown_device(io, pci, device_key(id))
        })
    }
}

#[inline(never)]
fn attempt(guard: &mut LockedGpuRegisters, dev_key: usize, mode: u32) -> Result<(), i32> {
    let pci = guard.pci_token();
    // Retry any pending ROM-shadow restore before reading REG_POSTED, so a faulted POSTED read
    // cannot starve a prior shadow-restore obligation.
    if let Some(orig) = SHADOW_PENDING.get(dev_key) {
        if let Err(e) = dv::restore_rom_shadow(&mut Io { guard }, orig) {
            fail(pci, 7, e);
            mark(pci, ST_SHADOW_PENDING, orig);
            return if mode >= 2 { Err(-5) } else { Ok(()) };
        }
        SHADOW_PENDING.clear(dev_key);
    }
    let Ok(posted_reg) = guard.read(dv::REG_POSTED) else {
        fail(pci, 1, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    };
    mark(pci, ST_ENTER, (mode << 24) | (posted_reg & 0x00ff_ffff));
    // All ones or a PRI error word also has POSTED_BIT set.
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(posted_reg) {
        fail(pci, 1, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    }
    let posted = dv::is_posted(posted_reg);
    if posted {
        mark(pci, ST_POSTED, 1);
        if mode >= 2 {
            return Ok(());
        }
    }

    // nvbios_prom_init: ROM shadow off while PROM is read.
    let Ok(shadow) = guard.read(dv::PCI_ROM_SHADOW_REG) else {
        fail(pci, 2, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(shadow) {
        fail(pci, 2, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    }
    // Reserve recovery storage before disabling ROM shadow so a failed restore always keeps `shadow`.
    if !SHADOW_PENDING.set(dev_key, shadow) {
        fail(pci, 10, dv::Error::Io(NvStatus(0xffff)));
        return if mode >= 2 { Err(-5) } else { Ok(()) };
    }
    if guard.write(dv::PCI_ROM_SHADOW_REG, shadow & !1).is_err() {
        SHADOW_PENDING.clear(dev_key);
        fail(pci, 2, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    }
    let rom = read_prom(guard, pci);
    // Restored and read back whatever the PROM read gave. If it does not stick, keep the
    // already-reserved original for the next open; only modes 2 and 3 stop the startup.
    if let Err(e) = dv::restore_rom_shadow(&mut Io { guard }, shadow) {
        fail(pci, 7, e);
        mark(pci, ST_SHADOW_PENDING, shadow);
        if mode >= 2 {
            return Err(-5);
        }
    } else {
        SHADOW_PENDING.clear(dev_key);
    }
    let Some(rom_buf) = rom else {
        return Ok(());
    };

    let rom = match dv::Rom::new(rom_buf.as_slice()) {
        Ok(r) => r,
        Err(e) => {
            fail(pci, 4, e);
            return Ok(());
        }
    };
    mark(pci, ST_BIT, rom.bit_offset);
    let plan = match dv::plan(&rom) {
        Ok(p) => p,
        Err(e) => {
            fail(pci, 5, e);
            return Ok(());
        }
    };
    mark(pci, ST_APP_CODE, plan.devinit.code_size);
    mark(pci, ST_SCRIPTS, plan.scripts.1);
    if mode < 2 || posted {
        return Ok(());
    }

    // Reserve recovery slots before touching the PMU so neither DEVINIT nor PRE_OS can run
    // without guaranteed tracking. Preserve any pre-existing DEVINIT_UNACKED obligation if
    // PMU-reset reservation fails before launching DEVINIT.
    let had_unacked = DEVINIT_UNACKED.get(dev_key).is_some();
    if !DEVINIT_UNACKED.set(dev_key, 1) {
        fail(pci, 10, dv::Error::DevinitTimeout);
        return Err(-5);
    }
    if !PMU_HELD_BY_PREOS.set(dev_key, 1) {
        if !had_unacked {
            DEVINIT_UNACKED.clear(dev_key);
        }
        fail(pci, 10, dv::Error::Io(NvStatus(0xffff)));
        return Err(-5);
    }
    let want_preos = mode >= 3 && plan.preos.is_some();
    mark(pci, ST_EXEC, plan.devinit.init_addr_pmu);
    let result = {
        let mut io = Io { guard };
        dv::post(
            &rom,
            &plan,
            &mut io,
            &mut |us| unsafe { nv_rs_os_busy_us(us) },
            want_preos,
        )
    };
    let preos = match result {
        Ok(p) => p,
        Err(e) => {
            // DEVINIT failed or timed out; keep both DEVINIT_UNACKED and PMU_HELD_BY_PREOS set
            // so a later open resets the PMU before legacy ACR writes Falcon memory.
            fail(pci, 6, e);
            return Err(-5);
        }
    };
    DEVINIT_UNACKED.clear(dev_key);
    match preos {
        dv::PreOs::NotRun => {
            PMU_HELD_BY_PREOS.clear(dev_key);
            if mode >= 3
                && let Some(e) = plan.preos_err
            {
                mark(pci, ST_PREOS_FAILED, e.code());
            }
        }
        dv::PreOs::Started => mark(pci, ST_PREOS_STARTED, plan.preos.map_or(0, |p| p.init_addr_pmu)),
        dv::PreOs::Failed(e) => mark(pci, ST_PREOS_FAILED, e.code()),
    }
    mark(
        pci,
        ST_AFTER_2240C,
        guard.read(dv::REG_POSTED).unwrap_or(u32::MAX),
    );
    mark(
        pci,
        ST_AFTER_10F20C,
        guard.read(dv::REG_FBPA_PROBE).unwrap_or(u32::MAX),
    );
    mark(
        pci,
        ST_AFTER_100CE0,
        guard.read(dv::REG_LOCAL_MEMORY_RANGE).unwrap_or(u32::MAX),
    );
    Ok(())
}

/// Reads the PROM image chain into a heap buffer (`shadow_image` through `nvbios_prom`).
fn read_prom(guard: &mut LockedGpuRegisters, pci: *mut c_void) -> Option<HeapBuf> {
    let first = guard.read(dv::PROM_BASE).ok()?;
    if first == dv::IFR_SIGNATURE {
        fail(pci, 3, dv::Error::NoImage);
        return None;
    }
    let mut cached = (u32::MAX, 0u32);
    let extent = {
        let mut rd8 = |a: u32| -> Option<u8> {
            if a >= dv::PROM_WINDOW {
                return None;
            }
            let word = a & !3;
            if cached.0 != word {
                cached = (word, guard.read(dv::PROM_BASE + word).ok()?);
            }
            Some((cached.1 >> ((a & 3) * 8)) as u8)
        };
        dv::rom_extent(&mut rd8, dv::PROM_WINDOW)
    };
    let Some(len) = extent else {
        fail(pci, 3, dv::Error::NoImage);
        return None;
    };
    mark(pci, ST_EXTENT, len);
    let Some(mut buf) = HeapBuf::alloc(len as usize) else {
        fail(pci, 3, dv::Error::OutOfBounds(len));
        return None;
    };
    for (idx, chunk) in buf.as_mut_slice().chunks_exact_mut(4).enumerate() {
        let Ok(w) = guard.read(dv::PROM_BASE + (idx as u32) * 4) else {
            fail(pci, 3, dv::Error::Io(NvStatus(0xffff)));
            return None;
        };
        let bytes = w.to_le_bytes();
        chunk[0] = bytes[0];
        chunk[1] = bytes[1];
        chunk[2] = bytes[2];
        chunk[3] = bytes[3];
    }
    Some(buf)
}
