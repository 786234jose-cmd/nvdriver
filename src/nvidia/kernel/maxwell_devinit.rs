//! Opt-in GM20x cold POST for the Maxwell pre-GSP path (`maxwell_devinit` module parameter).
//!
//! Not REA-derived; ported from nouveau (see `nv_rs_core::gpu::gm200_devinit`). Modes:
//! - 0: off (default), nothing is read or written.
//! - 1: dry run. Read `0x2240c`, shadow PROM through BAR0 and log the parsed plan. No writes
//!   except toggling the ROM-shadow bit off and back (`0x88050` bit 0), as nouveau does.
//! - 2: as 1, then if the GPU is not posted, run the VBIOS DEVINIT app on the PMU and
//!   log `0x2240c`, `0x10f20c` and `0x100ce0` afterwards.
//! - 3: as 2, plus start the VBIOS PRE_OS app on the PMU (nouveau `gm200_devinit_preos`).
//!
//! In modes 2 and 3 a GPU that is still not posted afterwards fails the open: nothing that needs its
//! memory can work. A dry run never fails it.
//!
//! Every step logs `MAXWELL-STAGE <decimal> detail=...` through `nv_rs_stage_mark` (dev_alert).
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{gm200_devinit as dv, registers::RegisterIo};

use crate::{devinit_bringup::HeapBuf, gpu::LockedGpuRegisters};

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
const ST_ERROR: u32 = 0x6f;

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

#[inline(never)]
pub(crate) fn run(guard: &mut LockedGpuRegisters, mode: u32) -> Result<(), i32> {
    if mode == 0 {
        return Ok(());
    }
    if mode > 3 {
        return Err(-22);
    }
    attempt(guard, mode)?;
    // All ones or a PRI error word also has the posted bit set.
    let posted = guard.read(dv::REG_POSTED).is_ok_and(dv::is_posted);
    if mode >= 2 && !posted {
        return Err(-5);
    }
    Ok(())
}

#[inline(never)]
fn attempt(guard: &mut LockedGpuRegisters, mode: u32) -> Result<(), i32> {
    let pci = guard.pci_token();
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
    if guard.write(dv::PCI_ROM_SHADOW_REG, shadow & !1).is_err() {
        fail(pci, 2, dv::Error::Io(NvStatus(0xffff)));
        return Ok(());
    }
    let rom = read_prom(guard, pci);
    // Restored whatever the PROM read gave; a failed restore stops the startup.
    if guard.write(dv::PCI_ROM_SHADOW_REG, shadow).is_err() {
        fail(pci, 3, dv::Error::Io(NvStatus(0xffff)));
        return Err(-5);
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

    mark(pci, ST_EXEC, plan.devinit.init_addr_pmu);
    let result = {
        let mut io = Io { guard };
        dv::post(
            &rom,
            &plan,
            &mut io,
            &mut |us| unsafe { nv_rs_os_busy_us(us) },
            mode >= 3,
        )
    };
    if let Err(e) = result {
        fail(pci, 6, e);
        return Err(-5);
    }
    mark(
        pci,
        ST_AFTER_2240C,
        guard.read(dv::REG_POSTED).unwrap_or(u32::MAX),
    );
    mark(
        pci,
        ST_AFTER_10F20C,
        guard.read(0x10_f20c).unwrap_or(u32::MAX),
    );
    mark(
        pci,
        ST_AFTER_100CE0,
        guard.read(0x10_0ce0).unwrap_or(u32::MAX),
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
