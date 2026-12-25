//! Cold POST ("cold devinit") of a Tesla P100 (GP100) for the GP100 runtime: the kernel side
//! of `nv_rs_core::gpu::gp100_cold_post`. Only reached when the module parameter
//! `gp100_cold_post` is set; with it off the runtime never calls into this file.
//!
//! This file supplies the register access (under the caller's BAR0 lock), the PMU reset
//! (`gp100_pmu_reset::reset_pmu`, Nouveau `gm200_flcn_disable` + `gm200_flcn_enable`),
//! the 1 ms busy wait, the bring-up notes and a 256 KiB PROM buffer.
use core::ffi::c_void;

use nv_rs_core::gpu::gp100_cold_devinit_pio::Io;
use nv_rs_core::gpu::gp100_cold_fb::{self as cold_fb, FbIo};
use nv_rs_core::gpu::gp100_cold_post::{self as cold, DeviceLatch, Outcome, PROM_BYTES};

use crate::devinit_bringup::HeapBuf;
use crate::gpu::LockedGpuRegisters;

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_gp100_cold_fb() -> u32;
    fn nv_rs_legacy_fw_log(pci: *mut c_void, what: *const u8, err: i32);
}

/// Errno for every refusal: the same `-ENODEV` the runtime returns today when it finds a
/// cold card (`0x100ce0` at or below 512 MiB).
const REFUSED: i32 = -19;

struct KernelIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    pci: *mut c_void,
}

impl Io for KernelIo<'_> {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        self.guard.read(register)
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.guard.write(register, value)
    }

    fn wait_one_ms(&mut self) {
        unsafe { nv_rs_os_busy_us(1000) };
    }

    fn reset_pmu(&mut self) -> Result<(), i32> {
        crate::gp100_pmu_reset::reset_pmu(self.guard)
    }

    fn note(&mut self, code: u32, value: u32) {
        unsafe { nv_rs_bringup_note(self.pci, code, value) };
    }
}

impl FbIo for KernelIo<'_> {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        self.guard.read(register)
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.guard.write(register, value)
    }

    fn note(&mut self, code: u32, value: u32) {
        unsafe { nv_rs_bringup_note(self.pci, code, value) };
    }
}

/// Run the cold POST if the card is cold, do nothing if it is warm, refuse otherwise.
/// Called from the GP100 runtime branch before `read_usable_bytes`, under the BAR0 lock.
#[inline(never)]
pub(crate) fn post_if_cold(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut latch = match guard.probe_inputs() {
        Ok((identity, _)) => DeviceLatch::new(identity.domain_bus_device()),
        Err(error) => {
            unsafe {
                nv_rs_bringup_note(pci, cold::note::CLASS, cold::Class::Refused as u32);
                nv_rs_bringup_note(pci, cold::note::REASON, error as u32);
            }
            return Err(REFUSED);
        }
    };
    // Allocated before any register access; a failed allocation refuses a cold card only.
    let mut buffer = HeapBuf::alloc(PROM_BYTES);
    let rom = buffer.as_mut().map(|b| b.as_mut_slice());
    let mut io = KernelIo { guard, pci };
    match cold::post_if_cold(&mut io, rom, &mut latch) {
        Ok(Outcome::Warm) => Ok(()),
        Ok(Outcome::Posted { .. }) => {
            // gp100_cold_fb (default 7, 0 = off): the FBPA words NVIDIA's driver sets at every
            // start, on a card we POSTed ourselves only. Its result is in notes 0x4c47_0440..;
            // a refusal leaves the card as POSTed and the start goes on.
            let _ = cold_fb::apply(&mut io, unsafe { nv_rs_gp100_cold_fb() });
            Ok(())
        }
        Err(refusal) => {
            // SAFETY: `pci` is the live token of `guard`, the text is static and NUL-terminated.
            unsafe { nv_rs_legacy_fw_log(pci, refusal.log().as_ptr(), REFUSED) };
            Err(REFUSED)
        }
    }
}
