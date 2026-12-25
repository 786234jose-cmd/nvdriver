// SPDX-License-Identifier: MIT
//! What the start of a GP100's ACR needs before it changes the card: [`checks`] looks whether
//! anybody uses it, and [`memory`] lays the images out in video memory and writes them.
//!
//! The ACR of driver 580.178.04 runs on the PMU, as in Linux v6.8 Nouveau for this chip
//! (`nv130_chipset`: `gm200_acr` on `gm200_pmu`, no SEC2). It protects a region of video memory
//! that FECS, GPCCS and the PMU get their signed firmware from. Nothing calls this yet.
use super::{bar0_poll::is_pri_fault_word, registers::RegisterIo};
use crate::mmu::pramin;
use nv_rs_abi::NvStatus;

pub mod checks;
pub mod memory;

/// Bring-up notes. The codes are those of the first code that started a Tesla P100 this way, so
/// that logs stay comparable.
pub mod note {
    /// Status of the runlist that made the start refuse the card as busy.
    pub const BUSY_RUNLIST: u32 = 0x4c47_0061;
}

/// Register access with notes.
pub trait Host: RegisterIo {
    fn note(&mut self, code: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register(NvStatus),
    /// A register that must read answered with a privilege error.
    Fault,
    /// Video memory did not keep what was written.
    Memory,
    /// PFIFO is in use: a runlist has entries, or BAR1 or its USERD window is bound.
    Busy,
    /// The device table names no graphics engine.
    Absent,
    /// The firmware images do not fit their place.
    Firmware,
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Register(status)
    }
}

impl From<pramin::Error> for Error {
    fn from(error: pramin::Error) -> Self {
        match error {
            pramin::Error::Register(status) => Self::Register(status),
            pramin::Error::Address | pramin::Error::Busy => Self::Memory,
        }
    }
}

fn read<R: RegisterIo>(io: &mut R, register: u32) -> Result<u32, Error> {
    let value = io.read32(register)?;
    if is_pri_fault_word(value) {
        return Err(Error::Fault);
    }
    Ok(value)
}

#[cfg(test)]
#[path = "gp100_secure_boot/card_tests.rs"]
mod card;
