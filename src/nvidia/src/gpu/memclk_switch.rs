//! GM200 memory clock switch: the framebuffer HAL pieces that `_nv020814rm` (the switch script
//! builder) calls to add their own commands to the PMU script.
//!
//! `_nv020814rm` gets its state object from `_nv029329rm(clk +0x800, 0x100)` and fills two target
//! records in it, at +0x120 and +0x2d8, through FB HAL 0x5d8 / 0x5f0
//! ([`super::vbios_memclk::target_entry`], [`super::vbios_memclk::target_mode_registers`]).
//! The contributors below get the state object itself; their fields all lie in the first target
//! record, so here they take that record and the offsets are the original's minus
//! [`STATE_TARGET`].
//!
//! Each script command they add goes through `_nv056272rm` (`WR32`, the PMU sequencer's register
//! write); here they are `(register, value)` pairs handed to the caller, in order.
//!
//! GM200's FB HAL (`_nv005936rm` with HAL index 0x1a, run in Unicorn) \[A-emu\]:
//! 0x618 = `_nv045648rm`, 0x678 = `_nv045791rm`, 0x738 = `_nv044273rm`, 0x748 = `_nv045046rm`,
//! 0x778 = `_nv045737rm`, 0x6d0 = `_nv045583rm` (address map).
//!
//! Original functions reproduced \[A\], each checked against the original's instructions run in
//! Unicorn (`tools/generate_memclk_switch_oracle.py`, vectors in `memclk_switch_vectors.rs`).

use super::vbios_memclk::{Regs, TARGET_BYTES};
use crate::le::idx::{put_u32, u32 as get};

/// Offset of the first target record in the switch state object.
pub const STATE_TARGET: usize = 0x120;

/// A script register write: `WR32(register, value)` (`_nv056272rm`).
pub type Write<'w> = &'w mut dyn FnMut(u32, u32);

/// Target record offsets of the state object fields the contributors use (state offset minus
/// [`STATE_TARGET`]).
mod field {
    /// State +0x148, +0x14c.
    pub const LIMIT_A: usize = 0x28;
    pub const LIMIT_B: usize = 0x2c;
    /// State +0x196, +0x197, +0x19b, +0x19c: entry flag bytes.
    pub const FLAGS_76: usize = 0x76;
    pub const FLAGS_77: usize = 0x77;
    pub const FLAGS_7B: usize = 0x7b;
    pub const FLAGS_7C: usize = 0x7c;
    /// State +0x27c, +0x280: the values for FB registers 0x348 and 0x354.
    pub const REG_348: usize = 0x15c;
    pub const REG_354: usize = 0x160;
}

/// `_nv045583rm` mode 0: a broadcast FB register.
const fn fb(offset: u32) -> u32 {
    0x10_f000 + (offset & 0xfff)
}

/// `_nv045028rm` for GM200: the address of FB register `offset` (a mode 0 address) for an FB
/// configuration of `kind`: the broadcast address for kind 0, the address map's mode 2 at
/// `kind - 1` for kinds 1..=3, and 0 otherwise. Its range check only logs.
fn config_address(kind: u32, offset: u32) -> u32 {
    match kind {
        0 => offset,
        1..=3 => (kind - 1 + 0x11d) * 0x1000 + (offset & 0xfff),
        _ => 0,
    }
}

/// `_nv045046rm`, GM200's FB HAL slot 0x748: 2, or with GPU object +0x916 clear, 1 when the low
/// two bits of FB register 0x598 (read for the boot FB configuration's kind) are 1.
pub fn dram_mode(gpu_916: bool, boot_config_kind: u32, regs: Regs<'_>) -> u32 {
    if gpu_916 {
        return 2;
    }
    if regs(config_address(boot_config_kind, fb(0x598))) & 3 == 1 {
        1
    } else {
        2
    }
}

/// `_nv045648rm`, GM200's FB HAL slot 0x618: writes `value` to FB register 0x910 unless
/// [`dram_mode`] is 1, then to 0x914.
pub fn write_dram_config(
    gpu_916: bool,
    boot_config_kind: u32,
    regs: Regs<'_>,
    value: u32,
    write: Write<'_>,
) {
    if dram_mode(gpu_916, boot_config_kind, regs) != 1 {
        write(fb(0x910), value);
    }
    write(fb(0x914), value);
}

/// `_nv044273rm`, GM200's FB HAL slot 0x738: the low byte of `value` in all four bytes, to FB
/// registers 0x698 and 0x69c.
pub fn write_byte_lanes(value: u32, write: Write<'_>) {
    let b = value & 0xff;
    let v = b | b << 8 | b << 16 | value << 24;
    write(fb(0x698), v);
    write(fb(0x69c), v);
}

/// `_nv045737rm`, GM200's FB HAL slot 0x778: register 0x348's bits 8..9 = 1 unless entry flag
/// byte +0x7b has bit 3.
pub fn adjust_348(target: &mut [u8; TARGET_BYTES]) {
    let mut v = get(target, field::REG_348) & !0x300;
    if target[field::FLAGS_7B] & 8 == 0 {
        v |= 0x100;
    }
    put_u32(target, field::REG_348, v);
}

/// What `_nv045791rm` reads from the framebuffer object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbFlags {
    /// +0x4388: the entry feature mask.
    pub features: u64,
    /// +0x8cc0.
    pub fb_8cc0: bool,
}

/// `_nv045791rm`, GM200's FB HAL slot 0x678, for FB register `reg`: for 0x354 and 0x348, the
/// register's new value from the target (stored back into it) and a script write when it differs
/// from the register's current value. Other registers: nothing.
pub fn update_fb_register(
    fb_flags: FbFlags,
    target: &mut [u8; TARGET_BYTES],
    regs: Regs<'_>,
    write: Write<'_>,
    reg: u32,
) {
    match reg {
        0x354 => {
            let current = regs(fb(reg));
            let mut v = get(target, field::REG_354) & !3;
            v |= u32::from(get(target, field::LIMIT_A) > 0x14);
            if get(target, field::LIMIT_B) > 0x13 {
                v |= 2;
            }
            put_u32(target, field::REG_354, v);
            if current != v {
                write(fb(reg), v);
            }
        }
        0x348 => {
            let current = regs(fb(reg));
            let features = fb_flags.features;
            let mut v = get(target, field::REG_348);
            if features >> 36 & 1 != 0 {
                if target[field::FLAGS_76] & 1 != 0 {
                    v |= 8;
                } else if !fb_flags.fb_8cc0 {
                    v &= !8;
                }
            }
            if features >> 39 & 1 != 0 {
                if target[field::FLAGS_77] & 8 != 0 {
                    v |= 0x80;
                } else {
                    v &= !0x80;
                }
            }
            if features & 0x20_0000 != 0 {
                v &= !0x300;
                if target[field::FLAGS_7C] & 0x18 != 0 {
                    v |= 0x100;
                }
            }
            put_u32(target, field::REG_348, v);
            adjust_348(target);
            let v = get(target, field::REG_348);
            if v != current {
                write(fb(reg), v);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
#[path = "memclk_switch_tests.rs"]
mod tests;
