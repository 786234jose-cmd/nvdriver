//! Kepler GK104 clock-domain register `0x1371c0` conditional read-modify-write
//! pure-value encoding.
//!
//! Only builds offline pure values and `MmioOp` operation records. Nothing in
//! this module has a caller yet, and nothing here reads or writes any real
//! hardware register or changes any register-access path.
//!
//! `[A]` Static 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! extracted from `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - Function `_nv015653rm` (ELF `st_value = 0x18f370`, size 82 B, interval
//!   `[0x18f370, 0x18f3c2)`). `0x18f371` sets `rbx = rdi + 0x2910` (the HAL
//!   sub-object). `0x18f37f` loads `ecx = 0x1371c0` (`esi = 0`, `edx = 0`,
//!   `r8d = 0` zeroed at `0x18f378`/`0x18f37b`/`0x18f37d`, `rdi = rbx` at
//!   `0x18f384`) and `0x18f387` calls `_nv035988rm` (reloc at `0x18f388`:
//!   `R_X86_64_PC32 _nv035988rm-0x4`) to read the register, returning `v` in
//!   `eax`.
//! - `0x18f38c: mov r8d, eax`, `0x18f38f: and r8d, 0xffff0fff` and
//!   `0x18f396: or r8d, 0x2000` compute `r8d = (v & 0xffff0fff) | 0x2000`
//!   (clear bits 15:12, set bit 13, preserve all other bits). `0x18f39d: cmp
//!   eax, r8d` and `0x18f3a0: je 0x18f3c0` return directly via `pop rbx; ret`
//!   at `0x18f3c0`/`0x18f3c1` with no write when `v` already equals the target.
//! - When different, `0x18f3b2` tail-jumps to `_nv035993rm` (reloc at `0x18f3b3`:
//!   `R_X86_64_PC32 _nv035993rm-0x4`) with `ecx = 0x1371c0` (`0x18f3a8`) and `r8d`
//!   still holding the target value to write it back. The function never calls
//!   `readable_u32`, so neither do we: bus-error-looking inputs such as
//!   `0xffff_ffff` or `0xbad0_2000` are transformed like any other `u32`.
//!
//! `[A]` Installer ownership and GK104 branch in `_nv003047rm` (slot `+0xc28`):
//! - `0x7950bf: mov eax, 1` and `0x7950c4: shl eax, cl` (`ecx` from `word
//!   [rbx+0x10]` chip ID) form `eax = 1 << chip_bit`. `0x7950c6: test eax,
//!   0x3e400` and `0x7950cb: je 0x795158`: mask `0x3e400` has bits
//!   `{10, 13, 14, 15, 16, 17}` and excludes bit 19, so a bit-19 chip takes
//!   `0x795158`.
//! - `0x795158: test eax, 0x80000` and `0x79515d: je 0x795480`: non-zero falls
//!   through to `0x795163` storing slot `[r11+0xc28]` with relocation
//!   `R_X86_64_32S _nv015653rm` at `0x79516a`. `0x80000` is bit 19: it is both a
//!   unit subset of the Kepler family mask `0xfb8000` (bits
//!   `{15, 16, 17, 19, 20, 21, 22, 23}`) and GK104's `1 << chip_bit` bit. Because
//!   `eax` holds a single bit (`1 << chip_bit`), `eax & 0x80000 != 0` is exactly
//!   `chip_bit == 19`. The `0x795480` branch tests `0x3e00000` (bits 21..=25) and
//!   installs sibling `_nv015654rm` into slot `+0xc28` instead.
//!
//! `[S]` nouveau and repository cross-reference (scope boundary):
//! - nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/clk/gk104.c` has no literal
//!   `0x1371c0` (no direct same-register `[S]`). Nearby clock-window lines are
//!   lines 88-92 (`0x137000`, `0x137020`, `0x137040`, `0x1370e0` and divider pair
//!   `0x137120`/`0x137140`) and lines 152-172 (`0x137100` ssel, `0x137160 + idx*4`
//!   ssrc, divider pair `0x137160`/`0x1371d0`).
//! - Repository `gpu/clock_cache_data.rs` lists other addresses such as
//!   `0x1371c8`, `0x1371d0` and `0x137160`, and `1371c0` has zero hits on
//!   `origin/master`. Those are different registers and are left untouched.
//! - Bits 15:12 semantics (clear bits 15:12, force bit 13, keep the rest) come
//!   solely from 470 `[A]` above. No official hardware register name is claimed.
//!
//! `[O]` Observed hardware: never executed on hardware; no measured register
//! words are claimed. Real bit meanings on silicon and runtime wiring remain
//! untested and out of scope.
//!
//! `readable_u32` policy: `_nv015653rm` reads through `_nv035988rm` and compares
//! the raw `eax` value without a `readable_u32` filter, so this pure-value
//! encoder intentionally accepts every `u32` including `0xffff_ffff` and
//! `0xbad*_...` patterns. Any bus-error handling at a real MMIO boundary belongs
//! to a future caller, not this pure function.

use crate::gpu::legacy_hal::MmioOp;

/// Clock-domain register addressed by 470 `_nv015653rm` (`0x1371c0`).
/// Spelled `0x1371_c0` to show the 16-bit window and low byte offset.
#[allow(clippy::unusual_byte_groupings)]
pub const CLK_1371C0: u32 = 0x1371_c0;

/// Encodes the pure value/operation effect of `_nv015653rm` given the word read
/// from `CLK_1371C0` (`reg_word`).
///
/// Returns `None` when `reg_word` already equals `(reg_word & 0xffff_0fff) |
/// 0x2000`, matching the `je 0x18f3c0` skip-write branch. Otherwise returns
/// `Some(MmioOp::Write32 { reg: CLK_1371C0, val: next })`. Pure and `const`:
/// no `unsafe`, no `readable_u32` filtering, no allocation and no MMIO.
pub const fn kepler_clk_1371c0_op(reg_word: u32) -> Option<MmioOp> {
    let next = (reg_word & 0xffff_0fff) | 0x2000;
    if next == reg_word {
        return None;
    }
    Some(MmioOp::Write32 {
        reg: CLK_1371C0,
        val: next,
    })
}

#[cfg(test)]
#[allow(clippy::unusual_byte_groupings)]
mod tests {
    use super::*;

    #[test]
    fn already_satisfied_typical_skips_write() {
        assert_eq!(kepler_clk_1371c0_op(0x0000_2000), None);
    }

    #[test]
    fn already_satisfied_with_high_and_low_bits_skips_write() {
        assert_eq!(kepler_clk_1371c0_op(0x1234_2abc), None);
    }

    #[test]
    fn already_satisfied_all_other_bits_one_skips_write() {
        assert_eq!(kepler_clk_1371c0_op(0xffff_2fff), None);
    }

    #[test]
    fn bus_error_like_satisfied_word_is_not_filtered() {
        assert_eq!(kepler_clk_1371c0_op(0xbad0_2000), None);
    }

    #[test]
    fn all_ones_is_not_filtered_and_clears_bits_15_to_12() {
        assert_eq!(
            kepler_clk_1371c0_op(0xffff_ffff),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0xffff_2fff,
            })
        );
    }

    #[test]
    fn zero_sets_only_bit_13() {
        assert_eq!(
            kepler_clk_1371c0_op(0x0000_0000),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0x0000_2000,
            })
        );
    }

    #[test]
    fn nibble_f_becomes_nibble_2() {
        assert_eq!(
            kepler_clk_1371c0_op(0xffff_f000),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0xffff_2000,
            })
        );
    }

    #[test]
    fn dead_beef_preserves_high_16_and_low_12_bits() {
        assert_eq!(
            kepler_clk_1371c0_op(0xdead_beef),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0xdead_2eef,
            })
        );
    }

    #[test]
    fn bit_14_cleared_and_bit_13_set() {
        assert_eq!(
            kepler_clk_1371c0_op(0x1234_5abc),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0x1234_2abc,
            })
        );
    }

    #[test]
    fn bit_31_preserved_and_bit_12_cleared() {
        assert_eq!(
            kepler_clk_1371c0_op(0x8000_1000),
            Some(MmioOp::Write32 {
                reg: 0x1371_c0,
                val: 0x8000_2000,
            })
        );
    }

    #[test]
    fn second_application_is_idempotent_and_skips_write() {
        for (input, val) in [
            (0x0000_0000, 0x0000_2000),
            (0xffff_ffff, 0xffff_2fff),
            (0xdead_beef, 0xdead_2eef),
            (0x1234_5abc, 0x1234_2abc),
            (0x8000_1000, 0x8000_2000),
            (0xbad0_1000, 0xbad0_2000),
        ] {
            assert_eq!(
                kepler_clk_1371c0_op(input),
                Some(MmioOp::Write32 {
                    reg: CLK_1371C0,
                    val,
                })
            );
            assert_eq!(kepler_clk_1371c0_op(val), None);
        }
    }
}
