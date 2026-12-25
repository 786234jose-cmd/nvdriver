//! Kepler GK10x GR `FE_BUNDLE_CONFIG` (`0x400208`) bits 7:4 mode decoding.
//!
//! Only builds values; nothing calls it yet / no register access changed.
//!
//! `[A]` Static 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! SHA-256 `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - Installer `_nv003054rm` installs `_nv024851rm` (ELF `st_value = 0x4867a0`,
//!   size 184 B, `[0x4867a0, 0x486858)`) into slot `+0x15b0` of the object based
//!   at `rbx`: store `0x8dbcf5` (`mov QWORD PTR [rbx+0x15b0], 0x0`) with
//!   `R_X86_64_32S _nv024851rm` at `0x8dbcfc`. Entry to `0x8dbce0` (e.g.
//!   predecessors `0x8d8a7d` for `(1 << chip_bit) & 0x1ffb8000 == 0` and
//!   `0x8d8a9d` for `word [r12+0x10] >> 5 == 0`) recomputes `edx = 1 << chip_bit`
//!   at `0x8dbce0..0x8dbce7`. Then `0x8dbce9` tests `edx` against `0x3b8000` and
//!   `0x8dbcef` jumps to the other branch `0x8dc7a0` on zero; only a non-zero
//!   match falls through to the install. Mask `0x3b8000` has bits
//!   `[15, 16, 17, 19, 20, 21]`, a strict subset of the Kepler family mask
//!   `0xfb8000` (bits `[15, 16, 17, 19, 20, 21, 22, 23]`) that includes GK104
//!   bit 19 (`0x80000`), GK106 bit 20 and GK107 bit 21; non-matching chips jump
//!   away and never install this body.
//! - Body `_nv024851rm` (`0x4867b4..0x4867c4`) calls the GR object's register
//!   read callback (`[rsi+0x1c80]`, method `+0x10`) once with `esi = 0x400208`
//!   via `__x86_indirect_thunk_rax`, without checking `readable_u32` and without
//!   writing any register. `0x4867c9: shr eax, 4` and `0x4867cc: and eax, 0xf`
//!   extract `(word >> 4) & 0xf`; compares run in order 2, 4, 1
//!   (`0x4867cf`, `0x4867d4`, `0x4867d9`):
//!   - nibble 1 (`0x486800..0x486814`): `*out_a ([rcx]) = 2`,
//!     `*out_b ([rdx]) = 0xffffffff`, return `0` (`0x486812`).
//!   - nibble 2 (`0x486840..0x486854`): `*out_a = 1`, `*out_b = 0xffffffff`,
//!     return `0` (`0x486852`).
//!   - nibble 4 (`0x486820..0x486834`): `*out_a = 0`, `*out_b = 0xffffffff`,
//!     return `0` (`0x486832`).
//!   - every other nibble (`0x4867de..0x4867f4`): `*out_a = 0`,
//!     `*out_b = 0xffffffff`, return `0x40` (`0x4867f0`), matching
//!     `rmapi::status::INVALID_STATE` (`NvStatus(0x40)`). Every exit writes
//!     `0xffff_ffff` to `out_b`, including the `0x40` exit.
//!
//! `[S]` nouveau `drivers/gpu/drm/nouveau/nvkm/engine/gr/gf100.c` lines 1112 and
//! 1141 (`gf100_gr_icmd`) and this repository's `gpu/gr_golden.rs` lines 26, 819
//! and 824 (`FE_BUNDLE_CONFIG`) cross-check that `0x400208` is the GR FE bundle
//! configuration register and that bit 31 (`0x8000_0000`) enables/broadcasts
//! bundle submission (`0` ends it). Neither nouveau nor `gr_golden.rs` decodes
//! bits 7:4: nouveau has no corresponding nibble table, so the `1 -> 2`,
//! `2 -> 1`, `4 -> 0` mapping and the `0x40` status come solely from 470 `[A]`.
//! Bit 31 is naturally masked off by `(>> 4) & 0xf` here.
//!
//! `[O]` No measured words: neither the NVS 510 (`reports/kepler-gk107-nvs510-*`)
//! nor GTX 675MX silicon reports/inventories in this tree record a readback with
//! non-zero `0x400208` bits 7:4, and this code has not run on hardware.
//!
//! Untested scope: real hardware values and semantic names of bits 7:4, how 470
//! callers treat `out_a`/`out_b` when status is `0x40`, runtime interaction of
//! bit-31 broadcast submission with bits 7:4, GR idle/wait coupling, multi-GPC
//! or concurrency behaviour, and runtime wiring (intentionally none here).
//! This is a pure value decoder: it never touches BAR0 or memory addresses, so
//! it deliberately does not call `readable_u32`; handling real BAR0 bus-error
//! words belongs to a future register-access caller at the MMIO boundary.

pub use crate::gpu::gr_golden::FE_BUNDLE_CONFIG;

/// Shift of the 4-bit mode nibble within `FE_BUNDLE_CONFIG` (`0x400208`).
pub const FE_BUNDLE_MODE_SHIFT: u32 = 4;
/// Mask of the 4-bit mode nibble after `FE_BUNDLE_MODE_SHIFT`.
pub const FE_BUNDLE_MODE_MASK: u32 = 0xf;
/// Status returned by `_nv024851rm` for nibbles 1, 2 and 4.
pub const BUNDLE_MODE_STATUS_OK: u32 = 0;
/// `NV_ERR_INVALID_STATE` (`0x40`), matching `rmapi::status::INVALID_STATE`.
pub const BUNDLE_MODE_INVALID_STATE: u32 = 0x40;
/// `out_b` value written by `_nv024851rm` on every path, including `0x40`.
pub const BUNDLE_MODE_SENTINEL: u32 = u32::MAX;

/// Pure-value equivalent of the three outputs of 470 `_nv024851rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeBundleModeMapping {
    /// 470 `out_a` (`[rcx]`): 2 for nibble 1, 1 for nibble 2, 0 for nibble 4 or
    /// any other nibble.
    pub value: u32,
    /// 470 `out_b` (`[rdx]`): `0xffff_ffff` on every path, including status `0x40`.
    pub sentinel: u32,
    /// 470 return status: 0 for nibbles 1/2/4, otherwise `0x40` (`INVALID_STATE`).
    pub status: u32,
}

/// Decodes `(reg_word >> 4) & 0xf` exactly as 470 `_nv024851rm` does after its
/// single read of `FE_BUNDLE_CONFIG`. Every `u32` input has a defined result;
/// in particular `0xffff_ffff` selects nibble `0xf` and returns status `0x40`.
pub const fn decode_fe_bundle_mode(reg_word: u32) -> FeBundleModeMapping {
    let nibble = (reg_word >> FE_BUNDLE_MODE_SHIFT) & FE_BUNDLE_MODE_MASK;
    let (value, status) = match nibble {
        1 => (2, BUNDLE_MODE_STATUS_OK),
        2 => (1, BUNDLE_MODE_STATUS_OK),
        4 => (0, BUNDLE_MODE_STATUS_OK),
        _ => (0, BUNDLE_MODE_INVALID_STATE),
    };
    FeBundleModeMapping {
        value,
        sentinel: BUNDLE_MODE_SENTINEL,
        status,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected(value: u32, status: u32) -> FeBundleModeMapping {
        FeBundleModeMapping {
            value,
            sentinel: BUNDLE_MODE_SENTINEL,
            status,
        }
    }

    #[test]
    fn nibble_1_maps_to_value_2() {
        assert_eq!(decode_fe_bundle_mode(0x0000_0010), expected(2, 0));
    }

    #[test]
    fn nibble_2_maps_to_value_1() {
        assert_eq!(decode_fe_bundle_mode(0x0000_0020), expected(1, 0));
    }

    #[test]
    fn nibble_4_maps_to_value_0_with_ok_status() {
        assert_eq!(decode_fe_bundle_mode(0x0000_0040), expected(0, 0));
    }

    #[test]
    fn all_sixteen_nibbles_and_default_representatives() {
        assert_eq!(
            BUNDLE_MODE_INVALID_STATE,
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(FE_BUNDLE_CONFIG, 0x40_0208);
        for nibble in 0..16u32 {
            let got = decode_fe_bundle_mode(nibble << FE_BUNDLE_MODE_SHIFT);
            match nibble {
                1 => assert_eq!(got, expected(2, 0), "nibble {nibble}"),
                2 => assert_eq!(got, expected(1, 0), "nibble {nibble}"),
                4 => assert_eq!(got, expected(0, 0), "nibble {nibble}"),
                _ => assert_eq!(got, expected(0, 0x40), "nibble {nibble}"),
            }
        }
        for word in [0x00, 0x30, 0x50, 0xf0] {
            assert_eq!(
                decode_fe_bundle_mode(word),
                FeBundleModeMapping {
                    value: 0,
                    sentinel: 0xffff_ffff,
                    status: 0x40,
                },
                "word {word:#x}"
            );
        }
    }

    #[test]
    fn bit_31_and_unrelated_bits_are_ignored() {
        assert_eq!(
            decode_fe_bundle_mode(0x8000_0010),
            decode_fe_bundle_mode(0x10)
        );
        assert_eq!(
            decode_fe_bundle_mode(0xffff_ff10),
            decode_fe_bundle_mode(0x10)
        );
        assert_eq!(
            decode_fe_bundle_mode(0x7fff_ff20),
            decode_fe_bundle_mode(0x20)
        );
    }

    #[test]
    fn all_ones_word_decodes_by_bits_without_readable_filter() {
        // Pure-bit semantics only: a real BAR0 bus-error word is handled by a
        // future register caller at the MMIO boundary, not by this decoder.
        assert_eq!(
            decode_fe_bundle_mode(u32::MAX),
            expected(0, BUNDLE_MODE_INVALID_STATE)
        );
    }
}
