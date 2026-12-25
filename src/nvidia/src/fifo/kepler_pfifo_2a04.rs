//! Kepler PFIFO `0x2a04` low-30-bit set (`v | 0x3fff_ffff`): pure value encoding only.
//!
//! Only builds values; nothing calls it yet / no register access changed.
//! The official hardware name and exact bit-field meaning of `0x2a04` are not
//! asserted here, so the module, constants and functions are named by register
//! offset only.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv020177rm` (`st_value = 0x3d2830`, size 57 bytes, `[0x3d2830, 0x3d2869)`)
//!   is installed by `_nv003105rm` (`st_value = 0x897810`) into HAL slot `+0xe00`
//!   (`[r11+0xe00]` store of `0` at `0x899e9c`, `R_X86_64_32S _nv020177rm`
//!   relocation at `0x899ea3`). The store sits on a shared fallthrough path:
//!   `eax = movzx word [rbx+0x10]` (`0x899e74`), `dx` shr `0x5` (`0x899e7a`) and
//!   `test dx, dx; jne 0x89c54c` (`0x899e7e`–`0x899e81`) branch away when `dx != 0`,
//!   then `edx = 1 << chip_bit` (`0x899e87`–`0x899e8e`) is tested against
//!   `0x1ffb8000` at `0x899e90` with `je 0x89bd88` at `0x899e96` branching away
//!   when the mask is zero. Mask `0x1ffb8000` has bits `{15,16,17,19,20,21,22,23,
//!   24,25,26,27,28}` set: it contains all of the Kepler family mask `0xfb8000`
//!   bits `{15,16,17,19,20,21,22,23}` plus bits 24–28 (Maxwell and others), so
//!   this is a shared slot `+0xe00` implementation, not GK104-specific. Other
//!   chip branches install different functions into `+0xe00` (e.g. `_nv020179rm`
//!   at `0x89c571`, `_nv020178rm` at `0x89ce66`).
//! - `_nv020177rm` has no branches and no indirect calls:
//!   `rbx = rdi + 0x2910` (MMIO helper sub-object, `0x3d2831`); `ecx = 0x2a04`
//!   (`0x3d283b`), `esi = 0`, `edx = 0`, `r8d = 0`, `call` at `0x3d2847`
//!   (reloc `0x3d2848: R_X86_64_PC32 _nv035988rm-0x4`, the MMIO read helper whose
//!   `ecx` register offset is read into `eax`); then `or eax, 0x3fffffff` at
//!   `0x3d284f`, which sets bits 29:0 to all ones and preserves bits 31:30 exactly
//!   as read. It then moves the result to `r8d` (`0x3d2858`), reloads
//!   `ecx = 0x2a04` (`0x3d285b`) and tail-jumps at `0x3d2864` to `_nv035993rm`
//!   (reloc `0x3d2865: R_X86_64_PC32 _nv035993rm-0x4`, the MMIO write helper that
//!   writes `r8d` to offset `ecx`). The function's own `eax` return value is
//!   therefore whatever `_nv035993rm` returns, not an independent status code.
//! - `_nv020177rm` does not call `readable_u32` and never rejects `0xffff_ffff` or
//!   `0xbad*` read-back words: it ORs whatever word was read and writes it back.
//!
//! `[S]` Source comparison (cross-reference only, values differ):
//! - Linux nouveau `drivers/gpu/drm/nouveau/nvkm/engine/fifo/gk104.c:746-750`
//!   (`gk104_fifo_init_pbdmas`) writes `0x000204` at line 749 and calls
//!   `nvkm_mask(device, 0x002a04, 0xbfffffff, 0xbfffffff)` at line 750;
//!   `gf100.c:887` has the same `nvkm_mask(device, 0x002a04, 0xbfffffff, 0xbfffffff)`.
//!   Nouveau uses its mask primitive `nvkm_mask` with literal `0xbfffffff`
//!   (bit 31 = 1, bit 30 = 0), whereas 470 performs a plain bitwise OR
//!   `v | 0x3fffffff` (bit 31 of the mask is 0, so bits 31:30 both come from the
//!   read-back word). Without assuming how `nvkm_mask` expands internally, the
//!   stated call-parameter/mask difference is at bit 31 (`0xbfffffff` vs
//!   `0x3fffffff`); exact behaviour here follows solely from 470 `[A]`.
//! - This repository's `fifo/init.rs` `initialize_timeouts` writes `0x2a04` with
//!   `(raw & 0xc000_0000) | 1_000_000` (different operation; untouched here), and
//!   `fifo/kepler_pfifo_2a08.rs` targets register `0x2a08` with `& 0x7fff_ffff`
//!   (different register and operation). `fifo/load.rs` has `RUNLIST_EVENTS`
//!   `0x2a00` and no `0x2a04` constant, so this module defines its own offset.
//!
//! `[O]` Observed hardware behavior: none recorded here. This code has not been
//! run on hardware and no observed `0x2a04` read/write value is claimed.
//!
//! `readable_u32` policy: this encoder takes `reg_word` as an already-read BAR0 word
//! and faithfully reproduces 470's `| 0x3fff_ffff` for every `u32` (infallible, no
//! `Option`, no `0xffff_ffff` or `0xbad*` filtering). Whether to reject PRI/bus-lost
//! patterns is left to a future runtime caller at the MMIO boundary and is
//! deliberately not hidden in this layer.
//!
//! Untested scope (intentionally out of scope for this pure-value slice):
//! - hardware bit semantics of `0x2a04` bits 29:0 and bits 31:30, and coupling
//!   with PBDMA timeout / masking behaviour;
//! - when 470 callers invoke HAL slot `+0xe00` and interactions with other chip
//!   branches sharing that slot;
//! - runtime integration (no caller exists yet, by design; executes no MMIO).

use crate::gpu::legacy_hal::MmioOp;

/// BAR0 PFIFO register offset touched by `_nv020177rm` (offset-named; official name not asserted).
pub const PFIFO_REG_2A04: u32 = 0x2a04;

/// Mask applied to the read-back word: sets bits 29:0 to 1 and preserves bits 31:30.
pub const PFIFO_2A04_SET_MASK: u32 = 0x3fff_ffff;

/// Applies `_nv020177rm`'s `or eax, 0x3fffffff` to `reg_word` (the word 470 reads from `0x2a04`).
///
/// Infallible and unfiltered by `readable_u32`: `0xffff_ffff` yields `0xffff_ffff`,
/// matching 470 (not nouveau's `0xbfffffff` mask constant).
pub const fn set_pfifo_2a04_low30_word(reg_word: u32) -> u32 {
    reg_word | PFIFO_2A04_SET_MASK
}

/// Builds the read-modify-write writeback of `_nv020177rm` as an offline `MmioOp`.
///
/// `reg_word` is the value 470's `_nv035988rm` read from `0x2a04`; 470 writes
/// `reg_word | 0x3fff_ffff` back to `0x2a04` through `_nv035993rm`. Only builds
/// the `MmioOp`; nothing executes it here.
pub const fn set_pfifo_2a04_low30_op(reg_word: u32) -> MmioOp {
    MmioOp::Write32 {
        reg: PFIFO_REG_2A04,
        val: set_pfifo_2a04_low30_word(reg_word),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(val: u32) -> MmioOp {
        MmioOp::Write32 { reg: 0x2a04, val }
    }

    #[test]
    fn truth_table_vectors_match_word_and_op() {
        let vectors = [
            // (reg_word, expected, meaning)
            (0x0000_0000, 0x3fff_ffff), // all zero -> low 30 ones, high 2 zero
            (0x0000_0001, 0x3fff_ffff), // low bit idempotent
            (0xc000_0000, 0xffff_ffff), // bits 31 and 30 both preserved as 1
            (0x4000_0000, 0x7fff_ffff), // only bit 30 preserved, bit 31 stays 0
            (0x8000_0000, 0xbfff_ffff), // only bit 31 preserved, bit 30 stays 0
            (0xffff_ffff, 0xffff_ffff), // all ones not filtered by readable_u32
            (0xbad0_0000, 0xbfff_ffff), // 0xbad* pattern not filtered
            (0x1234_5678, 0x3fff_ffff), // mixed low bits absorbed by mask
            (0x3fff_ffff, 0x3fff_ffff), // already-satisfied state is idempotent
        ];
        for (input, expected) in vectors {
            assert_eq!(set_pfifo_2a04_low30_word(input), expected);
            assert_eq!(set_pfifo_2a04_low30_op(input), write(expected));
        }
    }

    #[test]
    fn set_is_idempotent_sets_low30_and_preserves_high2() {
        let seeds = [
            0x0000_0000,
            0x0000_0001,
            0xc000_0000,
            0x4000_0000,
            0x8000_0000,
            0xffff_ffff,
            0xbad0_0000,
            0x1234_5678,
            0x3fff_ffff,
            0xdead_beef,
            0x5555_5555,
            0xaaaa_aaaa,
            0xf0f0_f0f0,
            0x0f0f_0f0f,
        ];
        for w in seeds {
            let once = set_pfifo_2a04_low30_word(w);
            assert_eq!(set_pfifo_2a04_low30_word(once), once);
            assert_eq!(once & 0x3fff_ffff, 0x3fff_ffff);
            assert_eq!(once & 0xc000_0000, w & 0xc000_0000);
        }
    }

    #[test]
    fn op_is_const_evaluable() {
        const PINNED: MmioOp = set_pfifo_2a04_low30_op(0x8000_0000);
        assert_eq!(
            PINNED,
            MmioOp::Write32 {
                reg: 0x2a04,
                val: 0xbfff_ffff
            }
        );
    }
}
