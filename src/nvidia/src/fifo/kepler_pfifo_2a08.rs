//! Kepler GK10x PFIFO `0x2a08` bit 31 clear: pure value encoding only.
//!
//! Only builds values; nothing calls it yet / no register access changed.
//! The hardware name and bit-31 meaning of `0x2a08` are not established here, so
//! the module, constants and functions are named by register offset only.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv020184rm` (`st_value = 0x3c9490`, size 57 bytes, `[0x3c9490, 0x3c94c9)`)
//!   is installed by `_nv003105rm` into HAL slot `+0xbc0` (`[r11+0xbc0]`, store at
//!   `0x898aa6`, `R_X86_64_32S _nv020184rm` relocation at `0x898aad`). The store
//!   sits on the Kepler family path: `dx = word [rbx+0x10] >> 5` is nonzero-tested
//!   (`0x898a84`–`0x898a8b`), then `edx = 1 << chip_bit` (`0x898a91`–`0x898a98`) is
//!   tested against `0xfb8000` at `0x898a9a`; `je 0x89ac18` (`0x898aa0`) branches
//!   away when the mask does not match, so falling through to `0x898aa6` selects
//!   this function for Kepler chips, not another generation sharing slot `+0xbc0`.
//! - `_nv020184rm` has 17 instructions, no branches and no indirect calls:
//!   `rbx = rdi + 0x2910` (MMIO helper sub-object, `0x3c9491`); `ecx = 0x2a08`,
//!   `esi = 0`, `edx = 0`, `r8d = 0`, `call _nv035988rm` at `0x3c94a7`
//!   (reloc `0x3c94a8: R_X86_64_PC32 _nv035988rm-0x4`, the MMIO read helper whose
//!   `ecx` register offset is read into `eax`); then `and eax, 0x7fffffff` at
//!   `0x3c94af`, which clears bit 31 (`0x8000_0000`) only and keeps bits 30:0.
//!   It then moves the result to `r8d` (`0x3c94b8`), reloads `ecx = 0x2a08`
//!   (`0x3c94bb`) and tail-jumps at `0x3c94c4` to `_nv035993rm` (reloc `0x3c94c5:
//!   R_X86_64_PC32 _nv035993rm-0x4`, the MMIO write helper that writes `r8d` to
//!   offset `ecx`). The function's own `eax` return value is therefore whatever
//!   `_nv035993rm` returns, not an independent status code.
//! - `_nv020184rm` does not call `readable_u32` and never rejects `0xffff_ffff` or
//!   `0xbad*` read-back words: it masks whatever word was read and writes it back.
//!   A cross-check of `0x2a08` immediates in `.text` shows this is the only MMIO
//!   register use of `0x2a08` in 470 (other byte hits such as `[rbx+0x2a08]` in
//!   `_nv014078rm` are C struct field offsets).
//!
//! `[S]` Source comparison with Linux nouveau (`drivers/gpu/drm/nouveau/nvkm/engine/fifo/`):
//! nouveau has no read or write of `0x2a08` (checked by enumerating the directory's
//! `.c`/`.h` files and GitHub code search). The nearby accesses in `gk104.c` are to
//! different registers: `0x002a00` (read as a runlist mask and written with
//! `BIT(runl->id)`; also written with `0x10000000` in `gf100.c`) and `0x002a04`
//! (`nvkm_mask(..., 0x002a04, 0xbfffffff, 0xbfffffff)`). Because `0x2a00`/`0x2a04`
//! are not `0x2a08`, they are background context only and cannot be used to infer
//! `0x2a08` bit semantics; the exact mask and write offset here come solely from `[A]`.
//!
//! `[O]` Observed hardware behavior: none recorded here. No observed read/write
//! word for `0x2a08` was found in existing NVS 510 (GK107) or GTX 675MX (GK104M)
//! reports/captures, and this code has not been run on hardware.
//!
//! `readable_u32` policy: this encoder takes `reg_word` as an already-read BAR0 word
//! and faithfully reproduces 470's `& 0x7fff_ffff` for every `u32` (infallible, no
//! `Option`). Whether to reject PRI/bus-lost patterns (`0xffff_ffff` or `0xbad*`)
//! is left to a future runtime caller and is deliberately not hidden in this layer.
//!
//! Untested scope (intentionally out of scope for this pure-value slice):
//! - hardware meaning and side effects of clearing `0x2a08` bit 31;
//! - when 470 callers invoke HAL slot `+0xbc0` (PFIFO reset/enable/fault phase);
//! - ordering constraints with `0x2a00`, `0x2a04` or `0x2a0c`;
//! - concurrent IRQ interactions and multi-PBDMA / multi-GPC behavior;
//! - runtime integration (no caller exists yet, by design).

use crate::gpu::legacy_hal::MmioOp;

/// BAR0 PFIFO register offset touched by `_nv020184rm` (offset-named; official name unknown).
pub const PFIFO_REG_2A08: u32 = 0x2a08;

/// Mask applied to the read-back word: `!0x8000_0000`, clearing bit 31 and keeping bits 30:0.
pub const PFIFO_2A08_CLEAR_MASK: u32 = 0x7fff_ffff;

/// Applies `_nv020184rm`'s `and eax, 0x7fffffff` to `reg_word` (the word 470 reads from `0x2a08`).
///
/// Infallible and unfiltered by `readable_u32`: `0xffff_ffff` yields `0x7fff_ffff`, matching 470.
pub const fn clear_pfifo_2a08_bit31_word(reg_word: u32) -> u32 {
    reg_word & PFIFO_2A08_CLEAR_MASK
}

/// Builds the read-modify-write writeback of `_nv020184rm` as an offline `MmioOp`.
///
/// `reg_word` is the value 470's `_nv035988rm` read from `0x2a08` (same read-back argument
/// convention as `kepler_channel::set_runlist`); 470 writes `reg_word & 0x7fff_ffff` back
/// to `0x2a08` through `_nv035993rm`. Only builds the `MmioOp`; nothing executes it here.
pub const fn clear_pfifo_2a08_bit31_op(reg_word: u32) -> MmioOp {
    MmioOp::Write32 {
        reg: PFIFO_REG_2A08,
        val: clear_pfifo_2a08_bit31_word(reg_word),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(val: u32) -> MmioOp {
        MmioOp::Write32 { reg: 0x2a08, val }
    }

    #[test]
    fn all_ones_clears_bit31_without_readable_u32_rejection() {
        assert_eq!(clear_pfifo_2a08_bit31_word(0xffff_ffff), 0x7fff_ffff);
        assert_eq!(clear_pfifo_2a08_bit31_op(0xffff_ffff), write(0x7fff_ffff));
    }

    #[test]
    fn only_bit31_set_becomes_zero() {
        assert_eq!(clear_pfifo_2a08_bit31_word(0x8000_0000), 0);
        assert_eq!(clear_pfifo_2a08_bit31_op(0x8000_0000), write(0));
    }

    #[test]
    fn bit31_already_clear_leaves_word_unchanged() {
        assert_eq!(clear_pfifo_2a08_bit31_op(0x7fff_ffff), write(0x7fff_ffff));
        assert_eq!(clear_pfifo_2a08_bit31_op(0), write(0));
    }

    #[test]
    fn preserves_low_31_bits_for_mixed_patterns() {
        for (input, expected) in [
            (0xdead_beef, 0x5ead_beef),
            (0x1234_5678, 0x1234_5678),
            (0xa000_0001, 0x2000_0001),
        ] {
            assert_eq!(clear_pfifo_2a08_bit31_word(input), expected);
            assert_eq!(clear_pfifo_2a08_bit31_op(input), write(expected));
        }
    }

    #[test]
    fn bad_pattern_like_word_is_masked_not_filtered() {
        assert_eq!(clear_pfifo_2a08_bit31_word(0xbadf_0100), 0x3adf_0100);
        assert_eq!(clear_pfifo_2a08_bit31_op(0xbadf_0100), write(0x3adf_0100));
    }

    #[test]
    fn clear_is_idempotent_and_clears_bit31() {
        let seeds = [
            0x0000_0000,
            0x8000_0000,
            0xffff_ffff,
            0x7fff_ffff,
            0xdead_beef,
            0xbadf_0100,
            0x0123_4567,
            0x89ab_cdef,
            0x5555_5555,
            0xaaaa_aaaa,
            0x8000_0001,
            0x7fff_fffe,
            0xf0f0_f0f0,
            0x0f0f_0f0f,
            0x1357_9bdf,
            0x2468_ace0,
        ];
        for w in seeds {
            let once = clear_pfifo_2a08_bit31_word(w);
            assert_eq!(clear_pfifo_2a08_bit31_word(once), once);
            assert_eq!(once & 0x8000_0000, 0);
        }
    }

    #[test]
    fn op_is_const_evaluable() {
        const PINNED: MmioOp = clear_pfifo_2a08_bit31_op(0xdead_beef);
        assert_eq!(PINNED, write(0x5ead_beef));
    }
}
