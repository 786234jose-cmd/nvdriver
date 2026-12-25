//! Three Kepler-family register 0/1 status-bit pure decoders (offline value slice only).
//!
//! Pure offline value decoding: this module has no runtime caller and performs
//! no MMIO itself; it neither reads nor writes any register and executes no
//! MMIO path. Each function takes an already-read BAR0 word (`reg_word`) and
//! returns `eax` normalized to exactly `0` or `1` (no residual high bits).
//! Official hardware names of the decoded bits are not established here, so
//! non-`PMC_ENABLE` constants and functions are named by BAR0 offset only.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, extracted
//! from `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! All three functions read BAR0 exactly once via `_nv035988rm` (`ecx` = BAR0
//! register offset, returns value in `eax`, with `r8d = edx = esi = 0` and
//! `rdi += 0x2910`), have no MMIO writes, no loops and no indirect calls, never
//! call `readable_u32`, and normalize `eax` to `0` or `1` before `ret`:
//! - `_nv040442rm` (ELF `st_value = 0x1e6080`, size 41 bytes, range
//!   `[0x1e6080, 0x1e60a9)`): `0x1e6084: add rdi, 0x2910`; `0x1e608e: mov ecx,
//!   0x101000`; `0x1e6097: call` (reloc `0x1e6098: R_X86_64_PC32
//!   _nv035988rm-0x4`) reads `0x101000` -> `v`; `0x1e609c: shr eax, 1` ->
//!   `0x1e60a2: xor eax, 1` -> `0x1e60a5: and eax, 1` -> `0x1e60a8: ret`.
//!   Exact formula `((v >> 1) ^ 1) & 1` (bit 1 inverted).
//!   Installed by `_nv003174rm` into HAL slot `+0x6f0`: `0x79f5ce: movzx eax,
//!   word [rsi+0x10]` -> `shr dx, 5` -> `0x79f5d8: test dx, dx` -> `0x79f5db: jne
//!   0x79f9dd` (this path has `dx == 0`) -> `0x79f5e1`–`0x79f5e8` compute `edx =
//!   1 << chip_bit` -> `0x79f5ea: test edx, 0xfb8000` -> `0x79f5f0: je 0x7a0500`
//!   -> fall-through `0x79f5f6: mov QWORD PTR [rdi+0x6f0], 0x0` (relocation at
//!   `0x79f5fd: R_X86_64_32S _nv040442rm`). Pure Kepler family mask `0xfb8000`
//!   has bits `{15,16,17,19,20,21,22,23}`.
//! - `_nv035116rm` (ELF `st_value = 0x6b2480`, size 39 bytes, range
//!   `[0x6b2480, 0x6b24a7)`): `0x6b2484: add rdi, 0x2910`; `0x6b248e: mov ecx,
//!   0x200`; `0x6b2497: call` (reloc `0x6b2498: R_X86_64_PC32 _nv035988rm-0x4`)
//!   reads `0x200` -> `v`; `0x6b249c: shr eax, 0xd` (shift right 13) ->
//!   `0x6b24a3: and eax, 1` -> `0x6b24a6: ret`. Exact formula `(v >> 13) & 1`
//!   (bit 13).
//!   Installed by `_nv003158rm` into HAL slot `+0x760`: `0x937cf4`–`0x937cfa`
//!   `dx = word [rsi+0x10] >> 5` -> `0x937cfe: test dx, dx` -> `0x937d01: jne
//!   0x93787b` (`dx == 0` path) -> `0x937d07`–`0x937d0e` `edx = 1 << chip_bit` ->
//!   `0x937d10: and edx, 0x1ffb8000` -> `0x937d16: je 0x937d36` -> fall-through
//!   `0x937d18: mov QWORD PTR [rdi+0x760], 0x0` (relocation at `0x937d1f:
//!   R_X86_64_32S _nv035116rm`). Mask `0x1ffb8000` has bits
//!   `{15,16,17,19,20,21,22,23,24,25,26,27,28}`: it fully contains Kepler
//!   `0xfb8000` plus bits 24–28, so this is a shared Kepler+Maxwell superset
//!   mask branch, not GK104-specific.
//! - `_nv015077rm` (ELF `st_value = 0x1949d0`, size 36 bytes, range
//!   `[0x1949d0, 0x1949f4)`): `0x1949d4: add rdi, 0x2910`; `0x1949de: mov ecx,
//!   0x137a00`; `0x1949e7: call` (reloc `0x1949e8: R_X86_64_PC32
//!   _nv035988rm-0x4`) reads `0x137a00` -> `v`; `0x1949f0: and eax, 1` ->
//!   `0x1949f3: ret`. Exact formula `v & 1` (bit 0).
//!   Installed by `_nv003047rm` into HAL slot `+0xd60`. Local direct guard fact:
//!   `0x795f80: mov edx, 1` -> `0x795f85: mov ecx, eax` -> `0x795f87: shl edx,
//!   cl` (`edx = 1 << chip_bit`) -> `0x795f89: test edx, 0x23ebe000` ->
//!   `0x795f8f: je 0x795fb0` (skip when mask is zero) -> fall-through
//!   `0x795f91: mov QWORD PTR [r11+0xd60], 0x0` (relocation at `0x795f98:
//!   R_X86_64_32S _nv015077rm`); upstream control flow has other jump merges,
//!   so no unique upstream path is claimed. Mask `0x23ebe000` has bits
//!   `{13,14,15,16,17,19,21,22,23,24,25,29}`; its intersection with Kepler
//!   `0xfb8000` is the 7 Kepler bits `{15,16,17,19,21,22,23}` (excluding bit 20),
//!   and it also contains non-Kepler bits `{13,14,24,25,29}`. It is therefore a
//!   branch shared by most Kepler bits with non-Kepler bits: neither universal
//!   across all Kepler chips nor GK104-specific.
//!
//! `[S]` nouveau and repository cross-reference (scope boundary):
//! - `0x101000`: nouveau `nouveau_reg.h:64` defines `NV_PEXTDEV_BOOT_0` as
//!   `0x00101000`; nouveau `nvkm/subdev/bios/ramcfg.c:32` `nvbios_ramcfg_strap`
//!   extracts `(rd32(0x101000) & 0x3c) >> 2` (bits 5:2 RAMCFG strap). In this
//!   repository `gm107_clock.rs` uses `0x40` / `0x0040_0000` (crystal bit) and
//!   `clock_level.rs:454` uses `boot & 64` (bit 6). Inverted bit 1 covers a
//!   different strap field not implemented by the repository or those nouveau
//!   lines; there is no value conflict. The constant is named by offset and no
//!   official strap bit name is invented.
//! - `0x200`: nouveau's `NV_PMC_ENABLE` region; nouveau
//!   `nvkm/engine/gr/gf100.c:1073` has `gr_enabled = nvkm_rd32(device, 0x200) &
//!   0x1000;` (bit 12 is GR enable), and repository `gr_init.rs:540` likewise
//!   uses `read(io, 0x200)? >> 12 & 1` (bit 12). This slice decodes the adjacent
//!   bit 13; the repository has no existing `0x200 >> 13` code and the specific
//!   engine name of bit 13 is not guessed. The existing constant
//!   `crate::gpu::gr_golden::PMC_ENABLE` (`gr_golden.rs:19`, value `0x200`) is
//!   reused and re-exported rather than redefined.
//! - `0x137a00`: GitHub Linux-wide code search `137a00 repo:torvalds/linux`
//!   returns `total_count = 0` under `drivers/gpu/drm/nouveau` (no literal
//!   `0x137a00` reference in nouveau), and `git grep -i 137a00` in this
//!   repository has 0 hits. Bit 0 meaning comes solely from `[A]`; the constant
//!   is named `REG_137A00` by its BAR0 offset.
//!
//! `readable_u32` policy: pure value decoding is infallible (`u32 -> u32`, no
//! `Option`) and does not filter `0xffff_ffff` or `0xbad*` bus-error words;
//! judging bus-error words is left to a future MMIO caller. None of these three
//! functions calls `readable_u32` in `[A]`, and no `readable_u32` wrapper is
//! added here. Current runtime callers: none (intentionally unwired offline
//! slice; no MMIO executed).
//!
//! `[O]` Observed hardware: none. None of these three functions has been
//! executed on hardware and no observed register readout is recorded here.

pub use crate::gpu::gr_golden::PMC_ENABLE;

/// BAR0 register offset `0x101000` read by `_nv040442rm` (offset-named; no strap bit name claimed).
pub const REG_101000: u32 = 0x0010_1000;

/// BAR0 register offset `0x137a00` read by `_nv015077rm` (offset-named; official name unknown).
pub const REG_137A00: u32 = 0x0013_7a00;

/// Decodes `_nv040442rm`'s inverted bit 1 of `0x101000`: `((reg_word >> 1) ^ 1) & 1`.
///
/// Infallible and unfiltered by `readable_u32`: `0xffff_ffff` yields `0` and `0` yields `1`.
pub const fn decode_101000_bit1_inv(reg_word: u32) -> u32 {
    ((reg_word >> 1) ^ 1) & 1
}

/// Decodes `_nv035116rm`'s bit 13 of `PMC_ENABLE` (`0x200`): `(reg_word >> 13) & 1`.
///
/// Infallible and unfiltered by `readable_u32`: `0xffff_ffff` yields `1` and bit 12 alone yields `0`.
pub const fn decode_pmc_enable_bit13(reg_word: u32) -> u32 {
    (reg_word >> 13) & 1
}

/// Decodes `_nv015077rm`'s bit 0 of `0x137a00`: `reg_word & 1`.
///
/// Infallible and unfiltered by `readable_u32`: `0xffff_ffff` yields `1` and `0xffff_fffe` yields `0`.
pub const fn decode_137a00_bit0(reg_word: u32) -> u32 {
    reg_word & 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_bar0_offsets() {
        assert_eq!(REG_101000, 0x0010_1000);
        assert_eq!(PMC_ENABLE, 0x200);
        assert_eq!(REG_137A00, 0x137a00);
    }

    #[test]
    fn decode_101000_bit1_inv_vectors() {
        for (reg_word, expected) in [
            (0x0000_0000, 0x0000_0001),
            (0x0000_0002, 0x0000_0000),
            (0x0000_0003, 0x0000_0000),
            (0xbad0_0002, 0x0000_0000),
            (0x0000_0004, 0x0000_0001),
            (0xffff_ffff, 0x0000_0000),
            (0xbad0_0000, 0x0000_0001),
        ] {
            assert_eq!(decode_101000_bit1_inv(reg_word), expected);
        }
    }

    #[test]
    fn decode_pmc_enable_bit13_vectors() {
        for (reg_word, expected) in [
            (0x0000_0000, 0x0000_0000),
            (0x0000_2000, 0x0000_0001),
            (0x0000_1000, 0x0000_0000),
            (0x0000_1fff, 0x0000_0000),
            (0xffff_ffff, 0x0000_0001),
            (0xffff_dfff, 0x0000_0000),
            (0xbad0_2000, 0x0000_0001),
        ] {
            assert_eq!(decode_pmc_enable_bit13(reg_word), expected);
        }
    }

    #[test]
    fn decode_137a00_bit0_vectors() {
        for (reg_word, expected) in [
            (0x0000_0000, 0x0000_0000),
            (0x0000_0001, 0x0000_0001),
            (0x0000_0002, 0x0000_0000),
            (0x0000_0003, 0x0000_0001),
            (0xffff_ffff, 0x0000_0001),
            (0xffff_fffe, 0x0000_0000),
            (0x1234_5679, 0x0000_0001),
            (0x1234_5678, 0x0000_0000),
        ] {
            assert_eq!(decode_137a00_bit0(reg_word), expected);
        }
    }

    #[test]
    fn low_byte_properties_match_formulas_and_ignore_other_bits() {
        for hi in [0u32, 0xffff_0000, 0xbad0_0000] {
            for low in 0u32..256 {
                let word = hi | low;
                let inv = decode_101000_bit1_inv(word);
                let bit13 = decode_pmc_enable_bit13(word);
                let bit0 = decode_137a00_bit0(word);
                assert!(inv <= 1);
                assert!(bit13 <= 1);
                assert!(bit0 <= 1);
                assert_eq!(inv, ((word >> 1) ^ 1) & 1);
                assert_eq!(bit13, (word >> 13) & 1);
                assert_eq!(bit0, word & 1);
                // Flipping every bit except the selected bit must not change the output.
                assert_eq!(inv, decode_101000_bit1_inv(word ^ !2));
                assert_eq!(bit13, decode_pmc_enable_bit13(word ^ !0x2000));
                assert_eq!(bit0, decode_137a00_bit0(word ^ !1));
            }
        }
    }
}
