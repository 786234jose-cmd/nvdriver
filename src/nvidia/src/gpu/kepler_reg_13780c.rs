//! Kepler register `0x13780c` low-3-bit flag to bit-6 word: pure value decoding only.
//!
//! Only decodes an already-read `u32` word; nothing calls this module at runtime yet and
//! it performs no register access (no MMIO read or write). The hardware name and flag
//! meaning of `0x13780c` and the returned `0x40` bit are not established here, so the
//! module, constant and function are named by register offset only.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv015341rm` (`st_value = 0x195830`, 44 bytes, `[0x195830, 0x19585c)`) is installed
//!   by `_nv003047rm` into HAL slot `+0xd90` (`[r11+0xd90]`, store at `0x794ed5`,
//!   `R_X86_64_32S _nv015341rm` relocation at `0x794edc`). The store sits on a branch
//!   requiring `word [rbx+0x10] >> 5 == 1` (`0x794eac` load, `0x794eb2` shift by 5,
//!   `0x794eb6` compare with 1, `0x794eba` `jne 0x795d15`): `edx = 1 << chip_bit`
//!   (`0x794ec0`–`0x794ec7`) is tested against `0x23e00000` at `0x794ec9` (`je 0x795ef8`
//!   at `0x794ecf`). `0x23e00000` has bits `{21, 22, 23, 24, 25, 29}` set; its intersection
//!   with the Kepler family mask `0xfb8000` (bits `{15, 16, 17, 19, 20, 21, 22, 23}`) is
//!   `{21, 22, 23}`, while bits `{24, 25, 29}` are non-Kepler mask bits. Thus this branch
//!   is shared by bits 21/22/23 of the Kepler mask and non-Kepler bits — neither a
//!   universal Kepler decode nor a GK104-specific one.
//! - `_nv015341rm` has no branches, loops, indirect calls, MMIO writes or struct field
//!   writes: `rdi += 0x2910` at `0x195834` (HAL MMIO helper sub-object), `ecx = 0x13780c`
//!   at `0x195842` with `esi = edx = r8d = 0`, and `call _nv035988rm` at `0x195847`
//!   (reloc `0x195848: R_X86_64_PC32 _nv035988rm-0x4`) reads `0x13780c` once into `eax`
//!   (value `v`). It then executes `test al, 0x7` at `0x19584c` (testing `v` bits 0–2),
//!   `setne al` at `0x19584e` (`al = (v & 7 != 0) ? 1 : 0`), `movzx eax, al` at `0x195855`
//!   (zero-extends to `0` or `1`, clearing all upper bits), `shl eax, 0x6` at `0x195858`
//!   (`eax` becomes `0` or `0x40`), and returns at `0x19585b`. The return value is the
//!   pure `u32` in `eax`; there is no `readable_u32` call, so `0xffff_ffff` and `0xbad*`
//!   words are not filtered.
//!
//! `[S]` Source comparison and scope boundary: GitHub Linux-wide code searches for
//! `13780c repo:torvalds/linux` and `0x13780 repo:torvalds/linux` both return 0 hits, so
//! nouveau has no literal `0x13780c` or `0x13780x` page-offset access for cross-reference.
//! Repository searches for `13780c` and `015341` likewise have 0 hits. There is no value
//! conflict and no nouveau bit definition to compare against; low-3-bit and `0x40`
//! semantics come entirely from 470 `[A]` above.
//!
//! `[O]` Observed hardware behavior: none. This code has not been run on hardware and
//! does not claim observed values for `0x13780c` or `0x40`.
//!
//! `readable_u32` policy: this pure-value decoder deliberately performs no bus-error
//! filtering. It reproduces 470's exact `test`/`setne`/`movzx`/`shl` result for all `u32`
//! inputs (returning only `0` or `0x40`), leaving any caller-side policy to a future caller.
//!
//! Untested scope (intentionally out of scope for this pure-value slice):
//! - official hardware meaning of register `0x13780c` and of the returned `0x40` flag;
//! - what runtime callers of HAL slot `+0xd90` do with the returned `0x40` value;
//! - runtime wiring (no caller exists yet, by design; no MMIO is executed here).

/// Offset-named 470 register read by `_nv015341rm` (semantic field name not established).
#[allow(clippy::unusual_byte_groupings)] // Keep the register offset grouped as 0x1378_0c.
pub const REG_13780C: u32 = 0x1378_0c;

/// 470 `_nv015341rm`: `(reg_word & 7) != 0` yields `0x40` (bit 6), otherwise `0`.
///
/// Faithful for all `u32` inputs including `0xffff_ffff` and `0xbad*` words: 470 calls
/// `test al, 7; setne al; movzx eax, al; shl eax, 6` with no `readable_u32` filter.
pub const fn kepler_13780c_flag_word(reg_word: u32) -> u32 {
    if reg_word & 0x7 != 0 {
        0x40
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEEDS: [u32; 10] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_0007,
        0x0000_0008,
        0x0000_0040,
        0x0000_0048,
        0xffff_ffff,
        0xbad0_0000,
        0x1234_5678,
        0xdead_beef,
    ];

    #[test]
    fn exact_470_vectors() {
        let vectors = [
            (0x0000_0000, 0x0000_0000),
            (0x0000_0001, 0x0000_0040),
            (0x0000_0007, 0x0000_0040),
            (0x0000_0008, 0x0000_0000),
            (0x0000_0040, 0x0000_0000),
            (0x0000_0048, 0x0000_0000),
            (0xffff_ffff, 0x0000_0040),
            (0xbad0_0000, 0x0000_0000),
            (0x1234_5678, 0x0000_0000),
            (0xdead_beef, 0x0000_0040),
        ];
        for (reg_word, expected) in vectors {
            assert_eq!(kepler_13780c_flag_word(reg_word), expected);
        }
    }

    #[test]
    fn return_value_is_always_zero_or_bit6() {
        for seed in SEEDS {
            for w in [seed, seed ^ 0x8000_0000, seed | 0xffff_fff8, seed & !0x40] {
                let r = kepler_13780c_flag_word(w);
                assert!(r == 0 || r == 0x40);
            }
        }
    }

    #[test]
    fn depends_only_on_low_three_bits() {
        let perturbations = [
            0x0000_0000,
            0x0000_0008,
            0x0000_0040,
            0x0000_0078,
            0x1234_5678,
            0x8000_0000,
            0xffff_fff8,
            0xdead_beef & !0x7,
        ];
        for seed in SEEDS {
            let base = kepler_13780c_flag_word(seed & 7);
            assert_eq!(kepler_13780c_flag_word(seed), base);
            for perturbation in perturbations {
                let w = (seed & 7) | (perturbation & !0x7);
                assert_eq!(kepler_13780c_flag_word(w), base);
            }
        }
    }

    #[test]
    fn const_evaluable_and_unfiltered() {
        const PINNED: u32 = kepler_13780c_flag_word(0xbad0_0001);
        assert_eq!(PINNED, 0x40);
    }
}
