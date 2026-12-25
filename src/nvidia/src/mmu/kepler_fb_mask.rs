//! Kepler GK10x PTOP FB mask pure-value decode from `0x22548` and `0x22438`.
//!
//! Pure value decoder only: nothing calls it yet and no register access is
//! changed. It does not touch VRAM sizing, `adapter_start` or Kepler `-EOPNOTSUPP`.
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! SHA-256 `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`),
//! checked with Craft Anything `native_function_study` on `_nv030457rm` (the
//! built-in lifter truncates at the first relocatable `call`, so full-body
//! `objdump -dr -M intel` and `readelf -sW` were authoritative):
//! - Target `_nv030457rm` (`st_value = 0x346ae0`, 88 B, `[0x346ae0, 0x346b38)`).
//!   Installer `_nv003076rm` (`st_value = 0x87b790`, 14352 B) stores its address
//!   into HAL slot `+0xa88` at `0x87e54d: mov QWORD PTR [rdi+0xa88], 0x0`
//!   (relocation `0x87e554: R_X86_64_32S _nv030457rm`).
//! - Kepler attribution of slot `+0xa88`: `0x87e533` is alignment NOP after the
//!   unconditional `jmp 0x87e2ae` at `0x87e52e`, so block label `0x87e538` has a
//!   single jump predecessor, `0x87d7b6: je 0x87e538`. Its condition at
//!   `0x87d7b3: test cx, cx` tests `cx = w10 >> 5` (`w10 = *(u16 *)(desc+0x10)`,
//!   loaded at `0x87d7a9` or `0x87e1a0` with `shr cx, 5` at `0x87d7af`/`0x87e1a6`),
//!   so the branch requires `w10 >> 5 == 0`. `0x87e541` itself has one extra
//!   direct predecessor, `0x87e1c7: je 0x87e541`, where `edx` was just computed
//!   as `1 << (w10 & 31)` (`0x87e1bd..0x87e1bf`) after checking `w10 >> 5 == 0`
//!   at `0x87e1b4`. Both entries pass `0x87e538..0x87e53f` (`edx = 1 << w10`, or
//!   already in `edx`) into `0x87e541: test edx, 0xfb8000` and
//!   `0x87e547: je 0x87d211`. Thus the slot is installed only for Kepler bits
//!   `{15,16,17,19,20,21,22,23}` (`0x00fb_8000`, matching `kepler_tlb`/`kepler_ltc`).
//! - Exact instruction sequence (`r13 = rdi + 0x2910` MMIO sub-object,
//!   `r12 = rdx` = `out` pointer at `0x346aec`):
//!   1. `0x346af5: mov ecx, 0x22548` -> `0x346afe: call _nv035988rm`
//!      (reloc `0x346aff`), read word saved in `ebx` (`0x346b12: mov ebx, eax`).
//!   2. `0x346b03: mov ecx, 0x22438` -> `0x346b14: call _nv035988rm`
//!      (reloc `0x346b15`); `0x346b19: mov edx, 1`, `0x346b1e: mov ecx, eax`
//!      puts low byte of the `0x22438` read into `cl`.
//!   3. `0x346b20: movzx ebx, bx` zero-extends `override_word & 0xffff` first.
//!   4. `0x346b23: shl edx, cl` shifts `1` by `cl & 0x1f` (x86 32-bit shift).
//!   5. `0x346b25: not ebx` inverts all 32 bits, so bits `31:16` become `1`.
//!   6. `0x346b29: sub edx, 1` forms `span = (1u32 << (count_word & 0x1f)) - 1`
//!      (in `0..=0x7fff_ffff`, never underflows).
//!   7. `0x346b2c: and ebx, edx`, `0x346b2e: mov [r12], ebx`; returns `eax = 0`
//!      (`0x346b27: xor eax, eax`, `NV_OK`).
//! - 470 checks neither `out` nor `readable_u32` on either read word: `0xffff_ffff`
//!   or `0xbad*` words feed straight into this mask math. This pure `u32 -> u32`
//!   decoder keeps that exact bit behaviour; BAR0 error-word filtering belongs
//!   to a future register-reading caller. `count_word & 0x1f` also keeps the
//!   shift below 32 so kernel `overflow-checks` can never trap.

use super::vram::KEPLER_NUM_FBPS;

/// First register read by `_nv030457rm` (`0x22548`, PTOP FB mask/override word).
/// Distinct from nouveau's `0x22554` FBPA mask register; see `[S]` above.
pub const PTOP_FB_OVERRIDE_WORD_REG: u32 = 0x2_2548;

/// Second register read by `_nv030457rm` (`0x22438`, FBP count; nouveau `parts`).
/// Reuses the existing `0x22438` constant in `mmu::vram` (AGENTS.md §4).
pub const PTOP_FBP_COUNT_REG: u32 = KEPLER_NUM_FBPS;

/// Decode the active FB mask exactly as 470 `_nv030457rm` computes `*out`.
///
/// Infallible (`NV_OK` for every `u32` pair): `override_word` is truncated to
/// its low 16 bits, inverted in 32 bits, and masked by `(1 << (count & 31)) - 1`.
pub const fn decode_fb_mask(override_word: u32, count_word: u32) -> u32 {
    let low16 = override_word & 0xffff;
    let span = (1u32 << (count_word & 0x1f)) - 1;
    !low16 & span
}

// `[S]` nouveau cross-check and differences:
// - `drivers/gpu/drm/nouveau/nvkm/subdev/fb/ramgk104.c` lines 1548-1549:
//     ram->parts = nvkm_rd32(device, 0x022438);
//     ram->pmask = nvkm_rd32(device, 0x022554);
//   and `ramgf100.c` lines 112-113 read `0x022438` as `part` and `0x022554` as
//   `mask`. So `0x22438` as FBP/part count agrees between nouveau and 470.
// - Differences: nouveau's partition/FBPA mask comes from `0x022554` (`pmask`,
//   bit set = disabled), whereas 470 `_nv030457rm` reads `0x22548`. `0x22548` has
//   no direct reader in nouveau `nvkm/` (`gh search code 0x22548 --repo
//   torvalds/linux` returned no hits). Nouveau never computes `~low16 & span`.
//   We therefore keep a neutral name (`PTOP_FB_OVERRIDE_WORD_REG` /
//   `override_word`) and do not borrow `0x22554`'s semantics for `0x22548`.
//
// `[O]` Measured input words (decoder not run on hardware):
// - `reports/kepler-gk107-nvs510-inventory.json` records a read-only hardware
//   inventory on NVS 510 (PCI `10de:0ffd`, subsystem `103c:0967`):
//   `topology["0x22438_num_fbps"] = "0x00000002"` (2 FBPs), and
//   `topology["0x22540_to_0x2255c"]` holds 8 words for `0x22540, 0x22544,
//   0x22548, ...`, all `"0x00000000"`, so index 2 (`0x22548`) read `0x00000000`.
// - Feeding those measured register words into the formula yields `0x3` (`0b11`,
//   both FBP bits set). That expected output on real input words is pinned below;
//   this decoder code itself has not been executed on silicon.
//
// Untested scope:
// - Hardware division of labour between `0x22548` and adjacent `0x22554`; silicon
//   meaning of non-zero override patterns; real hardware behaviour for `count`
//   above 16 (preserving 32-bit `not` high bits matches 470's instructions, but
//   expected chip counts in that range are unmeasured); GTX 675MX (GK104M) or
//   other GK10x differences; runtime integration (no callers by design).

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvs510_observed_input_words() {
        // `0x22548` is index 2 of `0x22540_to_0x2255c` (0x22540 + 2*4).
        assert_eq!(PTOP_FB_OVERRIDE_WORD_REG, 0x22548);
        assert_eq!(PTOP_FBP_COUNT_REG, 0x22438);
        assert_eq!(decode_fb_mask(0x0000_0000, 0x0000_0002), 0x0000_0003);
    }

    #[test]
    fn inverts_selected_low_bits() {
        assert_eq!(decode_fb_mask(0x0000_0005, 4), 0x0000_000a);
        assert_eq!(decode_fb_mask(0x000f, 4), 0);
    }

    #[test]
    fn zero_extends_16_bits_before_32_bit_not() {
        // !0x5678 = 0xffff_a987, span = 0x000f_ffff -> 0x000f_a987.
        assert_eq!(decode_fb_mask(0x1234_5678, 20), 0x000f_a987);
    }

    #[test]
    fn override_high_16_bits_dropped_by_movzx() {
        assert_eq!(decode_fb_mask(0xabcd_0005, 20), 0x000f_fffa);
        assert_eq!(
            decode_fb_mask(0xabcd_0005, 20),
            decode_fb_mask(0x0000_0005, 20)
        );
    }

    #[test]
    fn x86_shift_count_masked_without_overflow() {
        assert_eq!(decode_fb_mask(0xffff_ffff, 0), 0);
        assert_eq!(decode_fb_mask(0, 32), 0);
        assert_eq!(decode_fb_mask(0, 33), 1);
        assert_eq!(decode_fb_mask(0, 63), 0x7fff_ffff);
        assert_eq!(decode_fb_mask(0, u32::MAX), 0x7fff_ffff);
    }

    #[test]
    fn count_high_bits_are_ignored() {
        assert_eq!(
            decode_fb_mask(0x0055, 0x8000_0004),
            decode_fb_mask(0x0055, 4)
        );
    }

    #[test]
    fn span_never_sets_bit_31() {
        for shift in 0..32u32 {
            let mask = decode_fb_mask(0, shift);
            assert_eq!(mask, (1u32 << shift) - 1);
            assert_eq!(mask & 0x8000_0000, 0);
        }
    }

    #[test]
    fn const_context_evaluation() {
        const NVS510: u32 = decode_fb_mask(0, 2);
        assert_eq!(NVS510, 3);
    }
}
