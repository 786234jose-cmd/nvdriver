//! Offline value encoder for the gated scaled RMW writeback on `0x137da4`.
//!
//! Pure offline value encoding: this module has no runtime caller and performs
//! no MMIO itself; it only builds `MmioOp` records for a future caller to apply.
//! The `clk` part of the module name only notes that `0x137da4` sits near the
//! `0x137dxx` clock register window (background context); it does not claim an
//! official hardware name for `0x137da4`, so the register constant is named by
//! its BAR0 offset.
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! extracted from `NVIDIA-Linux-x86_64-470.256.02.run`
//! SHA-256 `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv015281rm` (ELF `st_value = 0x192870`, 110 bytes, range
//!   `[0x192870, 0x1928de)`). Entry arguments: `rdi` = GPU object pointer
//!   (`+0x2910` is the MMIO helper subobject), `edx` = third integer argument
//!   (`scale_arg`, saved to `ebx` at `0x192873: mov ebx, edx`); `rsi` is unused.
//!   1. Gate check: `0x192879: cmp BYTE PTR [rdi+0xaba], 0x0` ->
//!      `0x192880: jne 0x192890`. When `byte [gpu+0xaba] == 0`, the early-return
//!      path `0x192882..0x192889` unwinds the stack and executes `ret` without
//!      reading or writing any MMIO. Its residual `eax` is not a constant set by
//!      this function, so `None` models only the MMIO side effect (no write)
//!      and invents no early-return status code.
//!   2. Read `0x137da4`: `0x192890: lea r12, [rdi+0x2910]` and
//!      `0x19289a: mov ecx, 0x137da4` -> `0x1928a6: call _nv035988rm`
//!      (reloc `0x1928a7: R_X86_64_PC32 _nv035988rm-0x4`). The 32-bit word read
//!      into `eax` is `reg_word` (`w`); there is no `readable_u32` filter.
//!   3. Clear low 16 bits: `0x1928ab: xor ax, ax` zeroes the low 16 bits of
//!      `eax`, and `0x1928b7: mov r8d, eax` gives `r8d = w & 0xffff_0000`.
//!   4. Magic-number scale and `u16` truncation: `0x1928ae: mov edx, 0xd1b71759`,
//!      `0x1928ba: mov eax, ebx` (`eax = scale_arg`), `0x1928bf: mul edx`
//!      (unsigned 32x32->64 multiply into `EDX:EAX`; the product is `< 2^64`,
//!      so `(scale_arg as u64) * 0xd1b71759` does not overflow `u64`),
//!      `0x1928cc: shr edx, 0xd` (high 32 bits shifted right by 13, together
//!      `>> 45`), `0x1928d1: movzx edx, dx` (take low 16 bits, zero-extend).
//!      The exact integer formula `(((scale_arg as u64) * 0xd1b71759) >> 45)
//!      & 0xffff` matches these instructions and is equivalent to
//!      `(scale_arg / 10000) & 0xffff` for all `u32` `scale_arg` values (checked
//!      by boundary scans and bulk samples); the code keeps the exact
//!      multiply-shift form.
//!   5. Combine and write back: `0x1928d4: or r8d, edx` forms
//!      `out = (w & 0xffff_0000) | (scaled_u16 as u32)`. `0x1928c4: mov ecx,
//!      0x137da4` reloads the register offset and `0x1928d9: jmp` tail-calls
//!      `_nv035993rm` (reloc `0x1928da: R_X86_64_PC32 _nv035993rm-0x4`) to write
//!      `out` to `0x137da4`.
//! - HAL installation site `_nv003047rm` (`st_value = 0x793c70`), HAL slot
//!   `+0xc98` (`[r11+0xc98]`): `0x797488: mov QWORD PTR [r11+0xc98], 0x0` with
//!   relocation `0x79748f: R_X86_64_32S _nv015281rm` (the imm32 sits 7 bytes
//!   into the store instruction). Reached via `0x795450: mov edx, 1` ->
//!   `0x795455: mov ecx, eax` -> `0x795457: shl edx, cl` (`edx = 1 << chip_bit`)
//!   -> `0x795459: test dl, 0x3f` -> `0x79545c: je 0x797480` (low 6 bits clear
//!   jumps to `0x797480`) -> `0x797480: and edx, 0x23ebe400` ->
//!   `0x797486: je 0x7974c8` (zero intersection skips this installation) ->
//!   fall-through `0x797488` stores `_nv015281rm`.
//! - Mask attribution (no overclaim): `0x23ebe400` has bits `{10, 13, 14, 15,
//!   16, 17, 19, 21, 22, 23, 24, 25, 29}` set. Its intersection with the Kepler
//!   family mask `0xfb8000` (bits `{15, 16, 17, 19, 20, 21, 22, 23}`) is the
//!   7 Kepler bits `{15, 16, 17, 19, 21, 22, 23}` (bit 20 is not included), and
//!   it also contains non-Kepler bits `{10, 13, 14, 24, 25, 29}`. Therefore this
//!   is a branch implementation of shared HAL slot `+0xc98` used by most Kepler
//!   chips and non-Kepler chips, not GK104-specific (the sibling branch at
//!   `0x795462` installs `_nv015280rm` into the same slot).
//!
//! `[S]` nouveau and repository cross-reference (scope boundary): GitHub code
//! search on `repo:torvalds/linux` returned `total_count = 0` for both `137da4`
//! and `137da`, so nouveau has no literal `0x137da4` or `0x137dax` access and
//! provides no direct same-register `[S]` reference. The scaling and
//! `gpu+0xaba` gate semantics come solely from 470 `[A]`. In this repository,
//! `git grep -i "137da" origin/master -- src tools` had zero matches, and
//! `MmioOp` is reused from `crate::gpu::legacy_hal`.
//!
//! `readable_u32` policy and untested scope: `_nv015281rm` does not pass
//! `reg_word` through `readable_u32` (all-ones or `0xbad*` words), so this
//! encoder deliberately applies no `readable_u32` filter either; bus-error
//! word policy belongs to a future MMIO executor. Untested on hardware: the
//! hardware meaning of `0x137da4`, which code sets `byte [gpu+0xaba]`, the units
//! and caller-side range of `scale_arg`, and any runtime wiring.
//!
//! `[O]` Observed hardware: not executed on hardware; no measured register
//! values are claimed.

use crate::gpu::legacy_hal::MmioOp;

/// Offset-named BAR0 register offset touched by 470 `_nv015281rm`.
#[allow(clippy::unusual_byte_groupings)]
pub const CLK_REG_137DA4: u32 = 0x137d_a4;

const SCALE_MUL: u32 = 0xd1b7_1759;

/// Offline value encoder for `_nv015281rm`'s writeback of `0x137da4`.
///
/// - `enabled_aba` is `byte [gpu+0xaba] != 0`: when `false`, 470 returns before any
///   MMIO read/write, so this returns `None` (no write operation).
/// - `reg_word` is the `u32` word 470 reads from `0x137da4` via `_nv035988rm`;
///   `scale_arg` is the original function's 3rd argument (`edx` on entry).
/// - 470 keeps `(reg_word & 0xffff_0000)` and ORs in `u16` truncation of
///   `((scale_arg as u64) * 0xd1b71759) >> 45` (equivalent to `(scale_arg / 10000)` low 16 bits).
/// - No `readable_u32` filter is applied to `reg_word`, matching 470.
pub const fn kepler_137da4_scale_rmw_op(
    enabled_aba: bool,
    reg_word: u32,
    scale_arg: u32,
) -> Option<MmioOp> {
    if !enabled_aba {
        return None;
    }
    let scaled = (((scale_arg as u64) * (SCALE_MUL as u64)) >> 45) as u16;
    let val = (reg_word & 0xffff_0000) | (scaled as u32);
    Some(MmioOp::Write32 {
        reg: CLK_REG_137DA4,
        val,
    })
}

#[cfg(test)]
#[allow(clippy::unusual_byte_groupings)]
mod tests {
    use super::*;

    #[test]
    fn gate_disabled_returns_none() {
        assert_eq!(CLK_REG_137DA4, 0x137d_a4);
        assert_eq!(kepler_137da4_scale_rmw_op(false, 0x1234_0000, 50_000), None);
    }

    #[test]
    fn enabled_vectors_match_exact_470_scaling() {
        let cases = [
            // (reg_word, scale_arg, expected writeback value, pinned behaviour)
            (0x1234_5678, 0, 0x1234_0000), // xor ax,ax clears w's low 16 bits
            (0x1234_5678, 10_000, 0x1234_0001), // exact division boundary 1
            (0x1234_5678, 50_000, 0x1234_0005), // typical quotient 5
            (0x1234_5678, 99_999, 0x1234_0009), // floor, not round-to-nearest
            (0x1234_5678, 100_000, 0x1234_000a), // exact next step 10
            (0xffff_0000, 1_234_567, 0xffff_007b), // no readable_u32 filter; 123 = 0x7b
            (0xdead_beef, u32::MAX, 0xdead_8db8), // 429496 = 0x68db8 -> u16 0x8db8
            (0xbad0_2000, 700_000_123, 0xbad0_1170), // 0xbad* kept; 70000 -> 0x1170
            (0xabcd_1234, 655_360_000, 0xabcd_0000), // 65536 wraps low 16 bits to 0
            (0xabcd_1234, 745_655_000, 0xabcd_2345), // 74565 = 0x12345 -> 0x2345
        ];
        for (w, scale_arg, expected_val) in cases {
            let op = kepler_137da4_scale_rmw_op(true, w, scale_arg);
            assert_eq!(
                op,
                Some(MmioOp::Write32 {
                    reg: 0x137d_a4,
                    val: expected_val,
                })
            );
            if let Some(MmioOp::Write32 { val, .. }) = op {
                assert_eq!(val & 0xffff_0000, w & 0xffff_0000);
            }
        }
    }

    #[test]
    fn exact_instruction_formula_and_const_eval_hold() {
        for scale_arg in [0, 1, 9_999, 10_000, 10_001, 999_999, 1_000_000] {
            let scaled = ((scale_arg as u64 * 0xd1b71759u64) >> 45) as u16;
            let expected = (0x1234_0000u32) | (scaled as u32);
            assert_eq!(
                kepler_137da4_scale_rmw_op(true, 0x1234_5678, scale_arg),
                Some(MmioOp::Write32 {
                    reg: 0x137d_a4,
                    val: expected,
                })
            );
        }
        const PINNED: Option<MmioOp> = kepler_137da4_scale_rmw_op(true, 0x1234_5678, 50_000);
        assert_eq!(
            PINNED,
            Some(MmioOp::Write32 {
                reg: 0x137d_a4,
                val: 0x1234_0005,
            })
        );
    }
}
