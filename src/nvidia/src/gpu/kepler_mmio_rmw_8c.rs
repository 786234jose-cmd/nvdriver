//! Kepler `0x8bxxx`/`0x8cxxx` window: three unconditional single-register RMW writeback encoders.
//!
//! Pure offline value encoding: these functions only build `MmioOp::Write32`
//! records from a caller-supplied `reg_word` (the word read earlier by the caller)
//! and perform no MMIO themselves. None of the three functions has a runtime
//! caller in this tree yet. Their official hardware register names and bitfield
//! meanings are not established here, so the module and register constants are
//! named by BAR0 offset only.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, extracted
//! from `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`).
//! In all three functions the MMIO read helper `_nv035988rm` is called with `ecx`
//! = register offset and returns the register word in `eax`; the MMIO write
//! helper `_nv035993rm` is called with `ecx` = register offset and `r8d` = value.
//! The Kepler family mask `0xfb8000` has bits `{15, 16, 17, 19, 20, 21, 22, 23}`.
//! All three HAL slots belong to the installer `_nv003080rm`:
//! - `_nv013171rm` (`st_value = 0xb9110`, size 58 bytes, `[0xb9110, 0xb914a)`):
//!   `0xb911b: mov ecx, 0x8c388` -> `0xb9127: call _nv035988rm` (reloc `0xb9128:
//!   R_X86_64_PC32 _nv035988rm-0x4`) reads `0x8c388`; `0xb912c: and eax, 0xfffffffe`
//!   clears bit 0 and keeps the other 31 bits; `0xb9135: mov r8d, eax`, `0xb9138:
//!   mov ecx, 0x8c388` -> `0xb9141: call _nv035993rm` (reloc `0xb9142:
//!   R_X86_64_PC32 _nv035993rm-0x4`) writes back `reg_word & 0xffff_fffe`, then
//!   `0xb9146: xor eax, eax` returns 0. Installed into slot `+0x7b8` at
//!   `0x774c26` (reloc `0x774c2d: R_X86_64_32S _nv013171rm`) on the path
//!   `0x774bfc`–`0x774c04` `dx = word [r12+0x10] >> 5`, `0x774c08: test dx, dx`,
//!   `0x774c0b: jne 0x7773bc` (`dx == 0`), `edx = 1 << chip_bit`
//!   (`0x774c11`–`0x774c18`), `0x774c1a: test edx, 0x380000`,
//!   `0x774c20: je 0x777370`. Mask `0x380000` has bits `{19, 20, 21}`, all inside
//!   Kepler `0xfb8000`: a pure Kepler subset branch (not all-Kepler and not
//!   GK104-only).
//! - `_nv013190rm` (`st_value = 0xb90c0`, size 65 bytes, `[0xb90c0, 0xb9101)`):
//!   `0xb90cb: mov ecx, 0x8c640` -> `0xb90d7: call _nv035988rm` (reloc `0xb90d8:
//!   R_X86_64_PC32 _nv035988rm-0x4`) reads `0x8c640`; `0xb90dc: xor ax, ax` zeroes
//!   the low 16 bits of `eax` while keeping bits 31:16, `0xb90e5: mov r8d, eax`,
//!   `0xb90ef: or r8d, 0x1738` fills the low 16 bits with `0x1738`; `0xb90e8:
//!   mov ecx, 0x8c640` -> `0xb90f8: call _nv035993rm` (reloc `0xb90f9:
//!   R_X86_64_PC32 _nv035993rm-0x4`) writes back `(reg_word & 0xffff_0000) |
//!   0x1738`, then `0xb90fd: xor eax, eax` returns 0. Installed into immediately
//!   adjacent slot `+0x7b0` (neighbour of `+0x7b8` in the same installer) at
//!   `0x774bf1` (reloc `0x774bf8: R_X86_64_32S _nv013190rm`) behind the identical
//!   gate pattern: `0x774bc7`–`0x774bcf` `dx = word [r12+0x10] >> 5`, `0x774bd3:
//!   test dx, dx`, `0x774bd6: jne 0x778320` (`dx == 0`), `edx = 1 << chip_bit`
//!   (`0x774bdc`–`0x774be3`), `0x774be5: test edx, 0x380000`,
//!   `0x774beb: je 0x777390` — the same `0x380000` (bits `{19, 20, 21}`) pure
//!   Kepler subset gate, making the two a natural sibling pair.
//! - `_nv013229rm` (`st_value = 0xb35e0`, size 83 bytes, `[0xb35e0, 0xb3633)`):
//!   third integer argument `edx` is `field_arg` (`0xb35ed: mov ebx, edx`),
//!   `0xb35ff: shl ebx, 0x10` computes `ebx = field_arg << 16` (32-bit shift
//!   discards high bits); `0xb35ef: mov ecx, 0x8b900` -> `0xb3602: call
//!   _nv035988rm` (reloc `0xb3603: R_X86_64_PC32 _nv035988rm-0x4`) reads
//!   `0x8b900` into `eax`; `0xb3607: and eax, 0xfc00ffff` clears bits 25:16 while
//!   keeping bits 31:26 and 15:0, `0xb360c: and ebx, 0x3ff0000` keeps bits 25:16 of
//!   `field_arg << 16`, `0xb3616: mov r8d, eax`, `0xb361f: or r8d, ebx`,
//!   `0xb3622: mov ecx, 0x8b900`, `0xb362e: jmp _nv035993rm` tail call (reloc
//!   `0xb362f: R_X86_64_PC32 _nv035993rm-0x4`) writes the result. Installed into
//!   slot `+0x600` at `0x773e59` (reloc `0x773e60: R_X86_64_32S _nv013229rm`)
//!   behind `0x773e2f`–`0x773e37` `dx = word [r12+0x10] >> 5`, `0x773e3b: cmp dx,
//!   0x1`, `0x773e3f: jne 0x7769d0` (requires `dx == 1`), `ecx = eax & 0x1f`,
//!   `edx = 1 << cl` (`0x773e45`–`0x773e4f`), `0x773e51: and edx, 0x23ebe43e`,
//!   `0x773e57: je 0x773ea8`. Mask `0x23ebe43e` has bits `{1, 2, 3, 4, 5, 10, 13,
//!   14, 15, 16, 17, 19, 21, 22, 23, 24, 25, 29}`: a shared branch whose
//!   intersection with Kepler `0xfb8000` is the 7 Kepler bits `{15, 16, 17, 19,
//!   21, 22, 23}` (excluding bit 20) and which also includes non-Kepler bits.
//!
//! Original return values vs. modelled step: `_nv013171rm` and `_nv013190rm`
//! return 0 after writing and `_nv013229rm` tail-calls the write helper; this
//! module models only the register writeback step as `MmioOp::Write32 { reg, val }`
//! (caller reads first and passes `reg_word`, the same convention as
//! `fifo::kepler_pfifo_2a08::clear_pfifo_2a08_bit31_op`), with no `readable_u32`.
//!
//! `[S]` Source and repository cross-reference (scope boundary):
//! - GitHub Linux source search for `8c388`, `8c640` and `08b900` under
//!   `drivers/gpu/drm/nouveau` each returned `total_count = 0` (nouveau has no
//!   literal accesses to these offsets); repository search for `0x8c388` and
//!   `0x8c640` also had 0 hits, and the tree has no existing function encoding
//!   these three RMW operations.
//! - `gpu/gp106_mclk.rs:93` contains `CLOCK_RESTORE_RMW` entry
//!   `(0x0008_b900, 0xfc00_0000, 0x5000_0000)` for Pascal P106-090. Evaluated via
//!   `latch_rmw(old, clear, set) = (old & !clear) | set` it computes
//!   `(old & 0x03ff_ffff) | 0x5000_0000` (clears bits 31:26, forces fixed
//!   `0x5000_0000` into the high bits and leaves bits 25:0 of `old` unchanged).
//!   `_nv013229rm` here instead computes `(reg_word & 0xfc00_ffff) |
//!   ((field_arg << 16) & 0x03ff_0000)` = `(reg_word & 0xfc00_ffff) | ((field_arg &
//!   0x3ff) << 16)`: it preserves bits 31:26 and low 16 of `reg_word` and replaces
//!   bits 25:16 from the dynamic `field_arg`. Different formula and different
//!   covered fields — neither duplicate nor modification of `gp106_mclk.rs`.
//! - Official hardware names of `0x8c388`, `0x8c640` and `0x8b900` are unknown;
//!   offsets are not renamed to invented official names.
//!
//! `[O]` Observed hardware: none. None of these writebacks has been executed on
//! hardware here and no observed hardware read/write word is claimed.
//!
//! `readable_u32` policy: none of the three 470 functions calls `readable_u32`
//! or rejects `0xffff_ffff` / `0xbad*` read-back words. These encoders are
//! likewise infallible over all `u32` inputs and do not filter `0xffff_ffff` or
//! `0xbad*` (pinned by tests); any future caller owns that policy.
//!
//! Untested scope (intentionally out of scope for this pure-value slice):
//! - hardware meaning and side effects of `0x8c388`, `0x8c640` and `0x8b900`;
//! - purpose of the `0x8b900` bits 25:16 field and the fixed `0x1738` pattern;
//! - 470 caller context and invocation phases of HAL slots `+0x7b8`, `+0x7b0`
//!   and `+0x600` (no runtime caller exists here, by design).

use crate::gpu::legacy_hal::MmioOp;

/// BAR0 register offset read-modify-written by `_nv013171rm` (official name unknown).
pub const REG_8C388: u32 = 0x8c388;

/// BAR0 register offset read-modify-written by `_nv013190rm` (official name unknown).
pub const REG_8C640: u32 = 0x8c640;

/// BAR0 register offset read-modify-written by `_nv013229rm` (official name unknown).
pub const REG_8B900: u32 = 0x8b900;

/// Builds `_nv013171rm`'s writeback to `0x8c388`: `reg_word & 0xffff_fffe` (clears bit 0).
pub const fn rmw_8c388_clear_bit0_op(reg_word: u32) -> MmioOp {
    let val = reg_word & 0xffff_fffe;
    MmioOp::Write32 {
        reg: REG_8C388,
        val,
    }
}

/// Builds `_nv013190rm`'s writeback to `0x8c640`: `(reg_word & 0xffff_0000) | 0x1738`.
pub const fn rmw_8c640_low16_op(reg_word: u32) -> MmioOp {
    let val = (reg_word & 0xffff_0000) | 0x1738;
    MmioOp::Write32 {
        reg: REG_8C640,
        val,
    }
}

/// Builds `_nv013229rm`'s writeback to `0x8b900`: replaces bits 25:16 from `field_arg`.
///
/// `field_arg << 16` in `u32` discards bits above 31 and `& 0x03ff_0000` keeps
/// only the low 10 bits of `field_arg`, matching `shl ebx, 0x10; and ebx, 0x3ff0000`.
pub const fn rmw_8b900_field10_op(reg_word: u32, field_arg: u32) -> MmioOp {
    let field = (field_arg << 16) & 0x03ff_0000;
    let val = (reg_word & 0xfc00_ffff) | field;
    MmioOp::Write32 {
        reg: REG_8B900,
        val,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_match_bar0_addresses() {
        assert_eq!(
            (REG_8C388, REG_8C640, REG_8B900),
            (0x8c388, 0x8c640, 0x8b900)
        );
    }

    #[test]
    fn rmw_8c388_clear_bit0_vectors() {
        for (reg_word, expected) in [
            (0x0000_0000, 0x0000_0000),
            (0xffff_ffff, 0xffff_fffe),
            (0x0000_0001, 0x0000_0000),
            (0xbad0_0001, 0xbad0_0000),
            (0xdead_beef, 0xdead_beee),
        ] {
            assert_eq!(
                rmw_8c388_clear_bit0_op(reg_word),
                MmioOp::Write32 {
                    reg: REG_8C388,
                    val: expected,
                }
            );
        }
    }

    #[test]
    fn rmw_8c640_low16_vectors() {
        for (reg_word, expected) in [
            (0x0000_0000, 0x0000_1738),
            (0xffff_ffff, 0xffff_1738),
            (0x1234_5678, 0x1234_1738),
            (0xbad0_beef, 0xbad0_1738),
            (0xabcd_ffff, 0xabcd_1738),
        ] {
            assert_eq!(
                rmw_8c640_low16_op(reg_word),
                MmioOp::Write32 {
                    reg: REG_8C640,
                    val: expected,
                }
            );
        }
    }

    #[test]
    fn rmw_8b900_field10_vectors() {
        for (reg_word, field_arg, expected) in [
            (0x0000_0000, 0x0000_0000, 0x0000_0000),
            (0xffff_ffff, 0x0000_0000, 0xfc00_ffff),
            (0x0000_0000, 0x0000_0001, 0x0001_0000),
            (0x0000_0000, 0x0000_03ff, 0x03ff_0000),
            (0x0000_0000, 0x0000_0400, 0x0000_0000),
            (0x0000_0000, 0x0000_0155, 0x0155_0000),
            (0xdead_beef, 0x0000_02ab, 0xdeab_beef),
            (0xffff_ffff, 0xffff_ffff, 0xffff_ffff),
        ] {
            assert_eq!(
                rmw_8b900_field10_op(reg_word, field_arg),
                MmioOp::Write32 {
                    reg: REG_8B900,
                    val: expected,
                }
            );
        }
    }

    #[test]
    fn field_arg_bits_above_bit9_are_masked_out() {
        for w in [0x0000_0000, 0xffff_ffff, 0xdead_beef, 0x1234_5678] {
            for a in [0x0000_0400_u32, 0xffff_ffff, 0xdead_0400] {
                assert_eq!(
                    rmw_8b900_field10_op(w, a),
                    rmw_8b900_field10_op(w, a & 0x3ff)
                );
            }
        }
    }

    #[test]
    fn ops_are_const_evaluable() {
        const OP1: MmioOp = rmw_8c388_clear_bit0_op(0xdead_beef);
        const OP2: MmioOp = rmw_8c640_low16_op(0x1234_5678);
        const OP3: MmioOp = rmw_8b900_field10_op(0xdead_beef, 0x02ab);
        assert_eq!(
            OP1,
            MmioOp::Write32 {
                reg: REG_8C388,
                val: 0xdead_beee
            }
        );
        assert_eq!(
            OP2,
            MmioOp::Write32 {
                reg: REG_8C640,
                val: 0x1234_1738
            }
        );
        assert_eq!(
            OP3,
            MmioOp::Write32 {
                reg: REG_8B900,
                val: 0xdeab_beef
            }
        );
    }
}
