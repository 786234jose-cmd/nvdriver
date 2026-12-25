//! Offline writeback-step encoders for three Kepler MMIO RMW / writeback ops.
//!
//! Pure offline value encoding: this module has no runtime caller and performs
//! no MMIO itself; each 470 function first reads a BAR0 register once via
//! `_nv035988rm` and then writes one register via `_nv035993rm`, and only the
//! writeback step is modelled here. The input `reg_word` is the 32-bit word that
//! 470 already read; each encoder returns an `MmioOp` (or `Option<MmioOp>`) for a
//! future MMIO executor to apply, matching the convention of the merged
//! `0x137da4` and `0x1371c0` encoders.
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! extracted from `NVIDIA-Linux-x86_64-470.256.02.run`
//! SHA-256 `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`).
//! Kepler family mask is `0xfb8000`, bits `{15, 16, 17, 19, 20, 21, 22, 23}`.
//!
//! - `_nv015963rm` (ELF `st_value = 0x16e690`, 74 bytes, range
//!   `[0x16e690, 0x16e6da)`) — conditional RMW of `0x138000` that skips the write
//!   when the target value is already present:
//!   - `0x16e69f: mov ecx, 0x138000` -> `0x16e6a7: call` (reloc `0x16e6a8:
//!     R_X86_64_PC32 _nv035988rm-0x4`) reads `0x138000` into `eax` (`w`).
//!   - `0x16e6ac: mov r8d, eax` -> `0x16e6af: and r8d, 0xfffffc3f` ->
//!     `0x16e6b6: or r8b, 0xc4`: `or r8b, 0xc4` ORs only the low byte `r8b`;
//!     because `0xc4 < 256` the whole 32-bit result equals
//!     `(w & 0xffff_fc3f) | 0x0000_00c4` (`bits 9:8` are cleared by the mask to
//!     0, bits `7:6` and bit 2 are set, bits `5:3` and `1:0` keep `w`). The code
//!     writes this exact 32-bit expression rather than hand-simplifying the
//!     low byte.
//!   - `0x16e6ba: cmp eax, r8d` -> `0x16e6bd: je 0x16e6d8`: when `w == next`,
//!     jumps to `0x16e6d8: pop rbx` / `0x16e6d9: ret` and returns without
//!     writing MMIO -> `None`. Otherwise `0x16e6c5: mov ecx, 0x138000` ->
//!     `0x16e6cf: jmp` tail-calls `_nv035993rm` (reloc `0x16e6d0:
//!     R_X86_64_PC32 _nv035993rm-0x4`) writing `next` -> `Some(Write32)`.
//!   - HAL installation (`_nv003048rm`, slot `+0x6c0`): `0x78e0e5-0x78e0eb`
//!     `dx = word [rsi+0x10] >> 5` -> `0x78e0ef: test dx, dx` (`jne` branch at
//!     `0x78e0f2` to `0x78ee83` is separate; the other path falls through to
//!     `0x78e100`) -> `0x78e100-0x78e107` `edx = 1 << chip_bit` ->
//!     `0x78e109: and edx, 0x1ffb8000` -> `0x78e10f: je 0x78e12f` (zero skips)
//!     -> fall-through `0x78e111: mov QWORD PTR [rdi+0x6c0], 0x0` (reloc
//!     `0x78e118: R_X86_64_32S _nv015963rm`). Mask `0x1ffb8000` has bits
//!     `{15..17, 19..28}`, i.e. all Kepler `0xfb8000` bits plus bits `24-28`, so
//!     this is a Kepler + Maxwell shared superset mask branch, not a
//!     Kepler-only gate.
//!
//! - `_nv035096rm` (ELF `st_value = 0x6b4120`, 58 bytes, range
//!   `[0x6b4120, 0x6b415a)`) — unconditional RMW of `0x10a040` clearing bits
//!   `9:8`:
//!   - `0x6b412b: mov ecx, 0x10a040` -> `0x6b4137: call` (reloc `0x6b4138:
//!     R_X86_64_PC32 _nv035988rm-0x4`) reads `0x10a040` into `eax`.
//!   - `0x6b413c: and ah, 0xfc`: `ah` is bits `15:8` of `eax`; clearing the low
//!     2 bits of `ah` clears bits `9:8` of `eax`, leaving all other bytes
//!     untouched. Thus `eax` becomes `reg_word & 0xffff_fcff` (`!0x0300`).
//!   - `0x6b4145: mov r8d, eax`, `0x6b4148: mov ecx, 0x10a040` -> `0x6b4151:
//!     call` (reloc `0x6b4152: R_X86_64_PC32 _nv035993rm-0x4`) writes back
//!     unconditionally. Unlike `_nv015963rm` there is no `cmp`/`je` skip path,
//!     so this function returns a plain `MmioOp` while `rmw_138000_cond_op`
//!     returns `Option<MmioOp>`; the different return types preserve a real
//!     470 behavioural difference.
//!   - HAL installation (`_nv003158rm`, slot `+0x7c0`): local direct guard
//!     `0x9382fa: mov edx, 1` -> `0x9382ff: mov ecx, eax` -> `0x938301: shl edx,
//!     cl` (`edx = 1 << chip_bit`) -> `0x938303: test edx, 0xfb8000` ->
//!     `0x938309: je 0x938700` -> non-zero fall-through `0x93830f: mov QWORD
//!     PTR [rdi+0x7c0], 0x0` (reloc `0x938316: R_X86_64_32S _nv035096rm`). This
//!     local guard mask is pure Kepler `0xfb8000`. Upstream `0x9382ee: and edx,
//!     0xfb8000` has its own `jne 0x938658` branch at `0x9382f4` that merges
//!     separately, so this is the local guard path fact, not a claim that every
//!     path to the store has a single unique guard.
//!
//! - `_nv039435rm` (ELF `st_value = 0x70f8a0`, 55 bytes, range
//!   `[0x70f8a0, 0x70f8d7)`) — read `0x20100` and write the same word back:
//!   - `0x70f8ab: mov ecx, 0x20100` -> `0x70f8b7: call` (reloc `0x70f8b8:
//!     R_X86_64_PC32 _nv035988rm-0x4`) reads `0x20100` into `eax`.
//!   - No mask or shift instructions follow: `0x70f8bf: mov r8d, eax` moves the
//!     read word unchanged into the write argument, `0x70f8c5: mov ecx,
//!     0x20100`, and `0x70f8ce: call` (reloc `0x70f8cf: R_X86_64_PC32
//!     _nv035993rm-0x4`) writes that same word back to `0x20100`, followed by
//!     `0x70f8d3: xor eax, eax` (returns 0).
//!   - Observed MMIO sequence only: 470 performs "read `0x20100` -> write the
//!     same value back to `0x20100`" (a read-back writeback / commit-refresh
//!     pattern). The specific hardware reason for the writeback/commit side
//!     effect is not proven by static instructions and is unverified. The pure
//!     encoder returns `MmioOp::Write32 { reg: REG_20100, val: reg_word }`
//!     verbatim, including `0xffff_ffff` and `0xbad*` words.
//!   - HAL installation (`_nv003170rm`, slot `+0x580`): `0x94a20d-0x94a213`
//!     `ax = word [rsi+0x10] >> 5` -> `0x94a217: test ax, ax` -> `0x94a21a:
//!     jne 0x94a429` (this path has `ax == 0`) -> `0x94a220-0x94a225` `eax = 1
//!     << cl` -> `0x94a227: test eax, 0xfb8000` -> `0x94a22c: je 0x94b5b0` ->
//!     non-zero fall-through `0x94a232: mov QWORD PTR [rdi+0x580], 0x0` (reloc
//!     `0x94a239: R_X86_64_32S _nv039435rm`). Pure `0xfb8000` Kepler mask gate.
//!
//! `[S]` nouveau and repository cross-reference (scope boundary):
//! - Offsets are named by BAR0 offset (`REG_138000`, `REG_10A040`, `REG_20100`);
//!   bit semantics come solely from 470 `[A]` above, not from official register
//!   bit names.
//! - `0x138000`: `git grep -w 0x138000 a77ceced4263 -- src` found no matches
//!   before this module was added. The search for `138000` under
//!   `drivers/gpu/drm/nouveau` also found no bit-level cross-reference.
//! - `0x10a040`: nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/devinit/gm200.c`
//!   lines 165-169 executes DEVINIT on the PMU with `nvkm_wr32(device,
//!   0x10a040, 0x00005000)` and polls `nvkm_rd32(device, 0x10a040) & 0x00002000`
//!   (bits `0x5000` / `0x2000`). The 470 encoder here clears bits `9:8`
//!   (`0x0300`), a different bit-field coverage difference, not a conflict.
//!   In this repository `gp100_cold_devinit_pio.rs:39` mentions `0x10a040` only
//!   in a doc comment (no read/write function for it), so this is not a
//!   duplicate implementation.
//! - `0x20100`: `git grep -w 0x20100 a77ceced4263 -- src` found no matches for
//!   that spelling. `gv100_irq_service.rs` names `0x0002_0100` as `THERM_INTR_0`
//!   on GV100. GitHub Linux code search for `020100` under nouveau matches
//!   ~20 files, all GR context
//!   files (`nvkm/engine/gr/ctxgk104.c`, `ctxgf100.c`, `ctxgk110.c`, etc.) where
//!   `0x020100` is a byte offset into a GR context memory image, not a BAR0 MMIO
//!   register access; therefore nouveau has no direct BAR0 `0x20100` access to
//!   cross-reference (and those `ctx*.c` hits must not be cited as BAR0
//!   register evidence).
//!
//! `readable_u32` policy and untested scope: none of the three 470 functions
//! filters the read word with `readable_u32` (all-ones `0xffff_ffff` or `0xbad*`
//! bus-error words), so these encoders deliberately do not filter them either.
//! Untested on hardware and intentionally out of scope: whether a runtime
//! caller needs to issue the initial BAR0 read itself, write-1-to-clear (W1C)
//! semantics, bus-error word handling in an MMIO executor, official register
//! bit names, and runtime callers/wiring.
//!
//! `[O]` Observed hardware: not executed on hardware. No live MMIO was run and
//! no hardware side effect (including the exact commit/writeback hardware
//! effect of `0x20100` or bit meanings of `0x138000`/`0x10a040`) is claimed as
//! observed.

use crate::gpu::legacy_hal::MmioOp;

/// BAR0 offset `0x138000` read and conditionally written by `_nv015963rm`.
pub const REG_138000: u32 = 0x0013_8000;

/// BAR0 offset `0x10a040` read and RMW-written by `_nv035096rm`.
pub const REG_10A040: u32 = 0x0010_a040;

/// BAR0 offset `0x20100` read and written back verbatim by `_nv039435rm`.
pub const REG_20100: u32 = 0x0002_0100;

/// Encodes the writeback step of 470 `_nv015963rm` on BAR0 `0x138000`.
///
/// `next = (reg_word & 0xffff_fc3f) | 0x00c4` (clears bits `9:8`, ORs `0xc4` into
/// the low byte). Returns `None` when `next == reg_word` (`0x16e6bd: je` skips
/// the MMIO write), otherwise `Some(MmioOp::Write32 { reg: REG_138000, val: next })`.
/// No `readable_u32` filtering is applied.
pub const fn rmw_138000_cond_op(reg_word: u32) -> Option<MmioOp> {
    let next = (reg_word & 0xffff_fc3f) | 0x00c4;
    if next == reg_word {
        None
    } else {
        Some(MmioOp::Write32 {
            reg: REG_138000,
            val: next,
        })
    }
}

/// Encodes the writeback step of 470 `_nv035096rm` on BAR0 `0x10a040`.
///
/// `and ah, 0xfc` clears bits `9:8` (`reg_word & 0xffff_fcff`). Unlike
/// [`rmw_138000_cond_op`], 470 `_nv035096rm` has no `cmp`/`je` skip path and
/// always writes back (even when bits `9:8` were already zero), so this returns
/// a plain `MmioOp`, never `Option`. No `readable_u32` filtering is applied.
pub const fn rmw_10a040_clear_9_8_op(reg_word: u32) -> MmioOp {
    MmioOp::Write32 {
        reg: REG_10A040,
        val: reg_word & 0xffff_fcff,
    }
}

/// Encodes the writeback step of 470 `_nv039435rm` on BAR0 `0x20100`.
///
/// 470 writes the exact word it just read back to `0x20100` with no mask or
/// shift. The hardware reason for this writeback/commit step is unverified;
/// this pure encoder only models the observed write of `reg_word` unchanged
/// (including `0xffff_ffff` and `0xbad*` values).
pub const fn writeback_20100_word(reg_word: u32) -> MmioOp {
    MmioOp::Write32 {
        reg: REG_20100,
        val: reg_word,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        rmw_10a040_clear_9_8_op, rmw_138000_cond_op, writeback_20100_word, MmioOp, REG_10A040,
        REG_138000, REG_20100,
    };

    #[test]
    fn offsets_and_const_eval() {
        assert_eq!(REG_138000, 0x13_8000);
        assert_eq!(REG_10A040, 0x10_a040);
        assert_eq!(REG_20100, 0x0002_0100);

        const COND_SKIP: Option<MmioOp> = rmw_138000_cond_op(0x1234_00c4);
        const COND_WRITE: Option<MmioOp> = rmw_138000_cond_op(0x1234_0000);
        const CLEAR_9_8: MmioOp = rmw_10a040_clear_9_8_op(0x0000_0300);
        const WRITEBACK: MmioOp = writeback_20100_word(0x1234_5678);
        assert_eq!(COND_SKIP, None);
        assert_eq!(
            COND_WRITE,
            Some(MmioOp::Write32 {
                reg: REG_138000,
                val: 0x1234_00c4,
            })
        );
        assert_eq!(
            CLEAR_9_8,
            MmioOp::Write32 {
                reg: REG_10A040,
                val: 0x0000_0000,
            }
        );
        assert_eq!(
            WRITEBACK,
            MmioOp::Write32 {
                reg: REG_20100,
                val: 0x1234_5678,
            }
        );
    }

    #[test]
    fn rmw_138000_cond_op_vectors() {
        let cases = [
            (0x1234_00c4, None),
            (
                0x1234_0000,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0x1234_00c4,
                }),
            ),
            (
                0x1234_003f,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0x1234_00ff,
                }),
            ),
            (
                0x0000_0000,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0x0000_00c4,
                }),
            ),
            (
                0xffff_ffff,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0xffff_fcff,
                }),
            ),
            (
                0x1234_5678,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0x1234_54fc,
                }),
            ),
            (
                0xbad0_0000,
                Some(MmioOp::Write32 {
                    reg: REG_138000,
                    val: 0xbad0_00c4,
                }),
            ),
        ];
        for (reg_word, expected) in cases {
            assert_eq!(rmw_138000_cond_op(reg_word), expected);
        }
    }

    #[test]
    fn rmw_10a040_clear_9_8_op_vectors_always_write() {
        let cases = [
            (0x0000_0000, 0x0000_0000),
            (0x0000_0300, 0x0000_0000),
            (0xffff_fcff, 0xffff_fcff),
            (0xffff_ffff, 0xffff_fcff),
            (0x1234_5678, 0x1234_5478),
            (0xbad0_ffff, 0xbad0_fcff),
        ];
        for (reg_word, val) in cases {
            assert_eq!(
                rmw_10a040_clear_9_8_op(reg_word),
                MmioOp::Write32 {
                    reg: REG_10A040,
                    val,
                }
            );
        }
    }

    #[test]
    fn writeback_20100_word_vectors_identity() {
        let words = [0x0000_0000, 0xffff_ffff, 0x1234_5678, 0xbad0_0000];
        for reg_word in words {
            assert_eq!(
                writeback_20100_word(reg_word),
                MmioOp::Write32 {
                    reg: REG_20100,
                    val: reg_word,
                }
            );
        }
    }

    #[test]
    fn conditional_skip_converges_while_clear_9_8_still_writes() {
        let seeds = [
            0x1234_00c4,
            0xffff_ffff,
            0x0000_0000,
            0x1234_0000,
            0x1234_5678,
            0xbad0_ffff,
        ];
        for seed in seeds {
            if let Some(MmioOp::Write32 { val, .. }) = rmw_138000_cond_op(seed) {
                assert_eq!(rmw_138000_cond_op(val), None);
                assert_eq!(
                    rmw_10a040_clear_9_8_op(val),
                    MmioOp::Write32 {
                        reg: REG_10A040,
                        val: val & 0xffff_fcff,
                    }
                );
            }
        }
    }
}
