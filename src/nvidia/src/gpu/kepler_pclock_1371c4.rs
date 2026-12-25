//! Kepler clock-window register `0x1371c4` four-step RMW sequence encoder.
//!
//! Pure offline value encoding: this module has no runtime caller and performs
//! no MMIO itself; it only builds `MmioOp` records for a future caller to apply.
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! extracted from `NVIDIA-Linux-x86_64-470.256.02.run`
//! SHA-256 `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv015655rm` (ELF `st_value = 0x18f300`, 103 bytes, range
//!   `[0x18f300, 0x18f367)`) operates on the HAL subobject `rbx = rdi + 0x2910`.
//!   Its register read callback `_nv035988rm` and write callback `_nv035993rm`
//!   are both invoked with `rdi = rbx, esi = 0, edx = 0, ecx = reg, r8d = val,
//!   r9d = 0` (`r8d` is ignored by the read) on register `0x1371c4`:
//!   1. `0x18f30b: mov ecx, 0x1371c4` -> `0x18f317: call _nv035988rm`
//!      (reloc `0x18f318: R_X86_64_PC32 _nv035988rm-0x4`): first read, result
//!      in `eax` recorded as `r1`.
//!   2. `0x18f31c: or eax, 0x30000` (`0x18f327: mov r8d, eax`) ->
//!      `0x18f333: call _nv035993rm` (reloc `0x18f334: R_X86_64_PC32
//!      _nv035993rm-0x4`): write `r1 | 0x30000` (sets bits 17:16, preserves
//!      every other bit of `r1`).
//!   3. `0x18f33e: mov ecx, 0x1371c4` -> `0x18f347: call _nv035988rm`
//!      (reloc `0x18f348: R_X86_64_PC32 _nv035988rm-0x4`): second read after
//!      the first write, result in `eax` recorded as `r2`.
//!   4. `0x18f34f: and eax, 0xfffffffc` (`0x18f356: mov r8d, eax`) ->
//!      `0x18f362: jmp` tail call to `_nv035993rm` (reloc `0x18f363:
//!      R_X86_64_PC32 _nv035993rm-0x4`): write `r2 & !3` (clears only bits 1:0;
//!      bits 17:16 are preserved if still present in `r2`).
//! - Crucial semantics: the second write uses the second readback `r2`, not a
//!   locally chained `r1 | 0x30000` value; hardware or another agent may have
//!   changed bits between the first write and the second read. Neither read is
//!   filtered through `readable_u32` in `_nv015655rm`, so this pure value
//!   encoder deliberately does not filter `0xffff_ffff` or `0xbad*` values
//!   either; bus-error word policy belongs to a future MMIO executor, not to
//!   this offline encoding of the original instruction sequence.
//! - HAL installation site `_nv003047rm` (`st_value = 0x793c70`): this function
//!   and `_nv015653rm` (open PR #2805) write the same HAL slot `+0xc28`, but on
//!   mutually exclusive branches. At `0x7950ab` `movzx ecx, word [rbx+0x10]`
//!   runs on a path whose predecessor checks `(word >> 5) == 1`
//!   (`0x7950b1..0x7950b9`); otherwise it branches to `0x79483a`, the default
//!   branch that installs `_nv015656rm` (a 2-byte `repz ret` stub at
//!   `0x793060`). `0x7950bf: mov eax, 1` and `0x7950c4: shl eax, cl` form
//!   `eax = 1 << chip_bit`. `0x7950c6: test eax, 0x3e400` and
//!   `0x7950cb: je 0x795158` fall through on non-zero to
//!   `0x7950d1: mov QWORD PTR [r11+0xc28], 0x0` with relocation
//!   `0x7950d8: R_X86_64_32S _nv015655rm`, installing `_nv015655rm` into
//!   slot `+0xc28`.
//! - Mask attribution (no overclaim): `0x3e400` has bits `{10, 13, 14, 15, 16,
//!   17}` set. Its intersection with the Kepler mask `0xfb8000` (bits
//!   `{15, 16, 17, 19, 20, 21, 22, 23}`) is exactly Kepler bits `{15, 16, 17}`,
//!   while `0x3e400` also includes non-Kepler bits `{10, 13, 14}`. This is not
//!   the GK104 bit 19 (`0x80000`) branch: bit 19 selection leads to `#2805`'s
//!   `_nv015653rm` on a disjoint branch. Sister `_nv015654rm` shares the bit
//!   logic of `_nv015653rm` and is intentionally out of scope here.
//!
//! `[S]` nouveau and repository cross-reference: GitHub code search for
//! `1371c4 repo:torvalds/linux` returned `total_count = 0`, so nouveau has no
//! literal reference to `0x1371c4`. Nearby `0x1371xx` clock-window context is
//! visible in nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/clk/gk104.c` lines
//! 152-172 (`0x137100` ssel, `0x137160 + idx * 4` ssrc, `0x1371d0` divider).
//! That neighbouring window is context only: the roles of bits 17:16 and bits
//! 1:0 above come solely from the 470 `[A]` instructions, with no invented
//! official bit names. In this repository, `git grep -i 1371c4 origin/master
//! -- src tools` has zero matches, and `MmioOp` is reused from
//! `crate::gpu::legacy_hal`.
//!
//! `[O]` Observed hardware: not executed on hardware; no measured register
//! values are claimed.

use crate::gpu::legacy_hal::MmioOp;

/// Kepler clock-window register accessed by `_nv015655rm`.
/// Spelled `0x1371_c4` to show the 16-bit window and low byte offset.
#[allow(clippy::unusual_byte_groupings)]
pub const CLK_1371C4: u32 = 0x1371_c4;

/// Encodes the four MMIO operations of 470 `_nv015655rm` on `0x1371c4`.
///
/// `first_read` is the value returned by the first `Read32` (`r1`), and
/// `second_read` is the value returned by the second `Read32` (`r2`) after
/// the first `Write32`. Callers must supply the actual second readback value
/// for `second_read`; it must not be assumed to equal `first_read | 0x30000`,
/// because the fourth operation writes `second_read & 0xffff_fffc`, not the
/// locally chained first-write value.
pub const fn kepler_1371c4_rmw_ops(first_read: u32, second_read: u32) -> [MmioOp; 4] {
    [
        MmioOp::Read32 { reg: CLK_1371C4 },
        MmioOp::Write32 {
            reg: CLK_1371C4,
            val: first_read | 0x0003_0000,
        },
        MmioOp::Read32 { reg: CLK_1371C4 },
        MmioOp::Write32 {
            reg: CLK_1371C4,
            val: second_read & 0xffff_fffc,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::unusual_byte_groupings)]
    fn kepler_1371c4_rmw_ops_matches_470_vectors() {
        let cases = [
            (0x0000_0000, 0x0003_0000, 0x0003_0000, 0x0003_0000),
            (0x0003_0003, 0x0003_0003, 0x0003_0003, 0x0003_0000),
            (0x1234_5000, 0x1234_7001, 0x1237_5000, 0x1234_7000),
            (0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_fffc),
            (0xdead_beef, 0xcafe_babe, 0xdeaf_beef, 0xcafe_babc),
            (0xbad0_2000, 0xbad0_3003, 0xbad3_2000, 0xbad0_3000),
            (0x0001_0000, 0x0002_0002, 0x0003_0000, 0x0002_0000),
        ];
        for (first_read, second_read, first_write, second_write) in cases {
            let ops = kepler_1371c4_rmw_ops(first_read, second_read);
            assert_eq!(
                ops,
                [
                    MmioOp::Read32 { reg: CLK_1371C4 },
                    MmioOp::Write32 {
                        reg: CLK_1371C4,
                        val: first_write,
                    },
                    MmioOp::Read32 { reg: CLK_1371C4 },
                    MmioOp::Write32 {
                        reg: CLK_1371C4,
                        val: second_write,
                    },
                ]
            );
            assert_eq!(ops[0], MmioOp::Read32 { reg: 0x1371_c4 });
            assert_eq!(ops[2], MmioOp::Read32 { reg: 0x1371_c4 });
        }
    }
}
