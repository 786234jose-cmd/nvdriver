//! Kepler bus interrupt status `0x1100` bits `0xe` pending predicate: pure value only.
//!
//! Computes `(reg_word & 0xe) != 0` on an already-read `0x1100` word; nothing calls
//! this yet and no register is read, written or cleared here. Only `_nv013946rm`
//! (mask `0xe`) is modelled; its slot sibling `_nv013945rm` (mask `0xc`) is not part
//! of this slice.
//!
//! `[A]` Static analysis of NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv013946rm` (`st_value = 0xdeb70`, size 38 bytes, `[0xdeb70, 0xdeb96)`) makes
//!   exactly one MMIO read and has no MMIO write, loop or indirect call:
//!   `rdi += 0x2910` at `0xdeb74` (MMIO helper sub-object), `r8d = 0` (`0xdeb7b`),
//!   `edx = 0` (`0xdeb7e`), `esi = 0` (`0xdeb80`), `ecx = 0x1100` (`0xdeb82`), then
//!   `call _nv035988rm` at `0xdeb87` (reloc `0xdeb88: R_X86_64_PC32 _nv035988rm-0x4`)
//!   reading `0x1100` into `eax` (read word `v`). It then executes `test al, 0xe`
//!   at `0xdeb8c` (low byte bits 3:1, mask `0x0000_000e`), `setne al` at `0xdeb8e`
//!   (`al = (v & 0xe != 0) ? 1 : 0`), `add rsp, 0x8` at `0xdeb91` and `ret` at
//!   `0xdeb95`.
//! - Return ABI: `setne al` writes only `al` and leaves the upper 24 bits of `eax`
//!   holding bits 24:8 of the MMIO read word. Under the x86-64 SysV ABI callers of a
//!   C `_Bool` function consume only `al`, so `_nv013946rm` is a C `_Bool` predicate,
//!   not a `u32` word-returning helper. This Rust function therefore returns `bool`
//!   (`reg_word & 0xe != 0`) rather than modelling garbage in `eax[31:8]`.
//! - `_nv013946rm` has no `readable_u32` filter: it never rejects `0xffff_ffff` or
//!   `0xbad*` read-back words before testing bits `0xe`.
//! - Installation by `_nv003084rm` into HAL slot `+0x758` (`[rbx+0x758]`): the store
//!   at `0x78315e` (`mov QWORD PTR [rbx+0x758], ...`, reloc `0x783165: R_X86_64_32S
//!   _nv013946rm`) is reached by two verified paths:
//!   1. Direct fall-through: `movzx eax, word [r12+0x10]` at `0x783138`,
//!      `edx = eax; shr dx, 5` at `0x78313e`–`0x783140`, `test dx, dx` at `0x783144`,
//!      `jne 0x783b58` at `0x783147` (requires `dx == 0`), `edx = 1 << chip_bit`
//!      (`0x78314d`–`0x783154`), `and edx, 0x1ffb8000` at `0x783156` and
//!      `je 0x7831af` at `0x78315c` (skips when mask result is zero), then falls
//!      through to `0x78315e`. `0x1ffb8000` has bits
//!      `{15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28}` and is a strict
//!      superset of the Kepler chip mask `0xfb8000` (bits `{15, 16, 17, 19, 20, 21,
//!      22, 23}`): `0x1ffb8000 & 0xfb8000 == 0xfb8000`, but bits 24–28 also cover
//!      Maxwell and other non-Kepler chips. This slot implementation is therefore
//!      shared by Kepler and some other chip families, not GK104-exclusive.
//!   2. Branch into the same store: a non-zero `dx` branch jumps to `0x783b58`,
//!      where `edx = 1` (`mov edx, 1` at `0x783b62`), `ecx = eax` (`0x783b67`) and
//!      `shl edx, cl` (`0x783b69`) compute `edx = 1 << chip_bit`, then
//!      `test edx, 0x3e43f` at `0x783b6b` and `jne 0x78315e` at `0x783b71` jump
//!      directly to the same store at `0x78315e`. `0x3e43f` has bits
//!      `{0, 1, 2, 3, 4, 5, 10, 13, 14, 15, 16, 17}`, intersecting `0xfb8000` only
//!      in bits `{15, 16, 17}` while also containing non-Kepler bits.
//! - Later on that same non-zero-`dx` path, `test edx, 0x23e80000` at `0x783b77`
//!   (`je 0x783bb0` at `0x783b7d`) installs the sister function `_nv013945rm`
//!   (`st_value = 0xe6a00`, also reads `0x1100` but tests `al, 0xc` at `0xe6a1c`)
//!   into slot `+0x758` at `0x783b7f` (reloc `0x783b86`). That `0xc` variant is
//!   deliberately excluded from this module.
//!
//! `[S]` Source comparison and repository cross-reference (hardware bit names come
//! from nouveau `[S]`, not from symbols in the stripped 470 binary):
//! - Linux nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/bus/gf100.c` (verified via
//!   GitHub API):
//!   - `gf100.c:30` defines `gf100_bus_intr`; line 34 computes
//!     `u32 stat = nvkm_rd32(device, 0x001100) & nvkm_rd32(device, 0x001140);`.
//!   - Line 36 tests `if (stat & 0x0000000e)` and reads fault address `0x009084` and
//!     data `0x009088`.
//!   - Lines 44–46 name the three `0xe` bits: bit 1 (`0x0000_0002`) is `"!ENGINE "`,
//!     bit 2 (`0x0000_0004`) is `"PRIVRING "`, bit 3 (`0x0000_0008`) is `"TIMEOUT "`.
//!     Thus `0x1100` is the bus interrupt status register and `0xe` is the standard
//!     `!ENGINE | PRIVRING | TIMEOUT` bus-fault interrupt group.
//!   - Line 49 acknowledges with W1C write `nvkm_wr32(device, 0x001100, (stat &
//!     0x0000000e));`.
//!   - Lines 63–64 in `gf100_bus_init` write `0xffffffff` to `0x001100` and
//!     `0x0000000e` to `0x001140` (`0x1140` is the bus interrupt enable mask).
//! - Enable-mask scope difference (input-context difference, not a value conflict):
//!   nouveau masks `0x1100` with the `0x1140` enable mask before testing `0xe`,
//!   whereas 470 `_nv013946rm` reads `0x1100` alone and tests `& 0xe` without reading
//!   `0x1140`. A future caller that cares about enabled-only interrupts must apply
//!   `0x1140` externally; this predicate reproduces 470's raw-status test only.
//! - Repository consistency: `src/nvidia/src/fifo/reset.rs:110-120` already reads
//!   `0x1100` in the `BusFault` step, tests `raw & 8 != 0` (the `TIMEOUT` bit), W1C
//!   writes `current | 8` back to `0x1100`, sets `s.bus_interrupt_mask |= 0xe` and
//!   writes it to `0x1140`. That matches both nouveau and this predicate's
//!   `0x1100` / `0xe` semantics. `git grep -n "0x1100" origin/master -- src` and
//!   name searches confirmed no existing standalone `0x1100 & 0xe` predicate.
//!
//! `[O]` Observed hardware behavior: none recorded here. This pure-value predicate
//! has not been executed on hardware and no live `0x1100` read-back was captured for
//! this slice.
//!
//! `readable_u32` policy: this predicate takes `reg_word` as an already-read word
//! and faithfully reproduces 470's unfiltered `(reg_word & 0xe) != 0` for every `u32`
//! (infallible `bool`, no `Option`). It deliberately does not filter `0xffff_ffff`
//! (returns `true`) or `0xbad*` bus-error patterns (returns according to bits 3:1:
//! `0xbad0_0000` -> `false`, `0xbad0_0008` -> `true`). Whether a future runtime
//! caller rejects such words or masks with `0x1140` belongs outside this layer.
//!
//! Untested scope (intentionally out of scope for this pure-value slice):
//! - real hardware `0x1100` read-back values and interrupt delivery behaviour;
//! - whether a future caller should additionally apply `0x1140` enable-mask state
//!   or perform W1C acknowledgement writes to `0x1100` (and fault reads of
//!   `0x9084`/`0x9088`);
//! - sister HAL variant `_nv013945rm` (mask `0xc`) and when each slot `+0x758`
//!   variant is dispatched by 470 callers;
//! - runtime wiring (there is intentionally no runtime caller yet).

/// Mask of the bus interrupt status bits tested by `_nv013946rm` in `0x1100`.
///
/// Corresponds to nouveau's `!ENGINE` (bit 1, `0x2`), `PRIVRING` (bit 2, `0x4`) and
/// `TIMEOUT` (bit 3, `0x8`) bus fault bits (`gf100.c:36,44-46`).
pub const BUS_IRQ_1100_MASK_0E: u32 = 0x0000_000e;

/// Returns `true` when any of bits `3:1` (`0xe`) is set in `reg_word` (`0x1100`).
///
/// Matches 470 `_nv013946rm`'s `test al, 0xe; setne al` on a C `_Bool` result, with
/// no `readable_u32` filtering and no `0x1140` enable-mask read. Pure value only.
pub const fn kepler_bus_irq_1100_pending(reg_word: u32) -> bool {
    (reg_word & BUS_IRQ_1100_MASK_0E) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_pending_vectors() {
        for (v, expected) in [
            // No interrupt pending.
            (0x0000_0000, false),
            // Bit 0 (0x1) is outside 0xe: alone it does not trigger.
            (0x0000_0001, false),
            // Bit 1 !ENGINE alone triggers.
            (0x0000_0002, true),
            // Bit 2 PRIVRING alone triggers.
            (0x0000_0004, true),
            // Bit 3 TIMEOUT alone triggers.
            (0x0000_0008, true),
            // All three bits set triggers.
            (0x0000_000e, true),
            // Bit 4 is not part of 0xe.
            (0x0000_0010, false),
            // Low-byte upper nibble (bits 7:4) is ignored.
            (0x0000_00f0, false),
            // High 28 bits all set but bits 1-3 zero still returns false.
            (0xffff_fff0, false),
            // All ones is not filtered by readable_u32 and returns bool true.
            (0xffff_ffff, true),
            // 0xbad* bus-error-shaped words are not filtered; bits 1-3 are zero.
            (0xbad0_0000, false),
            // 0xbad* word with bit 3 set still returns true by bit value.
            (0xbad0_0008, true),
            // Non-zero upper bits with 0x5670 low word: 0x70 has bits 1-3 clear.
            (0x1234_5670, false),
            // Low 0x7f has non-zero bits 3:1.
            (0x1234_567f, true),
        ] {
            assert_eq!(kepler_bus_irq_1100_pending(v), expected);
        }
    }

    #[test]
    fn depends_only_on_low_byte_bits_3_to_1() {
        for hi in [0u32, 1, 0x1234_0000, 0xffff_fff0] {
            for lo in 0u8..=255 {
                let v = hi | u32::from(lo);
                assert_eq!(kepler_bus_irq_1100_pending(v), (lo & 0x0e) != 0);
            }
        }
    }
}
