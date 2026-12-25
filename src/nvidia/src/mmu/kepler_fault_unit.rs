//! Kepler GK10x PFIFO MMU fault unit record decode (pure values only).
//!
//! Only builds values; nothing calls it yet / no register access changed.
//!
//! `[A]` 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv003105rm` (FIFO sub-HAL installer) stores `_nv020698rm` into slot `+0xc48`
//!   at `0x8990e5` (`R_X86_64_32S _nv020698rm` at `0x8990ec`). The Kepler fallthrough
//!   is guarded by `shr dx, 5` / `test dx, dx` / `jne` (`0x8990c3`-`0x8990ca`, index 0
//!   only), then `mov edx, 1` / `shl edx, cl` and `0x8990d9: test edx, 0xfb8000` with
//!   `0x8990df: je 0x89acc0` jumping away when `(1 << chip_bit) & 0xfb8000` is zero.
//! - `_nv020698rm` (`st_value = 0x3d2690`, 207 B, `[0x3d2690, 0x3d275f)`, ending with
//!   the 5-byte tail `jmp` at `0x3d275a`; symbol sizes from `LC_ALL=C readelf -sW`,
//!   instructions from `objdump -dr -M intel`): with
//!   `r15d = unit << 4` (`shl r15d, 4` at `0x3d26b5`) it calls `_nv035988rm` (MMIO read,
//!   offset in `ecx`, result in `eax`) in this exact order:
//!   1. `0x280c + unit*0x10` (`lea ecx, [r15+0x280c]` at `0x3d26bd`, call `0x3d26c7`),
//!      kept in `r12d` (`mov r12d, eax` at `0x3d26dd`): the `type` word;
//!   2. `0x2808 + unit*0x10` (`lea ecx, [r15+0x2808]` at `0x3d26cc`, call `0x3d26e0`),
//!      stored to `[out+0x4]` (`0x3d26ec`): `vahi`;
//!   3. `0x2804 + unit*0x10` (`lea ecx, [r15+0x2804]` at `0x3d26e5`, call `0x3d26f9`),
//!      stored to `[out+0x0]` (`0x3d26fe`): `valo`.
//! - From `type` it writes: `out+0x1c` (u32) = `unit` (`0x3d2703`), `out+0x08` =
//!   `type & 0xf` (`0x3d2707`-`0x3d270a`), `out+0x0c` = `(type >> 8) & 0x1f`
//!   (`0x3d2723`-`0x3d2731`), `out+0x10` (u8) = `((type >> 6) ^ 1) & 1` (`shr 6`,
//!   `xor 1`, `and 1` at `0x3d2710`-`0x3d2719`), and `out+0x18` = `(type >> 7) & 1`
//!   (`0x3d271f`-`0x3d272d`). `out+0x14` is never written (C padding). Normal exit
//!   at `0x3d2734`-`0x3d273d` is a void `ret`; there are no MMIO writes. The
//!   `out == NULL` branch (`0x3d26a2` -> `0x3d2740`) logs via `_nv032177rm` and tail
//!   jumps to `_nv031507rm` for an error status; a value-returning API has no such
//!   pointer case. (The clean-room lifter stops at the first relocatable `call`;
//!   the full 207-byte body above was verified with relocation-annotated objdump.)
//!
//! `[S]` nouveau Linux master `drivers/gpu/drm/nouveau/nvkm/engine/fifo/gf100.c`
//! `gf100_fifo_intr_mmu_fault_unit` (lines 691-713; verified at commit
//! `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`; `gk104`/`gm107`/`gp100` share it):
//! <https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/drivers/gpu/drm/nouveau/nvkm/engine/fifo/gf100.c#L691-L713>
//! - Same register block (`0x2804` valo, `0x2808` vahi, `0x280c` type, stride
//!   `0x10`), address halves (`valo`/`vahi`), `reason = type & 0xf`, `client =
//!   (type >> 8) & 0x1f`, `access = (type >> 7) & 1`, and `engine`/`unit`.
//! - Deliberate differences from nouveau (kept as 470 does them, not "fixed"):
//!   1. 470 does not read `0x2800` (`inst`), so no `inst` is returned here. nouveau
//!      reads `inst, valo, vahi, type`; 470 reads `type, vahi, valo`.
//!   2. 470 does not extract `gpc` (`type` bits 28:24); bits 31:24 are ignored here.
//!   3. nouveau sets `info.hub = (type & 0x40) >> 6` (non-inverted), whereas 470's
//!      `out+0x10` byte is `((type >> 6) ^ 1) & 1`. It is named `non_hub` because its
//!      polarity is opposite to nouveau's `info.hub` (470 field name unknown).
//!   4. 470 computes register offsets with wrapping 32-bit `shl`/`lea` and keeps raw
//!      `_nv035988rm` words. `fault_unit_regs` instead returns `None` on u32 offset
//!      overflow, and `decode_fault_unit` decodes every `u32` verbatim (including
//!      `0xffff_ffff`) without `legacy_hal::readable_u32`, which is only for BAR0
//!      MMIO read-back words, never for pure values or computed addresses.
//!
//! `[O]` No observed `0x2804`/`0x2808`/`0x280c` MMU fault words for an NVS 510
//! (GK107) or GTX 675MX (GK104M) were found in `reports/` or `analysis/`, and this
//! code was not run on hardware. The measured words in `fifo/kepler_channel.rs`
//! (`0x8002000`, `0x40108`, etc.) are channel start/status tests, not fault records.
//!
//! Untested / out of scope by design: real GPU fault triggering, enumerating pending
//! units from `0x259c` (nouveau's caller iterates set bits of `0x259c`), the `0x2800`
//! instance word, `gpc`, fault replay/clear (`0x259c` W1C), interrupt or multi-engine
//! concurrency, and runtime/probe/IRQ wiring (Kepler's `-EOPNOTSUPP` is unchanged).

/// `NV_PFIFO_FAULT_TYPE` base: 470 reads this first (`type`).
pub const MMU_FAULT_TYPE_BASE: u32 = 0x280c;
/// `NV_PFIFO_FAULT_VA_HI` base: 470 reads this second (`info.addr >> 32` in nouveau).
pub const MMU_FAULT_VA_HI_BASE: u32 = 0x2808;
/// `NV_PFIFO_FAULT_VA_LO` base: 470 reads this third (`info.addr & 0xffff_ffff` in nouveau).
pub const MMU_FAULT_VA_LO_BASE: u32 = 0x2804;
/// Per-unit stride of the PFIFO MMU fault unit registers.
pub const MMU_FAULT_UNIT_STRIDE: u32 = 0x10;

/// Builds the three register offsets in 470's exact read order `[type, vahi, valo]`.
///
/// Returns `None` when `unit * 0x10` or any `+ base` addition overflows `u32`
/// (470's `shl`/`lea` wrap silently). Like `_nv020698rm` itself, it imposes no
/// hardware `unit` count limit. Uses `checked_mul`, not `checked_shl`, because
/// `checked_shl(4)` only checks the shift amount and would wrap `0x1000_0000` to 0.
pub const fn fault_unit_regs(unit: u32) -> Option<[u32; 3]> {
    let offset = match unit.checked_mul(MMU_FAULT_UNIT_STRIDE) {
        Some(offset) => offset,
        None => return None,
    };
    let type_reg = match offset.checked_add(MMU_FAULT_TYPE_BASE) {
        Some(reg) => reg,
        None => return None,
    };
    let vahi_reg = match offset.checked_add(MMU_FAULT_VA_HI_BASE) {
        Some(reg) => reg,
        None => return None,
    };
    let valo_reg = match offset.checked_add(MMU_FAULT_VA_LO_BASE) {
        Some(reg) => reg,
        None => return None,
    };
    Some([type_reg, vahi_reg, valo_reg])
}

/// Decoded fields written by 470 `_nv020698rm` (`out` byte offsets in comments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeplerFaultUnitInfo {
    /// `out+0x00`: raw `valo` word (`0x2804 + unit*0x10`).
    pub addr_lo: u32,
    /// `out+0x04`: raw `vahi` word (`0x2808 + unit*0x10`).
    pub addr_hi: u32,
    /// `out+0x08`: `type & 0xf` (nouveau `reason`).
    pub reason: u32,
    /// `out+0x0c`: `(type >> 8) & 0x1f` (nouveau `client`).
    pub client: u32,
    /// `out+0x10` (u8): `((type >> 6) ^ 1) & 1`, inverted relative to nouveau `info.hub`.
    pub non_hub: u8,
    /// `out+0x18`: `(type >> 7) & 1` (nouveau `access`).
    pub access: u32,
    /// `out+0x1c`: `unit` unchanged (nouveau `engine`).
    pub unit: u32,
}

/// Purely decodes the three words read by 470 `_nv020698rm` (passed in read order
/// `type`, `vahi`, `valo`). Every bit pattern is decoded verbatim; no `inst` (`0x2800`)
/// and no `gpc` (bits 28:24) are produced, and `out+0x14` was unwritten C padding.
pub const fn decode_fault_unit(
    unit: u32,
    type_word: u32,
    vahi_word: u32,
    valo_word: u32,
) -> KeplerFaultUnitInfo {
    KeplerFaultUnitInfo {
        addr_lo: valo_word,
        addr_hi: vahi_word,
        reason: type_word & 0xf,
        client: (type_word >> 8) & 0x1f,
        non_hub: (((type_word >> 6) ^ 1) & 1) as u8,
        access: (type_word >> 7) & 1,
        unit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_offsets_follow_470_read_order() {
        assert_eq!(fault_unit_regs(0), Some([0x280c, 0x2808, 0x2804]));
        assert_eq!(fault_unit_regs(1), Some([0x281c, 0x2818, 0x2814]));
        assert_eq!(fault_unit_regs(0x123), Some([0x3a3c, 0x3a38, 0x3a34]));
    }

    #[test]
    fn register_offsets_accept_largest_non_overflowing_unit() {
        assert_eq!(
            fault_unit_regs(0x0fff_fd7f),
            Some([0xffff_fffc, 0xffff_fff8, 0xffff_fff4])
        );
    }

    #[test]
    fn register_offsets_reject_u32_overflow() {
        // 0x0fff_fd80 * 16 = 0xffff_d800; + 0x280c = 0x1_0000_000c.
        assert_eq!(fault_unit_regs(0x0fff_fd80), None);
        // unit << 4 fits (0xffff_fff0), but adding 0x280c overflows.
        assert_eq!(fault_unit_regs(0x0fff_ffff), None);
        // unit << 4 itself overflows; checked_shl(4) would wrongly return Some(0).
        assert_eq!(fault_unit_regs(0x1000_0000), None);
        assert_eq!(fault_unit_regs(u32::MAX), None);
    }

    #[test]
    fn decodes_typical_fault_unit_words() {
        assert_eq!(
            decode_fault_unit(3, 0x0012_1dd5, 0x1234_5678, 0x9abc_def0),
            KeplerFaultUnitInfo {
                addr_lo: 0x9abc_def0,
                addr_hi: 0x1234_5678,
                reason: 5,
                client: 29,
                non_hub: 0,
                access: 1,
                unit: 3,
            }
        );
    }

    #[test]
    fn bit6_non_hub_is_inverted_and_bit7_access_is_independent() {
        let hub_bit = decode_fault_unit(0, 0x40, 0, 0);
        assert_eq!((hub_bit.non_hub, hub_bit.access), (0, 0));

        let access_bit = decode_fault_unit(0, 0x80, 0, 0);
        assert_eq!((access_bit.non_hub, access_bit.access), (1, 1));

        let zero = decode_fault_unit(0, 0, 0, 0);
        assert_eq!(
            (zero.non_hub, zero.access, zero.reason, zero.client),
            (1, 0, 0, 0)
        );
    }

    #[test]
    fn gpc_and_upper_type_bits_are_ignored() {
        assert_eq!(
            decode_fault_unit(7, 0xff00_0000, 0x11, 0x22),
            decode_fault_unit(7, 0, 0x11, 0x22)
        );
    }

    #[test]
    fn pure_decode_preserves_all_ones_and_arbitrary_words() {
        assert_eq!(
            decode_fault_unit(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            KeplerFaultUnitInfo {
                addr_lo: u32::MAX,
                addr_hi: u32::MAX,
                reason: 0xf,
                client: 0x1f,
                non_hub: 0,
                access: 1,
                unit: u32::MAX,
            }
        );
        let raw = decode_fault_unit(0x1000_0000, 0xdead_beef, 0xdead_beef, 0xdead_beef);
        assert_eq!((raw.addr_hi, raw.addr_lo), (0xdead_beef, 0xdead_beef));
        assert_eq!(
            (raw.reason, raw.client, raw.non_hub, raw.access),
            (15, 30, 0, 1)
        );
    }
}
