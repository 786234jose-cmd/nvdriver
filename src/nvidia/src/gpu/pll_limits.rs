//! PLL limits: the per-domain `u32` arrays a clock object keeps at +0x810 (one pointer per clock
//! domain, at most index +0x808), as 580.178.04 fills them from its defaults and from the VBIOS
//! PLL information table, and reads them back for the PLL searches ([`mclk_pll`]'s
//! `ClockInputs::limit`).
//!
//! Original functions reproduced \[A\] (Ghidra, instruction-checked where the decompiler drops
//! arguments; workspace notes `trace/pll-limits*.c`, `trace/pll-limits-asm.txt`):
//! - `_nv020544rm` ([`PllLimits::with_defaults`]): index bound 0x1d, then domain 0's defaults.
//! - `_nv021124rm` ([`PllLimits::set`]): allocates a domain's array zeroed on its first write
//!   (even when the index is out of range), then stores the value if the index is in range.
//! - `_nv020419rm` ([`PllLimits::get`]): index out of range gives 0; a domain with no array
//!   reads domain 0's; no domain-0 array gives 0.
//! - `_nv000176rm` ([`domain_for_entry_id`]): PLL information table entry id → clock domain.
//! - `_nv000280rm`, table version 0x40 ([`PllLimits::apply_pll_info_table`]). The table offset
//!   is the VBIOS object's +0x36c word (`_nv060074rm`), the BIT 'C' PLL information pointer
//!   ([`BitClockPtrs::pll_info_ptr`]). Formats, as stock passes them to its unpacker
//!   (`_nv060179rm`, here [`bios_unpack_data`]):
//!   - header `"5b"`: version, header size, entry size, entry count, record size;
//!   - entry `"1b1w1d2w1b2w"` (entry size 0x10 and up), `"1b1w1d2w"` (11 to 15),
//!     `"1b1w1d1w"` (9 or 10): id, record pointer, register, two clock words in MHz,
//!     record count (1 when the format has no such byte), two more clock words in MHz;
//!   - record `"4w6b1w"` (record size 0x10 and up) or `"4w6b"`: four frequencies in MHz, six
//!     byte limits, flags.
//!
//! Where each value lands, for record `r` of an entry (MHz words are stored × 1000, in kHz):
//!
//! | Index | From |
//! |---|---|
//! | `r`, `r+2`, `r+4`, `r+6` | record words 0-3 (× 1000) |
//! | `r+8`, `r+10`, `r+0xc`, `r+0xe` | record bytes 0-3 |
//! | 0x10, 0x11 | record bytes 4, 5 (the last record wins) |
//! | `r+0x1a` | record flags & 0x1ff, only when flags bit 9 is set |
//! | 0x13, 0x12 | entry words 1, 2 (× 1000) |
//! | 0x1c, 0x1d | entry words 3, 4 (× 1000) |
//!
//! What each index means is not derived here (the searches name the ones they use).
//!
//! Which path a chip takes (clock construction `_nv021153rm`) \[A\] \[A-emu\]: with clock object
//! +0x7e6 clear and no limits yet (+0x808 == 0) it runs `_nv020543rm`: defaults, then the parse
//! if +0x7df is set, then chip HAL +0x130, then the `FminVCO` / `FmaxVCO` registry keys (domain
//! 0, indices 0 and 2, MHz), then, when +0x7d9 is set, assert-only checks of domains 0xa..=0xd
//! (loop variable minus one compared with 10..=13). The flags come from
//! the clock property setter `_nv005774rm` (called with the clock HAL binder from
//! `_nv006448rm`); emulated with chip HAL index 0x1a it leaves +0x7df = 1 and +0x7e6 = 0, and
//! GM200's HAL +0x130 is `_nv020666rm`, which returns 0 and does nothing. So on GM200 the limits
//! are [`PllLimits::gm200_from_vbios`]: the defaults and the table, unless those registry keys
//! are set. (GV100 gets +0x7e6 = 1 and the other path, `_nv020677rm`.)
//!
//! Not reproduced: table version 0x50 (it also registers each PLL with the clock object at
//! +0x1678 through `_nv020672rm`); it returns [`NOT_PORTED`]. Nor the registry overrides.
//!
//! A version byte past the end of the image: stock's unpacker (`_nv000068rm`) \[D\] zeroes its
//! output and fails, so the version reads as 0, an unknown version, and the parse reports
//! success having applied nothing; this module does the same.
//!
//! Divergences: domains past [`DOMAINS`] are ignored on write and read domain 0 (stock indexes
//! past its pointer array; `_nv000176rm` never returns one). Table, entry and record offsets
//! are added in 32 bits as stock does, but the bounds check cannot wrap (stock's
//! `size < offset + len` can, for offsets near `u32::MAX`).
//!
//! Kernel use: [`PllLimits`] is about 2.2 KiB. Before it is wired into the module it must live
//! in heap or clock-object storage and be initialised in place (the module gate forbids large
//! stack frames and the `memset`/`memcpy` that by-value moves of it emit); the by-value
//! [`PllLimits::with_defaults`] / [`PllLimits::gm200_from_vbios`] are for offline use and tests.
//!
//! [`mclk_pll`]: crate::gpu::mclk_pll
//! [`BitClockPtrs::pll_info_ptr`]: crate::gpu::rom_bit::BitClockPtrs::pll_info_ptr

use crate::gpu::rom_bit::bios_unpack_data;
use nv_rs_abi::NvStatus;

/// Highest limit index (clock object +0x808, set by `_nv020544rm`).
pub const MAX_INDEX: u32 = 0x1d;
/// Limits per domain.
pub const SLOTS: usize = MAX_INDEX as usize + 1;
/// Domains kept: `_nv000176rm` returns at most 0x11.
pub const DOMAINS: usize = 0x12;

/// Stock's status when the VBIOS has no PLL information table (`NV_ERR_NOT_SUPPORTED`).
pub const NO_TABLE: NvStatus = NvStatus(0x56);
/// Stock's status for a table version above 0x50.
pub const BAD_VERSION: NvStatus = NvStatus(0xffff);
/// nvidia_rs only: table version 0x50, which stock parses but this module does not. Not 0x56:
/// stock callers (`_nv020677rm`) read 0x56 as "no table" and go on.
pub const NOT_PORTED: NvStatus = NvStatus(0xffff_fffd);

/// Domain 0's defaults, `(index, value)` in `_nv020544rm`'s order.
pub const DOMAIN0_DEFAULTS: [(u32, u32); 25] = [
    (0, 500_000),
    (2, 1_000_000),
    (1, 500_000),
    (3, 1_000_000),
    (4, 25_000),
    (6, 50_000),
    (5, 25_000),
    (7, 50_000),
    (8, 1),
    (10, 0xff),
    (9, 1),
    (0xb, 0x1f),
    (0xc, 1),
    (0xe, 0xff),
    (0xd, 1),
    (0xf, 0x1f),
    (0x10, 1),
    (0x11, 0x3f),
    (0x12, 0xc5c1),
    (0x13, 810_000),
    (0x14, 0),
    (0x1a, 0),
    (0x1b, 0),
    (0x1c, 500_000),
    (0x1d, 1_000_000),
];

/// `_nv000176rm`: the clock domain of a PLL information table entry id, 0 for an unknown id.
pub const fn domain_for_entry_id(id: u32) -> u32 {
    match id {
        0x04 => 1,
        0x07 => 10,
        0x08 => 0xb,
        0x0a => 0xc,
        0x0b => 0xd,
        0x0c => 0xe,
        0x0d => 3,
        0x0e => 0x10,
        0x0f => 0x11,
        0x41 => 8,
        0x42 => 9,
        0x80 => 4,
        0x81 => 5,
        0x82 => 6,
        0x83 => 7,
        _ => 0,
    }
}

/// The PLL limits of one clock object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PllLimits {
    domains: [Option<[u32; SLOTS]>; DOMAINS],
}

impl PllLimits {
    /// `_nv020544rm`: domain 0's defaults, no other domain.
    pub fn with_defaults() -> Self {
        let mut limits = Self {
            domains: [None; DOMAINS],
        };
        for (index, value) in DOMAIN0_DEFAULTS {
            limits.set(0, index, value);
        }
        limits
    }

    /// `_nv020543rm` as GM200 runs it (see the module notes): the defaults, then the PLL
    /// information table at `table` in `image`. The status is the parse's.
    pub fn gm200_from_vbios(image: &[u8], table: u32) -> (Self, NvStatus) {
        let mut limits = Self::with_defaults();
        let status = limits.apply_pll_info_table(image, table);
        (limits, status)
    }

    /// `_nv021124rm(clk, domain, index, value)`.
    pub fn set(&mut self, domain: u32, index: u32, value: u32) {
        let Some(slot) = self.domains.get_mut(domain as usize) else {
            return;
        };
        let array = slot.get_or_insert([0; SLOTS]);
        if index <= MAX_INDEX {
            array[index as usize] = value;
        }
    }

    /// `_nv020419rm(clk, domain, index)`.
    pub fn get(&self, domain: u32, index: u32) -> u32 {
        if index > MAX_INDEX {
            return 0;
        }
        let own = self.domains.get(domain as usize).and_then(Option::as_ref);
        own.or(self.domains[0].as_ref())
            .map_or(0, |array| array[index as usize])
    }

    /// Whether `domain` has its own array (written at least once).
    pub fn has_domain(&self, domain: u32) -> bool {
        matches!(self.domains.get(domain as usize), Some(Some(_)))
    }

    /// `_nv000280rm`: applies the VBIOS PLL information table at `table` (offset in `image`,
    /// the PCI ROM image that BIT pointers count from; 0 when the VBIOS has none).
    ///
    /// Version 0x40 always reports success, as stock does, also when a header check stops it
    /// early or an entry is skipped (unreadable, unknown id) or cut short (unreadable record).
    pub fn apply_pll_info_table(&mut self, image: &[u8], table: u32) -> NvStatus {
        if table == 0 {
            return NO_TABLE;
        }
        let mut version = [0u32; 1];
        if !unpack(image, table, b"b", &mut version) {
            return NvStatus::OK;
        }
        match version[0] {
            0x40 => {
                self.apply_v40(image, table);
                NvStatus::OK
            }
            0x50 => NOT_PORTED,
            v if v > 0x50 => BAD_VERSION,
            _ => NvStatus::OK,
        }
    }

    fn apply_v40(&mut self, image: &[u8], table: u32) {
        let mut header = [0u32; 5];
        if !unpack(image, table, b"5b", &mut header) {
            return;
        }
        let [_, header_size, entry_size, count, record_size] = header;
        if header_size < 5 || entry_size < 9 || record_size < 0xe || count >= 0x20 {
            return;
        }
        let entry_fmt: &[u8] = if entry_size >= 0x10 {
            b"1b1w1d2w1b2w"
        } else if entry_size > 10 {
            b"1b1w1d2w"
        } else {
            b"1b1w1d1w"
        };
        let record_fmt: &[u8] = if record_size > 0xf {
            b"4w6b1w"
        } else {
            b"4w6b"
        };
        for i in 0..count {
            let mut entry = [0u32; 8];
            entry[5] = 1;
            let offset = table
                .wrapping_add(header_size)
                .wrapping_add(i.wrapping_mul(entry_size));
            if !unpack(image, offset, entry_fmt, &mut entry) {
                continue;
            }
            let [id, records, _register, w1, w2, record_count, w3, w4] = entry;
            let domain = domain_for_entry_id(id);
            if domain == 0 {
                continue;
            }
            self.set(domain, 0x13, w1.wrapping_mul(1000));
            self.set(domain, 0x12, w2.wrapping_mul(1000));
            self.set(domain, 0x1d, w4.wrapping_mul(1000));
            self.set(domain, 0x1c, w3.wrapping_mul(1000));
            // Stock asserts record_count <= 2 and goes on.
            let mut record_offset = 0u32;
            for r in 0..record_count {
                let mut rec = [0u32; 11];
                if !unpack(
                    image,
                    records.wrapping_add(record_offset),
                    record_fmt,
                    &mut rec,
                ) {
                    break;
                }
                self.set(domain, r, rec[0].wrapping_mul(1000));
                self.set(domain, r + 2, rec[1].wrapping_mul(1000));
                self.set(domain, r + 4, rec[2].wrapping_mul(1000));
                self.set(domain, r + 6, rec[3].wrapping_mul(1000));
                self.set(domain, r + 8, rec[4]);
                self.set(domain, r + 10, rec[5]);
                self.set(domain, r + 0xc, rec[6]);
                self.set(domain, r + 0xe, rec[7]);
                self.set(domain, 0x11, rec[9]);
                self.set(domain, 0x10, rec[8]);
                if rec[10] & 0x200 != 0 {
                    self.set(domain, r + 0x1a, rec[10] & 0x1ff);
                }
                record_offset = record_offset.wrapping_add(record_size);
            }
        }
    }
}

/// `_nv060179rm(bios, dst, offset, 0, fmt)` succeeding.
fn unpack(image: &[u8], offset: u32, fmt: &[u8], dst: &mut [u32]) -> bool {
    image
        .get(offset as usize..)
        .is_some_and(|src| bios_unpack_data(fmt, src, dst).is_ok())
}

#[cfg(test)]
#[path = "pll_limits_tests.rs"]
mod tests;
