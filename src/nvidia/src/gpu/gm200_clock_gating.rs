//! Opt-in GM200 BLCG/SLCG and ELCG clock-gating helpers (#1750).
//!
//! - BLCG/SLCG tables come from [`super::clock_gating_gm200_tables`] (extracted from stock
//!   `580.178.04` in #1791).
//! - ELCG slot initialization and enable/disable bit patterns match stock `580.178.04`
//!   `_nv019186rm` (`0x20200..=0x2025c`, idle filters `0x20288`/`0x2028c`) and `_nv019184rm`
//!   (verified offline against `580.178.04` on #1750 and measured on Tesla M40 24 GB silicon:
//!   94 W -> ~68 W idle at 1113/3505 MHz, 53 W at 810/3004 MHz boot voltage).
//!
//! Every mode is opt-in (default `0` = no register reads or writes).

use super::{
    bar0_poll::is_pri_fault_word,
    clock_gating_gm200_tables::{BLCG, SLCG},
    registers::RegisterIo,
};

/// Active GM200 engine/subsystem clock-gating table IDs (15 tables).
pub const ACTIVE_CG_TABLES: &[u32] = &[
    0x1000, 0x2000, 0x2_0000, 0x10_0000, 0x10_4000, 0x10_5000, 0x10_6000, 0x10_a000, 0x10_f000,
    0x13_b000, 0x14_0000, 0x40_0000, 0x40_0001, 0x40_0002, 0x40_0003,
];

/// All 19 powered GM200 clock-gating table IDs (adds XVE `0x0`, `0x8b000`, `0x10c000`,
/// and PLTCG `0x120000` on top of [`ACTIVE_CG_TABLES`]).
pub const ALL_POWERED_CG_TABLES: &[u32] = &[
    0x0, 0x1000, 0x2000, 0x2_0000, 0x8_b000, 0x10_0000, 0x10_4000, 0x10_5000, 0x10_6000, 0x10_a000,
    0x10_c000, 0x10_f000, 0x12_0000, 0x13_b000, 0x14_0000, 0x40_0000, 0x40_0001, 0x40_0002,
    0x40_0003,
];

/// Upper bound on saved BLCG registers across all 19 GM200 tables (88 entries in `BLCG`).
pub const BLCG_MAX_SAVED: usize = 96;

/// Base of the 24 GM200 ELCG slot control registers (`NV_THERM_GATE_CTRL(0..24)`).
pub const ELCG_SLOT_BASE: u32 = 0x02_0200;
/// Number of ELCG slot registers initialized by stock `_nv019186rm`.
pub const ELCG_SLOT_COUNT: usize = 24;
/// Number of leading slots enabled in `ElcgMode::StockFirstEight` (stock divergence SD-279:
/// stock derives active engine slots from `NV_PTOP_DEVICE_INFO` `0x22700` bits 29:26).
pub const ELCG_STOCK_ENABLED_SLOTS: usize = 8;
/// Idle filter registers cleared to `0` by stock `_nv019186rm`.
pub const ELCG_IDLE_FILTER_0: u32 = 0x02_0288;
pub const ELCG_IDLE_FILTER_1: u32 = 0x02_028c;

/// Opt-in BLCG/SLCG mode selected by module parameter `gm200_cg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgMode {
    Off = 0,
    ActiveBoth = 1,
    ActiveBlcg = 2,
    ActiveSlcg = 3,
    AllPoweredBoth = 4,
}

impl CgMode {
    pub const fn from_param(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::ActiveBoth),
            2 => Some(Self::ActiveBlcg),
            3 => Some(Self::ActiveSlcg),
            4 => Some(Self::AllPoweredBoth),
            _ => None,
        }
    }

    pub const fn do_blcg(self) -> bool {
        matches!(
            self,
            Self::ActiveBoth | Self::ActiveBlcg | Self::AllPoweredBoth
        )
    }

    pub const fn do_slcg(self) -> bool {
        matches!(
            self,
            Self::ActiveBoth | Self::ActiveSlcg | Self::AllPoweredBoth
        )
    }

    pub const fn tables(self) -> &'static [u32] {
        match self {
            Self::Off => &[],
            Self::AllPoweredBoth => ALL_POWERED_CG_TABLES,
            Self::ActiveBoth | Self::ActiveBlcg | Self::ActiveSlcg => ACTIVE_CG_TABLES,
        }
    }
}

/// Opt-in ELCG mode selected by module parameter `gm200_elcg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElcgMode {
    Off = 0,
    EnableAll = 1,
    DumpOnly = 2,
    InitOnly = 3,
    StockFirstEight = 4,
}

impl ElcgMode {
    pub const fn from_param(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::EnableAll),
            2 => Some(Self::DumpOnly),
            3 => Some(Self::InitOnly),
            4 => Some(Self::StockFirstEight),
            _ => None,
        }
    }

    pub const fn writes_hardware(self) -> bool {
        matches!(
            self,
            Self::EnableAll | Self::InitOnly | Self::StockFirstEight
        )
    }
}

/// Saved BLCG register baseline for reverse-order teardown restoration.
#[derive(Debug, Clone, Copy)]
pub struct BlcgSaved {
    pub mode: u32,
    pub count: usize,
    pub regs: [u32; BLCG_MAX_SAVED],
    pub orig: [u32; BLCG_MAX_SAVED],
}

impl BlcgSaved {
    pub const fn zeroed() -> Self {
        Self {
            mode: 0,
            count: 0,
            regs: [0; BLCG_MAX_SAVED],
            orig: [0; BLCG_MAX_SAVED],
        }
    }
}

/// Saved ELCG slot and idle-filter baseline for reverse-order teardown restoration.
#[derive(Debug, Clone, Copy)]
pub struct ElcgSaved {
    pub mode: u32,
    pub mask: u32,
    pub orig: [u32; ELCG_SLOT_COUNT],
    pub r288_ok: bool,
    pub r28c_ok: bool,
    pub r288: u32,
    pub r28c: u32,
}

impl ElcgSaved {
    pub const fn zeroed() -> Self {
        Self {
            mode: 0,
            mask: 0,
            orig: [0; ELCG_SLOT_COUNT],
            r288_ok: false,
            r28c_ok: false,
            r288: 0,
            r28c: 0,
        }
    }
}

/// Combined heap-allocated GM200 clock-gating baseline for one active runtime session.
#[derive(Debug, Clone, Copy)]
pub struct Gm200CgState {
    pub blcg: BlcgSaved,
    pub elcg: ElcgSaved,
}

/// Stock `_nv019186rm` ELCG slot init transformation (`0x20200..=0x2025c`).
#[inline]
pub const fn elcg_init_value(v: u32) -> u32 {
    (v & 0xff00_00cc) | 0x0000_2210
}

/// Stock `_nv019184rm` ELCG enable transformation for one slot.
#[inline]
pub const fn elcg_enable_value(v: u32) -> u32 {
    (v & !0x33) | 0x01
}

/// Stock `_nv019184rm` ELCG disable transformation for one slot.
#[inline]
pub const fn elcg_disable_value(v: u32) -> u32 {
    (v & !0x33) | 0x10
}

/// Applies opt-in GM200 BLCG and/or SLCG tables, saving every non-faulting BLCG register
/// baseline into `saved` before overwriting it. Returns the number of register writes issued.
pub fn apply_blcg_slcg<I: RegisterIo>(io: &mut I, mode: CgMode, saved: &mut BlcgSaved) -> u32 {
    saved.mode = mode as u32;
    saved.count = 0;
    if mode == CgMode::Off {
        return 0;
    }
    let do_blcg = mode.do_blcg();
    let do_slcg = mode.do_slcg();
    let mut writes = 0u32;
    for &tbl in mode.tables() {
        if do_blcg {
            if let Some((_, entries)) = BLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, val) in *entries {
                    let Ok(orig) = io.read32(reg) else {
                        continue;
                    };
                    if is_pri_fault_word(orig) {
                        continue;
                    }
                    if saved.count >= BLCG_MAX_SAVED {
                        break;
                    }
                    if io.write32(reg, val).is_ok() {
                        saved.regs[saved.count] = reg;
                        saved.orig[saved.count] = orig;
                        saved.count += 1;
                        writes = writes.saturating_add(1);
                    }
                }
            }
        }
        if do_slcg {
            if let Some((_, entries)) = SLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, first, _) in *entries {
                    if io.write32(reg, first).is_ok() {
                        writes = writes.saturating_add(1);
                    }
                }
            }
        }
    }
    writes
}

/// Restores SLCG `second` (disabled) values in reverse table order, then restores saved BLCG
/// originals in reverse write order. Returns `(writes, failed)`.
pub fn restore_blcg_slcg<I: RegisterIo>(io: &mut I, saved: &BlcgSaved) -> (u32, bool) {
    let Some(mode) = CgMode::from_param(saved.mode) else {
        return (0, false);
    };
    if mode == CgMode::Off {
        return (0, false);
    }
    let mut writes = 0u32;
    let mut failed = false;
    if mode.do_slcg() {
        for &tbl in mode.tables().iter().rev() {
            if let Some((_, entries)) = SLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, _, second) in (*entries).iter().rev() {
                    if io.write32(reg, second).is_ok() {
                        writes = writes.saturating_add(1);
                    } else {
                        failed = true;
                    }
                }
            }
        }
    }
    let n = saved.count.min(BLCG_MAX_SAVED);
    for i in (0..n).rev() {
        if io.write32(saved.regs[i], saved.orig[i]).is_ok() {
            writes = writes.saturating_add(1);
        } else {
            failed = true;
        }
    }
    (writes, failed)
}

/// Applies opt-in GM200 ELCG (`0x20200..=0x2025c` + `0x20288`/`0x2028c`), saving every
/// overwritten original into `saved`. Returns the number of register writes issued.
pub fn apply_elcg<I: RegisterIo>(io: &mut I, mode: ElcgMode, saved: &mut ElcgSaved) -> u32 {
    *saved = ElcgSaved::zeroed();
    saved.mode = mode as u32;
    if !mode.writes_hardware() {
        return 0;
    }
    let mut writes = 0u32;
    for i in 0..ELCG_SLOT_COUNT {
        let reg = ELCG_SLOT_BASE + (i as u32) * 4;
        let Ok(v) = io.read32(reg) else {
            continue;
        };
        if is_pri_fault_word(v) {
            continue;
        }
        let init_v = elcg_init_value(v);
        let final_v = match mode {
            ElcgMode::EnableAll => elcg_enable_value(init_v),
            ElcgMode::StockFirstEight if i < ELCG_STOCK_ENABLED_SLOTS => elcg_enable_value(init_v),
            ElcgMode::StockFirstEight | ElcgMode::InitOnly => init_v,
            ElcgMode::Off | ElcgMode::DumpOnly => unreachable!(),
        };
        if io.write32(reg, final_v).is_ok() {
            saved.orig[i] = v;
            saved.mask |= 1u32 << i;
            writes = writes.saturating_add(1);
        }
    }
    if let Ok(r288) = io.read32(ELCG_IDLE_FILTER_0) {
        if !is_pri_fault_word(r288) && io.write32(ELCG_IDLE_FILTER_0, 0).is_ok() {
            saved.r288 = r288;
            saved.r288_ok = true;
            writes = writes.saturating_add(1);
        }
    }
    if let Ok(r28c) = io.read32(ELCG_IDLE_FILTER_1) {
        if !is_pri_fault_word(r28c) && io.write32(ELCG_IDLE_FILTER_1, 0).is_ok() {
            saved.r28c = r28c;
            saved.r28c_ok = true;
            writes = writes.saturating_add(1);
        }
    }
    writes
}

/// Restores saved ELCG idle filters and slot registers in reverse order. Returns `(writes, failed)`.
pub fn restore_elcg<I: RegisterIo>(io: &mut I, saved: &ElcgSaved) -> (u32, bool) {
    let mut writes = 0u32;
    let mut failed = false;
    if saved.r28c_ok {
        if io.write32(ELCG_IDLE_FILTER_1, saved.r28c).is_ok() {
            writes = writes.saturating_add(1);
        } else {
            failed = true;
        }
    }
    if saved.r288_ok {
        if io.write32(ELCG_IDLE_FILTER_0, saved.r288).is_ok() {
            writes = writes.saturating_add(1);
        } else {
            failed = true;
        }
    }
    for i in (0..ELCG_SLOT_COUNT).rev() {
        if (saved.mask & (1u32 << i)) != 0 {
            let reg = ELCG_SLOT_BASE + (i as u32) * 4;
            if io.write32(reg, saved.orig[i]).is_ok() {
                writes = writes.saturating_add(1);
            } else {
                failed = true;
            }
        }
    }
    (writes, failed)
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::vec::Vec;
    use nv_rs_abi::NvStatus;

    struct MockIo {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        reads: Vec<u32>,
    }

    impl MockIo {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                writes: Vec::new(),
                reads: Vec::new(),
            }
        }
    }

    impl RegisterIo for MockIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads.push(offset);
            Ok(*self.regs.get(&offset).unwrap_or(&0x1234_5678))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((offset, value));
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    #[test]
    fn blcg_max_saved_covers_all_gm200_tables() {
        let total: usize = ALL_POWERED_CG_TABLES
            .iter()
            .filter_map(|t| BLCG.iter().find(|e| e.0 == *t))
            .map(|(_, entries)| entries.len())
            .sum();
        assert!(total > 0 && total <= BLCG_MAX_SAVED, "total={total}");
    }

    #[test]
    fn modes_reject_out_of_range_and_off_does_no_io() {
        assert_eq!(CgMode::from_param(5), None);
        assert_eq!(ElcgMode::from_param(5), None);
        let mut io = MockIo::new();
        let mut blcg = BlcgSaved::zeroed();
        let mut elcg = ElcgSaved::zeroed();
        assert_eq!(apply_blcg_slcg(&mut io, CgMode::Off, &mut blcg), 0);
        assert_eq!(apply_elcg(&mut io, ElcgMode::Off, &mut elcg), 0);
        assert_eq!(apply_elcg(&mut io, ElcgMode::DumpOnly, &mut elcg), 0);
        assert!(io.reads.is_empty() && io.writes.is_empty());
    }

    #[test]
    fn blcg_slcg_apply_and_reverse_restore_roundtrip() {
        let mut io = MockIo::new();
        // Seed distinct original values for every BLCG register in ALL_POWERED_CG_TABLES.
        let mut expected_orig = BTreeMap::new();
        for &tbl in ALL_POWERED_CG_TABLES {
            if let Some((_, entries)) = BLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, _) in *entries {
                    let orig = 0x5500_0000 ^ reg;
                    io.regs.insert(reg, orig);
                    expected_orig.insert(reg, orig);
                }
            }
        }
        // Inject one PRI fault word to verify it is skipped and never overwritten.
        let fault_reg = BLCG[0].1[0].0;
        io.regs.insert(fault_reg, 0xbadf_5040);

        let mut saved = BlcgSaved::zeroed();
        let w = apply_blcg_slcg(&mut io, CgMode::AllPoweredBoth, &mut saved);
        assert!(w > 0);
        assert!(
            saved.count > 0,
            "must have written and saved BLCG registers"
        );
        assert_eq!(io.regs[&fault_reg], 0xbadf_5040);
        assert!(!saved.regs[..saved.count].contains(&fault_reg));
        // Verify at least one BLCG register actually changed from its original baseline.
        let sample_reg = saved.regs[0];
        assert_ne!(io.regs[&sample_reg], expected_orig[&sample_reg]);

        io.writes.clear();
        let (rw, failed) = restore_blcg_slcg(&mut io, &saved);
        assert!(!failed && rw > 0);
        // Verify BLCG registers are restored at the tail in exact reverse order of `saved`.
        let tail_start = io.writes.len() - saved.count;
        let restored_regs: Vec<u32> = io.writes[tail_start..].iter().map(|&(r, _)| r).collect();
        let expected_rev: Vec<u32> = saved.regs[..saved.count].iter().rev().copied().collect();
        assert_eq!(
            restored_regs, expected_rev,
            "BLCG restore must run in reverse order"
        );
        for (&reg, &orig) in &expected_orig {
            if reg == fault_reg {
                assert_eq!(io.regs[&reg], 0xbadf_5040);
            } else {
                assert_eq!(io.regs[&reg], orig, "reg {reg:#x} not restored");
            }
        }
    }

    #[test]
    fn elcg_stock_mode4_matches_580_bit_patterns_and_restores() {
        let mut io = MockIo::new();
        for i in 0..ELCG_SLOT_COUNT {
            let reg = ELCG_SLOT_BASE + (i as u32) * 4;
            io.regs.insert(reg, 0xaa00_0044 | ((i as u32) << 16));
        }
        io.regs.insert(ELCG_IDLE_FILTER_0, 0x1111_2222);
        io.regs.insert(ELCG_IDLE_FILTER_1, 0x3333_4444);

        let mut saved = ElcgSaved::zeroed();
        let w = apply_elcg(&mut io, ElcgMode::StockFirstEight, &mut saved);
        assert_eq!(w, (ELCG_SLOT_COUNT + 2) as u32);
        assert_eq!(saved.mask, (1u32 << ELCG_SLOT_COUNT) - 1);

        for i in 0..ELCG_SLOT_COUNT {
            let reg = ELCG_SLOT_BASE + (i as u32) * 4;
            let orig = 0xaa00_0044 | ((i as u32) << 16);
            let init_v = (orig & 0xff00_00cc) | 0x0000_2210;
            let want = if i < ELCG_STOCK_ENABLED_SLOTS {
                (init_v & !0x33) | 0x01
            } else {
                init_v
            };
            assert_eq!(io.regs[&reg], want, "slot {i} mismatch");
        }
        assert_eq!(io.regs[&ELCG_IDLE_FILTER_0], 0);
        assert_eq!(io.regs[&ELCG_IDLE_FILTER_1], 0);
        assert_eq!(elcg_disable_value(0xaa00_2241), 0xaa00_2250);

        let (rw, failed) = restore_elcg(&mut io, &saved);
        assert!(!failed && rw == (ELCG_SLOT_COUNT + 2) as u32);
        for i in 0..ELCG_SLOT_COUNT {
            let reg = ELCG_SLOT_BASE + (i as u32) * 4;
            assert_eq!(io.regs[&reg], 0xaa00_0044 | ((i as u32) << 16));
        }
        assert_eq!(io.regs[&ELCG_IDLE_FILTER_0], 0x1111_2222);
        assert_eq!(io.regs[&ELCG_IDLE_FILTER_1], 0x3333_4444);
    }
}
