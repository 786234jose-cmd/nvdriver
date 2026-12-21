extern crate std;

use super::*;
use crate::gpu::gm107_clock::live_mclk_khz;
use crate::gpu::maxwell_clock::{live_core_clocks_khz, MaxwellCoreClocks};
use nv_rs_abi::NvStatus;
use std::vec::Vec;

const PWM_PERIOD: u32 = 0x02_0340;
const PWM_DUTY: u32 = 0x02_0344;

/// Tesla M40 (`10de:17fd`, VBIOS `84.00.56.00.03`) GPCPLL limits decoded from `0x4d19`
/// entry `id=0x08` (`reg=0x137000`), `0x6ebc` VPSTATE v1.0 row 0 (`1_112_000 kHz`), and
/// `0x75a0` Voltage Device Table v5.0 (values only, not the ROM image).
fn m40_vbios_limits() -> GpcVbiosLimits {
    GpcVbiosLimits {
        ref_min_mhz: 405,
        ref_max_mhz: 405,
        rec0: PllInfoRecord {
            min_vco_mhz: 1400,
            max_vco_mhz: 2800,
            min_u_mhz: 50,
            max_u_mhz: 110,
            min_m: 8,
            max_m: 8,
            min_n: 8,
            max_n: 255,
            min_pl: 1,
            max_pl: 2,
            flags: 0x0238,
        },
        rec1: Some(PllInfoRecord {
            min_vco_mhz: 900,
            max_vco_mhz: 1800,
            min_u_mhz: 40,
            max_u_mhz: 110,
            min_m: 10,
            max_m: 10,
            min_n: 8,
            max_n: 255,
            min_pl: 1,
            max_pl: 2,
            flags: 0x0238,
        }),
        vpstate_boost_khz: Some(1_112_000),
        volt_pwm: Some(VbiosVoltPwmV50 {
            min_uv: 600_090,
            max_uv: 1_275_000,
            base_uv: 600_090,
            offset_scale_uv: 674_390,
        }),
    }
}

#[derive(Clone, Debug)]
struct MockGm200Regs {
    regs: [(u32, u32); 37],
    reads: Vec<u32>,
    writes: Vec<(u32, u32)>,
    fail_gpc_lock: bool,
    stick_gpc_active: bool,
    gpc_lock_pri_fault: bool,
    ignore_gpc_coeff_write: bool,
    ignore_gpc_dvfs1_write: bool,
    fail_gpc_sync_clear_once: bool,
    ignore_gpc_alt_src_revert: bool,
    ignore_xbar_div_write: bool,
    ignore_xbar_div_810_write: bool,
    ignore_gpc_div_324_write: bool,
    ignore_dram_alt_src_write: bool,
    ignore_dram_ldiv_restore: bool,
    fail_refm_boost_lock: bool,
    fail_refm_all_locks: bool,
    ignore_refm_coeff_write: bool,
    ignore_bypass_ctrl_write: bool,
    drift_ref_div_after_gpc_enable: bool,
    fail_fbio_after_writes: Option<u32>,
    fbio_write_count: u32,
    refm_iddq_writes: u32,
}

impl MockGm200Regs {
    fn idle_p8() -> Self {
        Self {
            regs: [
                (CRYSTAL_STRAP, 0x8040_008a), // XTAL = 27 MHz
                (SPPLL0_CFG, 0x0103_0005),
                (SPPLL0_COEFF, SPPLL0_1620_COEFF),
                (0x00_e820, 0x0103_0005),
                (0x00_e824, SPPLL0_1620_COEFF),
                (SEL_VCO, 0),
                (GPC_PLL, 0x0001_0020),
                (GPC_COEFF, 0x0001_4201), // Preset observed on GM200 (unsafe to enable!)
                (GPC_DVFS1, 0xe600_1e00),
                (GPC_REF_SRC, 3),
                (GPC_REF_DIV, GPC_REF_DIV_405),
                (GPC_ALT_SRC, 3),
                (LTC_ALT_SRC, 3),
                (XBAR_ALT_SRC, 3),
                (SYS_ALT_SRC, 3),
                (GPC_ALT_DIV, ONESRC_DIV_405),
                (LTC_ALT_DIV, ONESRC_DIV_405),
                (XBAR_ALT_DIV, ONESRC_DIV_405),
                (SYS_ALT_DIV, ONESRC_DIV_405),
                (0x13_7180, 0x2000_0003), // NVDCLK_SRC
                (0x13_7270, 0x8710_0003), // NVDCLK_LDIV
                (DRAMCLK_ALT_SWITCH, 0x0000_0000),
                (DRAMCLK_ALT_LDIV, 0x8710_0002),
                (REFMPLL_REF_SRC, 0),
                (DRAMCLK_ALT_SRC, 1),
                (DRAMCLK_ALT_MODE, 0),
                (FBPA_PLL_STATUS, 0x0003_0001),
                (DRAMCLK_BYPASS_CTRL, 0x0000_0002),
                (FBIO_MODE_SWITCH, 0x0000_0011),
                (REFMPLL_CFG, REFMPLL_BOOT_CFG),
                (REFMPLL_COEFF, REFMPLL_BOOT_COEFF),
                (REFMPLL_CFG2_STEP, 0xf000_0000),
                (REFMPLL_MODE, REFMPLL_BOOT_MODE),
                (REFMPLL_SSD0, 0x1000_0003),
                (REFMPLL_SSD1, 0x0b34_1000),
                (PWM_PERIOD, 0x0000_006c), // M40 cold boot: period 108 (2026-12-06)
                (PWM_DUTY, 0x0000_003c),   // M40 cold boot: duty 60 -> 974,751 uV
            ],
            reads: Vec::new(),
            writes: Vec::new(),
            fail_gpc_lock: false,
            stick_gpc_active: false,
            gpc_lock_pri_fault: false,
            ignore_gpc_coeff_write: false,
            ignore_gpc_dvfs1_write: false,
            fail_gpc_sync_clear_once: false,
            ignore_gpc_alt_src_revert: false,
            ignore_xbar_div_write: false,
            ignore_xbar_div_810_write: false,
            ignore_gpc_div_324_write: false,
            ignore_dram_alt_src_write: false,
            ignore_dram_ldiv_restore: false,
            fail_refm_boost_lock: false,
            fail_refm_all_locks: false,
            ignore_refm_coeff_write: false,
            ignore_bypass_ctrl_write: false,
            drift_ref_div_after_gpc_enable: false,
            fail_fbio_after_writes: None,
            fbio_write_count: 0,
            refm_iddq_writes: 0,
        }
    }

    fn m40_cold_boot() -> Self {
        let mut s = Self::idle_p8();
        s.set(GPC_ALT_DIV, ONESRC_DIV_324); // 324 MHz measured on M40 (2026-12-06)
        s
    }

    fn get(&self, offset: u32) -> Option<u32> {
        self.regs
            .iter()
            .find(|&&(r, _)| r == offset)
            .map(|&(_, v)| v)
    }

    fn set(&mut self, offset: u32, value: u32) {
        if let Some(slot) = self.regs.iter_mut().find(|(r, _)| *r == offset) {
            slot.1 = value;
        }
    }
}

impl RegisterIo for MockGm200Regs {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reads.push(offset);
        if offset == GPC_PLL && self.gpc_lock_pri_fault && (self.get(offset).unwrap_or(0) & 1) != 0
        {
            return Ok(0xbad0_0100);
        }
        if (0x0030_0000..0x0030_0200).contains(&offset) {
            return Ok(synthetic_m40_vf_prom_word(offset - 0x0030_0000));
        }
        Ok(self.get(offset).unwrap_or(0))
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.writes.push((offset, value));
        if offset == DRAMCLK_BYPASS_CTRL && self.ignore_bypass_ctrl_write {
            return Ok(());
        }
        if offset == REFMPLL_COEFF && self.ignore_refm_coeff_write {
            return Ok(());
        }
        if offset == GPC_COEFF && self.ignore_gpc_coeff_write {
            return Ok(());
        }
        if offset == GPC_DVFS1 && self.ignore_gpc_dvfs1_write {
            return Ok(());
        }
        if offset == GPC_PLL
            && self.fail_gpc_sync_clear_once
            && value == (PLL_IDLE | PLL_ENABLE)
            && (self.get(GPC_PLL).unwrap_or(0) & PLL_SYNC) != 0
        {
            self.fail_gpc_sync_clear_once = false;
            return Err(NvStatus(0x22));
        }
        if offset == GPC_ALT_SRC && self.ignore_gpc_alt_src_revert && value == 3 {
            return Ok(());
        }
        if offset == XBAR_ALT_DIV
            && (self.ignore_xbar_div_write
                || (self.ignore_xbar_div_810_write && value == ONESRC_DIV_810))
        {
            return Ok(());
        }
        if offset == GPC_ALT_DIV && self.ignore_gpc_div_324_write && value == ONESRC_DIV_324 {
            return Ok(());
        }
        if offset == DRAMCLK_ALT_SRC && self.ignore_dram_alt_src_write {
            return Ok(());
        }
        if offset == DRAMCLK_ALT_LDIV && self.ignore_dram_ldiv_restore && value == 0x8710_0002 {
            return Ok(());
        }
        if offset == FBIO_MODE_SWITCH {
            self.fbio_write_count = self.fbio_write_count.saturating_add(1);
            if self
                .fail_fbio_after_writes
                .is_some_and(|n| self.fbio_write_count > n)
            {
                return Err(NvStatus(0x22));
            }
        }
        let stored = match offset {
            GPC_PLL => {
                if self.drift_ref_div_after_gpc_enable && (value & PLL_ENABLE) != 0 {
                    self.set(GPC_REF_DIV, 0x8710_0404);
                }
                if self.stick_gpc_active {
                    value | PLL_ENABLE | PLL_LOCKED
                } else if (value & PLL_ENABLE) != 0 && !self.fail_gpc_lock {
                    value | PLL_LOCKED
                } else {
                    value & !PLL_LOCKED
                }
            }
            REFMPLL_CFG => {
                let prev_status = self.get(FBPA_PLL_STATUS).unwrap_or(0) & 0xffff;
                let refm_lock_blocked = self.fail_refm_all_locks
                    || (self.fail_refm_boost_lock
                        && self.get(REFMPLL_COEFF) == Some(REFMPLL_COEFF_486_MHZ));
                if (value & PLL_IDDQ) != 0 {
                    self.refm_iddq_writes = self.refm_iddq_writes.saturating_add(1);
                    self.set(FBPA_PLL_STATUS, prev_status);
                    value & !PLL_LOCKED
                } else if (value & PLL_ENABLE) != 0 && !refm_lock_blocked {
                    self.set(
                        FBPA_PLL_STATUS,
                        prev_status | FBPA_REFMPLL_READY | FBPA_REFMPLL_LOCKED,
                    );
                    value | PLL_LOCKED
                } else {
                    self.set(FBPA_PLL_STATUS, prev_status | FBPA_REFMPLL_READY);
                    value & !PLL_LOCKED
                }
            }
            _ => value,
        };
        self.set(offset, stored);
        Ok(())
    }
}

// --- New M40 safety, default-off gating, and VBIOS limit tests ---

#[test]
fn default_off_and_unknown_modes_touch_no_registers() {
    assert_eq!(Gm200ClockMode::from_param(0, 0), Some(Gm200ClockMode::Off));
    assert_eq!(
        Gm200ClockMode::from_param(1, 0),
        Some(Gm200ClockMode::OneSrcOnly)
    );
    assert_eq!(
        Gm200ClockMode::from_param(2, 1_012_500),
        Some(Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 1_012_500
        })
    );
    assert_eq!(
        Gm200ClockMode::from_param(3, 0),
        Some(Gm200ClockMode::LegacyFullWithMclk)
    );
    assert_eq!(Gm200ClockMode::from_param(4, 0), None);
    assert_eq!(Gm200ClockMode::from_param(u32::MAX, 1_012_500), None);

    let mut io = MockGm200Regs::m40_cold_boot();
    let limits = m40_vbios_limits();
    assert_eq!(
        boost_gm200_clocks_mode(
            &mut io,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::Off,
            Some(&limits),
            |_| {}
        ),
        None
    );
    assert!(io.reads.is_empty(), "Off mode must issue zero reads");
    assert!(io.writes.is_empty(), "Off mode must issue zero writes");
}

#[test]
fn refuses_legacy_direct_mclk_boost_on_tesla_m40() {
    let mut io = MockGm200Regs::idle_p8();
    assert_eq!(
        boost_gm200_clocks_mode(
            &mut io,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::LegacyFullWithMclk,
            None,
            |_| {}
        ),
        None
    );
    assert!(io.reads.is_empty());
    assert!(io.writes.is_empty());
}

#[test]
fn rejects_m40_preset_coeff_and_clamps_to_vbios_limits() {
    let limits = m40_vbios_limits();

    // 2026-12-06 wedge regression: preset 0x0001_4201 (M=1, N=66, PL=1) must be rejected.
    assert!(validate_gpc_pll_coeff(405_000, 0x0001_4201, &limits).is_err());
    // Even under the wrong 27 MHz reference assumption, M40 VBIOS ref range rejects it.
    assert_eq!(
        validate_gpc_pll_coeff(27_000, 0x0001_4201, &limits),
        Err(GpcPlanError::RefOutOfRange {
            ref_khz: 27_000,
            min_khz: 405_000,
            max_khz: 405_000,
        })
    );
    // Reject missing VPSTATE boost limit (fail closed).
    let mut no_cap = limits;
    no_cap.vpstate_boost_khz = None;
    assert_eq!(
        plan_gpc_pll_coeff(405_000, 0, &no_cap),
        Err(GpcPlanError::MissingBoostLimit)
    );
    assert_eq!(
        validate_gpc_pll_coeff(405_000, 0x0001_2808, &no_cap),
        Err(GpcPlanError::MissingBoostLimit)
    );
    // Reject upper garbage bits outside PL/N/M fields.
    assert_eq!(
        validate_gpc_pll_coeff(405_000, 0x0041_2808, &limits),
        Err(GpcPlanError::InvalidCoeff)
    );
    // Reject N=44 (1_113_750 kHz) as strictly above VPSTATE v1.0 row 0 (1_112_000 kHz).
    assert_eq!(
        validate_gpc_pll_coeff(405_000, 0x0001_2c08, &limits),
        Err(GpcPlanError::ExceedsVbiosMax {
            out_1x_khz: 1_113_750,
            max_khz: 1_112_000,
        })
    );
    // Default target (0) selects 1_012_500 kHz (M=8, N=40, PL=1 -> 0x0001_2808).
    let def_plan = plan_gpc_pll_coeff(405_000, 0, &limits).expect("default M40 plan");
    assert_eq!(def_plan.coeff, 0x0001_2808);
    assert_eq!(def_plan.out_1x_khz, 1_012_500);
    assert_eq!(def_plan.u_khz, 50_625);
    assert_eq!(def_plan.vco_khz, 2_025_000);
    // Requesting 1_113_750 or 1_500_000 clamps down to 1_112_000 -> N=43 (1_088_437 kHz).
    let top_plan = plan_gpc_pll_coeff(405_000, 1_500_000, &limits).expect("clamped M40 plan");
    assert_eq!(top_plan.coeff, 0x0001_2b08);
    assert_eq!(top_plan.m, 8);
    assert_eq!(top_plan.n, 43);
    assert_eq!(top_plan.pl, 1);
    assert_eq!(top_plan.out_1x_khz, 1_088_437);
    assert!(top_plan.out_1x_khz <= 1_112_000);
    // Opt-in VF max ceiling (1_114_000 kHz on M40) unlocks N=44 (1_113_750 kHz, 0x0001_2c08).
    let mut vf_limits = limits;
    vf_limits.vpstate_boost_khz = Some(1_114_000);
    let vf_plan = plan_gpc_pll_coeff(405_000, 1_114_000, &vf_limits).expect("VF-max M40 plan");
    assert_eq!(vf_plan.coeff, 0x0001_2c08);
    assert_eq!(vf_plan.n, 44);
    assert_eq!(vf_plan.out_1x_khz, 1_113_750);
    assert_eq!(
        validate_gpc_pll_coeff(405_000, 0x0001_2c08, &vf_limits),
        Ok(1_113_750)
    );
    assert_eq!(
        validate_gpc_pll_coeff(405_000, 0x0001_2d08, &vf_limits),
        Err(GpcPlanError::ExceedsVbiosMax {
            out_1x_khz: 1_139_062,
            max_khz: 1_114_000,
        })
    );
}

#[test]
fn m40_onesrc_only_steps_from_324_caps_alt_at_540_and_restores_exact_boot_state() {
    let mut io = MockGm200Regs::m40_cold_boot();
    let boot_snap = io.regs;
    assert_eq!(
        live_core_clocks_khz(|r| io.get(r)).gpc_khz,
        Some(324_000),
        "M40 cold boot starts at 324 MHz"
    );

    let mut saved = boost_gm200_clocks_mode(
        &mut io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::OneSrcOnly,
        None,
        |_| {},
    )
    .expect("M40 OneSrcOnly must succeed from 324 MHz");
    assert!(!saved.gpc_pll_active);
    assert!(!saved.mclk_boosted);
    assert!(!saved.mclk_restore_needed);
    assert_eq!(
        live_core_clocks_khz(|r| io.get(r)),
        MaxwellCoreClocks {
            gpc_khz: Some(810_000),
            xbar_khz: Some(540_000),
            sys_khz: Some(540_000),
            nvd_khz: Some(648_000),
        }
    );
    assert_eq!(io.get(LTC_ALT_DIV), Some(ONESRC_DIV_540));
    assert!(io.writes.iter().all(|&(r, _)| !matches!(
        r,
        GPC_PLL
            | GPC_COEFF
            | GPC_DVFS1
            | SEL_VCO
            | REFMPLL_CFG
            | FBIO_MODE_SWITCH
            | DRAMCLK_BYPASS_CTRL
    )));

    // Dropping the final 324 MHz restore write must report OneSrcRestoreIncomplete.
    io.ignore_gpc_div_324_write = true;
    assert_eq!(
        restore_gm200_clocks(&mut io, &mut saved, |_| {}),
        Err(Gm200RestoreError::OneSrcRestoreIncomplete)
    );
    assert_eq!(io.get(GPC_ALT_DIV), Some(ONESRC_DIV_405));
    io.ignore_gpc_div_324_write = false;

    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert_eq!(io.regs, boot_snap);
}

#[test]
fn m40_gpcpll_mode_enforces_vbios_prechecks_and_never_enables_preset_coeff() {
    let limits = m40_vbios_limits();

    // 1. Missing VBIOS limits rejects with zero writes.
    let mut no_vbios = MockGm200Regs::m40_cold_boot();
    assert_eq!(
        boost_gm200_clocks_mode(
            &mut no_vbios,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::GpcPllNoMclk {
                requested_gpc_khz: 0
            },
            None,
            |_| {}
        ),
        None
    );
    assert!(no_vbios.writes.is_empty());

    // 2. Unreadable / out-of-bounds PWM voltage rejects with zero writes.
    let mut bad_volt = MockGm200Regs::m40_cold_boot();
    bad_volt.set(PWM_DUTY, 0xbad0_0100);
    assert_eq!(
        boost_gm200_clocks_mode(
            &mut bad_volt,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::GpcPllNoMclk {
                requested_gpc_khz: 0
            },
            Some(&limits),
            |_| {}
        ),
        None
    );
    assert!(bad_volt.writes.is_empty());

    // 3. Dropped GPC_COEFF write (leaving preset 0x0001_4201) aborts BEFORE GPC_PLL enable or SEL_VCO.
    let mut preset_stuck = MockGm200Regs::m40_cold_boot();
    preset_stuck.ignore_gpc_coeff_write = true;
    let mut saved_stuck = boost_gm200_clocks_mode(
        &mut preset_stuck,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 1_500_000,
        },
        Some(&limits),
        |_| {},
    )
    .expect("OneSrc step remains active");
    assert!(!saved_stuck.gpc_pll_active);
    assert!(preset_stuck
        .writes
        .iter()
        .all(|&(r, v)| !(r == GPC_PLL && (v & PLL_ENABLE) != 0) && r != SEL_VCO));
    assert_eq!(
        restore_gm200_clocks(&mut preset_stuck, &mut saved_stuck, |_| {}),
        Ok(())
    );

    // 4. Drifting GPC_REF_DIV after enable aborts BEFORE SEL_VCO.
    let mut drift = MockGm200Regs::m40_cold_boot();
    drift.drift_ref_div_after_gpc_enable = true;
    let mut saved_drift = boost_gm200_clocks_mode(
        &mut drift,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .unwrap();
    assert!(!saved_drift.gpc_pll_active);
    assert!(drift.writes.iter().all(|&(r, _)| r != SEL_VCO));
    assert_eq!(
        restore_gm200_clocks(&mut drift, &mut saved_drift, |_| {}),
        Ok(())
    );

    // 5a. Transient PRI fault 0xbad00100 during GPCPLL lock poll aborts BEFORE SEL_VCO and
    //     recovers cleanly once disabling clears the fault.
    let mut pri_fault = MockGm200Regs::m40_cold_boot();
    pri_fault.gpc_lock_pri_fault = true;
    let saved_fault = boost_gm200_clocks_mode(
        &mut pri_fault,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .unwrap();
    assert!(!saved_fault.gpc_pll_active);
    assert!(!saved_fault.gpc_restore_needed);
    assert!(pri_fault.writes.iter().all(|&(r, _)| r != SEL_VCO));
    assert_eq!(pri_fault.get(GPC_COEFF), Some(0x0001_4201));

    // 5b. Persistent PRI fault + stuck-active GPCPLL leaves `gpc_restore_needed == true` and never touches SEL_VCO.
    let mut pri_stuck = MockGm200Regs::m40_cold_boot();
    pri_stuck.gpc_lock_pri_fault = true;
    pri_stuck.stick_gpc_active = true;
    let saved_stuck_pri = boost_gm200_clocks_mode(
        &mut pri_stuck,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .unwrap();
    assert!(!saved_stuck_pri.gpc_pll_active);
    assert!(saved_stuck_pri.gpc_restore_needed);
    assert!(pri_stuck.writes.iter().all(|&(r, _)| r != SEL_VCO));

    // 6. Full valid M40 mode 2 run (requested 1_500_000 -> clamped to 1_088_437 kHz, N=43)
    //    writes GPC_COEFF BEFORE GPC_PLL ENABLE, never touches MCLK/PWM, and restores exact state.
    let mut ok_io = MockGm200Regs::m40_cold_boot();
    let boot_snap = ok_io.regs;
    let mut saved = boost_gm200_clocks_mode(
        &mut ok_io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 1_500_000,
        },
        Some(&limits),
        |_| {},
    )
    .expect("M40 mode 2 must succeed");
    assert!(saved.gpc_pll_active);
    assert!(!saved.mclk_boosted);
    assert_eq!(ok_io.get(GPC_COEFF), Some(0x0001_2b08));
    assert_eq!(
        live_core_clocks_khz(|r| ok_io.get(r)),
        MaxwellCoreClocks {
            gpc_khz: Some(1_088_437),
            xbar_khz: Some(540_000),
            sys_khz: Some(540_000),
            nvd_khz: Some(648_000),
        }
    );
    let coeff_idx = ok_io
        .writes
        .iter()
        .position(|&(r, v)| r == GPC_COEFF && v == 0x0001_2b08)
        .expect("target coeff write");
    let enable_idx = ok_io
        .writes
        .iter()
        .position(|&(r, v)| r == GPC_PLL && (v & PLL_ENABLE) != 0)
        .expect("GPC_PLL enable write");
    let sel_idx = ok_io
        .writes
        .iter()
        .position(|&(r, v)| r == SEL_VCO && (v & GPC_MUX_BIT) != 0)
        .expect("SEL_VCO write");
    assert!(coeff_idx < enable_idx && enable_idx < sel_idx);
    assert!(ok_io.writes.iter().all(|&(r, _)| !matches!(
        r,
        REFMPLL_CFG | FBIO_MODE_SWITCH | DRAMCLK_BYPASS_CTRL | PWM_PERIOD | PWM_DUTY
    )));

    assert_eq!(restore_gm200_clocks(&mut ok_io, &mut saved, |_| {}), Ok(()));
    assert_eq!(ok_io.regs, boot_snap);
}

#[test]
fn parses_synthetic_m40_style_prom_vbios_limits_and_rejects_pri_faults() {
    let mut rom = std::vec![0u8; 0x2000];
    // Minimal PCI ROM header + PCIR (single image of 0x2000 bytes).
    rom[0] = 0x55;
    rom[1] = 0xaa;
    rom[0x18..0x1a].copy_from_slice(&0x40u16.to_le_bytes());
    rom[0x40..0x44].copy_from_slice(b"PCIR");
    rom[0x50..0x52].copy_from_slice(&16u16.to_le_bytes()); // 16 * 512 = 0x2000
    rom[0x55] = 0x80; // last image

    // BIT header at 0x100: hdr_sz=12, tok_sz=6, tok_cnt=2, checksummed.
    rom[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\x00");
    rom[0x106..0x108].copy_from_slice(&0x0100u16.to_le_bytes());
    rom[0x108] = 12;
    rom[0x109] = 6;
    rom[0x10a] = 2;
    let sum = rom[0x100..0x10b]
        .iter()
        .fold(0u8, |acc, &b| acc.wrapping_add(b));
    rom[0x10b] = 0u8.wrapping_sub(sum);

    // Token 0: BIT 'C' v1, size=16, ptr=0x200 -> pll_info_ptr at +0x08 = 0x400.
    rom[0x10c] = b'C';
    rom[0x10d] = 1;
    rom[0x10e..0x110].copy_from_slice(&16u16.to_le_bytes());
    rom[0x110..0x112].copy_from_slice(&0x200u16.to_le_bytes());
    rom[0x208..0x20a].copy_from_slice(&0x400u16.to_le_bytes());

    // Token 1: BIT 'P' v2, size=0x3c, ptr=0x220 -> volt v50 at +0x0c = 0x600, vpstate at +0x38 = 0x500.
    rom[0x112] = b'P';
    rom[0x113] = 2;
    rom[0x114..0x116].copy_from_slice(&0x3cu16.to_le_bytes());
    rom[0x116..0x118].copy_from_slice(&0x220u16.to_le_bytes());
    rom[0x22c..0x230].copy_from_slice(&0x600u32.to_le_bytes());
    rom[0x258..0x25c].copy_from_slice(&0x500u32.to_le_bytes());

    // PLL Info Table v0x40 at 0x400: 1 entry (id=0x08, reg=0x137000, rptr=0x440, w1=405, w2=405, rcnt=2).
    rom[0x400..0x405].copy_from_slice(&[0x40, 5, 16, 1, 16]);
    rom[0x405] = 0x08;
    rom[0x406..0x408].copy_from_slice(&0x440u16.to_le_bytes());
    rom[0x408..0x40c].copy_from_slice(&GPC_PLL.to_le_bytes());
    rom[0x40c..0x40e].copy_from_slice(&405u16.to_le_bytes());
    rom[0x40e..0x410].copy_from_slice(&405u16.to_le_bytes());
    rom[0x410] = 2;
    // rec[0]
    rom[0x440..0x448].copy_from_slice(&[
        0x78, 0x05, 0xf0, 0x0a, 50, 0, 110, 0, // 1400, 2800, 50, 110
    ]);
    rom[0x448..0x44e].copy_from_slice(&[8, 8, 8, 255, 1, 2]);
    rom[0x44e..0x450].copy_from_slice(&0x0238u16.to_le_bytes());
    // rec[1]
    rom[0x450..0x458].copy_from_slice(&[
        0x84, 0x03, 0x08, 0x07, 40, 0, 110, 0, // 900, 1800, 40, 110
    ]);
    rom[0x458..0x45e].copy_from_slice(&[10, 10, 8, 255, 1, 2]);
    rom[0x45e..0x460].copy_from_slice(&0x0238u16.to_le_bytes());

    // VPSTATE v1.0 at 0x500: hdr_sz=24, row 0 = P0 (0x0f), 0x08b0 -> 1_112_000 kHz.
    rom[0x500..0x506].copy_from_slice(&[0x10, 24, 5, 2, 1, 1]);
    rom[0x510] = 0; // boost_row = 0
    rom[0x518] = 0x0f;
    rom[0x51d..0x51f].copy_from_slice(&0x08b0u16.to_le_bytes());

    // Voltage Device Table v5.0 at 0x600: mode 3 (PWM), M40 bounds.
    rom[0x600] = 0x50;
    rom[0x601] = 29;
    rom[0x604] = 3;
    rom[0x60a..0x60e].copy_from_slice(&600_090u32.to_le_bytes());
    rom[0x60e..0x612].copy_from_slice(&1_275_000u32.to_le_bytes());
    rom[0x612..0x616].copy_from_slice(&600_090u32.to_le_bytes());
    rom[0x616..0x61a].copy_from_slice(&674_390u32.to_le_bytes());

    let rd = |addr: u64| -> u32 {
        let off = (addr - 0x30_0000) as usize;
        if off + 4 <= rom.len() {
            u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
        } else {
            0
        }
    };
    assert_eq!(read_prom_gpc_vbios_limits(rd), Some(m40_vbios_limits()));
    assert_eq!(
        read_prom_gpc_vbios_limits(|addr| if addr == 0x30_0440 {
            0xbad0_0100
        } else {
            rd(addr)
        }),
        None
    );
}

#[test]
#[ignore = "requires a Tesla M40 VBIOS dump in NV_RS_GM200_VBIOS"]
fn tesla_m40_gpc_vbios_limits_from_dump() {
    let path = std::env::var_os("NV_RS_GM200_VBIOS").expect("NV_RS_GM200_VBIOS");
    let dump = std::fs::read(path).unwrap();
    let rd = |addr: u64| -> u32 {
        let off = (addr - 0x30_0000) as usize;
        if off + 4 <= dump.len() {
            u32::from_le_bytes(dump[off..off + 4].try_into().unwrap())
        } else {
            0
        }
    };
    let limits = read_prom_gpc_vbios_limits(rd).expect("M40 GPC VBIOS limits");
    assert_eq!(limits, m40_vbios_limits());
}

// --- Original PR #1602 tests (preserved for non-M40 LegacyFullWithMclk parity) ---

#[test]
fn boosts_gm200_clocks_and_restores_exact_p8_state() {
    let mut io = MockGm200Regs::idle_p8();
    let boot_snapshot = io.regs;

    let before_core = live_core_clocks_khz(|r| io.get(r));
    assert_eq!(
        before_core,
        MaxwellCoreClocks {
            gpc_khz: Some(405_000),
            xbar_khz: Some(405_000),
            sys_khz: Some(405_000),
            nvd_khz: Some(648_000),
        }
    );
    assert_eq!(live_mclk_khz(|r| io.get(r)), Some(405_000));

    let mut saved = boost_gm200_clocks(&mut io, |_| {}).expect("GM200 idle P8 must boost");
    assert!(saved.ltc_boosted);
    assert!(saved.gpc_pll_active);
    assert!(saved.mclk_boosted);
    assert!(saved.mclk_restore_needed);
    assert!(!saved.mclk_on_bypass_fallback);
    assert_eq!(saved.fallback_mclk_khz(), 0);
    assert_eq!(verified_onesrc_mclk_khz(&mut io), None);

    let boosted_core = live_core_clocks_khz(|r| io.get(r));
    assert_eq!(
        boosted_core,
        MaxwellCoreClocks {
            gpc_khz: Some(1_012_500),
            xbar_khz: Some(810_000),
            sys_khz: Some(810_000),
            nvd_khz: Some(648_000),
        }
    );
    assert_eq!(live_mclk_khz(|r| io.get(r)), Some(486_000));
    assert_eq!(io.get(DRAMCLK_BYPASS_CTRL).unwrap() & 3, 2);

    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert_eq!(io.regs, boot_snapshot);
    assert_eq!(live_mclk_khz(|r| io.get(r)), Some(405_000));

    let mut saved2 = boost_gm200_clocks(&mut io, |_| {}).expect("second cycle must boost");
    assert_eq!(live_mclk_khz(|r| io.get(r)), Some(486_000));
    assert_eq!(restore_gm200_clocks(&mut io, &mut saved2, |_| {}), Ok(()));
    assert_eq!(io.regs, boot_snapshot);
}

#[test]
fn rolls_back_cleanly_and_retries_recovery_after_double_lock_timeout() {
    let mut io = MockGm200Regs::idle_p8();
    io.fail_gpc_lock = true;
    io.fail_refm_boost_lock = true;

    let mut saved = boost_gm200_clocks(&mut io, |_| {}).expect("OneSrc step still succeeds");
    assert!(!saved.gpc_pll_active);
    assert!(!saved.mclk_boosted);
    assert!(!saved.mclk_restore_needed);
    assert_eq!(live_core_clocks_khz(|r| io.get(r)).gpc_khz, Some(810_000));
    assert_eq!(io.get(GPC_COEFF), Some(0x0001_4201));
    assert_eq!(io.get(REFMPLL_COEFF), Some(REFMPLL_BOOT_COEFF));
    assert_eq!(io.get(FBIO_MODE_SWITCH), Some(0x0000_0011));
    assert_eq!(live_mclk_khz(|r| io.get(r)), Some(405_000));

    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert_eq!(live_core_clocks_khz(|r| io.get(r)).gpc_khz, Some(405_000));

    let mut io_no_refm = MockGm200Regs::idle_p8();
    let boot_snap = io_no_refm.regs;
    io_no_refm.fail_refm_all_locks = true;
    let mut saved2 = boost_gm200_clocks(&mut io_no_refm, |_| {}).unwrap();
    assert!(!saved2.mclk_boosted);
    assert!(saved2.mclk_restore_needed);
    assert!(saved2.mclk_on_bypass_fallback);
    assert_eq!(saved2.fallback_mclk_khz(), ONESRC_BYPASS_MCLK_KHZ);
    assert_eq!(
        verified_onesrc_mclk_khz(&mut io_no_refm),
        Some(ONESRC_BYPASS_MCLK_KHZ)
    );
    assert_eq!(io_no_refm.get(FBIO_MODE_SWITCH), Some(0x0001_0000));
    assert_eq!(io_no_refm.get(DRAMCLK_BYPASS_CTRL).unwrap() & 3, 1);

    assert_eq!(
        restore_gm200_clocks(&mut io_no_refm, &mut saved2, |_| {}),
        Err(Gm200RestoreError::MclkRestoreIncomplete)
    );
    assert!(!saved2.gpc_restore_needed);
    assert!(!saved2.onesrc_restore_needed);
    assert_eq!(
        live_core_clocks_khz(|r| io_no_refm.get(r)).gpc_khz,
        Some(405_000)
    );
    assert_eq!(io_no_refm.get(FBIO_MODE_SWITCH), Some(0x0001_0000));

    io_no_refm.fail_refm_all_locks = false;
    io_no_refm.ignore_xbar_div_write = true;
    assert_eq!(
        restore_gm200_clocks(&mut io_no_refm, &mut saved2, |_| {}),
        Ok(())
    );
    assert_eq!(io_no_refm.regs, boot_snap);
    assert_eq!(verified_onesrc_mclk_khz(&mut io_no_refm), None);
}

#[test]
fn verifies_handoff_pll_programming_selector_and_inactive_poll() {
    let mut fault_dvfs = MockGm200Regs::idle_p8();
    fault_dvfs.set(GPC_DVFS1, 0xbadf_5000);
    let snap = fault_dvfs.regs;
    assert_eq!(boost_gm200_clocks(&mut fault_dvfs, |_| {}), None);
    assert_eq!(fault_dvfs.regs, snap);

    let mut sel0 = MockGm200Regs::idle_p8();
    sel0.set(DRAMCLK_BYPASS_CTRL, 0);
    let sel0_snap = sel0.regs;
    let mut saved = boost_gm200_clocks(&mut sel0, |_| {}).unwrap();
    assert!(!saved.mclk_boosted);
    assert!(!saved.mclk_restore_needed);
    assert_eq!(sel0.get(DRAMCLK_BYPASS_CTRL), Some(0));
    assert_eq!(restore_gm200_clocks(&mut sel0, &mut saved, |_| {}), Ok(()));
    assert_eq!(sel0.regs, sel0_snap);

    let mut stuck_bypass = MockGm200Regs::idle_p8();
    stuck_bypass.ignore_bypass_ctrl_write = true;
    let saved_bypass = boost_gm200_clocks(&mut stuck_bypass, |_| {}).unwrap();
    assert!(!saved_bypass.mclk_boosted);
    assert!(!saved_bypass.mclk_restore_needed);
    assert_eq!(stuck_bypass.get(REFMPLL_COEFF), Some(REFMPLL_BOOT_COEFF));
    assert_eq!(stuck_bypass.get(FBIO_MODE_SWITCH), Some(0x0000_0011));

    let mut stuck_alt_src = MockGm200Regs::idle_p8();
    stuck_alt_src.ignore_dram_alt_src_write = true;
    let saved_alt_src = boost_gm200_clocks(&mut stuck_alt_src, |_| {}).unwrap();
    assert!(!saved_alt_src.mclk_boosted);
    assert!(!saved_alt_src.mclk_restore_needed);
    assert_eq!(stuck_alt_src.refm_iddq_writes, 0);
    assert_eq!(verified_onesrc_mclk_khz(&mut stuck_alt_src), None);

    let mut dropped_coeff = MockGm200Regs::idle_p8();
    dropped_coeff.ignore_refm_coeff_write = true;
    dropped_coeff.ignore_gpc_coeff_write = true;
    let saved_coeff = boost_gm200_clocks(&mut dropped_coeff, |_| {}).unwrap();
    assert!(!saved_coeff.gpc_pll_active);
    assert!(!saved_coeff.mclk_boosted);

    let mut stuck_gpc = MockGm200Regs::idle_p8();
    let mut saved_gpc = boost_gm200_clocks(&mut stuck_gpc, |_| {}).unwrap();
    assert!(saved_gpc.gpc_pll_active);
    stuck_gpc.stick_gpc_active = true;
    assert_eq!(
        restore_gm200_clocks(&mut stuck_gpc, &mut saved_gpc, |_| {}),
        Err(Gm200RestoreError::GpcRestoreIncomplete)
    );
    assert_eq!(stuck_gpc.get(GPC_COEFF), Some(GPC_COEFF_1012_MHZ));
}

#[test]
fn preflight_rejects_non_idle_or_pri_fault_state_without_writes() {
    let mut io = MockGm200Regs::idle_p8();
    io.set(SEL_VCO, 1);
    let snap = io.regs;
    assert_eq!(boost_gm200_clocks(&mut io, |_| {}), None);
    assert_eq!(io.regs, snap);

    let mut fault_io = MockGm200Regs::idle_p8();
    fault_io.set(SPPLL0_CFG, 0xbadf_5000);
    let snap2 = fault_io.regs;
    assert_eq!(boost_gm200_clocks(&mut fault_io, |_| {}), None);
    assert_eq!(fault_io.regs, snap2);
}

#[test]
fn onesrc_step_and_restore_verify_every_domain() {
    let mut io = MockGm200Regs::idle_p8();
    let boot_snap = io.regs;
    io.ignore_xbar_div_write = true;
    assert_eq!(boost_gm200_clocks(&mut io, |_| {}), None);
    assert_eq!(io.regs, boot_snap);

    let mut io810 = MockGm200Regs::idle_p8();
    let boot_snap810 = io810.regs;
    io810.ignore_xbar_div_810_write = true;
    assert_eq!(boost_gm200_clocks(&mut io810, |_| {}), None);
    assert_eq!(io810.regs, boot_snap810);

    let mut io2 = MockGm200Regs::idle_p8();
    let mut saved = boost_gm200_clocks(&mut io2, |_| {}).unwrap();
    io2.ignore_xbar_div_write = true;
    assert_eq!(
        restore_gm200_clocks(&mut io2, &mut saved, |_| {}),
        Err(Gm200RestoreError::OneSrcRestoreIncomplete)
    );
    assert_eq!(io2.get(XBAR_ALT_DIV), Some(ONESRC_DIV_810));
}

#[test]
fn rollback_and_teardown_confirm_handoffs_and_programming() {
    let mut io_gpc = MockGm200Regs::idle_p8();
    let mut saved = boost_gm200_clocks(&mut io_gpc, |_| {}).unwrap();
    io_gpc.ignore_gpc_coeff_write = true;
    assert_eq!(
        restore_gm200_clocks(&mut io_gpc, &mut saved, |_| {}),
        Err(Gm200RestoreError::GpcRestoreIncomplete)
    );

    let mut io_fbio = MockGm200Regs::idle_p8();
    io_fbio.fail_fbio_after_writes = Some(1);
    let mut saved_fbio = boost_gm200_clocks(&mut io_fbio, |_| {}).unwrap();
    assert!(!saved_fbio.mclk_boosted);
    assert!(saved_fbio.mclk_restore_needed);
    assert!(!saved_fbio.mclk_refmpll_touched);
    assert!(!saved_fbio.mclk_on_bypass_fallback);
    assert_eq!(saved_fbio.fallback_mclk_khz(), 0);
    assert_eq!(io_fbio.refm_iddq_writes, 0);
    io_fbio.fail_fbio_after_writes = None;
    io_fbio.fail_refm_all_locks = true;
    assert_eq!(
        restore_gm200_clocks(&mut io_fbio, &mut saved_fbio, |_| {}),
        Ok(())
    );
    assert_eq!(io_fbio.refm_iddq_writes, 0);
    assert_eq!(io_fbio.get(FBIO_MODE_SWITCH), Some(0x0000_0011));

    let mut io_rev = MockGm200Regs::idle_p8();
    io_rev.fail_fbio_after_writes = Some(4);
    let saved_rev = boost_gm200_clocks(&mut io_rev, |_| {}).unwrap();
    assert!(!saved_rev.mclk_boosted);
    assert!(saved_rev.mclk_restore_needed);
    assert!(!saved_rev.mclk_on_bypass_fallback);
    assert_eq!(saved_rev.fallback_mclk_khz(), 0);
    assert_eq!(io_rev.refm_iddq_writes, 1);

    let mut io_ldiv = MockGm200Regs::idle_p8();
    let mut saved_ldiv = boost_gm200_clocks(&mut io_ldiv, |_| {}).unwrap();
    io_ldiv.ignore_dram_ldiv_restore = true;
    assert_eq!(
        restore_gm200_clocks(&mut io_ldiv, &mut saved_ldiv, |_| {}),
        Err(Gm200RestoreError::MclkRestoreIncomplete)
    );
}

#[test]
fn retry_after_dvfs1_restore_failure_never_reenables_gpcpll_with_preset_coeff() {
    let limits = m40_vbios_limits();
    let mut io = MockGm200Regs::m40_cold_boot();
    let boot_snap = io.regs;
    let mut saved = boost_gm200_clocks_mode(
        &mut io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .expect("M40 mode 2 must boost");
    assert!(saved.gpc_pll_active);

    // Fail GPC_DVFS1 restore write AFTER GPC_COEFF was already restored to preset 0x0001_4201.
    io.ignore_gpc_dvfs1_write = true;
    assert_eq!(
        restore_gm200_clocks(&mut io, &mut saved, |_| {}),
        Err(Gm200RestoreError::GpcRestoreIncomplete)
    );
    assert_eq!(io.get(GPC_COEFF), Some(0x0001_4201));
    assert!(saved.gpc_restore_needed);
    assert!(
        !saved.gpc_pll_active,
        "gpc_pll_active must clear once OneSrc return and PLL_ACTIVE_MASK==0 are confirmed"
    );
    assert!(!saved.gpc_src_restore_needed);

    // Retry restore with preset 0x0001_4201 already latched: must NEVER write PLL_ENABLE!
    io.ignore_gpc_dvfs1_write = false;
    io.writes.clear();
    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert!(
        io.writes
            .iter()
            .all(|&(r, v)| !(r == GPC_PLL && (v & PLL_ENABLE) != 0)),
        "retry must not assert PLL_ENABLE while GPC_COEFF holds preset 0x0001_4201"
    );
    assert_eq!(io.regs, boot_snap);
}

#[test]
fn check_coeff_rejects_fractional_overshoot_above_bounds() {
    let limits = m40_vbios_limits();
    // 405_001 kHz * 40 / 8 / 2 = 1_012_502.5 kHz -> floors to 1_012_502 kHz, but exact value
    // exceeds a cap of 1_012_502 kHz by 0.5 kHz and must be rejected.
    let mut tight = limits;
    tight.ref_max_mhz = 406;
    tight.vpstate_boost_khz = Some(1_012_502);
    assert_eq!(
        validate_gpc_pll_coeff(405_001, 0x0001_2808, &tight),
        Err(GpcPlanError::ExceedsVbiosMax {
            out_1x_khz: 1_012_502,
            max_khz: 1_012_502,
        })
    );

    // 405_001 kHz * 40 / 8 = 2_025_005 kHz exact; try max_vco with fractional overshoot:
    // 400_001 * 56 / 8 = 2_800_007 > 2_800_000, and 400_001 * 1 / 8 -> check u overshoot:
    // 400_001 / 8 = 50_000.125 -> floor 50_000, max_u = 50 MHz -> exact 400_001 > 50_000 * 8.
    let mut tight_u = limits;
    tight_u.ref_min_mhz = 400;
    tight_u.ref_max_mhz = 401;
    tight_u.rec0.max_u_mhz = 50;
    assert_eq!(
        validate_gpc_pll_coeff(400_001, 0x0001_2808, &tight_u),
        Err(GpcPlanError::UOutOfRange { u_khz: 50_000 })
    );

    // 1_066_667 kHz * 15 / 8 = 2_000_000.625 kHz -> floor 2_000_000, exceeds max_vco = 2000 MHz.
    let mut tight_vco = limits;
    tight_vco.ref_min_mhz = 1000;
    tight_vco.ref_max_mhz = 1100;
    tight_vco.rec0.max_u_mhz = 200;
    tight_vco.rec0.max_vco_mhz = 2000;
    assert_eq!(
        validate_gpc_pll_coeff(1_066_667, 0x0001_0f08, &tight_vco),
        Err(GpcPlanError::VcoOutOfRange { vco_khz: 2_000_000 })
    );
}

#[test]
fn rollback_preserves_sync_clear_flag_when_clearing_pll_sync_fails() {
    let limits = m40_vbios_limits();
    let mut io = MockGm200Regs::m40_cold_boot();
    let boot_snap = io.regs;
    // Let GPC_PLL enable+lock+SYNC succeed, fail SEL_VCO revert (no: fail GPC_ALT_SRC write so
    // pre_mux_ok succeeded, gpc_mux_touched=true, src_safe=true, then fail PLL_SYNC clear once).
    io.fail_gpc_sync_clear_once = true;
    io.ignore_gpc_alt_src_revert = false;
    // Inject failure on GPC_ALT_SRC write with SOURCE_PLL_BIT so boost enters rollback with
    // sync_touched=true, pre_mux_ok=true, gpc_pll_active=false, src_safe=true.
    struct FailAltSrcOnce(MockGm200Regs, bool);
    impl RegisterIo for FailAltSrcOnce {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.0.read32(offset)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset == GPC_ALT_SRC && (value & SOURCE_PLL_BIT) != 0 && !self.1 {
                self.1 = true;
                return Err(NvStatus(0x22));
            }
            self.0.write32(offset, value)
        }
    }
    let mut wrap = FailAltSrcOnce(io, false);
    let mut saved = boost_gm200_clocks_mode(
        &mut wrap,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .expect("snapshot retained on failed SYNC clear");
    assert!(!saved.gpc_pll_active);
    assert!(!saved.gpc_src_restore_needed);
    assert!(
        saved.gpc_sync_clear_needed,
        "gpc_sync_clear_needed must remain true when clearing PLL_SYNC failed"
    );
    assert!(saved.gpc_restore_needed);
    assert_ne!(wrap.0.get(GPC_PLL).unwrap() & PLL_SYNC, 0);

    // Retry must clear PLL_SYNC (PLL_IDLE | PLL_ENABLE) BEFORE writing PLL_IDLE!
    wrap.0.writes.clear();
    assert_eq!(restore_gm200_clocks(&mut wrap, &mut saved, |_| {}), Ok(()));
    assert!(!saved.gpc_sync_clear_needed);
    let sync_clear_idx = wrap
        .0
        .writes
        .iter()
        .position(|&(r, v)| r == GPC_PLL && v == (PLL_IDLE | PLL_ENABLE))
        .expect("retry must write PLL_IDLE | PLL_ENABLE to clear PLL_SYNC first");
    let disable_idx = wrap
        .0
        .writes
        .iter()
        .position(|&(r, v)| r == GPC_PLL && v == PLL_IDLE)
        .expect("retry must disable PLL after clearing PLL_SYNC");
    assert!(sync_clear_idx < disable_idx);
    assert_eq!(wrap.0.regs, boot_snap);
}

fn synthetic_m40_vf_prom_word(addr: u32) -> u32 {
    let mut rom = [0u8; 0x200];
    // BIT header at 0x20: 0xff 0xb8 "BIT\0", ver=0x01, hsz=12, tsz=6, tcnt=1, csum
    rom[0x20..0x26].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
    rom[0x26] = 0; // bcd_version low
    rom[0x27] = 1; // bcd_version high
    rom[0x28] = 12;
    rom[0x29] = 6;
    rom[0x2a] = 1;
    let mut sum = 0u8;
    for &b in &rom[0x20..0x2b] {
        sum = sum.wrapping_add(b);
    }
    rom[0x2b] = 0u8.wrapping_sub(sum);
    // BIT 'P' v2 token at 0x2c: id=0x50, ver=2, size=0x40, ptr=0x40
    rom[0x2c] = 0x50;
    rom[0x2d] = 2;
    rom[0x2e..0x30].copy_from_slice(&0x40u16.to_le_bytes());
    rom[0x30..0x32].copy_from_slice(&0x40u16.to_le_bytes());
    // 'P' v2 table at 0x40: VDT ptr (+0x20) = 0x100, VF ptr (+0x34) = 0x90
    rom[0x60..0x64].copy_from_slice(&0x100u32.to_le_bytes());
    rom[0x74..0x78].copy_from_slice(&0x90u32.to_le_bytes());
    // VF v0x10 at 0x90: hsz=6, esz=4, ecnt=2, ssz=5, scnt=2
    rom[0x90..0x96].copy_from_slice(&[0x10, 6, 4, 2, 5, 2]);
    // entry[1] at 0x9a: first_sub=0, last_sub=1
    rom[0x9c] = 0;
    rom[0x9d] = 1;
    // sub[0] at 0x9e: 1012.5 MHz (2025 * 500 kHz) -> vdt_idx 0
    rom[0x9e..0xa0].copy_from_slice(&2025u16.to_le_bytes());
    rom[0xa2] = 0;
    // sub[1] at 0xa3: 1500 MHz (3000 * 500 kHz) -> vdt_idx 1
    rom[0xa3..0xa5].copy_from_slice(&3000u16.to_le_bytes());
    rom[0xa7] = 1;
    // VDT v0x20 at 0x100: hsz=9, esz=0x22, ecnt=2
    rom[0x100..0x104].copy_from_slice(&[0x20, 9, 0x22, 2]);
    // vdt[0] at 0x109: next=0xff, min_uv=968_750
    rom[0x10a] = 0xff;
    rom[0x10b..0x10f].copy_from_slice(&968_750u32.to_le_bytes());
    // vdt[1] at 0x12b: next=0xff, min_uv=968_750
    rom[0x12c] = 0xff;
    rom[0x12d..0x131].copy_from_slice(&968_750u32.to_le_bytes());
    let idx = addr as usize;
    if idx + 4 > rom.len() {
        return 0;
    }
    u32::from_le_bytes([rom[idx], rom[idx + 1], rom[idx + 2], rom[idx + 3]])
}

#[test]
fn m40_run8_preserves_alt_div_byte1_sys_alt_src_bit30_and_vf_floor() {
    let mut io = MockGm200Regs::idle_p8();
    io.set(SYS_ALT_SRC, 0x4000_0003);
    io.set(GPC_ALT_DIV, 0x8710_0203);
    io.set(LTC_ALT_DIV, 0x8710_0202);
    io.set(XBAR_ALT_DIV, 0x8710_0202);
    io.set(SYS_ALT_DIV, 0x8710_0002);
    let boot_snap = io.regs;

    let mut saved = boost_gm200_clocks_mode(
        &mut io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::OneSrcOnly,
        None,
        |_| {},
    )
    .expect("run8 cold-boot ALT_DIV/SYS_ALT_SRC must pass preflight");

    assert!(saved.ltc_boosted);
    assert!(io.writes.contains(&(GPC_ALT_DIV, 0x8710_0202)));
    assert!(io.writes.contains(&(GPC_ALT_DIV, 0x8710_0201)));
    assert_eq!(io.get(GPC_ALT_DIV), Some(0x8710_0200));
    assert_eq!(io.get(LTC_ALT_DIV), Some(0x8710_0201));
    assert_eq!(io.get(XBAR_ALT_DIV), Some(0x8710_0201));
    assert_eq!(io.get(SYS_ALT_DIV), Some(0x8710_0001));
    assert_eq!(io.get(SYS_ALT_SRC), Some(0x4000_0003));
    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert_eq!(io.regs, boot_snap);

    let mut bad_sys = MockGm200Regs::m40_cold_boot();
    bad_sys.set(SYS_ALT_SRC, 0x4000_0103);
    assert_eq!(
        boost_gm200_clocks_mode(
            &mut bad_sys,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::OneSrcOnly,
            None,
            |_| {},
        ),
        None
    );
    assert!(bad_sys.writes.is_empty());

    let cold_boot_uv = 974_751u32;
    assert!(live_volt_meets_vf_min(cold_boot_uv, 968_750));
    assert!(!live_volt_meets_vf_min(cold_boot_uv, 981_250));
    assert!(!live_volt_meets_vf_min(cold_boot_uv, 1_012_500));

    // Distinct VfMinLookup states: Absent vs MinVoltUv vs MalformedOrFault.
    assert_eq!(
        read_prom_gpc_vf_min_volt_uv_checked(|_| 0, 1_012_500),
        VfMinLookup::Absent
    );
    assert_eq!(
        read_prom_gpc_vf_min_volt_uv_checked(|_| 0xbadf_5040, 1_012_500),
        VfMinLookup::MalformedOrFault
    );
    assert_eq!(
        read_prom_gpc_vf_min_volt_uv_checked(
            |a| synthetic_m40_vf_prom_word((a as u32).saturating_sub(0x0030_0000)),
            1_012_500
        ),
        VfMinLookup::MinVoltUv(968_750)
    );
    assert_eq!(
        read_prom_gpc_vf_min_volt_uv_checked(
            |a| synthetic_m40_vf_prom_word((a as u32).saturating_sub(0x0030_0000)),
            2_000_000
        ),
        VfMinLookup::MalformedOrFault
    );
}

#[test]
fn m40_gpc_ref_src_bit28_10000003_is_accepted_in_mode2() {
    let mut io = MockGm200Regs::m40_cold_boot();
    io.set(GPC_REF_SRC, 0x1000_0003);
    let limits = m40_vbios_limits();
    let mut saved = boost_gm200_clocks_mode(
        &mut io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        |_| {},
    )
    .expect("live M40 GPC_REF_SRC=0x1000_0003 must pass mode 2");
    assert!(saved.gpc_pll_active);
    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
}

#[test]
fn m40_hub_plls_enable_restore_and_fail_closed() {
    struct MockHubRegs {
        regs: std::collections::BTreeMap<u32, u32>,
        fail_ltc_lock: bool,
        writes: usize,
    }
    impl MockHubRegs {
        fn new(vid: u32) -> Self {
            let mut regs = std::collections::BTreeMap::new();
            regs.insert(0x02_0344, vid);
            regs.insert(SPPLL0_CFG, SPPLL0_LOCKED_VAL);
            regs.insert(SPPLL0_COEFF, SPPLL0_1620_COEFF);
            regs.insert(SEL_VCO, 0x1);
            regs.insert(XBAR_ALT_SRC, 0x3);
            regs.insert(XBAR_REF_SRC, 0x3);
            regs.insert(XBAR_REF_DIV, HUB_REF_DIV_810);
            regs.insert(XBAR_PLL, 0x0001_0000);
            regs.insert(XBAR_COEFF, 0x0001_3701);
            regs.insert(XBAR_CFG2, 0);
            regs.insert(LTC_ALT_SRC, 0x3);
            regs.insert(LTC_REF_SRC, 0x3);
            regs.insert(LTC_REF_DIV, HUB_REF_DIV_810);
            regs.insert(LTC_PLL, 0x0001_0000);
            regs.insert(LTC_COEFF, 0x0001_3701);
            regs.insert(LTC_CFG2, 0);
            regs.insert(SYS_ALT_SRC, 0x3);
            regs.insert(SYS_ALT_DIV, 0x8710_0001);
            regs.insert(SYS_REF_SRC, 0x3);
            regs.insert(SYS_REF_DIV, HUB_REF_DIV_810);
            regs.insert(SYS_PLL, 0x0001_0000);
            regs.insert(SYS_COEFF, 0x0001_4a01);
            regs.insert(SYS_CFG2, 0);
            Self {
                regs,
                fail_ltc_lock: false,
                writes: 0,
            }
        }
    }
    impl RegisterIo for MockHubRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            let mut v = value;
            if matches!(offset, XBAR_PLL | LTC_PLL | SYS_PLL) && (value & PLL_ENABLE) != 0 {
                if !(offset == LTC_PLL && self.fail_ltc_lock) {
                    v |= PLL_LOCKED;
                }
            }
            self.regs.insert(offset, v);
            Ok(())
        }
    }

    // 1. Refuse below stock P0 VID0 (`0x50`) with zero writes.
    let mut low_vid = MockHubRegs::new(0x3c);
    assert_eq!(
        enable_m40_hub_plls(&mut low_vid, PCI_DEVICE_TESLA_M40, |_| {}, &mut |_, _| {}),
        Err(0x8003)
    );
    assert_eq!(low_vid.writes, 0);

    // 2. Happy path: SEL_VCO=7, SYS_ALT_SRC=0x4000_0103, exact coeffs, clean restore.
    let mut io = MockHubRegs::new(0x50);
    let snap = io.regs.clone();
    let mut saved = enable_m40_hub_plls(&mut io, PCI_DEVICE_TESLA_M40, |_| {}, &mut |_, _| {})
        .expect("hub PLLs must enable at VID0=0x50");
    assert_eq!(io.regs.get(&SEL_VCO), Some(&0x7));
    assert_eq!(io.regs.get(&XBAR_COEFF), Some(&M40_P0_XBAR_COEFF));
    assert_eq!(io.regs.get(&LTC_COEFF), Some(&M40_P0_LTC_COEFF));
    assert_eq!(io.regs.get(&SYS_COEFF), Some(&M40_P0_SYS_COEFF));
    assert_eq!(io.regs.get(&SYS_ALT_SRC), Some(&0x4000_0103));
    assert!(restore_m40_hub_plls(&mut io, &mut saved, &mut |_| {}));
    assert_eq!(io.regs, snap);

    // 2b. Explicit mode checks: hub1=979.84 MHz, hub5=864.0 MHz, hub11=980.53 MHz (stock 580).
    for (mode, expected_ltc) in [(1, 0x0001_4b1f), (5, 0x0001_200f), (11, 0x0001_2e13)] {
        let mut m = MockHubRegs::new(0x50);
        let m_snap = m.regs.clone();
        let mut s =
            enable_m40_hub_plls_mode(&mut m, PCI_DEVICE_TESLA_M40, mode, |_| {}, &mut |_, _| {})
                .expect("explicit hub mode must enable at VID0=0x50");
        assert_eq!(m.regs.get(&SEL_VCO), Some(&0x7));
        assert_eq!(m.regs.get(&XBAR_COEFF), Some(&M40_P0_XBAR_COEFF));
        assert_eq!(m.regs.get(&LTC_COEFF), Some(&expected_ltc));
        assert_eq!(m.regs.get(&SYS_COEFF), Some(&M40_P0_SYS_COEFF));
        assert!(restore_m40_hub_plls(&mut m, &mut s, &mut |_| {}));
        assert_eq!(m.regs, m_snap);
    }

    // 2c. Invalid hub mode fails cleanly without touching registers.
    let mut bad = MockHubRegs::new(0x50);
    assert_eq!(
        enable_m40_hub_plls_mode(&mut bad, PCI_DEVICE_TESLA_M40, 99, |_| {}, &mut |_, _| {}),
        Err(0x8000)
    );
    assert_eq!(bad.writes, 0);

    // 3. Mid-sequence LTC lock timeout rolls back XBARPLL cleanly to boot snapshot.
    let mut fail = MockHubRegs::new(0x50);
    fail.fail_ltc_lock = true;
    let fail_snap = fail.regs.clone();
    assert_eq!(
        enable_m40_hub_plls(&mut fail, PCI_DEVICE_TESLA_M40, |_| {}, &mut |_, _| {}),
        Err(0x8041)
    );
    assert_eq!(fail.regs, fail_snap);
}

#[test]
fn m40_napll_dfs_sequence_and_fail_closed() {
    struct MockNapllRegs {
        regs: std::collections::BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        fail_cal_done: bool,
        zero_cal_data: bool,
    }
    impl MockNapllRegs {
        fn new(vid: u32) -> Self {
            let mut r = std::collections::BTreeMap::new();
            r.insert(CRYSTAL_STRAP, 0x8040_008a);
            r.insert(SPPLL0_CFG, SPPLL0_LOCKED_VAL);
            r.insert(SPPLL0_COEFF, SPPLL0_1620_COEFF);
            r.insert(SEL_VCO, 0);
            r.insert(GPC_PLL, 0x0001_0020);
            r.insert(GPC_COEFF, 0x0001_4201);
            r.insert(GPC_CFG2, 0x0200_f0f0);
            r.insert(GPC_DVFS1, 0xe600_1e00);
            r.insert(NAPLL_CAL_SEL, 0x1234_0000);
            r.insert(0x13_7018, 0x1e03_0038);
            r.insert(GPC_REF_SRC, 0x1000_0003);
            r.insert(GPC_REF_DIV, GPC_REF_DIV_405);
            r.insert(GPC_ALT_SRC, 3);
            r.insert(LTC_ALT_SRC, 3);
            r.insert(XBAR_ALT_SRC, 3);
            r.insert(SYS_ALT_SRC, 0x4000_0003);
            r.insert(GPC_ALT_DIV, ONESRC_DIV_324);
            r.insert(LTC_ALT_DIV, ONESRC_DIV_405);
            r.insert(XBAR_ALT_DIV, ONESRC_DIV_405);
            r.insert(SYS_ALT_DIV, ONESRC_DIV_405);
            r.insert(PWM_PERIOD, 0x84);
            r.insert(PWM_DUTY, vid);
            Self {
                regs: r,
                writes: Vec::new(),
                fail_cal_done: false,
                zero_cal_data: false,
            }
        }
    }
    impl RegisterIo for MockNapllRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if (0x0030_0000..0x0032_0000).contains(&offset) {
                return Ok(synthetic_m40_vf_prom_word(offset - 0x0030_0000));
            }
            if offset == 0x13_7018 && self.zero_cal_data {
                return Ok(0);
            }
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((offset, value));
            let mut v = value;
            if offset == GPC_PLL && (value & PLL_ENABLE) != 0 {
                v |= PLL_LOCKED;
            }
            if offset == GPC_DVFS1 {
                if (value & GPC_DVFS1_EN_DFS) != 0 && !self.fail_cal_done {
                    v |= GPC_DVFS1_DFS_CAL_DONE;
                } else {
                    v &= !GPC_DVFS1_DFS_CAL_DONE;
                }
            }
            self.regs.insert(offset, v);
            Ok(())
        }
    }

    // 1. Bounds check on N override (never allow preset 0x42=66 or below 36).
    assert_eq!(gm200_napll_coeff(0), Some(0x0001_2408));
    assert_eq!(gm200_napll_coeff(36), Some(0x0001_2408));
    assert_eq!(gm200_napll_coeff(44), Some(0x0001_2c08));
    assert_eq!(gm200_napll_coeff(35), None);
    assert_eq!(gm200_napll_coeff(45), None);
    assert_eq!(gm200_napll_coeff(66), None);
    assert_eq!(gm200_oc_coeff(44), None);
    assert_eq!(gm200_oc_coeff(45), Some(0x0001_2d08));
    assert_eq!(gm200_oc_coeff(55), Some(0x0001_3708));
    assert_eq!(gm200_oc_coeff(56), None);

    // 1b. Approved VID0 ceiling (0x50..=0x68) and dvfs0_ov handling.
    let mut hi_rej = MockNapllRegs::new(0x69);
    let limits_chk = m40_vbios_limits();
    assert!(boost_gm200_clocks_mode_napll_ov(
        &mut hi_rej,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits_chk),
        None,
        0,
        0,
        55,
        &mut |_, _| {},
        |_| {},
    )
    .is_none());
    assert!(hi_rej.writes.is_empty());

    let mut hi_ok = MockNapllRegs::new(0x68);
    hi_ok.regs.insert(GPC_DVFS1, 0x0000_1e00);
    let mut saved_hi = boost_gm200_clocks_mode_napll_ov(
        &mut hi_ok,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits_chk),
        None,
        0,
        0,
        55,
        &mut |_, _| {},
        |_| {},
    )
    .expect("OC_N=55 must succeed at approved VID0=0x68");
    assert_eq!(hi_ok.regs.get(&GPC_COEFF), Some(&0x0001_3708));
    assert_eq!(
        restore_gm200_clocks(&mut hi_ok, &mut saved_hi, |_| {}),
        Ok(())
    );

    let mut dv_ov = MockNapllRegs::new(0x50);
    dv_ov.regs.insert(GPC_DVFS0, 0x4000_0024);
    let mut saved_dv = boost_gm200_clocks_mode_napll_ov(
        &mut dv_ov,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits_chk),
        Some(39),
        2,
        0x101e,
        0,
        &mut |_, _| {},
        |_| {},
    )
    .expect("NAPLL=2 N=39 dvfs0_ov=0x101e must succeed");
    assert_eq!(dv_ov.regs.get(&GPC_DVFS0), Some(&0x4000_101e));
    assert_eq!(
        restore_gm200_clocks(&mut dv_ov, &mut saved_dv, |_| {}),
        Ok(())
    );

    // 1c. dvfs0_ov outside 0x7f7f or with a zero coeff/det_max field is refused, zero writes.
    assert!(gm200_dvfs0_ov_valid(0));
    assert!(gm200_dvfs0_ov_valid(0x101e));
    assert!(gm200_dvfs0_ov_valid(0x7f7f));
    for bad in [
        0x8000u32,
        0x0080,
        0x1_101e,
        0x8000_101e,
        0x1000,
        0x001e,
        0x7f00,
        0x007f,
    ] {
        assert!(!gm200_dvfs0_ov_valid(bad), "{bad:#x}");
        let mut io = MockNapllRegs::new(0x50);
        assert!(boost_gm200_clocks_mode_napll_ov(
            &mut io,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::GpcPllNoMclk {
                requested_gpc_khz: 0,
            },
            Some(&limits_chk),
            Some(39),
            2,
            bad,
            0,
            &mut |_, _| {},
            |_| {},
        )
        .is_none());
        assert!(io.writes.is_empty(), "{bad:#x}");
    }

    // 1d. The override/OC path refuses when the VBIOS voltage table is missing (no VF floor).
    let mut no_pwm = m40_vbios_limits();
    no_pwm.volt_pwm = None;
    for (napll_n, oc_n) in [(None, 55u32), (Some(39), 0)] {
        let mut io = MockNapllRegs::new(0x68);
        assert!(boost_gm200_clocks_mode_napll_ov(
            &mut io,
            PCI_DEVICE_TESLA_M40,
            Gm200ClockMode::GpcPllNoMclk {
                requested_gpc_khz: 0,
            },
            Some(&no_pwm),
            napll_n,
            0,
            0,
            oc_n,
            &mut |_, _| {},
            |_| {},
        )
        .is_none());
        assert!(io.writes.is_empty(), "napll_n={napll_n:?} oc_n={oc_n}");
    }

    // 2. Refuse boot voltage (0x3c) for NAPLL/DFS with zero writes.
    let mut low_v = MockNapllRegs::new(0x3c);
    let limits = m40_vbios_limits();
    assert!(boost_gm200_clocks_mode_ext(
        &mut low_v,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        Some(0),
        0,
        &mut |_, _| {},
        |_| {},
    )
    .is_none());
    assert!(low_v.writes.is_empty());

    // 3. Happy path reaches exact stock 580 P0 tuple & restores identically in reverse order.
    let mut io = MockNapllRegs::new(0x50);
    let snap = io.regs.clone();
    let mut notes = Vec::new();
    let mut saved = boost_gm200_clocks_mode_ext(
        &mut io,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        Some(0),
        0,
        &mut |k, v| notes.push((k, v)),
        |_| {},
    )
    .expect("NAPLL/DFS must succeed at VID0=0x50");
    assert!(saved.napll_active);
    assert_eq!(io.regs.get(&GPC_COEFF), Some(&0x0001_2408));
    assert_eq!(io.regs.get(&GPC_CFG2), Some(&0x0200_0909));
    // Bit 28 (0x1000_0000) is preserved from hardware/init (0xe600_1e00 cold, 0xf600_1e00 when set).
    assert_eq!(io.regs.get(&GPC_DVFS1), Some(&0xe600_1e00));
    assert_eq!(io.regs.get(&NAPLL_CAL_SEL), Some(&0x1234_0000));
    assert!(notes.contains(&(0x4c47_07ab, 0x1e)));
    assert!(notes.contains(&(0x4c47_07c5, 0x1e03_0038)));
    // Reverse teardown clears EN_DFS/EN_SDM/bit25 before returning mux to OneSrc.
    let w_before = io.writes.len();
    assert_eq!(restore_gm200_clocks(&mut io, &mut saved, |_| {}), Ok(()));
    assert_eq!(io.regs, snap);
    let td_writes = &io.writes[w_before..];
    let pos_dvfs_clear = td_writes
        .iter()
        .position(|&(r, v)| r == GPC_DVFS1 && v == 0x8000_1e00)
        .expect("must clear NAPLL via 0x8000_ffff first");
    let pos_onesrc = td_writes
        .iter()
        .position(|&(r, _)| r == GPC_ALT_SRC)
        .expect("must return GPC_ALT_SRC to OneSrc");
    assert!(pos_dvfs_clear < pos_onesrc);

    // 4. Calibration timeout rolls back cleanly.
    let mut to = MockNapllRegs::new(0x50);
    to.fail_cal_done = true;
    let to_snap = to.regs.clone();
    let mut to_notes = Vec::new();
    let to_saved = boost_gm200_clocks_mode_ext(
        &mut to,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        Some(0),
        0,
        &mut |k, v| to_notes.push((k, v)),
        |_| {},
    )
    .expect("cal timeout returns saved onesrc state");
    assert!(!to_saved.napll_active);
    assert!(!to_saved.gpc_pll_active);
    assert!(to_notes.contains(&(0x4c47_07ab, 0xdead_0004)));
    let mut to_saved = to_saved;
    assert_eq!(restore_gm200_clocks(&mut to, &mut to_saved, |_| {}), Ok(()));
    to.fail_cal_done = false;
    assert_eq!(
        to.regs.get(&GPC_DVFS1).copied().unwrap() & !GPC_DVFS1_DFS_CAL_DONE,
        to_snap.get(&GPC_DVFS1).copied().unwrap() & !GPC_DVFS1_DFS_CAL_DONE
    );
    to.regs.insert(GPC_DVFS1, *to_snap.get(&GPC_DVFS1).unwrap());
    assert_eq!(to.regs, to_snap);

    // 5. Zero cal_data rolls back cleanly including NAPLL_CAL_SEL.
    let mut zc = MockNapllRegs::new(0x50);
    zc.zero_cal_data = true;
    let zc_snap = zc.regs.clone();
    let mut zc_notes = Vec::new();
    let mut zc_saved = boost_gm200_clocks_mode_ext(
        &mut zc,
        PCI_DEVICE_TESLA_M40,
        Gm200ClockMode::GpcPllNoMclk {
            requested_gpc_khz: 0,
        },
        Some(&limits),
        Some(0),
        0,
        &mut |k, v| zc_notes.push((k, v)),
        |_| {},
    )
    .expect("zero cal_data rolls back cleanly");
    assert!(!zc_saved.napll_active);
    assert!(zc_notes.contains(&(0x4c47_07ab, 0xdead_0007)));
    assert_eq!(restore_gm200_clocks(&mut zc, &mut zc_saved, |_| {}), Ok(()));
    assert_eq!(zc.regs, zc_snap);
}
