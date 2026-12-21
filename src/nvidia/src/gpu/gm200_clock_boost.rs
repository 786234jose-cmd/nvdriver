//! Clean-room GM200 clock boost (stock boot voltage, zero overvolting) and
//! full teardown restore, with opt-in gating and VBIOS-derived limits.
//!
//! Merged from `sithglan/feat/gm200-clock-boost` (PR #1602, GTX 980 Ti) and
//! adapted for Tesla M40 (`10de:17fd`, VBIOS `84.00.56.00.03`) safety:
//! - **Default off:** Controlled by module parameters `gm200_core_clock` (default
//!   `0`) and `gm200_gpc_khz` (default `0`). Mode `0` reads and writes no clock
//!   registers.
//! - **M40 cold-boot dividers:** Accepts `GPC_ALT_DIV` starting at `324 MHz`
//!   (`0x8710_0003`, observed on M40 2026-12-06) or `405 MHz` (`0x8710_0002`,
//!   observed on GTX 980 Ti), and restores every touched domain to its exact
//!   saved boot divider in half-steps.
//! - **M40 `XBAR`/`LTC`/`SYS` ceiling:** Modes `1` and `2` stop `LTC`/`XBAR`/`SYS`
//!   at `540 MHz 1x` (`1080 MHz 2x`, `0x8710_0001`), matching M40 VBIOS P0
//!   (`84.00.56.00.03` P-state 4.0) instead of PR #1602's `810 MHz 1x`.
//! - **2026-12-06 GPCPLL wedge protection:** Enabling `GPCPLL` (`0x137000`) with
//!   its preset boot coefficient (`0x0001_4201`: `M=1, N=66, PL=1`) and then
//!   setting `SEL_VCO` (`0x137100`) bit 0 killed the M40 priv ring (`0xbad00100`
//!   on PRI reads). On GM200 `GPC_REF` is `405 MHz` (`SPPLL0 / 4`), so `M=1, N=66`
//!   targets `u = 405 MHz` and `VCO = 26,730 MHz`. Mode `2` never uses the preset
//!   coefficient: it reads live `ref_khz`, parses the VBIOS PLL Info Table v0x40
//!   (`BIT 'C'` -> `id=0x08`, `reg=0x137000`) and VPSTATE v1.0 boost ceiling
//!   (`nvml_ctrl::read_prom_vbios_vpstate_v10_boost_khz`), computes and validates
//!   `(M, N, PL)` against every VBIOS bound before any write, and re-validates
//!   coefficient/reference/lock readbacks before touching `SEL_VCO`.
//! - **No direct CPU MCLK switch on M40:** PR #1602's `REFMPLL` `405 -> 486 MHz`
//!   step is isolated behind mode `3` and explicitly refused on Tesla M40
//!   (`0x17fd`) because GM200 MCLK switching belongs on the signed PMU (#859).
//!
//! Every register address/value below states its source (`stock 580.178.04`,
//! `VBIOS`, `PR #1602`, `2026-12-06 M40 recording`, or `unverified`).

use super::hbm_clock::is_bus_error;
use super::registers::RegisterIo;
use crate::rmapi::nvml_ctrl::{
    adjust_prom_ptr, prom_bit_header_checked, prom_bit_token_pointer, prom_expansion_rom_delta,
    prom_u16, prom_u32, prom_u8, read_prom_vbios_volt_pwm_v50,
    read_prom_vbios_vpstate_v10_boost_khz, VbiosVoltPwmV50, PROM_BYTES,
};

/// PCI device ID for Tesla M40 (`10de:17fd`, `m40_vbios.bin` PCIR and `hardware/generated.rs`).
pub const PCI_DEVICE_TESLA_M40: u16 = 0x17fd;

/// Default target 1x GPC clock in kHz for mode `2` when `gm200_gpc_khz == 0`.
/// Source: PR #1602 (`M=8, N=40, PL=1` on `405 MHz` ref -> `1012.5 MHz` on GTX 980 Ti at
/// ~973 mV boot voltage; **unproven on M40 silicon at ~975 mV boot voltage**).
pub const DEFAULT_SAFE_GPC_KHZ: u32 = 1_012_500;

/// Crystal strap register (`maxwell_clock.rs`, 580.178.04 `_nv020150rm`/`_nv020152rm`).
const CRYSTAL_STRAP: u32 = 0x10_1000;
/// `SPPLL0` config (`maxwell_clock.rs` / `pmu_level.rs`, 580.178.04 `_nv021066rm`;
/// M40 VBIOS PLL table id `0x41`).
const SPPLL0_CFG: u32 = 0x00_e800;
/// `SPPLL0` coefficient (`maxwell_clock.rs` / `pmu_level.rs`, 580.178.04 `_nv021066rm`).
const SPPLL0_COEFF: u32 = 0x00_e804;
/// `SPPLL0` lock check: bit 0 enable, bit 1 bypass=0, bit 17 locked
/// (PR #1602, matches `maxwell_clock.rs`).
const SPPLL0_LOCKED_MASK: u32 = 0x0002_0003;
const SPPLL0_LOCKED_VAL: u32 = 0x0002_0001;
/// `SPPLL0` `1620 MHz` coeff on `27 MHz` XTAL (`PL=5, N=60=0x3c, M=1`).
/// Source: `maxwell_clock.rs` (`GM200_980TI_IDLE_P8` recording) and PR #1602.
const SPPLL0_1620_COEFF: u32 = 0x0506_3c01;

/// `NV_PTRIM_SYS_SEL_VCO` (`maxwell_clock.rs`, `gm107_p0_boost.rs`, 2026-12-06 M40 recording).
const SEL_VCO: u32 = 0x13_7100;
/// `GPC2CLK` VCO mux select bit (`maxwell_clock.rs`, `gm107_p0_boost.rs`, 2026-12-06 M40 recording).
const GPC_MUX_BIT: u32 = 1 << 0;
/// Alt-src PLL select bit (`gm107_p0_boost.rs`, PR #1602).
const SOURCE_PLL_BIT: u32 = 1 << 28;

/// `GPCPLL` control/status (`maxwell_clock.rs`, `m40_vbios.bin` id `0x08`, 2026-12-06 M40 recording).
const GPC_PLL: u32 = 0x13_7000;
/// `GPCPLL` coefficient `(PL << 16) | (N << 8) | M` (`maxwell_clock.rs`, `gm107_p0_boost.rs`,
/// 2026-12-06 M40 recording).
const GPC_COEFF: u32 = 0x13_7004;
/// `NV_PTRIM_SYS_GPCPLL_CFG2` (signed 8-bit `SDM_DIN` pending `[15:8]` & committed `[7:0]`).
/// Verified in 580.196.07 `_nv021018rm`/`_nv021380rm`: P0 = `0x0200_0909` (`sdm = +9`).
const GPC_CFG2: u32 = 0x13_700c;
const GPC_CFG2_STOCK_P0: u32 = 0x0200_0909;
/// `NV_PTRIM_SYS_GPCPLL_DVFS1` (`maxwell_clock.rs`, 580.178.04 `_nv021016rm`, bit 29 = `EN_SDM`).
const GPC_DVFS0: u32 = 0x13_7010;
const GPC_DVFS0_FIELD_MASK: u32 = 0x7f;
const GPC_DVFS0_DFS_COEFF_STOCK_P0: u32 = 0x21;
const GPC_DVFS0_DFS_DET_MAX_STOCK_P0: u32 = 0x13;
const GPC_DVFS1: u32 = 0x13_7014;
/// Clears `EN_SDM` (bit 29) and NAPLL/DFS fields `[30:16]` for non-adaptive integer mode
/// (`_nv021100rm` non-NAPLL path: `0x137014 &= 0x8000_ffff`).
const GPC_DVFS1_NON_ADAPTIVE_MASK: u32 = 0x8000_ffff;
const GPC_DVFS1_STROBE_BIT7: u32 = 1 << 7;
const GPC_DVFS1_EN_SDM: u32 = 1 << 29;
const GPC_DVFS1_EN_DFS: u32 = 1 << 30;
const GPC_DVFS1_DFS_CAL_DONE: u32 = 1 << 31;
const GPC_DVFS1_FIELD_B_BIT9: u32 = 1 << 25;
const GPC_DVFS1_DFS_COEFF_MASK: u32 = 0x7f00;
const GPC_DVFS1_DFS_COEFF_STOCK: u32 = 0x1e00;
const GPC_NDIV_SLOWDOWN: u32 = 0x13_701c;
const GPC_WAIT_REG: u32 = 0x13_28a0;
/// `NAPLL` calibration selector/data (`580.196.07` `_nv021001rm`, GM107/GM108 only).
const NAPLL_CAL_SEL: u32 = 0x13_7400;
const NAPLL_MIN_N: u32 = 36;
const NAPLL_MAX_N: u32 = 44;
const OC_MIN_N: u32 = 45;
/// Highest integer `N` inside M40 VBIOS `PLL Info Table v0x40` `max_vco = 2800 MHz`
/// (`N=55, M=8, PL=1` -> `VCO = 2784.375 MHz`, `1x = 1392.1875 MHz`).
const OC_MAX_N: u32 = 55;
const VID_DUTY_MIN_APPROVED: u32 = 0x50;
const VID_DUTY_MAX_APPROVED: u32 = 0x68;
/// `GPCPLL` refclk source (`maxwell_clock.rs`, `gm107_p0_boost.rs`, 2026-12-06 M40 recording).
const GPC_REF_SRC: u32 = 0x13_7120;
/// `GPCPLL` refclk LDIV (`maxwell_clock.rs`, `gm107_p0_boost.rs`, 2026-12-06 M40 recording).
const GPC_REF_DIV: u32 = 0x13_7140;
/// `GPC2CLK` alt/OneSrc mux (`maxwell_clock.rs`, `gm107_p0_boost.rs`).
const GPC_ALT_SRC: u32 = 0x13_7160;
/// `LTC2CLK` alt/OneSrc mux (PR #1602; not independently listed in `maxwell_clock.rs`).
const LTC_ALT_SRC: u32 = 0x13_7164;
/// `XBAR2CLK` alt/OneSrc mux (`maxwell_clock.rs`).
const XBAR_ALT_SRC: u32 = 0x13_7168;
/// `SYS2CLK` alt/OneSrc mux (`maxwell_clock.rs`).
const SYS_ALT_SRC: u32 = 0x13_717c;
/// `GPC2CLK` OneSrc LDIV (`maxwell_clock.rs`, 2026-12-06 M40 recording).
const GPC_ALT_DIV: u32 = 0x13_71d0;
/// `LTC2CLK` OneSrc LDIV (PR #1602, 2026-12-06 M40 recording).
const LTC_ALT_DIV: u32 = 0x13_71d4;
/// `XBAR2CLK` OneSrc LDIV (`maxwell_clock.rs`, 2026-12-06 M40 recording).
const XBAR_ALT_DIV: u32 = 0x13_71d8;
/// `SYS2CLK` OneSrc LDIV (`maxwell_clock.rs`, PR #1602; not individually tested on M40).
const SYS_ALT_DIV: u32 = 0x13_726c;

/// OneSrc LDIV value for `SPPLL0 / 2.5 = 648 MHz 2x` (`324 MHz 1x`).
/// Source: 2026-12-06 M40 recording (`0x1371d0` cold boot) and `maxwell_clock.rs` LDIV formula.
const ONESRC_DIV_324: u32 = 0x8710_0003;
/// OneSrc LDIV value for `SPPLL0 / 2.0 = 810 MHz 2x` (`405 MHz 1x`).
/// Source: `maxwell_clock.rs` (`GM200_980TI_IDLE_P8`), PR #1602, 2026-12-06 M40 recording.
const ONESRC_DIV_405: u32 = 0x8710_0002;
/// OneSrc LDIV value for `SPPLL0 / 1.5 = 1080 MHz 2x` (`540 MHz 1x`).
/// Source: PR #1602, M40 VBIOS P0 (`1080 MHz 2x`), 2026-12-06 M40 recording (`0x1371d4/0x1371d8`).
const ONESRC_DIV_540: u32 = 0x8710_0001;
/// OneSrc LDIV value for `SPPLL0 / 1.0 = 1620 MHz 2x` (`810 MHz 1x`).
/// Source: PR #1602, 2026-12-06 M40 recording (`0x1371d0 = 0x87100000`).
const ONESRC_DIV_810: u32 = 0x8710_0000;
/// `SPPLL0` OneSrc LDIV field (`bits [5:0]`, `maxwell_clock.rs:190,195`).
const ONESRC_SPPLL0_DIV_MASK: u32 = 0x3f;
/// `SPPLL1` OneSrc LDIV field (`bits [13:8]`, `maxwell_clock.rs:191,195`).
const ONESRC_SPPLL1_DIV_MASK: u32 = 0x3f00;
const ONESRC_DIV_CTRL_MASK: u32 = !(ONESRC_SPPLL0_DIV_MASK | ONESRC_SPPLL1_DIV_MASK);
const ONESRC_DIV_CTRL_VAL: u32 = 0x8710_0000;

const fn onesrc_div_matches(div: u32, expected_sppll0_div: u32) -> bool {
    (div & ONESRC_DIV_CTRL_MASK) == ONESRC_DIV_CTRL_VAL
        && (div & ONESRC_SPPLL0_DIV_MASK) == (expected_sppll0_div & ONESRC_SPPLL0_DIV_MASK)
}

const fn with_onesrc_sppll0_div(orig: u32, step: u32) -> u32 {
    (orig & !ONESRC_SPPLL0_DIV_MASK) | (step & ONESRC_SPPLL0_DIV_MASK)
}
/// `GPC_REF_DIV` for `SPPLL0 / 4 = 405 MHz` (`steps = 6 + 2 = 8`, `1620 * 2 / 8 = 405`).
/// Source: `maxwell_clock.rs` test, `gm107_p0_boost.rs`, PR #1602.
const GPC_REF_DIV_405: u32 = 0x8710_0606;
/// `GPCPLL`: `PL = 1`, `N = 40 (0x28)`, `M = 8` on `405 MHz` ref -> `2025 MHz 2x` (`1012.5 MHz 1x`).
/// Source: PR #1602 (GTX 980 Ti capture at boot voltage).
const GPC_COEFF_1012_MHZ: u32 = 0x0001_2808;

/// PLL control bits (`maxwell_clock.rs`, `gm107_p0_boost.rs`, PR #1602).
const PLL_ENABLE: u32 = 1 << 0;
const PLL_IDDQ: u32 = 1 << 1;
const PLL_SYNC: u32 = 1 << 2;
const PLL_IDLE: u32 = 1 << 16;
const PLL_LOCKED: u32 = 1 << 17;
const PLL_ACTIVE_MASK: u32 = PLL_LOCKED | PLL_SYNC | PLL_ENABLE;

/// DRAM/REFMPLL registers used only by `LegacyFullWithMclk` (PR #1602 GTX 980 Ti path).
/// Refused on Tesla M40 (`0x17fd`): GM200 MCLK switching must run via the signed PMU (#859).
/// Source: PR #1602 citing 580.178.04 `_nv020717rm`, `_nv012780rm`, `_nv020853rm`,
/// `_nv012781rm`, `_nv020814rm`.
const DRAMCLK_ALT_SWITCH: u32 = 0x13_7300;
const DRAMCLK_ALT_LDIV: u32 = 0x13_7310;
const REFMPLL_REF_SRC: u32 = 0x13_7320;
const DRAMCLK_ALT_SRC: u32 = 0x13_7360;
const DRAMCLK_ALT_MODE: u32 = 0x13_7380;
const FBPA_PLL_STATUS: u32 = 0x13_7390;
const DRAMCLK_BYPASS_CTRL: u32 = 0x13_73f0;
const FBIO_MODE_SWITCH: u32 = 0x13_73f4;

/// `REFMPLL` registers (M40 VBIOS PLL table id `0x0c` confirms base `0x132020`;
/// boot/target values below are from PR #1602 GTX 980 Ti, **not** M40).
const REFMPLL_CFG: u32 = 0x13_2020;
const REFMPLL_COEFF: u32 = 0x13_2024;
const REFMPLL_CFG2_STEP: u32 = 0x13_2028;
const REFMPLL_MODE: u32 = 0x13_202c;
const REFMPLL_SSD0: u32 = 0x13_2030;
const REFMPLL_SSD1: u32 = 0x13_2034;

/// GTX 980 Ti idle P8 `REFMPLL` snapshot values (PR #1602; **not** verified for M40).
const REFMPLL_BOOT_CFG: u32 = 0x2003_0001;
const REFMPLL_BOOT_COEFF: u32 = 0x0002_1d01;
const REFMPLL_BOOT_MODE: u32 = 0x0000_0300;
/// `REFMPLL`: `PL = 2`, `N = 36 (0x24)`, `M = 1` on `27 MHz` XTAL -> `VCO = 972 MHz` (`486 MHz`).
/// Source: PR #1602 (GTX 980 Ti only).
const REFMPLL_COEFF_486_MHZ: u32 = 0x0002_2401;
const FBPA_REFMPLL_READY: u32 = 1 << 16;
const FBPA_REFMPLL_LOCKED: u32 = 1 << 17;

/// Software poll/delay bounds (source: PR #1602 and `gm107_p0_boost.rs`; delays are not
/// independently verified against 580.196.07).
const PLL_LOCK_TIMEOUT_US: u32 = 500;
const ONESRC_STEP_DELAY_US: u32 = 20;
/// Verified `OneSrc` DRAM bypass frequency (`SPPLL0 1620 MHz / 4 = 405 MHz`).
pub const ONESRC_BYPASS_MCLK_KHZ: u32 = 405_000;

/// BIT token IDs and PLL Info Table v0x40 `GPCPLL` entry ID (`rom_bit.rs`, `pll_limits.rs`).
const BIT_TOKEN_CLOCK: u8 = 0x43;
const PLL_INFO_ENTRY_GPC: u8 = 0x08;

/// Opt-in operating mode parsed from module parameter `gm200_core_clock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gm200ClockMode {
    /// Default (`0`): perform zero clock register reads or writes.
    Off,
    /// `1`: step OneSrc bypass dividers only (safe divider path; never enables `GPCPLL` or
    /// `REFMPLL`). `LTC`/`XBAR`/`SYS` stop at `540 MHz 1x` (`0x8710_0001`).
    OneSrcOnly,
    /// `2`: step OneSrc bypass dividers, then enable integer non-adaptive `GPCPLL` strictly
    /// within VBIOS PLL Info Table v0x40 and VPSTATE v1.0 limits. Never touches `REFMPLL`/`MCLK`.
    GpcPllNoMclk { requested_gpc_khz: u32 },
    /// `3`: upstream PR #1602 GTX 980 Ti path including direct CPU `REFMPLL` `405 -> 486 MHz`.
    /// Explicitly refused on Tesla M40 (`PCI device 0x17fd`).
    LegacyFullWithMclk,
}

impl Gm200ClockMode {
    /// Decodes the `gm200_core_clock` / `gm200_gpc_khz` module parameters.
    /// Unknown modes return `None` (fail closed: do nothing).
    pub const fn from_param(mode: u32, requested_gpc_khz: u32) -> Option<Self> {
        match mode {
            0 => Some(Self::Off),
            1 => Some(Self::OneSrcOnly),
            2 => Some(Self::GpcPllNoMclk { requested_gpc_khz }),
            3 => Some(Self::LegacyFullWithMclk),
            _ => None,
        }
    }

    /// Returns `true` if this mode can touch `REFMPLL`/`DRAMCLK_*`.
    pub const fn touches_mclk(self) -> bool {
        matches!(self, Self::LegacyFullWithMclk)
    }
}

/// One record from VBIOS PLL Info Table v0x40 (`pll_limits.rs`, 580.178.04 `_nv000280rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PllInfoRecord {
    pub min_vco_mhz: u16,
    pub max_vco_mhz: u16,
    pub min_u_mhz: u16,
    pub max_u_mhz: u16,
    pub min_m: u8,
    pub max_m: u8,
    pub min_n: u8,
    pub max_n: u8,
    pub min_pl: u8,
    pub max_pl: u8,
    pub flags: u16,
}

/// Compact `Copy` VBIOS limits for `GPCPLL` (`0x137000`), safe for kernel stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpcVbiosLimits {
    /// Valid `GPCPLL` reference clock range in MHz (PLL table entry `w1`/`w2`).
    /// On M40 VBIOS `84.00.56.00.03` (`0x4d19` entry `id=0x08`): `405..=405 MHz`.
    pub ref_min_mhz: u16,
    pub ref_max_mhz: u16,
    pub rec0: PllInfoRecord,
    pub rec1: Option<PllInfoRecord>,
    /// VBIOS VPSTATE v1.0 boost ceiling in 1x kHz (`nvml_ctrl::read_prom_vbios_vpstate_v10_boost_khz`).
    /// On M40 VBIOS `84.00.56.00.03` (`0x6ebc` row `0`): `1_112_000 kHz`.
    pub vpstate_boost_khz: Option<u32>,
    /// Optional VBIOS Voltage Device Table v5.0 PWM bounds for read-only sanity checking.
    /// On M40 VBIOS `84.00.56.00.03` (`0x75a0`): `600_090..=1_275_000 uV`.
    pub volt_pwm: Option<VbiosVoltPwmV50>,
}

/// Verified integer `GPCPLL` plan derived strictly from [`GpcVbiosLimits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpcPllPlan {
    pub coeff: u32,
    pub m: u8,
    pub n: u8,
    pub pl: u8,
    pub ref_khz: u32,
    pub u_khz: u32,
    pub vco_khz: u32,
    pub out_1x_khz: u32,
    pub clamped_from_khz: u32,
    pub cap_khz: u32,
    pub record_index: u8,
}

/// Reason `GPCPLL` planning or coefficient validation refused a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpcPlanError {
    MissingBoostLimit,
    RefOutOfRange {
        ref_khz: u32,
        min_khz: u32,
        max_khz: u32,
    },
    InvalidCoeff,
    MOutOfRange {
        m: u8,
    },
    NOutOfRange {
        n: u8,
    },
    PlOutOfRange {
        pl: u8,
    },
    UOutOfRange {
        u_khz: u32,
    },
    VcoOutOfRange {
        vco_khz: u32,
    },
    ExceedsVbiosMax {
        out_1x_khz: u32,
        max_khz: u32,
    },
    NoValidSolution,
}

fn check_coeff_against_record(
    ref_khz: u32,
    m: u8,
    n: u8,
    pl: u8,
    rec: &PllInfoRecord,
) -> Result<(u32, u32, u32, u64), GpcPlanError> {
    if m == 0 || n == 0 || pl == 0 {
        return Err(GpcPlanError::InvalidCoeff);
    }
    if m < rec.min_m || m > rec.max_m {
        return Err(GpcPlanError::MOutOfRange { m });
    }
    if n < rec.min_n || n > rec.max_n {
        return Err(GpcPlanError::NOutOfRange { n });
    }
    if pl < rec.min_pl || pl > rec.max_pl {
        return Err(GpcPlanError::PlOutOfRange { pl });
    }
    let ref_u64 = u64::from(ref_khz);
    let m_u64 = u64::from(m);
    let u_khz = ref_khz / u32::from(m);
    let min_u_khz = u64::from(rec.min_u_mhz).saturating_mul(1000);
    let max_u_khz = u64::from(rec.max_u_mhz).saturating_mul(1000);
    // Exact cross-multiplication rejects fractional undershoot/overshoot of u bounds.
    if ref_u64 < min_u_khz.saturating_mul(m_u64) || ref_u64 > max_u_khz.saturating_mul(m_u64) {
        return Err(GpcPlanError::UOutOfRange { u_khz });
    }
    let ref_n = ref_u64
        .checked_mul(u64::from(n))
        .ok_or(GpcPlanError::InvalidCoeff)?;
    let vco_u64 = ref_n / m_u64;
    let vco_khz = u32::try_from(vco_u64).map_err(|_| GpcPlanError::InvalidCoeff)?;
    let min_vco_khz = u64::from(rec.min_vco_mhz).saturating_mul(1000);
    let max_vco_khz = u64::from(rec.max_vco_mhz).saturating_mul(1000);
    // Exact cross-multiplication rejects fractional undershoot/overshoot of VCO bounds.
    if ref_n < min_vco_khz.saturating_mul(m_u64) || ref_n > max_vco_khz.saturating_mul(m_u64) {
        return Err(GpcPlanError::VcoOutOfRange { vco_khz });
    }
    let out_1x_khz = vco_khz / u32::from(pl) / 2;
    if out_1x_khz == 0 {
        return Err(GpcPlanError::InvalidCoeff);
    }
    Ok((u_khz, vco_khz, out_1x_khz, ref_n))
}

fn exceeds_1x_khz(ref_n: u64, m: u8, pl: u8, limit_khz: u32) -> bool {
    let denom = u64::from(m).saturating_mul(u64::from(pl)).saturating_mul(2);
    u128::from(ref_n) > u128::from(limit_khz) * u128::from(denom)
}

/// Validates an arbitrary `GPCPLL` coefficient `(PL << 16) | (N << 8) | M` against the
/// live reference frequency and all VBIOS limits. Returns the resulting 1x clock in kHz.
///
/// Rejects the 2026-12-06 M40 preset `0x0001_4201` (`M=1, N=66, PL=1`) on `405 MHz` ref
/// (`M` out of range, `u = 405 MHz > 110 MHz`, `VCO = 26,730 MHz > 2,800 MHz`,
/// `1x = 13,365 MHz > 1,112 MHz`) and even on a mistaken `27 MHz` ref.
pub fn validate_gpc_pll_coeff(
    ref_khz: u32,
    coeff: u32,
    limits: &GpcVbiosLimits,
) -> Result<u32, GpcPlanError> {
    let cap_khz = limits
        .vpstate_boost_khz
        .ok_or(GpcPlanError::MissingBoostLimit)?;
    let min_ref_khz = u32::from(limits.ref_min_mhz).saturating_mul(1000);
    let max_ref_khz = u32::from(limits.ref_max_mhz).saturating_mul(1000);
    if min_ref_khz == 0
        || max_ref_khz < min_ref_khz
        || ref_khz < min_ref_khz
        || ref_khz > max_ref_khz
    {
        return Err(GpcPlanError::RefOutOfRange {
            ref_khz,
            min_khz: min_ref_khz,
            max_khz: max_ref_khz,
        });
    }
    // Reject unexpected upper bits outside `PL[21:16]`, `N[15:8]`, `M[7:0]`.
    if (coeff & !0x003f_ffff) != 0 {
        return Err(GpcPlanError::InvalidCoeff);
    }
    let m = (coeff & 0xff) as u8;
    let n = ((coeff >> 8) & 0xff) as u8;
    let pl = ((coeff >> 16) & 0x3f) as u8;

    let first_err = match check_coeff_against_record(ref_khz, m, n, pl, &limits.rec0) {
        Ok((_u, _vco, out_1x_khz, ref_n)) => {
            if exceeds_1x_khz(ref_n, m, pl, cap_khz) {
                return Err(GpcPlanError::ExceedsVbiosMax {
                    out_1x_khz,
                    max_khz: cap_khz,
                });
            }
            return Ok(out_1x_khz);
        }
        Err(e) => e,
    };
    if let Some(rec1) = &limits.rec1 {
        if let Ok((_u, _vco, out_1x_khz, ref_n)) =
            check_coeff_against_record(ref_khz, m, n, pl, rec1)
        {
            if exceeds_1x_khz(ref_n, m, pl, cap_khz) {
                return Err(GpcPlanError::ExceedsVbiosMax {
                    out_1x_khz,
                    max_khz: cap_khz,
                });
            }
            return Ok(out_1x_khz);
        }
    }
    Err(first_err)
}

/// Computes the highest valid integer `GPCPLL` coefficient at or below
/// `requested_gpc_khz` (or [`DEFAULT_SAFE_GPC_KHZ`] when `0`), clamped to
/// `limits.vpstate_boost_khz` and checked against every VBIOS PLL record bound.
pub fn plan_gpc_pll_coeff(
    ref_khz: u32,
    requested_gpc_khz: u32,
    limits: &GpcVbiosLimits,
) -> Result<GpcPllPlan, GpcPlanError> {
    let cap_khz = limits
        .vpstate_boost_khz
        .ok_or(GpcPlanError::MissingBoostLimit)?;
    let min_ref_khz = u32::from(limits.ref_min_mhz).saturating_mul(1000);
    let max_ref_khz = u32::from(limits.ref_max_mhz).saturating_mul(1000);
    if min_ref_khz == 0
        || max_ref_khz < min_ref_khz
        || ref_khz < min_ref_khz
        || ref_khz > max_ref_khz
    {
        return Err(GpcPlanError::RefOutOfRange {
            ref_khz,
            min_khz: min_ref_khz,
            max_khz: max_ref_khz,
        });
    }
    let clamped_from_khz = if requested_gpc_khz == 0 {
        DEFAULT_SAFE_GPC_KHZ
    } else {
        requested_gpc_khz
    };
    let target_khz = clamped_from_khz.min(cap_khz);

    let mut best: Option<GpcPllPlan> = None;
    let records = [(0u8, Some(&limits.rec0)), (1u8, limits.rec1.as_ref())];
    for (record_index, rec_opt) in records {
        let Some(rec) = rec_opt else { continue };
        let min_pl = rec.min_pl.max(1);
        let max_pl = rec.max_pl.min(0x3f);
        let min_m = rec.min_m.max(1);
        let max_m = rec.max_m;
        let min_n = rec.min_n.max(1);
        let max_n = rec.max_n;
        if min_pl > max_pl || min_m > max_m || min_n > max_n {
            continue;
        }
        for pl in min_pl..=max_pl {
            for m in min_m..=max_m {
                for n in min_n..=max_n {
                    let Ok((u_khz, vco_khz, out_1x_khz, ref_n)) =
                        check_coeff_against_record(ref_khz, m, n, pl, rec)
                    else {
                        continue;
                    };
                    if exceeds_1x_khz(ref_n, m, pl, target_khz)
                        || exceeds_1x_khz(ref_n, m, pl, cap_khz)
                    {
                        continue;
                    }
                    let coeff = (u32::from(pl) << 16) | (u32::from(n) << 8) | u32::from(m);
                    let better = match best {
                        None => true,
                        Some(prev) => out_1x_khz > prev.out_1x_khz,
                    };
                    if better {
                        best = Some(GpcPllPlan {
                            coeff,
                            m,
                            n,
                            pl,
                            ref_khz,
                            u_khz,
                            vco_khz,
                            out_1x_khz,
                            clamped_from_khz,
                            cap_khz,
                            record_index,
                        });
                    }
                }
            }
        }
    }
    best.ok_or(GpcPlanError::NoValidSolution)
}

/// Reads `GPCPLL` VBIOS limits directly through BAR0 `PROM_BASE` (`0x30_0000`) 32-bit
/// reads with zero heap or stack ROM buffer. Fails closed on any PRI/bus fault.
///
/// Supports both `BIT 'C'` version 1 (`u16` `pll_info_ptr` at `+0x08`, used by Maxwell
/// including M40 `84.00.56.00.03`) and version 2 (`u32` at `+0x00`), matching
/// `rom_bit::parse_bit_clock_ptrs` and `pll_limits::PllLimits::apply_pll_info_table`.
#[inline(never)]
pub fn read_prom_gpc_vbios_limits(mut rd32: impl FnMut(u64) -> u32) -> Option<GpcVbiosLimits> {
    let bus_fault = core::cell::Cell::new(false);
    let mut checked_rd = |addr: u64| -> u32 {
        let v = rd32(addr);
        if is_bus_error(v) {
            bus_fault.set(true);
            0
        } else {
            v
        }
    };

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header_checked(&mut checked_rd)?;
    if bus_fault.get() {
        return None;
    }
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut checked_rd);
    if bus_fault.get() {
        return None;
    }

    let mut pll_info_raw = 0u32;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut checked_rd, p) != BIT_TOKEN_CLOCK {
            continue;
        }
        let ver = prom_u8(&mut checked_rd, p + 1);
        let size = u32::from(prom_u16(&mut checked_rd, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut checked_rd, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if size > PROM_BYTES - dptr {
            continue;
        }
        match (ver, size) {
            (1, 14..) => pll_info_raw = u32::from(prom_u16(&mut checked_rd, dptr + 0x08)),
            (2, 24..) => pll_info_raw = prom_u32(&mut checked_rd, dptr),
            _ => continue,
        }
        break;
    }
    if bus_fault.get() {
        return None;
    }
    let table = adjust_prom_ptr(pll_info_raw, image0_end, expansion_delta)?;
    if table.checked_add(5)? > PROM_BYTES || prom_u8(&mut checked_rd, table) != 0x40 {
        return None;
    }
    let table_hdr = u32::from(prom_u8(&mut checked_rd, table + 1));
    let entry_sz = u32::from(prom_u8(&mut checked_rd, table + 2));
    let entry_cnt = u32::from(prom_u8(&mut checked_rd, table + 3));
    let record_sz = u32::from(prom_u8(&mut checked_rd, table + 4));
    // Matches `pll_limits::PllLimits::apply_v40` (and requires full entry words `w1`/`w2` + `record_count`).
    if table_hdr < 5 || entry_sz < 0x10 || record_sz < 0x0e || entry_cnt >= 0x20 || bus_fault.get()
    {
        return None;
    }

    let mut found: Option<(u16, u16, PllInfoRecord, Option<PllInfoRecord>)> = None;
    for idx in 0..entry_cnt {
        let off = table
            .checked_add(table_hdr)?
            .checked_add(idx.checked_mul(entry_sz)?)?;
        if off.checked_add(entry_sz)? > PROM_BYTES {
            return None;
        }
        let id = prom_u8(&mut checked_rd, off);
        let reg = prom_u32(&mut checked_rd, off + 3);
        if id != PLL_INFO_ENTRY_GPC || reg != GPC_PLL {
            continue;
        }
        let records_raw = u32::from(prom_u16(&mut checked_rd, off + 1));
        let ref_min_mhz = prom_u16(&mut checked_rd, off + 7);
        let ref_max_mhz = prom_u16(&mut checked_rd, off + 9);
        let rec_cnt = prom_u8(&mut checked_rd, off + 11);
        if rec_cnt == 0 || rec_cnt > 2 || ref_min_mhz == 0 || ref_max_mhz < ref_min_mhz {
            return None;
        }
        let records_base = adjust_prom_ptr(records_raw, image0_end, expansion_delta)?;
        let read_rec = |r: u32, rd: &mut _| -> Option<PllInfoRecord> {
            let roff = records_base.checked_add(r.checked_mul(record_sz)?)?;
            if roff.checked_add(record_sz)? > PROM_BYTES {
                return None;
            }
            let min_vco_mhz = prom_u16(rd, roff);
            let max_vco_mhz = prom_u16(rd, roff + 2);
            let min_u_mhz = prom_u16(rd, roff + 4);
            let max_u_mhz = prom_u16(rd, roff + 6);
            let min_m = prom_u8(rd, roff + 8);
            let max_m = prom_u8(rd, roff + 9);
            let min_n = prom_u8(rd, roff + 10);
            let max_n = prom_u8(rd, roff + 11);
            let min_pl = prom_u8(rd, roff + 12);
            let max_pl = prom_u8(rd, roff + 13);
            let flags = if record_sz >= 0x10 {
                prom_u16(rd, roff + 14)
            } else {
                0
            };
            if min_vco_mhz == 0
                || max_vco_mhz < min_vco_mhz
                || min_u_mhz == 0
                || max_u_mhz < min_u_mhz
            {
                return None;
            }
            Some(PllInfoRecord {
                min_vco_mhz,
                max_vco_mhz,
                min_u_mhz,
                max_u_mhz,
                min_m,
                max_m,
                min_n,
                max_n,
                min_pl,
                max_pl,
                flags,
            })
        };
        let rec0 = read_rec(0, &mut checked_rd)?;
        let rec1 = if rec_cnt == 2 {
            Some(read_rec(1, &mut checked_rd)?)
        } else {
            None
        };
        found = Some((ref_min_mhz, ref_max_mhz, rec0, rec1));
        break;
    }
    if bus_fault.get() {
        return None;
    }
    let (ref_min_mhz, ref_max_mhz, rec0, rec1) = found?;
    let vpstate_boost_khz = read_prom_vbios_vpstate_v10_boost_khz(&mut checked_rd);
    if bus_fault.get() {
        return None;
    }
    let volt_pwm = read_prom_vbios_volt_pwm_v50(&mut checked_rd);
    if bus_fault.get() {
        return None;
    }
    Some(GpcVbiosLimits {
        ref_min_mhz,
        ref_max_mhz,
        rec0,
        rec1,
        vpstate_boost_khz,
        volt_pwm,
    })
}

#[inline(always)]
const fn sign_extend_vdt_limit_22(raw: u32) -> i32 {
    let low = raw & 0x3f_ffff;
    if (low & 0x20_0000) != 0 {
        (low | 0xffc0_0000) as i32
    } else {
        low as i32
    }
}

/// Outcome of inspecting the VBIOS `GPC2CLK` VF v0x10 + VDT v0x20 minimum-voltage floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfMinLookup {
    /// No BIT header, `BIT 'P'` v2 token, or VF/VDT table pointers are present in PROM.
    Absent,
    /// Valid floor in microvolts for the first VF point at or above `target_1x_khz`.
    MinVoltUv(u32),
    /// PROM read hit a bus/PRI error, table magic/bounds failed, or target exceeded table.
    MalformedOrFault,
}

/// Reads the VBIOS VDT v0x20 minimum voltage (uV) for the first `GPC2CLK` VF v0x10 point
/// (`BIT 'P'` v2 `+0x34`, `entry[1]`) at or above `target_1x_khz`, distinguishing genuinely
/// absent tables from malformed data or BAR0 PROM read faults.
#[inline(never)]
pub fn read_prom_gpc_vf_min_volt_uv_checked(
    mut rd32: impl FnMut(u64) -> u32,
    target_1x_khz: u32,
) -> VfMinLookup {
    const TOKEN_PERF: u8 = 0x50;
    const VF_PTR_SLOT: u32 = 0x34;
    const VDT_PTR_SLOT: u32 = 0x20;
    const VDT_MAX_CHAIN: usize = 5;
    const VDT_NO_LINK: u8 = 0xff;

    let bus_fault = core::cell::Cell::new(false);
    let mut checked_rd = |addr: u64| -> u32 {
        let v = rd32(addr);
        if is_bus_error(v) {
            bus_fault.set(true);
            0
        } else {
            v
        }
    };
    let Some((bit_off, hdr_sz, tok_sz, tok_cnt)) = prom_bit_header_checked(&mut checked_rd) else {
        return if bus_fault.get() {
            VfMinLookup::MalformedOrFault
        } else {
            VfMinLookup::Absent
        };
    };
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut checked_rd);
    if bus_fault.get() {
        return VfMinLookup::MalformedOrFault;
    }
    let mut saw_perf = false;
    let mut vf_raw = 0u32;
    let mut vdt_raw = 0u32;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut checked_rd, p) != TOKEN_PERF || prom_u8(&mut checked_rd, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut checked_rd, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut checked_rd, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            return VfMinLookup::MalformedOrFault;
        };
        if size > PROM_BYTES - dptr || size < VF_PTR_SLOT + 4 {
            return VfMinLookup::MalformedOrFault;
        }
        saw_perf = true;
        vdt_raw = prom_u32(&mut checked_rd, dptr + VDT_PTR_SLOT);
        vf_raw = prom_u32(&mut checked_rd, dptr + VF_PTR_SLOT);
        break;
    }
    if bus_fault.get() {
        return VfMinLookup::MalformedOrFault;
    }
    if !saw_perf || (vf_raw == 0 && vdt_raw == 0) {
        return VfMinLookup::Absent;
    }
    let (Some(vf), Some(vdt)) = (
        adjust_prom_ptr(vf_raw, image0_end, expansion_delta),
        adjust_prom_ptr(vdt_raw, image0_end, expansion_delta),
    ) else {
        return VfMinLookup::MalformedOrFault;
    };
    if vf.checked_add(6).is_none_or(|e| e > PROM_BYTES) || prom_u8(&mut checked_rd, vf) != 0x10 {
        return VfMinLookup::MalformedOrFault;
    }
    let vf_hdr = u32::from(prom_u8(&mut checked_rd, vf + 1));
    let vf_esz = u32::from(prom_u8(&mut checked_rd, vf + 2));
    let vf_ecnt = u32::from(prom_u8(&mut checked_rd, vf + 3));
    let vf_ssz = u32::from(prom_u8(&mut checked_rd, vf + 4));
    let vf_scnt = u32::from(prom_u8(&mut checked_rd, vf + 5));
    if vf_ecnt < 2 || vf_esz < 4 || vf_ssz < 5 || vf_scnt == 0 || bus_fault.get() {
        return VfMinLookup::MalformedOrFault;
    }
    let Some(ent1) = vf.checked_add(vf_hdr).and_then(|v| v.checked_add(vf_esz)) else {
        return VfMinLookup::MalformedOrFault;
    };
    if ent1.checked_add(vf_esz).is_none_or(|e| e > PROM_BYTES) {
        return VfMinLookup::MalformedOrFault;
    }
    let first_sub = u32::from(prom_u8(&mut checked_rd, ent1 + 2));
    let last_sub = u32::from(prom_u8(&mut checked_rd, ent1 + 3));
    if first_sub > last_sub || last_sub >= vf_scnt {
        return VfMinLookup::MalformedOrFault;
    }
    let Some(sub_base) = vf
        .checked_add(vf_hdr)
        .and_then(|v| v.checked_add(vf_ecnt.checked_mul(vf_esz)?))
    else {
        return VfMinLookup::MalformedOrFault;
    };
    let mut vdt_idx: Option<u8> = None;
    for s in first_sub..=last_sub {
        let Some(off) = s.checked_mul(vf_ssz).and_then(|d| sub_base.checked_add(d)) else {
            return VfMinLookup::MalformedOrFault;
        };
        if off.checked_add(vf_ssz).is_none_or(|e| e > PROM_BYTES) {
            return VfMinLookup::MalformedOrFault;
        }
        let freq_1x_khz = u32::from(prom_u16(&mut checked_rd, off)).saturating_mul(500);
        if freq_1x_khz >= target_1x_khz {
            vdt_idx = Some(prom_u8(&mut checked_rd, off + 4));
            break;
        }
    }
    let Some(mut cur) = vdt_idx else {
        return VfMinLookup::MalformedOrFault;
    };
    if vdt.checked_add(4).is_none_or(|e| e > PROM_BYTES) || prom_u8(&mut checked_rd, vdt) != 0x20 {
        return VfMinLookup::MalformedOrFault;
    }
    let vdt_hdr = u32::from(prom_u8(&mut checked_rd, vdt + 1));
    let vdt_esz = u32::from(prom_u8(&mut checked_rd, vdt + 2));
    let vdt_ecnt = prom_u8(&mut checked_rd, vdt + 3);
    if vdt_hdr < 9 || vdt_esz < 0x22 || vdt_ecnt == 0 || bus_fault.get() {
        return VfMinLookup::MalformedOrFault;
    }
    let mut total_min_uv = 0i64;
    for _ in 0..VDT_MAX_CHAIN {
        if cur == VDT_NO_LINK {
            break;
        }
        if cur >= vdt_ecnt {
            return VfMinLookup::MalformedOrFault;
        }
        let Some(eoff) = vdt
            .checked_add(vdt_hdr)
            .and_then(|v| v.checked_add(u32::from(cur).checked_mul(vdt_esz)?))
        else {
            return VfMinLookup::MalformedOrFault;
        };
        if eoff.checked_add(10).is_none_or(|e| e > PROM_BYTES) {
            return VfMinLookup::MalformedOrFault;
        }
        let next = prom_u8(&mut checked_rd, eoff + 1);
        let min_uv = sign_extend_vdt_limit_22(prom_u32(&mut checked_rd, eoff + 2));
        let Some(sum) = total_min_uv.checked_add(i64::from(min_uv)) else {
            return VfMinLookup::MalformedOrFault;
        };
        total_min_uv = sum;
        cur = next;
    }
    if bus_fault.get() || cur != VDT_NO_LINK {
        return VfMinLookup::MalformedOrFault;
    }
    match u32::try_from(total_min_uv).ok().filter(|&uv| uv > 0) {
        Some(uv) => VfMinLookup::MinVoltUv(uv),
        None => VfMinLookup::MalformedOrFault,
    }
}

/// Reads the VBIOS VDT v0x20 minimum voltage (uV) for the first `GPC2CLK` VF v0x10 point
/// (`BIT 'P'` v2 `+0x34`, `entry[1]`) at or above `target_1x_khz`, via BAR0 PROM reads only.
#[inline(never)]
pub fn read_prom_gpc_vf_min_volt_uv(
    rd32: impl FnMut(u64) -> u32,
    target_1x_khz: u32,
) -> Option<u32> {
    match read_prom_gpc_vf_min_volt_uv_checked(rd32, target_1x_khz) {
        VfMinLookup::MinVoltUv(uv) => Some(uv),
        VfMinLookup::Absent | VfMinLookup::MalformedOrFault => None,
    }
}

/// Reads the maximum 1x frequency (kHz) from `GPC2CLK` VF v0x10 `entry[1]` (`last_sub`)
/// via BAR0 PROM reads only. Returns `None` on absent/malformed tables or bus/PRI faults.
#[inline(never)]
pub fn read_prom_gpc_vf_max_khz(mut rd32: impl FnMut(u64) -> u32) -> Option<u32> {
    const TOKEN_PERF: u8 = 0x50;
    const VF_PTR_SLOT: u32 = 0x34;

    let bus_fault = core::cell::Cell::new(false);
    let mut checked_rd = |addr: u64| -> u32 {
        let v = rd32(addr);
        if is_bus_error(v) {
            bus_fault.set(true);
            0
        } else {
            v
        }
    };
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header_checked(&mut checked_rd)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut checked_rd);
    if bus_fault.get() {
        return None;
    }
    let mut vf_raw = 0u32;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut checked_rd, p) != TOKEN_PERF || prom_u8(&mut checked_rd, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut checked_rd, p + 2));
        let dptr = adjust_prom_ptr(
            prom_bit_token_pointer(&mut checked_rd, p, tok_sz),
            image0_end,
            expansion_delta,
        )?;
        if size > PROM_BYTES - dptr || size < VF_PTR_SLOT + 4 {
            return None;
        }
        vf_raw = prom_u32(&mut checked_rd, dptr + VF_PTR_SLOT);
        break;
    }
    if bus_fault.get() || vf_raw == 0 {
        return None;
    }
    let vf = adjust_prom_ptr(vf_raw, image0_end, expansion_delta)?;
    if vf.checked_add(6).is_none_or(|e| e > PROM_BYTES) || prom_u8(&mut checked_rd, vf) != 0x10 {
        return None;
    }
    let vf_hdr = u32::from(prom_u8(&mut checked_rd, vf + 1));
    let vf_esz = u32::from(prom_u8(&mut checked_rd, vf + 2));
    let vf_ecnt = u32::from(prom_u8(&mut checked_rd, vf + 3));
    let vf_ssz = u32::from(prom_u8(&mut checked_rd, vf + 4));
    let vf_scnt = u32::from(prom_u8(&mut checked_rd, vf + 5));
    if vf_ecnt < 2 || vf_esz < 4 || vf_ssz < 5 || vf_scnt == 0 || bus_fault.get() {
        return None;
    }
    let ent1 = vf.checked_add(vf_hdr)?.checked_add(vf_esz)?;
    if ent1.checked_add(vf_esz).is_none_or(|e| e > PROM_BYTES) {
        return None;
    }
    let first_sub = u32::from(prom_u8(&mut checked_rd, ent1 + 2));
    let last_sub = u32::from(prom_u8(&mut checked_rd, ent1 + 3));
    if first_sub > last_sub || last_sub >= vf_scnt {
        return None;
    }
    let sub_base = vf
        .checked_add(vf_hdr)?
        .checked_add(vf_ecnt.checked_mul(vf_esz)?)?;
    let off = sub_base.checked_add(last_sub.checked_mul(vf_ssz)?)?;
    if off.checked_add(vf_ssz).is_none_or(|e| e > PROM_BYTES) {
        return None;
    }
    let freq_1x_khz = u32::from(prom_u16(&mut checked_rd, off)).saturating_mul(500);
    if bus_fault.get() || freq_1x_khz == 0 {
        None
    } else {
        Some(freq_1x_khz)
    }
}

pub const fn live_volt_meets_vf_min(live_uv: u32, vf_min_uv: u32) -> bool {
    live_uv >= vf_min_uv
}

/// Failure reason when GM200 teardown restoration cannot confirm exact pre-boost state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gm200RestoreError {
    /// `MCLK` could not be handed off to `OneSrc`, re-locked on boot `REFMPLL`, or switched back.
    MclkRestoreIncomplete,
    /// `GPCPLL` did not confirm shutdown (`PLL_ACTIVE_MASK == 0`) or failed to restore.
    GpcRestoreIncomplete,
    /// One or more `OneSrc` divider writes failed or did not read back at their saved boot values.
    OneSrcRestoreIncomplete,
}

/// Saved GM200 pre-boost clock register snapshot required for exact teardown restore.
#[must_use = "retain this state until GM200 clocks are restored on teardown"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGm200Clocks {
    pub ltc_boosted: bool,
    pub onesrc_restore_needed: bool,
    pub gpc_pll_active: bool,
    /// True once `PLL_SYNC` may be set on `GPC_PLL` and clearing `PLL_SYNC` (while keeping
    /// `PLL_ENABLE` asserted and before restoring `orig_gpc_coeff`) has not yet been confirmed.
    pub gpc_sync_clear_needed: bool,
    pub gpc_src_restore_needed: bool,
    pub gpc_restore_needed: bool,
    /// True while `NAPLL/DFS` (`EN_SDM | EN_DFS | field_0xb_bit9`) may be active on `GPC_DVFS1`.
    pub napll_active: bool,
    /// True if `GPC_CFG2` (`0x13700c`) was written and must be restored while `GPCPLL` is inactive.
    pub napll_cfg2_touched: bool,
    /// True if `NAPLL_CAL_SEL` (`0x137400`) was written by `_nv021001rm` and must be restored.
    pub napll_cal_sel_touched: bool,
    /// True if `GPC_DVFS0` (`0x137010`) `[14:8]`/`[6:0]` was programmed and must be restored.
    pub napll_dvfs0_touched: bool,
    pub mclk_boosted: bool,
    /// True when `MCLK` was moved off boot `REFMPLL` (either boosted, left on `OneSrc`
    /// fallback, or left after an unconfirmed handoff/restore) and still requires restoration.
    pub mclk_restore_needed: bool,
    /// True once `program_refmpll` was entered; false when only the `FBIO`/alt route was touched
    /// so recovery can restore the route without powering down a still-locked boot `REFMPLL`.
    pub mclk_refmpll_touched: bool,
    /// True ONLY when `MCLK` is confirmed running on the verified `405 MHz` `OneSrc` bypass
    /// (`SPPLL0` locked at `1620 MHz`, alt path configured for `/4`, `FBIO_MODE_SWITCH == 0x10000`,
    /// and `(DRAMCLK_BYPASS_CTRL & 3) == 1`).
    pub mclk_on_bypass_fallback: bool,
    orig_sel_vco: u32,
    orig_gpc_alt_src: u32,
    orig_gpc_div: u32,
    orig_ltc_div: u32,
    orig_xbar_div: u32,
    orig_sys_div: u32,
    orig_gpc_pll: u32,
    orig_gpc_coeff: u32,
    orig_gpc_cfg2: u32,
    orig_gpc_dvfs1: u32,
    orig_gpc_dvfs0: u32,
    orig_napll_cal_sel: u32,
    orig_7300: u32,
    orig_7310: u32,
    orig_7360: u32,
    orig_7380: u32,
    orig_73f0: u32,
    orig_refm_cfg: u32,
    orig_refm_coeff: u32,
    orig_refm_step: u32,
    orig_refm_mode: u32,
    orig_refm_ssd0: u32,
    orig_refm_ssd1: u32,
}

impl SavedGm200Clocks {
    /// Returns the verified `OneSrc` bypass memory clock in kHz when fallback kept DRAM on
    /// `OneSrc` (`0` otherwise, letting telemetry decode `REFMPLL` directly).
    pub const fn fallback_mclk_khz(&self) -> u32 {
        if self.mclk_on_bypass_fallback {
            ONESRC_BYPASS_MCLK_KHZ
        } else {
            0
        }
    }

    /// Returns `true` when any GM200 clock domain still requires teardown restoration.
    pub const fn needs_restore(&self) -> bool {
        self.onesrc_restore_needed
            || self.gpc_restore_needed
            || self.napll_active
            || self.napll_cfg2_touched
            || self.napll_cal_sel_touched
            || self.napll_dvfs0_touched
            || self.mclk_restore_needed
    }
}

fn rd(io: &mut impl RegisterIo, reg: u32) -> Option<u32> {
    io.read32(reg).ok().filter(|&v| !is_bus_error(v))
}

fn wr(io: &mut impl RegisterIo, reg: u32, val: u32) -> bool {
    io.write32(reg, val).is_ok()
}

fn wr_verify(io: &mut impl RegisterIo, reg: u32, val: u32) -> bool {
    wr(io, reg, val) && rd(io, reg) == Some(val)
}

/// Computes live `GPCPLL` reference frequency in kHz from `CRYSTAL_STRAP`, `SPPLL0`,
/// `GPC_REF_SRC`, and `GPC_REF_DIV` (matching `maxwell_clock.rs` `_nv021066rm`/`_nv021061rm`).
fn read_live_gpc_ref_khz(io: &mut impl RegisterIo) -> Option<u32> {
    let crystal_khz = match rd(io, CRYSTAL_STRAP)? & 0x0040_0040 {
        0x0000_0000 => 13_500u32,
        0x0000_0040 => 14_318,
        0x0040_0000 => 27_000,
        _ => 25_000,
    };
    let sp0_cfg = rd(io, SPPLL0_CFG)?;
    if (sp0_cfg & SPPLL0_LOCKED_MASK) != SPPLL0_LOCKED_VAL {
        return None;
    }
    let sp0_coeff = rd(io, SPPLL0_COEFF)?;
    let sp0_m = u64::from(sp0_coeff & 0xff);
    let sp0_n = u64::from((sp0_coeff >> 8) & 0xff);
    if sp0_m == 0 || sp0_n == 0 {
        return None;
    }
    let sp0_khz = u32::try_from(u64::from(crystal_khz).checked_mul(sp0_n)? / sp0_m).ok()?;
    let ref_src = rd(io, GPC_REF_SRC)?;
    if !matches!(ref_src, 3 | 0x1000_0003) {
        return None;
    }
    let ref_div = rd(io, GPC_REF_DIV)?;
    let steps = u64::from((ref_div & 0x3f) + 2);
    u32::try_from(u64::from(sp0_khz).checked_mul(2)? / steps)
        .ok()
        .filter(|&v| v != 0)
}

fn is_mclk_on_onesrc(io: &mut impl RegisterIo) -> bool {
    rd(io, SPPLL0_CFG).is_some_and(|v| (v & SPPLL0_LOCKED_MASK) == SPPLL0_LOCKED_VAL)
        && rd(io, SPPLL0_COEFF) == Some(SPPLL0_1620_COEFF)
        && rd(io, DRAMCLK_ALT_MODE) == Some(0)
        && rd(io, DRAMCLK_ALT_SRC) == Some(3)
        && rd(io, DRAMCLK_ALT_SWITCH) == Some(3)
        && rd(io, DRAMCLK_ALT_LDIV).is_some_and(|v| (v & 0x0800_3f3f) == 0x0606)
        && rd(io, FBIO_MODE_SWITCH) == Some(0x0001_0000)
        && rd(io, DRAMCLK_BYPASS_CTRL).is_some_and(|v| (v & 3) == 1)
}

/// Samples the live GM200 DRAM route and returns `Some(405_000)` only when DRAM is
/// confirmed running on the verified `SPPLL0 / 4` `OneSrc` bypass.
pub fn verified_onesrc_mclk_khz(io: &mut impl RegisterIo) -> Option<u32> {
    is_mclk_on_onesrc(io).then_some(ONESRC_BYPASS_MCLK_KHZ)
}

fn boot_refmpll_intact_and_locked(io: &mut impl RegisterIo, saved: &SavedGm200Clocks) -> bool {
    rd(io, REFMPLL_CFG) == Some(saved.orig_refm_cfg)
        && rd(io, REFMPLL_COEFF) == Some(saved.orig_refm_coeff)
        && rd(io, REFMPLL_CFG2_STEP) == Some(saved.orig_refm_step)
        && rd(io, REFMPLL_MODE) == Some(saved.orig_refm_mode)
        && rd(io, REFMPLL_SSD0) == Some(saved.orig_refm_ssd0)
        && rd(io, REFMPLL_SSD1) == Some(saved.orig_refm_ssd1)
        && rd(io, FBPA_PLL_STATUS).is_some_and(|v| (v & FBPA_REFMPLL_LOCKED) != 0)
}

#[allow(clippy::too_many_arguments)]
fn set_and_verify_onesrc_step(
    io: &mut impl RegisterIo,
    gpc: bool,
    ltc: bool,
    xbar_sys: bool,
    orig_gpc_div: u32,
    orig_ltc_div: u32,
    orig_xbar_div: u32,
    orig_sys_div: u32,
    step: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    let gpc_val = with_onesrc_sppll0_div(orig_gpc_div, step);
    let ltc_val = with_onesrc_sppll0_div(orig_ltc_div, step);
    let xbar_val = with_onesrc_sppll0_div(orig_xbar_div, step);
    let sys_val = with_onesrc_sppll0_div(orig_sys_div, step);
    let mut ok = true;
    if gpc {
        ok &= wr(io, GPC_ALT_DIV, gpc_val);
    }
    if ltc {
        ok &= wr(io, LTC_ALT_DIV, ltc_val);
    }
    if xbar_sys {
        ok &= wr(io, XBAR_ALT_DIV, xbar_val);
        ok &= wr(io, SYS_ALT_DIV, sys_val);
    }
    if gpc {
        ok &= rd(io, GPC_ALT_DIV) == Some(gpc_val);
    }
    if ltc {
        ok &= rd(io, LTC_ALT_DIV) == Some(ltc_val);
    }
    if xbar_sys {
        ok &= rd(io, XBAR_ALT_DIV) == Some(xbar_val);
        ok &= rd(io, SYS_ALT_DIV) == Some(sys_val);
    }
    delay_us(ONESRC_STEP_DELAY_US);
    ok
}

/// Steps any touched `OneSrc` domain back down in half-steps to its exact saved boot divider.
fn restore_onesrc_dividers(
    io: &mut impl RegisterIo,
    saved_ltc_boosted: bool,
    orig_gpc_div: u32,
    orig_ltc_div: u32,
    orig_xbar_div: u32,
    orig_sys_div: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    let regs = [
        (GPC_ALT_DIV, true, orig_gpc_div),
        (LTC_ALT_DIV, saved_ltc_boosted, orig_ltc_div),
        (XBAR_ALT_DIV, true, orig_xbar_div),
        (SYS_ALT_DIV, true, orig_sys_div),
    ];
    let mut ok = true;
    for step_val in [ONESRC_DIV_540, ONESRC_DIV_405, ONESRC_DIV_324] {
        let step_low = step_val & ONESRC_SPPLL0_DIV_MASK;
        let mut need = [false; 4];
        let mut target = [0u32; 4];
        let mut any = false;
        for (idx, &(reg, active, orig)) in regs.iter().enumerate() {
            if !active || step_low > (orig & ONESRC_SPPLL0_DIV_MASK) {
                continue;
            }
            match rd(io, reg) {
                Some(cur) if cur == orig => {}
                Some(cur)
                    if (cur & !ONESRC_SPPLL0_DIV_MASK) == (orig & !ONESRC_SPPLL0_DIV_MASK)
                        && (cur & ONESRC_SPPLL0_DIV_MASK) >= step_low => {}
                _ => {
                    need[idx] = true;
                    target[idx] = with_onesrc_sppll0_div(orig, step_low);
                    any = true;
                }
            }
        }
        if any {
            for (idx, &(reg, _, _)) in regs.iter().enumerate() {
                if need[idx] {
                    ok &= wr(io, reg, target[idx]);
                }
            }
            for (idx, &(reg, _, _)) in regs.iter().enumerate() {
                if need[idx] {
                    ok &= rd(io, reg) == Some(target[idx]);
                }
            }
            delay_us(ONESRC_STEP_DELAY_US);
        }
    }
    for &(reg, active, orig) in &regs {
        if active {
            ok &= rd(io, reg) == Some(orig);
        }
    }
    ok
}

fn return_gpc_to_onesrc(
    io: &mut impl RegisterIo,
    orig_gpc_alt_src: u32,
    orig_sel_vco: u32,
) -> bool {
    wr_verify(io, GPC_ALT_SRC, orig_gpc_alt_src)
        && wr_verify(io, SEL_VCO, orig_sel_vco & !GPC_MUX_BIT)
}

fn switch_mclk_to_onesrc(
    io: &mut impl RegisterIo,
    orig_7310: u32,
    orig_73f0: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    if !wr_verify(io, DRAMCLK_ALT_MODE, 0)
        || !wr_verify(io, DRAMCLK_ALT_SRC, 3)
        || !wr_verify(io, DRAMCLK_ALT_SWITCH, 3)
    {
        return false;
    }
    let ldiv = (orig_7310 & 0xffff_c0c0) | 0x0606;
    if !wr(io, DRAMCLK_ALT_LDIV, ldiv) {
        return false;
    }
    let final_ldiv = if (orig_7310 & 0x0800_0000) != 0 {
        let cleared = ldiv & !0x0800_0000;
        if !wr(io, DRAMCLK_ALT_LDIV, cleared) {
            return false;
        }
        cleared
    } else {
        ldiv
    };
    if rd(io, DRAMCLK_ALT_LDIV) != Some(final_ldiv) {
        return false;
    }
    if !wr(io, DRAMCLK_BYPASS_CTRL, (orig_73f0 & !2) | 1) {
        return false;
    }
    if !rd(io, DRAMCLK_BYPASS_CTRL).is_some_and(|v| (v & 3) == 1) {
        return false;
    }
    delay_us(ONESRC_STEP_DELAY_US);

    if !wr(io, FBIO_MODE_SWITCH, 0x0001_0011)
        || !wr(io, FBIO_MODE_SWITCH, 0x0001_0010)
        || !wr(io, FBIO_MODE_SWITCH, 0x0001_0000)
    {
        return false;
    }
    let switched = is_mclk_on_onesrc(io);
    delay_us(10);
    switched
}

fn switch_mclk_to_refmpll(
    io: &mut impl RegisterIo,
    orig_73f0: u32,
    orig_7360: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    if !wr(io, FBIO_MODE_SWITCH, 0x0001_0010)
        || !wr(io, FBIO_MODE_SWITCH, 0x0001_0011)
        || !wr(io, FBIO_MODE_SWITCH, 0x0000_0011)
    {
        return false;
    }
    if !wr(io, DRAMCLK_BYPASS_CTRL, orig_73f0) || !wr(io, DRAMCLK_ALT_SRC, orig_7360) {
        return false;
    }
    let bypass_ok = rd(io, DRAMCLK_BYPASS_CTRL) == Some(orig_73f0);
    let src_ok = rd(io, DRAMCLK_ALT_SRC) == Some(orig_7360);
    let fbio_ok = rd(io, FBIO_MODE_SWITCH) == Some(0x0000_0011);
    delay_us(ONESRC_STEP_DELAY_US);
    bypass_ok && src_ok && fbio_ok
}

fn restore_mclk_alt_regs(
    io: &mut impl RegisterIo,
    orig_7300: u32,
    orig_7310: u32,
    orig_7360: u32,
    orig_7380: u32,
    orig_73f0: u32,
) -> bool {
    wr_verify(io, DRAMCLK_BYPASS_CTRL, orig_73f0)
        && wr_verify(io, DRAMCLK_ALT_SRC, orig_7360)
        && wr_verify(io, DRAMCLK_ALT_SWITCH, orig_7300)
        && wr_verify(io, DRAMCLK_ALT_LDIV, orig_7310)
        && wr_verify(io, DRAMCLK_ALT_MODE, orig_7380)
        && rd(io, FBIO_MODE_SWITCH) == Some(0x0000_0011)
}

#[allow(clippy::too_many_arguments)]
fn program_refmpll(
    io: &mut impl RegisterIo,
    base_cfg: u32,
    coeff: u32,
    mode: u32,
    step_orig: u32,
    ssd0: u32,
    ssd1: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    if !wr(io, REFMPLL_CFG, base_cfg | PLL_IDDQ) {
        return false;
    }
    let _ = rd(io, REFMPLL_CFG);
    delay_us(5);
    if !wr(io, REFMPLL_CFG, base_cfg) {
        return false;
    }
    let mut ready = false;
    for _ in 0..PLL_LOCK_TIMEOUT_US {
        if rd(io, FBPA_PLL_STATUS).is_some_and(|v| (v & FBPA_REFMPLL_READY) != 0) {
            ready = true;
            break;
        }
        delay_us(1);
    }
    if !ready {
        return false;
    }
    if !wr_verify(io, REFMPLL_SSD0, ssd0)
        || !wr_verify(io, REFMPLL_SSD1, ssd1)
        || !wr_verify(io, REFMPLL_COEFF, coeff)
        || !wr_verify(io, REFMPLL_MODE, mode)
    {
        return false;
    }
    if !wr(
        io,
        REFMPLL_CFG2_STEP,
        (step_orig & 0xfff3_ffff) | 0x0008_0000,
    ) || !wr(io, REFMPLL_CFG, base_cfg | PLL_ENABLE)
    {
        return false;
    }
    let mut locked = false;
    for _ in 0..PLL_LOCK_TIMEOUT_US {
        let cfg_locked = rd(io, REFMPLL_CFG).is_some_and(|v| (v & PLL_LOCKED) != 0);
        let fbpa_locked = rd(io, FBPA_PLL_STATUS).is_some_and(|v| (v & FBPA_REFMPLL_LOCKED) != 0);
        if cfg_locked && fbpa_locked {
            locked = true;
            break;
        }
        delay_us(1);
    }
    let step_ok = wr_verify(io, REFMPLL_CFG2_STEP, step_orig & 0xfff3_ffff);
    locked
        && step_ok
        && rd(io, REFMPLL_COEFF) == Some(coeff)
        && rd(io, REFMPLL_MODE) == Some(mode)
        && rd(io, REFMPLL_SSD0) == Some(ssd0)
        && rd(io, REFMPLL_SSD1) == Some(ssd1)
}

/// Shared checked MCLK restoration used by both boost rollback and teardown.
///
/// Requires DRAM to be confirmed on `OneSrc` before reprogramming `REFMPLL`.
/// Returns `(restored_ok, confirmed_on_onesrc_bypass)`.
#[allow(clippy::too_many_arguments)]
fn restore_boot_refmpll_checked(
    io: &mut impl RegisterIo,
    orig_7300: u32,
    orig_7310: u32,
    orig_7360: u32,
    orig_7380: u32,
    orig_73f0: u32,
    orig_refm_cfg: u32,
    orig_refm_coeff: u32,
    orig_refm_step: u32,
    orig_refm_mode: u32,
    orig_refm_ssd0: u32,
    orig_refm_ssd1: u32,
    delay_us: &mut impl FnMut(u32),
) -> (bool, bool) {
    let on_onesrc = if is_mclk_on_onesrc(io) {
        true
    } else {
        switch_mclk_to_onesrc(io, orig_7310, orig_73f0, delay_us)
    };
    if !on_onesrc {
        // Never reprogram REFMPLL while DRAM's OneSrc handoff is unconfirmed.
        return (false, false);
    }
    let base_cfg = orig_refm_cfg & !PLL_ACTIVE_MASK;
    let pll_ok = program_refmpll(
        io,
        base_cfg,
        orig_refm_coeff,
        orig_refm_mode,
        orig_refm_step,
        orig_refm_ssd0,
        orig_refm_ssd1,
        delay_us,
    ) && wr_verify(io, REFMPLL_CFG2_STEP, orig_refm_step);
    if !pll_ok {
        return (false, is_mclk_on_onesrc(io));
    }
    if !switch_mclk_to_refmpll(io, orig_73f0, orig_7360, delay_us) {
        let bypass_ok = switch_mclk_to_onesrc(io, orig_7310, orig_73f0, delay_us);
        return (false, bypass_ok);
    }
    let alt_ok = restore_mclk_alt_regs(io, orig_7300, orig_7310, orig_7360, orig_7380, orig_73f0);
    (alt_ok, false)
}

/// Validates and builds the `GPCPLL_COEFF` word `(M=8, PL=1)` for opt-in `NAPLL/DFS` (`36..=44`).
/// `0` selects the verified stock `580` P0 tuple (`N=36` -> `0x0001_2408`).
pub const fn gm200_napll_coeff(n_override: u32) -> Option<u32> {
    let n = if n_override == 0 {
        NAPLL_MIN_N
    } else {
        n_override
    };
    if n < NAPLL_MIN_N || n > NAPLL_MAX_N {
        return None;
    }
    Some(0x0001_0008 | (n << 8))
}

/// Validates and builds the `GPCPLL_COEFF` word `(M=8, PL=1)` for explicit opt-in non-NAPLL
/// stepping above `1114 MHz` (`N=45..=55` -> `1139.06..=1392.19 MHz`, `VCO <= 2784.4 <= 2800 MHz`).
pub const fn gm200_oc_coeff(n: u32) -> Option<u32> {
    if n < OC_MIN_N || n > OC_MAX_N {
        return None;
    }
    Some(0x0001_0008 | (n << 8))
}

fn disable_gpc_pll_wait_inactive(io: &mut impl RegisterIo, delay_us: &mut impl FnMut(u32)) -> bool {
    if !wr(io, GPC_PLL, PLL_IDLE) {
        return false;
    }
    for _ in 0..PLL_LOCK_TIMEOUT_US {
        if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == 0) {
            return true;
        }
        delay_us(1);
    }
    false
}

fn clear_napll_active(io: &mut impl RegisterIo) -> bool {
    let Some(cur) = rd(io, GPC_DVFS1) else {
        return false;
    };
    let cleared = cur & GPC_DVFS1_NON_ADAPTIVE_MASK;
    wr(io, GPC_DVFS1, cleared)
        && rd(io, GPC_DVFS1)
            .is_some_and(|v| (v & !GPC_DVFS1_DFS_CAL_DONE) == (cleared & !GPC_DVFS1_DFS_CAL_DONE))
}

fn restore_gpc_inactive_regs(
    io: &mut impl RegisterIo,
    orig_gpc_pll: u32,
    orig_gpc_coeff: u32,
    orig_gpc_dvfs1: u32,
    napll_cfg2: Option<u32>,
    napll_cal_sel: Option<u32>,
) -> bool {
    // Restoring `orig_gpc_coeff` (which may be M40's unsafe preset `0x0001_4201`) is safe
    // only after `PLL_ACTIVE_MASK == 0` is confirmed and GPC is back on OneSrc.
    let mut ok = true;
    if let Some(cfg2) = napll_cfg2 {
        ok &= wr_verify(io, GPC_CFG2, cfg2);
    }
    if let Some(sel) = napll_cal_sel {
        ok &= wr_verify(io, NAPLL_CAL_SEL, sel);
    }
    ok && wr_verify(io, GPC_COEFF, orig_gpc_coeff)
        // Bit 31 (DFS_CAL_DONE) is hardware read-only on GM200; verify all writable bits.
        && wr(io, GPC_DVFS1, orig_gpc_dvfs1)
        && rd(io, GPC_DVFS1).is_some_and(|v| {
            (v & !GPC_DVFS1_DFS_CAL_DONE) == (orig_gpc_dvfs1 & !GPC_DVFS1_DFS_CAL_DONE)
        })
        && wr(io, GPC_PLL, orig_gpc_pll)
        && rd(io, GPC_PLL)
            .is_some_and(|v| (v & PLL_ACTIVE_MASK) == (orig_gpc_pll & PLL_ACTIVE_MASK))
}

fn disable_and_restore_gpc_pll(
    io: &mut impl RegisterIo,
    orig_gpc_pll: u32,
    orig_gpc_coeff: u32,
    orig_gpc_dvfs1: u32,
    napll_cfg2: Option<u32>,
    napll_cal_sel: Option<u32>,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    disable_gpc_pll_wait_inactive(io, delay_us)
        && restore_gpc_inactive_regs(
            io,
            orig_gpc_pll,
            orig_gpc_coeff,
            orig_gpc_dvfs1,
            napll_cfg2,
            napll_cal_sel,
        )
}

/// Runs GM200 NAPLL/DFS calibration + `_nv021002rm` readout (`(rd(0x137018) >> 24) & 0x7f`) +
/// enable while `GPCPLL` is on `OneSrc` (`SEL_VCO=0`, `SYNC=0`) after a `40 us` settle delay.
/// Note: `0x137400=0x70` / `0x137404` (`_nv021001rm`) is GM107/GM108 only; GM200/GM204/GM206
/// (`0x1c00_0000` in `_nv005865rm`) uses `0x137018[30:24]` without touching `0x137400`.
fn enable_gm200_napll_dfs(
    io: &mut impl RegisterIo,
    _orig_napll_cal_sel: u32,
    note: &mut impl FnMut(u32, u32),
    delay_us: &mut impl FnMut(u32),
) -> Result<(u32, bool), (u32, bool)> {
    const GPC_DVFS2: u32 = 0x13_7018;
    let Some(cur) = rd(io, GPC_DVFS1) else {
        return Err((0xdead_0001, false));
    };
    note(0x4c47_07c0, cur);
    let cleared = (cur & !(GPC_DVFS1_FIELD_B_BIT9 | GPC_DVFS1_EN_DFS | GPC_DVFS1_DFS_COEFF_MASK))
        | GPC_DVFS1_DFS_COEFF_STOCK;
    if !wr(io, GPC_DVFS1, cleared) {
        return Err((0xdead_0002, false));
    }
    if let Some(after_clr) = rd(io, GPC_DVFS1) {
        note(0x4c47_07c1, after_clr);
    }
    if !wr(io, GPC_DVFS1, cleared | GPC_DVFS1_EN_DFS) {
        return Err((0xdead_0003, false));
    }
    delay_us(2);
    let mut cal_done = false;
    let mut after_en = 0u32;
    for _ in 0..PLL_LOCK_TIMEOUT_US {
        if let Some(v) = rd(io, GPC_DVFS1) {
            after_en = v;
            if (v & GPC_DVFS1_DFS_CAL_DONE) != 0 {
                cal_done = true;
                break;
            }
        }
        delay_us(1);
    }
    note(0x4c47_07c2, after_en);
    if let Some(cfg) = rd(io, GPC_PLL) {
        note(0x4c47_07c3, cfg);
    }
    if !cal_done {
        return Err((0xdead_0004, false));
    }
    let Some(cal_raw) = rd(io, GPC_DVFS2) else {
        return Err((0xdead_0006, false));
    };
    note(0x4c47_07c5, cal_raw);
    if let Some(sv) = rd(io, SEL_VCO) {
        note(0x4c47_07c6, sv);
    }
    let mut cal_data = (cal_raw >> 24) & 0x7f;
    if cal_data == 0 {
        delay_us(40);
        if let Some(cal_late) = rd(io, GPC_DVFS2) {
            note(0x4c47_07c7, cal_late);
            cal_data = (cal_late >> 24) & 0x7f;
        }
        if cal_data == 0 {
            return Err((0xdead_0007, false));
        }
    }
    let Some(post_cal) = rd(io, GPC_DVFS1) else {
        return Err((0xdead_0008, false));
    };
    let target_active = (post_cal & !GPC_DVFS1_DFS_COEFF_MASK)
        | GPC_DVFS1_EN_SDM
        | GPC_DVFS1_EN_DFS
        | GPC_DVFS1_FIELD_B_BIT9
        | GPC_DVFS1_DFS_COEFF_STOCK;
    if !wr(io, GPC_DVFS1, target_active) {
        return Err((0xdead_0009, false));
    }
    let rb = rd(io, GPC_DVFS1);
    if let Some(v) = rb {
        note(0x4c47_07c8, v);
    }
    let verify_ok = rb.is_some_and(|v| {
        (v & !GPC_DVFS1_DFS_CAL_DONE) == (target_active & !GPC_DVFS1_DFS_CAL_DONE)
            && (v & GPC_DVFS1_DFS_CAL_DONE) != 0
    });
    if !verify_ok {
        return Err((0xdead_000a, false));
    }
    Ok((cal_data, false))
}

fn write_dvfs0_field_strobed(io: &mut impl RegisterIo, shift: u32, val: u32) -> bool {
    // Exact 580 `_nv012776rm` / `_nv020806rm` sequence: pulse `0x137014[7]` 1 -> RMW DVFS0 -> 0.
    let Some(dvfs1) = rd(io, GPC_DVFS1) else {
        return false;
    };
    if !wr(io, GPC_DVFS1, dvfs1 | GPC_DVFS1_STROBE_BIT7) {
        return false;
    }
    let write_ok = if let Some(dvfs0) = rd(io, GPC_DVFS0) {
        let mask = GPC_DVFS0_FIELD_MASK << shift;
        wr(
            io,
            GPC_DVFS0,
            (dvfs0 & !mask) | ((val & GPC_DVFS0_FIELD_MASK) << shift),
        )
    } else {
        false
    };
    let clear_ok = if let Some(cur1) = rd(io, GPC_DVFS1) {
        wr(io, GPC_DVFS1, cur1 & !GPC_DVFS1_STROBE_BIT7)
    } else {
        false
    };
    write_ok && clear_ok
}

/// A non-zero `gm200_dvfs0_ov` must be exactly `(det_max << 8) | coeff` inside `0x7f7f` with both
/// fields non-zero; anything else is refused instead of being silently masked.
pub const fn gm200_dvfs0_ov_valid(dvfs0_ov: u32) -> bool {
    dvfs0_ov == 0
        || ((dvfs0_ov & !0x7f7f) == 0
            && (dvfs0_ov & GPC_DVFS0_FIELD_MASK) != 0
            && ((dvfs0_ov >> 8) & GPC_DVFS0_FIELD_MASK) != 0)
}

fn apply_gm200_dvfs0_stock_p0(
    io: &mut impl RegisterIo,
    dvfs0_ov: u32,
    note: &mut impl FnMut(u32, u32),
) -> bool {
    let target_coeff = if dvfs0_ov != 0 {
        dvfs0_ov & GPC_DVFS0_FIELD_MASK
    } else {
        GPC_DVFS0_DFS_COEFF_STOCK_P0
    };
    let target_det_max = if dvfs0_ov != 0 {
        (dvfs0_ov >> 8) & GPC_DVFS0_FIELD_MASK
    } else {
        GPC_DVFS0_DFS_DET_MAX_STOCK_P0
    };
    if let Some(pre) = rd(io, GPC_DVFS0) {
        note(0x4c47_07c9, pre);
    }
    if let Some(sd) = rd(io, GPC_NDIV_SLOWDOWN) {
        note(0x4c47_07cb, sd);
    }
    if let Some(wait) = rd(io, GPC_WAIT_REG) {
        note(0x4c47_07cc, wait);
    }
    if !write_dvfs0_field_strobed(io, 0, target_coeff)
        || !write_dvfs0_field_strobed(io, 8, target_det_max)
    {
        return false;
    }
    let post = rd(io, GPC_DVFS0);
    if let Some(v) = post {
        note(0x4c47_07ca, v);
    }
    post.is_some_and(|v| (v & 0x7f7f) == ((target_det_max << 8) | target_coeff))
}

fn restore_gm200_dvfs0(io: &mut impl RegisterIo, orig_dvfs0: u32) -> bool {
    let orig_det_max = (orig_dvfs0 >> 8) & GPC_DVFS0_FIELD_MASK;
    let orig_coeff = orig_dvfs0 & GPC_DVFS0_FIELD_MASK;
    write_dvfs0_field_strobed(io, 8, orig_det_max)
        && write_dvfs0_field_strobed(io, 0, orig_coeff)
        && rd(io, GPC_DVFS0).is_some_and(|v| (v & 0x7f7f) == (orig_dvfs0 & 0x7f7f))
}

fn commit_gm200_ndiv_slowdown(
    io: &mut impl RegisterIo,
    target_ndiv: u32,
    target_cfg2_hi: u32,
    delay_us: &mut impl FnMut(u32),
    note: &mut impl FnMut(u32, u32),
) -> bool {
    // Exact 580 `_nv020810rm` commit handshake (`0x13701c[22]`/`[31]` + `0x1328a0[24]`).
    let Some(sd0) = rd(io, GPC_NDIV_SLOWDOWN) else {
        return false;
    };
    if !wr(io, GPC_NDIV_SLOWDOWN, sd0 | (1 << 22)) {
        return false;
    }
    let ok_cfg2_hi = rd(io, GPC_CFG2)
        .is_some_and(|c| wr(io, GPC_CFG2, (c & !0xff00) | ((target_cfg2_hi & 0xff) << 8)));
    let ok_coeff = ok_cfg2_hi
        && rd(io, GPC_COEFF)
            .is_some_and(|c| wr(io, GPC_COEFF, (c & !0xff00) | ((target_ndiv & 0xff) << 8)));
    let ok_trig = ok_coeff
        && rd(io, GPC_NDIV_SLOWDOWN).is_some_and(|s| wr(io, GPC_NDIV_SLOWDOWN, s | (1 << 31)));
    let mut locked = false;
    let mut last_wait = 0u32;
    if ok_trig {
        for _ in 0..PLL_LOCK_TIMEOUT_US {
            if let Some(w) = rd(io, GPC_WAIT_REG) {
                last_wait = w;
                if (w & (1 << 24)) != 0 {
                    locked = true;
                    break;
                }
            }
            delay_us(1);
        }
    }
    let ok_cfg2_lo =
        rd(io, GPC_CFG2).is_some_and(|c| wr(io, GPC_CFG2, (c & !0x00ff) | (target_cfg2_hi & 0xff)));
    let ok_clr31 =
        rd(io, GPC_NDIV_SLOWDOWN).is_some_and(|s| wr(io, GPC_NDIV_SLOWDOWN, s & !(1 << 31)));
    let ok_clr22 =
        rd(io, GPC_NDIV_SLOWDOWN).is_some_and(|s| wr(io, GPC_NDIV_SLOWDOWN, s & !(1 << 22)));
    note(
        0x4c47_07cd,
        (u32::from(locked) << 31) | (last_wait & 0x7fff_ffff),
    );
    ok_trig && locked && ok_cfg2_lo && ok_clr31 && ok_clr22
}

/// Safe, mode-gated GM200 clock transition with preflight VBIOS limit enforcement.
/// Wrapper disabling `NAPLL/DFS`; see [`boost_gm200_clocks_mode_ext`].
pub fn boost_gm200_clocks_mode(
    io: &mut impl RegisterIo,
    pci_device: u16,
    mode: Gm200ClockMode,
    vbios_limits: Option<&GpcVbiosLimits>,
    delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    boost_gm200_clocks_mode_ext(
        io,
        pci_device,
        mode,
        vbios_limits,
        None,
        0,
        &mut |_, _| {},
        delay_us,
    )
}

/// Extended GM200 clock transition supporting opt-in `NAPLL/DFS` (`napll_n = Some(0)` selects
/// stock `580` P0 `N=36`, `Some(36..=44)` overrides `N`) or explicit non-NAPLL stepping above
/// `1114 MHz` (`oc_n = 45..=52`, requires live `VID0 == 0x50`). Independent of `gm200_pwr_cap`.
pub fn boost_gm200_clocks_mode_ext(
    io: &mut impl RegisterIo,
    pci_device: u16,
    mode: Gm200ClockMode,
    vbios_limits: Option<&GpcVbiosLimits>,
    napll_n: Option<u32>,
    oc_n: u32,
    note: &mut impl FnMut(u32, u32),
    delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    boost_gm200_clocks_mode_napll(
        io,
        pci_device,
        mode,
        vbios_limits,
        napll_n,
        0,
        oc_n,
        note,
        delay_us,
    )
}

/// Same as [`boost_gm200_clocks_mode_ext`], with opt-in `dvfs0_mode`:
/// - `0` / `1`: legacy (leaves `0x137010` untouched).
/// - `2`: writes stock `580` M40 P0 `0x137010` (`DFS_COEFF=0x21`, `DFS_DET_MAX=0x13`) via
///   `0x137014[7]` strobe (requires M40, `VID0 == 0x50`, `napll_n == Some(0)`).
/// - `3`: mode `2` plus `_nv020810rm` `0x13701c[22]`/`[31]` + `0x1328a0[24]` commit handshake.
#[allow(clippy::too_many_arguments)]
pub fn boost_gm200_clocks_mode_napll(
    io: &mut impl RegisterIo,
    pci_device: u16,
    mode: Gm200ClockMode,
    vbios_limits: Option<&GpcVbiosLimits>,
    napll_n: Option<u32>,
    dvfs0_mode: u32,
    oc_n: u32,
    note: &mut impl FnMut(u32, u32),
    delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    boost_gm200_clocks_mode_napll_ov(
        io,
        pci_device,
        mode,
        vbios_limits,
        napll_n,
        dvfs0_mode,
        0,
        oc_n,
        note,
        delay_us,
    )
}

/// Same as [`boost_gm200_clocks_mode_napll`], with optional `dvfs0_ov` override
/// (`0` = stock P0 `0x1321`, non-zero = `(det_max << 8) | coeff`; refused unless it fits
/// `0x7f7f` with both fields non-zero, see [`gm200_dvfs0_ov_valid`]).
/// Permits owner-approved Tesla M40 `VID0` duty in `0x50..=0x68` (`1099.6..=1249.5 mV`).
#[allow(clippy::too_many_arguments)]
pub fn boost_gm200_clocks_mode_napll_ov(
    io: &mut impl RegisterIo,
    pci_device: u16,
    mode: Gm200ClockMode,
    vbios_limits: Option<&GpcVbiosLimits>,
    napll_n: Option<u32>,
    dvfs0_mode: u32,
    dvfs0_ov: u32,
    oc_n: u32,
    note: &mut impl FnMut(u32, u32),
    mut delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    if mode == Gm200ClockMode::Off {
        return None;
    }
    // Refuse direct CPU REFMPLL/MCLK changes on Tesla M40 (#859).
    if mode.touches_mclk() && pci_device == PCI_DEVICE_TESLA_M40 {
        return None;
    }
    if !gm200_dvfs0_ov_valid(dvfs0_ov) {
        return None;
    }

    // Read all preflight and snapshot registers BEFORE issuing any hardware write so
    // any PRI bus fault rejects cleanly with zero partial register mutations.
    let orig_sel_vco = rd(io, SEL_VCO)?;
    let sp0_cfg = rd(io, SPPLL0_CFG)?;
    let sp0_coeff = rd(io, SPPLL0_COEFF)?;
    let orig_gpc_alt_src = rd(io, GPC_ALT_SRC)?;
    let ltc_src = rd(io, LTC_ALT_SRC)?;
    let xbar_src = rd(io, XBAR_ALT_SRC)?;
    let sys_src = rd(io, SYS_ALT_SRC)?;
    let orig_gpc_div = rd(io, GPC_ALT_DIV)?;
    let orig_ltc_div = rd(io, LTC_ALT_DIV)?;
    let orig_xbar_div = rd(io, XBAR_ALT_DIV)?;
    let orig_sys_div = rd(io, SYS_ALT_DIV)?;

    let orig_gpc_pll = rd(io, GPC_PLL)?;
    let orig_gpc_coeff = rd(io, GPC_COEFF)?;
    let orig_gpc_cfg2 = rd(io, GPC_CFG2)?;
    let orig_gpc_dvfs1 = rd(io, GPC_DVFS1)?;
    let orig_gpc_dvfs0 = rd(io, GPC_DVFS0)?;
    // GM200 uses `0x137018[30:24]` (`_nv021002rm`), never GM107/108's `0x137400` (`_nv021001rm`).
    let orig_napll_cal_sel = 0u32;
    let ref_src = rd(io, GPC_REF_SRC)?;
    let ref_div = rd(io, GPC_REF_DIV)?;

    let orig_7300 = rd(io, DRAMCLK_ALT_SWITCH)?;
    let orig_7310 = rd(io, DRAMCLK_ALT_LDIV)?;
    let orig_7360 = rd(io, DRAMCLK_ALT_SRC)?;
    let orig_7380 = rd(io, DRAMCLK_ALT_MODE)?;
    let orig_73f0 = rd(io, DRAMCLK_BYPASS_CTRL)?;
    let orig_73f4 = rd(io, FBIO_MODE_SWITCH)?;
    let orig_7320 = rd(io, REFMPLL_REF_SRC)?;
    let orig_refm_cfg = rd(io, REFMPLL_CFG)?;
    let orig_refm_coeff = rd(io, REFMPLL_COEFF)?;
    let orig_refm_step = rd(io, REFMPLL_CFG2_STEP)?;
    let orig_refm_mode = rd(io, REFMPLL_MODE)?;
    let orig_refm_ssd0 = rd(io, REFMPLL_SSD0)?;
    let orig_refm_ssd1 = rd(io, REFMPLL_SSD1)?;

    // Accept GPC starting at 324 MHz (M40 cold boot: 0x8710_0203) or 405 MHz (0x8710_0002 / 0x8710_0202).
    let gpc_start_ok = match mode {
        Gm200ClockMode::LegacyFullWithMclk => onesrc_div_matches(orig_gpc_div, ONESRC_DIV_405),
        _ => {
            onesrc_div_matches(orig_gpc_div, ONESRC_DIV_324)
                || onesrc_div_matches(orig_gpc_div, ONESRC_DIV_405)
        }
    };

    // Tesla M40 (`10de:17fd`) reports `HUBK06_SOURCE_DIVIDER` (bit 30, `0x4000_0000`) set on
    // `SYS_ALT_SRC` (`0x13717c = 0x4000_0003` at P8/cold boot; `run8` `4c4702d3`).
    let sys_src_ok = matches!(sys_src, 3 | 0x4000_0003);
    if orig_sel_vco != 0
        || (sp0_cfg & SPPLL0_LOCKED_MASK) != SPPLL0_LOCKED_VAL
        || sp0_coeff != SPPLL0_1620_COEFF
        || orig_gpc_alt_src != 3
        || xbar_src != 3
        || !sys_src_ok
        || !gpc_start_ok
        || !onesrc_div_matches(orig_xbar_div, ONESRC_DIV_405)
        || !onesrc_div_matches(orig_sys_div, ONESRC_DIV_405)
    {
        return None;
    }

    // For mode 2 (`GpcPllNoMclk`), validate live refclk, VBIOS limits, planned coefficient,
    // inactive GPCPLL state, and optional read-only PWM voltage sanity BEFORE any write.
    let napll_coeff = match (mode, napll_n) {
        (Gm200ClockMode::GpcPllNoMclk { .. }, Some(n_req)) => Some(gm200_napll_coeff(n_req)?),
        _ => None,
    };
    let vid_ok = rd(io, 0x02_0344)
        .is_some_and(|v| (VID_DUTY_MIN_APPROVED..=VID_DUTY_MAX_APPROVED).contains(&v));
    if dvfs0_mode >= 2
        && (dvfs0_mode > 3
            || pci_device != PCI_DEVICE_TESLA_M40
            || napll_coeff.is_none()
            || !vid_ok)
    {
        return None;
    }
    let oc_coeff = match (mode, napll_coeff, oc_n) {
        (Gm200ClockMode::GpcPllNoMclk { .. }, None, n) if n != 0 => {
            if pci_device != PCI_DEVICE_TESLA_M40 || !vid_ok {
                return None;
            }
            Some(gm200_oc_coeff(n)?)
        }
        _ => None,
    };
    let override_coeff = napll_coeff.or(oc_coeff);
    let gpc_plan = if let Gm200ClockMode::GpcPllNoMclk { requested_gpc_khz } = mode {
        let limits = vbios_limits?;
        if (orig_gpc_pll & PLL_ACTIVE_MASK) != 0
            || !matches!(ref_src, 3 | 0x1000_0003)
            || ref_div != GPC_REF_DIV_405
        {
            return None;
        }
        let live_ref_khz = read_live_gpc_ref_khz(io)?;
        let plan = if let Some(nc) = override_coeff {
            let n = (nc >> 8) & 0xff;
            // Base integer 1x frequency for `M=8, PL=1` on `405 MHz` ref (`405000 * n / 16`).
            let base_1x_khz = (live_ref_khz.saturating_mul(n)) / 16;
            // The override/OC path never runs without the VBIOS voltage table: without it the
            // live voltage cannot be checked against the VF floor, so refuse.
            {
                let vp = limits.volt_pwm?;
                let mut volt_fault = false;
                let live_uv = vp.live_volt_uv(|off| match rd(io, off as u32) {
                    Some(v) => v,
                    None => {
                        volt_fault = true;
                        u32::MAX
                    }
                });
                let live_uv = live_uv.filter(|_| !volt_fault)?;
                // Enforce VBIOS VF minimum (at least 1012.5 MHz for NAPLL/DFS, 1112 MHz for OC).
                let check_khz = if oc_coeff.is_some() {
                    1_112_000
                } else {
                    base_1x_khz.max(1_012_500)
                };
                match read_prom_gpc_vf_min_volt_uv_checked(
                    |addr| rd(io, addr as u32).unwrap_or(u32::MAX),
                    check_khz,
                ) {
                    VfMinLookup::MinVoltUv(vf_min_uv) => {
                        if !live_volt_meets_vf_min(live_uv, vf_min_uv) {
                            return None;
                        }
                    }
                    VfMinLookup::Absent | VfMinLookup::MalformedOrFault => return None,
                }
            }
            GpcPllPlan {
                ref_khz: live_ref_khz,
                u_khz: live_ref_khz / 8,
                coeff: nc,
                m: 8,
                n: n as u8,
                pl: 1,
                out_1x_khz: base_1x_khz,
                vco_khz: base_1x_khz.saturating_mul(2),
                clamped_from_khz: 0,
                cap_khz: limits.vpstate_boost_khz.unwrap_or(base_1x_khz),
                record_index: 0,
            }
        } else {
            let plan = plan_gpc_pll_coeff(live_ref_khz, requested_gpc_khz, limits).ok()?;
            // Double-check the planned coefficient passes the standalone validator.
            if validate_gpc_pll_coeff(live_ref_khz, plan.coeff, limits).is_err() {
                return None;
            }
            if let Some(vp) = limits.volt_pwm {
                let mut volt_fault = false;
                let live_uv = vp.live_volt_uv(|off| match rd(io, off as u32) {
                    Some(v) => v,
                    None => {
                        volt_fault = true;
                        u32::MAX
                    }
                });
                let live_uv = live_uv.filter(|_| !volt_fault)?;
                match read_prom_gpc_vf_min_volt_uv_checked(
                    |addr| rd(io, addr as u32).unwrap_or(u32::MAX),
                    plan.out_1x_khz,
                ) {
                    VfMinLookup::MinVoltUv(vf_min_uv) => {
                        if !live_volt_meets_vf_min(live_uv, vf_min_uv) {
                            return None;
                        }
                    }
                    VfMinLookup::Absent | VfMinLookup::MalformedOrFault => return None,
                }
            }
            plan
        };
        Some((limits, plan))
    } else {
        None
    };

    // 1. Step OneSrc bypass domains upward in half-steps, confirming every write/readback.
    //    Modes 1/2 stop LTC/XBAR/SYS at 540 MHz 1x (M40 VBIOS P0 = 1080 MHz 2x).
    let ltc_boosted = ltc_src == 3 && onesrc_div_matches(orig_ltc_div, ONESRC_DIV_405);
    let onesrc_restore_needed = true;
    let mut gpc_pll_active = false;
    let mut gpc_sync_clear_needed = false;
    let mut gpc_src_restore_needed = false;
    let mut gpc_restore_needed = false;
    let mut napll_active = false;
    let mut napll_cfg2_touched = false;
    let mut napll_cal_sel_touched = false;
    let mut napll_dvfs0_touched = false;
    let mut mclk_boosted = false;
    let mut mclk_restore_needed = false;
    let mut mclk_refmpll_touched = false;
    let mut mclk_on_bypass_fallback = false;

    let step_ok = {
        let mut ok = true;
        if (orig_gpc_div & ONESRC_SPPLL0_DIV_MASK) == (ONESRC_DIV_324 & ONESRC_SPPLL0_DIV_MASK) {
            ok = set_and_verify_onesrc_step(
                io,
                true,
                false,
                false,
                orig_gpc_div,
                orig_ltc_div,
                orig_xbar_div,
                orig_sys_div,
                ONESRC_DIV_405,
                &mut delay_us,
            );
        }
        if ok {
            ok = set_and_verify_onesrc_step(
                io,
                true,
                ltc_boosted,
                true,
                orig_gpc_div,
                orig_ltc_div,
                orig_xbar_div,
                orig_sys_div,
                ONESRC_DIV_540,
                &mut delay_us,
            );
        }
        if ok {
            let xbar_sys_to_810 = mode == Gm200ClockMode::LegacyFullWithMclk;
            ok = set_and_verify_onesrc_step(
                io,
                true,
                ltc_boosted && xbar_sys_to_810,
                xbar_sys_to_810,
                orig_gpc_div,
                orig_ltc_div,
                orig_xbar_div,
                orig_sys_div,
                ONESRC_DIV_810,
                &mut delay_us,
            );
        }
        ok
    };

    if !step_ok {
        if restore_onesrc_dividers(
            io,
            ltc_boosted,
            orig_gpc_div,
            orig_ltc_div,
            orig_xbar_div,
            orig_sys_div,
            &mut delay_us,
        ) {
            return None;
        }
        return Some(SavedGm200Clocks {
            ltc_boosted,
            onesrc_restore_needed,
            gpc_pll_active,
            gpc_sync_clear_needed,
            gpc_src_restore_needed,
            gpc_restore_needed,
            napll_active,
            napll_cfg2_touched,
            napll_cal_sel_touched,
            napll_dvfs0_touched,
            mclk_boosted,
            mclk_restore_needed,
            mclk_refmpll_touched,
            mclk_on_bypass_fallback,
            orig_sel_vco,
            orig_gpc_alt_src,
            orig_gpc_div,
            orig_ltc_div,
            orig_xbar_div,
            orig_sys_div,
            orig_gpc_pll,
            orig_gpc_coeff,
            orig_gpc_cfg2,
            orig_gpc_dvfs1,
            orig_gpc_dvfs0,
            orig_napll_cal_sel,
            orig_7300,
            orig_7310,
            orig_7360,
            orig_7380,
            orig_73f0,
            orig_refm_cfg,
            orig_refm_coeff,
            orig_refm_step,
            orig_refm_mode,
            orig_refm_ssd0,
            orig_refm_ssd1,
        });
    }

    // 2. Lock GPCPLL in non-adaptive integer mode (modes 2 and 3 only).
    let gpc_target_coeff = match (mode, gpc_plan) {
        (Gm200ClockMode::OneSrcOnly, _) => None,
        (Gm200ClockMode::GpcPllNoMclk { .. }, Some((limits, plan))) => {
            Some((plan.coeff, Some((limits, plan.ref_khz))))
        }
        (Gm200ClockMode::LegacyFullWithMclk, _) => Some((GPC_COEFF_1012_MHZ, None)),
        _ => None,
    };

    if let Some((target_coeff, vbios_check)) = gpc_target_coeff {
        if matches!(ref_src, 3 | 0x1000_0003)
            && ref_div == GPC_REF_DIV_405
            && (orig_gpc_pll & PLL_ACTIVE_MASK) == 0
        {
            // Match `_nv019845rm`/`_nv019846rm` on the NAPLL path: keep `EN_SDM` (bit 29) enabled
            // and keep bit 26 intact while clearing `EN_DFS`/`field_0xb_bit9` prior to cal.
            let target_dvfs1 = if napll_coeff.is_some() {
                (orig_gpc_dvfs1
                    & !(GPC_DVFS1_EN_DFS | GPC_DVFS1_FIELD_B_BIT9 | GPC_DVFS1_DFS_COEFF_MASK))
                    | GPC_DVFS1_EN_SDM
                    | GPC_DVFS1_DFS_COEFF_STOCK
            } else {
                orig_gpc_dvfs1 & GPC_DVFS1_NON_ADAPTIVE_MASK
            };
            // Preserve `0x137000[31:2]` (specifically bit 5 `0x20` PLL detector on M40) on the
            // NAPLL and `oc_n` paths, matching `_nv019845rm` (`andl $-4`) / `_nv019846rm` (`orl $1`).
            let preserve_cfg = napll_coeff.is_some() || override_coeff.is_some();
            let gpc_pll_base = if preserve_cfg {
                (orig_gpc_pll & !0x3) | PLL_IDLE
            } else {
                PLL_IDLE
            };
            let cfg2_ok = if napll_coeff.is_some() {
                napll_cfg2_touched = true;
                wr_verify(io, GPC_CFG2, GPC_CFG2_STOCK_P0)
            } else {
                true
            };
            // On GM200 (0x1c00_0000), `_nv019847rm` / `_nv020717rm` does NOT force PLDIV=0x3f
            // (that was GM10x `_nv019846rm` only), and `_nv019847rm` clears bit 28 on
            // `*_REF_SRC` (`0x137120/124/128/13c` via `_nv020443rm`), NOT `0x137014` (`GPC_DVFS1`,
            // which stays bit 28 = `1` in all 3 stock M40 snapshots). Load `target_coeff` directly.
            let dvfs1_matches = |io: &mut _, want: u32, is_napll: bool| {
                let mask = if is_napll {
                    !GPC_DVFS1_DFS_CAL_DONE
                } else {
                    u32::MAX
                };
                rd(io, GPC_DVFS1).is_some_and(|v| (v & mask) == (want & mask))
            };
            let pre_enable_ok = cfg2_ok
                && wr(io, GPC_DVFS1, target_dvfs1)
                && dvfs1_matches(io, target_dvfs1, napll_coeff.is_some())
                && wr_verify(io, GPC_COEFF, target_coeff)
                && rd(io, GPC_REF_SRC) == Some(ref_src)
                && rd(io, GPC_REF_DIV) == Some(ref_div)
                && match (vbios_check, override_coeff) {
                    (Some((limits, ref_khz)), None) => rd(io, GPC_COEFF).is_some_and(|c| {
                        c == target_coeff && validate_gpc_pll_coeff(ref_khz, c, limits).is_ok()
                    }),
                    (Some(_), Some(_)) => rd(io, GPC_COEFF) == Some(target_coeff),
                    (None, _) => true,
                };
            let prog_ok = pre_enable_ok && wr(io, GPC_PLL, gpc_pll_base | PLL_ENABLE);
            let mut locked = false;
            if prog_ok {
                if preserve_cfg {
                    delay_us(40);
                    let _ = rd(io, GPC_PLL);
                }
                for _ in 0..PLL_LOCK_TIMEOUT_US {
                    if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_LOCKED) != 0) {
                        locked = true;
                        break;
                    }
                    delay_us(1);
                }
            }
            // Calibrate/enable GM200 NAPLL/DFS while GPC is still on OneSrc (`SEL_VCO=0`,
            // `SYNC=0`) using `_nv021002rm` (`0x137018[30:24]`), before asserting `SYNC` & mux.
            let mut napll_cal_ok = true;
            if locked && napll_coeff.is_some() {
                match enable_gm200_napll_dfs(io, orig_napll_cal_sel, note, &mut delay_us) {
                    Ok((cal_data, sel_touched)) => {
                        napll_cal_sel_touched = sel_touched;
                        napll_active = true;
                        note(0x4c47_07ab, cal_data);
                        if dvfs0_mode >= 2 {
                            napll_dvfs0_touched = true;
                            if !apply_gm200_dvfs0_stock_p0(io, dvfs0_ov, note) {
                                napll_cal_ok = false;
                                note(0x4c47_07ab, 0xdead_00d0);
                                if restore_gm200_dvfs0(io, orig_gpc_dvfs0) {
                                    napll_dvfs0_touched = false;
                                }
                                let _ = clear_napll_active(io);
                                napll_active = false;
                            }
                        }
                    }
                    Err((err_code, sel_touched)) => {
                        napll_cal_sel_touched = sel_touched;
                        napll_cal_ok = false;
                        note(0x4c47_07ab, err_code);
                        let _ = clear_napll_active(io);
                    }
                }
            }
            let mut gpc_mux_touched = false;
            let mut sync_touched = false;
            let pre_mux_ok = if locked && napll_cal_ok {
                sync_touched = true;
                wr(io, GPC_PLL, gpc_pll_base | PLL_ENABLE | PLL_SYNC)
                    && rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == PLL_ACTIVE_MASK)
                    && rd(io, GPC_COEFF) == Some(target_coeff)
                    && (napll_active || dvfs1_matches(io, target_dvfs1, napll_coeff.is_some()))
                    && rd(io, GPC_REF_SRC) == Some(ref_src)
                    && rd(io, GPC_REF_DIV) == Some(ref_div)
                    && rd(io, SEL_VCO) == Some(orig_sel_vco)
                    && rd(io, GPC_ALT_SRC) == Some(orig_gpc_alt_src)
                    && match (vbios_check, override_coeff) {
                        (Some((limits, ref_khz)), None) => {
                            validate_gpc_pll_coeff(ref_khz, target_coeff, limits).is_ok()
                        }
                        _ => true,
                    }
            } else {
                false
            };
            if pre_mux_ok {
                gpc_mux_touched = true;
                if wr_verify(io, SEL_VCO, orig_sel_vco | GPC_MUX_BIT)
                    && wr_verify(io, GPC_ALT_SRC, orig_gpc_alt_src | SOURCE_PLL_BIT)
                {
                    gpc_pll_active = true;
                    gpc_sync_clear_needed = true;
                    gpc_restore_needed = true;
                    if dvfs0_mode == 3 && napll_dvfs0_touched {
                        let ndiv = (target_coeff >> 8) & 0xff;
                        let cfg2_hi = GPC_CFG2_STOCK_P0 & 0xff;
                        let _ = commit_gm200_ndiv_slowdown(io, ndiv, cfg2_hi, &mut delay_us, note);
                    }
                }
            }
            if !gpc_pll_active {
                if napll_dvfs0_touched {
                    if restore_gm200_dvfs0(io, orig_gpc_dvfs0) {
                        napll_dvfs0_touched = false;
                    }
                }
                if napll_active {
                    let _ = clear_napll_active(io);
                    napll_active = false;
                }
                // Confirm GPC source is back on OneSrc BEFORE disabling GPCPLL so we never
                // disable a PLL that GPC may still be selecting.
                let src_safe =
                    !gpc_mux_touched || return_gpc_to_onesrc(io, orig_gpc_alt_src, orig_sel_vco);
                if src_safe {
                    // Only clear SYNC while holding ENABLE if this attempt actually wrote SYNC.
                    // Never assert PLL_ENABLE during rollback when pre-enable checks failed
                    // (otherwise an unvalidated preset such as M40's 0x0001_4201 would be enabled).
                    let sync_clr_val = if preserve_cfg {
                        gpc_pll_base | PLL_ENABLE
                    } else {
                        PLL_IDLE | PLL_ENABLE
                    };
                    let sync_cleared = !sync_touched || wr(io, GPC_PLL, sync_clr_val);
                    if !sync_cleared {
                        gpc_sync_clear_needed = true;
                        gpc_restore_needed = true;
                    } else if !disable_and_restore_gpc_pll(
                        io,
                        orig_gpc_pll,
                        orig_gpc_coeff,
                        orig_gpc_dvfs1,
                        napll_cfg2_touched.then_some(orig_gpc_cfg2),
                        napll_cal_sel_touched.then_some(orig_napll_cal_sel),
                        &mut delay_us,
                    ) {
                        gpc_restore_needed = true;
                    } else {
                        gpc_sync_clear_needed = false;
                        gpc_restore_needed = false;
                        napll_cfg2_touched = false;
                        napll_cal_sel_touched = false;
                    }
                } else {
                    gpc_src_restore_needed = true;
                    gpc_sync_clear_needed = sync_touched;
                    gpc_restore_needed = true;
                }
            }
        }
    }

    // 3. Reprogram REFMPLL from 405 MHz -> 486 MHz (+20%) via OneSrc 405 MHz bypass.
    //    Strictly restricted to `LegacyFullWithMclk` (non-M40 GTX 980 Ti path).
    if mode.touches_mclk()
        && orig_73f4 == 0x0000_0011
        && (orig_73f0 & 3) == 2
        && orig_7320 == 0
        && orig_refm_cfg == REFMPLL_BOOT_CFG
        && orig_refm_coeff == REFMPLL_BOOT_COEFF
        && orig_refm_mode == REFMPLL_BOOT_MODE
    {
        if switch_mclk_to_onesrc(io, orig_7310, orig_73f0, &mut delay_us) {
            mclk_refmpll_touched = true;
            let base_cfg = orig_refm_cfg & !PLL_ACTIVE_MASK;
            let locked = program_refmpll(
                io,
                base_cfg,
                REFMPLL_COEFF_486_MHZ,
                orig_refm_mode & !0x300,
                orig_refm_step,
                0,
                0,
                &mut delay_us,
            );
            if locked && switch_mclk_to_refmpll(io, orig_73f0, orig_7360, &mut delay_us) {
                mclk_boosted = true;
                mclk_restore_needed = true;
            } else {
                let (restored_ok, confirmed_bypass) = restore_boot_refmpll_checked(
                    io,
                    orig_7300,
                    orig_7310,
                    orig_7360,
                    orig_7380,
                    orig_73f0,
                    orig_refm_cfg,
                    orig_refm_coeff,
                    orig_refm_step,
                    orig_refm_mode,
                    orig_refm_ssd0,
                    orig_refm_ssd1,
                    &mut delay_us,
                );
                if !restored_ok {
                    mclk_restore_needed = true;
                    mclk_on_bypass_fallback = confirmed_bypass;
                } else {
                    mclk_refmpll_touched = false;
                }
            }
        } else {
            let route_ok = switch_mclk_to_refmpll(io, orig_73f0, orig_7360, &mut delay_us)
                && restore_mclk_alt_regs(io, orig_7300, orig_7310, orig_7360, orig_7380, orig_73f0);
            if !route_ok {
                mclk_restore_needed = true;
                mclk_on_bypass_fallback = is_mclk_on_onesrc(io);
            }
        }
    }

    Some(SavedGm200Clocks {
        ltc_boosted,
        onesrc_restore_needed,
        gpc_pll_active,
        gpc_sync_clear_needed,
        gpc_src_restore_needed,
        gpc_restore_needed,
        napll_active,
        napll_cfg2_touched,
        napll_cal_sel_touched,
        napll_dvfs0_touched,
        mclk_boosted,
        mclk_restore_needed,
        mclk_refmpll_touched,
        mclk_on_bypass_fallback,
        orig_sel_vco,
        orig_gpc_alt_src,
        orig_gpc_div,
        orig_ltc_div,
        orig_xbar_div,
        orig_sys_div,
        orig_gpc_pll,
        orig_gpc_coeff,
        orig_gpc_cfg2,
        orig_gpc_dvfs1,
        orig_gpc_dvfs0,
        orig_napll_cal_sel,
        orig_7300,
        orig_7310,
        orig_7360,
        orig_7380,
        orig_73f0,
        orig_refm_cfg,
        orig_refm_coeff,
        orig_refm_step,
        orig_refm_mode,
        orig_refm_ssd0,
        orig_refm_ssd1,
    })
}

/// Legacy PR #1602 entry point (`LegacyFullWithMclk`, non-M40).
/// Kernel callers must use [`boost_gm200_clocks_mode`] gated by `gm200_core_clock`.
pub fn boost_gm200_clocks(
    io: &mut impl RegisterIo,
    delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    boost_gm200_clocks_mode(io, 0, Gm200ClockMode::LegacyFullWithMclk, None, delay_us)
}

/// Restores GM200 clocks cleanly back to the exact captured pre-boost state.
///
/// Updates `saved` in place as each domain confirms restoration so subsequent retries
/// skip already-restored domains. Returns `Ok(())` only when every modified clock
/// domain confirms restoration.
pub fn restore_gm200_clocks(
    io: &mut impl RegisterIo,
    saved: &mut SavedGm200Clocks,
    mut delay_us: impl FnMut(u32),
) -> Result<(), Gm200RestoreError> {
    let mut first_err: Option<Gm200RestoreError> = None;

    if saved.mclk_restore_needed {
        let mclk_ok = if !saved.mclk_refmpll_touched && boot_refmpll_intact_and_locked(io, saved) {
            switch_mclk_to_refmpll(io, saved.orig_73f0, saved.orig_7360, &mut delay_us)
                && restore_mclk_alt_regs(
                    io,
                    saved.orig_7300,
                    saved.orig_7310,
                    saved.orig_7360,
                    saved.orig_7380,
                    saved.orig_73f0,
                )
        } else {
            let (ok, _bypass) = restore_boot_refmpll_checked(
                io,
                saved.orig_7300,
                saved.orig_7310,
                saved.orig_7360,
                saved.orig_7380,
                saved.orig_73f0,
                saved.orig_refm_cfg,
                saved.orig_refm_coeff,
                saved.orig_refm_step,
                saved.orig_refm_mode,
                saved.orig_refm_ssd0,
                saved.orig_refm_ssd1,
                &mut delay_us,
            );
            ok
        };
        let _ = rd(io, FBIO_MODE_SWITCH);
        if mclk_ok {
            saved.mclk_boosted = false;
            saved.mclk_restore_needed = false;
            saved.mclk_refmpll_touched = false;
            saved.mclk_on_bypass_fallback = false;
        } else {
            saved.mclk_on_bypass_fallback = is_mclk_on_onesrc(io);
            first_err.get_or_insert(Gm200RestoreError::MclkRestoreIncomplete);
        }
    }

    if saved.gpc_restore_needed
        || saved.napll_active
        || saved.napll_cfg2_touched
        || saved.napll_cal_sel_touched
        || saved.napll_dvfs0_touched
    {
        let mut gpc_ok = true;
        // Restore DVFS0 before clearing EN_DFS/EN_SDM (`_nv020795rm`/`_nv020810rm` ramp-down).
        if saved.napll_dvfs0_touched {
            if restore_gm200_dvfs0(io, saved.orig_gpc_dvfs0) {
                saved.napll_dvfs0_touched = false;
            } else {
                gpc_ok = false;
            }
        }
        // Exact `_nv021100rm` reverse teardown: clear EN_DFS/EN_SDM/field_0xb while still locked,
        // before returning GPC2CLK to OneSrc.
        if gpc_ok && saved.napll_active {
            if clear_napll_active(io) {
                saved.napll_active = false;
            } else {
                gpc_ok = false;
            }
        }
        if gpc_ok && (saved.gpc_pll_active || saved.gpc_src_restore_needed) {
            if return_gpc_to_onesrc(io, saved.orig_gpc_alt_src, saved.orig_sel_vco) {
                saved.gpc_src_restore_needed = false;
            } else {
                gpc_ok = false;
            }
        }
        if gpc_ok && (saved.gpc_sync_clear_needed || saved.gpc_pll_active) {
            if wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE) {
                saved.gpc_sync_clear_needed = false;
            } else {
                gpc_ok = false;
            }
        }
        if gpc_ok {
            if disable_gpc_pll_wait_inactive(io, &mut delay_us) {
                // Clear `gpc_pll_active` as soon as OneSrc return and PLL_ACTIVE_MASK==0 are
                // confirmed so a retry after a later GPC_DVFS1/GPC_PLL write failure never
                // re-asserts PLL_ENABLE while `GPC_COEFF` may already hold preset 0x0001_4201.
                saved.gpc_pll_active = false;
                gpc_ok = restore_gpc_inactive_regs(
                    io,
                    saved.orig_gpc_pll,
                    saved.orig_gpc_coeff,
                    saved.orig_gpc_dvfs1,
                    saved.napll_cfg2_touched.then_some(saved.orig_gpc_cfg2),
                    saved
                        .napll_cal_sel_touched
                        .then_some(saved.orig_napll_cal_sel),
                );
                if gpc_ok {
                    saved.napll_cfg2_touched = false;
                    saved.napll_cal_sel_touched = false;
                }
            } else {
                gpc_ok = false;
            }
        }
        if gpc_ok {
            saved.gpc_restore_needed = false;
        } else {
            first_err.get_or_insert(Gm200RestoreError::GpcRestoreIncomplete);
        }
    }

    if saved.onesrc_restore_needed {
        if restore_onesrc_dividers(
            io,
            saved.ltc_boosted,
            saved.orig_gpc_div,
            saved.orig_ltc_div,
            saved.orig_xbar_div,
            saved.orig_sys_div,
            &mut delay_us,
        ) {
            saved.onesrc_restore_needed = false;
        } else {
            first_err.get_or_insert(Gm200RestoreError::OneSrcRestoreIncomplete);
        }
    }

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Saved pre-enable state for Tesla M40 P0 `XBARPLL`, `LTCPLL`, and `SYSPLL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGm200HubPlls {
    orig_sel_vco: u32,
    orig_xbar_src: u32,
    orig_xbar_ref_src: u32,
    orig_xbar_ref_div: u32,
    orig_xbar_pll: u32,
    orig_xbar_coeff: u32,
    orig_ltc_src: u32,
    orig_ltc_ref_src: u32,
    orig_ltc_ref_div: u32,
    orig_ltc_pll: u32,
    orig_ltc_coeff: u32,
    orig_sys_src: u32,
    orig_sys_div: u32,
    orig_sys_ref_src: u32,
    orig_sys_ref_div: u32,
    orig_sys_pll: u32,
    orig_sys_coeff: u32,
    xbar_pll_touched: bool,
    xbar_mux_touched: bool,
    ltc_pll_touched: bool,
    ltc_mux_touched: bool,
    sys_pll_touched: bool,
    sys_mux_touched: bool,
}

const LTC_PLL: u32 = 0x13_7020;
const LTC_COEFF: u32 = 0x13_7024;
const LTC_CFG2: u32 = 0x13_702c;
const LTC_REF_SRC: u32 = 0x13_7124;
const LTC_REF_DIV: u32 = 0x13_7144;
const XBAR_PLL: u32 = 0x13_7040;
const XBAR_COEFF: u32 = 0x13_7044;
const XBAR_CFG2: u32 = 0x13_704c;
const XBAR_REF_SRC: u32 = 0x13_7128;
const XBAR_REF_DIV: u32 = 0x13_7148;
const SYS_PLL: u32 = 0x13_70e0;
const SYS_COEFF: u32 = 0x13_70e4;
const SYS_CFG2: u32 = 0x13_70ec;
const SYS_REF_SRC: u32 = 0x13_713c;
const SYS_REF_DIV: u32 = 0x13_715c;

const XBAR_MUX_BIT: u32 = 1 << 2;
const LTC_MUX_BIT: u32 = 1 << 1;
const SYS_SOURCE_PLL_BIT: u32 = 1 << 8;
const SYS_SOURCE_DIVIDER_BIT: u32 = 1 << 30;
const HUB_REF_DIV_810: u32 = 0x8710_0202;
/// Stock 580 `3004.json`: `M=21, N=52, PL=1` on `810 MHz` ref -> `1002.857 MHz 1x`.
const M40_P0_XBAR_COEFF: u32 = 0x0001_3415;
/// Legacy VBIOS `0x4d19`-valid integer coeff near `88% * 1113.75 = 980.10 MHz`:
/// `M=31, N=75, PL=1` (`u=26.129 MHz`, `VCO=1959.68 MHz`) -> `979.839 MHz 1x`.
const M40_P0_LTC_COEFF: u32 = 0x0001_4b1f;
/// Explicit fallback `gm200_p0_hub=5`: `M=15, N=32, PL=1` (`u=54 MHz`, `VCO=1728 MHz`) -> `864.0 MHz 1x`.
const M40_P0_LTC_864_COEFF: u32 = 0x0001_200f;
/// Explicit stock 580 `1113/3505` `gm200_p0_hub=11`: `M=19, N=46, PL=1` (`u=42.632 MHz`) -> `980.526 MHz 1x`.
const M40_P0_LTC_STOCK580_COEFF: u32 = 0x0001_2e13;
/// Stock 580 `3004.json`: `M=32, N=81, PL=1` on `810 MHz` ref -> `1025.156 MHz 1x`.
const M40_P0_SYS_COEFF: u32 = 0x0001_5120;

fn enable_single_hub_pll(
    io: &mut impl RegisterIo,
    ctrl: u32,
    coeff_reg: u32,
    ref_src_reg: u32,
    ref_div_reg: u32,
    coeff: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    if !wr(io, ref_div_reg, HUB_REF_DIV_810)
        || !wr(io, ref_src_reg, 3)
        || !wr(io, coeff_reg, coeff)
        || !wr(io, ctrl, PLL_IDLE | PLL_ENABLE)
    {
        return false;
    }
    let mut locked = false;
    for _ in 0..500u32 {
        if rd(io, ctrl).is_some_and(|v| (v & PLL_LOCKED) != 0) {
            locked = true;
            break;
        }
        delay_us(1);
    }
    if !locked || !wr(io, ctrl, PLL_IDLE | PLL_ENABLE | PLL_SYNC) {
        return false;
    }
    rd(io, ctrl).is_some_and(|v| (v & PLL_ACTIVE_MASK) == PLL_ACTIVE_MASK)
        && rd(io, coeff_reg) == Some(coeff)
        && rd(io, ref_src_reg) == Some(3)
        && rd(io, ref_div_reg) == Some(HUB_REF_DIV_810)
}

fn disable_single_hub_pll(
    io: &mut impl RegisterIo,
    ctrl: u32,
    coeff_reg: u32,
    ref_src_reg: u32,
    ref_div_reg: u32,
    orig_pll: u32,
    orig_coeff: u32,
    orig_ref_src: u32,
    orig_ref_div: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    // Clear SYNC first, then ENABLE (matches `_nv020866rm` / `gm107_p0_boost`).
    let _ = wr(io, ctrl, PLL_IDLE | PLL_ENABLE);
    let _ = wr(io, ctrl, PLL_IDLE);
    let mut off = false;
    for _ in 0..200u32 {
        if rd(io, ctrl).is_some_and(|v| (v & PLL_ACTIVE_MASK) == 0) {
            off = true;
            break;
        }
        delay_us(1);
    }
    if !off {
        return false;
    }
    let _ = wr(io, coeff_reg, orig_coeff);
    let _ = wr(io, ctrl, orig_pll);
    let _ = wr(io, ref_src_reg, orig_ref_src);
    let _ = wr(io, ref_div_reg, orig_ref_div);
    rd(io, ctrl).is_some_and(|v| (v & PLL_ACTIVE_MASK) == (orig_pll & PLL_ACTIVE_MASK))
}

/// Enables Tesla M40 stock P0 `XBARPLL`, `LTCPLL`, and `SYSPLL` (requires `VID0 >= 0x50`
/// and `SPPLL0` locked at `1620 MHz`). On any mid-sequence failure, rolls back in exact
/// reverse order and returns `Err(stage_code)`.
pub fn enable_m40_hub_plls(
    io: &mut impl RegisterIo,
    pci_device: u16,
    delay_us: impl FnMut(u32),
    note: &mut impl FnMut(u32, u32),
) -> Result<SavedGm200HubPlls, u32> {
    enable_m40_hub_plls_mode(io, pci_device, 1, delay_us, note)
}

/// Diagnostic selector for `gm200_p0_hub` (`1..=13`) to bisect `XBARPLL`/`LTCPLL`/`SYSPLL`
/// interactions at `3505 MHz`:
/// - `1`: XBAR (1002.86) + LTC (`0x0001_4b1f`, 979.84, `u=26.13`) + SYS (1025.16)
/// - `2`: XBAR + SYS only (LTC stays 540 MHz)
/// - `3`: XBAR + LTC (`0x0001_1e0f`, 810.0, `u=54.0`) + SYS
/// - `4`: XBAR + LTC (`0x0001_2c12`, 990.0, `u=45.0`) + SYS
/// - `5`: XBAR + LTC (`0x0001_200f`, 864.0, `u=54.0`, validated fallback) + SYS
/// - `6`: LTC (`0x0001_4b1f`) + SYS only (XBAR stays 540 MHz)
/// - `7`: XBAR + LTC (`0x0001_4b1f`) only (SYS stays 540 MHz)
/// - `8`: LTC (`0x0001_4b1f`) only
/// - `9`: XBAR only
/// - `10`: SYS only
/// - `11`: XBAR + LTC (`0x0001_2e13`, exact stock 580 `1113/3505`: 980.53, `u=42.63`) + SYS
/// - `12`: XBAR + LTC (`0x0001_220f`, 918.0, `u=54.0`) + SYS
/// - `13`: XBAR + LTC (`0x0001_230f`, 945.0, `u=54.0`) + SYS
pub fn enable_m40_hub_plls_mode(
    io: &mut impl RegisterIo,
    pci_device: u16,
    mode: u32,
    mut delay_us: impl FnMut(u32),
    note: &mut impl FnMut(u32, u32),
) -> Result<SavedGm200HubPlls, u32> {
    let (en_xbar, en_ltc, en_sys, ltc_coeff) = match mode {
        1 => (true, true, true, M40_P0_LTC_COEFF),
        2 => (true, false, true, M40_P0_LTC_COEFF),
        3 => (true, true, true, 0x0001_1e0f),
        4 => (true, true, true, 0x0001_2c12),
        5 => (true, true, true, M40_P0_LTC_864_COEFF),
        6 => (false, true, true, M40_P0_LTC_COEFF),
        7 => (true, true, false, M40_P0_LTC_COEFF),
        8 => (false, true, false, M40_P0_LTC_COEFF),
        9 => (true, false, false, M40_P0_LTC_COEFF),
        10 => (false, false, true, M40_P0_LTC_COEFF),
        11 => (true, true, true, M40_P0_LTC_STOCK580_COEFF),
        12 => (true, true, true, 0x0001_220f),
        13 => (true, true, true, 0x0001_230f),
        _ => {
            note(0x4c47_04df, 0x8000);
            return Err(0x8000);
        }
    };
    if pci_device != PCI_DEVICE_TESLA_M40 {
        note(0x4c47_04df, 0x8001);
        return Err(0x8001);
    }
    let vid_duty = rd(io, 0x02_0344).ok_or_else(|| {
        note(0x4c47_04df, 0x8002);
        0x8002u32
    })?;
    if (vid_duty & 0x8000_0000) != 0 || (vid_duty & 0xfff) < 0x50 {
        note(0x4c47_04df, 0x8003_0000 | (vid_duty & 0xfff));
        return Err(0x8003);
    }
    let sp0_cfg = rd(io, SPPLL0_CFG).ok_or_else(|| {
        note(0x4c47_04df, 0x8004);
        0x8004u32
    })?;
    let sp0_coeff = rd(io, SPPLL0_COEFF).ok_or_else(|| {
        note(0x4c47_04df, 0x8005);
        0x8005u32
    })?;
    if (sp0_cfg & SPPLL0_LOCKED_MASK) != SPPLL0_LOCKED_VAL || sp0_coeff != SPPLL0_1620_COEFF {
        note(0x4c47_04df, 0x8006);
        return Err(0x8006);
    }
    macro_rules! rd_hub {
        ($reg:expr, $code:expr) => {
            rd(io, $reg).ok_or_else(|| {
                note(0x4c47_04df, $code);
                $code as u32
            })?
        };
    }
    let orig_sel_vco = rd_hub!(SEL_VCO, 0x8007u32);
    let orig_xbar_src = rd_hub!(XBAR_ALT_SRC, 0x8008u32);
    let orig_xbar_ref_src = rd_hub!(XBAR_REF_SRC, 0x8009u32);
    let orig_xbar_ref_div = rd_hub!(XBAR_REF_DIV, 0x800au32);
    let orig_xbar_pll = rd_hub!(XBAR_PLL, 0x800bu32);
    let orig_xbar_coeff = rd_hub!(XBAR_COEFF, 0x800cu32);
    let xbar_cfg2 = rd_hub!(XBAR_CFG2, 0x800du32);
    let orig_ltc_src = rd_hub!(LTC_ALT_SRC, 0x800eu32);
    let orig_ltc_ref_src = rd_hub!(LTC_REF_SRC, 0x800fu32);
    let orig_ltc_ref_div = rd_hub!(LTC_REF_DIV, 0x8010u32);
    let orig_ltc_pll = rd_hub!(LTC_PLL, 0x8011u32);
    let orig_ltc_coeff = rd_hub!(LTC_COEFF, 0x8012u32);
    let ltc_cfg2 = rd_hub!(LTC_CFG2, 0x8013u32);
    let orig_sys_src = rd_hub!(SYS_ALT_SRC, 0x8014u32);
    let orig_sys_div = rd_hub!(SYS_ALT_DIV, 0x8015u32);
    let orig_sys_ref_src = rd_hub!(SYS_REF_SRC, 0x8016u32);
    let orig_sys_ref_div = rd_hub!(SYS_REF_DIV, 0x8017u32);
    let orig_sys_pll = rd_hub!(SYS_PLL, 0x8018u32);
    let orig_sys_coeff = rd_hub!(SYS_COEFF, 0x8019u32);
    let sys_cfg2 = rd_hub!(SYS_CFG2, 0x801au32);

    note(0x4c47_04d0, orig_sel_vco);
    note(0x4c47_04d1, orig_xbar_pll);
    note(0x4c47_04d2, orig_xbar_coeff);
    note(0x4c47_04d3, orig_ltc_pll);
    note(0x4c47_04d4, orig_ltc_coeff);
    note(0x4c47_04d5, orig_ltc_ref_src);
    note(0x4c47_04d6, orig_ltc_ref_div);
    note(0x4c47_04d7, ltc_cfg2);
    note(0x4c47_04d8, orig_sys_pll);
    note(0x4c47_04d9, orig_sys_coeff);
    note(0x4c47_04da, orig_sys_src);
    note(0x4c47_04db, orig_sys_div);

    if (orig_sel_vco & (XBAR_MUX_BIT | LTC_MUX_BIT)) != 0
        || (orig_sys_src & SYS_SOURCE_PLL_BIT) != 0
        || (orig_xbar_pll & PLL_ACTIVE_MASK) != 0
        || (orig_ltc_pll & PLL_ACTIVE_MASK) != 0
        || (orig_sys_pll & PLL_ACTIVE_MASK) != 0
        || !matches!(orig_xbar_ref_src, 3 | 0x1000_0003)
        || !matches!(orig_ltc_ref_src, 3 | 0x1000_0003)
        || !matches!(orig_sys_ref_src, 3 | 0x1000_0003)
        || orig_xbar_ref_div != HUB_REF_DIV_810
        || orig_ltc_ref_div != HUB_REF_DIV_810
        || orig_sys_ref_div != HUB_REF_DIV_810
        || xbar_cfg2 != 0
        || ltc_cfg2 != 0
        || sys_cfg2 != 0
    {
        note(0x4c47_04df, 0x8020);
        return Err(0x8020);
    }

    let mut saved = SavedGm200HubPlls {
        orig_sel_vco,
        orig_xbar_src,
        orig_xbar_ref_src,
        orig_xbar_ref_div,
        orig_xbar_pll,
        orig_xbar_coeff,
        orig_ltc_src,
        orig_ltc_ref_src,
        orig_ltc_ref_div,
        orig_ltc_pll,
        orig_ltc_coeff,
        orig_sys_src,
        orig_sys_div,
        orig_sys_ref_src,
        orig_sys_ref_div,
        orig_sys_pll,
        orig_sys_coeff,
        xbar_pll_touched: false,
        xbar_mux_touched: false,
        ltc_pll_touched: false,
        ltc_mux_touched: false,
        sys_pll_touched: false,
        sys_mux_touched: false,
    };

    macro_rules! rollback_hub {
        ($code:expr) => {{
            if !restore_m40_hub_plls(io, &mut saved, &mut delay_us) {
                note(0x4c47_04df, 0x80ff_0000 | $code);
            }
            note(0x4c47_04df, $code);
            return Err($code);
        }};
    }

    // 1. XBARPLL (`1002.86 MHz`, `SEL_VCO` bit 2).
    if en_xbar {
        saved.xbar_pll_touched = true;
        if !enable_single_hub_pll(
            io,
            XBAR_PLL,
            XBAR_COEFF,
            XBAR_REF_SRC,
            XBAR_REF_DIV,
            M40_P0_XBAR_COEFF,
            &mut delay_us,
        ) {
            rollback_hub!(0x8031);
        }
        saved.xbar_mux_touched = true;
        let cur_mux = rd(io, SEL_VCO).unwrap_or(orig_sel_vco);
        if !wr(io, SEL_VCO, cur_mux | XBAR_MUX_BIT)
            || rd(io, SEL_VCO).is_none_or(|v| (v & XBAR_MUX_BIT) == 0)
            || !wr(io, XBAR_ALT_SRC, orig_xbar_src | SOURCE_PLL_BIT)
            || rd(io, XBAR_ALT_SRC).is_none_or(|v| (v & SOURCE_PLL_BIT) == 0)
        {
            rollback_hub!(0x8032);
        }
    }

    // 2. LTCPLL (`SEL_VCO` bit 1).
    if en_ltc {
        saved.ltc_pll_touched = true;
        if !enable_single_hub_pll(
            io,
            LTC_PLL,
            LTC_COEFF,
            LTC_REF_SRC,
            LTC_REF_DIV,
            ltc_coeff,
            &mut delay_us,
        ) {
            rollback_hub!(0x8041);
        }
        saved.ltc_mux_touched = true;
        let cur_mux = rd(io, SEL_VCO).unwrap_or(orig_sel_vco);
        if !wr(io, SEL_VCO, cur_mux | LTC_MUX_BIT)
            || rd(io, SEL_VCO).is_none_or(|v| (v & LTC_MUX_BIT) == 0)
            || !wr(io, LTC_ALT_SRC, orig_ltc_src | SOURCE_PLL_BIT)
            || rd(io, LTC_ALT_SRC).is_none_or(|v| (v & SOURCE_PLL_BIT) == 0)
        {
            rollback_hub!(0x8042);
        }
    }

    // 3. SYSPLL (`1025.16 MHz`, `SYS_ALT_SRC` bit 8 — NOT `SEL_VCO`!).
    if en_sys {
        saved.sys_pll_touched = true;
        if !enable_single_hub_pll(
            io,
            SYS_PLL,
            SYS_COEFF,
            SYS_REF_SRC,
            SYS_REF_DIV,
            M40_P0_SYS_COEFF,
            &mut delay_us,
        ) {
            rollback_hub!(0x8051);
        }
        saved.sys_mux_touched = true;
        let sys_div_target = orig_sys_div & !0x3f00;
        let sys_src_mid = orig_sys_src | SYS_SOURCE_DIVIDER_BIT;
        let sys_src_final = sys_src_mid | SYS_SOURCE_PLL_BIT;
        if !wr(io, SYS_ALT_DIV, sys_div_target)
            || !wr(io, SYS_ALT_SRC, sys_src_mid)
            || !wr(io, SYS_ALT_SRC, sys_src_final)
            || rd(io, SYS_ALT_SRC).is_none_or(|v| (v & SYS_SOURCE_PLL_BIT) == 0)
        {
            rollback_hub!(0x8052);
        }
    }

    note(0x4c47_04dc, rd(io, SEL_VCO).unwrap_or(u32::MAX));
    note(0x4c47_04dd, rd(io, SYS_ALT_SRC).unwrap_or(u32::MAX));
    note(0x4c47_04de, 0x0001_0000 | mode);
    Ok(saved)
}

/// Restores `SYSPLL -> LTCPLL -> XBARPLL` back to exact saved boot values.
pub fn restore_m40_hub_plls(
    io: &mut impl RegisterIo,
    saved: &mut SavedGm200HubPlls,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    let mut ok = true;
    if saved.sys_mux_touched {
        if wr(io, SYS_ALT_SRC, saved.orig_sys_src)
            && wr(io, SYS_ALT_DIV, saved.orig_sys_div)
            && rd(io, SYS_ALT_SRC).is_some_and(|v| (v & SYS_SOURCE_PLL_BIT) == 0)
        {
            saved.sys_mux_touched = false;
        } else {
            ok = false;
        }
    }
    if saved.sys_pll_touched && !saved.sys_mux_touched {
        if disable_single_hub_pll(
            io,
            SYS_PLL,
            SYS_COEFF,
            SYS_REF_SRC,
            SYS_REF_DIV,
            saved.orig_sys_pll,
            saved.orig_sys_coeff,
            saved.orig_sys_ref_src,
            saved.orig_sys_ref_div,
            delay_us,
        ) {
            saved.sys_pll_touched = false;
        } else {
            ok = false;
        }
    }
    if saved.ltc_mux_touched {
        let cur = rd(io, SEL_VCO).unwrap_or(saved.orig_sel_vco | LTC_MUX_BIT);
        if wr(io, LTC_ALT_SRC, saved.orig_ltc_src)
            && wr(io, SEL_VCO, cur & !LTC_MUX_BIT)
            && rd(io, SEL_VCO).is_some_and(|v| (v & LTC_MUX_BIT) == 0)
        {
            saved.ltc_mux_touched = false;
        } else {
            ok = false;
        }
    }
    if saved.ltc_pll_touched && !saved.ltc_mux_touched {
        if disable_single_hub_pll(
            io,
            LTC_PLL,
            LTC_COEFF,
            LTC_REF_SRC,
            LTC_REF_DIV,
            saved.orig_ltc_pll,
            saved.orig_ltc_coeff,
            saved.orig_ltc_ref_src,
            saved.orig_ltc_ref_div,
            delay_us,
        ) {
            saved.ltc_pll_touched = false;
        } else {
            ok = false;
        }
    }
    if saved.xbar_mux_touched {
        let cur = rd(io, SEL_VCO).unwrap_or(saved.orig_sel_vco | XBAR_MUX_BIT);
        if wr(io, XBAR_ALT_SRC, saved.orig_xbar_src)
            && wr(io, SEL_VCO, cur & !XBAR_MUX_BIT)
            && rd(io, SEL_VCO).is_some_and(|v| (v & XBAR_MUX_BIT) == 0)
        {
            saved.xbar_mux_touched = false;
        } else {
            ok = false;
        }
    }
    if saved.xbar_pll_touched && !saved.xbar_mux_touched {
        if disable_single_hub_pll(
            io,
            XBAR_PLL,
            XBAR_COEFF,
            XBAR_REF_SRC,
            XBAR_REF_DIV,
            saved.orig_xbar_pll,
            saved.orig_xbar_coeff,
            saved.orig_xbar_ref_src,
            saved.orig_xbar_ref_div,
            delay_us,
        ) {
            saved.xbar_pll_touched = false;
        } else {
            ok = false;
        }
    }
    ok
}

#[cfg(test)]
#[path = "gm200_clock_boost_tests.rs"]
mod tests;
