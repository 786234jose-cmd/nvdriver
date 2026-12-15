//! Clean-room GM200 clock boost (stock boot voltage, zero overvolting) and
//! full teardown restore.
//!
//! Raises idle P8 clocks (`405 MHz` GPC/XBAR/SYS/LTC/MCLK) on Maxwell 2 (`GM200`)
//! while staying at the VBIOS boot core voltage (`973 mV` on MSI GTX 980 Ti):
//! - Steps `GPC`/`LTC`/`XBAR`/`SYS` OneSrc dividers (`SPPLL0 = 1620 MHz`) from
//!   `405 MHz` (`LDIV = 2`) to `810 MHz` (`LDIV = 0`) in half-steps.
//! - Locks `GPCPLL` (`0x137000`) in non-adaptive integer mode (`_nv021098rm`:
//!   `DVFS1 & 0x8000_ffff`, `M = 8, N = 40, PL = 1`, `VCO = 2025 MHz` inside
//!   VBIOS `1400..2800 MHz`) for **`1012.5 MHz` 1x** GPC clock.
//! - Moves `MCLK` cleanly onto the `405 MHz` `OneSrc` bypass (`_nv020717rm` +
//!   `_nv012780rm`), verifies the handoff, reprograms `REFMPLL`
//!   (`0x132020..0x132034`, `_nv020853rm`) from `405 MHz` (`PL = 2, N = 29,
//!   SDM = +4096`) to **`486 MHz`** (+20%, `PL = 2, N = 36, M = 1`,
//!   `VCO = 972 MHz` inside VBIOS `600..1200 MHz`, `SDM/SSC` off), verifies
//!   programming and `0x137390` lock, and switches `0x1373f4` / `0x1373f0` back
//!   to `REFMPLL` (`_nv012781rm` + `_nv020814rm`).
//!
//! All preflight registers are read before the first hardware write. Every
//! captured register is restored cleanly on teardown or rollback, returning a
//! typed error if restoration cannot be confirmed.

use super::hbm_clock::is_bus_error;
use super::registers::RegisterIo;

const SPPLL0_CFG: u32 = 0x00_e800;
const SPPLL0_COEFF: u32 = 0x00_e804;
const SPPLL0_LOCKED_MASK: u32 = 0x0002_0003;
const SPPLL0_LOCKED_VAL: u32 = 0x0002_0001;
const SPPLL0_1620_COEFF: u32 = 0x0506_3c01;

const SEL_VCO: u32 = 0x13_7100;
const GPC_MUX_BIT: u32 = 1 << 0;
const SOURCE_PLL_BIT: u32 = 1 << 28;

const GPC_PLL: u32 = 0x13_7000;
const GPC_COEFF: u32 = 0x13_7004;
const GPC_DVFS1: u32 = 0x13_7014;
const GPC_REF_SRC: u32 = 0x13_7120;
const GPC_REF_DIV: u32 = 0x13_7140;
const GPC_ALT_SRC: u32 = 0x13_7160;
const LTC_ALT_SRC: u32 = 0x13_7164;
const XBAR_ALT_SRC: u32 = 0x13_7168;
const SYS_ALT_SRC: u32 = 0x13_717c;
const GPC_ALT_DIV: u32 = 0x13_71d0;
const LTC_ALT_DIV: u32 = 0x13_71d4;
const XBAR_ALT_DIV: u32 = 0x13_71d8;
const SYS_ALT_DIV: u32 = 0x13_726c;

const ONESRC_DIV_405: u32 = 0x8710_0002;
const ONESRC_DIV_540: u32 = 0x8710_0001;
const ONESRC_DIV_810: u32 = 0x8710_0000;
const GPC_REF_DIV_405: u32 = 0x8710_0606;
/// `GPCPLL`: `PL = 1`, `N = 40 (0x28)`, `M = 8` on `405 MHz` ref -> `2025 MHz 2x` (`1012.5 MHz 1x`).
const GPC_COEFF_1012_MHZ: u32 = 0x0001_2808;
const PLL_ENABLE: u32 = 1 << 0;
const PLL_IDDQ: u32 = 1 << 1;
const PLL_SYNC: u32 = 1 << 2;
const PLL_IDLE: u32 = 1 << 16;
const PLL_LOCKED: u32 = 1 << 17;
const PLL_ACTIVE_MASK: u32 = PLL_LOCKED | PLL_SYNC | PLL_ENABLE;

const DRAMCLK_ALT_SWITCH: u32 = 0x13_7300;
const DRAMCLK_ALT_LDIV: u32 = 0x13_7310;
const REFMPLL_REF_SRC: u32 = 0x13_7320;
const DRAMCLK_ALT_SRC: u32 = 0x13_7360;
const DRAMCLK_ALT_MODE: u32 = 0x13_7380;
const FBPA_PLL_STATUS: u32 = 0x13_7390;
const DRAMCLK_BYPASS_CTRL: u32 = 0x13_73f0;
const FBIO_MODE_SWITCH: u32 = 0x13_73f4;

const REFMPLL_CFG: u32 = 0x13_2020;
const REFMPLL_COEFF: u32 = 0x13_2024;
const REFMPLL_CFG2_STEP: u32 = 0x13_2028;
const REFMPLL_MODE: u32 = 0x13_202c;
const REFMPLL_SSD0: u32 = 0x13_2030;
const REFMPLL_SSD1: u32 = 0x13_2034;

const REFMPLL_BOOT_CFG: u32 = 0x2003_0001;
const REFMPLL_BOOT_COEFF: u32 = 0x0002_1d01;
const REFMPLL_BOOT_MODE: u32 = 0x0000_0300;
/// `REFMPLL`: `PL = 2`, `N = 36 (0x24)`, `M = 1` on `27 MHz` XTAL -> `VCO = 972 MHz` (`486 MHz`).
const REFMPLL_COEFF_486_MHZ: u32 = 0x0002_2401;
const FBPA_REFMPLL_READY: u32 = 1 << 16;
const FBPA_REFMPLL_LOCKED: u32 = 1 << 17;
const PLL_LOCK_TIMEOUT_US: u32 = 500;
/// Verified `OneSrc` DRAM bypass frequency (`SPPLL0 1620 MHz / 4 = 405 MHz`).
pub const ONESRC_BYPASS_MCLK_KHZ: u32 = 405_000;

/// Failure reason when GM200 teardown restoration cannot confirm exact pre-boost state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gm200RestoreError {
    /// `MCLK` could not be handed off to `OneSrc`, re-locked on boot `REFMPLL`, or switched back.
    MclkRestoreIncomplete,
    /// `GPCPLL` did not confirm shutdown (`PLL_ACTIVE_MASK == 0`) or failed to restore.
    GpcRestoreIncomplete,
    /// One or more `OneSrc` divider writes failed or did not read back at `405 MHz`.
    OneSrcRestoreIncomplete,
}

/// Saved GM200 pre-boost clock register snapshot required for exact teardown restore.
#[must_use = "retain this state until GM200 clocks are restored on teardown"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGm200Clocks {
    pub ltc_boosted: bool,
    pub onesrc_restore_needed: bool,
    pub gpc_pll_active: bool,
    pub gpc_src_restore_needed: bool,
    pub gpc_restore_needed: bool,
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
    orig_gpc_pll: u32,
    orig_gpc_coeff: u32,
    orig_gpc_dvfs1: u32,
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
        self.onesrc_restore_needed || self.gpc_restore_needed || self.mclk_restore_needed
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

fn set_and_verify_onesrc_step(
    io: &mut impl RegisterIo,
    ltc_boosted: bool,
    step: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    let mut ok = wr(io, GPC_ALT_DIV, step);
    if ltc_boosted {
        ok &= wr(io, LTC_ALT_DIV, step);
    }
    ok &= wr(io, XBAR_ALT_DIV, step);
    ok &= wr(io, SYS_ALT_DIV, step);
    ok &= rd(io, GPC_ALT_DIV) == Some(step);
    if ltc_boosted {
        ok &= rd(io, LTC_ALT_DIV) == Some(step);
    }
    ok &= rd(io, XBAR_ALT_DIV) == Some(step);
    ok &= rd(io, SYS_ALT_DIV) == Some(step);
    delay_us(20);
    ok
}

/// Steps any touched `OneSrc` domain not already at `405 MHz` back down to `405 MHz`,
/// using the intermediate `540 MHz` step only for domains not already at `540`/`405 MHz`.
fn restore_onesrc_dividers_to_405(
    io: &mut impl RegisterIo,
    ltc_boosted: bool,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    let regs = [
        (GPC_ALT_DIV, true),
        (LTC_ALT_DIV, ltc_boosted),
        (XBAR_ALT_DIV, true),
        (SYS_ALT_DIV, true),
    ];
    let mut need_540 = [false; 4];
    let mut need_405 = [false; 4];
    let mut any_540 = false;
    let mut any_405 = false;
    for (idx, &(reg, active)) in regs.iter().enumerate() {
        if !active {
            continue;
        }
        match rd(io, reg) {
            Some(ONESRC_DIV_405) => {}
            Some(ONESRC_DIV_540) => {
                need_405[idx] = true;
                any_405 = true;
            }
            _ => {
                need_540[idx] = true;
                need_405[idx] = true;
                any_540 = true;
                any_405 = true;
            }
        }
    }
    let mut ok = true;
    if any_540 {
        for (idx, &(reg, _)) in regs.iter().enumerate() {
            if need_540[idx] {
                ok &= wr(io, reg, ONESRC_DIV_540);
            }
        }
        for (idx, &(reg, _)) in regs.iter().enumerate() {
            if need_540[idx] {
                ok &= rd(io, reg) == Some(ONESRC_DIV_540);
            }
        }
        delay_us(20);
    }
    if any_405 {
        for (idx, &(reg, _)) in regs.iter().enumerate() {
            if need_405[idx] {
                ok &= wr(io, reg, ONESRC_DIV_405);
            }
        }
        for (idx, &(reg, _)) in regs.iter().enumerate() {
            if need_405[idx] {
                ok &= rd(io, reg) == Some(ONESRC_DIV_405);
            }
        }
        delay_us(20);
    }
    ok
}

fn return_gpc_to_onesrc(io: &mut impl RegisterIo) -> bool {
    wr_verify(io, GPC_ALT_SRC, 3) && wr_verify(io, SEL_VCO, 0)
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
    delay_us(20);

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
    delay_us(20);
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
        // Reverse handoff failed partway: attempt to re-establish confirmed OneSrc bypass
        // rather than leaving FBIO_MODE_SWITCH at an intermediate value.
        let bypass_ok = switch_mclk_to_onesrc(io, orig_7310, orig_73f0, delay_us);
        return (false, bypass_ok);
    }
    let alt_ok = restore_mclk_alt_regs(io, orig_7300, orig_7310, orig_7360, orig_7380, orig_73f0);
    (alt_ok, false)
}

fn disable_and_restore_gpc_pll(
    io: &mut impl RegisterIo,
    orig_gpc_pll: u32,
    orig_gpc_coeff: u32,
    orig_gpc_dvfs1: u32,
    delay_us: &mut impl FnMut(u32),
) -> bool {
    if !wr(io, GPC_PLL, PLL_IDLE) {
        return false;
    }
    let mut inactive = false;
    for _ in 0..PLL_LOCK_TIMEOUT_US {
        if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == 0) {
            inactive = true;
            break;
        }
        delay_us(1);
    }
    if !inactive {
        return false;
    }
    wr_verify(io, GPC_COEFF, orig_gpc_coeff)
        && wr_verify(io, GPC_DVFS1, orig_gpc_dvfs1)
        && wr(io, GPC_PLL, orig_gpc_pll)
        && rd(io, GPC_PLL)
            .is_some_and(|v| (v & PLL_ACTIVE_MASK) == (orig_gpc_pll & PLL_ACTIVE_MASK))
}

/// Boosts idle P8 GM200 clocks (`405 MHz` -> `1012.5 MHz` GPC, `810 MHz`
/// XBAR/SYS/LTC, `486 MHz` MCLK) at stock boot voltage.
///
/// Returns `None` without modifying hardware if any preflight register reports
/// a PRI bus fault or does not match the expected idle P8 GM200 boot state.
pub fn boost_gm200_clocks(
    io: &mut impl RegisterIo,
    mut delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
    // Read all preflight and snapshot registers BEFORE issuing any hardware write so
    // any PRI bus fault rejects cleanly with zero partial register mutations.
    let sel_vco = rd(io, SEL_VCO)?;
    let sp0_cfg = rd(io, SPPLL0_CFG)?;
    let sp0_coeff = rd(io, SPPLL0_COEFF)?;
    let gpc_src = rd(io, GPC_ALT_SRC)?;
    let ltc_src = rd(io, LTC_ALT_SRC)?;
    let xbar_src = rd(io, XBAR_ALT_SRC)?;
    let sys_src = rd(io, SYS_ALT_SRC)?;
    let gpc_div = rd(io, GPC_ALT_DIV)?;
    let ltc_div = rd(io, LTC_ALT_DIV)?;
    let xbar_div = rd(io, XBAR_ALT_DIV)?;
    let sys_div = rd(io, SYS_ALT_DIV)?;

    let orig_gpc_pll = rd(io, GPC_PLL)?;
    let orig_gpc_coeff = rd(io, GPC_COEFF)?;
    let orig_gpc_dvfs1 = rd(io, GPC_DVFS1)?;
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

    if sel_vco != 0
        || (sp0_cfg & SPPLL0_LOCKED_MASK) != SPPLL0_LOCKED_VAL
        || sp0_coeff != SPPLL0_1620_COEFF
        || gpc_src != 3
        || xbar_src != 3
        || sys_src != 3
        || gpc_div != ONESRC_DIV_405
        || xbar_div != ONESRC_DIV_405
        || sys_div != ONESRC_DIV_405
    {
        return None;
    }

    // 1. Step OneSrc bypass domains from 405 MHz -> 540 MHz -> 810 MHz, confirming every
    //    touched divider at 540 MHz before advancing to 810 MHz.
    let ltc_boosted = ltc_src == 3 && ltc_div == ONESRC_DIV_405;
    let onesrc_restore_needed = true;
    let mut gpc_pll_active = false;
    let mut gpc_src_restore_needed = false;
    let mut gpc_restore_needed = false;
    let mut mclk_boosted = false;
    let mut mclk_restore_needed = false;
    let mut mclk_refmpll_touched = false;
    let mut mclk_on_bypass_fallback = false;

    if !set_and_verify_onesrc_step(io, ltc_boosted, ONESRC_DIV_540, &mut delay_us)
        || !set_and_verify_onesrc_step(io, ltc_boosted, ONESRC_DIV_810, &mut delay_us)
    {
        if restore_onesrc_dividers_to_405(io, ltc_boosted, &mut delay_us) {
            return None;
        }
        // OneSrc dividers could not be confirmed back at 405 MHz: retain snapshot so
        // teardown retries restoration, without touching GPCPLL or REFMPLL.
        return Some(SavedGm200Clocks {
            ltc_boosted,
            onesrc_restore_needed,
            gpc_pll_active,
            gpc_src_restore_needed,
            gpc_restore_needed,
            mclk_boosted,
            mclk_restore_needed,
            mclk_refmpll_touched,
            mclk_on_bypass_fallback,
            orig_gpc_pll,
            orig_gpc_coeff,
            orig_gpc_dvfs1,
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

    // 2. Lock GPCPLL in non-adaptive integer mode at 1012.5 MHz 1x (2025 MHz 2x).
    if ref_src == 3 && ref_div == GPC_REF_DIV_405 && (orig_gpc_pll & PLL_ACTIVE_MASK) == 0 {
        let target_dvfs1 = orig_gpc_dvfs1 & 0x8000_ffff;
        let prog_ok = wr_verify(io, GPC_DVFS1, target_dvfs1)
            && wr_verify(io, GPC_COEFF, GPC_COEFF_1012_MHZ)
            && wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE);
        let mut locked = false;
        if prog_ok {
            for _ in 0..PLL_LOCK_TIMEOUT_US {
                if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_LOCKED) != 0) {
                    locked = true;
                    break;
                }
                delay_us(1);
            }
        }
        let mut gpc_mux_touched = false;
        if locked
            && wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE | PLL_SYNC)
            && rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == PLL_ACTIVE_MASK)
            && rd(io, GPC_COEFF) == Some(GPC_COEFF_1012_MHZ)
            && rd(io, GPC_DVFS1) == Some(target_dvfs1)
        {
            gpc_mux_touched = true;
            if wr_verify(io, SEL_VCO, GPC_MUX_BIT) && wr_verify(io, GPC_ALT_SRC, SOURCE_PLL_BIT | 3)
            {
                gpc_pll_active = true;
                gpc_restore_needed = true;
            }
        }
        if !gpc_pll_active {
            // Confirm GPC source is back on OneSrc BEFORE disabling GPCPLL so we never
            // disable a PLL that GPC may still be selecting.
            let src_safe = !gpc_mux_touched || return_gpc_to_onesrc(io);
            if src_safe {
                let _ = wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE);
                if !disable_and_restore_gpc_pll(
                    io,
                    orig_gpc_pll,
                    orig_gpc_coeff,
                    orig_gpc_dvfs1,
                    &mut delay_us,
                ) {
                    gpc_restore_needed = true;
                }
            } else {
                gpc_src_restore_needed = true;
                gpc_restore_needed = true;
            }
        }
    }

    // 3. Reprogram REFMPLL from 405 MHz -> 486 MHz (+20%) via OneSrc 405 MHz bypass.
    // Require exact boot REFMPLL selector (`(orig_73f0 & 3) == 2`) so teardown restores
    // `DRAMCLK_BYPASS_CTRL` verbatim.
    if orig_73f4 == 0x0000_0011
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
                // Shared checked rollback: requires a confirmed OneSrc handoff before
                // reprogramming boot REFMPLL, and only marks `mclk_on_bypass_fallback`
                // when DRAM is actually confirmed on OneSrc 405 MHz.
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
            // Initial OneSrc handoff did not confirm (may have partially updated
            // FBIO_MODE_SWITCH or alt regs). Restore the boot route without modifying the
            // untouched boot REFMPLL; if cleanup cannot confirm, keep route-only recovery pending.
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
        gpc_src_restore_needed,
        gpc_restore_needed,
        mclk_boosted,
        mclk_restore_needed,
        mclk_refmpll_touched,
        mclk_on_bypass_fallback,
        orig_gpc_pll,
        orig_gpc_coeff,
        orig_gpc_dvfs1,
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

/// Restores GM200 clocks cleanly back to the pre-boost idle P8 state.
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
            // Boost never programmed REFMPLL and the boot PLL is still locked: retry
            // route-only cleanup without powering down the healthy boot PLL.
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

    if saved.gpc_restore_needed {
        let mut gpc_ok = true;
        if saved.gpc_pll_active || saved.gpc_src_restore_needed {
            gpc_ok = return_gpc_to_onesrc(io) && wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE);
        }
        if gpc_ok {
            gpc_ok = disable_and_restore_gpc_pll(
                io,
                saved.orig_gpc_pll,
                saved.orig_gpc_coeff,
                saved.orig_gpc_dvfs1,
                &mut delay_us,
            );
        }
        if gpc_ok {
            saved.gpc_pll_active = false;
            saved.gpc_src_restore_needed = false;
            saved.gpc_restore_needed = false;
        } else {
            first_err.get_or_insert(Gm200RestoreError::GpcRestoreIncomplete);
        }
    }

    if saved.onesrc_restore_needed {
        if restore_onesrc_dividers_to_405(io, saved.ltc_boosted, &mut delay_us) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gm107_clock::live_mclk_khz;
    use crate::gpu::maxwell_clock::{live_core_clocks_khz, MaxwellCoreClocks};
    use nv_rs_abi::NvStatus;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct MockGm200Regs {
        regs: [(u32, u32); 35],
        fail_gpc_lock: bool,
        stick_gpc_active: bool,
        ignore_gpc_coeff_write: bool,
        ignore_gpc_dvfs1_write: bool,
        ignore_gpc_alt_src_revert: bool,
        ignore_xbar_div_write: bool,
        ignore_xbar_div_810_write: bool,
        ignore_dram_alt_src_write: bool,
        ignore_dram_ldiv_restore: bool,
        fail_refm_boost_lock: bool,
        fail_refm_all_locks: bool,
        ignore_refm_coeff_write: bool,
        ignore_bypass_ctrl_write: bool,
        fail_fbio_after_writes: Option<u32>,
        fbio_write_count: u32,
        refm_iddq_writes: u32,
    }

    impl MockGm200Regs {
        fn idle_p8() -> Self {
            Self {
                regs: [
                    (0x10_1000, 0x8040_008a), // XTAL = 27 MHz
                    (SPPLL0_CFG, 0x0103_0005),
                    (SPPLL0_COEFF, SPPLL0_1620_COEFF),
                    (0x00_e820, 0x0103_0005),
                    (0x00_e824, SPPLL0_1620_COEFF),
                    (SEL_VCO, 0),
                    (GPC_PLL, 0x0001_0020),
                    (GPC_COEFF, 0x0001_4201),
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
                ],
                fail_gpc_lock: false,
                stick_gpc_active: false,
                ignore_gpc_coeff_write: false,
                ignore_gpc_dvfs1_write: false,
                ignore_gpc_alt_src_revert: false,
                ignore_xbar_div_write: false,
                ignore_xbar_div_810_write: false,
                ignore_dram_alt_src_write: false,
                ignore_dram_ldiv_restore: false,
                fail_refm_boost_lock: false,
                fail_refm_all_locks: false,
                ignore_refm_coeff_write: false,
                ignore_bypass_ctrl_write: false,
                fail_fbio_after_writes: None,
                fbio_write_count: 0,
                refm_iddq_writes: 0,
            }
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
            Ok(self.get(offset).unwrap_or(0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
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
            if offset == GPC_ALT_SRC && self.ignore_gpc_alt_src_revert && value == 3 {
                return Ok(());
            }
            if offset == XBAR_ALT_DIV
                && (self.ignore_xbar_div_write
                    || (self.ignore_xbar_div_810_write && value == ONESRC_DIV_810))
            {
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

        // Second boost/restore cycle must be idempotent.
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

        // Double REFMPLL lock timeout: DRAM stays safely on OneSrc 405 MHz, fallback reports
        // 405 MHz telemetry, and teardown retries & recovers once the fault clears.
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

        // If the fault persists at teardown, restore reports MclkRestoreIncomplete while
        // still restoring GPCPLL and OneSrc dividers (marking them done).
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

        // Once the fault clears, teardown recovery succeeds cleanly back to boot snapshot
        // WITHOUT stepping already-restored 405 MHz OneSrc dividers back up to 540 MHz.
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
        // 1. PRI fault on GPC_DVFS1 must be rejected BEFORE stepping OneSrc (zero writes).
        let mut fault_dvfs = MockGm200Regs::idle_p8();
        fault_dvfs.set(GPC_DVFS1, 0xbadf_5000);
        let snap = fault_dvfs.regs;
        assert_eq!(boost_gm200_clocks(&mut fault_dvfs, |_| {}), None);
        assert_eq!(fault_dvfs.regs, snap);

        // 2. Non-2 DRAMCLK_BYPASS_CTRL selector (e.g. 0) skips MCLK boost and preserves selector 0.
        let mut sel0 = MockGm200Regs::idle_p8();
        sel0.set(DRAMCLK_BYPASS_CTRL, 0);
        let sel0_snap = sel0.regs;
        let mut saved = boost_gm200_clocks(&mut sel0, |_| {}).unwrap();
        assert!(!saved.mclk_boosted);
        assert!(!saved.mclk_restore_needed);
        assert_eq!(sel0.get(DRAMCLK_BYPASS_CTRL), Some(0));
        assert_eq!(restore_gm200_clocks(&mut sel0, &mut saved, |_| {}), Ok(()));
        assert_eq!(sel0.regs, sel0_snap);

        // 3. Unconfirmed OneSrc handoff (bypass ctrl or alt src write dropped) must abort
        // before touching REFMPLL.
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

        // 4. Dropped REFMPLL_COEFF / GPC_COEFF writes must not report boost success.
        let mut dropped_coeff = MockGm200Regs::idle_p8();
        dropped_coeff.ignore_refm_coeff_write = true;
        dropped_coeff.ignore_gpc_coeff_write = true;
        let saved_coeff = boost_gm200_clocks(&mut dropped_coeff, |_| {}).unwrap();
        assert!(!saved_coeff.gpc_pll_active);
        assert!(!saved_coeff.mclk_boosted);

        // 5. If GPCPLL stays active during teardown disable poll, restore must not rewrite
        // GPC_COEFF / GPC_DVFS1 and must report GpcRestoreIncomplete.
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
        // Dropping XBAR 540 MHz write aborts before 810 MHz and rolls back GPC/LTC/SYS to 405 MHz.
        let mut io = MockGm200Regs::idle_p8();
        let boot_snap = io.regs;
        io.ignore_xbar_div_write = true;
        assert_eq!(boost_gm200_clocks(&mut io, |_| {}), None);
        assert_eq!(io.regs, boot_snap);

        // Dropping XBAR 810 MHz write rolls all touched domains back to 405 MHz and skips PLLs.
        let mut io810 = MockGm200Regs::idle_p8();
        let boot_snap810 = io810.regs;
        io810.ignore_xbar_div_810_write = true;
        assert_eq!(boost_gm200_clocks(&mut io810, |_| {}), None);
        assert_eq!(io810.regs, boot_snap810);

        // Dropping XBAR restore write must report OneSrcRestoreIncomplete (not Ok(())).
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
        // 1. Dropped GPC_COEFF restore write during teardown must fail with GpcRestoreIncomplete.
        let mut io_gpc = MockGm200Regs::idle_p8();
        let mut saved = boost_gm200_clocks(&mut io_gpc, |_| {}).unwrap();
        io_gpc.ignore_gpc_coeff_write = true;
        assert_eq!(
            restore_gm200_clocks(&mut io_gpc, &mut saved, |_| {}),
            Err(Gm200RestoreError::GpcRestoreIncomplete)
        );

        // 2. Partial initial FBIO_MODE_SWITCH handoff (fails after first write 0x10011) must
        // preserve route-only recovery: even if new REFMPLL locks are blocked, teardown restores
        // the boot route without powering down or reprogramming the still-locked boot REFMPLL.
        let mut io_fbio = MockGm200Regs::idle_p8();
        io_fbio.fail_fbio_after_writes = Some(1);
        let mut saved_fbio = boost_gm200_clocks(&mut io_fbio, |_| {}).unwrap();
        assert!(!saved_fbio.mclk_boosted);
        assert!(saved_fbio.mclk_restore_needed);
        assert!(!saved_fbio.mclk_refmpll_touched);
        assert!(!saved_fbio.mclk_on_bypass_fallback);
        assert_eq!(saved_fbio.fallback_mclk_khz(), 0);
        assert_eq!(io_fbio.refm_iddq_writes, 0);
        // Once FBIO writes recover, route-only teardown succeeds with 0 IDDQ writes even if
        // new REFMPLL locks would fail.
        io_fbio.fail_fbio_after_writes = None;
        io_fbio.fail_refm_all_locks = true;
        assert_eq!(
            restore_gm200_clocks(&mut io_fbio, &mut saved_fbio, |_| {}),
            Ok(())
        );
        assert_eq!(io_fbio.refm_iddq_writes, 0);
        assert_eq!(io_fbio.get(FBIO_MODE_SWITCH), Some(0x0000_0011));

        // 3. Reverse handoff failure during boost rollback must NOT reprogram REFMPLL when the
        // return-to-OneSrc handoff also fails, and must not claim 405 MHz bypass fallback.
        let mut io_rev = MockGm200Regs::idle_p8();
        // Initial OneSrc handoff uses 3 FBIO writes; reverse handoff fails after its 1st write (4th total),
        // and rollback's OneSrc handoff also fails (writes > 4 fail).
        io_rev.fail_fbio_after_writes = Some(4);
        let saved_rev = boost_gm200_clocks(&mut io_rev, |_| {}).unwrap();
        assert!(!saved_rev.mclk_boosted);
        assert!(saved_rev.mclk_restore_needed);
        assert!(!saved_rev.mclk_on_bypass_fallback);
        assert_eq!(saved_rev.fallback_mclk_khz(), 0);
        // Only the initial boost programmed REFMPLL (1 IDDQ write); rollback did NOT reprogram it.
        assert_eq!(io_rev.refm_iddq_writes, 1);

        // 4. Dropped DRAMCLK_ALT_LDIV restore write must report MclkRestoreIncomplete.
        let mut io_ldiv = MockGm200Regs::idle_p8();
        let mut saved_ldiv = boost_gm200_clocks(&mut io_ldiv, |_| {}).unwrap();
        io_ldiv.ignore_dram_ldiv_restore = true;
        assert_eq!(
            restore_gm200_clocks(&mut io_ldiv, &mut saved_ldiv, |_| {}),
            Err(Gm200RestoreError::MclkRestoreIncomplete)
        );
    }
}
