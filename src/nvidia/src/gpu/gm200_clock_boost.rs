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
//!   `_nv012780rm`), reprograms `REFMPLL` (`0x132020..0x132034`, `_nv020853rm`)
//!   from `405 MHz` (`PL = 2, N = 29, SDM = +4096`) to **`486 MHz`** (+20%,
//!   `PL = 2, N = 36, M = 1`, `VCO = 972 MHz` inside VBIOS `600..1200 MHz`,
//!   `SDM/SSC` off), verifies `0x137390` lock, and switches `0x1373f4` /
//!   `0x1373f0` back to `REFMPLL` (`_nv012781rm` + `_nv020814rm`).
//!
//! All state is captured prior to modification and restored cleanly on module
//! teardown or rollback.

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

/// Saved GM200 pre-boost clock register snapshot required for exact teardown restore.
#[must_use = "retain this state until GM200 clocks are restored on teardown"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGm200Clocks {
    pub ltc_boosted: bool,
    pub gpc_pll_active: bool,
    pub mclk_boosted: bool,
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

fn rd(io: &mut impl RegisterIo, reg: u32) -> Option<u32> {
    io.read32(reg).ok().filter(|&v| !is_bus_error(v))
}

fn wr(io: &mut impl RegisterIo, reg: u32, val: u32) -> bool {
    io.write32(reg, val).is_ok()
}

fn switch_mclk_to_onesrc(
    io: &mut impl RegisterIo,
    orig_7310: u32,
    orig_73f0: u32,
    delay_us: &mut impl FnMut(u32),
) {
    let _ = wr(io, DRAMCLK_ALT_MODE, 0);
    let _ = wr(io, DRAMCLK_ALT_SRC, 3);
    let _ = wr(io, DRAMCLK_ALT_SWITCH, 3);
    let ldiv = (orig_7310 & 0xffff_c0c0) | 0x0606;
    let _ = wr(io, DRAMCLK_ALT_LDIV, ldiv);
    if (orig_7310 & 0x0800_0000) != 0 {
        let _ = wr(io, DRAMCLK_ALT_LDIV, ldiv & !0x0800_0000);
    }
    let _ = wr(io, DRAMCLK_BYPASS_CTRL, (orig_73f0 & !2) | 1);
    let _ = rd(io, DRAMCLK_BYPASS_CTRL);
    delay_us(20);

    let _ = wr(io, FBIO_MODE_SWITCH, 0x0001_0011);
    let _ = wr(io, FBIO_MODE_SWITCH, 0x0001_0010);
    let _ = wr(io, FBIO_MODE_SWITCH, 0x0001_0000);
    let _ = rd(io, FBIO_MODE_SWITCH);
    delay_us(10);
}

fn switch_mclk_to_refmpll(
    io: &mut impl RegisterIo,
    orig_73f0: u32,
    orig_7360: u32,
    delay_us: &mut impl FnMut(u32),
) {
    let _ = wr(io, FBIO_MODE_SWITCH, 0x0001_0010);
    let _ = wr(io, FBIO_MODE_SWITCH, 0x0001_0011);
    let _ = wr(io, FBIO_MODE_SWITCH, 0x0000_0011);
    let _ = wr(io, DRAMCLK_BYPASS_CTRL, (orig_73f0 & !1) | 2);
    let _ = wr(io, DRAMCLK_ALT_SRC, orig_7360);
    let _ = rd(io, DRAMCLK_BYPASS_CTRL);
    delay_us(20);
}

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
    let _ = wr(io, REFMPLL_CFG, base_cfg | PLL_IDDQ);
    let _ = rd(io, REFMPLL_CFG);
    delay_us(5);
    let _ = wr(io, REFMPLL_CFG, base_cfg);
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
    let _ = wr(io, REFMPLL_SSD0, ssd0);
    let _ = wr(io, REFMPLL_SSD1, ssd1);
    let _ = wr(io, REFMPLL_COEFF, coeff);
    let _ = wr(io, REFMPLL_MODE, mode);
    let _ = wr(
        io,
        REFMPLL_CFG2_STEP,
        (step_orig & 0xfff3_ffff) | 0x0008_0000,
    );
    let _ = wr(io, REFMPLL_CFG, base_cfg | PLL_ENABLE);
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
    let _ = wr(io, REFMPLL_CFG2_STEP, step_orig & 0xfff3_ffff);
    locked
}

/// Boosts idle P8 GM200 clocks (`405 MHz` -> `1012.5 MHz` GPC, `810 MHz`
/// XBAR/SYS/LTC, `486 MHz` MCLK) at stock boot voltage.
///
/// Returns `None` without modifying hardware if preflight checks do not match
/// the expected idle P8 GM200 boot state.
pub fn boost_gm200_clocks(
    io: &mut impl RegisterIo,
    mut delay_us: impl FnMut(u32),
) -> Option<SavedGm200Clocks> {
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

    // 1. Step OneSrc bypass domains from 405 MHz -> 540 MHz -> 810 MHz.
    let ltc_boosted = ltc_src == 3 && ltc_div == ONESRC_DIV_405;
    for step in [ONESRC_DIV_540, ONESRC_DIV_810] {
        let _ = wr(io, GPC_ALT_DIV, step);
        if ltc_boosted {
            let _ = wr(io, LTC_ALT_DIV, step);
        }
        let _ = wr(io, XBAR_ALT_DIV, step);
        let _ = wr(io, SYS_ALT_DIV, step);
        let _ = rd(io, GPC_ALT_DIV);
        delay_us(20);
    }

    // 2. Lock GPCPLL in non-adaptive integer mode at 1012.5 MHz 1x (2025 MHz 2x).
    let mut orig_gpc_pll = 0;
    let mut orig_gpc_coeff = 0;
    let mut orig_gpc_dvfs1 = 0;
    let mut gpc_pll_active = false;

    if let (Some(pll), Some(coeff), Some(dvfs1), Some(ref_src), Some(ref_div)) = (
        rd(io, GPC_PLL),
        rd(io, GPC_COEFF),
        rd(io, GPC_DVFS1),
        rd(io, GPC_REF_SRC),
        rd(io, GPC_REF_DIV),
    ) && ref_src == 3
        && ref_div == GPC_REF_DIV_405
        && (pll & PLL_ACTIVE_MASK) == 0
    {
        orig_gpc_pll = pll;
        orig_gpc_coeff = coeff;
        orig_gpc_dvfs1 = dvfs1;
        let _ = wr(io, GPC_DVFS1, orig_gpc_dvfs1 & 0x8000_ffff);
        let _ = wr(io, GPC_COEFF, GPC_COEFF_1012_MHZ);
        let _ = wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE);
        let mut locked = false;
        for _ in 0..PLL_LOCK_TIMEOUT_US {
            if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_LOCKED) != 0) {
                locked = true;
                break;
            }
            delay_us(1);
        }
        if locked {
            let _ = wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE | PLL_SYNC);
            if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == PLL_ACTIVE_MASK) {
                let _ = wr(io, SEL_VCO, GPC_MUX_BIT);
                if rd(io, SEL_VCO).is_some_and(|v| (v & GPC_MUX_BIT) == GPC_MUX_BIT) {
                    let _ = wr(io, GPC_ALT_SRC, SOURCE_PLL_BIT | 3);
                    let _ = rd(io, GPC_ALT_SRC);
                    gpc_pll_active = true;
                } else {
                    let _ = wr(io, SEL_VCO, 0);
                }
            }
        }
        if !gpc_pll_active {
            let _ = wr(io, GPC_PLL, PLL_IDLE);
            let _ = wr(io, GPC_COEFF, orig_gpc_coeff);
            let _ = wr(io, GPC_DVFS1, orig_gpc_dvfs1);
            let _ = wr(io, GPC_PLL, orig_gpc_pll);
        }
    }

    // 3. Reprogram REFMPLL from 405 MHz -> 486 MHz (+20%) via OneSrc 405 MHz bypass.
    let mut orig_7300 = 0;
    let mut orig_7310 = 0;
    let mut orig_7360 = 0;
    let mut orig_7380 = 0;
    let mut orig_73f0 = 0;
    let mut orig_refm_cfg = 0;
    let mut orig_refm_coeff = 0;
    let mut orig_refm_step = 0;
    let mut orig_refm_mode = 0;
    let mut orig_refm_ssd0 = 0;
    let mut orig_refm_ssd1 = 0;
    let mut mclk_boosted = false;

    if let (
        Some(r7300),
        Some(r7310),
        Some(r7360),
        Some(r7380),
        Some(r73f0),
        Some(r73f4),
        Some(r7320),
        Some(refm_cfg),
        Some(refm_coeff),
        Some(refm_step),
        Some(refm_mode),
        Some(refm_ssd0),
        Some(refm_ssd1),
    ) = (
        rd(io, DRAMCLK_ALT_SWITCH),
        rd(io, DRAMCLK_ALT_LDIV),
        rd(io, DRAMCLK_ALT_SRC),
        rd(io, DRAMCLK_ALT_MODE),
        rd(io, DRAMCLK_BYPASS_CTRL),
        rd(io, FBIO_MODE_SWITCH),
        rd(io, REFMPLL_REF_SRC),
        rd(io, REFMPLL_CFG),
        rd(io, REFMPLL_COEFF),
        rd(io, REFMPLL_CFG2_STEP),
        rd(io, REFMPLL_MODE),
        rd(io, REFMPLL_SSD0),
        rd(io, REFMPLL_SSD1),
    ) && r73f4 == 0x0000_0011
        && r7320 == 0
        && refm_cfg == REFMPLL_BOOT_CFG
        && refm_coeff == REFMPLL_BOOT_COEFF
        && refm_mode == REFMPLL_BOOT_MODE
    {
        orig_7300 = r7300;
        orig_7310 = r7310;
        orig_7360 = r7360;
        orig_7380 = r7380;
        orig_73f0 = r73f0;
        orig_refm_cfg = refm_cfg;
        orig_refm_coeff = refm_coeff;
        orig_refm_step = refm_step;
        orig_refm_mode = refm_mode;
        orig_refm_ssd0 = refm_ssd0;
        orig_refm_ssd1 = refm_ssd1;

        switch_mclk_to_onesrc(io, orig_7310, orig_73f0, &mut delay_us);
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
        if locked {
            switch_mclk_to_refmpll(io, orig_73f0, orig_7360, &mut delay_us);
            mclk_boosted = true;
        } else if program_refmpll(
            io,
            base_cfg,
            orig_refm_coeff,
            orig_refm_mode,
            orig_refm_step,
            orig_refm_ssd0,
            orig_refm_ssd1,
            &mut delay_us,
        ) {
            let _ = wr(io, REFMPLL_CFG2_STEP, orig_refm_step);
            switch_mclk_to_refmpll(io, orig_73f0, orig_7360, &mut delay_us);
            let _ = wr(io, DRAMCLK_ALT_SWITCH, orig_7300);
            let _ = wr(io, DRAMCLK_ALT_LDIV, orig_7310);
            let _ = wr(io, DRAMCLK_ALT_MODE, orig_7380);
        }
    }

    Some(SavedGm200Clocks {
        ltc_boosted,
        gpc_pll_active,
        mclk_boosted,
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
pub fn restore_gm200_clocks(
    io: &mut impl RegisterIo,
    saved: SavedGm200Clocks,
    mut delay_us: impl FnMut(u32),
) {
    if saved.mclk_boosted {
        switch_mclk_to_onesrc(io, saved.orig_7310, saved.orig_73f0, &mut delay_us);
        let base_cfg = saved.orig_refm_cfg & !PLL_ACTIVE_MASK;
        if program_refmpll(
            io,
            base_cfg,
            saved.orig_refm_coeff,
            saved.orig_refm_mode,
            saved.orig_refm_step,
            saved.orig_refm_ssd0,
            saved.orig_refm_ssd1,
            &mut delay_us,
        ) {
            let _ = wr(io, REFMPLL_CFG2_STEP, saved.orig_refm_step);
            switch_mclk_to_refmpll(io, saved.orig_73f0, saved.orig_7360, &mut delay_us);
            let _ = wr(io, DRAMCLK_ALT_SWITCH, saved.orig_7300);
            let _ = wr(io, DRAMCLK_ALT_LDIV, saved.orig_7310);
            let _ = wr(io, DRAMCLK_ALT_MODE, saved.orig_7380);
            let _ = rd(io, FBIO_MODE_SWITCH);
        }
    }

    if saved.gpc_pll_active {
        let _ = wr(io, GPC_ALT_SRC, 3);
        let _ = rd(io, GPC_ALT_SRC);
        let _ = wr(io, SEL_VCO, 0);
        let _ = rd(io, SEL_VCO);
        let _ = wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE);
        let _ = wr(io, GPC_PLL, PLL_IDLE);
        for _ in 0..PLL_LOCK_TIMEOUT_US {
            if rd(io, GPC_PLL).is_some_and(|v| (v & PLL_ACTIVE_MASK) == 0) {
                break;
            }
            delay_us(1);
        }
        let _ = wr(io, GPC_COEFF, saved.orig_gpc_coeff);
        let _ = wr(io, GPC_DVFS1, saved.orig_gpc_dvfs1);
        let _ = wr(io, GPC_PLL, saved.orig_gpc_pll);
        let _ = rd(io, GPC_PLL);
    }

    for step in [ONESRC_DIV_540, ONESRC_DIV_405] {
        let _ = wr(io, GPC_ALT_DIV, step);
        if saved.ltc_boosted {
            let _ = wr(io, LTC_ALT_DIV, step);
        }
        let _ = wr(io, XBAR_ALT_DIV, step);
        let _ = wr(io, SYS_ALT_DIV, step);
        let _ = rd(io, GPC_ALT_DIV);
        delay_us(20);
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
        fail_refm_boost_lock: bool,
        fail_refm_all_locks: bool,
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
                fail_refm_boost_lock: false,
                fail_refm_all_locks: false,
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
            let stored = match offset {
                GPC_PLL => {
                    if (value & PLL_ENABLE) != 0 && !self.fail_gpc_lock {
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

        let saved = boost_gm200_clocks(&mut io, |_| {}).expect("GM200 idle P8 must boost");
        assert!(saved.ltc_boosted);
        assert!(saved.gpc_pll_active);
        assert!(saved.mclk_boosted);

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

        restore_gm200_clocks(&mut io, saved, |_| {});
        assert_eq!(io.regs, boot_snapshot);
        assert_eq!(live_mclk_khz(|r| io.get(r)), Some(405_000));

        // Second boost/restore cycle must be idempotent.
        let saved2 = boost_gm200_clocks(&mut io, |_| {}).expect("second cycle must boost");
        assert_eq!(live_mclk_khz(|r| io.get(r)), Some(486_000));
        restore_gm200_clocks(&mut io, saved2, |_| {});
        assert_eq!(io.regs, boot_snapshot);
    }

    #[test]
    fn rolls_back_cleanly_when_plls_fail_to_lock() {
        let mut io = MockGm200Regs::idle_p8();
        io.fail_gpc_lock = true;
        io.fail_refm_boost_lock = true;

        let saved = boost_gm200_clocks(&mut io, |_| {}).expect("OneSrc step still succeeds");
        assert!(!saved.gpc_pll_active);
        assert!(!saved.mclk_boosted);
        assert_eq!(live_core_clocks_khz(|r| io.get(r)).gpc_khz, Some(810_000));
        assert_eq!(io.get(GPC_COEFF), Some(0x0001_4201));
        assert_eq!(io.get(REFMPLL_COEFF), Some(REFMPLL_BOOT_COEFF));
        assert_eq!(io.get(FBIO_MODE_SWITCH), Some(0x0000_0011));
        assert_eq!(live_mclk_khz(|r| io.get(r)), Some(405_000));

        restore_gm200_clocks(&mut io, saved, |_| {});
        assert_eq!(live_core_clocks_khz(|r| io.get(r)).gpc_khz, Some(405_000));

        // If even boot REFMPLL fails to re-lock, MCLK must remain safely on OneSrc 405 MHz.
        let mut io_no_refm = MockGm200Regs::idle_p8();
        io_no_refm.fail_refm_all_locks = true;
        let saved2 = boost_gm200_clocks(&mut io_no_refm, |_| {}).unwrap();
        assert!(!saved2.mclk_boosted);
        assert_eq!(io_no_refm.get(FBIO_MODE_SWITCH), Some(0x0001_0000));
        assert_eq!(io_no_refm.get(DRAMCLK_BYPASS_CTRL).unwrap() & 3, 1);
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
}
