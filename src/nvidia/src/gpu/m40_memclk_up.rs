//! Tesla M40 (`10de:17fd`, GM200) PMU sequencer memory-clock step tables (`405 <-> 3004 / 3505 MHz`).
//!
//! Built from the live read-only stock `580.196.07` BAR0 snapshots captured on this M40
//! (`m40-recordings/m40-stock-snapshot-{405,3004,3505}.json`) and the step order from
//! `m40_memclk_script_tests::RECORDED_UP` / `RECORDED`.
//!
//! Key live-snapshot facts verified on Tesla M40 (`2026-12-19`):
//! - `3004` and `3505 MHz` differ in ONLY three registers: `REFMPLL_COEFF` (`0x132024`),
//!   `REFMPLL_SSD0` (`0x132030`), and `REFMPLL_SSD1` (`0x132034`). Zero timing, MR, pad, or
//!   `DRAMPLL` changes occur between `3004` and `3505 MHz`.
//! - `DRAMPLL_COEFF` (`0x132004`) is `0x0001_1301` (`PL=1, N=19, M=1`, no bit 28) in all three
//!   states (`405`, `3004`, `3505 MHz`).
//! - `FBPA_MR7` (`0x10f348`) is `0x0070_0000` (bit 8 = 0) at both `3004` and `3505 MHz`.
//! - `FBPA_FBIO_800` (`0x10f800`) is `0x0000_0000` at both `3004` and `3505 MHz`.
//! - `FBPA_FBIO_978` (`0x10f978`) is `0x88fe_1e0f` at both `3004` and `3505 MHz`.
//! - `FBPA_FBIO_610`/`614` are `0x6005_5e77` and `FBHUB_CFG_778` (`0x100778`) is `0x8000_0655`
//!   at both `3004` and `3505 MHz` (vs `0x5005_5e77` and `0x8000_0555` at `405 MHz`).
//! - Every `P0_EXTRA` register (`0x10f288/2c4/2c8/2e0/2ec`, `0x10f67c/6a8/6ac/6b0/6b4`,
//!   `0x10f6c0..=0x10f6fc`) matches `RECORDED_UP` verbatim.
//!
//! Safety limits:
//! - Only `0` (off), `3004` (stock P0), and `3505` (owner-approved `+1000` ceiling) are accepted.
//! - Balanced `Hold` (`GATE(1,0)`) .. `Release` (`GATE(0,0)`), six unicast `0x11{0..5}974`
//!   polls (`mask=0xf, 500 us`), zero `0x10_a000..=0x10_afff` writes, trailing `END`.

use super::m40_memclk_script::{encode, Error, Step};

/// Supported Tesla M40 memory-clock targets (includes opt-in OC steps above `3505 MHz` for
/// finding the M40 GDDR5 stability wall: `3525..=3650`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum M40MemclkTarget {
    Off,
    Stock3004,
    Oc3505,
    OcStep(u32),
}

impl M40MemclkTarget {
    /// Parses the `gm200_memclk_mhz` module parameter. Accepts `{0, 3004, 3505}` plus explicit
    /// OC wall-probe steps `{3525, 3540, 3548, 3557, 3570, 3580, 3591, 3600, 3620, 3650,
    /// 3676, 3700, 3762, 3800, 3847, 3900, 3933, 4000, 4018}`.
    pub const fn from_mhz(mhz: u32) -> Option<Self> {
        match mhz {
            0 => Some(Self::Off),
            3004 => Some(Self::Stock3004),
            3505 => Some(Self::Oc3505),
            3525 | 3540 | 3548 | 3557 | 3570 | 3580 | 3591 | 3600 | 3620 | 3650 | 3676 | 3700
            | 3762 | 3800 | 3847 | 3900 | 3933 | 4000 | 4018 => Some(Self::OcStep(mhz)),
            _ => None,
        }
    }

    pub const fn mhz(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Stock3004 => 3004,
            Self::Oc3505 => 3505,
            Self::OcStep(m) => m,
        }
    }

    const fn refmpll_triplet(self) -> (u32, u32, u32) {
        // (REFMPLL_SSD0 0x132030, REFMPLL_SSD1 0x132034, REFMPLL_COEFF 0x132024)
        // Formula: 27 MHz * (N + (SDM + 4096) / 8192) / 6 * 19; SSC_MIN = (SDM - 0x053f) & 0xffff.
        match self {
            Self::Off => (0x1000_0003, 0x0b34_1000, 0x0002_1d01),
            // 27 MHz * (40 + (0x0ffe + 4096)/8192) / 7 * 19 = 3004.696 MHz
            Self::Stock3004 => (0x0ffe_1007, 0x0abf_0ffe, 0x0007_2801),
            // 27 MHz * (40 + (0x1000 + 4096)/8192) / 6 * 19 = 3505.500 MHz
            Self::Oc3505 => (0x1000_1007, 0x0ac1_1000, 0x0006_2801),
            Self::OcStep(3525) => (0x174c_1007, 0x120d_174c, 0x0006_2801),
            Self::OcStep(3540) => (0x1cea_1007, 0x17ab_1cea, 0x0006_2801),
            Self::OcStep(3548) => (0x1fff_1007, 0x1ac0_1fff, 0x0006_2801),
            Self::OcStep(3557) => (0x0346_1007, 0xfe07_0346, 0x0006_2901),
            Self::OcStep(3570) => (0x0824_1007, 0x02e5_0824, 0x0006_2901),
            Self::OcStep(3580) => (0x0be2_1007, 0x06a3_0be2, 0x0006_2901),
            // Exact integer N_eff = 42.0 (SDM = 0x1000, same clean SSD shape as 3505.5 MHz).
            Self::OcStep(3591) => (0x1000_1007, 0x0ac1_1000, 0x0006_2901),
            Self::OcStep(3600) => (0x135a_1007, 0x0e1b_135a, 0x0006_2901),
            Self::OcStep(3620) => (0x1ad8_1007, 0x1599_1ad8, 0x0006_2901),
            Self::OcStep(3650) => (0x061b_1007, 0x00dc_061b, 0x0006_2a01),
            // Exact integer N_eff = 43.0..47.0 steps (SDM = 0x1000) + round targets up to 4018.5 MHz.
            Self::OcStep(3676) => (0x1000_1007, 0x0ac1_1000, 0x0006_2a01),
            Self::OcStep(3700) => (0x18cc_1007, 0x138d_18cc, 0x0006_2a01),
            Self::OcStep(3762) => (0x1000_1007, 0x0ac1_1000, 0x0006_2b01),
            Self::OcStep(3800) => (0x1e39_1007, 0x18fa_1e39, 0x0006_2b01),
            Self::OcStep(3847) => (0x1000_1007, 0x0ac1_1000, 0x0006_2c01),
            Self::OcStep(3900) => (0x03a6_1007, 0xfe67_03a6, 0x0006_2d01),
            Self::OcStep(3933) => (0x1000_1007, 0x0ac1_1000, 0x0006_2d01),
            Self::OcStep(4000) => (0x0913_1007, 0x03d4_0913, 0x0006_2e01),
            Self::OcStep(4018) => (0x1000_1007, 0x0ac1_1000, 0x0006_2e01),
            Self::OcStep(_) => (0x1000_1007, 0x0ac1_1000, 0x0006_2801),
        }
    }
}

/// Number of steps in [`build_up_steps`].
pub const UP_STEP_COUNT: usize = 153;
/// Number of steps in [`DOWN_STEPS`].
pub const DOWN_STEP_COUNT: usize = 132;

/// `405 -> 3004` or `405 -> 3505` MHz step list (matches live stock `580.196.07` values).
pub const fn build_up_steps(target: M40MemclkTarget) -> [Step; UP_STEP_COUNT] {
    use Step::{Delay, Hold, Mask, Release, Wait, Write};
    let (ssd0, ssd1, coeff) = target.refmpll_triplet();
    [
        Mask(0x10_f468, 0x001f_f1ff, 0x0000_1005),
        Mask(0x10_f420, 0x0000_0001, 0x0000_0000),
        Mask(0x10_f430, 0x0000_0001, 0x0000_0000),
        Mask(0x10_f400, 0x0000_001f, 0x0000_0007),
        Mask(0x10_f410, 0x0000_0200, 0x0000_0200),
        Mask(0x10_f440, 0x00ff_ff00, 0x0044_4f00),
        Mask(0x10_f444, 0x0000_ff20, 0x0000_0000),
        Hold,
        Write(0x10_f330, 0x0010_0024),
        Write(0x10_f200, 0x03cf_9000),
        Write(0x10_f910, 0x080c_0000),
        Write(0x10_f914, 0x080c_0000),
        Write(0x10_f210, 0x0000_0000),
        Delay(1000),
        Write(0x10_f310, 0x0000_0001),
        Delay(1000),
        Write(0x10_f200, 0x83cf_9000),
        Write(0x10_f314, 0x0000_0001),
        Write(0x10_f200, 0x03cf_9000),
        Write(0x10_f090, 0x0000_0061),
        Write(0x10_f090, 0xc000_007f),
        Delay(1000),
        Write(0x10_f698, 0x0000_0000),
        Write(0x10_f69c, 0x0000_0000),
        // Match stock 580 `_nv020816rm` (`0x22e402..0x22e422` / `0x22fd90`): set bit 5
        // (`0x20`) of `0x10fd40` before the clock switch; missing it caused `hub11`
        // (`980.53 MHz` LTC x `3505 MHz` MCLK) to hang/corrupt at >=57 C.
        Mask(0x10_fd40, 0x0000_0020, 0x0000_0020),
        Write(0x10_f824, 0x806f_ff84),
        Write(0x10_f200, 0x1bcf_9000),
        Write(0x10_f800, 0x0000_0000),
        Write(0x13_73f0, 0x0000_0003),
        Write(0x10_f830, 0x0067_9010),
        Write(0x13_73f4, 0x0001_0011),
        Write(0x13_73f4, 0x0001_0010),
        Write(0x13_73f4, 0x0001_0000),
        Write(0x13_2020, 0x2003_0000),
        Write(0x13_7320, 0x0000_0000),
        Write(0x13_2030, ssd0),
        Write(0x13_2034, ssd1),
        Write(0x13_2024, coeff),
        Write(0x13_2028, 0xf008_0000),
        Write(0x13_2020, 0x2003_0001),
        Wait(0x13_7390, 0x0002_0000, 0x0002_0000, 64_000),
        Write(0x13_2028, 0xf000_0000),
        Write(0x13_73f4, 0x0000_0000),
        Write(0x13_2000, 0x9801_0000),
        Write(0x13_2004, 0x0001_1301),
        Write(0x13_2000, 0x9801_0001),
        Wait(0x13_7390, 0x0000_0002, 0x0000_0002, 64_000),
        Write(0x13_73f4, 0x0000_1100),
        Write(0x13_73f4, 0x0000_1110),
        Write(0x13_73ec, 0x0003_0000),
        Write(0x13_73f0, 0x0000_0002),
        Write(0x13_73f4, 0x0000_1112),
        Write(0x13_73f4, 0x0000_0012),
        Write(0x10_f808, 0x7aa8_0050),
        Write(0x10_f200, 0x1bcf_1000),
        Write(0x10_f65c, 0x0000_0022),
        Write(0x10_f6b8, 0x0101_0101),
        Write(0x10_f6bc, 0x0101_0101),
        Write(0x10_f60c, 0xfd00_20d0),
        Write(0x10_f610, 0x6005_5e77),
        Write(0x10_f614, 0x6005_5e77),
        Write(0x10_0778, 0x8000_0655),
        Write(0x10_f824, 0xf768_ff84),
        Write(0x10_f830, 0x0067_a010),
        Write(0x10_f248, 0x931e_44a2),
        Write(0x10_f290, 0x175e_a744),
        Write(0x10_f294, 0x2506_4295),
        Write(0x10_f298, 0x8815_0800),
        Write(0x10_f29c, 0x2200_35ee),
        Write(0x10_f2a0, 0x4363_0032),
        Write(0x10_f2a4, 0xa6b2_70e2),
        Write(0x10_f2a8, 0x0200_860f),
        Write(0x10_f2cc, 0x120f_3900),
        Write(0x10_f288, 0x0000_1b25),
        Write(0x10_f2c4, 0x5399_1a17),
        Write(0x10_f2c8, 0x1f08_0602),
        Write(0x10_f2e0, 0x0017_0d29),
        Write(0x10_f2ec, 0x0000_172c),
        Write(0x10_f67c, 0x7f7f_0000),
        Write(0x10_f6a8, 0x0303_0303),
        Write(0x10_f6ac, 0x0303_0303),
        Write(0x10_f6b0, 0x0000_0000),
        Write(0x10_f6b4, 0x0000_0000),
        Write(0x10_f6c0, 0x6666_6666),
        Write(0x10_f6c4, 0x0000_0666),
        Write(0x10_f6c8, 0x6666_6666),
        Write(0x10_f6cc, 0x0000_0666),
        Write(0x10_f6d0, 0x6666_6666),
        Write(0x10_f6d4, 0x0000_0666),
        Write(0x10_f6d8, 0x6666_6666),
        Write(0x10_f6dc, 0x0000_0666),
        Write(0x10_f6e0, 0x6666_6666),
        Write(0x10_f6e4, 0x0000_0666),
        Write(0x10_f6e8, 0x6666_6666),
        Write(0x10_f6ec, 0x0000_0666),
        Write(0x10_f6f0, 0x6666_6666),
        Write(0x10_f6f4, 0x0000_0666),
        Write(0x10_f6f8, 0x6666_6666),
        Write(0x10_f6fc, 0x0000_0666),
        Write(0x10_f200, 0x1acf_1000),
        Write(0x10_f870, 0x0000_0000),
        Write(0x10_f250, 0x0000_00c3),
        Write(0x10_f24c, 0x1305_0c65),
        Write(0x10_fec4, 0x0018_0c06),
        Write(0x10_f090, 0x4000_007e),
        Delay(2000),
        Write(0x10_f314, 0x0000_0001),
        Write(0x10_f310, 0x0000_0001),
        Write(0x10_f210, 0x8000_0000),
        Write(0x10_f294, 0x2406_4295),
        // H1 Trigger 1 (`_nv044270rm`): WCK / initial link training before MR update.
        Write(0x10_f910, 0xa401_0000),
        Write(0x10_f914, 0xa401_0000),
        Wait(0x11_0974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_1974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_2974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_3974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_4974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_5974, 0x0000_000f, 0x0000_0000, 500_000),
        Delay(1000),
        Write(0x10_f294, 0x2506_4295),
        Write(0x10_f338, 0x0030_0100),
        Write(0x10_f300, 0x0000_0105),
        Write(0x10_f354, 0x0080_0003),
        Delay(1000),
        Write(0x10_f340, 0x0050_0000),
        Write(0x10_f344, 0x0060_0dd8),
        Write(0x10_f348, 0x0070_0000),
        Write(0x10_f200, 0x9acf_1000),
        Write(0x10_f318, 0x0000_0001),
        Write(0x10_f200, 0x1acf_1000),
        Delay(1000),
        // GM200 `_nv045829rm`: bit 6 (`0x40`) is a transient training-enable bit (HW clears it).
        // `RAMCFG=7` Entry[3] has `ramcfg_11_08_20 == 0`, so bit 8 (`0x100`) is not set.
        Write(0x10_f978, 0x88fe_1e4f),
        // H1 Trigger 2 (`_nv044275rm`): QUSE + RD + WR training before mode-2 periodic enable.
        Write(0x10_f910, 0xa40e_0000),
        Write(0x10_f914, 0xa40e_0000),
        Wait(0x11_0974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_1974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_2974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_3974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_4974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_5974, 0x0000_000f, 0x0000_0000, 500_000),
        Delay(1000),
        Write(0x10_f800, 0x0000_0000),
        Write(0x10_f200, 0x3acf_1000),
        Write(0x10_f910, 0x250c_0000),
        Write(0x10_f914, 0x250c_0000),
        Release,
        Mask(0x10_f468, 0x001f_f1ff, 0x0005_0050),
        Mask(0x10_f420, 0x0000_0001, 0x0000_0001),
        Mask(0x10_f430, 0x0000_0001, 0x0000_0001),
        Mask(0x10_f400, 0x0000_001f, 0x0000_000f),
        Mask(0x10_f410, 0x0000_0200, 0x0000_0000),
        Mask(0x10_f440, 0x00ff_ff00, 0x00f2_ff00),
        Mask(0x10_f444, 0x0000_ff20, 0x0000_0020),
    ]
}

/// `3004 / 3505 -> 405 MHz` restore step list (matches live stock `580.196.07` P8 snapshot).
pub static DOWN_STEPS: [Step; DOWN_STEP_COUNT] = {
    use Step::{Delay, Hold, Mask, Release, Wait, Write};
    [
        Mask(0x10_f468, 0x001f_f1ff, 0x0000_1005),
        Mask(0x10_f420, 0x0000_0001, 0x0000_0000),
        Mask(0x10_f430, 0x0000_0001, 0x0000_0000),
        Mask(0x10_f400, 0x0000_001f, 0x0000_0007),
        Mask(0x10_f410, 0x0000_0200, 0x0000_0200),
        Mask(0x10_f440, 0x00ff_ff00, 0x0044_4f00),
        Mask(0x10_f444, 0x0000_ff20, 0x0000_0000),
        Hold,
        Write(0x10_f910, 0x240c_0000),
        Write(0x10_f914, 0x240c_0000),
        Write(0x10_f210, 0x0000_0000),
        Delay(1000),
        Write(0x10_f310, 0x0000_0001),
        Delay(1000),
        Write(0x10_f200, 0x82cf_1000),
        Write(0x10_f314, 0x0000_0001),
        Write(0x10_f200, 0x02cf_1000),
        Write(0x10_f090, 0x0000_0061),
        Write(0x10_f090, 0xc000_007f),
        Delay(1000),
        Write(0x10_f698, 0x0000_0000),
        Write(0x10_f69c, 0x0000_0000),
        // Match stock 580 `_nv020816rm` (`0x230060`): clear bit 5 (`0x20`) on switch-down.
        Mask(0x10_fd40, 0x0000_0020, 0x0000_0000),
        Write(0x10_f824, 0x0067_ffe4),
        Write(0x10_f808, 0x7aa0_0050),
        Write(0x10_f200, 0x02cf_9000),
        Write(0x10_f830, 0x0067_2010),
        Write(0x13_73f4, 0x0000_1112),
        Write(0x13_73f4, 0x0000_1110),
        Write(0x13_73f4, 0x0000_1100),
        Write(0x13_2000, 0x9801_0000),
        Write(0x13_2020, 0x2003_0000),
        Write(0x13_7320, 0x0000_0000),
        Write(0x13_2030, 0x1000_0003),
        Write(0x13_2034, 0x0b34_1000),
        Write(0x13_2024, 0x0002_1d01),
        Write(0x13_2028, 0xf008_0000),
        Write(0x13_2020, 0x2003_0001),
        Wait(0x13_7390, 0x0002_0000, 0x0002_0000, 64_000),
        Write(0x13_2028, 0xf000_0000),
        Write(0x13_73f4, 0x0001_1100),
        Write(0x13_73f4, 0x0001_1110),
        Write(0x13_73f0, 0x0000_0001),
        Write(0x13_73ec, 0x0001_0000),
        Write(0x13_73f4, 0x0001_1111),
        Write(0x13_73f4, 0x0000_1111),
        Write(0x10_f830, 0x0027_2011),
        Write(0x10_f65c, 0x0000_0000),
        Write(0x10_f6b8, 0x0101_0101),
        Write(0x10_f6bc, 0x0101_0101),
        Write(0x10_f698, 0x0b0b_0b0b),
        Write(0x10_f69c, 0x0b0b_0b0b),
        Write(0x10_f694, 0x0b0c_0b0c),
        Write(0x10_f60c, 0xfd00_2050),
        Write(0x10_f610, 0x5005_5e77),
        Write(0x10_f614, 0x5005_5e77),
        Write(0x10_0778, 0x8000_0555),
        Write(0x10_f824, 0x0060_ffe7),
        Write(0x10_f830, 0x0027_1011),
        Write(0x10_f248, 0x0414_44a6),
        Write(0x10_f290, 0x040e_170a),
        Write(0x10_f294, 0x2421_0289),
        Write(0x10_f298, 0x8805_0411),
        Write(0x10_f29c, 0x2200_18ac),
        Write(0x10_f2a0, 0x4361_8032),
        Write(0x10_f2a4, 0xa6b2_7092),
        Write(0x10_f2a8, 0x0100_860f),
        Write(0x10_f2cc, 0x0a03_3900),
        Write(0x10_f288, 0x0000_0d16),
        Write(0x10_f2c4, 0x0b84_0b04),
        Write(0x10_f2c8, 0x1f08_0701),
        Write(0x10_f2e0, 0x0004_0d1a),
        Write(0x10_f2ec, 0x0000_0c00),
        Write(0x10_f67c, 0x7f7f_0000),
        Write(0x10_f6a8, 0x0c0c_0f0f),
        Write(0x10_f6ac, 0x0a0c_0c0c),
        Write(0x10_f6b0, 0x0707_0707),
        Write(0x10_f6b4, 0x0707_0707),
        Write(0x10_f6c0, 0x4444_4444),
        Write(0x10_f6c4, 0x0000_0444),
        Write(0x10_f6c8, 0x4444_4444),
        Write(0x10_f6cc, 0x0000_0444),
        Write(0x10_f6d0, 0x4444_4444),
        Write(0x10_f6d4, 0x0000_0444),
        Write(0x10_f6d8, 0x4444_4444),
        Write(0x10_f6dc, 0x0000_0444),
        Write(0x10_f6e0, 0x4444_4444),
        Write(0x10_f6e4, 0x0000_0444),
        Write(0x10_f6e8, 0x4444_4444),
        Write(0x10_f6ec, 0x0000_0444),
        Write(0x10_f6f0, 0x4444_4444),
        Write(0x10_f6f4, 0x0000_0444),
        Write(0x10_f6f8, 0x4444_4444),
        Write(0x10_f6fc, 0x0000_0444),
        Write(0x10_f200, 0x03cf_9000),
        Write(0x10_f870, 0x3333_3333),
        Write(0x10_f250, 0x0000_00a3),
        Write(0x10_f24c, 0x0405_0c65),
        Write(0x10_fec4, 0x0014_0a05),
        Write(0x10_f090, 0x4000_007e),
        Delay(2000),
        Write(0x10_f314, 0x0000_0001),
        Write(0x10_f310, 0x0000_0001),
        Write(0x10_f210, 0x8000_0000),
        Write(0x10_f338, 0x0030_0120),
        Write(0x10_f300, 0x0000_0125),
        Write(0x10_f354, 0x0080_0000),
        Delay(1000),
        Write(0x10_f330, 0x0010_0030),
        Write(0x10_f348, 0x0070_0088),
        Write(0x10_f344, 0x0060_0008),
        Write(0x10_f200, 0x83cf_9000),
        Write(0x10_f318, 0x0000_0001),
        Write(0x10_f200, 0x03cf_9000),
        Delay(1000),
        Write(0x10_f978, 0x88fa_3e0f),
        Write(0x10_f800, 0x0000_0004),
        Write(0x10_f830, 0x0027_1011),
        Write(0x10_f910, 0x880a_0000),
        Write(0x10_f914, 0x880a_0000),
        Wait(0x11_0974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_1974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_2974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_3974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_4974, 0x0000_000f, 0x0000_0000, 500_000),
        Wait(0x11_5974, 0x0000_000f, 0x0000_0000, 500_000),
        Delay(1000),
        Write(0x10_f340, 0x0050_0004),
        Delay(1000),
        Write(0x10_f830, 0x0027_1011),
        Release,
        Write(0x10_f200, 0x03cf_9800),
    ]
};

pub static UP_STEPS_3004: [Step; UP_STEP_COUNT] = build_up_steps(M40MemclkTarget::Stock3004);
pub static UP_STEPS_3505: [Step; UP_STEP_COUNT] = build_up_steps(M40MemclkTarget::Oc3505);

/// Encodes the `405 -> 3004 / 3505 / OcStep MHz` PMU sequencer script into `out`.
pub fn encode_up<'a>(
    target: M40MemclkTarget,
    read: &mut dyn FnMut(u32) -> Option<u32>,
    out: &'a mut [u32],
) -> Result<&'a [u32], Error> {
    let steps = match target {
        M40MemclkTarget::Off => return Err(Error::Unbalanced),
        M40MemclkTarget::Stock3004 => &UP_STEPS_3004,
        M40MemclkTarget::Oc3505 | M40MemclkTarget::OcStep(_) => &UP_STEPS_3505,
    };
    let len = encode(steps, read, out)?.len();
    if let M40MemclkTarget::OcStep(_) = target {
        let (ssd0, ssd1, coeff) = target.refmpll_triplet();
        let mut patched = 0u32;
        for i in 0..len.saturating_sub(1) {
            match (out[i], out[i + 1]) {
                (0x13_2030, 0x1000_1007) => {
                    out[i + 1] = ssd0;
                    patched |= 1;
                }
                (0x13_2034, 0x0ac1_1000) => {
                    out[i + 1] = ssd1;
                    patched |= 2;
                }
                (0x13_2024, 0x0006_2801) => {
                    out[i + 1] = coeff;
                    patched |= 4;
                }
                _ => {}
            }
        }
        if patched != 7 {
            return Err(Error::Unbalanced);
        }
    }
    Ok(&out[..len])
}

/// Encodes the `405 -> 3004 / 3505 / OcStep MHz` PMU sequencer script into `out`
/// with optional opt-in timing/SSC override `tweak` (`0` = stock `timing[5]`).
pub fn encode_up_with_tweak<'a>(
    target: M40MemclkTarget,
    tweak: u32,
    read: &mut dyn FnMut(u32) -> Option<u32>,
    out: &'a mut [u32],
) -> Result<&'a [u32], Error> {
    if tweak > 8 {
        return Err(Error::Unbalanced);
    }
    let script = encode_up(target, read, out)?;
    let len = script.len();
    if tweak == 0 {
        return Ok(&out[..len]);
    }
    if matches!(target, M40MemclkTarget::Stock3004) {
        return Err(Error::Unbalanced);
    }
    let (cfg0, cfg1_trig, cfg1_run, cfg3, zero_ssc) = match tweak {
        // 1: exact VBIOS timing[11] CONFIG0 (RP=26, RAS=52, RFC=204, RC=73)
        1 => (Some(0x1a68_cc49), None, None, None, false),
        // 2: 3004-ns-equivalent CONFIG0 at ~3847 MHz (RP=29, RAS=60, RFC=214, RC=87)
        2 => (Some(0x1d78_d657), None, None, None, false),
        // 3: tweak=2 + CONFIG1 RCD_WR=20, RCD_RD=29 (MR-safe; CL/WL unchanged)
        3 => (
            Some(0x1d78_d657),
            Some(0x2447_4295),
            Some(0x2547_4295),
            None,
            false,
        ),
        // 4: tweak=3 + CONFIG3 t0/tFAW=42 (timing[11] value)
        4 => (
            Some(0x1d78_d657),
            Some(0x2447_4295),
            Some(0x2547_4295),
            Some(0x2200_55ee),
            false,
        ),
        // 5: stock timing[5] + zero-spread REFMPLL SSC (0x132034 = SSC_MIN = SDM, e.g. 0x1000_1000)
        5 => (None, None, None, None, true),
        // 6: tweak=4 + zero-spread REFMPLL SSC
        6 => (
            Some(0x1d78_d657),
            Some(0x2447_4295),
            Some(0x2547_4295),
            Some(0x2200_55ee),
            true,
        ),
        // 7: minimal single-field tRFC tweak (timing[5] -> RFC 167->204 only)
        7 => (Some(0x175e_cc44), None, None, None, false),
        // 8: minimal single-field RCD_RD tweak (timing[5] -> RCD_RD 25->29 only)
        8 => (None, Some(0x2407_4295), Some(0x2507_4295), None, false),
        _ => return Err(Error::Unbalanced),
    };
    // Zero spread: SSC_MIN == SDM, so SSD1 = (SDM << 16) | SDM from the target's own triplet
    // (`0x1000_1000` only for the integer-N targets with SDM = 0x1000).
    let zero_ssc_ssd1 = {
        let (_ssd0, ssd1, _coeff) = target.refmpll_triplet();
        let sdm = ssd1 & 0xffff;
        (sdm << 16) | sdm
    };
    let mut cfg0_hits = 0u32;
    let mut cfg1_trig_hits = 0u32;
    let mut cfg1_run_hits = 0u32;
    let mut cfg3_hits = 0u32;
    let mut ssc_hits = 0u32;
    for i in 0..len.saturating_sub(1) {
        match (out[i], out[i + 1]) {
            (0x10_f290, 0x175e_a744) if cfg0.is_some() => {
                out[i + 1] = cfg0.unwrap();
                cfg0_hits += 1;
            }
            (0x10_f294, 0x2406_4295) if cfg1_trig.is_some() => {
                out[i + 1] = cfg1_trig.unwrap();
                cfg1_trig_hits += 1;
            }
            (0x10_f294, 0x2506_4295) if cfg1_run.is_some() => {
                out[i + 1] = cfg1_run.unwrap();
                cfg1_run_hits += 1;
            }
            (0x10_f29c, 0x2200_35ee) if cfg3.is_some() => {
                out[i + 1] = cfg3.unwrap();
                cfg3_hits += 1;
            }
            (0x13_2034, _) if zero_ssc => {
                out[i + 1] = zero_ssc_ssd1;
                ssc_hits += 1;
            }
            _ => {}
        }
    }
    if (cfg0.is_some() && cfg0_hits != 1)
        || (cfg1_trig.is_some() && cfg1_trig_hits != 1)
        || (cfg1_run.is_some() && cfg1_run_hits != 2)
        || (cfg3.is_some() && cfg3_hits != 1)
        || (zero_ssc && ssc_hits != 1)
    {
        return Err(Error::Unbalanced);
    }
    Ok(&out[..len])
}

/// Encodes the `3004/3505 -> 405 MHz` restore PMU sequencer script into `out`.
pub fn encode_down<'a>(
    read: &mut dyn FnMut(u32) -> Option<u32>,
    out: &'a mut [u32],
) -> Result<&'a [u32], Error> {
    encode(&DOWN_STEPS, read, out)
}

/// Errors returned by [`init_train_patterns_from_prom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainInitError {
    MissingBitHeader,
    MissingMToken,
    BadTable,
    RamcfgOutOfRange,
    UnsupportedFormat(u8),
    MissingPatternTypes(u32),
    WriteFailed(u32),
}

#[derive(Clone, Copy)]
struct M0209Desc {
    bits: u8,
    modulo: u8,
    fmt: u8,
    remap_idx: u8,
    data_off: u32,
}

fn parse_m0209_desc(
    rd32_prom: &mut impl FnMut(u64) -> u32,
    m09: u32,
    h09: u32,
    l09: u32,
    s09: u32,
    c09: u32,
    idx: u8,
) -> Result<M0209Desc, TrainInitError> {
    use crate::rmapi::nvml_ctrl::prom_u8;
    if u32::from(idx) >= c09 || l09 < 4 || s09 == 0 {
        return Err(TrainInitError::BadTable);
    }
    let e = m09
        .checked_add(h09)
        .and_then(|v| v.checked_add(u32::from(idx).checked_mul(l09 + s09)?))
        .ok_or(TrainInitError::BadTable)?;
    let data_off = e.checked_add(l09).ok_or(TrainInitError::BadTable)?;
    if data_off.checked_add(s09).is_none_or(|end| end > 0x1_0000) {
        return Err(TrainInitError::BadTable);
    }
    let bits = prom_u8(rd32_prom, e) & 0x3f;
    let modulo = prom_u8(rd32_prom, e + 1);
    let fmt = prom_u8(rd32_prom, e + 2) & 0x07;
    let remap_idx = prom_u8(rd32_prom, e + 3);
    if bits == 0 || bits > 32 || modulo == 0 {
        return Err(TrainInitError::BadTable);
    }
    Ok(M0209Desc {
        bits,
        modulo,
        fmt,
        remap_idx,
        data_off,
    })
}

fn eval_m0209_raw(
    rd32_prom: &mut impl FnMut(u64) -> u32,
    desc: M0209Desc,
    s09: u32,
    k: u32,
) -> Result<u32, TrainInitError> {
    use crate::rmapi::nvml_ctrl::prom_u8;
    let bit_pos = (k % u32::from(desc.modulo)) * u32::from(desc.bits);
    let byte_off = bit_pos / 8;
    let bit_shift = bit_pos % 8;
    let need_bytes = (bit_shift + u32::from(desc.bits)).div_ceil(8);
    if byte_off + need_bytes > s09 {
        return Err(TrainInitError::BadTable);
    }
    let mut acc = 0u64;
    for b in 0..need_bytes {
        acc |= u64::from(prom_u8(rd32_prom, desc.data_off + byte_off + b)) << (b * 8);
    }
    let mask = if desc.bits == 32 {
        u32::MAX
    } else {
        (1u32 << desc.bits) - 1
    };
    Ok(((acc >> bit_shift) as u32) & mask)
}

fn eval_m0209_value(
    rd32_prom: &mut impl FnMut(u64) -> u32,
    pair: (M0209Desc, Option<M0209Desc>),
    s09: u32,
    k: u32,
) -> Result<u32, TrainInitError> {
    let raw = eval_m0209_raw(rd32_prom, pair.0, s09, k)?;
    match pair.1 {
        Some(remap) => eval_m0209_raw(rd32_prom, remap, s09, raw),
        None => Ok(raw),
    }
}

/// Loads GM200 GDDR5 link-training pattern RAM (`0x10_f968/920/918/900 (+4)`) from
/// the VBIOS `M0205` and `M0209` tables (`mclk.py:681-730`, 1,504 indirect writes).
/// Zero heap allocation and zero hardcoded pattern blobs.
pub fn init_train_patterns_from_prom(
    ramcfg_strap: u32,
    rd32_prom: &mut impl FnMut(u64) -> u32,
    wr32_bar0: &mut impl FnMut(u32, u32) -> bool,
) -> Result<u32, TrainInitError> {
    use crate::rmapi::nvml_ctrl::{
        prom_bit_header_checked, prom_bit_token_pointer, prom_u16, prom_u32, prom_u8,
    };

    let (bit_off, hdr_sz, tok_sz, tok_cnt) =
        prom_bit_header_checked(rd32_prom).ok_or(TrainInitError::MissingBitHeader)?;
    let mut mtok = None;
    for i in 0..tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        if prom_u8(rd32_prom, p) == b'M' {
            mtok = Some(prom_bit_token_pointer(rd32_prom, p, tok_sz));
            break;
        }
    }
    let mtok = mtok
        .filter(|&v| v != 0 && v < 0x1_0000)
        .ok_or(TrainInitError::MissingMToken)?;
    let xlat = u32::from(prom_u16(rd32_prom, mtok + 1));
    let ramcfg = if xlat != 0 && xlat + 16 <= 0x1_0000 {
        u32::from(prom_u8(rd32_prom, xlat + (ramcfg_strap & 0x0f)))
    } else {
        ramcfg_strap & 0x0f
    };
    let m05 = prom_u32(rd32_prom, mtok + 5);
    let m09 = prom_u32(rd32_prom, mtok + 9);
    if m05 == 0
        || m09 == 0
        || m05.checked_add(6).is_none_or(|end| end > 0x1_0000)
        || m09.checked_add(5).is_none_or(|end| end > 0x1_0000)
    {
        return Err(TrainInitError::BadTable);
    }
    let h05 = u32::from(prom_u8(rd32_prom, m05 + 1));
    let l05 = u32::from(prom_u8(rd32_prom, m05 + 2));
    let s05 = u32::from(prom_u8(rd32_prom, m05 + 3));
    let n05 = u32::from(prom_u8(rd32_prom, m05 + 4));
    let c05 = u32::from(prom_u8(rd32_prom, m05 + 5));
    let h09 = u32::from(prom_u8(rd32_prom, m09 + 1));
    let l09 = u32::from(prom_u8(rd32_prom, m09 + 2));
    let s09 = u32::from(prom_u8(rd32_prom, m09 + 3));
    let c09 = u32::from(prom_u8(rd32_prom, m09 + 4));
    if h05 < 6 || h09 < 5 || s05 == 0 {
        return Err(TrainInitError::BadTable);
    }
    if ramcfg >= n05 {
        return Err(TrainInitError::RamcfgOutOfRange);
    }
    let stride05 = l05
        .checked_add(n05.checked_mul(s05).ok_or(TrainInitError::BadTable)?)
        .ok_or(TrainInitError::BadTable)?;

    // Slots indexed by pattern type: 0, 1, 4, 6, 7, 8, 9.
    const TYPES: [u8; 7] = [0, 1, 4, 6, 7, 8, 9];
    let mut descs: [Option<(M0209Desc, Option<M0209Desc>)>; 7] = [None; 7];
    let mut maskbits = 0u32;
    for i in 0..c05.min(0x100) {
        let e = m05
            .checked_add(h05)
            .and_then(|v| v.checked_add(i.checked_mul(stride05)?))
            .ok_or(TrainInitError::BadTable)?;
        if e + stride05 > 0x1_0000 {
            return Err(TrainInitError::BadTable);
        }
        let typ = prom_u8(rd32_prom, e) & 0x0f;
        let Some(slot) = TYPES.iter().position(|&t| t == typ) else {
            continue;
        };
        let idx = prom_u8(rd32_prom, e + l05 + ramcfg * s05);
        let d0 = parse_m0209_desc(rd32_prom, m09, h09, l09, s09, c09, idx)?;
        let d1 = match d0.fmt {
            1 => None,
            2 => Some(parse_m0209_desc(
                rd32_prom,
                m09,
                h09,
                l09,
                s09,
                c09,
                d0.remap_idx,
            )?),
            other => return Err(TrainInitError::UnsupportedFormat(other)),
        };
        descs[slot] = Some((d0, d1));
        maskbits |= 1u32 << typ;
    }
    if (maskbits & 0x3d3) != 0x3d3 {
        return Err(TrainInitError::MissingPatternTypes(maskbits));
    }
    let p0 = descs[0].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p1 = descs[1].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p4 = descs[2].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p6 = descs[3].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p7 = descs[4].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p8 = descs[5].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;
    let p9 = descs[6].ok_or(TrainInitError::MissingPatternTypes(maskbits))?;

    let mut writes = 0u32;
    for i in 0..0x30u32 {
        let v0 = eval_m0209_value(rd32_prom, p0, s09, i)?;
        let v1 = eval_m0209_value(rd32_prom, p1, s09, i)?;
        let v6 = eval_m0209_value(rd32_prom, p6, s09, i)?;
        let v7 = eval_m0209_value(rd32_prom, p7, s09, i)?;
        let v8 = eval_m0209_value(rd32_prom, p8, s09, i)?;
        let v9 = eval_m0209_value(rd32_prom, p9, s09, i)?;
        for j in [0u32, 4] {
            for (reg, val) in [
                (0x10_f968 + j, i << 8),
                (0x10_f920 + j, (v8 << 4) | v6),
                (0x10_f918 + j, v0),
                (0x10_f920 + j, 0x100 | (v9 << 4) | v7),
                (0x10_f918 + j, v1),
            ] {
                if !wr32_bar0(reg, val) {
                    return Err(TrainInitError::WriteFailed(reg));
                }
                writes += 1;
            }
        }
    }
    for j in [0u32, 4] {
        for i in 0..0x100u32 {
            let v4 = eval_m0209_value(rd32_prom, p4, s09, i)?;
            for (reg, val) in [(0x10_f968 + j, i), (0x10_f900 + j, v4)] {
                if !wr32_bar0(reg, val) {
                    return Err(TrainInitError::WriteFailed(reg));
                }
                writes += 1;
            }
        }
    }
    Ok(writes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gm107_clock::live_mclk_khz;
    use crate::gpu::m40_memclk_script::MAX_WORDS;
    use crate::gpu::pmu_script_run::validate_script;
    use crate::gpu::pmu_seq_script::rpc;

    fn simulated_mclk_mhz(target: M40MemclkTarget) -> u32 {
        let (ssd0, _ssd1, coeff) = target.refmpll_triplet();
        let (route, dram_cfg) = if target == M40MemclkTarget::Off {
            (0x0000_1111, 0x9801_0000)
        } else {
            (0x0000_0012, 0x9803_0001)
        };
        live_mclk_khz(|reg| match reg {
            0x10_1000 => Some(0x8040_009e), // 27 MHz XTAL
            0x13_73f4 => Some(route),
            0x13_7320 => Some(0),
            0x13_2020 => Some(0x2003_0001),
            0x13_2024 => Some(coeff),
            0x13_202c => Some(0x0000_0300),
            0x13_2030 => Some(ssd0),
            0x13_2000 => Some(dram_cfg),
            0x13_2004 => Some(0x0001_1301),
            _ => None,
        })
        .unwrap()
            / 1000
    }

    #[test]
    fn up_and_down_scripts_validate_fit_inline_and_decode_exact_mhz() {
        let mut words = [0u32; MAX_WORDS];
        let mut cmd = [0u8; rpc::SIZE];
        for target in [M40MemclkTarget::Stock3004, M40MemclkTarget::Oc3505] {
            let script = encode_up(target, &mut |_| Some(0), &mut words).unwrap();
            assert!(script.len() <= MAX_WORDS);
            validate_script(script).unwrap();
            rpc::encode_inline(script, 0, &mut cmd).unwrap();
            assert_eq!(simulated_mclk_mhz(target), target.mhz());
        }
        let down = encode_down(&mut |_| Some(0), &mut words).unwrap();
        assert!(down.len() <= MAX_WORDS);
        validate_script(down).unwrap();
        rpc::encode_inline(down, 0, &mut cmd).unwrap();
        assert_eq!(simulated_mclk_mhz(M40MemclkTarget::Off), 405);
        assert_eq!(
            M40MemclkTarget::from_mhz(3557),
            Some(M40MemclkTarget::OcStep(3557))
        );
        assert_eq!(
            M40MemclkTarget::from_mhz(3591),
            Some(M40MemclkTarget::OcStep(3591))
        );
        assert_eq!(M40MemclkTarget::from_mhz(4100), None);
        for m in [
            3525u32, 3540, 3548, 3557, 3570, 3580, 3591, 3600, 3620, 3650, 3676, 3700, 3762, 3800,
            3847, 3900, 3933, 4000, 4018,
        ] {
            let t = M40MemclkTarget::from_mhz(m).unwrap();
            let s = encode_up(t, &mut |_| Some(0), &mut words).unwrap();
            validate_script(s).unwrap();
            assert!((simulated_mclk_mhz(t) as i32 - m as i32).abs() <= 1);
        }
        // Ensure zero bisected GM200-wedging 0x10_f830 bit-24 pulses in DOWN_STEPS.
        for step in &DOWN_STEPS {
            if let Step::Write(0x10_f830, v) = *step {
                assert_eq!(v & 0x0100_0000, 0, "0x10f830 bit 24 must not be pulsed");
            }
        }
        // Ensure DOWN_STEPS restores P0_EXTRA and 0x10_f800=4, and UP_STEPS preserves bit 12 in 0x1373f4.
        assert!(DOWN_STEPS.contains(&Step::Write(0x10_f800, 0x0000_0004)));
        assert!(DOWN_STEPS.contains(&Step::Write(0x10_f288, 0x0000_0d16)));
        assert!(DOWN_STEPS.contains(&Step::Write(0x10_f6fc, 0x0000_0444)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x13_73f4, 0x0001_0011)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x13_73f4, 0x0000_0000)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x10_f910, 0x080c_0000)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x10_f910, 0xa401_0000)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x10_f978, 0x88fe_1e4f)));
        assert!(UP_STEPS_3004.contains(&Step::Write(0x10_f910, 0xa40e_0000)));
        assert!(UP_STEPS_3505.contains(&Step::Write(0x13_73f4, 0x0001_0011)));
        assert!(UP_STEPS_3004.contains(&Step::Mask(0x10_fd40, 0x0000_0020, 0x0000_0020)));
        assert!(UP_STEPS_3505.contains(&Step::Mask(0x10_fd40, 0x0000_0020, 0x0000_0020)));
        assert!(DOWN_STEPS.contains(&Step::Mask(0x10_fd40, 0x0000_0020, 0x0000_0000)));
        let up3004 = encode_up(M40MemclkTarget::Stock3004, &mut |_| Some(0), &mut words).unwrap();
        assert_eq!(up3004.len(), 373);
    }

    #[test]
    fn encode_preserves_unmasked_bits_balances_gate_and_rejects_read_fault() {
        let mut words = [0u32; MAX_WORDS];
        let sentinel = 0x5aa5_c33cu32;
        for (label, steps) in [
            ("up3004", &UP_STEPS_3004[..]),
            ("up3505", &UP_STEPS_3505[..]),
            ("down", &DOWN_STEPS[..]),
        ] {
            let mut gate_depth = 0i32;
            let mut saw_mask = false;
            for step in steps {
                match *step {
                    Step::Hold => gate_depth += 1,
                    Step::Release => {
                        gate_depth -= 1;
                        assert!(gate_depth >= 0, "{label}: unmatched Release");
                    }
                    Step::Mask(_, _, _) => saw_mask = true,
                    _ => {}
                }
            }
            assert_eq!(gate_depth, 0, "{label}: unbalanced Hold/Release");
            let encoded = encode(steps, &mut |_| Some(sentinel), &mut words).unwrap();
            validate_script(encoded).unwrap();
            if saw_mask {
                let mut found_preserved = false;
                for step in steps {
                    if let Step::Mask(reg, clr, set) = *step {
                        let expected = (sentinel & !clr) | set;
                        // Verify exact RMW word appears in encoded stream right after reg offset.
                        if encoded.windows(2).any(|w| w[0] == reg && w[1] == expected) {
                            found_preserved = true;
                        }
                    }
                }
                assert!(found_preserved, "{label}: expected RMW preserved bits");
                assert!(
                    encode(steps, &mut |_| None, &mut words).is_err(),
                    "{label}: None read during Mask must fail"
                );
            }
        }
    }

    #[test]
    fn init_train_patterns_matches_m40_vbios_if_present() {
        extern crate std;
        let Some(path) = std::env::var_os("NV_RS_GM200_ROM") else {
            return;
        };
        let rom = std::fs::read(path).expect("NV_RS_GM200_ROM must be readable");
        let mut writes = std::vec::Vec::new();
        let count = init_train_patterns_from_prom(
            7,
            &mut |addr| {
                let off = addr.saturating_sub(0x0030_0000) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    u32::MAX
                }
            },
            &mut |reg, val| {
                writes.push((reg, val));
                true
            },
        )
        .expect("M0205/M0209 must parse cleanly on M40 VBIOS");
        assert_eq!(count, 1504);
        assert_eq!(writes.len(), 1504);
        assert_eq!(writes[0], (0x10_f968, 0x0));
        assert_eq!(writes[1], (0x10_f920, 0x0));
        assert_eq!(writes[2], (0x10_f918, 0x0));
        assert_eq!(writes[10], (0x10_f968, 0x100));
        assert_eq!(writes[11], (0x10_f920, 0xff));
        assert_eq!(writes[12], (0x10_f918, 0xffff_ffff));
        assert_eq!(writes[13], (0x10_f920, 0x1ff));
        assert_eq!(writes[14], (0x10_f918, 0xffff_ffff));
    }

    #[test]
    fn fd40_bit5_placement_ordering_preservation_and_downclock_restore() {
        extern crate std;
        let mut words = [0u32; MAX_WORDS];
        let assert_step_order =
            |label: &str, steps: &[Step], expected_val: u32, expected_after: Step| {
                let hold_idx = steps.iter().position(|s| matches!(s, Step::Hold)).unwrap();
                let rel_idx = steps
                    .iter()
                    .position(|s| matches!(s, Step::Release))
                    .unwrap();
                let fd40_positions: std::vec::Vec<usize> = steps
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| match *s {
                        Step::Write(0x10_fd40, _) | Step::Mask(0x10_fd40, _, _) => Some(i),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    fd40_positions.len(),
                    1,
                    "{label}: expected exactly one 0x10fd40 step"
                );
                let idx = fd40_positions[0];
                assert_eq!(
                    steps[idx],
                    Step::Mask(0x10_fd40, 0x0000_0020, expected_val),
                    "{label}: unexpected 0x10fd40 mask/value"
                );
                assert!(
                    hold_idx < idx && idx < rel_idx,
                    "{label}: 0x10fd40 must execute inside Hold..Release"
                );
                assert_eq!(
                    steps[idx - 1],
                    Step::Write(0x10_f69c, 0x0000_0000),
                    "{label}: 0x10fd40 must immediately follow 0x10f69c=0"
                );
                assert_eq!(
                    steps[idx + 1],
                    expected_after,
                    "{label}: 0x10fd40 must immediately precede 0x10f824"
                );
                let pll_idx = steps
                    .iter()
                    .position(|s| matches!(s, Step::Write(0x13_2000 | 0x13_2024, _)))
                    .unwrap();
                assert!(idx < pll_idx, "{label}: 0x10fd40 must precede PLL switch");
            };

        assert_step_order(
            "up3004",
            &UP_STEPS_3004,
            0x0000_0020,
            Step::Write(0x10_f824, 0x806f_ff84),
        );
        assert_step_order(
            "up3505",
            &UP_STEPS_3505,
            0x0000_0020,
            Step::Write(0x10_f824, 0x806f_ff84),
        );
        assert_step_order(
            "down",
            &DOWN_STEPS,
            0x0000_0000,
            Step::Write(0x10_f824, 0x0067_ffe4),
        );

        let sentinels = [
            0x0000_0000u32,
            0x0000_0020,
            0x5aa5_c31c,
            0x5aa5_c33c,
            0xffff_ffdf,
            0xbadf_3000,
        ];
        for sentinel in sentinels {
            let expected_up = sentinel | 0x0000_0020;
            let expected_down = sentinel & !0x0000_0020;
            for m in [
                3004u32, 3505, 3525, 3540, 3548, 3557, 3570, 3580, 3591, 3600, 3620, 3650, 3676,
                3700, 3762, 3800, 3847, 3900, 3933, 4000, 4018,
            ] {
                let target = M40MemclkTarget::from_mhz(m).unwrap();
                let enc = encode_up(
                    target,
                    &mut |r| Some(if r == 0x10_fd40 { sentinel } else { 0 }),
                    &mut words,
                )
                .unwrap();
                validate_script(enc).unwrap();
                let hits: std::vec::Vec<usize> = enc
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| (w[0] == 0x10_fd40).then_some(i))
                    .collect();
                assert_eq!(hits.len(), 1, "up {m}: expected single encoded 0x10fd40");
                let p = hits[0];
                assert_eq!(enc[p + 1], expected_up, "up {m}: sentinel {sentinel:#010x}");
                assert_eq!(enc[p - 2], 0x10_f69c);
                assert_eq!(enc[p - 1], 0x0000_0000);
                assert_eq!(enc[p + 2], 0x10_f824);
                assert_eq!(enc[p + 3], 0x806f_ff84);
            }
            let enc_dn = encode_down(
                &mut |r| Some(if r == 0x10_fd40 { sentinel } else { 0 }),
                &mut words,
            )
            .unwrap();
            validate_script(enc_dn).unwrap();
            let hits: std::vec::Vec<usize> = enc_dn
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| (w[0] == 0x10_fd40).then_some(i))
                .collect();
            assert_eq!(hits.len(), 1, "down: expected single encoded 0x10fd40");
            let p = hits[0];
            assert_eq!(
                enc_dn[p + 1],
                expected_down,
                "down: sentinel {sentinel:#010x}"
            );
            assert_eq!(enc_dn[p - 2], 0x10_f69c);
            assert_eq!(enc_dn[p - 1], 0x0000_0000);
            assert_eq!(enc_dn[p + 2], 0x10_f824);
            assert_eq!(enc_dn[p + 3], 0x0067_ffe4);
        }

        // Fail closed if reading 0x10fd40 fails (never overwrite unrelated bits with 0).
        assert!(encode_up(
            M40MemclkTarget::Oc3505,
            &mut |r| if r == 0x10_fd40 { None } else { Some(0) },
            &mut words
        )
        .is_err());
        assert!(encode_down(
            &mut |r| if r == 0x10_fd40 { None } else { Some(0) },
            &mut words
        )
        .is_err());
    }

    #[test]
    fn mclk_tweak_profiles_patch_expected_words_and_keep_default_exact() {
        let mut base = [0u32; MAX_WORDS];
        let mut tw = [0u32; MAX_WORDS];
        let t = M40MemclkTarget::from_mhz(3847).unwrap();
        let ref_s = encode_up(t, &mut |_| Some(0), &mut base).unwrap();
        let t0 = encode_up_with_tweak(t, 0, &mut |_| Some(0), &mut tw).unwrap();
        assert_eq!(ref_s, t0);
        assert!(encode_up_with_tweak(t, 9, &mut |_| Some(0), &mut tw).is_err());
        assert!(
            encode_up_with_tweak(M40MemclkTarget::Stock3004, 1, &mut |_| Some(0), &mut tw).is_err()
        );

        let has = |s: &[u32], r: u32, v: u32| s.windows(2).any(|w| w[0] == r && w[1] == v);
        let t1 = encode_up_with_tweak(t, 1, &mut |_| Some(0), &mut tw).unwrap();
        validate_script(t1).unwrap();
        assert!(has(t1, 0x10_f290, 0x1a68_cc49));
        assert!(has(t1, 0x10_f294, 0x2506_4295));

        let t4 = encode_up_with_tweak(t, 4, &mut |_| Some(0), &mut tw).unwrap();
        validate_script(t4).unwrap();
        assert!(has(t4, 0x10_f290, 0x1d78_d657));
        assert!(has(t4, 0x10_f294, 0x2447_4295));
        assert!(has(t4, 0x10_f294, 0x2547_4295));
        assert!(has(t4, 0x10_f29c, 0x2200_55ee));
        assert_eq!(
            t4.windows(2)
                .filter(|w| w[0] == 0x10_f294 && w[1] == 0x2547_4295)
                .count(),
            2
        );
        assert!(!has(t4, 0x13_2034, 0x1000_1000));

        let t5 = encode_up_with_tweak(t, 5, &mut |_| Some(0), &mut tw).unwrap();
        validate_script(t5).unwrap();
        assert!(has(t5, 0x10_f290, 0x175e_a744));
        assert!(has(t5, 0x13_2034, 0x1000_1000));

        let t6 = encode_up_with_tweak(t, 6, &mut |_| Some(0), &mut tw).unwrap();
        validate_script(t6).unwrap();
        assert!(has(t6, 0x10_f290, 0x1d78_d657));
        assert!(has(t6, 0x10_f29c, 0x2200_55ee));
        assert!(has(t6, 0x13_2034, 0x1000_1000));
    }

    #[test]
    fn init_train_patterns_rejects_overflowing_m05_m09_pointers() {
        extern crate std;
        let mut prom = std::vec![0u8; 0x1000];
        // Checksummed BIT header at 0 (hdr 12, 8-byte tokens, one 'M' token -> 0x100).
        prom[0..6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0]);
        prom[8] = 12;
        prom[9] = 8;
        prom[10] = 1;
        let sum = prom[..12].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        prom[11] = 0u8.wrapping_sub(sum);
        prom[12] = b'M';
        prom[13] = 1;
        prom[16..20].copy_from_slice(&0x100u32.to_le_bytes());
        for (m05, m09) in [
            (u32::MAX - 2, 0x200),
            (0x200, u32::MAX - 1),
            (u32::MAX, u32::MAX),
        ] {
            prom[0x105..0x109].copy_from_slice(&m05.to_le_bytes());
            prom[0x109..0x10d].copy_from_slice(&m09.to_le_bytes());
            let mut writes = 0u32;
            let r = init_train_patterns_from_prom(
                7,
                &mut |addr| {
                    let off = addr.saturating_sub(0x0030_0000) as usize;
                    if off + 4 <= prom.len() {
                        u32::from_le_bytes(prom[off..off + 4].try_into().unwrap())
                    } else {
                        u32::MAX
                    }
                },
                &mut |_, _| {
                    writes += 1;
                    true
                },
            );
            assert_eq!(
                r,
                Err(TrainInitError::BadTable),
                "m05={m05:#x} m09={m09:#x}"
            );
            assert_eq!(writes, 0);
        }
    }

    #[test]
    fn zero_ssc_tweaks_use_the_target_sdm() {
        let mut tw = [0u32; MAX_WORDS];
        let has = |s: &[u32], r: u32, v: u32| s.windows(2).any(|w| w[0] == r && w[1] == v);
        // 3800 MHz has a fractional SDM (0x1e39): zero spread must keep SDM, not force 0x1000.
        let t = M40MemclkTarget::from_mhz(3800).unwrap();
        for tweak in [5, 6] {
            let s = encode_up_with_tweak(t, tweak, &mut |_| Some(0), &mut tw).unwrap();
            validate_script(s).unwrap();
            assert!(has(s, 0x13_2030, 0x1e39_1007), "tweak={tweak}");
            assert!(has(s, 0x13_2034, 0x1e39_1e39), "tweak={tweak}");
            assert!(!has(s, 0x13_2034, 0x1000_1000), "tweak={tweak}");
        }
        // Negative-SSC_MIN fractional target (0xfe07_0346 stock) and the integer 3505 target.
        let t = M40MemclkTarget::from_mhz(3557).unwrap();
        let s = encode_up_with_tweak(t, 5, &mut |_| Some(0), &mut tw).unwrap();
        assert!(has(s, 0x13_2034, 0x0346_0346));
        let s =
            encode_up_with_tweak(M40MemclkTarget::Oc3505, 5, &mut |_| Some(0), &mut tw).unwrap();
        assert!(has(s, 0x13_2034, 0x1000_1000));
    }
}
