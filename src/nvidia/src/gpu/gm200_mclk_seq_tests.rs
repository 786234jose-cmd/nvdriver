use super::*;

extern crate std;
use std::{vec, vec::Vec};

const REFPLL_MARK: u32 = 0xffff_0001;
const DRAMPLL_MARK: u32 = 0xffff_0002;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Write(u32, u32),
    Poll(u32, u32, u32, u32),
    DelayAltUs(u32),
}

struct Trace(Vec<Op>);

impl Trace {
    fn new() -> Self {
        Self(vec![])
    }
}

impl ScriptSink for Trace {
    fn write(&mut self, reg: u32, value: u32) {
        self.0.push(Op::Write(reg, value));
    }

    fn poll(&mut self, reg: u32, mask: u32, expected: u32, timeout_us: u32) {
        self.0.push(Op::Poll(reg, mask, expected, timeout_us));
    }

    fn delay_alt_us(&mut self, us: u32) {
        self.0.push(Op::DelayAltUs(us));
    }
}

#[test]
fn bypass_mux_matches_recorded_m40_transition_bit_for_bit() {
    // Replays the recorded M40 transition from 0x1112 (mode 2 -> mode 1),
    // matching `m40_memclk_script_tests::RECORDED[28..29, 40..41, 44..45]`.
    let mut trace = Trace::new();
    let mut mux = 0x1112;
    let ctx = BypassMuxCtx {
        from_mode: 2,
        to_mode: 1,
        skip_refpll: false,
        skip_drampll: false,
        use_refpll_for_off: true,
        idle_pll_val: 0,
    };
    assert_eq!(
        bypass_mux_pre(
            ctx,
            &mut mux,
            &mut trace,
            |s| s.write(REFPLL_MARK, 0),
            |_s| panic!("DRAMPLL must not be called for to_mode == 1"),
        ),
        Some(())
    );
    assert_eq!(mux, 0x1_1110);
    bypass_mux_post(1, &mut mux, &mut trace);
    assert_eq!(mux, 0x1111);

    assert_eq!(
        trace.0,
        vec![
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1110),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1100),
            Op::Write(REFPLL_MARK, 0),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_1100),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_1110),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_1111),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1111),
        ]
    );
}

#[test]
fn bypass_mux_mode2_calls_refpll_then_drampll_and_clears_bit_16() {
    let mut trace = Trace::new();
    let mut mux = 0x1_0101;
    let ctx = BypassMuxCtx {
        from_mode: 1,
        to_mode: 2,
        skip_refpll: false,
        skip_drampll: false,
        use_refpll_for_off: false,
        idle_pll_val: 0,
    };
    assert_eq!(
        bypass_mux_pre(
            ctx,
            &mut mux,
            &mut trace,
            |s| s.write(REFPLL_MARK, 0),
            |s| s.write(DRAMPLL_MARK, 0),
        ),
        Some(())
    );
    // `r15` is masked with `0xfffe_ffec` in place (`_nv012779rm+02b7`), so bits `0x10013` stay clear.
    assert_eq!(mux, 0x1110);
    bypass_mux_post(2, &mut mux, &mut trace);
    assert_eq!(mux, 0x0012);

    assert_eq!(
        trace.0,
        vec![
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0111),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0110),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0100),
            Op::Write(REFPLL_MARK, 0),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x100),
            Op::Write(DRAMPLL_MARK, 0),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1100),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1110),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1112),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x0012),
        ]
    );
}

#[test]
fn bypass_mux_pre_rejects_unknown_to_mode() {
    let mut trace = Trace::new();
    let mut mux = 0x1_0101;
    let ctx = BypassMuxCtx {
        from_mode: 1,
        to_mode: 3,
        skip_refpll: false,
        skip_drampll: false,
        use_refpll_for_off: false,
        idle_pll_val: 0,
    };
    assert_eq!(
        bypass_mux_pre(
            ctx,
            &mut mux,
            &mut trace,
            |_| panic!("refpll must not run"),
            |_| panic!("drampll must not run"),
        ),
        None
    );
    assert_eq!(mux, 0x1_0101);
    assert!(trace.0.is_empty());
}

#[test]
fn bypass_mux_mode0_disables_selected_idle_pll_only_when_enabled() {
    let mut trace = Trace::new();
    let mut mux = 0x0;
    let ctx = BypassMuxCtx {
        from_mode: 1,
        to_mode: 0,
        skip_refpll: true,
        skip_drampll: true,
        use_refpll_for_off: true,
        idle_pll_val: 0x2003_0001,
    };
    assert_eq!(
        bypass_mux_pre(
            ctx,
            &mut mux,
            &mut trace,
            |_| panic!("must not call REFPLL for to_mode == 0"),
            |_| panic!("must not call DRAMPLL for to_mode == 0"),
        ),
        Some(())
    );
    assert_eq!(
        trace.0[0..3],
        [
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0010),
            Op::Write(reg::REFPLL_CFG, 0x2003_0000),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0110),
        ]
    );
    bypass_mux_post(0, &mut mux, &mut trace);
    assert_eq!(mux, 0x1_0100);
    assert_eq!(
        trace.0[3..],
        [
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0100),
            Op::Write(reg::MCLK_BYPASS_MUX, 0x1_0100),
        ]
    );
}

#[test]
fn refpll_matches_recorded_order_and_skips_unchanged_shadow_writes() {
    // Replays values from `RECORDED[31..39]` so any ordering/mask regression fails.
    let regs = RefPllRegs {
        cfg_20: 0x2003_0000,
        coeff_24: 0x0,
        cfg2_28: 0xf000_0000,
        ssd0_2c: 0x0,
        ssd1_30: 0x0,
        ssd2_34: 0x0,
        ready_90: 0x1_0000,
    };
    let cfg = RefPllConfig {
        m: 0x01,
        n: 0x1d,
        p: 0x02,
        sdm_on: false,
        sdm_bit9: false,
        clk_7ec: false,
        ssd1_hi: 0x1000,
        ssd1_mid: 0x0,
        ssd1_lo: 0x003,
        ssd2_hi: 0x0b34,
        ssd2_lo: 0x1000,
        src_mux_val: 0x0,
        pre_div_val: 0x0,
        lock_timeout_ns: 64_000,
    };
    let mut trace = Trace::new();
    assert_eq!(program_refpll(regs, &cfg, &mut trace), Some(()));
    assert_eq!(
        trace.0,
        vec![
            Op::Write(reg::MCLK_SRC_MUX, 0x0),
            Op::Write(reg::REFPLL_SSD1, 0x1000_0003),
            Op::Write(reg::REFPLL_SSD2, 0x0b34_1000),
            Op::Write(reg::REFPLL_COEFF, 0x0002_1d01),
            Op::Write(reg::REFPLL_CFG2, 0xf008_0000),
            Op::Write(reg::REFPLL_CFG, 0x2003_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x2_0000, 0x2_0000, 64),
            Op::Write(reg::REFPLL_CFG2, 0xf000_0000),
        ]
    );
}

#[test]
fn refpll_rejects_zero_mnp_and_handles_sdm_bit9_timing() {
    let regs = RefPllRegs {
        cfg_20: 0x2003_0001,
        coeff_24: 0x0002_1d01,
        cfg2_28: 0xf000_0000,
        ssd0_2c: 0x0,
        ssd1_30: 0x0,
        ssd2_34: 0x0,
        ready_90: 0x1_0000,
    };
    let mut cfg = RefPllConfig {
        m: 0,
        n: 0x1d,
        p: 2,
        sdm_on: true,
        sdm_bit9: true,
        clk_7ec: true,
        ssd1_hi: 0,
        ssd1_mid: 0,
        ssd1_lo: 0,
        ssd2_hi: 0,
        ssd2_lo: 0,
        src_mux_val: 0,
        pre_div_val: 0x12,
        lock_timeout_ns: 50_000,
    };
    let mut trace = Trace::new();
    for (m, n, p) in [
        (0, 0x1d, 2),
        (1, 0, 2),
        (1, 0x1d, 0),
        (0x100, 0x1d, 2),
        (1, 0x100, 2),
        (1, 0x1d, 0x40),
    ] {
        cfg.m = m;
        cfg.n = n;
        cfg.p = p;
        assert_eq!(
            program_refpll(regs, &cfg, &mut trace),
            None,
            "refpll must reject m={m:#x} n={n:#x} p={p:#x}"
        );
        assert!(trace.0.is_empty());
    }

    // Boundary maxima (0xff, 0xff, 0x3f) are accepted.
    cfg.m = 0xff;
    cfg.n = 0xff;
    cfg.p = 0x3f;
    assert_eq!(program_refpll(regs, &cfg, &mut trace), Some(()));
    assert!(trace.0.contains(&Op::Write(reg::REFPLL_COEFF, 0x003f_ffff)));
    trace.0.clear();

    // With clk_7ec == true and sdm_bit9 == true, bit 9 is applied AFTER lock poll.
    cfg.m = 1;
    cfg.n = 0x1d;
    cfg.p = 2;
    assert_eq!(program_refpll(regs, &cfg, &mut trace), Some(()));
    assert_eq!(
        trace.0,
        vec![
            Op::Write(reg::REFPLL_CFG, 0x2003_0000),
            Op::Write(reg::MCLK_SRC_MUX, 0x0),
            Op::Write(reg::MCLK_PRE_DIV, 0x12),
            Op::Write(reg::REFPLL_SSD0, 0x100),
            Op::Write(reg::REFPLL_CFG2, 0xf008_0000),
            Op::Write(reg::REFPLL_CFG, 0x2003_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x2_0000, 0x2_0000, 50),
            Op::Write(reg::REFPLL_SSD0, 0x300),
            Op::Write(reg::REFPLL_CFG2, 0xf000_0000),
        ]
    );
}

#[test]
fn drampll_pulses_bit1_when_bit16_clear_and_encodes_p2_bit28() {
    let mut trace = Trace::new();
    let cfg = DramPllConfig {
        m: 2,
        n: 0x34,
        p: 2,
        lock_timeout_ns: 100_000,
    };
    assert_eq!(
        program_drampll(0x0802_0001, 0x403f_1111, &cfg, &mut trace),
        Some(())
    );
    assert_eq!(
        trace.0,
        vec![
            Op::Write(reg::DRAMPLL_CFG, 0x8802_0003),
            Op::Write(reg::DRAMPLL_CFG, 0x8802_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x1, 0x1, 100),
            Op::Write(reg::DRAMPLL_CFG, 0x8802_0000),
            Op::Write(reg::DRAMPLL_COEFF, 0x5001_3402),
            Op::Write(reg::DRAMPLL_CFG, 0x8802_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x2, 0x2, 100),
        ]
    );

    // P != 2 clears bit 28 (`0x1000_0000`).
    let mut trace2 = Trace::new();
    let cfg_p1 = DramPllConfig { p: 1, ..cfg };
    assert_eq!(
        program_drampll(0x8803_0001, 0x5001_3402, &cfg_p1, &mut trace2),
        Some(())
    );
    assert_eq!(
        trace2.0,
        vec![
            Op::Write(reg::DRAMPLL_CFG, 0x8803_0000),
            Op::Write(reg::DRAMPLL_COEFF, 0x4001_3402),
            Op::Write(reg::DRAMPLL_CFG, 0x8803_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x2, 0x2, 100),
        ]
    );
}

#[test]
fn drampll_rejects_zero_and_out_of_range_mnp() {
    let mut trace = Trace::new();
    for (m, n, p) in [
        (0, 0x34, 2),
        (2, 0, 2),
        (2, 0x34, 0),
        (0x100, 0x34, 2),
        (2, 0x100, 2),
        (2, 0x34, 3),
    ] {
        let cfg = DramPllConfig {
            m,
            n,
            p,
            lock_timeout_ns: 100_000,
        };
        assert_eq!(
            program_drampll(0x8803_0001, 0x5001_3402, &cfg, &mut trace),
            None,
            "drampll must reject m={m:#x} n={n:#x} p={p:#x}"
        );
        assert!(trace.0.is_empty());
    }
    let max_cfg = DramPllConfig {
        m: 0xff,
        n: 0xff,
        p: 2,
        lock_timeout_ns: 100_000,
    };
    assert_eq!(
        program_drampll(0x8803_0001, 0x5001_3402, &max_cfg, &mut trace),
        Some(())
    );
    assert!(trace
        .0
        .contains(&Op::Write(reg::DRAMPLL_COEFF, 0x5001_ffff)));
}

#[test]
fn pll_lock_poll_clears_bit4_and_selects_expected_ready_bit() {
    let mut trace = Trace::new();
    let mut cfg = 0x8000_0011;
    emit_pll_lock_poll(
        0x13_7000, &mut cfg, 0x13_7000, 0x13_7020, 64_999, &mut trace,
    );
    assert_eq!(cfg, 0x8000_0001);
    assert_eq!(
        trace.0,
        vec![
            Op::Write(0x13_7000, 0x8000_0001),
            Op::Poll(reg::MCLK_PLL_READY, 0x2, 0x2, 64),
        ]
    );

    let mut trace2 = Trace::new();
    let mut other = 0x1;
    emit_pll_lock_poll(
        0x13_70a0,
        &mut other,
        0x13_7000,
        0x13_7020,
        32_000,
        &mut trace2,
    );
    assert_eq!(trace2.0, vec![Op::Poll(0x13_70a0, 0x2_0000, 0x2_0000, 32)]);
}

#[test]
fn link_training_polls_active_fbpas_with_mode_dependent_mask() {
    // 6 active partitions (bits 0..=5) match `RECORDED[89..94]`.
    let mut trace = Trace::new();
    poll_link_training(0x3f, 2, LINK_TRAIN_TIMEOUT_US, &mut trace);
    assert_eq!(
        trace.0,
        vec![
            Op::Poll(0x11_0974, 0xf, 0, 500),
            Op::Poll(0x11_1974, 0xf, 0, 500),
            Op::Poll(0x11_2974, 0xf, 0, 500),
            Op::Poll(0x11_3974, 0xf, 0, 500),
            Op::Poll(0x11_4974, 0xf, 0, 500),
            Op::Poll(0x11_5974, 0xf, 0, 500),
        ]
    );

    // Sparse mask and dram_mode == 1 switches mask to 0xc (`_nv044272rm+0078..+00b0`).
    let mut trace2 = Trace::new();
    poll_link_training(0x05, 1, 250, &mut trace2);
    assert_eq!(
        trace2.0,
        vec![
            Op::Poll(0x11_0974, 0xc, 0, 250),
            Op::Poll(0x11_2974, 0xc, 0, 250),
        ]
    );
}

#[test]
fn fb_reconfig_pulse_matches_recorded_sequence() {
    // Replays `RECORDED[81..84]`.
    let mut shadow = 0x03cf_9000;
    let mut trace = Trace::new();
    fb_reconfig_pulse(&mut shadow, &mut trace);
    assert_eq!(shadow, 0x03cf_9000);
    assert_eq!(
        trace.0,
        vec![
            Op::Write(0x10_f200, 0x83cf_9000),
            Op::Write(0x10_f318, 0x1),
            Op::Write(0x10_f200, 0x03cf_9000),
            Op::DelayAltUs(1),
        ]
    );
}
