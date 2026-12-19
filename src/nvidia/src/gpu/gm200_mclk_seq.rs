//! Pure host-side builders for the verified GM200 memory clock switch helper sequences from
//! stock 580.196.07 `nv-kernel.o_binary` (documented in `docs/m40-mclk-builder.md`).
//!
//! This module is `no_std`, touches no hardware, and is not wired into any live driver path.
//! Every register address, mask, value, and wait comes directly from the 580.196.07 disassembly
//! cited on each item.

/// Sequencer emission sink matching the OBJSEQ script builders (`_nv056278rm`, `_nv056269rm`,
/// `_nv056275rm`).
pub trait ScriptSink {
    /// `WR32(reg, value)` (`_nv056278rm`).
    fn write(&mut self, reg: u32, value: u32);
    /// Poll until `RD32(reg) & mask == expected`, up to `timeout_us` microseconds (`_nv056269rm`).
    fn poll(&mut self, reg: u32, mask: u32, expected: u32, timeout_us: u32);
    /// Delay via opcode `0x2e` (`DELAY_ALT`), in microseconds (`_nv056275rm`).
    fn delay_alt_us(&mut self, us: u32);
}

/// Broadcast FB register address from `_nv045589rm` (`fb+0x6d0`) mode 0.
pub const fn fb_bcast(offset: u32) -> u32 {
    0x10_f000 + (offset & 0xfff)
}

/// Unicast FBPA register address from `_nv045589rm` (`fb+0x6d0`) mode 1.
///
/// Caller must pass `fbpa < 16` (matching [`poll_link_training`]). Like stock `_nv045589rm`,
/// this computes `(0x110 + fbpa) * 0x1000 + (offset & 0xfff)` without runtime clamping.
pub const fn fb_unicast(fbpa: u32, offset: u32) -> u32 {
    (0x110 + fbpa) * 0x1000 + (offset & 0xfff)
}

/// Memory clock PLL / mux register addresses (stock disassembly).
pub mod reg {
    /// DRAMPLL control (`_nv020832rm` / `_nv020670rm` / `_nv012779rm`).
    pub const DRAMPLL_CFG: u32 = 0x13_2000;
    /// DRAMPLL coefficients (`_nv020832rm`).
    pub const DRAMPLL_COEFF: u32 = 0x13_2004;
    /// REFPLL control (`_nv020855rm` / `_nv020670rm` / `_nv012779rm`).
    pub const REFPLL_CFG: u32 = 0x13_2020;
    /// REFPLL coefficients (`_nv020855rm`).
    pub const REFPLL_COEFF: u32 = 0x13_2024;
    /// REFPLL misc control (`_nv020855rm` / `_nv021104rm`).
    pub const REFPLL_CFG2: u32 = 0x13_2028;
    /// REFPLL SDM/spread control (`_nv020855rm`).
    pub const REFPLL_SSD0: u32 = 0x13_202c;
    /// REFPLL SSD1 (`_nv020855rm`).
    pub const REFPLL_SSD1: u32 = 0x13_2030;
    /// REFPLL SSD2 (`_nv020855rm`).
    pub const REFPLL_SSD2: u32 = 0x13_2034;
    /// REFPLL/DRAMPLL source mux register returned by `_nv020092rm` for domains `1` and `0xe`.
    pub const MCLK_SRC_MUX: u32 = 0x13_7320;
    /// Pre-divider register passed to `_nv020090rm` from `_nv020855rm`.
    pub const MCLK_PRE_DIV: u32 = 0x13_7330;
    /// PLL lock / ready status (`_nv020670rm`, `_nv020680rm`, `_nv020855rm`).
    pub const MCLK_PLL_READY: u32 = 0x13_7390;
    /// Bypass mux register (`_nv012779rm`, `_nv012780rm`).
    pub const MCLK_BYPASS_MUX: u32 = 0x13_73f4;
    /// Broadcast FB `0x200` (`_nv044704rm`).
    pub const FB_200: u32 = super::fb_bcast(0x200);
    /// Broadcast FB `0x318` (`_nv044704rm`).
    pub const FB_318: u32 = super::fb_bcast(0x318);
    /// FBPA link-training status register offset (`_nv044272rm`).
    pub const FBPA_TRAIN_STATUS_OFF: u32 = 0x974;
}

/// Default link-training poll timeout in microseconds (`_nv044275rm+01a7`, `+0453`, `+0852`: `0x1f4`).
pub const LINK_TRAIN_TIMEOUT_US: u32 = 500;

/// Inputs to [`program_refpll`] (`_nv020855rm`, `0x226710`, domain `0xe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefPllConfig {
    /// Target `cfg+0x3c` (M).
    pub m: u32,
    /// Target `cfg+0x40` (N).
    pub n: u32,
    /// Target `cfg+0x44` (P).
    pub p: u32,
    /// Byte `cfg+0x4c` (fractional SDM enable).
    pub sdm_on: bool,
    /// Byte `cfg+0x4d` (controls `0x13202c` bit 9).
    pub sdm_bit9: bool,
    /// `clk+0x7ec` flag.
    pub clk_7ec: bool,
    /// `cfg+0x50` (packed into `0x132030` bits `[31:16]`).
    pub ssd1_hi: u32,
    /// `cfg+0x60` (packed into `0x132030` bits `[15:12]`).
    pub ssd1_mid: u32,
    /// `cfg+0x5c` (packed into `0x132030` bits `[11:0]`).
    pub ssd1_lo: u32,
    /// `cfg+0x54` (packed into `0x132034` bits `[31:16]`).
    pub ssd2_hi: u32,
    /// `cfg+0x58` (packed into `0x132034` bits `[15:0]`).
    pub ssd2_lo: u32,
    /// Value returned by `_nv020092rm` for `0x137320` (`MCLK_SRC_MUX`).
    pub src_mux_val: u32,
    /// Value returned by `_nv020090rm` for `0x137330` (`MCLK_PRE_DIV`); written only if non-zero.
    pub pre_div_val: u32,
    /// `[clk+0x1300]` timeout in nanoseconds (divided by 1000 in `_nv020670rm`).
    pub lock_timeout_ns: u32,
}

/// Snapshot of REFPLL registers read before [`program_refpll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefPllRegs {
    pub cfg_20: u32,
    pub coeff_24: u32,
    pub cfg2_28: u32,
    pub ssd0_2c: u32,
    pub ssd1_30: u32,
    pub ssd2_34: u32,
    /// Value of `0x137390` (`MCLK_PLL_READY`) when checking bit `0x10000`.
    ///
    /// Intentionally unused during script-only emission: stock checks this before emitting the
    /// CPU-side bit-1 pulse (`_nv020855rm+0102..+0160`), which is outside `sink`.
    pub ready_90: u32,
}

/// Inputs to [`program_drampll`] (`_nv020832rm`, `0x226e10`, domain `1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DramPllConfig {
    /// Target `cfg+0x3c` (M).
    pub m: u32,
    /// Target `cfg+0x40` (N).
    pub n: u32,
    /// Target `cfg+0x44` (P; `P == 2` sets bit 28 on `0x132004`).
    pub p: u32,
    /// `[clk+0x1300]` timeout in nanoseconds (divided by 1000 in `_nv020670rm` / `_nv020680rm`).
    pub lock_timeout_ns: u32,
}

/// Resolved poll parameters from `_nv020670rm` (`0x225e30`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PllPollSpec {
    pub poll_reg: u32,
    pub mask: u32,
    pub expected: u32,
    pub timeout_us: u32,
}

/// Computes the lock-poll target used by `_nv020670rm` (`0x225e30`).
///
/// `fb_e00` / `fb_e20` are the runtime values returned by `fb+0x6d0(0, 0, 0xe00)` and `0xe20`.
/// Source: stock disassembly `_nv020670rm+003c..+012c`.
pub const fn pll_poll_spec(
    target_reg: u32,
    fb_e00: u32,
    fb_e20: u32,
    timeout_ns: u32,
) -> PllPollSpec {
    // Stock truncates via unsigned multiply-shift (`imulq $0x10624dd3; shrq $0x26`,
    // i.e. exact `timeout_ns / 1000`) at `_nv020670rm+00fe..+0105`.
    let timeout_us = timeout_ns / 1000;
    if target_reg == reg::DRAMPLL_CFG || target_reg == fb_e00 {
        PllPollSpec {
            poll_reg: reg::MCLK_PLL_READY,
            mask: 0x2,
            expected: 0x2,
            timeout_us,
        }
    } else if target_reg == reg::REFPLL_CFG || target_reg == fb_e20 {
        PllPollSpec {
            poll_reg: reg::MCLK_PLL_READY,
            mask: 0x2_0000,
            expected: 0x2_0000,
            timeout_us,
        }
    } else {
        PllPollSpec {
            poll_reg: target_reg,
            mask: 0x2_0000,
            expected: 0x2_0000,
            timeout_us,
        }
    }
}

/// Emits the lock poll for `target_reg` as `_nv020670rm` (`0x225e30`) does, clearing bit 4 (`0x10`)
/// on `cfg` and writing `target_reg` first when bit 4 is set.
pub fn emit_pll_lock_poll(
    target_reg: u32,
    cfg: &mut u32,
    fb_e00: u32,
    fb_e20: u32,
    timeout_ns: u32,
    sink: &mut dyn ScriptSink,
) {
    let spec = pll_poll_spec(target_reg, fb_e00, fb_e20, timeout_ns);
    // Stock disassembly: `_nv020670rm+00af..+00cc` clears bit 4 before polling.
    if *cfg & 0x10 != 0 {
        *cfg &= !0x10;
        sink.write(target_reg, *cfg);
    }
    sink.poll(spec.poll_reg, spec.mask, spec.expected, spec.timeout_us);
}

/// Emits REFPLL (`0x132020`) programming steps matching `_nv020855rm` (`0x226710`, script mode)
/// plus the trailing `clk+0x300` (`_nv021104rm`, `0x222760`) clear of `0x132028` bits `[19:18]`.
///
/// Returns `None` when `m`/`n` are outside `1..=0xff` or `p` is outside `1..=0x3f`. Stock checks
/// only `!= 0` (`_nv020855rm+0051..+03e6`, status `0x1f`) before masking `m & 0xff`, `n & 0xff`,
/// and `(p << 16) & 0x003f_0000` (`+0274..+0298`), so out-of-range inputs are rejected here instead
/// of silently wrapping to zero.
/// Note: when `cfg_20 & 2 == 0 && ready_90 & 0x10000 == 0`, stock pulses bit 1 via direct MMIO
/// (`_nv053918rm`) and waits via CPU helper `clk+0x5f8` (`_nv020682rm`) before writing the script;
/// that CPU-side pulse is not emitted into `sink`.
pub fn program_refpll(
    regs: RefPllRegs,
    cfg: &RefPllConfig,
    sink: &mut dyn ScriptSink,
) -> Option<()> {
    if !(1..=0xff).contains(&cfg.m) || !(1..=0xff).contains(&cfg.n) || !(1..=0x3f).contains(&cfg.p)
    {
        return None;
    }

    // Stock disassembly: `_nv020855rm+0102..+0110` clears bits 0 and 2 on `0x132020`.
    let mut r20 = regs.cfg_20 & !0x5;
    // Stock disassembly: `_nv020855rm+0180..+019d` writes `0x132020` only when changed.
    if r20 != regs.cfg_20 {
        sink.write(reg::REFPLL_CFG, r20);
    }
    // Stock disassembly: `_nv020855rm+01bf..+01d0` writes `_nv020092rm` source mux (`0x137320`).
    sink.write(reg::MCLK_SRC_MUX, cfg.src_mux_val);
    // Stock disassembly: `_nv020855rm+01f7..+0203`, `+0548..+0555`: write `0x137330` if non-zero.
    if cfg.pre_div_val != 0 {
        sink.write(reg::MCLK_PRE_DIV, cfg.pre_div_val);
    }

    // Stock disassembly: `_nv020855rm+020f..+0219`: set bit 19, clear bit 18 on `0x132028`.
    let r28 = (regs.cfg2_28 & 0xfff3_ffff) | 0x0008_0000;
    // Stock disassembly: `_nv020855rm+021c..+0246`, `+0560..+0566`.
    let mut r2c = regs.ssd0_2c & !0x100;
    if cfg.sdm_on {
        r2c = regs.ssd0_2c | 0x100;
    }
    if !cfg.clk_7ec && cfg.sdm_bit9 {
        r2c |= 0x200;
    } else {
        r2c &= !0x200;
    }
    // Stock disassembly: `_nv020855rm+0249..+0298`.
    let r30 = (cfg.ssd1_hi << 16) | ((cfg.ssd1_mid << 12) & 0xffff) | (cfg.ssd1_lo & 0xfff);
    let r34 = (cfg.ssd2_hi << 16) | (cfg.ssd2_lo & 0xffff);
    let r24 = ((cfg.p << 16) & 0x003f_0000) | ((cfg.n << 8) & 0xff00) | (cfg.m & 0xff);

    // Stock disassembly: `_nv020855rm+02a4..+02f0` emits changed regs in order 30, 34, 24, 2c,
    // then unconditionally writes 28 and (20 | 1).
    if regs.ssd1_30 != r30 {
        sink.write(reg::REFPLL_SSD1, r30);
    }
    if regs.ssd2_34 != r34 {
        sink.write(reg::REFPLL_SSD2, r34);
    }
    if regs.coeff_24 != r24 {
        sink.write(reg::REFPLL_COEFF, r24);
    }
    if regs.ssd0_2c != r2c {
        sink.write(reg::REFPLL_SSD0, r2c);
    }
    sink.write(reg::REFPLL_CFG2, r28);
    r20 |= 1;
    sink.write(reg::REFPLL_CFG, r20);

    // Stock disassembly: `_nv020855rm+0307` -> `_nv020670rm(0x132020)`.
    emit_pll_lock_poll(reg::REFPLL_CFG, &mut r20, 0, 0, cfg.lock_timeout_ns, sink);

    // Stock disassembly: `_nv020855rm+0318..+0345`.
    if cfg.clk_7ec && cfg.sdm_bit9 {
        sink.write(reg::REFPLL_SSD0, r2c | 0x200);
    }
    // Stock disassembly: `_nv020855rm+037d` -> `_nv021104rm` (`0x222760+000a..+0020`).
    sink.write(reg::REFPLL_CFG2, r28 & 0xfff3_ffff);
    Some(())
}

/// Emits DRAMPLL (`0x132000`) programming steps matching `_nv020832rm` (`0x226e10`, script mode).
///
/// Returns `None` when `m`/`n` are outside `1..=0xff` or `p` is outside `1..=2`. Stock checks
/// only `!= 0` (`_nv020832rm+0046..+0226`, status `0x1f`) before masking `m & 0xff`, `n & 0xff`
/// and testing `p == 2` for bit 28 (`+013b..+0174`); out-of-range inputs are rejected here so
/// `m`/`n` cannot silently wrap to zero and `p` stays within GM200 DRAMPLL's supported range.
pub fn program_drampll(
    cfg_00: u32,
    coeff_04: u32,
    cfg: &DramPllConfig,
    sink: &mut dyn ScriptSink,
) -> Option<()> {
    if !(1..=0xff).contains(&cfg.m) || !(1..=0xff).contains(&cfg.n) || !(1..=2).contains(&cfg.p) {
        return None;
    }

    // Stock disassembly: `_nv020832rm+00a3..+00ae`: set bit 31 if sign bit clear.
    let mut r00 = cfg_00 | 0x8000_0000;
    // Stock disassembly: `_nv020832rm+00b2..+0117`: if bit 16 clear, pulse bit 1 and poll bypass
    // ready via `clk+0x600` (`_nv020680rm`: `0x137390` mask 1 == 1).
    if r00 & 0x1_0000 == 0 {
        r00 |= 0x2;
        sink.write(reg::DRAMPLL_CFG, r00);
        r00 &= !0x2;
        sink.write(reg::DRAMPLL_CFG, r00);
        // Stock truncates via `imulq $0x10624dd3; shrq $0x26` (`timeout_ns / 1000`) at
        // `_nv020680rm+00aa..+00b1`.
        sink.poll(reg::MCLK_PLL_READY, 0x1, 0x1, cfg.lock_timeout_ns / 1000);
    }

    // Stock disassembly: `_nv020832rm+011f..+0136`: clear bit 0 (disable).
    r00 &= !0x1;
    sink.write(reg::DRAMPLL_CFG, r00);

    // Stock disassembly: `_nv020832rm+013b..+0174`: low 16 bits = `(N << 8) | M`;
    // `P == 2` sets bit 28 (`0x1001_0000`), otherwise clears bit 28 (`0x0001_0000`).
    let low = ((cfg.n & 0xff) << 8) | (cfg.m & 0xff);
    let new_04 = if cfg.p == 2 {
        (coeff_04 & 0xffc0_0000) | 0x1001_0000 | low
    } else {
        (coeff_04 & 0xefc0_0000) | 0x0001_0000 | low
    };
    if new_04 != coeff_04 {
        sink.write(reg::DRAMPLL_COEFF, new_04);
    }

    // Stock disassembly: `_nv020832rm+018d..+01b6`: enable PLL (bit 0) and poll lock (bit 1).
    r00 |= 0x1;
    sink.write(reg::DRAMPLL_CFG, r00);
    emit_pll_lock_poll(reg::DRAMPLL_CFG, &mut r00, 0, 0, cfg.lock_timeout_ns, sink);
    Some(())
}

/// Inputs to [`bypass_mux_pre`] (`_nv012779rm`, `0x220900`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BypassMuxCtx {
    pub from_mode: u32,
    pub to_mode: u32,
    pub skip_refpll: bool,
    pub skip_drampll: bool,
    /// For `to_mode == 0`, selects `0x132020` (REFPLL) when true, else `0x132000` (DRAMPLL).
    pub use_refpll_for_off: bool,
    /// Current value of the idle PLL register checked when `to_mode == 0`.
    pub idle_pll_val: u32,
}

/// Emits pre-switch bypass mux transitions on `0x1373f4` matching `_nv012779rm` (`0x220900`),
/// invoking the caller's REFPLL / DRAMPLL hooks at the exact points stock calls `clk+0x2f8` /
/// `clk+0x2a0`.
///
/// Returns `None` without touching `mux` or `sink` if `ctx.to_mode > 2`.
pub fn bypass_mux_pre<FRef, FDram>(
    ctx: BypassMuxCtx,
    mux: &mut u32,
    sink: &mut dyn ScriptSink,
    mut refpll: FRef,
    mut drampll: FDram,
) -> Option<()>
where
    FRef: FnMut(&mut dyn ScriptSink),
    FDram: FnMut(&mut dyn ScriptSink),
{
    if ctx.to_mode > 2 {
        return None;
    }
    let orig = *mux;
    let mut r15 = orig;
    let mut eax = orig;

    // Stock disassembly: `_nv012779rm+005d..+0069`, `+0210`, `+0260..+0283`.
    if ctx.from_mode == 1 {
        r15 |= 0x1_0000;
    } else if ctx.from_mode == 2 {
        r15 |= 0x1100;
        if eax != r15 {
            sink.write(reg::MCLK_BYPASS_MUX, r15);
            eax = r15;
        }
    }

    // Stock disassembly: `_nv012779rm+006f..+00a3`.
    let edx = r15 | 0x10;
    if edx != eax {
        sink.write(reg::MCLK_BYPASS_MUX, edx);
    }
    let mut ebx = (r15 & !0x3) | 0x10;
    if edx != ebx {
        sink.write(reg::MCLK_BYPASS_MUX, ebx);
    }

    let r12: u32;
    if ctx.to_mode == 0 {
        // Stock disassembly: `_nv012779rm+0158..+01c6`, `+0338..+0382`.
        let pll_reg = if ctx.use_refpll_for_off {
            reg::REFPLL_CFG
        } else {
            reg::DRAMPLL_CFG
        };
        if ctx.idle_pll_val & 0x1 != 0 {
            sink.write(pll_reg, ctx.idle_pll_val & !0x1);
        }
        r12 = ebx | 0x1_0100;
    } else if ctx.to_mode == 2 {
        // Stock disassembly: `_nv012779rm+00b3..+00cc`, `+0290..+032d`.
        ebx = r15 & !0x13;
        sink.write(reg::MCLK_BYPASS_MUX, ebx);
        if !ctx.skip_refpll {
            refpll(sink);
        }
        // Stock disassembly: `_nv012779rm+02b7` (`andl $0xfffeffec, %r15d`) updates `r15` in place,
        // and `+0320..+032d` sets `ebx = r15` and `r12 = r15 | 0x1100`.
        r15 &= 0xfffe_ffec;
        if ebx != r15 {
            sink.write(reg::MCLK_BYPASS_MUX, r15);
        }
        if !ctx.skip_drampll {
            drampll(sink);
        }
        ebx = r15;
        r12 = r15 | 0x1100;
    } else {
        // `ctx.to_mode == 1` (values > 2 rejected above).
        // Stock disassembly: `_nv012779rm+00b3..+014f`, `+01bf..+01c2`.
        ebx = r15 & !0x13;
        sink.write(reg::MCLK_BYPASS_MUX, ebx);
        if !ctx.skip_refpll {
            refpll(sink);
        }
        r12 = ebx | 0x1_0100;
    }

    // Stock disassembly: `_nv012779rm+01c9..+01fc`.
    if r12 != ebx {
        sink.write(reg::MCLK_BYPASS_MUX, r12);
    }
    let final_val = r12 | 0x10;
    if r12 != final_val {
        sink.write(reg::MCLK_BYPASS_MUX, final_val);
    }
    *mux = final_val;
    Some(())
}

/// Emits post-switch mux select transitions on `0x1373f4` matching `_nv012780rm` (`0x220820`).
pub fn bypass_mux_post(to_mode: u32, mux: &mut u32, sink: &mut dyn ScriptSink) {
    let orig = *mux;
    let cleared = orig & !0x3;
    let (first, second) = match to_mode {
        // Stock disassembly: `_nv012780rm+0050..+0080`.
        2 => (cleared | 0x2, (orig & 0xffff_eefc) | 0x2),
        // Stock disassembly: `_nv012780rm+0088..+00ad`.
        1 => (cleared | 0x1, (orig & 0xfffe_fffc) | 0x1),
        // Stock disassembly: `_nv012780rm+0025..+0041`.
        _ => (orig & !0x13, orig & !0x13),
    };
    sink.write(reg::MCLK_BYPASS_MUX, first);
    sink.write(reg::MCLK_BYPASS_MUX, second);
    *mux = second;
}

/// Emits per-partition unicast `0x974` link-training polls matching `_nv044272rm` (`0x4efd90`).
///
/// `active_fbpa_mask` is the mask returned by `[gpu+0x3a0]()` (bits `0..15` checked).
/// Stock callers (`_nv044275rm`, `_nv044277rm`, `_nv044270rm`) pass `timeout_us = 500` (`0x1f4`).
pub fn poll_link_training(
    active_fbpa_mask: u32,
    dram_mode: u32,
    timeout_us: u32,
    sink: &mut dyn ScriptSink,
) {
    // Stock disassembly: `_nv044272rm+0078..+00b8` (`mask = 0xc` if `dram_mode == 1`, else `0xf`).
    let mask = if dram_mode == 1 { 0xc } else { 0xf };
    for fbpa in 0..16u32 {
        if (active_fbpa_mask >> fbpa) & 1 != 0 {
            sink.poll(
                fb_unicast(fbpa, reg::FBPA_TRAIN_STATUS_OFF),
                mask,
                0,
                timeout_us,
            );
        }
    }
}

/// Emits the FB reconfiguration pulse matching `_nv044704rm` (`fb+0x6a8`, `0x4f5430`).
pub fn fb_reconfig_pulse(fb_200_shadow: &mut u32, sink: &mut dyn ScriptSink) {
    sink.write(reg::FB_200, *fb_200_shadow | 0x8000_0000);
    sink.write(reg::FB_318, 0x1);
    *fb_200_shadow &= 0x7fff_ffff;
    sink.write(reg::FB_200, *fb_200_shadow);
    sink.delay_alt_us(1);
}

#[cfg(test)]
#[path = "gm200_mclk_seq_tests.rs"]
mod tests;
