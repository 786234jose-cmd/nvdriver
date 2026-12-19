//! GM200 memory clock PLL coefficients, as stock 580.178.04 computes them when it configures a
//! memory clock change (clock HAL 0x190 `_nv020087rm`).
//!
//! For GDDR5-class memory above the threshold (`_nv021148rm`: the target past limit 2 of domain
//! 0xe), the change uses two PLLs in series: the configuration linked at +0x80 is domain 0xe, the
//! reference PLL (0x132020, programmed by `_nv020853rm`), which runs from a source clock; the outer
//! configuration is domain 1, the memory PLL (0x132000, `_nv020830rm`), which runs from the
//! reference PLL's output (the register-side view of the same route is `gm107_clock`'s
//! `CascadedMemoryPll`). `_nv019852rm` ([`search_two_stage`], via clock
//! HAL 0x4b8 `_nv019853rm`) searches both at once for the output closest to the target.
//!
//! PLL configurations are the original's 0x88-byte records ([`CFG_BYTES`], offsets in [`cfg`](mod@cfg)).
//! What the search reads from elsewhere is the caller's ([`ClockInputs`]): the source clock
//! (clock HAL 0x2b0 `_nv020519rm`), the PLL limits (`_nv020419rm`, from the VBIOS PLL info table),
//! the framebuffer's memory type and clock object flags.
//!
//! Original functions reproduced \[A\]: `_nv019852rm` ([`search_two_stage`]), checked against
//! the original's instructions run in Unicorn (`tools/generate_mclk_pll_oracle.py`, vectors in
//! `mclk_pll_vectors.rs`; 240 cases, 134 of them finding coefficients), and the two it calls,
//! checked through those cases: `_nv020663rm` ([`config_khz`], the returned frequency) and
//! `_nv012699rm` ([`nearest_divider`], the pre-divider range for sources 5 and 6).
//!
//! Divergence: where the original divides by zero (a zero limit or source clock; a kernel fault
//! there), these return [`DIVIDE_BY_ZERO`].

use crate::le::idx::{put_u32, u32 as get};
use nv_rs_abi::NvStatus;

/// Bytes of a PLL configuration record.
pub const CFG_BYTES: usize = 0x88;

/// Returned where the original would divide by zero.
pub const DIVIDE_BY_ZERO: NvStatus = NvStatus(0x3e);

/// PLL configuration record offsets.
pub mod cfg {
    /// Clock domain (1, 0xe for the memory clock PLLs).
    pub const DOMAIN: usize = 0x00;
    /// Source clock id, for the clock HAL's source frequency getter.
    pub const SOURCE: usize = 0x04;
    /// Target frequency, kHz.
    pub const TARGET: usize = 0x08;
    /// Flags: bit 1 = settle for any match, bit 2 = fractional (SDM) mode.
    pub const FLAGS: usize = 0x20;
    pub const M: usize = 0x3c;
    pub const N: usize = 0x40;
    pub const P: usize = 0x44;
    /// Source pre-divider.
    pub const PRE: usize = 0x48;
    /// Byte: fractional mode on.
    pub const SDM_ON: usize = 0x4c;
    /// Byte: fractional extension (`_nv020570rm`) allowed.
    pub const SDM_EXT: usize = 0x4e;
    /// Fractional value.
    pub const SDM: usize = 0x50;
    pub const EXT_A: usize = 0x74;
    pub const EXT_B: usize = 0x78;
    /// Nonzero when a further configuration is linked (the original keeps a pointer here).
    pub const LINK: usize = 0x80;
}

/// What the PLL search reads outside its configurations.
pub struct ClockInputs<'a> {
    /// Clock HAL 0x2b0 (`_nv020519rm`): a source clock's frequency in kHz.
    pub source_khz: &'a dyn Fn(u32) -> u32,
    /// `_nv020419rm(clk, domain, index)`: a PLL limit.
    pub limit: &'a dyn Fn(u32, u32) -> u32,
    /// `_nv020570rm(clk, domain)`: the fractional extension applies.
    pub sdm_extension: &'a dyn Fn(u32) -> bool,
    /// Framebuffer object +0x4384: memory type.
    pub mem_type: u32,
    /// Clock object +0x7d5.
    pub clk_7d5: bool,
}

/// The memory types `_nv021148rm` and the search treat as GDDR5-class (the set 0x51c100).
fn gddr5_class(mem_type: u32) -> bool {
    mem_type < 0x17 && 0x51_c100u64 >> mem_type & 1 != 0
}

fn div(a: u32, b: u32) -> Result<u32, NvStatus> {
    a.checked_div(b).ok_or(DIVIDE_BY_ZERO)
}

fn div64(a: u64, b: u64) -> Result<u64, NvStatus> {
    a.checked_div(b).ok_or(DIVIDE_BY_ZERO)
}

/// `_nv012699rm(source, target, &divider, flag)`: the divider in 2..=0x3e (even below 0x22 unless
/// `flag` is clear) nearest to giving `target` from twice `source`, and that frequency. `None`
/// (the original's 0x1f, divider untouched) when `target` is 0.
pub fn nearest_divider(source: u32, target: u32, flag: bool) -> Option<(u32, u32)> {
    if target == 0 {
        return None;
    }
    let twice = source.wrapping_mul(2);
    let pick = |d: u32, step_up: bool| -> u32 {
        if d < 3 {
            2
        } else if d < 0x3e {
            if d & 1 != 0 && (d - 2 > 0x20 || !flag) {
                if step_up {
                    d + 1
                } else {
                    d - 1
                }
            } else {
                d
            }
        } else {
            0x3e
        }
    };
    let low = pick(twice / target, false);
    let low_khz = twice / low;
    let high = pick(twice.wrapping_sub(1).wrapping_add(target) / target, true);
    let high_khz = twice / high;
    if target.abs_diff(low_khz) <= target.abs_diff(high_khz) {
        Some((low, low_khz))
    } else {
        Some((high, high_khz))
    }
}

/// `_nv020663rm`: the output frequency of `pll` (kHz), from its linked configuration's output
/// when it is domain 1 with a link, else from its source clock over the pre-divider. Like the
/// original, a zero M or P is set to 1 first.
pub fn config_khz(
    clk: &ClockInputs<'_>,
    pll: &mut [u8; CFG_BYTES],
    linked: Option<&mut [u8; CFG_BYTES]>,
) -> Result<u32, NvStatus> {
    let input = match linked {
        Some(next) if get(pll, cfg::DOMAIN) == 1 => config_khz(clk, next, None)?,
        _ => {
            let pre = get(pll, cfg::PRE).max(1);
            (clk.source_khz)(get(pll, cfg::SOURCE)) / pre
        }
    };
    if get(pll, cfg::M) == 0 {
        put_u32(pll, cfg::M, 1);
    }
    if get(pll, cfg::P) == 0 {
        put_u32(pll, cfg::P, 1);
    }
    let (m, n, p) = (get(pll, cfg::M), get(pll, cfg::N), get(pll, cfg::P));
    if pll[cfg::SDM_ON] == 0 {
        return div(n.wrapping_mul(input), m.wrapping_mul(p));
    }
    let mut v = n
        .wrapping_mul(0x2000)
        .wrapping_add(get(pll, cfg::SDM))
        .wrapping_add(0x1000);
    if pll[cfg::SDM_EXT] != 0 && (clk.sdm_extension)(get(pll, cfg::DOMAIN)) {
        let ext = get(pll, cfg::EXT_A).wrapping_mul(get(pll, cfg::EXT_B));
        v = v.wrapping_add(ext.wrapping_mul(0x80));
    }
    let den = m.wrapping_mul(p).wrapping_mul(0x2000);
    Ok(div64(u64::from(v) * u64::from(input), u64::from(den))? as u32)
}

/// The best candidate so far.
struct Best {
    sdm: u32,
    p2: u32,
    pre: u32,
    n2: u32,
    p1: u32,
    m2: u32,
    n1: u32,
    m1: u32,
    diff: u32,
}

/// `_nv019852rm`: two-stage search for `outer`'s target frequency (`cfg::TARGET`), `first` being
/// the configuration linked at its +0x80. Writes both configurations' coefficients and returns
/// the resulting frequency, or 0x0d when nothing fits (the frequency output then 0).
pub fn search_two_stage(
    clk: &ClockInputs<'_>,
    outer: &mut [u8; CFG_BYTES],
    first: &mut [u8; CFG_BYTES],
) -> Result<u32, NvStatus> {
    let flags = get(outer, cfg::FLAGS);
    let sdm = flags & 4 != 0;
    let settle = flags & 2 != 0;
    let first_domain = get(first, cfg::DOMAIN);
    let outer_domain = get(outer, cfg::DOMAIN);
    let mut target = get(outer, cfg::TARGET);
    let source = (clk.source_khz)(get(first, cfg::SOURCE));
    let a = |i| (clk.limit)(first_domain, i);
    let b = |i| (clk.limit)(outer_domain, i);
    let (a0, a2, a4, a6, a8, a10) = (a(0), a(2), a(4), a(6), a(8), a(10));
    let (a12, a14, a16, a17, a18, a19) = (a(0xc), a(0xe), a(0x10), a(0x11), a(0x12), a(0x13));
    let (b0, mut b2, b4, b6, b8, b10) = (b(0), b(2), b(4), b(6), b(8), b(10));
    let (b12, b14, b16, b17) = (b(0xc), b(0xe), b(0x10), b(0x11));
    let _ = b(0x12);
    let b19 = b(0x13);

    let mut half = false;
    let mut pmin = b16;
    let mut pmax = b17;
    let mut first_out_max = b19;
    if first_domain == 0xe {
        if a10 == 1 && a14 == 1 && a17 == 1 {
            // Single fixed first stage: limits as read.
        } else if gddr5_class(clk.mem_type) {
            first_out_max = 600_000;
            pmin = 1;
            pmax = 1;
            if clk.clk_7d5 && a2 < target && target < b0 {
                half = true;
                target = target.wrapping_mul(2);
            }
        } else {
            first_out_max = 600_000;
        }
    } else {
        first_out_max = 0;
    }
    let slack = target.wrapping_add(target / 50);
    if b2 < slack {
        b2 = slack;
    }
    let (mut pre_lo, mut pre_hi) = (1u32, 1u32);
    if get(first, cfg::SOURCE).wrapping_sub(5) < 2 {
        let src = (clk.source_khz)(get(first, cfg::SOURCE));
        pre_lo = 1;
        pre_hi = 0x1f;
        if let Some((d, _)) = nearest_divider(src, a19, true) {
            pre_lo = d;
        }
        pre_lo = (pre_lo + 1 - u32::from(pre_lo & 1 == 0)) >> 1;
        if let Some((d, _)) = nearest_divider(src, a18, true) {
            pre_hi = d;
        }
        pre_hi >>= 1;
    }
    let clamp = |v: u32| v.min(pmax).max(pmin);
    let p2_hi = clamp(div(b2.wrapping_sub(1).wrapping_add(slack), slack)?);
    let p2_lo = clamp(div(b0, slack)?);
    let m1_start = a8.max(1);
    let m2_start = b8.max(1);

    if pre_hi.wrapping_add(1) <= pre_lo {
        put_u32(first, cfg::M, a10);
        put_u32(first, cfg::PRE, 1);
        put_u32(first, cfg::N, a12);
        put_u32(first, cfg::P, a16);
        put_u32(outer, cfg::N, b12);
        put_u32(outer, cfg::M, b10);
        put_u32(outer, cfg::SDM, 0);
        put_u32(outer, cfg::P, b16);
        outer[cfg::SDM_EXT] = 0;
        outer[cfg::SDM_ON] = u8::from(sdm);
        put_u32(outer, cfg::PRE, 1);
        return Err(NvStatus(0x0d));
    }

    let mut best = Best {
        sdm: 0,
        p2: b16,
        pre: 1,
        n2: b12,
        p1: a16,
        m2: b10,
        n1: a12,
        m1: a10,
        diff: u32::MAX,
    };
    let mut pre = pre_hi;
    'outer: loop {
        // Pre-divider 0 (reached only when the range starts at 0) means the source undivided.
        let ref_khz = match source.checked_div(pre) {
            None => {
                if a17 < a16 {
                    break 'outer;
                }
                source
            }
            Some(r) => {
                if a17 < a16 {
                    if pre <= pre_lo {
                        break 'outer;
                    }
                    pre -= 1;
                    continue;
                }
                r
            }
        };
        let n1_floor = ref_khz.wrapping_mul(a12);
        let mut p1 = a17;
        loop {
            let mut m1 = m1_start;
            let mut pfd1 = if m1 <= a10 { div(ref_khz, m1)? } else { 0 };
            if m1 <= a10 && a4 <= pfd1 {
                loop {
                    if pfd1 <= a6 && a12 <= a14 {
                        let mut vco1 = div(n1_floor, m1)?;
                        let mut out1 = div(vco1, p1)?;
                        if p1 <= vco1 && out1 <= first_out_max {
                            let mut n1 = a12;
                            loop {
                                if a0 <= vco1 && vco1 <= a2 && p2_lo <= p2_hi {
                                    let half_out1 = out1 >> 1;
                                    let mut p2 = p2_hi;
                                    loop {
                                        let mut m2 = m2_start;
                                        let scaled = target.wrapping_mul(p2);
                                        if m2 <= b10 {
                                            let mut pfd2 = div(out1, m2)?;
                                            if b4 <= pfd2 {
                                                loop {
                                                    if pfd2 <= b6 {
                                                        let prod = scaled.wrapping_mul(m2);
                                                        let (mut n2, n2_hi) = if sdm {
                                                            let n = div(
                                                                prod.wrapping_sub(half_out1),
                                                                out1,
                                                            )?;
                                                            (n, n)
                                                        } else {
                                                            (
                                                                div(prod, out1)?,
                                                                div(
                                                                    prod.wrapping_add(
                                                                        out1.wrapping_sub(1),
                                                                    ),
                                                                    out1,
                                                                )?,
                                                            )
                                                        };
                                                        if b14 < n2 {
                                                            break;
                                                        }
                                                        while n2 <= n2_hi {
                                                            if b12 <= n2 {
                                                                if b14 < n2 {
                                                                    break;
                                                                }
                                                                let (frac, khz) = if sdm {
                                                                    let num = u64::from(prod)
                                                                        * 0x2000
                                                                        + u64::from(half_out1);
                                                                    let q = div64(
                                                                        num,
                                                                        u64::from(out1),
                                                                    )?
                                                                        as u32;
                                                                    let frac = n2
                                                                        .wrapping_mul(0x2000)
                                                                        .wrapping_neg()
                                                                        .wrapping_sub(0x1000)
                                                                        .wrapping_add(q);
                                                                    let v = n2
                                                                        .wrapping_mul(0x2000)
                                                                        .wrapping_add(0x1000)
                                                                        .wrapping_add(frac);
                                                                    let khz = div64(
                                                                        u64::from(v)
                                                                            * u64::from(out1),
                                                                        u64::from(m2 << 13),
                                                                    )?
                                                                        as u32;
                                                                    (frac, khz)
                                                                } else {
                                                                    (
                                                                        0,
                                                                        div(
                                                                            n2.wrapping_mul(out1),
                                                                            m2,
                                                                        )?,
                                                                    )
                                                                };
                                                                if b0 <= khz && khz <= b2 {
                                                                    let got = div(
                                                                        khz.wrapping_add(p2 >> 1),
                                                                        p2,
                                                                    )?;
                                                                    let diff = got.abs_diff(target);
                                                                    if diff < best.diff {
                                                                        best = Best {
                                                                            sdm: frac,
                                                                            p2,
                                                                            pre,
                                                                            n2,
                                                                            p1,
                                                                            m2,
                                                                            n1,
                                                                            m1,
                                                                            diff,
                                                                        };
                                                                    }
                                                                    if diff == 0
                                                                        || (!settle
                                                                            && target / diff > 0xda)
                                                                    {
                                                                        // Good enough: every inner loop ends.
                                                                        p2 = p2_lo;
                                                                        m2 = b10;
                                                                        p1 = a16;
                                                                        n1 = a14;
                                                                        m1 = a10;
                                                                        n2 = b14;
                                                                    }
                                                                }
                                                            }
                                                            let Some(next) = n2.checked_add(1)
                                                            else {
                                                                break;
                                                            };
                                                            n2 = next;
                                                        }
                                                    }
                                                    let Some(next) = m2.checked_add(1) else {
                                                        break;
                                                    };
                                                    m2 = next;
                                                    if b10 < m2 {
                                                        break;
                                                    }
                                                    pfd2 = div(out1, m2)?;
                                                    if pfd2 < b4 {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        let Some(next) = p2.checked_sub(1) else {
                                            break;
                                        };
                                        p2 = next;
                                        if p2 < p2_lo {
                                            break;
                                        }
                                    }
                                }
                                let Some(next) = n1.checked_add(1) else {
                                    break;
                                };
                                n1 = next;
                                if a14 < n1 {
                                    break;
                                }
                                vco1 = div(ref_khz.wrapping_mul(n1), m1)?;
                                out1 = div(vco1, p1)?;
                                if first_out_max < out1 || vco1 < p1 {
                                    break;
                                }
                            }
                        }
                    }
                    let Some(next) = m1.checked_add(1) else {
                        break;
                    };
                    m1 = next;
                    if a10 < m1 {
                        break;
                    }
                    pfd1 = div(ref_khz, m1)?;
                    if pfd1 < a4 {
                        break;
                    }
                }
            }
            let Some(next) = p1.checked_sub(1) else {
                break;
            };
            p1 = next;
            if p1 < a16 {
                break;
            }
        }
        if pre <= pre_lo {
            break 'outer;
        }
        pre -= 1;
    }

    put_u32(first, cfg::M, best.m1);
    put_u32(first, cfg::N, best.n1);
    put_u32(first, cfg::P, best.p1);
    put_u32(first, cfg::PRE, best.pre);
    outer[cfg::SDM_EXT] = 0;
    put_u32(outer, cfg::M, best.m2);
    put_u32(outer, cfg::PRE, 1);
    put_u32(outer, cfg::N, best.n2);
    put_u32(outer, cfg::P, best.p2);
    put_u32(outer, cfg::SDM, best.sdm);
    outer[cfg::SDM_ON] = u8::from(sdm);
    if best.diff == u32::MAX {
        return Err(NvStatus(0x0d));
    }
    if half {
        put_u32(outer, cfg::P, 2);
    }
    let linked = get(outer, cfg::LINK) != 0 || get(outer, cfg::LINK + 4) != 0;
    config_khz(clk, outer, if linked { Some(first) } else { None })
}

#[cfg(test)]
#[path = "mclk_pll_tests.rs"]
mod tests;
