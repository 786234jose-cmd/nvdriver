use super::*;

extern crate std;
use std::vec::Vec;

struct SearchCase {
    /// Source frequency for source id 0; id k gives this plus 1000 * k.
    first_source_khz: u32,
    mem_type: u32,
    clk_7d5: bool,
    first_limits: [u32; 20],
    outer_limits: [u32; 20],
    outer: &'static str,
    first: &'static str,
    /// 0xfffffffe: the original divides by zero.
    status: u32,
    khz: u32,
    outer_after: &'static str,
    first_after: &'static str,
}

include!("mclk_pll_vectors.rs");

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn record(s: &str) -> [u8; CFG_BYTES] {
    unhex(s).try_into().unwrap()
}

#[test]
fn two_stage_search_matches_the_original() {
    assert!(SEARCH_CASES.len() >= 100);
    for (n, case) in SEARCH_CASES.iter().enumerate() {
        let mut outer = record(case.outer);
        let mut first = record(case.first);
        let first_domain = get(&first, cfg::DOMAIN);
        let outer_domain = get(&outer, cfg::DOMAIN);
        let source = |id: u32| case.first_source_khz + 1000 * id;
        let limit = |domain: u32, i: u32| {
            if domain == first_domain {
                case.first_limits[i as usize]
            } else if domain == outer_domain {
                case.outer_limits[i as usize]
            } else {
                0
            }
        };
        let clk = ClockInputs {
            source_khz: &source,
            limit: &limit,
            sdm_extension: &|_| false,
            mem_type: case.mem_type,
            clk_7d5: case.clk_7d5,
        };
        let (status, khz) = match search_two_stage(&clk, &mut outer, &mut first) {
            Ok(khz) => (0, khz),
            Err(DIVIDE_BY_ZERO) => (0xffff_fffe, 0),
            Err(s) => (s.0, 0),
        };
        assert_eq!((status, khz), (case.status, case.khz), "case {n}");
        assert_eq!(
            outer.as_slice(),
            unhex(case.outer_after).as_slice(),
            "case {n} outer"
        );
        assert_eq!(
            first.as_slice(),
            unhex(case.first_after).as_slice(),
            "case {n} first"
        );
    }
}

#[test]
fn degenerate_limits_terminate_instead_of_wrapping_forever() {
    let run_with = |first_limits: [u32; 20], outer_limits: [u32; 20]| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut outer = [0u8; CFG_BYTES];
            let mut first = [0u8; CFG_BYTES];
            put_u32(&mut outer, cfg::DOMAIN, 1);
            put_u32(&mut outer, cfg::TARGET, 3_004_000);
            put_u32(&mut first, cfg::DOMAIN, 0xe);
            let source = |_: u32| 27_000u32;
            let limit = |domain: u32, i: u32| {
                if domain == 0xe {
                    first_limits[i as usize]
                } else {
                    outer_limits[i as usize]
                }
            };
            let clk = ClockInputs {
                source_khz: &source,
                limit: &limit,
                sdm_extension: &|_| false,
                mem_type: 0,
                clk_7d5: false,
            };
            let res = search_two_stage(&clk, &mut outer, &mut first);
            let _ = tx.send(res);
        });
        rx.recv_timeout(std::time::Duration::from_millis(500))
            .expect("search_two_stage hung on degenerate limits")
    };

    // a16 == 0, a17 == 0 with m1 > a10 skips div(vco1, p1) and wraps p1 from 0 to u32::MAX.
    let mut f = [0u32; 20];
    let mut o = [0u32; 20];
    f[8] = 2;
    f[10] = 1; // m1_start (2) > a10 (1)
    o[0x13] = 600_000;
    let _ = run_with(f, o);

    // m1_start == a10 == u32::MAX wraps m1 from u32::MAX to 0 if loop doesn't stop.
    let mut f = [0u32; 20];
    let mut o = [0u32; 20];
    f[0] = 1;
    f[2] = 1_000_000;
    f[4] = 0;
    f[6] = 1_000_000;
    f[8] = u32::MAX;
    f[10] = u32::MAX;
    f[0xc] = 2;
    f[0xe] = 1; // skip inner n1 loop
    f[0x10] = 1;
    f[0x11] = 1;
    o[0x13] = 600_000;
    let _ = run_with(f, o);

    // p2_lo == 0, p2_hi == 0 with m2 > b10 skips div(..., p2) and wraps p2 from 0 to u32::MAX.
    let mut f = [0u32; 20];
    let mut o = [0u32; 20];
    f[0] = 0;
    f[2] = 1_000_000;
    f[4] = 0;
    f[6] = 1_000_000;
    f[8] = 1;
    f[10] = 1;
    f[0xc] = 1;
    f[0xe] = 1;
    f[0x10] = 1;
    f[0x11] = 1;
    o[0] = 0;
    o[2] = 6_000_000;
    o[8] = 2;
    o[10] = 1; // m2_start (2) > b10 (1)
    o[0x10] = 0;
    o[0x11] = 0;
    o[0x13] = 600_000;
    let _ = run_with(f, o);
}
