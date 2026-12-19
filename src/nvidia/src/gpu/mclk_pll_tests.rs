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
