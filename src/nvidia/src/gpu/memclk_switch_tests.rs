use super::*;

extern crate std;
use std::vec::Vec;

struct ConfigCase {
    gpu_916: bool,
    kind: u32,
    value: u32,
    /// Values the register reads return, in order.
    reads: &'static [u32],
    /// `_nv045046rm`'s result.
    mode: u32,
    /// (address, value) of each read `_nv045648rm` made.
    read: &'static [(u32, u32)],
    writes: &'static [(u32, u32)],
}

struct LaneCase {
    value: u32,
    writes: &'static [(u32, u32)],
}

struct RegisterCase {
    reg: u32,
    features: u64,
    fb_8cc0: bool,
    reads: &'static [u32],
    /// The first target record before and after `_nv045791rm`.
    before: &'static str,
    after: &'static str,
    read: &'static [(u32, u32)],
    writes: &'static [(u32, u32)],
}

include!("memclk_switch_vectors.rs");

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Serves `values` in order and records each read's address.
fn reader<'a>(values: &'a [u32], read: &'a mut Vec<(u32, u32)>) -> impl FnMut(u32) -> u32 + 'a {
    move |addr| {
        let v = values.get(read.len()).copied().unwrap_or(0);
        read.push((addr, v));
        v
    }
}

#[test]
fn dram_config_writes_match_the_original() {
    assert!(CONFIG_CASES.len() >= 40);
    for (n, case) in CONFIG_CASES.iter().enumerate() {
        let mut read = Vec::new();
        let mode = dram_mode(case.gpu_916, case.kind, &mut reader(case.reads, &mut read));
        assert_eq!(mode, case.mode, "case {n} mode");
        let mut read = Vec::new();
        let mut writes = Vec::new();
        write_dram_config(
            case.gpu_916,
            case.kind,
            &mut reader(case.reads, &mut read),
            case.value,
            &mut |r, v| writes.push((r, v)),
        );
        assert_eq!(read, case.read, "case {n} reads");
        assert_eq!(writes, case.writes, "case {n} writes");
    }
}

#[test]
fn byte_lane_writes_match_the_original() {
    for (n, case) in LANE_CASES.iter().enumerate() {
        let mut writes = Vec::new();
        write_byte_lanes(case.value, &mut |r, v| writes.push((r, v)));
        assert_eq!(writes, case.writes, "case {n}");
    }
}

#[test]
fn register_updates_match_the_original() {
    assert!(REGISTER_CASES.len() >= 100);
    let mut skipped_writes = 0;
    for (n, case) in REGISTER_CASES.iter().enumerate() {
        let mut target = [0u8; TARGET_BYTES];
        target.copy_from_slice(&unhex(case.before));
        let mut read = Vec::new();
        let mut writes = Vec::new();
        update_fb_register(
            FbFlags {
                features: case.features,
                fb_8cc0: case.fb_8cc0,
            },
            &mut target,
            &mut reader(case.reads, &mut read),
            &mut |r, v| writes.push((r, v)),
            case.reg,
        );
        assert_eq!(
            target.as_slice(),
            unhex(case.after).as_slice(),
            "case {n} target"
        );
        assert_eq!(read, case.read, "case {n} reads");
        assert_eq!(writes, case.writes, "case {n} writes");
        if matches!(case.reg, 0x348 | 0x354) && writes.is_empty() {
            skipped_writes += 1;
        }
    }
    // Both outcomes of the "changed?" test are exercised.
    assert!(skipped_writes >= 20, "{skipped_writes}");
}
