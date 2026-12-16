use super::*;

extern crate std;
use std::vec::Vec;

struct Case {
    /// [size, pointer, limit, shift, table, version, header_size, base_size, strap_size,
    /// strap_count, entry_count, index, strap]
    spec: [u32; 13],
    header_status: u32,
    table: u32,
    header: [u32; HEADER_WORDS],
    entry_status: u32,
    entry: [u32; ENTRY_WORDS],
    strap_status: u32,
    strap: [u32; STRAP_WORDS],
}

/// The oracle's "not run" marker: the original's header read failed first.
const NOT_RUN: u32 = 0xffff_ffff;

struct TimingCase {
    /// [size, pointer, limit, shift, table, version, header_size, base_size, sub_size,
    /// sub_count, entry_count, index, type_2, extended]
    spec: [u32; 14],
    status: u32,
    /// fb +0x8cd2 after the call: set only on full success.
    flag: u8,
    entry: [u8; ENTRY_BYTES],
    subs: &'static [u32],
}

/// The oracle's return for a version 0x10 table: its `_nv013083rm` is scripted, not run.
const V10: u32 = 0x10100;

include!("vbios_memclk_vectors.rs");

/// Must match `timing_image()` in tools/generate_vbios_memclk_oracle.py.
fn timing_image(spec: &[u32; 14]) -> Vec<u8> {
    let size = spec[0] as usize;
    let table = spec[4] as usize;
    let mut x: u32 = 0x0bad_5eed;
    let mut data: Vec<u8> = (0..size)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 16) as u8
        })
        .collect();
    for (k, &v) in spec[5..11].iter().enumerate() {
        if let Some(b) = data.get_mut(table + k) {
            *b = v as u8;
        }
    }
    data
}

/// `_nv000298rm` end to end: header, entry, then every sub-entry.
fn run_timing(spec: &[u32; 14], entry: &mut [u8; ENTRY_BYTES]) -> Result<Vec<u32>, NvStatus> {
    let image = timing_image(spec);
    let table = timing_table_offset(spec[1], spec[2], spec[3])?;
    let header = read_timing_header(&image, table)?;
    let inputs = TimingInputs {
        type_2: spec[12] != 0,
        extended: spec[13] != 0,
    };
    let count = fill_timing(&image, &header, table, spec[11], inputs, entry)?;
    let mut subs = Vec::new();
    for sub in 0..count {
        subs.extend_from_slice(&read_timing_sub(&image, &header, table, spec[11], sub)?);
    }
    Ok(subs)
}

#[test]
fn timing_fill_matches_the_original_on_every_oracle_case() {
    assert!(TIMING_CASES.len() >= 40);
    for case in TIMING_CASES {
        let spec = &case.spec;
        let mut entry = [0u8; ENTRY_BYTES];
        // The oracle's entry carries the strap index at +0xc0; the fill does not touch it.
        entry[0xc0] = 2;
        let result = run_timing(spec, &mut entry);
        let expected = if case.status == V10 {
            0x56
        } else {
            case.status
        };
        assert_eq!(status(&result), expected, "status {spec:x?}");
        assert_eq!(case.flag, u8::from(case.status == 0), "flag {spec:x?}");
        if case.status == V10 {
            continue;
        }
        assert_eq!(entry, case.entry, "entry {spec:x?}");
        assert_eq!(result.unwrap_or_default(), case.subs, "subs {spec:x?}");
    }
}

#[test]
fn every_timing_outcome_is_covered() {
    let has = |f: &dyn Fn(&TimingCase) -> bool| TIMING_CASES.iter().any(f);
    assert!(has(&|c| c.status == V10));
    assert!(has(&|c| c.status == 0x37));
    assert!(has(&|c| c.status == 0xffff));
    assert!(has(&|c| c.status == 0 && !c.subs.is_empty()));
    assert!(has(&|c| c.status == 0 && c.spec[7] == 0x33));
}

/// Must match `image()` in tools/generate_vbios_memclk_oracle.py.
fn image(spec: &[u32; 13]) -> Vec<u8> {
    let size = spec[0] as usize;
    let table = spec[4] as usize;
    let mut x: u32 = 0x1234_5678;
    let mut data: Vec<u8> = (0..size)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 16) as u8
        })
        .collect();
    for (k, &v) in spec[5..11].iter().enumerate() {
        if let Some(b) = data.get_mut(table + k) {
            *b = v as u8;
        }
    }
    data
}

fn status<T>(r: &Result<T, NvStatus>) -> u32 {
    match r {
        Ok(_) => 0,
        Err(s) => s.0,
    }
}

#[test]
fn readers_match_the_original_on_every_oracle_case() {
    assert!(CASES.len() > 80);
    for case in CASES {
        let spec = &case.spec;
        let image = image(spec);
        let header = table_offset(spec[1], spec[2], spec[3])
            .and_then(|offset| read_header(&image, offset).map(|h| (offset, h)));
        assert_eq!(
            status(&header),
            case.header_status,
            "header status {spec:x?}"
        );
        let Ok((table, header)) = header else {
            assert_eq!(case.entry_status, NOT_RUN);
            continue;
        };
        assert_eq!(table, case.table, "table {spec:x?}");
        assert_eq!(header.fields, case.header, "header {spec:x?}");

        let entry = read_entry(&image, &header, table, spec[11]);
        assert_eq!(status(&entry), case.entry_status, "entry status {spec:x?}");
        assert_eq!(
            entry.unwrap_or([0; ENTRY_WORDS]),
            case.entry,
            "entry {spec:x?}"
        );

        let strap = read_strap(&image, &header, table, spec[11], spec[12]);
        assert_eq!(status(&strap), case.strap_status, "strap status {spec:x?}");
        assert_eq!(
            strap.unwrap_or([0; STRAP_WORDS]),
            case.strap,
            "strap {spec:x?}"
        );
    }
}

#[test]
fn every_reader_outcome_is_covered() {
    let has = |f: &dyn Fn(&Case) -> bool| CASES.iter().any(f);
    assert!(has(&|c| c.header_status == 0x56));
    assert!(has(&|c| c.header_status == 0xffff));
    assert!(has(&|c| c.entry_status == 0x37));
    assert!(has(&|c| c.entry_status == 0xffff));
    assert!(has(&|c| c.strap_status == 0x37));
    assert!(has(&|c| c.strap_status == 0xffff));
    assert!(has(&|c| c.header_status == 0 && c.spec[5] == 0x10));
    assert!(has(&|c| c.header_status == 0 && c.spec[5] == 0x11));
}

#[test]
fn bios_read_zeroes_what_it_would_fill_when_past_the_image() {
    let image = [1u8, 2, 3, 4, 5];
    let mut out = [7u32; 4];
    assert_eq!(
        crate::gpu::rom_bit::bios_read(b"1w1b", &image, 3, &mut out),
        Err(NvStatus(0x37))
    );
    assert_eq!(out, [0, 0, 7, 7]);
    assert_eq!(
        crate::gpu::rom_bit::bios_read(b"1w1b", &image, 2, &mut out),
        Ok(())
    );
    assert_eq!(out, [0x0403, 5, 7, 7]);
}
