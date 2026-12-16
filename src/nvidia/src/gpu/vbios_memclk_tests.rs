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

struct EntryCase {
    size: usize,
    seed: u32,
    patches: &'static [(usize, u8)],
    /// [memclk_ptr, timing_ptr, limit, shift, index, strap_arg, strap, flags]
    ctx: [u32; 8],
    status: u32,
    flag: u8,
    /// The 0xe0 bytes after the call (the sub-entry allocation's address at +0xa0 cleared), hex. The oracle
    /// presets the entry to 0xa5.
    entry: &'static str,
}

struct TableCase {
    size: usize,
    seed: u32,
    patches: &'static [(usize, u8)],
    memclk_ptr: u32,
    straps: u32,
    /// Strap argument -> strap part; arguments past the end are refused by the mapping.
    map: &'static [u32],
    /// Memory type byte per strap argument (2: type 2).
    types: &'static [u32],
    /// 1: VBIOS object +0x2c9; 8: fb +0x8ce2.
    flags: u32,
    /// fb +0x4388 before the call.
    features: u64,
    status: u32,
    /// (header_word8, features, flags, count, timing_filled) after the call.
    state: (u32, u64, u32, u32, u8),
    /// FNV-64 of every strap block (allocation addresses at +0xa0 cleared).
    hash: u64,
    /// FNV-64 of each used entry, strap by strap.
    used: &'static [u64],
}

struct TargetCase {
    /// Index into TABLE_CASES: the entry table the case starts from.
    table: usize,
    mem_type: u32,
    features: u64,
    flags: u32,
    timing_filled: u8,
    fb_8cf1: u8,
    boot_strap: u32,
    /// Target +0x194.
    requested: u32,
    gpu_mask: u64,
    strap_masks: [u64; 4],
    limits: [u32; 4],
    khz: u32,
    record: u8,
    /// Entry slots fb +0x89a0 / +0x89a8 point at before the calls.
    last: [u32; 2],
    seed: u32,
    first: u32,
    second: u32,
    /// fb +0x89a0 / +0x89a8 after, as byte offsets into the block (0xffffffff: null).
    last_after: [u32; 2],
    target: &'static str,
}

struct StrapCase {
    seed: u32,
    patches: &'static [(usize, u8)],
    hw: u32,
    gpu_mask: u64,
    /// 1: VBIOS object +0x2c8; 2: +0x2e7.
    flags: u32,
    meminfo: u32,
    configs: u32,
    xlat: u32,
    xlat_max: u32,
    mode4: u32,
    /// Strap arguments, one `_nv000237rm` call each, in order.
    calls: &'static [u32],
    /// (status, strap, largest) per call.
    results: &'static [u32],
    /// fb +0x89b0..+0x8bf8 after the calls (its two allocation pointers as 1 when set).
    view: &'static str,
    /// The parsed memory info records (empty when never parsed).
    parsed: &'static str,
    /// (fbpa_mask, kind, valid) per FB configuration (empty when never parsed).
    config_words: &'static [u64],
}

include!("vbios_memclk_vectors.rs");

/// Must match `reg_value()` in tools/generate_vbios_memclk_oracle.py.
fn reg_value(seed: u32, addr: u32) -> u32 {
    let mut x = addr.wrapping_mul(0x9e37_79b1) ^ seed;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^ (x >> 13)
}

/// Must match `fnv64()` in tools/generate_vbios_memclk_oracle.py.
fn fnv64(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Must match `lcg_image()` in tools/generate_vbios_memclk_oracle.py.
fn lcg_image(size: usize, seed: u32, patches: &[(usize, u8)]) -> Vec<u8> {
    let mut x = seed;
    let mut data: Vec<u8> = (0..size)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 16) as u8
        })
        .collect();
    for &(off, value) in patches {
        if let Some(b) = data.get_mut(off) {
            *b = value;
        }
    }
    data
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn entry_fill_matches_the_original_on_every_oracle_case() {
    assert!(ENTRY_CASES.len() > 200);
    for (n, case) in ENTRY_CASES.iter().enumerate() {
        let image = lcg_image(case.size, case.seed, case.patches);
        let c = case.ctx;
        let pointers = TablePointers {
            memclk: c[0],
            timing: c[1],
            limit: c[2],
            shift: c[3],
        };
        let inputs = EntryInputs {
            strap_arg: c[5] as u8,
            strap: c[6],
            vbios_2c9: c[7] & 1 != 0,
            vbios_2d7: c[7] & 2 != 0,
            timing: TimingInputs {
                type_2: c[7] & 4 != 0,
                extended: c[7] & 8 != 0,
            },
        };
        let mut entry = [0xa5u8; ENTRY_BYTES];
        let result = fill_entry(&image, pointers, c[4], inputs, &mut entry);
        let expected = if case.status == V10 {
            UNPORTED.0
        } else {
            case.status
        };
        assert_eq!(status(&result), expected, "case {n} status");
        assert_eq!(
            case.flag,
            u8::from(matches!(result, Ok(Some(_)))),
            "case {n} flag"
        );
        let want = unhex(case.entry);
        // Timing base size 0x33: the original copies timing words it never read from its stack
        // (see `fill_timing`); those bytes are stale stack, not table data.
        let stale = case.patches.contains(&(0x502, 0x33));
        for (at, (&got, &want)) in entry.iter().zip(want.iter()).enumerate() {
            if stale && (at == 0x2e || (0x90..0x9c).contains(&at)) {
                continue;
            }
            assert_eq!(got, want, "case {n} entry byte {at:#x}");
        }
    }
}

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
            UNPORTED.0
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

#[test]
fn every_entry_outcome_is_covered() {
    let has = |f: &dyn Fn(&EntryCase) -> bool| ENTRY_CASES.iter().any(f);
    // Timing filled, no timing (index 0xff or unused entry), and each refusal.
    assert!(has(&|c| c.status == 0 && c.flag == 1));
    assert!(has(&|c| c.status == 0 && c.flag == 0));
    for status in [0xffff, 0x37, 0x56, V10] {
        assert!(has(&|c| c.status == status), "{status:#x}");
    }
}

/// The entry block and state `build_entries` produces for a table case.
fn build_case(case: &TableCase) -> (Vec<u8>, MemclkState) {
    let image = lcg_image(case.size, case.seed, case.patches);
    let pointers = TablePointers {
        memclk: case.memclk_ptr,
        timing: 0x500,
        limit: 0xffff,
        shift: 0,
    };
    let inputs = |strap_arg: u32| EntryInputs {
        strap_arg: strap_arg as u8,
        strap: case
            .map
            .get(strap_arg as usize)
            .copied()
            .unwrap_or(u32::MAX),
        vbios_2c9: case.flags & 1 != 0,
        vbios_2d7: false,
        timing: TimingInputs {
            type_2: case.types.get(strap_arg as usize) == Some(&2),
            extended: case.flags & 8 != 0,
        },
    };
    let mut block = std::vec![0u8; case.straps.max(1) as usize * STRAP_BLOCK_BYTES];
    let mut state = MemclkState {
        features: case.features,
        ..MemclkState::default()
    };
    build_entries(
        &image,
        pointers,
        case.straps,
        &inputs,
        &mut block,
        &mut state,
    );
    (block, state)
}

#[test]
fn table_build_matches_the_original_on_every_oracle_case() {
    assert!(TABLE_CASES.len() >= 30);
    for (n, case) in TABLE_CASES.iter().enumerate() {
        assert_eq!(case.status, 0, "case {n}: the original always returns 0");
        let (block, state) = build_case(case);
        let got = (
            state.header_word8,
            state.features,
            state.flags,
            state.count,
            u8::from(state.timing_filled),
        );
        assert_eq!(got, case.state, "case {n} state");
        let used: Vec<u64> = (0..case.straps as usize)
            .flat_map(|k| (0..state.count as usize).map(move |i| (i + k * 16) * ENTRY_BYTES))
            .map(|at| fnv64(&block[at..at + ENTRY_BYTES]))
            .collect();
        assert_eq!(used, case.used, "case {n} used entries");
        assert_eq!(fnv64(&block), case.hash, "case {n} whole block");
    }
}

#[test]
fn target_matches_the_original_on_every_oracle_case() {
    assert!(TARGET_CASES.len() >= 150);
    for (n, case) in TARGET_CASES.iter().enumerate() {
        let (block, built) = build_case(&TABLE_CASES[case.table]);
        let strap_fbpa_mask =
            |strap: u32| case.strap_masks.get(strap as usize).copied().unwrap_or(0);
        let strap_mhz_limit = |strap: u32| case.limits.get(strap as usize).map_or(0, |&l| l as u16);
        let fb = TargetInputs {
            mem_type: case.mem_type,
            features: case.features,
            flags: case.flags,
            count: built.count,
            timing_filled: case.timing_filled != 0,
            fb_8cf1: case.fb_8cf1 != 0,
            straps: TABLE_CASES[case.table].straps,
            boot_strap: case.boot_strap,
            gpu_fbpa_mask: case.gpu_mask,
            strap_fbpa_mask: &strap_fbpa_mask,
            strap_mhz_limit: &strap_mhz_limit,
        };
        let mut regs = |addr: u32| reg_value(case.seed, addr);
        let slot = |k: u32| Some(k as usize * ENTRY_BYTES);
        let mut last = LastEntries {
            boot: slot(case.last[0]),
            other: slot(case.last[1]),
        };
        let mut target = [0u8; TARGET_BYTES];
        crate::le::idx::put_u32(&mut target, 0x194, case.requested);
        let first = target_entry(
            &block,
            &fb,
            &mut regs,
            &mut last,
            case.khz,
            case.record != 0,
            &mut target,
        );
        assert_eq!(status(&first), case.first, "case {n} _nv044293rm");
        let second = if first.is_ok() {
            status(&target_mode_registers(
                &block,
                &fb,
                &mut regs,
                &last,
                &mut target,
            ))
        } else {
            NOT_RUN
        };
        assert_eq!(second, case.second, "case {n} _nv044286rm");
        let after = [last.boot, last.other].map(|at| at.map_or(u32::MAX, |at| at as u32));
        assert_eq!(after, case.last_after, "case {n} last entries");
        let want = unhex(case.target);
        for (at, (&got, &want)) in target.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                got, want,
                "case {n} target byte {at:#x} (type {:#x})",
                case.mem_type
            );
        }
    }
}

#[test]
fn strap_mapping_matches_the_original_on_every_oracle_case() {
    assert!(STRAP_CASES.len() >= 100);
    for (n, case) in STRAP_CASES.iter().enumerate() {
        let image = lcg_image(0x800, case.seed, case.patches);
        let vbios = StrapVbios {
            flag_2c8: case.flags & 1 != 0,
            flag_2e7: case.flags & 2 != 0,
            meminfo: case.meminfo,
            configs: case.configs,
            xlat: case.xlat,
            xlat_max: case.xlat_max,
            limit: 0xffff,
            shift: 0,
        };
        let mode4 = || case.mode4;
        let mut view = [0u8; STRAP_VIEW_BYTES];
        let mut configs = [FbConfig::default(); FB_CONFIGS];
        let mut parsed = std::vec![[0u8; MEMINFO_RECORD_BYTES]; 0x100];
        let mut results = Vec::new();
        for &arg in case.calls {
            let (strap, largest, status) = map_strap(
                &image,
                &vbios,
                case.gpu_mask,
                case.hw,
                &mode4,
                arg,
                &mut view,
                &mut configs,
                &mut parsed,
            );
            let status = status.err().map_or(0, |s| s.0);
            results.extend([status, strap, largest]);
        }
        assert_eq!(results, case.results, "case {n} results");
        let want = unhex(case.view);
        for (at, (&got, &want)) in view.iter().zip(want.iter()).enumerate() {
            assert_eq!(got, want, "case {n} view byte {at:#x}");
        }
        let want = unhex(case.parsed);
        let got: Vec<u8> = parsed.iter().flatten().take(want.len()).copied().collect();
        assert_eq!(got, want, "case {n} parsed records");
        if !case.config_words.is_empty() {
            let got: Vec<u64> = configs
                .iter()
                .flat_map(|c| [c.fbpa_mask, u64::from(c.kind), u64::from(c.valid)])
                .collect();
            assert_eq!(got, case.config_words, "case {n} FB configurations");
        }
    }
}
