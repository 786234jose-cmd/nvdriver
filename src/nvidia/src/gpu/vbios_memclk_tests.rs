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

#[test]
#[ignore = "requires a Tesla M40 VBIOS dump in NV_RS_GM200_VBIOS"]
fn tesla_m40_vbios_memclk_crosscheck() {
    use crate::gpu::mclk_pll::{cfg, config_khz, search_two_stage, ClockInputs, CFG_BYTES};
    use crate::gpu::memclk_switch::{update_fb_register, write_byte_lanes, FbFlags};
    use crate::gpu::pll_limits::PllLimits;
    use crate::gpu::rom_bit::{
        find_bit_token, locate, parse_bit_clock_ptrs, parse_bit_memory_ptrs, parse_bit_perf_ptrs,
        BitTokenId,
    };
    use crate::le::idx::{put_u32, u16 as get_u16, u32 as get_u32};

    let path = std::env::var_os("NV_RS_GM200_VBIOS").expect("NV_RS_GM200_VBIOS");
    let dump = std::fs::read(path).unwrap();
    let start = if dump.starts_with(b"NVGI") {
        (0..dump.len())
            .step_by(0x200)
            .find(|&o| dump[o..].starts_with(&[0x55, 0xaa]))
            .expect("no 55 AA image after the NVGI header")
    } else {
        0
    };
    let image = &dump[start..];
    let bit = locate(image, 0).unwrap().offset;
    assert_eq!(bit, 0x1e0);
    let perf_tok = find_bit_token(image, bit, BitTokenId::Perf)
        .unwrap()
        .unwrap();
    let perf = parse_bit_perf_ptrs(image, &perf_tok).unwrap();
    let clk_tok = find_bit_token(image, bit, BitTokenId::Clock)
        .unwrap()
        .unwrap();
    let clk_ptrs = parse_bit_clock_ptrs(image, &clk_tok).unwrap();
    let mem_tok = find_bit_token(image, bit, BitTokenId::Memory)
        .unwrap()
        .unwrap();
    let mem_ptrs = parse_bit_memory_ptrs(image, &mem_tok).unwrap();

    // BIT 'P' v2 dword 2 (offset +8): memory timing table pointer (vbios_memclk.rs:23).
    let timing_ptr = get_u32(image, perf_tok.data_ptr as usize + 8);
    let pointers = TablePointers {
        memclk: perf.memory_clock_table_ptr,
        timing: timing_ptr,
        limit: u32::MAX,
        shift: 0,
    };
    assert_eq!(pointers.memclk, 0x6fc0);
    assert_eq!(pointers.timing, 0x7204);
    assert_eq!(clk_ptrs.pll_info_ptr(), 0x4d19);
    assert_eq!(mem_ptrs.strap_xlat_table_ptr, 0x4a56);
    assert_eq!(mem_ptrs.mem_info_table_ptr, 0x4b0c);
    assert_eq!(mem_ptrs.strap_data_count, 8);

    // Hardware strap 7 from mclk_run.log:1 / mclk_down.log:1 ("ramcfg strap 7 -> index 7; parts 6 pmask 0").
    let vbios = StrapVbios {
        flag_2c8: false,
        flag_2e7: false,
        meminfo: u32::from(mem_ptrs.mem_info_table_ptr),
        configs: 0,
        xlat: u32::from(mem_ptrs.strap_xlat_table_ptr),
        xlat_max: u32::from(mem_ptrs.strap_data_count),
        limit: u32::MAX,
        shift: 0,
    };
    let mut view = [0u8; STRAP_VIEW_BYTES];
    let mut configs = [FbConfig::default(); FB_CONFIGS];
    let mut parsed = std::vec![[0u8; MEMINFO_RECORD_BYTES]; 32];
    let (strap, largest, st) = map_strap(
        image,
        &vbios,
        0x3f,
        7,
        &|| 0,
        0,
        &mut view,
        &mut configs,
        &mut parsed,
    );
    assert_eq!((strap, largest, st), (7, 8, Ok(())));
    let mem_type = get_u32(&view, view::SLOTS + 4);
    assert_eq!(mem_type, 8); // GDDR5 (meminfo[7] @0x4b4a nibble 3)
    assert_eq!(get_u32(&view, view::MODE), 0);
    assert_eq!(get_u32(&view, view::COUNT), 8);
    assert_eq!(get_u32(&view, view::CONFIG_COUNT), 1);
    // meminfo[7] @0x4b4a top byte 0x12 -> r[0xd] == 2 (drives TimingInputs::type_2).
    let type_2 = view[view::SLOTS + 0xd] == 2;
    assert!(type_2);

    let header = read_header(image, pointers.memclk).unwrap();
    assert_eq!(header.version(), 0x11);
    assert_eq!(header.header_size(), 0x15);
    assert_eq!(header.base_size(), 0x13);
    assert_eq!(header.strap_size(), 0xb);
    assert_eq!(header.strap_count(), 8);
    assert_eq!(header.entry_count(), 5);
    assert_eq!(header.fields[11], 0x6fb4);
    assert_eq!(header.fields[12], 3);

    let timing_hdr = read_timing_header(image, pointers.timing).unwrap();
    assert_eq!(timing_hdr.version(), 0x20);
    assert_eq!(timing_hdr.header_size(), 6);
    assert_eq!(timing_hdr.base_size(), 0x33);
    assert_eq!(timing_hdr.sub_size(), 0xc);
    assert_eq!(timing_hdr.sub_count(), 0);
    assert_eq!(timing_hdr.entry_count(), 18);

    let mut block = std::vec![0u8; STRAP_BLOCK_BYTES];
    let mut state = MemclkState::default();
    build_entries(
        image,
        pointers,
        1,
        &|strap_arg| EntryInputs {
            strap_arg: strap_arg as u8,
            strap,
            vbios_2c9: false,
            vbios_2d7: false,
            timing: TimingInputs {
                type_2,
                extended: false,
            },
        },
        &mut block,
        &mut state,
    );
    assert_eq!(state.count, 3);
    assert_eq!(state.features, 0x0d7e_ffd2_3383_f805);
    assert_eq!(state.flags, 1);
    assert!(state.timing_filled);
    assert_eq!(state.header_word8, 0);

    // used[0] = memclk[1] @0x7040 (strap[7] @0x70a0 -> timing[4] @0x72d6).
    let e405 = &block[0..ENTRY_BYTES];
    assert_eq!(get_u32(e405, 0), 540_000);
    assert_eq!(get_u32(e405, 4), 0x0e61_0f26);
    assert_eq!(get_u32(e405, 8), 0x09dd_1804);
    assert_eq!(get_u32(e405, 0x54), 0xc858); // *(u32*)(0x6fb4)
    assert_eq!(get_u16(e405, 0xb0), 0x005); // 0x10f468[8:0]
    assert_eq!(get_u16(e405, 0xb2), 0x001); // 0x10f468[20:12]
    assert_eq!(e405[0xb4], 0x07); // 0x10f400[4:0]
    assert_eq!(&e405[0xb5..0xbb], &[4, 4, 0, 0, 0x0f, 4]);
    assert_eq!(e405[0x36], 0x04); // timing index 4
    assert_eq!(e405[0x38], 0x0b); // 0x10f698/9c = 0x0b0b0b0b
    assert_eq!(e405[0x3f], 0x03); // 0x10f870 = 0x33333333
    assert_eq!(e405[0x5c], 0x01); // 0x10f6b8/bc = 0x01010101
    assert_eq!(get_u32(e405, 0x64 + 40), 0x0414_44a6); // 0x10f248 (mclk_down.log:65)

    // used[2] = memclk[3] @0x7116 (strap[7] @0x7176 -> timing[5] @0x7309).
    let e3004 = &block[2 * ENTRY_BYTES..3 * ENTRY_BYTES];
    assert_eq!(get_u32(e3004, 0), 4_100_000);
    assert_eq!(get_u32(e3004, 4), 0x0240_0f26);
    assert_eq!(get_u32(e3004, 8), 0x08df_200b);
    assert_eq!(get_u32(e3004, 0x54), 0xca84); // *(u32*)(0x6fb4 + 8)
    assert_eq!(get_u16(e3004, 0xb0), 0x050); // 0x10f468[8:0]
    assert_eq!(get_u16(e3004, 0xb2), 0x050); // 0x10f468[20:12]
    assert_eq!(e3004[0xb4], 0x0f); // 0x10f400[4:0]
    assert_eq!(&e3004[0xb5..0xbb], &[2, 0x0f, 0, 0, 0x0f, 0x0f]);
    assert_eq!(e3004[0x36], 0x05); // timing index 5
    assert_eq!(e3004[0x38], 0x00); // 0x10f698/9c = 0x00000000
    assert_eq!(e3004[0x3f], 0x00); // 0x10f870 = 0x00000000
    assert_eq!(e3004[0x5c], 0x01); // 0x10f6b8/bc = 0x01010101
    assert_eq!(get_u32(e3004, 0x64 + 40), 0x931e_44a2); // 0x10f248 (mclk_run.log:137)

    let fb = TargetInputs {
        mem_type,
        features: state.features,
        flags: state.flags,
        count: state.count,
        timing_filled: state.timing_filled,
        fb_8cf1: false,
        straps: 1,
        boot_strap: 0,
        gpu_fbpa_mask: 0x3f,
        strap_fbpa_mask: &|_| 0x3f,
        strap_mhz_limit: &|_| 0,
    };
    let flags = FbFlags {
        features: state.features,
        fb_8cc0: false,
    };

    // 405 MHz (from 3004 MHz seed 0x100024 / MR0 0x105 / MR7 0x700100 / MR8 0x800003).
    let mut last = LastEntries::default();
    let mut target = [0u8; TARGET_BYTES];
    let mut regs = |addr: u32| match addr {
        0x10f330 | 0x110330 => 0x0010_0024,
        0x10f334 => 0x0000_001b,
        0x110300 => 0x0000_0105,
        0x10f348 => 0x0070_0100,
        0x10f354 => 0x0080_0003,
        _ => 0,
    };
    target_entry(
        &block,
        &fb,
        &mut regs,
        &mut last,
        405_000,
        true,
        &mut target,
    )
    .unwrap();
    target_mode_registers(&block, &fb, &mut regs, &last, &mut target).unwrap();
    assert_eq!(get_u32(&target, 0x34), 0x125); // mclk_down.log:85
    assert_eq!(get_u32(&target, 0x3c), 0x10_0024); // pre-switch MR1
    assert_eq!(get_u32(&target, 0x4c), 0x10_0030); // final MR1, mclk_down.log:88
    put_u32(&mut target, 0x15c, 0x0070_0100);
    put_u32(&mut target, 0x160, 0x0080_0003);
    let mut sw = Vec::new();
    update_fb_register(
        flags,
        &mut target,
        &mut regs,
        &mut |r, v| sw.push((r, v)),
        0x354,
    );
    update_fb_register(
        flags,
        &mut target,
        &mut regs,
        &mut |r, v| sw.push((r, v)),
        0x348,
    );
    // MR7 bit 8 cleared by adjust_348 (vs mclk_down.log:89 0x700188 preserving bit 8).
    assert_eq!(sw, [(0x10f354, 0x0080_0000), (0x10f348, 0x0070_0088)]);
    let mut lanes = Vec::new();
    write_byte_lanes(get_u32(&target, 0x90), &mut |r, v| lanes.push((r, v)));
    assert_eq!(lanes, [(0x10f698, 0x0b0b_0b0b), (0x10f69c, 0x0b0b_0b0b)]);

    // 3004 MHz (from 405 MHz seed 0x100030 / MR0 0x125 / MR7 0x700188 / MR8 0x800000).
    let mut last = LastEntries::default();
    let mut target = [0u8; TARGET_BYTES];
    let mut regs = |addr: u32| match addr {
        0x10f330 | 0x110330 => 0x0010_0030,
        0x10f334 => 0x0000_001b,
        0x110300 => 0x0000_0125,
        0x10f348 => 0x0070_0188,
        0x10f354 => 0x0080_0000,
        _ => 0,
    };
    target_entry(
        &block,
        &fb,
        &mut regs,
        &mut last,
        3_004_000,
        true,
        &mut target,
    )
    .unwrap();
    target_mode_registers(&block, &fb, &mut regs, &last, &mut target).unwrap();
    assert_eq!(get_u32(&target, 0x34), 0x105); // mclk_run.log:186
    assert_eq!(get_u32(&target, 0x4c), 0x10_0024); // mclk_run.log:88 (requires type_2 = true)
    put_u32(&mut target, 0x15c, 0x0070_0188);
    put_u32(&mut target, 0x160, 0x0080_0000);
    let mut sw = Vec::new();
    update_fb_register(
        flags,
        &mut target,
        &mut regs,
        &mut |r, v| sw.push((r, v)),
        0x354,
    );
    update_fb_register(
        flags,
        &mut target,
        &mut regs,
        &mut |r, v| sw.push((r, v)),
        0x348,
    );
    // MR7 bit 8 cleared by adjust_348 (vs mclk_run.log:191 0x700100 preserving bit 8).
    assert_eq!(sw, [(0x10f354, 0x0080_0003), (0x10f348, 0x0070_0000)]);

    // PLL limits and two-stage search against 405, 1502, and 3004 MHz.
    let (limits, lstatus) = PllLimits::gm200_from_vbios(image, clk_ptrs.pll_info_ptr());
    assert_eq!(lstatus, NvStatus::OK);
    let source = |id: u32| 27_000 + 1000 * id;
    let limit = |dom: u32, idx: u32| limits.get(dom, idx);
    let clk = ClockInputs {
        source_khz: &source,
        limit: &limit,
        sdm_extension: &|_| false,
        mem_type,
        clk_7d5: true,
    };
    let run_search = |khz: u32, fl: u32| {
        let mut outer = [0u8; CFG_BYTES];
        let mut first = [0u8; CFG_BYTES];
        put_u32(&mut outer, cfg::DOMAIN, 1);
        put_u32(&mut outer, cfg::TARGET, khz);
        put_u32(&mut outer, cfg::FLAGS, fl);
        put_u32(&mut outer, cfg::LINK, 1);
        put_u32(&mut first, cfg::DOMAIN, 0xe);
        let r = search_two_stage(&clk, &mut outer, &mut first);
        (
            r,
            [cfg::M, cfg::N, cfg::P, cfg::SDM].map(|o| get_u32(&outer, o)),
            [cfg::M, cfg::N, cfg::P, cfg::SDM].map(|o| get_u32(&first, o)),
        )
    };
    assert_eq!(run_search(405_000, 0).0, Err(NvStatus(0x0d)));
    assert_eq!(run_search(405_000, 4).0, Err(NvStatus(0x0d)));
    assert_eq!(
        run_search(1_502_000, 4),
        (Ok(1_502_003), [1, 19, 2, 0xf08], [1, 39, 7, 0])
    );
    assert_eq!(
        run_search(3_004_000, 0),
        (Ok(3_008_560), [1, 20, 1, 0], [1, 39, 7, 0])
    );
    assert_eq!(
        run_search(3_004_000, 4),
        (Ok(3_004_006), [1, 19, 1, 0xf08], [1, 39, 7, 0])
    );

    // Recorded nouveau PLL settings produce 405000 kHz and 3003984 kHz (mclk_down.log:5, mclk_run.log:76,213).
    let mut ref_405 = [0u8; CFG_BYTES];
    put_u32(&mut ref_405, cfg::DOMAIN, 0xe);
    put_u32(&mut ref_405, cfg::M, 1);
    put_u32(&mut ref_405, cfg::N, 29);
    put_u32(&mut ref_405, cfg::P, 2);
    ref_405[cfg::SDM_ON] = 1;
    put_u32(&mut ref_405, cfg::SDM, 0x1000);
    assert_eq!(config_khz(&clk, &mut ref_405, None), Ok(405_000));
}

/// Pins the Tesla M40 24 GB (VBIOS 84.00.56.00.03) 405 MHz and 3004 MHz memory clock entry,
/// timing, mode-register, and `memclk_switch` expectations without shipping the VBIOS image.
/// Every numeric input cites its offset in `inputs/m40_vbios.bin` (not in git) and its recorded
/// counterpart in `m40-recordings/`.
#[test]
fn tesla_m40_extracted_entries_match_recorded_registers() {
    use crate::gpu::memclk_switch::{update_fb_register, write_byte_lanes, FbFlags};
    use crate::le::idx::{put_u16, put_u32, u32 as get_u32};

    // Synthetic minimal image: memclk v0x11 at 0x80 (selector table at 0x74), timing v0x20 at
    // 0x180, meminfo v0x10 at 0x200. Only the fields of meminfo[7] (@0x4b4a), memclk[1]
    // (@0x7040, strap[7] @0x70a0), memclk[3] (@0x7116, strap[7] @0x7176), timing[4] (@0x72d6),
    // and timing[5] (@0x7309) are populated (extracted constants, not a ROM dump).
    let mut img = std::vec![0u8; 0x240];
    // Selector table (m40_vbios.bin @0x6fb4): [0xc858, 0xc96e, 0xca84].
    for (k, v) in [0xc858u32, 0xc96e, 0xca84].iter().enumerate() {
        put_u32(&mut img, 0x74 + k * 4, *v);
    }
    // memclk header (m40_vbios.bin @0x6fc0): ver 0x11, hdr 0x15, base 0x13, strap 0xb, 8 straps
    // (we store strap 0 only -> scnt=1, ecnt=2 for compactness).
    let mc = 0x80usize;
    img[mc..mc + 8].copy_from_slice(&[0x11, 0x15, 0x13, 0x0b, 0x01, 0x02, 0x00, 0x40]);
    put_u32(&mut img, mc + 0x10, 0x74);
    img[mc + 0x14] = 3;
    let stride = 0x13 + 0x0b;
    // Entry 0 = memclk[1] 0..540 MHz (m40_vbios.bin @0x7040, strap[7] @0x70a0 -> timing 0).
    let e0 = mc + 0x15;
    put_u16(&mut img, e0, 0);
    put_u16(&mut img, e0 + 2, 540);
    put_u32(&mut img, e0 + 4, 0xc858);
    img[e0 + 8] = 0x4d;
    put_u32(&mut img, e0 + 9, 0x0270_0205);
    put_u32(&mut img, e0 + 13, 0x004f_0044);
    img[e0 + 17] = 0x03;
    img[e0 + 18] = 0x32;
    img[e0 + 0x13..e0 + stride].copy_from_slice(&[
        0x00, 0x70, 0x98, 0x53, 0x0b, 0x04, 0x00, 0x01, 0xa4, 0x01, 0x00,
    ]);
    // Entry 1 = memclk[3] 1300..4100 MHz (m40_vbios.bin @0x7116, strap[7] @0x7176 -> timing 1).
    let e1 = e0 + stride;
    put_u16(&mut img, e1, 1300);
    put_u16(&mut img, e1 + 2, 4100);
    put_u32(&mut img, e1 + 4, 0xca84);
    img[e1 + 8] = 0x40;
    put_u32(&mut img, e1 + 9, 0x04fc_a050);
    put_u32(&mut img, e1 + 13, 0x00ff_00f2);
    img[e1 + 17] = 0x0b;
    img[e1 + 18] = 0x28;
    img[e1 + 0x13..e1 + stride].copy_from_slice(&[
        0x01, 0x30, 0x00, 0xf0, 0x00, 0x05, 0xdd, 0x0a, 0xd8, 0x01, 0x00,
    ]);

    // Timing table header (m40_vbios.bin @0x7204): ver 0x20, hdr 6, base 0x33, sub 0xc, 0 subs, 2 entries.
    let tm = 0x180usize;
    img[tm..tm + 6].copy_from_slice(&[0x20, 6, 0x33, 0x0c, 0, 2]);
    // Timing 0 = timing[4] (405 MHz, m40_vbios.bin @0x72d6; matches mclk_down.log:65-73,76-78).
    let t0_words: [u32; 11] = [
        0x040e_170a, // 0x10f290
        0x2421_0289, // 0x10f294 (CL=9, WL=5)
        0x8805_0411, // 0x10f298 (WR=5)
        0x2200_18ac, // 0x10f29c
        0x4361_8032, // 0x10f2a0
        0xa6b2_7092, // 0x10f2a4
        0x0100_860f, // 0x10f2a8
        0x0034_bc00, // 0x10f2ac (unchanged in logs)
        0x0a03_3900, // 0x10f2cc
        0x0000_0006, // 0x10f2e8 (unchanged in logs)
        0x0414_44a6, // 0x10f248
    ];
    for (k, w) in t0_words.iter().enumerate() {
        put_u32(&mut img, tm + 6 + k * 4, *w);
    }
    put_u16(&mut img, tm + 6 + 0x2c, 0x010a);
    img[tm + 6 + 0x2e..tm + 6 + 0x33].copy_from_slice(&[0xf0, 0xb4, 0x15, 0x55, 0x35]);
    // Timing 1 = timing[5] (3004 MHz, m40_vbios.bin @0x7309; matches mclk_run.log:137-145,174-176).
    let t1 = tm + 6 + 0x33;
    let t1_words: [u32; 11] = [
        0x175e_a744, // 0x10f290
        0x2506_4295, // 0x10f294 (CL=21, WL=5)
        0x8815_0800, // 0x10f298 (WR=21)
        0x2200_35ee, // 0x10f29c
        0x4363_0032, // 0x10f2a0
        0xa6b2_70e2, // 0x10f2a4
        0x0200_860f, // 0x10f2a8
        0x0034_bc00, // 0x10f2ac (unchanged in logs)
        0x120f_3900, // 0x10f2cc
        0x0000_0006, // 0x10f2e8 (unchanged in logs)
        0x931e_44a2, // 0x10f248
    ];
    for (k, w) in t1_words.iter().enumerate() {
        put_u32(&mut img, t1 + k * 4, *w);
    }
    put_u16(&mut img, t1 + 0x2c, 0x04cc);
    img[t1 + 0x2e..t1 + 0x33].copy_from_slice(&[0x91, 0xb4, 0x16, 0x66, 0x36]);

    // meminfo header + single record matching meminfo[7] (m40_vbios.bin @0x4b0c, @0x4b4a).
    let mi = 0x200usize;
    img[mi..mi + 5].copy_from_slice(&[0x10, 5, 7, 1, 0]);
    put_u32(&mut img, mi + 5, 0x1250_1773); // type 3 -> GDDR5 (8), hw_strap 7, ramcfg 7, r[0xd] 2

    let vbios = StrapVbios {
        flag_2c8: false,
        flag_2e7: false,
        meminfo: mi as u32,
        configs: 0,
        xlat: 0,
        xlat_max: 8,
        limit: u32::MAX,
        shift: 0,
    };
    let mut view = [0u8; STRAP_VIEW_BYTES];
    let mut configs = [FbConfig::default(); FB_CONFIGS];
    let mut parsed = [[0u8; MEMINFO_RECORD_BYTES]; 1];
    assert_eq!(
        map_strap(
            &img,
            &vbios,
            0x3f,
            7,
            &|| 0,
            0,
            &mut view,
            &mut configs,
            &mut parsed
        ),
        (7, 8, Ok(()))
    );
    let mem_type = get_u32(&view, view::SLOTS + 4);
    assert_eq!(mem_type, 8);
    // meminfo[7] top byte 0x12 has low 3 bits = 2 -> TimingInputs::type_2 MUST be true.
    assert_eq!(view[view::SLOTS + 0xd], 2);

    let pointers = TablePointers {
        memclk: mc as u32,
        timing: tm as u32,
        limit: u32::MAX,
        shift: 0,
    };
    let build = |type_2: bool| {
        let mut block = std::vec![0u8; STRAP_BLOCK_BYTES];
        let mut state = MemclkState::default();
        build_entries(
            &img,
            pointers,
            1,
            &|strap_arg| EntryInputs {
                strap_arg: strap_arg as u8,
                strap: 0,
                vbios_2c9: false,
                vbios_2d7: false,
                timing: TimingInputs {
                    type_2,
                    extended: false,
                },
            },
            &mut block,
            &mut state,
        );
        (block, state)
    };

    // Demonstrate why type_2 matters: false selects timing[5] byte 0x2e bits 5:4 (1 -> MR1=0x14),
    // true selects bits 7:6 (2 -> MR1=0x24, matching mclk_run.log:88).
    let (block_wrong, state_wrong) = build(false);
    let (block, state) = build(true);
    assert_eq!(state.count, 2);
    assert!(state.timing_filled);

    let run_target =
        |blk: &[u8], st: &MemclkState, khz: u32, mr0: u32, mr1: u32, mr7: u32, mr8: u32| {
            let fb = TargetInputs {
                mem_type,
                features: st.features,
                flags: st.flags,
                count: st.count,
                timing_filled: st.timing_filled,
                fb_8cf1: false,
                straps: 1,
                boot_strap: 0,
                gpu_fbpa_mask: 0x3f,
                strap_fbpa_mask: &|_| 0x3f,
                strap_mhz_limit: &|_| 0,
            };
            let mut last = LastEntries::default();
            let mut target = [0u8; TARGET_BYTES];
            let mut regs = |addr: u32| match addr {
                0x10f330 | 0x110330 => mr1,
                0x10f334 => 0x1b,
                0x110300 => mr0,
                0x10f348 => mr7,
                0x10f354 => mr8,
                _ => 0,
            };
            target_entry(blk, &fb, &mut regs, &mut last, khz, true, &mut target).unwrap();
            target_mode_registers(blk, &fb, &mut regs, &last, &mut target).unwrap();
            put_u32(&mut target, 0x15c, mr7);
            put_u32(&mut target, 0x160, mr8);
            let mut sw = Vec::new();
            let flags = FbFlags {
                features: st.features,
                fb_8cc0: false,
            };
            update_fb_register(
                flags,
                &mut target,
                &mut regs,
                &mut |r, v| sw.push((r, v)),
                0x354,
            );
            update_fb_register(
                flags,
                &mut target,
                &mut regs,
                &mut |r, v| sw.push((r, v)),
                0x348,
            );
            (target, sw)
        };

    // 3004 MHz with wrong type_2=false gives 0x100014 instead of recorded 0x100024.
    let (wrong_3004, _) = run_target(
        &block_wrong,
        &state_wrong,
        3_004_000,
        0x125,
        0x10_0030,
        0x70_0188,
        0x80_0000,
    );
    assert_eq!(get_u32(&wrong_3004, 0x4c), 0x10_0014);

    // 3004 MHz with type_2=true matches mclk_run.log (MR0=0x105, MR1=0x100024, MR8=0x800003)
    // and reproduces the adjust_348 bit-8 difference (0x700000 vs mclk_run.log:191 0x700100).
    let (t3004, sw3004) = run_target(
        &block, &state, 3_004_000, 0x125, 0x10_0030, 0x70_0188, 0x80_0000,
    );
    assert_eq!(get_u32(&t3004, 0x34), 0x105);
    assert_eq!(get_u32(&t3004, 0x4c), 0x10_0024);
    assert_eq!(sw3004, [(0x10f354, 0x80_0003), (0x10f348, 0x70_0000)]);
    assert_eq!(
        (0..11)
            .map(|k| get_u32(&t3004, 0xd4 + 4 * k))
            .collect::<Vec<_>>(),
        t1_words
    );

    // 405 MHz from 3004 MHz seed matches mclk_down.log / RECORDED (MR0=0x125, MR1=0x100030,
    // MR8=0x800000, 0x10f698/9c=0x0b0b0b0b) and reproduces adjust_348 bit-8 (0x700088 vs 0x700188).
    let (t405, sw405) = run_target(
        &block, &state, 405_000, 0x105, 0x10_0024, 0x70_0100, 0x80_0003,
    );
    assert_eq!(get_u32(&t405, 0x34), 0x125);
    assert_eq!(get_u32(&t405, 0x3c), 0x10_0024);
    assert_eq!(get_u32(&t405, 0x4c), 0x10_0030);
    assert_eq!(sw405, [(0x10f354, 0x80_0000), (0x10f348, 0x70_0088)]);
    assert_eq!(
        (0..11)
            .map(|k| get_u32(&t405, 0xd4 + 4 * k))
            .collect::<Vec<_>>(),
        t0_words
    );
    let mut lanes = Vec::new();
    write_byte_lanes(get_u32(&t405, 0x90), &mut |r, v| lanes.push((r, v)));
    assert_eq!(lanes, [(0x10f698, 0x0b0b_0b0b), (0x10f69c, 0x0b0b_0b0b)]);

    // prog_0 fields packed in entry bytes match mclk_down.log:8-14 / mclk_run.log:204-210.
    let e405 = &block[0..ENTRY_BYTES];
    assert_eq!(
        (get_u32(e405, 0xb0) & 0xffff, get_u32(e405, 0xb0) >> 16),
        (0x005, 0x001)
    );
    assert_eq!(e405[0xb4], 0x07);
    assert_eq!(&e405[0xb5..0xbb], &[4, 4, 0, 0, 0x0f, 4]);
    let e3004 = &block[ENTRY_BYTES..2 * ENTRY_BYTES];
    assert_eq!(
        (get_u32(e3004, 0xb0) & 0xffff, get_u32(e3004, 0xb0) >> 16),
        (0x050, 0x050)
    );
    assert_eq!(e3004[0xb4], 0x0f);
    assert_eq!(&e3004[0xb5..0xbb], &[2, 0x0f, 0, 0, 0x0f, 0x0f]);
}
