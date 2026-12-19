use super::*;

extern crate std;
use std::vec;
use std::vec::Vec;

/// A version 0x40 table at offset 0x10 of a synthetic image: header, `entries` (16 bytes each),
/// then `records` (16 bytes each, from [`rec_ptr`]).
struct Table {
    image: Vec<u8>,
    table: u32,
}

fn le16(v: u16) -> [u8; 2] {
    v.to_le_bytes()
}

/// One 16-byte entry: id, record pointer, register, words 1-2 (MHz), record count, words 3-4.
fn entry(id: u8, records: u16, w: [u16; 4], count: u8) -> Vec<u8> {
    let mut e = vec![id];
    e.extend_from_slice(&le16(records));
    e.extend_from_slice(&0x0013_2000u32.to_le_bytes());
    e.extend_from_slice(&le16(w[0]));
    e.extend_from_slice(&le16(w[1]));
    e.push(count);
    e.extend_from_slice(&le16(w[2]));
    e.extend_from_slice(&le16(w[3]));
    e
}

/// One 16-byte record: four MHz words, six bytes, flags.
fn record(w: [u16; 4], b: [u8; 6], flags: u16) -> Vec<u8> {
    let mut r = Vec::new();
    for x in w {
        r.extend_from_slice(&le16(x));
    }
    r.extend_from_slice(&b);
    r.extend_from_slice(&le16(flags));
    r
}

fn table(version: u8, entries: &[Vec<u8>], records: &[Vec<u8>]) -> Table {
    let table = 0x10u32;
    let mut image = vec![0u8; table as usize];
    image.extend_from_slice(&[version, 5, 0x10, entries.len() as u8, 0x10]);
    for e in entries {
        image.extend_from_slice(e);
    }
    for r in records {
        image.extend_from_slice(r);
    }
    Table { image, table }
}

/// Record pointer of record `n` in a table with `entries` entries.
fn rec_ptr(entries: usize, n: usize) -> u16 {
    (0x10 + 5 + 16 * entries + 16 * n) as u16
}

#[test]
fn defaults_fill_domain_zero_only() {
    let l = PllLimits::with_defaults();
    for (index, value) in DOMAIN0_DEFAULTS {
        assert_eq!(l.get(0, index), value, "index {index:#x}");
    }
    assert!(l.has_domain(0));
    assert!(!l.has_domain(1));
    // Indices _nv020544rm leaves unset read 0.
    for index in [0x15, 0x16, 0x17, 0x18, 0x19] {
        assert_eq!(l.get(0, index), 0);
    }
}

#[test]
fn a_domain_without_an_array_reads_domain_zero() {
    let l = PllLimits::with_defaults();
    assert_eq!(l.get(0xe, 2), 1_000_000);
    assert_eq!(l.get(1, 0x11), 0x3f);
    // Out of range index: 0.
    assert_eq!(l.get(0, MAX_INDEX + 1), 0);
}

#[test]
fn first_write_allocates_a_zeroed_array_even_out_of_range() {
    let mut l = PllLimits::with_defaults();
    l.set(1, 5, 42);
    assert_eq!(l.get(1, 5), 42);
    // Other indices of domain 1 are now 0, not domain 0's defaults.
    assert_eq!(l.get(1, 2), 0);
    // An out-of-range write still creates the array (and stores nothing).
    l.set(0xe, MAX_INDEX + 1, 7);
    assert!(l.has_domain(0xe));
    assert_eq!(l.get(0xe, 2), 0);
}

#[test]
fn entry_ids_map_to_domains() {
    for (id, domain) in [
        (4, 1),
        (7, 10),
        (8, 0xb),
        (0xa, 0xc),
        (0xb, 0xd),
        (0xc, 0xe),
        (0xd, 3),
        (0xe, 0x10),
        (0xf, 0x11),
        (0x41, 8),
        (0x42, 9),
        (0x80, 4),
        (0x81, 5),
        (0x82, 6),
        (0x83, 7),
    ] {
        assert_eq!(domain_for_entry_id(id), domain, "id {id:#x}");
    }
    for id in [0, 1, 2, 3, 5, 6, 9, 0x10, 0x40, 0x43, 0x7f, 0x84, 0xff] {
        assert_eq!(domain_for_entry_id(id), 0, "id {id:#x}");
    }
}

#[test]
fn version_0x40_entry_and_records_land_where_stock_puts_them() {
    let t = table(
        0x40,
        &[
            entry(0x04, rec_ptr(2, 0), [250, 200, 1771, 1800], 2),
            entry(0x99, rec_ptr(2, 0), [1, 1, 1, 1], 1), // unknown id: skipped
        ],
        &[
            record([2000, 4000, 150, 250], [1, 0xff, 8, 0xfe, 2, 0x3f], 0),
            record(
                [900, 1800, 25, 60],
                [3, 0x1f, 9, 0x7f, 4, 0x20],
                0x200 | 0x155,
            ),
        ],
    );
    let mut l = PllLimits::with_defaults();
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
    let d = 1;
    // Entry words.
    assert_eq!(l.get(d, 0x13), 250_000);
    assert_eq!(l.get(d, 0x12), 200_000);
    assert_eq!(l.get(d, 0x1c), 1_771_000);
    assert_eq!(l.get(d, 0x1d), 1_800_000);
    // Record 0 at even indices, record 1 at odd ones.
    let want = [
        (0, 2_000_000),
        (2, 4_000_000),
        (4, 150_000),
        (6, 250_000),
        (8, 1),
        (10, 0xff),
        (0xc, 8),
        (0xe, 0xfe),
        (1, 900_000),
        (3, 1_800_000),
        (5, 25_000),
        (7, 60_000),
        (9, 3),
        (0xb, 0x1f),
        (0xd, 9),
        (0xf, 0x7f),
    ];
    for (index, value) in want {
        assert_eq!(l.get(d, index), value, "index {index:#x}");
    }
    // 0x10/0x11: the last record's bytes 4/5.
    assert_eq!(l.get(d, 0x10), 4);
    assert_eq!(l.get(d, 0x11), 0x20);
    // Flags: record 0 has no bit 9 (index 0x1a untouched), record 1 stores 0x155 at 0x1b.
    assert_eq!(l.get(d, 0x1a), 0);
    assert_eq!(l.get(d, 0x1b), 0x155);
    // The unknown id wrote nothing; domain 0 keeps its defaults.
    for (index, value) in DOMAIN0_DEFAULTS {
        assert_eq!(l.get(0, index), value);
    }
}

#[test]
fn header_checks_stop_the_parse_but_report_success() {
    let good = || {
        table(
            0x40,
            &[entry(0x0c, rec_ptr(1, 0), [27, 27, 0, 0], 1)],
            &[record([600, 1200, 25, 75], [1, 0xff, 8, 0xff, 1, 0x3f], 0)],
        )
    };
    let t = good();
    let mut l = PllLimits::with_defaults();
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
    assert_eq!(l.get(0xe, 2), 1_200_000);

    // Header size < 5, entry size < 9, record size < 0xe, count >= 0x20.
    for (byte, value) in [(1usize, 4u8), (2, 8), (4, 0xd), (3, 0x20)] {
        let mut t = good();
        t.image[t.table as usize + byte] = value;
        let mut l = PllLimits::with_defaults();
        assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
        assert!(!l.has_domain(0xe), "header byte {byte} = {value:#x}");
    }
}

#[test]
fn record_size_0xe_has_no_flags_word() {
    // Records of 14 bytes ("4w6b"): a set bit 9 in what would be the flags word is not read.
    let mut t = table(
        0x40,
        &[entry(0x04, rec_ptr(1, 0), [1, 1, 0, 0], 1)],
        &[record([1, 2, 3, 4], [5, 6, 7, 8, 9, 10], 0x2ff)],
    );
    t.image[t.table as usize + 4] = 0xe;
    let mut l = PllLimits::with_defaults();
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
    assert_eq!(l.get(1, 6), 4000);
    assert_eq!(l.get(1, 0x1a), 0);
}

#[test]
fn unreadable_records_cut_the_entry_short() {
    // Record pointer past the image: the entry words are kept, no record limits are written.
    let t = table(0x40, &[entry(0x04, 0xfff0, [250, 200, 0, 0], 1)], &[]);
    let mut l = PllLimits::with_defaults();
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
    assert_eq!(l.get(1, 0x13), 250_000);
    assert_eq!(l.get(1, 0), 0);
}

#[test]
fn table_versions() {
    let mut l = PllLimits::with_defaults();
    assert_eq!(l.apply_pll_info_table(&[0x40; 4], 0), NO_TABLE);
    let t = table(0x50, &[], &[]);
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NOT_PORTED);
    let t = table(0x51, &[], &[]);
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), BAD_VERSION);
    let t = table(0x30, &[], &[]);
    assert_eq!(l.apply_pll_info_table(&t.image, t.table), NvStatus::OK);
    // Table offset past the image: nothing to read.
    assert_eq!(l.apply_pll_info_table(&t.image, 0x1000), NvStatus::OK);
    assert_eq!(l, PllLimits::with_defaults());
}

/// A real Tesla M40 24 GB VBIOS (84.00.56.00.03, `10de:17fd` / `10de:1173`). The image is
/// NVIDIA's and is not in the repository: set `NV_RS_GM200_VBIOS` to a dump of it (a GPU-Z
/// dump's 0x800-byte `NVGI` header is skipped).
///
/// Expected values: the M40's memory PLL (entry id 4, domain 1, register 0x132000) and
/// reference PLL (entry id 0xc, domain 0xe, register 0x132020), decoded from the same dump by
/// hand following the layout above.
#[test]
#[ignore = "requires a Tesla M40 VBIOS dump in NV_RS_GM200_VBIOS"]
fn tesla_m40_pll_info_table() {
    use crate::gpu::rom_bit::{find_bit_token, locate, parse_bit_clock_ptrs, BitTokenId};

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
    let clock = find_bit_token(image, bit, BitTokenId::Clock)
        .unwrap()
        .unwrap();
    let table = parse_bit_clock_ptrs(image, &clock).unwrap().pll_info_ptr();
    assert_eq!(table, 0x4d19);
    assert_eq!(
        &image[table as usize..table as usize + 5],
        &[0x40, 5, 0x10, 0xd, 0x10]
    );

    let (l, status) = PllLimits::gm200_from_vbios(image, table);
    assert_eq!(status, NvStatus::OK);

    // Memory PLL (domain 1).
    for (index, value) in [
        (0, 2_000_000),
        (2, 4_000_000),
        (4, 150_000),
        (6, 250_000),
        (8, 1),
        (10, 0xff),
        (0xc, 8),
        (0xe, 0xff),
        (0x10, 1),
        (0x11, 0x3f),
        (0x12, 200_000),
        (0x13, 250_000),
        (0x1c, 0),
        (0x1d, 0),
        (1, 0), // one record: odd indices stay 0
    ] {
        assert_eq!(l.get(1, index), value, "MPLL index {index:#x}");
    }
    // Reference PLL (domain 0xe), fed by the 27 MHz crystal.
    for (index, value) in [
        (0, 600_000),
        (2, 1_200_000),
        (4, 25_000),
        (6, 75_000),
        (8, 1),
        (10, 0xff),
        (0xc, 8),
        (0xe, 0xff),
        (0x10, 1),
        (0x11, 0x3f),
        (0x12, 27_000),
        (0x13, 27_000),
    ] {
        assert_eq!(l.get(0xe, index), value, "REFPLL index {index:#x}");
    }
    // 13 entries, all with known ids: domains 1, 3..=0xe.
    for domain in [1, 3, 4, 5, 6, 7, 8, 9, 0xa, 0xb, 0xc, 0xd, 0xe] {
        assert!(l.has_domain(domain), "domain {domain:#x}");
    }
}

/// The Tesla M40's memory PLL limits, as [`PllLimits::gm200_from_vbios`] reads them from its
/// VBIOS (values, not the image), fed to the ported two-stage search (`mclk_pll`).
///
/// Expected \[A-emu\]: the original `_nv019852rm` run in Unicorn with the same limits by
/// `tools/m40_mclk_search_oracle.py` (output `reports/m40-mclk-search.txt`; harness of
/// `tools/generate_mclk_pll_oracle.py`, 27 MHz source for source id 0, GDDR5 = mem type 8):
/// stock P0 1502 MHz is reached through the 27 MHz crystal → reference PLL (M1 N39 P7, 150.4 MHz)
/// → memory PLL (M1 N20 P2, or N19 and fraction 0xf08 in fractional mode). Clock object +0x7d5
/// is 1 on GM200 (clock property setter `_nv005774rm`, emulated); with it clear nothing fits.
/// Targets below the reference PLL's 1.2 GHz VCO maximum take the single-PLL search instead.
#[test]
fn tesla_m40_limits_reach_stock_p0_memory_clock() {
    use crate::gpu::mclk_pll::{cfg, search_two_stage, ClockInputs, CFG_BYTES};
    use crate::le::idx::{put_u32, u32 as get};

    let mut l = PllLimits::with_defaults();
    for (domain, values) in [
        (
            1u32,
            [
                (0u32, 2_000_000u32),
                (2, 4_000_000),
                (4, 150_000),
                (6, 250_000),
                (8, 1),
                (10, 0xff),
                (0xc, 8),
                (0xe, 0xff),
                (0x10, 1),
                (0x11, 0x3f),
                (0x12, 200_000),
                (0x13, 250_000),
            ],
        ),
        (
            0xe,
            [
                (0, 600_000),
                (2, 1_200_000),
                (4, 25_000),
                (6, 75_000),
                (8, 1),
                (10, 0xff),
                (0xc, 8),
                (0xe, 0xff),
                (0x10, 1),
                (0x11, 0x3f),
                (0x12, 27_000),
                (0x13, 27_000),
            ],
        ),
    ] {
        for (index, value) in values {
            l.set(domain, index, value);
        }
    }

    let run = |target: u32, flags: u32, clk_7d5: bool| {
        let source = |id: u32| 27_000 + 1000 * id;
        let limit = |domain: u32, index: u32| l.get(domain, index);
        let clk = ClockInputs {
            source_khz: &source,
            limit: &limit,
            sdm_extension: &|_| false,
            mem_type: 8,
            clk_7d5,
        };
        let mut outer = [0u8; CFG_BYTES];
        let mut first = [0u8; CFG_BYTES];
        put_u32(&mut outer, cfg::DOMAIN, 1);
        put_u32(&mut outer, cfg::TARGET, target);
        put_u32(&mut outer, cfg::FLAGS, flags);
        put_u32(&mut outer, cfg::LINK, 1);
        put_u32(&mut first, cfg::DOMAIN, 0xe);
        let result = search_two_stage(&clk, &mut outer, &mut first);
        let coeffs = |c: &[u8; CFG_BYTES]| {
            [cfg::M, cfg::N, cfg::P, cfg::PRE, cfg::SDM].map(|off| get(c, off))
        };
        (result, coeffs(&outer), outer[cfg::SDM_ON], coeffs(&first))
    };

    // Integer mode: 27 MHz * 39 / 7 = 150.43 MHz; * 20 / 2 = 1504.28 MHz.
    assert_eq!(
        run(1_502_000, 0, true),
        (Ok(1_504_280), [1, 20, 2, 1, 0], 0, [1, 39, 7, 1, 0])
    );
    // Fractional mode: N 19 and fraction 0xf08 give 1502.003 MHz.
    assert_eq!(
        run(1_502_000, 4, true),
        (Ok(1_502_003), [1, 19, 2, 1, 0xf08], 1, [1, 39, 7, 1, 0])
    );
    // +0x7d5 clear, or a target for the single-PLL search: nothing fits (0x0d).
    assert_eq!(run(1_502_000, 0, false).0, Err(NvStatus(0xd)));
    assert_eq!(run(810_000, 0, true).0, Err(NvStatus(0xd)));
    assert_eq!(run(405_000, 4, true).0, Err(NvStatus(0xd)));
}

/// Cross-checks `mclk_pll::search_two_stage` at 3004 MHz (`nvidia-smi` / `mclk.py` unit, matching
/// VBIOS `memclk[3]` 1300..4100 MHz at `m40_vbios.bin @0x7116`) and checks the recorded nouveau
/// PLL coefficients from `mclk_down.log:5` (405 MHz) and `mclk_run.log:76,213` (3004 MHz) via
/// `mclk_pll::config_khz`.
///
/// Unproven: whether stock 580 calls `_nv019852rm` with `1_502_000` (P2=2) or `3_004_000` (P2=1)
/// on the M40 (see `docs/m40-vbios-crosscheck.md`).
#[test]
fn tesla_m40_limits_at_3004_mhz_and_recorded_pll_outputs() {
    use crate::gpu::mclk_pll::{cfg, config_khz, search_two_stage, ClockInputs, CFG_BYTES};
    use crate::le::idx::{put_u32, u32 as get};

    let mut l = PllLimits::with_defaults();
    // M40 VBIOS PLL info table @0x4d19 (entry ids 4 and 0xc, records @0x4e0e and @0x4e1e).
    for (domain, values) in [
        (
            1u32,
            [
                (0u32, 2_000_000u32),
                (2, 4_000_000),
                (4, 150_000),
                (6, 250_000),
                (8, 1),
                (10, 0xff),
                (0xc, 8),
                (0xe, 0xff),
                (0x10, 1),
                (0x11, 0x3f),
                (0x12, 200_000),
                (0x13, 250_000),
            ],
        ),
        (
            0xe,
            [
                (0, 600_000),
                (2, 1_200_000),
                (4, 25_000),
                (6, 75_000),
                (8, 1),
                (10, 0xff),
                (0xc, 8),
                (0xe, 0xff),
                (0x10, 1),
                (0x11, 0x3f),
                (0x12, 27_000),
                (0x13, 27_000),
            ],
        ),
    ] {
        for (index, value) in values {
            l.set(domain, index, value);
        }
    }

    let source = |id: u32| 27_000 + 1000 * id;
    let limit = |domain: u32, index: u32| l.get(domain, index);
    let run = |target: u32, flags: u32, clk_7d5: bool| {
        let clk = ClockInputs {
            source_khz: &source,
            limit: &limit,
            sdm_extension: &|_| false,
            mem_type: 8,
            clk_7d5,
        };
        let mut outer = [0u8; CFG_BYTES];
        let mut first = [0u8; CFG_BYTES];
        put_u32(&mut outer, cfg::DOMAIN, 1);
        put_u32(&mut outer, cfg::TARGET, target);
        put_u32(&mut outer, cfg::FLAGS, flags);
        put_u32(&mut outer, cfg::LINK, 1);
        put_u32(&mut first, cfg::DOMAIN, 0xe);
        let result = search_two_stage(&clk, &mut outer, &mut first);
        let coeffs =
            |c: &[u8; CFG_BYTES]| [cfg::M, cfg::N, cfg::P, cfg::PRE, cfg::SDM].map(|o| get(c, o));
        (result, coeffs(&outer), outer[cfg::SDM_ON], coeffs(&first))
    };

    // Above MPLL vco_min (2 GHz), clk_7d5 does not halve the target: P2 stays 1 and stock puts
    // SDM on MPLL (contrast mclk.py's nouveau pll_calc_hiclk, which puts SDM on REFPLL).
    for clk_7d5 in [false, true] {
        assert_eq!(
            run(3_004_000, 0, clk_7d5),
            (Ok(3_008_560), [1, 20, 1, 1, 0], 0, [1, 39, 7, 1, 0])
        );
        assert_eq!(
            run(3_004_000, 4, clk_7d5),
            (Ok(3_004_006), [1, 19, 1, 1, 0xf08], 1, [1, 39, 7, 1, 0])
        );
    }
    // 405 MHz is below REFPLL vco_max (1.2 GHz): two-stage search refuses it for all flags.
    for flags in [0, 4] {
        for clk_7d5 in [false, true] {
            assert_eq!(run(405_000, flags, clk_7d5).0, Err(NvStatus(0x0d)));
        }
    }

    // Verify the recorded nouveau PLL outputs from mclk_down.log:5 and mclk_run.log:76,213.
    let clk = ClockInputs {
        source_khz: &source,
        limit: &limit,
        sdm_extension: &|_| false,
        mem_type: 8,
        clk_7d5: true,
    };
    let mut ref_405 = [0u8; CFG_BYTES];
    put_u32(&mut ref_405, cfg::DOMAIN, 0xe);
    put_u32(&mut ref_405, cfg::M, 1);
    put_u32(&mut ref_405, cfg::N, 29);
    put_u32(&mut ref_405, cfg::P, 2);
    ref_405[cfg::SDM_ON] = 1;
    put_u32(&mut ref_405, cfg::SDM, 0x1000); // 0x132030=0x10000003, 0x132034=0x0b341000
    assert_eq!(config_khz(&clk, &mut ref_405, None), Ok(405_000));

    let mut ref_3004 = [0u8; CFG_BYTES];
    put_u32(&mut ref_3004, cfg::DOMAIN, 0xe);
    put_u32(&mut ref_3004, cfg::M, 1);
    put_u32(&mut ref_3004, cfg::N, 41);
    put_u32(&mut ref_3004, cfg::P, 6);
    ref_3004[cfg::SDM_ON] = 1;
    put_u32(&mut ref_3004, cfg::SDM, 0x071c); // 0x132030=0x071c0003, 0x132034=0x0b34071c
    assert_eq!(config_khz(&clk, &mut ref_3004, None), Ok(187_749));

    let mut mpll_3004 = [0u8; CFG_BYTES];
    put_u32(&mut mpll_3004, cfg::DOMAIN, 1);
    put_u32(&mut mpll_3004, cfg::M, 1);
    put_u32(&mut mpll_3004, cfg::N, 16);
    put_u32(&mut mpll_3004, cfg::P, 1);
    put_u32(&mut mpll_3004, cfg::LINK, 1);
    assert_eq!(
        config_khz(&clk, &mut mpll_3004, Some(&mut ref_3004)),
        Ok(3_003_984)
    );
}
