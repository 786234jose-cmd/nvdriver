extern crate std;
use super::*;
use crate::le::idx::{u16, u32};
use std::{vec, vec::Vec};

const C: usize = 0x20;
pub const DOMAIN: usize = 0x40;
pub const PROG: usize = 0xc0;
const NAFLL: usize = 0x340;
const ADC: usize = 0x400;
const FC: usize = 0x440;
const CAL: [(u8, i8, i8); ADC_COUNT] = [
    (0, -64, 15),
    (3, 63, -16),
    (4, 4, -4),
    (5, 5, -5),
    (6, 6, -6),
    (7, 7, -7),
    (8, 8, -8),
];

pub fn rom() -> Vec<u8> {
    let mut rom = vec![0; FC + 7 + 42 * 12];
    rom[..18].copy_from_slice(b"\xff\xb8BIT\0\0\x01\x0c\x06\x01\x56C\x02\x1c\0\x20\0");
    for (i, offset) in [DOMAIN, PROG, NAFLL, ADC, FC].into_iter().enumerate() {
        set::u32(&mut rom, C + 8 + 4 * i, offset as u32);
    }
    rom[DOMAIN..][..7].copy_from_slice(&[0x10, 7, 9, 10, 3, 0xe8, 3]);
    for (slot, first, last) in [(0, 0, 0), (2, 1, 1), (7, 2, 4)] {
        rom[DOMAIN + 7 + 9 * slot..][..3].copy_from_slice(&[1, first, last]);
    }
    rom[PROG..][..8].copy_from_slice(&[0x10, 8, 13, 23, 3, 4, 2, 1]);
    for (slot, freq) in [1912, 877, 810, 1080, 1325].into_iter().enumerate() {
        let row = &mut rom[PROG + 8 + 27 * slot..][..27];
        row[0] = if slot == 0 { 0xa0 } else { 1 };
        set::u16(row, 1, freq);
        row[25] = 9;
    }
    rom[NAFLL..][..6].copy_from_slice(&[0x10, 6, 15, 10, 0, 0]);
    rom[ADC..][..5].copy_from_slice(&[0x10, 9, 3, 9, 0x11]);
    rom[FC..][..7].copy_from_slice(&[0x10, 7, 42, 10, 100, 0, 1]);
    let domains = [1, 0, 0, 0, 0, 0, 0, 3, 5];
    let ids = [2, 3, 4, 5, 6, 7, 8, 0, 10];
    for (i, (domain, id)) in domains.into_iter().zip(ids).enumerate() {
        let row = &mut rom[NAFLL + 6 + 15 * i..][..15];
        row[..8].copy_from_slice(&[1, domain, id, 40, 0, i.min(6) as u8, 0xff, 27]);
        row[9] = 6;
        row[10] = i as u8;
        set::u16(row, 11, 405);
        set::u16(row, 13, 405);
        rom[FC + 7 + 42 * i..][..6].copy_from_slice(&[1, domain, id, 0xf2, 21, 3]);
    }
    for (i, id) in [3, 4, 5, 6, 7, 8, 0].into_iter().enumerate() {
        rom[ADC + 9 + 3 * i..][..3].copy_from_slice(&[2, 0, id]);
    }
    rom
}

fn parse(rom: &[u8]) -> Option<ClkTables<'_>> {
    ClkTables::parse(rom, 0, u32::MAX, 0)
}

fn encode(rom: &[u8], group: ClkGroup, cal: Option<&[(u8, i8, i8); ADC_COUNT]>) -> Vec<u8> {
    let mut out = vec![0x5a; group.set_window().len];
    parse(rom)
        .unwrap()
        .encode_set(group, &mut out, cal)
        .unwrap();
    out
}

#[test]
fn bit_checksum_and_boardobj_slots() {
    let mut rom = rom();
    assert!(parse(&rom).is_some());
    rom[11] = 0;
    assert!(parse(&rom).is_none());
    rom[11] = 0x56;
    // No padding, one extra padding row, and three padding rows, respectively.
    for (table, rows) in [(NAFLL, 9), (ADC, 10), (FC, 12)] {
        rom[table + 3] = rows;
        let first = table + usize::from(rom[table + 1]);
        let kind = rom[first];
        rom[first] = 0;
        assert!(parse(&rom).is_none());
        rom[first] = kind;
    }
    assert!(parse(&rom).is_some());
}

#[test]
fn controller_wire_fields() {
    let mut rom = rom();
    let row = &mut rom[FC + 7..][..42];
    set::u32(row, 6, 0x10d000);
    set::u32(row, 18, (-31250i32) as u32);
    set::u32(row, 22, 31250);
    set::u16(row, 26, 7);
    set::u16(row, 28, (-8i16) as u16);
    set::u16(row, 30, 5);
    set::u16(row, 32, (-6i16) as u16);
    row[34] = 0x35;
    set::u16(row, 35, 0x1234);
    row[38] = 0x46;
    set::u16(row, 39, 0x5678);
    let out = encode(&rom, ClkGroup::FreqController, None);
    let e = &out[FC_SET.header..];
    assert_eq!(u32(&out, 0x0c), 100);
    assert_eq!(&e[5..8], &[2, 2, 0]); // ID, mode, disable
    assert_eq!((u16(e, 0xc) as i16, u16(e, 0xe) as i16), (7, -8));
    assert_eq!((u16(e, 0x10) as i16, u16(e, 0x12) as i16), (5, -6));
    assert_eq!(u32(e, 0x24), 0x10d000);
    assert_eq!((u32(e, 0x30) as i32, u32(e, 0x34) as i32), (-31250, 31250));
    assert_eq!(&e[0x38..0x3b], &[21, 1, 0x46]); // slowdown, poison, BA monitor
    assert_eq!(u16(e, 0x3c), 0x5678);
    assert_eq!((e[0x3e], u16(e, 0x40)), (0x35, 0x1234));
}

#[test]
fn nafll_leaders_and_vf_ranges() {
    let mut rom = rom();
    rom[NAFLL + 6 + 3] = 0xe9; // vselect 1, hysteresis 10, upper bits set
    rom[NAFLL + 6 + 9] = 0xff; // Invalid DVCO VFE index
    let master = &mut rom[DOMAIN + 7..][..9];
    set::u16(master, 3, (-17i16) as u16);
    set::u16(master, 5, 25);
    master[8] = 0x81;
    let slave = &mut rom[DOMAIN + 7 + 9..][..9];
    slave[0] = 2; // XBAR, slave of GPC
    slave[8] = 1;
    rom[DOMAIN + 7 + 2 * 9 + 8] = 1; // MCLK has no NAFLL
    let mut nafll = encode(&rom, ClkGroup::Nafll, None);
    assert_eq!(u32(&nafll, 0x0c), 0x183); // XBAR, GPC slot 1, SYS, NVD
    let xbar = clk_entry(&mut nafll, NAFLL_SET, 0);
    assert_eq!(xbar[0x14], 1);
    assert_eq!(u16(xbar, 0x16), 10);
    assert_eq!(u16(xbar, 0x20), u16::MAX);
    assert_eq!(u32(xbar, 0x28), 1);
    assert_eq!(u32(clk_entry(&mut nafll, NAFLL_SET, 1), 0x28), 0x7e);
    assert_eq!(u32(clk_entry(&mut nafll, NAFLL_SET, 2), 0x28), 0);
    let mut domain = encode(&rom, ClkGroup::Domain, None);
    assert_eq!(u32(&domain, 0x0c), 0x87);
    let gpc = clk_entry(&mut domain, DOMAIN_SET, 0);
    assert_eq!(gpc[0x1e], 1);
    assert_eq!((u16(gpc, 0x28) as i16, u16(gpc, 0x2a) as i16), (-17, 25));
    assert_eq!(clk_entry(&mut domain, DOMAIN_SET, 1)[0x1e], 1);
    assert_eq!(clk_entry(&mut domain, DOMAIN_SET, 2)[0x1e], 0);
    let prog = encode(&rom, ClkGroup::Prog, None);
    assert_eq!(u16(&prog[PROG_SET.header..], 0x12), 127);
    let vf = encode(&rom, ClkGroup::VfPoint, None);
    assert_eq!(u32(&vf[VF_SET.header..], 8), 450_000);
    assert_eq!(u16(&vf[VF_SET.header + 128 * VF_SET.entry..], 6), 877);
}

#[test]
fn rejects_misplaced_fixed_domain_vf_programs() {
    let mclk = DOMAIN + 7 + 2 * 9;
    let disp = DOMAIN + 7 + 7 * 9;

    let mut no_mclk = rom();
    no_mclk[mclk] = 0; // Fixed MCLK, no master programs.
    no_mclk[disp + 1] = 1; // DISP programs 1..=4.
    assert!(parse(&no_mclk).is_none());

    let mut two_mclk = rom();
    two_mclk[mclk + 2] = 2; // MCLK programs 1..=2.
    two_mclk[disp + 1] = 3; // DISP programs 3..=4.
    assert!(parse(&two_mclk).is_none());
}

#[test]
fn adc_calibration_uses_id_and_vbios_flag() {
    let mut rom = rom();
    let out = encode(&rom, ClkGroup::Adc, Some(&CAL));
    assert_eq!(&out[0x0c..0x0e], &[1, 0]);
    let mut reversed = CAL;
    reversed.reverse();
    assert_eq!(encode(&rom, ClkGroup::Adc, Some(&reversed)), out);
    rom[ADC + 4] = 0x18; // Disable allowed, with svopDp bit 0 clear.
    rom[ADC + 9 + 2] = 0;
    rom[ADC + 9 + 6 * 3 + 2] = 3;
    let mut permuted = encode(&rom, ClkGroup::Adc, Some(&CAL));
    assert_eq!(&permuted[0x0c..0x0e], &[1, 1]);
    let e = clk_entry(&mut permuted, ADC_SET, 0);
    assert_eq!((e[4], e[0x18] as i8, e[0x19] as i8), CAL[0]);
    let parsed = parse(&rom).unwrap();
    for bad in [(3, -64, 15), (15, -64, 15), (0, -65, 15), (0, -64, 16)] {
        let mut cal = CAL;
        cal[0] = bad;
        assert_eq!(
            parsed.encode_set(ClkGroup::Adc, &mut permuted, Some(&cal)),
            None
        );
    }
}

#[test]
fn rejects_invalid_falcon_inputs() {
    let n = NAFLL + 6;
    let f = FC + 7;
    for (offset, bytes) in [
        (n + 2, &[0x12][..]),
        (n + 2, &[1]),
        (n + 2, &[0x0c]),
        (n + 2, &[3]), // Already used by GPC0.
        (n + 3, &[2]),
        (n + 6, &[0]),
        (n + 7, &[0x20]),
        (n + 10, &[9]),
        (n + 11, &[0, 0]),
        (n + 13, &[0, 0]),
        (ADC + 4, &[0x09]), // VBIOS slope/intercept calibration.
        (ADC + 4, &[0x29]), // Unsupported calibration type.
        (FC + 4, &[0, 0]),
        (f + 2, &[0x12]),
        (f + 18, &[1]),
        (f + 28, &[1]),
        (f + 30, &[0xff, 0xff]),
        (f + 32, &[1]),
        (PROG + 8 + 13, &[10]),
    ] {
        let mut rom = rom();
        rom[offset..][..bytes.len()].copy_from_slice(bytes);
        assert!(
            parse(&rom).is_none(),
            "accepted invalid field at {offset:#x}"
        );
    }
    let mut rom = rom();
    for i in 1..=6 {
        rom[n + 15 * i + 1] = 1;
    }
    assert!(parse(&rom).is_none());
}
