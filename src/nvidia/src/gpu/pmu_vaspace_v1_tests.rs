use super::*;
use crate::gpu::legacy_hal::mmu_v1::{decode_pde_multi, decode_pte};
use crate::gpu::pmu_surface_size::{body, super_surface, Body};
extern crate std;
use std::vec::Vec;

const LAYOUT: Layout = Layout {
    big_page_shift: 16,
    instance_block: 0x5_9900_0000,
    directory: 0x5_9900_1000,
    table: 0x5_9902_0000,
};

#[test]
fn start_and_sizes_follow_the_big_page() {
    assert_eq!(va_start(16), 0x400_0000);
    assert_eq!(va_start(17), 0x800_0000);
    assert_eq!(va_limit(16), 0x23ff_ffff);
    assert_eq!(directory_bytes(16), 0x1000);
    assert_eq!(directory_bytes(17), 0x1000);
    assert_eq!(table_bytes(16), 0x2_0000);
    assert_eq!(table_bytes(17), 0x4_0000);
}

#[test]
fn gm200_super_surface_is_nv052176() {
    assert_eq!(body(GM200_CHIP_WORD), Body::Nv052176);
    assert_eq!(super_surface(GM200_CHIP_WORD, || false).bytes, 0x7_9500);
}

#[test]
fn bad_layouts_are_refused() {
    assert!(Space::new(Layout {
        big_page_shift: 12,
        ..LAYOUT
    })
    .is_err());
    assert!(Space::new(Layout {
        table: LAYOUT.table + 8,
        ..LAYOUT
    })
    .is_err());
    assert!(Space::new(Layout {
        directory: 1 << 37,
        ..LAYOUT
    })
    .is_err());
}

#[test]
fn instance_words_hold_root_and_limit() {
    for shift in [16u8, 17] {
        let space = Space::new(Layout {
            big_page_shift: shift,
            ..LAYOUT
        })
        .unwrap();
        let w = space.instance_words();
        let base = LAYOUT.instance_block;
        assert_eq!(w[0], (base + 0x208, va_limit(shift) as u32 | 0xfff));
        assert_eq!(w[1], (base + 0x20c, 0));
        assert_eq!(w[2], (base + 0x204, 5));
        let big64 = if shift == 16 { 1 << 11 } else { 0 };
        assert_eq!(w[3], (base + 0x200, 0x9900_1000 | big64));
    }
}

#[test]
fn surfaces_map_back_to_back_and_entries_decode() {
    let mut space = Space::new(LAYOUT).unwrap();
    let surface = super_surface(GM200_CHIP_WORD, || false).bytes;
    let a = space.map(0x5_9a00_0000, surface, Backing::Video).unwrap();
    let b = space.map(0x1_2345_6000, 0x19d0, Backing::System).unwrap();
    assert_eq!(a, 0x400_0000);
    assert_eq!(b, 0x407_a000);
    assert_eq!(space.translate(a + 0x7_94ff), Some(0x5_9a07_94ff));
    assert_eq!(space.translate(b + 0x1000), Some(0x1_2345_7000));
    assert_eq!(space.translate(b + 0x2000), None);

    let mut writes = Vec::new();
    space
        .writes(|addr, value| {
            writes.push((addr, value));
            Ok(())
        })
        .unwrap();
    // 0x7a pages of the surface, two of the buffer, the directory entry.
    assert_eq!(writes.len(), 2 * (0x7a + 2 + 1));
    let entry = |addr: u64| {
        let low = writes.iter().find(|w| w.0 == addr).unwrap().1;
        let high = writes.iter().find(|w| w.0 == addr + 4).unwrap().1;
        u64::from(high) << 32 | u64::from(low)
    };
    let first = decode_pte(entry(LAYOUT.table));
    assert!(first.valid && !first.volatile);
    assert_eq!(first.aperture, PteAperture::VideoMemory);
    assert_eq!(first.phys_addr, 0x5_9a00_0000);
    let last = decode_pte(entry(LAYOUT.table + 0x79 * 8));
    assert_eq!(last.phys_addr, 0x5_9a07_9000);
    let system = decode_pte(entry(LAYOUT.table + 0x7b * 8));
    assert!(system.valid && system.volatile);
    assert_eq!(system.aperture, PteAperture::SysMemCoh);
    assert_eq!(system.phys_addr, 0x1_2345_7000);
    // Index 1: the start is one span.
    let pde = decode_pde_multi(entry(LAYOUT.directory + 8));
    assert_eq!(pde.aperture_big, PdeAperture::Invalid);
    assert_eq!(pde.aperture_small, PdeAperture::VideoMemory);
    assert_eq!(pde.addr_small, LAYOUT.table);
    assert!(writes.iter().all(|w| w.0 != LAYOUT.directory));
}

#[test]
fn mappings_past_the_span_or_the_count_are_refused() {
    let mut space = Space::new(LAYOUT).unwrap();
    assert!(space.map(0x1000, 0x400_0001, Backing::Video).is_err());
    assert!(space.map(0x1001, 0x1000, Backing::Video).is_err());
    assert!(space.map(1 << 37, 0x1000, Backing::Video).is_err());
    for _ in 0..MAPPINGS {
        space.map(0x1000, 0x1000, Backing::Video).unwrap();
    }
    assert!(space.map(0x1000, 0x1000, Backing::Video).is_err());
}
