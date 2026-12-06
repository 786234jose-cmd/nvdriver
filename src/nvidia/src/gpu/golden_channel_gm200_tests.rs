use super::*;
use crate::gpu::pmu_vaspace_v1::{va_start, Layout};

fn mapped() -> (Space, GoldenMap) {
    let mut space = Space::new(LAYOUT).unwrap();
    let map = map_buffers(&mut space, &backings()).unwrap();
    (space, map)
}

const LAYOUT: Layout = Layout {
    big_page_shift: 16,
    instance_block: 0x5_8000_0000,
    directory: 0x5_8000_1000,
    table: 0x5_8002_0000,
};

fn backings() -> Backings {
    let s = Sizes::gm200_defaults();
    Backings {
        ctx: 0x5_8010_0000,
        ctx_bytes: 0x6_a500,
        bundle: 0x5_8020_0000,
        bundle_bytes: bundle_cb_bytes(&s),
        pagepool: 0x5_8021_0000,
        pagepool_bytes: DEFAULT_PAGEPOOL_BYTES,
        attrib: 0x5_8100_0000,
        attrib_bytes: attrib_cb_bytes(&s, 24),
    }
}

#[test]
fn engine_pointer_matches_nv027693rm() {
    // GV100 transcript: ctx at 0x1_00132000 gives 0x00132004 / 1.
    assert_eq!(engine_pointer(0x1_0013_2000), (0x0013_2004, 1));
    assert_eq!(engine_pointer(0x1ab_0000_0fff), (4, 0xab));
}

#[test]
fn m40_sizes() {
    let s = Sizes::gm200_defaults();
    assert_eq!(bundle_cb_bytes(&s), 0x3000);
    // 24 TPCs * (0x600 + 0x1800) * 32 bytes.
    assert_eq!(attrib_cb_bytes(&s, 24), 0x5a_0000);
    assert_eq!(DEFAULT_PAGEPOOL_BYTES >> 8, u64::from(s.info44));
}

#[test]
fn buffers_are_mapped_in_order_from_the_space_start() {
    let (space, g) = mapped();
    let start = va_start(16);
    assert_eq!(g.ctx_va, start);
    let b = g.buffers;
    assert_eq!(b.bundle_va, start + 0x6_b000);
    assert_eq!(b.pagepool_va, start + 0x6_e000);
    assert_eq!(b.attrib_va, start + 0x7_6000);
    assert_eq!(b.pagepool_bytes, 0x8000);
    assert_eq!(space.translate(b.attrib_va + 0x10), Some(0x5_8100_0010));
    assert_eq!(space.translate(g.ctx_va + 0x6_a4ff), Some(0x5_8016_a4ff));
}

#[test]
fn instance_block_has_root_limit_and_engine_pointer_only() {
    let (space, g) = mapped();
    let words = instance_words(&space, &g);
    let base = LAYOUT.instance_block;
    let offsets: [u64; 6] = [0x208, 0x20c, 0x204, 0x200, 0x210, 0x214];
    for (w, off) in words.iter().zip(offsets.iter()) {
        assert_eq!(w.0, base + off);
    }
    assert_eq!(words[4].1, (va_start(16) as u32) | 4);
    assert_eq!(words[5].1, 0);
    assert!(words.iter().all(|w| w.0 != base + 0xac));
}

#[test]
fn table_writes_cover_every_page() {
    let (space, _) = mapped();
    let mut n = 0u64;
    space
        .writes(|_, _| {
            n += 1;
            Ok(())
        })
        .unwrap();
    let pages = 0x6b + 0x3 + 0x8 + 0x5a0;
    assert_eq!(n, pages * 2 + 2);
}

#[test]
fn too_large_attrib_is_refused() {
    let mut b = backings();
    b.attrib_bytes = 0x400_0000;
    let mut space = Space::new(LAYOUT).unwrap();
    assert!(map_buffers(&mut space, &b).is_err());
}
