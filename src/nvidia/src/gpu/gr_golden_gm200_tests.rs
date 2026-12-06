use super::*;

struct Recorder {
    writes: [(u32, u32); 64],
    count: usize,
}

impl Io for Recorder {
    fn read32(&mut self, _offset: u32) -> u32 {
        0
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.writes[self.count] = (offset, value);
        self.count += 1;
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

impl Recorder {
    fn new() -> Self {
        Self {
            writes: [(0, 0); 64],
            count: 0,
        }
    }
    fn got(&self) -> &[(u32, u32)] {
        &self.writes[..self.count]
    }
}

fn one_gpc() -> Geometry {
    let mut g = Geometry {
        gpc_count: 1,
        max_ppc_per_gpc: 2,
        max_tpc_per_ppc: 2,
        ..Geometry::default()
    };
    g.ppc_count[0] = 2;
    g.ppc_tpcs[0] = [2, 1, 0, 0];
    g
}

#[test]
fn gm200_defaults_match_nv031721rm() {
    let s = Sizes::gm200_defaults();
    assert_eq!((s.info10, s.info14, s.info0c), (0x400, 0x400, 0x600));
    assert_eq!((s.info1c, s.info18), (0x1000, 0x1800));
    assert_eq!(
        (s.info34, s.info38, s.info3c, s.info44),
        (0x30, 0x780, 0x780, 0x80)
    );
}

#[test]
fn clamp_matches_nv033723rm() {
    let mut s = Sizes::gm200_defaults();
    s.clamp(2);
    assert_eq!(s, Sizes::gm200_defaults());
    s.clamp(0x40); // limit 0x3ff
    assert_eq!((s.info0c, s.info14), (0x3ff, 0x3ff));
    assert_eq!((s.info18, s.info1c), (0x3fc, 0x3fc));
    let mut z = Sizes::gm200_defaults();
    z.clamp(0);
    assert_eq!(z, Sizes::gm200_defaults());
}

#[test]
fn pagepool_size_zero_when_equal_to_info44() {
    let s = Sizes::gm200_defaults();
    assert_eq!(pagepool_size(0x8000, &s), 0);
    assert_eq!(pagepool_size(0x4000, &s), 0x40);
}

#[test]
fn commit_writes_decoded_sequence() {
    let mut io = Recorder::new();
    let buffers = Buffers {
        pagepool_va: 0x1_0020_0000,
        pagepool_bytes: 0x4000,
        bundle_va: 0x1_0000_6000,
        attrib_va: 0x1_0100_0000,
    };
    let g = one_gpc();
    assert!(commit_global_buffers(
        &mut io,
        &buffers,
        &Sizes::gm200_defaults(),
        &g
    ));
    let ppc0 = 0x50_3000;
    let ppc1 = 0x50_3200;
    let expected: &[(u32, u32)] = &[
        // page pool
        (0x40_800c, 0x0100_2000),
        (0x40_8010, 0x8000_0040),
        (0x41_9004, 0x0100_2000),
        (0x41_9008, 0x40),
        (0x40_64cc, 0x8000_0040),
        (0x41_8e30, 0x8000_0040),
        // bundle
        (0x40_8004, 0x0100_0060),
        (0x40_8008, 0x8000_0030),
        (0x41_8e24, 0x0100_0060),
        (0x41_8e28, 0x8000_0030),
        (0x40_64c8, 0x0180_0780),
        // attribute base
        (0x41_8810, 0x8010_1000),
        (0x41_9848, 0x1010_1000),
        (0x41_9c2c, 0x1010_1000),
        // attribute sizes
        (0x40_5830, 0x0400_1000),
        (0x40_64c4, 0x0400_ffff),
        // PPC 0: 2 TPCs; beta 0x800, alpha 0x2000, alpha base 3 * 0x600
        (ppc0 + 0xc0, 0x800),
        (ppc0 + 0xf4, 0),
        (ppc0 + 0xe4, 0x2000),
        (ppc0 + 0xf8, 0x1200),
        (0x41_8ea0, (0x2aa << 16) | 0x800),
        // PPC 1: 1 TPC
        (ppc1 + 0xc0, 0x400),
        (ppc1 + 0xf4, 0xc00),
        (ppc1 + 0xe4, 0x1000),
        (ppc1 + 0xf8, 0x1200 + 0x3000),
        (0x41_8ea4, (0x155 << 16) | 0x400),
    ];
    assert_eq!(io.got(), expected);
}

#[test]
fn beta_for_max_tpcs_uses_max_and_gpc_stride_is_max_ppc() {
    let mut io = Recorder::new();
    let mut g = one_gpc();
    g.gpc_count = 2;
    g.ppc_count[1] = 1;
    g.ppc_tpcs[1] = [1, 0, 0, 0];
    g.max_ppc_per_gpc = 3;
    g.beta_for_max_tpcs = true;
    commit_attrib(&mut io, &Sizes::gm200_defaults(), &g);
    let got = io.got();
    // PPC 1 of GPC 0 has one TPC but beta is sized for two.
    assert_eq!(got[7], (0x50_3200 + 0xc0, 0x800));
    assert_eq!(got[8], (0x50_3200 + 0xf4, 0xc00));
    // GPC 1 starts its table entry at index 0x3a8 + 3.
    assert_eq!(got[12], (0x50_b000 + 0xc0, 0x800));
    assert_eq!(got[13], (0x50_b000 + 0xf4, 0x1800));
    assert_eq!(got[16].0, 0x41_8000 + (0x3a8 + 3) * 4);
    assert_eq!(got.len(), 17);
}

#[test]
fn missing_buffer_writes_nothing() {
    let mut io = Recorder::new();
    let buffers = Buffers {
        pagepool_va: 0x1000,
        pagepool_bytes: 0x8000,
        bundle_va: 0,
        attrib_va: 0x2000,
    };
    assert!(!commit_global_buffers(
        &mut io,
        &buffers,
        &Sizes::gm200_defaults(),
        &one_gpc()
    ));
    assert_eq!(io.count, 0);
}
