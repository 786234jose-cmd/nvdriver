use super::*;
use crate::gpu::gr_golden::{
    FECS_MAILBOX0, FECS_METHOD_BIND, FECS_METHOD_GOLDEN_SAVE, FECS_METHOD_PUSH, FECS_METHOD_SAVE,
    FE_CTXSW_USER_STATE, GR_STATUS,
};
extern crate std;
use std::collections::BTreeMap;
use std::vec::Vec;

struct Fake {
    gpcs: u32,
    pes: [u32; 2],
    ptop_error: bool,
    vram_left: u64,
    cursor: u64,
    last_fecs: u32,
    regs: Vec<(u32, u32)>,
    vram: BTreeMap<u64, u32>,
    zeroed: Vec<(u64, u64)>,
    flushes: u32,
}

impl Fake {
    fn new() -> Self {
        Self {
            gpcs: 6,
            pes: [0x3, 0xc],
            ptop_error: false,
            vram_left: 0x100_0000,
            cursor: 0x4_0000_0000,
            last_fecs: 0,
            regs: Vec::new(),
            vram: BTreeMap::new(),
            zeroed: Vec::new(),
            flushes: 0,
        }
    }
    fn reg(&self, r: u32) -> Option<u32> {
        self.regs.iter().find(|w| w.0 == r).map(|w| w.1)
    }
}

impl Io for Fake {
    fn read32(&mut self, offset: u32) -> u32 {
        if offset == PTOP_SCAL_NUM_GPCS {
            return if self.ptop_error {
                0xbadf_1100
            } else {
                self.gpcs
            };
        }
        if (GPC_UNICAST_BASE..GPC_UNICAST_BASE + 8 * GPC_STRIDE).contains(&offset) {
            return match (offset - GPC_UNICAST_BASE) % GPC_STRIDE {
                0x2608 => 0x0004_0004,
                0xc30 => self.pes[0],
                0xc34 => self.pes[1],
                _ => 0,
            };
        }
        match offset {
            FE_CTXSW_USER_STATE | GR_STATUS => 0,
            0x200 => 1 << 12,
            FECS_MAILBOX0 => match self.last_fecs {
                FECS_METHOD_BIND => 0x10,
                FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE => 1,
                _ => 0,
            },
            _ => 0,
        }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        if offset == FECS_METHOD_PUSH {
            self.last_fecs = value;
        }
        self.regs.push((offset, value));
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

impl Vram for Fake {
    fn alloc(&mut self, bytes: u64, align: u64) -> Option<u64> {
        if bytes > self.vram_left {
            return None;
        }
        self.vram_left -= bytes;
        let at = self.cursor.next_multiple_of(align);
        self.cursor = at + bytes;
        Some(at)
    }
    fn zero(&mut self, phys: u64, bytes: u64) {
        self.zeroed.push((phys, bytes));
    }
    fn write32(&mut self, phys: u64, value: u32) {
        self.vram.insert(phys, value);
    }
    fn read32(&mut self, phys: u64) -> u32 {
        self.vram.get(&phys).copied().unwrap_or(0)
    }
    fn copy(&mut self, _dst: u64, _src: u64, _bytes: u64) {}
    fn flush(&mut self) {
        self.flushes += 1;
    }
}

const CTX: u64 = 0x3_0000_0000;
const LOAD: [u8; 12] = [0x10, 0x58, 0x40, 0, 0, 0, 0, 0, 1, 0, 0, 0];
const PAIR: [u8; 8] = [0x44, 0x33, 0, 0, 7, 0, 0, 0];

fn lists_fixed() -> Lists<'static> {
    Lists {
        sw_ctx_load: &LOAD,
        sw_bundle_init: &PAIR,
        sw_method_init: &PAIR,
    }
}

fn no_gr_writes(f: &Fake) -> bool {
    f.regs.is_empty() && f.vram.is_empty()
}

#[test]
fn m40_run_completes_and_binds_the_scratch_space() {
    let mut f = Fake::new();
    let out = run(
        &mut f,
        CTX,
        0x6_a500,
        &lists_fixed(),
        &mut Backings::default(),
    );
    assert_eq!((out.status, out.step), (NvStatus::OK, 7));
    // Instance block first allocation, engine pointer at +0x210 to the ctx VA.
    let inst = 0x4_0000_0000;
    assert_eq!(f.vram.get(&(inst + 0x210)), Some(&0x0400_0004));
    assert_eq!(f.vram.get(&(inst + 0x214)), Some(&0));
    assert_eq!(f.vram.get(&(CTX + 0x1c)), Some(&1));
    assert_eq!(f.reg(MMU_INVALIDATE), Some(0x8000_0001));
    assert_eq!(f.reg(0x40_5b00), Some(0x1806));
    assert_eq!(f.reg(0x41_8bb8), Some(0x1805));
    // The invalidate comes before FECS is touched.
    let inv = f.regs.iter().position(|w| w.0 == MMU_INVALIDATE).unwrap();
    let fecs = f.regs.iter().position(|w| w.0 == FECS_METHOD_PUSH).unwrap();
    assert!(inv < fecs);
    // Everything but the attribute buffer is zeroed.
    assert_eq!(f.zeroed.len(), 5);
}

#[test]
fn pri_error_on_gpc_count_refuses_before_any_write() {
    let mut f = Fake::new();
    f.ptop_error = true;
    let out = run(
        &mut f,
        CTX,
        0x6_a500,
        &lists_fixed(),
        &mut Backings::default(),
    );
    assert_eq!(
        (out.status, out.step),
        (NvStatus::NOT_SUPPORTED, STEP_PREPARE)
    );
    assert!(no_gr_writes(&f));
}

#[test]
fn pes_with_three_tpcs_is_refused() {
    let mut f = Fake::new();
    f.pes = [0x7, 0x8];
    let out = run(
        &mut f,
        CTX,
        0x6_a500,
        &lists_fixed(),
        &mut Backings::default(),
    );
    assert_eq!(
        (out.status, out.step),
        (NvStatus::NOT_SUPPORTED, STEP_PREPARE)
    );
    assert!(no_gr_writes(&f));
}

#[test]
fn partial_chip_is_refused() {
    let mut f = Fake::new();
    f.gpcs = 5;
    assert_eq!(
        run(
            &mut f,
            CTX,
            0x6_a500,
            &lists_fixed(),
            &mut Backings::default()
        )
        .status,
        NvStatus::NOT_SUPPORTED
    );
    assert!(no_gr_writes(&f));
}

#[test]
fn short_vram_is_refused_before_gr() {
    let mut f = Fake::new();
    f.vram_left = 0x10_0000;
    let out = run(
        &mut f,
        CTX,
        0x6_a500,
        &lists_fixed(),
        &mut Backings::default(),
    );
    assert_eq!(out.status, crate::rmapi::status::NO_MEMORY);
    assert!(no_gr_writes(&f));
}

#[test]
fn lists_need_regions_4_5_and_7() {
    let mut n = Vec::new();
    let regions: [(u32, &[u8]); 3] = [(4, &PAIR), (5, &LOAD), (7, &PAIR)];
    n.extend_from_slice(&0u32.to_le_bytes());
    n.extend_from_slice(&3u32.to_le_bytes());
    let mut at = 8 + 3 * 12;
    for (id, b) in regions {
        for w in [id, b.len() as u32, at as u32] {
            n.extend_from_slice(&w.to_le_bytes());
        }
        at += b.len();
    }
    for (_, b) in regions {
        n.extend_from_slice(b);
    }
    let l = lists(&n).unwrap();
    assert_eq!(l.sw_ctx_load, &LOAD);
    assert_eq!(l.sw_bundle_init, &PAIR);
    // Without region 7.
    n[8 + 2 * 12] = 9;
    assert!(lists(&n).is_none());
}

#[test]
fn gpc_mmu_copies_the_fb_mmu_registers() {
    struct Regs(std::collections::BTreeMap<u32, u32>);
    impl Io for Regs {
        fn read32(&mut self, offset: u32) -> u32 {
            self.0.get(&offset).copied().unwrap_or(0)
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.0.insert(offset, value);
        }
        fn delay_us(&mut self, _: u32) {}
    }
    let mut r = Regs(
        [
            (0x10_0c80, 0xffff_ffff),
            (0x10_0cc4, 0x2_0000),
            (0x10_0cc8, 0x123),
            (0x10_0ccc, 0x456),
        ]
        .into_iter()
        .collect(),
    );
    r.0.insert(0x41_8890, 7);
    init_gpc_mmu(&mut r);
    assert_eq!(r.0[&0x41_8880], 0xf000_1fff);
    assert_eq!(r.0[&0x41_8890], 0);
    assert_eq!(r.0[&0x41_8894], 0);
    assert_eq!(r.0[&0x41_88b0], 0x2_0000);
    assert_eq!(r.0[&0x41_88b4], 0x123);
    assert_eq!(r.0[&0x41_88b8], 0x456);
}

#[test]
fn gr_load_writes_the_list_between_gpc_mmu_and_the_enables() {
    struct Log(Vec<(u32, u32)>, u32);
    impl Io for Log {
        fn read32(&mut self, offset: u32) -> u32 {
            if offset == GR_ACTIVITY {
                return self.1;
            }
            0
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.0.push((offset, value));
        }
        fn delay_us(&mut self, _: u32) {}
    }
    let list: Vec<u8> = [(0x40_4000u32, 0x11u32), (0x41_8800, 0x22)]
        .iter()
        .flat_map(|(a, v)| a.to_le_bytes().into_iter().chain(v.to_le_bytes()))
        .collect();
    let mut log = Log(Vec::new(), 0);
    let out = gr_load(&mut log, &list);
    assert!(out.idle);
    assert_eq!(out.first_busy, None);
    let at = |w: (u32, u32)| log.0.iter().position(|&x| x == w).unwrap();
    assert!(at((0x41_8880, 0)) < at((0x40_4000, 0x11)));
    assert!(at((0x40_4000, 0x11)) < at((0x41_8800, 0x22)));
    assert!(!log.0.iter().any(|&(a, _)| a == 0x40_0500));
    let mut busy = Log(Vec::new(), 1);
    let out = gr_load(&mut busy, &list);
    assert!(!out.idle);
    assert_eq!(out.first_busy, Some(0));
}

#[test]
fn zcull_follows_the_six_gpc_tile_map() {
    struct Regs(std::collections::BTreeMap<u32, u32>);
    impl Io for Regs {
        fn read32(&mut self, offset: u32) -> u32 {
            if let Some(v) = self.0.get(&offset) {
                return *v;
            }
            if offset == 0x2_2430 {
                return 6;
            }
            if (0x50_0000..0x53_0000).contains(&offset) {
                return match offset & 0x7fff {
                    0x2608 => 4,
                    0xc30 => 0x3,
                    0xc34 => 0xc,
                    _ => 0,
                };
            }
            0
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.0.insert(offset, value);
        }
        fn delay_us(&mut self, _: u32) {}
    }
    let mut r = Regs(Default::default());
    assert!(init_zcull(&mut r));
    assert_eq!(r.0[&0x41_bfd4], 0x5_5556);
    // Tiles 0..7 = GPC 0,1,2,3,4,5,3,4: banks 0 except the second visits.
    assert_eq!(r.0[&0x41_8980], 0x1100_0000);
    assert_eq!(r.0[&0x50_0914], 5 << 8 | 4);
    assert_eq!(r.0[&0x50_0910], 0x4_0018);
}
