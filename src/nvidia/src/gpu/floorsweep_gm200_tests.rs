use super::*;
extern crate std;
use std::vec::Vec;

struct Fake {
    gpcs: usize,
    pes: [u32; 2],
    writes: Vec<(u32, u32)>,
}

impl Io for Fake {
    fn read32(&mut self, offset: u32) -> u32 {
        let g = ((offset - GPC_UNICAST_BASE) / GPC_STRIDE) as usize;
        let local = (offset - GPC_UNICAST_BASE) % GPC_STRIDE;
        if offset < GPC_UNICAST_BASE || g >= self.gpcs {
            return 0xdead_beef;
        }
        match local {
            GPC_CONFIG => 0x0004_0004,
            0xc30 => self.pes[0],
            0xc34 => self.pes[1],
            _ => 0xdead_beef,
        }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.writes.push((offset, value));
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

const KEYS: Keys = Keys {
    tpc_per_gpc: 4,
    pes_per_gpc: 2,
    tpc_per_pes_limit: 2,
};

fn fake(gpcs: usize) -> Fake {
    Fake {
        gpcs,
        pes: [0x3, 0xc],
        writes: Vec::new(),
    }
}

fn topo(gpcs: u8) -> Topology {
    read_topology(&mut fake(usize::from(gpcs)), gpcs, &KEYS).unwrap()
}

fn get(w: &[(u32, u32)], reg: u32) -> u32 {
    w.iter().find(|x| x.0 == reg).unwrap().1
}

#[test]
fn reads_counts_and_masked_pes() {
    let t = topo(6);
    assert_eq!(t.tpc_total(), 24);
    assert_eq!(t.total_pes(), 12);
    assert_eq!(t.pes_mask[5], [3, 0xc, 0, 0]);
    let g = t.geometry(&KEYS);
    assert_eq!(g.tpc_total(), 24);
    assert_eq!(g.ppc_tpcs[2], [2, 2, 0, 0]);
}

#[test]
fn sm_order_balances_gpcs_then_pes() {
    let mut table = SmTable::new();
    sm_order(&topo(2), &mut table).unwrap();
    let got: Vec<(u8, u8)> = table.entries[..8].iter().map(|e| (e.gpc, e.tpc)).collect();
    assert_eq!(
        got,
        [
            (0, 0),
            (1, 0),
            (0, 2),
            (1, 2),
            (0, 1),
            (1, 1),
            (0, 3),
            (1, 3)
        ]
    );
}

#[test]
fn pes_order_index_follows_the_masks() {
    let mut t = topo(1);
    t.pes_mask[0] = [0x5, 0xa, 0, 0];
    let idx: Vec<u32> = (0..4).map(|tpc| t.pes_order_index(0, tpc)).collect();
    assert_eq!(idx, [0, 2, 1, 3]);
}

#[test]
fn skip_masks_drop_lowest_bits_above_the_limit() {
    let keys = Keys {
        tpc_per_pes_limit: 1,
        ..KEYS
    };
    assert_eq!(skip_masks(&topo(2), &keys)[..3], [0x5, 0x5, 0]);
    assert_eq!(skip_masks(&topo(2), &KEYS)[0], 0);
}

#[test]
fn m40_tile_registers() {
    let mut io = fake(6);
    let (map, off) = tile_map(&topo(6), &KEYS).unwrap();
    write_tile_map(&mut io, &map, off, 24);
    let w = &io.writes;
    assert_eq!(get(w, CRSTR_MAP_CONFIG), 0x1805);
    assert_eq!(get(w, WWDX_MAP_TABLE_CFG), 0x0818_1805);
    assert_eq!(get(w, WWDX_MAP_TABLE_CFG2), 0x1104_4110);
    assert_eq!(get(w, RSTR2D_MAP_CONFIG), 0x1805);
    for base in [CRSTR_GPC_MAP, WWDX_GPC_MAP, RSTR2D_GPC_MAP] {
        assert_eq!(get(w, base), 0x0a41_8820);
        assert_eq!(get(w, base + 16), 0x0e73_9ce7);
        assert_eq!(get(w, base + 20), 0xe7);
    }
    assert_eq!(w.len(), 22);
}

#[test]
fn two_gpc_tile_config_is_normalised() {
    let mut io = fake(2);
    let (map, off) = tile_map(&topo(2), &KEYS).unwrap();
    write_tile_map(&mut io, &map, off, 8);
    assert_eq!(get(&io.writes, WWDX_MAP_TABLE_CFG), 0x0030_0801);
    assert_eq!(get(&io.writes, WWDX_MAP_TABLE_CFG2), 0);
}

#[test]
fn partial_layouts_are_refused_before_any_write() {
    let mut t = topo(6);
    t.tpc_count[3] = 3;
    t.pes_mask[3][1] = 0x4;
    let mut io = fake(6);
    assert_eq!(floorsweep(&mut io, &t, &KEYS), NvStatus::NOT_SUPPORTED);
    assert_eq!(
        floorsweep(&mut io, &topo(5), &KEYS),
        NvStatus::NOT_SUPPORTED
    );
    assert!(io.writes.is_empty());
}

#[test]
fn m40_floorsweep_writes() {
    let mut io = fake(6);
    assert_eq!(floorsweep(&mut io, &topo(6), &KEYS), NvStatus::OK);
    let w = &io.writes;
    assert_eq!(w[0], (0x50_4698, 0));
    assert_eq!(w[1], (0x50_0c10, 0));
    assert_eq!(w[2], (0x50_4088, 0));
    assert_eq!(get(w, PD_NUM_TPC_PER_GPC), 0x44_4444);
    assert_eq!(get(w, DS_NUM_TPC_PER_GPC), 0x44_4444);
    assert_eq!(get(w, PD_NUM_TPC_PER_GPC + 4), 0);
    assert_eq!(get(w, PD_SKIP_TABLE), 0);
    assert_eq!(get(w, PD_SKIP_MASK), 0);
    assert_eq!(get(w, CWD_FS), 0x1806);
    assert_eq!(get(w, FE_TPC_FS), 0xff_ffff);
    // Every SM ID appears once in the per-GPC words.
    let mut seen = [0u32; 24];
    for g in 0..6 {
        let v = get(w, CWD_SM_ID + 4 * g);
        for b in v.to_le_bytes() {
            seen[usize::from(b)] += 1;
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
    assert_eq!(
        w.iter()
            .filter(|x| (CWD_GPC_TPC_ID..CWD_GPC_TPC_ID + 0x18).contains(&x.0))
            .count(),
        6
    );
    assert_eq!(w.last().unwrap().0, CWD_SM_ID + 20);
    // 3 writes per SM, 8 counts, 22 tile, 8 skip, 0x406500, 0x405b00,
    // 0x4041c4, 6 + 6 CWD words.
    assert_eq!(w.len(), 72 + 8 + 22 + 8 + 3 + 12);
}
