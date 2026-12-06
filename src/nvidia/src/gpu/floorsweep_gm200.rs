//! GM200 floorsweep: Graphics +0xa48 `_nv033196rm` with the GM20X bodies of
//! its slots (580.178.04, chip word 0x1a).
//!
//! `_nv033196rm` runs `_nv033195rm` (shared), then +0xa78 `_nv033312rm` and
//! +0xa80 `_nv033308rm`. `_nv033195rm`, in order:
//! 1. `_nv033400rm`: SM IDs through +0xa88 `_nv033407rm`, for the SM table
//!    that +0xb18 `_nv033219rm` builds with the `_nv033477rm` score;
//! 2. 0x40_5870 + 4w: TPC counts, one nibble per GPC, 8 GPCs a word;
//! 3. with `Graphics+0x160c` set (taken as set, as in `golden_create_gm200`):
//!    the same words at 0x40_6028, the +0xe98 `_nv033637rm` screen-tile map,
//!    +0xeb8 (returns 0), 0x40_64d0 + 4i from `_nv033149rm`, 0x40_6500 = 0;
//! 4. 0x40_5b00 = tpc_total << 8 | gpc_count.
//!
//! The tile map comes from `_nv033212rm`'s hard-coded tables, which apply
//! only to full 2-, 4- and 6-GPC layouts with 4 TPCs in each GPC. Other
//! layouts go through the generic builder `_nv033211rm`, not decoded, so
//! [`floorsweep`] refuses them with `NOT_SUPPORTED` before writing anything.
//!
//! Parameters, because the GM200 litter values behind gpu slot +0x420 were
//! not found: keys 0x17 (TPCs per GPC, the 0x40_41c4 shift; nvgpu
//! `gr_gm20b_load_tpc_mask` uses `num_tpc_per_gpc` there), 0x1c (PES per
//! GPC) and 0x1e (the PES TPC limit of `_nv033149rm`). One SM per TPC
//! (+0xef8) is assumed, as on every Maxwell.
use super::gr_golden::{Io, GENERIC, GPC_STRIDE, GPC_UNICAST_BASE, TPC_IN_GPC_BASE, TPC_STRIDE};
use super::gr_golden_gm200::{Geometry, MAX_GPC, MAX_PPC};
use nv_rs_abi::NvStatus;

pub const PD_NUM_TPC_PER_GPC: u32 = 0x40_5870;
pub const DS_NUM_TPC_PER_GPC: u32 = 0x40_6028;
pub const PD_SKIP_TABLE: u32 = 0x40_64d0;
pub const PD_SKIP_MASK: u32 = 0x40_6500;
pub const CWD_FS: u32 = 0x40_5b00;
pub const CWD_GPC_TPC_ID: u32 = 0x40_5b60;
pub const CWD_SM_ID: u32 = 0x40_5ba0;
pub const FE_TPC_FS: u32 = 0x40_41c4;
pub const GPC_CONFIG: u32 = 0x2608;
pub const GPC_PES_TPC_MASK: u32 = 0xc30;
pub const GPC_SM_ID: u32 = 0xc10;
pub const TPC_SM_CFG: u32 = 0x698;
pub const TPC_PE_SMID: u32 = 0x88;
pub const CRSTR_MAP_CONFIG: u32 = 0x41_8bb8;
pub const CRSTR_GPC_MAP: u32 = 0x41_8b08;
pub const WWDX_MAP_TABLE_CFG: u32 = 0x41_bfd0;
pub const WWDX_MAP_TABLE_CFG2: u32 = 0x41_bfe4;
pub const WWDX_GPC_MAP: u32 = 0x41_bf00;
pub const RSTR2D_MAP_CONFIG: u32 = 0x40_78bc;
pub const RSTR2D_GPC_MAP: u32 = 0x40_780c;
/// SMs (and tile map entries) the registers hold.
pub const MAX_SM: usize = 32;

/// GM200 litter values the floorsweep reads (gpu slot +0x420).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    /// Key 0x17.
    pub tpc_per_gpc: u8,
    /// Key 0x1c.
    pub pes_per_gpc: u8,
    /// Key 0x1e.
    pub tpc_per_pes_limit: u8,
}

/// What the floorsweep reads from the GPCs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    pub gpc_count: u8,
    /// `GPC+0x2608 & 0x1f`.
    pub tpc_count: [u8; MAX_GPC],
    /// `GPC+0xc30+4p & 0xff`, for p below key 0x1c.
    pub pes_mask: [[u8; MAX_PPC]; MAX_GPC],
}

fn gpc_base(gpc: usize) -> u32 {
    GPC_UNICAST_BASE + gpc as u32 * GPC_STRIDE
}

fn tpc_base(gpc: usize, tpc: u32) -> u32 {
    gpc_base(gpc) + TPC_IN_GPC_BASE + tpc * TPC_STRIDE
}

/// Reads the topology of `gpc_count` GPCs.
pub fn read_topology<I: Io>(io: &mut I, gpc_count: u8, keys: &Keys) -> Result<Topology, NvStatus> {
    if usize::from(gpc_count) > MAX_GPC || usize::from(keys.pes_per_gpc) > MAX_PPC {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut t = Topology {
        gpc_count,
        ..Topology::default()
    };
    for g in 0..usize::from(gpc_count) {
        t.tpc_count[g] = (io.read32(gpc_base(g) + GPC_CONFIG) & 0x1f) as u8;
        let pes = t.pes_mask[g].iter_mut().take(usize::from(keys.pes_per_gpc));
        for (p, mask) in pes.enumerate() {
            let reg = gpc_base(g) + GPC_PES_TPC_MASK + 4 * p as u32;
            *mask = (io.read32(reg) & 0xff) as u8;
        }
    }
    Ok(t)
}

impl Topology {
    fn gpcs(&self) -> usize {
        usize::from(self.gpc_count).min(MAX_GPC)
    }

    /// OR of the PES masks: the GPC's usable TPCs.
    pub fn tpc_mask(&self, g: usize) -> u8 {
        self.pes_mask[g].iter().fold(0, |m, p| m | p)
    }

    pub fn tpc_total(&self) -> u32 {
        self.tpc_count
            .iter()
            .take(self.gpcs())
            .map(|&c| u32::from(c))
            .sum()
    }

    /// Info+0x560: the PES with any TPC.
    pub fn total_pes(&self) -> u32 {
        let rows = self.pes_mask.iter().take(self.gpcs());
        rows.map(|r| r.iter().filter(|&&m| m != 0).count() as u32)
            .sum()
    }

    /// The commit's geometry: one PPC per PES, sized by its TPC count.
    pub fn geometry(&self, keys: &Keys) -> Geometry {
        let mut g = Geometry {
            gpc_count: self.gpc_count,
            max_ppc_per_gpc: keys.pes_per_gpc,
            max_tpc_per_ppc: keys.tpc_per_pes_limit,
            beta_for_max_tpcs: false,
            ..Geometry::default()
        };
        for i in 0..self.gpcs() {
            g.ppc_count[i] = keys.pes_per_gpc;
            for (dst, m) in g.ppc_tpcs[i].iter_mut().zip(self.pes_mask[i].iter()) {
                *dst = m.count_ones() as u8;
            }
        }
        g
    }

    /// +0xa90 `_nv032985rm`: the TPC's index in PES order.
    pub fn pes_order_index(&self, g: usize, tpc: u32) -> u32 {
        let mut before = 0;
        for &m in self.pes_mask[g].iter() {
            let m = u32::from(m);
            if m & (1 << tpc) != 0 {
                return before + (m & ((1 << tpc) - 1)).count_ones();
            }
            before += m.count_ones();
        }
        before
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmEntry {
    pub gpc: u8,
    pub tpc: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmTable {
    pub len: u8,
    pub entries: [SmEntry; MAX_SM],
}

/// `_nv033477rm`: the score of taking TPC `t` of GPC `c` next, or `None`
/// where 580 returns an error.
pub fn score(topo: &Topology, avail: &[u8; MAX_GPC], c: usize, t: u32) -> Option<i64> {
    let gpcs = topo.gpcs();
    if gpcs == 0 {
        return None;
    }
    let bit = 1u32 << t;
    let (mut total, mut max, mut pes_left) = (0u32, 0u32, 0u32);
    let mut minfrac = 0x200u32;
    let mut cnts = [0u32; MAX_GPC];
    let (mut in_avail, mut in_pes) = (false, false);
    for g in 0..gpcs {
        let mut m = u32::from(avail[g]);
        if g == c {
            in_avail = m & bit != 0;
            m &= !bit;
        }
        let cnt = m.count_ones();
        total += cnt;
        max = max.max(cnt);
        cnts[g] = cnt;
        let tpcs = u32::from(topo.tpc_count[g]);
        if tpcs == 0 {
            return None;
        }
        minfrac = minfrac.min((cnt << 9) / tpcs);
        for &p in topo.pes_mask[g].iter() {
            let mut pm = u32::from(p) & u32::from(avail[g]);
            if g == c {
                in_pes |= u32::from(p) & bit != 0;
                pm &= !bit;
            }
            pes_left += u32::from(pm != 0);
        }
    }
    if !in_avail || !in_pes {
        return None;
    }
    if max == 0 {
        return Some(0);
    }
    let total_pes = topo.total_pes();
    if total_pes == 0 {
        return None;
    }
    let a = i64::from((pes_left << 9) / total_pes);
    let avg = i64::from((total << 9) / gpcs as u32);
    let spread: i64 = cnts
        .iter()
        .take(gpcs)
        .map(|&n| (avg - (i64::from(n) << 9)).abs())
        .sum();
    let dev = spread / gpcs as i64 / i64::from(max);
    let d = 0x200 - dev;
    if !(0..=0x200).contains(&d) || a > 0x200 || dev > 0x200 {
        return None;
    }
    Some(((i64::from(minfrac) << 10) + a) << 10 | d)
}

impl SmTable {
    pub const fn new() -> Self {
        Self {
            len: 0,
            entries: [SmEntry { gpc: 0, tpc: 0 }; MAX_SM],
        }
    }
}

impl Default for SmTable {
    fn default() -> Self {
        Self::new()
    }
}

/// +0xb18 `_nv033219rm`: picks each SM's TPC by the best score, GPCs and
/// TPCs in ascending order, ties to the first. Fills `table` in place (the
/// kernel gate has no `memcpy` for a returned table).
pub fn sm_order(topo: &Topology, table: &mut SmTable) -> Result<(), NvStatus> {
    let total = topo.tpc_total() as usize;
    if total == 0 || total > MAX_SM {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let mut avail = [0u8; MAX_GPC];
    for (g, a) in avail.iter_mut().enumerate().take(topo.gpcs()) {
        *a = topo.tpc_mask(g);
    }
    let usable: u32 = avail.iter().map(|m| m.count_ones()).sum();
    if usable as usize != total {
        return Err(GENERIC);
    }
    table.len = total as u8;
    for entry in table.entries.iter_mut().take(total) {
        let mut best: Option<(i64, usize, u32)> = None;
        for g in 0..topo.gpcs() {
            for t in 0..8 {
                if avail[g] & (1 << t) == 0 {
                    continue;
                }
                let s = score(topo, &avail, g, t).ok_or(GENERIC)?;
                if best.is_none_or(|b| s > b.0) {
                    best = Some((s, g, t));
                }
            }
        }
        let (_, g, t) = best.ok_or(GENERIC)?;
        entry.gpc = g as u8;
        entry.tpc = t as u8;
        avail[g] &= !(1 << t);
    }
    Ok(())
}

/// The `_nv033212rm` screen-tile table and its row offset (info+0x544).
pub fn tile_map(topo: &Topology, keys: &Keys) -> Result<([u8; MAX_SM], u8), NvStatus> {
    const T6: [u8; 24] = [
        0, 1, 2, 3, 4, 5, 3, 4, 5, 0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5, 0, 1, 2,
    ];
    const T4: [u8; 16] = [0, 1, 2, 3, 2, 3, 0, 1, 3, 0, 1, 2, 1, 2, 3, 0];
    const T2: [u8; 8] = [0, 1, 1, 0, 0, 1, 1, 0];
    let full = keys.tpc_per_gpc == 4
        && topo.tpc_count.iter().take(topo.gpcs()).all(|&c| c == 4)
        && topo.tpc_total() == 4 * u32::from(topo.gpc_count);
    let (src, offset): (&[u8], u8) = match topo.gpc_count {
        6 if full => (&T6, 5),
        4 if full => (&T4, 4),
        2 if full => (&T2, 1),
        _ => return Err(NvStatus::NOT_SUPPORTED),
    };
    let mut map = [0u8; MAX_SM];
    // Element by element through `black_box`: no `memset`/`memcpy` (kernel gate).
    for (i, dst) in map.iter_mut().enumerate() {
        *dst = core::hint::black_box(src.get(i).copied().unwrap_or(0x1f));
    }
    Ok((map, offset))
}

/// The six 3-bit packed words of the tile map, six entries a word.
pub fn tile_words(map: &[u8; MAX_SM]) -> [u32; 6] {
    let mut w = [0u32; 6];
    for (i, word) in w.iter_mut().enumerate() {
        for k in 0..6 {
            if let Some(&e) = map.get(6 * i + k) {
                *word |= (u32::from(e) & 7) << (5 * k);
            }
        }
    }
    w
}

/// +0xe98 `_nv033637rm`.
pub fn write_tile_map<I: Io>(io: &mut I, map: &[u8; MAX_SM], offset: u8, tpc_total: u32) {
    const SHIFT: [u32; 15] = [4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1];
    let words = tile_words(map);
    let cfg = u32::from(offset) | ((tpc_total << 8) & 0xffff);
    io.write32(CRSTR_MAP_CONFIG, cfg);
    for (i, &w) in words.iter().enumerate() {
        io.write32(CRSTR_GPC_MAP + 4 * i as u32, w);
    }
    let shift = match tpc_total.checked_sub(1) {
        Some(i) if i < 15 => SHIFT[i as usize],
        _ => 0,
    };
    let n = (tpc_total << shift).max(1);
    io.write32(
        WWDX_MAP_TABLE_CFG,
        cfg | (shift << 21) | ((n << 16) & 0x1f_0000) | (((32 % n) << 24) & 0x1f00_0000),
    );
    io.write32(
        WWDX_MAP_TABLE_CFG2,
        ((64 % n) & 0x1f)
            | ((128 % n) << 5 & 0x3e0)
            | ((256 % n) << 10 & 0x7c00)
            | ((512 % n) << 15 & 0xf_8000)
            | ((1024 % n) << 20 & 0x1f0_0000)
            | ((2048 % n) << 25 & 0x3e00_0000),
    );
    for (i, &w) in words.iter().enumerate() {
        io.write32(WWDX_GPC_MAP + 4 * i as u32, w);
    }
    io.write32(RSTR2D_MAP_CONFIG, cfg);
    for (i, &w) in words.iter().enumerate() {
        io.write32(RSTR2D_GPC_MAP + 4 * i as u32, w);
    }
}

/// +0xc18 `_nv033149rm` with no registry override: per GPC, the TPCs taken
/// out of each PES above the key 0x1e limit (lowest bits first).
pub fn skip_masks(topo: &Topology, keys: &Keys) -> [u32; MAX_GPC] {
    let mut out = [0u32; MAX_GPC];
    for (g, o) in out.iter_mut().enumerate().take(topo.gpcs()) {
        for &mask in topo.pes_mask[g].iter() {
            let mut m = u32::from(mask);
            while m.count_ones() > u32::from(keys.tpc_per_pes_limit) {
                m &= m - 1;
            }
            *o |= m ^ u32::from(mask);
        }
    }
    out
}

/// The whole +0xa48. Checks the layout and builds every table before the
/// first write.
pub fn floorsweep<I: Io>(io: &mut I, topo: &Topology, keys: &Keys) -> NvStatus {
    if topo.gpcs() == 0 || usize::from(topo.gpc_count) > MAX_GPC {
        return NvStatus::INVALID_ARGUMENT;
    }
    let (map, offset) = match tile_map(topo, keys) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut table = SmTable::new();
    if let Err(e) = sm_order(topo, &mut table) {
        return e;
    }
    let tpc_per_gpc = u32::from(keys.tpc_per_gpc);
    if tpc_per_gpc * u32::from(topo.gpc_count) > 32 {
        return NvStatus::NOT_SUPPORTED;
    }
    let total = topo.tpc_total();
    let entries = &table.entries[..usize::from(table.len)];
    // The 0x40_5ba0 words hold one byte per TPC.
    if entries.iter().any(|e| e.tpc >= 4) {
        return NvStatus::NOT_SUPPORTED;
    }

    // `_nv033400rm` / `_nv033407rm`.
    for (sm, e) in entries.iter().enumerate() {
        let g = usize::from(e.gpc);
        let t = topo.pes_order_index(g, u32::from(e.tpc));
        let sm = sm as u32;
        io.write32(tpc_base(g, t) + TPC_SM_CFG, sm & 0xffff);
        io.write32(gpc_base(g) + GPC_SM_ID + 4 * t, sm & 0xff);
        io.write32(tpc_base(g, t) + TPC_PE_SMID, sm);
    }
    let mut counts = [0u32; 4];
    for (g, &c) in topo.tpc_count.iter().enumerate().take(topo.gpcs()) {
        counts[g / 8] |= (u32::from(c) & 0xf) << (4 * (g % 8));
    }
    for (w, &v) in counts.iter().enumerate() {
        io.write32(PD_NUM_TPC_PER_GPC + 4 * w as u32, v);
    }
    for (w, &v) in counts.iter().enumerate() {
        io.write32(DS_NUM_TPC_PER_GPC + 4 * w as u32, v);
    }
    write_tile_map(io, &map, offset, total);
    let skip = skip_masks(topo, keys);
    for i in 0..8 {
        let mut v = 0u32;
        for k in 0..4 {
            let b = skip.get(4 * i + k).copied().unwrap_or(0) & 0xff;
            v |= b << (8 * k);
        }
        io.write32(PD_SKIP_TABLE + 4 * i as u32, v);
    }
    io.write32(PD_SKIP_MASK, 0);
    io.write32(CWD_FS, ((total << 8) & 0xffff) | u32::from(topo.gpc_count));

    // +0xa78 `_nv033312rm`.
    let mut fs = 0u32;
    for (g, row) in topo.pes_mask.iter().enumerate().take(topo.gpcs()) {
        let shift = tpc_per_gpc * g as u32;
        for &m in row.iter().take(usize::from(keys.pes_per_gpc)) {
            fs |= u32::from(m) << shift;
        }
    }
    io.write32(FE_TPC_FS, fs);

    // +0xa80 `_nv033308rm`.
    let mut sm_ids = [0u32; MAX_GPC];
    for (w, chunk) in entries.chunks(4).enumerate() {
        let mut v = 0u32;
        for (lane, e) in chunk.iter().enumerate() {
            let sm = (4 * w + lane) as u32;
            let bits = ((u32::from(e.gpc) << 4) & 0xff) | (u32::from(e.tpc) & 0xf);
            v |= bits << (8 * lane);
            sm_ids[usize::from(e.gpc)] |= sm << (8 * u32::from(e.tpc));
        }
        io.write32(CWD_GPC_TPC_ID + 4 * w as u32, v);
    }
    for (g, &v) in sm_ids.iter().enumerate().take(topo.gpcs()) {
        io.write32(CWD_SM_ID + 4 * g as u32, v);
    }
    NvStatus::OK
}

#[cfg(test)]
#[path = "floorsweep_gm200_tests.rs"]
mod tests;
