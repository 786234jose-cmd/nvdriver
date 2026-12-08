//! The whole GM200 golden context creation on a live GPU: topology checks,
//! the scratch channel's memory (`golden_channel_gm200`), then
//! `golden_create_gm200::create_golden` with `floorsweep_gm200::floorsweep`
//! as the +0xa48 hook.
//!
//! Everything that can refuse does so before the first GR register write:
//! the GPC count, the PES masks, the tile map and the SM order are checked
//! first, and only then is memory allocated and FECS touched.
//!
//! Litter values (gpu slot +0x420, GM200 values not found in 580): TPCs per
//! GPC 4 (nvgpu `num_tpc_per_gpc` for the 0x40_41c4 shift), PES per GPC 2
//! (nouveau `gm200_gr.ppc_nr`), PES TPC limit 2. A PES with more than two
//! TPCs is refused, so the guessed limit never changes what is written.
use super::floorsweep_gm200::{
    floorsweep, read_topology, sm_order, tile_map, Keys, SmTable, Topology,
};
use super::golden_channel_gm200::{
    attrib_cb_bytes, bundle_cb_bytes, instance_words, map_buffers, Backings, DEFAULT_PAGEPOOL_BYTES,
};
use super::golden_create_gm200::{create_golden, Inputs};
use super::gr_golden::{
    is_pri_error, GoldenOutcome, Io, GPC_STRIDE, GPC_UNICAST_BASE, PPC_IN_GPC_BASE, PPC_STRIDE,
    TPC_IN_GPC_BASE, TPC_STRIDE,
};
use super::gr_golden_gm200::{Sizes, MAX_GPC};
use super::gr_netlist;
use super::pmu_vaspace_v1::{directory_bytes, table_bytes, Layout, Space};
use nv_rs_abi::NvStatus;

pub const KEYS: Keys = Keys {
    tpc_per_gpc: 4,
    pes_per_gpc: 2,
    tpc_per_pes_limit: 2,
};
/// `NV_PTOP_SCAL_NUM_GPCS`.
pub const PTOP_SCAL_NUM_GPCS: u32 = 0x2_2430;
pub const BIG_PAGE_SHIFT: u8 = 16;
/// The 580 netlist descriptor GM200 selects (`_nv005889rm` slot 0x12b0).
pub const NETLIST_DESCRIPTOR: u32 = 0x114_82b8;
/// Room for the decoded GM200 netlist (74,120 bytes in 580.178.04).
pub const NETLIST_BYTES: usize = 0x2_0000;
pub const MMU_INVALIDATE_PDB: u32 = 0x10_0cb8;
pub const MMU_INVALIDATE: u32 = 0x10_0cbc;
/// Step reported when a check before creation refuses.
pub const STEP_PREPARE: u32 = 0;

/// The three netlist lists the replay needs (regions 5, 4 and 7).
#[derive(Clone, Copy)]
pub struct Lists<'a> {
    pub sw_ctx_load: &'a [u8],
    pub sw_bundle_init: &'a [u8],
    pub sw_method_init: &'a [u8],
}

/// Picks the three lists out of the decoded GM200 netlist; `None` when one
/// is missing, empty, or not a whole number of records (12-byte sw_ctx_load
/// entries, 8-byte bundle and method entries), so no partial record is
/// silently dropped by the replay.
pub fn lists(netlist: &[u8]) -> Option<Lists<'_>> {
    let limits = gr_netlist::Limits {
        max_bytes: netlist.len(),
        max_regions: 4096,
    };
    let parsed = gr_netlist::Netlist::parse(netlist, limits).ok()?;
    let region = |id, record: usize| {
        parsed
            .get(id)
            .map(|r| r.bytes)
            .filter(|b| !b.is_empty() && b.len() % record == 0)
    };
    Some(Lists {
        sw_ctx_load: region(5, 12)?,
        sw_bundle_init: region(4, 8)?,
        sw_method_init: region(7, 8)?,
    })
}

/// Framebuffer memory reached through the PRAMIN window.
pub trait Vram {
    fn alloc(&mut self, bytes: u64, align: u64) -> Option<u64>;
    fn zero(&mut self, phys: u64, bytes: u64);
    fn write32(&mut self, phys: u64, value: u32);
    fn read32(&mut self, phys: u64) -> u32;
    fn copy(&mut self, dst: u64, src: u64, bytes: u64);
    /// Waits for the writes to reach memory.
    fn flush(&mut self);
}

/// Maxwell TLB invalidate: PDB of the directory `dir` in video memory, all VAs. True
/// only once a valid read shows the invalidate completed (false on a PRI error or
/// when it stays pending for all polls).
pub fn invalidate_tlb<I: Io>(io: &mut I, dir: u64) -> bool {
    io.write32(MMU_INVALIDATE_PDB, ((dir >> 12) as u32) << 4);
    io.write32(MMU_INVALIDATE, 0x8000_0001);
    for _ in 0..10_000 {
        let v = io.read32(MMU_INVALIDATE);
        if is_pri_error(v) {
            return false;
        }
        if v & 0x8000_0000 == 0 {
            return true;
        }
    }
    false
}

fn refuse<I: Io>(io: &mut I, status: NvStatus) -> GoldenOutcome {
    GoldenOutcome {
        status,
        step: STEP_PREPARE,
        fecs_mailbox0: 0,
        gr_status: io.read32(super::gr_golden::GR_STATUS),
    }
}

/// Reads and checks the topology: no PRI errors, at most 8 GPCs, at most two
/// TPCs in a PES, a tile table and an SM order.
pub fn checked_topology<I: Io>(io: &mut I) -> Result<Topology, NvStatus> {
    let raw = io.read32(PTOP_SCAL_NUM_GPCS);
    if is_pri_error(raw) {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let gpcs = raw & 0x1f;
    if gpcs == 0 || gpcs as usize > MAX_GPC {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    for g in 0..gpcs {
        let base = GPC_UNICAST_BASE + g * GPC_STRIDE;
        let regs = [0x2608, 0xc30, 0xc34];
        if regs.iter().any(|&r| is_pri_error(io.read32(base + r))) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
    }
    let topo = read_topology(io, gpcs as u8, &KEYS)?;
    let rows = topo.pes_mask.iter().take(gpcs as usize);
    if rows
        .clone()
        .flatten()
        .any(|m| m.count_ones() > u32::from(KEYS.tpc_per_pes_limit))
    {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    // The PES masks must name exactly the TPC IDs `init_units` sets up (0..tpc_count):
    // a mask naming a higher ID would put an SM in `sm_order` that has no unit setup.
    for (row, &tpcs) in rows.zip(topo.tpc_count.iter()) {
        let union = row.iter().fold(0u32, |acc, &m| acc | u32::from(m));
        let expect = (1u32 << u32::from(tpcs).min(31)) - 1;
        if union != expect {
            return Err(NvStatus::NOT_SUPPORTED);
        }
    }
    tile_map(&topo, &KEYS)?;
    sm_order(&topo, &mut SmTable::new())?;
    Ok(topo)
}

/// GPC MMU as nouveau `gm200_gr_init_gpc_mmu` sets it before the ctxsw
/// falcons run: the GPC copy of the FB MMU control (0x100c80 masked), no
/// 0x418890/0x418894, and the FB MMU flush buffers and their control.
/// GPCCS reaches the context through this MMU; left at reset values (the
/// GM200 legacy path programmed only the GV100 `_nv033207rm` sequence), the
/// golden save held no GPC local headers (M40 2026-12-05 run 18) and every
/// restore failed with FECS error 1 for GPC mask 0x3f. 580's GM200 slot for
/// the mask (Graphics+e80) was not traced; nouveau's gm200 values are used.
pub const GPC_MMU: [(u32, u32, u32); 6] = [
    (0x41_8880, 0x10_0c80, 0xf000_1fff),
    (0x41_8890, 0, 0),
    (0x41_8894, 0, 0),
    (0x41_88b4, 0x10_0cc8, u32::MAX),
    (0x41_88b8, 0x10_0ccc, u32::MAX),
    (0x41_88b0, 0x10_0cc4, u32::MAX),
];

/// Writes `GPC_MMU`: each GPC register gets its FB source masked (0 when the
/// source is 0).
pub fn init_gpc_mmu<I: Io>(io: &mut I) {
    for &(gpc, fb, mask) in GPC_MMU.iter() {
        let value = if fb == 0 { 0 } else { io.read32(fb) & mask };
        io.write32(gpc, value);
    }
}

/// Netlist region 6, `sw_non_ctx_load`: 8-byte (address, value) pairs.
pub fn non_ctx_load(netlist: &[u8]) -> Option<&[u8]> {
    let limits = gr_netlist::Limits {
        max_bytes: netlist.len(),
        max_regions: 4096,
    };
    let parsed = gr_netlist::Netlist::parse(netlist, limits).ok()?;
    parsed
        .get(6)
        .map(|r| r.bytes)
        .filter(|b| !b.is_empty() && b.len().is_multiple_of(8))
}

/// GR idle polls after the non-context list.
pub const GR_LOAD_IDLE_POLLS: u32 = 100_000;

/// The GR load 580 runs before the ctxsw falcons start (the order of the
/// GV100 `gr_load_sequence::body`, and of nouveau `gf100_gr_init` before
/// `gf100_gr_init_ctxctl`): GPC MMU, the `sw_non_ctx_load` list, wait for GR
/// idle, then FIFO access (0x400500 = 0x10001) and the GR interrupt clear
/// (0x400100); exception reporting is left off (see the body). The GM200 legacy path ran none
/// of it, and GPCCS saved nothing into the golden image (M40 2026-12-05).
/// Returns whether GR went idle. Not traced for GM200 in 580: the GV100 body
/// minus its memory-system buffers, VBIOS overrides and later enables.
pub fn gr_load<I: Io>(io: &mut I, non_ctx: &[u8]) -> GrLoad {
    let mut out = GrLoad {
        zcull: false,
        fbps: 0,
        fifo_access: 0,
        idle: false,
        first_busy: None,
        busy_after_enable: false,
    };
    init_gpc_mmu(io);
    for (index, entry) in non_ctx.as_chunks::<8>().0.iter().enumerate() {
        let address = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let value = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
        io.write32(address, value);
        if out.first_busy.is_none() && io.read32(GR_ACTIVITY) & 1 != 0 {
            out.first_busy = Some(index as u32);
        }
    }
    // nouveau gm200_gr_init_num_active_ltcs and _rop_active_fbps, after the
    // list (which carries 0x408850 = 4 / 0x408958 = 0x34, a 4-FBP default):
    // the active LTC counts and the ZROP/CROP FBP counts of this board.
    let ltcs = io.read32(0x10_0800);
    io.write32(0x41_88ac, ltcs);
    let ltc_info = io.read32(0x10_0804);
    io.write32(0x41_833c, ltc_info);
    let fbps = io.read32(0x12_006c) & 0xf;
    out.fbps = fbps;
    for reg in [0x40_8850, 0x40_8958] {
        let value = io.read32(reg);
        io.write32(reg, (value & !0xf) | fbps);
    }
    out.zcull = init_zcull(io);
    init_units(io);
    for _ in 0..GR_LOAD_IDLE_POLLS {
        let activity = io.read32(GR_ACTIVITY);
        if is_pri_error(activity) {
            break;
        }
        if activity & 1 == 0 {
            out.idle = true;
            break;
        }
        io.delay_us(1);
    }
    // FIFO access (0x400500) is not enabled here: 580 enables it after the
    // floorsweep, which on GM200 runs inside the golden creation; with it on
    // before the falcons start, GR stayed busy after the FECS bind (M40
    // 2026-12-05 run 24). The test channel enables it before scheduling.
    out.fifo_access = io.read32(0x40_0500);
    out.busy_after_enable = io.read32(GR_ACTIVITY) & 1 != 0;
    io.write32(0x40_0100, 0xffff_ffff);
    // Exception reporting stays off (the list turns it on, 0x40013c =
    // 0x003901f3): nothing services GR interrupts while the legacy runtime
    // runs with live_pci_irq=0, and a reported exception stalls GR (M40
    // 2026-12-05 run 22: golden replay never idle). Declared deviation.
    for reg in [0x40_013c, 0x40_0138, 0x40_0130, 0x40_0134] {
        io.write32(reg, 0);
    }
    out
}

/// The rest of nouveau `gf100_gr_init` for gm200 before ctxctl starts:
/// VSC stream master on GPC0, unit error-reporting (ESR) resets/enables for
/// DS/SKED/PD/SCC/GPC/TPC/PPC/ROP, TEX and shader exception masks, 0x400124
/// and 0x400054. The top-level GR exception enables stay off (see `gr_load`);
/// the VBIOS P0260 SM settings (`gm107_gr_init_bios`) are not applied.
pub fn init_units<I: Io>(io: &mut I) {
    const ESR: u32 = 0xc000_0000;
    io.write32(0x50_3018, 1);
    io.write32(0x40_0124, 2);
    io.write32(0x40_9c24, 0x000e_0000);
    io.write32(0x40_5848, ESR);
    let v = io.read32(0x40_584c);
    io.write32(0x40_584c, v | 1);
    for reg in [0x40_4000, 0x40_4600, 0x40_8030, 0x40_6018, 0x40_4490] {
        io.write32(reg, ESR);
    }
    io.write32(0x40_7020, 0x4000_0000);
    io.write32(0x40_5840, ESR);
    io.write32(0x40_5844, 0x00ff_ffff);
    let v = io.read32(0x41_9cc0);
    io.write32(0x41_9cc0, v | 8);
    let Ok(topo) = checked_topology(io) else {
        return;
    };
    let gpcs = usize::from(topo.gpc_count).min(MAX_GPC);
    for (gpc, &tpcs) in topo.tpc_count.iter().take(gpcs).enumerate() {
        let g = GPC_UNICAST_BASE + gpc as u32 * GPC_STRIDE;
        for ppc in 0..2 {
            io.write32(g + PPC_IN_GPC_BASE + ppc * PPC_STRIDE + 0x038, ESR);
        }
        for reg in [0x420, 0x900, 0x1028, 0x824] {
            io.write32(g + reg, ESR);
        }
        for tpc in 0..u32::from(tpcs) {
            let t = g + TPC_IN_GPC_BASE + tpc * TPC_STRIDE;
            io.write32(t + 0x48c, ESR);
            io.write32(t + 0x508, 0xffff_ffff);
            io.write32(t + 0x50c, 0xffff_ffff);
            io.write32(t + 0x224, ESR);
            io.write32(t + 0x084, ESR);
            io.write32(t + 0x430, ESR);
            io.write32(t + 0x644, 0x00df_fffe);
            io.write32(t + 0x64c, 5);
        }
        io.write32(g + 0x2c90, 0xffff_ffff);
        io.write32(g + 0x2c94, 0xffff_ffff);
    }
    let rops = io.read32(0x12_006c) & 0xf;
    for rop in 0..rops {
        let r = 0x41_0000 + rop * 0x400;
        io.write32(r + 0x144, 0x4000_0000);
        io.write32(r + 0x070, 0x4000_0000);
        io.write32(r + 0x204, 0xffff_ffff);
        io.write32(r + 0x208, 0xffff_ffff);
    }
    io.write32(0x40_0054, 0x2c35_0f63);
}

/// nouveau `gf117_gr_init_zcull` (gm200 uses it): the zcull bank of every
/// screen tile (GPC broadcast 0x980.., eight 4-bit entries a word), per GPC
/// 0x914 = row offset << 8 | TPCs, 0x910 = 0x40000 | TPC total, 0x918 and
/// 0x41bfd4 = ceil(0x800000 / TPC total). The non-context list leaves the
/// banks at 0x7 and 0x41bfd4 at 0x800000 (one TPC). Tiles and row offset
/// from `tile_map` (580 `_nv033637rm`). False when the topology is refused.
pub fn init_zcull<I: Io>(io: &mut I) -> bool {
    let Ok(topo) = checked_topology(io) else {
        return false;
    };
    let Ok((tiles, row_offset)) = tile_map(&topo, &KEYS) else {
        return false;
    };
    let total = topo.tpc_total();
    if total == 0 {
        return false;
    }
    let magic = 0x0080_0000u32.div_ceil(total);
    let mut bank = [0u32; MAX_GPC];
    let mut i = 0;
    while i < total {
        let mut data = 0u32;
        let mut j = 0;
        while j < 8 && i + j < total {
            let gpc = usize::from(tiles[(i + j) as usize]).min(MAX_GPC - 1);
            data |= (bank[gpc] & 0xf) << (j * 4);
            bank[gpc] += 1;
            j += 1;
        }
        io.write32(0x41_8980 + (i / 8) * 4, data);
        i += 8;
    }
    let gpcs = usize::from(topo.gpc_count).min(MAX_GPC);
    for (gpc, &tpcs) in topo.tpc_count.iter().take(gpcs).enumerate() {
        let base = GPC_UNICAST_BASE + gpc as u32 * GPC_STRIDE;
        io.write32(base + 0x914, u32::from(row_offset) << 8 | u32::from(tpcs));
        io.write32(base + 0x910, 0x0004_0000 | total);
        io.write32(base + 0x918, magic);
    }
    io.write32(0x41_bfd4, magic);
    true
}

/// GR activity (nouveau `gf100_gr_wait_idle`: bit 0 = busy).
pub const GR_ACTIVITY: u32 = 0x40_060c;

/// What `gr_load` saw: GR idle after the list (0x40060c bit 0 clear), the
/// first list entry after whose write GR was busy, busy right after the
/// 0x400500 enable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrLoad {
    /// `init_zcull` wrote the zcull configuration.
    pub zcull: bool,
    /// FBP count (0x12006c) written into the ZROP/CROP counts.
    pub fbps: u32,
    /// 0x400500 as found (not written).
    pub fifo_access: u32,
    pub idle: bool,
    pub first_busy: Option<u32>,
    pub busy_after_enable: bool,
}

fn alloc_zeroed<V: Vram>(v: &mut V, bytes: u64) -> Option<u64> {
    let phys = v.alloc(bytes, 0x1000)?;
    v.zero(phys, bytes);
    Some(phys)
}

/// Builds the scratch channel and creates the golden image in `ctx`
/// (`ctx_bytes`, already zeroed by the caller). `memory` gets the buffers
/// once they are allocated (the test channel shares them).
pub fn run<E: Io + Vram>(
    e: &mut E,
    ctx: u64,
    ctx_bytes: u64,
    lists: &Lists<'_>,
    memory: &mut Backings,
) -> GoldenOutcome {
    super::golden_create_gm200::reset_diagnostics();
    let topo = match checked_topology(e) {
        Ok(t) => t,
        Err(status) => return refuse(e, status),
    };
    let mut sizes = Sizes::gm200_defaults();
    sizes.clamp(u32::from(KEYS.tpc_per_pes_limit));
    let attrib_bytes = attrib_cb_bytes(&sizes, topo.tpc_total()).div_ceil(0x1000) * 0x1000;
    let bundle_bytes = bundle_cb_bytes(&sizes);
    let mem = (|| {
        let inst = alloc_zeroed(e, 0x1000)?;
        let dir = alloc_zeroed(e, directory_bytes(BIG_PAGE_SHIFT))?;
        let table = alloc_zeroed(e, table_bytes(BIG_PAGE_SHIFT))?;
        let bundle = alloc_zeroed(e, bundle_bytes)?;
        let pagepool = alloc_zeroed(e, DEFAULT_PAGEPOOL_BYTES)?;
        let attrib = e.alloc(attrib_bytes, 0x1000)?;
        Some((inst, dir, table, bundle, pagepool, attrib))
    })();
    let Some((inst, dir, table, bundle, pagepool, attrib)) = mem else {
        return refuse(e, crate::rmapi::status::NO_MEMORY);
    };
    let layout = Layout {
        big_page_shift: BIG_PAGE_SHIFT,
        instance_block: inst,
        directory: dir,
        table,
    };
    let backings = Backings {
        ctx,
        ctx_bytes,
        bundle,
        bundle_bytes,
        pagepool,
        pagepool_bytes: DEFAULT_PAGEPOOL_BYTES,
        attrib,
        attrib_bytes,
    };
    *memory = backings;
    let Ok(mut space) = Space::new(layout) else {
        return refuse(e, NvStatus::INVALID_ARGUMENT);
    };
    let map = match map_buffers(&mut space, &backings) {
        Ok(m) => m,
        Err(status) => return refuse(e, status),
    };
    let written = space.writes(|phys, value| {
        Vram::write32(e, phys, value);
        Ok(())
    });
    if let Err(status) = written {
        return refuse(e, status);
    }
    for (phys, value) in instance_words(&space, &map) {
        Vram::write32(e, phys, value);
    }
    // `_nv033210rm`: golden header word at +0x1c = 1 before FECS method 0x09.
    Vram::write32(e, ctx + 0x1c, 1);
    e.flush();
    // FECS must not reach the scratch space before its translations are confirmed.
    if !invalidate_tlb(e, dir) {
        return refuse(e, super::gr_golden::TIMEOUT);
    }
    e.flush();

    // Before any GR work (the allocations can still refuse without touching GR).
    init_gpc_mmu(e);
    let inputs = Inputs {
        sw_ctx_load: lists.sw_ctx_load,
        sw_bundle_init: lists.sw_bundle_init,
        sw_method_init: lists.sw_method_init,
        buffers: map.buffers,
        sizes,
        geometry: topo.geometry(&KEYS),
    };
    create_golden(e, inst, &inputs, &mut |io: &mut E| {
        floorsweep(io, &topo, &KEYS)
    })
}

#[cfg(test)]
#[path = "golden_run_gm200_tests.rs"]
mod tests;
