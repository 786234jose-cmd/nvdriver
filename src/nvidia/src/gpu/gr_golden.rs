//! GV100 FECS golden context initialization: `_nv031734rm` (ctxsw reset),
//! `_nv031605rm` (FECS bind instance block), `_nv033275rm` (netlist `sw_ctx_load`,
//! `sw_bundle_init`, `sw_veid_bundle_init`, `sw_method_init` replay), and
//! `_nv013582rm` mode 2 (FECS WFI golden save).
//!
//! Every register offset, bitmask, mailbox clear register (`0x409840` via
//! `_nv031679rm`), instance operand encoding (`0x8000_0000 | (phys >> 12)` via
//! `_nv033352rm`), and method class filter (`_nv041172rm`) is verified against
//! `nv-kernel.o_binary` (580.178.04) and physical GV100 transcript lines
//! 169469-177468.
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;

pub const GR_STATUS: u32 = 0x40_0700;
pub const GR_ACTIVITY_PENDING: u32 = 0x40_060c;
pub const GR_CUR_CTX: u32 = 0x40_9b00;
pub const PMC_ENABLE: u32 = 0x200;
pub const PMC_ENABLE_GR: u32 = 1 << 12;

pub const FE_CTXSW_USER_STATE: u32 = 0x40_4170;
pub const FE_CTXSW_HALT_REG: u32 = 0x40_4154;
pub const FE_BUNDLE_ADDR: u32 = 0x40_0200;
pub const FE_BUNDLE_DATA: u32 = 0x40_0204;
pub const FE_BUNDLE_CONFIG: u32 = 0x40_0208;
pub const FE_METHOD_ADDR: u32 = 0x40_4488;
pub const FE_METHOD_DATA: u32 = 0x40_448c;
pub const GR_CLK_GATE_CTRL: u32 = 0x40_0088;

pub const FECS_METHOD_DATA: u32 = 0x40_9500;
pub const FECS_METHOD_PUSH: u32 = 0x40_9504;
pub const FECS_CTXSW_RESET_CTL: u32 = 0x40_9614;
pub const FECS_MAILBOX0: u32 = 0x40_9800;
pub const FECS_MAILBOX0_CLEAR: u32 = 0x40_9840;
pub const FECS_FORCE_CLK: u32 = 0x40_988c;
pub const GPCCS_FORCE_CLK: u32 = 0x41_a88c;
pub const BE_FORCE_CLK: u32 = 0x40_8a14;

pub const FECS_METHOD_SAVE: u32 = 0x01;
pub const FECS_METHOD_BIND: u32 = 0x03;
pub const FECS_METHOD_GOLDEN_SAVE: u32 = 0x09;

pub const CWD_GPC_TPC_ID_BASE: u32 = 0x40_5870;
pub const PD_GPC_TPC_ID_BASE: u32 = 0x40_6028;
pub const CWD_FS: u32 = 0x40_5b00;
pub const CWD_SM_ID_BASE: u32 = 0x40_5b60;
pub const CWD_GPC_TPC_SM_ID_BASE: u32 = 0x40_5ba0;
pub const GPC_UNICAST_BASE: u32 = 0x50_0000;
pub const GPC_STRIDE: u32 = 0x8000;
pub const TPC_IN_GPC_BASE: u32 = 0x4000;
pub const TPC_STRIDE: u32 = 0x800;
pub const PPC_IN_GPC_BASE: u32 = 0x3000;
pub const PPC_STRIDE: u32 = 0x200;
pub const GV100_MAX_SUBCTX: u32 = 64;

pub const SCC_RM_BUNDLE_CB_BASE: u32 = 0x40_8004;
pub const SCC_RM_BUNDLE_CB_SIZE: u32 = 0x40_8008;
pub const SCC_RM_PAGEPOOL_BASE: u32 = 0x40_800c;
pub const SCC_RM_PAGEPOOL: u32 = 0x40_8010;
pub const GPCS_SWDX_RM_BUNDLE_CB_BASE: u32 = 0x41_8e24;
pub const GPCS_SWDX_RM_BUNDLE_CB_SIZE: u32 = 0x41_8e28;
pub const GPCS_GCC_RM_PAGEPOOL_BASE: u32 = 0x41_9004;
pub const GPCS_GCC_RM_PAGEPOOL: u32 = 0x41_9008;
pub const GPCS_ATTRIB_CB_BASE: u32 = 0x41_9e00;
pub const GPCS_ATTRIB_CB_SIZE: u32 = 0x41_9e04;

/// GPU virtual addresses and sizes of the GV100 global GR circular buffers
/// programmed directly to registers by `_nv033774rm(..., 0)` (Row 9 of `_nv033275rm`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobalCtxBuffers {
    /// `BUNDLE_CB` GPU VA (e.g. `0x1_0000_6000`), size `0x3000`.
    pub bundle_cb_va: u64,
    pub bundle_cb_size: u32,
    /// `PAGEPOOL` GPU VA (e.g. `0x1_0020_0000`), size `0x2_0000`.
    pub pagepool_va: u64,
    /// `ATTRIBUTE_CB` GPU VA (e.g. `0x1_0100_0000`), size `0x98_2c00`.
    pub attrib_cb_va: u64,
    pub attrib_cb_size: u32,
}

pub const TIMEOUT: NvStatus = NvStatus(0x65);
pub const GENERIC: NvStatus = NvStatus(0xffff);

pub(crate) const MAX_POLLS: u32 = 200_000;

/// Live Pascal (`GP102`/`GP104`/`GP106`) PPC/GPC geometry used by `gp104_grctx`
/// golden context generation (`gp102_grctx_generate_attrib`, `gm107_grctx_generate_sm_id`,
/// `gm200_grctx_generate_dist_skip_table`, `gm200_grctx_generate_tpc_mask`,
/// `gp100_grctx_generate_smid_config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PascalTopology {
    /// Per-GPC per-PPC TPC counts (popcount of `ppc_tpc_masks[gpc][ppc]`).
    pub ppc_tpc_counts: [[u8; 3]; 6],
    /// Per-GPC per-PPC TPC bitmasks read from `0x50_0c30 + gpc * 0x8000 + ppc * 4`.
    pub ppc_tpc_masks: [[u8; 3]; 6],
    /// Per-GPC active PPC mask read from `0x50_0c50 + gpc * 0x8000` (low 3 bits).
    pub ppc_masks: [u8; 6],
    /// Maximum TPCs in any active PPC across the chip (3 on GP106).
    pub max_tpc_per_ppc: u8,
    /// Minimum non-zero TPCs in any active PPC across the chip (2 on GP106).
    pub min_tpc_per_ppc: u8,
    /// Architectural GPC ceiling for inverse SM table indexing (6 on GP102/104/106).
    pub gpc_max: u8,
    /// Architectural TPC-per-GPC stride for `0x40_41c4` TPC mask (5 on GP102/104/106).
    pub tpc_max: u8,
}

/// Netlist regions and floorsweep geometry replayed by `_nv033275rm` + `_nv033195rm`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GoldenRegions<'a> {
    /// Netlist region 4: 8-byte `(addr, data)` pairs (`GRinfo + 0x68/0x70`).
    pub sw_bundle_init: &'a [u8],
    /// Netlist region 5: 12-byte `(addr, index, value)` triples (`GRinfo + 0x180/0x188`).
    pub sw_ctx_load: &'a [u8],
    /// Netlist region 7: 8-byte `(addr, data)` pairs (`GRinfo + 0x98/0xa0`).
    pub sw_method_init: &'a [u8],
    /// Netlist region 0x1c: 8-byte `(addr, data)` pairs (`GRinfo + 0x78/0x80`).
    pub sw_veid_bundle_init: &'a [u8],
    /// Per-GPC TPC counts (up to 32 GPCs; unused entries are 0) for `_nv033195rm`.
    pub gpc_tpc_counts: [u8; 32],
    /// Active GPC count (`Graphics+c78`) for `CWD_FS` (`0x405b00`).
    pub gpc_count: u8,
    /// Total active TPC count (`Graphics+c90`) for `CWD_FS` (`0x405b00`).
    pub tpc_count: u8,
}

/// Register and delay provider for golden context creation.
pub trait Io {
    fn read32(&mut self, offset: u32) -> u32;
    /// Non-latching diagnostic register read (defaults to [`Self::read32`]).
    /// Implementations that latch operational I/O errors override this so post-step
    /// diagnostic sampling does not reject an otherwise successful golden save.
    fn read32_diag(&mut self, offset: u32) -> u32 {
        self.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32);
    fn delay_us(&mut self, microseconds: u32);
}

/// Instance-block target field (bits 29:28) of the FECS operand; same
/// encoding as the RAMIN PDB aperture (`VID_MEM` 0, `SYS_MEM_COH` 2, `SYS_MEM_NCOH` 3).
const fn aperture_target(aperture: Aperture) -> u32 {
    match aperture {
        Aperture::Video => 0,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNoncoherent => 3,
    }
}

/// `_nv033352rm(gpu, gr, phys_addr, 1)`: FECS instance operand
/// `0x8000_0000 | (target << 28) | ((phys_addr >> 12) & 0x0fff_ffff)`.
#[inline]
pub const fn inst_block_word(phys_addr: u64, aperture: Aperture) -> u32 {
    0x8000_0000 | (aperture_target(aperture) << 28) | (((phys_addr >> 12) as u32) & 0x0fff_ffff)
}

/// Whether RC may reset GR, given `fecs_cur_ctx` (0x409b00, laid out as
/// [`inst_block_word`]: valid bit 31, pointer 27:0). `is_faulting_context` says whether an
/// instance address belongs to the faulting TSG (any member channel can be the one FECS
/// loaded). When another group's valid context is resident, the faulting one was already
/// switched out; a reset would drop the resident context of another client without a save.
pub fn rc_may_reset_gr(fecs_cur_ctx: u32, is_faulting_context: impl Fn(u64) -> bool) -> bool {
    fecs_cur_ctx & 0x8000_0000 == 0
        || is_faulting_context(u64::from(fecs_cur_ctx & 0x0fff_ffff) << 12)
}

/// `inst_block_word` for `ADDR_FBMEM` (VID_MEM, target = 0).
#[inline]
pub const fn inst_block_word_vidmem(phys_addr: u64) -> u32 {
    inst_block_word(phys_addr, Aperture::Video)
}

/// `_nv041172rm(class_id)`: maps a method-init class ID to its GR class kind:
/// `0` = 3D, `1` = 2D (`0x902d`), `2` = I2M (`0xa140`/`0xcd40`), `3` = Compute, `4` = unknown.
pub const fn method_class_kind(class_id: u16) -> u32 {
    match class_id {
        0xb097 | 0xb197 | 0xc097 | 0xc197 | 0xc397 | 0xc597 | 0xc697 | 0xc797 | 0xc997 | 0xcb97
        | 0xcd97 | 0xce97 => 0,
        0x902d => 1,
        0xa140 | 0xcd40 => 2,
        0xb0c0 | 0xb1c0 | 0xc0c0 | 0xc1c0 | 0xc3c0 | 0xc5c0 | 0xc6c0 | 0xc7c0 | 0xc9c0 | 0xcbc0
        | 0xcdc0 | 0xcec0 => 3,
        _ => 4,
    }
}

pub use super::bar0_poll::is_pri_fault_word as is_pri_error;

/// Polls GR until idle (`_nv033729rm` core check: `0x400700`, `0x409b00`, `0x200`, `0x40060c`).
pub fn wait_gr_idle<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        // Check PMC_ENABLE_GR before reading PGRAPH registers: when GR is held in
        // reset (e.g. Maxwell GM108 teardown/suspend), GR_STATUS and GR_CUR_CTX
        // return 0xbadf_1100 (PRI_ERROR) and would falsely report TIMEOUT.
        let pmc = io.read32(PMC_ENABLE);
        if is_pri_error(pmc) {
            return TIMEOUT;
        }
        if (pmc & PMC_ENABLE_GR) == 0 {
            return NvStatus::OK;
        }
        let status = io.read32(GR_STATUS);
        let cur = io.read32(GR_CUR_CTX);
        if is_pri_error(status) || is_pri_error(cur) {
            return TIMEOUT;
        }
        if (cur & 0x8000_0000) == 0 {
            return NvStatus::OK;
        }
        let pending = io.read32(GR_ACTIVITY_PENDING);
        if is_pri_error(pending) {
            return TIMEOUT;
        }
        if (pending & 1) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031734rm` (slot `+0xf70`): halt FE ctxsw, force FECS/GPCCS/BE clocks,
/// assert & release ctxsw reset (`0x409614 = 0x70` -> `0x770`), restore clocks, unhalt FE.
pub fn ctxsw_reset<I: Io>(io: &mut I) -> NvStatus {
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    let mut halted = false;
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            io.write32(FE_CTXSW_USER_STATE, 0x10);
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            halted = true;
            break;
        }
        io.delay_us(1);
    }
    if !halted {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    // Slot +0x1240(1) (_nv031731rm): force FECS/GPCCS/BE clocks on + readback.
    // FE is halted from here until FE_CTXSW_USER_STATE = 0x10; every error exit
    // must issue a best-effort FE unhalt so context switching is not left stopped.
    let fecs_clk = io.read32(FECS_FORCE_CLK);
    if is_pri_error(fecs_clk) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(FECS_FORCE_CLK, fecs_clk | 0x10);
    let _ = io.read32(FECS_FORCE_CLK);
    let gpccs_clk = io.read32(GPCCS_FORCE_CLK);
    if is_pri_error(gpccs_clk) {
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(GPCCS_FORCE_CLK, gpccs_clk | 0x10);
    let _ = io.read32(GPCCS_FORCE_CLK);
    let be_clk = io.read32(BE_FORCE_CLK);
    if is_pri_error(be_clk) {
        io.write32(GPCCS_FORCE_CLK, gpccs_clk & !0x10);
        let _ = io.read32(GPCCS_FORCE_CLK);
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(BE_FORCE_CLK, be_clk | 0x10);
    let _ = io.read32(BE_FORCE_CLK);

    // Slot +0x11a0 (_nv033330rm): ctxsw reset pulse (3 us + readback each).
    let mut cleanup_ok = true;
    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        cleanup_ok = false;
    }
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        cleanup_ok = false;
    }

    // Slot +0x1240(0) (_nv031731rm): clear force-clock bit 4 + readback.
    for (reg, prev) in [
        (FECS_FORCE_CLK, fecs_clk),
        (GPCCS_FORCE_CLK, gpccs_clk),
        (BE_FORCE_CLK, be_clk),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            cleanup_ok = false;
            io.write32(reg, prev & !0x10);
        } else {
            io.write32(reg, v & !0x10);
        }
        let _ = io.read32(reg);
    }
    if !cleanup_ok {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FE_CTXSW_USER_STATE, 0x10);
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031605rm` for a video-memory instance block.
pub fn fecs_bind<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_bind_with_aperture(io, inst_block_phys, Aperture::Video)
}

/// `_nv031605rm`: clears `0x409840 = 0x30`, submits FECS method `0x03` with
/// `inst_block_word(inst_block_phys, aperture)`, polls `0x409800` for `0x10` (ok) or `0x21` (fail).
pub fn fecs_bind_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    io.write32(FECS_MAILBOX0_CLEAR, 0x30);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, FECS_METHOD_BIND);
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if is_pri_error(mb0) {
            return TIMEOUT;
        }
        if mb0 == 0x10 {
            return NvStatus::OK;
        }
        if mb0 == 0x21 {
            return GENERIC;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv013582rm` for a video-memory instance block.
pub fn fecs_save<I: Io>(io: &mut I, inst_block_phys: u64, method: u32) -> NvStatus {
    fecs_save_with_aperture(io, inst_block_phys, Aperture::Video, method)
}

/// `_nv013582rm` mode 0 (method `0x01`) or mode 2 (method `0x09`):
/// clears `0x409840 = 0x03`, submits FECS method with `inst_block_word(inst_block_phys, aperture)`,
/// polls `0x409800` for `0x01` (ok) or `0x02` (fail).
pub fn fecs_save_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
    method: u32,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    io.write32(FECS_MAILBOX0_CLEAR, 0x03);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, method);
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if is_pri_error(mb0) {
            return TIMEOUT;
        }
        if mb0 == 0x01 {
            return NvStatus::OK;
        }
        if mb0 == 0x02 {
            return GENERIC;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv013582rm` mode 2: FECS WFI golden save (method `0x09`).
pub fn fecs_golden_save<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_save(io, inst_block_phys, FECS_METHOD_GOLDEN_SAVE)
}

/// `_nv033702rm`: unloads the scratch context via FECS bind (method `0x03`) +
/// save/unload (method `0x01`), then clears bit 31 of `0x409b00` (`GR_CUR_CTX`).
pub fn fecs_unload_ctx<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        return st;
    }
    let st = fecs_save(io, inst_block_phys, FECS_METHOD_SAVE);
    let cur = io.read32(GR_CUR_CTX);
    if is_pri_error(cur) {
        return if st != NvStatus::OK { st } else { TIMEOUT };
    }
    io.write32(GR_CUR_CTX, cur & 0x7fff_ffff);
    st
}

/// Validates global circular-buffer GPU VAs before any MMIO write.
/// Returns `Ok(false)` for explicit all-zero no-buffer mode, `Ok(true)` when all
/// three VAs are non-zero, aligned, and encodable in 40-bit fields, or
/// `Err(NvStatus::INVALID_ARGUMENT)` for a partially populated or unencodable set.
fn validate_global_cb_vas(cb: &GlobalCtxBuffers) -> Result<bool, NvStatus> {
    let vas = [cb.bundle_cb_va, cb.pagepool_va, cb.attrib_cb_va];
    if vas.iter().all(|&va| va == 0) {
        return Ok(false);
    }
    if vas.contains(&0)
        || cb.pagepool_va & 0xff != 0
        || cb.bundle_cb_va & 0xff != 0
        || cb.attrib_cb_va & 0xfff != 0
        || vas.iter().any(|&va| va >> 40 != 0)
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    Ok(true)
}

/// Programs the common Volta/Pascal `PAGEPOOL` and `BUNDLE_CB` registers and
/// returns `(attrib_base, attrib_sz_word)`.
fn write_common_pagepool_and_bundle_cbs<I: Io>(io: &mut I, cb: &GlobalCtxBuffers) -> (u32, u32) {
    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_sz_word = 0x8000_0000 | (cb.bundle_cb_size >> 8);
    let attrib_base = (cb.attrib_cb_va >> 12) as u32;
    let attrib_sz_word = 0x8000_0000 | (cb.attrib_cb_size >> 7);

    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8007_d800);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, 0);
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    (attrib_base, attrib_sz_word)
}

/// `_nv033774rm(..., 0)` + `_nv031689rm` (Rows 9-10 of `_nv033275rm`):
/// programs global circular buffers (`PAGEPOOL`, `BUNDLE_CB`, `ATTRIBUTE_CB`) and
/// per-PPC CB sizes directly into PGRAPH registers before `sw_bundle_init`.
/// Matches `target/trace/b3-bar0.txt` lines 170373-170505.
pub fn program_global_ctx_buffers<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    match validate_global_cb_vas(cb) {
        Ok(false) => return NvStatus::OK,
        Ok(true) => {}
        Err(st) => return st,
    }
    let (attrib_base, attrib_sz_word) = write_common_pagepool_and_bundle_cbs(io, cb);
    io.write32(0x40_64c8, 0x0180_1680);
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);
    io.write32(GPCS_ATTRIB_CB_BASE, attrib_base);
    io.write32(GPCS_ATTRIB_CB_SIZE, attrib_sz_word);
    io.write32(0x40_5830, 0x480);
    io.write32(0x40_585c, 0x800);
    io.write32(0x40_64c4, 0x0200_ffff);

    // `_nv031689rm` -> `_nv031699rm`: per-PPC CB offsets & sizes (3 PPCs per GPC on GV100).
    let gpc_count = usize::from(regions.gpc_count).min(6);
    let mut beta_off = 0x1_e000u32;
    let mut alpha_off = 0u32;
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let tpc_cnt = usize::from(tpc_cnt_u8);
        for ppc in 0..3u32 {
            let ppc_base = gpc_base + PPC_IN_GPC_BASE + ppc * PPC_STRIDE;
            let ppc_tpcs = if ppc == 0 && tpc_cnt >= 7 { 3u32 } else { 2u32 };
            io.write32(ppc_base + 0xc0, 0x2730);
            io.write32(ppc_base + 0xf4, beta_off);
            io.write32(ppc_base + 0xf0, 0xd80);
            io.write32(ppc_base + 0xe4, ppc_tpcs * 0x800);
            io.write32(ppc_base + 0xf8, alpha_off);
            io.write32(0x41_8ea0 + ppc_global * 4, 0xd80);
            beta_off += 0x2730;
            alpha_off += ppc_tpcs * 0xc00;
            ppc_global += 1;
        }
    }
    io.write32(0x41_81e4, 0x100);
    io.write32(0x41_befc, 0x100);
    let v = io.read32(0x41_980c);
    if is_pri_error(v) {
        return TIMEOUT;
    }
    io.write32(0x41_980c, v | 0x10);
    let v = io.read32(0x41_be08);
    if is_pri_error(v) {
        return TIMEOUT;
    }
    io.write32(0x41_be08, v | 0x4);
    NvStatus::OK
}

/// GM107 global circular buffers (`_nv031693rm`, `_nv031695rm`, `_nv031690rm`, `_nv031684rm`,
/// `_nv031669rm`, `_nv031637rm` in 580.178.04 `nv-kernel.o_binary`):
/// - Bundle CB: `0x3000` B (`0x4064c8 = 0x0180_02c0`)
/// - Pagepool: `0x80` pages (`0x408010/0x4064cc/0x418e30 = 0x8000_0080`, `0x419008 = 0x80`)
/// - Attrib CB: `attrib_default = 0xaa0`, `attrib_max = 0xff0`, `alpha_default = 0x1000`,
///   `alpha_max = 0x1800`, 1 PPC per GPC (`0x405830 = 0x0aa0_1000`, `0x4064c4 = 0x0400_ffff`).
pub fn program_global_ctx_buffers_gm107<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    match validate_global_cb_vas(cb) {
        Ok(false) => return NvStatus::OK,
        Ok(true) => {}
        Err(st) => return st,
    }
    const ATTRIB_DEFAULT: u32 = 0xaa0;
    const ATTRIB_MAX: u32 = 0xff0;
    const ALPHA_DEFAULT: u32 = 0x1000;
    const ALPHA_MAX: u32 = 0x1800;
    const PAGEPOOL_PAGES: u32 = 0x80;

    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_chunks = (cb.bundle_cb_size >> 8) & 0x7ff;
    let bundle_sz_word = 0x8000_0000 | bundle_chunks;
    let bundle_state_limit = ((cb.bundle_cb_size >> 5).min(0x2c0)) & 0xfff;
    let attrib_base = ((cb.attrib_cb_va >> 12) as u32) & 0x0fff_ffff;

    // `_nv031695rm`: Pagepool.
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8000_0000 | PAGEPOOL_PAGES);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, PAGEPOOL_PAGES);
    io.write32(0x40_64cc, 0x8000_0000 | PAGEPOOL_PAGES);
    io.write32(0x41_8e30, 0x8000_0000 | PAGEPOOL_PAGES);

    // `_nv031693rm`: Bundle CB.
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(0x40_64c8, (bundle_state_limit << 16) | 0x2c0);

    // `_nv031690rm`: Attrib CB base (GM107: SETUP + PE + MPC; no 0x419e00/0x419e04).
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);

    // `_nv031684rm`: Attrib/Alpha CB sizes + per-PPC layout (GM107 has 1 PPC per GPC).
    io.write32(0x40_5830, (ATTRIB_DEFAULT << 16) | ALPHA_DEFAULT);
    io.write32(0x40_64c4, (ALPHA_DEFAULT << 14) | 0xffff);

    let gpc_count = usize::from(regions.gpc_count).min(32);
    let total_tpcs = u32::from(regions.tpc_count);
    let mut beta_off = 0u32;
    let mut alpha_off = total_tpcs.saturating_mul(ATTRIB_MAX);
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = u32::from(tpc_cnt_u8);
        if tpc_cnt == 0 {
            continue;
        }
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let ppc_base = gpc_base + PPC_IN_GPC_BASE;
        let beta_size = ATTRIB_DEFAULT.saturating_mul(tpc_cnt) & 0xffff;
        let alpha_size = ALPHA_DEFAULT.saturating_mul(tpc_cnt) & 0xffff;
        io.write32(ppc_base + 0xc0, beta_size);
        io.write32(ppc_base + 0xf4, beta_off & 0x3f_ffff);
        io.write32(ppc_base + 0xe4, alpha_size);
        io.write32(ppc_base + 0xf8, alpha_off & 0x3f_ffff);
        io.write32(
            0x41_8ea0 + ppc_global * 4,
            ((beta_size / 3) << 16) | beta_size,
        );
        beta_off = beta_off.saturating_add(ATTRIB_MAX.saturating_mul(tpc_cnt));
        alpha_off = alpha_off.saturating_add(ALPHA_MAX.saturating_mul(tpc_cnt));
        ppc_global += 1;
    }

    // `_nv031687rm` (GM107 OBJGR slot `+0xd48`, called by `_nv033275rm`): enable global
    // circular buffers across PE, WWDX, PD, DS, SETUP, and MPC broadcast registers.
    for (reg, mask) in [
        (0x41_980c, 0x10),
        (0x41_be08, 0x4),
        (0x40_64c0, 0x8000_0000),
        (0x40_5800, 0x0800_0000),
        (0x41_8c6c, 0x1),
        (0x41_9c00, 0x8),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            return TIMEOUT;
        }
        io.write32(reg, v | mask);
    }
    NvStatus::OK
}

/// Writes the CWD/PD per-GPC TPC counts, `CWD_FS`, and CWD SM-ID forward/inverse tables.
fn write_cwd_pd_tables<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    sm_id: u32,
    cwd_sm_words: &[u32; 16],
    inv_sm_words: &[u32; 16],
) {
    // `_nv033195rm`: CWD and PD per-GPC TPC counts.
    for word_idx in 0..4usize {
        let base = word_idx * 8;
        let mut packed = 0u32;
        for lane in 0..8usize {
            let cnt = u32::from(regions.gpc_tpc_counts[base + lane] & 0xf);
            packed |= cnt << (lane * 4);
        }
        io.write32(CWD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
        io.write32(PD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
    }
    io.write32(
        CWD_FS,
        (u32::from(regions.tpc_count) << 8) | u32::from(regions.gpc_count),
    );

    // `_nv033310rm` (slot +0xa80): CWD SM-to-GPC/TPC and inverse GPC/TPC-to-SM tables.
    let num_sm_words = if sm_id == 0 {
        0
    } else {
        (((sm_id - 1) >> 2) + 1).min(16) as usize
    };
    for (i, &w) in cwd_sm_words.iter().enumerate().take(num_sm_words) {
        io.write32(CWD_SM_ID_BASE + (i as u32) * 4, w);
    }
    for (i, &w) in inv_sm_words.iter().enumerate() {
        io.write32(CWD_GPC_TPC_SM_ID_BASE + (i as u32) * 4, w);
    }
}

#[inline]
fn rmw32_required<I: Io>(io: &mut I, offset: u32, clear_mask: u32, set_mask: u32) -> NvStatus {
    let v = io.read32(offset);
    if is_pri_error(v) {
        return TIMEOUT;
    }
    io.write32(offset, (v & !clear_mask) | set_mask);
    NvStatus::OK
}

/// Maxwell2 (`GM200`) global circular buffers (`PAGEPOOL`, `BUNDLE_CB`, `ATTRIBUTE_CB`),
/// per-PPC CB sizes, and DS/PD/SWDX/TPC enables matching `580.178.04` GM200 HALs
/// (`_nv031695rm`, `_nv031693rm`, `_nv031690rm`, `_nv031684rm`, `_nv031687rm`).
///
/// # GM200 PES read contract
/// Every active GM200 GPC (`tpc_cnt > 0`) exposes both `GPC_GPM_PD_PES_TPC_ID_MASK(0)`
/// (`gpc_base + 0xc30`) and `GPC_GPM_PD_PES_TPC_ID_MASK(1)` (`gpc_base + 0xc34`).
/// Both registers are read and validated across all active GPCs before any CB register
/// (including per-PPC beta/alpha offsets) is written:
/// - A PRI error word on either PES register is rejected (`TIMEOUT`); mixed valid-mask
///   and PRI-fault PES reads on a GPC are explicitly disallowed so fallback counts can
///   never combine with a live mask to overrun the GPC or chip TPC budget.
/// - When both masks are zero (synthetic/unpopulated I/O such as unit-test mocks), the
///   deterministic 2+2 split `(tpc_cnt.min(2), tpc_cnt.saturating_sub(2).min(2))` is used.
/// - When either mask is non-zero, both masks must be disjoint (`(m0 & m1) == 0`) and
///   their popcount sum must not exceed `tpc_cnt`.
/// - Across all active GPCs, the total assigned TPC count must not exceed `regions.tpc_count`,
///   guaranteeing `beta_off <= total_tpcs * BETA_MAX == alpha_off_start` with no overlap.
#[must_use]
pub fn program_global_ctx_buffers_gm200<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    let vas = [cb.bundle_cb_va, cb.pagepool_va, cb.attrib_cb_va];
    if vas.iter().all(|&va| va == 0) {
        return NvStatus::OK;
    }
    // A partially populated set is incomplete setup, not no-buffer mode.
    if vas.contains(&0) {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Each VA must be encodable in its register field without truncation:
    // pagepool and bundle CB are stored >> 8 in 32 bits, attrib >> 12,
    // and bundle_cb_size must fit in the 11-bit 256-byte block field (1..=0x7ff).
    if cb.pagepool_va & 0xff != 0
        || cb.bundle_cb_va & 0xff != 0
        || cb.attrib_cb_va & 0xfff != 0
        || vas.iter().any(|&va| va >> 40 != 0)
        || cb.bundle_cb_size == 0
        || (cb.bundle_cb_size & 0xff) != 0
        || (cb.bundle_cb_size >> 8) > 0x7ff
    {
        return NvStatus::INVALID_ARGUMENT;
    }

    let gpc_count = usize::from(regions.gpc_count).min(6);
    let chip_tpcs = u32::from(regions.tpc_count);
    let mut ppc_counts = [[0u32; 2]; 6];
    let mut assigned_tpcs = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = u32::from(tpc_cnt_u8);
        if tpc_cnt == 0 {
            continue;
        }
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let pes0 = io.read32(gpc_base + 0xc30);
        let pes1 = io.read32(gpc_base + 0xc34);
        if is_pri_error(pes0) || is_pri_error(pes1) {
            return TIMEOUT;
        }
        let m0 = pes0 & 0xff;
        let m1 = pes1 & 0xff;
        let (c0, c1) = if m0 == 0 && m1 == 0 {
            (tpc_cnt.min(2), tpc_cnt.saturating_sub(2).min(2))
        } else {
            if (m0 & m1) != 0 {
                return TIMEOUT;
            }
            (m0.count_ones(), m1.count_ones())
        };
        let gpc_sum = c0 + c1;
        if gpc_sum > tpc_cnt {
            return TIMEOUT;
        }
        assigned_tpcs = assigned_tpcs.saturating_add(gpc_sum);
        ppc_counts[gpc] = [c0, c1];
    }
    if assigned_tpcs > chip_tpcs {
        return TIMEOUT;
    }

    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_blocks = (cb.bundle_cb_size >> 8) & 0x7ff;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_sz_word = 0x8000_0000 | bundle_blocks;
    let attrib_base = ((cb.attrib_cb_va >> 12) as u32) & 0x0fff_ffff;

    // `_nv031695rm` + `_nv031618rm`: Maxwell pagepool (`grinfo_40 = 0x80` -> 128 pages = 32 KiB).
    const GM200_PAGEPOOL_PAGES: u32 = 0x80;
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8000_0000 | GM200_PAGEPOOL_PAGES);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, GM200_PAGEPOOL_PAGES);
    io.write32(0x40_64cc, 0x8000_0000 | GM200_PAGEPOOL_PAGES);
    io.write32(0x41_8e30, 0x8000_0000 | GM200_PAGEPOOL_PAGES);

    // `_nv031693rm` + `_nv031638rm`: Maxwell bundle CB + PD_AB_DIST_CONFIG_2 (0x4064c8).
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    let state_limit = (bundle_blocks << 3).min(0x780);
    io.write32(0x40_64c8, (state_limit << 16) | 0x780);

    // `_nv031690rm`: Maxwell attribute CB base in SETUP/PE/MPC (GM200 has no 0x419e00/04).
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);

    // `_nv031684rm` + `_nv031670rm` + `_nv033349rm`:
    //   BETA_DEFAULT = 0x400, BETA_MAX = 0x600 (1.5x), ALPHA_DEFAULT = 0x1000, ALPHA_MAX = 0x1800.
    //   0x405830 = (BETA_DEFAULT << 16) | ALPHA_DEFAULT; 0x4064c4 = (ALPHA_DEFAULT << 14) | 0xffff;
    //   beta_off starts at 0, alpha_off starts at total_tpcs * BETA_MAX;
    //   per-PPC: +0xc0 = beta_sz, +0xf4 = beta_off, +0xe4 = alpha_sz, +0xf8 = alpha_off,
    //            0x418ea0 + 4*ppc_global = ((beta_sz / 3) << 16) | beta_sz.
    const BETA_DEFAULT: u32 = 0x400;
    const BETA_MAX: u32 = 0x600;
    const ALPHA_DEFAULT: u32 = 0x1000;
    const ALPHA_MAX: u32 = 0x1800;
    io.write32(0x40_5830, (BETA_DEFAULT << 16) | ALPHA_DEFAULT);
    io.write32(0x40_64c4, (ALPHA_DEFAULT << 14) | 0xffff);

    let total_tpcs = chip_tpcs.max(1);
    let mut beta_off = 0u32;
    let mut alpha_off = total_tpcs * BETA_MAX;
    let mut ppc_global = 0u32;
    for (gpc, &gpc_ppc_counts) in ppc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for (ppc, &ppc_tpcs) in gpc_ppc_counts.iter().enumerate() {
            let ppc_base = gpc_base + PPC_IN_GPC_BASE + (ppc as u32) * PPC_STRIDE;
            let beta_sz = ppc_tpcs * BETA_DEFAULT;
            let alpha_sz = ppc_tpcs * ALPHA_DEFAULT;
            io.write32(ppc_base + 0xc0, beta_sz & 0xffff);
            io.write32(ppc_base + 0xf4, beta_off & 0x3f_ffff);
            io.write32(ppc_base + 0xe4, alpha_sz & 0xffff);
            io.write32(ppc_base + 0xf8, alpha_off & 0x3f_ffff);
            io.write32(
                0x41_8ea0 + ppc_global * 4,
                ((beta_sz / 3) << 16) | (beta_sz & 0xffff),
            );
            beta_off += ppc_tpcs * BETA_MAX;
            alpha_off += ppc_tpcs * ALPHA_MAX;
            ppc_global += 1;
        }
    }

    // `_nv031687rm`: post-CB enables in TPCS, PPCS, PD, DS, GPCS.
    for (reg, set_mask) in [
        (0x41_980c, 0x10),
        (0x41_be08, 0x4),
        (0x40_64c0, 0x8000_0000),
        (0x40_5800, 0x0800_0000),
        (0x41_8c6c, 0x1),
        (0x41_9c00, 0x8),
    ] {
        let st = rmw32_required(io, reg, 0, set_mask);
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

/// Maxwell2 (`GM200`) screen tile map and Primitive Distributor skip table loader
/// (`_nv033211rm` + `_nv033637rm` + `_nv033195rm`):
/// programs `GPCS_CRSTR_MAP_TABLE_*` (`0x418bb8`, `0x418b08..0x418b1c`),
/// `GPCS_PPCS_WWDX_MAP_TABLE_*` (`0x41bfd0`, `0x41bfe4`, `0x41bf00..0x41bf14`),
/// `RSTR2D_MAP_TABLE_*` (`0x4078bc`, `0x40780c..0x407820`), and
/// `PD_DIST_SKIP_TABLE(0..7)` (`0x4064d0..0x4064ec`).
#[must_use]
pub fn program_tile_map_gm200<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) -> NvStatus {
    let gpc_count = usize::from(regions.gpc_count).min(6);
    let total_tpcs = usize::from(regions.tpc_count).min(32);
    if gpc_count == 0 || total_tpcs == 0 {
        return NvStatus::OK;
    }
    // `_nv033211rm`: reuse the reconstructed stock tile-map distribution and row-offset
    // selection (`gr_init::compute_tile_map`) across the active GPC TPC counts.
    let mut counts = [0u32; 6];
    let mut sum = 0u32;
    for (slot, &c) in counts
        .iter_mut()
        .zip(regions.gpc_tpc_counts.iter())
        .take(gpc_count)
    {
        *slot = u32::from(c);
        sum = sum.saturating_add(*slot);
    }
    let n = sum.min(total_tpcs as u32);
    if n == 0 {
        return NvStatus::OK;
    }
    let mut tiles = [0u8; 32];
    let row_offset =
        super::gr_init::compute_tile_map(&counts[..gpc_count], n, &mut tiles[..n as usize]);
    // `_nv033637rm`: pack 6 x 5-bit (3-bit GPC ID) entries per register across 6 registers.
    let mut packed = [0u32; 6];
    for (word, slot) in packed.iter_mut().enumerate() {
        let base = word * 6;
        let mut val = 0u32;
        for lane in 0..6usize {
            let ti = base + lane;
            if ti < 32 {
                val |= u32::from(tiles[ti] & 0x7) << (lane * 5);
            }
        }
        *slot = val;
    }
    let cfg = (n << 8) | (row_offset & 0xff);
    // GPCS_CRSTR (`0x41_8b00`).
    io.write32(0x41_8bb8, cfg);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x41_8b08 + (i as u32) * 4, w);
    }
    // GPCS_PPCS_WWDX (`0x41_be00` + `0x1d0`, `0x1e4`, `0x100..0x114`).
    let wwdx_cfg = cfg | ((n & 0x1f) << 16) | (((32 % n) & 0x1f) << 24);
    let wwdx_cfg2 = ((64 % n) & 0x1f)
        | (((128 % n) & 0x1f) << 5)
        | (((256 % n) & 0x1f) << 10)
        | (((512 % n) & 0x1f) << 15)
        | (((1024 % n) & 0x1f) << 20)
        | (((2048 % n) & 0x1f) << 25);
    io.write32(0x41_bfd0, wwdx_cfg);
    io.write32(0x41_bfe4, wwdx_cfg2);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x41_bf00 + (i as u32) * 4, w);
    }
    // RSTR2D (`0x40_7800`).
    io.write32(0x40_78bc, cfg);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x40_780c + (i as u32) * 4, w);
    }
    // PD_DIST_SKIP_TABLE(0..7) (`0x40_64d0..0x40_64ec`) + `0x40_6500` (`_nv033195rm`).
    for i in 0..8u32 {
        io.write32(0x40_64d0 + i * 4, 0);
    }
    io.write32(0x40_6500, 0);

    // `_nv033278rm` (`_nv033609rm` + `_nv033643rm` + `_nv033420rm` + `_nv033424rm` + `_nv033393rm`):
    // PPC(0,0)+0x18 |= 1, GPC tile-local map (`0x418980..`), per-GPC ZCULL/TPCM counts & share
    // (`gpc+0x910/0x914/0x918`, `0x41bfd4`), and GPC_BROADCAST+0x1d0.
    let p0 = io.read32(GPC_UNICAST_BASE + PPC_IN_GPC_BASE + 0x18);
    if is_pri_error(p0) {
        return TIMEOUT;
    }
    io.write32(GPC_UNICAST_BASE + PPC_IN_GPC_BASE + 0x18, p0 | 1);
    let tile_words = (n as usize).div_ceil(8);
    let mut entry = 0usize;
    for wi in 0..tile_words {
        let mut word = 0u32;
        for pos in 0..8usize {
            let val = if entry < (n as usize) {
                let owner = tiles[entry];
                tiles[..entry].iter().filter(|&&e| e == owner).count() as u32
            } else {
                0
            };
            word |= (val & 7) << (4 * pos);
            entry += 1;
        }
        io.write32(0x41_8980 + (wi as u32) * 4, word);
    }
    let share = (1u32 << 23).div_ceil(n) & 0xff_ffff;
    for (gpc, &cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let cnt = u32::from(cnt_u8);
        io.write32(gpc_base + 0x914, ((row_offset & 0xf) << 8) | (cnt & 0xf));
        io.write32(gpc_base + 0x910, (n & 0x1ff) | ((cnt & 0xf) << 16));
        io.write32(gpc_base + 0x918, share);
        // Stock GM200 slot +0xfd8 is `_nv033398rm` (no-op); `gpc_base + 0xc50` -> `0x41_81d0`
        // (`_nv033397rm`) is GP102+ only and PRI-faults on GM200.
    }
    io.write32(0x41_bfd4, share);
    NvStatus::OK
}

/// `_nv033196rm` (`_nv033195rm` + `_nv033400rm`/`_nv033409rm` + `_nv033310rm`):
/// programs per-TPC/GPC SM ID registers, CWD/PD per-GPC TPC counts (`0x405870..0x40587c`,
/// `0x406028..0x406034`), `CWD_FS` (`0x405b00 = (tpc_count << 8) | gpc_count`),
/// and CWD SM ID lookup tables (`0x405b60..`, `0x405ba0..0x405bdc`).
pub fn program_cwd_floorsweep<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    program_cwd_floorsweep_for(io, regions, false);
}

fn program_cwd_floorsweep_for<I: Io>(io: &mut I, regions: &GoldenRegions<'_>, is_gm200: bool) {
    if regions.gpc_count == 0 {
        return;
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);

    // `_nv033400rm`: Maxwell uses `_nv033405rm` (`SM_CONFIG` at `tpc_base + 0x698`);
    // GV100 uses `_nv033409rm` (`tpc_base + 0x608`).
    let sm_cfg_off = if is_gm200 { 0x698u32 } else { 0x608u32 };
    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    let mut fe_tpc_fs_mask = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = usize::from(tpc_cnt_u8);
        if is_gm200 && gpc < 8 {
            let mask = if tpc_cnt >= 4 {
                0xfu32
            } else {
                (1u32 << tpc_cnt) - 1
            };
            fe_tpc_fs_mask |= mask << (gpc * 4);
        }
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for tpc in 0..tpc_cnt {
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + sm_cfg_off, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_count + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    // `_nv033312rm` (`+0xa78`): Maxwell FE active TPC floorsweep mask (`0x4041c4`).
    if is_gm200 {
        io.write32(0x40_41c4, fe_tpc_fs_mask);
    }
    write_cwd_pd_tables(io, regions, sm_id, &cwd_sm_words, &inv_sm_words);
}

fn wait_fe_bundle_ready<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let st = io.read32(GR_STATUS);
        if is_pri_error(st) {
            return TIMEOUT;
        }
        if (st & 4) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

fn replay_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_BUNDLE_ADDR, addr);
        let st = if (addr as i16) == -0x1f00 {
            wait_gr_idle(io)
        } else {
            wait_fe_bundle_ready(io)
        };
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

/// `_nv033228rm` (slot +0x1148) + `_nv033739rm` (slot +0x1150):
/// for every `sw_veid_bundle_init` entry with `(addr as i16) != -0x1f00`,
/// broadcasts `addr | ((veid & 0x3f) << 20)` across all 64 GV100 VEIDs;
/// for `(addr as i16) == -0x1f00` (`0xe100`), writes `addr` once and waits for GR idle.
fn replay_veid_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        if (addr as i16) == -0x1f00 {
            io.write32(FE_BUNDLE_ADDR, addr);
            let st = wait_gr_idle(io);
            if st != NvStatus::OK {
                return st;
            }
        } else {
            for veid in 0..GV100_MAX_SUBCTX {
                io.write32(FE_BUNDLE_ADDR, addr | ((veid & 0x3f) << 20));
                let st = wait_fe_bundle_ready(io);
                if st != NvStatus::OK {
                    return st;
                }
            }
        }
    }
    NvStatus::OK
}

fn replay_sw_ctx_load<I: Io>(io: &mut I, list: &[u8]) {
    for chunk in list.as_chunks::<12>().0 {
        let addr = crate::le::idx::u32(chunk, 0);
        let value = crate::le::idx::u32(chunk, 8);
        io.write32(addr, value);
    }
}

fn replay_sw_method_init<I: Io>(io: &mut I, list: &[u8]) {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = crate::le::idx::u32(chunk, 0);
        let data = crate::le::idx::u32(chunk, 4);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }
}

/// Replays `sw_bundle_init` and `sw_veid_bundle_init` while holding `GR_CLK_GATE_CTRL`
/// bits 18:17 clear (`_nv033490rm`), restoring both `GR_CLK_GATE_CTRL` and
/// `FE_CTXSW_HALT_REG` (`saved_404154`) on every path.
fn replay_bundles_with_clk_gate<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    saved_404154: u32,
) -> NvStatus {
    let saved_clk = io.read32(GR_CLK_GATE_CTRL);
    if is_pri_error(saved_clk) {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return TIMEOUT;
    }
    io.write32(GR_CLK_GATE_CTRL, saved_clk & 0xfff9_ffff);

    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let mut st = replay_bundle_list(io, regions.sw_bundle_init);
    if st == NvStatus::OK {
        st = replay_veid_bundle_list(io, regions.sw_veid_bundle_init);
    }
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st == NvStatus::OK {
        st = wait_gr_idle(io);
    }
    let clk = io.read32(GR_CLK_GATE_CTRL);
    let clk_err = is_pri_error(clk);
    let restore_clk = if clk_err { saved_clk } else { clk };
    io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
    io.write32(FE_CTXSW_HALT_REG, saved_404154);
    if st != NvStatus::OK {
        return st;
    }
    if clk_err {
        return TIMEOUT;
    }
    NvStatus::OK
}

/// `_nv033275rm`: replays `sw_ctx_load`, global CBs, `sw_bundle_init`,
/// `sw_veid_bundle_init`, and `sw_method_init` onto the bound Graphics context.
pub fn replay_init_lists<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // sw_ctx_load (netlist region 5): 12-byte (addr, index, value) triples.
    replay_sw_ctx_load(io, regions.sw_ctx_load);

    // Slot +0xbb0 (_nv033574rm).
    let r = io.read32(0x41_9bd8);
    if is_pri_error(r) {
        return TIMEOUT;
    }
    io.write32(0x41_9bd8, (r & 0xffff_f8ff) | 0x300);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // Save & clear 0x404154; abort before modifying or restoring on failed read.
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return TIMEOUT;
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    // Row 9 & 10: `_nv033774rm(..., 0)` global CBs + `_nv031689rm` per-PPC CBs.
    let st = program_global_ctx_buffers(io, regions, global_cbs);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    // Slot +0xa48 (_nv033196rm -> _nv033195rm): CWD/PD floorsweep + SM ID tables.
    program_cwd_floorsweep(io, regions);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    let st = replay_bundles_with_clk_gate(io, regions, saved_404154);
    if st != NvStatus::OK {
        return st;
    }

    // sw_method_init (netlist region 7): 8-byte (addr, data) pairs.
    replay_sw_method_init(io, regions.sw_method_init);

    // Slot +0x1008 (_nv031591rm) post-init enables observed in GV100 transcript.
    for (reg, mask) in [
        (0x41_8800, 0x20_0000),
        (0x41_be10, 0x80_0000),
        (0x40_8804, 0x400_0000),
    ] {
        let r = io.read32(reg);
        if is_pri_error(r) {
            return TIMEOUT;
        }
        io.write32(reg, r | mask);
    }

    wait_gr_idle(io)
}

/// Diagnostic outcome of [`create_golden_diag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenOutcome {
    pub status: NvStatus,
    /// Step where execution stopped (or `7` on full completion):
    /// `1` = pre-idle, `2` = ctxsw_reset, `3` = fecs_bind, `4` = replay_init_lists,
    /// `5` = fecs_golden_save, `6` = fecs_unload_ctx, `7` = post-idle / done.
    pub step: u32,
    pub fecs_mailbox0: u32,
    pub gr_status: u32,
    /// True when FECS context retirement failed (bind timeout or failed cleanup/step-6 unload),
    /// signalling that the caller must quiesce/reset GR before releasing scratch state.
    pub unload_failed: bool,
}

fn create_golden_diag_with<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    replay: impl FnOnce(&mut I) -> NvStatus,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32, unload_failed: bool| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32_diag(FECS_MAILBOX0),
        gr_status: io.read32_diag(GR_STATUS),
        unload_failed,
    };
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return finish(io, st, 1, false);
    }
    let st = ctxsw_reset(io);
    if st != NvStatus::OK {
        return finish(io, st, 2, false);
    }
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        // Bind may have already been accepted by FECS before polling failed; attempt
        // ctxsw reset and verify GR idle so callers know whether scratch state is still live.
        let mut diag = finish(io, st, 3, false);
        let reset_ok = ctxsw_reset(io) == NvStatus::OK;
        let idle_ok = wait_gr_idle(io) == NvStatus::OK;
        // Reset and idle alone do not prove the scratch context is unloaded:
        // GR_CUR_CTX bit 31 stays set while it is live.
        let cur = io.read32(GR_CUR_CTX);
        let retired = !is_pri_error(cur) && (cur & 0x8000_0000) == 0;
        if !(reset_ok && idle_ok && retired) {
            diag.unload_failed = true;
        }
        return diag;
    }
    let st = replay(io);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 4, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 5, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    // `_nv033702rm`: unload scratch context and clear GR_CUR_CTX valid bit 31.
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        let diag = finish(io, st, 6, true);
        let _ = ctxsw_reset(io);
        let _ = wait_gr_idle(io);
        return diag;
    }
    let st = wait_gr_idle(io);
    finish(io, st, 7, st != NvStatus::OK)
}

/// Complete Maxwell2 (`GM200`) golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag_gm200<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    if regions.sw_ctx_load.is_empty()
        || !regions.sw_ctx_load.len().is_multiple_of(12)
        || regions.sw_bundle_init.is_empty()
        || !regions.sw_bundle_init.len().is_multiple_of(8)
        || regions.sw_method_init.is_empty()
        || !regions.sw_method_init.len().is_multiple_of(8)
    {
        return GoldenOutcome {
            status: NvStatus::INVALID_ARGUMENT,
            step: 0,
            fecs_mailbox0: 0,
            gr_status: 0,
            unload_failed: false,
        };
    }
    create_golden_diag_impl(io, inst_block_phys, regions, global_cbs, true)
}

/// Maxwell/Pascal (`_nv033728rm`) GR idle poll: `(GR_STATUS & 0xffff_ff7e) == 0`.
pub fn wait_gr_idle_gm200<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let pmc = io.read32(PMC_ENABLE);
        if is_pri_error(pmc) {
            return TIMEOUT;
        }
        if (pmc & PMC_ENABLE_GR) == 0 {
            return NvStatus::OK;
        }
        let status = io.read32(GR_STATUS);
        if is_pri_error(status) {
            return TIMEOUT;
        }
        if (status & 0xffff_ff7e) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

fn wait_gr_idle_for<I: Io>(io: &mut I, _is_gm200: bool) -> NvStatus {
    // `_nv033729rm` (`grWaitIdle_GM107`) applies to GM107+, GM20x, GP10x, and GV100.
    wait_gr_idle(io)
}

fn replay_bundle_list_for<I: Io>(io: &mut I, list: &[u8], is_gm200: bool) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_BUNDLE_ADDR, addr);
        let st = if (addr as i16) == -0x1f00 {
            wait_gr_idle_for(io, is_gm200)
        } else {
            wait_fe_bundle_ready(io)
        };
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

fn replay_init_lists_impl<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
    is_gm200: bool,
) -> (NvStatus, u32) {
    if !regions.sw_ctx_load.len().is_multiple_of(12)
        || !regions.sw_bundle_init.len().is_multiple_of(8)
        || (!is_gm200 && !regions.sw_veid_bundle_init.len().is_multiple_of(8))
        || !regions.sw_method_init.len().is_multiple_of(8)
        || (is_gm200
            && (regions.sw_ctx_load.is_empty()
                || regions.sw_bundle_init.is_empty()
                || regions.sw_method_init.is_empty()))
    {
        return (NvStatus::INVALID_ARGUMENT, 41);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return (st, 41);
    }

    // sw_ctx_load (netlist region 5): 12-byte (addr, index, value) triples.
    for chunk in regions.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }

    if !is_gm200 {
        // Slot +0xbb0 (_nv033574rm).
        let r = io.read32(0x41_9bd8);
        if is_pri_error(r) {
            return (TIMEOUT, 41);
        }
        io.write32(0x41_9bd8, (r & 0xffff_f8ff) | 0x300);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return (st, 42);
    }

    // Save & clear 0x404154; abort before modifying or restoring on failed read.
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return (TIMEOUT, 42);
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    if is_gm200 {
        let st = program_global_ctx_buffers_gm200(io, regions, global_cbs);
        if st != NvStatus::OK {
            io.write32(FE_CTXSW_HALT_REG, saved_404154);
            return (st, 43);
        }
    } else {
        let st = program_global_ctx_buffers(io, regions, global_cbs);
        if st != NvStatus::OK {
            io.write32(FE_CTXSW_HALT_REG, saved_404154);
            return (st, 43);
        }
    }

    // Slot +0xa48 (_nv033196rm -> _nv033195rm): CWD/PD floorsweep + SM ID tables.
    program_cwd_floorsweep_for(io, regions, is_gm200);
    if is_gm200 {
        let st = program_tile_map_gm200(io, regions);
        if st != NvStatus::OK {
            io.write32(FE_CTXSW_HALT_REG, saved_404154);
            return (st, 43);
        }
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 43);
    }

    // Slot +0x1248(0) (_nv033490rm): GV100-only; stub on GM200.
    let saved_clk = if !is_gm200 {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        if is_pri_error(clk) {
            io.write32(FE_CTXSW_HALT_REG, saved_404154);
            return (TIMEOUT, 43);
        }
        io.write32(GR_CLK_GATE_CTRL, clk & 0xfff9_ffff);
        clk
    } else {
        0
    };

    // Enable bundle broadcast and replay sw_bundle_init (+ sw_veid_bundle_init on GV100).
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list_for(io, regions.sw_bundle_init, is_gm200);
    if st != NvStatus::OK {
        io.write32(FE_BUNDLE_CONFIG, 0);
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
            io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 44);
    }
    let st = if is_gm200 {
        NvStatus::OK
    } else {
        replay_veid_bundle_list(io, regions.sw_veid_bundle_init)
    };
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st != NvStatus::OK {
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
            io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 45);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
            io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 46);
    }

    // Slot +0x1248(1) (_nv033490rm) & restore 0x404154.
    if !is_gm200 {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        if is_pri_error(clk) {
            io.write32(GR_CLK_GATE_CTRL, saved_clk | 0x6_0000);
            io.write32(FE_CTXSW_HALT_REG, saved_404154);
            return (TIMEOUT, 46);
        }
        io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
    }
    io.write32(FE_CTXSW_HALT_REG, saved_404154);

    // sw_method_init (netlist region 7): 8-byte (addr, data) pairs.
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in regions.sw_method_init.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }

    if is_gm200 {
        // `_nv033275rm` step 14 + `_nv033662rm` (`GRinfo+0x5f0/+0x5f4`): append the two
        // extra 2D-class (`0x902d`) FE methods (`0x8d04902d`, `0x8d05902d`) after method init.
        let m0 = 0x9e1e_1e00u32;
        let m1 = if regions.gpc_count <= 1 {
            0x0000_0038u32
        } else {
            0x0c0c_1838u32
        };
        io.write32(FE_METHOD_DATA, m0);
        io.write32(FE_METHOD_ADDR, 0x8d04_902d);
        io.write32(FE_METHOD_DATA, m1);
        io.write32(FE_METHOD_ADDR, 0x8d05_902d);

        // Slot +0x1008 (`_nv031590rm` / `_nv031591rm`) + slot +0xfe8 (`_nv031800rm`)
        // + slot +0x1030 (`_nv031598rm`) + `_nv031601rm` (TPC broadcast SM/TEX/L1C) on GM200.
        // `_nv031582rm` (`OBJGR+0x1018`) and `_nv031579rm` (`OBJGR+0x1028`) inside `_nv031591rm`.
        for (reg, clear_mask, set_mask) in [
            (0x40_8908, 0x1_8000, 0x8000),
            (0x41_9a3c, 0x14, 0),
            (0x41_9e00, 0, 0x0080_8080),
            (0x41_9ccc, 0, 0x8000_0000),
            (0x41_9f80, 0, 0x8000_0000),
            (0x41_9f88, 0, 0x8000_0000),
            (0x41_8800, 0, 0x20_0000),
            (0x41_be10, 0, 0x80_0000),
            (0x40_8804, 0, 0x0400_0000),
            (0x41_8e94, 0xffff_0000, 0xc423_0000),
            (0x41_8e4c, 0, 0x7000_0000),
            (0x40_8840, 3, 0),
        ] {
            let st = rmw32_required(io, reg, clear_mask, set_mask);
            if st != NvStatus::OK {
                return (st, 47);
            }
        }
    } else {
        // Slot +0x1008 (_nv031591rm) post-init enables observed in GV100 transcript.
        for (reg, mask) in [
            (0x41_8800, 0x20_0000),
            (0x41_be10, 0x80_0000),
            (0x40_8804, 0x400_0000),
        ] {
            let r = io.read32(reg);
            if is_pri_error(r) {
                return (TIMEOUT, 47);
            }
            io.write32(reg, r | mask);
        }
    }

    (wait_gr_idle_for(io, is_gm200), 47)
}

#[inline]
fn verify_cur_ctx_retired<I: Io>(io: &mut I) -> bool {
    let cur = io.read32(GR_CUR_CTX);
    !is_pri_error(cur) && (cur & 0x8000_0000) == 0
}

fn create_golden_diag_impl<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
    is_gm200: bool,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32, unload_failed: bool| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32_diag(FECS_MAILBOX0),
        gr_status: io.read32_diag(GR_STATUS),
        unload_failed,
    };
    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return finish(io, st, 1, false);
    }
    let st = ctxsw_reset(io);
    if st != NvStatus::OK {
        return finish(io, st, 2, false);
    }
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        // Bind may have already been accepted by FECS before polling failed; attempt
        // ctxsw reset and verify GR idle so callers know whether scratch state is still live.
        let mut diag = finish(io, st, 3, false);
        let reset_ok = ctxsw_reset(io) == NvStatus::OK;
        let idle_ok = wait_gr_idle(io) == NvStatus::OK;
        // Reset and idle alone do not prove the scratch context is unloaded:
        // GR_CUR_CTX bit 31 stays set while it is live.
        let retired = verify_cur_ctx_retired(io);
        if !(reset_ok && idle_ok && retired) {
            diag.unload_failed = true;
        }
        return diag;
    }
    let (st, sub) = replay_init_lists_impl(io, regions, global_cbs, is_gm200);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, sub, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK
            || wait_gr_idle(io) != NvStatus::OK
            || !verify_cur_ctx_retired(io)
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 5, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK
            || wait_gr_idle(io) != NvStatus::OK
            || !verify_cur_ctx_retired(io)
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    // `_nv033702rm`: unload scratch context and clear GR_CUR_CTX valid bit 31.
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        let diag = finish(io, st, 6, true);
        let _ = ctxsw_reset(io);
        let _ = wait_gr_idle(io);
        return diag;
    }
    let st = wait_gr_idle_for(io, is_gm200);
    let retired = st == NvStatus::OK && verify_cur_ctx_retired(io);
    let final_st = if st != NvStatus::OK {
        st
    } else if !retired {
        TIMEOUT
    } else {
        NvStatus::OK
    };
    finish(io, final_st, 7, !retired)
}

/// Complete GV100 golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    create_golden_diag_with(io, inst_block_phys, |io| {
        replay_init_lists(io, regions, global_cbs)
    })
}

/// Exact `580.196.07` `.rodata+0x4ce4660` scale-shift table used by `_nv033641rm`
/// (`Graphics+0xe98` on Pascal) to scale `tpc_total` into `[16, 31]` for `WWDX`.
const PASCAL_WWDX_SCALE_SHIFTS: [u32; 15] = [4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1];

/// Validates Pascal `GP102`/`GP104`/`GP106` GPC/PPC/TPC topology invariants before any
/// MMIO register is written.
pub fn validate_pascal_topology(
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
) -> Result<(), NvStatus> {
    if regions.gpc_count == 0
        || regions.gpc_count > 6
        || regions.tpc_count == 0
        || regions.tpc_count > 30
        || pascal.gpc_max < regions.gpc_count
        || pascal.gpc_max > 6
        || pascal.tpc_max == 0
        || pascal.tpc_max > 5
        || pascal.max_tpc_per_ppc == 0
        || pascal.min_tpc_per_ppc == 0
        || pascal.min_tpc_per_ppc > pascal.max_tpc_per_ppc
        || pascal.max_tpc_per_ppc > pascal.tpc_max
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let gpc_count = usize::from(regions.gpc_count);
    let active = &regions.gpc_tpc_counts[..gpc_count];
    let unused = &regions.gpc_tpc_counts[gpc_count..];
    if unused.iter().any(|&cnt| cnt != 0) {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let valid_tpc_bits = (1u8 << pascal.tpc_max) - 1;
    let mut total_tpcs = 0u32;
    let mut observed_min_ppc_tpc = u8::MAX;
    for (gpc, &gpc_tpcs) in active.iter().enumerate() {
        if gpc_tpcs == 0 || gpc_tpcs > pascal.tpc_max {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let ppc_mask = pascal.ppc_masks[gpc];
        if ppc_mask == 0 || (ppc_mask & !0x7) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut gpc_ppc_sum = 0u32;
        let mut seen_tpc_bits = 0u8;
        for ppc in 0..3usize {
            let cnt = pascal.ppc_tpc_counts[gpc][ppc];
            let mask = pascal.ppc_tpc_masks[gpc][ppc];
            if (ppc_mask & (1u8 << ppc)) != 0 {
                if cnt < pascal.min_tpc_per_ppc
                    || cnt > pascal.max_tpc_per_ppc
                    || u32::from(cnt) != mask.count_ones()
                    || (mask & !valid_tpc_bits) != 0
                    || (seen_tpc_bits & mask) != 0
                {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                observed_min_ppc_tpc = observed_min_ppc_tpc.min(cnt);
                seen_tpc_bits |= mask;
                gpc_ppc_sum += u32::from(cnt);
            } else if cnt != 0 || mask != 0 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
        }
        if gpc_ppc_sum != u32::from(gpc_tpcs) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        total_tpcs += u32::from(gpc_tpcs);
    }
    if total_tpcs != u32::from(regions.tpc_count) || observed_min_ppc_tpc != pascal.min_tpc_per_ppc
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    for gpc in gpc_count..6 {
        if pascal.ppc_masks[gpc] != 0
            || pascal.ppc_tpc_counts[gpc] != [0; 3]
            || pascal.ppc_tpc_masks[gpc] != [0; 3]
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
    }
    Ok(())
}

/// Validates required Pascal GP10x netlist init-list regions and live PPC/GPC topology.
pub fn validate_regions_gp10x(
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
) -> Result<(), NvStatus> {
    validate_regions_gm107(regions)?;
    validate_pascal_topology(regions, pascal)
}

/// Computes the stock `_nv033215rm` tile map (`[0x1f; 32]` for unused slots)
/// and `row_offset` for Pascal `GP10x`.
#[inline(never)]
pub fn pascal_tile_map(gpc_tpc_counts: &[u8], gpc_count: usize, total: u32) -> (u32, [u8; 32]) {
    let gpcs = gpc_count
        .min(super::gr_init::MAX_GPCS)
        .min(gpc_tpc_counts.len());
    let mut counts = [0u32; super::gr_init::MAX_GPCS];
    for i in 0..gpcs {
        counts[i] = u32::from(gpc_tpc_counts[i]);
    }
    let mut map = [0x1fu8; 32];
    let row_offset = super::gr_init::compute_tile_map(&counts[..gpcs], total, &mut map);
    (row_offset, map)
}

/// Encodes the four `NV_PGRAPH_PRI_GPCS_CRSTR_MAP_TABLE(0..3)` (`0x41_8980..0x41_898c`)
/// words matching `580.196.07` `_nv033647rm` -> `_nv033422rm`: each active tile gets its
/// owning GPC's running within-GPC TPC index (3 bits per entry, 8 entries per word);
/// unused slots above `total` stay zero.
#[inline(never)]
pub fn encode_crstr_tile_map(map: &[u8; 32], total: u32) -> [u32; 4] {
    let mut per_gpc_seen = [0u32; 8];
    let mut words = [0u32; 4];
    let count = (total as usize).min(32);
    for (tile, &owner_byte) in map.iter().take(count).enumerate() {
        let owner = usize::from(owner_byte & 7);
        let idx = per_gpc_seen[owner];
        per_gpc_seen[owner] = idx + 1;
        let word_idx = tile >> 3;
        let lane = (tile & 7) * 4;
        words[word_idx] |= (idx & 7) << lane;
    }
    words
}

/// Exact `_nv053882rm[total - 1] & 0xff_ffff`: `ceil(2^23 / total)` for `CRSTR`/`WWDX`.
#[inline]
pub const fn crstr_share(total: u32) -> u32 {
    if total == 0 {
        0
    } else {
        (1u32 << 23).div_ceil(total) & 0xff_ffff
    }
}

/// Pascal `GP10x` global circular buffers (`gp100_grctx_generate_{pagepool,attrib_cb}`,
/// `gm107_grctx_generate_bundle`, `gp102_grctx_generate_attrib`, `gk104_grctx_generate_unkn`).
#[inline(never)]
pub fn program_global_ctx_buffers_gp10x<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    match validate_global_cb_vas(cb) {
        Ok(false) => return NvStatus::OK,
        Ok(true) => {}
        Err(st) => return st,
    }
    if let Err(st) = validate_pascal_topology(regions, pascal) {
        return st;
    }
    let (attrib_base, attrib_sz_word) = write_common_pagepool_and_bundle_cbs(io, cb);
    io.write32(0x40_64c8, 0x0180_0900);
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);
    io.write32(0x41_9b00, attrib_base);
    io.write32(0x41_9b04, attrib_sz_word);
    io.write32(GPCS_ATTRIB_CB_BASE, attrib_base);
    io.write32(GPCS_ATTRIB_CB_SIZE, attrib_sz_word);
    io.write32(0x40_5830, 0x320);
    io.write32(0x40_585c, 0x800);
    io.write32(0x40_64c4, 0x0200_ffff);

    let gpc_count = usize::from(regions.gpc_count);
    let max_tpc = u32::from(pascal.max_tpc_per_ppc);
    let s_max = max_tpc * 0xba8;
    let s_def = max_tpc * 0x320;
    let mut beta_off = u32::from(regions.tpc_count) * 0xc00;
    let mut alpha_off = 0u32;
    let mut ppc_global = 0u32;
    for gpc in 0..gpc_count {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let ppc_mask = pascal.ppc_masks[gpc];
        for ppc in 0..3u32 {
            if (ppc_mask & (1u8 << ppc)) != 0 {
                let ppc_base = gpc_base + PPC_IN_GPC_BASE + ppc * PPC_STRIDE;
                let ppc_tpcs = u32::from(pascal.ppc_tpc_counts[gpc][ppc as usize]);
                io.write32(ppc_base + 0xc0, s_max);
                io.write32(gpc_base + 0xc44 + ppc * 4, s_def);
                io.write32(ppc_base + 0xf4, beta_off);
                io.write32(ppc_base + 0xf0, s_def);
                io.write32(ppc_base + 0xe4, ppc_tpcs * 0x800);
                beta_off += s_max;
                io.write32(ppc_base + 0xf8, alpha_off);
                alpha_off += ppc_tpcs * 0xc00;
                io.write32(0x41_8ea0 + ppc_global * 4, s_def);
            }
            ppc_global += 1;
        }
    }
    io.write32(0x41_81e4, 0x100);
    io.write32(0x41_befc, 0x100);
    // `gk104_grctx_generate_unkn`: enable attrib/bundle/sked gates.
    for (reg, bit) in [
        (0x41_8c6c, 0x0000_0001u32),
        (0x41_980c, 0x0000_0010),
        (0x41_be08, 0x0000_0004),
        (0x40_64c0, 0x8000_0000),
        (0x40_5800, 0x0800_0000),
        (0x41_9c00, 0x0000_0008),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            return TIMEOUT;
        }
        io.write32(reg, v | bit);
    }
    NvStatus::OK
}

/// Exact `580.196.07` `_nv033641rm` (`Graphics+0xe98` on `GP106`/`GP107`/`GP108`,
/// called by `_nv033199rm` during golden context initialization after `sw_ctx_load`):
/// overwrites the GP102-default `GPM/PD` (`0x41_8b08..1c`, `0x41_8bb8`), `WWDX`
/// (`0x41_bf00..14`, `0x41_bfd0`, `0x41_bfe4`), and `RSTR2D` (`0x40_780c..20`, `0x40_78bc`)
/// screen-space tile-distribution tables with the live GPC/TPC topology.
#[inline(never)]
fn program_pascal_screen_tile_map<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    let total = u32::from(regions.tpc_count);
    if total == 0 || regions.gpc_count == 0 {
        return;
    }
    let (row_offset, map) = pascal_tile_map(
        &regions.gpc_tpc_counts,
        usize::from(regions.gpc_count),
        total,
    );
    let mut words = [0u32; 6];
    for w in 0..5usize {
        let mut word = 0u32;
        for k in 0..6usize {
            word |= u32::from(map[w * 6 + k] & 7) << (k * 5);
        }
        words[w] = word;
    }
    words[5] = u32::from(map[30] & 7) | (u32::from(map[31] & 7) << 5);

    let cfg_hdr = ((total << 8) & 0xff00) | (row_offset & 0xff);
    io.write32(0x41_8bb8, cfg_hdr);
    for (i, &w) in words.iter().enumerate() {
        io.write32(0x41_8b08 + (i as u32) * 4, w);
    }

    let shift = if total <= PASCAL_WWDX_SCALE_SHIFTS.len() as u32 {
        PASCAL_WWDX_SCALE_SHIFTS[(total - 1) as usize]
    } else {
        0
    };
    let scaled = total << shift;
    if scaled != 0 {
        let wwdx_cfg = cfg_hdr
            | ((scaled & 0x1f) << 16)
            | ((shift & 7) << 21)
            | (((32 % scaled) & 0x1f) << 24);
        io.write32(0x41_bfd0, wwdx_cfg);
        let wwdx_mod = ((64 % scaled) & 0x1f)
            | (((128 % scaled) & 0x1f) << 5)
            | (((256 % scaled) & 0x1f) << 10)
            | (((512 % scaled) & 0x1f) << 15)
            | (((1024 % scaled) & 0x1f) << 20)
            | (((2048 % scaled) & 0x1f) << 25);
        io.write32(0x41_bfe4, wwdx_mod);
        for (i, &w) in words.iter().enumerate() {
            io.write32(0x41_bf00 + (i as u32) * 4, w);
        }
    }

    io.write32(0x40_78bc, cfg_hdr);
    for (i, &w) in words.iter().enumerate() {
        io.write32(0x40_780c + (i as u32) * 4, w);
    }
}

/// Pascal `GP10x` CWD/PD floorsweep, striped SM ID tables, screen-space tile map,
/// dist-skip table (`0x40_64d0..0x40_64ec`), and TPC mask (`0x40_41c4`).
#[inline(never)]
pub fn program_cwd_floorsweep_gp10x<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
) -> NvStatus {
    if let Err(st) = validate_pascal_topology(regions, pascal) {
        return st;
    }
    let gpc_count = usize::from(regions.gpc_count);
    let gpc_max = usize::from(pascal.gpc_max);
    let tpc_max = usize::from(pascal.tpc_max);

    // `gm200_gr_oneinit_sm_id` + `gm107_grctx_generate_sm_id` + `gp100_grctx_generate_smid_config`:
    // stripe SM IDs across GPCs first, write TPC `+0x698`, and index inverse table by `gpc_max`.
    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    for tpc in 0..tpc_max {
        for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
            if tpc >= usize::from(tpc_cnt_u8) {
                continue;
            }
            let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + 0x698, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_max + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    // `_nv033199rm` -> `Graphics+0xe98` (`_nv033641rm`): program screen-space tile map
    // across `GPM/PD` (`0x41_8b08..`), `WWDX` (`0x41_bf00..`), and `RSTR2D` (`0x40_780c..`).
    program_pascal_screen_tile_map(io, regions);

    // `gm200_grctx_generate_dist_skip_table`: `0x40_64d0..0x40_64ec`.
    let mut skip_bytes = [0u8; 32];
    for gpc in 0..gpc_count {
        for ppc in 0..3usize {
            let mut n = pascal.ppc_tpc_counts[gpc][ppc];
            if n > pascal.min_tpc_per_ppc {
                let tm = pascal.ppc_tpc_masks[gpc][ppc];
                let mut drop = tm;
                while n > pascal.min_tpc_per_ppc {
                    drop &= drop.wrapping_sub(1);
                    n -= 1;
                }
                skip_bytes[gpc] |= tm ^ drop;
            }
        }
    }
    for i in 0..8usize {
        let word = crate::le::idx::u32(&skip_bytes, i * 4);
        io.write32(0x40_64d0 + (i as u32) * 4, word);
    }
    // `gm200_grctx_generate_r406500` and `gm200_grctx_generate_tpc_mask`.
    io.write32(0x40_6500, 0);
    let mut tpc_mask = 0u32;
    let stride = u32::from(pascal.tpc_max);
    for (gpc, &cnt) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let shift = (gpc as u32) * stride;
        tpc_mask |= ((1u32 << cnt) - 1) << shift;
    }
    io.write32(0x40_41c4, tpc_mask);

    write_cwd_pd_tables(io, regions, sm_id, &cwd_sm_words, &inv_sm_words);
    NvStatus::OK
}

/// Pascal `GP10x` init-list replay (`_nv033275rm`): replays `sw_ctx_load`,
/// `program_global_ctx_buffers_gp10x`, `program_cwd_floorsweep_gp10x`,
/// `sw_bundle_init` / `sw_veid_bundle_init` under `GR_CLK_GATE_CTRL`,
/// `sw_method_init`, and `gm200_grctx_generate_r419a3c` (`0x41_9a3c &= !0x14`).
pub fn replay_init_lists_gp10x<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    if let Err(st) = validate_regions_gp10x(regions, pascal) {
        return st;
    }
    if let Err(st) = validate_global_cb_vas(global_cbs) {
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    replay_sw_ctx_load(io, regions.sw_ctx_load);
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return TIMEOUT;
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    let st = program_global_ctx_buffers_gp10x(io, regions, pascal, global_cbs);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = program_cwd_floorsweep_gp10x(io, regions, pascal);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = replay_bundles_with_clk_gate(io, regions, saved_404154);
    if st != NvStatus::OK {
        return st;
    }
    replay_sw_method_init(io, regions.sw_method_init);

    // `gm200_grctx_generate_r419a3c`: clear bits 2 & 4 on Pascal GP10x.
    let r = io.read32(0x41_9a3c);
    if is_pri_error(r) {
        return TIMEOUT;
    }
    io.write32(0x41_9a3c, r & !0x14);
    wait_gr_idle(io)
}

/// Complete Pascal `GP10x` golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag_gp10x<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    pascal: &PascalTopology,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    if let Err(st) = validate_regions_gp10x(regions, pascal)
        .and_then(|()| validate_global_cb_vas(global_cbs).map(|_| ()))
    {
        return GoldenOutcome {
            status: st,
            step: 0,
            fecs_mailbox0: 0,
            gr_status: 0,
            unload_failed: false,
        };
    }
    create_golden_diag_with(io, inst_block_phys, |io| {
        replay_init_lists_gp10x(io, regions, pascal, global_cbs)
    })
}

/// GM107 CWD/PD floorsweep + SM ID programming (`_nv033405rm` writes `TPC + 0x698`,
/// `GPC + 0xc10 + tpc*4`, `TPC + 0x088`, and `_nv033340rm` writes `0x406500 = 1`).
pub fn program_cwd_floorsweep_gm107<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) -> NvStatus {
    // Direct callers get the same topology checks as the replay path.
    if let Err(st) = validate_regions_gm107(regions) {
        return st;
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);

    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = usize::from(tpc_cnt_u8);
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for tpc in 0..tpc_cnt {
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + 0x698, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_count + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    for word_idx in 0..4usize {
        let base = word_idx * 8;
        let mut packed = 0u32;
        for lane in 0..8usize {
            let cnt = u32::from(regions.gpc_tpc_counts[base + lane] & 0xf);
            packed |= cnt << (lane * 4);
        }
        io.write32(CWD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
        io.write32(PD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
    }
    for i in 0..8u32 {
        io.write32(0x40_64d0 + i * 4, 0);
    }
    io.write32(0x40_6500, 1);
    io.write32(
        CWD_FS,
        (u32::from(regions.tpc_count) << 8) | u32::from(regions.gpc_count),
    );
    if regions.tpc_count > 0 && regions.tpc_count < 32 {
        io.write32(0x40_41c4, (1u32 << regions.tpc_count) - 1);
    }

    let num_sm_words = if sm_id == 0 {
        0
    } else {
        (((sm_id - 1) >> 2) + 1).min(16) as usize
    };
    for (i, &w) in cwd_sm_words.iter().enumerate().take(num_sm_words) {
        io.write32(CWD_SM_ID_BASE + (i as u32) * 4, w);
    }
    for (i, &w) in inv_sm_words.iter().enumerate() {
        io.write32(CWD_GPC_TPC_SM_ID_BASE + (i as u32) * 4, w);
    }
    NvStatus::OK
}

/// Validates required GM107 netlist init-list regions and record widths before touching GR:
/// - Required: `sw_ctx_load` (non-empty, 12-byte records), `sw_bundle_init` (non-empty, 8-byte
///   records), `sw_method_init` (non-empty, 8-byte records), and live GPC/TPC counts.
/// - Optional on GM107: `sw_veid_bundle_init` (may be empty; if present, must be 8-byte aligned).
pub fn validate_regions_gm107(regions: &GoldenRegions<'_>) -> Result<(), NvStatus> {
    if regions.sw_ctx_load.is_empty()
        || !regions.sw_ctx_load.len().is_multiple_of(12)
        || regions.sw_bundle_init.is_empty()
        || !regions.sw_bundle_init.len().is_multiple_of(8)
        || regions.sw_method_init.is_empty()
        || !regions.sw_method_init.len().is_multiple_of(8)
        || !regions.sw_veid_bundle_init.len().is_multiple_of(8)
        || regions.gpc_count == 0
        || regions.gpc_count > 32
        || regions.tpc_count == 0
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);
    let active = &regions.gpc_tpc_counts[..gpc_count];
    let unused = &regions.gpc_tpc_counts[gpc_count..];
    // Each count is packed into a 4-bit register field, unused GPC entries
    // must stay zero, and the active counts are the total TPC count.
    let total: u32 = active.iter().map(|&count| u32::from(count)).sum();
    if active.iter().any(|&count| count > 0xf)
        || unused.iter().any(|&count| count != 0)
        || total != u32::from(regions.tpc_count)
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    Ok(())
}

/// GM107 init-list replay (`_nv033275rm` Maxwell 1 variant): replays `sw_ctx_load`,
/// GM107 global CBs (`program_global_ctx_buffers_gm107`), `program_cwd_floorsweep_gm107`,
/// `sw_bundle_init`, `sw_method_init`, and `_nv031590rm` (`0x418800`/`0x41be10`).
pub fn replay_init_lists_gm107<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    if let Err(st) = validate_regions_gm107(regions) {
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    replay_sw_ctx_load(io, regions.sw_ctx_load);
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return TIMEOUT;
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    let st = program_global_ctx_buffers_gm107(io, regions, global_cbs);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = program_cwd_floorsweep_gm107(io, regions);
    if st != NvStatus::OK {
        return st;
    }

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    // GM107 slot `+0x1248` (`_nv033491rm`) is a no-op; preserve `sw_non_ctx_load`'s `0x40_0088`.
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list(io, regions.sw_bundle_init);
    io.write32(FE_BUNDLE_CONFIG, 0);
    io.write32(FE_CTXSW_HALT_REG, saved_404154);
    if st != NvStatus::OK {
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    replay_sw_method_init(io, regions.sw_method_init);
    // GM107 slot `+0x1008` (`_nv031590rm`): GPC/PPC post-init enables.
    for (reg, mask) in [(0x41_8800, 0x20_0000), (0x41_be10, 0x80_0000)] {
        let r = io.read32(reg);
        if is_pri_error(r) {
            return TIMEOUT;
        }
        io.write32(reg, r | mask);
    }
    wait_gr_idle(io)
}

/// GM107 `_nv031734rm` (slot `+0xf70`): halt FE ctxsw (`0x404170 = 0x12`), assert & release
/// ctxsw reset (`_nv033330rm`: `0x409614 = 0x70` -> `0x770`), unhalt FE (`0x404170 = 0x10`).
/// Slot `+0x1240` is no-op stub `_nv031732rm` on GM107 (no Volta/Pascal force-clock writes).
pub fn ctxsw_reset_gm107<I: Io>(io: &mut I) -> NvStatus {
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    let mut halted = false;
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            io.write32(FE_CTXSW_USER_STATE, 0x10);
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            halted = true;
            break;
        }
        io.delay_us(1);
    }
    if !halted {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    let assert_readback = io.read32(FECS_CTXSW_RESET_CTL);
    // Release the reset even when the assert readback reported a PRI error:
    // it must never stay asserted, and FE is unhalted either way.
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    let release_readback = io.read32(FECS_CTXSW_RESET_CTL);
    if is_pri_error(assert_readback) || is_pri_error(release_readback) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FE_CTXSW_USER_STATE, 0x10);
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// Complete GM107 golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag_gm107<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32, unload_failed: bool| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32_diag(FECS_MAILBOX0),
        gr_status: io.read32_diag(GR_STATUS),
        unload_failed,
    };
    if let Err(st) = validate_regions_gm107(regions) {
        return GoldenOutcome {
            status: st,
            step: 0,
            fecs_mailbox0: 0,
            gr_status: 0,
            unload_failed: false,
        };
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return finish(io, st, 1, false);
    }
    let st = ctxsw_reset_gm107(io);
    if st != NvStatus::OK {
        return finish(io, st, 2, false);
    }
    io.write32(0x40_802c, 1);
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        // Bind may have already been accepted by FECS before polling failed; reset ctxsw
        // and flag `unload_failed` so the caller quiesces GR before releasing scratch state.
        let diag = finish(io, st, 3, true);
        let _ = ctxsw_reset_gm107(io);
        return diag;
    }
    let st = replay_init_lists_gm107(io, regions, global_cbs);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 4, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset_gm107(io);
        }
        return diag;
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 5, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset_gm107(io);
        }
        return diag;
    }
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        let diag = finish(io, st, 6, true);
        let _ = ctxsw_reset_gm107(io);
        return diag;
    }
    let st = wait_gr_idle(io);
    finish(io, st, 7, st != NvStatus::OK)
}

/// Complete GV100 golden context creation sequence:
/// 1. `wait_gr_idle`
/// 2. `ctxsw_reset` (`_nv031734rm`)
/// 3. `fecs_bind` (`_nv031605rm`)
/// 4. `replay_init_lists` (`_nv033275rm`)
/// 5. `fecs_golden_save` (`_nv013582rm` mode 2)
/// 6. `fecs_unload_ctx` (`_nv033702rm`)
/// 7. `wait_gr_idle`
///
/// The caller must have initialized `inst_block_phys` with a valid GV100 V2 page directory
/// (`0x200/0x204`, `0x208`, `0x298/0x2a0..`) mapping the target VRAM context buffer at a GPU VA,
/// committed `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (`0x210/0x214`) to `(va & !0xfff) | 4` (`MODE_VIRTUAL`),
/// set `RAMFC + 0xac |= 0x1_0000`, flushed the MMU TLB, and written `1` to `ctx_buf + 0x1c`.
pub fn create_golden<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
) -> NvStatus {
    create_golden_diag(io, inst_block_phys, regions, &GlobalCtxBuffers::default()).status
}

#[cfg(test)]
mod tests {
    // RC for one client's fault must not reset GR while another client's context is
    // the one resident on FECS.
    #[test]
    fn rc_resets_gr_only_for_the_faulting_or_no_resident_context() {
        let faulting = |inst: u64| inst == 0x7_fdb9_0000 || inst == 0x7_fdb9_1000;
        // A context of the faulting TSG is resident (valid): reset as before.
        assert!(super::rc_may_reset_gr(
            super::inst_block_word_vidmem(0x7_fdb9_0000),
            faulting
        ));
        assert!(super::rc_may_reset_gr(
            super::inst_block_word_vidmem(0x7_fdb9_1000),
            faulting
        ));
        // No valid resident context (stuck mid-switch): reset as before.
        assert!(super::rc_may_reset_gr(0x007f_db80, faulting));
        // Another client's context is resident: no reset.
        assert!(!super::rc_may_reset_gr(
            super::inst_block_word_vidmem(0x7_fdb8_0000),
            faulting
        ));
        // The target bits 29:28 are not part of the pointer.
        assert!(super::rc_may_reset_gr(
            super::inst_block_word(0x7_fdb9_0000, Aperture::SystemCoherent),
            faulting
        ));
    }

    use super::*;
    extern crate std;
    use std::vec::Vec;

    struct FakeGr {
        writes: Vec<(u32, u32)>,
        last_fecs_method: u32,
        cur_ctx: u32,
        fail_save: bool,
    }

    impl FakeGr {
        fn new() -> Self {
            Self {
                writes: Vec::new(),
                last_fecs_method: 0,
                cur_ctx: 0x807f_db90,
                fail_save: false,
            }
        }
    }

    impl Io for FakeGr {
        fn read32(&mut self, offset: u32) -> u32 {
            match offset {
                GR_STATUS => 0,
                GR_CUR_CTX => self.cur_ctx,
                PMC_ENABLE => PMC_ENABLE_GR,
                GR_ACTIVITY_PENDING => 0,
                FE_CTXSW_USER_STATE => 0,
                FE_CTXSW_HALT_REG => 0x1800,
                GR_CLK_GATE_CTRL => 0xfe07_bfe7,
                FECS_MAILBOX0 => match self.last_fecs_method {
                    FECS_METHOD_BIND => 0x10,
                    FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE => {
                        if self.fail_save {
                            0x02
                        } else {
                            0x01
                        }
                    }
                    _ => 0,
                },
                _ => 0,
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
            if offset == FECS_METHOD_PUSH {
                self.last_fecs_method = value;
            } else if offset == GR_CUR_CTX {
                self.cur_ctx = value;
            }
        }
        fn delay_us(&mut self, _microseconds: u32) {}
    }

    #[test]
    fn inst_block_word_matches_gv100_transcript() {
        // Observed [T]: instance block 0x7_fdb9_0000 -> 0x807f_db90.
        assert_eq!(inst_block_word_vidmem(0x7_fdb9_0000), 0x807f_db90);
    }

    #[test]
    fn inst_block_word_encodes_aperture_target() {
        let phys = 0x7_fdb9_0000;
        assert_eq!(inst_block_word(phys, Aperture::Video), 0x807f_db90);
        assert_eq!(inst_block_word(phys, Aperture::SystemCoherent), 0xa07f_db90);
        assert_eq!(
            inst_block_word(phys, Aperture::SystemNoncoherent),
            0xb07f_db90
        );
        // 40-bit sysmem address: bits above 39 are outside the 28-bit page field.
        assert_eq!(
            inst_block_word(0xff_ffff_f000, Aperture::SystemNoncoherent),
            0xbfff_ffff
        );
        assert_eq!(
            inst_block_word(0x100_0000_0000, Aperture::Video),
            0x8000_0000
        );
    }

    struct MailboxGr {
        writes: Vec<(u32, u32)>,
        reply: u32,
    }

    impl Io for MailboxGr {
        fn read32(&mut self, offset: u32) -> u32 {
            if offset == FECS_MAILBOX0 {
                self.reply
            } else {
                0
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
        }
        fn delay_us(&mut self, _us: u32) {}
    }

    fn mailbox_gr(reply: u32) -> MailboxGr {
        MailboxGr {
            writes: Vec::new(),
            reply,
        }
    }

    #[test]
    fn fecs_bind_and_save_with_aperture_emit_target_bits() {
        let mut gr = mailbox_gr(0x10);
        let st = fecs_bind_with_aperture(&mut gr, 0x8000_0000, Aperture::SystemNoncoherent);
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0_CLEAR, 0x30),
                (FECS_METHOD_DATA, 0xb008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_BIND),
            ]
        );
        let mut gr = mailbox_gr(0x01);
        let st = fecs_save_with_aperture(
            &mut gr,
            0x8000_0000,
            Aperture::SystemCoherent,
            FECS_METHOD_GOLDEN_SAVE,
        );
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0_CLEAR, 0x03),
                (FECS_METHOD_DATA, 0xa008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE),
            ]
        );
    }

    #[test]
    fn fecs_bind_and_save_video_delegates_are_unchanged() {
        let phys = 0x7_fdb9_0000;
        let mut a = mailbox_gr(0x10);
        let mut b = mailbox_gr(0x10);
        assert_eq!(fecs_bind(&mut a, phys), NvStatus::OK);
        assert_eq!(
            fecs_bind_with_aperture(&mut b, phys, Aperture::Video),
            NvStatus::OK
        );
        assert_eq!(a.writes, b.writes);
        assert!(a.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));

        let mut a = mailbox_gr(0x02);
        let mut b = mailbox_gr(0x02);
        assert_eq!(fecs_save(&mut a, phys, FECS_METHOD_SAVE), GENERIC);
        assert_eq!(
            fecs_save_with_aperture(&mut b, phys, Aperture::Video, FECS_METHOD_SAVE),
            GENERIC
        );
        assert_eq!(a.writes, b.writes);
        assert_eq!(fecs_bind(&mut mailbox_gr(0x21), phys), GENERIC);
    }

    #[test]
    fn method_class_kind_matches_nv041172rm() {
        assert_eq!(method_class_kind(0xc397), 0); // Volta 3D
        assert_eq!(method_class_kind(0x902d), 1); // 2D
        assert_eq!(method_class_kind(0xa140), 2); // I2M
        assert_eq!(method_class_kind(0xc3c0), 3); // Volta Compute
        assert_eq!(method_class_kind(0x1234), 4); // Unknown
    }

    #[test]
    fn create_golden_emits_exact_fecs_and_list_sequence() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_5000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());

        let mut bundle = [0u8; 16];
        bundle[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());
        bundle[8..12].copy_from_slice(&0x0001_0008u32.to_le_bytes());
        bundle[12..16].copy_from_slice(&0x1111_2222u32.to_le_bytes()); // same data -> deduped

        let mut methods = [0u8; 16];
        methods[0..4].copy_from_slice(&0x0001_c3c0u32.to_le_bytes());
        methods[4..8].copy_from_slice(&0x5555_6666u32.to_le_bytes());
        methods[8..12].copy_from_slice(&0x0001_1234u32.to_le_bytes()); // unknown class -> skipped
        methods[12..16].copy_from_slice(&0x7777_8888u32.to_le_bytes());

        let mut veid_bundle = [0u8; 16];
        veid_bundle[0..4].copy_from_slice(&0x0001_000cu32.to_le_bytes()); // normal -> 64 VEIDs
        veid_bundle[4..8].copy_from_slice(&0x3333_4444u32.to_le_bytes());
        veid_bundle[8..12].copy_from_slice(&0x0001_e100u32.to_le_bytes()); // 0xe100 -> once + wait_idle
        veid_bundle[12..16].copy_from_slice(&0x0200_0001u32.to_le_bytes());

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[..6].copy_from_slice(&[7, 7, 7, 6, 7, 6]);
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &veid_bundle,
            gpc_tpc_counts,
            gpc_count: 6,
            tpc_count: 40,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x98_2c00,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag(&mut gr, 0x7_fdb9_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);

        // Verify global circular buffers (_nv033774rm + _nv031689rm).
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_SIZE, 0x8000_0030)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL_BASE, 0x0100_2000)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8007_d800)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_BASE, 0x0010_1000)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_SIZE, 0x8001_3058)));
        assert!(gr.writes.contains(&(0x50_30c0, 0x2730)));
        assert!(gr.writes.contains(&(0x50_30f4, 0x1_e000)));

        // Verify FECS bind uses 0x409840 = 0x30 and 0x807fdb90.
        assert!(gr.writes.contains(&(FECS_MAILBOX0_CLEAR, 0x30)));
        assert!(gr.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_BIND)));
        // Verify sw_ctx_load write.
        assert!(gr.writes.contains(&(0x40_5000, 0xdead_beef)));
        // Verify CWD floorsweep + SM ID tables (_nv033195rm + _nv033409rm + _nv033310rm).
        assert!(gr.writes.contains(&(CWD_GPC_TPC_ID_BASE, 0x0067_6777)));
        assert!(gr.writes.contains(&(CWD_FS, (40 << 8) | 6)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0302_0100)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_SM_ID_BASE, 0x0302_0100)));
        // Verify sw_veid_bundle_init broadcasts 64 VEIDs for non-0xe100 + 1 write for 0xe100.
        let veid_writes = gr
            .writes
            .iter()
            .filter(|&&(a, v)| a == FE_BUNDLE_ADDR && (v & 0xffff) == 0x000c)
            .count();
        assert_eq!(veid_writes, 64);
        assert!(gr
            .writes
            .contains(&(FE_BUNDLE_ADDR, 0x0001_000c | (63 << 20))));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_e100)));
        // Verify bundle data written once for sw_bundle_init (deduped) + twice for sw_veid_bundle_init.
        let bundle_data_writes = gr
            .writes
            .iter()
            .filter(|&&(a, _)| a == FE_BUNDLE_DATA)
            .count();
        assert_eq!(bundle_data_writes, 3);
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0004)));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0008)));
        // Verify valid method written with bit 31 set, unknown class skipped.
        assert!(gr.writes.contains(&(FE_METHOD_ADDR, 0x8001_c3c0)));
        assert!(!gr
            .writes
            .iter()
            .any(|&(a, v)| a == FE_METHOD_ADDR && (v & 0xffff) == 0x1234));
        // Verify 0x404154 restored to 0x1800.
        assert!(gr.writes.contains(&(FE_CTXSW_HALT_REG, 0x1800)));
        // Verify FECS golden save (0x09) and unload (_nv033702rm: 0x01 + GR_CUR_CTX bit 31 cleared).
        assert!(gr.writes.contains(&(FECS_MAILBOX0_CLEAR, 0x03)));
        assert!(gr
            .writes
            .contains(&(FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_SAVE)));
        assert!(gr.writes.contains(&(GR_CUR_CTX, 0x007f_db90)));
    }

    #[test]
    fn fecs_golden_save_reports_failure() {
        let mut gr = FakeGr::new();
        gr.fail_save = true;
        let st = create_golden(&mut gr, 0x7_fdb9_0000, &GoldenRegions::default());
        assert_eq!(st, GENERIC);
    }

    #[test]
    fn gpu_lost_readbacks_bail_immediately_without_spinning() {
        struct DeadGpu {
            delays: u32,
        }
        impl Io for DeadGpu {
            fn read32(&mut self, _offset: u32) -> u32 {
                u32::MAX
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut dead = DeadGpu { delays: 0 };
        assert_eq!(wait_gr_idle(&mut dead), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut dead), TIMEOUT);
        assert_eq!(fecs_bind(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(dead.delays, 0);

        // 0xbad0_xxxx PRI error readbacks must also fail with TIMEOUT rather than OK.
        struct PriErrorGpu;
        impl Io for PriErrorGpu {
            fn read32(&mut self, offset: u32) -> u32 {
                match offset {
                    GR_CUR_CTX => 0x8000_0001,
                    PMC_ENABLE => PMC_ENABLE_GR,
                    _ => 0xbad0_0000,
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut pri_err = PriErrorGpu;
        assert_eq!(wait_gr_idle(&mut pri_err), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut pri_err), TIMEOUT);

        // When PMC_ENABLE_GR == 0 (GR held in reset), wait_gr_idle must return OK
        // without touching GR_STATUS / GR_CUR_CTX (which return 0xbadf_1100 on GM108).
        struct GrInResetGpu {
            pgraph_reads: u32,
        }
        impl Io for GrInResetGpu {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == PMC_ENABLE {
                    0
                } else {
                    self.pgraph_reads += 1;
                    0xbadf_1100
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut gr_reset = GrInResetGpu { pgraph_reads: 0 };
        assert_eq!(wait_gr_idle(&mut gr_reset), NvStatus::OK);
        assert_eq!(gr_reset.pgraph_reads, 0);

        // 0xbad0_xxxx PRI error on FECS_MAILBOX0 must bail immediately in fecs_bind and fecs_save.
        struct MailboxPriErr {
            delays: u32,
        }
        impl Io for MailboxPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0001
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut mb_err = MailboxPriErr { delays: 0 };
        assert_eq!(fecs_bind(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(mb_err.delays, 0);

        // Force-clock PRI error on GPCCS/BE after FECS/GPCCS was forced on must clear prior force-clock bits.
        struct PartialForceClkPriErr {
            fail_reg: u32,
            writes: Vec<(u32, u32)>,
        }
        impl Io for PartialForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else if offset == self.fail_reg {
                    0xbad0_0000
                } else {
                    0x0000_0001
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut gpccs_err = PartialForceClkPriErr {
            fail_reg: GPCCS_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut gpccs_err), TIMEOUT);
        assert_eq!(
            gpccs_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        let mut be_err = PartialForceClkPriErr {
            fail_reg: BE_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut be_err), TIMEOUT);
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == GPCCS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );

        // Force-clock read returning 0xbad0_0000 after healthy halt poll must bail without writing.
        struct ForceClkPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for ForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else {
                    0xbad0_0000
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut fc_err = ForceClkPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut fc_err), TIMEOUT);
        assert!(!fc_err.writes.iter().any(|&(r, _)| r == FECS_FORCE_CLK));
        assert_eq!(
            fc_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FE_CTXSW_USER_STATE),
            Some(&(FE_CTXSW_USER_STATE, 0x10))
        );

        // Final FE_CTXSW_USER_STATE reset poll returning 0xbad0_0000 must return TIMEOUT, not OK.
        struct FinalPollPriErr {
            fe_reads: u32,
        }
        impl Io for FinalPollPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    self.fe_reads += 1;
                    if self.fe_reads == 1 {
                        0
                    } else {
                        0xbad0_0000
                    }
                } else {
                    0
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut final_err = FinalPollPriErr { fe_reads: 0 };
        assert_eq!(ctxsw_reset(&mut final_err), TIMEOUT);

        // Initial halt-state poll returning 0xbad0_0000 after writing 0x12 must still issue 0x10 unhalt.
        struct HaltPollPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for HaltPollPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0000
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut halt_err = HaltPollPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut halt_err), TIMEOUT);
        assert_eq!(
            halt_err.writes.as_slice(),
            &[(FE_CTXSW_USER_STATE, 0x12), (FE_CTXSW_USER_STATE, 0x10)]
        );
    }

    #[test]
    fn create_golden_gm107_emits_exact_fecs_and_list_sequence() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_5000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());

        let mut bundle = [0u8; 8];
        bundle[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());

        let mut methods = [0u8; 16];
        methods[0..4].copy_from_slice(&0x0001_b0c0u32.to_le_bytes());
        methods[4..8].copy_from_slice(&0x5555_6666u32.to_le_bytes());
        methods[8..12].copy_from_slice(&0x0001_1234u32.to_le_bytes());
        methods[12..16].copy_from_slice(&0x7777_8888u32.to_le_bytes());

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4; // Desktop GTX 750: 1 GPC, 4 TPCs
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);

        // GM107 ctxsw_reset skips Volta/Pascal force-clock writes (`+0x1240` is stub `_nv031732rm`).
        assert!(!gr.writes.iter().any(|&(r, _)| r == FECS_FORCE_CLK));
        assert!(!gr.writes.iter().any(|&(r, _)| r == GPCCS_FORCE_CLK));
        assert!(!gr.writes.iter().any(|&(r, _)| r == BE_FORCE_CLK));
        let reset_assert = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .expect("reset assert written");
        let reset_release = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_CTXSW_RESET_CTL, 0x770))
            .expect("reset release written");
        assert!(
            reset_assert < reset_release,
            "reset assert must precede release"
        );

        // Global circular buffers (`_nv031695rm`, `_nv031693rm`, `_nv031690rm`, `_nv031684rm`).
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_SIZE, 0x8000_0030)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8000_0080)));
        assert!(gr.writes.contains(&(0x41_8810, 0x8010_1000)));
        assert!(!gr.writes.iter().any(|&(r, _)| r == GPCS_ATTRIB_CB_BASE));
        assert!(gr.writes.contains(&(0x50_30c0, 0xaa0 * 4)));
        assert!(gr.writes.contains(&(0x50_30e4, 0x1000 * 4)));

        // CWD floorsweep & SM ID table for 1 GPC / 4 TPCs (`_nv033340rm` writes 1 to 0x406500).
        assert!(gr.writes.contains(&(0x40_6500, 1)));
        assert!(gr.writes.contains(&(CWD_FS, (4 << 8) | 1)));
        assert!(gr.writes.contains(&(PD_GPC_TPC_ID_BASE, 4)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0302_0100)));

        // Netlist replay: sw_ctx_load, sw_bundle_init (while broadcast enabled), sw_method_init.
        let ctx_load_pos = gr
            .writes
            .iter()
            .position(|&w| w == (0x40_5000, 0xdead_beef))
            .expect("sw_ctx_load write");
        let bundle_on = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_CONFIG, 0x8000_0000))
            .expect("bundle broadcast enabled");
        let bundle_data = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_DATA, 0x1111_2222))
            .expect("fixture bundle data written");
        let bundle_addr = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_ADDR, 0x0001_0004))
            .expect("fixture bundle addr written");
        let bundle_off = gr
            .writes
            .iter()
            .skip(bundle_on + 1)
            .position(|&w| w == (FE_BUNDLE_CONFIG, 0))
            .map(|off| bundle_on + 1 + off)
            .expect("bundle broadcast disabled");
        assert!(
            ctx_load_pos < bundle_on
                && bundle_on < bundle_data
                && bundle_data < bundle_addr
                && bundle_addr < bundle_off,
            "bundle data/addr must be submitted while FE_BUNDLE_CONFIG broadcast is enabled"
        );
        let method_data = gr
            .writes
            .iter()
            .position(|&w| w == (FE_METHOD_DATA, 0x5555_6666))
            .expect("method data written");
        let method_addr = gr
            .writes
            .iter()
            .position(|&w| w == (FE_METHOD_ADDR, 0x8001_b0c0))
            .expect("method addr written");
        assert!(bundle_off < method_data && method_data < method_addr);
        assert!(!gr
            .writes
            .iter()
            .any(|&(r, v)| r == FE_METHOD_ADDR && (v as u16) == 0x1234));

        // FECS bind, golden save, and unload in exact order.
        let fecs_bind_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_BIND))
            .expect("FECS bind pushed");
        let fecs_golden_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE))
            .expect("FECS golden save pushed");
        let fecs_unload_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_SAVE))
            .expect("FECS unload pushed");
        assert!(
            reset_release < fecs_bind_pos
                && fecs_bind_pos < ctx_load_pos
                && method_addr < fecs_golden_pos
                && fecs_golden_pos < fecs_unload_pos,
            "FECS bind -> replay -> golden save -> unload ordering violated"
        );
    }

    #[test]
    fn gm107_rejects_missing_or_malformed_required_regions_before_mmio() {
        let valid_ctx = [0u8; 12];
        let valid_bundle = [0u8; 8];
        let valid_methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let bad_cases = [
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &[],
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &[0u8; 10],
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &[],
                sw_ctx_load: &valid_ctx,
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &valid_ctx,
                sw_method_init: &[0u8; 4],
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
        ];
        for bad in bad_cases {
            let mut gr = FakeGr::new();
            let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &bad, &global_cbs);
            assert_eq!(out.status, NvStatus::INVALID_ARGUMENT);
            assert_eq!(out.step, 0);
            assert!(
                gr.writes.is_empty(),
                "must not touch GR on malformed netlist"
            );
        }
    }

    #[test]
    fn gm107_golden_save_failure_unloads_bound_scratch_context() {
        struct FailGoldenSave {
            inner: FakeGr,
            last_method: u32,
        }
        impl Io for FailGoldenSave {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == FECS_MAILBOX0 && self.last_method == FECS_METHOD_GOLDEN_SAVE {
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH {
                    self.last_method = val;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let mut gr = FailGoldenSave {
            inner: FakeGr::new(),
            last_method: 0,
        };
        let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &regions, &global_cbs);
        assert_ne!(out.status, NvStatus::OK);
        assert_eq!(out.step, 5);
        assert_eq!(out.fecs_mailbox0, 0xbad0_0001);
        assert!(!out.unload_failed);
        let save_pos = gr
            .inner
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE))
            .expect("golden save attempted");
        let unload_pos = gr
            .inner
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_SAVE))
            .expect("bound scratch context unloaded on golden save failure");
        assert!(save_pos < unload_pos);

        // If cleanup unload ALSO fails, `unload_failed` is flagged and `ctxsw_reset_gm107` runs.
        struct FailSaveAndUnload {
            inner: FakeGr,
            last_method: u32,
        }
        impl Io for FailSaveAndUnload {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == FECS_MAILBOX0
                    && matches!(self.last_method, FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE)
                {
                    return 0xbad0_0002;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH {
                    self.last_method = val;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut gr2 = FailSaveAndUnload {
            inner: FakeGr::new(),
            last_method: 0,
        };
        let out2 = create_golden_diag_gm107(&mut gr2, 0x3f80_0000, &regions, &global_cbs);
        assert_ne!(out2.status, NvStatus::OK);
        assert_eq!(out2.step, 5);
        assert!(out2.unload_failed);
        let reset_count = gr2
            .inner
            .writes
            .iter()
            .filter(|&&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .count();
        assert_eq!(
            reset_count, 2,
            "failed cleanup unload must trigger a recovery ctxsw reset"
        );
    }

    #[test]
    fn ctxsw_reset_gm107_rejects_pri_error_on_both_reset_readbacks() {
        for fail_on_read in [1u32, 2u32] {
            struct PriFailReset {
                inner: FakeGr,
                reset_reads: u32,
                fail_on_read: u32,
            }
            impl Io for PriFailReset {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == FECS_CTXSW_RESET_CTL {
                        self.reset_reads += 1;
                        if self.reset_reads == self.fail_on_read {
                            return 0xbad0_0001;
                        }
                        return 0x70;
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = PriFailReset {
                inner: FakeGr::new(),
                reset_reads: 0,
                fail_on_read,
            };
            assert_eq!(ctxsw_reset_gm107(&mut io), TIMEOUT);
            // Both readbacks run: the release is attempted even after the assert readback failed.
            assert_eq!(io.reset_reads, 2);
            assert_eq!(
                io.inner.writes.last().copied(),
                Some((FE_CTXSW_USER_STATE, 0x10)),
                "FE ctxsw must be unhalted on PRI error during reset readback #{fail_on_read}"
            );
            assert!(
                io.inner.writes.contains(&(FECS_CTXSW_RESET_CTL, 0x770)),
                "reset must be released even when readback #{fail_on_read} returned a PRI error"
            );
        }
    }

    #[test]
    fn fecs_unload_ctx_rejects_failed_cur_ctx_read_without_writing_cur_ctx() {
        for sentinel in [u32::MAX, 0xbad0_0001] {
            struct FailCurCtxRead {
                inner: FakeGr,
                sentinel: u32,
            }
            impl Io for FailCurCtxRead {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == GR_CUR_CTX {
                        return self.sentinel;
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = FailCurCtxRead {
                inner: FakeGr::new(),
                sentinel,
            };
            assert_eq!(fecs_unload_ctx(&mut io, 0x3f80_0000), TIMEOUT);
            assert!(
                !io.inner.writes.iter().any(|&(r, _)| r == GR_CUR_CTX),
                "must not write masked sentinel back to GR_CUR_CTX when read failed ({sentinel:#x})"
            );
        }
    }

    #[test]
    fn replay_init_lists_gm107_rejects_failed_reads_without_restoring_sentinel() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };

        for (fail_on_read, sentinel) in [
            (1u32, u32::MAX),
            (1u32, 0xbad0_0001),
            (2u32, u32::MAX),
            (2u32, 0xbad0_0002),
        ] {
            struct FailHaltReg {
                inner: FakeGr,
                reads: u32,
                fail_on_read: u32,
                sentinel: u32,
            }
            impl Io for FailHaltReg {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == FE_CTXSW_HALT_REG {
                        self.reads += 1;
                        if self.reads == self.fail_on_read {
                            return self.sentinel;
                        }
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = FailHaltReg {
                inner: FakeGr::new(),
                reads: 0,
                fail_on_read,
                sentinel,
            };
            assert_eq!(
                replay_init_lists_gm107(&mut io, &regions, &global_cbs),
                TIMEOUT
            );
            assert!(
                !io.inner.writes.iter().any(|&(r, _)| r == FE_CTXSW_HALT_REG),
                "must not clear or restore FE_CTXSW_HALT_REG after failed read #{fail_on_read} ({sentinel:#x})"
            );

            // GV100 replay must also reject failed FE_CTXSW_HALT_REG read without restoring sentinel.
            let mut io_v = FailHaltReg {
                inner: FakeGr::new(),
                reads: 0,
                fail_on_read,
                sentinel,
            };
            assert_eq!(replay_init_lists(&mut io_v, &regions, &global_cbs), TIMEOUT);
            assert!(!io_v
                .inner
                .writes
                .iter()
                .any(|&(r, _)| r == FE_CTXSW_HALT_REG));
        }

        // Global CB RMW read failure must abort replay and restore the valid saved FE_CTXSW_HALT_REG.
        struct FailGlobalCbRmw {
            inner: FakeGr,
        }
        impl Io for FailGlobalCbRmw {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == 0x41_980c {
                    return u32::MAX;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = FailGlobalCbRmw {
            inner: FakeGr::new(),
        };
        assert_eq!(
            replay_init_lists_gm107(&mut io, &regions, &global_cbs),
            TIMEOUT
        );
        assert!(!io.inner.writes.iter().any(|&(r, _)| r == 0x41_980c));
        assert_eq!(
            io.inner.writes.last().copied(),
            Some((FE_CTXSW_HALT_REG, 0x1800))
        );
    }

    #[test]
    fn create_golden_diag_keeps_unload_failed_after_step6_cur_ctx_pri_error() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers::default();

        struct FailStep6CurCtx {
            inner: FakeGr,
            saw_save_unload: bool,
            failed_once: bool,
        }
        impl Io for FailStep6CurCtx {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == GR_CUR_CTX && self.saw_save_unload && !self.failed_once {
                    self.failed_once = true;
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH && val == FECS_METHOD_SAVE {
                    self.saw_save_unload = true;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = FailStep6CurCtx {
            inner: FakeGr::new(),
            saw_save_unload: false,
            failed_once: false,
        };
        let out = create_golden_diag(&mut io, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.step, 6);
        assert_eq!(out.status, TIMEOUT);
        assert!(
            out.unload_failed,
            "step-6 unload failure must keep unload_failed set even when ctxsw_reset + wait_gr_idle return OK"
        );
        // Recovery ctxsw_reset must still have executed after step-6 unload failure.
        let reset_count = io
            .inner
            .writes
            .iter()
            .filter(|&&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .count();
        assert_eq!(reset_count, 2);
    }

    #[test]
    fn create_golden_diag_gm107_uses_non_latching_diag_reads_on_finish() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };

        struct LatchingTestIo {
            inner: FakeGr,
            first_io_err: Option<i32>,
            diag_reads: u32,
        }
        impl Io for LatchingTestIo {
            fn read32(&mut self, reg: u32) -> u32 {
                let v = self.inner.read32(reg);
                if is_pri_error(v) && self.first_io_err.is_none() {
                    self.first_io_err = Some(-5);
                }
                v
            }
            fn read32_diag(&mut self, _reg: u32) -> u32 {
                self.diag_reads += 1;
                // Transient PRI error on diagnostic read must NOT latch first_io_err.
                0xbad0_00ff
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = LatchingTestIo {
            inner: FakeGr::new(),
            first_io_err: None,
            diag_reads: 0,
        };
        let out = create_golden_diag_gm107(&mut io, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);
        assert_eq!(io.diag_reads, 2);
        assert_eq!(out.fecs_mailbox0, 0xbad0_00ff);
        assert_eq!(out.gr_status, 0xbad0_00ff);
        assert_eq!(
            io.first_io_err, None,
            "diagnostic read PRI errors must not latch operational first_io_err"
        );

        // Both public global-buffer helpers return TIMEOUT directly on PRI error.
        struct PriOnEnable {
            inner: FakeGr,
        }
        impl Io for PriOnEnable {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == 0x41_980c {
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut pri_io = PriOnEnable {
            inner: FakeGr::new(),
        };
        assert_eq!(
            program_global_ctx_buffers(&mut pri_io, &regions, &global_cbs),
            TIMEOUT
        );
        assert_eq!(
            program_global_ctx_buffers_gm107(&mut pri_io, &regions, &global_cbs),
            TIMEOUT
        );
    }
    #[test]
    fn validate_regions_gm107_rejects_each_malformed_field() {
        let ctx = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let veid = [0u8; 8];
        let mut counts = [0u8; 32];
        counts[0] = 1;
        let valid = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx,
            sw_method_init: &methods,
            sw_veid_bundle_init: &veid,
            gpc_tpc_counts: counts,
            gpc_count: 1,
            tpc_count: 1,
        };
        assert_eq!(validate_regions_gm107(&valid), Ok(()));
        let bad = [
            GoldenRegions {
                sw_ctx_load: &[],
                ..valid
            },
            GoldenRegions {
                sw_ctx_load: &[0u8; 10],
                ..valid
            },
            GoldenRegions {
                sw_bundle_init: &[],
                ..valid
            },
            GoldenRegions {
                sw_bundle_init: &[0u8; 4],
                ..valid
            },
            GoldenRegions {
                sw_method_init: &[],
                ..valid
            },
            GoldenRegions {
                sw_veid_bundle_init: &[0u8; 4],
                ..valid
            },
            GoldenRegions {
                gpc_count: 0,
                ..valid
            },
            GoldenRegions {
                tpc_count: 0,
                ..valid
            },
            GoldenRegions {
                gpc_count: 33,
                ..valid
            },
            // Active counts must sum to tpc_count ...
            GoldenRegions {
                tpc_count: 2,
                ..valid
            },
            // ... fit their 4-bit field ...
            GoldenRegions {
                gpc_tpc_counts: {
                    let mut c = counts;
                    c[0] = 0x10;
                    c
                },
                tpc_count: 0x10,
                ..valid
            },
            // ... and unused GPC entries must stay zero.
            GoldenRegions {
                gpc_tpc_counts: {
                    let mut c = counts;
                    c[1] = 1;
                    c
                },
                ..valid
            },
        ];
        for regions in bad {
            assert_eq!(
                validate_regions_gm107(&regions),
                Err(NvStatus::INVALID_ARGUMENT)
            );
        }
    }

    #[test]
    fn program_cwd_floorsweep_gm107_enumerates_tpcs_in_gpc_order() {
        let mut counts = [0u8; 32];
        counts[0] = 2;
        counts[1] = 1;
        let regions = GoldenRegions {
            sw_ctx_load: &[0u8; 12],
            sw_bundle_init: &[0u8; 8],
            sw_method_init: &[0u8; 8],
            gpc_tpc_counts: counts,
            gpc_count: 2,
            tpc_count: 3,
            ..GoldenRegions::default()
        };

        // An inconsistent topology is rejected before any programming.
        for bad in [
            GoldenRegions {
                gpc_count: 0,
                ..regions
            },
            GoldenRegions {
                tpc_count: 4,
                ..regions
            },
        ] {
            let mut gr = FakeGr::new();
            assert_eq!(
                program_cwd_floorsweep_gm107(&mut gr, &bad),
                NvStatus::INVALID_ARGUMENT
            );
            assert!(gr.writes.is_empty());
        }

        let mut gr = FakeGr::new();
        assert_eq!(
            program_cwd_floorsweep_gm107(&mut gr, &regions),
            NvStatus::OK
        );
        // 3 TPCs x 3 writes, 4 CWD + 4 PD GPC/TPC words, 8 zeroed words,
        // 0x406500, CWD_FS, the TPC mask, one CWD SM word and 16 inverse words.
        assert_eq!(gr.writes.len(), 9 + 8 + 8 + 1 + 1 + 1 + 1 + 16);
        let tpc_bases = [
            GPC_UNICAST_BASE + TPC_IN_GPC_BASE,
            GPC_UNICAST_BASE + TPC_IN_GPC_BASE + TPC_STRIDE,
            GPC_UNICAST_BASE + GPC_STRIDE + TPC_IN_GPC_BASE,
        ];
        let sm_sequence: Vec<u32> = tpc_bases
            .iter()
            .map(|&base| {
                gr.writes
                    .iter()
                    .find(|&&(reg, _)| reg == base + 0x698)
                    .unwrap()
                    .1
            })
            .collect();
        assert_eq!(sm_sequence, [0, 1, 2]);
        assert!(gr.writes.contains(&(CWD_FS, (3 << 8) | 2)));
        assert!(gr.writes.contains(&(0x40_41c4, 7)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_ID_BASE, 0x12)));
        assert!(gr.writes.contains(&(PD_GPC_TPC_ID_BASE, 0x12)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0010_0100)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_SM_ID_BASE, 0x100)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_SM_ID_BASE + 4, 2)));
    }

    #[test]
    fn program_global_ctx_buffers_gm107_writes_the_global_buffer_registers() {
        let regions = GoldenRegions::default();
        let cb = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let mut gr = FakeGr::new();
        assert_eq!(
            program_global_ctx_buffers_gm107(&mut gr, &regions, &cb),
            NvStatus::OK
        );
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL_BASE, 0x0100_2000)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8000_0080)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(GPCS_GCC_RM_PAGEPOOL, 0x80)));

        // A partially populated or unencodable set is rejected before any write.
        for bad in [
            GlobalCtxBuffers {
                bundle_cb_va: 0,
                ..cb
            },
            GlobalCtxBuffers {
                pagepool_va: 0,
                ..cb
            },
            GlobalCtxBuffers {
                attrib_cb_va: 0,
                ..cb
            },
            GlobalCtxBuffers {
                pagepool_va: cb.pagepool_va + 1,
                ..cb
            },
            GlobalCtxBuffers {
                bundle_cb_va: cb.bundle_cb_va + 1,
                ..cb
            },
            GlobalCtxBuffers {
                attrib_cb_va: cb.attrib_cb_va + 0x100,
                ..cb
            },
            GlobalCtxBuffers {
                bundle_cb_va: 1 << 40,
                ..cb
            },
        ] {
            let mut gr = FakeGr::new();
            assert_eq!(
                program_global_ctx_buffers_gm107(&mut gr, &regions, &bad),
                NvStatus::INVALID_ARGUMENT
            );
            assert!(gr.writes.is_empty());
            let mut gr = FakeGr::new();
            assert_eq!(
                program_global_ctx_buffers(&mut gr, &regions, &bad),
                NvStatus::INVALID_ARGUMENT
            );
            assert!(gr.writes.is_empty());
        }

        // No global buffers: no register is touched.
        let mut gr = FakeGr::new();
        let empty = GlobalCtxBuffers {
            bundle_cb_va: 0,
            bundle_cb_size: 0,
            pagepool_va: 0,
            attrib_cb_va: 0,
            attrib_cb_size: 0,
        };
        assert_eq!(
            program_global_ctx_buffers_gm107(&mut gr, &regions, &empty),
            NvStatus::OK
        );
        assert!(gr.writes.is_empty());
    }

    fn gp106_sample_regions_and_topology<'a>(
        ctx_load: &'a [u8],
        bundle: &'a [u8],
        method: &'a [u8],
    ) -> (GoldenRegions<'a>, PascalTopology) {
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 5;
        gpc_tpc_counts[1] = 5;
        let regions = GoldenRegions {
            sw_bundle_init: bundle,
            sw_ctx_load: ctx_load,
            sw_method_init: method,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 2,
            tpc_count: 10,
        };
        let mut ppc_tpc_counts = [[0u8; 3]; 6];
        let mut ppc_tpc_masks = [[0u8; 3]; 6];
        let mut ppc_masks = [0u8; 6];
        // GP106: 2 GPCs, 2 active PPCs per GPC: PPC0 owns TPCs 0..=2 (3 TPCs, mask 0x07),
        // PPC1 owns TPCs 3..=4 (2 TPCs, mask 0x18).
        for gpc in 0..2 {
            ppc_masks[gpc] = 0b011;
            ppc_tpc_counts[gpc] = [3, 2, 0];
            ppc_tpc_masks[gpc] = [0x07, 0x18, 0x00];
        }
        let pascal = PascalTopology {
            ppc_tpc_counts,
            ppc_tpc_masks,
            ppc_masks,
            max_tpc_per_ppc: 3,
            min_tpc_per_ppc: 2,
            gpc_max: 6,
            tpc_max: 5,
        };
        (regions, pascal)
    }

    #[test]
    fn gp10x_tile_map_crstr_and_share_match_stock_gp106() {
        let (row_off, map) = pascal_tile_map(&[5, 5], 2, 10);
        assert_eq!(row_off, 6);
        // Alternating GPC0/GPC1 across 10 active tiles, unused slots stay 0x1f.
        assert_eq!(&map[..10], &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
        assert!(map[10..].iter().all(|&b| b == 0x1f));

        let crstr = encode_crstr_tile_map(&map, 10);
        // Tiles 0..8 get per-GPC running indices [0,0,1,1,2,2,3,3]; tiles 8..10 get [4,4].
        assert_eq!(crstr, [0x3322_1100, 0x0000_0044, 0, 0]);
        assert_eq!(crstr_share(0), 0);
        assert_eq!(crstr_share(10), (1u32 << 23).div_ceil(10));
    }

    #[test]
    fn validate_regions_gp10x_rejects_malformed_topology_without_mmio() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let (regions, pascal) = gp106_sample_regions_and_topology(&ctx_load, &bundle, &method);
        assert_eq!(validate_regions_gp10x(&regions, &pascal), Ok(()));

        let cb = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_0000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0010_0000,
            attrib_cb_va: 0x1_0020_0000,
            attrib_cb_size: 0x20_7c00,
        };

        let mut bad_gpc_max = pascal;
        bad_gpc_max.gpc_max = 1;
        let mut bad_tpc_max = pascal;
        bad_tpc_max.tpc_max = 6;
        let mut bad_min_max = pascal;
        bad_min_max.min_tpc_per_ppc = 4;
        let mut bad_min_understated = pascal;
        bad_min_understated.min_tpc_per_ppc = 1; // smallest active PPC has 2 TPCs, not 1
        let mut bad_overlap = pascal;
        bad_overlap.ppc_tpc_masks[0][1] = 0x0c; // overlaps bit 2 of PPC0 (0x07)
        let mut bad_popcnt = pascal;
        bad_popcnt.ppc_tpc_counts[0][0] = 2;
        let mut bad_unused_ppc = pascal;
        bad_unused_ppc.ppc_tpc_masks[0][2] = 0x01;
        let mut bad_unused_gpc = pascal;
        bad_unused_gpc.ppc_masks[2] = 0x01;
        let mut bad_high_mask = pascal;
        bad_high_mask.ppc_tpc_masks[0][1] = 0x28; // bit 5 >= tpc_max (5)

        for bad in [
            bad_gpc_max,
            bad_tpc_max,
            bad_min_max,
            bad_min_understated,
            bad_overlap,
            bad_popcnt,
            bad_unused_ppc,
            bad_unused_gpc,
            bad_high_mask,
        ] {
            assert_eq!(
                validate_regions_gp10x(&regions, &bad),
                Err(NvStatus::INVALID_ARGUMENT)
            );
            let mut gr = FakeGr::new();
            assert_eq!(
                program_cwd_floorsweep_gp10x(&mut gr, &regions, &bad),
                NvStatus::INVALID_ARGUMENT
            );
            assert!(gr.writes.is_empty());
            let mut gr = FakeGr::new();
            assert_eq!(
                program_global_ctx_buffers_gp10x(&mut gr, &regions, &bad, &cb),
                NvStatus::INVALID_ARGUMENT
            );
            assert!(gr.writes.is_empty());
            let mut gr = FakeGr::new();
            let out = create_golden_diag_gp10x(&mut gr, 0x10_0000, &regions, &bad, &cb);
            assert_eq!(out.status, NvStatus::INVALID_ARGUMENT);
            assert_eq!(out.step, 0);
            assert!(!out.unload_failed);
            assert!(gr.writes.is_empty());
        }
    }

    #[test]
    fn program_global_ctx_buffers_gp10x_programs_per_ppc_cbs_and_checks_pri_errors() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let (regions, pascal) = gp106_sample_regions_and_topology(&ctx_load, &bundle, &method);
        let cb = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_0000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0010_0000,
            attrib_cb_va: 0x1_0020_0000,
            attrib_cb_size: 0x20_7c00,
        };

        let mut gr = FakeGr::new();
        assert_eq!(
            program_global_ctx_buffers_gp10x(&mut gr, &regions, &pascal, &cb),
            NvStatus::OK
        );
        let find = |gr: &FakeGr, reg: u32| {
            gr.writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == reg)
                .map(|&(_, v)| v)
        };
        assert_eq!(find(&gr, 0x40_64c8), Some(0x0180_0900));
        assert_eq!(find(&gr, 0x41_9b00), Some((cb.attrib_cb_va >> 12) as u32));
        assert_eq!(find(&gr, 0x41_9b04), Some(0x8000_0000 | (0x20_7c00 >> 7)));
        assert_eq!(find(&gr, 0x40_5830), Some(0x320));
        // GP106: max_tpc=3 -> s_max=3*0xba8=0x22f8, s_def=3*0x320=0x960, beta_off starts at 10*0xc00=0x7800.
        let ppc00 = GPC_UNICAST_BASE + PPC_IN_GPC_BASE;
        let ppc01 = ppc00 + PPC_STRIDE;
        let ppc10 = GPC_UNICAST_BASE + GPC_STRIDE + PPC_IN_GPC_BASE;
        assert_eq!(find(&gr, ppc00 + 0xc0), Some(0x22f8));
        assert_eq!(find(&gr, ppc00 + 0xf4), Some(0x7800));
        assert_eq!(find(&gr, ppc00 + 0xf8), Some(0x0));
        assert_eq!(find(&gr, ppc01 + 0xf4), Some(0x7800 + 0x22f8));
        assert_eq!(find(&gr, ppc01 + 0xf8), Some(3 * 0xc00));
        assert_eq!(find(&gr, ppc10 + 0xf4), Some(0x7800 + 2 * 0x22f8));
        assert_eq!(find(&gr, ppc10 + 0xf8), Some(5 * 0xc00));
        // Active PPC global slots: 0, 1 (GPC0) and 3, 4 (GPC1); inactive slot 2 untouched.
        assert_eq!(find(&gr, 0x41_8ea0), Some(0x960));
        assert_eq!(find(&gr, 0x41_8ea0 + 4), Some(0x960));
        assert_eq!(find(&gr, 0x41_8ea0 + 8), None);
        assert_eq!(find(&gr, 0x41_8ea0 + 12), Some(0x960));
        assert_eq!(find(&gr, 0x41_8ea0 + 16), Some(0x960));
        // All 6 RMW enable gates set.
        assert_eq!(find(&gr, 0x41_8c6c), Some(0x1));
        assert_eq!(find(&gr, 0x41_9c00), Some(0x8));

        // All-zero CBs remain a no-op; malformed VA rejects with zero writes.
        let mut gr = FakeGr::new();
        assert_eq!(
            program_global_ctx_buffers_gp10x(
                &mut gr,
                &regions,
                &pascal,
                &GlobalCtxBuffers::default()
            ),
            NvStatus::OK
        );
        assert!(gr.writes.is_empty());
        let mut gr = FakeGr::new();
        let bad_cb = GlobalCtxBuffers {
            bundle_cb_va: 0,
            ..cb
        };
        assert_eq!(
            program_global_ctx_buffers_gp10x(&mut gr, &regions, &pascal, &bad_cb),
            NvStatus::INVALID_ARGUMENT
        );
        assert!(gr.writes.is_empty());

        // PRI error on an RMW gate register returns TIMEOUT.
        struct PriErrorGateGr(FakeGr);
        impl Io for PriErrorGateGr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == 0x40_5800 {
                    0xbadf_1000
                } else {
                    self.0.read32(offset)
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.0.write32(offset, value);
            }
            fn delay_us(&mut self, us: u32) {
                self.0.delay_us(us);
            }
        }
        let mut pri_gr = PriErrorGateGr(FakeGr::new());
        assert_eq!(
            program_global_ctx_buffers_gp10x(&mut pri_gr, &regions, &pascal, &cb),
            TIMEOUT
        );
    }

    #[test]
    fn program_cwd_floorsweep_gp10x_stripes_sm_ids_and_programs_tables() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let (regions, pascal) = gp106_sample_regions_and_topology(&ctx_load, &bundle, &method);

        let mut gr = FakeGr::new();
        assert_eq!(
            program_cwd_floorsweep_gp10x(&mut gr, &regions, &pascal),
            NvStatus::OK
        );
        let find = |reg: u32| {
            gr.writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == reg)
                .map(|&(_, v)| v)
        };
        // Striped SM IDs: GPC0 gets even SM IDs (0,2,4,6,8), GPC1 gets odd (1,3,5,7,9) at TPC+0x698.
        for tpc in 0..5u32 {
            let g0_tpc = GPC_UNICAST_BASE + TPC_IN_GPC_BASE + tpc * TPC_STRIDE;
            let g1_tpc = GPC_UNICAST_BASE + GPC_STRIDE + TPC_IN_GPC_BASE + tpc * TPC_STRIDE;
            assert_eq!(find(g0_tpc + 0x698), Some(tpc * 2));
            assert_eq!(find(g1_tpc + 0x698), Some(tpc * 2 + 1));
        }
        // Inverse SM table uses `gpc_max = 6`: TPC 4 of GPC0 lands at inv_idx = 1*6 + 0 = 6.
        assert_eq!(find(CWD_GPC_TPC_SM_ID_BASE), Some(0x0604_0200));
        assert_eq!(find(CWD_GPC_TPC_SM_ID_BASE + 4), Some(0x0705_0301));
        assert_eq!(find(CWD_GPC_TPC_SM_ID_BASE + 6 * 4), Some(0x0000_0008));
        assert_eq!(find(CWD_GPC_TPC_SM_ID_BASE + 7 * 4), Some(0x0000_0009));
        // Screen tile map header: (total=10 << 8) | row_offset=6 = 0x0a06.
        assert_eq!(find(0x41_8bb8), Some(0x0a06));
        assert_eq!(find(0x40_78bc), Some(0x0a06));
        // WWDX shift for total=10 is 1 (scaled=20, 32%20=12): 0x0a06 | (20<<16) | (1<<21) | (12<<24).
        assert_eq!(
            find(0x41_bfd0),
            Some(0x0a06 | (20 << 16) | (1 << 21) | (12 << 24))
        );
        // Dist-skip table: PPC0 on each GPC has 3 TPCs vs min=2, dropping lowest bit (bit 0 -> 0x01).
        assert_eq!(find(0x40_64d0), Some(0x0000_0101));
        assert_eq!(find(0x40_6500), Some(0));
        // TPC mask: GPC0 bits 0..5 = 0x1f, GPC1 bits 5..10 = 0x3e0 -> 0x3ff.
        assert_eq!(find(0x40_41c4), Some(0x3ff));
        assert_eq!(find(CWD_FS), Some((10 << 8) | 2));
    }

    #[test]
    fn create_golden_diag_gp10x_completes_and_runs_r419a3c_post_hook() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_4000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let mut bundle = [0u8; 8];
        bundle[0..4].copy_from_slice(&0x0000_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        let mut method = [0u8; 8];
        method[0..4].copy_from_slice(&0x0000_0010u32.to_le_bytes());
        method[4..8].copy_from_slice(&0xcafe_babeu32.to_le_bytes());
        let (regions, pascal) = gp106_sample_regions_and_topology(&ctx_load, &bundle, &method);
        let cb = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_0000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0010_0000,
            attrib_cb_va: 0x1_0020_0000,
            attrib_cb_size: 0x20_7c00,
        };

        struct R419Gr(FakeGr);
        impl Io for R419Gr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == 0x41_9a3c {
                    0x0000_00ff
                } else {
                    self.0.read32(offset)
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.0.write32(offset, value);
            }
            fn delay_us(&mut self, us: u32) {
                self.0.delay_us(us);
            }
        }

        let mut gr = R419Gr(FakeGr::new());
        let out = create_golden_diag_gp10x(&mut gr, 0x10_0000, &regions, &pascal, &cb);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);
        assert!(!out.unload_failed);
        // Pascal post-hook clears bits 2 & 4 (`& !0x14`) on `0x41_9a3c` and never writes GV100 `0x41_9bd8`.
        assert!(gr.0.writes.contains(&(0x41_9a3c, 0x0000_00eb)));
        assert!(!gr.0.writes.iter().any(|&(r, _)| r == 0x41_9bd8));

        // Partial CB VAs fail at step 0 before touching hardware.
        let mut bad_gr = FakeGr::new();
        let bad_cb = GlobalCtxBuffers {
            attrib_cb_va: 0,
            ..cb
        };
        let out = create_golden_diag_gp10x(&mut bad_gr, 0x10_0000, &regions, &pascal, &bad_cb);
        assert_eq!(out.status, NvStatus::INVALID_ARGUMENT);
        assert_eq!(out.step, 0);
        assert!(!out.unload_failed);
        assert!(bad_gr.writes.is_empty());
    }

    #[test]
    fn gm200_golden_appends_post_method_init_2d_fe_methods() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x0000_00f0_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x0000_00f0_0020_0000,
            attrib_cb_va: 0x0000_00f0_0100_0000,
            attrib_cb_size: 0x0052_9000,
        };
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[..6].copy_from_slice(&[4, 4, 4, 4, 3, 3]);
        let regions_multi = GoldenRegions {
            sw_ctx_load: &ctx_load,
            sw_bundle_init: &bundle,
            sw_method_init: &method,
            gpc_tpc_counts,
            gpc_count: 6,
            tpc_count: 22,
            ..GoldenRegions::default()
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag_gm200(&mut gr, 0x1_0000_0000, &regions_multi, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert!(gr.writes.windows(4).any(|w| {
            w == [
                (FE_METHOD_DATA, 0x9e1e_1e00),
                (FE_METHOD_ADDR, 0x8d04_902d),
                (FE_METHOD_DATA, 0x0c0c_1838),
                (FE_METHOD_ADDR, 0x8d05_902d),
            ]
        }));

        let mut single_tpc = [0u8; 32];
        single_tpc[0] = 4;
        let regions_single = GoldenRegions {
            sw_ctx_load: &ctx_load,
            sw_bundle_init: &bundle,
            sw_method_init: &method,
            gpc_tpc_counts: single_tpc,
            gpc_count: 1,
            tpc_count: 4,
            ..GoldenRegions::default()
        };
        let mut gr_single = FakeGr::new();
        let out_single =
            create_golden_diag_gm200(&mut gr_single, 0x1_0000_0000, &regions_single, &global_cbs);
        assert_eq!(out_single.status, NvStatus::OK);
        assert!(gr_single.writes.windows(4).any(|w| {
            w == [
                (FE_METHOD_DATA, 0x9e1e_1e00),
                (FE_METHOD_ADDR, 0x8d04_902d),
                (FE_METHOD_DATA, 0x0000_0038),
                (FE_METHOD_ADDR, 0x8d05_902d),
            ]
        }));

        // Empty required regions are rejected at step 0 before reset/bind with zero MMIO writes.
        let empty_regions = GoldenRegions {
            gpc_tpc_counts: single_tpc,
            gpc_count: 1,
            tpc_count: 4,
            ..GoldenRegions::default()
        };
        let mut gr_empty = FakeGr::new();
        let out_empty =
            create_golden_diag_gm200(&mut gr_empty, 0x1_0000_0000, &empty_regions, &global_cbs);
        assert_eq!(out_empty.status, NvStatus::INVALID_ARGUMENT);
        assert_eq!(out_empty.step, 0);
        assert!(gr_empty.writes.is_empty());

        // Oversized bundle_cb_size (wraps 11-bit block count) is rejected with zero writes.
        let mut gr_wrap = FakeGr::new();
        let bad_cb = GlobalCtxBuffers {
            bundle_cb_size: 0x8_0000,
            ..global_cbs
        };
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut gr_wrap, &regions_single, &bad_cb),
            NvStatus::INVALID_ARGUMENT
        );
        assert!(gr_wrap.writes.is_empty());

        // Stock compute_tile_map ordering for asymmetric [3, 4] and 22-TPC [4,4,4,4,3,3]
        // and row_offset = 2 for 3 TPCs.
        let mut asym = [0u8; 32];
        asym[..2].copy_from_slice(&[3, 4]);
        let regions_asym = GoldenRegions {
            gpc_tpc_counts: asym,
            gpc_count: 2,
            tpc_count: 7,
            ..GoldenRegions::default()
        };
        let mut gr_asym = FakeGr::new();
        assert_eq!(
            program_tile_map_gm200(&mut gr_asym, &regions_asym),
            NvStatus::OK
        );
        let mut expected_tiles = [0u8; 7];
        let expected_off = crate::gpu::gr_init::compute_tile_map(&[3, 4], 7, &mut expected_tiles);
        assert_eq!(expected_off, 1);
        assert_eq!(expected_tiles[0], 1);
        assert!(gr_asym
            .writes
            .contains(&(0x41_8bb8, (7 << 8) | expected_off)));
        let expected_word0 = expected_tiles[..6]
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, &g)| acc | (u32::from(g & 7) << (i * 5)));
        assert!(gr_asym.writes.contains(&(0x41_8b08, expected_word0)));

        // Stock GM200 slot +0xfd8 (`_nv033398rm`) is a no-op: must not read gpc+0xc50
        // (PRI-faults on GM200) or write 0x41_81d0 (GP102+ only).
        struct C50FaultIo(FakeGr);
        impl Io for C50FaultIo {
            fn read32(&mut self, offset: u32) -> u32 {
                assert_ne!(
                    offset & 0xfff,
                    0xc50,
                    "GM200 must not read GP102+ register gpc+0xc50 ({offset:#x})"
                );
                self.0.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) {
                assert_ne!(
                    offset, 0x41_81d0,
                    "GM200 must not write GP102+ register 0x41_81d0"
                );
                self.0.write32(offset, value);
            }
            fn delay_us(&mut self, us: u32) {
                self.0.delay_us(us);
            }
        }
        let mut c50_fault = C50FaultIo(FakeGr::new());
        assert_eq!(
            program_tile_map_gm200(&mut c50_fault, &regions_asym),
            NvStatus::OK
        );

        // PRI fault on PPC(0,0)+0x18 propagates TIMEOUT instead of silently skipping enable.
        struct Ppc0FaultIo(FakeGr);
        impl Io for Ppc0FaultIo {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == GPC_UNICAST_BASE + PPC_IN_GPC_BASE + 0x18 {
                    0xbadf_1000
                } else {
                    self.0.read32(offset)
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.0.write32(offset, value);
            }
            fn delay_us(&mut self, us: u32) {
                self.0.delay_us(us);
            }
        }
        let mut ppc_fault = Ppc0FaultIo(FakeGr::new());
        assert_eq!(
            program_tile_map_gm200(&mut ppc_fault, &regions_single),
            TIMEOUT
        );

        // wait_gr_idle_gm200 checks PMC_ENABLE first and returns OK without reading GR_STATUS
        // when GR is disabled.
        struct GrDisabledIo;
        impl Io for GrDisabledIo {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == PMC_ENABLE {
                    0
                } else {
                    0xbadf_1000
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        assert_eq!(wait_gr_idle_gm200(&mut GrDisabledIo), NvStatus::OK);
    }

    #[test]
    fn gm200_global_ctx_buffers_validate_pes_contract_before_programming() {
        struct PesIo {
            pes_regs: [(u32, u32); 4],
            inner: FakeGr,
        }
        impl PesIo {
            fn new(pes_regs: [(u32, u32); 4]) -> Self {
                Self {
                    pes_regs,
                    inner: FakeGr::new(),
                }
            }
        }
        impl Io for PesIo {
            fn read32(&mut self, offset: u32) -> u32 {
                for &(reg, val) in &self.pes_regs {
                    if reg == offset {
                        return val;
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.inner.write32(offset, value);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }

        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x0000_00f0_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x0000_00f0_0020_0000,
            attrib_cb_va: 0x0000_00f0_0100_0000,
            attrib_cb_size: 0x0052_9000,
        };
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 3;
        let regions_3tpc = GoldenRegions {
            sw_ctx_load: &ctx_load,
            sw_bundle_init: &bundle,
            sw_method_init: &method,
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 3,
            ..GoldenRegions::default()
        };
        let pes0_reg = GPC_UNICAST_BASE + 0xc30;
        let pes1_reg = GPC_UNICAST_BASE + 0xc34;

        // Mixed PRI error + live PES mask (PES0=0xbad00000, PES1=0x6 on 3-TPC GPC) must
        // fail before programming any CB register, and restore FE_CTXSW_HALT_REG in replay.
        let mut mixed = PesIo::new([(pes0_reg, 0xbad0_0000), (pes1_reg, 0x6), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut mixed, &regions_3tpc, &global_cbs),
            TIMEOUT
        );
        assert!(mixed.inner.writes.is_empty());

        let mut mixed_replay =
            PesIo::new([(pes0_reg, 0xbad0_0000), (pes1_reg, 0x6), (0, 0), (0, 0)]);
        let diag =
            create_golden_diag_gm200(&mut mixed_replay, 0x1_0000_0000, &regions_3tpc, &global_cbs);
        assert_eq!(diag.status, TIMEOUT);
        assert_eq!(diag.step, 43);
        assert_eq!(
            mixed_replay
                .inner
                .writes
                .iter()
                .rev()
                .find(|(reg, _)| *reg == FE_CTXSW_HALT_REG)
                .copied(),
            Some((FE_CTXSW_HALT_REG, 0x1800))
        );
        assert!(!diag.unload_failed);

        // Reverse mixed PRI error and both-PRI error must also fail with zero writes.
        let mut mixed_rev = PesIo::new([(pes0_reg, 0x3), (pes1_reg, 0xbad0_0000), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut mixed_rev, &regions_3tpc, &global_cbs),
            TIMEOUT
        );
        assert!(mixed_rev.inner.writes.is_empty());

        let mut both_pri = PesIo::new([
            (pes0_reg, 0xbad0_0000),
            (pes1_reg, 0xbadf_5000),
            (0, 0),
            (0, 0),
        ]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut both_pri, &regions_3tpc, &global_cbs),
            TIMEOUT
        );
        assert!(both_pri.inner.writes.is_empty());

        // Overlapping TPC bits across PES0 and PES1 must fail with zero writes.
        let mut overlap = PesIo::new([(pes0_reg, 0x3), (pes1_reg, 0x6), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut overlap, &regions_3tpc, &global_cbs),
            TIMEOUT
        );
        assert!(overlap.inner.writes.is_empty());

        // Valid disjoint PES masks whose sum exceeds GPC TPC count must fail with zero writes.
        let mut gpc_overrun = PesIo::new([(pes0_reg, 0x3), (pes1_reg, 0xc), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut gpc_overrun, &regions_3tpc, &global_cbs),
            TIMEOUT
        );
        assert!(gpc_overrun.inner.writes.is_empty());

        // Chip-wide sum exceeding regions.tpc_count must fail before any CB register write.
        let mut two_gpc_counts = [0u8; 32];
        two_gpc_counts[0] = 2;
        two_gpc_counts[1] = 2;
        let regions_chip_overrun = GoldenRegions {
            gpc_tpc_counts: two_gpc_counts,
            gpc_count: 2,
            tpc_count: 3,
            ..GoldenRegions::default()
        };
        let gpc1_pes0 = GPC_UNICAST_BASE + GPC_STRIDE + 0xc30;
        let gpc1_pes1 = GPC_UNICAST_BASE + GPC_STRIDE + 0xc34;
        let mut chip_overrun = PesIo::new([
            (pes0_reg, 0x1),
            (pes1_reg, 0x2),
            (gpc1_pes0, 0x1),
            (gpc1_pes1, 0x2),
        ]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut chip_overrun, &regions_chip_overrun, &global_cbs),
            TIMEOUT
        );
        assert!(chip_overrun.inner.writes.is_empty());

        // Valid disjoint live PES masks (1 + 2 = 3 TPCs) must program non-overlapping ranges:
        // PPC0 beta [0x0, 0x400), PPC1 beta [0x600, 0xe00), alpha starts at 3 * 0x600 = 0x1200.
        let mut valid_live = PesIo::new([(pes0_reg, 0x1), (pes1_reg, 0x6), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut valid_live, &regions_3tpc, &global_cbs),
            NvStatus::OK
        );
        let ppc0 = GPC_UNICAST_BASE + PPC_IN_GPC_BASE;
        let ppc1 = ppc0 + PPC_STRIDE;
        assert!(valid_live.inner.writes.contains(&(ppc0 + 0xc0, 0x400)));
        assert!(valid_live.inner.writes.contains(&(ppc0 + 0xf4, 0x0)));
        assert!(valid_live.inner.writes.contains(&(ppc0 + 0xf8, 0x1200)));
        assert!(valid_live.inner.writes.contains(&(ppc1 + 0xc0, 0x800)));
        assert!(valid_live.inner.writes.contains(&(ppc1 + 0xf4, 0x600)));
        assert!(valid_live.inner.writes.contains(&(ppc1 + 0xf8, 0x2a00)));

        // Single-PPC live mask (PES0=0x7, PES1=0x0) must assign 3 TPCs to PPC0 and 0 to PPC1
        // without applying a fallback count to PPC1.
        let mut single_ppc = PesIo::new([(pes0_reg, 0x7), (pes1_reg, 0x0), (0, 0), (0, 0)]);
        assert_eq!(
            program_global_ctx_buffers_gm200(&mut single_ppc, &regions_3tpc, &global_cbs),
            NvStatus::OK
        );
        assert!(single_ppc.inner.writes.contains(&(ppc0 + 0xc0, 0xc00)));
        assert!(single_ppc.inner.writes.contains(&(ppc0 + 0xf4, 0x0)));
        assert!(single_ppc.inner.writes.contains(&(ppc1 + 0xc0, 0x0)));
        assert!(single_ppc.inner.writes.contains(&(ppc1 + 0xf4, 0x1200)));
    }
}
