//! Kernel runtime for pre-GSP EVO v02_05 (`0x9570` / Maxwell2, Pascal) display bring-up:
//! - PROM VBIOS DCB 4.x topology parsing + live PMGR I2C DDC/EDID probing + `NV0073` dispatch
//! - Maxwell GMMU V1 1:1 BAR1 identity mapping via PRAMIN (`0x1700`/`0x1704`/`0x100cb8`/`0x100cbc`)
//! - EVO v02_05 Display Instance Memory (`0x610010`), 512-entry hash table, 24-byte ContextDMAs
//! - EVO v02_05 Core (`0x957d`), Base (`0x927c`), and CursorImm (`0x917a`) channel allocation
//! - EVO v02_05 Supervisor SV1/SV2/SV3 handling (VPLL + SOR TMDS clock/pad/power + restart)
//!
//! All mutable state lives in `.bss` (`EVO_TOPOLOGY`, `EVO_RUNTIME`) guarded by `nv_rs_rm_api_lock`
//! so kernel stack frames stay well below the 1 KiB gate limit.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::display::DisplayProfile;
use nv_rs_core::gpu::display_outputs::read_prom_dcb_board_info_into;
use nv_rs_core::gpu::evo_v0205::{
    bar1_block_bind_vidmem, bar1_block_unbind, evo_channel_info, evo_ctxdma_descriptor,
    evo_inst_mem0_reg, evo_pbbase_reg, mmu_invalidate_pdb_vidmem, v1_inst_block_words,
    v1_pde_big_vidmem, v1_pte_vidmem, EvoAperture, EvoMemEntry, EvoRuntimeState, EvoVpllCoeffs,
    PreGspDisplayTopology, EVO_INSTMEM_BYTES, MMU_CTRL_INVALIDATE_DONE, MMU_INVALIDATE_BAR1, REG_PBUS_BAR0_WINDOW,
    REG_PBUS_BAR1_BLOCK, REG_PBUS_BIND_STATUS, REG_PDISP_CHNCTL_BASE0, REG_PDISP_CHNCTL_CORE,
    REG_PDISP_CHNCTL_CURS0, REG_PDISP_CLIENT_ID_CORE, REG_PDISP_CLK_REM_SOR0,
    REG_PDISP_CLK_REM_VPLL0, REG_PDISP_DSI_INST_MEM0, REG_PDISP_DSI_RM_INTR_EN0_AWAKEN,
    REG_PDISP_DSI_RM_INTR_EN0_SV, REG_PDISP_DSI_RM_INTR_SV, REG_PDISP_DSI_SUPERVISOR_HEAD0,
    REG_PDISP_DSI_SUPERVISOR_MAIN,
    REG_PDISP_PBBASE_CORE, REG_PDISP_RG0_DPCA, REG_PDISP_SOR0_LANE_SEQ_CTL, REG_PDISP_SOR0_PLL0,
    REG_PDISP_SOR0_PLL1, REG_PDISP_SOR0_PLL2, REG_PDISP_SOR0_PLL3, REG_PDISP_SOR0_PWR,
    REG_PDISP_SUBDEV_CORE, REG_PDISP_USER_BASE, REG_PDISP_VPLL0_CFG, REG_PDISP_VPLL0_COEFF,
    REG_PDISP_VPLL0_SSD0, REG_PFB_PRI_MMU_CTRL, REG_PFB_PRI_MMU_INVALIDATE,
    REG_PFB_PRI_MMU_INVALIDATE_PDB, REG_PRAMIN_BASE,
};
use nv_rs_core::gpu::registers::RegisterIo;

unsafe extern "C" {
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_get(pci: *mut c_void) -> bool;
    fn nv_rs_pci_put(pci: *mut c_void);
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
}

static mut EVO_SLOTS: [EvoGpuSlot; MAX_EVO_GPUS] = [
    EvoGpuSlot::empty(),
    EvoGpuSlot::empty(),
    EvoGpuSlot::empty(),
    EvoGpuSlot::empty(),
];
static mut EVO_DISP_OBJS: [EvoDispObj; MAX_EVO_DISP_OBJS] = [EvoDispObj::empty(); MAX_EVO_DISP_OBJS];

const BAR1_PUB_ATTEMPTED: u64 = 1u64 << 63;
const BAR1_PUB_ACTIVE_BOUND: u64 = 1u64 << 62;
const BAR1_PUB_BOUND: u64 = 1u64 << 61;
const BAR1_PUB_BYTES_MASK: u64 = (1u64 << 61) - 1;

/// Lock-free seqlock mirror of each `EVO_SLOTS[i]` BAR1 publication state so readers holding
/// `nv_rs_rmapi_lock` (which must not acquire `nv_rs_rm_api_lock`) observe consistent snapshots
/// without data races against `nv_rs_rm_api_lock` writers.
struct PublishedEvoBar1 {
    seq: AtomicU32,
    gpu_id: AtomicU32,
    state_bytes: AtomicU64,
}

impl PublishedEvoBar1 {
    const fn empty() -> Self {
        Self {
            seq: AtomicU32::new(0),
            gpu_id: AtomicU32::new(0),
            state_bytes: AtomicU64::new(0),
        }
    }
}

static PUBLISHED_EVO_BAR1: [PublishedEvoBar1; MAX_EVO_GPUS] = [
    PublishedEvoBar1::empty(),
    PublishedEvoBar1::empty(),
    PublishedEvoBar1::empty(),
    PublishedEvoBar1::empty(),
];

#[inline(never)]
unsafe fn publish_slot_bar1(slot: &EvoGpuSlot) {
    let base = ptr::addr_of!(EVO_SLOTS) as *const EvoGpuSlot;
    let idx = unsafe { (slot as *const EvoGpuSlot).offset_from(base) } as usize;
    if idx >= MAX_EVO_GPUS {
        return;
    }
    let pub_slot = &PUBLISHED_EVO_BAR1[idx];
    let (gpu_id, encoded) = match slot.owner_gpu_id {
        Some(gid) => {
            let mut bits = slot.bar1_identity_bytes & BAR1_PUB_BYTES_MASK;
            if slot.bar1_attempted {
                bits |= BAR1_PUB_ATTEMPTED;
            }
            if slot.rt.bar1_bound {
                bits |= BAR1_PUB_BOUND;
                if slot.rt.active && slot.rt.gpu_id == gid {
                    bits |= BAR1_PUB_ACTIVE_BOUND;
                }
            }
            (gid, bits)
        }
        None => (0u32, 0u64),
    };
    let seq = pub_slot.seq.load(Ordering::Relaxed);
    pub_slot.seq.store(seq.wrapping_add(1), Ordering::Release);
    fence(Ordering::Release);
    pub_slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    pub_slot.state_bytes.store(encoded, Ordering::Relaxed);
    pub_slot.seq.store(seq.wrapping_add(2), Ordering::Release);
}

#[inline(never)]
fn read_published_bar1(gpu_id: u32) -> Option<u64> {
    let mut i = 0usize;
    while i < MAX_EVO_GPUS {
        let pub_slot = &PUBLISHED_EVO_BAR1[i];
        loop {
            let s1 = pub_slot.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let gid = pub_slot.gpu_id.load(Ordering::Relaxed);
            let sb = pub_slot.state_bytes.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = pub_slot.seq.load(Ordering::Acquire);
            if s1 == s2 {
                if sb != 0 && gid == gpu_id {
                    return Some(sb);
                }
                break;
            }
        }
        i += 1;
    }
    None
}

const MAX_EVO_GPUS: usize = 4;
const MAX_EVO_DISP_OBJS: usize = 64;
const EVO_HW_CLIENT_ID: u32 = 1;
const MAX_BAR1_IDENTITY_BYTES: u64 = 256 * 1024 * 1024;
const NV_ERR_GENERIC: u32 = 0xffff;

#[derive(Clone, Copy)]
struct EvoDispObj {
    in_use: bool,
    h_client: u32,
    h_object: u32,
    gpu_id: u32,
}

impl EvoDispObj {
    const fn empty() -> Self {
        Self {
            in_use: false,
            h_client: 0,
            h_object: 0,
            gpu_id: 0,
        }
    }
}

struct EvoGpuSlot {
    owner_gpu_id: Option<u32>,
    topo: PreGspDisplayTopology,
    rt: EvoRuntimeState,
    pci: *mut c_void,
    bar1_attempted: bool,
    bar1_identity_bytes: u64,
    bar1_big_page_shift: u32,
    quiesce_pending: bool,
}

impl EvoGpuSlot {
    const fn empty() -> Self {
        Self {
            owner_gpu_id: None,
            topo: PreGspDisplayTopology::empty(),
            rt: EvoRuntimeState::empty(),
            pci: ptr::null_mut(),
            bar1_attempted: false,
            bar1_identity_bytes: 0,
            bar1_big_page_shift: 17,
            quiesce_pending: false,
        }
    }

    #[inline]
    fn in_use(&self) -> bool {
        self.owner_gpu_id.is_some()
            || self.topo.initialized
            || self.rt.active
            || self.quiesce_pending
            || !self.pci.is_null()
    }
}

#[inline(never)]
unsafe fn slot_for_gpu_mut(gpu_id: u32) -> Option<&'static mut EvoGpuSlot> {
    unsafe {
        let base = ptr::addr_of_mut!(EVO_SLOTS) as *mut EvoGpuSlot;
        let mut i = 0usize;
        while i < MAX_EVO_GPUS {
            let s = &mut *base.add(i);
            if s.owner_gpu_id == Some(gpu_id) {
                return Some(s);
            }
            i += 1;
        }
        None
    }
}

#[inline(never)]
unsafe fn alloc_slot_for_gpu_mut(gpu_id: u32) -> Option<&'static mut EvoGpuSlot> {
    unsafe {
        if let Some(existing) = slot_for_gpu_mut(gpu_id) {
            return Some(existing);
        }
        let base = ptr::addr_of_mut!(EVO_SLOTS) as *mut EvoGpuSlot;
        let mut i = 0usize;
        while i < MAX_EVO_GPUS {
            let s = &mut *base.add(i);
            if !s.in_use() {
                return Some(s);
            }
            i += 1;
        }
        None
    }
}

struct EvoPciBar0 {
    pci: *mut c_void,
}

impl RegisterIo for EvoPciBar0 {
    #[inline]
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(NvStatus(0xffff))
        }
    }

    #[inline]
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(NvStatus(0xffff))
        }
    }
}

#[inline(always)]
unsafe fn rd32(pci: *mut c_void, off: u32) -> u32 {
    let mut val = 0u32;
    let _ = unsafe { nv_rs_pci_read32(pci, u64::from(off), &mut val) };
    val
}

#[inline(always)]
unsafe fn wr32(pci: *mut c_void, off: u32, val: u32) {
    let _ = unsafe { nv_rs_pci_write32(pci, u64::from(off), val) };
}

#[inline(always)]
unsafe fn rd32_checked(pci: *mut c_void, off: u32) -> Result<u32, u32> {
    let mut val = 0u32;
    if unsafe { nv_rs_pci_read32(pci, u64::from(off), &mut val) } == 0 {
        Ok(val)
    } else {
        Err(NV_ERR_GENERIC)
    }
}

#[inline(always)]
unsafe fn wr32_checked(pci: *mut c_void, off: u32, val: u32) -> Result<(), u32> {
    if unsafe { nv_rs_pci_write32(pci, u64::from(off), val) } == 0 {
        Ok(())
    } else {
        Err(NV_ERR_GENERIC)
    }
}

#[inline(always)]
fn mmio_val_valid(v: u32) -> bool {
    v != u32::MAX && (v >> 20) != 0xbad
}

#[inline(always)]
unsafe fn rd32_valid(pci: *mut c_void, off: u32) -> Result<u32, u32> {
    let v = unsafe { rd32_checked(pci, off)? };
    if mmio_val_valid(v) {
        Ok(v)
    } else {
        Err(NV_ERR_GENERIC)
    }
}

#[inline(always)]
fn delay_us(us: u32) {
    let _ = crate::scheduling::LinuxScheduling.delay_us(us);
}

/// Writes `words` sequentially to VIDMEM physical address `vram_addr` via `NV_PRAMIN` (`0x700000`),
/// saving and restoring `NV_PBUS_BAR0_WINDOW` (`0x1700`). Returns `Err` if any PCI MMIO write fails.
#[inline(never)]
unsafe fn pramin_write_words(pci: *mut c_void, vram_addr: u64, words: &[u32]) -> Result<(), u32> {
    unsafe {
        if words.is_empty() {
            return Ok(());
        }
        let Some(_pramin) = crate::gpu::pramin_try_lock(pci) else {
            return Err(u32::MAX);
        };
        let saved_win = rd32_valid(pci, REG_PBUS_BAR0_WINDOW)?;
        let mut cur_win = u32::MAX;
        let mut result = Ok(());
        let mut i = 0usize;
        while i < words.len() {
            let addr = vram_addr + (i as u64) * 4;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                if let Err(e) = wr32_checked(pci, REG_PBUS_BAR0_WINDOW, win).and_then(|()| {
                    let rb = rd32_valid(pci, REG_PBUS_BAR0_WINDOW)?;
                    if rb == win { Ok(()) } else { Err(rb) }
                }) {
                    result = Err(e);
                    break;
                }
                cur_win = win;
            }
            let off = REG_PRAMIN_BASE + ((addr & 0xffff) as u32);
            if let Err(e) = wr32_checked(pci, off, words[i]) {
                result = Err(e);
                break;
            }
            i += 1;
        }
        let restore_res = if crate::gpu::pramin_verify_restore(
            pci,
            &mut (),
            saved_win,
            |(), w| wr32_checked(pci, REG_PBUS_BAR0_WINDOW, w).is_ok(),
            |()| rd32_valid(pci, REG_PBUS_BAR0_WINDOW).ok(),
        ) {
            Ok(())
        } else {
            Err(u32::MAX)
        };
        result.and(restore_res)
    }
}

/// Zeros `byte_len` (multiple of 4) bytes of VIDMEM at `vram_addr` via `NV_PRAMIN`.
#[inline(never)]
unsafe fn pramin_zero_vram(pci: *mut c_void, vram_addr: u64, byte_len: u64) -> Result<(), u32> {
    unsafe {
        let Some(_pramin) = crate::gpu::pramin_try_lock(pci) else {
            return Err(u32::MAX);
        };
        let saved_win = rd32_valid(pci, REG_PBUS_BAR0_WINDOW)?;
        let mut cur_win = u32::MAX;
        let mut result = Ok(());
        let mut off_bytes = 0u64;
        while off_bytes < byte_len {
            let addr = vram_addr + off_bytes;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                if let Err(e) = wr32_checked(pci, REG_PBUS_BAR0_WINDOW, win).and_then(|()| {
                    let rb = rd32_valid(pci, REG_PBUS_BAR0_WINDOW)?;
                    if rb == win { Ok(()) } else { Err(rb) }
                }) {
                    result = Err(e);
                    break;
                }
                cur_win = win;
            }
            let off = REG_PRAMIN_BASE + ((addr & 0xffff) as u32);
            if let Err(e) = wr32_checked(pci, off, 0) {
                result = Err(e);
                break;
            }
            off_bytes += 4;
        }
        let restore_res = if crate::gpu::pramin_verify_restore(
            pci,
            &mut (),
            saved_win,
            |(), w| wr32_checked(pci, REG_PBUS_BAR0_WINDOW, w).is_ok(),
            |()| rd32_valid(pci, REG_PBUS_BAR0_WINDOW).ok(),
        ) {
            Ok(())
        } else {
            Err(u32::MAX)
        };
        result.and(restore_res)
    }
}

/// Programs a Maxwell GMMU V1 1:1 BAR1 identity mapping `[0..mapped)` -> VIDMEM `[0..mapped)`
/// using big pages (`128 KiB` or `64 KiB` per `NV_PFB_PRI_MMU_CTRL[11]/[0]`) placed at top of VRAM.
#[inline(never)]
unsafe fn setup_maxwell_bar1(
    pci: *mut c_void,
    rt: &mut EvoRuntimeState,
    bar1_attempted: &mut bool,
    bar1_identity_bytes: &mut u64,
    bar1_big_page_shift: &mut u32,
    vram_bytes: u64,
    bar1_size: u64,
    is_gm20x: bool,
) {
    unsafe {
        *bar1_attempted = true;
        *bar1_identity_bytes = 0;
        let mapped = bar1_size.min(MAX_BAR1_IDENTITY_BYTES);
        if vram_bytes < 0x2000_0000 || mapped < 0x0800_0000 {
            return;
        }
        let Ok(mut mmu_ctrl) = rd32_valid(pci, REG_PFB_PRI_MMU_CTRL) else {
            return;
        };
        // On Maxwell2 (`GM20x`), enable `NV_PFB_PRI_MMU_CTRL[11]` (`0x800`,
        // `USE_PDB_BIG_PAGE_SIZE`) so per-VAS big page size comes from `RAMIN+0x200[11]`
        // (`0 = 128 KiB` for BAR1 here, `1 = 64 KiB` for RM/GL VA spaces). On Maxwell1
        // (`GM10x`), bit 11 does not exist and global bit 0 governs all V1 VASes.
        if is_gm20x && (mmu_ctrl & 0x800) == 0 {
            if wr32_checked(pci, REG_PFB_PRI_MMU_CTRL, mmu_ctrl | 0x800).is_err() {
                return;
            }
            let Ok(v) = rd32_valid(pci, REG_PFB_PRI_MMU_CTRL) else {
                return;
            };
            mmu_ctrl = v;
        }
        let use_pdb_big_page_size = is_gm20x && (mmu_ctrl & 0x800) != 0;
        let big_page_shift: u32 = if !use_pdb_big_page_size && (mmu_ctrl & 1) != 0 {
            16
        } else {
            17
        };
        let page_bytes = 1u64 << big_page_shift;
        // Each V1 PDE spans 1024 big-page PTEs: 64 MiB for 64 KiB pages, 128 MiB for 128 KiB pages.
        let pde_span: u64 = 1u64 << (big_page_shift + 10);
        let entries_per_pde = 1024usize;
        let max_pdes = MAX_BAR1_IDENTITY_BYTES / pde_span;
        let num_pdes = ((mapped + pde_span - 1) / pde_span).min(max_pdes) as usize;

        // Place BAR1 tables at vram_top - 1 MiB (well outside [0..256 MiB) framebuffer space).
        let base = (vram_bytes & !0x000f_ffff).saturating_sub(0x0010_0000);
        let inst_phys = base;
        let pdb_phys = base + 0x1000;
        let pt_base = base + 0x4000; // 16 KiB stride per PT (covers both 8K and 16K PTs)

        if pramin_zero_vram(pci, inst_phys, 0x2000).is_err() {
            return;
        }

        // Populate big-page PTs and PDEs using checked MMIO so any BAR0 fault aborts before bind.
        let Some(pramin) = crate::gpu::pramin_try_lock(pci) else {
            return;
        };
        let Ok(saved_win) = rd32_valid(pci, REG_PBUS_BAR0_WINDOW) else {
            return;
        };
        let mut cur_win = u32::MAX;
        let mut pt_ok = true;
        let mut pde_idx = 0usize;
        while pde_idx < num_pdes && pt_ok {
            let pt_phys = pt_base + (pde_idx as u64) * 0x4000;
            let mut e = 0usize;
            while e < entries_per_pde {
                let pa = (pde_idx as u64) * pde_span + (e as u64) * page_bytes;
                let pte = v1_pte_vidmem(pa, true);
                let addr = pt_phys + (e as u64) * 8;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    if wr32_checked(pci, REG_PBUS_BAR0_WINDOW, win).is_err()
                        || rd32_valid(pci, REG_PBUS_BAR0_WINDOW) != Ok(win)
                    {
                        pt_ok = false;
                        break;
                    }
                    cur_win = win;
                }
                let off = REG_PRAMIN_BASE + ((addr & 0xffff) as u32);
                if wr32_checked(pci, off, pte[0]).is_err()
                    || wr32_checked(pci, off + 4, pte[1]).is_err()
                {
                    pt_ok = false;
                    break;
                }
                e += 1;
            }
            if !pt_ok {
                break;
            }
            let pde = v1_pde_big_vidmem(pt_phys);
            let pde_addr = pdb_phys + (pde_idx as u64) * 8;
            let win = (pde_addr >> 16) as u32;
            if win != cur_win {
                if wr32_checked(pci, REG_PBUS_BAR0_WINDOW, win).is_err()
                    || rd32_valid(pci, REG_PBUS_BAR0_WINDOW) != Ok(win)
                {
                    pt_ok = false;
                    break;
                }
                cur_win = win;
            }
            let off = REG_PRAMIN_BASE + ((pde_addr & 0xffff) as u32);
            if wr32_checked(pci, off, pde[0]).is_err()
                || wr32_checked(pci, off + 4, pde[1]).is_err()
            {
                pt_ok = false;
                break;
            }
            pde_idx += 1;
        }
        let restore_ok = crate::gpu::pramin_verify_restore(
            pci,
            &mut (),
            saved_win,
            |(), w| wr32_checked(pci, REG_PBUS_BAR0_WINDOW, w).is_ok(),
            |()| rd32_valid(pci, REG_PBUS_BAR0_WINDOW).ok(),
        );
        drop(pramin);
        if !pt_ok || !restore_ok {
            return;
        }

        // Write V1 instance block (+0x200..+0x20c).
        let inst_words = v1_inst_block_words(pdb_phys, mapped);
        if pramin_write_words(pci, inst_phys + 0x200, &inst_words).is_err() {
            return;
        }

        // Flush posted PRAMIN writes (PTEs, PDEs, and instance block) to VRAM via
        // NV_UFLUSH_FB_FLUSH (0x70000) before binding BAR1 and invalidating the MMU TLB.
        let mut flushed = false;
        if wr32_checked(pci, 0x0007_0000, 1).is_ok() {
            let mut f_tries = 0u32;
            while f_tries < 1000 {
                if rd32_valid(pci, 0x0007_0000).is_ok_and(|v| (v & 1) == 0) {
                    flushed = true;
                    break;
                }
                delay_us(10);
                f_tries += 1;
            }
        }
        if !flushed {
            return;
        }

        // Bind BAR1 instance block and poll NV_PBUS_BIND_STATUS (rejecting u32::MAX / 0xbad...).
        if wr32_checked(pci, REG_PBUS_BAR1_BLOCK, bar1_block_bind_vidmem(inst_phys)).is_err() {
            return;
        }
        let mut bind_ok = false;
        let mut tries = 0u32;
        while tries < 1000 {
            if rd32_valid(pci, REG_PBUS_BIND_STATUS).is_ok_and(|st| (st & 0x3) == 0) {
                bind_ok = true;
                break;
            }
            delay_us(10);
            tries += 1;
        }
        if !bind_ok {
            if !unbind_maxwell_bar1_checked(pci) {
                rt.bar1_bound = true;
                rt.bar1_inst_phys = inst_phys;
                rt.bar1_pdb_phys = pdb_phys;
            }
            return;
        }

        // Flush Maxwell MMU TLB for BAR1 PDB: wait for `PRI_FIFO_SPACE` (`0x100c80[23:16] != 0`,
        // `_nv040645rm`) first, then require valid readback confirming `PRI_FIFO_EMPTY`.
        let mut space_ok = false;
        tries = 0;
        while tries < 1000 {
            if rd32_valid(pci, REG_PFB_PRI_MMU_CTRL)
                .is_ok_and(|st| (st & 0x00ff_0000) != 0)
            {
                space_ok = true;
                break;
            }
            delay_us(10);
            tries += 1;
        }
        let mut inv_ok = false;
        if space_ok
            && wr32_checked(
                pci,
                REG_PFB_PRI_MMU_INVALIDATE_PDB,
                mmu_invalidate_pdb_vidmem(pdb_phys),
            )
            .is_ok()
            && wr32_checked(pci, REG_PFB_PRI_MMU_INVALIDATE, MMU_INVALIDATE_BAR1).is_ok()
        {
            tries = 0;
            while tries < 1000 {
                if rd32_valid(pci, REG_PFB_PRI_MMU_CTRL)
                    .is_ok_and(|st| (st & MMU_CTRL_INVALIDATE_DONE) != 0)
                {
                    inv_ok = true;
                    break;
                }
                delay_us(10);
                tries += 1;
            }
        }
        if !inv_ok {
            if !unbind_maxwell_bar1_checked(pci) {
                rt.bar1_bound = true;
                rt.bar1_inst_phys = inst_phys;
                rt.bar1_pdb_phys = pdb_phys;
            }
            return;
        }

        rt.bar1_bound = true;
        rt.bar1_inst_phys = inst_phys;
        rt.bar1_pdb_phys = pdb_phys;
        *bar1_big_page_shift = big_page_shift;
        *bar1_identity_bytes = mapped;
    }
}

/// Computes a 16 MiB-aligned BAR1 virtual base inside the published Maxwell BAR1 identity
/// extent (`[0 .. bar1_identity_bytes)`) for PFIFO USERD (`240 MiB` on 256 MiB BAR1, `112 MiB`
/// on 128 MiB BAR1, etc.), ensuring `[va_base .. va_base + bytes)` stays within one V1 PDE
/// (`pde_span` = 64 MiB for 64 KiB big pages, 128 MiB for 128 KiB big pages) and leaves at
/// least `16 MiB` of 1:1 identity space below `va_base`.
#[inline]
fn maxwell_userd_bar1_va(bar1_identity_bytes: u64, bytes: u64, pde_span: u64) -> Option<u64> {
    const WINDOW_ALIGN: u64 = 0x0100_0000; // 16 MiB
    const MAX_WINDOW_BYTES: u64 = 0x0300_0000; // 48 MiB (fits within one 64 MiB V1 PDE on 256 MiB BAR1)
    if bytes == 0
        || bytes > MAX_WINDOW_BYTES
        || pde_span < WINDOW_ALIGN
        || bar1_identity_bytes < bytes.checked_add(WINDOW_ALIGN)?
    {
        return None;
    }
    let span = bytes.next_multiple_of(WINDOW_ALIGN);
    let va_base = bar1_identity_bytes.checked_sub(span)? & !(WINDOW_ALIGN - 1);
    let end_va = va_base.checked_add(bytes)?;
    if va_base < WINDOW_ALIGN || end_va > bar1_identity_bytes {
        return None;
    }
    if (va_base % pde_span).checked_add(bytes)? > pde_span {
        return None;
    }
    Some(va_base)
}

/// Remaps a contiguous `<= 48 MiB` slot at a 16 MiB-aligned top boundary of the active Maxwell BAR1
/// identity page tables (`setup_maxwell_bar1`) to `vram_phys`, verifies FB flush and BAR1 TLB
/// invalidation complete, and shrinks `bar1_identity_bytes` to `va_base` so user VRAM
/// allocations cannot alias the remapped window.
#[inline(never)]
pub(crate) fn map_maxwell_bar1_slice(
    gpu_id: u32,
    pci: *mut c_void,
    vram_phys: u64,
    bytes: u64,
) -> Result<u64, Option<u64>> {
    if pci.is_null() || bytes == 0 || bytes > 0x0300_0000 {
        return Err(None);
    }
    unsafe {
        let slot = slot_for_gpu_mut(gpu_id).ok_or(None)?;
        if !slot.rt.bar1_bound || slot.rt.bar1_pdb_phys == 0 {
            return Err(None);
        }
        let big_page_shift = if slot.bar1_big_page_shift == 16 { 16 } else { 17 };
        let page_bytes = 1u64 << big_page_shift;
        let pde_span: u64 = 1u64 << (big_page_shift + 10);
        let va_base =
            maxwell_userd_bar1_va(slot.bar1_identity_bytes, bytes, pde_span).ok_or(None)?;
        if (vram_phys & (page_bytes - 1)) != 0 || (bytes & (page_bytes - 1)) != 0 {
            return Err(None);
        }
        let pdb_phys = slot.rt.bar1_pdb_phys;
        let pt_base = pdb_phys + 0x3000;
        let pde_idx = va_base / pde_span;
        let first_entry = (va_base % pde_span) / page_bytes;
        let count = bytes / page_bytes;
        let pt_phys = pt_base + pde_idx * 0x4000;

        let Some(pramin) = crate::gpu::pramin_try_lock(pci) else {
            return Err(None);
        };
        let saved_win = rd32_valid(pci, REG_PBUS_BAR0_WINDOW).map_err(|_| None)?;
        let mut cur_win = u32::MAX;
        let mut wrote_any_pte = false;
        let mut write_ok = true;
        let mut i = 0u64;
        while i < count {
            let pa = vram_phys + i * page_bytes;
            let pte = v1_pte_vidmem(pa, true);
            let addr = pt_phys + (first_entry + i) * 8;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                if wr32_checked(pci, REG_PBUS_BAR0_WINDOW, win).is_err()
                    || rd32_valid(pci, REG_PBUS_BAR0_WINDOW) != Ok(win)
                {
                    write_ok = false;
                    break;
                }
                cur_win = win;
            }
            if !wrote_any_pte {
                // Shrink the static 1:1 BAR1 identity extent BEFORE mutating the first PTE
                // so partial publication can never expose `[va_base..)` as user VRAM.
                slot.bar1_identity_bytes = slot.bar1_identity_bytes.min(va_base);
                publish_slot_bar1(slot);
                wrote_any_pte = true;
            }
            let off = REG_PRAMIN_BASE + ((addr & 0xffff) as u32);
            if wr32_checked(pci, off, pte[0]).is_err()
                || wr32_checked(pci, off + 4, pte[1]).is_err()
            {
                write_ok = false;
                break;
            }
            i += 1;
        }
        let restore_ok = crate::gpu::pramin_verify_restore(
            pci,
            &mut (),
            saved_win,
            |(), w| wr32_checked(pci, REG_PBUS_BAR0_WINDOW, w).is_ok(),
            |()| rd32_valid(pci, REG_PBUS_BAR0_WINDOW).ok(),
        );
        drop(pramin);
        if !write_ok || !restore_ok {
            return Err(wrote_any_pte.then_some(va_base));
        }

        // Flush FB and verify completion before invalidating BAR1 PDB TLB.
        wr32_checked(pci, 0x0007_0000, 1).map_err(|_| Some(va_base))?;
        let mut flushed = false;
        for _ in 0..10_000 {
            if (rd32_valid(pci, 0x0007_0000).map_err(|_| Some(va_base))? & 1) == 0 {
                flushed = true;
                break;
            }
        }
        if !flushed {
            return Err(Some(va_base));
        }
        // Wait for `PRI_FIFO_SPACE` (`_nv040645rm`) before invalidating BAR1 PDB TLB.
        let mut space_ok = false;
        for _ in 0..10_000 {
            if (rd32_valid(pci, REG_PFB_PRI_MMU_CTRL).map_err(|_| Some(va_base))? & 0x00ff_0000) != 0 {
                space_ok = true;
                break;
            }
        }
        if !space_ok {
            return Err(Some(va_base));
        }
        wr32_checked(
            pci,
            REG_PFB_PRI_MMU_INVALIDATE_PDB,
            mmu_invalidate_pdb_vidmem(pdb_phys),
        )
        .map_err(|_| Some(va_base))?;
        wr32_checked(pci, REG_PFB_PRI_MMU_INVALIDATE, MMU_INVALIDATE_BAR1)
            .map_err(|_| Some(va_base))?;
        let mut inv_done = false;
        for _ in 0..10_000 {
            if (rd32_valid(pci, REG_PFB_PRI_MMU_CTRL).map_err(|_| Some(va_base))?
                & MMU_CTRL_INVALIDATE_DONE)
                != 0
            {
                inv_done = true;
                break;
            }
        }
        if !inv_done {
            return Err(Some(va_base));
        }
        Ok(va_base)
    }
}

/// Remaps `[va_base .. va_base + bytes)` at the top 16 MiB slot of the active Maxwell BAR1
/// identity page tables (`setup_maxwell_bar1`) to `userd_vram_phys`.
#[inline(never)]
pub(crate) fn map_maxwell_bar1_userd(
    gpu_id: u32,
    pci: *mut c_void,
    userd_vram_phys: u64,
    bytes: u64,
) -> Result<u64, Option<u64>> {
    if bytes > 0x0040_0000 {
        return Err(None);
    }
    map_maxwell_bar1_slice(gpu_id, pci, userd_vram_phys, bytes)
}

/// Clears any pending EVO channel exception via `NV_PDISP_EXCEPT(chn)` (`0x6101f0 + chn*0xc`):
/// `_nv023653rm` writes `RESTART_TRIGGER (0x8000_0000) | RESTART_MODE_SKIP (1 << 28)`.
#[inline(never)]
unsafe fn clear_channel_exception(pci: *mut c_void, chn_num: u32) {
    unsafe {
        if chn_num > 16 {
            return;
        }
        let exc_reg = 0x6101f0 + chn_num * 0x0c;
        let intr_bit = 1u32 << chn_num;
        wr32(pci, 0x61009c, intr_bit);
        wr32(pci, exc_reg, 0x9000_0000);
        let mut tries = 0u32;
        while tries < 200 {
            if (rd32(pci, exc_reg) & 0x8000_0000) == 0 {
                break;
            }
            delay_us(10);
            tries += 1;
        }
        wr32(pci, 0x61009c, intr_bit);
    }
}

/// Quiesces an EVO display channel to `DEALLOC (0)` using `_nv022668rm` TRASH_AND_ABORT bits
/// while clearing any stalled Supervisor (`0x6101d0`) or Exception (`0x6101f0`) halts.
/// Quiesces an EVO channel to `DEALLOC` (0) using `TRASH_AND_ABORT` and returns `true` only
/// when hardware status is verified back in `DEALLOC`/idle via checked BAR0 readback.
#[inline(never)]
unsafe fn quiesce_channel(
    pci: *mut c_void,
    chnctl_reg: u32,
    chn_num: u32,
    is_core: bool,
    is_dma: bool,
) -> bool {
    unsafe {
        if !is_dma {
            if wr32_checked(pci, chnctl_reg, 0).is_err() {
                return false;
            }
            // EVO v02_05 PIO Cursor (`0x610560..0x610590`) reads `0x0000_0084` in DEALLOC/reset
            // state (bits 7 & 2 stay set by hardware default); confirm `STATE[17:16] == DEALLOC (0)`
            // and `ALLOCATION[0] == 0`.
            let mut tries = 0u32;
            while tries < 200 {
                if rd32_valid(pci, chnctl_reg).is_ok_and(|v| (v & 0x0003_0001) == 0) {
                    return true;
                }
                delay_us(10);
                tries += 1;
            }
            return false;
        }
        let Ok(cur) = rd32_checked(pci, chnctl_reg) else {
            return false;
        };
        if cur != u32::MAX && (cur & 0x001f_0003) == 0 {
            return true;
        }
        // Clear any stuck exception or halted supervisor first so hardware can advance into shutdown.
        clear_channel_exception(pci, chn_num);
        resume_supervisor(pci);
        // `_nv022668rm`: Core uses 0x4b00 (TRASH_AND_ABORT | IGNORE_PI | IGNORE_FLIPLOCK | IGNORE_INTERLOCK),
        // Base/Overlay uses 0x4f00. Apply TRASH_AND_ABORT first while keeping ALLOC/CONNECT so an active
        // or halted channel drains to IDLE/EMPTY, then clear ALLOC/CONNECT to reach DEALLOC (0).
        let trash = if is_core { 0x0000_4b00 } else { 0x0000_4f00 };
        if ((cur >> 16) & 0x1f) != 0 {
            wr32(pci, chnctl_reg, trash | 0x3);
            let mut drain = 0u32;
            while drain < 400 {
                let sv = rd32(pci, REG_PDISP_DSI_RM_INTR_SV);
                if (sv & 0x7) != 0 {
                    wr32(pci, REG_PDISP_DSI_RM_INTR_SV, sv & 0x7);
                    resume_supervisor(pci);
                }
                if (rd32(pci, 0x61009c) & (1u32 << chn_num)) != 0 {
                    clear_channel_exception(pci, chn_num);
                }
                if let Ok(v) = rd32_checked(pci, chnctl_reg) {
                    let st = (v >> 16) & 0x1f;
                    if st == 0 || st == 0x0a || st == 0x0b || st == 0x0c {
                        break;
                    }
                }
                delay_us(50);
                drain += 1;
            }
        }
        if wr32_checked(pci, chnctl_reg, trash).is_err() {
            return false;
        }
        let mut dealloc_ok = false;
        let mut tries = 0u32;
        while tries < 2000 {
            let sv = rd32(pci, REG_PDISP_DSI_RM_INTR_SV);
            if (sv & 0x7) != 0 {
                wr32(pci, REG_PDISP_DSI_RM_INTR_SV, sv & 0x7);
                resume_supervisor(pci);
            } else if tries == 20 || tries == 100 || tries == 400 {
                // Unstick a supervisor halt whose status bit in 0x6100ac was already cleared.
                let mut h = 0u32;
                while h < 4 {
                    wr32(pci, REG_PDISP_DSI_SUPERVISOR_HEAD0 + h * 0x800, 0);
                    h += 1;
                }
                wr32(
                    pci,
                    REG_PDISP_DSI_SUPERVISOR_MAIN,
                    if tries >= 400 { 0x9000_0000 } else { 0x8000_0000 },
                );
                clear_channel_exception(pci, chn_num);
            }
            if (rd32(pci, 0x61009c) & (1u32 << chn_num)) != 0 {
                clear_channel_exception(pci, chn_num);
            }
            if rd32_valid(pci, chnctl_reg)
                .is_ok_and(|v| ((v >> 16) & 0x1f) == 0 && (v & 0x3) == 0)
            {
                dealloc_ok = true;
                break;
            }
            delay_us(50);
            tries += 1;
        }
        if !dealloc_ok || wr32_checked(pci, chnctl_reg, 0).is_err() {
            return false;
        }
        rd32_valid(pci, chnctl_reg)
            .is_ok_and(|v| ((v >> 16) & 0x1f) == 0 && (v & 0x3) == 0)
    }
}

/// Initializes EVO v02_05 Display Instance Memory (32 KiB, 64 KiB aligned) in top of VRAM.
#[inline(never)]
unsafe fn init_evo_pdisp(pci: *mut c_void, rt: &mut EvoRuntimeState, vram_bytes: u64) {
    unsafe {
        if vram_bytes < 0x2000_0000 {
            return;
        }
        // Quiesce all leftover Base, Cursor, and Core channels to DEALLOC (0).
        if !quiesce_all_evo_channels(pci) {
            // One or more channels remained wedged (e.g., from a prior aborted modeset):
            // preserve VBIOS SOR0 sequencer microcode & VPLL/SOR pad config, pulse
            // NV_PMC_ENABLE.PDISP (bit 30), restore sequencer/pad registers, and re-verify
            // all EVO channels are quiesced before touching Display Instance Memory.
            let Ok(saved_vpll_cfg2) = rd32_valid(pci, 0x61414c) else {
                return;
            };
            let Ok(saved_seq_ctl) = rd32_valid(pci, 0x61c030) else {
                return;
            };
            let Ok(saved_pll0) = rd32_valid(pci, REG_PDISP_SOR0_PLL0) else {
                return;
            };
            let Ok(saved_pll1) = rd32_valid(pci, REG_PDISP_SOR0_PLL1) else {
                return;
            };
            let Ok(saved_pll2) = rd32_valid(pci, REG_PDISP_SOR0_PLL2) else {
                return;
            };
            let Ok(saved_pll3) = rd32_valid(pci, REG_PDISP_SOR0_PLL3) else {
                return;
            };
            let Ok(saved_lane_seq) = rd32_valid(pci, REG_PDISP_SOR0_LANE_SEQ_CTL) else {
                return;
            };
            let mut seq_inst = [0u32; 16];
            let mut k = 0usize;
            while k < 16 {
                let Ok(word) = rd32_valid(pci, 0x61c040 + (k as u32) * 4) else {
                    return;
                };
                seq_inst[k] = word;
                k += 1;
            }
            let Ok(pmc) = rd32_valid(pci, 0x200) else {
                return;
            };
            if wr32_checked(pci, 0x200, pmc & !0x4000_0000).is_err()
                || rd32_valid(pci, 0x200).is_err()
            {
                return;
            }
            delay_us(100);
            if wr32_checked(pci, 0x200, pmc | 0x4000_0000).is_err()
                || rd32_valid(pci, 0x200).is_err()
            {
                return;
            }
            delay_us(500);
            k = 0;
            while k < 16 {
                if wr32_checked(pci, 0x61c040 + (k as u32) * 4, seq_inst[k]).is_err() {
                    return;
                }
                k += 1;
            }
            if wr32_checked(pci, 0x61c030, saved_seq_ctl & !0x8000_0000).is_err()
                || wr32_checked(pci, 0x61414c, saved_vpll_cfg2).is_err()
                || wr32_checked(pci, REG_PDISP_SOR0_PLL0, saved_pll0).is_err()
                || wr32_checked(pci, REG_PDISP_SOR0_PLL1, saved_pll1).is_err()
                || wr32_checked(pci, REG_PDISP_SOR0_PLL2, saved_pll2).is_err()
                || wr32_checked(pci, REG_PDISP_SOR0_PLL3, saved_pll3).is_err()
                || wr32_checked(
                    pci,
                    REG_PDISP_SOR0_LANE_SEQ_CTL,
                    saved_lane_seq & !0x8000_0000,
                )
                .is_err()
            {
                return;
            }
            if !quiesce_all_evo_channels(pci) {
                return;
            }
        }

        // Program EVO class register `NV_PDISP_CLASS` (`0x61000c`, `_nv024775rm`) from
        // `NV_PDISP_CLASSES(0)` (`0x610000`, e.g. `0x9570` on GM200) and clear VBIOS bit
        // `0x610488[0]` (`_nv022694rm`) so freshly reset PDISP channels initialize cleanly.
        let Ok(classes0) = rd32_valid(pci, 0x610000) else {
            return;
        };
        let class_id = classes0 & 0xffff;
        if class_id != 0 {
            let Ok(cur_cls) = rd32_valid(pci, 0x61000c) else {
                return;
            };
            if (cur_cls & 0xffff) != class_id || (cur_cls & 0x0100_0000) != 0 {
                let mut cls_ready = false;
                let mut tries = 0u32;
                while tries < 1000 {
                    let Ok(v) = rd32_valid(pci, 0x61000c) else {
                        return;
                    };
                    if (v & 0x8000_0000) != 0 {
                        cls_ready = true;
                        break;
                    }
                    delay_us(10);
                    tries += 1;
                }
                if !cls_ready {
                    return;
                }
                if wr32_checked(
                    pci,
                    0x61000c,
                    (cur_cls & 0xbeff_0000) | class_id | 0x4000_0000,
                )
                .is_err()
                {
                    return;
                }
                let mut trig_done = false;
                tries = 0;
                while tries < 1000 {
                    let Ok(v) = rd32_valid(pci, 0x61000c) else {
                        return;
                    };
                    if (v & 0x4000_0000) == 0 {
                        trig_done = true;
                        break;
                    }
                    delay_us(10);
                    tries += 1;
                }
                if !trig_done {
                    return;
                }
            }
        }
        let Ok(mut vbios_ctl) = rd32_valid(pci, 0x610488) else {
            return;
        };
        if (vbios_ctl & 1) != 0 {
            let mut tries = 0u32;
            while (vbios_ctl & 1) != 0 && tries < 1000 {
                if wr32_checked(pci, 0x610488, vbios_ctl & !1).is_err() {
                    return;
                }
                delay_us(10);
                let Ok(next_ctl) = rd32_valid(pci, 0x610488) else {
                    return;
                };
                vbios_ctl = next_ctl;
                tries += 1;
            }
            // Match `_nv022694rm` (void): a sticky `0x610488[0]` on UEFI/VBIOS handoff is
            // non-fatal and must not abort PDISP initialization.
        }

        // Populate EVO DSI software capability registers (`0x6101a0` SYS_CAP: bits `[3:0]` heads,
        // bits `[11:8]` SORs; `0x6101b4..bc` HEAD_CAP from HW `0x616104..0c`; and `0x6301c4`
        // SOR_CAP per `_nv035466rm` / `_nv057085rm`) if cleared (e.g., after a PDISP reset) or
        // if an earlier rebuild did not finish all required writes.
        let Ok(cur_sys_cap) = rd32_valid(pci, 0x6101a0) else {
            return;
        };
        let mut all_sor_caps_ok = true;
        let mut sc_i = 0u32;
        while sc_i < 4 {
            let Ok(cur_sc) = rd32_valid(pci, 0x6301c4 + sc_i * 0x800) else {
                return;
            };
            if (cur_sc & 0x0300_2b00) != 0x0300_2b00 {
                all_sor_caps_ok = false;
            }
            sc_i += 1;
        }
        if (cur_sys_cap & 0x0000_0101) != 0x0000_0101
            || !all_sor_caps_ok
            || rt.caps_rebuild_pending
        {
            rt.caps_rebuild_pending = true;
            let sys_cap = cur_sys_cap | 0x0000_0f0f;
            let mut h = 0u32;
            while h < 4 {
                let hb = h * 0x800;
                let mut r = 0u32;
                while r < 3 {
                    let Ok(hw_cap) = rd32_valid(pci, 0x616104 + hb + r * 4) else {
                        return;
                    };
                    let sw_cap = if hw_cap != 0 {
                        ((hw_cap & 0x7fff) << 16) | ((hw_cap >> 16) & 0x7fff)
                    } else {
                        0x1000_1000
                    };
                    if wr32_checked(pci, 0x6101b4 + hb + r * 4, sw_cap).is_err() {
                        return;
                    }
                    r += 1;
                }
                h += 1;
            }
            let mut s = 0u32;
            while s < 4 {
                let sor_cap_reg = 0x6301c4 + s * 0x800;
                let Ok(cur_sc) = rd32_valid(pci, sor_cap_reg) else {
                    return;
                };
                if wr32_checked(pci, sor_cap_reg, cur_sc | 0x0300_2b00).is_err() {
                    return;
                }
                s += 1;
            }
            if wr32_checked(pci, 0x6101a0, sys_cap).is_err() {
                return;
            }
            rt.caps_rebuild_pending = false;
        }

        let instmem_phys = (vram_bytes & !0x000f_ffff).saturating_sub(0x0018_0000);
        if pramin_zero_vram(pci, instmem_phys, EVO_INSTMEM_BYTES).is_err() {
            return;
        }

        let inst_val = evo_inst_mem0_reg(instmem_phys, EvoAperture::VidMem);
        if wr32_checked(pci, REG_PDISP_DSI_INST_MEM0, inst_val).is_err() {
            return;
        }
        let Ok(inst_readback) = rd32_checked(pci, REG_PDISP_DSI_INST_MEM0) else {
            return;
        };
        if inst_readback == u32::MAX || inst_readback != inst_val {
            return;
        }

        // Clear any pending awaken/exception/supervisor interrupts and enable SV1/SV2/SV3 + awaken.
        if wr32_checked(pci, 0x61008c, 0x0001_ffff).is_err()
            || wr32_checked(pci, 0x61009c, 0x0001_ffff).is_err()
            || wr32_checked(pci, REG_PDISP_DSI_RM_INTR_SV, 0x0000_0307).is_err()
            || wr32_checked(pci, REG_PDISP_DSI_RM_INTR_EN0_SV, 0x0000_0307).is_err()
            || wr32_checked(pci, REG_PDISP_DSI_RM_INTR_EN0_AWAKEN, 0x0001_ffff).is_err()
        {
            return;
        }

        rt.instmem_phys = instmem_phys;
    }
}

#[inline(always)]
fn family_from_boot0(boot0: u32) -> ArchFamily {
    match (boot0 >> 20) & 0x1ff {
        0x110..=0x11f => ArchFamily::Maxwell1,
        0x120..=0x12f => ArchFamily::Maxwell2,
        0x130..=0x13f => ArchFamily::Pascal,
        0x140..=0x14f => ArchFamily::Volta,
        _ => ArchFamily::Maxwell2,
    }
}

/// Unbinds Maxwell BAR1 block (`0x1704`) and verifies `NV_PBUS_BIND_STATUS[1:0] == 0`.
#[inline(never)]
unsafe fn unbind_maxwell_bar1_checked(pci: *mut c_void) -> bool {
    unsafe {
        let Ok(cur) = rd32_valid(pci, REG_PBUS_BAR1_BLOCK) else {
            return false;
        };
        if wr32_checked(pci, REG_PBUS_BAR1_BLOCK, bar1_block_unbind(cur)).is_err() {
            return false;
        }
        let mut tries = 0u32;
        while tries < 1000 {
            let Ok(st) = rd32_valid(pci, REG_PBUS_BIND_STATUS) else {
                return false;
            };
            if (st & 3) == 0 {
                return true;
            }
            delay_us(10);
            tries += 1;
        }
        false
    }
}

#[inline(never)]
unsafe fn clear_evo_disp_objects(gpu_id: u32) {
    unsafe {
        let objs = ptr::addr_of_mut!(EVO_DISP_OBJS) as *mut EvoDispObj;
        let mut o = 0usize;
        while o < MAX_EVO_DISP_OBJS {
            if (*objs.add(o)).in_use && (*objs.add(o)).gpu_id == gpu_id {
                *objs.add(o) = EvoDispObj::empty();
            }
            o += 1;
        }
    }
}

#[inline(never)]
unsafe fn quiesce_all_evo_channels(pci: *mut c_void) -> bool {
    unsafe {
        let mut all_quiesced = true;
        let mut h = 0u32;
        while h < 4 {
            if !quiesce_channel(pci, REG_PDISP_CHNCTL_BASE0 + h * 0x10, 1 + h, false, true) {
                all_quiesced = false;
            }
            if !quiesce_channel(pci, REG_PDISP_CHNCTL_CURS0 + h * 0x10, 0x11 + h, false, false) {
                all_quiesced = false;
            }
            h += 1;
        }
        if !quiesce_channel(pci, REG_PDISP_CHNCTL_CORE, 0, true, true) {
            all_quiesced = false;
        }
        all_quiesced
    }
}

#[inline(never)]
unsafe fn unregister_slot(slot: &mut EvoGpuSlot, gpu_id: u32) {
    unsafe {
        let pci = slot.pci;
        // Withdraw the advertised BAR1 identity extent immediately on teardown entry so
        // `bar1_identity_window` returns `Some(0)` while channel quiesce or BAR1 unbind
        // remains quarantined (preserving `rt.bar1_bound` for teardown retries).
        slot.bar1_identity_bytes = 0;
        publish_slot_bar1(slot);
        let needs_channel_quiesce =
            slot.rt.active || slot.rt.has_any_channel() || slot.quiesce_pending;
        let needs_hw_quiesce = needs_channel_quiesce || slot.rt.bar1_bound;
        if needs_hw_quiesce && pci.is_null() {
            // A prior unregister already released the removed PCI lease while retaining
            // channel/BAR1 quarantine on `owner_gpu_id`; do not discard that quarantine on
            // a subsequent unregister call (e.g. `deactivate_runtime` after modeset unregister).
            slot.rt.active = false;
            publish_slot_bar1(slot);
            return;
        }
        let mut all_quiesced = true;
        if needs_hw_quiesce && !pci.is_null() {
            if nv_rs_pci_is_removed(pci) {
                if needs_channel_quiesce {
                    slot.quiesce_pending = true;
                }
                all_quiesced = false;
            } else {
                if needs_channel_quiesce {
                    if quiesce_all_evo_channels(pci) {
                        slot.quiesce_pending = false;
                    } else {
                        slot.quiesce_pending = true;
                        all_quiesced = false;
                    }
                }
                if all_quiesced && slot.rt.bar1_bound {
                    slot.bar1_identity_bytes = 0;
                    if !unbind_maxwell_bar1_checked(pci) {
                        all_quiesced = false;
                    }
                }
            }
            if all_quiesced {
                slot.quiesce_pending = false;
                slot.rt.reset();
            } else {
                // Keep unconfirmed channel / BAR1 ownership quarantined so teardown can retry
                // without releasing hardware state. Once PCI removal marks the adapter removed,
                // release the dead PCI lease so BAR0 is freed before the next probe while
                // keeping channel/BAR1 quarantine attached to `owner_gpu_id`.
                slot.rt.active = false;
                publish_slot_bar1(slot);
                if nv_rs_pci_is_removed(pci) {
                    slot.pci = ptr::null_mut();
                    nv_rs_pci_put(pci);
                }
                return;
            }
        }
        clear_evo_disp_objects(gpu_id);
        if slot.topo.initialized && slot.topo.gpu_id == gpu_id {
            slot.topo.reset();
        }
        slot.rt.reset();
        slot.owner_gpu_id = None;
        slot.bar1_attempted = false;
        slot.bar1_identity_bytes = 0;
        slot.quiesce_pending = false;
        slot.pci = ptr::null_mut();
        publish_slot_bar1(slot);
        if !pci.is_null() {
            nv_rs_pci_put(pci);
        }
    }
}

/// Retries teardown of any retained EVO PCI lease for `gpu_id` during PCI removal DMA
/// retirement (`nv_rs_gpu_pm_retry_dma_leases`). Returns `true` when no PCI lease remains held.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`.
#[inline(never)]
pub(crate) unsafe fn retry_retained_pci_lease(gpu_id: u32) -> bool {
    unsafe {
        let Some(slot) = slot_for_gpu_mut(gpu_id) else {
            return true;
        };
        if slot.pci.is_null() || (slot.rt.active && !nv_rs_pci_is_removed(slot.pci)) {
            return true;
        }
        unregister_slot(slot, gpu_id);
        slot.pci.is_null()
    }
}

/// Initializes pre-GSP VBIOS DCB 4.x display topology, Maxwell BAR1 identity mapping, and EVO
/// v02_05 Display Instance Memory when display hardware is not fused off.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`, and `pci` is a live mapped PCI device token for `gpu_id`.
#[inline(never)]
pub(crate) unsafe fn configure_pre_gsp_display(
    gpu_id: u32,
    pci: *mut c_void,
    boot0: u32,
    opt_display_fuse: u32,
    vram_bytes: u64,
    bar1_size: u64,
) {
    unsafe {
        let display_disabled = (opt_display_fuse & 1) != 0;
        if pci.is_null() {
            return;
        }
        let arch = (boot0 >> 20) & 0x1ff;
        // Only activate pre-GSP EVO display on Maxwell1/Maxwell2 (`0x110..=0x12f`), where
        // GMMU V1 BAR1 and EVO v02_04/v02_05 Core channels are supported; never publish
        // physical EVO connectors on Pascal/Volta (`0x130..=0x14f`) without an active runtime.
        // Headless GM200 (`0x120` with display fused off, e.g. Tesla M40) still runs
        // `setup_maxwell_bar1()` only (no DCB/PDISP) so CUDA USERD BAR1 works.
        if !(0x110..=0x12f).contains(&arch) || (display_disabled && arch != 0x120) {
            return;
        }
        let is_gm20x = (0x120..=0x12f).contains(&arch);
        let family = family_from_boot0(boot0);
        let boot42_arch = (arch & 0x1f0) >> 4;
        let boot42_impl = arch & 0xf;
        let prof = DisplayProfile::for_chip(family, boot42_arch, boot42_impl);
        let Some(slot) = alloc_slot_for_gpu_mut(gpu_id) else {
            return;
        };
        // Capture an incomplete PDISP capability rebuild flag before the retained-state
        // cleanup block below can reset `slot.rt`.
        let prev_caps_pending =
            slot.owner_gpu_id == Some(gpu_id) && slot.rt.caps_rebuild_pending;
        // If this slot holds retained teardown state from an earlier bind, retire any
        // removed old PCI lease without issuing MMIO through it, and quiesce channels
        // through the live PCI token before reconfiguring. Use `unregister_slot(slot, ...)`
        // so we never create an aliasing `&mut EvoGpuSlot`.
        if slot.owner_gpu_id == Some(gpu_id) {
            let old_pci = slot.pci;
            if !old_pci.is_null() && old_pci != pci {
                if nv_rs_pci_is_removed(old_pci) {
                    slot.pci = ptr::null_mut();
                    nv_rs_pci_put(old_pci);
                } else {
                    unregister_slot(slot, gpu_id);
                    if slot.owner_gpu_id.is_some() {
                        return;
                    }
                }
            } else if !old_pci.is_null()
                && (slot.rt.active
                    || slot.topo.initialized
                    || slot.rt.has_any_channel()
                    || slot.quiesce_pending
                    || slot.rt.bar1_bound)
            {
                unregister_slot(slot, gpu_id);
                if slot.owner_gpu_id.is_some() {
                    return;
                }
            }
            if slot.owner_gpu_id == Some(gpu_id) && slot.pci.is_null() {
                let mut ok_quiesce = true;
                if slot.rt.has_any_channel() || slot.quiesce_pending {
                    if quiesce_all_evo_channels(pci) {
                        slot.quiesce_pending = false;
                    } else {
                        slot.quiesce_pending = true;
                        ok_quiesce = false;
                    }
                }
                if ok_quiesce && slot.rt.bar1_bound {
                    slot.bar1_identity_bytes = 0;
                    publish_slot_bar1(slot);
                    if !unbind_maxwell_bar1_checked(pci) {
                        ok_quiesce = false;
                    }
                }
                if !ok_quiesce {
                    return;
                }
                clear_evo_disp_objects(gpu_id);
                slot.topo.reset();
                slot.rt.reset();
                slot.owner_gpu_id = None;
                slot.bar1_attempted = false;
                slot.bar1_identity_bytes = 0;
                slot.quiesce_pending = false;
                publish_slot_bar1(slot);
            }
        }
        // Reuse the existing owned PCI lease on same-token resume rather than leaking a
        // second reference count increment on `pci`.
        if slot.pci != pci {
            if !nv_rs_pci_get(pci) {
                return;
            }
            slot.pci = pci;
        }
        slot.topo.reset();
        slot.rt.reset();
        slot.rt.caps_rebuild_pending = prev_caps_pending;
        slot.owner_gpu_id = Some(gpu_id);
        slot.bar1_attempted = false;
        slot.bar1_identity_bytes = 0;
        publish_slot_bar1(slot);
        if display_disabled {
            setup_maxwell_bar1(
                pci,
                &mut slot.rt,
                &mut slot.bar1_attempted,
                &mut slot.bar1_identity_bytes,
                &mut slot.bar1_big_page_shift,
                vram_bytes,
                bar1_size,
                is_gm20x,
            );
        } else if read_prom_dcb_board_info_into(&mut slot.topo.board, |addr| {
            let mut val = 0u32;
            let _ = nv_rs_pci_read32(pci, addr, &mut val);
            val
        }) {
            slot.topo.finalize_init(gpu_id, family, u32::from(prof.max_heads));
            // Maxwell1/Maxwell2 (0x110..=0x12f) use GMMU V1 BAR1 + EVO v02_04/v02_05 PDISP.
            setup_maxwell_bar1(
                pci,
                &mut slot.rt,
                &mut slot.bar1_attempted,
                &mut slot.bar1_identity_bytes,
                &mut slot.bar1_big_page_shift,
                vram_bytes,
                bar1_size,
                is_gm20x,
            );
            if slot.bar1_identity_bytes != 0 || !slot.rt.bar1_bound {
                init_evo_pdisp(pci, &mut slot.rt, vram_bytes);
            }
            if slot.rt.instmem_phys != 0 {
                slot.rt.active = true;
                slot.rt.gpu_id = gpu_id;
            } else {
                // Do not publish physical EVO connectors if EVO PDISP / Core channel runtime
                // could not be activated.
                slot.topo.reset();
                if slot.rt.bar1_bound {
                    // Stop advertising BAR1 before starting unbind; if unbind cannot be
                    // confirmed, retain `bar1_bound` and `owner_gpu_id` for unregister retry.
                    slot.bar1_identity_bytes = 0;
                    publish_slot_bar1(slot);
                    if unbind_maxwell_bar1_checked(pci) {
                        slot.rt.bar1_bound = false;
                        slot.rt.bar1_inst_phys = 0;
                        slot.rt.bar1_pdb_phys = 0;
                    }
                }
            }
        }
        // Keep the slot + PCI lease if active EVO runtime or unconfirmed BAR1 teardown remains.
        // If BAR1 bind was attempted and then cleanly unbound on PDISP init failure, release the
        // PCI lease but keep `owner_gpu_id` and `bar1_attempted` so `bar1_identity_window()`
        // continues publishing `Some(0)` (never advertising raw unmapped PCI BAR1 as mappable).
        if !(slot.rt.active || slot.rt.bar1_bound) {
            let keep_caps_pending = slot.rt.caps_rebuild_pending;
            let keep_bar1_attempted = slot.bar1_attempted;
            slot.topo.reset();
            slot.rt.reset();
            slot.rt.caps_rebuild_pending = keep_caps_pending;
            slot.owner_gpu_id = if keep_caps_pending || keep_bar1_attempted {
                Some(gpu_id)
            } else {
                None
            };
            slot.bar1_attempted = keep_bar1_attempted;
            slot.bar1_identity_bytes = 0;
            slot.pci = ptr::null_mut();
            publish_slot_bar1(slot);
            nv_rs_pci_put(pci);
        } else {
            publish_slot_bar1(slot);
        }
    }
}

/// Clears pre-GSP display state and tears down EVO channels & BAR1 binding on unload.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`.
#[inline(never)]
pub(crate) unsafe fn unregister_pre_gsp_display(gpu_id: u32) {
    unsafe {
        let Some(slot) = slot_for_gpu_mut(gpu_id) else {
            clear_evo_disp_objects(gpu_id);
            return;
        };
        unregister_slot(slot, gpu_id);
    }
}

/// Returns `Some(mapped_bytes)` when EVO runtime attempted Maxwell BAR1 binding for `gpu_id`
/// (`Some(0)` if BAR1 bind/invalidate failed), or `None` for non-EVO GPUs.
/// Reads the atomic seqlock mirror so callers under `nv_rs_rmapi_lock` cannot race with
/// `nv_rs_rm_api_lock` writers.
#[inline]
pub(crate) unsafe fn bar1_identity_window(gpu_id: u32) -> Option<u64> {
    let sb = read_published_bar1(gpu_id)?;
    if (sb & BAR1_PUB_ATTEMPTED) != 0 {
        Some(if (sb & BAR1_PUB_BOUND) != 0 {
            sb & BAR1_PUB_BYTES_MASK
        } else {
            0
        })
    } else {
        None
    }
}

/// Returns the 1:1 Maxwell BAR1 identity window extent (bytes from VRAM 0) bound by EVO runtime.
/// Reads the atomic seqlock mirror so callers under `nv_rs_rmapi_lock` cannot race with
/// `nv_rs_rm_api_lock` writers.
#[inline]
pub(crate) unsafe fn bar1_identity_bytes(gpu_id: u32) -> u64 {
    match read_published_bar1(gpu_id) {
        Some(sb) if (sb & BAR1_PUB_ACTIVE_BOUND) != 0 => sb & BAR1_PUB_BYTES_MASK,
        _ => 0,
    }
}

/// Returns true if `gpu_id` has an active EVO pre-GSP topology or hardware runtime slot.
#[inline]
pub(crate) unsafe fn has_gpu(gpu_id: u32) -> bool {
    unsafe {
        slot_for_gpu_mut(gpu_id)
            .is_some_and(|s| (s.topo.initialized || s.rt.active) && !s.pci.is_null())
    }
}

/// Returns true if the EVO slot for `gpu_id` still retains an unconfirmed Maxwell BAR1
/// binding that failed to unbind during teardown.
#[inline(never)]
#[cfg_attr(any(test, nv_rs_edu_guest), allow(dead_code))]
pub(crate) unsafe fn has_retained_bar1_binding(gpu_id: u32) -> bool {
    unsafe { slot_for_gpu_mut(gpu_id).is_some_and(|s| s.rt.bar1_bound) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegisterDispObject {
    Inserted,
    Existing,
    Full,
}

/// Records ownership of a newly allocated EVO display RM object (`DispCommon`, `Disp`, or
/// display channel) so subsequent `Control`/`Alloc`/`Free` ops resolve the exact target `gpu_id`.
/// Never overwrites an existing `(h_client, h_object)` entry, returning `Existing` instead so a
/// duplicate allocation cannot clobber or unregister the original object's route.
#[inline(never)]
pub(crate) unsafe fn register_disp_object(
    h_client: u32,
    h_object: u32,
    gpu_id: u32,
) -> RegisterDispObject {
    unsafe {
        let objs = ptr::addr_of_mut!(EVO_DISP_OBJS) as *mut EvoDispObj;
        let mut free_idx = None;
        let mut i = 0usize;
        while i < MAX_EVO_DISP_OBJS {
            let e = &mut *objs.add(i);
            if e.in_use && e.h_client == h_client && e.h_object == h_object {
                return RegisterDispObject::Existing;
            }
            if !e.in_use && free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }
        if let Some(idx) = free_idx {
            *objs.add(idx) = EvoDispObj {
                in_use: true,
                h_client,
                h_object,
                gpu_id,
            };
            RegisterDispObject::Inserted
        } else {
            RegisterDispObject::Full
        }
    }
}

/// Resolves the `gpu_id` owning `(h_client, h_object)` in the EVO display object table.
#[inline(never)]
pub(crate) unsafe fn gpu_for_disp_object(h_client: u32, h_object: u32) -> Option<u32> {
    unsafe {
        let objs = ptr::addr_of!(EVO_DISP_OBJS) as *const EvoDispObj;
        let mut i = 0usize;
        while i < MAX_EVO_DISP_OBJS {
            let e = &*objs.add(i);
            if e.in_use && e.h_client == h_client && e.h_object == h_object {
                return Some(e.gpu_id);
            }
            i += 1;
        }
        None
    }
}

/// Removes a single `(h_client, h_object)` record from `EVO_DISP_OBJS`, returning true if present.
#[inline(never)]
pub(crate) unsafe fn unregister_disp_object(h_client: u32, h_object: u32) -> bool {
    unsafe {
        let objs = ptr::addr_of_mut!(EVO_DISP_OBJS) as *mut EvoDispObj;
        let mut removed = false;
        let mut i = 0usize;
        while i < MAX_EVO_DISP_OBJS {
            let e = &mut *objs.add(i);
            if e.in_use && e.h_client == h_client && e.h_object == h_object {
                *e = EvoDispObj::empty();
                removed = true;
            }
            i += 1;
        }
        removed
    }
}
/// Registers an EVO VRAM or sysmem handle. Returns `Some((status, prev_entry))` when handled
/// by an active EVO slot (`prev_entry` is `None` for a fresh insert and `Some(old)` for an
/// in-place update), or `None` when `gpu_id` is not an active EVO GPU.
#[inline(never)]
pub(crate) unsafe fn register_mem(
    gpu_id: u32,
    h_client: u32,
    h_memory: u32,
    h_class: u32,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
) -> Option<(u32, Option<EvoMemEntry>)> {
    unsafe {
        let slot = slot_for_gpu_mut(gpu_id)?;
        if !slot.rt.active || slot.pci.is_null() {
            return None;
        }
        let target = if h_class == 0x003e {
            EvoAperture::SysCoh
        } else {
            EvoAperture::VidMem
        };
        match slot
            .rt
            .register_mem(h_client, h_memory, phys_addr, size, target, pte_kind as u8)
        {
            Ok(prev) => Some((0, prev)),
            Err(e) => Some((e, None)),
        }
    }
}

/// Restores a prior EVO memory record or removes a newly inserted record if paired generic RM
/// registration fails.
#[inline(never)]
pub(crate) unsafe fn restore_mem(
    gpu_id: u32,
    h_client: u32,
    h_memory: u32,
    prev: Option<EvoMemEntry>,
) {
    unsafe {
        if let Some(slot) = slot_for_gpu_mut(gpu_id) {
            slot.rt.restore_mem(h_client, h_memory, prev);
        }
    }
}

/// Allocates an EVO ContextDMA descriptor in Display Instance Memory via PRAMIN.
#[inline(never)]
pub(crate) unsafe fn alloc_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_ctxdma: u32,
    h_memory: u32,
    offset: u64,
    limit: u64,
) -> Option<u32> {
    unsafe {
        let slot = slot_for_gpu_mut(gpu_id)?;
        if !slot.rt.active || slot.pci.is_null() {
            return None;
        }
        let pci = slot.pci;
        match slot
            .rt
            .alloc_ctxdma(h_client, h_ctxdma, h_memory, offset, limit)
        {
            Ok((ctx_slot, prev, inst_off, desc)) => {
                if let Err(e) = pramin_write_words(pci, slot.rt.instmem_phys + inst_off, &desc) {
                    let prev_desc = if prev.in_use {
                        evo_ctxdma_descriptor(
                            prev.target,
                            prev.phys_base,
                            prev.limit,
                            prev.pte_kind,
                        )
                        .unwrap_or([0u32; 6])
                    } else {
                        [0u32; 6]
                    };
                    // Restore software ownership only after hardware rollback is confirmed;
                    // otherwise keep the slot reserved so cleanup retries it and it is not reused.
                    if pramin_write_words(pci, slot.rt.instmem_phys + inst_off, &prev_desc).is_ok()
                    {
                        slot.rt.rollback_ctxdma(ctx_slot, prev);
                    }
                    Some(e)
                } else {
                    Some(0)
                }
            }
            Err(e) => Some(e),
        }
    }
}

/// Binds an EVO ContextDMA into the Display Instance Memory 512-entry hash table via PRAMIN.
#[inline(never)]
pub(crate) unsafe fn bind_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_channel: u32,
    h_ctxdma: u32,
) -> Option<u32> {
    unsafe {
        let slot = slot_for_gpu_mut(gpu_id)?;
        if !slot.rt.active || slot.pci.is_null() {
            return None;
        }
        let pci = slot.pci;
        match slot
            .rt
            .bind_ctxdma(h_client, h_channel, h_ctxdma, EVO_HW_CLIENT_ID)
        {
            Ok((bucket, prev, hash_off, entry)) => {
                if let Err(e) = pramin_write_words(pci, slot.rt.instmem_phys + hash_off, &entry) {
                    let prev_words = if prev.in_use { entry } else { [0u32; 2] };
                    // Restore software bucket ownership only after hardware rollback succeeds;
                    // otherwise keep the bucket occupied so teardown retries clearing it.
                    if pramin_write_words(pci, slot.rt.instmem_phys + hash_off, &prev_words).is_ok()
                    {
                        slot.rt.rollback_hash_slot(bucket, prev);
                    }
                    Some(e)
                } else {
                    Some(0)
                }
            }
            Err(e) => Some(e),
        }
    }
}

#[inline(never)]
unsafe fn resolve_active_slot_for_channel(
    gpu_id_hint: Option<u32>,
    h_client: u32,
    h_pb_ctx: u32,
) -> Option<&'static mut EvoGpuSlot> {
    unsafe {
        if let Some(gpu_id) = gpu_id_hint {
            let s = slot_for_gpu_mut(gpu_id)?;
            return if s.rt.active && !s.pci.is_null() {
                Some(s)
            } else {
                None
            };
        }
        let base = ptr::addr_of_mut!(EVO_SLOTS) as *mut EvoGpuSlot;
        if h_pb_ctx != 0 {
            let mut i = 0usize;
            while i < MAX_EVO_GPUS {
                let s = &mut *base.add(i);
                if s.rt.active
                    && !s.pci.is_null()
                    && s.rt.find_ctxdma(h_client, h_pb_ctx).is_some()
                {
                    return Some(s);
                }
                i += 1;
            }
        }
        let mut active_idx = None;
        let mut i = 0usize;
        while i < MAX_EVO_GPUS {
            let s = &*base.add(i);
            if s.rt.active && !s.pci.is_null() {
                if active_idx.is_some() {
                    return None;
                }
                active_idx = Some(i);
            }
            i += 1;
        }
        active_idx.map(|idx| &mut *base.add(idx))
    }
}

#[inline(never)]
unsafe fn is_channel_dealloc_idle(pci: *mut c_void, chnctl_reg: u32, is_dma: bool) -> bool {
    unsafe {
        rd32_valid(pci, chnctl_reg).is_ok_and(|v| {
            if is_dma {
                ((v >> 16) & 0x1f) == 0 && (v & 0x3) == 0
            } else {
                (v & 0x0003_0001) == 0
            }
        })
    }
}

/// Programs hardware `PBBASE`/`SUBDEV`/`CLIENT_ID`/`PUT`/`CHNCTL` when `Core` (`0x957d`),
/// `Base` (`0x927c`), or `CursorImm` (`0x917a`) is allocated on an active EVO GPU.
#[inline(never)]
pub(crate) unsafe fn alloc_channel(
    gpu_id_hint: Option<u32>,
    h_client: u32,
    h_channel: u32,
    ch_class: u32,
    instance: u32,
    h_pb_ctx: u32,
) -> Option<u32> {
    unsafe {
        let info = evo_channel_info(ch_class, instance)?;
        let slot = resolve_active_slot_for_channel(gpu_id_hint, h_client, h_pb_ctx)?;
        let pci = slot.pci;

        let dma_ctx = if info.is_dma {
            let Some(ctx) = slot.rt.find_ctxdma(h_client, h_pb_ctx) else {
                return Some(0x1f); // NV_ERR_INVALID_ARGUMENT
            };
            Some(ctx)
        } else {
            None
        };

        // Reconcile any prior alloc-quarantined reservation on this hardware channel or
        // `(h_client, h_channel)`: if hardware has since reached DEALLOC/idle, reclaim the
        // reservation so ordinary allocation retries succeed without requiring client teardown.
        while let Some((q_slot, q_ch)) =
            slot.rt
                .find_alloc_quarantined_channel(info.chn_num, h_client, h_channel)
        {
            if is_channel_dealloc_idle(pci, q_ch.chnctl_reg, q_ch.is_dma)
                || quiesce_channel(pci, q_ch.chnctl_reg, q_ch.chn_num, q_ch.chn_num == 0, q_ch.is_dma)
            {
                slot.rt.unreserve_channel(q_slot);
            } else {
                return Some(nv_rs_core::rmapi::status::TIMEOUT.0);
            }
        }

        // Reserve the hardware channel slot BEFORE touching registers so a second handle
        // targeting an already-allocated `chn_num` is rejected without clobbering the owner.
        let ch_slot = match slot
            .rt
            .reserve_channel(h_client, h_channel, ch_class, instance, info)
        {
            Ok(s) => s,
            Err(e) => return Some(e),
        };

        // Require confirmed DEALLOC/idle state before programming the channel.
        // If quiescence cannot be confirmed, keep the channel slot reserved (alloc-quarantined)
        // so subsequent allocation retries or client teardown can reconcile it once idle.
        let is_idle = is_channel_dealloc_idle(pci, info.chnctl_reg, info.is_dma);
        if !is_idle
            && !quiesce_channel(pci, info.chnctl_reg, info.chn_num, info.is_core, info.is_dma)
        {
            slot.rt.mark_channel_alloc_quarantined(ch_slot);
            return Some(nv_rs_core::rmapi::status::TIMEOUT.0);
        }

        let mut ready = false;
        if let Some(ctx) = dma_ctx {
            let Some(pbbase) = evo_pbbase_reg(ctx.phys_base, ctx.target) else {
                slot.rt.unreserve_channel(ch_slot);
                return Some(0x1f); // NV_ERR_INVALID_ARGUMENT
            };
            let stride = info.chn_num * 0x10;
            // `_nv023124rm` enables PUTPTR_WRITE (0x10) before resetting PUT = 0 so hardware
            // latches the initial PUT register before ALLOC/CONN transition.
            // Enable ALLOC(0x1) | CONN(0x2) | PUTPTR_WRITE(0x10) (+ FCODEINIT 0x0100_0000 on Core).
            let ctl = if info.is_core { 0x0100_0013 } else { 0x0000_0013 };
            if wr32_checked(pci, REG_PDISP_PBBASE_CORE + stride, pbbase).is_ok()
                && wr32_checked(pci, REG_PDISP_SUBDEV_CORE + stride, 0x8001_0000).is_ok()
                && wr32_checked(pci, REG_PDISP_CLIENT_ID_CORE + stride, EVO_HW_CLIENT_ID).is_ok()
                && wr32_checked(pci, info.chnctl_reg, 0x0000_0010).is_ok()
                && wr32_checked(pci, REG_PDISP_USER_BASE + info.chn_num * 0x1000, 0).is_ok()
                && wr32_checked(pci, info.chnctl_reg, ctl).is_ok()
            {
                let mut tries = 0u32;
                while tries < 2000 {
                    if let Ok(v) = rd32_valid(pci, info.chnctl_reg) {
                        let st = (v >> 16) & 0x1f;
                        if (0x0a..=0x0d).contains(&st) || (!info.is_core && st == 0x05) {
                            ready = true;
                            break;
                        }
                    }
                    delay_us(20);
                    tries += 1;
                }
            }
        } else {
            // CursorImm PIO channel (`0x917a`): ALLOC(1) | CONN(4) = 0x5;
            // EVO v02_05 reports IDLE in bits `[17:16]` (`0x0001_0000`, while bit 7 is high at reset).
            if wr32_checked(pci, info.chnctl_reg, 0x0000_0005).is_ok() {
                let mut tries = 0u32;
                while tries < 1000 {
                    if rd32_valid(pci, info.chnctl_reg).is_ok_and(|v| (v & 0x0003_0000) != 0) {
                        ready = true;
                        break;
                    }
                    delay_us(10);
                    tries += 1;
                }
            }
        }
        if !ready {
            // Release reservation only if hardware reached DEALLOC; otherwise mark alloc-quarantined
            // so a future allocation retry or client teardown can reclaim `chn_num` once idle.
            if quiesce_channel(pci, info.chnctl_reg, info.chn_num, info.is_core, info.is_dma) {
                slot.rt.unreserve_channel(ch_slot);
            } else {
                slot.rt.mark_channel_alloc_quarantined(ch_slot);
            }
            return Some(nv_rs_core::rmapi::status::TIMEOUT.0);
        }
        Some(0)
    }
}

/// Outcome of an EVO hardware teardown (`free_object` / `free_client`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EvoFreeResult {
    pub(crate) owned: bool,
    pub(crate) failed: bool,
}

/// Cleans up EVO hardware channel / hash slots on RM `Free`.
/// Retains channel ownership (quarantining `chn_num`) and reports `failed = true` if hardware
/// fails to reach `DEALLOC`, and leaves any hash bucket whose PRAMIN clear fails occupied.
#[inline(never)]
pub(crate) unsafe fn free_object(h_client: u32, h_object: u32) -> EvoFreeResult {
    unsafe {
        let mut owned = unregister_disp_object(h_client, h_object);
        let mut failed = false;
        let base = ptr::addr_of_mut!(EVO_SLOTS) as *mut EvoGpuSlot;
        let zero = [0u32; 2];
        let mut s_idx = 0usize;
        while s_idx < MAX_EVO_GPUS {
            let slot = &mut *base.add(s_idx);
            if slot.owner_gpu_id.is_some()
                && (slot.rt.active
                    || slot.rt.has_retained_handles_for_object(h_client, h_object))
            {
                let pci = slot.pci;
                // Fail closed when the PCI lease was already released after surprise removal or
                // reports removed: hardware quiescence cannot be confirmed through active BAR0,
                // so retain the quarantined records and report `failed = true` to RM/KMS.
                if pci.is_null() || nv_rs_pci_is_removed(pci) {
                    if slot.rt.has_retained_handles_for_object(h_client, h_object) {
                        owned = true;
                        failed = true;
                    }
                    s_idx += 1;
                    continue;
                }
                // Quiesce any matching hardware channel BEFORE clearing hash entries or
                // releasing software ownership.
                let mut ch_quiesce_failed = false;
                let mut matched_chn_mask = 0u64;
                let mut i = 0usize;
                while i < slot.rt.channels.len() {
                    let ch = slot.rt.channels[i];
                    if ch.in_use && ch.h_client == h_client && ch.h_channel == h_object {
                        owned = true;
                        if ch.chn_num < 64 {
                            matched_chn_mask |= 1u64 << ch.chn_num;
                        }
                        if !quiesce_channel(pci, ch.chnctl_reg, ch.chn_num, ch.chn_num == 0, ch.is_dma)
                        {
                            ch_quiesce_failed = true;
                            failed = true;
                        }
                    }
                    i += 1;
                }
                if ch_quiesce_failed {
                    s_idx += 1;
                    continue;
                }
                // Clear all matching hash buckets in PRAMIN BEFORE releasing ContextDMA
                // descriptor slots or channel reservations, so a failed PRAMIN clear keeps
                // descriptors and channel numbers quarantined against reuse until retry succeeds.
                let mut b = 0usize;
                while b < slot.rt.hash_slots.len() {
                    let hs = slot.rt.hash_slots[b];
                    let matches_ctx = hs.h_ctxdma == h_object;
                    let matches_chn = hs.chn_num < 64 && (matched_chn_mask & (1u64 << hs.chn_num)) != 0;
                    if hs.in_use && hs.h_client == h_client && (matches_ctx || matches_chn) {
                        owned = true;
                        if pramin_write_words(pci, slot.rt.instmem_phys + (b as u64) * 8, &zero)
                            .is_ok()
                        {
                            slot.rt.clear_hash_bucket(b);
                        } else {
                            failed = true;
                        }
                    }
                    b += 1;
                }
                if slot.rt.release_object_handles_if_unreferenced(h_client, h_object) {
                    owned = true;
                }
            }
            s_idx += 1;
        }
        EvoFreeResult { owned, failed }
    }
}

/// Cleans up all EVO handles and channels owned by `h_client` when the RM client closes.
/// Quarantines any channel that fails to reach `DEALLOC` along with its backing handles.
#[inline(never)]
pub(crate) unsafe fn free_client(h_client: u32) -> EvoFreeResult {
    unsafe {
        if h_client == 0 {
            return EvoFreeResult {
                owned: false,
                failed: false,
            };
        }
        let mut owned = false;
        let mut failed = false;
        let base = ptr::addr_of_mut!(EVO_SLOTS) as *mut EvoGpuSlot;
        let zero = [0u32; 2];
        let mut s_idx = 0usize;
        while s_idx < MAX_EVO_GPUS {
            let slot = &mut *base.add(s_idx);
            if slot.owner_gpu_id.is_some()
                && (slot.rt.active || slot.rt.has_retained_handles_for_client(h_client))
            {
                let pci = slot.pci;
                // Fail closed when the PCI lease was released after removal or reports removed:
                // retained channels/hashes cannot be confirmed quiesced via BAR0, so keep them
                // quarantined and report `failed = true` instead of returning a clean Free.
                if pci.is_null() || nv_rs_pci_is_removed(pci) {
                    if slot.rt.has_retained_handles_for_client(h_client) {
                        owned = true;
                        failed = true;
                    }
                    s_idx += 1;
                    continue;
                }
                let mut slot_failed = false;
                let mut i = 0;
                while i < slot.rt.channels.len() {
                    if slot.rt.channels[i].in_use && slot.rt.channels[i].h_client == h_client {
                        owned = true;
                        let ch = slot.rt.channels[i];
                        if !quiesce_channel(
                            pci,
                            ch.chnctl_reg,
                            ch.chn_num,
                            ch.chn_num == 0,
                            ch.is_dma,
                        ) {
                            slot_failed = true;
                            failed = true;
                        }
                    }
                    i += 1;
                }
                if slot_failed {
                    // Keep channel reservations (including Core 0), hash buckets, ctxdmas, and
                    // backing mem records intact until every channel reaches DEALLOC and all
                    // hash entries are confirmed cleared.
                    s_idx += 1;
                    continue;
                }
                let mut b = 0;
                while b < slot.rt.hash_slots.len() {
                    if slot.rt.hash_slots[b].in_use && slot.rt.hash_slots[b].h_client == h_client {
                        owned = true;
                        if pramin_write_words(pci, slot.rt.instmem_phys + (b as u64) * 8, &zero)
                            .is_ok()
                        {
                            slot.rt.clear_hash_bucket(b);
                        } else {
                            failed = true;
                        }
                    }
                    b += 1;
                }
                i = 0;
                while i < slot.rt.channels.len() {
                    if slot.rt.channels[i].in_use && slot.rt.channels[i].h_client == h_client {
                        owned = true;
                        let chn = slot.rt.channels[i].chn_num as u8;
                        if !slot.rt.has_hash_refs_for_channel(h_client, chn) {
                            slot.rt.unreserve_channel(i);
                        }
                    }
                    i += 1;
                }
                i = 0;
                while i < slot.rt.ctxdmas.len() {
                    if slot.rt.ctxdmas[i].in_use && slot.rt.ctxdmas[i].h_client == h_client {
                        owned = true;
                        let h_ctx = slot.rt.ctxdmas[i].h_ctxdma;
                        if !slot.rt.has_hash_refs_for_ctxdma(h_client, h_ctx) {
                            slot.rt.ctxdmas[i].in_use = false;
                        }
                    }
                    i += 1;
                }
                i = 0;
                while i < slot.rt.mems.len() {
                    if slot.rt.mems[i].in_use && slot.rt.mems[i].h_client == h_client {
                        owned = true;
                        let h_mem = slot.rt.mems[i].h_memory;
                        if !slot.rt.has_ctxdma_refs_for_mem(h_client, h_mem) {
                            slot.rt.mems[i].in_use = false;
                        }
                    }
                    i += 1;
                }
            }
            s_idx += 1;
        }
        if !failed {
            let objs = ptr::addr_of_mut!(EVO_DISP_OBJS) as *mut EvoDispObj;
            let mut o = 0usize;
            while o < MAX_EVO_DISP_OBJS {
                let e = &mut *objs.add(o);
                if e.in_use && e.h_client == h_client {
                    *e = EvoDispObj::empty();
                    owned = true;
                }
                o += 1;
            }
        }
        EvoFreeResult { owned, failed }
    }
}

/// Programs Maxwell GM200 VPLL for `head` (`0..4`) to `target` coefficients if not already locked.
#[inline(never)]
unsafe fn program_vpll(pci: *mut c_void, head: u32, target: EvoVpllCoeffs) -> Result<(), i32> {
    unsafe {
        let base = head * 0x800;
        let cfg_reg = REG_PDISP_VPLL0_CFG + base;
        let coeff_reg = REG_PDISP_VPLL0_COEFF + base;
        let ssd0_reg = REG_PDISP_VPLL0_SSD0 + base;
        let rem_vpll = REG_PDISP_CLK_REM_VPLL0 + base;

        // Enable PDISP head VPLL clock (`0x612200`) BEFORE programming & locking VPLL0,
        // keeping bit 1 (`0x0200_0002`) asserted so VPLL0 locks cleanly before SV2 resumes.
        let cur_rem = rd32_valid(pci, rem_vpll).map_err(|_| -5)?;
        if cur_rem != 0x0080_0040 {
            wr32_checked(pci, rem_vpll, 0x0080_0040).map_err(|_| -5)?;
            delay_us(20);
        }

        let cur_cfg = rd32_valid(pci, cfg_reg).map_err(|_| -5)?;
        let cur_coeff = rd32_valid(pci, coeff_reg).map_err(|_| -5)?;
        let cur_ssd0 = rd32_valid(pci, ssd0_reg).map_err(|_| -5)?;

        if (cur_cfg & 0x0002_0000) == 0
            || cur_coeff != target.coeff_reg()
            || cur_ssd0 != target.ssd0_reg()
        {
            let cfg2_reg = REG_PDISP_VPLL0_CFG + base + 0x0c; // 0x61414c VPLL_CFG2
            let mut cfg = cur_cfg & !0x0001_0001; // clear SYNC_MODE & bit0 during re-lock
            cfg |= 0x0200_0002; // EN_LCKDET | power on
            wr32_checked(pci, cfg_reg, cfg).map_err(|_| -5)?;
            delay_us(20);
            wr32_checked(pci, coeff_reg, target.coeff_reg()).map_err(|_| -5)?;
            wr32_checked(pci, ssd0_reg, target.ssd0_reg()).map_err(|_| -5)?;
            // Match live GM200 `0x614148 = 0xf000_0000` and `0x61414c = 0x0000_0100` (SDM_EN=1, SSC_EN=0).
            wr32_checked(pci, cfg_reg + 0x08, 0xf000_0000).map_err(|_| -5)?;
            wr32_checked(pci, cfg2_reg, 0x0000_0100).map_err(|_| -5)?;
            // Enable VPLL + SYNC_MODE (`0x0201_0003`); on hot mode changes (where hardware
            // already ungated `0x61412c`), verify LOCK (bit 17 -> `0x0203_0003`).
            // On cold modeset after reset, hardware ungates `0x61412c` on SV2 resume.
            wr32_checked(pci, cfg_reg, cfg | 0x0001_0001).map_err(|_| -5)?;
            let gate = rd32_valid(pci, 0x61412c + base).map_err(|_| -5)?;
            if (gate & 0x100) != 0 {
                let mut locked = false;
                let mut tries = 0u32;
                while tries < 200 {
                    let v = rd32_valid(pci, cfg_reg).map_err(|_| -5)?;
                    if (v & 0x0002_0000) != 0 {
                        locked = true;
                        break;
                    }
                    delay_us(10);
                    tries += 1;
                }
                if !locked {
                    return Err(-110);
                }
            }
        }
        Ok(())
    }
}

/// Programs Maxwell GM200 SOR `sor` (`0..4`) TMDS clock, PLL, crossbar route, power, and lane seq.
/// `pad_macro` (`0..4`) selects the DCB pad macro (`or_mask.trailing_zeros()`), and `sor_proto`
/// (`1=SINGLE_TMDS_A`, `2=SINGLE_TMDS_B`, `5=DUAL_TMDS`) selects which sublink(s) are routed.
#[inline(never)]
unsafe fn program_sor_tmds(
    pci: *mut c_void,
    sor: u32,
    pad_macro: u32,
    sor_proto: u32,
    pclk_khz: u32,
    has_sor_crossbar: bool,
) -> Result<(), i32> {
    unsafe {
        let base = sor * 0x800;
        let rem_sor = REG_PDISP_CLK_REM_SOR0 + base;
        let pwr_reg = REG_PDISP_SOR0_PWR + base;
        let pll0_reg = REG_PDISP_SOR0_PLL0 + base;
        let pll1_reg = REG_PDISP_SOR0_PLL1 + base;
        let pll2_reg = REG_PDISP_SOR0_PLL2 + base;
        let pll3_reg = REG_PDISP_SOR0_PLL3 + base;
        let lane_seq = REG_PDISP_SOR0_LANE_SEQ_CTL + base;
        let dual_link = sor_proto == 5 || (sor_proto == 0 && pclk_khz > 165_000);
        let use_link_a = sor_proto != 2;
        let use_link_b = sor_proto == 2 || dual_link;

        // GM200 TMDS SOR OnInt2 drive current, pre-emphasis, pad power-on, and analog PLL
        // (`0x61c00c..0x61c018`, verified against GM200 VBIOS IED OnInt2 and `_nv056929rm`/`_nv025760rm`).
        let dc = if pclk_khz > 65_000 { 0x35u32 } else { 0x34u32 };
        let dc4 = dc | (dc << 8) | (dc << 16) | (dc << 24);
        wr32_checked(pci, 0x61c118 + base, dc4).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c11c + base, dc).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c198 + base, dc4).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c19c + base, dc).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c120 + base, 0).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c1a0 + base, 0).map_err(|_| -5)?;

        let pad_ctl = 0x61c138 + base;
        let cur_pad = rd32_valid(pci, pad_ctl).map_err(|_| -5)?;
        wr32_checked(pci, pad_ctl, (cur_pad & 0xffff_f00c) | 0x0000_0222).map_err(|_| -5)?;

        // Configure SOR TMDS analog PLL (`0x61c00c..0x61c018`).
        wr32_checked(pci, pll0_reg, 0x0100_0000).map_err(|_| -5)?;
        wr32_checked(pci, pll1_reg, 0x0000_0d00).map_err(|_| -5)?;
        wr32_checked(pci, pll2_reg, 0x0002_0000).map_err(|_| -5)?;
        wr32_checked(pci, pll3_reg, 0x0024_5af8).map_err(|_| -5)?;
        delay_us(50);
        wr32_checked(pci, pad_ctl, 0x3800_0220).map_err(|_| -5)?;

        // Enable SOR TMDS clock (`0x612300`): `BYPASS_NONE` (`bits[17:16]=0`, `_nv022680rm`) +
        // `FEEDBACK_DIV=10` (TMDS, `_nv057153rm`) + normal clock enable (`0x40`, dual-link sets bit 25).
        let rem_val = if dual_link { 0x02a8_0040 } else { 0x00a8_0040 };
        wr32_checked(pci, rem_sor, rem_val).map_err(|_| -5)?;
        // `NV_PDISP_CLK_REM_LINK_CTRL(link)` (`0x612308 + link * 0x80`, `_nv024560rm`/`_nv024628rm`):
        // only program the SOR crossbar route on DCB 4.1 boards (`has_sor_crossbar`), avoiding
        // crossbar writes on DCB 4.0 (Maxwell1) where stock does not assign SOR crossbar routes.
        if has_sor_crossbar {
            let macro_idx = pad_macro.min(3);
            let link0 = 0x612308 + macro_idx * 0x100;
            let link1 = 0x612388 + macro_idx * 0x100;
            let mut cleared_l1 = false;
            if use_link_a {
                let cur_l0 = rd32_valid(pci, link0).map_err(|_| -5)?;
                let l0 = (cur_l0 & 0xffff_f0e0) | 0x0000_0800 | (sor + 1);
                wr32_checked(pci, link0, l0).map_err(|_| -5)?;
            }
            if use_link_b {
                let cur_l1 = rd32_valid(pci, link1).map_err(|_| -5)?;
                let l1 = (cur_l1 & 0xffff_f0e0) | 0x0000_0800 | (sor + 1) | 0x10;
                wr32_checked(pci, link1, l1).map_err(|_| -5)?;
            } else if use_link_a {
                // Single-link A on this pad macro: clear sublink B crossbar route only if it
                // previously pointed at this SOR so another output on sublink B is not disturbed.
                let cur_l1 = rd32_valid(pci, link1).map_err(|_| -5)?;
                if (cur_l1 & 0x0f) == (sor + 1) {
                    wr32_checked(pci, link1, (cur_l1 & 0xffff_f0e0) | 0x0000_0800)
                        .map_err(|_| -5)?;
                    cleared_l1 = true;
                }
            }
            delay_us(100);
            if use_link_a {
                let cur_l0 = rd32_valid(pci, link0).map_err(|_| -5)?;
                wr32_checked(pci, link0, (cur_l0 & 0xffff_0fff) | 0x0000_4000).map_err(|_| -5)?;
            }
            if use_link_b || cleared_l1 {
                let cur_l1 = rd32_valid(pci, link1).map_err(|_| -5)?;
                wr32_checked(pci, link1, (cur_l1 & 0xffff_0fff) | 0x0000_4000).map_err(|_| -5)?;
            }
        }

        // Wait for SOR sequencer idle (`NV_PDISP_SOR_SEQ_CTL` `0x61c030` bit 28 == 0, `_nv057213rm`).
        let seq_ctl = 0x61c030 + base;
        let mut seq_idle = false;
        let mut tries = 0u32;
        while tries < 1000 {
            let v = rd32_valid(pci, seq_ctl).map_err(|_| -5)?;
            if (v & 0x1000_0000) == 0 {
                seq_idle = true;
                break;
            }
            delay_us(10);
            tries += 1;
        }
        if !seq_idle {
            return Err(-110);
        }

        // Program SOR power sequencer microcode (`0x61c040..0x61c07c` + `0x61c030`, GM200 VBIOS IED + `_nv057056rm`).
        const SEQ_INST: [u32; 16] = [
            0x1f0b_0000, 0x060a_0000, 0x0608_0000, 0x0604_2000,
            0x0000_8000, 0x0000_8000, 0x0000_8000, 0x0000_8000,
            0x0000_2000, 0x1f00_2000, 0x1f0c_0000, 0x1f0a_0000,
            0x1f0b_8000, 0x1f0b_8000, 0x1f0b_8000, 0x1f0b_8000,
        ];
        let mut s = 0usize;
        while s < SEQ_INST.len() {
            wr32_checked(pci, 0x61c040 + base + (s as u32) * 4, SEQ_INST[s]).map_err(|_| -5)?;
            s += 1;
        }
        let cur_seq = rd32_valid(pci, seq_ctl).map_err(|_| -5)?;
        wr32_checked(pci, seq_ctl, (cur_seq & 0xbfff_000f) | 0x0000_8800).map_err(|_| -5)?;

        let r130 = rd32_valid(pci, 0x61c130 + base).map_err(|_| -5)?;
        let r1b0 = rd32_valid(pci, 0x61c1b0 + base).map_err(|_| -5)?;
        let r5bc = rd32_valid(pci, 0x61c5bc + base).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c130 + base, (r130 & 0xffbf_f0ff) | 0x0040_0600).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c1b0 + base, (r1b0 & 0xffbf_f0ff) | 0x0040_0600).map_err(|_| -5)?;
        wr32_checked(pci, 0x61c5bc + base, (r5bc & 0x0000_ffff) | 0x0214_0000).map_err(|_| -5)?;

        // Power up SOR normal state (`0x8000_0001` = TRIGGER | MODE=NORMAL | NORMAL_STATE=PU,
        // per `_nv024851rm` `0x3b7316` — must clear bit 28 `MODE=SAFE` and bits 17:16 `SAFE_STATE`).
        let cur_pwr = rd32_valid(pci, pwr_reg).map_err(|_| -5)?;
        if (cur_pwr & 0x9003_0003) != 0x0000_0001 {
            wr32_checked(pci, pwr_reg, 0x8000_0001).map_err(|_| -5)?;
            let mut pwr_done = false;
            tries = 0;
            while tries < 1000 {
                let p = rd32_valid(pci, pwr_reg).map_err(|_| -5)?;
                let q = rd32_valid(pci, seq_ctl).map_err(|_| -5)?;
                if (p & 0x8000_0000) == 0 && (q & 0x1000_0000) == 0 {
                    pwr_done = true;
                    break;
                }
                delay_us(10);
                tries += 1;
            }
            if !pwr_done {
                return Err(-110);
            }
        }

        // Ensure TMDS lanes are powered up (`POWER_STATE_UP` = bit 14 clear, matching live 0x0004_1eb0).
        let cur_lane = rd32_valid(pci, lane_seq).map_err(|_| -5)?;
        if cur_lane == 0 || (cur_lane & 0x0000_4000) != 0 || (cur_lane & 0x8000_0000) != 0 {
            let target_lane = if cur_lane == 0 {
                0x8004_1eb0
            } else {
                (cur_lane & !0x0000_4000) | 0x8000_0000
            };
            wr32_checked(pci, lane_seq, target_lane).map_err(|_| -5)?;
            let mut lane_done = false;
            tries = 0;
            while tries < 1000 {
                let l = rd32_valid(pci, lane_seq).map_err(|_| -5)?;
                if (l & 0x8000_0000) == 0 {
                    lane_done = true;
                    break;
                }
                delay_us(10);
                tries += 1;
            }
            if !lane_done {
                return Err(-110);
            }
        }
        Ok(())
    }
}

/// Resumes EVO supervisor state machine via `NV_PDISP_DSI_SUPERVISOR_HEAD(0..3)` +
/// `NV_PDISP_DSI_SUPERVISOR_MAIN` (`0x6101d0`, `_nv022940rm`) with checked MMIO.
#[inline(never)]
unsafe fn resume_supervisor_checked(pci: *mut c_void) -> Result<(), i32> {
    unsafe {
        let mut h = 0u32;
        while h < 4 {
            wr32_checked(pci, REG_PDISP_DSI_SUPERVISOR_HEAD0 + h * 0x800, 0).map_err(|_| -5)?;
            h += 1;
        }
        wr32_checked(pci, REG_PDISP_DSI_SUPERVISOR_MAIN, 0x8000_0000).map_err(|_| -5)?;
        let mut tries = 0u32;
        while tries < 2000 {
            let v = rd32_valid(pci, REG_PDISP_DSI_SUPERVISOR_MAIN).map_err(|_| -5)?;
            if (v & 0x8000_0000) == 0 {
                return Ok(());
            }
            delay_us(10);
            tries += 1;
        }
        Err(-110)
    }
}

/// Best-effort EVO supervisor resume for channel-quiesce recovery paths.
#[inline(never)]
unsafe fn resume_supervisor(pci: *mut c_void) {
    unsafe {
        let _ = resume_supervisor_checked(pci);
    }
}

/// Synchronously pumps EVO v02_05 Supervisor interrupts SV1 -> SV2 -> SV3 after a Core `UPDATE`.
/// `enable_word`:
/// - bits `[7:0]` (`enable_mode`): `0` = flip/ISO-only SV service (keep active state),
///   `1` = head enable (program VPLL + SOR TMDS and mark head active; requires SV2+SV3),
///   `2` = head disable/detach (mark head inactive).
/// - bits `[15:8]` (`sor_proto`): optional `NV957D` SOR protocol (`1=SINGLE_TMDS_A`,
///   `2=SINGLE_TMDS_B`, `5=DUAL_TMDS`); falls back to DCB output protocol when 0.
/// Returns `0` on completion, `-22` (`-EINVAL`) for out-of-range pixel clocks, or `-110` (`-ETIMEDOUT`).
#[inline(never)]
pub(crate) unsafe fn service_supervisor(
    gpu_id: u32,
    head: u32,
    sor: u32,
    dpy_id: u32,
    pclk_khz: u32,
    enable_word: u32,
) -> i32 {
    unsafe {
        if head >= 4 || sor >= 4 {
            return -19;
        }
        let Some(slot) = slot_for_gpu_mut(gpu_id) else {
            return -19;
        };
        if !slot.rt.active || slot.pci.is_null() {
            return -19;
        }
        let enable_mode = enable_word & 0xff;
        let proto_hint = (enable_word >> 8) & 0xff;
        if enable_mode == 3 {
            // Fast check for handle-only flips: verify no supervisor stage is pending
            // (fall through to the supervisor loop to service any pending SV stage)
            // and reject PRI faults or Core channel exceptions (`0x61009c[0]`).
            let sv = match rd32_valid(slot.pci, REG_PDISP_DSI_RM_INTR_SV) {
                Ok(v) => v,
                Err(_) => return -5,
            };
            if (sv & 0x7) == 0 {
                return match rd32_valid(slot.pci, 0x61009c) {
                    Ok(v) if (v & 0x1) == 0 => 0,
                    _ => -5,
                };
            }
        }
        let vpll_target = if enable_mode == 1 {
            match EvoVpllCoeffs::try_compute(pclk_khz) {
                Some(c) => Some(c),
                None => return -22,
            }
        } else {
            None
        };
        let target_dpy = if dpy_id != 0 {
            dpy_id
        } else {
            slot.topo.sor_assign[sor as usize]
        };
        let (pad_macro, sor_proto) = if let Some((out_idx, out)) =
            slot.topo.board.output_for_dpy_id(target_dpy)
        {
            let pm = if out.entry.or_mask != 0 {
                out.entry.or_mask.trailing_zeros()
            } else {
                sor
            };
            let p = if proto_hint != 0 {
                proto_hint
            } else {
                slot.topo.board.or_protocol_for_output(out_idx)
            };
            (pm, p)
        } else {
            (sor, if proto_hint != 0 { proto_hint } else { 1 })
        };
        let has_sor_crossbar = slot.topo.has_sor_crossbar();
        let pci = slot.pci;
        let mut sv_seen = 0u32;
        let mut sv_err: Option<i32> = None;
        let mut iter = 0u32;
        let idle_iters = if enable_mode == 1 && pclk_khz > 0 {
            200
        } else {
            40
        };
        let mut rc = -110i32;
        while iter < 10000 {
            let sv = match rd32_valid(pci, REG_PDISP_DSI_RM_INTR_SV) {
                Ok(v) => v,
                Err(_) => {
                    rc = -5;
                    break;
                }
            };
            if (sv & 0x1) != 0 {
                // SV1: pre-modeset preparation
                sv_seen |= 0x1;
                if wr32_checked(pci, REG_PDISP_DSI_RM_INTR_SV, 0x1).is_err() {
                    sv_err.get_or_insert(-5);
                }
                if let Err(e) = resume_supervisor_checked(pci) {
                    sv_err.get_or_insert(e);
                }
            } else if (sv & 0x2) != 0 {
                // SV2: program VPLL & SOR TMDS clocks/pads; record any timeout/MMIO error
                // while still acknowledging & resuming SV2 so the supervisor never hangs.
                sv_seen |= 0x2;
                if let Some(vpll) = vpll_target {
                    if let Err(e) = program_vpll(pci, head, vpll).and_then(|()| {
                        program_sor_tmds(pci, sor, pad_macro, sor_proto, pclk_khz, has_sor_crossbar)
                    }) {
                        sv_err.get_or_insert(e);
                    }
                }
                if wr32_checked(pci, REG_PDISP_DSI_RM_INTR_SV, 0x2).is_err() {
                    sv_err.get_or_insert(-5);
                }
                if let Err(e) = resume_supervisor_checked(pci) {
                    sv_err.get_or_insert(e);
                }
            } else if (sv & 0x4) != 0 {
                // SV3: post-modeset completion — OnInt3 clear + ensure SOR power/lanes are up.
                sv_seen |= 0x4;
                if vpll_target.is_some() {
                    let sbase = sor * 0x800;
                    let hbase = head * 0x800;
                    match rd32_valid(pci, 0x61c10c + sbase) {
                        Ok(v) => {
                            if wr32_checked(pci, 0x61c10c + sbase, v & !1u32).is_err() {
                                sv_err.get_or_insert(-5);
                            }
                        }
                        Err(_) => {
                            sv_err.get_or_insert(-5);
                        }
                    }
                    match rd32_valid(pci, 0x616600 + hbase) {
                        Ok(v) => {
                            if wr32_checked(pci, 0x616600 + hbase, v & !1u32).is_err() {
                                sv_err.get_or_insert(-5);
                            }
                        }
                        Err(_) => {
                            sv_err.get_or_insert(-5);
                        }
                    }
                }
                if wr32_checked(pci, REG_PDISP_DSI_RM_INTR_SV, 0x4).is_err() {
                    sv_err.get_or_insert(-5);
                }
                if let Err(e) = resume_supervisor_checked(pci) {
                    sv_err.get_or_insert(e);
                }
            } else {
                // Check for a Core exception BEFORE accepting ring completion so an idle ring
                // cannot mask a detected Core exception or PRI-fault/dead-device BAR0 read.
                let exc = match rd32_valid(pci, 0x61009c) {
                    Ok(v) => v,
                    Err(_) => {
                        rc = -5;
                        break;
                    }
                };
                if (exc & 0x1) != 0 {
                    rc = -5;
                    break;
                }
                // Check if Core channel has drained (GET == PUT) and no SV pending.
                // For head enable (`enable_mode == 1`), require both SV2 (VPLL/SOR programming)
                // and SV3 (completion) so we never report success without programming clocks.
                let (Ok(put), Ok(get)) = (
                    rd32_valid(pci, REG_PDISP_USER_BASE),
                    rd32_valid(pci, REG_PDISP_USER_BASE + 4),
                ) else {
                    rc = -5;
                    break;
                };
                let done = if enable_mode == 1 {
                    put == get && (sv_seen & 0x6) == 0x6
                } else {
                    put == get && ((sv_seen & 0x4) != 0 || (sv_seen == 0 && iter >= idle_iters))
                };
                if done {
                    rc = 0;
                    break;
                }
                delay_us(50);
            }
            iter += 1;
        }
        if rc == -110 {
            match rd32_valid(pci, 0x61009c) {
                Ok(v) if (v & 0x1) == 0 => match (
                    rd32_valid(pci, REG_PDISP_USER_BASE),
                    rd32_valid(pci, REG_PDISP_USER_BASE + 4),
                ) {
                    (Ok(put), Ok(get)) => {
                        let done = if enable_mode == 1 {
                            put == get && (sv_seen & 0x6) == 0x6
                        } else {
                            put == get && (sv_seen & 0x4) != 0
                        };
                        if done {
                            rc = 0;
                        }
                    }
                    _ => {
                        rc = -5;
                    }
                },
                _ => {
                    rc = -5;
                }
            }
        }
        let submitted_dpy = if target_dpy != 0 {
            target_dpy
        } else {
            1u32 << head
        };
        if rc == 0 {
            if let Some(err) = sv_err {
                if enable_mode == 1 {
                    slot.topo.clear_head_active_keep_sor(head, submitted_dpy, sor);
                }
                return err;
            }
            if enable_mode == 1 {
                slot.topo.set_head_active(head, submitted_dpy, true);
            } else if enable_mode == 2 {
                slot.topo.set_head_active(head, 0, false);
            }
        } else if enable_mode == 1 {
            slot.topo.clear_head_active_keep_sor(head, submitted_dpy, sor);
        }
        rc
    }
}

/// Reads live EVO v02_05 `NV_PDISP_RG_DPCA(head)` (`0x616340 + head * 0x800`): bits `[31:16]`
/// frame counter, bits `[15:0]` current scanline.
#[inline(never)]
pub(crate) unsafe fn read_rg_dpca(gpu_id: u32, head: u32) -> u32 {
    unsafe {
        if head >= 4 {
            return 0;
        }
        let Some(slot) = slot_for_gpu_mut(gpu_id) else {
            return 0;
        };
        if !slot.rt.active || slot.pci.is_null() {
            return 0;
        }
        rd32(slot.pci, REG_PDISP_RG0_DPCA + head * 0x800)
    }
}

/// Dispatches `NV0073` RM control commands against live pre-GSP VBIOS DCB & PMGR I2C hardware.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`.
#[inline(never)]
pub(crate) unsafe fn try_handle_nv0073_ctrl(
    gpu_id: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    unsafe {
        let slot = slot_for_gpu_mut(gpu_id)?;
        let pci = slot.pci;
        if !slot.topo.initialized || pci.is_null() {
            return None;
        }
        let mut io = EvoPciBar0 { pci };
        let mut delay = |us: u32| {
            let _ = crate::scheduling::LinuxScheduling.delay_us(us);
        };
        slot.topo
            .handle_nv0073_ctrl(cmd, params, Some(&mut io), &mut delay)
    }
}

#[cfg(test)]
mod pramin_dirty_tests {
    use super::{pramin_write_words, pramin_zero_vram};
    use core::ffi::c_void;

    #[test]
    fn evo_display_refuses_pramin_when_gpu_window_is_dirty() {
        let gpu = 0x5000 as *mut c_void;
        crate::gpu::pramin_set_dirty(gpu, true);
        // SAFETY: `pramin_try_lock` returns `None` immediately when dirty, before any PCI I/O.
        let write_res = unsafe { pramin_write_words(gpu, 0x2_0000, &[0x1234_5678]) };
        let zero_res = unsafe { pramin_zero_vram(gpu, 0x2_0000, 4) };
        crate::gpu::pramin_set_dirty(gpu, false);
        assert_eq!(write_res, Err(u32::MAX));
        assert_eq!(zero_res, Err(u32::MAX));
    }
}
