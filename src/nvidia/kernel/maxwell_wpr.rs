//! Opt-in GM200 WPR for the legacy PMU ACR (`maxwell_wpr` module parameter, default 0).
//!
//! Composes the FECS/GPCCS light-secure image from the 580 records in `gm20x.fw`
//! (`wpr_blob::compose_gm200_into`), writes it through PRAMIN to a shadow and a primary
//! region near the top of VRAM, and returns the region for the ACR descriptor patch
//! (`gp106_acr::patch_wpr`, the 580 `_nv016753rm` layout GM20x shares with GP106/GV100).
//!
//! Not REA-derived as a whole: the 580 driver allocates these regions from its heap and also
//! places its PMU LS RTOS in the WPR. Here nothing is lazy and the ACR bootstraps FECS and
//! GPCCS directly (nouveau `gm200_acr_wpr_build` policy). Both copies hold the same bytes so
//! the result does not depend on whether this ACR build copies shadow to primary.
//!
//! Stage marks (dev_alert `MAXWELL-STAGE`): 0x37 composed bytes, 0x38 primary >> 16,
//! 0x39 readback mismatch / error, 0x3a/0x3b WPR header status of client 0/1 after the ACR.
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    firmware_pack::Pack,
    firmware_unpack::Workspace,
    gp106_acr::WprRegion,
    wpr_blob::{self, Composed},
};
use nv_rs_core::mmu::pramin;

use crate::{devinit_bringup::HeapBuf, gpu::LockedGpuRegisters};

unsafe extern "C" {
    fn nv_rs_stage_mark(pci: *mut c_void, stage: u32, detail: u32);
}

/// One region: 256 KiB covers the 40 KiB image and meets the 128 KiB alignment of the
/// descriptor fields and nouveau's 256 KiB WPR alignment.
pub(crate) const REGION_BYTES: u32 = 0x4_0000;
/// The shadow starts this far below the end of VRAM; the primary follows it. Inside the top
/// 512 MiB the RM API keeps out of user allocations, clear of VBIOS-reserved memory at the top.
const BELOW_TOP: u64 = 128 << 20;
/// The 580 region attributes (`gp106_acr` tests: 12 when ACR field 0x387 is clear).
const ATTRIBUTES: u32 = 12;

const ST_COMPOSED: u32 = 0x37;
const ST_PRIMARY: u32 = 0x38;
const ST_ERROR: u32 = 0x39;
const ST_STATUS0: u32 = 0x3a;
const ST_STATUS2: u32 = 0x5b;

struct Io<'a> {
    guard: &'a mut LockedGpuRegisters,
}

impl pramin::Registers for Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

fn mark(pci: *mut c_void, stage: u32, detail: u32) {
    unsafe { nv_rs_stage_mark(pci, stage, detail) };
}

/// Room the legacy runtime's internal VRAM arena keeps between its floor
/// (`legacy_vram_window`) and the WPR shadow (golden context, runlists, page tables, USERD).
const MIN_INTERNAL_BYTES: u64 = 64 << 20;

/// Per GPU (keyed by its PCI handle): the lowest framebuffer address the WPR region (shadow,
/// primary) and the PMU memory after it (`maxwell_pmu`) use, once a bring-up has placed
/// them. The legacy runtime keeps that GPU's VRAM allocations below it
/// (`rmapi_engine::activate_legacy`); a GPU without a reservation keeps its normal window.
struct Reservation {
    owner: core::sync::atomic::AtomicUsize,
    ceiling: core::sync::atomic::AtomicU64,
}

const SLOTS: usize = 8;
static RESERVATIONS: [Reservation; SLOTS] = [const {
    Reservation {
        owner: core::sync::atomic::AtomicUsize::new(0),
        ceiling: core::sync::atomic::AtomicU64::new(0),
    }
}; SLOTS];

pub(crate) fn reserve_below(pci: *mut c_void, region: &WprRegion) {
    use core::sync::atomic::Ordering;
    let key = pci as usize;
    if key == 0 {
        return;
    }
    let slot = RESERVATIONS
        .iter()
        .find(|r| r.owner.load(Ordering::Acquire) == key)
        .or_else(|| {
            RESERVATIONS.iter().find(|r| {
                r.owner
                    .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            })
        });
    if let Some(slot) = slot {
        slot.ceiling.store(region.shadow, Ordering::Release);
    }
}

pub(crate) fn vram_ceiling(pci: *mut c_void) -> Option<u64> {
    use core::sync::atomic::Ordering;
    let key = pci as usize;
    if key == 0 {
        return None;
    }
    RESERVATIONS
        .iter()
        .find(|r| r.owner.load(Ordering::Acquire) == key)
        .map(|r| r.ceiling.load(Ordering::Acquire))
        .filter(|&ceiling| ceiling != 0)
}

/// Where the regions go for a framebuffer of `vram_bytes`: near the top, inside the internal
/// window the RM API keeps out of user allocations, with `MIN_INTERNAL_BYTES` of that window
/// left below it. `None` when the capacity cannot hold both.
pub(crate) fn region_for(vram_bytes: u64) -> Option<WprRegion> {
    let shadow = vram_bytes.checked_sub(BELOW_TOP)? & !(u64::from(REGION_BYTES) - 1);
    let (_, floor, _) = nv_rs_core::mmu::vram::legacy_vram_window(vram_bytes);
    if shadow < floor.checked_add(MIN_INTERNAL_BYTES)? {
        return None;
    }
    let region = WprRegion {
        primary: shadow + u64::from(REGION_BYTES),
        shadow,
        bytes: REGION_BYTES,
        attributes: [ATTRIBUTES; 2],
    };
    // `gp106_acr::patch_wpr` re-checks alignment, bounds and overlap before any write.
    if region.primary + u64::from(REGION_BYTES) > vram_bytes {
        return None;
    }
    Some(region)
}

/// Composes and writes the WPR image. `debug_mode` is bit 20 of `0x10ac08`. With
/// `rtos_hwcfg` (PMU HWCFG `0x10a108`, `maxwell_wpr=2`) the 580 image with the PMU LS RTOS
/// is composed (`compose_gm200_rtos_into`: FECS/GPCCS lazy, the PMU bootstraps them).
#[inline(never)]
pub(crate) fn prepare(
    guard: &mut LockedGpuRegisters,
    pack: &Pack<'_>,
    vram_bytes: u64,
    debug_mode: bool,
    rtos_hwcfg: Option<u32>,
) -> Option<WprRegion> {
    let pci = guard.pci_token();
    let Some(region) = region_for(vram_bytes) else {
        mark(pci, ST_ERROR, 1);
        return None;
    };
    let Ok(scratch_bytes) = wpr_blob::gm200_scratch_bytes(pack) else {
        mark(pci, ST_ERROR, 2);
        return None;
    };
    let (Some(mut scratch), Some(mut output), Some(mut ws), Some(mut desc)) = (
        HeapBuf::alloc(scratch_bytes),
        HeapBuf::alloc(REGION_BYTES as usize),
        HeapBuf::alloc(core::mem::size_of::<Workspace>() + 16),
        HeapBuf::alloc(core::mem::size_of::<Composed>() + 16),
    ) else {
        mark(pci, ST_ERROR, 3);
        return None;
    };
    // HeapBuf zero-fills. The all-zero Workspace is valid (`firmware_unpack::Workspace`); the
    // all-zero Composed is EMPTY (no clients) and `compose_gm200_into` overwrites it. Neither
    // is moved by value (no `memcpy` in the kernel object).
    let (Some(workspace), Some(composed)) = (
        heap_zeroed::<Workspace>(&mut ws),
        heap_zeroed::<Composed>(&mut desc),
    ) else {
        mark(pci, ST_ERROR, 4);
        return None;
    };
    let result = match rtos_hwcfg {
        Some(hwcfg) => wpr_blob::compose_gm200_rtos_into(
            pack,
            region.primary,
            debug_mode,
            hwcfg,
            workspace,
            scratch.as_mut_slice(),
            output.as_mut_slice(),
            composed,
        ),
        None => wpr_blob::compose_gm200_into(
            pack,
            region.primary,
            debug_mode,
            workspace,
            scratch.as_mut_slice(),
            output.as_mut_slice(),
            composed,
        ),
    };
    if let Err(e) = result {
        mark(pci, ST_ERROR, 0x100 | error_code(e));
        return None;
    }
    mark(pci, ST_COMPOSED, composed.total_bytes);
    mark(pci, ST_PRIMARY, (region.primary >> 16) as u32);

    let image = output.as_slice();
    let mut window = pramin::Window::new();
    let mut io = Io { guard };
    for base in [region.shadow, region.primary] {
        if window.write(&mut io, base, image).is_err() {
            let _ = window.recover(&mut io);
            mark(pci, ST_ERROR, 5);
            return None;
        }
    }
    // Read back the header table and the start of each image in both copies.
    let mut check = [0u8; 64];
    for base in [region.shadow, region.primary] {
        if window.read(&mut io, base, &mut check).is_err() || !same(&check, &image[..64]) {
            let _ = window.recover(&mut io);
            mark(pci, ST_ERROR, 6);
            return None;
        }
    }
    Some(region)
}

/// After the ACR: the WPR header status words (+0x14) of the first `clients` (2 or 3) clients
/// in the primary. 1 copy, 2/3 code/data validation failed, 4 validation done, 6 bootstrap
/// ready (`lsf` status values). The third client's mark is 0x5b.
#[inline(never)]
pub(crate) fn report_status(guard: &mut LockedGpuRegisters, region: &WprRegion, clients: usize) {
    let pci = guard.pci_token();
    let mut header = [0u8; 72];
    let mut window = pramin::Window::new();
    let mut io = Io { guard };
    if window.read(&mut io, region.primary, &mut header).is_err() {
        let _ = window.recover(&mut io);
        mark(pci, ST_ERROR, 7);
        return;
    }
    for slot in 0..clients.min(3) {
        let o = slot * 24;
        let id = u32::from_le_bytes([header[o], header[o + 1], header[o + 2], header[o + 3]]);
        let status = u32::from_le_bytes([
            header[o + 20],
            header[o + 21],
            header[o + 22],
            header[o + 23],
        ]);
        let stage = if slot < 2 {
            ST_STATUS0 + slot as u32
        } else {
            ST_STATUS2
        };
        mark(pci, stage, (id << 16) | (status & 0xffff));
    }
}

/// An aligned `T` inside a zero-filled heap buffer. Only for types whose all-zero bit pattern
/// is a valid value.
pub(crate) fn heap_zeroed<T>(buf: &mut HeapBuf) -> Option<&mut T> {
    let bytes = buf.as_mut_slice();
    let skew = bytes.as_ptr().align_offset(core::mem::align_of::<T>());
    if skew.checked_add(core::mem::size_of::<T>())? > bytes.len() {
        return None;
    }
    Some(unsafe { &mut *bytes.as_mut_ptr().add(skew).cast::<T>() })
}

/// Byte compare without `memcmp` (kernel-object gate).
fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= core::hint::black_box(*x ^ *y);
    }
    diff == 0
}

/// WPR1 bounds from the indexed register `0x100cd4` (nouveau `gm200_acr_wpr_check`: index 2
/// start, index 3 end). Measured on the M40 after a successful ACR: writing index `i` selects
/// it, and each read returns `data << 4 | index` and advances the index by one. Start and end
/// are in 4 KiB units; the end names the last 128 KiB block (0x598040 / 0x598060 for the
/// 256 KiB primary at 0x5_9804_0000).
pub(crate) fn wpr1_bounds(guard: &mut LockedGpuRegisters) -> Option<(u64, u64)> {
    guard.write(0x10_0cd4, 2).ok()?;
    let start = guard.read(0x10_0cd4).ok()?;
    let end = guard.read(0x10_0cd4).ok()?;
    if start & 0xf != 2 || end & 0xf != 3 {
        return None;
    }
    let start = u64::from(start >> 4) << 12;
    let end = (u64::from(end >> 4) << 12) + 0x1_ffff;
    (start != 0 && end > start).then_some((start, end))
}

/// True when the hardware WPR1 already covers exactly this region's primary copy: an ACR
/// earlier in this boot set it, the region is write-protected until a GPU reset or ACR
/// unload, and the ACR must not run again.
pub(crate) fn already_established(guard: &mut LockedGpuRegisters, region: &WprRegion) -> bool {
    matches!(wpr1_bounds(guard), Some((start, end))
        if start == region.primary && end == region.primary + u64::from(REGION_BYTES) - 1)
}

fn error_code(e: wpr_blob::Error) -> u32 {
    use wpr_blob::Error as E;
    match e {
        E::Entry(_) => 1,
        E::Image(_) => 2,
        E::Images(_) => 3,
        E::Netlist(_) => 4,
        E::Unpack(_) => 5,
        E::Record(_) => 6,
        E::RecordSize(_) => 7,
        E::Clients => 8,
        E::Output => 9,
        E::Scratch => 10,
        E::ImageBytes(_) => 11,
        E::Unsigned(_) => 12,
        E::Unsupported(_) => 13,
    }
}
