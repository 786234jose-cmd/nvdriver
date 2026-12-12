//! Kernel runtime for pre-GSP EVO v02_05 (`0x9570` / Maxwell2, Pascal) display bring-up:
//! PROM VBIOS DCB 4.x topology parsing, live PMGR I2C DDC/EDID probing, and `NV0073` control
//! dispatch.
//!
//! All mutable state lives in `.bss` (`EVO_TOPOLOGY`) guarded by `nv_rs_rm_api_lock` so kernel
//! stack frames stay well below the 1 KiB gate limit.

use core::ffi::c_void;
use core::ptr;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::display::DisplayProfile;
use nv_rs_core::gpu::display_outputs::read_prom_dcb_board_info_into;
use nv_rs_core::gpu::evo_v0205::PreGspDisplayTopology;
use nv_rs_core::gpu::registers::RegisterIo;

unsafe extern "C" {
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
}

static mut EVO_TOPOLOGY: PreGspDisplayTopology = PreGspDisplayTopology::empty();
static mut EVO_PCI: *mut c_void = ptr::null_mut();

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
fn family_from_boot0(boot0: u32) -> ArchFamily {
    match (boot0 >> 20) & 0x1ff {
        0x110..=0x11f => ArchFamily::Maxwell1,
        0x120..=0x12f => ArchFamily::Maxwell2,
        0x130..=0x13f => ArchFamily::Pascal,
        0x140..=0x14f => ArchFamily::Volta,
        _ => ArchFamily::Maxwell2,
    }
}

/// Initializes pre-GSP VBIOS DCB 4.x display topology from BAR0 PROM (`0x300000`) when display
/// hardware is not fused off (`(opt_display_fuse & 1) == 0`).
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`, and `pci` is a live mapped PCI device token for `gpu_id`.
#[inline(never)]
pub(crate) unsafe fn configure_pre_gsp_display(
    gpu_id: u32,
    pci: *mut c_void,
    boot0: u32,
    opt_display_fuse: u32,
) {
    unsafe {
        if pci.is_null() || (opt_display_fuse & 1) != 0 {
            return;
        }
        let arch = (boot0 >> 20) & 0x1ff;
        if !(0x110..=0x14f).contains(&arch) {
            return;
        }
        let family = family_from_boot0(boot0);
        let boot42_impl = (boot0 >> 20) & 0xf;
        let prof = DisplayProfile::for_chip(family, boot42_impl);
        let topo = &mut *ptr::addr_of_mut!(EVO_TOPOLOGY);
        topo.reset();
        let ok = read_prom_dcb_board_info_into(&mut topo.board, |addr| {
            let mut val = 0u32;
            let _ = nv_rs_pci_read32(pci, addr, &mut val);
            val
        });
        if ok {
            topo.finalize_init(gpu_id, family, u32::from(prof.max_heads));
            EVO_PCI = pci;
        } else {
            EVO_PCI = ptr::null_mut();
        }
    }
}

/// Clears pre-GSP display state when `gpu_id` is removed or unregistered.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`.
#[inline(never)]
pub(crate) unsafe fn unregister_pre_gsp_display(gpu_id: u32) {
    unsafe {
        let topo = &mut *ptr::addr_of_mut!(EVO_TOPOLOGY);
        if topo.initialized && topo.gpu_id == gpu_id {
            topo.reset();
            EVO_PCI = ptr::null_mut();
        }
    }
}

/// Dispatches `NV0073` RM control commands against live pre-GSP VBIOS DCB & PMGR I2C hardware.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`.
#[inline(never)]
pub(crate) unsafe fn try_handle_nv0073_ctrl(cmd: u32, params: &mut [u8]) -> Option<u32> {
    unsafe {
        let topo = &mut *ptr::addr_of_mut!(EVO_TOPOLOGY);
        let pci = EVO_PCI;
        if !topo.initialized || pci.is_null() {
            return None;
        }
        let mut io = EvoPciBar0 { pci };
        let mut delay = |us: u32| {
            let _ = crate::scheduling::LinuxScheduling.delay_us(us);
        };
        topo.handle_nv0073_ctrl(cmd, params, Some(&mut io), &mut delay)
    }
}
