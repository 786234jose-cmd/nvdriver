//! Pre-GSP EVO v02_05 (`0x9570` / `Maxwell2`, `Pascal`) display topology, live PMGR I2C
//! EDID probing, and `NV0073` (`DispCommon`) RM control dispatch.
//!
//! All `NV0073` command layouts and DCB 4.x / PMGR I2C rules match stock 580.178.04
//! (`nv-kernel.o_binary` & `nv-modeset-kernel.o_binary`).

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::display::DisplayProfile;
use crate::gpu::display::display_channels::{
    ctrl, DispSystemCapsFlags, Nv0073DfpGetInfoParams, Nv0073GetConnectorDataParams,
    Nv0073GetEdidV2Header, Nv0073GetNumHeadsParams, Nv0073GetSupportedDisplaysParams,
    Nv0073GetSupportedParams, Nv0073OrGetInfoParams, Nv0073SpecificGetTypeParams,
    Nv0073SpecificSetHdmiEnableParams, NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED, NV_OK,
};
use crate::gpu::display_outputs::{BoardDisplayInfo, DisplayOutput, MAX_BOARD_OUTPUTS};
use crate::gpu::pmgr_i2c::{self, EDID_BLOCK_BYTES, PMGR_I2C_MAX_PORTS};
use crate::gpu::registers::RegisterIo;
use crate::le::idx;

/// `NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS` (`0x0073011e`, 8 bytes).
pub const NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS: u32 = 0x0073_011e;
/// `NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER` (`0x00730295`, 12 bytes).
pub const NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER: u32 = 0x0073_0295;
/// `NV0073_CTRL_CMD_DFP_ASSIGN_SOR` (`0x00731152`, 80 bytes).
pub const NV0073_CTRL_CMD_DFP_ASSIGN_SOR: u32 = 0x0073_1152;

/// Maximum cached EDID payload per output (base block + up to 1 CTA-861 extension = 256 bytes).
pub const MAX_CACHED_EDID_BYTES: usize = 256;

const EDID_HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];

/// Validates a 128-byte EDID 1.x base block (standard 8-byte header and mod-256 checksum).
pub fn validate_edid_block0(block: &[u8]) -> bool {
    if block.len() < EDID_BLOCK_BYTES {
        return false;
    }
    if !idx::eq(&block[..8], &EDID_HEADER) {
        return false;
    }
    let mut sum = 0u8;
    let mut i = 0usize;
    while i < EDID_BLOCK_BYTES {
        sum = sum.wrapping_add(block[i]);
        i += 1;
    }
    sum == 0
}

/// Returns `true` if a validated EDID block 0 belongs to `out` (digital video input bit 7 of
/// byte 20 distinguishes DVI-D/HDMI/DP digital DFPs from analog CRT on shared DVI-I DDC buses).
pub fn edid_matches_output(out: &DisplayOutput, edid_block0: &[u8]) -> bool {
    if !validate_edid_block0(edid_block0) {
        return false;
    }
    let is_digital = (edid_block0[20] & 0x80) != 0;
    if out.is_crt() {
        !is_digital
    } else if out.is_tmds() || out.is_dp() || out.is_lvds() {
        is_digital
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct CachedEdidSlot {
    len: u16,
    data: [u8; MAX_CACHED_EDID_BYTES],
}

impl CachedEdidSlot {
    const fn empty() -> Self {
        Self {
            len: 0,
            data: [0; MAX_CACHED_EDID_BYTES],
        }
    }
}

/// Zero-allocation pre-GSP display topology & live DDC/EDID state for `NV0073` controls.
pub struct PreGspDisplayTopology {
    pub initialized: bool,
    pub gpu_id: u32,
    pub family: ArchFamily,
    pub num_heads: u32,
    pub active_head_mask: u32,
    pub board: BoardDisplayInfo,
    pub connected_mask: u32,
    pub active_mask: u32,
    pub hdmi_enabled_mask: u32,
    pub sor_assign: [u32; 4],
    edids: [CachedEdidSlot; MAX_BOARD_OUTPUTS],
    probe_buf: [u8; MAX_CACHED_EDID_BYTES],
}

impl PreGspDisplayTopology {
    pub const fn empty() -> Self {
        Self {
            initialized: false,
            gpu_id: 0,
            family: ArchFamily::Maxwell2,
            num_heads: 0,
            active_head_mask: 0,
            board: BoardDisplayInfo::empty(),
            connected_mask: 0,
            active_mask: 0,
            hdmi_enabled_mask: 0,
            sor_assign: [0; 4],
            edids: [CachedEdidSlot::empty(); MAX_BOARD_OUTPUTS],
            probe_buf: [0; MAX_CACHED_EDID_BYTES],
        }
    }

    /// Resets all topology and cached EDID state in place without placing a large temporary on stack.
    #[inline(never)]
    pub fn reset(&mut self) {
        self.initialized = false;
        self.gpu_id = 0;
        self.family = ArchFamily::Maxwell2;
        self.num_heads = 0;
        self.active_head_mask = 0;
        self.board.reset_empty();
        self.connected_mask = 0;
        self.active_mask = 0;
        self.hdmi_enabled_mask = 0;
        let mut s = 0usize;
        while s < self.sor_assign.len() {
            self.sor_assign[s] = 0;
            s += 1;
        }
        let mut i = 0usize;
        while i < MAX_BOARD_OUTPUTS {
            self.edids[i].len = 0;
            idx::zero(&mut self.edids[i].data);
            i += 1;
        }
    }

    /// Marks topology active after `self.board` has been populated from PROM DCB 4.x.
    pub fn finalize_init(&mut self, gpu_id: u32, family: ArchFamily, num_heads: u32) {
        let heads = num_heads.min(4);
        self.gpu_id = gpu_id;
        self.family = family;
        self.num_heads = heads;
        self.active_head_mask = if heads == 0 { 0 } else { (1u32 << heads) - 1 };
        self.connected_mask = 0;
        self.active_mask = 0;
        self.hdmi_enabled_mask = 0;
        let mut s = 0usize;
        while s < 4 {
            self.sor_assign[s] = 0;
            s += 1;
        }
        self.initialized = self.board.physical_display_mask() != 0;
    }

    /// Returns the bitmask of all physical connector outputs (excluding virtual WFD writeback).
    pub fn physical_display_mask(&self) -> u32 {
        self.board.physical_display_mask()
    }

    /// Returns the cached EDID bytes for output `idx`, if present.
    pub fn cached_edid(&self, idx: usize) -> Option<&[u8]> {
        let slot = self.edids.get(idx)?;
        let len = usize::from(slot.len);
        if len >= EDID_BLOCK_BYTES && len <= MAX_CACHED_EDID_BYTES {
            Some(&slot.data[..len])
        } else {
            None
        }
    }

    /// Probes live PMGR DDC I2C for every queried physical display bit in `query_mask`,
    /// deduplicating reads per physical PMGR I2C port (`0..10`) so shared-connector pairs
    /// (e.g., DVI-I TMDS + CRT or DP++ DP + TMDS) only issue one DDC transfer per port.
    #[inline(never)]
    pub fn probe_connect_state<R: RegisterIo, D: FnMut(u32)>(
        &mut self,
        regs: &mut R,
        delay_us: &mut D,
        query_mask: u32,
    ) -> u32 {
        let phys_mask = self.board.physical_display_mask();
        let target_mask = query_mask & phys_mask;
        if target_mask == 0 {
            return 0;
        }

        let mut port_edid_len = [0u16; PMGR_I2C_MAX_PORTS as usize];
        let mut connected = 0u32;

        // Probe one physical PMGR port at a time using `self.probe_buf` in `.bss`.
        let mut port = 0u32;
        while port < PMGR_I2C_MAX_PORTS {
            let mut port_needed = false;
            let mut i = 0usize;
            while i < self.board.outputs.output_count() && i < 32 {
                if ((target_mask >> i) & 1) != 0
                    && self.board.pmgr_i2c_port_for_output(i) == Some(port as u8)
                {
                    if let Some(out) = self.board.outputs.get(i) {
                        if !out.is_dp() {
                            port_needed = true;
                            break;
                        }
                    }
                }
                i += 1;
            }
            if port_needed {
                idx::zero(&mut self.probe_buf);
                let ok = match pmgr_i2c::snapshot_port(regs, port) {
                    Ok(snap) if snap.lines_idle_high() => {
                        match pmgr_i2c::i2c_read_edid(
                            regs,
                            port,
                            &mut self.probe_buf,
                            &mut *delay_us,
                        ) {
                            Ok(n)
                                if n >= EDID_BLOCK_BYTES
                                    && validate_edid_block0(&self.probe_buf) =>
                            {
                                port_edid_len[port as usize] = n.min(MAX_CACHED_EDID_BYTES) as u16;
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };

                let mut out_idx = 0usize;
                while out_idx < self.board.outputs.output_count() && out_idx < 32 {
                    let bit = 1u32 << out_idx;
                    if (target_mask & bit) != 0
                        && self.board.pmgr_i2c_port_for_output(out_idx) == Some(port as u8)
                    {
                        if let Some(out) = self.board.outputs.get(out_idx) {
                            if !out.is_dp() && ok && edid_matches_output(&out, &self.probe_buf) {
                                let copy_len = usize::from(port_edid_len[port as usize]);
                                idx::zero(&mut self.edids[out_idx].data);
                                idx::copy(
                                    &mut self.edids[out_idx].data[..copy_len],
                                    &self.probe_buf[..copy_len],
                                );
                                self.edids[out_idx].len = copy_len as u16;
                                connected |= bit;
                            } else if !out.is_dp() {
                                self.edids[out_idx].len = 0;
                            }
                        }
                    }
                    out_idx += 1;
                }
            }
            port += 1;
        }

        // Update only queried bits in cached `connected_mask`.
        self.connected_mask = (self.connected_mask & !target_mask) | connected;
        connected
    }

    /// Dispatches `NV0073` (`DispCommon`) RM controls backed by live pre-GSP VBIOS DCB and PMGR I2C.
    #[inline(never)]
    pub fn handle_nv0073_ctrl<R: RegisterIo, D: FnMut(u32)>(
        &mut self,
        cmd: u32,
        params: &mut [u8],
        regs: Option<&mut R>,
        delay_us: &mut D,
    ) -> Option<u32> {
        if !self.initialized || (cmd >> 16) != 0x0073 {
            return None;
        }
        let phys_mask = self.physical_display_mask();
        match cmd {
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2 => {
                if params.len() < 2 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let caps = DispSystemCapsFlags {
                    cap_b0_bit0: true,
                    cap_b0_bit4: true,
                    cap_b0_bit6: true,
                    cap_b0_bit7: true,
                    cap_b1_bit0: true,
                    cap_b1_bit1: true,
                    cap_b1_bit2: true,
                    cap_b1_bit3: true,
                    cap_b1_bit4: true,
                    cap_b1_bit5: true,
                    cap_b1_bit6_inverted: false,
                }
                .pack();
                params[0] = caps[0];
                params[1] = caps[1];
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS => {
                if params.len() < core::mem::size_of::<Nv0073GetNumHeadsParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let flags = idx::u32(params, 4);
                let num = DisplayProfile::count_heads(
                    self.num_heads,
                    self.active_head_mask,
                    (flags & 1) != 0,
                );
                idx::put_u32(params, 8, num);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS => {
                if params.len() < core::mem::size_of::<Nv0073GetSupportedDisplaysParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                if idx::u32(params, 0) != 0 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                idx::put_u32(params, 4, phys_mask);
                idx::put_u32(params, 8, self.board.ddc_display_mask() & phys_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED => {
                if params.len() < core::mem::size_of::<Nv0073GetSupportedParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                idx::put_u32(params, 4, phys_mask);
                idx::put_u32(params, 8, self.board.ddc_display_mask() & phys_mask);
                Some(NV_OK)
            }
            NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS => {
                if params.len() < 8 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                idx::put_u32(params, 4, self.board.boot_display_mask() & phys_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE => {
                if params.len() < 16 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let queried = idx::u32(params, 8);
                let connected = if let Some(io) = regs {
                    self.probe_connect_state(io, delay_us, queried)
                } else {
                    queried & self.connected_mask
                };
                idx::put_u32(params, 8, connected);
                idx::put_u32(params, 0x0c, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE => {
                let min_len =
                    crate::rmapi::abi::system_get_active_param_size(crate::rmapi::abi::current())
                        as usize;
                if params.len() < min_len {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                idx::put_u32(params, 0x0c, self.active_mask);
                if params.len() >= 20 {
                    idx::put_u32(params, 0x10, 0);
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_TYPE => {
                if params.len() < core::mem::size_of::<Nv0073SpecificGetTypeParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = idx::u32(params, 4);
                let Some((_, out)) = self.board.output_for_dpy_id(display_id) else {
                    idx::put_u32(params, 8, 0);
                    return Some(NV_ERR_INVALID_ARGUMENT);
                };
                if out.is_wfd() {
                    idx::put_u32(params, 8, 0);
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let disp_type = if out.is_crt() { 1u32 } else { 2u32 };
                idx::put_u32(params, 8, disp_type);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA => {
                let sz = core::mem::size_of::<Nv0073GetConnectorDataParams>();
                if params.len() < sz {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = idx::u32(params, 0);
                let display_id = idx::u32(params, 4);
                idx::zero(&mut params[..sz]);
                idx::put_u32(params, 0, sub_device);
                idx::put_u32(params, 4, display_id);
                let Some((_, out)) = self.board.output_for_dpy_id(display_id) else {
                    return Some(NV_OK);
                };
                if out.is_wfd() {
                    return Some(NV_OK);
                }
                idx::put_u32(params, 0x10, 1); // count
                idx::put_u32(params, 0x14, u32::from(out.entry.connector_index));
                let (conn_type, loc) = match out.connector {
                    Some(c) => (u32::from(c.connector_type), u32::from(c.location)),
                    None => (if out.is_crt() { 0x00 } else { 0x31 }, 0),
                };
                idx::put_u32(params, 0x18, conn_type);
                idx::put_u32(params, 0x1c, loc);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2 => {
                let hdr_sz = core::mem::size_of::<Nv0073GetEdidV2Header>();
                if params.len() < hdr_sz {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = idx::u32(params, 4);
                if Nv0073GetEdidV2Header::validate_single_display_id(display_id).is_err() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let Some((out_idx, _)) = self.board.output_for_dpy_id(display_id) else {
                    idx::put_u32(params, 8, 0);
                    return Some(NV_ERR_NOT_SUPPORTED);
                };
                if self.edids[out_idx].len == 0 {
                    if let Some(io) = regs {
                        let _ = self.probe_connect_state(io, delay_us, display_id);
                    }
                }
                let Some(edid) = self.cached_edid(out_idx) else {
                    idx::put_u32(params, 8, 0);
                    return Some(NV_ERR_NOT_SUPPORTED);
                };
                let avail = params.len().saturating_sub(hdr_sz);
                let copy_len = edid.len().min(avail);
                idx::copy(&mut params[hdr_sz..hdr_sz + copy_len], &edid[..copy_len]);
                idx::put_u32(params, 8, copy_len as u32);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO => {
                let sz = core::mem::size_of::<Nv0073OrGetInfoParams>();
                if params.len() < sz {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = idx::u32(params, 0);
                let display_id = idx::u32(params, 4);
                let Some((out_idx, out)) = self.board.output_for_dpy_id(display_id) else {
                    return Some(NV_ERR_NOT_SUPPORTED);
                };
                if out.is_wfd() {
                    return Some(NV_ERR_NOT_SUPPORTED);
                }
                idx::zero(&mut params[..sz]);
                idx::put_u32(params, 0, sub_device);
                idx::put_u32(params, 4, display_id);
                let or_index = if out.entry.or_mask != 0 {
                    out.entry.or_mask.trailing_zeros()
                } else {
                    0
                };
                let or_type = if out.is_crt() { 1u32 } else { 2u32 }; // 1=DAC, 2=SOR
                let proto = self.board.or_protocol_for_output(out_idx);
                idx::put_u32(params, 0x08, or_index);
                idx::put_u32(params, 0x0c, or_type);
                idx::put_u32(params, 0x10, proto);
                idx::put_u32(params, 0x14, 3); // dither type: off
                idx::put_u32(params, 0x18, 0xffff_ffff); // dither algo: unknown
                idx::put_u32(params, 0x1c, 0); // location: chip
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_DFP_GET_INFO => {
                let sz = core::mem::size_of::<Nv0073DfpGetInfoParams>();
                if params.len() < sz {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = idx::u32(params, 0);
                let display_id = idx::u32(params, 4);
                idx::zero(&mut params[..sz]);
                idx::put_u32(params, 0, sub_device);
                idx::put_u32(params, 4, display_id);
                let Some((_, out)) = self.board.output_for_dpy_id(display_id) else {
                    return Some(NV_OK);
                };
                if out.is_crt() || out.is_wfd() {
                    return Some(NV_OK);
                }
                let mut flags = ctrl::NV0073_CTRL_DFP_FLAGS_LANE_SINGLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR422_CAPABLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR444_CAPABLE;
                if out.entry.sor_link_mask == 3 {
                    // NV0073_CTRL_DFP_FLAGS_LINK_DUAL (2 << 20)
                    flags |= 2u32 << 20;
                } else {
                    flags |= ctrl::NV0073_CTRL_DFP_FLAGS_LINK_SINGLE;
                }
                if out.is_tmds() {
                    flags |= ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_CAPABLE
                        | ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_ALLOWED;
                }
                idx::put_u32(params, 8, flags);
                Some(NV_OK)
            }
            NV0073_CTRL_CMD_DFP_ASSIGN_SOR => {
                if params.len() < 80 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = idx::u32(params, 4);
                let exclude_mask = idx::u32(params, 8);
                let Some((_, out)) = self.board.output_for_dpy_id(display_id) else {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                };
                let avail = u32::from(out.entry.or_mask) & !exclude_mask & 0x0f;
                let sor = if avail != 0 {
                    avail.trailing_zeros() as usize
                } else if out.entry.or_mask != 0 {
                    (out.entry.or_mask.trailing_zeros() as usize).min(3)
                } else {
                    0
                };
                self.sor_assign[sor] = display_id;
                let mut s = 0usize;
                while s < 4 {
                    let off = 0x28 + s * 8;
                    if s == sor {
                        idx::put_u32(params, off, display_id);
                        idx::put_u32(params, off + 4, 1); // primary SOR
                    } else {
                        idx::put_u32(params, off, 0);
                        idx::put_u32(params, off + 4, 0);
                    }
                    s += 1;
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE => {
                if params.len() < core::mem::size_of::<Nv0073SpecificSetHdmiEnableParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = idx::u32(params, 4);
                if Nv0073GetEdidV2Header::validate_single_display_id(display_id).is_err() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                if params[8] != 0 {
                    self.hdmi_enabled_mask |= display_id;
                } else {
                    self.hdmi_enabled_mask &= !display_id;
                }
                Some(NV_OK)
            }
            NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER => {
                if params.len() < 12 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                Some(NV_OK)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::display_outputs::BoardOutputs;
    use nv_rs_abi::NvStatus;

    /// Real 128-byte EDID from EIZO S2431W attached to MSI GTX 980 Ti `DVI-I-1` (1920x1200@60Hz).
    const EIZO_S2431W_EDID: [u8; 128] = [
        0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x15, 0xc3, 0x87, 0x18, 0x01, 0x01, 0x01,
        0x01, 0x14, 0x11, 0x01, 0x03, 0x80, 0x34, 0x21, 0x78, 0xea, 0xef, 0x95, 0xa3, 0x54, 0x4c,
        0x9b, 0x26, 0x0f, 0x50, 0x54, 0xa1, 0x08, 0x00, 0xa9, 0x40, 0x81, 0x80, 0x81, 0x40, 0xb3,
        0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x28, 0x3c, 0x80, 0xa0, 0x70, 0xb0,
        0x23, 0x40, 0x30, 0x20, 0x36, 0x00, 0x07, 0x44, 0x21, 0x00, 0x00, 0x1a, 0x00, 0x00, 0x00,
        0xff, 0x00, 0x32, 0x30, 0x30, 0x33, 0x30, 0x30, 0x35, 0x37, 0x0a, 0x20, 0x20, 0x20, 0x20,
        0x00, 0x00, 0x00, 0xfd, 0x00, 0x3b, 0x3d, 0x1f, 0x4c, 0x11, 0x00, 0x0a, 0x20, 0x20, 0x20,
        0x20, 0x20, 0x20, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x53, 0x32, 0x34, 0x33, 0x31, 0x57, 0x0a,
        0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x00, 0xbf,
    ];

    /// Minimal PMGR bitbang I2C EEPROM slave responding at 7-bit address `0x50` on `active_port`.
    struct MockEdidI2c {
        ovr_reg: u32,
        edid: [u8; 128],
        prev_scl: bool,
        prev_sda: bool,
        phase: u8, // 0=idle, 1=addr, 2=write_off, 3=read_byte
        cur_byte: u8,
        bit_idx: u8,
        addr: u8,
        cur_off: usize,
        drive_sda_low: bool,
    }

    impl MockEdidI2c {
        fn new(active_port: u32, edid: [u8; 128]) -> Self {
            Self {
                ovr_reg: pmgr_i2c::PMGR_I2C_BASE
                    + active_port * pmgr_i2c::PMGR_I2C_STRIDE
                    + pmgr_i2c::OFF_OVERRIDE,
                edid,
                prev_scl: true,
                prev_sda: true,
                phase: 0,
                cur_byte: 0,
                bit_idx: 0,
                addr: 0,
                cur_off: 0,
                drive_sda_low: false,
            }
        }
    }

    impl RegisterIo for MockEdidI2c {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset != self.ovr_reg {
                return Ok(0);
            }
            let sda_in = if self.drive_sda_low {
                0
            } else {
                pmgr_i2c::OVERRIDE_SDA_IN
            };
            Ok(pmgr_i2c::OVERRIDE_SCL_IN | sda_in)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset != self.ovr_reg || (value & pmgr_i2c::OVERRIDE_SIGNALS_ENABLE) == 0 {
                return Ok(());
            }
            let scl = (value & pmgr_i2c::OVERRIDE_SCL_OUT) != 0;
            let sda = (value & pmgr_i2c::OVERRIDE_SDA_OUT) != 0;

            if self.prev_scl && scl && self.prev_sda && !sda {
                // START / repeated START
                self.phase = 1;
                self.bit_idx = 0;
                self.cur_byte = 0;
                self.drive_sda_low = false;
            } else if self.prev_scl && scl && !self.prev_sda && sda {
                // STOP
                self.phase = 0;
                self.drive_sda_low = false;
            } else if !self.prev_scl && scl {
                // Rising SCL edge
                match self.phase {
                    1 | 2 => {
                        if self.bit_idx < 8 {
                            self.cur_byte = (self.cur_byte << 1) | u8::from(sda);
                            self.bit_idx += 1;
                        } else {
                            self.bit_idx = 0;
                            if self.phase == 1 {
                                self.addr = self.cur_byte >> 1;
                                if (self.cur_byte & 1) != 0 && self.addr == pmgr_i2c::DDC_EDID_ADDR
                                {
                                    self.phase = 3;
                                    self.cur_byte = self.edid[self.cur_off & 0x7f];
                                    self.cur_off = (self.cur_off + 1) & 0x7f;
                                } else {
                                    self.phase = 2;
                                    self.cur_byte = 0;
                                }
                            } else {
                                if self.addr == pmgr_i2c::DDC_EDID_ADDR {
                                    self.cur_off = usize::from(self.cur_byte);
                                }
                                self.cur_byte = 0;
                            }
                        }
                    }
                    3 => {
                        if self.bit_idx < 8 {
                            self.bit_idx += 1;
                        } else if !sda {
                            // Master ACK -> prepare next byte
                            self.bit_idx = 0;
                            self.cur_byte = self.edid[self.cur_off & 0x7f];
                            self.cur_off = (self.cur_off + 1) & 0x7f;
                        } else {
                            self.phase = 0;
                        }
                    }
                    _ => {}
                }
            } else if self.prev_scl && !scl {
                // Falling SCL edge
                match self.phase {
                    1 | 2 => {
                        self.drive_sda_low = self.bit_idx == 8
                            && (self.phase == 2 || (self.cur_byte >> 1) == pmgr_i2c::DDC_EDID_ADDR);
                    }
                    3 => {
                        if self.bit_idx < 8 {
                            self.drive_sda_low = ((self.cur_byte >> (7 - self.bit_idx)) & 1) == 0;
                        } else {
                            self.drive_sda_low = false;
                        }
                    }
                    _ => {
                        self.drive_sda_low = false;
                    }
                }
            }
            self.prev_scl = scl;
            self.prev_sda = sda;
            Ok(())
        }
    }

    #[test]
    fn probes_gm200_980ti_dvi_i_digital_edid_and_excludes_crt_and_wfd() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm200-980ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5075;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let mut topo = PreGspDisplayTopology::empty();
        topo.board.outputs =
            BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM200 DCB");
        topo.finalize_init(0x0000_0800, ArchFamily::Maxwell2, 4);

        // Physical mask excludes output 9 (WFD writeback), keeping outputs 0..=8 (0x1ff).
        assert_eq!(topo.physical_display_mask(), 0x1ff);

        let mut io = MockEdidI2c::new(0, EIZO_S2431W_EDID);
        let mut delay = |_us: u32| {};

        // GET_SUPPORTED_DISPLAYS (0x00730107)
        let mut sup = [0u8; 12];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS,
                &mut sup,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&sup, 4), 0x1ff);

        // GET_CONNECT_STATE (0x00730108): only bit 0 (DVI-I TMDS) connects; bit 1 (CRT on same
        // I2C port 0) stays disconnected because EIZO S2431W EDID byte 20 has digital bit 7 set.
        let mut conn = [0u8; 16];
        idx::put_u32(&mut conn, 8, 0x1ff);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&conn, 8), 0x0001);

        // GET_CONNECTOR_DATA for bit 0 reports DVI-I (0x30), connector index 0.
        let mut cd = [0u8; 80];
        idx::put_u32(&mut cd, 4, 1);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                &mut cd,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&cd, 0x10), 1);
        assert_eq!(idx::u32(&cd, 0x18), 0x30);

        // GET_EDID_V2 returns the exact 128-byte EIZO S2431W EDID.
        let mut edid_req = [0u8; 16 + 256];
        idx::put_u32(&mut edid_req, 4, 1);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
                &mut edid_req,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&edid_req, 8), 128);
        assert_eq!(&edid_req[16..16 + 128], &EIZO_S2431W_EDID);

        // DFP_ASSIGN_SOR assigns SOR 0 for output 0 (`or_mask = 0x1`).
        let mut assign = [0u8; 80];
        idx::put_u32(&mut assign, 4, 1);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&assign, 0x28), 1);
        assert_eq!(idx::u32(&assign, 0x2c), 1);
    }
}
