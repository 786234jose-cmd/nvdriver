//! Pre-GSP EVO v02_05 (`0x9570` / `Maxwell2`, `Pascal`) display topology, live PMGR I2C
//! EDID probing, and `NV0073` (`DispCommon`) RM control dispatch.
//!
//! All `NV0073` command layouts and DCB 4.x / PMGR I2C rules match stock 580.178.04
//! (`nv-kernel.o_binary` & `nv-modeset-kernel.o_binary`).

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::display::display_channels::{
    ctrl, DispSystemCapsFlags, Nv0073DfpGetInfoParams, Nv0073GetConnectorDataParams,
    Nv0073GetEdidV2Header, Nv0073GetNumHeadsParams, Nv0073GetSupportedDisplaysParams,
    Nv0073GetSupportedParams, Nv0073OrGetInfoParams, Nv0073SpecificGetTypeParams,
    Nv0073SpecificSetHdmiEnableParams, NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED, NV_OK,
};
use crate::gpu::display::DisplayProfile;
use crate::gpu::display_outputs::{BoardDisplayInfo, DisplayOutput, MAX_BOARD_OUTPUTS};
use crate::gpu::pmgr_i2c::{self, EDID_BLOCK_BYTES, PMGR_I2C_MAX_PORTS};
use crate::gpu::registers::RegisterIo;
use crate::le::idx;

/// `NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS` (`0x0073011e`, 8 bytes).
pub const NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS: u32 = 0x0073_011e;
/// `NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER` (`0x00730295`, 20 bytes).
pub const NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER: u32 = 0x0073_0295;
/// `NV0073_CTRL_CMD_DFP_ASSIGN_SOR` (`0x00731152`, 80 bytes).
pub const NV0073_CTRL_CMD_DFP_ASSIGN_SOR: u32 = 0x0073_1152;

pub const NV_ERR_NOT_READY: u32 = 0x55;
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
    pub head_dpy: [u32; 4],
    pub head_pending_detach_dpy: [u32; 4],
    pub board: BoardDisplayInfo,
    pub connected_mask: u32,
    pub active_mask: u32,
    pub pending_detach_mask: u32,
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
            head_dpy: [0; 4],
            head_pending_detach_dpy: [0; 4],
            board: BoardDisplayInfo::empty(),
            connected_mask: 0,
            active_mask: 0,
            pending_detach_mask: 0,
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
        let mut h = 0usize;
        while h < self.head_dpy.len() {
            self.head_dpy[h] = 0;
            self.head_pending_detach_dpy[h] = 0;
            h += 1;
        }
        self.board.reset_empty();
        self.connected_mask = 0;
        self.active_mask = 0;
        self.pending_detach_mask = 0;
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
        self.active_head_mask = 0;
        let mut h = 0usize;
        while h < self.head_dpy.len() {
            self.head_dpy[h] = 0;
            self.head_pending_detach_dpy[h] = 0;
            h += 1;
        }
        self.connected_mask = 0;
        self.active_mask = 0;
        self.pending_detach_mask = 0;
        self.hdmi_enabled_mask = 0;
        let mut s = 0usize;
        while s < 4 {
            self.sor_assign[s] = 0;
            s += 1;
        }
        self.initialized = true;
    }

    fn recompute_head_masks(&mut self) {
        let mut head_mask = 0u32;
        let mut disp_mask = 0u32;
        let mut pending_mask = 0u32;
        let mut i = 0usize;
        while i < self.head_dpy.len() {
            if self.head_dpy[i] != 0 {
                head_mask |= 1u32 << i;
                disp_mask |= self.head_dpy[i];
            }
            pending_mask |= self.head_pending_detach_dpy[i];
            i += 1;
        }
        self.active_head_mask = head_mask;
        self.active_mask = disp_mask;
        self.pending_detach_mask = pending_mask;
    }

    fn release_unowned_sor(&mut self, dpy_mask: u32) {
        let owned_mask = self.active_mask | self.pending_detach_mask;
        let release_mask = dpy_mask & !owned_mask;
        if release_mask == 0 {
            return;
        }
        let mut s = 0usize;
        while s < self.sor_assign.len() {
            if self.sor_assign[s] != 0 && (self.sor_assign[s] & release_mask) != 0 {
                self.sor_assign[s] = 0;
            }
            s += 1;
        }
    }

    /// Updates active display/head tracking after an EVO head enable or detach completes.
    /// Releases SOR ownership when a head detaches (including after a failed in-place enable
    /// whose display identity was retained in `head_pending_detach_dpy`) and no other head
    /// actively or pending-detach owns that display.
    pub fn set_head_active(&mut self, head: u32, dpy_id: u32, active: bool) {
        let h = head as usize;
        if h >= self.head_dpy.len() {
            return;
        }
        let prev_dpy = self.head_dpy[h];
        let prev_pending = self.head_pending_detach_dpy[h];
        self.head_dpy[h] = if active { dpy_id } else { 0 };
        self.head_pending_detach_dpy[h] = 0;
        self.recompute_head_masks();
        self.release_unowned_sor(prev_dpy);
        self.release_unowned_sor(prev_pending);
    }

    /// Marks `head` inactive in `active_head_mask` / `active_mask` while retaining both any
    /// previous active display and the newly submitted `(submitted_dpy, sor)` in
    /// `head_pending_detach_dpy` / `pending_detach_mask` so `GET_ACTIVE` omits the failed
    /// display, `DFP_ASSIGN_SOR` keeps its SOR reserved against reassignment even when the
    /// head had no prior active display, and a subsequent confirmed detach releases it cleanly.
    pub fn clear_head_active_keep_sor(&mut self, head: u32, submitted_dpy: u32, sor: u32) {
        let h = head as usize;
        if h >= self.head_dpy.len() {
            return;
        }
        let prev_dpy = self.head_dpy[h];
        self.head_dpy[h] = 0;
        let pending = prev_dpy | submitted_dpy;
        if pending != 0 {
            self.head_pending_detach_dpy[h] |= pending;
        }
        if (sor as usize) < self.sor_assign.len()
            && self.sor_assign[sor as usize] == 0
            && submitted_dpy != 0
        {
            self.sor_assign[sor as usize] = submitted_dpy;
        }
        self.recompute_head_masks();
    }

    /// Returns `true` when the board's DCB version supports the SOR crossbar (`0x41`, `_nv000055rm`).
    #[inline]
    pub const fn has_sor_crossbar(&self) -> bool {
        self.board.outputs.dcb_version == 0x41
    }

    /// Returns the bitmask of all physical connector outputs (excluding virtual WFD writeback).
    pub fn physical_display_mask(&self) -> u32 {
        self.board.physical_display_mask()
    }

    /// Returns the bitmask of physical outputs supported by the pre-GSP PMGR I2C/TMDS path.
    /// Only TMDS outputs (DVI/HDMI and TMDS siblings of DP++) are advertised so KMS never
    /// exposes native DP, analog CRT/DAC, LVDS, or WFD outputs that EVO TMDS modeset rejects.
    pub fn supported_display_mask(&self) -> u32 {
        let mut mask = 0u32;
        let mut i = 0usize;
        while i < self.board.outputs.output_count() && i < 32 {
            if let Some(out) = self.board.outputs.get(i) {
                if out.is_tmds() {
                    mask |= 1u32 << i;
                }
            }
            i += 1;
        }
        mask
    }

    /// Returns the cached EDID bytes for output `idx`, if present.
    pub fn cached_edid(&self, idx: usize) -> Option<&[u8]> {
        let slot = self.edids.get(idx)?;
        let len = usize::from(slot.len);
        if (EDID_BLOCK_BYTES..=MAX_CACHED_EDID_BYTES).contains(&len) {
            Some(&slot.data[..len])
        } else {
            None
        }
    }

    /// Probes live PMGR DDC I2C for every queried physical display bit in `query_mask`,
    /// deduplicating reads per physical PMGR I2C port (`0..10`) so shared-connector pairs
    /// (e.g., DVI-I TMDS + CRT or DP++ DP + TMDS) only issue one DDC transfer per port.
    /// Failed observations preserve prior cached state for those ports; if at least one queried
    /// port was confirmed, publishes confirmed changes and returns `Ok(...)`, returning
    /// `Err(NV_ERR_NOT_READY)` only when every probed port failed.
    #[inline(never)]
    pub fn probe_connect_state<R: RegisterIo, D: FnMut(u32)>(
        &mut self,
        regs: &mut R,
        delay_us: &mut D,
        query_mask: u32,
    ) -> Result<u32, u32> {
        self.probe_connect_state_inner(regs, delay_us, query_mask, false)
            .map(|(connected, _)| connected)
    }

    #[inline(never)]
    fn probe_connect_state_inner<R: RegisterIo, D: FnMut(u32)>(
        &mut self,
        regs: &mut R,
        delay_us: &mut D,
        query_mask: u32,
        fast_presence: bool,
    ) -> Result<(u32, u32), u32> {
        let sup_mask = self.supported_display_mask();
        let target_mask = query_mask & sup_mask;
        if target_mask == 0 {
            return Ok((0, 0));
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PortProbe {
            Connected,
            FastConnected,
            Disconnected,
            Failed,
        }

        let mut port_edid_len = [0u16; PMGR_I2C_MAX_PORTS as usize];
        let mut updated_mask = 0u32;
        let mut connected_all = 0u32;
        let mut uncertain_mask = 0u32;
        let mut any_failed = false;
        let mut any_confirmed = false;

        // Probe one physical PMGR port at a time using `self.probe_buf` in `.bss`.
        let mut port = 0u32;
        while port < PMGR_I2C_MAX_PORTS {
            let mut port_needed = false;
            let mut port_has_connected_edid = false;
            let mut i = 0usize;
            while i < self.board.outputs.output_count() && i < 32 {
                let bit = 1u32 << i;
                if (target_mask & bit) != 0
                    && self.board.pmgr_i2c_port_for_output(i) == Some(port as u8)
                {
                    if let Some(out) = self.board.outputs.get(i) {
                        if !out.is_dp() {
                            port_needed = true;
                            if (self.connected_mask & bit) != 0
                                && usize::from(self.edids[i].len) >= EDID_BLOCK_BYTES
                            {
                                port_has_connected_edid = true;
                            }
                        }
                    }
                }
                i += 1;
            }
            if port_needed {
                idx::zero(&mut self.probe_buf);
                let outcome = match pmgr_i2c::snapshot_port(regs, port) {
                    Ok(snap) if snap.lines_idle_high() => {
                        let mut need_full_read = !(fast_presence && port_has_connected_edid);
                        let mut fast_probe_acked = false;
                        let mut fast_outcome = PortProbe::Failed;
                        if !need_full_read {
                            match pmgr_i2c::i2c_probe_addr(
                                regs,
                                port,
                                pmgr_i2c::DDC_EDID_ADDR,
                                &mut *delay_us,
                            ) {
                                pmgr_i2c::I2cProbeOutcome::Ack => {
                                    fast_probe_acked = true;
                                    // Verify the 18-byte EDID header + vendor/product/serial prefix
                                    // so a monitor swap between two non-forced polls refreshes the
                                    // cached EDID instead of keeping stale modes.
                                    let mut id_prefix = [0u8; 18];
                                    match pmgr_i2c::i2c_bitbang_read_bytes(
                                        regs,
                                        port,
                                        pmgr_i2c::DDC_EDID_ADDR,
                                        None,
                                        0,
                                        &mut id_prefix,
                                        &mut *delay_us,
                                    ) {
                                        Ok(()) => {
                                            let mut id_matches = true;
                                            let mut out_idx = 0usize;
                                            while out_idx < self.board.outputs.output_count()
                                                && out_idx < 32
                                            {
                                                let bit = 1u32 << out_idx;
                                                if (self.connected_mask & bit) != 0
                                                    && self.board.pmgr_i2c_port_for_output(out_idx)
                                                        == Some(port as u8)
                                                    && usize::from(self.edids[out_idx].len)
                                                        >= EDID_BLOCK_BYTES
                                                {
                                                    let mut b = 0usize;
                                                    while b < id_prefix.len() {
                                                        if self.edids[out_idx].data[b]
                                                            != id_prefix[b]
                                                        {
                                                            id_matches = false;
                                                            break;
                                                        }
                                                        b += 1;
                                                    }
                                                    if !id_matches {
                                                        break;
                                                    }
                                                }
                                                out_idx += 1;
                                            }
                                            if id_matches {
                                                fast_outcome = PortProbe::FastConnected;
                                            } else {
                                                // Confirmed monitor identity change: invalidate
                                                // cached EDID immediately so a failed follow-up
                                                // full read cannot keep serving the previous
                                                // monitor's EDID via GET_EDID_V2.
                                                let mut clear_idx = 0usize;
                                                while clear_idx < self.board.outputs.output_count()
                                                    && clear_idx < 32
                                                {
                                                    if self
                                                        .board
                                                        .pmgr_i2c_port_for_output(clear_idx)
                                                        == Some(port as u8)
                                                    {
                                                        self.edids[clear_idx].len = 0;
                                                    }
                                                    clear_idx += 1;
                                                }
                                                need_full_read = true;
                                            }
                                        }
                                        Err(_) => {
                                            // Sink already ACKed the address probe; treat any
                                            // prefix transaction/STOP error as uncertain so
                                            // cached state is preserved for retry.
                                            fast_outcome = PortProbe::Failed;
                                        }
                                    }
                                }
                                pmgr_i2c::I2cProbeOutcome::NoAck => {
                                    fast_outcome = PortProbe::Disconnected;
                                }
                                pmgr_i2c::I2cProbeOutcome::NoAckCleanupFailed => {
                                    // Sink NACKed before cleanup failed: invalidate stale cached
                                    // EDID so a replacement monitor never inherits it, while still
                                    // reporting a failed observation so cleanup errors are visible.
                                    let mut out_idx = 0usize;
                                    while out_idx < self.board.outputs.output_count()
                                        && out_idx < 32
                                    {
                                        if self.board.pmgr_i2c_port_for_output(out_idx)
                                            == Some(port as u8)
                                        {
                                            self.edids[out_idx].len = 0;
                                        }
                                        out_idx += 1;
                                    }
                                    fast_outcome = PortProbe::Failed;
                                }
                                pmgr_i2c::I2cProbeOutcome::Failed(_) => {
                                    fast_outcome = PortProbe::Failed;
                                }
                            }
                        }
                        if need_full_read {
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
                                    let expected_min = EDID_BLOCK_BYTES
                                        * (1 + usize::from(self.probe_buf[126].min(1)));
                                    if n < expected_min {
                                        PortProbe::Failed
                                    } else {
                                        port_edid_len[port as usize] =
                                            n.min(MAX_CACHED_EDID_BYTES) as u16;
                                        PortProbe::Connected
                                    }
                                }
                                Ok(_) | Err(pmgr_i2c::I2cError::NoAck) if !fast_probe_acked => {
                                    PortProbe::Disconnected
                                }
                                Ok(_) | Err(_) => PortProbe::Failed,
                            }
                        } else {
                            fast_outcome
                        }
                    }
                    // Stuck/busy DDC line (SDA or SCL held low) is an unconfirmed observation,
                    // not a confirmed unplug; preserve cached state so KMS can retry.
                    Ok(_) | Err(_) => PortProbe::Failed,
                };

                if outcome == PortProbe::Failed {
                    any_failed = true;
                    // Record ALL queried outputs on this failed port (both uncached and previously
                    // connected) so KMS retries them and DRM never refreshes a stale poll cache.
                    let mut out_idx = 0usize;
                    while out_idx < self.board.outputs.output_count() && out_idx < 32 {
                        let bit = 1u32 << out_idx;
                        if (target_mask & bit) != 0
                            && self.board.pmgr_i2c_port_for_output(out_idx) == Some(port as u8)
                        {
                            uncertain_mask |= bit;
                        }
                        out_idx += 1;
                    }
                } else if outcome == PortProbe::FastConnected {
                    any_confirmed = true;
                } else {
                    any_confirmed = true;
                    let ok = outcome == PortProbe::Connected;
                    // Update every physical output sharing this DDC port so sibling outputs
                    // (e.g. DVI-I CRT vs TMDS) never retain stale EDID/connect state when a sink
                    // changes, while only marking outputs in `sup_mask` connected.
                    let mut out_idx = 0usize;
                    while out_idx < self.board.outputs.output_count() && out_idx < 32 {
                        let bit = 1u32 << out_idx;
                        if self.board.pmgr_i2c_port_for_output(out_idx) == Some(port as u8) {
                            updated_mask |= bit;
                            if (sup_mask & bit) != 0 {
                                if let Some(out) = self.board.outputs.get(out_idx) {
                                    if ok && edid_matches_output(&out, &self.probe_buf) {
                                        let copy_len = usize::from(port_edid_len[port as usize]);
                                        idx::zero(&mut self.edids[out_idx].data);
                                        idx::copy(
                                            &mut self.edids[out_idx].data[..copy_len],
                                            &self.probe_buf[..copy_len],
                                        );
                                        self.edids[out_idx].len = copy_len as u16;
                                        connected_all |= bit;
                                    } else {
                                        self.edids[out_idx].len = 0;
                                    }
                                }
                            } else {
                                self.edids[out_idx].len = 0;
                            }
                        }
                        out_idx += 1;
                    }
                }
            }
            port += 1;
        }

        // Update all confirmed probed bits (including shared-port siblings) in cached `connected_mask`.
        self.connected_mask = (self.connected_mask & !updated_mask) | connected_all;
        if any_failed && !any_confirmed {
            Err(NV_ERR_NOT_READY)
        } else {
            Ok((self.connected_mask & target_mask, uncertain_mask))
        }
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
        let sup_mask = self.supported_display_mask();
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
                    cap_b1_bit3: self.has_sor_crossbar(), // OBJDISP +0x1916 CROSS_BAR_SUPPORTED (DCB 0x41 only)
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
                idx::put_u32(params, 4, sup_mask);
                idx::put_u32(params, 8, self.board.ddc_display_mask() & sup_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED => {
                if params.len() < core::mem::size_of::<Nv0073GetSupportedParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                idx::put_u32(params, 4, sup_mask);
                idx::put_u32(params, 8, self.board.ddc_display_mask() & sup_mask);
                Some(NV_OK)
            }
            NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS => {
                if params.len() < 8 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // DCB bit 22 is "boot device removed" and unused by stock DCB code (`_nv021843rm`);
                // report currently active supported displays rather than DCB bit 22.
                idx::put_u32(params, 4, self.active_mask & sup_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE => {
                if params.len() < 16 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let flags = idx::u32(params, 4);
                let queried = idx::u32(params, 8);
                let report_uncertain = (flags & EVO_GET_CONNECT_STATE_FLAG_REPORT_UNCERTAIN) != 0;
                if let Some(io) = regs {
                    let fast = (flags & EVO_GET_CONNECT_STATE_FLAG_FAST_PRESENCE) != 0;
                    match self.probe_connect_state_inner(io, delay_us, queried, fast) {
                        Ok((connected, uncertain)) => {
                            if report_uncertain {
                                idx::put_u32(params, 4, uncertain);
                            }
                            idx::put_u32(params, 8, connected);
                            idx::put_u32(params, 0x0c, if uncertain != 0 { 20 } else { 0 });
                            Some(NV_OK)
                        }
                        Err(status) => {
                            if report_uncertain {
                                idx::put_u32(params, 4, queried & sup_mask);
                            }
                            idx::put_u32(params, 8, queried & self.connected_mask);
                            idx::put_u32(params, 0x0c, 20);
                            Some(status)
                        }
                    }
                } else {
                    if report_uncertain {
                        idx::put_u32(params, 4, 0);
                    }
                    idx::put_u32(params, 8, queried & self.connected_mask);
                    idx::put_u32(params, 0x0c, 0);
                    Some(NV_OK)
                }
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
                let mut probe_err = None;
                if self.edids[out_idx].len == 0 {
                    if let Some(io) = regs {
                        if let Err(st) = self.probe_connect_state(io, delay_us, display_id) {
                            probe_err = Some(st);
                        }
                    }
                }
                let Some(edid) = self.cached_edid(out_idx) else {
                    idx::put_u32(params, 8, 0);
                    return Some(probe_err.unwrap_or(NV_ERR_NOT_SUPPORTED));
                };
                let buf_cap = params.len().saturating_sub(hdr_sz);
                let req_size = idx::u32(params, 8) as usize;
                let avail = if req_size > 0 {
                    buf_cap.min(req_size)
                } else {
                    buf_cap
                };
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
                let mut assigned_sor = None;
                let mut s = 0usize;
                while s < self.sor_assign.len() {
                    if self.sor_assign[s] == display_id {
                        assigned_sor = Some(s as u32);
                        break;
                    }
                    s += 1;
                }
                let or_index = if let Some(sor) = assigned_sor {
                    sor
                } else if out.entry.or_mask != 0 {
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
                // `_nv025237rm`: `sorExcludeMask` is a u8 at +0x08; zero both lists and
                // `reservedSorMask` (+0x48) up front.
                let exclude_mask = u32::from(params[8]) & 0x0f;
                idx::zero(&mut params[0x0c..80]);

                if display_id == 0 {
                    let mut s = 0usize;
                    while s < 4 {
                        let dpy = self.sor_assign[s];
                        // Populate both `sorAssignList` (+0x18) and `sorAssignListWithTag` (+0x28).
                        idx::put_u32(params, 0x18 + s * 4, dpy);
                        let off = 0x28 + s * 8;
                        idx::put_u32(params, off, dpy);
                        idx::put_u32(params, off + 4, u32::from(dpy != 0));
                        s += 1;
                    }
                    return Some(NV_OK);
                }
                if !self.has_sor_crossbar() {
                    return Some(NV_ERR_NOT_SUPPORTED);
                }
                let Some((_, out)) = self.board.output_for_dpy_id(display_id) else {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                };
                if out.is_crt() || out.is_wfd() || out.entry.or_mask == 0 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // Build bitmask of SORs currently owned by another active or pending-detach display.
                let reserved_mask = self.active_mask | self.pending_detach_mask;
                let mut busy_sor_mask = 0u32;
                let mut existing_sor = None;
                let mut s = 0usize;
                while s < 4 {
                    let owner = self.sor_assign[s];
                    if owner == display_id {
                        existing_sor = Some(s);
                    } else if owner != 0 && (reserved_mask & owner) != 0 {
                        busy_sor_mask |= 1u32 << s;
                    }
                    s += 1;
                }
                // Keep existing SOR if still allowed; refuse reassigning an active or
                // pending-detach display's SOR while hardware still drives it.
                let free_mask = 0x0f & !exclude_mask & !busy_sor_mask;
                let chosen = if let Some(s) = existing_sor {
                    if (exclude_mask & (1u32 << s)) == 0 {
                        Some(s)
                    } else if (reserved_mask & display_id) != 0 {
                        None
                    } else {
                        pick_sor(free_mask, out.entry.or_mask)
                    }
                } else {
                    pick_sor(free_mask, out.entry.or_mask)
                };
                let Some(sor) = chosen else {
                    return Some(NV_ERR_INSUFFICIENT_RESOURCES);
                };
                // Clear any previous SOR slot held by this display_id before assigning `sor`.
                s = 0;
                while s < 4 {
                    if self.sor_assign[s] == display_id && s != sor {
                        self.sor_assign[s] = 0;
                    }
                    s += 1;
                }
                self.sor_assign[sor] = display_id;
                s = 0;
                while s < 4 {
                    let dpy = self.sor_assign[s];
                    idx::put_u32(params, 0x18 + s * 4, dpy);
                    let off = 0x28 + s * 8;
                    idx::put_u32(params, off, dpy);
                    idx::put_u32(params, off + 4, u32::from(dpy != 0));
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
                Some(NV_ERR_NOT_SUPPORTED)
            }
            NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER => {
                if params.len() < 20 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                Some(NV_ERR_NOT_SUPPORTED)
            }
            _ => None,
        }
    }
}

// ============================================================================
// Maxwell GMMU V1 BAR1 Identity Mapping (580.178.04 REA)
// ============================================================================

/// `NV_PBUS_BAR0_WINDOW` (`0x001700`) — selects 64 KiB VRAM window at `NV_PRAMIN` (`0x700000`).
pub const REG_PBUS_BAR0_WINDOW: u32 = 0x001700;
/// `NV_PBUS_BAR1_BLOCK` (`0x001704`) — BAR1 instance block pointer & mode (`_nv039290rm`).
pub const REG_PBUS_BAR1_BLOCK: u32 = 0x001704;
/// `NV_PBUS_BIND_STATUS` (`0x001710`) — poll bits `[1:0] == 0` after binding `0x1704`.
pub const REG_PBUS_BIND_STATUS: u32 = 0x001710;
/// `NV_PRAMIN` BAR0 base (`0x700000`, 1 MiB aperture).
pub const REG_PRAMIN_BASE: u32 = 0x700000;
/// `NV_PFB_PRI_MMU_CTRL` (`0x100c80`) — bit 0: big page size (0=128K, 1=64K); bit 15: inv done.
pub const REG_PFB_PRI_MMU_CTRL: u32 = 0x100c80;
/// `NV_PFB_PRI_MMU_INVALIDATE_PDB` (`0x100cb8`) — `_nv040940rm`.
pub const REG_PFB_PRI_MMU_INVALIDATE_PDB: u32 = 0x100cb8;
/// `NV_PFB_PRI_MMU_INVALIDATE` (`0x100cbc`) — `_nv040663rm`.
pub const REG_PFB_PRI_MMU_INVALIDATE: u32 = 0x100cbc;
/// BAR1 MMU TLB invalidate trigger (`TRIGGER | ALL_VA | HUBTLB_ONLY`, `bar1_setup.rs`).
pub const MMU_INVALIDATE_BAR1: u32 = 0x8000_0005;
/// `NV_PFB_PRI_MMU_CTRL` bit 15 (`INVALIDATE_DONE`, `_nv040663rm` `test $0x80, %ah`).
pub const MMU_CTRL_INVALIDATE_DONE: u32 = 0x8000;

/// Encodes a Maxwell GMMU V1 big-page PDE (`_nv040765rm` + `_nv040763rm`) pointing to a
/// VIDMEM big-page table covering 128 MiB (`size = 0` FULL, `aperture_big = 1` VIDMEM,
/// `aperture_small = 0` INVALID).
#[inline]
pub const fn v1_pde_big_vidmem(pt_phys: u64) -> [u32; 2] {
    let dw0 = ((((pt_phys >> 12) as u32) & 0x0fff_ffff) << 4) | 1;
    [dw0, 0]
}

/// Encodes a Maxwell GMMU V1 VIDMEM RW pitch PTE (`_nv040780rm` + `_nv040773rm`):
/// `dw0 = ((phys >> 12) << 4) | VALID(1)`, `dw1 = volatile ? 1 : 0` (`aperture=0` VIDMEM, `kind=0`).
#[inline]
pub const fn v1_pte_vidmem(phys: u64, volatile: bool) -> [u32; 2] {
    let dw0 = ((((phys >> 12) as u32) & 0x0fff_ffff) << 4) | 1;
    let dw1 = if volatile { 1 } else { 0 };
    [dw0, dw1]
}

/// Encodes Maxwell GMMU V1 instance block words at `+0x200..+0x20c` (`_nv040835rm` + `_nv040839rm`):
/// `[pdb_lo, pdb_hi, va_limit_lo, va_limit_hi]`, targeting VIDMEM (`aperture = 0`).
#[inline]
pub const fn v1_inst_block_words(pdb_phys: u64, va_limit_bytes: u64) -> [u32; 4] {
    let limit = if va_limit_bytes > 0 {
        (va_limit_bytes - 1) | 0xfff
    } else {
        0xfff
    };
    let pdb_lo = (pdb_phys as u32) & !0xfff;
    let pdb_hi = ((pdb_phys >> 32) as u32) & 0xff;
    [pdb_lo, pdb_hi, limit as u32, (limit >> 32) as u32]
}

/// Encodes `NV_PBUS_BAR1_BLOCK` (`0x1704`) bind word for a VIDMEM instance block (`_nv039290rm`).
#[inline]
pub const fn bar1_block_bind_vidmem(inst_phys: u64) -> u32 {
    0x8000_0000 | (((inst_phys >> 12) as u32) & 0x0fff_ffff)
}

/// Encodes `NV_PBUS_BAR1_BLOCK` (`0x1704`) unbind mask (`_nv039617rm`).
#[inline]
pub const fn bar1_block_unbind(cur: u32) -> u32 {
    cur & 0x4fff_ffff
}

/// Encodes `NV_PFB_PRI_MMU_INVALIDATE_PDB` (`0x100cb8`) for a VIDMEM PDB (`_nv040940rm`).
#[inline]
pub const fn mmu_invalidate_pdb_vidmem(pdb_phys: u64) -> u32 {
    (((pdb_phys >> 12) as u32) & 0x0fff_ffff) << 4
}

// ============================================================================
// EVO v02_05 (NV9570) PDISP Hardware Runtime Encoders & State (580.178.04 REA)
// ============================================================================

/// `NV_PDISP_DSI_INST_MEM0` (`0x610010`) — `_nv025112rm`.
pub const REG_PDISP_DSI_INST_MEM0: u32 = 0x610010;
/// `NV_PDISP_DSI_RM_INTR_DISPATCH` (`0x610088`).
pub const REG_PDISP_DSI_RM_INTR_DISPATCH: u32 = 0x610088;
/// `NV_PDISP_DSI_RM_INTR_EN0_AWAKEN` (`0x6100a0`).
pub const REG_PDISP_DSI_RM_INTR_EN0_AWAKEN: u32 = 0x6100a0;
/// `NV_PDISP_DSI_RM_INTR_SV` (`0x6100ac`, W1C: bit0=SV1, bit1=SV2, bit2=SV3) — `_nv024491rm`.
pub const REG_PDISP_DSI_RM_INTR_SV: u32 = 0x6100ac;
/// `NV_PDISP_DSI_RM_INTR_EN0_SV` (`0x6100b0`, `0x307`) — `_nv023114rm`.
pub const REG_PDISP_DSI_RM_INTR_EN0_SV: u32 = 0x6100b0;
/// `NV_PDISP_DSI_SUPERVISOR_MAIN` (`0x6101d0`, bit 31 = `RESTART_TRIGGER`) — `_nv022940rm`.
pub const REG_PDISP_DSI_SUPERVISOR_MAIN: u32 = 0x6101d0;
/// `NV_PDISP_DSI_SUPERVISOR_HEAD(h)` (`0x6101d4 + h * 0x800`) — `_nv024208rm`.
pub const REG_PDISP_DSI_SUPERVISOR_HEAD0: u32 = 0x6101d4;
/// `NV_PDISP_CHNCTL_CORE` (`0x610490`) — `_nv023280rm`.
pub const REG_PDISP_CHNCTL_CORE: u32 = 0x610490;
/// `NV_PDISP_CHNCTL_BASE(h)` (`0x6104a0 + h * 0x10`) — `_nv023280rm`.
pub const REG_PDISP_CHNCTL_BASE0: u32 = 0x6104a0;
/// `NV_PDISP_CHNCTL_CURS(h)` (`0x610560 + h * 0x10`) — `_nv023280rm`.
pub const REG_PDISP_CHNCTL_CURS0: u32 = 0x610560;
/// `NV_PDISP_PBBASE(ch)` (`0x610494 + ch * 0x10`, `ch in 0..=8`) — `_nv023498rm`.
pub const REG_PDISP_PBBASE_CORE: u32 = 0x610494;
/// `NV_PDISP_SUBDEV(ch)` (`0x610498 + ch * 0x10`).
pub const REG_PDISP_SUBDEV_CORE: u32 = 0x610498;
/// `NV_PDISP_CLIENT_ID(ch)` (`0x61049c + ch * 0x10`).
pub const REG_PDISP_CLIENT_ID_CORE: u32 = 0x61049c;
/// `NV_PDISP_CLK_REM_VPLL(h)` (`0x612200 + h * 0x800`).
pub const REG_PDISP_CLK_REM_VPLL0: u32 = 0x612200;
/// `NV_PDISP_CLK_REM_SOR(s)` (`0x612300 + s * 0x800`).
pub const REG_PDISP_CLK_REM_SOR0: u32 = 0x612300;
/// `NV_PDISP_VPLL_CFG(h)` (`0x614140 + h * 0x800`) — `_nv020442rm`.
pub const REG_PDISP_VPLL0_CFG: u32 = 0x614140;
/// `NV_PDISP_VPLL_COEFF(h)` (`0x614144 + h * 0x800`).
pub const REG_PDISP_VPLL0_COEFF: u32 = 0x614144;
/// `NV_PDISP_VPLL_CFG2(h)` (`0x61414c + h * 0x800`).
pub const REG_PDISP_VPLL0_CFG2: u32 = 0x61414c;
/// `NV_PDISP_VPLL_SSD0(h)` (`0x614150 + h * 0x800`, bits `[31:16]` = `SDM_DIN`).
pub const REG_PDISP_VPLL0_SSD0: u32 = 0x614150;
/// `NV_PDISP_RG_DPCA(h)` (`0x616340 + h * 0x800`, bits `[31:16]` frame counter, `[15:0]` line).
pub const REG_PDISP_RG0_DPCA: u32 = 0x616340;
/// `NV_PDISP_SOR_PWR(s)` (`0x61c004 + s * 0x800`) — `_nv057037rm`.
pub const REG_PDISP_SOR0_PWR: u32 = 0x61c004;
/// `NV_PDISP_SOR_PLL0(s)` (`0x61c00c + s * 0x800`) — `_nv056929rm` + GM200 VBIOS IED.
pub const REG_PDISP_SOR0_PLL0: u32 = 0x61c00c;
/// `NV_PDISP_SOR_PLL1(s)` (`0x61c010 + s * 0x800`).
pub const REG_PDISP_SOR0_PLL1: u32 = 0x61c010;
/// `NV_PDISP_SOR_PLL2(s)` (`0x61c014 + s * 0x800`) — `_nv025760rm`.
pub const REG_PDISP_SOR0_PLL2: u32 = 0x61c014;
/// `NV_PDISP_SOR_PLL3(s)` (`0x61c018 + s * 0x800`) — `_nv057028rm`.
pub const REG_PDISP_SOR0_PLL3: u32 = 0x61c018;
/// `NV_PDISP_SOR_LANE_SEQ_CTL(s)` (`0x61c080 + s * 0x800`).
pub const REG_PDISP_SOR0_LANE_SEQ_CTL: u32 = 0x61c080;
/// EVO user-area BAR0 base (`0x640000`, stride `0x1000` per channel).
pub const REG_PDISP_USER_BASE: u32 = 0x640000;

/// EVO v02_05 Display Instance Memory total size (32 KiB, 64 KiB aligned; `_nv037476rm`).
pub const EVO_INSTMEM_BYTES: u64 = 0x8000;
/// EVO v02_05 Hash Table entries (512 × 8 bytes = 4 KiB at instmem `+0x0000`).
pub const EVO_HASH_ENTRIES: usize = 512;
/// First 16-byte index in EVO instmem for ContextDMA descriptors (`0x1000 >> 4 = 0x100`).
pub const EVO_CTXDMA_FIRST_IDX: u32 = 0x100;

/// Physical aperture encoding for EVO Display Instance Memory, PBBASE, and ContextDMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EvoAperture {
    VidMem = 1,
    SysCoh = 2,
    SysNonCoh = 3,
}

impl EvoAperture {
    /// Target bits `[1:0]` for EVO ContextDMA descriptor `w0` (`_nv037462rm`: 1=VIDMEM, 2=SYS_NONCOH, 3=SYS_COH).
    #[inline]
    pub const fn ctxdma_target(self) -> u32 {
        match self {
            Self::VidMem => 1,
            Self::SysNonCoh => 2,
            Self::SysCoh => 3,
        }
    }

    /// Target bits `[1:0]` for `NV_PDISP_DSI_INST_MEM0` (`0x610010`) and `PBBASE` (`0x610494`).
    #[inline]
    pub const fn reg_target(self) -> u32 {
        self as u32
    }
}

/// Encodes `NV_PDISP_DSI_INST_MEM0` (`0x610010`) — `_nv025112rm`.
/// `phys_64k` must be 64 KiB aligned.
#[inline]
pub const fn evo_inst_mem0_reg(phys_64k: u64, target: EvoAperture) -> u32 {
    ((((phys_64k >> 16) as u32) & 0x00ff_ffff) << 8) | target.reg_target() | 0x8
}

/// Computes the exact 9-bit EVO v02_05 hash table bucket index (`_nv037479rm`).
#[inline]
pub const fn evo_hash_index(h_ctxdma: u32, client: u32, chn_num: u32) -> u32 {
    let p1 = ((chn_num >> 4) & 1) | ((client >> 9) & 0x1f);
    let p2 = ((chn_num << 5) & 0x1e0) | (h_ctxdma >> 27);
    let p3 = client & 0x1ff;
    let p4 = ((h_ctxdma >> 18) ^ (h_ctxdma >> 9) ^ h_ctxdma) & 0x1ff;
    (p1 ^ p2 ^ p3 ^ p4) & 0x1ff
}

/// Encodes an 8-byte EVO v02_05 hash table entry (`_nv037470rm` / `_nv037460rm`).
/// `inst_32b_idx` is the ContextDMA offset inside Display Instance Memory in 32-byte units (`byte_off >> 5`).
#[inline]
pub const fn evo_hash_entry(
    h_ctxdma: u32,
    client: u32,
    chn_num: u32,
    inst_32b_idx: u32,
) -> [u32; 2] {
    let w0 = h_ctxdma;
    let w1 = (client & 0x3fff) | ((inst_32b_idx << 14) & 0x07ff_c000) | (chn_num << 27);
    [w0, w1]
}

/// Internal flag on `NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE` requesting a lightweight
/// address-ACK presence check for already-connected ports with cached EDIDs during periodic polls.
pub const EVO_GET_CONNECT_STATE_FLAG_FAST_PRESENCE: u32 = 0x8000_0000;
/// Internal flag on `NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE` requesting that `params.flags`
/// receive the bitmask of queried displays whose DDC probe failed without cached connection state.
pub const EVO_GET_CONNECT_STATE_FLAG_REPORT_UNCERTAIN: u32 = 0x4000_0000;

/// Picks the preferred free SOR matching `or_mask` first, falling back to the lowest free SOR.
#[inline]
const fn pick_sor(free_mask: u32, or_mask: u8) -> Option<usize> {
    let pref = free_mask & (or_mask as u32);
    if pref != 0 {
        Some(pref.trailing_zeros() as usize)
    } else if free_mask != 0 {
        Some(free_mask.trailing_zeros() as usize)
    } else {
        None
    }
}

/// Encodes a 24-byte (6 dword) EVO v02_05 ContextDMA descriptor (`_nv037462rm`).
/// Returns `None` if `phys_base + limit` exceeds the 40-bit hardware DMA address width.
#[inline]
pub const fn evo_ctxdma_descriptor(
    target: EvoAperture,
    phys_base: u64,
    limit: u64,
    pte_kind: u8,
) -> Option<[u32; 6]> {
    let Some(end) = phys_base.checked_add(limit) else {
        return None;
    };
    if (end >> 40) != 0 {
        return None;
    }
    let w0 = target.ctxdma_target()
        | 0x08 /* BIG_PAGE default */
        | 0x40 /* PHYS_VALID */
        | ((pte_kind as u32) << 20);
    let w1 = (phys_base >> 8) as u32;
    let w2 = (end >> 8) as u32;
    Some([w0, w1, w2, 0, 0, 0])
}

/// Encodes `NV_PDISP_PBBASE` (`0x610494 + ch * 0x10`) for a 4 KiB pushbuffer ring
/// (`_nv022648rm` / `_nv023498rm`: target `1=VIDMEM, 2=SYS_NONCOH, 3=SYS_COH`).
/// Returns `None` if `pb_phys` is not 4 KiB-aligned or exceeds the 40-bit hardware field.
#[inline]
pub const fn evo_pbbase_reg(pb_phys: u64, target: EvoAperture) -> Option<u32> {
    if (pb_phys & 0xfff) != 0 || (pb_phys >> 40) != 0 {
        return None;
    }
    Some(((((pb_phys >> 12) as u32) & 0x0fff_ffff) << 4) | target.ctxdma_target())
}

/// EVO v02_05 channel descriptor returned by [`evo_channel_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoChannelInfo {
    pub chn_num: u32,
    pub chnctl_reg: u32,
    pub is_dma: bool,
    pub is_core: bool,
}

/// Maps an EVO v02_05 RM channel class + instance to its hardware channel number and `CHNCTL` BAR0 offset.
#[inline]
pub const fn evo_channel_info(ch_class: u32, instance: u32) -> Option<EvoChannelInfo> {
    match ch_class {
        0x947d | 0x957d | 0x977d | 0x987d => Some(EvoChannelInfo {
            chn_num: 0,
            chnctl_reg: REG_PDISP_CHNCTL_CORE,
            is_dma: true,
            is_core: true,
        }),
        0x927c if instance < 4 => Some(EvoChannelInfo {
            chn_num: 1 + instance,
            chnctl_reg: REG_PDISP_CHNCTL_BASE0 + instance * 0x10,
            is_dma: true,
            is_core: false,
        }),
        0x917a if instance < 4 => Some(EvoChannelInfo {
            chn_num: 0x11 + instance,
            chnctl_reg: REG_PDISP_CHNCTL_CURS0 + instance * 0x10,
            is_dma: false,
            is_core: false,
        }),
        _ => None,
    }
}

/// Supported GM200 VPLL pixel clock range in kHz.
pub const EVO_VPLL_MIN_PCLK_KHZ: u32 = 20_000;
pub const EVO_VPLL_MAX_PCLK_KHZ: u32 = 600_000;

/// Maxwell GM200 VPLL fractional coefficients for `NV_PDISP_VPLL_COEFF` (`0x614144`) and
/// `NV_PDISP_VPLL_SSD0` (`0x614150`) from 27 MHz XTAL reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoVpllCoeffs {
    pub m: u8,
    pub n: u8,
    pub pl: u8,
    pub sdm_din: i16,
}

impl EvoVpllCoeffs {
    /// Computes VPLL `(M, N, PL, SDM_DIN)` for `pclk_khz` from a 27_000 kHz XTAL, keeping
    /// VCO inside `[600_000, 1_400_000]` kHz (GM200 VPLL spec). Returns `None` if `pclk_khz`
    /// is outside `[EVO_VPLL_MIN_PCLK_KHZ, EVO_VPLL_MAX_PCLK_KHZ]`.
    ///
    /// Hardware formula verified against live GM200 (`0x614144 = 0x00072701`, `0x614150 = 0x0da10000`
    /// -> `27_000 * (39 + 0.5 + 3489/8192) / (1 * 7) = 154_000.0 kHz`):
    /// `f_out = 27_000 * (N + 0.5 + SDM_DIN / 8192) / (M * PL)`.
    pub const fn try_compute(pclk_khz: u32) -> Option<Self> {
        if pclk_khz < EVO_VPLL_MIN_PCLK_KHZ || pclk_khz > EVO_VPLL_MAX_PCLK_KHZ {
            return None;
        }
        let pclk = pclk_khz;
        let target_vco: u64 = 1_080_000;
        let mut pl = (target_vco / (pclk as u64)) as u32;
        if pl < 2 {
            pl = 2;
        }
        if pl > 63 {
            pl = 63;
        }
        let vco_khz = (pclk as u64) * (pl as u64);
        // If vco_khz < 640_000 and pl < 63, bump pl by 1.
        let (pl, vco_khz) = if vco_khz < 640_000 && pl < 63 {
            let pl2 = pl + 1;
            (pl2, (pclk as u64) * (pl2 as u64))
        } else {
            (pl, vco_khz)
        };
        let m: u32 = 1;
        // Scale by 8192: n_scaled = round(vco_khz * m * 8192 / 27_000)
        let n_scaled = (vco_khz * (m as u64) * 8192 + 13_500) / 27_000;
        // Hardware adds +0.5 (= +4096) before SDM_DIN, with SDM_DIN in [-4096, 4095].
        let n = (n_scaled / 8192) as u32;
        let rem = (n_scaled % 8192) as i32;
        let sdm_din = (rem - 4096) as i16;
        Some(Self {
            m: m as u8,
            n: n as u8,
            pl: pl as u8,
            sdm_din,
        })
    }

    #[inline]
    pub const fn coeff_reg(self) -> u32 {
        (self.m as u32) | ((self.n as u32) << 8) | ((self.pl as u32) << 16)
    }

    #[inline]
    pub const fn ssd0_reg(self) -> u32 {
        ((self.sdm_din as u16) as u32) << 16
    }

    /// Resulting pixel clock in kHz for verification.
    #[inline]
    pub const fn actual_khz(self) -> u32 {
        let num = 27_000i64 * ((self.n as i64) * 8192 + 4096 + (self.sdm_din as i64));
        let den = (self.m as i64) * (self.pl as i64) * 8192;
        ((num + den / 2) / den) as u32
    }
}

pub const EVO_MAX_MEM_HANDLES: usize = 128;
pub const EVO_MAX_CTXDMA_HANDLES: usize = 128;
pub const EVO_MAX_CHANNELS: usize = 16;

#[derive(Clone, Copy)]
pub struct EvoMemEntry {
    pub in_use: bool,
    pub h_client: u32,
    pub h_memory: u32,
    pub phys_addr: u64,
    pub size: u64,
    pub target: EvoAperture,
    pub pte_kind: u8,
}

impl EvoMemEntry {
    pub const fn empty() -> Self {
        Self {
            in_use: false,
            h_client: 0,
            h_memory: 0,
            phys_addr: 0,
            size: 0,
            target: EvoAperture::VidMem,
            pte_kind: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct EvoCtxDmaEntry {
    pub in_use: bool,
    pub h_client: u32,
    pub h_ctxdma: u32,
    pub h_memory: u32,
    pub phys_base: u64,
    pub limit: u64,
    pub target: EvoAperture,
    pub pte_kind: u8,
    pub inst_16b_idx: u32,
}

impl EvoCtxDmaEntry {
    pub const fn empty() -> Self {
        Self {
            in_use: false,
            h_client: 0,
            h_ctxdma: 0,
            h_memory: 0,
            phys_base: 0,
            limit: 0,
            target: EvoAperture::VidMem,
            pte_kind: 0,
            inst_16b_idx: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct EvoChannelEntry {
    pub in_use: bool,
    pub alloc_quarantined: bool,
    pub h_client: u32,
    pub h_channel: u32,
    pub ch_class: u32,
    pub instance: u32,
    pub chn_num: u32,
    pub chnctl_reg: u32,
    pub is_dma: bool,
}

impl EvoChannelEntry {
    pub const fn empty() -> Self {
        Self {
            in_use: false,
            alloc_quarantined: false,
            h_client: 0,
            h_channel: 0,
            ch_class: 0,
            instance: 0,
            chn_num: 0,
            chnctl_reg: 0,
            is_dma: false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct EvoHashSlot {
    pub in_use: bool,
    pub chn_num: u8,
    pub h_client: u32,
    pub h_ctxdma: u32,
}

impl EvoHashSlot {
    pub const fn empty() -> Self {
        Self {
            in_use: false,
            chn_num: 0,
            h_client: 0,
            h_ctxdma: 0,
        }
    }
}

/// Fixed-capacity `.bss` runtime table tracking EVO v02_05 BAR1, Display Instance Memory,
/// registered memory handles, ContextDMA descriptors, hash buckets, and allocated channels.
pub struct EvoRuntimeState {
    pub active: bool,
    pub gpu_id: u32,
    pub bar1_bound: bool,
    pub bar1_inst_phys: u64,
    pub bar1_pdb_phys: u64,
    pub instmem_phys: u64,
    pub caps_rebuild_pending: bool,
    pub mems: [EvoMemEntry; EVO_MAX_MEM_HANDLES],
    pub ctxdmas: [EvoCtxDmaEntry; EVO_MAX_CTXDMA_HANDLES],
    pub channels: [EvoChannelEntry; EVO_MAX_CHANNELS],
    /// Tracks occupied EVO 512-entry hash slots with client and channel ownership.
    pub hash_slots: [EvoHashSlot; EVO_HASH_ENTRIES],
}

impl EvoRuntimeState {
    pub const fn empty() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            bar1_bound: false,
            bar1_inst_phys: 0,
            bar1_pdb_phys: 0,
            instmem_phys: 0,
            caps_rebuild_pending: false,
            mems: [EvoMemEntry::empty(); EVO_MAX_MEM_HANDLES],
            ctxdmas: [EvoCtxDmaEntry::empty(); EVO_MAX_CTXDMA_HANDLES],
            channels: [EvoChannelEntry::empty(); EVO_MAX_CHANNELS],
            hash_slots: [EvoHashSlot::empty(); EVO_HASH_ENTRIES],
        }
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.gpu_id = 0;
        self.bar1_bound = false;
        self.bar1_inst_phys = 0;
        self.bar1_pdb_phys = 0;
        self.instmem_phys = 0;
        self.caps_rebuild_pending = false;
        let mut i = 0;
        while i < EVO_MAX_MEM_HANDLES {
            self.mems[i].in_use = false;
            i += 1;
        }
        i = 0;
        while i < EVO_MAX_CTXDMA_HANDLES {
            self.ctxdmas[i].in_use = false;
            i += 1;
        }
        i = 0;
        while i < EVO_MAX_CHANNELS {
            self.channels[i].in_use = false;
            i += 1;
        }
        i = 0;
        while i < EVO_HASH_ENTRIES {
            self.hash_slots[i].in_use = core::hint::black_box(false);
            self.hash_slots[i].chn_num = 0;
            self.hash_slots[i].h_client = 0;
            self.hash_slots[i].h_ctxdma = 0;
            i += 1;
        }
    }

    /// Registers or updates `(h_client, h_memory)` in the EVO runtime memory table.
    /// Returns `Ok(None)` if a new record was inserted, or `Ok(Some(prev))` if an existing
    /// record was updated so paired callers can restore the previous metadata on failure.
    pub fn register_mem(
        &mut self,
        h_client: u32,
        h_memory: u32,
        phys_addr: u64,
        size: u64,
        target: EvoAperture,
        pte_kind: u8,
    ) -> Result<Option<EvoMemEntry>, u32> {
        let end = phys_addr
            .checked_add(size.saturating_sub(1))
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        if (end >> 40) != 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let mut free_slot = None;
        let mut i = 0;
        while i < EVO_MAX_MEM_HANDLES {
            if self.mems[i].in_use
                && self.mems[i].h_client == h_client
                && self.mems[i].h_memory == h_memory
            {
                let prev = self.mems[i];
                self.mems[i].phys_addr = phys_addr;
                self.mems[i].size = size;
                self.mems[i].target = target;
                self.mems[i].pte_kind = pte_kind;
                return Ok(Some(prev));
            }
            if !self.mems[i].in_use && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        let Some(slot) = free_slot else {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        };
        self.mems[slot] = EvoMemEntry {
            in_use: true,
            h_client,
            h_memory,
            phys_addr,
            size,
            target,
            pte_kind,
        };
        Ok(None)
    }

    /// Restores a prior `(h_client, h_memory)` record or removes a newly inserted record when
    /// paired generic RM registration fails.
    pub fn restore_mem(&mut self, h_client: u32, h_memory: u32, prev: Option<EvoMemEntry>) {
        let mut i = 0;
        while i < EVO_MAX_MEM_HANDLES {
            if self.mems[i].in_use
                && self.mems[i].h_client == h_client
                && self.mems[i].h_memory == h_memory
            {
                match prev {
                    Some(old) => self.mems[i] = old,
                    None => self.mems[i].in_use = false,
                }
                return;
            }
            i += 1;
        }
    }

    pub fn has_retained_handles_for_client(&self, h_client: u32) -> bool {
        self.channels
            .iter()
            .any(|c| c.in_use && c.h_client == h_client)
            || self
                .hash_slots
                .iter()
                .any(|h| h.in_use && h.h_client == h_client)
            || self
                .ctxdmas
                .iter()
                .any(|c| c.in_use && c.h_client == h_client)
            || self.mems.iter().any(|m| m.in_use && m.h_client == h_client)
    }

    pub fn has_retained_handles_for_object(&self, h_client: u32, h_object: u32) -> bool {
        let mut matched_chn_mask = 0u64;
        for c in &self.channels {
            if c.in_use && c.h_client == h_client && c.h_channel == h_object {
                return true;
            }
            if c.in_use && c.h_client == h_client && c.chn_num < 64 {
                matched_chn_mask |= 1u64 << c.chn_num;
            }
        }
        let _ = matched_chn_mask;
        self.hash_slots
            .iter()
            .any(|h| h.in_use && h.h_client == h_client && h.h_ctxdma == h_object)
            || self
                .ctxdmas
                .iter()
                .any(|c| c.in_use && c.h_client == h_client && c.h_ctxdma == h_object)
            || self
                .mems
                .iter()
                .any(|m| m.in_use && m.h_client == h_client && m.h_memory == h_object)
    }

    pub fn find_mem(&self, h_client: u32, h_memory: u32) -> Option<EvoMemEntry> {
        let mut i = 0;
        while i < EVO_MAX_MEM_HANDLES {
            if self.mems[i].in_use
                && self.mems[i].h_client == h_client
                && self.mems[i].h_memory == h_memory
            {
                return Some(self.mems[i]);
            }
            i += 1;
        }
        None
    }

    /// Allocates a ContextDMA slot and returns `(slot, prev_entry, inst_offset_bytes, 6-dword descriptor)`.
    pub fn alloc_ctxdma(
        &mut self,
        h_client: u32,
        h_ctxdma: u32,
        h_memory: u32,
        offset: u64,
        limit: u64,
    ) -> Result<(usize, EvoCtxDmaEntry, u64, [u32; 6]), u32> {
        let mem = self
            .find_mem(h_client, h_memory)
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        let phys_base = mem
            .phys_addr
            .checked_add(offset)
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        let eff_limit = if limit != 0 {
            limit
        } else {
            mem.size.saturating_sub(1)
        };
        let desc = evo_ctxdma_descriptor(mem.target, phys_base, eff_limit, mem.pte_kind)
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        let mut slot = None;
        let mut i = 0;
        while i < EVO_MAX_CTXDMA_HANDLES {
            if self.ctxdmas[i].in_use
                && self.ctxdmas[i].h_client == h_client
                && self.ctxdmas[i].h_ctxdma == h_ctxdma
            {
                slot = Some(i);
                break;
            }
            if !self.ctxdmas[i].in_use && slot.is_none() {
                slot = Some(i);
            }
            i += 1;
        }
        let Some(idx) = slot else {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        };
        let prev = self.ctxdmas[idx];
        // 32-byte stride (2 × 16-byte units) in instmem starting at +0x1000 (`0x100 << 4`).
        let inst_16b_idx = EVO_CTXDMA_FIRST_IDX + (idx as u32) * 2;
        self.ctxdmas[idx] = EvoCtxDmaEntry {
            in_use: true,
            h_client,
            h_ctxdma,
            h_memory,
            phys_base,
            limit: eff_limit,
            target: mem.target,
            pte_kind: mem.pte_kind,
            inst_16b_idx,
        };
        Ok((idx, prev, u64::from(inst_16b_idx) << 4, desc))
    }

    pub fn rollback_ctxdma(&mut self, slot: usize, prev: EvoCtxDmaEntry) {
        if slot < EVO_MAX_CTXDMA_HANDLES {
            self.ctxdmas[slot] = prev;
        }
    }

    pub fn find_ctxdma(&self, h_client: u32, h_ctxdma: u32) -> Option<EvoCtxDmaEntry> {
        let mut i = 0;
        while i < EVO_MAX_CTXDMA_HANDLES {
            if self.ctxdmas[i].in_use
                && self.ctxdmas[i].h_client == h_client
                && self.ctxdmas[i].h_ctxdma == h_ctxdma
            {
                return Some(self.ctxdmas[i]);
            }
            i += 1;
        }
        None
    }

    pub fn find_channel(&self, h_client: u32, h_channel: u32) -> Option<EvoChannelEntry> {
        let mut i = 0;
        while i < EVO_MAX_CHANNELS {
            if self.channels[i].in_use
                && !self.channels[i].alloc_quarantined
                && self.channels[i].h_client == h_client
                && self.channels[i].h_channel == h_channel
            {
                return Some(self.channels[i]);
            }
            i += 1;
        }
        None
    }

    /// Computes hash slot and 8-byte entry to bind `h_ctxdma` to `h_channel` (using hardware
    /// `client_id = 1`, matching `NV_PDISP_CLIENT_ID` programmed during channel allocation).
    /// Returns `(bucket, prev_slot, hash_offset_bytes, entry)`.
    pub fn bind_ctxdma(
        &mut self,
        h_client: u32,
        h_channel: u32,
        h_ctxdma: u32,
        hw_client_id: u32,
    ) -> Result<(usize, EvoHashSlot, u64, [u32; 2]), u32> {
        let ch = self
            .find_channel(h_client, h_channel)
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        let ctx = self
            .find_ctxdma(h_client, h_ctxdma)
            .ok_or(NV_ERR_INVALID_ARGUMENT)?;
        let chn_u8 = ch.chn_num as u8;
        let start = evo_hash_index(h_ctxdma, hw_client_id, ch.chn_num) as usize;
        // Linear probe within the 512-entry EVO hash table: scan for an existing
        // `(h_client, chn_num, h_ctxdma)` binding before reusing an earlier freed hole
        // so rebinding after a colliding neighbor is freed never duplicates the entry.
        let mut probe = 0usize;
        let mut first_free = None;
        let mut chosen = None;
        while probe < EVO_HASH_ENTRIES {
            let b = (start + probe) & (EVO_HASH_ENTRIES - 1);
            let slot = self.hash_slots[b];
            if slot.in_use {
                if slot.h_client == h_client && slot.chn_num == chn_u8 && slot.h_ctxdma == h_ctxdma
                {
                    chosen = Some(b);
                    break;
                }
            } else if first_free.is_none() {
                first_free = Some(b);
            }
            probe += 1;
        }
        let Some(bucket) = chosen.or(first_free) else {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        };
        let prev = self.hash_slots[bucket];
        self.hash_slots[bucket] = EvoHashSlot {
            in_use: true,
            chn_num: chn_u8,
            h_client,
            h_ctxdma,
        };
        // `_nv037460rm` shifts 16-byte unit index right by 1 (32-byte units) for `_nv037470rm`.
        let entry = evo_hash_entry(h_ctxdma, hw_client_id, ch.chn_num, ctx.inst_16b_idx >> 1);
        Ok((bucket, prev, (bucket as u64) * 8, entry))
    }

    pub fn rollback_hash_slot(&mut self, bucket: usize, prev: EvoHashSlot) {
        if bucket < EVO_HASH_ENTRIES {
            self.hash_slots[bucket] = prev;
        }
    }

    pub fn has_any_channel(&self) -> bool {
        let mut i = 0;
        while i < EVO_MAX_CHANNELS {
            if self.channels[i].in_use {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Reserves an EVO hardware channel slot before programming hardware registers.
    /// Rejects duplicate hardware channel ownership (`chn_num`) across handles/clients so a second
    /// allocation cannot clobber an active channel.
    pub fn reserve_channel(
        &mut self,
        h_client: u32,
        h_channel: u32,
        ch_class: u32,
        instance: u32,
        info: EvoChannelInfo,
    ) -> Result<usize, u32> {
        let mut free_slot = None;
        let mut i = 0;
        while i < EVO_MAX_CHANNELS {
            if self.channels[i].in_use {
                if self.channels[i].chn_num == info.chn_num {
                    return Err(NV_ERR_STATE_IN_USE);
                }
                if self.channels[i].h_client == h_client && self.channels[i].h_channel == h_channel
                {
                    return Err(NV_ERR_STATE_IN_USE);
                }
            } else if free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        let Some(slot) = free_slot else {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        };
        self.channels[slot] = EvoChannelEntry {
            in_use: true,
            alloc_quarantined: false,
            h_client,
            h_channel,
            ch_class,
            instance,
            chn_num: info.chn_num,
            chnctl_reg: info.chnctl_reg,
            is_dma: info.is_dma,
        };
        Ok(slot)
    }

    pub fn unreserve_channel(&mut self, slot: usize) {
        if slot < EVO_MAX_CHANNELS {
            self.channels[slot] = EvoChannelEntry::empty();
        }
    }

    /// Marks a failed allocation reservation as quarantined so a later allocation
    /// retry can re-check hardware quiescence and reclaim the slot once idle.
    pub fn mark_channel_alloc_quarantined(&mut self, slot: usize) {
        if slot < EVO_MAX_CHANNELS && self.channels[slot].in_use {
            self.channels[slot].alloc_quarantined = true;
        }
    }

    /// Finds an alloc-quarantined channel reservation blocking `chn_num` or
    /// `(h_client, h_channel)` so allocation retries can reconcile it once hardware
    /// reaches DEALLOC/idle.
    pub fn find_alloc_quarantined_channel(
        &self,
        chn_num: u32,
        h_client: u32,
        h_channel: u32,
    ) -> Option<(usize, EvoChannelEntry)> {
        let mut i = 0;
        while i < EVO_MAX_CHANNELS {
            let ch = self.channels[i];
            if ch.in_use
                && ch.alloc_quarantined
                && (ch.chn_num == chn_num || (ch.h_client == h_client && ch.h_channel == h_channel))
            {
                return Some((i, ch));
            }
            i += 1;
        }
        None
    }

    /// Finds up to `out.len()` occupied hash buckets owned by `h_client` matching `h_ctxdma`
    /// and/or `chn_num`, writing `(bucket_idx, byte_offset)` into `out` WITHOUT clearing software
    /// state until hardware PRAMIN zeroing is confirmed via `clear_hash_bucket`.
    pub fn find_hash_buckets(
        &self,
        h_client: u32,
        h_ctxdma: Option<u32>,
        chn_num: Option<u8>,
        start_bucket: usize,
        out: &mut [(usize, u64); 16],
    ) -> (usize, usize) {
        let mut found = 0usize;
        let mut b = start_bucket;
        while b < EVO_HASH_ENTRIES && found < out.len() {
            let slot = self.hash_slots[b];
            let matches_ctx = h_ctxdma.is_some_and(|ctx| slot.h_ctxdma == ctx);
            let matches_chn = chn_num.is_some_and(|chn| slot.chn_num == chn);
            if slot.in_use && slot.h_client == h_client && (matches_ctx || matches_chn) {
                out[found] = (b, (b as u64) * 8);
                found += 1;
            }
            b += 1;
        }
        (found, b)
    }

    pub fn clear_hash_bucket(&mut self, bucket: usize) {
        if bucket < EVO_HASH_ENTRIES {
            self.hash_slots[bucket] = EvoHashSlot::empty();
        }
    }

    pub fn has_hash_refs_for_ctxdma(&self, h_client: u32, h_ctxdma: u32) -> bool {
        let mut b = 0usize;
        while b < EVO_HASH_ENTRIES {
            let hs = self.hash_slots[b];
            if hs.in_use && hs.h_client == h_client && hs.h_ctxdma == h_ctxdma {
                return true;
            }
            b += 1;
        }
        false
    }

    pub fn has_hash_refs_for_channel(&self, h_client: u32, chn_num: u8) -> bool {
        let mut b = 0usize;
        while b < EVO_HASH_ENTRIES {
            let hs = self.hash_slots[b];
            if hs.in_use && hs.h_client == h_client && hs.chn_num == chn_num {
                return true;
            }
            b += 1;
        }
        false
    }

    pub fn has_ctxdma_refs_for_mem(&self, h_client: u32, h_memory: u32) -> bool {
        let mut i = 0usize;
        while i < EVO_MAX_CTXDMA_HANDLES {
            let c = self.ctxdmas[i];
            if c.in_use && c.h_client == h_client && c.h_memory == h_memory {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Removes any memory/ctxdma/channel matching `(h_client, h_object)` once all hardware
    /// hash references have been cleared; keeps any ContextDMA descriptor or channel slot
    /// reserved while hash references still point to it.
    pub fn release_object_handles_if_unreferenced(&mut self, h_client: u32, h_object: u32) -> bool {
        let mut owned = false;
        let mut i = 0;
        while i < EVO_MAX_CHANNELS {
            if self.channels[i].in_use
                && self.channels[i].h_client == h_client
                && self.channels[i].h_channel == h_object
            {
                owned = true;
                if !self.has_hash_refs_for_channel(h_client, self.channels[i].chn_num as u8) {
                    self.channels[i].in_use = false;
                }
            }
            i += 1;
        }
        i = 0;
        while i < EVO_MAX_CTXDMA_HANDLES {
            if self.ctxdmas[i].in_use
                && self.ctxdmas[i].h_client == h_client
                && self.ctxdmas[i].h_ctxdma == h_object
            {
                owned = true;
                if !self.has_hash_refs_for_ctxdma(h_client, h_object) {
                    self.ctxdmas[i].in_use = false;
                }
            }
            i += 1;
        }
        i = 0;
        while i < EVO_MAX_MEM_HANDLES {
            if self.mems[i].in_use
                && self.mems[i].h_client == h_client
                && self.mems[i].h_memory == h_object
            {
                owned = true;
                if !self.has_ctxdma_refs_for_mem(h_client, h_object) {
                    self.mems[i].in_use = false;
                }
            }
            i += 1;
        }
        owned
    }
}

const NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const NV_ERR_STATE_IN_USE: u32 = nv_rs_abi::NvStatus::STATE_IN_USE.0;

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
        decline_ack: bool,
        starts: u32,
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
                decline_ack: false,
                starts: 0,
            }
        }

        fn idle_nack(active_port: u32) -> Self {
            let mut m = Self::new(active_port, [0u8; 128]);
            m.decline_ack = true;
            m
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
                self.starts = self.starts.saturating_add(1);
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
                        self.drive_sda_low = !self.decline_ack
                            && self.bit_idx == 8
                            && (self.phase == 2 || (self.cur_byte >> 1) == pmgr_i2c::DDC_EDID_ADDR);
                    }
                    3 if self.bit_idx < 8 => {
                        self.drive_sda_low = ((self.cur_byte >> (7 - self.bit_idx)) & 1) == 0;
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
        // Supported pre-GSP EVO mask advertises only TMDS outputs (bits 0, 3, 5, 6, 8 = 0x169),
        // excluding CRT (bit 1), native DP (bits 2, 4, 7), and WFD (bit 9).
        let sup_mask = topo.supported_display_mask();
        assert_eq!(sup_mask, 0x169);
        assert_ne!(sup_mask & 0x0001, 0); // DVI-I TMDS
        assert_eq!(sup_mask & 0x0002, 0); // DVI-I CRT excluded until DAC modeset is implemented
        assert_eq!(sup_mask & ((1 << 2) | (1 << 4) | (1 << 7)), 0); // native DP bits excluded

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
        assert_eq!(idx::u32(&sup, 4), sup_mask);

        // GET_CONNECT_STATE (0x00730108): only bit 0 (DVI-I TMDS) connects; bit 1 (CRT on same
        // I2C port 0) stays disconnected because EIZO S2431W EDID byte 20 has digital bit 7 set.
        let mut conn = [0u8; 16];
        idx::put_u32(&mut conn, 8, sup_mask);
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

        // Shared DDC port sibling invalidation: if bit 1 (CRT) had stale cached state and only
        // bit 0 (TMDS on port 0) is queried, probing port 0 clears sibling bit 1 too.
        topo.connected_mask |= 0x0002;
        topo.edids[1].len = 128;
        let mut single_conn = [0u8; 16];
        idx::put_u32(&mut single_conn, 8, 0x0001);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut single_conn,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&single_conn, 8), 0x0001);
        assert_eq!(topo.connected_mask & 0x0002, 0);
        assert!(topo.cached_edid(1).is_none());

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

        // GET_EDID_V2 returns the exact 128-byte EIZO S2431W EDID and honors caller buffer_size.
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

        let mut edid_small = [0u8; 16 + 256];
        idx::put_u32(&mut edid_small, 4, 1);
        idx::put_u32(&mut edid_small, 8, 64);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
                &mut edid_small,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&edid_small, 8), 64);
        assert_eq!(&edid_small[16..16 + 64], &EIZO_S2431W_EDID[..64]);

        // DFP_ASSIGN_SOR assigns SOR 0 for output 0 (`or_mask = 0x1`), rejects CRT (bit 1),
        // and returns NV_ERR_INSUFFICIENT_RESOURCES when all candidate SORs are excluded.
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

        let mut assign_crt = [0u8; 80];
        idx::put_u32(&mut assign_crt, 4, 2); // bit 1 = CRT
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_crt,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        let mut assign_excl = [0u8; 80];
        idx::put_u32(&mut assign_excl, 4, 1);
        assign_excl[8] = 0x0f; // exclude all SORs (u8 at +8)
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_excl,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // displayId == 0 reports current sorAssignList and returns NV_OK.
        let mut assign_query = [0u8; 80];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_query,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&assign_query, 0x28), 1);

        // Active SOR exclusivity (#17): GM200 supported TMDS outputs 3 (bit 3, 0x08) and
        // 5 (bit 5, 0x20) share or_mask 0x4. Activate output 3 on SOR 2, then assign output 5 ->
        // must pick a free crossbar SOR rather than clobbering active SOR 2!
        assert_ne!(sup_mask & (1 << 3), 0);
        assert_ne!(sup_mask & (1 << 5), 0);
        let mut assign_out3 = [0u8; 80];
        idx::put_u32(&mut assign_out3, 4, 1 << 3);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_out3,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(topo.sor_assign[2], 1 << 3);
        assert_eq!(idx::u32(&assign_out3, 0x18 + 2 * 4), 1 << 3);
        assert_eq!(idx::u32(&assign_out3, 0x28 + 2 * 8), 1 << 3);
        topo.set_head_active(1, 1 << 3, true);
        let mut boot_dpys = [0u8; 8];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_SYSTEM_GET_BOOT_DISPLAYS,
                &mut boot_dpys,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&boot_dpys, 4), 1 << 3);
        let mut assign_out5 = [0u8; 80];
        idx::put_u32(&mut assign_out5, 4, 1 << 5);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_out5,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(topo.sor_assign[2], 1 << 3); // active owner preserved!
        assert!(topo.sor_assign.contains(&(1 << 5)));
        // Detaching head 1 releases SOR 2 ownership.
        topo.set_head_active(1, 0, false);
        assert_eq!(topo.sor_assign[2], 0);

        // Failed in-place enable (`clear_head_active_keep_sor`) clears GET_ACTIVE / active_mask
        // while keeping SOR 2 reserved against reuse by output 5 until confirmed detach clears it.
        let mut assign_out3_retry = [0u8; 80];
        idx::put_u32(&mut assign_out3_retry, 4, 1 << 3);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_out3_retry,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(topo.sor_assign[2], 1 << 3);
        topo.set_head_active(0, 1 << 3, true);
        topo.clear_head_active_keep_sor(0, 1 << 3, 2);
        assert_eq!(topo.active_head_mask, 0);
        assert_eq!(topo.active_mask, 0);
        assert_eq!(topo.pending_detach_mask, 1 << 3);
        assert_eq!(topo.sor_assign[2], 1 << 3);
        // Output 5 also prefers SOR 2, but SOR 2 stays reserved while head 0 is pending detach.
        let mut assign_out5_pending = [0u8; 80];
        idx::put_u32(&mut assign_out5_pending, 4, 1 << 5);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_out5_pending,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(topo.sor_assign[2], 1 << 3);
        assert!(topo
            .sor_assign
            .iter()
            .enumerate()
            .any(|(s, &d)| s != 2 && d == (1 << 5)));
        // Confirmed detach of head 0 releases SOR 2 so DFP_ASSIGN_SOR(displayId == 0) clears it.
        topo.set_head_active(0, 0, false);
        assert_eq!(topo.pending_detach_mask, 0);
        assert_eq!(topo.sor_assign[2], 0);
        let mut query_sors = [0u8; 80];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut query_sors,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&query_sors, 0x28 + 2 * 8), 0);
        assert_eq!(idx::u32(&query_sors, 0x28 + 2 * 8 + 4), 0);

        // GET_CAPS_V2 sets CROSS_BAR_SUPPORTED (b1 bit 3 = 0x08) on DCB 0x41, clears on 0x40,
        // and DFP_ASSIGN_SOR returns NV_ERR_NOT_SUPPORTED on DCB 0x40.
        let mut caps = [0u8; 2];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2,
                &mut caps,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_ne!(caps[1] & 0x08, 0);
        topo.board.outputs.dcb_version = 0x40;
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2,
                &mut caps,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(caps[1] & 0x08, 0);
        let mut assign_v40 = [0u8; 80];
        idx::put_u32(&mut assign_v40, 4, 1);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                &mut assign_v40,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_ERR_NOT_SUPPORTED)
        );
        topo.board.outputs.dcb_version = 0x41;

        // SET_MONITOR_POWER validates 20-byte struct length and reports NOT_SUPPORTED.
        let mut pwr_short = [0u8; 12];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER,
                &mut pwr_short,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
        let mut pwr_ok_len = [0u8; 20];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER,
                &mut pwr_ok_len,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_ERR_NOT_SUPPORTED)
        );

        // GET_NUM_HEADS(active_only) and GET_ACTIVE track head activation/deactivation.
        let mut heads_active = [0u8; 12];
        idx::put_u32(&mut heads_active, 4, 1);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS,
                &mut heads_active,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&heads_active, 8), 0);

        topo.set_head_active(0, 1, true);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS,
                &mut heads_active,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&heads_active, 8), 1);

        let mut active_p = [0u8; 20];
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE,
                &mut active_p,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&active_p, 0x0c), 1);

        topo.set_head_active(0, 0, false);
        assert_eq!(topo.active_head_mask, 0);
        assert_eq!(topo.active_mask, 0);
    }

    #[test]
    fn maxwell_v1_bar1_and_evo_encoders_match_580_rea() {
        // Maxwell GMMU V1 PDE/PTE/InstBlk/BAR1 bind
        assert_eq!(v1_pde_big_vidmem(0x1_7ff0_2000), [0x017f_f021, 0]);
        assert_eq!(v1_pte_vidmem(0x0010_0000, false), [0x0000_1001, 0]);
        assert_eq!(v1_pte_vidmem(0x0010_0000, true), [0x0000_1001, 1]);
        assert_eq!(
            v1_inst_block_words(0x1_7ff0_1000, 0x1000_0000),
            [0x7ff0_1000, 0x0000_0001, 0x0fff_ffff, 0]
        );
        assert_eq!(bar1_block_bind_vidmem(0x1_7ff0_0000), 0x8017_ff00);
        assert_eq!(bar1_block_unbind(0x8017_ff00), 0x0017_ff00);
        assert_eq!(mmu_invalidate_pdb_vidmem(0x1_7ff0_1000), 0x017f_f010);

        // Live GM200 PDISP_INST_MEM0 (0x610010): phys 0x1_7f65_0000 VIDMEM -> 0x017f_6509
        assert_eq!(
            evo_inst_mem0_reg(0x1_7f65_0000, EvoAperture::VidMem),
            0x017f_6509
        );

        // EVO 9-bit hash, entry, and ContextDMA descriptor
        let h_ctx = 0xc1d2_0001u32;
        let bucket = evo_hash_index(h_ctx, 1, 0);
        assert!(bucket < 512);
        let entry = evo_hash_entry(h_ctx, 1, 0, 0x80);
        assert_eq!(entry[0], h_ctx);
        assert_eq!(entry[1], 1 | (0x80 << 14));
        let desc = evo_ctxdma_descriptor(EvoAperture::VidMem, 0x0020_0000, 0x008f_ffff, 0).unwrap();
        assert_eq!(desc[0], 0x49); // VIDMEM(1) | BIG_PAGE(8) | PHYS_VALID(0x40)
        assert_eq!(desc[1], 0x2000);
        assert_eq!(desc[2], 0xafff);
        assert_eq!(
            evo_pbbase_reg(0xbf75_b000, EvoAperture::SysCoh),
            Some(0x00bf_75b3)
        );
        // Reject >40-bit DMA addresses that EVO registers cannot encode.
        assert_eq!(
            evo_ctxdma_descriptor(EvoAperture::SysCoh, 1u64 << 40, 0xfff, 0),
            None
        );
        assert_eq!(evo_pbbase_reg(1u64 << 40, EvoAperture::SysCoh), None);

        // Live GM200 VPLL0 at 154_000 kHz (1920x1200@60Hz): M=1, N=39, PL=7, SDM_DIN=0x0da1
        let vpll = EvoVpllCoeffs::try_compute(154_000).expect("valid pclk");
        assert_eq!(vpll.coeff_reg(), 0x0007_2701);
        assert_eq!(vpll.ssd0_reg(), 0x0da1_0000);
        assert_eq!(vpll.actual_khz(), 154_000);
        assert!(EvoVpllCoeffs::try_compute(19_999).is_none());
        assert!(EvoVpllCoeffs::try_compute(600_001).is_none());

        // Other common desktop pixel clocks stay within +-2 kHz
        for pclk in [25_175u32, 65_000, 108_000, 148_500, 162_000] {
            let c = EvoVpllCoeffs::try_compute(pclk).expect("valid pclk");
            let actual = c.actual_khz();
            assert!(
                actual.abs_diff(pclk) <= 2,
                "pclk={pclk}, actual={actual}, coeffs={c:?}"
            );
        }

        // EvoRuntimeState full register -> ctxdma -> channel -> bind -> free lifecycle,
        // including duplicate hardware channel rejection, cross-client hash isolation, and
        // channel-close hash draining.
        let mut rt = EvoRuntimeState::empty();
        assert!(rt
            .register_mem(
                1,
                0xc1d1_0001,
                0x0020_0000,
                0x0090_0000,
                EvoAperture::VidMem,
                0
            )
            .is_ok());
        assert!(rt
            .register_mem(
                2,
                0xc1d1_0001,
                0x0040_0000,
                0x0090_0000,
                EvoAperture::VidMem,
                0
            )
            .is_ok());
        let (_s1, _p1, off, d) = rt
            .alloc_ctxdma(1, 0xc1d2_0001, 0xc1d1_0001, 0, 0x008f_ffff)
            .unwrap();
        assert_eq!(off, 0x1000);
        assert_eq!(d[0], 0x49);
        let (_s2, _p2, _off2, _d2) = rt
            .alloc_ctxdma(2, 0xc1d2_0001, 0xc1d1_0001, 0, 0x008f_ffff)
            .unwrap();

        let core_info = evo_channel_info(0x957d, 0).unwrap();
        let base0_info = evo_channel_info(0x927c, 0).unwrap();
        assert!(rt
            .reserve_channel(1, 0xc1d0_0010, 0x957d, 0, core_info)
            .is_ok());
        // Second handle targeting the same hardware chn_num (Core = 0) must be rejected with ABI STATE_IN_USE.
        assert_eq!(
            rt.reserve_channel(2, 0xc1d0_0099, 0x957d, 0, core_info),
            Err(NvStatus::STATE_IN_USE.0)
        );
        // Different hardware channel (Base0 = 1) for client 2 succeeds.
        assert!(rt
            .reserve_channel(2, 0xc1d0_0020, 0x927c, 0, base0_info)
            .is_ok());

        let (b1, _pb1, h_off1, h_ent1) = rt.bind_ctxdma(1, 0xc1d0_0010, 0xc1d2_0001, 1).unwrap();
        assert_eq!(h_ent1[0], 0xc1d2_0001);
        assert_eq!(h_ent1[1], 1 | (0x80 << 14));
        assert_eq!(h_off1, u64::from(evo_hash_index(0xc1d2_0001, 1, 0)) * 8);
        let (b2, _pb2, h_off2, _h_ent2) = rt.bind_ctxdma(2, 0xc1d0_0020, 0xc1d2_0001, 1).unwrap();

        // Freeing client 1's ContextDMA keeps its descriptor slot reserved while its hash bucket
        // is still uncleared, and releases it immediately once clear_hash_bucket confirms zeroing.
        let mut found = [(0usize, 0u64); 16];
        let (cnt, _) = rt.find_hash_buckets(1, Some(0xc1d2_0001), None, 0, &mut found);
        assert_eq!(cnt, 1);
        assert_eq!(found[0], (b1, h_off1));
        assert!(rt.release_object_handles_if_unreferenced(1, 0xc1d2_0001));
        assert!(rt.ctxdmas[_s1].in_use); // still reserved while hash bucket b1 is uncleared
        assert!(rt.hash_slots[b1].in_use);
        rt.clear_hash_bucket(b1);
        assert!(!rt.hash_slots[b1].in_use);
        assert!(rt.release_object_handles_if_unreferenced(1, 0xc1d2_0001));
        assert!(!rt.ctxdmas[_s1].in_use); // released once hash clear confirmed
        assert!(rt.hash_slots[b2].in_use);

        // Freeing client 2's channel keeps its channel reservation active while b2 is uncleared,
        // and releases it once b2 is confirmed cleared.
        let ch2_num = base0_info.chn_num as u8;
        let (cnt2, _) = rt.find_hash_buckets(2, None, Some(ch2_num), 0, &mut found);
        assert_eq!(cnt2, 1);
        assert_eq!(found[0], (b2, h_off2));
        assert!(rt.release_object_handles_if_unreferenced(2, 0xc1d0_0020));
        assert_eq!(
            rt.reserve_channel(1, 0xc1d0_0098, 0x927c, 0, base0_info),
            Err(NvStatus::STATE_IN_USE.0)
        );
        rt.clear_hash_bucket(b2);
        assert!(!rt.hash_slots[b2].in_use);
        assert!(rt.release_object_handles_if_unreferenced(2, 0xc1d0_0020));
        assert!(rt
            .reserve_channel(1, 0xc1d0_0098, 0x927c, 0, base0_info)
            .is_ok());
    }

    #[test]
    fn empty_evo_topology_stays_authoritative_and_returns_zero_supported_mask() {
        let mut topo = PreGspDisplayTopology::empty();
        topo.finalize_init(0x0000_0800, ArchFamily::Maxwell2, 2);
        assert!(topo.initialized);
        assert_eq!(topo.supported_display_mask(), 0);
        let mut sup = [0xffu8; 12];
        idx::put_u32(&mut sup, 0, 0);
        let mut delay = |_us: u32| {};
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS,
                &mut sup,
                None::<&mut MockEdidI2c>,
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&sup, 4), 0);
    }

    #[test]
    fn rebind_after_colliding_hash_hole_reuses_existing_bucket() {
        let mut rt = EvoRuntimeState::empty();
        rt.active = true;
        let core_info = evo_channel_info(0x957d, 0).unwrap();
        let _ = rt
            .reserve_channel(1, 0xc1d0_0001, 0x957d, 0, core_info)
            .unwrap();
        rt.register_mem(1, 0x2001, 0x0010_0000, 0x10_0000, EvoAperture::VidMem, 0)
            .unwrap();
        let h1 = 0x3001u32;
        // Find a second ContextDMA handle that hashes to the same starting bucket as `h1`.
        let b_start = evo_hash_index(h1, 1, 0);
        let h2 = (0x3002u32..0x5000u32)
            .find(|&h| evo_hash_index(h, 1, 0) == b_start)
            .expect("colliding handle");
        let _ = rt.alloc_ctxdma(1, h1, 0x2001, 0, 0xffff).unwrap();
        let _ = rt.alloc_ctxdma(1, h2, 0x2001, 0, 0xffff).unwrap();
        let (b1, _, _, _) = rt.bind_ctxdma(1, 0xc1d0_0001, h1, 1).unwrap();
        let (b2, _, _, _) = rt.bind_ctxdma(1, 0xc1d0_0001, h2, 1).unwrap();
        assert_eq!(b1, b_start as usize);
        assert_eq!(b2, (b1 + 1) & (EVO_HASH_ENTRIES - 1));
        // Free first bucket creating a hole, then rebind `h2`: must update `b2`, not duplicate into `b1`.
        rt.clear_hash_bucket(b1);
        let (b2_rebound, _, _, _) = rt.bind_ctxdma(1, 0xc1d0_0001, h2, 1).unwrap();
        assert_eq!(b2_rebound, b2);
        assert!(!rt.hash_slots[b1].in_use);
        assert!(rt.hash_slots[b2].in_use);
    }

    #[test]
    fn failed_pmgr_observation_preserves_state_and_returns_not_ready() {
        struct FailingPmgrIo;
        impl RegisterIo for FailingPmgrIo {
            fn read32(&mut self, _offset: u32) -> Result<u32, NvStatus> {
                Ok(u32::MAX)
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }

        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm200-980ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5075;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let mut topo = PreGspDisplayTopology::empty();
        topo.board.outputs =
            BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM200 DCB");
        topo.finalize_init(0x0000_0800, ArchFamily::Maxwell2, 4);

        let mut io = MockEdidI2c::new(0, EIZO_S2431W_EDID);
        let mut delay = |_us: u32| {};
        let mut conn = [0u8; 16];
        idx::put_u32(&mut conn, 8, 0x0000_0001);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut io),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&conn, 8), 0x0000_0001);
        assert_eq!(topo.edids[0].len, 128);

        let mut bad_io = FailingPmgrIo;
        idx::put_u32(&mut conn, 8, 0x0000_0001);
        idx::put_u32(&mut conn, 0x0c, 0);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut bad_io),
                &mut delay,
            ),
            Some(NV_ERR_NOT_READY)
        );
        // Preserves cached connected state and EDID on failed observation.
        assert_eq!(topo.connected_mask & 1, 1);
        assert_eq!(topo.edids[0].len, 128);
        assert!(idx::u32(&conn, 0x0c) > 0);
    }

    #[test]
    fn alloc_quarantined_channel_is_reconcilable_without_affecting_live_channels() {
        let mut rt = EvoRuntimeState::empty();
        let core = evo_channel_info(0x957d, 0).unwrap();
        let base0 = evo_channel_info(0x927c, 0).unwrap();

        // Live channel is never surfaced as alloc-quarantined.
        let live_slot = rt.reserve_channel(0xc1, 0x10, 0x957d, 0, core).unwrap();
        assert!(rt.find_channel(0xc1, 0x10).is_some());
        assert!(rt
            .find_alloc_quarantined_channel(core.chn_num, 0xc1, 0x10)
            .is_none());
        assert_eq!(
            rt.reserve_channel(0xc2, 0x20, 0x957d, 0, core),
            Err(NV_ERR_STATE_IN_USE)
        );

        // Failed allocation marked alloc-quarantined blocks naive reserve and ctxdma lookup,
        // but is surfaced to retry reconciliation for both the same and a different client.
        let q_slot = rt.reserve_channel(0xc1, 0x11, 0x927c, 0, base0).unwrap();
        rt.mark_channel_alloc_quarantined(q_slot);
        assert!(rt.find_channel(0xc1, 0x11).is_none());
        assert_eq!(
            rt.reserve_channel(0xc2, 0x21, 0x927c, 0, base0),
            Err(NV_ERR_STATE_IN_USE)
        );
        let (found_slot, found_ch) = rt
            .find_alloc_quarantined_channel(base0.chn_num, 0xc2, 0x21)
            .expect("quarantined slot found by chn_num");
        assert_eq!(found_slot, q_slot);
        assert_eq!(found_ch.chn_num, base0.chn_num);

        // Once hardware quiescence is confirmed, unreserving allows retry allocation to succeed.
        rt.unreserve_channel(found_slot);
        let new_slot = rt
            .reserve_channel(0xc2, 0x21, 0x927c, 0, base0)
            .expect("retry succeeds after reclaiming quarantined channel");
        assert!(rt.find_channel(0xc2, 0x21).is_some());
        assert!(!rt.channels[new_slot].alloc_quarantined);
        assert!(rt.channels[live_slot].in_use);
    }

    #[test]
    fn fast_presence_detects_monitor_swap_and_refreshes_edid() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm200-980ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5075;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let mut topo = PreGspDisplayTopology::empty();
        topo.board.outputs =
            BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM200 DCB");
        topo.finalize_init(0x0000_0800, ArchFamily::Maxwell2, 4);

        let mut io_a = MockEdidI2c::new(0, EIZO_S2431W_EDID);
        let mut delay = |_us: u32| {};
        let mut conn = [0u8; 16];
        idx::put_u32(&mut conn, 8, 0x0000_0001);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut io_a),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(topo.edids[0].len, 128);

        // Fast presence with the same monitor keeps cached EDID.
        let mut io_same = MockEdidI2c::new(0, EIZO_S2431W_EDID);
        idx::put_u32(&mut conn, 4, EVO_GET_CONNECT_STATE_FLAG_FAST_PRESENCE);
        idx::put_u32(&mut conn, 8, 0x0000_0001);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut io_same),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&conn, 8), 0x0000_0001);
        assert_eq!(topo.edids[0].data[10], EIZO_S2431W_EDID[10]);

        // Fast presence after swapping to a different monitor (changed product/serial + checksum)
        // detects the prefix mismatch and performs a full EDID refresh.
        let mut swapped = EIZO_S2431W_EDID;
        swapped[10] = swapped[10].wrapping_add(1);
        swapped[54] = swapped[54].wrapping_add(3);
        swapped[127] = swapped[127].wrapping_sub(4);
        let mut io_b = MockEdidI2c::new(0, swapped);
        idx::put_u32(&mut conn, 4, EVO_GET_CONNECT_STATE_FLAG_FAST_PRESENCE);
        idx::put_u32(&mut conn, 8, 0x0000_0001);
        assert_eq!(
            topo.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut conn,
                Some(&mut io_b),
                &mut delay,
            ),
            Some(NV_OK)
        );
        assert_eq!(idx::u32(&conn, 8), 0x0000_0001);
        assert_eq!(topo.edids[0].data[10], swapped[10]);
        assert_eq!(topo.edids[0].data[54], swapped[54]);
    }

    #[test]
    fn probe_connect_state_rereads_full_edid_on_hotswap_and_clears_on_idle_nack() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm200-980ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5075;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let mut topo = PreGspDisplayTopology::empty();
        topo.board.outputs =
            BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM200 DCB");
        topo.finalize_init(0x0000_0800, ArchFamily::Maxwell2, 4);

        // 1. Initial probe reads full 128-byte EDID on port 0.
        let mut io = MockEdidI2c::new(0, EIZO_S2431W_EDID);
        let mask1 = topo.probe_connect_state(&mut io, &mut |_| {}, 0x1);
        assert_eq!(mask1, Ok(0x1));
        assert_eq!(topo.edids[0].len, 128);

        // 2. Changing bytes past the 16-byte header (e.g. timing/byte 54) is picked up on reprobe.
        let mut swapped = EIZO_S2431W_EDID;
        swapped[54] = swapped[54].wrapping_add(1);
        swapped[127] = swapped[127].wrapping_sub(1);
        let mut io_swapped = MockEdidI2c::new(0, swapped);
        let mask2 = topo.probe_connect_state(&mut io_swapped, &mut |_| {}, 0x1);
        assert_eq!(mask2, Ok(0x1));
        assert_eq!(topo.edids[0].data[54], swapped[54]);

        // 3. Unplugging on idle-high port 0 with NACK attempts the transfer and clears cached EDID.
        let mut io_unplugged = MockEdidI2c::idle_nack(0);
        let mask3 = topo.probe_connect_state(&mut io_unplugged, &mut |_| {}, 0x1);
        assert_eq!(mask3, Ok(0));
        assert!(
            io_unplugged.starts > 0,
            "expected I2C transfer attempt on idle-high bus"
        );
        assert_eq!(topo.edids[0].len, 0);
    }
}
