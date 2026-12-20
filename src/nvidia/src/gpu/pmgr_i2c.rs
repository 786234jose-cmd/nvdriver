//! GV100 PMGR hardware I2C controller (`0x0000_d000 + port * 0x20`).
//!
//! Register stride and bitfields recovered from 580.178.04 `_nv036810rm` (`0x6b20f90`)
//! and `_nv036630rm` (`0x6b24910`):
//! - `0x0000_d000 + port * 0x20`: `NV_PMGR_I2C_CNTL`
//! - `0x0000_d004 + port * 0x20`: `NV_PMGR_I2C_ADDR`
//! - `0x0000_d008 + port * 0x20`: `NV_PMGR_I2C_TIMING`
//! - `0x0000_d00c + port * 0x20`: `NV_PMGR_I2C_DATA`
//! - `0x0000_d010 + port * 0x20`: `NV_PMGR_I2C_POLL`
//! - `0x0000_d014 + port * 0x20`: `NV_PMGR_I2C_OVERRIDE`
use crate::gpu::bar0_poll::{is_pri_fault_word as is_bad_read, poll_until_checked};
use crate::gpu::registers::RegisterIo;
use crate::gpu::stage::GPU_IS_LOST;
use crate::le;
use crate::rmapi::status::TIMEOUT;

/// Standard DDC2B 7-bit I2C address for monitor EDID EEPROM.
pub const DDC_EDID_ADDR: u8 = 0x50;
/// Standard E-DDC 7-bit I2C segment-pointer address (blocks `>= 2`).
pub const DDC_SEGMENT_ADDR: u8 = 0x30;
/// HDMI 2.0 Status and Control Data Channel (SCDC) 7-bit I2C address.
pub const HDMI_SCDC_ADDR: u8 = 0x54;
/// HDMI 2.0 SCDC `TMDS_Config` register offset (`0x20`).
pub const HDMI_SCDC_TMDS_CONFIG: u8 = 0x20;
/// `TMDS_Config` bit 0: enable TMDS scrambling (required > 340 MHz).
pub const HDMI_SCDC_TMDS_SCRAMBLING_EN: u8 = 1 << 0;
/// `TMDS_Config` bit 1: TMDS bit clock ratio 1/40 (required > 340 MHz).
pub const HDMI_SCDC_TMDS_BIT_CLOCK_RATIO_40X: u8 = 1 << 1;
/// Size of one EDID 1.4/CTA-861 block in bytes.
pub const EDID_BLOCK_BYTES: usize = 128;

pub const PMGR_I2C_BASE: u32 = 0x0000_d000;
pub const PMGR_I2C_STRIDE: u32 = 0x20;
pub const PMGR_I2C_MAX_PORTS: u32 = 10;

pub const OFF_CNTL: u32 = 0x00;
pub const OFF_ADDR: u32 = 0x04;
pub const OFF_TIMING: u32 = 0x08;
pub const OFF_DATA: u32 = 0x0c;
pub const OFF_POLL: u32 = 0x10;
pub const OFF_OVERRIDE: u32 = 0x14;

/// `NV_PMGR_I2C_CNTL` bitfields (GV100 PMGR HW I2C state machine).
pub const CNTL_GEN_START: u32 = 1 << 0;
pub const CNTL_GEN_STOP: u32 = 1 << 1;
pub const CNTL_CMD_READ: u32 = 1 << 2;
pub const CNTL_CMD_WRITE: u32 = 2 << 2;
pub const CNTL_CMD_RESET: u32 = 3 << 2;
pub const CNTL_GEN_RAB: u32 = 1 << 4;
pub const CNTL_BURST_SIZE_SHIFT: u32 = 6;
pub const CNTL_NOACK: u32 = 1 << 9;
pub const CNTL_STATUS_SHIFT: u32 = 24;
pub const CNTL_STATUS_MASK: u32 = 0x07 << CNTL_STATUS_SHIFT;
pub const CNTL_STATUS_OKAY: u32 = 0x00;
pub const CNTL_STATUS_NO_ACK: u32 = 0x01;
pub const CNTL_STATUS_TIMEOUT: u32 = 0x02;
pub const CNTL_STATUS_BUS_BUSY: u32 = 0x03;
/// Exact busy mask from 580.178.04 `_nv036630rm` (`while ((cntl & 0x6000_0000) != 0)`).
pub const CNTL_CYCLE_BUSY: u32 = 0x6000_0000;
pub const CNTL_INTR_EN: u32 = 1 << 28;

/// `NV_PMGR_I2C_ADDR` bitfields.
pub const ADDR_DAB_MASK: u32 = 0x03ff;
pub const ADDR_TEN_BIT: u32 = 1 << 10;
pub const ADDR_RAB_SHIFT: u32 = 11;
pub const ADDR_RAB_MASK: u32 = 0xff << ADDR_RAB_SHIFT;

/// `NV_PMGR_I2C_OVERRIDE` bits (`0x0000_d014 + port * 0x20`, `_nv036630rm`).
pub const OVERRIDE_SCL_OUT: u32 = 1 << 0;
pub const OVERRIDE_SDA_OUT: u32 = 1 << 1;
pub const OVERRIDE_SIGNALS_ENABLE: u32 = 1 << 2;
pub const OVERRIDE_PMU: u32 = 1 << 3;
pub const OVERRIDE_SCL_IN: u32 = 1 << 4;
pub const OVERRIDE_SDA_IN: u32 = 1 << 5;
pub const OVERRIDE_IDLE_HIGH: u32 = OVERRIDE_SCL_IN | OVERRIDE_SDA_IN;

const POLL_LIMIT: u32 = 2_000;

#[inline]
pub const fn port_reg(port: u32, off: u32) -> Option<u32> {
    if port < PMGR_I2C_MAX_PORTS {
        Some(PMGR_I2C_BASE + port * PMGR_I2C_STRIDE + off)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I2cError {
    InvalidPort,
    BusError,
    NoAck,
    Timeout,
    BusBusy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I2cPortSnapshot {
    pub port: u32,
    pub cntl: u32,
    pub addr: u32,
    pub timing: u32,
    pub override_reg: u32,
}

impl I2cPortSnapshot {
    /// Returns true if the bus has active pull-ups (both SCL_IN and SDA_IN high).
    pub const fn lines_idle_high(&self) -> bool {
        (self.override_reg & OVERRIDE_IDLE_HIGH) == OVERRIDE_IDLE_HIGH
    }
}

fn poll_reg_until<R: RegisterIo, P: FnMut(u32) -> bool, D: FnMut(u32)>(
    regs: &mut R,
    reg: u32,
    max_iters: u32,
    delay_step_us: u32,
    ready: P,
    delay_us: &mut D,
) -> Result<u32, I2cError> {
    poll_until_checked(
        max_iters,
        delay_step_us,
        || {
            let v = regs.read32(reg).map_err(|_| GPU_IS_LOST)?;
            if is_bad_read(v) {
                Err(GPU_IS_LOST)
            } else {
                Ok(v)
            }
        },
        ready,
        delay_us,
    )
    .map_err(|st| {
        if st == TIMEOUT {
            I2cError::Timeout
        } else {
            I2cError::BusError
        }
    })
}

pub fn snapshot_port<R: RegisterIo>(regs: &mut R, port: u32) -> Result<I2cPortSnapshot, I2cError> {
    let cntl_reg = port_reg(port, OFF_CNTL).ok_or(I2cError::InvalidPort)?;
    let addr_reg = port_reg(port, OFF_ADDR).ok_or(I2cError::InvalidPort)?;
    let timing_reg = port_reg(port, OFF_TIMING).ok_or(I2cError::InvalidPort)?;
    let ovr_reg = port_reg(port, OFF_OVERRIDE).ok_or(I2cError::InvalidPort)?;

    let cntl = regs.read32(cntl_reg).map_err(|_| I2cError::BusError)?;
    let addr = regs.read32(addr_reg).map_err(|_| I2cError::BusError)?;
    let timing = regs.read32(timing_reg).map_err(|_| I2cError::BusError)?;
    let override_reg = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(cntl) || is_bad_read(override_reg) {
        return Err(I2cError::BusError);
    }
    Ok(I2cPortSnapshot {
        port,
        cntl,
        addr,
        timing,
        override_reg,
    })
}

fn wait_idle<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    cntl_reg: u32,
    delay_us: &mut D,
) -> Result<u32, I2cError> {
    poll_reg_until(
        regs,
        cntl_reg,
        POLL_LIMIT,
        10,
        |v| (v & CNTL_CYCLE_BUSY) == 0,
        delay_us,
    )
}

/// Reads a big-endian 16-bit register (e.g., INA3221 / INA219) over PMGR HW I2C.
///
/// `addr_7bit` is the 7-bit I2C device address (e.g., `0x40`..`0x43` for INA3221).
pub fn i2c_read_reg16_be<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    reg: u8,
    mut delay_us: D,
) -> Result<u16, I2cError> {
    let cntl_reg = port_reg(port, OFF_CNTL).ok_or(I2cError::InvalidPort)?;
    let addr_reg = port_reg(port, OFF_ADDR).ok_or(I2cError::InvalidPort)?;
    let data_reg = port_reg(port, OFF_DATA).ok_or(I2cError::InvalidPort)?;
    let ovr_reg = port_reg(port, OFF_OVERRIDE).ok_or(I2cError::InvalidPort)?;

    wait_idle(regs, cntl_reg, &mut delay_us)?;
    // Clear bit-bang override enable (bit 2) so HW I2C controller owns the bus (`_nv036630rm`).
    let ovr = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(ovr) {
        return Err(I2cError::BusError);
    }
    if (ovr & OVERRIDE_SIGNALS_ENABLE) != 0 {
        regs.write32(ovr_reg, ovr & !OVERRIDE_SIGNALS_ENABLE)
            .map_err(|_| I2cError::BusError)?;
    }

    let addr_val = (u32::from(addr_7bit) & ADDR_DAB_MASK) | (u32::from(reg) << ADDR_RAB_SHIFT);
    regs.write32(addr_reg, addr_val)
        .map_err(|_| I2cError::BusError)?;

    // START + RAB (write 1-byte register pointer) + repeated START + READ 2 bytes + STOP.
    let cmd = CNTL_GEN_START
        | CNTL_GEN_STOP
        | CNTL_CMD_READ
        | CNTL_GEN_RAB
        | (2u32 << CNTL_BURST_SIZE_SHIFT);
    regs.write32(cntl_reg, cmd)
        .map_err(|_| I2cError::BusError)?;

    let status_word = wait_idle(regs, cntl_reg, &mut delay_us)?;
    let status = (status_word & CNTL_STATUS_MASK) >> CNTL_STATUS_SHIFT;
    match status {
        CNTL_STATUS_OKAY => {}
        CNTL_STATUS_NO_ACK => return Err(I2cError::NoAck),
        CNTL_STATUS_TIMEOUT => return Err(I2cError::Timeout),
        CNTL_STATUS_BUS_BUSY => return Err(I2cError::BusBusy),
        _ => return Err(I2cError::BusError),
    }

    let raw = regs.read32(data_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(raw) {
        return Err(I2cError::BusError);
    }
    let msb = (raw & 0xff) as u16;
    let lsb = ((raw >> 8) & 0xff) as u16;
    Ok((msb << 8) | lsb)
}

/// INA3221 register map (TI INA3221 3-channel shunt/bus power monitor).
pub const INA3221_REG_CONFIG: u8 = 0x00;
pub const INA3221_REG_CH1_SHUNT: u8 = 0x01;
pub const INA3221_REG_CH1_BUS: u8 = 0x02;
pub const INA3221_REG_CH2_SHUNT: u8 = 0x03;
pub const INA3221_REG_CH2_BUS: u8 = 0x04;
pub const INA3221_REG_CH3_SHUNT: u8 = 0x05;
pub const INA3221_REG_CH3_BUS: u8 = 0x06;
pub const INA3221_REG_CRIT1: u8 = 0x07;
pub const INA3221_REG_SUM: u8 = 0x0d;
pub const INA3221_REG_SUMLIM: u8 = 0x0e;
pub const INA3221_REG_MASK_ENABLE: u8 = 0x0f;
pub const INA3221_REG_MFG_ID: u8 = 0xfe;
pub const INA3221_REG_DIE_ID: u8 = 0xff;
pub const INA3221_MFG_ID_TI: u16 = 0x5449;
pub const INA3221_DIE_ID_3221: u16 = 0x3220;

pub const INA3221_MASK_CF1: u16 = 1 << 9;
pub const INA3221_MASK_CF2: u16 = 1 << 8;
pub const INA3221_MASK_CF3: u16 = 1 << 7;
pub const INA3221_MASK_SF: u16 = 1 << 6;
pub const INA3221_MASK_WF1: u16 = 1 << 5;
pub const INA3221_MASK_WF2: u16 = 1 << 4;
pub const INA3221_MASK_WF3: u16 = 1 << 3;
pub const INA3221_MASK_PVF: u16 = 1 << 2;
pub const INA3221_MASK_TCF: u16 = 1 << 1;
pub const INA3221_MASK_CVRF: u16 = 1 << 0;

/// Live 3-channel INA3221 reading from PMGR HW I2C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ina3221Reading {
    pub mfg_id: u16,
    pub die_id: u16,
    pub ch_mw: [u32; 3],
    pub total_mw: u32,
}

/// Full read-only INA3221 telemetry snapshot (`0x01..=0x07`, `0x0d..=0x0f`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ina3221Telemetry {
    pub shunt_raw: [u16; 3],
    pub bus_raw: [u16; 3],
    pub ch_ma: [i32; 3],
    pub ch_mv: [u32; 3],
    pub ch_mw: [u32; 3],
    pub total_mw: u32,
    pub crit1_raw: u16,
    pub sum_raw: u16,
    pub sumlim_raw: u16,
    pub mask_enable: u16,
}

/// Converts a 13-bit signed INA3221 shunt register (`[15:3]`, 40 uV/LSB) to milliamps.
pub const fn ina3221_shunt_ma_fxp8_8(shunt_raw: u16, shunt_fxp8_8: u32) -> i32 {
    if shunt_fxp8_8 == 0 {
        return 0;
    }
    let shunt_signed = ((shunt_raw as i16) >> 3) as i64;
    let shunt_uv = shunt_signed * 40;
    ((shunt_uv * 256) / (shunt_fxp8_8 as i64)) as i32
}

/// Converts a 15-bit signed INA3221 shunt-voltage sum/limit register (`[15:1]`, 40 uV/LSB) to
/// milliamps assuming equal shunt resistance across summed channels.
pub const fn ina3221_sum_ma_fxp8_8(sum_raw: u16, shunt_fxp8_8: u32) -> i32 {
    if shunt_fxp8_8 == 0 {
        return 0;
    }
    let sum_signed = ((sum_raw as i16) >> 1) as i64;
    let sum_uv = sum_signed * 40;
    ((sum_uv * 256) / (shunt_fxp8_8 as i64)) as i32
}

/// Decodes `[ch1_shunt, ch1_bus, ch2_shunt, ch2_bus, ch3_shunt, ch3_bus, crit1, sum, sumlim, mask_en]`.
pub const fn decode_ina3221_telemetry(
    raw: &[u16; 10],
    shunts_fxp8_8: [u32; 3],
) -> Ina3221Telemetry {
    let shunt_raw = [raw[0], raw[2], raw[4]];
    let bus_raw = [raw[1], raw[3], raw[5]];
    let ch_ma = [
        ina3221_shunt_ma_fxp8_8(shunt_raw[0], shunts_fxp8_8[0]),
        ina3221_shunt_ma_fxp8_8(shunt_raw[1], shunts_fxp8_8[1]),
        ina3221_shunt_ma_fxp8_8(shunt_raw[2], shunts_fxp8_8[2]),
    ];
    let ch_mv = [
        ((bus_raw[0] >> 3) as u32) * 8,
        ((bus_raw[1] >> 3) as u32) * 8,
        ((bus_raw[2] >> 3) as u32) * 8,
    ];
    let ch_mw = [
        ina3221_channel_mw_fxp8_8(shunt_raw[0], bus_raw[0], shunts_fxp8_8[0]),
        ina3221_channel_mw_fxp8_8(shunt_raw[1], bus_raw[1], shunts_fxp8_8[1]),
        ina3221_channel_mw_fxp8_8(shunt_raw[2], bus_raw[2], shunts_fxp8_8[2]),
    ];
    let total_mw = ch_mw[0].saturating_add(ch_mw[1]).saturating_add(ch_mw[2]);
    Ina3221Telemetry {
        shunt_raw,
        bus_raw,
        ch_ma,
        ch_mv,
        ch_mw,
        total_mw,
        crit1_raw: raw[6],
        sum_raw: raw[7],
        sumlim_raw: raw[8],
        mask_enable: raw[9],
    }
}

/// Standard-mode (~100 kHz) I2C bit-bang half-period delay (5 us).
const BB_DELAY_US: u32 = 5;

fn bb_set<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    scl: bool,
    sda: bool,
    delay_us: &mut D,
) -> Result<(), I2cError> {
    let v = OVERRIDE_SIGNALS_ENABLE
        | if scl { OVERRIDE_SCL_OUT } else { 0 }
        | if sda { OVERRIDE_SDA_OUT } else { 0 };
    regs.write32(ovr_reg, v).map_err(|_| I2cError::BusError)?;
    delay_us(BB_DELAY_US);
    Ok(())
}

fn bb_wait_scl_high<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    delay_us: &mut D,
) -> Result<(), I2cError> {
    poll_reg_until(
        regs,
        ovr_reg,
        200,
        5,
        |v| (v & OVERRIDE_SCL_IN) != 0,
        delay_us,
    )
    .map(|_| ())
}

fn bb_start<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    delay_us: &mut D,
) -> Result<(), I2cError> {
    bb_set(regs, ovr_reg, true, true, delay_us)?;
    bb_wait_scl_high(regs, ovr_reg, delay_us)?;
    bb_set(regs, ovr_reg, true, false, delay_us)?;
    bb_set(regs, ovr_reg, false, false, delay_us)
}

fn bb_stop<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    delay_us: &mut D,
) -> Result<(), I2cError> {
    let seq_res = (|| {
        bb_set(regs, ovr_reg, false, false, delay_us)?;
        bb_set(regs, ovr_reg, true, false, delay_us)?;
        bb_wait_scl_high(regs, ovr_reg, delay_us)?;
        bb_set(regs, ovr_reg, true, true, delay_us)
    })();
    // Always attempt to release bit-bang override back to HW idle even if an earlier
    // STOP step failed, and report any STOP or release failure to the caller.
    let release_res = regs
        .write32(ovr_reg, OVERRIDE_SCL_OUT | OVERRIDE_SDA_OUT)
        .map_err(|_| I2cError::BusError);
    seq_res.and(release_res)
}

fn bb_write_byte<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    byte: u8,
    delay_us: &mut D,
) -> Result<(), I2cError> {
    for bit in (0..8).rev() {
        let sda = ((byte >> bit) & 1) != 0;
        bb_set(regs, ovr_reg, false, sda, delay_us)?;
        bb_set(regs, ovr_reg, true, sda, delay_us)?;
        bb_wait_scl_high(regs, ovr_reg, delay_us)?;
        bb_set(regs, ovr_reg, false, sda, delay_us)?;
    }
    // Release SDA and clock ACK bit.
    bb_set(regs, ovr_reg, false, true, delay_us)?;
    bb_set(regs, ovr_reg, true, true, delay_us)?;
    bb_wait_scl_high(regs, ovr_reg, delay_us)?;
    let ack = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(ack) {
        return Err(I2cError::BusError);
    }
    bb_set(regs, ovr_reg, false, true, delay_us)?;
    if (ack & OVERRIDE_SDA_IN) != 0 {
        return Err(I2cError::NoAck);
    }
    Ok(())
}

fn bb_read_byte<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    ovr_reg: u32,
    send_ack: bool,
    delay_us: &mut D,
) -> Result<u8, I2cError> {
    let mut val = 0u8;
    for _ in 0..8 {
        bb_set(regs, ovr_reg, false, true, delay_us)?;
        bb_set(regs, ovr_reg, true, true, delay_us)?;
        bb_wait_scl_high(regs, ovr_reg, delay_us)?;
        let s = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
        if is_bad_read(s) {
            return Err(I2cError::BusError);
        }
        val <<= 1;
        if (s & OVERRIDE_SDA_IN) != 0 {
            val |= 1;
        }
        bb_set(regs, ovr_reg, false, true, delay_us)?;
    }
    // ACK = pull SDA low; NACK = leave SDA high.
    let ack_sda = !send_ack;
    bb_set(regs, ovr_reg, false, ack_sda, delay_us)?;
    bb_set(regs, ovr_reg, true, ack_sda, delay_us)?;
    bb_wait_scl_high(regs, ovr_reg, delay_us)?;
    bb_set(regs, ovr_reg, false, true, delay_us)?;
    Ok(val)
}

/// Outcome of a lightweight I2C address-only presence probe (`i2c_probe_addr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I2cProbeOutcome {
    /// Sink ACKed the 7-bit address byte and STOP/override release succeeded.
    Ack,
    /// Sink NACKed the address byte and STOP/override release succeeded.
    NoAck,
    /// Sink NACKed the address byte, and STOP/override release also failed.
    /// Callers can invalidate stale cached EDID while still treating the probe as failed.
    NoAckCleanupFailed,
    /// Bus/MMIO/timeout failure during probe or cleanup.
    Failed(I2cError),
}

/// Sends a lightweight I2C address-only probe (START, 7-bit address write, ACK check, STOP)
/// to check sink presence on `port` without holding the lock for a full multi-block EDID read.
/// Preserves a validly sampled NACK even if the trailing SCL-low write or STOP/override release
/// fails (`I2cProbeOutcome::NoAckCleanupFailed`).
pub fn i2c_probe_addr<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    mut delay_us: D,
) -> I2cProbeOutcome {
    let Some(ovr_reg) = port_reg(port, OFF_OVERRIDE) else {
        return I2cProbeOutcome::Failed(I2cError::InvalidPort);
    };
    let Ok(init) = regs.read32(ovr_reg) else {
        return I2cProbeOutcome::Failed(I2cError::BusError);
    };
    if is_bad_read(init) {
        return I2cProbeOutcome::Failed(I2cError::BusError);
    }
    let mut sampled_ack: Option<bool> = None;
    let res = (|| {
        bb_start(regs, ovr_reg, &mut delay_us)?;
        let byte = addr_7bit << 1;
        for bit in (0..8).rev() {
            let sda = ((byte >> bit) & 1) != 0;
            bb_set(regs, ovr_reg, false, sda, &mut delay_us)?;
            bb_set(regs, ovr_reg, true, sda, &mut delay_us)?;
            bb_wait_scl_high(regs, ovr_reg, &mut delay_us)?;
            bb_set(regs, ovr_reg, false, sda, &mut delay_us)?;
        }
        bb_set(regs, ovr_reg, false, true, &mut delay_us)?;
        bb_set(regs, ovr_reg, true, true, &mut delay_us)?;
        bb_wait_scl_high(regs, ovr_reg, &mut delay_us)?;
        let ack = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
        if is_bad_read(ack) {
            return Err(I2cError::BusError);
        }
        sampled_ack = Some((ack & OVERRIDE_SDA_IN) == 0);
        bb_set(regs, ovr_reg, false, true, &mut delay_us)?;
        Ok(())
    })();
    let stop_res = bb_stop(regs, ovr_reg, &mut delay_us);
    match (sampled_ack, res, stop_res) {
        (Some(true), Ok(()), Ok(())) => I2cProbeOutcome::Ack,
        (Some(false), Ok(()), Ok(())) => I2cProbeOutcome::NoAck,
        (Some(false), _, _) => I2cProbeOutcome::NoAckCleanupFailed,
        (_, _, Err(e)) | (_, Err(e), Ok(())) => I2cProbeOutcome::Failed(e),
        (None, Ok(()), Ok(())) => I2cProbeOutcome::Failed(I2cError::BusError),
    }
}

/// Reads `out.len()` bytes starting at 8-bit `offset` from 7-bit I2C device `addr_7bit`
/// via `NV_PMGR_I2C_OVERRIDE` bit-banging, optionally writing an E-DDC segment pointer
/// (`0x30`) first when `segment` is `Some(seg)` with `seg != 0`.
pub fn i2c_bitbang_read_bytes<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    segment: Option<u8>,
    offset: u8,
    out: &mut [u8],
    mut delay_us: D,
) -> Result<(), I2cError> {
    if out.is_empty() {
        return Ok(());
    }
    let ovr_reg = port_reg(port, OFF_OVERRIDE).ok_or(I2cError::InvalidPort)?;
    let init = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(init) {
        return Err(I2cError::BusError);
    }
    let res = (|| {
        if let Some(seg) = segment
            && seg != 0
        {
            bb_start(regs, ovr_reg, &mut delay_us)?;
            bb_write_byte(regs, ovr_reg, DDC_SEGMENT_ADDR << 1, &mut delay_us)?;
            bb_write_byte(regs, ovr_reg, seg, &mut delay_us)?;
        }
        bb_start(regs, ovr_reg, &mut delay_us)?;
        bb_write_byte(regs, ovr_reg, addr_7bit << 1, &mut delay_us)?;
        bb_write_byte(regs, ovr_reg, offset, &mut delay_us)?;
        bb_start(regs, ovr_reg, &mut delay_us)?;
        bb_write_byte(regs, ovr_reg, (addr_7bit << 1) | 1, &mut delay_us)?;
        let last = out.len() - 1;
        let mut i = 0usize;
        while i < out.len() {
            out[i] = bb_read_byte(regs, ovr_reg, i < last, &mut delay_us)?;
            i += 1;
        }
        Ok(())
    })();
    let stop_res = bb_stop(regs, ovr_reg, &mut delay_us);
    res.and(stop_res)
}

/// Writes `data` to 8-bit register `reg` on 7-bit I2C device `addr_7bit` via
/// `NV_PMGR_I2C_OVERRIDE` bit-banging (e.g., HDMI 2.0 SCDC `0x54` register `0x20`).
pub fn i2c_bitbang_write_bytes<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    reg: u8,
    data: &[u8],
    mut delay_us: D,
) -> Result<(), I2cError> {
    let ovr_reg = port_reg(port, OFF_OVERRIDE).ok_or(I2cError::InvalidPort)?;
    let init = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(init) {
        return Err(I2cError::BusError);
    }
    let res = (|| {
        bb_start(regs, ovr_reg, &mut delay_us)?;
        bb_write_byte(regs, ovr_reg, addr_7bit << 1, &mut delay_us)?;
        bb_write_byte(regs, ovr_reg, reg, &mut delay_us)?;
        let mut i = 0usize;
        while i < data.len() {
            bb_write_byte(regs, ovr_reg, data[i], &mut delay_us)?;
            i += 1;
        }
        Ok(())
    })();
    let stop_res = bb_stop(regs, ovr_reg, &mut delay_us);
    res.and(stop_res)
}

/// Reads a single 128-byte EDID / CTA-861 extension `block` (`0..=7`) over PMGR DDC I2C,
/// using E-DDC segment pointer `0x30` whenever `block >= 2`.
pub fn i2c_read_edid_block<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    block: u8,
    out: &mut [u8; EDID_BLOCK_BYTES],
    delay_us: D,
) -> Result<(), I2cError> {
    let segment = (block >= 2).then_some(block / 2);
    let offset = (block & 1) * (EDID_BLOCK_BYTES as u8);
    i2c_bitbang_read_bytes(regs, port, DDC_EDID_ADDR, segment, offset, out, delay_us)
}

/// Reads the base 128-byte EDID block and any advertised CTA-861 extension blocks that fit
/// in `out` (up to 4 blocks / 512 bytes) over PMGR DDC I2C. Returns total bytes read.
pub fn i2c_read_edid<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    out: &mut [u8],
    mut delay_us: D,
) -> Result<usize, I2cError> {
    if out.len() < EDID_BLOCK_BYTES {
        return Err(I2cError::BusError);
    }
    let mut block0 = [0u8; EDID_BLOCK_BYTES];
    i2c_read_edid_block(regs, port, 0, &mut block0, &mut delay_us)?;
    le::idx::copy(&mut out[..EDID_BLOCK_BYTES], &block0);

    let ext_blocks = usize::from(block0[126]).min(3);
    let max_blocks = (out.len() / EDID_BLOCK_BYTES).min(1 + ext_blocks);
    let mut total = EDID_BLOCK_BYTES;
    let mut blk = 1usize;
    while blk < max_blocks {
        let mut ext = [0u8; EDID_BLOCK_BYTES];
        if i2c_read_edid_block(regs, port, blk as u8, &mut ext, &mut delay_us).is_err() {
            break;
        }
        le::idx::copy(&mut out[total..total + EDID_BLOCK_BYTES], &ext);
        total += EDID_BLOCK_BYTES;
        blk += 1;
    }
    Ok(total)
}

/// Writes HDMI 2.0 SCDC `TMDS_Config` (`0x54` reg `0x20`) to enable/disable TMDS scrambling
/// and 1/40 clock ratio for pixel clocks above 340 MHz.
pub fn i2c_scdc_configure_tmds<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    scramble: bool,
    div4: bool,
    delay_us: D,
) -> Result<(), I2cError> {
    let val = if scramble {
        HDMI_SCDC_TMDS_SCRAMBLING_EN
    } else {
        0
    } | if div4 {
        HDMI_SCDC_TMDS_BIT_CLOCK_RATIO_40X
    } else {
        0
    };
    i2c_bitbang_write_bytes(
        regs,
        port,
        HDMI_SCDC_ADDR,
        HDMI_SCDC_TMDS_CONFIG,
        &[val],
        delay_us,
    )
}

/// Reads a big-endian 16-bit register (e.g., INA3221) by bit-banging
/// `NV_PMGR_I2C_OVERRIDE` (`0x0000_d014 + port * 0x20`).
pub fn i2c_bitbang_read_reg16_be<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    reg: u8,
    delay_us: D,
) -> Result<u16, I2cError> {
    let mut buf = [0u8; 2];
    i2c_bitbang_read_bytes(regs, port, addr_7bit, None, reg, &mut buf, delay_us)?;
    Ok((u16::from(buf[0]) << 8) | u16::from(buf[1]))
}

/// Probes and reads a TI INA3221 on `(port, addr_7bit)` with per-channel shunt
/// resistances in integer milliohms (`shunt_mohm`, `0` disables a channel).
///
/// On Tesla V100-SXM2 (`DCB+0x12` entry 0 `4e 80 00 00`, `P[10][0]`):
/// `port = 0`, `addr_7bit = 0x40`, `shunt_mohm = [1, 0, 1]`.
pub fn ina3221_read_board_power<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    shunt_mohm: [u32; 3],
    delay_us: D,
) -> Result<Ina3221Reading, I2cError> {
    ina3221_read_board_power_fxp8_8(
        regs,
        port,
        addr_7bit,
        [
            shunt_mohm[0].saturating_mul(256),
            shunt_mohm[1].saturating_mul(256),
            shunt_mohm[2].saturating_mul(256),
        ],
        delay_us,
    )
}

/// Probes and reads a TI INA3221 on `(port, addr_7bit)` with per-channel shunt
/// resistances encoded as UFXP8.8 milliohms (`1/256 mOhm`, e.g., `0x0500` = `5.0 mOhm`,
/// `0x0280` = `2.5 mOhm`, `0` disables a channel).
pub fn ina3221_read_board_power_fxp8_8<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    shunt_fxp8_8: [u32; 3],
    mut delay_us: D,
) -> Result<Ina3221Reading, I2cError> {
    let mfg_id =
        i2c_bitbang_read_reg16_be(regs, port, addr_7bit, INA3221_REG_MFG_ID, &mut delay_us)?;
    let die_id =
        i2c_bitbang_read_reg16_be(regs, port, addr_7bit, INA3221_REG_DIE_ID, &mut delay_us)?;
    if mfg_id != INA3221_MFG_ID_TI || die_id != INA3221_DIE_ID_3221 {
        return Ok(Ina3221Reading {
            mfg_id,
            die_id,
            ch_mw: [0; 3],
            total_mw: 0,
        });
    }
    let mut ch_mw = [0u32; 3];
    let mut total_mw = 0u32;
    let regs_pair = [
        (INA3221_REG_CH1_SHUNT, INA3221_REG_CH1_BUS),
        (INA3221_REG_CH2_SHUNT, INA3221_REG_CH2_BUS),
        (INA3221_REG_CH3_SHUNT, INA3221_REG_CH3_BUS),
    ];
    for i in 0..3 {
        if shunt_fxp8_8[i] == 0 {
            continue;
        }
        let shunt =
            i2c_bitbang_read_reg16_be(regs, port, addr_7bit, regs_pair[i].0, &mut delay_us)?;
        let bus = i2c_bitbang_read_reg16_be(regs, port, addr_7bit, regs_pair[i].1, &mut delay_us)?;
        let mw = ina3221_channel_mw_fxp8_8(shunt, bus, shunt_fxp8_8[i]);
        ch_mw[i] = mw;
        total_mw = total_mw.saturating_add(mw);
    }
    Ok(Ina3221Reading {
        mfg_id,
        die_id,
        ch_mw,
        total_mw,
    })
}

/// GM200 PMGR HW I2C controller flags verified on Tesla M40 (`nv-kernel.o` `_nv048191rm`,
/// `_nv014310rm`, `_nv014322rm`) and live BAR0 readback (`0x00d040=0xb0`, `0x00d048=0x0168_0050`).
pub const CNTL_GM200_HW_ENABLE: u32 = 1 << 5;
pub const CNTL_GM200_BUSY: u32 = 1 << 31;
pub const CNTL_GM200_STATUS_SHIFT: u32 = 29;
pub const CNTL_GM200_STATUS_MASK: u32 = 0x03 << CNTL_GM200_STATUS_SHIFT;
pub const GM200_I2C_TIMING_100KHZ: u32 = 0x0168_0050;

fn wait_gm200_hw_idle<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    cntl_reg: u32,
    delay_us: &mut D,
) -> Result<u32, I2cError> {
    poll_reg_until(
        regs,
        cntl_reg,
        500,
        10,
        |v| (v & CNTL_GM200_BUSY) == 0,
        delay_us,
    )
}

/// Reads a big-endian 16-bit register via GM200 PMGR HW I2C (`0x00d040..0x00d04c`).
/// Uses bit 5 (`0x20`), bit-31 busy polling, `[30:29]` status, and raw BE `DATA[15:0]`.
pub fn i2c_hw_read_reg16_be_gm200<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    reg: u8,
    delay_us: &mut D,
) -> Result<u16, I2cError> {
    let cntl_reg = port_reg(port, OFF_CNTL).ok_or(I2cError::InvalidPort)?;
    let addr_reg = port_reg(port, OFF_ADDR).ok_or(I2cError::InvalidPort)?;
    let data_reg = port_reg(port, OFF_DATA).ok_or(I2cError::InvalidPort)?;

    wait_gm200_hw_idle(regs, cntl_reg, delay_us)?;
    let addr_val = (u32::from(addr_7bit) & ADDR_DAB_MASK) | (u32::from(reg) << ADDR_RAB_SHIFT);
    regs.write32(addr_reg, addr_val)
        .map_err(|_| I2cError::BusError)?;
    let cmd = CNTL_GEN_START
        | CNTL_GEN_STOP
        | CNTL_CMD_READ
        | CNTL_GEN_RAB
        | CNTL_GM200_HW_ENABLE
        | (2u32 << CNTL_BURST_SIZE_SHIFT);
    regs.write32(cntl_reg, cmd)
        .map_err(|_| I2cError::BusError)?;
    let status_word = wait_gm200_hw_idle(regs, cntl_reg, delay_us)?;
    match (status_word & CNTL_GM200_STATUS_MASK) >> CNTL_GM200_STATUS_SHIFT {
        CNTL_STATUS_OKAY => {}
        CNTL_STATUS_NO_ACK => return Err(I2cError::NoAck),
        CNTL_STATUS_TIMEOUT => return Err(I2cError::Timeout),
        CNTL_STATUS_BUS_BUSY => return Err(I2cError::BusBusy),
        _ => return Err(I2cError::BusError),
    }
    let raw = regs.read32(data_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(raw) {
        return Err(I2cError::BusError);
    }
    Ok(raw as u16)
}

/// Probes and reads a TI INA3221 via GM200 PMGR HW I2C (`0x00d048=0x0168_0050`,
/// `CMD_RESET=0x0c`, `CMD=0xb7`). Fails fast if `OVERRIDE_SIGNALS_ENABLE` stays stuck set
/// (e.g., locked by a prior proprietary driver session) instead of overwriting live state.
pub fn ina3221_read_board_power_hw_fxp8_8<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    port: u32,
    addr_7bit: u8,
    shunt_fxp8_8: [u32; 3],
    mut delay_us: D,
) -> Result<Ina3221Reading, I2cError> {
    let cntl_reg = port_reg(port, OFF_CNTL).ok_or(I2cError::InvalidPort)?;
    let timing_reg = port_reg(port, OFF_TIMING).ok_or(I2cError::InvalidPort)?;
    let ovr_reg = port_reg(port, OFF_OVERRIDE).ok_or(I2cError::InvalidPort)?;

    let ovr = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(ovr) {
        return Err(I2cError::BusError);
    }
    if (ovr & OVERRIDE_SIGNALS_ENABLE) != 0 {
        regs.write32(ovr_reg, ovr & !OVERRIDE_SIGNALS_ENABLE)
            .map_err(|_| I2cError::BusError)?;
        let ovr_rb = regs.read32(ovr_reg).map_err(|_| I2cError::BusError)?;
        if is_bad_read(ovr_rb) || (ovr_rb & OVERRIDE_SIGNALS_ENABLE) != 0 {
            return Err(I2cError::BusBusy);
        }
    }
    let timing = regs.read32(timing_reg).map_err(|_| I2cError::BusError)?;
    if is_bad_read(timing) {
        return Err(I2cError::BusError);
    }
    if timing != GM200_I2C_TIMING_100KHZ {
        // Reset controller to idle before re-programming TIMING.
        regs.write32(cntl_reg, CNTL_CMD_RESET)
            .map_err(|_| I2cError::BusError)?;
        wait_gm200_hw_idle(regs, cntl_reg, &mut delay_us)?;
        regs.write32(timing_reg, GM200_I2C_TIMING_100KHZ)
            .map_err(|_| I2cError::BusError)?;
    }

    let mfg_id =
        i2c_hw_read_reg16_be_gm200(regs, port, addr_7bit, INA3221_REG_MFG_ID, &mut delay_us)?;
    let die_id =
        i2c_hw_read_reg16_be_gm200(regs, port, addr_7bit, INA3221_REG_DIE_ID, &mut delay_us)?;
    if mfg_id != INA3221_MFG_ID_TI || die_id != INA3221_DIE_ID_3221 {
        return Ok(Ina3221Reading {
            mfg_id,
            die_id,
            ch_mw: [0; 3],
            total_mw: 0,
        });
    }
    let mut ch_mw = [0u32; 3];
    let mut total_mw = 0u32;
    let regs_pair = [
        (INA3221_REG_CH1_SHUNT, INA3221_REG_CH1_BUS),
        (INA3221_REG_CH2_SHUNT, INA3221_REG_CH2_BUS),
        (INA3221_REG_CH3_SHUNT, INA3221_REG_CH3_BUS),
    ];
    for i in 0..3 {
        if shunt_fxp8_8[i] == 0 {
            continue;
        }
        let shunt =
            i2c_hw_read_reg16_be_gm200(regs, port, addr_7bit, regs_pair[i].0, &mut delay_us)?;
        let bus = i2c_hw_read_reg16_be_gm200(regs, port, addr_7bit, regs_pair[i].1, &mut delay_us)?;
        let mw = ina3221_channel_mw_fxp8_8(shunt, bus, shunt_fxp8_8[i]);
        ch_mw[i] = mw;
        total_mw = total_mw.saturating_add(mw);
    }
    Ok(Ina3221Reading {
        mfg_id,
        die_id,
        ch_mw,
        total_mw,
    })
}

/// Candidate PMGR I2C ports for INA3221 fallback discovery (matches GV100 probe order).
pub const INA3221_PROBE_PORTS: [u32; 10] = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9];
/// Standard 7-bit TI INA3221 strap addresses (`A0 = GND/VS/SDA/SCL`).
pub const INA3221_PROBE_ADDRS: [u8; 4] = [0x40, 0x41, 0x42, 0x43];

/// Scans idle-high PMGR I2C ports (`INA3221_PROBE_PORTS`) and addresses (`0x40..=0x43`)
/// for a TI INA3221 (`mfg_id == 0x5449`, `die_id == 0x3220`), skipping `(preferred_port, preferred_addr)`
/// which the caller already probed. Preserves caller's VBIOS shunt resistances.
pub fn ina3221_find_fxp8_8<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    preferred_port: u32,
    preferred_addr: u8,
    shunt_fxp8_8: [u32; 3],
    mut delay_us: D,
) -> Option<(u32, u8, Ina3221Reading)> {
    for &port in &INA3221_PROBE_PORTS {
        let Ok(snap) = snapshot_port(regs, port) else {
            continue;
        };
        if !snap.lines_idle_high() {
            continue;
        }
        for &addr in &INA3221_PROBE_ADDRS {
            if port == preferred_port && addr == preferred_addr {
                continue;
            }
            if let Ok(reading) =
                ina3221_read_board_power_fxp8_8(regs, port, addr, shunt_fxp8_8, &mut delay_us)
            {
                if reading.mfg_id == INA3221_MFG_ID_TI && reading.die_id == INA3221_DIE_ID_3221 {
                    return Some((port, addr, reading));
                }
            }
        }
    }
    None
}

/// Converts INA3221 raw shunt/bus registers to channel power in milliwatts.
///
/// - Shunt register: signed 13-bit in bits `[15:3]`, LSB = `40 uV`.
/// - Bus register: unsigned 13-bit in bits `[15:3]`, LSB = `8 mV`.
/// - `shunt_mohm`: shunt resistance in integer milliohms (e.g., `5` for 5 mOhm).
pub const fn ina3221_channel_mw(shunt_raw: u16, bus_raw: u16, shunt_mohm: u32) -> u32 {
    ina3221_channel_mw_fxp8_8(shunt_raw, bus_raw, shunt_mohm.saturating_mul(256))
}

/// Converts INA3221 raw shunt/bus registers to channel power in milliwatts for a shunt
/// resistance encoded in UFXP8.8 milliohms (`1/256 mOhm`).
pub const fn ina3221_channel_mw_fxp8_8(shunt_raw: u16, bus_raw: u16, shunt_fxp8_8: u32) -> u32 {
    if shunt_fxp8_8 == 0 {
        return 0;
    }
    let shunt_signed = (shunt_raw as i16) >> 3;
    if shunt_signed <= 0 {
        return 0;
    }
    let shunt_uv = (shunt_signed as u64) * 40;
    let bus_mv = ((bus_raw >> 3) as u64) * 8;
    // I (mA) = V_shunt (uV) / (R_shunt_fxp8_8 / 256 mOhm) = (V_shunt * 256) / R_shunt_fxp8_8.
    let current_ma = (shunt_uv * 256) / (shunt_fxp8_8 as u64);
    ((bus_mv * current_ma) / 1_000) as u32
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::test_mmio::MockBar0;
    use nv_rs_abi::NvStatus;

    #[test]
    fn port_register_offsets_match_580_178_04() {
        assert_eq!(port_reg(0, OFF_CNTL), Some(0x0000_d000));
        assert_eq!(port_reg(0, OFF_OVERRIDE), Some(0x0000_d014));
        assert_eq!(port_reg(2, OFF_ADDR), Some(0x0000_d044));
        assert_eq!(port_reg(2, OFF_OVERRIDE), Some(0x0000_d054));
        assert_eq!(port_reg(10, OFF_CNTL), None);
    }

    #[test]
    fn i2c_read_reg16_be_decodes_msb_first() {
        let mut regs = MockBar0::new();
        // Port 2 DATA returns 0x0000_3412 -> byte0=0x12 (MSB), byte1=0x34 (LSB) -> 0x1234.
        regs.set(0x0000_d04c, 0x0000_3412);
        let val = i2c_read_reg16_be(&mut regs, 2, 0x40, 0x01, |_| {}).unwrap();
        assert_eq!(val, 0x1234);
        assert_eq!(regs.get(0x0000_d044), 0x40 | (1 << 11));
    }

    #[test]
    fn ina3221_power_math() {
        // Shunt = 1000 * 40 uV = 40 mV across 5 mOhm -> 8000 mA = 8 A.
        // Bus = 1500 * 8 mV = 12,000 mV = 12 V -> 96 W = 96,000 mW.
        let shunt_raw = (1000u16) << 3;
        let bus_raw = (1500u16) << 3;
        assert_eq!(ina3221_channel_mw(shunt_raw, bus_raw, 5), 96_000);
        // UFXP8.8 encoding: 0x0500 = 5.0 mOhm -> 96 W; 0x0280 = 2.5 mOhm -> 192 W.
        assert_eq!(
            ina3221_channel_mw_fxp8_8(shunt_raw, bus_raw, 0x0500),
            96_000
        );
        assert_eq!(
            ina3221_channel_mw_fxp8_8(shunt_raw, bus_raw, 0x0280),
            192_000
        );
    }

    #[test]
    fn ina3221_telemetry_decodes_m40_snapshot() {
        let raw = [
            0x0540, 0x2f78, 0x0100, 0x2fe8, 0x0158, 0x2ff0, 0x1f40, 0x00ee, 0x186a, 0x3007,
        ];
        let t = decode_ina3221_telemetry(&raw, [0x0500; 3]);
        assert_eq!(t.ch_ma, [1344, 256, 344]);
        assert_eq!(t.ch_mv, [12_152, 12_264, 12_272]);
        assert_eq!(ina3221_shunt_ma_fxp8_8(t.crit1_raw, 0x0500), 8_000);
        assert_eq!(ina3221_sum_ma_fxp8_8(t.sum_raw, 0x0500), 952);
        assert_eq!(ina3221_sum_ma_fxp8_8(t.sumlim_raw, 0x0500), 25_000);
        assert_eq!(t.mask_enable & (INA3221_MASK_CF1 | INA3221_MASK_SF), 0);
        assert_eq!(
            t.mask_enable & (INA3221_MASK_PVF | INA3221_MASK_TCF | INA3221_MASK_CVRF),
            7
        );
    }

    #[test]
    fn i2c_detects_lost_gpu_ff_reads_as_bus_error() {
        let mut regs = MockBar0::new();
        regs.set(0x0000_d04c, u32::MAX); // DATA returns 0xffff_ffff
        assert_eq!(
            i2c_read_reg16_be(&mut regs, 2, 0x40, 0x01, |_| {}),
            Err(I2cError::BusError)
        );

        let mut regs = MockBar0::new();
        regs.set(0x0000_d054, u32::MAX); // OVERRIDE returns 0xffff_ffff
        assert_eq!(
            i2c_read_reg16_be(&mut regs, 2, 0x40, 0x01, |_| {}),
            Err(I2cError::BusError)
        );
    }

    #[test]
    fn bitbang_ddc_and_scdc_propagate_mock_bar0_faults_and_timeouts() {
        let ovr_reg = port_reg(3, OFF_OVERRIDE).unwrap();

        // 1. PRI-fault readback (0xbadf_5040) aborts immediately with BusError.
        let mut bar0 = MockBar0::new().with_default(0xbadf_5040);
        let mut edid = [0u8; 128];
        assert_eq!(
            i2c_read_edid(&mut bar0, 3, &mut edid, |_| {}),
            Err(I2cError::BusError)
        );
        assert_eq!(
            i2c_scdc_configure_tmds(&mut bar0, 3, true, true, |_| {}),
            Err(I2cError::BusError)
        );

        // 2. Transport read Err aborts with BusError.
        let mut bar0 = MockBar0::new();
        bar0.fail_reads(ovr_reg, GPU_IS_LOST);
        assert_eq!(
            i2c_read_edid(&mut bar0, 3, &mut edid, |_| {}),
            Err(I2cError::BusError)
        );

        // 3. SCL stuck low (OVERRIDE_SCL_IN never asserted) times out cleanly.
        let mut bar0 = MockBar0::new();
        bar0.set(ovr_reg, 0).set_read_only(ovr_reg);
        assert_eq!(
            i2c_scdc_configure_tmds(&mut bar0, 3, true, false, |_| {}),
            Err(I2cError::Timeout)
        );

        // 4. Out-of-range port and undersized EDID buffer are rejected cleanly.
        assert_eq!(
            i2c_scdc_configure_tmds(&mut bar0, PMGR_I2C_MAX_PORTS, true, false, |_| {}),
            Err(I2cError::InvalidPort)
        );
        let mut tiny = [0u8; 64];
        assert_eq!(
            i2c_read_edid(&mut bar0, 3, &mut tiny, |_| {}),
            Err(I2cError::BusError)
        );
    }

    /// Stateful bit-bang I2C target modeling DDC EDID (`0x50`), E-DDC segment (`0x30`),
    /// and HDMI 2.0 SCDC (`0x54`) over `NV_PMGR_I2C_OVERRIDE`.
    struct MockBitbangBus {
        ovr_reg: u32,
        prev_scl: bool,
        prev_sda: bool,
        sda_drive_low: bool,
        phase: u8, // 0=idle, 1=addr, 2=rx_data, 3=tx_data
        bit_idx: u8,
        cur_byte: u8,
        addr: u8,
        is_read: bool,
        rx_count: usize,
        segment: u8,
        segment_writes: std::vec::Vec<u8>,
        edid_offset: u8,
        edid: [u8; 384],
        scdc_reg: u8,
        scdc_writes: std::vec::Vec<(u8, u8)>,
        fail_override_release: bool,
        release_attempts: u32,
    }

    impl MockBitbangBus {
        fn new(port: u32) -> Self {
            Self {
                ovr_reg: port_reg(port, OFF_OVERRIDE).unwrap(),
                prev_scl: true,
                prev_sda: true,
                sda_drive_low: false,
                phase: 0,
                bit_idx: 0,
                cur_byte: 0,
                addr: 0,
                is_read: false,
                rx_count: 0,
                segment: 0,
                segment_writes: std::vec::Vec::new(),
                edid_offset: 0,
                edid: [0u8; 384],
                scdc_reg: 0,
                scdc_writes: std::vec::Vec::new(),
                fail_override_release: false,
                release_attempts: 0,
            }
        }

        fn next_read_byte(&mut self) -> u8 {
            if self.addr == DDC_EDID_ADDR {
                let idx = (usize::from(self.segment) * 256) + usize::from(self.edid_offset);
                self.edid_offset = self.edid_offset.wrapping_add(1);
                self.edid.get(idx).copied().unwrap_or(0)
            } else {
                0
            }
        }
    }

    impl RegisterIo for MockBitbangBus {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset != self.ovr_reg {
                return Ok(0);
            }
            let sda_in = if self.sda_drive_low {
                0
            } else {
                OVERRIDE_SDA_IN
            };
            Ok(OVERRIDE_SCL_IN | sda_in)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset != self.ovr_reg {
                return Ok(());
            }
            if (value & OVERRIDE_SIGNALS_ENABLE) == 0 {
                self.release_attempts += 1;
                if self.fail_override_release {
                    return Err(GPU_IS_LOST);
                }
                return Ok(());
            }
            let scl = (value & OVERRIDE_SCL_OUT) != 0;
            let sda = (value & OVERRIDE_SDA_OUT) != 0;

            if self.prev_scl && scl && self.prev_sda && !sda {
                // START / repeated START
                self.phase = 1;
                self.bit_idx = 0;
                self.cur_byte = 0;
                self.rx_count = 0;
                self.sda_drive_low = false;
            } else if self.prev_scl && scl && !self.prev_sda && sda {
                // STOP: per VESA E-DDC spec, STOP resets the segment pointer to 0.
                self.phase = 0;
                self.sda_drive_low = false;
                self.segment = 0;
            } else if !self.prev_scl && scl {
                // SCL rising edge
                match self.phase {
                    1 | 2 => {
                        if self.bit_idx < 8 {
                            self.cur_byte = (self.cur_byte << 1) | u8::from(sda);
                            self.bit_idx += 1;
                        } else {
                            // ACK clock rising edge: keep `sda_drive_low` held while SCL is high
                            // so the host's `read32` samples ACK; next SCL falling edge updates it.
                            self.bit_idx = 0;
                            if self.phase == 1 {
                                self.addr = self.cur_byte >> 1;
                                self.is_read = (self.cur_byte & 1) != 0;
                                if self.is_read {
                                    self.phase = 3;
                                    self.cur_byte = self.next_read_byte();
                                } else {
                                    self.phase = 2;
                                    self.cur_byte = 0;
                                }
                            } else {
                                if self.addr == DDC_SEGMENT_ADDR {
                                    self.segment = self.cur_byte;
                                    self.segment_writes.push(self.cur_byte);
                                } else if self.addr == DDC_EDID_ADDR && self.rx_count == 0 {
                                    self.edid_offset = self.cur_byte;
                                } else if self.addr == HDMI_SCDC_ADDR {
                                    if self.rx_count == 0 {
                                        self.scdc_reg = self.cur_byte;
                                    } else {
                                        self.scdc_writes.push((self.scdc_reg, self.cur_byte));
                                        self.scdc_reg = self.scdc_reg.wrapping_add(1);
                                    }
                                }
                                self.rx_count += 1;
                                self.cur_byte = 0;
                            }
                        }
                    }
                    3 => {
                        if self.bit_idx < 8 {
                            self.bit_idx += 1;
                        } else {
                            // Host ACK/NACK sampled on rising edge
                            self.bit_idx = 0;
                            if !sda {
                                self.cur_byte = self.next_read_byte();
                            } else {
                                self.phase = 0;
                            }
                        }
                    }
                    _ => {}
                }
            } else if self.prev_scl && !scl {
                // SCL falling edge: update slave SDA drive for ACK or TX bit.
                match self.phase {
                    1 => {
                        if self.bit_idx == 8 {
                            let target = self.cur_byte >> 1;
                            let known = target == DDC_EDID_ADDR
                                || target == DDC_SEGMENT_ADDR
                                || target == HDMI_SCDC_ADDR;
                            self.sda_drive_low = known;
                        } else {
                            self.sda_drive_low = false;
                        }
                    }
                    2 => {
                        self.sda_drive_low = self.bit_idx == 8;
                    }
                    3 if self.bit_idx < 8 => {
                        let bit = (self.cur_byte >> (7 - self.bit_idx)) & 1;
                        self.sda_drive_low = bit == 0;
                    }
                    _ => {
                        self.sda_drive_low = false;
                    }
                }
            }
            self.prev_scl = scl;
            self.prev_sda = sda;
            Ok(())
        }
    }

    #[test]
    fn ddc_edid_multiblock_and_eddc_segment_and_scdc_write() {
        let mut bus = MockBitbangBus::new(3);
        // Populate 3 blocks (base + 2 CTA-861 extensions -> block 2 uses E-DDC segment 1).
        bus.edid[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        bus.edid[126] = 2; // 2 extension blocks -> 384 bytes total
        bus.edid[128] = 0x02; // CTA-861 tag in block 1
        bus.edid[129] = 0x03;
        bus.edid[256] = 0x70; // DisplayID / ext block 2 in segment 1
        bus.edid[383] = 0x5a;

        let mut edid_out = [0u8; 512];
        let total = i2c_read_edid(&mut bus, 3, &mut edid_out, |_| {}).unwrap();
        assert_eq!(total, 384);
        assert_eq!(
            &edid_out[0..8],
            &[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]
        );
        assert_eq!(edid_out[128], 0x02);
        assert_eq!(edid_out[129], 0x03);
        assert_eq!(edid_out[256], 0x70);
        assert_eq!(edid_out[383], 0x5a);
        assert_eq!(bus.segment_writes, std::vec![1]);
        assert_eq!(bus.segment, 0); // STOP after block 2 reset the E-DDC segment pointer

        // Immediately reading block 0 on the same bus must return base block bytes (segment 0),
        // confirming STOP reset the segment pointer without needing an explicit segment 0 write.
        let mut blk0 = [0u8; EDID_BLOCK_BYTES];
        i2c_read_edid_block(&mut bus, 3, 0, &mut blk0, |_| {}).unwrap();
        assert_eq!(
            &blk0[0..8],
            &[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]
        );
        assert_eq!(blk0[126], 2);

        // HDMI 2.0 SCDC scrambling + 1/4 clock ratio write to 0x54 reg 0x20.
        i2c_scdc_configure_tmds(&mut bus, 3, true, true, |_| {}).unwrap();
        i2c_scdc_configure_tmds(&mut bus, 3, false, false, |_| {}).unwrap();
        assert_eq!(bus.scdc_writes, std::vec![(0x20, 0x03), (0x20, 0x00)]);
    }

    #[test]
    fn bitbang_propagates_override_release_error_and_preserves_transfer_error() {
        // 1. Payload succeeds on the wire, but the final override-disable write fails -> BusError.
        let mut bus = MockBitbangBus::new(3);
        bus.fail_override_release = true;
        assert_eq!(
            i2c_scdc_configure_tmds(&mut bus, 3, true, true, |_| {}),
            Err(I2cError::BusError)
        );
        assert_eq!(bus.scdc_writes, std::vec![(0x20, 0x03)]);
        assert_eq!(bus.release_attempts, 1);

        // 2. Read payload succeeds on the wire, but final override-disable write fails -> BusError.
        let mut blk0 = [0u8; EDID_BLOCK_BYTES];
        assert_eq!(
            i2c_read_edid_block(&mut bus, 3, 0, &mut blk0, |_| {}),
            Err(I2cError::BusError)
        );
        assert_eq!(bus.release_attempts, 2);

        // 3. Transfer fails first with NoAck (unknown slave 0x42), and release also fails:
        //    override release is still attempted, and the original NoAck error is preserved.
        let mut buf = [0u8; 2];
        assert_eq!(
            i2c_bitbang_read_bytes(&mut bus, 3, 0x42, None, 0, &mut buf, |_| {}),
            Err(I2cError::NoAck)
        );
        assert_eq!(bus.release_attempts, 3);
    }

    struct MockIna3221Bus {
        ovr_reg: u32,
        other_port_ovr: Option<u32>,
        addr7: u8,
        mfg_id: u16,
        die_id: u16,
        regs16: [u16; 7],
        reads: std::vec::Vec<u8>,
        prev_scl: bool,
        prev_sda: bool,
        sda_drive_low: bool,
        phase: u8, // 0=idle, 1=addr, 2=reg, 3=rx_msb, 4=rx_lsb
        bit_idx: u8,
        shift: u8,
        cur_reg: u8,
        tx_byte: u8,
        ack_pending: bool,
        sending_ack: bool,
    }

    impl MockIna3221Bus {
        fn new(port: u32, addr7: u8, mfg_id: u16, die_id: u16) -> Self {
            Self {
                ovr_reg: port_reg(port, OFF_OVERRIDE).unwrap(),
                other_port_ovr: None,
                addr7,
                mfg_id,
                die_id,
                regs16: [
                    0x7127,
                    (1000u16) << 3,
                    (1500u16) << 3,
                    (500u16) << 3,
                    (1500u16) << 3,
                    (250u16) << 3,
                    (1500u16) << 3,
                ],
                reads: std::vec::Vec::new(),
                prev_scl: true,
                prev_sda: true,
                sda_drive_low: false,
                phase: 0,
                bit_idx: 0,
                shift: 0,
                cur_reg: 0,
                tx_byte: 0,
                ack_pending: false,
                sending_ack: false,
            }
        }

        fn reg_val(&mut self, reg: u8, record: bool) -> u16 {
            if record {
                self.reads.push(reg);
            }
            match reg {
                INA3221_REG_MFG_ID => self.mfg_id,
                INA3221_REG_DIE_ID => self.die_id,
                r if (r as usize) < self.regs16.len() => self.regs16[r as usize],
                _ => 0,
            }
        }
    }

    impl RegisterIo for MockIna3221Bus {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == self.ovr_reg {
                let sda = if self.sda_drive_low || !self.prev_sda {
                    0
                } else {
                    OVERRIDE_SDA_IN
                };
                let scl = if self.prev_scl { OVERRIDE_SCL_IN } else { 0 };
                return Ok(scl | sda);
            }
            if self.other_port_ovr == Some(offset) {
                return Ok(OVERRIDE_SCL_IN | OVERRIDE_SDA_IN);
            }
            Ok(0)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset != self.ovr_reg {
                return Ok(());
            }
            let enabled = (value & OVERRIDE_SIGNALS_ENABLE) != 0;
            let scl = !enabled || (value & OVERRIDE_SCL_OUT) != 0;
            let sda = !enabled || (value & OVERRIDE_SDA_OUT) != 0;

            if self.prev_scl && scl {
                if self.prev_sda && !sda {
                    // START / repeated START
                    self.phase = 1;
                    self.bit_idx = 0;
                    self.shift = 0;
                    self.ack_pending = false;
                    self.sending_ack = false;
                    self.sda_drive_low = false;
                } else if !self.prev_sda && sda {
                    // STOP
                    self.phase = 0;
                    self.ack_pending = false;
                    self.sending_ack = false;
                    self.sda_drive_low = false;
                }
            } else if !self.prev_scl && scl {
                if self.ack_pending {
                    self.ack_pending = false;
                } else if self.phase == 1 || self.phase == 2 {
                    self.shift = (self.shift << 1) | u8::from(sda);
                    self.bit_idx += 1;
                } else if self.phase == 3 || self.phase == 4 {
                    self.bit_idx += 1;
                }
            } else if self.prev_scl && !scl {
                if self.sending_ack {
                    self.sending_ack = false;
                    self.sda_drive_low = false;
                    if self.phase == 3 {
                        self.tx_byte = (self.reg_val(self.cur_reg, true) >> 8) as u8;
                        self.bit_idx = 0;
                        self.sda_drive_low = (self.tx_byte & 0x80) == 0;
                    }
                } else if self.phase == 1 && self.bit_idx == 8 {
                    let addr = self.shift >> 1;
                    let rw = (self.shift & 1) != 0;
                    self.bit_idx = 0;
                    self.shift = 0;
                    if addr == self.addr7 {
                        self.sda_drive_low = true;
                        self.sending_ack = true;
                        self.ack_pending = true;
                        self.phase = if rw { 3 } else { 2 };
                    } else {
                        self.sda_drive_low = false;
                        self.phase = 0;
                    }
                } else if self.phase == 2 && self.bit_idx == 8 {
                    self.cur_reg = self.shift;
                    self.bit_idx = 0;
                    self.shift = 0;
                    self.sda_drive_low = true;
                    self.sending_ack = true;
                    self.ack_pending = true;
                } else if self.phase == 3 || self.phase == 4 {
                    if self.bit_idx == 8 {
                        self.sda_drive_low = false;
                        self.ack_pending = true;
                        if self.phase == 3 {
                            self.phase = 4;
                            self.tx_byte = (self.reg_val(self.cur_reg, false) & 0xff) as u8;
                            self.bit_idx = 0;
                        } else {
                            self.phase = 0;
                            self.bit_idx = 0;
                        }
                    } else {
                        let bit = (self.tx_byte >> (7 - self.bit_idx)) & 1;
                        self.sda_drive_low = bit == 0;
                    }
                }
            }
            self.prev_scl = scl;
            self.prev_sda = sda;
            Ok(())
        }
    }

    #[test]
    fn ina3221_checks_ids_before_reading_shunts_and_find_skips_preferred() {
        // 1. Valid TI INA3221 reads MFG/DIE then enabled channels only (ch2 shunt = 0 skipped).
        let mut bus = MockIna3221Bus::new(2, 0x40, INA3221_MFG_ID_TI, INA3221_DIE_ID_3221);
        let reading =
            ina3221_read_board_power_fxp8_8(&mut bus, 2, 0x40, [0x0500, 0, 0x0500], |_| {})
                .unwrap();
        assert_eq!(reading.mfg_id, INA3221_MFG_ID_TI);
        assert_eq!(reading.die_id, INA3221_DIE_ID_3221);
        assert_eq!(reading.ch_mw, [96_000, 0, 24_000]);
        assert_eq!(reading.total_mw, 120_000);
        assert_eq!(bus.reads, std::vec![0xfe, 0xff, 0x01, 0x02, 0x05, 0x06]);

        // 2. Bad MFG ID or DIE ID returns zeros with ZERO reads to shunt/bus regs 0x01..=0x06.
        for (mfg, die) in [(0x1234, INA3221_DIE_ID_3221), (INA3221_MFG_ID_TI, 0x9999)] {
            let mut bad = MockIna3221Bus::new(2, 0x40, mfg, die);
            let r =
                ina3221_read_board_power_fxp8_8(&mut bad, 2, 0x40, [0x0500; 3], |_| {}).unwrap();
            assert_eq!(r.ch_mw, [0; 3]);
            assert_eq!(r.total_mw, 0);
            assert_eq!(bad.reads, std::vec![0xfe, 0xff]);
        }

        // 3. Fallback discovery skips (preferred_port, preferred_addr) and finds valid INA3221.
        let mut alt = MockIna3221Bus::new(2, 0x41, INA3221_MFG_ID_TI, INA3221_DIE_ID_3221);
        alt.other_port_ovr = port_reg(2, OFF_OVERRIDE);
        let (found_port, found_addr, found) =
            ina3221_find_fxp8_8(&mut alt, 2, 0x40, [0x0500, 0, 0], |_| {}).unwrap();
        assert_eq!((found_port, found_addr, found.total_mw), (2, 0x41, 96_000));
    }

    #[test]
    fn gm200_hw_i2c_uses_bit5_timing_reset_status_and_raw_be() {
        struct MockGm200Hw {
            cntl: u32,
            addr: u32,
            timing: u32,
            ovr: u32,
            ovr_locked: bool,
            status_bits: u32,
            saw_reset: bool,
            saw_cmd_b7: bool,
            reads: std::vec::Vec<u8>,
        }
        impl RegisterIo for MockGm200Hw {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                Ok(match offset {
                    0x00d040 => self.cntl,
                    0x00d044 => self.addr,
                    0x00d048 => self.timing,
                    0x00d04c => {
                        let reg = ((self.addr & ADDR_RAB_MASK) >> ADDR_RAB_SHIFT) as u8;
                        self.reads.push(reg);
                        match reg {
                            INA3221_REG_MFG_ID => 0x0000_5449,
                            INA3221_REG_DIE_ID => 0x0000_3220,
                            INA3221_REG_CH1_SHUNT => 0x0000_0380,
                            INA3221_REG_CH1_BUS => 0x0000_2f88,
                            INA3221_REG_CH2_SHUNT => 0x0000_0060,
                            INA3221_REG_CH2_BUS => 0x0000_2ff0,
                            INA3221_REG_CH3_SHUNT => 0x0000_0210,
                            INA3221_REG_CH3_BUS => 0x0000_2ff0,
                            _ => 0,
                        }
                    }
                    0x00d054 => self.ovr,
                    _ => 0,
                })
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    0x00d040 => {
                        if value == CNTL_CMD_RESET {
                            self.saw_reset = true;
                            self.cntl = 0;
                        } else {
                            if value == 0x0000_00b7 {
                                self.saw_cmd_b7 = true;
                            }
                            self.cntl = (value & !CNTL_GM200_STATUS_MASK)
                                | (self.status_bits << CNTL_GM200_STATUS_SHIFT);
                        }
                    }
                    0x00d044 => self.addr = value,
                    0x00d048 => self.timing = value,
                    0x00d054 => {
                        if !self.ovr_locked {
                            self.ovr = (self.ovr & 0x30) | (value & 0x0f);
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
        }

        // Exact M40 live idle values verified on hardware (10.90 + 1.18 + 6.48 = 18.56 W).
        let mut hw = MockGm200Hw {
            cntl: 0x1000_0000,
            addr: 0,
            timing: 0x0001_010e,
            ovr: 0x33,
            ovr_locked: false,
            status_bits: CNTL_STATUS_OKAY,
            saw_reset: false,
            saw_cmd_b7: false,
            reads: std::vec::Vec::new(),
        };
        let r = ina3221_read_board_power_hw_fxp8_8(&mut hw, 2, 0x40, [0x0500; 3], |_| {}).unwrap();
        assert!(hw.saw_reset && hw.saw_cmd_b7 && hw.timing == GM200_I2C_TIMING_100KHZ);
        assert_eq!((r.mfg_id, r.die_id), (0x5449, 0x3220));
        assert_eq!(r.ch_mw, [10_902, 1_178, 6_479]);
        assert_eq!(r.total_mw, 18_559);
        assert_eq!(
            hw.reads,
            std::vec![0xfe, 0xff, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06]
        );

        // Locked OVERRIDE bit 2 (0x37 post-580) returns BusBusy immediately.
        hw.ovr = 0x37;
        hw.ovr_locked = true;
        assert_eq!(
            ina3221_read_board_power_hw_fxp8_8(&mut hw, 2, 0x40, [0x0500; 3], |_| {}),
            Err(I2cError::BusBusy)
        );

        // Status bits [30:29] map to NoAck / Timeout / BusBusy.
        hw.ovr = 0x33;
        hw.ovr_locked = false;
        for (st, want) in [
            (CNTL_STATUS_NO_ACK, I2cError::NoAck),
            (CNTL_STATUS_TIMEOUT, I2cError::Timeout),
            (CNTL_STATUS_BUS_BUSY, I2cError::BusBusy),
        ] {
            hw.status_bits = st;
            assert_eq!(
                i2c_hw_read_reg16_be_gm200(&mut hw, 2, 0x40, 0xfe, &mut |_| {}),
                Err(want)
            );
        }
    }
}
