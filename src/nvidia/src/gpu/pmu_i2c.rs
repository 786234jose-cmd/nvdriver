//! Read-only GM200 `RM_PMU_UNIT_I2C` (`0x01`) command encoder and reply matcher.
//!
//! Verified against stock 580.196.07 `_nv013724rm` (`0x9b2260`), `_nv013722rm` (`0x9b1a90`),
//! `_nv036826rm` (`0x9b4446`), `_nv052467rm` (`0xa081e0`), and `gm20x.fw` `ovl[27]`
//! (`0x11350`/`0x11360`). Strictly read-only: no write command builder exists, `cmd[2]` is
//! hardcoded to `CMD_READ` (`0x01`), `flags[3:0]` is hardcoded to `0x0f` (repeated-start RX),
//! and `CONFIG` (`0x00`) / limit registers cannot be written through this API.

use nv_rs_abi::NvStatus;

use super::{pmgr_i2c, pmu_fbq::STATUS_PRESET};

/// `RM_PMU_UNIT_I2C` unit identifier.
pub const UNIT_I2C: u8 = 0x01;
/// `RM_PMU_I2C_CMD_ID_READ` (write is `0x00`, intentionally absent).
pub const CMD_READ: u8 = 0x01;
/// Physical command queue index for I2C transactions (`LPQ`).
pub const QUEUE_LPQ: u8 = 1;
/// DMEM command payload length for a 16-bit read (`0x20` bytes).
pub const CMD_READ_LEN: usize = 0x20;
/// Super-surface offset where `gm20x.fw` `ovl[27]` copies read data out (`0x1b8f0`).
pub const SURFACE_DATA_OFFSET: u64 = 0x1b8f0;
/// Output reservation passed in `pmu_sequence::Request::output_bytes` (`(2 + 3) & !3`).
pub const READ_OUTPUT_BYTES: u16 = 4;

/// 100 kHz standard-mode I2C speed encoding (`bits [11:9]` = `0b011` = `0x600`).
const SPEED_100KHZ: u32 = 0x600;
/// Optional `OBJI2C+0x24d` flag (`bit 8`).
const FLAG_HW_MODE: u32 = 0x100;
/// Repeated-start RX transaction flags (`START | RESTART | STOP | ADDRESS`).
const FLAGS_RX_REPEATED_START: u32 = 0x0f;

/// True iff `reg` is in the strictly read-only INA3221 telemetry/ID allowlist.
pub const fn is_allowed_ina3221_read_reg(reg: u8) -> bool {
    matches!(
        reg,
        pmgr_i2c::INA3221_REG_CH1_SHUNT
            | pmgr_i2c::INA3221_REG_CH1_BUS
            | pmgr_i2c::INA3221_REG_CH2_SHUNT
            | pmgr_i2c::INA3221_REG_CH2_BUS
            | pmgr_i2c::INA3221_REG_CH3_SHUNT
            | pmgr_i2c::INA3221_REG_CH3_BUS
            | pmgr_i2c::INA3221_REG_CRIT1
            | pmgr_i2c::INA3221_REG_SUM
            | pmgr_i2c::INA3221_REG_SUMLIM
            | pmgr_i2c::INA3221_REG_MASK_ENABLE
            | pmgr_i2c::INA3221_REG_MFG_ID
            | pmgr_i2c::INA3221_REG_DIE_ID
    )
}

/// Encodes one read-only 2-byte repeated-start `RM_PMU_UNIT_I2C` transaction for an INA3221
/// register (`addr_7bit` in `0x40..=0x43`, `port < 10`, `reg` in read-only allowlist).
pub fn encode_read_reg16(
    port: u8,
    addr_7bit: u8,
    reg: u8,
    hw_flag: bool,
) -> Result<[u8; CMD_READ_LEN], NvStatus> {
    if port >= 10 || !(0x40..=0x43).contains(&addr_7bit) || !is_allowed_ina3221_read_reg(reg) {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let flags = (u32::from(port & 0x1f) << 12)
        | SPEED_100KHZ
        | if hw_flag { FLAG_HW_MODE } else { 0 }
        | (1u32 << 5)
        | FLAGS_RX_REPEATED_START;
    let addr_8bit = u16::from(addr_7bit << 1);
    let mut cmd = [0u8; CMD_READ_LEN];
    cmd[0] = 0x00;
    cmd[1] = UNIT_I2C;
    cmd[2] = CMD_READ;
    cmd[3] = 0x00;
    cmd[4] = STATUS_PRESET;
    cmd[0x10..0x12].copy_from_slice(&addr_8bit.to_le_bytes());
    cmd[0x12..0x14].copy_from_slice(&2u16.to_le_bytes());
    cmd[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    cmd[0x18] = reg;
    Ok(cmd)
}

/// Matches an incoming MSGQ frame against an in-flight `RM_PMU_UNIT_I2C` sequence.
/// Returns `Some(true)` for RPC-style replies (`frame[5..7] == [0x0f, 0x04] && frame[20] == seq`),
/// `Some(false)` for classic unit replies (`frame[0] == 0x01 && frame[3] == seq && frame[4] == 0x00`),
/// and `None` for unrelated events.
pub fn is_i2c_reply(msg: &[u8], seq: u8) -> Option<bool> {
    if msg.get(5..7) == Some(&[0x0f, 0x04]) && msg.get(20) == Some(&seq) {
        return Some(true);
    }
    if msg.first() == Some(&UNIT_I2C) && msg.get(3) == Some(&seq) && msg.get(4) == Some(&0x00) {
        return Some(false);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_encode_port2_ina3221_ch1_shunt() {
        let cmd = encode_read_reg16(2, 0x40, pmgr_i2c::INA3221_REG_CH1_SHUNT, false).unwrap();
        assert_eq!(cmd[0..5], [0x00, 0x01, 0x01, 0x00, 0x1b]);
        assert_eq!(
            &cmd[0x10..0x19],
            &[0x80, 0x00, 0x02, 0x00, 0x2f, 0x26, 0x00, 0x00, 0x01]
        );
        let cmd_hw = encode_read_reg16(2, 0x40, pmgr_i2c::INA3221_REG_CH1_SHUNT, true).unwrap();
        assert_eq!(&cmd_hw[0x14..0x18], &[0x2f, 0x27, 0x00, 0x00]);
    }

    #[test]
    fn rejects_config_limits_bad_port_and_bad_addr() {
        assert_eq!(
            encode_read_reg16(2, 0x40, pmgr_i2c::INA3221_REG_CONFIG, false),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        for reg in [0x08u8, 0x09, 0x0a, 0x0b, 0x0c, 0x10, 0x11] {
            assert_eq!(
                encode_read_reg16(2, 0x40, reg, false),
                Err(NvStatus::INVALID_ARGUMENT)
            );
        }
        assert_eq!(
            encode_read_reg16(10, 0x40, pmgr_i2c::INA3221_REG_MFG_ID, false),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            encode_read_reg16(2, 0x3f, pmgr_i2c::INA3221_REG_MFG_ID, false),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            encode_read_reg16(2, 0x44, pmgr_i2c::INA3221_REG_DIE_ID, false),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        for reg in [
            0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0d, 0x0e, 0x0f, 0xfe, 0xff,
        ] {
            assert!(encode_read_reg16(2, 0x40, reg, false).is_ok());
        }
    }

    #[test]
    fn matches_both_reply_shapes() {
        let mut rpc = [0u8; 24];
        rpc[5] = 0x0f;
        rpc[6] = 0x04;
        rpc[20] = 7;
        assert_eq!(is_i2c_reply(&rpc, 7), Some(true));
        assert_eq!(is_i2c_reply(&rpc, 8), None);

        let unit = [0x01u8, 0x02, 0x08, 7, 0x00, 0x00];
        assert_eq!(is_i2c_reply(&unit, 7), Some(false));
        assert_eq!(is_i2c_reply(&unit, 8), None);
        assert_eq!(is_i2c_reply(&[0x01, 0x02, 0x08, 7, 0x01], 7), None);
    }
}
