//! PMU `RM_PMU_UNIT_I2C` (`0x01`) FBQ RPC encoding matching 580.178.04 `_nv013725rm` (`0x9b04f0`)
//! and `_nv013723rm` (`0x9afd20`).
use super::pmgr_i2c::{ina3221_read_board_power_with, I2cError, Ina3221Reading};
use super::pmu_fbq::{self, Queue, Transport};
use nv_rs_abi::NvStatus;

pub const UNIT_I2C: u8 = 0x01;
pub const FUNC_I2C_RX_QUEUE: u8 = 0x01;
pub const RPC_RX_BYTES: usize = 0x20;
pub const SCRATCH_ALIGNED_REG16_BYTES: usize = 4;
/// Offset in the PMU super-surface where `RX_QUEUE` returns read payload bytes (`_nv013725rm` `+0x1b8f0`).
pub const SURFACE_I2C_OFFSET: u32 = 0x1_b8f0;

const RX_FLAGS_BASE: u32 = 0x0f;
const FLAGS_INDEX_LEN_SHIFT: u32 = 5;
const FLAGS_FLAVOR_HW: u32 = 0x100;
const FLAGS_SPEED_100KHZ: u32 = 0x600;
const FLAGS_SPEED_200KHZ: u32 = 0x800;
const FLAGS_SPEED_300KHZ: u32 = 0xa00;
const FLAGS_SPEED_400KHZ: u32 = 0xc00;
const FLAGS_PORT_SHIFT: u32 = 12;

/// Encodes a 28-byte `RM_PMU_UNIT_I2C` `RX_QUEUE` RPC for a 16-bit big-endian device register
/// (`addr_7bit`, 1-byte `reg` index).
pub fn encode_rx_reg16(port: u32, addr_7bit: u8, reg: u8, speed_khz: u16) -> [u8; RPC_RX_BYTES] {
    let mut rpc = [0u8; RPC_RX_BYTES];
    rpc[1] = UNIT_I2C;
    rpc[2] = FUNC_I2C_RX_QUEUE;
    let addr_8bit = u16::from(addr_7bit) << 1;
    crate::le::idx::put_u16(&mut rpc, 0x10, addr_8bit);
    crate::le::idx::put_u16(&mut rpc, 0x12, 2);
    let speed_bits = if speed_khz <= 100 {
        FLAGS_SPEED_100KHZ
    } else if speed_khz <= 200 {
        FLAGS_SPEED_200KHZ
    } else if speed_khz <= 300 {
        FLAGS_SPEED_300KHZ
    } else {
        FLAGS_SPEED_400KHZ
    };
    let flags = RX_FLAGS_BASE
        | (1u32 << FLAGS_INDEX_LEN_SHIFT)
        | FLAGS_FLAVOR_HW
        | speed_bits
        | ((port & 0x1f) << FLAGS_PORT_SHIFT);
    crate::le::idx::put_u32(&mut rpc, 0x14, flags);
    rpc[0x18] = reg;
    rpc
}

/// Reads a big-endian 16-bit register over an active PMU FBQ session via `RM_PMU_UNIT_I2C`.
pub fn pmu_i2c_read_reg16_be<S: pmu_fbq::Io>(
    io: &mut S,
    transport: &mut Transport,
    port: u32,
    addr_7bit: u8,
    reg: u8,
    speed_khz: u16,
) -> Result<u16, I2cError> {
    if port >= super::pmgr_i2c::PMGR_I2C_MAX_PORTS {
        return Err(I2cError::InvalidPort);
    }
    let mut req = encode_rx_reg16(port, addr_7bit, reg, speed_khz);
    let status = transport
        .execute_with_scratch(io, Queue::Low, &mut req, SCRATCH_ALIGNED_REG16_BYTES)
        .map_err(|_| I2cError::BusError)?;
    if status != NvStatus::OK {
        return Err(map_pmu_status(status, req[5]));
    }
    let mut raw = [0u8; 4];
    io.surface_read(SURFACE_I2C_OFFSET, &mut raw)
        .map_err(|_| I2cError::BusError)?;
    Ok(u16::from_be_bytes([raw[0], raw[1]]))
}

fn map_pmu_status(status: NvStatus, fw_status: u8) -> I2cError {
    if status == pmu_fbq::TIMEOUT {
        I2cError::Timeout
    } else if status == NvStatus(0x14) && matches!(fw_status, 0x30 | 0x31) {
        I2cError::NoAck
    } else if status == NvStatus(0x14) && fw_status == 0x33 {
        I2cError::Timeout
    } else {
        I2cError::BusError
    }
}

/// Probes and reads a TI INA3221 through an active LS PMU (`RM_PMU_UNIT_I2C`) session.
pub fn ina3221_read_board_power_fxp8_8<S: pmu_fbq::Io>(
    io: &mut S,
    transport: &mut Transport,
    port: u32,
    addr_7bit: u8,
    shunt_fxp8_8: [u32; 3],
    speed_khz: u16,
) -> Result<Ina3221Reading, I2cError> {
    ina3221_read_board_power_with(shunt_fxp8_8, |reg| {
        pmu_i2c_read_reg16_be(io, transport, port, addr_7bit, reg, speed_khz)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_pmu_i2c_rx_reg16_matching_580_layout() {
        let req = encode_rx_reg16(2, 0x40, 0x02, 400);
        assert_eq!(req[0], 0x00);
        assert_eq!(req[1], UNIT_I2C);
        assert_eq!(req[2], FUNC_I2C_RX_QUEUE);
        assert_eq!(u16::from_le_bytes([req[0x10], req[0x11]]), 0x80);
        assert_eq!(u16::from_le_bytes([req[0x12], req[0x13]]), 2);
        // flags = 0x0f | (1 << 5) | 0x100 | 0xc00 | (2 << 12) = 0x2d2f
        assert_eq!(
            u32::from_le_bytes([req[0x14], req[0x15], req[0x16], req[0x17]]),
            0x0000_2d2f
        );
        assert_eq!(req[0x18], 0x02);
    }

    #[test]
    fn reads_ina3221_power_over_pascal_pmu_fbq() {
        extern crate std;
        use super::super::pmu_irq_service;
        use std::vec;

        struct MockPmuI2c {
            surface: vec::Vec<u8>,
            hpq_head: u32,
            msgq_head: u32,
            msgq_tail: u32,
            intr: u32,
        }

        impl MockPmuI2c {
            fn new() -> Self {
                Self {
                    surface: vec![0u8; 0x20_7a00],
                    hpq_head: 0,
                    msgq_head: 0,
                    msgq_tail: 0,
                    intr: 0,
                }
            }
            fn queue_reply(&mut self, seq: u8, mfg_be: u16) {
                let val_be = mfg_be.to_be_bytes();
                self.surface[SURFACE_I2C_OFFSET as usize..SURFACE_I2C_OFFSET as usize + 2]
                    .copy_from_slice(&val_be);
                let mut msg = [0u8; pmu_fbq::MESSAGE_ELEMENT as usize];
                msg[0] = pmu_fbq::UNIT_INIT;
                msg[1] = 0x18;
                msg[5] = 0x0f;
                msg[6] = 0x04;
                msg[0x0a..0x0c].copy_from_slice(&0x14u16.to_le_bytes());
                msg[0x14] = seq;
                msg[0x15] = 2;
                let off = pmu_fbq::MSGQ_OFFSET as usize
                    + (self.msgq_head as usize) * (pmu_fbq::MESSAGE_ELEMENT as usize);
                self.surface[off..off + msg.len()].copy_from_slice(&msg);
                self.msgq_head = (self.msgq_head + 1) % pmu_fbq::ELEMENTS;
                self.intr = 0x40;
            }
        }

        impl pmu_fbq::Io for MockPmuI2c {
            type Timeout = u32;
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                Ok(match offset {
                    pmu_fbq::GP10X_LPQ_HEAD => self.hpq_head,
                    pmu_fbq::MSGQ_HEAD => self.msgq_head,
                    pmu_fbq::MSGQ_TAIL => self.msgq_tail,
                    pmu_irq_service::IRQSTAT => self.intr,
                    pmu_irq_service::IRQMASK | pmu_irq_service::IRQDEST => 0x40,
                    _ => 0,
                })
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    pmu_fbq::GP10X_LPQ_HEAD => {
                        let prev = (value + pmu_fbq::ELEMENTS - 1) % pmu_fbq::ELEMENTS;
                        let cmd_off = pmu_fbq::LPQ_OFFSET as usize
                            + (prev as usize) * (pmu_fbq::COMMAND_ELEMENT as usize);
                        let reg = self.surface[cmd_off + pmu_fbq::REQUEST_OFFSET as usize + 0x18];
                        let seq = self.surface[cmd_off + 0x0b];
                        let ret_val = match reg {
                            0xfe => super::super::pmgr_i2c::INA3221_MFG_ID_TI,
                            0xff => super::super::pmgr_i2c::INA3221_DIE_ID_3221,
                            // Ch1/2/3 shunt (LSB = 40 uV) and bus (LSB = 8 mV):
                            0x01 | 0x03 | 0x05 => 0x0fa0, // 4000 -> 160,000 uV (with 10 mOhm -> 16 A)
                            0x02 | 0x04 | 0x06 => 0x01f4, // 500 -> 4,000 mV -> wait: *10 mOhm
                            _ => 0,
                        };
                        self.hpq_head = value;
                        let req_off = cmd_off + pmu_fbq::REQUEST_OFFSET as usize;
                        self.surface[req_off + 5] = 0;
                        self.queue_reply(seq, ret_val);
                    }
                    pmu_fbq::MSGQ_TAIL => self.msgq_tail = value,
                    pmu_irq_service::IRQSCLR => self.intr &= !value,
                    _ => {}
                }
                Ok(())
            }
            fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus> {
                let a = offset as usize;
                out.copy_from_slice(&self.surface[a..a + out.len()]);
                Ok(())
            }
            fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
                let a = offset as usize;
                self.surface[a..a + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            fn surface_write_command(
                &mut self,
                offset: u32,
                header: &[u8; pmu_fbq::REQUEST_OFFSET as usize],
                request: &[u8],
            ) -> Result<(), NvStatus> {
                let a = offset as usize;
                self.surface[a..a + header.len()].copy_from_slice(header);
                self.surface[a + header.len()..a + header.len() + request.len()]
                    .copy_from_slice(request);
                Ok(())
            }
            fn bus_flush(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
            fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
                Ok(0)
            }
            fn timeout_check(
                &mut self,
                t: &mut Self::Timeout,
                _line: u32,
            ) -> Result<NvStatus, NvStatus> {
                *t += 1;
                if *t > 100 {
                    Ok(pmu_fbq::TIMEOUT)
                } else {
                    Ok(NvStatus::OK)
                }
            }
            fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
                Ok(self.intr != 0)
            }
            fn init_done(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
            fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
                Ok(())
            }
            fn falcon_lookup(&mut self, _falcon: u32) -> Result<Option<bool>, NvStatus> {
                Ok(Some(false))
            }
            fn event_time(&mut self) -> Result<u32, NvStatus> {
                Ok(0)
            }
            fn event(
                &mut self,
                _handler: Option<&'static crate::gpu::pmu_events::Handler>,
                _message: &[u8; pmu_fbq::MESSAGE_ELEMENT as usize],
            ) -> Result<NvStatus, NvStatus> {
                Ok(NvStatus::OK)
            }
        }

        let mut io = MockPmuI2c::new();
        let mut init_msg = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        init_msg[0] = pmu_fbq::UNIT_INIT;
        init_msg[6] = 0;
        init_msg[0x20..0x22].copy_from_slice(&0x0400u16.to_le_bytes());
        init_msg[0x22..0x24].copy_from_slice(&0x1000u16.to_le_bytes());
        io.surface[pmu_fbq::MSGQ_OFFSET as usize
            ..pmu_fbq::MSGQ_OFFSET as usize + pmu_fbq::INIT_MESSAGE_BYTES]
            .copy_from_slice(&init_msg);
        io.msgq_head = 1;
        let mut transport = Transport::for_pascal();
        assert_eq!(transport.receive_init(&mut io), Ok(NvStatus::OK));

        let reading = ina3221_read_board_power_fxp8_8(
            &mut io,
            &mut transport,
            2,
            0x40,
            [10 << 8, 10 << 8, 10 << 8],
            100,
        )
        .unwrap();
        assert_eq!(reading.mfg_id, super::super::pmgr_i2c::INA3221_MFG_ID_TI);
        assert_eq!(reading.die_id, super::super::pmgr_i2c::INA3221_DIE_ID_3221);
        assert!(reading.total_mw > 0);
    }

    #[test]
    fn maps_transport_and_firmware_errors_cleanly() {
        assert_eq!(map_pmu_status(pmu_fbq::TIMEOUT, 0x04), I2cError::Timeout);
        assert_eq!(map_pmu_status(NvStatus(0x14), 0x30), I2cError::NoAck);
        assert_eq!(map_pmu_status(NvStatus(0x14), 0x31), I2cError::NoAck);
        assert_eq!(map_pmu_status(NvStatus(0x14), 0x33), I2cError::Timeout);
        assert_eq!(map_pmu_status(NvStatus(0x14), 0x34), I2cError::BusError);
        assert_eq!(map_pmu_status(NvStatus(0x1f), 0x02), I2cError::BusError);
        assert_eq!(map_pmu_status(NvStatus(0xffff), 0xff), I2cError::BusError);

        extern crate std;
        use std::vec;

        struct InitIo {
            surface: vec::Vec<u8>,
            msgq_head: u32,
        }
        impl pmu_fbq::Io for InitIo {
            type Timeout = ();
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    pmu_fbq::MSGQ_HEAD => Ok(self.msgq_head),
                    pmu_fbq::MSGQ_TAIL => Ok(0),
                    _ => Err(NvStatus(0xffff)),
                }
            }
            fn write32(&mut self, offset: u32, _value: u32) -> Result<(), NvStatus> {
                match offset {
                    pmu_fbq::MSGQ_TAIL => Ok(()),
                    _ => Err(NvStatus(0xffff)),
                }
            }
            fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus> {
                let start = offset as usize;
                out.copy_from_slice(&self.surface[start..start + out.len()]);
                Ok(())
            }
            fn surface_write(&mut self, _offset: u32, _bytes: &[u8]) -> Result<(), NvStatus> {
                Ok(())
            }
            fn bus_flush(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
            fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
                Ok(())
            }
            fn timeout_check(
                &mut self,
                _t: &mut Self::Timeout,
                _line: u32,
            ) -> Result<NvStatus, NvStatus> {
                Ok(NvStatus::OK)
            }
            fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
                Ok(false)
            }
            fn init_done(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
            fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
                Ok(())
            }
            fn falcon_lookup(&mut self, _falcon: u32) -> Result<Option<bool>, NvStatus> {
                Ok(Some(false))
            }
        }
        let mut init_io = InitIo {
            surface: vec![0u8; 0x20_7a00],
            msgq_head: 1,
        };
        let mut init_msg = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        init_msg[0] = pmu_fbq::UNIT_INIT;
        init_msg[0x20..0x22].copy_from_slice(&0x0400u16.to_le_bytes());
        init_msg[0x22..0x24].copy_from_slice(&0x1000u16.to_le_bytes());
        init_io.surface[pmu_fbq::MSGQ_OFFSET as usize
            ..pmu_fbq::MSGQ_OFFSET as usize + pmu_fbq::INIT_MESSAGE_BYTES]
            .copy_from_slice(&init_msg);
        let mut transport = Transport::for_pascal();
        assert_eq!(transport.receive_init(&mut init_io), Ok(NvStatus::OK));

        struct FailTransport {
            read_calls: usize,
        }
        impl pmu_fbq::Io for FailTransport {
            type Timeout = ();
            fn read32(&mut self, _offset: u32) -> Result<u32, NvStatus> {
                self.read_calls += 1;
                Err(NvStatus(0xffff))
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                Err(NvStatus(0xffff))
            }
            fn surface_read(&mut self, _offset: u32, _out: &mut [u8]) -> Result<(), NvStatus> {
                Err(NvStatus(0xffff))
            }
            fn surface_write(&mut self, _offset: u32, _bytes: &[u8]) -> Result<(), NvStatus> {
                Err(NvStatus(0xffff))
            }
            fn bus_flush(&mut self) -> Result<(), NvStatus> {
                Err(NvStatus(0xffff))
            }
            fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
                Ok(())
            }
            fn timeout_check(
                &mut self,
                _t: &mut Self::Timeout,
                _line: u32,
            ) -> Result<NvStatus, NvStatus> {
                Ok(NvStatus::OK)
            }
            fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
                Err(NvStatus(0xffff))
            }
            fn init_done(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
            fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
                Ok(())
            }
            fn falcon_lookup(&mut self, _falcon: u32) -> Result<Option<bool>, NvStatus> {
                Ok(Some(false))
            }
        }
        let mut io = FailTransport { read_calls: 0 };
        assert_eq!(
            pmu_i2c_read_reg16_be(&mut io, &mut transport, 2, 0x40, 0x02, 100),
            Err(I2cError::BusError)
        );
        assert!(io.read_calls > 0);
    }
}
