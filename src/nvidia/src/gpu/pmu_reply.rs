//! GV100 direct-DMEM runtime message consumer.
use super::{
    pmu_dmem::{read_dmem, MESSAGE_HEAD, MESSAGE_TAIL},
    pmu_init::{Queue, MAX_FRAME},
    registers::RegisterIo,
};
use nv_rs_abi::NvStatus;

const MAX_UNIT: u8 = 0x22;
const MAX_RUNTIME_FRAME: usize = 0x40;
const HEADER: u32 = 4;
const INVALID_FRAME: NvStatus = NvStatus(0xffff);

#[derive(Default)]
pub struct Receiver {
    uncertain_tail: Option<NvStatus>,
}

pub enum Message<'a> {
    Event(&'a [u8]),
    Command { sequence: u8, flags: u8 },
}

pub fn classify(frame: &[u8]) -> Result<Message<'_>, NvStatus> {
    if frame.get(5..7) != Some(&[0xf, 4]) {
        return Ok(Message::Event(frame));
    }
    let [sequence, flags] = frame.get(20..22).ok_or(INVALID_FRAME)? else {
        return Err(INVALID_FRAME);
    };
    Ok(Message::Command {
        sequence: *sequence,
        flags: *flags,
    })
}

impl Receiver {
    /// Returns the sticky error if a prior `MESSAGE_TAIL` write left the reply tail uncertain.
    pub const fn uncertain_tail(&self) -> Option<NvStatus> {
        self.uncertain_tail
    }

    /// Read and acknowledge a complete runtime frame. The caller holds
    /// the direct port lock and serializes the single host tail writer.
    pub fn receive<'a>(
        &mut self,
        registers: &mut impl RegisterIo,
        queue: Queue,
        scratch: &'a mut [u8; MAX_FRAME],
    ) -> Result<Option<&'a [u8]>, NvStatus> {
        if let Some(status) = self.uncertain_tail {
            return Err(status);
        }
        let end = queue
            .offset
            .checked_add(queue.bytes)
            .filter(|&end| end <= 0x10000)
            .ok_or(INVALID_FRAME)?;
        let valid =
            |cursor: u32| cursor.is_multiple_of(HEADER) && (queue.offset..end).contains(&cursor);
        if queue.index != 2
            || queue.physical_index != 0
            || !valid(queue.offset)
            || !end.is_multiple_of(HEADER)
        {
            return Err(INVALID_FRAME);
        }

        let head = registers.read32(MESSAGE_HEAD)?;
        let tail = registers.read32(MESSAGE_TAIL)?;
        if !valid(head) || !valid(tail) {
            return Err(INVALID_FRAME);
        }
        if head == tail {
            return Ok(None);
        }
        // The original open samples tail and each pop checks the firmware
        // head before reading and advancing its private cursor.
        if registers.read32(MESSAGE_TAIL)? != tail {
            return Err(INVALID_FRAME);
        }
        let mut cursor = tail;
        let available = |registers: &mut dyn RegisterIo, cursor| -> Result<u32, NvStatus> {
            let head = registers.read32(MESSAGE_HEAD)?;
            if !valid(head) {
                return Err(INVALID_FRAME);
            }
            Ok(if cursor <= head {
                head - cursor
            } else {
                end - cursor
            })
        };
        for wrapped in [false, true] {
            if available(registers, cursor)? == 0 || available(registers, cursor)? < HEADER {
                return Err(INVALID_FRAME);
            }
            read_dmem(registers, cursor, &mut scratch[..HEADER as usize])?;
            if scratch[0] != 0 {
                break;
            }
            if wrapped || cursor == queue.offset || scratch[1] != HEADER as u8 {
                return Err(INVALID_FRAME);
            }
            cursor = queue.offset;
        }
        let length = usize::from(scratch[1]);
        if scratch[0] >= MAX_UNIT || !(HEADER as usize..=MAX_RUNTIME_FRAME).contains(&length) {
            return Err(INVALID_FRAME);
        }
        let advance = (length as u32).next_multiple_of(HEADER);
        let next = cursor + advance;
        // The producer needs the final aligned slot for a rewind record.
        if next >= end {
            return Err(INVALID_FRAME);
        }
        if length > HEADER as usize {
            let body = cursor + HEADER;
            if available(registers, body)? == 0 || available(registers, body)? < advance - HEADER {
                return Err(INVALID_FRAME);
            }
            read_dmem(registers, body, &mut scratch[HEADER as usize..length])?;
        }
        let frame = &scratch[..length];
        classify(frame)?;
        if let Err(status) = registers.write32(MESSAGE_TAIL, next) {
            self.uncertain_tail = Some(status);
            return Err(status);
        }
        Ok(Some(frame))
    }
}

/// Original _nv028473rm translation of the DMEM response status byte.
pub fn firmware_status(value: u8) -> NvStatus {
    NvStatus(match value {
        0 => 0,
        1 => 0x56,
        2 => 0x1f,
        3 => 0x16,
        4 | 0x13 => 0x65,
        5 => 0x51,
        0x12 => 0x57,
        0x14 => 0x2c,
        0x15 => 0x2a,
        0x24 => 0x6b,
        0x27 => 0x6c,
        0x2e => 0x6d,
        0x30..=0x34 => 0x14,
        0x35 => 0x40,
        0x3e => 0x4d,
        0x73 => 0xd,
        0xe5 => 0x7c,
        _ => 0xffff,
    })
}

#[cfg(test)]
#[path = "pmu_reply_tests.rs"]
mod tests;
