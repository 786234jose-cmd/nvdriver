//! Legacy direct-DMEM command queue publication (GV100; GM200 with its own register pair).
//!
//! The queue position registers come from the PMU function at +3b8: `_nv052162rm` on GV100
//! (heads 0x10a800, tails 0x10a820) and `_nv052160rm` on GM200/GM204/GM206 (heads 0x10a4a0,
//! tails 0x10a4b0); both use four queues with the message queue at 0x10a4c8/0x10a4cc. GM200
//! always takes this route: its PMU class body (`_nv052500rm`, PMU+330) leaves PMU+58c clear,
//! which sends the message function `_nv052433rm` down the DMEM branch.
use super::{pmu_dmem::write_dmem, pmu_init::Queue, registers::RegisterIo};
use nv_rs_abi::NvStatus;

/// Head and tail registers of physical command queue 0; queue `n` adds `4 * n`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QueueRegisters {
    pub head: u32,
    pub tail: u32,
}

/// `_nv052162rm` (GV100).
pub const GV100_QUEUES: QueueRegisters = QueueRegisters {
    head: 0x10a800,
    tail: 0x10a820,
};
/// `_nv052160rm` (HAL chips 0x1a..0x1c).
pub const GM200_QUEUES: QueueRegisters = QueueRegisters {
    head: 0x10a4a0,
    tail: 0x10a4b0,
};
const REWIND: [u8; 4] = [0, 4, 0, 0];
const ALIGN: u32 = REWIND.len() as u32;
const INVALID_STATE: NvStatus = NvStatus(0x40);
const INVALID_ARGUMENT: NvStatus = NvStatus(0x1f);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// Firmware has not freed enough space. The command remains unpublished.
    Full,
    Unpublished(NvStatus),
    /// Preserve outstanding commands and allocations until quiesce and reset.
    HeadUncertain(NvStatus),
}

/// Fresh only after a Falcon reset. An ambiguous head update quarantines the
/// command ring until its current boot epoch is retired.
pub struct Publisher {
    uncertain: Option<NvStatus>,
    registers: QueueRegisters,
}

impl Default for Publisher {
    fn default() -> Self {
        Self::new(GV100_QUEUES)
    }
}

impl Publisher {
    pub const fn new(registers: QueueRegisters) -> Self {
        Self {
            uncertain: None,
            registers,
        }
    }

    pub fn uncertain_head(&self) -> Option<NvStatus> {
        self.uncertain
    }

    /// Publish one fully encoded command. The caller serializes the whole
    /// transaction and keeps the command sequence and any DMEM reservations
    /// live until reply retirement. Ring cursors are absolute DMEM offsets.
    pub fn publish(
        &mut self,
        registers: &mut impl RegisterIo,
        queue: Queue,
        frame: &[u8],
    ) -> Result<(), Error> {
        if let Some(status) = self.uncertain {
            return Err(Error::HeadUncertain(status));
        }
        let physical = u32::from(queue.physical_index);
        if queue.index != queue.physical_index
            || physical > 1
            || !matches!(frame, [unit, size, ..] if *unit != 0 && usize::from(*size) == frame.len())
            || frame.len() <= ALIGN as usize
        {
            return Err(Error::Unpublished(INVALID_ARGUMENT));
        }
        let end = queue
            .offset
            .checked_add(queue.bytes)
            .filter(|&end| end <= 0x10000 && end.is_multiple_of(ALIGN))
            .ok_or(Error::Unpublished(INVALID_ARGUMENT))?;
        if !queue.offset.is_multiple_of(ALIGN) || queue.bytes <= ALIGN {
            return Err(Error::Unpublished(INVALID_ARGUMENT));
        }

        let head_reg = self.registers.head + physical * 4;
        let tail_reg = self.registers.tail + physical * 4;
        let head = registers.read32(head_reg).map_err(Error::Unpublished)?;
        let tail = registers.read32(tail_reg).map_err(Error::Unpublished)?;
        let valid_cursor =
            |cursor| (queue.offset..end).contains(&cursor) && cursor.is_multiple_of(ALIGN);
        if !valid_cursor(head) || !valid_cursor(tail) {
            return Err(Error::Unpublished(INVALID_STATE));
        }

        let needed = (frame.len() as u32).next_multiple_of(ALIGN);
        // _nv013394rm reserves one byte in front of the reader, and one
        // rewind record at the physical end when the writer leads the reader.
        let (offset, available) = if head < tail {
            (head, tail - head - 1)
        } else if needed <= end - head - ALIGN {
            (head, end - head - ALIGN)
        } else {
            (queue.offset, tail.saturating_sub(queue.offset + 1))
        };
        if needed > available {
            return Err(Error::Full);
        }
        // _nv013400rm samples the head again as its working cursor.
        // Only this serialized host writer may change the head.
        let working = registers.read32(head_reg).map_err(Error::Unpublished)?;
        if working != head {
            return Err(Error::Unpublished(INVALID_STATE));
        }
        if offset != head {
            write_dmem(registers, head, &REWIND).map_err(Error::Unpublished)?;
        }
        write_dmem(registers, offset, frame).map_err(Error::Unpublished)?;
        if let Err(status) = registers.write32(head_reg, offset + needed) {
            self.uncertain = Some(status);
            return Err(Error::HeadUncertain(status));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "pmu_queue_tests.rs"]
mod tests;
