//! The temperature of a GV100's HBM2, read as stock's PMU reads it (580.178.04, GV100 PMU `0x8b65`,
//! `0x8c61`, `0x8623`): each stack answers on a serial port in one of its memory partitions.

use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::hbm_clock::{fbio_enabled_mask, FBPA_STRIDE, PTOP_SCAL_NUM_FBPAS};
use crate::gpu::registers::RegisterIo;

/// `NV_PTOP_SCAL_NUM_FBPA_PER_FBP`.
const PTOP_SCAL_NUM_FBPA_PER_FBP: u32 = 0x2_2458;
/// The fuse with a bit for each partition that is switched off, as the PMU reads it.
const FUSE_PARTITIONS_OFF: u32 = 0x2_1c18;
/// HBM2 stacks of a GV100 (PMU `0x8cca`).
pub const STACKS: usize = 4;

/// The port in partition 0; the partitions are [`FBPA_STRIDE`] apart.
const PORT_SELECT: u32 = 0x90_3c9c;
const PORT_INSTRUCTION: u32 = 0x90_3cb4;
const PORT_LENGTH: u32 = 0x90_3cb8;
const PORT_DATA: u32 = 0x90_3cbc;
/// Reads of one stack before the PMU gives up, and the time between them.
const READS: u32 = 4;
pub const READ_PAUSE_US: u32 = 5;

/// The partition that answers for a stack: the first of its partitions in the mask `enabled`.
fn port_partition(stack: u32, per_stack: u32, enabled: u64) -> Option<u32> {
    (stack * per_stack..(stack + 1) * per_stack)
        .find(|partition| enabled.checked_shr(*partition).unwrap_or(0) & 1 != 0)
}

/// Degrees Celsius from the data word: bits 30:24, once bit 31 is clear. It is set while the stack has
/// no reading (PMU `0x86db`..`0x86e9`), and also in a bus error word.
fn decode(word: u32) -> Option<u8> {
    (word >> 31 == 0).then_some((word >> 24) as u8)
}

/// The temperature of the hottest stack in degrees Celsius. There is none when one of the stacks
/// does not answer; stock's PMU stops for good then (SD-230). Only for a GV100 whose memory runs: its
/// partitions answer nothing before.
pub fn hottest_stack(io: &mut impl RegisterIo, mut pause: impl FnMut()) -> Option<u8> {
    let word = |io: &mut _, reg| {
        RegisterIo::read32(io, reg)
            .ok()
            .filter(|v| !is_pri_fault_word(*v))
    };
    let partitions = word(io, PTOP_SCAL_NUM_FBPAS)? & 0x1f;
    let per_stack = (word(io, PTOP_SCAL_NUM_FBPA_PER_FBP)? & 0x1f) * 2;
    let enabled = fbio_enabled_mask(partitions, word(io, FUSE_PARTITIONS_OFF)?);
    let mut hottest = None;
    for stack in 0..STACKS as u32 {
        let Some(partition) = port_partition(stack, per_stack, enabled) else {
            continue;
        };
        let at = partition * FBPA_STRIDE;
        io.write32(PORT_SELECT + at, 0x11).ok()?;
        let mut reads = 0;
        let celsius = loop {
            io.write32(PORT_INSTRUCTION + at, 0xf).ok()?;
            io.write32(PORT_LENGTH + at, 8).ok()?;
            if let Some(celsius) = decode(io.read32(PORT_DATA + at).ok()?) {
                break celsius;
            }
            reads += 1;
            if reads == READS {
                return None;
            }
            pause();
        };
        hottest = hottest.max(Some(celsius));
    }
    hottest
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use nv_rs_abi::NvStatus;

    /// A GV100 whose stacks answer `data`, each after `misses` words with bit 31 set.
    struct Card {
        off: u32,
        data: [u32; STACKS],
        misses: u32,
        written: std::vec::Vec<(u32, u32)>,
    }

    impl RegisterIo for Card {
        fn read32(&mut self, reg: u32) -> Result<u32, NvStatus> {
            Ok(match reg {
                PTOP_SCAL_NUM_FBPAS => 16,
                PTOP_SCAL_NUM_FBPA_PER_FBP => 2,
                FUSE_PARTITIONS_OFF => self.off,
                _ => {
                    let partition = (reg - PORT_DATA) / FBPA_STRIDE;
                    assert_eq!(reg, PORT_DATA + partition * FBPA_STRIDE);
                    if self.misses > 0 {
                        self.misses -= 1;
                        return Ok(1 << 31 | 70 << 24);
                    }
                    self.data[partition as usize / 4]
                }
            })
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), NvStatus> {
            self.written.push((reg, value));
            Ok(())
        }
    }

    fn card(off: u32, celsius: [u32; STACKS]) -> Card {
        let data = celsius.map(|c| c << 24 | 0x5a);
        Card {
            off,
            data,
            misses: 0,
            written: std::vec::Vec::new(),
        }
    }

    #[test]
    fn the_hottest_stack_counts() {
        let mut full = card(0, [61, 64, 63, 60]);
        assert_eq!(hottest_stack(&mut full, || panic!("no pause")), Some(64));
        let ports: std::vec::Vec<u32> = full
            .written
            .iter()
            .filter(|(_, value)| *value == 0x11)
            .map(|(reg, _)| (reg - PORT_SELECT) / FBPA_STRIDE)
            .collect();
        assert_eq!(ports, [0, 4, 8, 12]);
        assert_eq!(
            full.written[1..3],
            [(PORT_INSTRUCTION, 0xf), (PORT_LENGTH, 8)]
        );
    }

    #[test]
    fn a_switched_off_partition_or_stack_is_not_asked() {
        // Partitions 0..=3 and 4 are off: the first stack is gone, the second answers on partition 5.
        let mut cut = card(0x1f, [99, 50, 51, 52]);
        assert_eq!(hottest_stack(&mut cut, || ()), Some(52));
        assert_eq!(cut.written[0].0, PORT_SELECT + 5 * FBPA_STRIDE);
        assert_eq!(hottest_stack(&mut card(0xffff, [50; 4]), || ()), None);
    }

    #[test]
    fn a_stack_gets_four_reads() {
        for (misses, expected, pauses) in [(3, Some(70), 3), (4, None, 3)] {
            let mut slow = card(0, [70; 4]);
            slow.misses = misses;
            let mut count = 0;
            assert_eq!(hottest_stack(&mut slow, || count += 1), expected);
            assert_eq!(count, pauses);
        }
    }

    #[test]
    fn a_bus_error_is_not_a_temperature() {
        let mut dead = card(0, [70; 4]);
        dead.data[2] = 0xbadf_1100;
        assert_eq!(hottest_stack(&mut dead, || ()), None);
    }
}
