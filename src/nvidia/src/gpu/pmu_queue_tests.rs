use super::*;

extern crate std;
const HEAD: u32 = GV100_QUEUES.head;
const TAIL: u32 = GV100_QUEUES.tail;
use std::{collections::VecDeque, vec::Vec};

struct Io {
    events: VecDeque<(bool, u32, u32)>,
    fail_write: Option<u32>,
}

impl RegisterIo for Io {
    fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
        let (write, expected, value) = self.events.pop_front().unwrap();
        assert_eq!((write, expected), (false, address));
        Ok(value)
    }

    fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
        assert_eq!(self.events.pop_front(), Some((true, address, value)));
        if self.fail_write == Some(address) {
            return Err(NvStatus(0xffff));
        }
        Ok(())
    }
}

fn hex(field: &str) -> u32 {
    u32::from_str_radix(field, 16).unwrap()
}

#[test]
#[ignore = "requires the original GV100 command queue transcript"]
fn compare_original_pmu_queue_publication() {
    let path = std::env::var_os("NV_RS_PMU_QUEUE_ORACLE").unwrap();
    let data = std::fs::read_to_string(path).unwrap();
    for row in data.lines() {
        let (input, transcript) = row.split_once(';').unwrap();
        let mut fields = input.split_whitespace();
        let index = hex(fields.next().unwrap()) as u8;
        let queue = Queue {
            index,
            physical_index: index,
            offset: hex(fields.next().unwrap()),
            bytes: hex(fields.next().unwrap()),
        };
        let expected = match hex(fields.next().unwrap()) {
            0 => Ok(()),
            0x1a => Err(Error::Full),
            value => panic!("unexpected original status {value:x}"),
        };
        let payload = fields.next().unwrap();
        let frame: Vec<_> = (0..payload.len())
            .step_by(2)
            .map(|i| hex(&payload[i..i + 2]) as u8)
            .collect();
        let mut io = Io {
            events: transcript
                .split_whitespace()
                .map(|event| {
                    let mut parts = event.split(':');
                    let write = parts.next().unwrap() == "w";
                    (
                        write,
                        hex(parts.next().unwrap()),
                        hex(parts.next().unwrap()),
                    )
                })
                .collect(),
            fail_write: None,
        };
        assert_eq!(
            Publisher::default().publish(&mut io, queue, &frame),
            expected,
            "{row}"
        );
        assert!(io.events.is_empty(), "{row}");
    }
    assert_eq!(data.lines().count(), 2496);
}

#[test]
fn trace_failure_distinguishes_unpublished_and_uncertain() {
    let queue = Queue {
        offset: 0x80,
        bytes: 0x20,
        index: 0,
        physical_index: 0,
    };
    let frame = [2, 8, 1, 0x42, 4, 5, 6, 7];
    let prefix = [
        (false, HEAD, 0x80),
        (false, TAIL, 0x80),
        (false, HEAD, 0x80),
        (false, 0x10a268, 1),
        (true, 0x10a1c0, 0x01000080),
        (true, 0x10a1c4, 0x42010802),
    ];
    let mut publisher = Publisher::default();
    let mut io = Io {
        events: prefix.into(),
        fail_write: Some(0x10a1c4),
    };
    let status = NvStatus(0xffff);
    assert_eq!(
        publisher.publish(&mut io, queue, &frame),
        Err(Error::Unpublished(status))
    );
    assert!(io.events.is_empty());

    io.events.extend(prefix);
    io.events
        .extend([(true, 0x10a1c4, 0x07060504), (true, HEAD, 0x88)]);
    io.fail_write = Some(HEAD);
    assert_eq!(
        publisher.publish(&mut io, queue, &frame),
        Err(Error::HeadUncertain(status))
    );
    assert!(io.events.is_empty());
    assert_eq!(
        publisher.publish(&mut io, queue, &frame),
        Err(Error::HeadUncertain(status))
    );
}

/// GM200 (`_nv052160rm`): queue 1 reads its head and tail at 0x10a4a4/0x10a4b4 and publishes
/// the new head there; nothing touches the GV100 pair.
#[test]
fn gm200_publisher_uses_its_queue_registers() {
    struct Loose {
        writes: Vec<(u32, u32)>,
        reads: Vec<u32>,
    }
    impl RegisterIo for Loose {
        fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
            self.reads.push(address);
            Ok(match address {
                0x10a4a4 | 0x10a4b4 => 0x800,
                _ => 0,
            })
        }
        fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((address, value));
            Ok(())
        }
    }
    let mut io = Loose {
        writes: Vec::new(),
        reads: Vec::new(),
    };
    let queue = Queue {
        index: 1,
        physical_index: 1,
        offset: 0x800,
        bytes: 0x100,
    };
    let frame = [0x0a, 12, 1, 3, 0, 0, 0, 0, 0x40, 0x0a, 0, 0];
    Publisher::new(GM200_QUEUES)
        .publish(&mut io, queue, &frame)
        .unwrap();
    assert_eq!(io.writes.last(), Some(&(0x10a4a4, 0x80c)));
    assert!(io.reads.contains(&0x10a4b4));
    assert!(io
        .reads
        .iter()
        .chain(io.writes.iter().map(|w| &w.0))
        .all(|&a| !(0x10a800..0x10a840).contains(&a)));
}
