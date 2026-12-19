use super::*;

extern crate std;
use std::{vec, vec::Vec};

const TAIL: u32 = 0x3000;

struct Bus {
    frame: Vec<u8>,
    trace: Vec<(u8, u32, usize)>,
    tail_failure: bool,
}

impl DmemInitIo for Bus {
    fn read_tail(&mut self) -> Result<u32, NvStatus> {
        self.trace.push((0, TAIL, 0));
        Ok(TAIL)
    }

    fn read_dmem(&mut self, offset: u32, output: &mut [u8]) -> Result<(), NvStatus> {
        self.trace.push((1, offset, output.len()));
        let start = (offset - TAIL) as usize;
        output.copy_from_slice(&self.frame[start..start + output.len()]);
        Ok(())
    }

    fn publish_tail(&mut self, tail: u32) -> Result<(), NvStatus> {
        self.trace.push((2, tail, 0));
        if self.tail_failure {
            return Err(NvStatus(0x55));
        }
        Ok(())
    }
}

fn valid_bus() -> Bus {
    let mut frame = vec![0; 41];
    frame[0] = 0xf;
    frame[1] = 41;
    for (offset, value) in [
        (0x10, 32u16),
        (0x12, 48),
        (0x14, 64),
        (0x1c, 0x400),
        (0x1e, 128),
    ] {
        frame[HEADER + offset..HEADER + offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    Bus {
        frame,
        trace: Vec::new(),
        tail_failure: false,
    }
}

#[test]
fn validates_before_acknowledging_and_never_replays_an_uncertain_tail() {
    let mut receiver = Receiver::default();
    let mut scratch = [0; MAX_FRAME];
    let mut io = valid_bus();

    io.frame[1] = 3;
    assert_eq!(
        receiver.receive(&mut io, 0x4000, &mut scratch).err(),
        Some(Error::InvalidFrame)
    );
    assert_eq!(io.trace, [(0, TAIL, 0), (1, TAIL, 4)]);

    io.trace.clear();
    io.frame[1] = 41;
    io.frame[HEADER + 0x1c..HEADER + 0x1e].fill(0);
    assert_eq!(
        receiver.receive(&mut io, 0x4000, &mut scratch).err(),
        Some(Error::InvalidDmem)
    );
    assert_eq!(io.trace, [(0, TAIL, 0), (1, TAIL, 4), (1, TAIL + 4, 37)]);

    io = valid_bus();
    io.tail_failure = true;
    for _ in 0..2 {
        assert_eq!(
            receiver.receive(&mut io, 0x4000, &mut scratch).err(),
            Some(Error::TailUncertain(NvStatus(0x55)))
        );
    }
    assert_eq!(
        io.trace,
        [
            (0, TAIL, 0),
            (1, TAIL, 4),
            (1, TAIL + 4, 37),
            (2, TAIL + 44, 0)
        ]
    );
}

#[test]
#[ignore = "requires the original PMU INIT descriptor transcript"]
fn compare_original_pmu_init_descriptors() {
    let path = std::env::var_os("NV_RS_PMU_INIT_ORACLE").unwrap();
    let data = std::fs::read_to_string(path).unwrap();
    let mut count = 0;
    for row in data.lines() {
        let (frame, expected) = row.split_once(';').unwrap();
        let mut io = Bus {
            frame: (0..frame.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&frame[i..i + 2], 16).unwrap())
                .collect(),
            trace: Vec::new(),
            tail_failure: false,
        };
        let mut scratch = [0; MAX_FRAME];
        let mut state = Receiver::default();
        let init = state.receive(&mut io, 0x4000, &mut scratch).unwrap();
        let mut values = expected
            .split_whitespace()
            .map(|field| u32::from_str_radix(field, 16).unwrap());
        for queue in init.queues {
            let fields = [
                u32::from(queue.index),
                u32::from(queue.physical_index),
                queue.offset,
                queue.bytes,
            ];
            for field in fields {
                assert_eq!(Some(field), values.next());
            }
        }
        assert_eq!(
            Some(init.command_memory.largest_free_bytes()),
            values.next()
        );
        assert_eq!(None, values.next());
        assert_eq!(init.falcon_value, 0x1234);
        assert_eq!(
            io.trace,
            [
                (0, TAIL, 0),
                (1, TAIL, 4),
                (1, TAIL + 4, 56),
                (2, TAIL + 60, 0)
            ]
        );
        assert_eq!(
            state.receive(&mut io, 0x4000, &mut scratch).err(),
            Some(Error::AlreadyReceived)
        );
        count += 1;
    }
    assert_eq!(count, 36);
}

/// DMEM with an INIT frame at the start of its message queue and later traffic.
struct Dmem {
    bytes: Vec<u8>,
    tail: u32,
    published: bool,
}

impl DmemInitIo for Dmem {
    fn read_tail(&mut self) -> Result<u32, NvStatus> {
        Ok(self.tail)
    }
    fn read_dmem(&mut self, offset: u32, output: &mut [u8]) -> Result<(), NvStatus> {
        let start = offset as usize;
        output.copy_from_slice(&self.bytes[start..start + output.len()]);
        Ok(())
    }
    fn publish_tail(&mut self, _tail: u32) -> Result<(), NvStatus> {
        self.published = true;
        Ok(())
    }
}

/// INIT frame (41 bytes) naming queues from `base`: 32, 48 and 0x100 bytes.
fn init_frame(base: u16) -> Vec<u8> {
    let mut frame = vec![0; 41];
    frame[0] = 0xf;
    frame[1] = 41;
    for (offset, value) in [
        (0x10, 32u16),
        (0x12, 48),
        (0x14, 0x100),
        (0x18, base),
        (0x1c, 0x400),
        (0x1e, 128),
    ] {
        frame[HEADER + offset..HEADER + offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    frame
}

fn consumed_dmem() -> Dmem {
    let base = 0x2eb0u16;
    let messages = usize::from(base) + 32 + 48;
    let mut bytes = vec![0u8; 0x4000];
    let frame = init_frame(base);
    bytes[messages..messages + frame.len()].copy_from_slice(&frame);
    // Three later replies (unit 0x0a) after the INIT frame.
    let mut at = messages + 44;
    for _ in 0..3 {
        bytes[at] = 0x0a;
        bytes[at + 1] = 0x14;
        at += 0x14;
    }
    Dmem {
        bytes,
        tail: at as u32,
        published: false,
    }
}

#[test]
fn locates_a_consumed_init_without_writing_the_tail() {
    let mut io = consumed_dmem();
    let mut scratch = [0; MAX_FRAME];
    let init = locate_consumed(&mut io, 0x4000, 0x200, &mut scratch).unwrap();
    assert_eq!(init.queues[0].offset, 0x2eb0);
    assert_eq!(init.queues[1].offset, 0x2eb0 + 32);
    assert_eq!(init.queues[2].offset, 0x2f00);
    assert_eq!(init.queues[2].bytes, 0x100);
    assert!(!io.published);
}

#[test]
fn ignores_init_frames_that_do_not_name_their_own_position() {
    let mut io = consumed_dmem();
    // A stray INIT-looking frame between the replies, naming another queue start.
    let stray = init_frame(0x1000);
    let at = 0x2f00 + 44 + 0x14;
    io.bytes[at..at + 4].copy_from_slice(&stray[..4]);
    let mut scratch = [0; MAX_FRAME];
    let init = locate_consumed(&mut io, 0x4000, 0x200, &mut scratch).unwrap();
    assert_eq!(init.queues[2].offset, 0x2f00);
}

#[test]
fn reports_no_init_when_absent() {
    let mut io = consumed_dmem();
    let mut scratch = [0; MAX_FRAME];
    // Outside the window, the whole-DMEM search still finds the frame.
    assert_eq!(
        locate_consumed(&mut io, 0x4000, 0x20, &mut scratch)
            .unwrap()
            .queues[2]
            .offset,
        0x2f00
    );
    io.bytes[0x2f00] = 0;
    assert_eq!(
        locate_consumed(&mut io, 0x4000, 0x200, &mut scratch).err(),
        Some(Error::InvalidFrame)
    );
    assert!(!io.published);
}

#[test]
fn finds_an_init_copy_outside_a_wrapped_queue() {
    let mut io = consumed_dmem();
    // Wrapped: replies overwrote the frame at the queue start, tail moved back.
    for b in &mut io.bytes[0x2f00..0x2f30] {
        *b = 0x0a;
    }
    io.tail = 0x2f30;
    let mut scratch = [0; MAX_FRAME];
    assert_eq!(
        locate_consumed(&mut io, 0x4000, 0x200, &mut scratch).err(),
        Some(Error::InvalidFrame)
    );
    let copy = init_frame(0x2eb0);
    io.bytes[0x1000..0x1000 + copy.len()].copy_from_slice(&copy);
    let init = locate_consumed(&mut io, 0x4000, 0x200, &mut scratch).unwrap();
    assert_eq!(init.queues[2].offset, 0x2f00);
    assert!(!io.published);
}

#[test]
fn rebuilds_a_known_layout() {
    let layout = Layout {
        base: 0x9600,
        queue_bytes: [0x80, 0x80, 0x100],
        pool_offset: 0x9800,
        pool_bytes: 0x800,
    };
    let init = rebuild(layout, 0x10000).unwrap();
    assert_eq!(init.queues[1].offset, 0x9680);
    assert_eq!(init.queues[2].offset, 0x9700);
    assert_eq!(init.queues[2].bytes, 0x100);
    assert_eq!(init.command_memory.largest_free_bytes(), 0x800);
    assert_eq!(init.timer_config, None);
    let overlapping = Layout {
        pool_offset: 0x9700,
        ..layout
    };
    assert_eq!(
        rebuild(overlapping, 0x10000).err(),
        Some(Error::InvalidDmem)
    );
}

#[test]
fn locate_consumed_and_decode_bound_dmem_and_avoid_overflow() {
    // Pool extending past the 64 KiB DMEM port ceiling must be rejected even if dmem_bytes > 0x10000.
    let past_port = Layout {
        base: 0x9600,
        queue_bytes: [0x80, 0x80, 0x100],
        pool_offset: 0xfe00,
        pool_bytes: 0x400,
    };
    assert_eq!(rebuild(past_port, 0x20000).err(), Some(Error::InvalidDmem));

    // Extreme dmem_bytes / tail values must fail cleanly without overflow or infinite loop.
    struct EmptyTail(u32);
    impl DmemInitIo for EmptyTail {
        fn read_tail(&mut self) -> Result<u32, NvStatus> {
            Ok(self.0)
        }
        fn read_dmem(&mut self, _offset: u32, _output: &mut [u8]) -> Result<(), NvStatus> {
            Err(NvStatus(0x1f))
        }
        fn publish_tail(&mut self, _tail: u32) -> Result<(), NvStatus> {
            panic!("locate_consumed must never write tail");
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut scratch = [0; MAX_FRAME];
        let r1 = locate_consumed(&mut EmptyTail(0xffff_fffc), u32::MAX, 0, &mut scratch).err();
        let r2 = locate_consumed(&mut EmptyTail(0), u32::MAX, 0, &mut scratch).err();
        let _ = tx.send((r1, r2));
    });
    let (r1, r2) = rx
        .recv_timeout(std::time::Duration::from_millis(500))
        .expect("locate_consumed hung or panicked on extreme dmem_bytes");
    assert_eq!(r1, Some(Error::InvalidDmem));
    assert_eq!(r2, Some(Error::InvalidFrame));
}
