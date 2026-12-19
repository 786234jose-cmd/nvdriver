use super::*;
use crate::gpu::{
    m40_memclk_script::{self, tests::RECORDED},
    pmu_init::{rebuild, Layout},
    pmu_queue::GM200_QUEUES,
    pmu_seq_script::{commands, op, Builder},
};

extern crate std;
use std::{vec, vec::Vec};

/// What the PMU of a Tesla M40 24 GB announces (2026-12-04 to 2026-12-08, every start).
const M40: Layout = Layout {
    base: 0x9600,
    queue_bytes: [0x80, 0x80, 0x100],
    pool_offset: 0x9800,
    pool_bytes: 0x800,
};
const DMEM_BYTES: u32 = 0xa000;
const COMMANDS: u32 = 0x9680;
const MESSAGES: u32 = 0x9700;

#[derive(Clone, Copy, PartialEq)]
enum Answer {
    /// Interpreter result, script status, reply flags.
    Reply(u8, u32, u8),
    /// An event first, then a good reply.
    EventFirst,
    /// Events only, one for every look at the queue.
    EventsForever,
    Nothing,
}

/// The PMU side of the DMEM port and the queues. It runs a script as soon as it is published.
struct Pmu {
    dmem: Vec<u8>,
    port: usize,
    head: u32,
    tail: u32,
    message_head: u32,
    message_tail: u32,
    answer: Answer,
    ran: Vec<(u32, u32)>,
}

impl Pmu {
    fn new(answer: Answer) -> Self {
        Self {
            dmem: vec![0; DMEM_BYTES as usize],
            port: 0,
            head: COMMANDS,
            tail: COMMANDS,
            message_head: MESSAGES,
            message_tail: MESSAGES,
            answer,
            ran: vec![],
        }
    }

    fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.dmem[at..at + 4].try_into().unwrap())
    }

    fn post(&mut self, message: &[u8]) {
        if self.message_head + message.len() as u32 + 4 > MESSAGES + 0x100 {
            let at = self.message_head as usize;
            self.dmem[at..at + 4].copy_from_slice(&[0, 4, 0, 0]);
            self.message_head = MESSAGES;
        }
        let at = self.message_head as usize;
        self.dmem[at..at + message.len()].copy_from_slice(message);
        self.message_head += message.len() as u32;
    }

    fn event(&mut self) {
        self.post(&[5, 8, 0, 0, 1, 2, 3, 4]);
    }

    fn published(&mut self, mut frame: usize) {
        if self.dmem[frame..frame + 4] == [0, 4, 0, 0] {
            frame = COMMANDS as usize; // the host went back to the start of its ring
        }
        let d: [u8; 12] = self.dmem[frame..frame + 12].try_into().unwrap();
        assert_eq!((d[0], d[1], d[2], d[5]), (rpc::UNIT_SEQ, 12, 1, rpc::FLAGS));
        let at = self.word(frame + 8) as usize;
        assert!(at >= 0x9800 && at + rpc::SIZE <= DMEM_BYTES as usize);
        assert_eq!(
            self.dmem[at..at + 5],
            [
                rpc::FLAGS,
                rpc::UNIT_SEQ,
                rpc::FUNCTION_INLINE,
                0,
                STATUS_PRESET
            ]
        );
        let bytes = self.word(at + rpc::SCRIPT_BYTES) as usize;
        let script: Vec<u32> = (0..bytes / 4)
            .map(|i| self.word(at + rpc::SCRIPT + 4 * i))
            .collect();
        for command in commands(&script) {
            let command = command.unwrap();
            if command.opcode == op::WRITE {
                self.ran
                    .extend(command.operands.chunks(2).map(|pair| (pair[0], pair[1])));
            }
        }
        let (result, status, flags) = match self.answer {
            Answer::Reply(result, status, flags) => (result, status, flags),
            Answer::EventFirst => {
                self.event();
                (0, 0, 0)
            }
            Answer::EventsForever | Answer::Nothing => return,
        };
        self.dmem[at + 5] = result;
        self.dmem[at + 0x14..at + 0x18].copy_from_slice(&status.to_le_bytes());
        let mut message = [0; 24];
        (message[0], message[1], message[5], message[6]) = (rpc::UNIT_SEQ, 24, 0xf, 4);
        (message[20], message[21]) = (d[3], flags);
        self.post(&message);
    }
}

impl RegisterIo for Pmu {
    fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
        Ok(match register {
            0x10a268 => 0,
            0x10a1c0 => self.port as u32,
            0x10a1c4 => {
                let word = self.word(self.port);
                self.port += 4;
                word
            }
            0x10a4a4 => self.head,
            0x10a4b4 => self.tail,
            0x10a4c8 => {
                if self.answer == Answer::EventsForever && self.message_head == self.message_tail {
                    self.event();
                }
                self.message_head
            }
            0x10a4cc => self.message_tail,
            other => panic!("read of {other:#x}"),
        })
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
        match register {
            0x10a1c0 => self.port = value as usize & 0xffff,
            0x10a1c4 => {
                self.dmem[self.port..self.port + 4].copy_from_slice(&value.to_le_bytes());
                self.port += 4;
            }
            0x10a4a4 => {
                let frame = self.head as usize;
                self.head = value;
                self.published(frame);
                self.tail = value;
            }
            0x10a4cc => self.message_tail = value,
            other => panic!("write of {other:#x}"),
        }
        Ok(())
    }
}

struct Boot(Init, Sequences, Publisher, Receiver);

impl Boot {
    fn new() -> Self {
        Self(
            rebuild(M40, DMEM_BYTES).unwrap(),
            Sequences::default(),
            Publisher::new(GM200_QUEUES),
            Receiver::default(),
        )
    }

    /// Runs `script`; the wait expires after 50 looks at the message queue.
    fn run(&mut self, pmu: &mut Pmu, script: &[u32]) -> Result<rpc::Reply, Error> {
        let mut looks = 0;
        run(
            pmu,
            &mut Route {
                init: &mut self.0,
                sequences: &mut self.1,
                publisher: &mut self.2,
                replies: &mut self.3,
            },
            script,
            &mut || {
                looks += 1;
                looks == 50
            },
            &mut [0; rpc::SIZE],
            &mut [0; MAX_FRAME],
        )
    }

    fn free(&self) -> u32 {
        self.0.command_memory.largest_free_bytes()
    }
}

fn short(words: &mut [u32]) -> &[u32] {
    let mut script = Builder::new(words, 0);
    script.write(0x10f400, 7).unwrap();
    script.end().unwrap();
    script.finish().unwrap()
}

#[test]
fn the_recorded_m40_switch_fits_the_m40s_command_memory_and_arrives_whole() {
    let mut words = [0; m40_memclk_script::MAX_WORDS];
    let script = m40_memclk_script::encode(&RECORDED, &mut |_| Some(0), &mut words).unwrap();
    let expected: Vec<(u32, u32)> = commands(script)
        .map(Result::unwrap)
        .filter(|command| command.opcode == op::WRITE)
        .flat_map(|command| command.operands.chunks(2).map(|p| (p[0], p[1])))
        .collect();
    let (mut boot, mut pmu) = (Boot::new(), Pmu::new(Answer::EventFirst));
    assert_eq!(boot.free(), 0x800);
    // More often than the queue has slots, so the rings wrap.
    for _ in 0..30 {
        pmu.ran.clear();
        let reply = boot.run(&mut pmu, script).unwrap();
        assert_eq!((reply.interpreter, reply.status), (0, 0));
        assert_eq!(pmu.ran, expected);
        assert_eq!(boot.free(), 0x800);
    }
}

#[test]
fn timed_out_waits_and_failures_reach_the_caller() {
    let mut words = [0; 8];
    let script = short(&mut words);
    let mut boot = Boot::new();
    let reply = boot
        .run(&mut Pmu::new(Answer::Reply(0, 0x3f, 0)), script)
        .unwrap();
    assert_eq!(reply.status, 0x3f);

    let mut boot = Boot::new();
    let failed = boot.run(&mut Pmu::new(Answer::Reply(1, 0, 0)), script);
    assert!(matches!(failed, Err(Error::Firmware(reply)) if reply.interpreter == 1));
    assert_eq!(boot.free(), 0x800);

    let mut boot = Boot::new();
    let cut = boot.run(&mut Pmu::new(Answer::Reply(0, 0, 2)), script);
    assert!(matches!(cut, Err(Error::Receive(..))));
}

#[test]
fn without_a_reply_the_wait_ends_and_the_memory_stays_reserved() {
    let mut words = [0; 8];
    let script = short(&mut words);
    for answer in [Answer::Nothing, Answer::EventsForever] {
        let (mut boot, mut pmu) = (Boot::new(), Pmu::new(answer));
        assert!(matches!(boot.run(&mut pmu, script), Err(Error::Expired(_))));
        assert!(boot.free() < rpc::SIZE as u32);
        // The PMU may still be reading the first one: a second script is not sent.
        let ran = pmu.ran.len();
        assert_eq!(
            boot.run(&mut pmu, script),
            Err(Error::Send(pmu_sequence::Error::MemoryBusy))
        );
        assert_eq!(pmu.ran.len(), ran);
    }
}

#[test]
fn a_script_that_is_too_long_is_not_sent() {
    let (mut boot, mut pmu) = (Boot::new(), Pmu::new(Answer::EventFirst));
    let words = [0; rpc::PAYLOAD / 4 + 1];
    assert_eq!(
        boot.run(&mut pmu, &words),
        Err(Error::Encode(pmu_seq_script::Error::TooLarge))
    );
    assert_eq!(pmu.head, COMMANDS);
}

#[test]
fn unsafe_or_malformed_scripts_are_refused_before_submit() {
    let cases: &[&[u32]] = &[
        &[],
        // Unterminated: missing op::END.
        &[pmu_seq_script::header(op::WRITE, 3), 0x10f400, 1],
        // Malformed: header count is 0.
        &[0],
        // Malformed: WRITE with odd number of operand words.
        &[
            pmu_seq_script::header(op::WRITE, 2),
            0x10f400,
            pmu_seq_script::header(op::END, 2),
            0,
        ],
        // Writes the PMU halt register 0x10a250.
        &[
            pmu_seq_script::header(op::WRITE, 3),
            0x10a250,
            0,
            pmu_seq_script::header(op::END, 2),
            0,
        ],
        // Leaves memory traffic gated (unbalanced GATE).
        &[
            pmu_seq_script::header(op::GATE, 3),
            0,
            0,
            pmu_seq_script::header(op::END, 2),
            0,
        ],
    ];
    for script in cases {
        let (mut boot, mut pmu) = (Boot::new(), Pmu::new(Answer::EventFirst));
        let res = boot.run(&mut pmu, script);
        assert!(
            matches!(res, Err(Error::Encode(_))),
            "script {script:#x?} returned {res:?}"
        );
        assert_eq!(pmu.head, COMMANDS, "script {script:#x?} was published");
        assert_eq!(boot.free(), 0x800);
    }
}

#[test]
fn invalid_message_queue_is_refused_before_submit() {
    let mut words = [0; 8];
    let script = short(&mut words);
    let (mut boot, mut pmu) = (Boot::new(), Pmu::new(Answer::EventFirst));
    boot.0.queues[2].index = 1;
    let res = boot.run(&mut pmu, script);
    assert!(matches!(res, Err(Error::Send(_))), "returned {res:?}");
    assert_eq!(pmu.head, COMMANDS);
    assert_eq!(boot.free(), 0x800);
}

#[test]
fn expired_run_cancels_sequence_while_keeping_memory_reserved() {
    let mut words = [0; 8];
    let script = short(&mut words);
    let (mut boot, mut pmu) = (Boot::new(), Pmu::new(Answer::Nothing));
    let sent = match boot.run(&mut pmu, script) {
        Err(Error::Expired(sent)) => sent,
        other => panic!("expected Expired, got {other:?}"),
    };
    assert!(boot.1.is_cancelled(sent.ticket.sequence));
    assert!(boot.free() < rpc::SIZE as u32);
}
