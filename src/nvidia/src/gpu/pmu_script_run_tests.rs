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
        // Leaves memory traffic gated (firmware polarity: imm0 & 0xff != 0 holds).
        &[
            pmu_seq_script::header(op::GATE, 3),
            1,
            0,
            pmu_seq_script::header(op::END, 2),
            0,
        ],
        // Low byte 0x00 is release even when upper bits are set (ld.b in 0x0fdb4).
        &[
            pmu_seq_script::header(op::GATE, 3),
            0x100,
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
fn gate_release_uses_only_the_low_byte() {
    // GATE(1,0) holds and GATE(0x100,0) releases (firmware tests imm0 & 0xff), so the pair is
    // balanced even though the release word has upper bits set.
    let script: &[u32] = &[
        pmu_seq_script::header(op::GATE, 3),
        1,
        0,
        pmu_seq_script::header(op::GATE, 3),
        0x100,
        0,
        pmu_seq_script::header(op::END, 2),
        0,
    ];
    validate_script(script).unwrap();
}

/// Simulated GM200 host view with `PMC_ENABLE`, `CPUCTL`, HPQ/LPQ/MSGQ registers, and optional
/// GM200 `DMEM_BOUNDARY` normalization (checking bit 28 `PROTECTED` is never set on `0x10a1c0`).
struct HostPmu {
    inner: Pmu,
    pmc_enable: u32,
    cpuctl: u32,
    q0_head: u32,
    q0_tail: u32,
    boundary: u32,
    saw_protected_port: bool,
    last_script: Vec<u32>,
}

impl HostPmu {
    fn new(answer: Answer) -> Self {
        Self {
            inner: Pmu::new(answer),
            pmc_enable: PMC_ENABLE_PMU,
            cpuctl: 0,
            q0_head: 0x9600,
            q0_tail: 0x9600,
            boundary: 0,
            saw_protected_port: false,
            last_script: Vec::new(),
        }
    }
}

impl RegisterIo for HostPmu {
    fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
        Ok(match register {
            PMC_ENABLE => self.pmc_enable,
            PMU_CPUCTL => self.cpuctl,
            PMU_DMEM_BOUNDARY => normalize_gm200_dmem_boundary(self.boundary)?,
            0x10a4a0 => self.q0_head,
            0x10a4b0 => self.q0_tail,
            _ => return self.inner.read32(register),
        })
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
        if register == 0x10a1c0 && value & (1 << 28) != 0 {
            self.saw_protected_port = true;
        }
        if register == 0x10a4a4 {
            // Capture the exact script words written into the staged inline command before running.
            let frame = self.inner.head as usize;
            let frame = if self.inner.dmem[frame..frame + 4] == [0, 4, 0, 0] {
                COMMANDS as usize
            } else {
                frame
            };
            let at = self.inner.word(frame + 8) as usize;
            let bytes = self.inner.word(at + rpc::SCRIPT_BYTES) as usize;
            self.last_script = (0..bytes / 4)
                .map(|i| self.inner.word(at + rpc::SCRIPT + 4 * i))
                .collect();
        }
        self.inner.write32(register, value)
    }
}

fn run_noop_on(session: &mut Session, pmu: &mut HostPmu) -> Result<rpc::Reply, SessionError> {
    let mut looks = 0;
    session.run_noop_script(
        pmu,
        &mut || {
            looks += 1;
            looks == 50
        },
        &mut [0; rpc::SIZE],
        &mut [0; MAX_FRAME],
    )
}

#[test]
fn noop_script_contains_only_delay_and_end_without_writes() {
    let mut words = [0u32; NOOP_SCRIPT_WORDS];
    let script = build_noop_script(&mut words).unwrap();
    assert_eq!(
        script,
        &[
            pmu_seq_script::header(op::DELAY, 2),
            NOOP_DELAY_US * 1000,
            pmu_seq_script::header(op::END, 2),
            0,
        ]
    );
    let parsed: Vec<_> = commands(script).map(Result::unwrap).collect();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].opcode, op::DELAY);
    assert_eq!(parsed[0].operands, &[100_000]);
    assert_eq!(parsed[1].opcode, op::END);
    assert_eq!(parsed[1].operands, &[0]);
    assert!(validate_script(script).is_ok());
    assert!(parsed.iter().all(|c| c.opcode != op::WRITE));
    assert!(script.iter().all(|&w| w != 0x10_a250));
}

#[test]
fn validate_script_rejects_pmu_register_writes_including_10a250_and_malformed_scripts() {
    // Empty and unterminated scripts.
    assert_eq!(validate_script(&[]), Err(SessionError::InvalidScript));
    assert_eq!(
        validate_script(&[pmu_seq_script::header(op::DELAY, 2), 1000]),
        Err(SessionError::InvalidScript)
    );
    // Truncated command header.
    assert_eq!(
        validate_script(&[pmu_seq_script::header(op::END, 3), 0]),
        Err(SessionError::InvalidScript)
    );
    // Odd operand count for op::WRITE.
    assert_eq!(
        validate_script(&[
            pmu_seq_script::header(op::WRITE, 2),
            0x10_f400,
            pmu_seq_script::header(op::END, 2),
            0,
        ]),
        Err(SessionError::InvalidScript)
    );
    // Forbidden PMU Falcon registers, including SCTL1 (0x10a250).
    for reg in [0x10_a250, 0x10_a000, 0x10_afff] {
        let mut words = [0u32; 8];
        let mut builder = Builder::new(&mut words, 0);
        builder.write(0x10_f400, 1).unwrap();
        builder.write(reg, 0).unwrap();
        builder.end().unwrap();
        let script = builder.finish().unwrap();
        assert_eq!(
            validate_script(script),
            Err(SessionError::ForbiddenRegister(reg))
        );
    }
    // Non-PMU write followed by END is accepted.
    let mut words = [0u32; 8];
    let script = short(&mut words);
    assert_eq!(validate_script(script), Ok(()));
}

#[test]
fn session_runs_noop_when_ready_and_leaves_queue_clean() {
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::EventFirst);
    for _ in 0..2 {
        let reply = run_noop_on(&mut session, &mut pmu).unwrap();
        assert_eq!((reply.interpreter, reply.status), (0, 0));
        assert!(pmu.inner.ran.is_empty());
        assert!(!pmu.saw_protected_port);
        assert_eq!(
            pmu.last_script,
            vec![
                pmu_seq_script::header(op::DELAY, 2),
                NOOP_DELAY_US * 1000,
                pmu_seq_script::header(op::END, 2),
                0,
            ]
        );
        assert!(!session.has_in_flight());
        assert_eq!(session.largest_free_bytes(), 0x800);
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

#[test]
fn session_refuses_when_pmu_not_running() {
    // 1. Session marked stopped.
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    session.mark_stopped();
    assert!(!session.is_running());
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::NotRunning)
    );
    assert_eq!(pmu.inner.head, COMMANDS);

    // 2. PMU held in reset (PMC_ENABLE bit 13 clear).
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.pmc_enable = 0;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::NotRunning)
    );
    assert_eq!(pmu.inner.head, COMMANDS);

    // 3. PMU halted (CPUCTL bit 4 set).
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.cpuctl = CPUCTL_HALTED;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::NotRunning)
    );
    assert_eq!(pmu.inner.head, COMMANDS);

    // 4. Queue pointers outside INIT layout (e.g. reset to 0).
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.inner.head = 0;
    pmu.inner.tail = 0;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::NotRunning)
    );
    assert_eq!(pmu.inner.head, 0);

    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.inner.message_head = 0;
    pmu.inner.message_tail = 0;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::NotRunning)
    );
    assert_eq!(pmu.inner.head, COMMANDS);
}

#[test]
fn session_refuses_when_command_memory_too_small() {
    let small = Layout {
        pool_bytes: (rpc::SIZE - 32) as u16,
        ..M40
    };
    let mut session = Session::from_layout(small, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::MemoryTooSmall {
            available: (rpc::SIZE - 32) as u32,
            required: rpc::SIZE as u32,
        })
    );
    assert_eq!(pmu.inner.head, COMMANDS);
}

#[test]
fn session_refuses_when_command_in_flight() {
    // 1. Software sequence left in flight after timeout (both M40 0x800 and larger 0x1000 pool).
    for (pool_bytes, dmem_bytes) in [(0x800u16, DMEM_BYTES), (0x1000u16, 0xa800u32)] {
        let layout = Layout { pool_bytes, ..M40 };
        let mut session = Session::from_layout(layout, dmem_bytes).unwrap();
        let mut pmu = HostPmu::new(Answer::Nothing);
        assert!(matches!(
            run_noop_on(&mut session, &mut pmu),
            Err(SessionError::Run(Error::Expired(_)))
        ));
        assert!(session.has_in_flight());
        let head_after_first = pmu.inner.head;
        pmu.inner.answer = Answer::Reply(0, 0, 0);
        // Simulate hardware having consumed queue 1 while host sequence stays unresolved.
        assert_eq!(
            run_noop_on(&mut session, &mut pmu),
            Err(SessionError::CommandInFlight)
        );
        assert_eq!(pmu.inner.head, head_after_first);
    }

    // 2. Hardware HPQ (queue 0) head != tail.
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.q0_head = 0x960c;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::CommandInFlight)
    );
    assert_eq!(pmu.inner.head, COMMANDS);

    // 3. Hardware LPQ (queue 1) head != tail.
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let mut pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    pmu.inner.head = COMMANDS + 12;
    assert_eq!(
        run_noop_on(&mut session, &mut pmu),
        Err(SessionError::CommandInFlight)
    );
    assert_eq!(pmu.inner.head, COMMANDS + 12);
}

#[test]
fn normalize_gm200_dmem_boundary_handles_absent_and_fault_reads() {
    assert_eq!(normalize_gm200_dmem_boundary(0), Ok(0x100));
    assert_eq!(normalize_gm200_dmem_boundary(0xbad0_0000), Ok(0x100));
    assert_eq!(normalize_gm200_dmem_boundary(0xbadf_5040), Ok(0x100));
    assert_eq!(normalize_gm200_dmem_boundary(0x080), Ok(0x080));
    assert_eq!(
        normalize_gm200_dmem_boundary(u32::MAX),
        Err(NvStatus(0xffff))
    );
}

#[test]
fn session_and_error_refusal_are_compact() {
    assert!(core::mem::size_of::<Session>() <= 1280);
    assert_eq!(SessionError::ForbiddenRegister(0x10_a250).code(), 0x4250);
    assert_eq!(SessionError::CommandInFlight.errno(), -16);
    assert_eq!(SessionError::NotRunning.errno(), -5);
}

#[test]
fn gate_smoke_route_calls_blind_delay_before_first_message_poll_and_rejects_expired() {
    let mut session = Session::from_layout(M40, DMEM_BYTES).unwrap();
    let pmu = HostPmu::new(Answer::Reply(0, 0, 0));
    let events = std::rc::Rc::new(core::cell::RefCell::new(Vec::<&'static str>::new()));
    struct OrderedPmu {
        inner: HostPmu,
        events: std::rc::Rc<core::cell::RefCell<Vec<&'static str>>>,
    }
    impl RegisterIo for OrderedPmu {
        fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
            if register == 0x10a4c8 {
                self.events.borrow_mut().push("msg_head_rd");
            } else if register == 0x10a4cc {
                self.events.borrow_mut().push("msg_tail_rd");
            }
            self.inner.read32(register)
        }
        fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
            if register == 0x10a4a4 {
                self.events.borrow_mut().push("lpq_head_wr");
            }
            self.inner.write32(register, value)
        }
    }
    let mut ordered_pmu = OrderedPmu {
        inner: pmu,
        events: std::rc::Rc::clone(&events),
    };
    let mut command = [0u8; rpc::SIZE];
    let mut frame = [0u8; MAX_FRAME];
    let mut blind_called = 0u32;
    let mut meta = RouteMeta {
        running: true,
        dmem_bytes: DMEM_BYTES,
    };
    let mut route = Route {
        init: &mut session.init,
        sequences: &mut session.sequences,
        publisher: &mut session.publisher,
        replies: &mut session.replies,
    };
    let events_cb = std::rc::Rc::clone(&events);
    let reply = run_gate_smoke_route(
        meta,
        &mut route,
        &mut ordered_pmu,
        &mut || {
            blind_called += 1;
            events_cb.borrow_mut().push("blind_delay");
        },
        &mut || false,
        &mut command,
        &mut frame,
    )
    .expect("GATE smoke route must pass on healthy PMU");
    assert_eq!(blind_called, 1);
    assert_eq!(reply.status, 0);
    let log = events.borrow();
    let lpq_pos = log
        .iter()
        .position(|&e| e == "lpq_head_wr")
        .expect("must write LPQ_HEAD");
    let blind_pos = log
        .iter()
        .position(|&e| e == "blind_delay")
        .expect("must invoke before_first_poll");
    let first_msg_after_lpq = log[lpq_pos + 1..]
        .iter()
        .position(|&e| e == "msg_head_rd" || e == "msg_tail_rd")
        .map(|off| lpq_pos + 1 + off)
        .expect("must poll MESSAGE_HEAD/TAIL after LPQ_HEAD");
    assert!(
        lpq_pos < blind_pos && blind_pos < first_msg_after_lpq,
        "unexpected ordering: {log:?}"
    );
    drop(log);

    // Stuck PMU (`Answer::Nothing`) returns `Expired` and blocks subsequent commands.
    let mut stuck_pmu = HostPmu::new(Answer::Nothing);
    let mut expired_calls = 0u32;
    let err = run_gate_smoke_route(
        meta,
        &mut route,
        &mut stuck_pmu,
        &mut || {},
        &mut || {
            expired_calls += 1;
            expired_calls >= 2
        },
        &mut command,
        &mut frame,
    );
    assert!(matches!(err, Err(SessionError::Run(Error::Expired(_)))));
    meta.running = true;
    assert_eq!(
        run_gate_smoke_route(
            meta,
            &mut route,
            &mut stuck_pmu,
            &mut || {},
            &mut || true,
            &mut command,
            &mut frame,
        ),
        Err(SessionError::CommandInFlight)
    );
}

#[test]
fn gate_smoke_script_is_balanced_and_valid() {
    let mut words = [0u32; GATE_SMOKE_SCRIPT_WORDS];
    let script = build_gate_smoke_script(&mut words).unwrap();
    validate_script(script).unwrap();
    let cmds: std::vec::Vec<_> = commands(script).map(Result::unwrap).collect();
    assert_eq!(cmds.len(), 4);
    assert_eq!((cmds[0].opcode, cmds[0].operands), (op::GATE, &[1, 0][..]));
    assert_eq!(cmds[1].opcode, op::DELAY);
    assert_eq!((cmds[2].opcode, cmds[2].operands), (op::GATE, &[0, 0][..]));
    assert_eq!(cmds[3].opcode, op::END);
}
