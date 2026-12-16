use super::*;

extern crate std;
use std::{collections::BTreeMap, vec, vec::Vec};

/// Host model of the GM200 PMU interpreter (`FUN_imem_0000fa8d` in the PMU LS image), limited to
/// the opcodes the builder emits. Registers start at zero unless preset; reads come from `regs`.
#[derive(Default)]
struct Pmu {
    regs: BTreeMap<u32, u32>,
    writes: Vec<(u32, u32)>,
    a: u32,
    b: u32,
    status: u32,
    slept_ns: u64,
    vars: Vec<u32>,
    timer: u32,
}

impl Pmu {
    fn run(&mut self, script: &[u32]) -> Option<u32> {
        for command in commands(script) {
            let Command {
                opcode,
                operands: o,
            } = command.unwrap();
            match opcode {
                op::LOAD_A => self.a = o[0],
                op::LOAD_B => self.b = o[0],
                op::READ => self.a = *self.regs.get(&o[0]).unwrap_or(&0),
                op::DELAY | op::DELAY_ALT => self.slept_ns += u64::from(o[0]),
                op::POLL => {
                    self.status <<= 1;
                    let now = *self.regs.get(&self.b).unwrap_or(&0);
                    if now & o[0] != self.a {
                        self.status |= 1;
                    }
                }
                op::END => return Some(o[0]),
                op::GATE => {}
                op::WRITE => {
                    for pair in o.chunks(2) {
                        self.regs.insert(pair[0], pair[1]);
                        self.writes.push((pair[0], pair[1]));
                    }
                    self.b = o[o.len() - 2];
                    self.a = o[o.len() - 1];
                }
                0x22 | 0x23 => {
                    let i = if opcode & 1 != 0 {
                        self.vars[o[0] as usize]
                    } else {
                        o[0]
                    };
                    self.vars[i as usize] = self.a;
                }
                0x34 | 0x35 => {
                    let i = if opcode & 1 != 0 {
                        self.vars[o[0] as usize]
                    } else {
                        o[0]
                    };
                    self.vars[i as usize] = self.timer;
                }
                other => panic!("the GM200 interpreter faults on opcode {other:#x}"),
            }
        }
        None
    }
}

#[test]
fn header_matches_the_original_byte_layout() {
    // `[opcode, 0, count, 0]` little endian.
    assert_eq!(header(op::WRITE, 3), 0x0003_0021);
    assert_eq!(header(op::END, 2), 0x0002_0016);
}

#[test]
fn consecutive_writes_share_one_command() {
    let mut buf = [0u32; 16];
    let mut s = Builder::new(&mut buf, 0);
    s.write(0x132020, 1).unwrap();
    s.write(0x132024, 2).unwrap();
    s.end().unwrap();
    assert_eq!(
        s.finish().unwrap(),
        [
            header(op::WRITE, 5),
            0x132020,
            1,
            0x132024,
            2,
            header(op::END, 2),
            0
        ]
    );
}

#[test]
fn a_write_after_another_command_starts_a_new_one() {
    let mut buf = [0u32; 16];
    let mut s = Builder::new(&mut buf, 0);
    s.write(0x10, 1).unwrap();
    s.delay_us(5).unwrap();
    s.write(0x14, 2).unwrap();
    assert_eq!(
        s.words(),
        [
            header(op::WRITE, 3),
            0x10,
            1,
            header(op::DELAY, 2),
            5000,
            header(op::WRITE, 3),
            0x14,
            2
        ]
    );
}

#[test]
fn a_write_command_stops_merging_at_the_original_limit() {
    // 1 header + 127 pairs = 255 words, the most one count byte allows.
    let mut buf = [0u32; 300];
    let mut s = Builder::new(&mut buf, 0);
    for i in 0..128 {
        s.write(0x1000 + 4 * i, i).unwrap();
    }
    let words = s.words();
    assert_eq!(words[0], header(op::WRITE, 0xff));
    assert_eq!(words[0xff], header(op::WRITE, 3));
    assert_eq!(words.len(), 0xff + 3);
}

#[test]
fn poll_loads_a_and_b_only_when_they_change() {
    let mut buf = [0u32; 32];
    let mut s = Builder::new(&mut buf, 0);
    s.poll(0x10a04c, 0x1, 0x1, 10).unwrap();
    s.poll(0x10a04c, 0x3, 0x1, 10).unwrap();
    s.write(0x200, 7).unwrap();
    // The write left B = 0x200 and A = 7, so both reload here.
    s.poll(0x10a04c, 0x1, 0x1, 10).unwrap();
    assert_eq!(
        s.words(),
        [
            header(op::LOAD_A, 2),
            1,
            header(op::LOAD_B, 2),
            0x10a04c,
            header(op::POLL, 3),
            1,
            10_000,
            header(op::POLL, 3),
            3,
            10_000,
            header(op::WRITE, 3),
            0x200,
            7,
            header(op::LOAD_A, 2),
            1,
            header(op::LOAD_B, 2),
            0x10a04c,
            header(op::POLL, 3),
            1,
            10_000,
        ]
    );
}

#[test]
fn a_full_buffer_latches_failure() {
    let mut buf = [0u32; 6];
    let mut s = Builder::new(&mut buf, 0);
    s.write(0x10, 1).unwrap();
    // Merging needs two more words (5 of 6); the delay needs two more (7 of 6).
    s.write(0x14, 2).unwrap();
    assert_eq!(s.delay_ns(1), Err(Error::Full));
    assert_eq!(s.end(), Err(Error::Failed));
    assert_eq!(s.finish(), Err(Error::Failed));
}

#[test]
fn times_that_overflow_nanoseconds_are_refused() {
    let mut buf = [0u32; 8];
    let mut s = Builder::new(&mut buf, 0);
    assert_eq!(s.delay_us(u32::MAX / 1000 + 1), Err(Error::Operand));
    assert_eq!(s.end(), Err(Error::Failed));
}

#[test]
fn variables_are_bounds_checked() {
    let mut buf = [0u32; 8];
    let mut s = Builder::new(&mut buf, 2);
    s.store_a(1, false).unwrap();
    s.timestamp(0, true).unwrap();
    assert_eq!(s.words(), [header(0x22, 2), 1, header(0x35, 2), 0]);
    assert_eq!(s.store_a(2, false), Err(Error::Operand));
}

#[test]
fn finish_requires_end() {
    let mut buf = [0u32; 8];
    let mut s = Builder::new(&mut buf, 0);
    s.write(0x10, 1).unwrap();
    assert_eq!(s.finish(), Err(Error::Unterminated));
}

#[test]
fn reader_rejects_bad_counts() {
    assert_eq!(
        commands(&[header(op::END, 0)]).next(),
        Some(Err(Error::Malformed))
    );
    assert_eq!(
        commands(&[header(op::END, 3), 0]).next(),
        Some(Err(Error::Malformed))
    );
    assert_eq!(commands(&[]).next(), None);
}

#[test]
fn the_interpreter_model_runs_a_pll_style_sequence() {
    let mut buf = [0u32; 64];
    let mut s = Builder::new(&mut buf, 2);
    s.gate(false).unwrap();
    s.write(0x132020, 0x0000_0000).unwrap();
    s.write(0x132024, 0x0001_2803).unwrap();
    s.write(0x132020, 0x0000_0001).unwrap();
    s.poll(0x132020, 0x0002_0000, 0x0002_0000, 100).unwrap();
    s.timestamp(0, false).unwrap();
    s.delay_us(2).unwrap();
    s.gate(true).unwrap();
    s.end().unwrap();
    let script = s.finish().unwrap();

    let mut pmu = Pmu {
        vars: vec![0; 2],
        timer: 1234,
        ..Pmu::default()
    };
    pmu.regs.insert(0x132020, 0x0002_0001); // lock bit set
    assert_eq!(pmu.run(script), Some(0));
    assert_eq!(
        pmu.writes,
        [(0x132020, 0), (0x132024, 0x0001_2803), (0x132020, 1)]
    );
    // The model's register map took the writes, so the poll sees 0x132020 == 1: timeout bit set.
    assert_eq!(pmu.status, 1);
    assert_eq!(pmu.vars[0], 1234);
    assert_eq!(pmu.slept_ns, 2000);
}
