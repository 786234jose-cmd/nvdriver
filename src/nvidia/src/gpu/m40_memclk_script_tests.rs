use super::super::pmu_seq_script::{commands, op};
use super::*;

extern crate std;
use std::{collections::BTreeMap, vec, vec::Vec};

use Step::{Delay, Hold, Mask, Release, Wait, Write};

/// The first step to 3004 MHz that was run from the CPU on a Tesla M40 24 GB on 2026-12-06, as
/// recorded, with the seven masked writes that went before it. The last six waits are the link
/// training that timed out there.
pub(crate) const RECORDED: [Step; 102] = [
    Mask(0x10f468, 0x1ff1ff, 0x1005),
    Mask(0x10f420, 0x1, 0x0),
    Mask(0x10f430, 0x1, 0x0),
    Mask(0x10f400, 0x1f, 0x7),
    Mask(0x10f410, 0x200, 0x200),
    Mask(0x10f440, 0xffff00, 0x444f00),
    Mask(0x10f444, 0xff20, 0x0),
    Hold,
    Write(0x10f910, 0x240c0000),
    Write(0x10f914, 0x240c0000),
    Write(0x10f210, 0x0),
    Delay(1000),
    Write(0x10f310, 0x1),
    Delay(1000),
    Write(0x10f200, 0x82cf1000),
    Write(0x10f314, 0x1),
    Write(0x10f200, 0x2cf1000),
    Write(0x10f090, 0x61),
    Write(0x10f090, 0xc000007f),
    Delay(1000),
    Write(0x10f698, 0x0),
    Write(0x10f69c, 0x0),
    Write(0x10f824, 0x67ffe4),
    Write(0x10f808, 0x7aa00050),
    Write(0x10f200, 0x2cf9000),
    Write(0x10f830, 0x1672010),
    Write(0x10f830, 0x672010),
    Write(0x1373f4, 0x1112),
    Write(0x1373f4, 0x1110),
    Write(0x1373f4, 0x1100),
    Write(0x132000, 0x98030000),
    Write(0x132020, 0x20030000),
    Write(0x137320, 0x0),
    Write(0x132030, 0x10000003),
    Write(0x132034, 0xb341000),
    Write(0x132024, 0x21d01),
    Write(0x132028, 0xf0080000),
    Write(0x132020, 0x20030001),
    Wait(0x137390, 0x20000, 0x20000, 64_000),
    Write(0x132028, 0xf0000000),
    Write(0x1373f4, 0x11100),
    Write(0x1373f4, 0x11110),
    Write(0x1373f0, 0x1),
    Write(0x1373ec, 0x10000),
    Write(0x1373f4, 0x11111),
    Write(0x1373f4, 0x1111),
    Write(0x10f830, 0x272011),
    Write(0x10f65c, 0x0),
    Write(0x10f6b8, 0x1010101),
    Write(0x10f6bc, 0x1010101),
    Write(0x10f698, 0xb0b0b0b),
    Write(0x10f69c, 0xb0b0b0b),
    Write(0x10f694, 0xb0c0b0c),
    Write(0x10f60c, 0xfd002050),
    Write(0x10f824, 0x60ffe7),
    Write(0x10f830, 0x271011),
    Write(0x10f248, 0x41444a6),
    Write(0x10f290, 0x40e170a),
    Write(0x10f294, 0x24210289),
    Write(0x10f298, 0x88050411),
    Write(0x10f29c, 0x220018ac),
    Write(0x10f2a0, 0x43618032),
    Write(0x10f2a4, 0xa6b27092),
    Write(0x10f2a8, 0x100860f),
    Write(0x10f2cc, 0xa033900),
    Write(0x10f200, 0x3cf9000),
    Write(0x10f870, 0x33333333),
    Write(0x10f250, 0xa3),
    Write(0x10f24c, 0x4050c65),
    Write(0x10fec4, 0x140a05),
    Write(0x10f090, 0x4000007e),
    Delay(2000),
    Write(0x10f314, 0x1),
    Write(0x10f310, 0x1),
    Write(0x10f210, 0x80000000),
    Write(0x10f338, 0x300120),
    Write(0x10f300, 0x125),
    Write(0x10f354, 0x800000),
    Delay(1000),
    Write(0x10f330, 0x100030),
    Write(0x10f348, 0x700188),
    Write(0x10f200, 0x83cf9000),
    Write(0x10f318, 0x1),
    Write(0x10f200, 0x3cf9000),
    Delay(1000),
    Write(0x10f978, 0x88fa3e0f),
    Write(0x10f830, 0x271011),
    Write(0x10f910, 0x880a0000),
    Write(0x10f914, 0x880a0000),
    Wait(0x110974, 0xf, 0x0, 500_000),
    Wait(0x111974, 0xf, 0x0, 500_000),
    Wait(0x112974, 0xf, 0x0, 500_000),
    Wait(0x113974, 0xf, 0x0, 500_000),
    Wait(0x114974, 0xf, 0x0, 500_000),
    Wait(0x115974, 0xf, 0x0, 500_000),
    Delay(1000),
    Write(0x10f340, 0x500004),
    Delay(1000),
    Write(0x10f830, 0x1271011),
    Write(0x10f830, 0x271011),
    Release,
    Write(0x10f200, 0x3cf9800),
];

/// What a script makes the PMU do, in order, read back from its words with the interpreter's rules.
fn effects(script: &[u32]) -> Vec<Step> {
    let (mut a, mut b, mut out) = (0, 0, vec![]);
    for command in commands(script) {
        let command = command.unwrap();
        let o = command.operands;
        match command.opcode {
            op::LOAD_A => a = o[0],
            op::LOAD_B => b = o[0],
            op::DELAY => out.push(Delay(o[0])),
            op::POLL => out.push(Wait(b, o[0], a, o[1])),
            // GM200 PMU LS `0x0fdb4` -> `0x10173` (`docs/m40-gate-polarity-a.md`):
            // `imm0 & 0xff != 0` holds, `== 0` releases.
            op::GATE => out.push(if o[0] & 0xff != 0 { Hold } else { Release }),
            op::WRITE => {
                for pair in o.chunks(2) {
                    out.push(Write(pair[0], pair[1]));
                    (b, a) = (pair[0], pair[1]);
                }
            }
            op::END => assert_eq!(o, [0]),
            other => panic!("unexpected opcode {other:#x}"),
        }
    }
    out
}

/// The steps with every masked write resolved by running them on a register model.
fn resolved(steps: &[Step], start: u32) -> Vec<Step> {
    let mut registers = BTreeMap::new();
    steps
        .iter()
        .map(|step| match *step {
            Write(register, value) => {
                registers.insert(register, value);
                *step
            }
            Mask(register, mask, bits) => {
                let old = *registers.get(&register).unwrap_or(&start);
                let value = (old & !mask) | bits;
                registers.insert(register, value);
                Write(register, value)
            }
            other => other,
        })
        .collect()
}

#[test]
fn the_recorded_m40_switch_fits_one_command_and_keeps_every_step() {
    let mut words = [0; MAX_WORDS];
    let script = encode(&RECORDED, &mut |_| Some(0xa5a5_a5a5), &mut words).unwrap();
    assert_eq!(effects(script), resolved(&RECORDED, 0xa5a5_a5a5));
    let mut command = [0; rpc::SIZE];
    rpc::encode_inline(script, 0, &mut command).unwrap();
}

#[test]
fn masked_steps_start_from_the_scripts_own_value_and_read_the_rest_once_each() {
    let steps = [
        Mask(0x10f400, 0x1f, 0x7),
        Mask(0x10f400, 0xff00, 0x1200),
        Write(0x10f410, 0x55),
        Mask(0x10f410, 0xf0, 0xa0),
    ];
    let mut read = vec![];
    let mut words = [0; 32];
    let script = encode(
        &steps,
        &mut |register| {
            read.push(register);
            Some(0xffff_0000)
        },
        &mut words,
    )
    .unwrap();
    assert_eq!(
        effects(script),
        [
            Write(0x10f400, 0xffff_0007),
            Write(0x10f400, 0xffff_1207),
            Write(0x10f410, 0x55),
            Write(0x10f410, 0xa5),
        ]
    );
    assert!(read.iter().all(|&register| register == 0x10f400));
}

#[test]
fn unsafe_lists_are_refused() {
    let run = |steps: &[Step]| encode(steps, &mut |_| None, &mut [0; 64]).map(|_| ());
    assert_eq!(run(&[Hold]), Err(Error::Unbalanced));
    assert_eq!(run(&[Release]), Err(Error::Unbalanced));
    assert_eq!(run(&[Hold, Hold, Release]), Err(Error::Unbalanced));
    assert_eq!(
        run(&[Write(0x10a250, 0)]),
        Err(Error::PmuRegister(0x10a250))
    );
    assert_eq!(
        run(&[Mask(0x10f400, 0x1f, 7)]),
        Err(Error::Unread(0x10f400))
    );
    assert_eq!(
        run(&[Write(0x10f400, 0); 40]),
        Err(Error::Script(ScriptError::Full))
    );
}

#[test]
fn hold_and_release_emit_firmware_gate_operands() {
    // GM200 PMU LS `0x0fdb4` -> `0x10173` (`docs/m40-gate-polarity-a.md`) and
    // 580.196.07 `_nv056282rm`/`_nv056280rm`: Hold = GATE(1, 0), Release = GATE(0, 0).
    let mut words = [0; 16];
    let script = encode(&[Hold, Release], &mut |_| None, &mut words).unwrap();
    let cmds: Vec<_> = commands(script).map(Result::unwrap).collect();
    assert_eq!(cmds.len(), 3);
    assert_eq!((cmds[0].opcode, cmds[0].operands), (op::GATE, &[1, 0][..]));
    assert_eq!((cmds[1].opcode, cmds[1].operands), (op::GATE, &[0, 0][..]));
    assert_eq!((cmds[2].opcode, cmds[2].operands), (op::END, &[0][..]));
}
