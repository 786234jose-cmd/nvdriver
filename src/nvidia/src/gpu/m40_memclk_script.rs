//! Turns a list of memory clock switch steps into one script for the GM200 PMU sequencer
//! ([`super::pmu_seq_script`]).
//!
//! Not derived from 580.178.04: stock builds its script in `_nv020814rm`, which is not ported. The
//! steps this was written for come from nouveau's gk104 memory reclock, computed for a Tesla M40
//! from its VBIOS. Run from the CPU, those steps locked the PLLs but stalled every engine-side
//! memory client (#859). Stock has the PMU run them while it holds memory traffic, so this module
//! makes the same steps available in that form. It touches no hardware and nothing calls it yet.
//!
//! The PMU language writes whole registers, so a masked step is resolved here: from the last value
//! the script itself gives that register, or else from the caller's register read. The caller must
//! read right before it sends the script.

use core::ops::RangeInclusive;

use super::pmu_seq_script::{rpc, Builder, Error as ScriptError};

/// The PMU Falcon's own registers. A script that writes `0x10a250` halts the PMU
/// (see `pmu_seq_script`), and none of the steps needs the others.
pub(super) const PMU_REGISTERS: RangeInclusive<u32> = 0x10_a000..=0x10_afff;

/// Most words a script can have and still travel inside the command.
pub const MAX_WORDS: usize = rpc::PAYLOAD / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Stop memory traffic.
    Hold,
    /// Let memory traffic run again.
    Release,
    /// `register = value`.
    Write(u32, u32),
    /// `register = (register & !mask) | value`.
    Mask(u32, u32, u32),
    /// Delay in nanoseconds.
    Delay(u32),
    /// Wait until `register & mask == value`, at most the last field's nanoseconds. A timeout sets
    /// a status bit and the script goes on.
    Wait(u32, u32, u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The encoder refused a command.
    Script(ScriptError),
    /// The caller could not read this register for a masked step.
    Unread(u32),
    /// A step writes one of the PMU's own registers.
    PmuRegister(u32),
    /// Hold and release do not alternate, or the script would end with traffic held.
    Unbalanced,
}

impl From<ScriptError> for Error {
    fn from(error: ScriptError) -> Self {
        Self::Script(error)
    }
}

/// Value of `register` when step `at` runs.
fn value_before(
    steps: &[Step],
    at: usize,
    register: u32,
    read: &mut dyn FnMut(u32) -> Option<u32>,
) -> Result<u32, Error> {
    let earlier = &steps[..at];
    let written = earlier
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, step)| match *step {
            Step::Write(r, value) if r == register => Some((i + 1, value)),
            _ => None,
        });
    let (from, mut value) = match written {
        Some(found) => found,
        None => (0, read(register).ok_or(Error::Unread(register))?),
    };
    for step in &earlier[from..] {
        if let Step::Mask(r, mask, bits) = *step {
            if r == register {
                value = (value & !mask) | bits;
            }
        }
    }
    Ok(value)
}

fn write(script: &mut Builder<'_>, register: u32, value: u32) -> Result<(), Error> {
    if PMU_REGISTERS.contains(&register) {
        return Err(Error::PmuRegister(register));
    }
    Ok(script.write(register, value)?)
}

/// Encodes `steps` into `out` and returns the finished script. `read` returns a register's current
/// value, or `None` when it cannot be trusted (a dead read).
pub fn encode<'a>(
    steps: &[Step],
    read: &mut dyn FnMut(u32) -> Option<u32>,
    out: &'a mut [u32],
) -> Result<&'a [u32], Error> {
    let mut script = Builder::new(out, 0);
    let mut held = false;
    for (at, step) in steps.iter().enumerate() {
        match *step {
            Step::Hold | Step::Release => {
                let release = *step == Step::Release;
                if held != release {
                    return Err(Error::Unbalanced);
                }
                // `pmu_seq_script::Builder::gate(false)` emits `GATE(1, 0)` (hold) and
                // `gate(true)` emits `GATE(0, 0)` (release), matching GM200 PMU LS `0x10173`
                // (`docs/m40-gate-polarity-a.md`). The firmware does not auto-release on `END`,
                // `POLL` timeout, or fault halts, so unbalanced lists are rejected here.
                script.gate(release)?;
                held = !release;
            }
            Step::Write(register, value) => write(&mut script, register, value)?,
            Step::Mask(register, mask, bits) => {
                if PMU_REGISTERS.contains(&register) {
                    return Err(Error::PmuRegister(register));
                }
                let old = value_before(steps, at, register, read)?;
                write(&mut script, register, (old & !mask) | bits)?;
            }
            Step::Delay(ns) => script.delay_ns(ns)?,
            Step::Wait(register, mask, value, ns) => {
                script.poll(register, mask, value, ns.div_ceil(1000))?;
            }
        }
    }
    if held {
        return Err(Error::Unbalanced);
    }
    script.end()?;
    Ok(script.finish()?)
}

#[cfg(test)]
#[path = "m40_memclk_script_tests.rs"]
pub(crate) mod tests;
