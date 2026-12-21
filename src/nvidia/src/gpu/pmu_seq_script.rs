//! PMU sequencer scripts (`OBJSEQ`): the command language the host builds for the PMU to run.
//!
//! Stock 580.178.04 does not change the GM20x memory clock from the CPU. Its MCLK path (clock HAL
//! slots 0x250/0x258 for chip HAL 0x1a, `_nv020817rm`/`_nv020814rm`) records every step as a
//! script command and hands the script to the PMU, whose interpreter runs it while memory traffic
//! is held. This module is the host side of that language: an encoder that produces the words the
//! original builders produce, and a reader for them. It touches no hardware.
//!
//! Evidence (see `trace/MCLK-FINDINGS.md` in the M40 workspace; nothing here is checked against a
//! binary oracle yet):
//! - [D] encoder: `_nv056244rm` (one operand) and `_nv056245rm` (two) write a header
//!   `[opcode, 0, 1, 0]` and append each operand with `_nv056246rm`, which bumps the header's word
//!   count (byte 2) and refuses at 0xff; `_nv056247rm` removes the last operand. `_nv056242rm`
//!   reserves 8 or 12 bytes first and latches a failure when they do not fit.
//! - [D] builders: `_nv056272rm` register write (merges into a trailing 0x21 command while its count
//!   is below 0xfe), `_nv056263rm` poll, `_nv056264rm` read, `_nv056265rm` end, `_nv056266rm`
//!   gate, `_nv056267rm`/`_nv056270rm`/`_nv056269rm` delays, `_nv056260rm`/`_nv056261rm`
//!   variable stores, `_nv056258rm` finish (the last command must be END).
//! - [D-fw] the GM200 PMU LS image's interpreter (overlay at IMEM 0xfa8d) gives each opcode's
//!   effect and faults on unknown opcodes. Read from its instructions [A-fw]: the count is
//!   `extr r5, r9, 16:23` at 0xfb12, all eight bits, so 0xff-word commands are read whole; POLL's
//!   predicate (0x1f36) is `(RD32(B) & imm0) == A`; WRITE's store (0x1f1b) halts the PMU instead
//!   of writing the register whose address it keeps at DMEM 0x1404: 0 at load, then 0x10a250
//!   (set at 0x3d8c; falcon offset 0x250 is `SCTL1`, the PMU's own security control).
//!
//! Not modelled: the paged buffer mode that emits opcode 0x36 (`_nv056243rm`; the GM200
//! interpreter has no 0x36 handler) and the unit wait 0x14 (`_nv056268rm` validates the unit id
//! against GPU state first).

/// Command opcodes, with the effect the GM200 PMU interpreter gives them. `A` and `B` are the
/// interpreter's two working registers.
pub mod op {
    /// `A = imm`.
    pub const LOAD_A: u8 = 0x00;
    /// `B = imm`.
    pub const LOAD_B: u8 = 0x01;
    /// `A = RD32(imm)`.
    pub const READ: u8 = 0x0b;
    /// Delay of `imm` nanoseconds.
    pub const DELAY: u8 = 0x13;
    /// Wait until `RD32(B) & imm0 == A`, at most `imm1` nanoseconds; a timeout sets a status bit.
    pub const POLL: u8 = 0x15;
    /// End of script; `imm` is the script's result.
    pub const END: u8 = 0x16;
    /// Gate (`imm0 & 0xff != 0`) or ungate (`imm0 & 0xff == 0`) around a sequence; `imm1` is ignored.
    ///
    /// Verified in the GM200 PMU LS image (`docs/m40-gate-polarity-a.md`, `0x0fdb4` -> `0x10173`).
    pub const GATE: u8 = 0x20;
    /// `WR32(reg, value)` for each `(reg, value)` operand pair; then `B = reg`, `A = value` of the last pair.
    pub const WRITE: u8 = 0x21;
    /// `V[imm] = A` (0x23: the index is read from `V[imm]`).
    pub const STORE_A: u8 = 0x22;
    /// Delay of `imm` nanoseconds (same handler as [`DELAY`] in the GM200 image).
    pub const DELAY_ALT: u8 = 0x2e;
    /// `V[imm] = PMU timer` (0x35: the index is read from `V[imm]`).
    pub const TIMESTAMP: u8 = 0x34;
}

/// Most words one command may hold, header included (the count is one byte; 0xff refuses more).
pub const MAX_COMMAND_WORDS: u32 = 0xff;
/// A trailing [`op::WRITE`] takes another pair only while its count is below this.
const MERGE_LIMIT: u32 = 0xfe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The command does not fit the caller's buffer. The original latches its error flag (+0x6c).
    Full,
    /// An operand is out of range: a time that overflows nanoseconds, or a variable index.
    Operand,
    /// An earlier command failed, so the script is incomplete.
    Failed,
    /// [`Builder::finish`]: the last command is not [`op::END`].
    Unterminated,
    /// [`commands`]: a header whose count is zero or runs past the words given.
    Malformed,
    /// [`rpc::encode_inline`]: the script and its variables do not fit the command (0x700 bytes).
    TooLarge,
}

/// Header word for `opcode` with `words` words (header included), as the original stores it.
pub const fn header(opcode: u8, words: u32) -> u32 {
    opcode as u32 | (words & 0xff) << 16
}

/// Builds one script into a caller-owned word buffer. A failed command latches [`Error::Failed`]
/// for every later call, as the original's error flag does.
pub struct Builder<'a> {
    words: &'a mut [u32],
    len: usize,
    last: Option<usize>,
    /// Value the original believes is in `A` (+0x58, valid flag +0x5c).
    a: Option<u32>,
    /// Value the original believes is in `B` (+0x60, valid flag +0x64).
    b: Option<u32>,
    variables: u32,
    failed: bool,
}

impl<'a> Builder<'a> {
    /// A script in `words`, whose PMU-side variable table holds `variables` entries.
    pub fn new(words: &'a mut [u32], variables: u32) -> Self {
        Self {
            words,
            len: 0,
            last: None,
            a: None,
            b: None,
            variables,
            failed: false,
        }
    }

    /// The words written so far.
    pub fn words(&self) -> &[u32] {
        &self.words[..self.len]
    }

    fn check(&self) -> Result<(), Error> {
        if self.failed {
            return Err(Error::Failed);
        }
        Ok(())
    }

    fn fail(&mut self, error: Error) -> Error {
        self.failed = true;
        error
    }

    /// Reserves `words` words as `_nv056242rm` does, latching the failure when they do not fit.
    fn reserve(&mut self, words: usize) -> Result<(), Error> {
        self.check()?;
        match self.len.checked_add(words) {
            Some(end) if end <= self.words.len() => Ok(()),
            _ => Err(self.fail(Error::Full)),
        }
    }

    /// `_nv056246rm`: appends one operand to the last command unless its count is already 0xff.
    /// The caller has reserved the space.
    fn push_operand(&mut self, value: u32) -> bool {
        let Some(at) = self.last else { return false };
        let count = self.words[at] >> 16 & 0xff;
        if count >= MAX_COMMAND_WORDS {
            return false;
        }
        self.words[self.len] = value;
        self.len += 1;
        self.words[at] = (self.words[at] & !0x00ff_0000) | (count + 1) << 16;
        true
    }

    /// `_nv056247rm`: removes the last operand of the last command.
    fn pop_operand(&mut self) {
        if let Some(at) = self.last {
            let count = self.words[at] >> 16 & 0xff;
            if count > 1 {
                self.len -= 1;
                self.words[at] = (self.words[at] & !0x00ff_0000) | (count - 1) << 16;
            }
        }
    }

    /// `_nv056244rm` / `_nv056245rm`: a new command with its operands.
    fn command(&mut self, opcode: u8, operands: &[u32]) -> Result<(), Error> {
        self.reserve(1 + operands.len())?;
        self.last = Some(self.len);
        self.words[self.len] = header(opcode, 1);
        self.len += 1;
        for &operand in operands {
            self.push_operand(operand);
        }
        Ok(())
    }

    /// `WR32(reg, value)` (`_nv056272rm`). Merges into a trailing write command while its count is
    /// below 0xfe; afterwards the interpreter holds `B = reg`, `A = value`.
    pub fn write(&mut self, reg: u32, value: u32) -> Result<(), Error> {
        self.reserve(2)?;
        let merge = self.last.is_some_and(|at| {
            self.words[at] & 0xff == u32::from(op::WRITE)
                && self.words[at] >> 16 & 0xff < MERGE_LIMIT
        });
        let merged = merge
            && self.push_operand(reg)
            && (self.push_operand(value) || {
                self.pop_operand();
                false
            });
        if !merged {
            self.command(op::WRITE, &[reg, value])?;
        }
        self.b = Some(reg);
        self.a = Some(value);
        Ok(())
    }

    /// Waits until `RD32(reg) & mask == value`, at most `timeout_us` microseconds (`_nv056263rm`).
    /// `A` and `B` are loaded only when they differ from what the builder last left in them.
    pub fn poll(&mut self, reg: u32, mask: u32, value: u32, timeout_us: u32) -> Result<(), Error> {
        self.check()?;
        let timeout_ns = timeout_us
            .checked_mul(1000)
            .ok_or_else(|| self.fail(Error::Operand))?;
        if self.a != Some(value) {
            self.command(op::LOAD_A, &[value])?;
        }
        self.a = Some(value);
        if self.b != Some(reg) {
            self.command(op::LOAD_B, &[reg])?;
        }
        self.b = Some(reg);
        self.command(op::POLL, &[mask, timeout_ns])
    }

    /// `A = RD32(reg)` (`_nv056264rm`). Like the original, this does not change what the builder
    /// believes `A` holds, so a later [`poll`](Self::poll) may skip reloading `A`.
    pub fn read(&mut self, reg: u32) -> Result<(), Error> {
        self.command(op::READ, &[reg])
    }

    /// Delay in microseconds (`_nv056267rm`).
    pub fn delay_us(&mut self, us: u32) -> Result<(), Error> {
        self.check()?;
        let ns = us
            .checked_mul(1000)
            .ok_or_else(|| self.fail(Error::Operand))?;
        self.command(op::DELAY, &[ns])
    }

    /// Delay in nanoseconds (`_nv056270rm`).
    pub fn delay_ns(&mut self, ns: u32) -> Result<(), Error> {
        self.command(op::DELAY, &[ns])
    }

    /// Delay in microseconds through opcode 0x2e (`_nv056269rm`).
    pub fn delay_alt_us(&mut self, us: u32) -> Result<(), Error> {
        self.check()?;
        let ns = us
            .checked_mul(1000)
            .ok_or_else(|| self.fail(Error::Operand))?;
        self.command(op::DELAY_ALT, &[ns])
    }

    /// Gate (`ungate == false`, emits `imm0 = 1`) or ungate (`ungate == true`, emits `imm0 = 0`)
    /// around a sequence (`_nv056266rm` / 580.196.07 `_nv056272rm`).
    ///
    /// Polarity verified from the GM200 PMU LS image (`docs/m40-gate-polarity-a.md`):
    /// `0x0fdb4` passes `imm0 & 0xff` to `0x10173`, where `!= 0` holds (`enter_critical`,
    /// clears `0x001620`/`0x0026f0`, writes `0x10a7e0 = 4`, waits `0x10a7c4 & 4 == 4`) and
    /// `== 0` releases (`0x10a7e4 = 4`, waits `0x10a7c4 & 4 == 0`, restores `0x0026f0`/`0x001620`,
    /// `exit_critical`). Neither `END` nor a timeout/halt auto-releases.
    pub fn gate(&mut self, ungate: bool) -> Result<(), Error> {
        self.command(op::GATE, &[u32::from(!ungate), 0])
    }

    fn variable(&mut self, opcode: u8, index: u8, indirect: bool) -> Result<(), Error> {
        self.check()?;
        if u32::from(index) >= self.variables {
            return Err(self.fail(Error::Operand));
        }
        self.command(opcode | u8::from(indirect), &[u32::from(index)])
    }

    /// `V[index] = A` (`_nv056260rm`; `indirect` reads the index from `V[index]`).
    pub fn store_a(&mut self, index: u8, indirect: bool) -> Result<(), Error> {
        self.variable(op::STORE_A, index, indirect)
    }

    /// `V[index] = PMU timer` (`_nv056261rm`).
    pub fn timestamp(&mut self, index: u8, indirect: bool) -> Result<(), Error> {
        self.variable(op::TIMESTAMP, index, indirect)
    }

    /// Ends the script with result 0 (`_nv056265rm`).
    pub fn end(&mut self) -> Result<(), Error> {
        self.command(op::END, &[0])
    }

    /// The finished script (`_nv056258rm`): no command failed and the last one is [`op::END`].
    pub fn finish(self) -> Result<&'a [u32], Error> {
        if self.failed {
            return Err(Error::Failed);
        }
        match self.last {
            Some(at) if self.words[at] & 0xff == u32::from(op::END) => Ok(&self.words[..self.len]),
            _ => Err(Error::Unterminated),
        }
    }
}

/// One command read back from a script.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command<'a> {
    pub opcode: u8,
    pub operands: &'a [u32],
}

/// Reads the commands of a script in order.
pub fn commands(words: &[u32]) -> Commands<'_> {
    Commands { words }
}

pub struct Commands<'a> {
    words: &'a [u32],
}

impl<'a> Iterator for Commands<'a> {
    type Item = Result<Command<'a>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let (&head, _) = self.words.split_first()?;
        let count = (head >> 16 & 0xff) as usize;
        if count == 0 || count > self.words.len() {
            self.words = &[];
            return Some(Err(Error::Malformed));
        }
        let (command, rest) = self.words.split_at(count);
        self.words = rest;
        Some(Ok(Command {
            opcode: head as u8,
            operands: &command[1..],
        }))
    }
}

/// The PMU command that runs a script, and its reply.
///
/// Evidence [A] (`trace/MCLK-FINDINGS.md` §8, §9 in the M40 workspace):
/// - host: `_nv016035rm` builds it and posts it with `_nv052461rm` (header `[flags, unit, function]`
///   as in `pmu_task_stack`). The inline form is taken when PMU object +0x8eb is set, which GM200's
///   property init `_nv052500rm` (PMU HAL `_nv006035rm` slot 0x330, chip 0x1a) does.
/// - firmware: the SEQ task (IMEM 0xffca) hands each command to 0xff44, which runs the interpreter
///   on the command itself for function 1, runs nothing for function 0, and halts the PMU for any
///   other function. Only the inline form runs a script on GM200.
/// - reply: `_nv016025rm` copies variable `i` from `0x18 + align4(bytes) + 4 * i` when +0x71c is
///   non-zero, keeps +0x14 as the script's status, and completes the script (`_nv056248rm`).
///
/// The poster's own fields (+4 = 0x1b, +0xc..0x10 cleared, by `_nv052461rm`) belong to the queue
/// transport and are not written here.
pub mod rpc {
    use super::Error;
    use crate::le::idx;

    /// Header byte 0: the callback form of the request.
    pub const FLAGS: u8 = 0x01;
    /// Header byte 1: the PMU's sequencer unit.
    pub const UNIT_SEQ: u8 = 0x02;
    /// Header byte 2: the script travels inside the command.
    pub const FUNCTION_INLINE: u8 = 1;
    /// Header byte 2 of the surface form (script in a framebuffer surface); GM200's PMU ignores it.
    pub const FUNCTION_SURFACE: u8 = 0;
    /// Bytes the inline command occupies (the size `_nv016035rm` posts).
    pub const SIZE: usize = 0x720;
    /// Script commands start here; the PMU's variables follow them, 4-byte aligned.
    pub const SCRIPT: usize = 0x18;
    /// `u32`: script length in bytes.
    pub const SCRIPT_BYTES: usize = 0x718;
    /// `u32`: variable table length in bytes (variables * 4).
    pub const VARIABLE_BYTES: usize = 0x71c;
    /// Room for the commands and the variables together.
    pub const PAYLOAD: usize = SCRIPT_BYTES - SCRIPT;

    /// Encodes the inline command for a finished `script` with `variables` PMU variables, all
    /// starting at zero (the original clears the whole command first). Refuses, as the original
    /// does with status 0x51, when commands and variables exceed [`PAYLOAD`].
    pub fn encode_inline(
        script: &[u32],
        variables: u32,
        out: &mut [u8; SIZE],
    ) -> Result<(), Error> {
        let script_bytes = script.len().checked_mul(4).ok_or(Error::TooLarge)?;
        let variable_bytes = usize::try_from(variables)
            .ok()
            .and_then(|v| v.checked_mul(4))
            .ok_or(Error::TooLarge)?;
        match script_bytes.checked_add(variable_bytes) {
            Some(total) if total <= PAYLOAD => {}
            _ => return Err(Error::TooLarge),
        }
        idx::zero(out);
        out[0] = FLAGS;
        out[1] = UNIT_SEQ;
        out[2] = FUNCTION_INLINE;
        for (i, &word) in script.iter().enumerate() {
            idx::put_u32_opaque(out, SCRIPT + 4 * i, word);
        }
        // Both fit: each is at most PAYLOAD (0x700).
        idx::put_u32(out, SCRIPT_BYTES, script_bytes as u32);
        idx::put_u32(out, VARIABLE_BYTES, variable_bytes as u32);
        Ok(())
    }

    /// The fields the PMU writes back into the command.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Reply {
        /// +4, byte: set by the SEQ handler after the run (IMEM 0xff8b).
        pub handler: u8,
        /// +5, byte: the interpreter's return value (IMEM 0xff77).
        pub interpreter: u8,
        /// +0xc: PMU time stamp taken after the run (IMEM 0xff84).
        pub timestamp: u32,
        /// +0x10, byte: the interpreter's result code (IMEM 0xff28).
        pub code: u8,
        /// +0x12, 16 bits: word index where the interpreter stopped (IMEM 0xff2b).
        pub stopped_at: u16,
        /// +0x14: the interpreter's status word, the one value the original keeps (`_nv016025rm`).
        pub status: u32,
    }

    /// Reads the PMU's fields from a returned command.
    pub fn decode_reply(reply: &[u8; SIZE]) -> Reply {
        Reply {
            handler: reply[4],
            interpreter: reply[5],
            timestamp: idx::u32(reply, 0xc),
            code: reply[0x10],
            stopped_at: idx::u16(reply, 0x12),
            status: idx::u32(reply, 0x14),
        }
    }

    /// Variable `index` of a returned command, where `_nv016025rm` reads it. `None` when the
    /// command carries no variables, the index is past them, or the lengths it states do not fit.
    pub fn variable(reply: &[u8; SIZE], index: u32) -> Option<u32> {
        let variable_bytes = usize::try_from(idx::u32(reply, VARIABLE_BYTES)).ok()?;
        let script_bytes = usize::try_from(idx::u32(reply, SCRIPT_BYTES)).ok()?;
        let at = usize::try_from(index).ok()?.checked_mul(4)?;
        if at >= variable_bytes {
            return None;
        }
        let base = SCRIPT.checked_add(script_bytes.checked_add(3)? & !3)?;
        let off = base.checked_add(at)?;
        if off.checked_add(4)? > SCRIPT_BYTES {
            return None;
        }
        Some(idx::u32(reply, off))
    }
}

#[cfg(test)]
#[path = "pmu_seq_script_tests.rs"]
mod tests;
