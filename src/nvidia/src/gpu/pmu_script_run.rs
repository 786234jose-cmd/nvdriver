//! Sends a finished sequencer script ([`super::pmu_seq_script`]) to a running GM200 PMU on the
//! low-priority command queue and waits for its reply.
//!
//! The command is the inline form (`rpc::encode_inline`, 0x720 bytes). It has to fit the command
//! memory the PMU announces in its INIT message: 0x800 bytes on a Tesla M40 24 GB.

use nv_rs_abi::NvStatus;

use super::{
    bar0_poll::is_pri_fault_word,
    m40_memclk_script::PMU_REGISTERS,
    pmu_dmem::{MESSAGE_HEAD, MESSAGE_TAIL},
    pmu_fbq::STATUS_PRESET,
    pmu_init::{self, rebuild, Init, Layout, Queue, MAX_FRAME},
    pmu_ls_start,
    pmu_queue::{Publisher, GM200_QUEUES},
    pmu_reply::{self, Message, Receiver},
    pmu_seq_script::{self, commands, op, rpc, Builder},
    pmu_sequence::{self, Request, Sequences, Submitted},
    registers::RegisterIo,
};

/// Index of the low-priority command queue.
const LOW_PRIORITY: u8 = 1;

/// `NV_PMC_ENABLE` (source: `src/nvidia/kernel/adapter_start.rs`, GM200 bring-up).
pub const PMC_ENABLE: u32 = 0x0000_0200;
/// PMU enable bit in `NV_PMC_ENABLE` (source: `src/nvidia/kernel/adapter_start.rs`, GM200 bring-up).
pub const PMC_ENABLE_PMU: u32 = 1 << 13;
/// `NV_PPWR_FALCON_CPUCTL` (`0x10_a100`; source: `pmu_ls_start.rs`, stock 580.178.04).
pub const PMU_CPUCTL: u32 = pmu_ls_start::CPUCTL;
/// `CPUCTL` bit 4: Falcon halted (source: `pmu_ls_start.rs` / `gsp_hs_falcon.rs`, stock 580.178.04).
pub const CPUCTL_HALTED: u32 = 1 << 4;
/// `NV_PPWR_FALCON_DMEM_BOUNDARY` (`0x10_a268`; source: `pmu_ls_start.rs`, stock 580.178.04;
/// absent on GM200 where it reads 0 per `adapter_start.rs`).
pub const PMU_DMEM_BOUNDARY: u32 = pmu_ls_start::DMEM_BOUNDARY;
/// GM200 PMU Falcon register window constants kept as doc aliases; runtime checks reuse
/// `m40_memclk_script::PMU_REGISTERS` (`0x10_a000..=0x10_afff`, including `0x10_a250` `SCTL1`).
/// Maximum addressable 16-bit DMEM offset (source: `pmu_init.rs` / `pmu_dmem.rs`).
const GM200_DMEM_MAX: u32 = 0x1_0000;
/// `DMEM_BOUNDARY` value meaning "no protected DMEM below 0x10000" (`0x100 << 8 == 0x10000`).
const GM200_UNPROTECTED_BOUNDARY: u32 = 0x100;
/// Harmless smoke-test delay in microseconds (chosen guess: short non-zero wait, no register writes).
pub const NOOP_DELAY_US: u32 = 100;
/// Words in the harmless smoke-test script: `[DELAY header, ns, END header, 0]`.
pub const NOOP_SCRIPT_WORDS: usize = 4;

/// The state of one PMU boot that a command needs. The caller serializes its use.
pub struct Route<'a> {
    pub init: &'a mut Init,
    pub sequences: &'a mut Sequences,
    pub publisher: &'a mut Publisher,
    pub replies: &'a mut Receiver,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The script does not fit the command. Nothing was sent.
    Encode(pmu_seq_script::Error),
    /// The command was not sent, except for `HeadUncertain`, where that is unknown.
    Send(pmu_sequence::Error),
    /// The script was sent, but its reply could not be read. It may have run.
    Receive(Submitted, NvStatus),
    /// The script was sent and no reply came in time. It may still run, so its memory stays
    /// reserved.
    Expired(Submitted),
    /// The PMU answered that the script failed.
    Firmware(rpc::Reply),
}

/// Validates a raw script before submitting it to the GM200 PMU: well-formed headers, trailing
/// `op::END`, even `op::WRITE` operand pairs with no writes into the PMU's own register block
/// (`0x10a000..=0x10afff`, which includes the PMU-halting `0x10a250`; see `pmu_seq_script.rs` and
/// `m40_memclk_script.rs`), and balanced `op::GATE` hold/release pairs.
///
/// Firmware polarity from `inputs/gm20x.fw` (`0x0fdb4` -> `0x10173`, `docs/m40-gate-polarity-a.md`
/// and `docs/m40-gate-polarity-b.md`): `(imm0 & 0xff) != 0` holds/pauses, `(imm0 & 0xff) == 0`
/// releases/resumes (`imm1` is ignored).
pub fn validate_script(script: &[u32]) -> Result<(), SessionError> {
    let mut last_opcode = None;
    let mut held = false;
    for command in commands(script) {
        let command = command.map_err(|_| SessionError::InvalidScript)?;
        last_opcode = Some(command.opcode);
        match command.opcode {
            op::WRITE => {
                let (pairs, rem) = command.operands.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(SessionError::InvalidScript);
                }
                for pair in pairs {
                    if PMU_REGISTERS.contains(&pair[0]) {
                        return Err(SessionError::ForbiddenRegister(pair[0]));
                    }
                }
            }
            op::GATE => {
                if command.operands.len() != 2 {
                    return Err(SessionError::InvalidScript);
                }
                let release = (command.operands[0] & 0xff) == 0;
                if held != release {
                    return Err(SessionError::InvalidScript);
                }
                held = !release;
            }
            _ => {}
        }
    }
    if held {
        return Err(SessionError::InvalidScript);
    }
    if last_opcode != Some(op::END) {
        return Err(SessionError::InvalidScript);
    }
    Ok(())
}

fn validate_script_encode(script: &[u32]) -> Result<(), pmu_seq_script::Error> {
    validate_script(script).map_err(|err| match err {
        SessionError::ForbiddenRegister(_) => pmu_seq_script::Error::Operand,
        _ => pmu_seq_script::Error::Malformed,
    })
}

/// Mirrors `pmu_reply::Receiver::receive`'s queue checks so an unusable message queue fails
/// before a script is published to the PMU.
fn valid_message_queue(queue: Queue) -> bool {
    let Some(end) = queue
        .offset
        .checked_add(queue.bytes)
        .filter(|&e| e <= 0x10000)
    else {
        return false;
    };
    queue.index == 2
        && queue.physical_index == 0
        && queue.bytes > 0
        && queue.offset.is_multiple_of(4)
        && end.is_multiple_of(4)
}

/// Words in the harmless `GATE` roundtrip smoke script:
/// `[LOAD/GATE(1,0), DELAY(1 ms), GATE(0,0), END]` = `3 + 2 + 3 + 2 = 10` words.
pub const GATE_SMOKE_SCRIPT_WORDS: usize = 10;

/// Builds the `GATE`-only smoke-test script: `GATE(1, 0)` (hold), `1 ms` delay, `GATE(0, 0)`
/// (release), `END(0)`. Touches zero clock/FB timing registers.
pub fn build_gate_smoke_script(
    out: &mut [u32; GATE_SMOKE_SCRIPT_WORDS],
) -> Result<&[u32], pmu_seq_script::Error> {
    let mut builder = Builder::new(out, 0);
    builder.gate(false)?;
    builder.delay_us(1_000)?;
    builder.gate(true)?;
    builder.end()?;
    builder.finish()
}

/// Runs `script`. `before_first_poll` executes once right after `LPQ_HEAD` is written and
/// BEFORE any BAR0 read of `MESSAGE_HEAD`/`MESSAGE_TAIL`, preventing non-posted CPU BAR0 reads
/// from colliding with `op::GATE(1, 0)` closing host-interface gate `BAR0 0x001620` bit 0.
pub fn run_paced_vars(
    registers: &mut impl RegisterIo,
    route: &mut Route<'_>,
    script: &[u32],
    variables: u32,
    before_first_poll: &mut dyn FnMut(),
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, Error> {
    rpc::encode_inline(script, variables, command).map_err(Error::Encode)?;
    validate_script_encode(script).map_err(Error::Encode)?;
    if !valid_message_queue(route.init.queues[2]) {
        return Err(Error::Send(pmu_sequence::Error::Rejected(
            NvStatus::INVALID_ARGUMENT,
        )));
    }
    command[4] = STATUS_PRESET;
    let sent = route
        .sequences
        .submit(
            route.init,
            route.publisher,
            registers,
            Request {
                queue: LOW_PRIORITY,
                payload: &command[..],
                output_bytes: 0,
            },
        )
        .map_err(Error::Send)?;
    before_first_poll();
    let sequence = sent.ticket.sequence;
    let lost = |status| Error::Receive(sent, status);
    loop {
        let message = route
            .replies
            .receive(registers, route.init.queues[2], frame)
            .map_err(lost)?;
        if let Some(message) = message {
            match pmu_reply::classify(message).map_err(lost)? {
                Message::Event(_) => {}
                Message::Command {
                    sequence: got,
                    flags,
                } if got == sequence => {
                    let bytes = route
                        .sequences
                        .read_reply(
                            registers,
                            &route.init.command_memory,
                            sequence,
                            flags,
                            &mut command[..],
                        )
                        .map_err(lost)?
                        .len();
                    route
                        .sequences
                        .retire(&mut route.init.command_memory, sequence, |_| Ok(()))
                        .map_err(lost)?;
                    if bytes != rpc::SIZE {
                        // The short form leaves out the script's status.
                        return Err(lost(NvStatus(0xffff)));
                    }
                    let reply = rpc::decode_reply(command);
                    return if pmu_reply::firmware_status(reply.interpreter) == NvStatus::OK {
                        Ok(reply)
                    } else {
                        Err(Error::Firmware(reply))
                    };
                }
                // A reply to a command this route did not wait for.
                Message::Command { .. } => return Err(lost(NvStatus(0xffff))),
            }
        }
        if expired() {
            let _ = route.sequences.cancel(sent.ticket);
            return Err(Error::Expired(sent));
        }
    }
}

/// Runs `script` with zero inline variables. `before_first_poll` executes once right after
/// `LPQ_HEAD` is written and BEFORE any BAR0 read of `MESSAGE_HEAD`/`MESSAGE_TAIL`.
pub fn run_paced(
    registers: &mut impl RegisterIo,
    route: &mut Route<'_>,
    script: &[u32],
    before_first_poll: &mut dyn FnMut(),
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, Error> {
    run_paced_vars(
        registers,
        route,
        script,
        0,
        before_first_poll,
        expired,
        command,
        frame,
    )
}

/// Runs `script` without an initial blind delay (legacy wrapper around [`run_paced`]).
pub fn run(
    registers: &mut impl RegisterIo,
    route: &mut Route<'_>,
    script: &[u32],
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, Error> {
    run_paced(
        registers,
        route,
        script,
        &mut || {},
        expired,
        command,
        frame,
    )
}

/// Normalizes a GM200 read of `NV_PPWR_FALCON_DMEM_BOUNDARY` (`0x10_a268`) for `pmu_dmem`.
///
/// On GM200, `0x10_a268` does not exist and reads `0` (source: `adapter_start.rs`
/// `gm200_pmu_write_dmem`), and setting bit 28 (`PROTECTED`) causes Level-0 CPU DMEM writes to
/// fail. Map `0` and `0xbad0_0000..=0xbadf_ffff` PRI-error words to `0x100` (unprotected below
/// `0x1_0000`), while rejecting `0xffff_ffff` so PCIe bus loss is never masked.
pub fn normalize_gm200_dmem_boundary(raw: u32) -> Result<u32, NvStatus> {
    if raw == u32::MAX {
        return Err(NvStatus(0xffff));
    }
    if raw == 0 || (raw & 0xfff0_0000) == 0xbad0_0000 {
        return Ok(GM200_UNPROTECTED_BOUNDARY);
    }
    Ok(raw)
}

/// Builds the harmless smoke-test script: a [`NOOP_DELAY_US`] microsecond delay (`op::DELAY`,
/// `0x13`, stock 580.178.04 `_nv056267rm`) followed by `op::END` (`0x16`, `_nv056265rm`).
/// Contains no register reads, writes, polls, or gates.
pub fn build_noop_script(
    out: &mut [u32; NOOP_SCRIPT_WORDS],
) -> Result<&[u32], pmu_seq_script::Error> {
    let mut builder = Builder::new(out, 0);
    builder.delay_us(NOOP_DELAY_US)?;
    builder.end()?;
    builder.finish()
}

/// Refusal or runtime error from [`Session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionError {
    /// PMU session is stopped/absent, PMU is held in reset or halted, or queue pointers are invalid.
    NotRunning,
    /// Free command memory is smaller than one inline script command (`rpc::SIZE`).
    MemoryTooSmall { available: u32, required: u32 },
    /// A sequence slot is live, the publisher head is uncertain, or a command queue is non-empty.
    CommandInFlight,
    /// Script attempted to write a PMU Falcon register (including `0x10_a250`).
    ForbiddenRegister(u32),
    /// Script is empty, malformed, has odd `WRITE` operands, or does not end with `op::END`.
    InvalidScript,
    /// Register read failed or returned a PRI fault / bus-loss word during preflight.
    Io(NvStatus),
    /// [`run`] failed after preflight passed.
    Run(Error),
}

impl SessionError {
    /// Compact error code for `MAXWELL-STAGE` logging.
    pub const fn code(self) -> u32 {
        match self {
            Self::NotRunning => 1,
            Self::MemoryTooSmall { available, .. } => (2 << 12) | (available & 0xfff),
            Self::CommandInFlight => 3,
            Self::ForbiddenRegister(reg) => (4 << 12) | (reg & 0xfff),
            Self::InvalidScript => 5,
            Self::Io(status) => (6 << 12) | (status.0 & 0xfff),
            Self::Run(Error::Encode(_)) => 0x7001,
            Self::Run(Error::Send(super::pmu_sequence::Error::HeadUncertain(..))) => 0x7004,
            Self::Run(Error::Send(_)) => 0x7002,
            Self::Run(Error::Receive(_, status)) => 0x8000 | (status.0 & 0xfff),
            Self::Run(Error::Expired(_)) => 0x7003,
            Self::Run(Error::Firmware(reply)) => 0x9000 | (reply.interpreter as u32),
        }
    }

    /// Linux errno equivalent for kernel callers.
    pub const fn errno(self) -> i32 {
        match self {
            Self::MemoryTooSmall { .. } => -28,
            Self::CommandInFlight => -16,
            Self::ForbiddenRegister(_) | Self::InvalidScript => -22,
            Self::Run(Error::Expired(_)) => -110,
            Self::Run(Error::Encode(_)) => -22,
            Self::NotRunning
            | Self::Io(_)
            | Self::Run(Error::Send(_) | Error::Receive(..) | Error::Firmware(_)) => -5,
        }
    }
}

/// Liveness and DMEM bound passed alongside [`Route`] so kernel callers can keep
/// `Sequences` in zeroed heap memory without constructing `Session` on the stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteMeta {
    pub running: bool,
    pub dmem_bytes: u32,
}

/// Verifies software and hardware preconditions for `route` without sending any command.
pub fn preflight_route(
    meta: RouteMeta,
    route: &Route<'_>,
    registers: &mut impl RegisterIo,
) -> Result<(), SessionError> {
    if !meta.running {
        return Err(SessionError::NotRunning);
    }
    if route.sequences.has_in_flight()
        || route.publisher.uncertain_head().is_some()
        || route.replies.uncertain_tail().is_some()
    {
        return Err(SessionError::CommandInFlight);
    }
    let available = route.init.command_memory.largest_free_bytes();
    let required = rpc::SIZE as u32;
    if available < required {
        return Err(SessionError::MemoryTooSmall {
            available,
            required,
        });
    }
    let read_checked = |regs: &mut dyn RegisterIo, reg: u32| -> Result<u32, SessionError> {
        let value = regs.read32(reg).map_err(SessionError::Io)?;
        if is_pri_fault_word(value) {
            return Err(SessionError::Io(NvStatus(0xffff)));
        }
        Ok(value)
    };
    let pmc = read_checked(registers, PMC_ENABLE)?;
    if pmc & PMC_ENABLE_PMU == 0 {
        return Err(SessionError::NotRunning);
    }
    let cpuctl = read_checked(registers, PMU_CPUCTL)?;
    if cpuctl & CPUCTL_HALTED != 0 {
        return Err(SessionError::NotRunning);
    }
    let dmem_limit = meta.dmem_bytes.min(GM200_DMEM_MAX);
    // Queue register bases from `_nv052160rm` (stock 580.178.04): HPQ 0x10a4a0/0x10a4b0,
    // LPQ 0x10a4a4/0x10a4b4, MSGQ 0x10a4c8/0x10a4cc.
    let queue_regs = [
        (GM200_QUEUES.head, GM200_QUEUES.tail, true),
        (GM200_QUEUES.head + 4, GM200_QUEUES.tail + 4, true),
        (MESSAGE_HEAD, MESSAGE_TAIL, false),
    ];
    for (queue, (head_reg, tail_reg, is_cmdq)) in route.init.queues.iter().zip(queue_regs) {
        let Some(end) = queue
            .offset
            .checked_add(queue.bytes)
            .filter(|&end| end <= dmem_limit)
        else {
            return Err(SessionError::NotRunning);
        };
        if queue.bytes <= 4 || !queue.offset.is_multiple_of(4) || !end.is_multiple_of(4) {
            return Err(SessionError::NotRunning);
        }
        let head = read_checked(registers, head_reg)?;
        let tail = read_checked(registers, tail_reg)?;
        let valid = |cursor: u32| cursor.is_multiple_of(4) && (queue.offset..end).contains(&cursor);
        if !valid(head) || !valid(tail) {
            return Err(SessionError::NotRunning);
        }
        if is_cmdq && head != tail {
            return Err(SessionError::CommandInFlight);
        }
    }
    Ok(())
}

/// Validates `script` (with `variables` inline `u32` slots) and all PMU preconditions, then submits.
#[allow(clippy::too_many_arguments)]
pub fn run_script_vars_route_paced(
    meta: RouteMeta,
    route: &mut Route<'_>,
    registers: &mut impl RegisterIo,
    script: &[u32],
    variables: u32,
    before_first_poll: &mut dyn FnMut(),
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, SessionError> {
    validate_script(script)?;
    preflight_route(meta, route, registers)?;
    run_paced_vars(
        registers,
        route,
        script,
        variables,
        before_first_poll,
        expired,
        command,
        frame,
    )
    .map_err(SessionError::Run)
}

/// Validates `script` and all PMU preconditions for `route`, then submits it through [`run_paced`].
pub fn run_script_route_paced(
    meta: RouteMeta,
    route: &mut Route<'_>,
    registers: &mut impl RegisterIo,
    script: &[u32],
    before_first_poll: &mut dyn FnMut(),
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, SessionError> {
    validate_script(script)?;
    preflight_route(meta, route, registers)?;
    run_paced(
        registers,
        route,
        script,
        before_first_poll,
        expired,
        command,
        frame,
    )
    .map_err(SessionError::Run)
}

/// Validates `script` and all PMU preconditions for `route`, then submits it through [`run`].
pub fn run_script_route(
    meta: RouteMeta,
    route: &mut Route<'_>,
    registers: &mut impl RegisterIo,
    script: &[u32],
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, SessionError> {
    run_script_route_paced(
        meta,
        route,
        registers,
        script,
        &mut || {},
        expired,
        command,
        frame,
    )
}

/// Sends the harmless `GATE(1,0) -> DELAY(1 ms) -> GATE(0,0) -> END` smoke test through
/// [`run_script_route_paced`] with caller-supplied blind initial delay.
pub fn run_gate_smoke_route(
    meta: RouteMeta,
    route: &mut Route<'_>,
    registers: &mut impl RegisterIo,
    before_first_poll: &mut dyn FnMut(),
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, SessionError> {
    let mut words = [0u32; GATE_SMOKE_SCRIPT_WORDS];
    let script = build_gate_smoke_script(&mut words).map_err(|_| SessionError::InvalidScript)?;
    run_script_route_paced(
        meta,
        route,
        registers,
        script,
        before_first_poll,
        expired,
        command,
        frame,
    )
}

/// Sends the harmless delay+END smoke-test script (no register writes) through [`run`].
pub fn run_noop_route(
    meta: RouteMeta,
    route: &mut Route<'_>,
    registers: &mut impl RegisterIo,
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, SessionError> {
    let mut words = [0u32; NOOP_SCRIPT_WORDS];
    let script = build_noop_script(&mut words).map_err(|_| SessionError::InvalidScript)?;
    run_script_route(meta, route, registers, script, expired, command, frame)
}

/// Persistent GM200 DMEM-queue PMU state kept after boot for opt-in script execution through [`run`].
pub struct Session {
    pub layout: Layout,
    pub dmem_bytes: u32,
    pub init: Init,
    pub sequences: Sequences,
    pub publisher: Publisher,
    pub replies: Receiver,
    running: bool,
}

impl Session {
    /// Builds a live session from the INIT queue/pool layout parsed during GM200 PMU LS start.
    pub fn from_layout(layout: Layout, dmem_bytes: u32) -> Result<Self, pmu_init::Error> {
        let init = rebuild(layout, dmem_bytes)?;
        Ok(Self {
            layout,
            dmem_bytes,
            init,
            sequences: Sequences::default(),
            publisher: Publisher::new(GM200_QUEUES),
            replies: Receiver::default(),
            running: true,
        })
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Marks the session stopped before ACR unload or PMU reset so no script can be sent afterwards.
    pub fn mark_stopped(&mut self) {
        self.running = false;
    }

    pub fn has_in_flight(&self) -> bool {
        self.sequences.has_in_flight() || self.publisher.uncertain_head().is_some()
    }

    pub fn largest_free_bytes(&self) -> u32 {
        self.init.command_memory.largest_free_bytes()
    }

    /// Verifies software and hardware preconditions without sending any command.
    pub fn preflight(&mut self, registers: &mut impl RegisterIo) -> Result<(), SessionError> {
        let meta = RouteMeta {
            running: self.running,
            dmem_bytes: self.dmem_bytes,
        };
        let route = Route {
            init: &mut self.init,
            sequences: &mut self.sequences,
            publisher: &mut self.publisher,
            replies: &mut self.replies,
        };
        preflight_route(meta, &route, registers)
    }

    /// Validates `script` and all PMU preconditions, then submits it through [`run`].
    pub fn run_script(
        &mut self,
        registers: &mut impl RegisterIo,
        script: &[u32],
        expired: &mut dyn FnMut() -> bool,
        command: &mut [u8; rpc::SIZE],
        frame: &mut [u8; MAX_FRAME],
    ) -> Result<rpc::Reply, SessionError> {
        let meta = RouteMeta {
            running: self.running,
            dmem_bytes: self.dmem_bytes,
        };
        let mut route = Route {
            init: &mut self.init,
            sequences: &mut self.sequences,
            publisher: &mut self.publisher,
            replies: &mut self.replies,
        };
        run_script_route(meta, &mut route, registers, script, expired, command, frame)
    }

    /// Sends the harmless delay+END smoke-test script (no register writes) through [`run`].
    pub fn run_noop_script(
        &mut self,
        registers: &mut impl RegisterIo,
        expired: &mut dyn FnMut() -> bool,
        command: &mut [u8; rpc::SIZE],
        frame: &mut [u8; MAX_FRAME],
    ) -> Result<rpc::Reply, SessionError> {
        let meta = RouteMeta {
            running: self.running,
            dmem_bytes: self.dmem_bytes,
        };
        let mut route = Route {
            init: &mut self.init,
            sequences: &mut self.sequences,
            publisher: &mut self.publisher,
            replies: &mut self.replies,
        };
        run_noop_route(meta, &mut route, registers, expired, command, frame)
    }
}

#[cfg(test)]
#[path = "pmu_script_run_tests.rs"]
mod tests;
