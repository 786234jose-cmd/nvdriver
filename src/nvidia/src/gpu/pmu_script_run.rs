//! Sends a finished sequencer script ([`super::pmu_seq_script`]) to a running GM200 PMU on the
//! low-priority command queue and waits for its reply.
//!
//! The command is the inline form (`rpc::encode_inline`, 0x720 bytes). It has to fit the command
//! memory the PMU announces in its INIT message: 0x800 bytes on a Tesla M40 24 GB. Nothing calls
//! this yet.

use nv_rs_abi::NvStatus;

use super::{
    m40_memclk_script::PMU_REGISTERS,
    pmu_fbq::STATUS_PRESET,
    pmu_init::{Init, Queue, MAX_FRAME},
    pmu_queue::Publisher,
    pmu_reply::{self, Message, Receiver},
    pmu_seq_script::{self, commands, op, rpc},
    pmu_sequence::{self, Request, Sequences, Submitted},
    registers::RegisterIo,
};

/// Index of the low-priority command queue.
const LOW_PRIORITY: u8 = 1;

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
fn validate_script(script: &[u32]) -> Result<(), pmu_seq_script::Error> {
    let mut last_opcode = None;
    let mut held = false;
    for command in commands(script) {
        let command = command?;
        last_opcode = Some(command.opcode);
        match command.opcode {
            op::WRITE => {
                let (pairs, rem) = command.operands.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(pmu_seq_script::Error::Malformed);
                }
                for pair in pairs {
                    if PMU_REGISTERS.contains(&pair[0]) {
                        return Err(pmu_seq_script::Error::Operand);
                    }
                }
            }
            op::GATE => {
                if command.operands.len() != 2 {
                    return Err(pmu_seq_script::Error::Malformed);
                }
                let release = command.operands[0] != 0;
                if held != release {
                    return Err(pmu_seq_script::Error::Operand);
                }
                held = !release;
            }
            _ => {}
        }
    }
    if held {
        return Err(pmu_seq_script::Error::Operand);
    }
    if last_opcode != Some(op::END) {
        return Err(pmu_seq_script::Error::Unterminated);
    }
    Ok(())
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

/// Runs `script`. `expired` is asked after every look at the message queue, so a stream of other
/// messages cannot keep this waiting. `command` and `frame` are scratch memory.
///
/// A reply with a nonzero `status` is returned as a success: the script ran to its end, but at
/// least one of its waits timed out. The caller has to check it.
pub fn run(
    registers: &mut impl RegisterIo,
    route: &mut Route<'_>,
    script: &[u32],
    expired: &mut dyn FnMut() -> bool,
    command: &mut [u8; rpc::SIZE],
    frame: &mut [u8; MAX_FRAME],
) -> Result<rpc::Reply, Error> {
    rpc::encode_inline(script, 0, command).map_err(Error::Encode)?;
    validate_script(script).map_err(Error::Encode)?;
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

#[cfg(test)]
#[path = "pmu_script_run_tests.rs"]
mod tests;
