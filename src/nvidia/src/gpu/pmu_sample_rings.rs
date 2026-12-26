//! The PMU's two sample rings: the command that tells the PMU where they are.
//!
//! Original: `_nv052314rm` fills the two ring records of the class constructor, `_nv052316rm`
//! sends them once per PMU start, after the first board-object groups (580.178.04, chip HAL 0x23).
//! Both rings are in the 0x19d0-byte system-memory buffer that PMU Load maps
//! (`pmu_ls_start::Memory::Buffer`).
//!
//! * Ring 0: the PMU's power policies append a 16-byte record after each arbitration. That code runs
//!   once PMGR LOAD has been accepted, and it ends in `exit` when the DMA write fails (PMU image
//!   0x29fa0, 0x2a03c). Without this command the write has no address.
//! * Ring 1: the 64-byte records of the performance monitor (unit 0x11).
//!
//! The RM reads the rings only when a client asks for samples (`_nv052317rm`, `_nv052318rm`). This
//! driver has no such reader and starts neither writer (stock divergence SD-213).
use super::pmu_ls_start::DMA_INDEX_VIRTUAL;
use crate::le::idx;

/// `_nv051858rm` (0x9f57c2).
pub const BUFFER_BYTES: u32 = 0x19d0;
pub const REQUEST_BYTES: usize = 0x40;
const UNIT: u8 = 0x04;
/// (id, offset in the buffer, bytes) of the two rings: `_nv052314rm`.
const RINGS: [(u32, u32, u32); 2] = [(0, 0, 0x780), (1, 0x780, 0x1200)];

/// The request for the buffer mapped at `va` in the PMU's address space: unit 0x04, function 0.
pub fn request(va: u64) -> [u8; REQUEST_BYTES] {
    let mut rpc = [0u8; REQUEST_BYTES];
    rpc[1] = UNIT;
    // The memory descriptor of `_nv052606rm`: address, then size with the transfer index.
    idx::put_u64(&mut rpc, 0x14, va);
    idx::put_u32(&mut rpc, 0x1c, DMA_INDEX_VIRTUAL << 29 | BUFFER_BYTES);
    for (at, (id, offset, bytes)) in [0x20, 0x30].into_iter().zip(RINGS) {
        idx::put_u32(&mut rpc, at, id);
        idx::put_u32(&mut rpc, at + 4, offset);
        idx::put_u32(&mut rpc, at + 8, bytes);
    }
    rpc
}

/// The answer: DMEM address of the two write positions (0: none, `_nv052316rm` then keeps the rings
/// closed).
pub fn write_positions(reply: &[u8; REQUEST_BYTES]) -> u32 {
    idx::u32(reply, 0x10)
}

#[cfg(test)]
#[path = "pmu_sample_rings_tests.rs"]
mod tests;
