//! Tests of Pascal's fault ring against a register file that behaves as the open sources describe:
//! `INFO` clears on writing 1, `GET` holds what is written, the invalidate always acknowledges.
extern crate std;

use super::fault_packet::{AccessType, ClientType, FaultPacket, InstAperture};
use super::gp100_fault_ring::*;
use super::replayable_faults::{
    CoalescedFault, FaultMapResult, FaultPageMapper, ReplayType, ReplayableFaultRing,
};
use super::status::{INVALID_ARGUMENT, INVALID_STATE};
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;
use std::{vec, vec::Vec};

const SIZE: u32 = 0x2a78;
const GET: u32 = 0x2a7c;
const PUT: u32 = 0x2a80;
const INFO: u32 = 0x2a84;
const INTR_SET: u32 = 0x160;
const INTR_CLEAR: u32 = 0x180;
const FAULT_INTR: u32 = 0x200;
/// The size that `hw_fifo_gp106.h` gives for the GP106. A Tesla P100 reads the same.
const ENTRIES: u32 = 0x1200;
const VA: u64 = 0x12_3456_7000;

struct Pascal {
    writes: Vec<(u32, u32)>,
    lo: u32,
    size: u32,
    get: u32,
    put: u32,
    info: u32,
    /// The enable bit cannot be set.
    dead: bool,
    /// The enable bit cannot be cleared.
    stuck: bool,
}

impl Pascal {
    fn new() -> Self {
        Self {
            writes: Vec::new(),
            lo: 0,
            size: ENTRIES,
            get: 0,
            put: 0,
            info: 0,
            dead: false,
            stuck: false,
        }
    }
}

impl RegisterIo for Pascal {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(match offset {
            FAULT_BUFFER_LO => self.lo,
            SIZE => self.size,
            GET => self.get,
            PUT => self.put,
            INFO => self.info,
            0x10_0c80 => 0x0020_8001,
            0x7_0000 => 0,
            _ => panic!("read of {offset:#x}"),
        })
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.writes.push((offset, value));
        match offset {
            FAULT_BUFFER_LO if self.dead => self.lo = value & !LO_ENABLE,
            FAULT_BUFFER_LO if self.stuck => self.lo = value | LO_ENABLE,
            FAULT_BUFFER_LO => self.lo = value,
            GET => self.get = value,
            INFO => self.info &= !value,
            FAULT_BUFFER_HI | INTR_SET | INTR_CLEAR => {}
            0x10_0cb8 | 0x10_0cbc | 0x10_0cec | 0x7_0000 => {}
            _ => panic!("write of {offset:#x}"),
        }
        Ok(())
    }
}

struct Mapper(Vec<CoalescedFault>, FaultMapResult);

impl FaultPageMapper for Mapper {
    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        self.0.push(*fault);
        self.1
    }
}

/// A write fault of a GPC client, in the bits that `clb069.h` defines.
fn packet(inst: u64, va: u64) -> [u32; 8] {
    let w7 = 2 | 0x15 << 8 | 1 << 16 | 3 << 24 | 1 << 31;
    let (inst_hi, va_hi) = ((inst >> 32) as u32, (va >> 32) as u32);
    [inst as u32, inst_hi, va as u32, va_hi, 7, 0, 0, w7]
}

fn running(gpu: &mut Pascal) -> (ReplayableFaultRing, Vec<[u32; 8]>) {
    let mut ring = ReplayableFaultRing::new();
    ring.enable_gp100(gpu, VA, ENTRIES, false).unwrap();
    gpu.writes.clear();
    (ring, vec![[0; 8]; ENTRIES as usize])
}

#[test]
fn enable_writes_the_base_then_the_enable_bit_then_clears_old_flags() {
    let mut gpu = Pascal::new();
    gpu.info = INFO_FAULT_WHILE_DISABLED;
    let mut ring = ReplayableFaultRing::new();
    ring.enable_gp100(&mut gpu, VA, ENTRIES, true).unwrap();
    assert_eq!(
        gpu.writes,
        vec![
            (0x2a74, 0x12),
            (0x2a70, 0x3456_7000),
            (0x2a70, 0x3456_7001),
            (0x2a84, 0x1100_0001),
            (0x160, 0x200),
        ]
    );
    assert_eq!(gpu.info, 0);
    assert!(ring.enabled);
    assert_eq!(ring.max_entries, 4608);

    // Without the interrupt PMC stays untouched.
    let mut gpu = Pascal::new();
    let mut ring = ReplayableFaultRing::new();
    assert_eq!(ring.enable_gp100(&mut gpu, VA, ENTRIES, false), Ok(()));
    assert_eq!(gpu.writes.len(), 4);
}

#[test]
fn enable_skips_entries_of_an_earlier_ring() {
    let mut gpu = Pascal::new();
    gpu.get = 17;
    gpu.put = 40;
    let mut ring = ReplayableFaultRing::new();
    ring.enable_gp100(&mut gpu, VA, ENTRIES, false).unwrap();
    assert_eq!(gpu.writes.last(), Some(&(GET, 40)));
    assert_eq!((ring.cached_get, ring.cached_put), (40, 40));
    let entries = vec![[0; 8]; ENTRIES as usize];
    assert_eq!(ring.has_pending_faults(&mut gpu, &entries), Ok(false));
}

#[test]
fn a_wrong_size_or_address_is_refused_before_any_write() {
    let mut gpu = Pascal::new();
    let mut ring = ReplayableFaultRing::new();
    // The GV100's 512 entries, one too few, one too many, none.
    for entries in [512, ENTRIES - 1, ENTRIES + 1, 0] {
        assert_eq!(
            ring.enable_gp100(&mut gpu, VA, entries, true),
            Err(INVALID_ARGUMENT)
        );
    }
    // Not on a page, beyond 40 bits, a ring that ends beyond them, and a base that reads back like a
    // PRI error.
    for va in [
        VA + 0x20,
        1 << 40,
        (1 << 40) - 0x2_3000,
        0x12_badf_1000,
        0xbad0_0000,
    ] {
        assert_eq!(
            ring.enable_gp100(&mut gpu, va, ENTRIES, true),
            Err(INVALID_ARGUMENT)
        );
    }
    // The size register reads nothing, more than its 14 bits, a PRI error, a lost card.
    for size in [0, 0x4000, 0xbadf_1100, u32::MAX] {
        gpu.size = size;
        assert_eq!(hardware_entries(&mut gpu), Err(INVALID_STATE));
        assert_eq!(
            ring.enable_gp100(&mut gpu, 0, size, true),
            Err(INVALID_STATE)
        );
    }
    assert!(gpu.writes.is_empty());
    assert_eq!(ring, ReplayableFaultRing::new());

    // The last address that fits.
    gpu.size = ENTRIES;
    assert_eq!(
        ring.enable_gp100(&mut gpu, (1 << 40) - 0x2_4000, ENTRIES, false),
        Ok(())
    );
}

#[test]
fn a_ring_that_does_not_come_on_is_turned_off_again() {
    let mut gpu = Pascal::new();
    gpu.dead = true;
    let mut ring = ReplayableFaultRing::new();
    assert_eq!(
        ring.enable_gp100(&mut gpu, VA, ENTRIES, true),
        Err(INVALID_STATE)
    );
    assert!(!ring.enabled);
    assert_eq!(
        gpu.writes[3..],
        [(INTR_CLEAR, FAULT_INTR), (FAULT_BUFFER_LO, 0x3456_7000)]
    );

    // An index beyond the ring is an error too, and the ring does not stay on.
    let mut gpu = Pascal::new();
    gpu.put = ENTRIES;
    assert_eq!(
        ring.enable_gp100(&mut gpu, VA, ENTRIES, true),
        Err(INVALID_STATE)
    );
    assert_eq!(gpu.lo & LO_ENABLE, 0);
    assert!(!ring.off_unconfirmed());

    // When it does stay on, the caller can see that, and nothing starts it again until it is off.
    gpu.stuck = true;
    let start = |ring: &mut ReplayableFaultRing, gpu: &mut Pascal| {
        gpu.writes.clear();
        ring.enable_gp100(gpu, VA, ENTRIES, true)
    };
    assert_eq!(start(&mut ring, &mut gpu), Err(INVALID_STATE));
    assert!(!ring.enabled && ring.off_unconfirmed());
    gpu.put = 0;
    assert_eq!(start(&mut ring, &mut gpu), Err(INVALID_STATE));
    assert!(gpu.writes.is_empty());
    gpu.stuck = false;
    assert_eq!(ring.disable(&mut gpu), Ok(()));
    assert_eq!(gpu.lo, 0x3456_7000);
    assert_eq!(start(&mut ring, &mut gpu), Ok(()));
}

#[test]
fn disable_masks_the_interrupt_first_and_reports_a_ring_that_stays_on() {
    let mut gpu = Pascal::new();
    let (mut ring, _) = running(&mut gpu);
    assert_eq!(ring.disable(&mut gpu), Ok(()));
    assert!(!ring.enabled);
    assert_eq!(gpu.writes, vec![(0x180, 0x200), (0x2a70, 0x3456_7000)]);

    let mut gpu = Pascal::new();
    let (mut ring, _) = running(&mut gpu);
    gpu.stuck = true;
    assert_eq!(ring.disable(&mut gpu), Err(INVALID_STATE));
    assert!(!ring.enabled && ring.off_unconfirmed());
    gpu.stuck = false;
    assert_eq!(ring.disable(&mut gpu), Ok(()));
    assert!(!ring.off_unconfirmed());
}

#[test]
fn a_batch_wraps_and_moves_get_with_one_plain_write() {
    let mut gpu = Pascal::new();
    gpu.get = ENTRIES - 2;
    gpu.put = ENTRIES - 2;
    let (mut ring, mut entries) = running(&mut gpu);
    let last = ENTRIES as usize;
    for (index, slot) in [last - 2, last - 1, 0, 1].into_iter().enumerate() {
        entries[slot] = packet(0x5000, 0x10_0000 + index as u64 * 0x1000);
    }
    gpu.put = 2;
    assert_eq!(ring.has_pending_faults(&mut gpu, &entries), Ok(true));
    let mut batch = [CoalescedFault::empty(); 8];
    let got = ring
        .fetch_and_coalesce(&mut gpu, &mut entries, &mut batch, 64)
        .unwrap();
    assert_eq!((got.raw_fetched, got.coalesced_count), (4, 4));
    assert_eq!(gpu.writes, vec![(GET, 2)]);
    assert_eq!(batch[3].page_va, 0x10_3000);
    assert!(entries.iter().all(|slot| !FaultPacket::is_valid_raw(slot)));
    assert_eq!(ring.has_pending_faults(&mut gpu, &entries), Ok(false));
}

/// `GET` and `PUT` of a Tesla P100 while NVIDIA's driver 580.178.04 served a test of 64 pages. The
/// ring goes on where the last run stopped, `GET` catches up once per batch, and at the end only the
/// enable bit goes away.
#[test]
fn the_ring_follows_the_steps_seen_on_a_tesla_p100() {
    let mut gpu = Pascal::new();
    gpu.get = 0x431;
    gpu.put = 0x431;
    let va = 0x200_0000;
    let mut ring = ReplayableFaultRing::new();
    ring.enable_gp100(&mut gpu, va, ENTRIES, false).unwrap();
    assert_eq!((gpu.lo, gpu.get), (0x200_0001, 0x431));

    let mut entries = vec![[0; 8]; ENTRIES as usize];
    let mut batch = [CoalescedFault::empty(); 65];
    for step in [0x431, 0x504, 0x631, 0x653, 0x6d3].windows(2) {
        for slot in step[0]..step[1] {
            entries[slot as usize] = packet(0x5000, u64::from(slot % 64) << 12);
        }
        gpu.put = step[1];
        gpu.writes.clear();
        let got = ring
            .fetch_and_coalesce(&mut gpu, &mut entries, &mut batch, ENTRIES)
            .unwrap();
        assert_eq!(got.raw_fetched, step[1] - step[0]);
        assert_eq!(gpu.writes, vec![(GET, step[1])]);
    }
    assert_eq!(ring.disable(&mut gpu), Ok(()));
    assert_eq!((gpu.lo, gpu.get, gpu.put), (0x200_0000, 0x6d3, 0x6d3));
}

#[test]
fn a_lost_fault_is_counted_once_and_its_flag_cleared_by_writing_it_back() {
    for flag in [INFO_OVERFLOW, INFO_WRITE_NACK, INFO_FAULT_WHILE_DISABLED] {
        let mut gpu = Pascal::new();
        let (mut ring, entries) = running(&mut gpu);
        // Bits that the header does not define are not written back.
        gpu.info = flag | 1 << 8;
        assert_eq!(ring.has_pending_faults(&mut gpu, &entries), Ok(false));
        assert_eq!(ring.has_pending_faults(&mut gpu, &entries), Ok(false));
        assert_eq!(gpu.writes, vec![(INFO, flag)]);
        assert_eq!(ring.overflow_count, 1);
    }
}

#[test]
fn a_put_beyond_the_ring_or_a_pri_error_is_an_error() {
    let mut gpu = Pascal::new();
    let (mut ring, entries) = running(&mut gpu);
    for put in [ENTRIES, 0xbadf_1100, u32::MAX] {
        gpu.put = put;
        assert_eq!(
            ring.has_pending_faults(&mut gpu, &entries),
            Err(INVALID_STATE)
        );
    }
    gpu.put = 0;
    gpu.info = 0xbadf_1100;
    assert_eq!(
        ring.has_pending_faults(&mut gpu, &entries),
        Err(INVALID_STATE)
    );
    assert!(gpu.writes.is_empty());
}

#[test]
fn a_serviced_batch_replays_for_all_page_directories() {
    let mut gpu = Pascal::new();
    let (mut ring, mut entries) = running(&mut gpu);
    entries[0] = packet(0x5000, 0x7f00_0000_1abc);
    gpu.put = 1;
    // A page directory in video memory: the GV100's request would name it as system memory.
    let pdb_phys = 0x3_4000_0000;
    let mut mapper = Mapper(Vec::new(), FaultMapResult::Mapped { pdb_phys });
    let mut scratch = [CoalescedFault::empty(); 8];
    let done = ring
        .service_batch(&mut gpu, &mut entries, &mut scratch, &mut mapper)
        .unwrap();
    assert_eq!(
        (done.pages_mapped, done.replay_issued),
        (1, ReplayType::Start)
    );
    assert_eq!(mapper.0[0].page_va, 0x7f00_0000_1000);
    assert_eq!(mapper.0[0].access_type, AccessType::Write);
    // ALL_VA, ALL_PDB, REPLAY_START, SYS_MEMBAR, ACK_GLOBALLY, TRIGGER.
    let start = 0x8000_00cb;
    assert_eq!(
        gpu.writes,
        vec![
            (GET, 1),
            (0x10_0cb8, 0),
            (0x10_0cec, 0),
            (0x10_0cbc, start),
            (0x7_0000, 1),
        ]
    );
}

#[test]
fn a_fault_that_cannot_be_served_is_cancelled() {
    let mut gpu = Pascal::new();
    let (mut ring, mut entries) = running(&mut gpu);
    entries[0] = packet(0x5000, 0x1000);
    gpu.put = 1;
    let mut mapper = Mapper(Vec::new(), FaultMapResult::Cancel);
    let mut scratch = [CoalescedFault::empty(); 8];
    let done = ring
        .service_batch(&mut gpu, &mut entries, &mut scratch, &mut mapper)
        .unwrap();
    assert_eq!(
        (done.cancelled, done.replay_issued),
        (1, ReplayType::CancelGlobal)
    );
    assert_eq!(
        done.first_cancelled.map(|fault| fault.inst_ptr),
        Some(0x5000)
    );
    assert!(gpu.writes.contains(&(0x10_0cbc, 0x8000_00e3)));
}

#[test]
fn a_packet_is_decoded_from_the_bits_that_its_class_defines() {
    let mut words = packet(0x3_2000_5000, 0x7f12_3456_7abc);
    words[0] |= 2 << 8;
    words[6] = u32::MAX;
    words[7] |= !0x9f17_7f1f;
    let fault = FaultPacket::decode_b069(&words);
    assert_eq!(fault.inst_aperture, InstAperture::SystemCoherent);
    assert_eq!(fault.inst_ptr, 0x3_2000_5000);
    // `ADDR_LO` has all 32 bits, and no aperture below them.
    assert_eq!(fault.fault_addr, 0x7f12_3456_7abc);
    assert_eq!(
        (fault.fault_type, fault.client_id, fault.gpc_id),
        (2, 0x15, 3)
    );
    // Bit 19 belongs to the GV100's access type only.
    assert_eq!(
        (fault.access_type, fault.is_virtual),
        (AccessType::Write, true)
    );
    assert_eq!(fault.client_type, ClientType::Gpc);
    assert_eq!((fault.engine_id, fault.addr_phys_aperture), (0, 0));
    assert!(fault.valid && !fault.replayable && !fault.replayable_en && !fault.protected_mode);
}
