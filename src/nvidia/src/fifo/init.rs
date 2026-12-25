//! Actual GV100 selected FIFO initialization leaves. Executing these leaves
//! alone does not establish completion of the enclosing engine-state graph.
use crate::gpu::{bar0_poll::is_pri_fault_word, legacy_hal::chip::ChipId, registers::RegisterIo};
use nv_rs_abi::NvStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub channels: u32,
    pub groups: u32,
    pub group_bitmap_words: u32,
    pub group_bitmap_last_word: u32,
}
/// Whole040227 ordinary shared-CHRAM path: both heaps and TSG bitmap use the
/// same selected count. An actual registry override is consumed only on the
/// uncached count calculation; callers must not repeatedly reapply it.
pub fn capacity(reported: u32, registry_override: Option<u32>) -> Result<Capacity, NvStatus> {
    let count = registry_override.map_or(reported, |limit| reported.min(limit));
    if count == 0 {
        return Err(NvStatus(0x40));
    }
    let words = count.checked_add(31).ok_or(NvStatus(0x1f))? / 32;
    Ok(Capacity {
        channels: count,
        groups: count,
        group_bitmap_words: words,
        group_bitmap_last_word: if count & 31 == 0 {
            0
        } else {
            u32::MAX << (count & 31)
        },
    })
}
/// Original027729 reads the actual count, not the separate027830 maximum.
/// Original's diagnostic on zero does not convert it into a default count.
pub fn read_capacity(io: &mut impl RegisterIo, limit: Option<u32>) -> Result<Capacity, NvStatus> {
    capacity(io.read32(0x2008)?, limit)
}
/// Actual same-device GPU+210 PCI-config operation, not a guessed BAR value.
pub trait PciConfig {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
}
/// Selected OBJBIF+318=017752 called by028308 before FIFO interrupt setup.
/// The source maps either config-read failure to status0x52.
pub fn initialize_bif_fifo(
    io: &mut impl RegisterIo,
    config: &mut impl PciConfig,
) -> Result<(), NvStatus> {
    let low = config.read32(0x14).map_err(|_| NvStatus(0x52))?;
    let high = config.read32(0x18).map_err(|_| NvStatus(0x52))?;
    io.write32(0x12d0, (low >> 26) | ((high & 0xff) << 6))
}
/// Actual GV100 GPU210→218031092 accesses PCI config through BAR0's shadow.
/// Unlike a different OS accessor, this selected helper always returns NV_OK
/// after a read; transport failures still stop this implementation truthfully.
pub fn initialize_bif_fifo_shadow(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    let low = io.read32(0x88014)?;
    let high = io.read32(0x88018)?;
    io.write32(0x12d0, (low >> 26) | ((high & 0xff) << 6))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterruptMasks {
    pub fifo: u32,
    pub scheduler: u32,
}
/// Exact027874 policy from the two actual GPU constructor fields. Their
/// physical ownership/provenance is required at the kernel factory boundary.
pub const fn interrupt_masks(gpu_911: bool, gpu_93b: bool) -> InterruptMasks {
    if gpu_911 {
        InterruptMasks {
            fifo: 0x7fff_ffff,
            scheduler: if gpu_93b { 0xc000_0000 } else { 0x8000_0000 },
        }
    } else {
        InterruptMasks {
            fifo: u32::MAX,
            scheduler: 0,
        }
    }
}
///027982: scheduler mask first, pending FIFO interrupt W1C second, enable last.
pub fn initialize_interrupts(
    io: &mut impl RegisterIo,
    masks: InterruptMasks,
) -> Result<(), NvStatus> {
    io.write32(0x2528, masks.scheduler)?;
    io.write32(0x2100, u32::MAX)?;
    io.write32(0x2140, masks.fifo)
}

/// 470 `_nv020647rm` (HAL slot `+0xbb0`): whether an enabled PFIFO MMU-fault
/// interrupt (bit 28) is pending, computed as `(status_0x2100 & enable_0x2140) >> 28 & 1`.
/// Pure value predicate: performs no BAR0 reads and applies no `readable_u32` filter.
///
/// `intr_status` is the value of the `0x2100` read (the original function's second
/// MMIO read); `intr_enable` is the value of the `0x2140` read (the first MMIO read,
/// saved in `r12d` and used as the AND mask). The original MMIO read order is
/// `0x2140` first and `0x2100` second; this pure function performs no MMIO reads.
///
/// [A] Static evidence from NVIDIA 470.256.02 (`nv-kernel.o_binary`, SHA-256
/// `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, extracted
/// from `NVIDIA-Linux-x86_64-470.256.02.run`, SHA-256
/// `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
/// `_nv020647rm` at `0x3cb2c0` (size 74 B, `[0x3cb2c0, 0x3cb30a)`) reads `0x2140`
/// (`0x3cb2cd`), saves it in `r12d` (`0x3cb2e5`), reads `0x2100` (`0x3cb2eb`), and
/// combines them with `and eax,r12d` (`0x3cb2f9`), `shr eax,0x1c` (`0x3cb300`) and
/// `and eax,0x1` (`0x3cb303`), with no `readable_u32` filter. In `_nv003105rm` the
/// slot `+0xbb0` store at `0x898a40` is gated by `1 << chip_bit & 0x1ffb8000`.
/// The `0x1ffb8000` mask bits `{15,16,17,19,20,21,22,23,24,25,26,27,28}` are a
/// Kepler+Maxwell superset: they contain every Kepler mask `0xfb8000` bit plus
/// Maxwell bits 24–28, so this slot implementation is shared by Kepler (inclusive)
/// and some Maxwell parts; this module does not claim GK104 exclusivity.
///
/// [S] Cross-reference: nouveau `drivers/gpu/drm/nouveau/nvkm/engine/fifo/gk104.c:670`
/// reads `0x002100` and `:714` tests `0x10000000` (bit 28) to call
/// `gf100_fifo_intr_mmu_fault`. Nouveau first ANDs `0x2100` with its handler `mask`
/// argument before dispatch, whereas 470 ANDs with the value read from `0x2140`
/// (the FIFO interrupt enable register, matching `fifo/load.rs` `INTERRUPT` /
/// `INTERRUPT_ENABLE` and `initialize_interrupts` above); that is a read-context
/// difference in how the enable/mask value is obtained, not a value conflict.
pub const fn kepler_fifo_mmu_intr_pending(intr_status: u32, intr_enable: u32) -> bool {
    ((intr_status & intr_enable) >> 28) & 1 != 0
}

///027979: exact selected PBDMA interrupt initialization, including write order.
/// Count is the actual KernelFifo+288 result, never runqueue count or constant2.
pub fn initialize_pbdma_interrupts(io: &mut impl RegisterIo, count: u8) -> Result<(), NvStatus> {
    for index in 0..u32::from(count) {
        let base = 0x40000 + index * 0x2000;
        let raw = io.read32(base + 0x13c)?;
        io.write32(base + 0x13c, raw & 0xffff_f7ff)?;
        io.write32(base + 0x108, u32::MAX)?;
        io.write32(base + 0x10c, 0xffff_f7ff)?;
        io.write32(base + 0x148, u32::MAX)?;
        io.write32(base + 0x14c, u32::MAX)?;
    }
    Ok(())
}
/// `NV_PFIFO_CFG0`: bits 7:0 are the chip's PBDMA count (`fifo_cfg0_num_pbdma_v`).
pub const PBDMA_COUNT_REG: u32 = 0x2004;

/// Most PBDMAs [`clear_pending_pbdma_interrupts`] visits. `mmu::engine_discovery`
/// refuses a PBDMA count above 16 (`Error::PbdmaCount`); GV100's 14 is within it.
pub const MAX_PBDMAS: u32 = 16;

/// PBDMA count of a chip for which stock doesn't read [`PBDMA_COUNT_REG`]: `KernelFifo+0x288` is
/// `_nv040334rm`, the constant 2, on GM107 and GM108 [D].
pub const fn fixed_pbdma_count(chip: ChipId) -> Option<u32> {
    match chip {
        ChipId::Gm107 | ChipId::Gm108 => Some(2),
        _ => None,
    }
}

/// A register read returned the bus-loss word `0xffff_ffff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusLost;

/// W1C-clears the pending interrupt bits of the PBDMAs that exist: `INTR_0` (`0x40108`) and
/// `INTR_1` (`0x40148`), stride `0x2000`. Returns the number of PBDMAs visited, or `BusLost`
/// when a read returns `0xffff_ffff` (nothing after that read is accessed).
///
/// The count is `fixed_count` ([`fixed_pbdma_count`]) or `NV_PFIFO_CFG0` (`0x2004`) bits 7:0, as
/// stock's `KernelFifo+0x288` bound (`_nv040335rm` reads the register; `_nv028346rm` and
/// `_nv027909rm` compare the index with the count and only log above it) [D]. A count word that is a PRI error is not a count - its low byte is part of the error code - and a
/// count of 0 names no PBDMA: either way no PBDMA register is addressed, which is what
/// stock's bound does with a count of 0.
///
/// An `INTR_0` that reads as a PRI error ends the walk without a write, and an `INTR_1`
/// that reads as a PRI error is not written back [O]: on a GTX 750 Ti (GM107), PBDMAs 2-13
/// read `0xbad00100` and stock writes only PBDMAs 0 and 1.
///
/// `rd32` and `wr32` access `io`, so callers whose reads borrow it shared and whose writes
/// borrow it exclusively can both use the walk.
pub fn clear_pending_pbdma_interrupts<T: ?Sized>(
    io: &mut T,
    fixed_count: Option<u32>,
    rd32: impl Fn(&T, u32) -> u32,
    wr32: impl Fn(&mut T, u32, u32),
) -> Result<u32, BusLost> {
    let read = |io: &T, offset| match rd32(io, offset) {
        u32::MAX => Err(BusLost),
        word => Ok(word),
    };
    let config = match fixed_count {
        Some(count) => count,
        None => read(io, PBDMA_COUNT_REG)?,
    };
    // Stock masks the count word with 0xff; the low byte of a PRI error is part of the
    // error code, not a count (stock divergence SD-80).
    let count = if is_pri_fault_word(config) {
        0
    } else {
        (config & 0xff).min(MAX_PBDMAS)
    };
    for index in 0..count {
        let base = 0x40000 + index * 0x2000;
        let intr_0 = read(io, base + 0x108)?;
        if is_pri_fault_word(intr_0) {
            return Ok(index);
        }
        if intr_0 != 0 {
            wr32(io, base + 0x108, intr_0);
        }
        let intr_1 = read(io, base + 0x148)?;
        if intr_1 != 0 && !is_pri_fault_word(intr_1) {
            wr32(io, base + 0x148, intr_1);
        }
    }
    Ok(count)
}
/// Selected028308 tail +640/508/518/500/510. The last two are actual no-op
/// bodies; 027667 deliberately overwrites027665's timeout values, as original.
pub fn initialize_timeouts(
    io: &mut impl RegisterIo,
    pbdmas: u8,
    timeout: u32,
    flag_7c7: bool,
) -> Result<(), NvStatus> {
    let raw = io.read32(0x2a04)?;
    io.write32(0x2a04, (raw & 0xc000_0000) | 1_000_000)?;
    let first = if flag_7c7 {
        0x3fff_ffff
    } else {
        match timeout {
            0 => 0xffff,
            1 => 0,
            value => value,
        }
    };
    for index in 0..u32::from(pbdmas) {
        io.write32(0x4012c + index * 0x2000, first)?;
    }
    for index in 0..u32::from(pbdmas) {
        io.write32(0x4012c + index * 0x2000, 1_000_000)?;
    }
    Ok(())
}
#[derive(Clone, Copy)]
pub struct RegisterOverride {
    pub encoded_address: u32,
    pub mask: u32,
    pub value: u32,
}
///030171 selected through FIFO+128: apply only actual owned override table
/// entries in this engine's inclusive register range. This is NOT a FIFO reset.
pub fn apply_register_overrides(
    io: &mut impl RegisterIo,
    entries: &[RegisterOverride],
) -> Result<(), NvStatus> {
    for entry in entries {
        let address = entry.encoded_address & 0x0fff_ffff;
        if (0x2000..=0x3fff).contains(&address) {
            let raw = io.read32(address)?;
            io.write32(address, (raw & !entry.mask) | entry.value)?;
        }
    }
    Ok(())
}
/// Actual engine/runlist stop/wait/re-enable ownership, required by027753.
/// An implementation must execute027770/027803 semantics, not return success
/// because the channel's completion semaphore happened to match.
pub trait Scheduling {
    fn disable_and_wait(&mut self, io: &mut impl RegisterIo) -> Result<(), NvStatus>;
    fn enable(&mut self, io: &mut impl RegisterIo) -> Result<(), NvStatus>;
}
pub fn set_timeslice(
    io: &mut impl RegisterIo,
    scheduling: &mut impl Scheduling,
    enabled: bool,
    count: u32,
) -> Result<(), NvStatus> {
    if count & 0x8000_0000 != 0 || (enabled && count == 0) {
        return Err(NvStatus(0x1f));
    }
    scheduling.disable_and_wait(io)?;
    io.write32(0x2a0c, count | if enabled { 0x8000_0000 } else { 0 })?;
    scheduling.enable(io)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{cell::RefCell, rc::Rc, vec::Vec};
    struct InitCase {
        kind: u32,
        args: &'static [u32],
        status: u32,
        ops: &'static [(u32, u32, u32)],
    }
    type CapacityCase = (u32, Option<u32>, u32, u32, u32, u32);
    include!("init_vectors.rs");
    struct Io {
        raw: u32,
        high: Option<u32>,
        events: Rc<RefCell<Vec<(u32, u32, u32)>>>,
        fail: Option<usize>,
    }
    impl RegisterIo for Io {
        fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
            if self.fail == Some(self.events.borrow().len()) {
                return Err(NvStatus(0x65));
            }
            let value = if address == 0x88018 {
                self.high.unwrap_or(self.raw)
            } else {
                self.raw
            };
            self.events.borrow_mut().push((0, address, value));
            Ok(value)
        }
        fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail == Some(self.events.borrow().len()) {
                return Err(NvStatus(0x65));
            }
            self.events.borrow_mut().push((1, address, value));
            Ok(())
        }
    }
    struct S {
        events: Rc<RefCell<Vec<(u32, u32, u32)>>>,
        pre: u32,
        post: u32,
    }
    impl Scheduling for S {
        fn disable_and_wait(&mut self, _io: &mut impl RegisterIo) -> Result<(), NvStatus> {
            self.events.borrow_mut().push((2, 0, self.pre));
            if self.pre == 0 {
                Ok(())
            } else {
                Err(NvStatus(self.pre))
            }
        }
        fn enable(&mut self, _io: &mut impl RegisterIo) -> Result<(), NvStatus> {
            self.events.borrow_mut().push((3, 0, self.post));
            if self.post == 0 {
                Ok(())
            } else {
                Err(NvStatus(self.post))
            }
        }
    }
    struct Config {
        events: Rc<RefCell<Vec<(u32, u32, u32)>>>,
        low: u32,
        high: u32,
        fail: u32,
    }
    impl PciConfig for Config {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            let status = if offset == self.fail { 0x31 } else { 0 };
            self.events.borrow_mut().push((4, offset, status));
            if status != 0 {
                Err(NvStatus(status))
            } else {
                Ok(if offset == 0x14 { self.low } else { self.high })
            }
        }
    }
    #[test]
    fn original_selected_mmio_bodies_and_order_match() {
        for case in INIT_CASES {
            let events = Rc::new(RefCell::new(Vec::new()));
            let a = case.args;
            let mut io = Io {
                raw: match case.kind {
                    1 | 2 => a[1],
                    6 => a[0],
                    _ => 0xa5a5a5a5,
                },
                events: events.clone(),
                high: if case.kind == 6 { Some(a[1]) } else { None },
                fail: None,
            };
            let result = match case.kind {
                0 => initialize_interrupts(&mut io, interrupt_masks(a[0] != 0, a[1] != 0)),
                1 => initialize_pbdma_interrupts(&mut io, a[0] as u8),
                2 => initialize_timeouts(&mut io, a[0] as u8, a[2], a[3] != 0),
                3 => {
                    let entries: Vec<_> = a
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|w| RegisterOverride {
                            encoded_address: w[0],
                            mask: w[1],
                            value: w[2],
                        })
                        .collect();
                    apply_register_overrides(&mut io, &entries)
                }
                4 => set_timeslice(
                    &mut io,
                    &mut S {
                        events: events.clone(),
                        pre: a[2],
                        post: a[3],
                    },
                    a[0] != 0,
                    a[1],
                ),
                5 => initialize_bif_fifo(
                    &mut io,
                    &mut Config {
                        events: events.clone(),
                        low: a[0],
                        high: a[1],
                        fail: a[2],
                    },
                ),
                6 => initialize_bif_fifo_shadow(&mut io),
                _ => panic!("unknown original case"),
            };
            assert_eq!(result.err().map_or(0, |e| e.0), case.status);
            assert_eq!(&*events.borrow(), case.ops, "kind{} args{:?}", case.kind, a);
        }
    }
    #[test]
    fn whole_original_chid_tsg_manager_capacity_and_tail_match() {
        for &(reported, limit, status, count, words, tail) in CAPACITY_CASES {
            let result = capacity(reported, limit);
            assert_eq!(result.err().map_or(0, |e| e.0), status);
            if let Ok(c) = result {
                assert_eq!(
                    (
                        c.channels,
                        c.groups,
                        c.group_bitmap_words,
                        c.group_bitmap_last_word
                    ),
                    (count, count, words, tail)
                );
            }
        }
        assert_eq!(capacity(u32::MAX, None), Err(NvStatus(0x1f)));
    }
    /// Register file of a chip whose `0x2004` names `present` PBDMAs: their interrupt
    /// words hold `pending`, and PBDMAs at or above the count read as the PRI error a
    /// GTX 750 Ti returns for PBDMAs 2-13.
    struct Pbdmas {
        config: u32,
        pending: u32,
        intr_1: Option<u32>,
        lost_at: Option<usize>,
        reads: Vec<u32>,
        writes: Vec<(u32, u32)>,
    }
    impl Pbdmas {
        fn new(present: u32, pending: u32) -> Self {
            Self {
                config: present,
                pending,
                intr_1: None,
                lost_at: None,
                reads: Vec::new(),
                writes: Vec::new(),
            }
        }
        fn run(&mut self) -> Result<u32, BusLost> {
            let cell = RefCell::new(&mut *self);
            clear_pending_pbdma_interrupts(
                &mut (),
                None,
                |_, offset| {
                    let mut regs = cell.borrow_mut();
                    regs.reads.push(offset);
                    if regs.lost_at == Some(regs.reads.len() - 1) {
                        return u32::MAX;
                    }
                    if offset == PBDMA_COUNT_REG {
                        regs.config
                    } else if offset & 0x1fff == 0x148 {
                        regs.intr_1.unwrap_or(regs.pending)
                    } else if (offset - 0x40000) / 0x2000 >= (regs.config & 0xff) {
                        0xbad0_0100
                    } else {
                        regs.pending
                    }
                },
                |_, offset, value| cell.borrow_mut().writes.push((offset, value)),
            )
        }
    }

    #[test]
    fn pending_pbdma_clear_addresses_only_the_pbdmas_stock_addresses() {
        let mut rows = 0;
        for &(op, count, index, ops) in PBDMA_ACCESS_CASES {
            let intr_0 = 0x40108 + index * 0x2000;
            let mut regs = Pbdmas::new(count, 0x0100_0000);
            assert_eq!(regs.run(), Ok(count.min(MAX_PBDMAS)));
            match op {
                0 => {
                    let stock = ops.iter().any(|&(kind, reg, _)| kind == 1 && reg == intr_0);
                    let ours = regs.writes.iter().any(|&(reg, _)| reg == intr_0);
                    assert_eq!(ours, stock, "write: count {count} index {index}");
                }
                1 => {
                    let stock = ops.iter().any(|&(kind, reg, _)| kind == 0 && reg == intr_0);
                    let ours = regs.reads.contains(&intr_0);
                    assert_eq!(ours, stock, "read: count {count} index {index}");
                }
                _ => panic!("unknown accessor case"),
            }
            rows += 1;
        }
        assert_eq!(rows, 70);
    }

    #[test]
    fn gtx_750_ti_pbdma_words_clear_only_pbdma_0_and_1() {
        // Archived nvidia_rs trace: PBDMA 0 INTR_0 = 0x01000000, PBDMA 1 = 0, PBDMAs 2-13
        // = 0xbad00100, which the fixed 14-unit loop wrote back 24 times per call.
        let reads = RefCell::new(Vec::new());
        let writes = RefCell::new(Vec::new());
        let result = clear_pending_pbdma_interrupts(
            &mut (),
            None,
            |_, offset| {
                reads.borrow_mut().push(offset);
                match offset {
                    PBDMA_COUNT_REG => 2,
                    0x40108 => 0x0100_0000,
                    0x44000.. => 0xbad0_0100,
                    _ => 0,
                }
            },
            |_, offset, value| writes.borrow_mut().push((offset, value)),
        );
        assert_eq!(result, Ok(2));
        assert_eq!(
            *reads.borrow(),
            [0x2004, 0x40108, 0x40148, 0x42108, 0x42148]
        );
        assert_eq!(*writes.borrow(), [(0x40108, 0x0100_0000)]);
    }

    #[test]
    fn a_pri_error_intr_0_ends_the_walk_without_a_write() {
        let mut regs = Pbdmas::new(14, 0x40);
        regs.intr_1 = Some(0);
        // PBDMA 1's INTR_0 reads as a PRI error: PBDMA 0 is cleared, nothing is read after.
        let result = {
            let cell = RefCell::new(&mut regs);
            clear_pending_pbdma_interrupts(
                &mut (),
                None,
                |_, offset| {
                    let mut regs = cell.borrow_mut();
                    regs.reads.push(offset);
                    match offset {
                        PBDMA_COUNT_REG => 14,
                        0x42108 => 0xbad0_0100,
                        _ if offset & 0x1fff == 0x148 => 0,
                        _ => 0x40,
                    }
                },
                |_, offset, value| cell.borrow_mut().writes.push((offset, value)),
            )
        };
        assert_eq!(result, Ok(1));
        assert_eq!(regs.reads, [0x2004, 0x40108, 0x40148, 0x42108]);
        assert_eq!(regs.writes, [(0x40108, 0x40)]);
    }

    #[test]
    fn gv100_pbdma_clear_is_the_fourteen_unit_walk() {
        let mut regs = Pbdmas::new(14, 0x20);
        assert_eq!(regs.run(), Ok(14));
        let expected: Vec<(u32, u32)> = (0..14)
            .flat_map(|p| [(0x40108 + p * 0x2000, 0x20), (0x40148 + p * 0x2000, 0x20)])
            .collect();
        assert_eq!(regs.writes, expected);
        assert_eq!(regs.reads.len(), 29);
    }

    #[test]
    fn pri_error_intr_1_is_not_written_back() {
        let mut regs = Pbdmas::new(2, 0x40);
        regs.intr_1 = Some(0xbadf_1100);
        assert_eq!(regs.run(), Ok(2));
        assert_eq!(regs.writes, [(0x40108, 0x40), (0x42108, 0x40)]);
    }

    #[test]
    fn a_pri_error_or_zero_count_addresses_no_pbdma() {
        for config in [0, 0xbadf_1100, 0xbadf_ffff] {
            let mut regs = Pbdmas::new(0, 0x40);
            regs.config = config;
            assert_eq!(regs.run(), Ok(0), "config {config:#010x}");
            assert_eq!(regs.reads, [PBDMA_COUNT_REG], "config {config:#010x}");
            assert!(regs.writes.is_empty(), "config {config:#010x}");
        }
    }

    #[test]
    fn a_chip_with_a_fixed_count_does_not_read_the_count_register() {
        assert_eq!(fixed_pbdma_count(ChipId::Gm107), Some(2));
        assert_eq!(fixed_pbdma_count(ChipId::Gm108), Some(2));
        assert_eq!(fixed_pbdma_count(ChipId::Gm200), None);
        assert_eq!(fixed_pbdma_count(ChipId::Gp102), None);
        let reads = RefCell::new(Vec::new());
        let result = clear_pending_pbdma_interrupts(
            &mut (),
            fixed_pbdma_count(ChipId::Gm107),
            |_, offset| {
                reads.borrow_mut().push(offset);
                0
            },
            |_, _, _| {},
        );
        assert_eq!(result, Ok(2));
        assert_eq!(reads.into_inner(), [0x40108, 0x40148, 0x42108, 0x42148]);
    }

    #[test]
    fn a_count_above_the_pbdma_window_is_capped() {
        let mut regs = Pbdmas::new(32, 0x1);
        assert_eq!(regs.run(), Ok(MAX_PBDMAS));
    }

    #[test]
    fn bus_loss_on_the_count_read_accesses_no_pbdma() {
        let mut regs = Pbdmas::new(2, 0x40);
        regs.lost_at = Some(0);
        assert_eq!(regs.run(), Err(BusLost));
        assert_eq!(regs.reads, [PBDMA_COUNT_REG]);
        assert!(regs.writes.is_empty());
    }

    #[test]
    fn bus_loss_stops_the_walk_at_the_failed_read() {
        for lost in 0..5 {
            let mut regs = Pbdmas::new(2, 0x40);
            regs.lost_at = Some(lost);
            assert_eq!(regs.run(), Err(BusLost));
            assert_eq!(regs.reads.len(), lost + 1);
            assert!(regs
                .writes
                .iter()
                .all(|&(reg, _)| regs.reads[..lost].contains(&reg)));
        }
    }
    #[test]
    fn every_failed_register_access_stops_without_following_writes() {
        for fail in 0..18 {
            let events = Rc::new(RefCell::new(Vec::new()));
            let mut io = Io {
                raw: u32::MAX,
                high: None,
                events: events.clone(),
                fail: Some(fail),
            };
            let result = initialize_pbdma_interrupts(&mut io, 3);
            assert_eq!(result, Err(NvStatus(0x65)));
            assert_eq!(events.borrow().len(), fail);
        }
    }
    #[test]
    fn kepler_fifo_mmu_intr_pending_vectors() {
        let vectors = [
            (0x1000_0000, 0x1000_0000, true),
            (0x1000_0000, 0x0000_0000, false),
            (0x0000_0000, 0x1000_0000, false),
            (0x9000_0000, 0x5000_0000, true),
            (0xe000_0000, 0xf000_0000, false),
            (0x0fff_ffff, 0xffff_ffff, false),
            (0xdead_beef, 0x1234_5678, true),
            (0xffff_ffff, 0xffff_ffff, true),
            (0xbad0_0000, 0xffff_ffff, true),
        ];
        for (intr_status, intr_enable, expected) in vectors {
            assert_eq!(
                kepler_fifo_mmu_intr_pending(intr_status, intr_enable),
                expected
            );
        }
    }
    #[test]
    fn kepler_fifo_mmu_intr_registers_match_fifo_load_constants() {
        use crate::fifo::load::{INTERRUPT, INTERRUPT_ENABLE};
        assert_eq!((INTERRUPT, INTERRUPT_ENABLE), (0x2100, 0x2140));
    }
}
