//! Errors of the shader processors (SM) of a GV100 or a GP10x, on their way from the interrupt that
//! clears the registers to the recovery that stops the context.
use super::{bar0_poll::is_pri_fault_word as bad, registers::RegisterIo};
use core::array::from_fn;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// `NV83DE_SM_ERROR_STATE_REGISTERS`, 48 bytes: global ESR, warp ESR, PC, the report masks of both
/// ESRs, 0, address (2 words), PC (2 words), and the two CGA words, which are 0 on these chips.
pub type SmErrorWords = [u32; 12];

/// More than the 84 SMs of a full GV100.
const SLOTS: usize = 96;
const TRIES: usize = 3;
/// Owner of a slot that one side works on. No instance block has this page number.
const BUSY: u32 = u32::MAX;
/// What the start of a channel adds to the clock of the table; a capture adds 1. More captures
/// than this between two starts carry over, which only keeps two captures of one SM apart.
const START: u64 = 1 << 24;

/// The error of one SM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmError {
    /// [`SmErrors::stamp`] of the capture whose warp error this is.
    pub stamp: u64,
    /// The stamp of the capture whose report masks these are.
    masks: u64,
    pub sm: u32,
    pub words: SmErrorWords,
}

impl SmError {
    /// One capture.
    pub const fn new(stamp: u64, sm: u32, words: SmErrorWords) -> Self {
        Self {
            stamp,
            masks: stamp,
            sm,
            words,
        }
    }
}

/// Adds another capture of the same SM as stock does (`_nv056697rm`): the global ESR collects its
/// bits, the report masks are the last ones, and the first warp error stays. First and last by
/// stamp: stock has one record for all channels of a group and writes it in the interrupt, but
/// here the recovery finds the captures channel by channel (stock divergence SD-169).
pub fn merge(kept: &mut SmError, new: &SmError) {
    let (first, last) = if new.stamp < kept.stamp {
        (*new, *kept)
    } else {
        (*kept, *new)
    };
    let newest = if new.masks < kept.masks { *kept } else { *new };
    *kept = if first.words[1] & 0xffff == 0 {
        last
    } else {
        first
    };
    kept.words[0] = first.words[0] | last.words[0];
    kept.masks = newest.masks;
    (kept.words[3], kept.words[4]) = (newest.words[3], newest.words[4]);
}

/// Reads the registers of one SM as stock does: `_nv032533rm` for SM `sm` of a GV100 TPC and
/// `_nv032531rm` for the one SM of a GP10x TPC. `None` when the SM number or both ESRs cannot be
/// read, before or after the other registers: the bus then gives all ones or a fault word
/// (`0xbad.....`), and a GPU that is lost in between must leave no words of ones.
/// Another word that a fault made unreadable stays as it was read, as in stock.
pub(super) fn read(
    io: &mut impl RegisterIo,
    tpc: u32,
    sm: Option<u32>,
) -> Option<(u32, SmErrorWords)> {
    let mut reg = |at: u32| io.read32(tpc + at).unwrap_or(u32::MAX);
    let id_at = if sm.is_some() { 0x608 } else { 0x698 };
    let id = reg(id_at);
    if bad(id) {
        return None;
    }
    let id = id & 0xffff;
    // Offsets of the global and warp ESR, their report masks, the address and the PC.
    let (index, at) = match sm {
        Some(sm) => (
            id * 2 + sm,
            [0x734, 0x730, 0x72c, 0x728, 0x720, 0x724, 0x738, 0x73c].map(|at| at + sm * 0x80),
        ),
        None => (id, [0x650, 0x648, 0x64c, 0x644, 0x63c, 0x640, 0x654, 0]),
    };
    let [global, mut warp] =
        [at[0], at[1]].map(|at| Some(reg(at)).filter(|&v| !bad(v)).unwrap_or(0));
    if (global, warp) == (0, 0) {
        return None;
    }
    let mut words = [0; 12];
    (words[0], words[3], words[4]) = (global, reg(at[2]), reg(at[3]));
    // On a GP10x bit 24 says that the address is valid (`_nv032701rm`, `_nv032658rm`).
    let valid = warp & 1 << 24 != 0;
    if sm.is_none() && valid {
        warp &= !(7 << 25);
    }
    if sm.is_some() || valid {
        (words[6], words[7]) = (reg(at[4]), reg(at[5]));
    }
    let pc = reg(at[6]);
    (words[1], words[2], words[8]) = (warp, pc, pc);
    if sm.is_some() {
        words[9] = reg(at[7]);
    }
    if bad(reg(id_at)) {
        return None;
    }
    Some((index, words))
}

struct Slot {
    /// `NV_PGRAPH_PRI_FECS_CURRENT_CTX` bits 27:0 (instance block >> 12) of the context; 0 = free.
    owner: AtomicU32,
    stamp: AtomicU64,
    masks: AtomicU64,
    sm: AtomicU32,
    words: [AtomicU32; 12],
}

impl Slot {
    /// For the side that has the slot `BUSY`.
    fn error(&self) -> SmError {
        SmError {
            stamp: self.stamp.load(Ordering::Relaxed),
            masks: self.masks.load(Ordering::Relaxed),
            sm: self.sm.load(Ordering::Relaxed),
            words: from_fn(|i| self.words[i].load(Ordering::Relaxed)),
        }
    }
}

/// The SM errors of one GPU whose context is not stopped yet. The interrupt thread adds, and so does
/// a recovery that clears the engine. The recovery takes. Neither side waits: without a free slot the oldest error is dropped.
pub struct SmErrors {
    slots: [Slot; SLOTS],
    /// Goes up with each capture and each start of a channel, and never back.
    clock: AtomicU64,
    /// An error was dropped since the last `clear`.
    dropped: AtomicBool,
}

impl SmErrors {
    pub const fn new() -> Self {
        Self {
            slots: [const {
                Slot {
                    owner: AtomicU32::new(0),
                    stamp: AtomicU64::new(0),
                    masks: AtomicU64::new(0),
                    sm: AtomicU32::new(0),
                    words: [const { AtomicU32::new(0) }; 12],
                }
            }; SLOTS],
            clock: AtomicU64::new(0),
            dropped: AtomicBool::new(false),
        }
    }

    /// The time of a capture. The interrupt takes it before it reads which context runs.
    ///
    /// The interrupt holds no lock, so the channel of that context can be freed, and its instance
    /// block given to a new channel, before the error is in the table. The stamp tells the two
    /// apart. All changes of the clock are read-modify-writes, so they have one order:
    /// - The stamp comes after the `start` of the new channel: it reads the clock from there or
    ///   later, and Acquire here with Release there puts the read of the context after `start`. The
    ///   old channel was off the hardware before that, so the context is the new one.
    /// - It comes before: it is lower than the value that `start` returned, and `take` drops the
    ///   error, whenever it gets into the table. The slot hands the stamp over with its owner.
    pub fn stamp(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Acquire)
    }

    /// A new channel gets this instance block, and the last one is off the hardware. Forgets what
    /// is left of the last one. The new channel gives the returned value to `take`.
    pub fn start(&self, instance: u64) -> u64 {
        let since = self.clock.fetch_add(START, Ordering::AcqRel) + START;
        self.forget(instance);
        since
    }

    /// `sm` for the first error since `clear` that is dropped: for one log line.
    fn dropped(&self, sm: u32) -> Option<u32> {
        (!self.dropped.swap(true, Ordering::Relaxed)).then_some(sm)
    }

    /// Returns the SM of an error that is dropped for want of a free slot, if it is the first since
    /// `clear`.
    #[must_use]
    pub fn add(&self, instance: u64, error: &SmError) -> Option<u32> {
        self.add_with(instance, error, &|| {})
    }

    /// [`Self::add`]. A test does the work of the other side in `between`, which runs after each
    /// choice of a used slot and before its claim.
    fn add_with(&self, instance: u64, error: &SmError, between: &dyn Fn()) -> Option<u32> {
        let owner = (instance >> 12) as u32;
        let claim = |slot: &&Slot, from: u32| {
            slot.owner
                .compare_exchange(from, BUSY, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        };
        // Without a `start` between the stamps, both errors are of the same channel.
        let same = |slot: &Slot| {
            slot.sm.load(Ordering::Relaxed) == error.sm
                && slot.stamp.load(Ordering::Relaxed) / START == error.stamp / START
        };
        // A recovery can free a slot between the choice and the claim, and it can add errors
        // too (it clears the engine). So the slot can have a new error of the same owner: only
        // what it holds after the claim counts, and a wrong one goes back as it is.
        let claim_if = |slot: &Slot, owner: u32, right: &dyn Fn(&Slot) -> bool| {
            between();
            if !claim(&slot, owner) {
                return false;
            }
            if !right(slot) {
                slot.owner.store(owner, Ordering::Release);
                return false;
            }
            true
        };
        let slots = || self.slots.iter();
        let mut kept = *error;
        let mut lost = None;
        let mut used = slots().filter(|slot| slot.owner.load(Ordering::Acquire) == owner);
        let slot = if let Some(slot) = used.find(|slot| same(slot) && claim_if(slot, owner, &same))
        {
            kept = slot.error();
            merge(&mut kept, error);
            slot
        } else {
            // In a full table the oldest error makes room: a channel that is gone can leave one.
            let mut oldest = || {
                let stamp = |slot: &Slot| slot.stamp.load(Ordering::Relaxed);
                let (age, slot, owner) = slots()
                    .map(|slot| (slot, slot.owner.load(Ordering::Acquire)))
                    .filter(|&(_, owner)| owner != 0 && owner != BUSY)
                    .map(|(slot, owner)| (stamp(slot), slot, owner))
                    .min_by_key(|&(age, ..)| age)?;
                claim_if(slot, owner, &|slot| stamp(slot) == age).then(|| {
                    lost = self.dropped(slot.sm.load(Ordering::Relaxed));
                    slot
                })
            };
            // The recovery can take that slot first. Then it soon is free.
            let mut room = || slots().find(|slot| claim(slot, 0)).or_else(&mut oldest);
            match (0..TRIES).find_map(|_| room()) {
                Some(slot) => slot,
                None => return self.dropped(error.sm),
            }
        };
        slot.stamp.store(kept.stamp, Ordering::Relaxed);
        slot.masks.store(kept.masks, Ordering::Relaxed);
        slot.sm.store(kept.sm, Ordering::Relaxed);
        for (to, word) in slot.words.iter().zip(kept.words) {
            to.store(word, Ordering::Relaxed);
        }
        slot.owner.store(owner, Ordering::Release);
        lost
    }

    /// Hands out the errors of the channel that has this instance block since `start` returned
    /// `since`, and frees the slots of the block. `each` returns false when it cannot keep the
    /// error. Returns the SM of that error if it is the first since `clear` that is dropped.
    #[must_use]
    pub fn take(
        &self,
        instance: u64,
        since: u64,
        each: &mut dyn FnMut(SmError) -> bool,
    ) -> Option<u32> {
        let mut first = None;
        let owner = (instance >> 12) as u32;
        for slot in &self.slots {
            if owner == 0
                || slot
                    .owner
                    .compare_exchange(owner, BUSY, Ordering::Acquire, Ordering::Relaxed)
                    .is_err()
            {
                continue;
            }
            let error = slot.error();
            slot.owner.store(0, Ordering::Release);
            if error.stamp >= since && !each(error) {
                first = first.or(self.dropped(error.sm));
            }
        }
        first
    }

    /// Forgets the errors of this instance block.
    pub fn forget(&self, instance: u64) {
        let _ = self.take(instance, u64::MAX, &mut |_| true);
    }

    /// Forgets all errors. The interrupt must be off.
    pub fn clear(&self) {
        for slot in &self.slots {
            slot.owner.store(0, Ordering::Release);
        }
        self.dropped.store(false, Ordering::Relaxed);
    }
}

impl Default for SmErrors {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::gv100_irq_service::clear_pgraph_exceptions;
    use nv_rs_abi::NvStatus;
    use std::{
        cell::Cell,
        collections::{BTreeMap, BTreeSet},
        vec::Vec,
    };

    /// A broadcast write clears the SM registers of all TPCs.
    struct Gpu(BTreeMap<u32, u32>, SmErrors);
    impl RegisterIo for Gpu {
        fn read32(&mut self, at: u32) -> Result<u32, NvStatus> {
            Ok(self.0.get(&at).copied().unwrap_or(0))
        }
        fn write32(&mut self, at: u32, _: u32) -> Result<(), NvStatus> {
            if (0x41_9e00..0x41_a000).contains(&at) {
                self.0.retain(|at, _| *at < 0x50_0000);
            }
            Ok(())
        }
        fn sm_error_stamp(&mut self) -> u64 {
            self.1.stamp()
        }
        fn sm_error(&mut self, instance: u64, error: &SmError) {
            assert_eq!(self.1.add(instance, error), None);
        }
    }

    const A: u64 = 0x12_3000;
    const B: u64 = 0x45_6000;
    const GV100: u32 = 0x1400_00a1;
    const GP102: u32 = 0x1320_00a1;

    impl Gpu {
        /// The interrupt for an exception of the context `instance` in TPC `tpc` of GPC 1, whose
        /// registers are `regs` ("offset=value", hexadecimal).
        fn fault(&mut self, boot: u32, instance: u64, tpc: u32, regs: &str) {
            self.raise(boot, instance, tpc, regs);
            clear_pgraph_exceptions(self, false).unwrap();
        }
        /// The same, before the interrupt runs.
        fn raise(&mut self, boot: u32, instance: u64, tpc: u32, regs: &str) {
            let base = 0x50_c000 + tpc * 0x800;
            let context = 1 << 31 | (instance >> 12) as u32;
            self.0 = [
                (0, boot),
                (0x40_0108, 1 << 24),
                (0x40_0118, 2),
                (0x40_9b00, context),
            ]
            .into();
            self.0.insert(0x50_8000 + 0x2c90, 1 << (16 + tpc));
            self.0.insert(base + 0x508, 2);
            for reg in regs.split_whitespace() {
                let (at, value) = reg.split_once('=').unwrap();
                let [at, value] = [at, value].map(|hex| u32::from_str_radix(hex, 16).unwrap());
                self.0.insert(base + at, value);
            }
        }
        fn errors(&self, instance: u64) -> Vec<(u32, SmErrorWords)> {
            let mut errors = Vec::new();
            let lost = self.1.take(instance, 0, &mut |error| {
                errors.push((error.sm, error.words));
                true
            });
            assert_eq!(lost, None);
            errors
        }
    }

    // Registers and words of an offline run of stock 580.178.04: its capture code (`_nv032533rm`,
    // `_nv032531rm`) read these registers, and its reply code (`_nv056696rm`) gave these words.
    #[test]
    fn the_interrupt_keeps_the_sm_errors_as_stock_does() {
        let mut gpu = Gpu(BTreeMap::new(), SmErrors::new());
        let sm6 = "608=3 730=e 734=4 728=11 72c=22 738=1000 73c=1 720=dead0000 724=7f ";
        let sm7 = "7b0=100000f 7b4=10 7a8=33 7ac=44 7b8=2008 7bc=2 7a0=12345679 7a4=5";
        gpu.fault(GV100, A, 2, &[sm6, sm7].concat());
        // A second error of SM 6 before the recovery: the first warp error stays.
        gpu.fault(
            GV100,
            A,
            2,
            "608=3 730=10 734=1 728=55 72c=22 738=9999 73c=1 720=1 724=7f",
        );
        let sm6 = [
            5,
            0xe,
            0x1000,
            0x22,
            0x55,
            0,
            0xdead_0000,
            0x7f,
            0x1000,
            1,
            0,
            0,
        ];
        let sm7 = [
            0x10,
            0x0100_000f,
            0x2008,
            0x44,
            0x33,
            0,
            0x1234_5679,
            5,
            0x2008,
            2,
            0,
            0,
        ];
        assert_eq!(gpu.errors(A), [(6, sm6), (7, sm7)]);
        assert_eq!(gpu.errors(A), []);

        let sm7 = "698=7 648=f00000e 650=4 644=11 64c=22 654=1000 63c=dead0000 640=7f";
        gpu.fault(GP102, A, 2, sm7);
        // Another context, and no valid address (bit 24).
        let sm8 = "698=8 648=e00000f 650=10 644=33 64c=44 654=2008 63c=12345679 640=5";
        gpu.fault(GP102, B, 3, sm8);
        let sm8 = [
            0x10,
            0x0e00_000f,
            0x2008,
            0x44,
            0x33,
            0,
            0,
            0,
            0x2008,
            0,
            0,
            0,
        ];
        assert_eq!(gpu.errors(B), [(8, sm8)]);
        let sm7 = [
            4,
            0x0100_000e,
            0x1000,
            0x22,
            0x11,
            0,
            0xdead_0000,
            0x7f,
            0x1000,
            0,
            0,
            0,
        ];
        assert_eq!(gpu.errors(A), [(7, sm7)]);

        // Failed reads, an SM without a fatal error, a GP100 and a GM107.
        for (boot, regs) in [
            (GP102, "698=badf1300 648=100000e 650=4"),
            (GP102, "698=7 648=badf1300 650=badf1300"),
            (GV100, "608=badf1300 730=e 734=4"),
            (GV100, "608=3 730=badf1300 734=ffffffff"),
            (GV100, "608=3 734=10"),
            (0x1300_00a1, "608=3 698=3 730=e 734=4 648=e 650=4"),
            (0x1170_00a2, "608=3 698=3 730=e 734=4 648=e 650=4"),
        ] {
            gpu.fault(boot, A, 2, regs);
            assert_eq!(gpu.errors(A), [], "{boot:#x} {regs}");
        }
        // More errors than slots: the last ones stay, and only the first loss is told. `clear`
        // forgets the errors and tells the next loss again.
        let overflow = |gpu: &Gpu| -> Vec<u32> {
            let all = 3..SLOTS as u32 + 7;
            all.filter_map(|sm| gpu.1.add(A, &error(gpu.1.stamp(), sm, 1)))
                .collect()
        };
        assert_eq!(overflow(&gpu), [3]);
        let kept: BTreeSet<_> = gpu.errors(A).iter().map(|error| error.0).collect();
        assert_eq!(kept, (7..SLOTS as u32 + 7).collect());
        assert_eq!(overflow(&gpu), []);
        // They are of a channel that is gone. The slot that the recovery works on is not touched.
        gpu.1.slots[4].stamp.store(0, Ordering::Relaxed);
        gpu.1.slots[4].owner.store(BUSY, Ordering::Relaxed);
        let add = |sm| gpu.1.add(B, &error(gpu.1.stamp(), sm, 1));
        assert_eq!(add(7), None);
        assert_eq!(gpu.1.slots[4].owner.load(Ordering::Relaxed), BUSY);
        assert_eq!(gpu.errors(B).len(), 1);
        // A free slot is no loss: the next one is told. Without any slot, the new error is lost.
        gpu.1.dropped.store(false, Ordering::Relaxed);
        assert_eq!(add(8), None);
        for slot in &gpu.1.slots {
            slot.owner.store(BUSY, Ordering::Relaxed);
        }
        assert_eq!((add(9), add(10)), (Some(9), None));
        gpu.1.clear();
        assert_eq!(gpu.errors(A), []);
        assert_eq!(overflow(&gpu), [3]);
    }

    /// What a recovery and a second capture can do between the choice of a slot and its claim.
    #[test]
    fn a_slot_that_changes_before_its_claim_is_not_used() {
        fn once<'a>(work: &'a dyn Fn()) -> impl Fn() + 'a {
            let done = Cell::new(false);
            move || {
                if !done.replace(true) {
                    work();
                }
            }
        }
        let left = |errors: &SmErrors, instance| {
            let mut left = Vec::new();
            let lost = errors.take(instance, 0, &mut |error| {
                left.push((error.sm, error.words[1]));
                true
            });
            assert_eq!(lost, None);
            left
        };

        // The slot of SM 6 gets an error of SM 7: the error of SM 6 does not go into it.
        let errors = SmErrors::new();
        assert_eq!(errors.add(A, &error(errors.stamp(), 6, 1)), None);
        let reuse = || {
            assert_eq!(left(&errors, A), [(6, 1)]);
            assert_eq!(errors.add(A, &error(errors.stamp(), 7, 2)), None);
        };
        let late = error(errors.stamp(), 6, 3);
        assert_eq!(errors.add_with(A, &late, &once(&reuse)), None);
        assert_eq!(left(&errors, A), [(7, 2), (6, 3)]);
        // The same with SM 6 of the next channel on this instance block.
        assert_eq!(errors.add(A, &error(errors.stamp(), 6, 1)), None);
        let next = Cell::new(0);
        let restart = || {
            next.set(errors.start(A));
            assert_eq!(errors.add(A, &error(errors.stamp(), 6, 2)), None);
        };
        let late = error(errors.stamp(), 6, 3);
        assert_eq!(errors.add_with(A, &late, &once(&restart)), None);
        let mut kept = Vec::new();
        let _ = errors.take(A, next.get(), &mut |error| {
            kept.push(error.words[1]);
            true
        });
        assert_eq!(kept, [2]);

        // A full table: the recovery is done with the oldest slot, which is no loss.
        let fill = || {
            errors.clear();
            for sm in 10..SLOTS as u32 + 10 {
                assert_eq!(errors.add(A, &error(errors.stamp(), sm, 1)), None);
            }
        };
        fill();
        let free = || errors.slots[0].owner.store(0, Ordering::Release);
        let new = error(errors.stamp(), 5, 1);
        assert_eq!(errors.add_with(B, &new, &once(&free)), None);
        assert_eq!(left(&errors, B), [(5, 1)]);
        assert_eq!(left(&errors, A).len(), SLOTS - 1);
        // Or the oldest slot gets a new error, which stays: the next one goes.
        fill();
        let renew = || {
            errors.slots[0]
                .stamp
                .store(errors.stamp(), Ordering::Relaxed)
        };
        let new = error(errors.stamp(), 5, 1);
        assert_eq!(errors.add_with(B, &new, &once(&renew)), Some(11));
        assert_eq!(left(&errors, A).len(), SLOTS - 1);
        // The recovery is first each time: the search ends, and the new error is lost.
        fill();
        let next = Cell::new(0);
        let busy = || {
            errors.slots[next.replace(next.get() + 1)]
                .owner
                .store(BUSY, Ordering::Relaxed);
        };
        assert_eq!(errors.add_with(B, &new, &busy), Some(5));
        assert_eq!(next.get(), TRIES);
    }

    fn error(stamp: u64, sm: u32, word: u32) -> SmError {
        SmError::new(stamp, sm, [word; 12])
    }

    /// The channel is freed and its instance block given to a new one while the interrupt works:
    /// between the read of the context and the write of the table.
    struct Reused(Gpu, u64);
    impl RegisterIo for Reused {
        fn read32(&mut self, at: u32) -> Result<u32, NvStatus> {
            let value = self.0.read32(at);
            if at == 0x40_9b00 {
                self.0 .1.forget(A);
                self.1 = self.0 .1.start(A);
            }
            value
        }
        fn write32(&mut self, at: u32, value: u32) -> Result<(), NvStatus> {
            self.0.write32(at, value)
        }
        fn sm_error_stamp(&mut self) -> u64 {
            self.0.sm_error_stamp()
        }
        fn sm_error(&mut self, instance: u64, error: &SmError) {
            self.0.sm_error(instance, error);
        }
    }

    #[test]
    fn a_new_channel_gets_no_error_of_the_last_one_with_its_instance_block() {
        let mut gpu = Gpu(BTreeMap::new(), SmErrors::new());
        gpu.raise(GV100, A, 2, "608=3 730=e 738=1000");
        let mut late = Reused(gpu, 0);
        clear_pgraph_exceptions(&mut late, false).unwrap();
        let Reused(mut gpu, since) = late;
        // The late error is in the table. The new channel has a different error on the same SM.
        assert!(gpu.1.slots.iter().any(|slot| slot.error().words[1] == 0xe));
        gpu.fault(GV100, A, 2, "608=3 730=10 738=2008");
        let mut errors = Vec::new();
        let lost = gpu.1.take(A, since, &mut |error| {
            errors.push((error.sm, error.words[1], error.words[2]));
            true
        });
        assert_eq!((errors, lost), ([(6, 0x10, 0x2008)].into(), None));
        assert_eq!(gpu.errors(A), []);
    }

    /// `_nv056697rm` writes one record for all channels of a group, in the order of the
    /// interrupts. The recovery can find them in another order.
    #[test]
    fn three_captures_give_one_record_in_any_order_of_the_channels() {
        let words = |global, warp, pc, mask| [global, warp, pc, mask, mask, 0, 0, 0, pc, 0, 0, 0];
        for (warps, warp, pc) in [
            ([0xd, 0xe, 0xf], 0xd, 0x100),
            ([0, 0xe, 0xf], 0xe, 0x200),
            ([0, 0, 0xf], 0xf, 0x300),
        ] {
            let one = |i: usize, global| {
                let at = i as u32 + 1;
                SmError::new(at.into(), 6, words(global, warps[i], at * 0x100, at))
            };
            let all = [one(0, 4), one(1, 1), one(2, 0x10)];
            for [a, b, c] in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                // The first two are one channel's, or all three are of different channels.
                let mut kept = all[a];
                merge(&mut kept, &all[b]);
                merge(&mut kept, &all[c]);
                assert_eq!(kept.words, words(0x15, warp, pc, 3), "{warps:?} {a}{b}{c}");
                let mut pair = all[b];
                merge(&mut pair, &all[c]);
                let mut kept = all[a];
                merge(&mut kept, &pair);
                assert_eq!(
                    kept.words,
                    words(0x15, warp, pc, 3),
                    "{warps:?} {a}({b}{c})"
                );
            }
        }
        // The slot of the table keeps the time of the masks too.
        let errors = SmErrors::new();
        for stamp in [1, 3] {
            let error = SmError::new(stamp, 6, words(1, 0xe, 0x100, stamp as u32));
            assert_eq!(errors.add(A, &error), None);
        }
        let mut kept = None;
        let _ = errors.take(A, 0, &mut |error| kept.replace(error).is_none());
        let mut kept = kept.unwrap();
        merge(&mut kept, &SmError::new(2, 6, words(1, 0xf, 0x200, 2)));
        assert_eq!(kept.words, words(1, 0xe, 0x100, 3));
    }

    /// The GPU stops to answer after `left` more reads.
    struct Lost(Gpu, u32);
    impl RegisterIo for Lost {
        fn read32(&mut self, at: u32) -> Result<u32, NvStatus> {
            self.1 = self.1.saturating_sub(1);
            if self.1 == 0 {
                return Ok(u32::MAX);
            }
            self.0.read32(at)
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    #[test]
    fn a_gpu_that_is_lost_leaves_no_sm_error() {
        let sm = [(0x608, 3), (0x730, 0xe), (0x734, 4), (0x738, 0x1000)];
        // SM number, eight words, SM number again.
        for left in 1..=12 {
            let mut io = Lost(Gpu(sm.into(), SmErrors::new()), left);
            assert_eq!(read(&mut io, 0, Some(0)).is_some(), left > 10, "{left}");
        }
    }
}
