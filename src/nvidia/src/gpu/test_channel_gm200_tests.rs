use super::*;
use crate::gpu::pmu_vaspace_v1::va_start;
extern crate std;
use std::collections::BTreeMap;
use std::vec::Vec;

const CHID: u32 = 511;

struct Fake {
    gpu_runs: bool,
    runlist_stuck: bool,
    echo_fifo: bool,
    bar1_ok: bool,
    bar1_maps: Vec<(u64, u64)>,
    bar1_writes: Vec<(u64, u32)>,
    unmaps: usize,
    reports: BTreeMap<usize, u32>,
    cursor: u64,
    work: u64,
    regs: Vec<(u32, u32)>,
    vram: BTreeMap<u64, u32>,
    copies: Vec<(u64, u64, u64)>,
    /// Register reads and writes in order: (is_read, offset, value).
    events: Vec<(bool, u32, u32)>,
}

impl Fake {
    fn new() -> Self {
        Self {
            gpu_runs: true,
            runlist_stuck: false,
            echo_fifo: false,
            bar1_ok: true,
            bar1_maps: Vec::new(),
            bar1_writes: Vec::new(),
            unmaps: 0,
            reports: BTreeMap::new(),
            cursor: 0x6_0000_0000,
            work: 0,
            regs: Vec::new(),
            vram: BTreeMap::new(),
            copies: Vec::new(),
            events: Vec::new(),
        }
    }
    fn pos(&self, reg: u32, value: Option<u32>) -> usize {
        self.regs
            .iter()
            .position(|w| w.0 == reg && value.is_none_or(|v| v == w.1))
            .unwrap()
    }
}

impl Io for Fake {
    fn read32(&mut self, offset: u32) -> u32 {
        let value = self.read_value(offset);
        self.events.push((true, offset, value));
        value
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.regs.push((offset, value));
        self.events.push((false, offset, value));
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

impl Fake {
    fn read_value(&self, offset: u32) -> u32 {
        match offset {
            o if o == lfifo::NV_PFIFO_ENG_RUNLIST_STATUS_BASE && self.runlist_stuck => {
                lfifo::NV_PFIFO_ENG_RUNLIST_PENDING_BIT
            }
            o if self.echo_fifo
                && (FIFO_REGS.contains(&o)
                    || o == lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8) =>
            {
                0x7000_0000 | o
            }
            _ => 0,
        }
    }
}

impl Vram for Fake {
    fn alloc(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let at = self.cursor.next_multiple_of(align);
        self.cursor = at + bytes;
        if bytes == WORK_BYTES {
            self.work = at;
        }
        Some(at)
    }
    fn zero(&mut self, _phys: u64, _bytes: u64) {}
    fn write32(&mut self, phys: u64, value: u32) {
        self.vram.insert(phys, value);
    }
    fn read32(&mut self, phys: u64) -> u32 {
        self.vram.get(&phys).copied().unwrap_or(0)
    }
    fn copy(&mut self, dst: u64, src: u64, bytes: u64) {
        self.copies.push((dst, src, bytes));
        // Copy the stored words too, so a header rewritten before the copy is overwritten.
        let words: Vec<(u64, u32)> = self
            .vram
            .range(src..src + bytes)
            .map(|(&a, &v)| (a - src + dst, v))
            .collect();
        for (a, v) in words {
            self.vram.insert(a, v);
        }
    }
    fn flush(&mut self) {}
}

impl Report for Fake {
    fn report(&mut self, index: usize, value: u32) {
        assert!(index < REPORT_COUNT);
        self.reports.insert(index, value);
    }
}

impl Bar1 for Fake {
    fn bar1_map(&mut self, offset: u64, bytes: u64) -> bool {
        self.bar1_maps.push((offset, bytes));
        self.bar1_ok
    }
    fn bar1_write32(&mut self, offset: u64, value: u32) -> bool {
        self.bar1_writes.push((offset, value));
        let gp_put = u64::from(CHID) * USERD_BYTES + u64::from(lfifo::USERD_GP_PUT_OFFSET);
        if offset == gp_put && value == 1 && self.gpu_runs {
            self.vram.insert(self.work + GR_SEM_OFFSET, GR_PAYLOAD);
            self.vram.insert(self.work + HOST_SEM_OFFSET, HOST_PAYLOAD);
        }
        true
    }
    fn bar1_unmap(&mut self) {
        self.unmaps += 1;
    }
}

fn golden() -> Backings {
    Backings {
        ctx: 0x5_0010_0000,
        ctx_bytes: 0x6_a500,
        bundle: 0x5_0020_0000,
        bundle_bytes: 0x3000,
        pagepool: 0x5_0021_0000,
        pagepool_bytes: 0x8000,
        attrib: 0x5_0100_0000,
        attrib_bytes: 0x5a_0000,
    }
}

#[test]
fn ramfc_has_the_gm200_words_only() {
    let w = ramfc_words(CHID, 0x40_7d6000, 0x6_0000_5000);
    let get = |o: u32| w.iter().find(|x| x.0 == o).map(|x| x.1);
    assert_eq!(get(0x48), Some(0x407d_6000));
    assert_eq!(get(0x4c), Some(9 << 16));
    assert_eq!(get(0x9c), Some(0x100));
    assert_eq!(get(0x94), Some(0x3000_0001));
    assert_eq!(get(0xe8), Some(511));
    assert_eq!(get(0x08), Some(0x0000_5000));
    assert_eq!(get(0x0c), Some(6));
    for absent in [0xac, 0xf4, 0xfc, 0x218, 0x220] {
        assert_eq!(get(absent), None);
    }
}

#[test]
fn push_and_gpfifo_encoding() {
    let p = push_words(0x1_2345_6780, 0x1_2345_6790);
    assert_eq!(p[0], 0x2004_0004);
    assert_eq!(&p[1..5], &[1, 0x2345_6790, HOST_PAYLOAD, 0x0110_0002]);
    assert_eq!(p[5], 0x2004_0004);
    assert_eq!(&p[6..10], &[1, 0x2345_67a0, 0xcafe_0003, 0x0100_0002]);
    assert_eq!(p[10], 0x2001_0000);
    assert_eq!(p[11], 0xb197);
    assert_eq!(p[12], 0x2004_0004);
    assert_eq!(&p[13..17], &[1, 0x2345_67b0, 0xcafe_0004, 0x0100_0002]);
    assert_eq!(p[17], 0x2004_06c0);
    assert_eq!(&p[18..22], &[1, 0x2345_6780, GR_PAYLOAD, 0x1000_0000]);
    assert_eq!(p[22], 0x2004_0004);
    assert_eq!(&p[23..27], &[1, 0x2345_67c0, 0xcafe_0005, 0x0100_0002]);
    assert_eq!(gpfifo_entry(0x1_0000_1000, 12), [0x1000, 1 | (12 << 10)]);
}

#[test]
fn channel_runs_with_the_golden_vas_and_tears_down() {
    let mut f = Fake::new();
    let out = run(&mut f, CHID, &golden());
    assert_eq!((out.status, out.step), (NvStatus::OK, 5));
    assert_eq!((out.gr_sem, out.host_sem), (GR_PAYLOAD, HOST_PAYLOAD));
    let inst = 0x6_0000_0000;
    // The context copy sits where the golden context did.
    assert_eq!(
        f.vram.get(&(inst + 0x210)),
        Some(&((va_start(16) as u32) | 4))
    );
    assert_eq!(f.copies.len(), 1);
    assert_eq!((f.copies[0].1, f.copies[0].2), (0x5_0010_0000, 0x6_a500));
    let ccsr = lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8;
    let bind = f.pos(ccsr, Some(0x8000_0000 | (inst >> 12) as u32));
    let submit = f.pos(lfifo::NV_PFIFO_RUNLIST, Some(2));
    let preempt = f.pos(PFIFO_PREEMPT, Some(PREEMPT_TSG | TSG_ID));
    let empty = f.pos(lfifo::NV_PFIFO_RUNLIST, Some(0));
    let unbind = f.pos(ccsr, Some(0));
    assert!(bind < submit && submit < preempt && preempt < empty && empty < unbind);
}

#[test]
fn no_progress_is_a_timeout_and_still_tears_down() {
    let mut f = Fake::new();
    f.gpu_runs = false;
    let out = run(&mut f, CHID, &golden());
    assert_eq!((out.status, out.step), (crate::gpu::gr_golden::TIMEOUT, 2));
    assert!(f.regs.contains(&(PFIFO_PREEMPT, PREEMPT_TSG | TSG_ID)));
    let ccsr = lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8;
    assert_eq!(
        f.regs[f.regs.len() - 3..],
        [(ccsr, 0), (BAR1_USERD_BASE, 0), (BAR1_BLOCK, 0)]
    );
}

#[test]
fn stuck_runlist_stops_at_step_1() {
    let mut f = Fake::new();
    f.runlist_stuck = true;
    let out = run(&mut f, CHID, &golden());
    assert_eq!(out.step, 1);
    assert_eq!(out.gr_sem, 0);
}

#[test]
fn fifo_state_is_read_before_teardown() {
    let mut f = Fake::new();
    f.runlist_stuck = true;
    f.echo_fifo = true;
    let out = run(&mut f, CHID, &golden());
    let ccsr = lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8;
    for (i, &reg) in FIFO_REGS.iter().enumerate() {
        let want = if reg == lfifo::NV_PFIFO_ENG_RUNLIST_STATUS_BASE {
            lfifo::NV_PFIFO_ENG_RUNLIST_PENDING_BIT
        } else {
            0x7000_0000 | reg
        };
        assert_eq!(out.fifo[i], want);
    }
    assert_eq!(out.fifo[FIFO_REGS.len()], 0x7000_0000 | ccsr);
    // The empty runlist never retired: the channel stays bound and BAR1 keeps the
    // USERD space, and the caller is told not to activate.
    assert!(!out.retired);
    assert!(!f.regs.contains(&(ccsr, 0)));
    assert_eq!(f.unmaps, 0);
    assert!(!f.regs.contains(&(BAR1_BLOCK, 0x7000_0000 | BAR1_BLOCK)));
    assert_eq!(
        out.bar1[..2],
        [0x7000_0000 | BAR1_BLOCK, 0x7000_0000 | BAR1_USERD_BASE]
    );
    // Apart from the BAR1 pair, the diagnostic registers are only read.
    let written = |r: u32| f.regs.iter().any(|w| w.0 == r);
    assert!(!FIFO_REGS
        .iter()
        .filter(|&&r| r != BAR1_BLOCK && r != BAR1_USERD_BASE)
        .any(|&r| written(r)));
}

/// With retirement confirmed, every diagnostic read comes before the unbind and the
/// BAR1 restore writes, which close the run in that order.
#[test]
fn diagnostics_precede_unbind_and_bar1_restore() {
    let mut f = Fake::new();
    f.echo_fifo = true;
    let out = run(&mut f, CHID, &golden());
    assert!(out.retired);
    let ccsr = lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8;
    let write_at = |reg: u32, value: u32| {
        f.events
            .iter()
            .rposition(|&e| e == (false, reg, value))
            .unwrap()
    };
    let unbind = write_at(ccsr, 0);
    let userd = write_at(BAR1_USERD_BASE, 0x7000_0000 | BAR1_USERD_BASE);
    let block = write_at(BAR1_BLOCK, 0x7000_0000 | BAR1_BLOCK);
    assert!(unbind < userd && userd < block);
    assert_eq!(block, f.events.len() - 1);
    for &reg in FIFO_REGS.iter().chain([ccsr].iter()) {
        let last_read = f
            .events
            .iter()
            .rposition(|&(read, r, _)| read && r == reg)
            .unwrap();
        assert!(last_read < unbind, "{reg:#x} read after the unbind");
    }
}

#[test]
fn bar1_userd_is_bound_used_and_restored() {
    let mut f = Fake::new();
    let out = run(&mut f, CHID, &golden());
    assert_eq!((out.status, out.step), (NvStatus::OK, 5));
    let block_bytes = userd_block_bytes(CHID);
    assert_eq!(block_bytes, 0x4_0000);
    let va = va_start(16);
    // 0x1704 binds before 0x2254, and both come before the CCSR bind.
    let bind = f
        .regs
        .iter()
        .position(|w| w.0 == BAR1_BLOCK && w.1 & 0x8000_0000 != 0)
        .unwrap();
    let base = f.pos(BAR1_USERD_BASE, Some(userd_base_word(va)));
    let ccsr = f.pos(lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8, None);
    assert!(bind < base && base < ccsr);
    assert_eq!(userd_base_word(va), 0x1000_4000);
    assert_eq!(f.bar1_maps, [(va, block_bytes)]);
    let gp_put = u64::from(CHID) * USERD_BYTES + u64::from(lfifo::USERD_GP_PUT_OFFSET);
    assert_eq!(f.bar1_writes, [(gp_put, 1)]);
    assert_eq!(f.unmaps, 1);
    // The RAMFC USERD words point at the slot of the channel in the block.
    let inst = 0x6_0000_0000u64;
    let lo = *f.vram.get(&(inst + 0x08)).unwrap();
    let block_lo = lo.wrapping_sub((u64::from(CHID) * USERD_BYTES) as u32);
    assert_eq!(block_lo & 0xfff, 0);
}

#[test]
fn bar1_map_failure_refuses_before_the_channel_bind() {
    let mut f = Fake::new();
    f.bar1_ok = false;
    let out = run(&mut f, CHID, &golden());
    assert_eq!((out.status, out.step), (NvStatus::NOT_SUPPORTED, 0));
    let ccsr = lfifo::NV_PCCSR_CHANNEL_INST_BASE + CHID * 8;
    assert!(!f.regs.iter().any(|w| w.0 == ccsr));
    assert_eq!(
        f.regs[f.regs.len() - 2..],
        [(BAR1_USERD_BASE, 0), (BAR1_BLOCK, 0)]
    );
    // A mapping this run did not make is left alone.
    assert_eq!(f.unmaps, 0);
}

#[test]
fn bar1_encodings() {
    assert_eq!(bar1_block(0x5_975c_6000), 0x8059_75c6);
    assert_eq!(userd_block_bytes(0), 0x1000);
    assert_eq!(userd_block_bytes(7), 0x1000);
    assert_eq!(userd_block_bytes(8), 0x2000);
}

#[test]
fn channel_is_enabled_with_bit_10_after_the_reload_bit() {
    let mut f = Fake::new();
    run(&mut f, CHID, &golden());
    let status = lfifo::NV_PCCSR_CHANNEL_BASE + CHID * 8;
    let reload = f.pos(status, Some(lfifo::NV_PCCSR_CHANNEL_FORCE_CTX_RELOAD));
    let enable = f.pos(status, Some(lfifo::NV_PCCSR_CHANNEL_ENABLE_SET_BIT));
    let submit = f.pos(lfifo::NV_PFIFO_RUNLIST, None);
    assert!(reload < enable && enable < submit);
}

#[test]
fn context_header_is_rewritten_after_the_copy() {
    let mut f = Fake::new();
    let g = golden();
    for &off in HEADER_WORDS.iter() {
        f.vram.insert(g.ctx + off, 0xdead_0000 | off as u32);
    }
    let out = run(&mut f, CHID, &g);
    assert_eq!(out.step, 5);
    for (i, &off) in HEADER_WORDS.iter().enumerate() {
        assert_eq!(
            f.reports.get(&(REPORT_HEADER + i)),
            Some(&(0xdead_0000 | off as u32))
        );
    }
    // No magic in the fake image; the dump sees only the planted header words.
    assert_eq!(
        f.reports.len(),
        REPORT_COUNT - MAGIC_SLOTS - 2 * (HEADER_DUMP_SLOTS - HEADER_WORDS.len())
    );
    // The copy is the second allocation after inst, dir and table: find it by
    // the engine pointer instead of by address.
    let inst = 0x6_0000_0000u64;
    assert_eq!(f.copies.len(), 1);
    let ctx = f.copies[0].0;
    let lo = *f.vram.get(&(ctx + 0x14)).unwrap();
    let hi = *f.vram.get(&(ctx + 0x18)).unwrap();
    let patch_va = u64::from(hi) << 32 | u64::from(lo);
    assert_ne!(patch_va, 0);
    assert_eq!(patch_va & 0xfff, 0);
    let want = header_values(patch_va);
    for (i, &off) in HEADER_WORDS.iter().enumerate() {
        assert_eq!(f.vram.get(&(ctx + off)), Some(&want[i]), "header +{off:#x}");
    }
    assert_eq!(f.vram.get(&(ctx + 0x1c)), Some(&1));
    assert!(f.vram.contains_key(&(inst + 0x210)));
}

#[test]
fn tsg_header_matches_nouveau_gk110() {
    // nouveau gk110_runl_insert_cgrp with one channel, cgrp id 5.
    assert_eq!(
        tsg_header(5, 1),
        [(1 << 26) | (128 << 18) | (3 << 14) | 0x2000 | 5, 0]
    );
}
