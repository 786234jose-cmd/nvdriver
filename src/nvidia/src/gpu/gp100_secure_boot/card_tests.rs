// SPDX-License-Identifier: MIT
//! A P100 as far as [`start`] and [`stop`] reach, for the tests.
extern crate std;
use super::{
    memory::{CODE_BYTES, CODE_VA, TABLE_BYTES},
    *,
};
use crate::{
    gpu::{
        gp100_acr::{
            tests::{bootloader, early_release, Records},
            AcrFirmware, BOOT_DESCRIPTOR_WORDS,
        },
        legacy_hal::pre_gsp_boot::NV_PMC_ENABLE_PMU_BIT,
    },
    le,
};
use std::{collections::BTreeMap, vec, vec::Vec};

pub const VRAM: u64 = 16 << 30;
/// `Layout::new(VRAM, &[]).shadow()`.
const MEMORY: u64 = 0x3_fe00_0000;
/// What video memory holds before anything is written.
const UNTOUCHED: u32 = 0xdead_dead;
const PRAMIN_WINDOW: u32 = 0x1700;
const DEVICE_TABLE: u32 = 0x2_2700;
pub const PMC: u32 = 0x4c00_312d;
/// The bits of `NV_PMC_ENABLE` that keep a one. All ones would read as a dead card.
pub const PMC_BITS: u32 = 0x7fff_ffff;
const WINDOW: u32 = 0x0003_fff0;
const RELEASED: [u32; 4] = [0x0fff_ff00, 0, 0, 0];
pub const FB_MMU_CTRL: u32 = 0x10_0c80;
pub const FB_MMU_BUFFER_SIZE: u32 = 0x10_0cc4;
pub const FB_MMU_WRITE: u32 = 0x10_0cc8;
pub const FB_MMU_READ: u32 = 0x10_0ccc;
/// From each of these registers to its copy.
pub const MMU_COPY: u32 = 0xf_a000;
const MMU: [(u32, u32); 8] = [
    (FB_MMU_CTRL, 0x0100_8063),
    (FB_MMU_BUFFER_SIZE, 0x0002_0011),
    (FB_MMU_WRITE, 0x0123_4500),
    (FB_MMU_READ, 0x0123_6500),
    // Not the same words, to see that each goes back to its place.
    (0x1f_ac80, 0),
    (0x1f_acc4, 0x0000_0011),
    (0x1f_acc8, 0x0123_8500),
    (0x1f_accc, 0x0123_a500),
];
pub const PMU: u32 = 0x10_a000;
pub const FECS: u32 = 0x40_9000;
pub const GPCCS: u32 = 0x41_a000;

/// Video memory behind the PRAMIN window, the indexed region register, and a PMU that runs whatever
/// its bound page tables map at `CODE_VA`.
pub struct Card {
    pub regs: BTreeMap<u32, u32>,
    /// Every register write outside of video memory.
    pub writes: Vec<(u32, u32)>,
    pub notes: Vec<(u32, u32)>,
    /// Words of video memory from `MEMORY` on.
    memory: Vec<u32>,
    /// Where video memory was written.
    pub stores: Vec<u64>,
    /// Raw words of region 1 and 2 start and limit, `address >> 8`.
    pub regions: [u32; 4],
    /// This register write fails.
    pub refused: Option<(u32, u32)>,
    /// A register, what it answers instead of its value, and how many more times.
    pub bad_reads: Option<(u32, u32, usize)>,
    /// The register write that sets `bad_reads`.
    pub bad_after: Option<((u32, u32), (u32, u32, usize))>,
    data_port: usize,
    data: [u32; 32],
    clock: u64,
    pub load_mailbox: u32,
    /// What the unload answers, one entry for each run and 0 after them.
    pub unload_mailboxes: Vec<u32>,
    /// The first register the PMU's reset reads is hidden while `pmu_live`.
    pub pmu_hides: bool,
    /// The PMU's bit of `NV_PMC_ENABLE` cannot be cleared.
    pub pmu_stays_on: bool,
    /// The unload answers 0 and releases nothing.
    pub unload_does_nothing: bool,
    /// The load protects the region and then never halts.
    pub load_hangs: bool,
    /// The PMU was started and not reset since.
    pub pmu_live: bool,
    /// A write to the ACR's code page came while `pmu_live`.
    code_pulled_away: bool,
    /// Added to the limit the load sets.
    pub limit_error: u32,
    /// A video memory word that does not keep writes.
    pub stuck: Option<u64>,
}

impl Card {
    pub fn new() -> Self {
        let mut regs = BTreeMap::from([
            (0, 0x1300_00a1),
            (PMC_ENABLE, PMC),
            (PRAMIN_WINDOW, WINDOW),
            // 16 KiB of instruction and of data memory.
            (PMU + 0x108, 0x40 | 0x40 << 9),
            // A copy engine with reset bit 6 on runlist 2, then graphics with bit 12 on runlist 0.
            (DEVICE_TABLE, 0x8000_0001),
            (DEVICE_TABLE + 4, 0x8000_0002 | 2 << 21 | 0x10 | 6 << 9 | 4),
            (DEVICE_TABLE + 8, 3 | 1 << 2),
            (DEVICE_TABLE + 16, 0x8000_0002 | 0x10 | 12 << 9 | 4),
            (DEVICE_TABLE + 20, 3),
            (FECS + 0x100, 0x40),
            (GPCCS + 0x100, 0x40),
        ]);
        regs.extend(MMU);
        Self {
            regs,
            writes: Vec::new(),
            notes: Vec::new(),
            memory: vec![UNTOUCHED; 0x48_0000 / 4],
            stores: Vec::new(),
            // As a released region reads: the limit below the start.
            regions: RELEASED,
            refused: None,
            bad_reads: None,
            bad_after: None,
            data_port: 0,
            data: [0; 32],
            clock: 0,
            load_mailbox: 0,
            unload_mailboxes: Vec::new(),
            pmu_hides: false,
            pmu_stays_on: false,
            unload_does_nothing: false,
            load_hangs: false,
            pmu_live: false,
            code_pulled_away: false,
            limit_error: 0,
            stuck: None,
        }
    }

    pub fn set(&mut self, register: u32, value: u32) {
        self.regs.insert(register, value);
    }

    pub fn get(&self, register: u32) -> u32 {
        self.regs.get(&register).copied().unwrap_or(0)
    }

    fn window(&self, register: u32) -> u64 {
        (u64::from(self.get(PRAMIN_WINDOW)) << 16) + u64::from(register - 0x70_0000)
    }

    pub fn word(&self, address: u64) -> u32 {
        self.memory[((address - MEMORY) / 4) as usize]
    }

    pub fn put(&mut self, address: u64, bytes: &[u8]) {
        for (at, word) in (address..).step_by(4).zip(bytes.as_chunks::<4>().0) {
            self.memory[((at - MEMORY) / 4) as usize] = le::u32(word, 0);
        }
    }

    pub fn holds(&self, address: u64, bytes: &[u8]) -> bool {
        let words = bytes.as_chunks::<4>().0.iter();
        let mut held = (address..).step_by(4).zip(words);
        held.all(|(at, word)| self.word(at) == le::u32(word, 0))
    }

    fn entry(&self, address: u64) -> u64 {
        u64::from(self.word(address)) | u64::from(self.word(address + 4)) << 32
    }

    /// Walks the page tables of the bound instance block, as the PMU's memory interface does.
    pub fn translate(&self, va: u64) -> u64 {
        let instance = u64::from(self.get(PMU + 0x480) & 0x0fff_ffff) << 12;
        let directory = |entry: u64| {
            assert_eq!(entry & 0xf, 2, "a video memory directory");
            (entry >> 8) << 12
        };
        let mut table = self.entry(instance + 0x200) & !0xfff;
        for shift in [47, 38, 29] {
            table = directory(self.entry(table + (va >> shift & 0x1ff) * 8));
        }
        table = directory(self.entry(table + (va >> 21 & 0xff) * 16 + 8));
        let entry = self.entry(table + (va >> 12 & 0x1ff) * 8);
        assert_eq!(entry & 0xff, 1, "a valid video memory page");
        ((entry >> 8) << 12) + (va & 0xfff)
    }

    /// The staged bootloader and its descriptor name an image. The region descriptor of its data
    /// shows whether it is the load or the unload image.
    fn run_acr(&mut self) {
        assert_eq!(self.get(PMU + 0x104), 0xfd00);
        assert_eq!((self.data[8], self.data[9]), (1, CODE_VA as u32));
        let descriptor = self.translate(u64::from(self.data[16]));
        self.pmu_live = true;
        let load = self.word(descriptor + 0x21c) == 2;
        let mailbox = if load {
            self.protect(descriptor)
        } else {
            assert_eq!(self.data_port, BOOT_DESCRIPTOR_WORDS);
            let mailbox = match self.unload_mailboxes.is_empty() {
                true => 0,
                false => self.unload_mailboxes.remove(0),
            };
            if mailbox == 0 && !self.unload_does_nothing {
                self.regions = RELEASED;
            }
            mailbox
        };
        self.set(PMU + 0x040, mailbox);
        let halted = !(load && self.load_hangs);
        self.set(PMU + 0x100, if halted { 0x50 } else { 0 });
    }

    /// Protects the region of the descriptor.
    fn protect(&mut self, descriptor: u64) -> u32 {
        assert_eq!(self.data_port, BOOT_DESCRIPTOR_WORDS + 2);
        assert_eq!(self.data[BOOT_DESCRIPTOR_WORDS..][..2], [0, 0]);
        let fields = [0x210, 0x228, 0x22c, 0x230, 0x234].map(|at| self.word(descriptor + at));
        assert_eq!(fields, [1, 1, 0xc, 0xc, 2]);
        let [start, end, shadow] = [0x220, 0x224, 0x238].map(|at| self.word(descriptor + at));
        assert_eq!((end - start, start - shadow), (0x1000, 0x1000));
        if self.load_mailbox == 0 {
            self.regions[..2].copy_from_slice(&[start, end - 0x200 + self.limit_error]);
        }
        self.load_mailbox
    }

    pub fn protected(&self) -> bool {
        self.regions[1] >= self.regions[0]
    }

    pub fn note_values(&self, code: u32) -> Vec<u32> {
        let notes = self.notes.iter().filter(|note| note.0 == code);
        notes.map(|note| note.1).collect()
    }

    pub fn position(&self, write: (u32, u32)) -> usize {
        self.writes.iter().position(|&seen| seen == write).unwrap()
    }

    /// Only the index of the region register was written, and that is back.
    pub fn assert_left_alone(&self) {
        assert!(self.writes.iter().all(|write| write.0 == WPR_INFO));
        assert!(self.stores.is_empty());
    }

    /// The registers are as before the start.
    pub fn assert_registers_restored(&self) {
        assert!(!self.code_pulled_away);
        assert_eq!(self.get(PMC_ENABLE), PMC);
        assert_eq!(self.get(PRAMIN_WINDOW), WINDOW);
        for (register, value) in MMU {
            assert_eq!(self.get(register), value, "{register:#x}");
        }
    }

    pub fn assert_restored(&self) {
        assert!(!self.protected() && !self.pmu_live);
        self.assert_registers_restored();
    }
}

impl RegisterIo for Card {
    fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
        match &mut self.bad_reads {
            Some((bad, answer, times)) if *bad == register && *times > 0 => {
                *times -= 1;
                return Ok(*answer);
            }
            _ => {}
        }
        Ok(match register {
            WPR_INFO => {
                let index = self.get(WPR_INFO) & 0xf;
                let bound = self.regions.get(index.wrapping_sub(2) as usize);
                bound.copied().unwrap_or(0) & 0xffff_ff00 | index
            }
            0x70_0000..0x80_0000 => self.word(self.window(register)),
            0x10_a1c4 => {
                self.data_port += 1;
                self.data[self.data_port - 1]
            }
            0x10_a048 if self.pmu_hides && self.pmu_live => 0xbadf_1100,
            _ => self.get(register),
        })
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
        if self.refused == Some((register, value)) {
            return Err(crate::gpu::stage::GPU_IS_LOST);
        }
        if (0x70_0000..0x80_0000).contains(&register) {
            let address = self.window(register);
            let code = Layout::new(VRAM, &[]).unwrap().code();
            if (code..code + CODE_BYTES as u64).contains(&address) {
                self.code_pulled_away |= self.pmu_live;
            }
            self.stores.push(address);
            if self.stuck != Some(address) {
                self.memory[((address - MEMORY) / 4) as usize] = value;
            }
            return Ok(());
        }
        self.writes.push((register, value));
        self.set(register, value);
        let due = |after: &mut (_, _)| after.0 == (register, value);
        if let Some((_, bad)) = self.bad_after.take_if(due) {
            self.bad_reads = Some(bad);
        }
        match register {
            PMC_ENABLE if value & !PMC_BITS != 0 => self.set(PMC_ENABLE, value & PMC_BITS),
            PMC_ENABLE if value & NV_PMC_ENABLE_PMU_BIT == 0 => {
                if self.pmu_stays_on {
                    self.set(PMC_ENABLE, value | NV_PMC_ENABLE_PMU_BIT);
                    return Ok(());
                }
                for register in [PMU + 0x20c, PMU + 0x100] {
                    self.set(register, 0);
                }
                self.pmu_live = false;
            }
            // It does not keep every bit.
            0x1f_ac80 => self.set(register, value & 1),
            // The bind trigger, then its acknowledge.
            0x10_a480 => self.set(PMU + 0x20c, 5 << 12),
            0x10_a058 => self.set(PMU + 0x20c, 0),
            0x10_a1c0 => self.data_port = 0,
            0x10_a1c4 => {
                self.data[self.data_port] = value;
                self.data_port += 1;
            }
            0x10_a100 if value == 2 => self.run_acr(),
            _ => {}
        }
        Ok(())
    }
}

impl Host for Card {
    fn delay_us(&mut self, microseconds: u32) {
        self.clock += u64::from(microseconds) * 1000;
    }
    fn monotonic_ns(&mut self) -> u64 {
        self.clock
    }
    fn tick(&mut self) {
        self.clock += 4_000_000;
    }
    fn note(&mut self, code: u32, value: u32) {
        self.notes.push((code, value));
    }
}

/// Images for `Layout::new(VRAM, &[])`, made from the ACR tests' files.
pub fn with_images<T>(run: impl FnOnce(Layout, &Images<'_>) -> T) -> T {
    let (records, ucode, boot) = (Records::new(), early_release(), bootloader());
    let load_firmware = AcrFirmware::from_records(&records.get(), &boot).unwrap();
    let unload_firmware = AcrFirmware::parse(&ucode, &boot).unwrap();
    let layout = Layout::new(VRAM, &[]).unwrap();
    let (shadow, wpr) = (layout.shadow(), layout.wpr());
    let mut load = vec![0; load_firmware.image_size()];
    load_firmware
        .load_image_with_shadow(shadow, wpr, memory::REGION_BYTES, false, &mut load)
        .unwrap();
    let mut unload = vec![0; unload_firmware.image_size()];
    unload_firmware.unload_image(false, &mut unload).unwrap();
    let mut tables = vec![0xee; TABLE_BYTES];
    layout.page_tables(&mut tables).unwrap();
    let region: Vec<u8> = (0..memory::REGION_BYTES)
        .map(|at| (at >> 8) as u8)
        .collect();
    let images = Images {
        region: &region,
        tables: &tables,
        load: AcrImage {
            bytes: &load,
            firmware: &load_firmware,
        },
        unload: AcrImage {
            bytes: &unload,
            firmware: &unload_firmware,
        },
    };
    run(layout, &images)
}

/// Runs `start`, then `then`.
pub fn with_start_after(
    card: &mut Card,
    init: impl FnOnce(&mut Card) -> Result<(), Error>,
    then: impl FnOnce(&mut Card, &mut Session, AcrImage<'_>, Result<(), Error>),
) {
    with_images(|layout, images| {
        let mut session = Session::default();
        let result = start(card, &mut session, layout, images, init);
        then(card, &mut session, images.unload, result);
    });
}

pub fn with_start(
    card: &mut Card,
    then: impl FnOnce(&mut Card, &mut Session, AcrImage<'_>, Result<(), Error>),
) {
    with_start_after(card, |_| Ok(()), then);
}
