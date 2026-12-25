// SPDX-License-Identifier: MIT
//! A P100 as far as this module reaches, for the tests.
extern crate std;
use super::{
    memory::{AcrImage, Images, Layout, TABLE_BYTES},
    *,
};
use crate::{
    gpu::{
        acr_wpr_region::INDEXED_REGISTER as WPR_INFO,
        gp100_acr::{
            tests::{bootloader, early_release, Records},
            AcrFirmware,
        },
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
const WINDOW: u32 = 0x0003_fff0;
const RELEASED: [u32; 4] = [0x0fff_ff00, 0, 0, 0];
pub const PMU: u32 = 0x10_a000;

/// Video memory behind the PRAMIN window, the indexed region register and the device table.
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
    /// A video memory word that does not keep writes.
    pub stuck: Option<u64>,
}

impl Card {
    pub fn new() -> Self {
        let regs = BTreeMap::from([
            (PRAMIN_WINDOW, WINDOW),
            // A copy engine with reset bit 6 on runlist 2, then graphics with bit 12 on runlist 0.
            (DEVICE_TABLE, 0x8000_0001),
            (DEVICE_TABLE + 4, 0x8000_0002 | 2 << 21 | 0x10 | 6 << 9 | 4),
            (DEVICE_TABLE + 8, 3 | 1 << 2),
            (DEVICE_TABLE + 16, 0x8000_0002 | 0x10 | 12 << 9 | 4),
            (DEVICE_TABLE + 20, 3),
        ]);
        Self {
            regs,
            writes: Vec::new(),
            notes: Vec::new(),
            memory: vec![UNTOUCHED; 0x48_0000 / 4],
            stores: Vec::new(),
            // As a released region reads: the limit below the start.
            regions: RELEASED,
            refused: None,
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

    /// Walks the page tables of the instance block in the PMU's register, as its memory interface
    /// does.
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

    pub fn note_values(&self, code: u32) -> Vec<u32> {
        let notes = self.notes.iter().filter(|note| note.0 == code);
        notes.map(|note| note.1).collect()
    }

    pub fn assert_registers_restored(&self) {
        assert_eq!(self.get(PRAMIN_WINDOW), WINDOW);
    }
}

impl RegisterIo for Card {
    fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
        Ok(match register {
            WPR_INFO => {
                let index = self.get(WPR_INFO) & 0xf;
                let bound = self.regions.get(index.wrapping_sub(2) as usize);
                bound.copied().unwrap_or(0) & 0xffff_ff00 | index
            }
            0x70_0000..0x80_0000 => self.word(self.window(register)),
            _ => self.get(register),
        })
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
        if self.refused == Some((register, value)) {
            return Err(crate::gpu::stage::GPU_IS_LOST);
        }
        if (0x70_0000..0x80_0000).contains(&register) {
            let address = self.window(register);
            self.stores.push(address);
            if self.stuck != Some(address) {
                self.memory[((address - MEMORY) / 4) as usize] = value;
            }
            return Ok(());
        }
        self.writes.push((register, value));
        self.set(register, value);
        Ok(())
    }
}

impl Host for Card {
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
