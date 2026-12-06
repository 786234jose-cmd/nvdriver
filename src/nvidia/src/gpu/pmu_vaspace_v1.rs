//! The GM200 PMU address space with Maxwell (MMU version 1) page tables: the
//! counterpart of `pmu_bar2` for chips whose KernelGmmu HAL is GM20X.
//!
//! What 580.178.04 fixes, the same on both chips:
//! * the space starts at `_nv040786rm(KernelGmmu) * 0x400` and is 0x2000_0000
//!   long (`_nv052643rm`); `_nv040786rm` returns KernelGmmu+0x498, the big
//!   page size `_nv040636rm` chose, so the start is exactly one directory
//!   entry's span ([`va_start`]);
//! * the instance block is 0x1000 bytes (`_nv052299rm`);
//! * the super surface size comes from `pmu_surface_size::super_surface` with
//!   the chip word (0x1a on a GM200: `_nv052176rm`, 0x7_9500 bytes);
//! * the surfaces are mapped one after the other at 4 KiB pages from the start
//!   (the GV100 trace: 0x4000000, 0x4208000, 0x420a000).
//!
//! What GM20X changes (KernelGmmu HAL `_nv005914rm` for chip 0x1a):
//! * the instance block holds only the root (`_nv040836rm`: 0x200/0x204, bit 11
//!   for 64 KiB big pages) and the limit (`_nv040839rm`: the 64-bit word at
//!   0x208); there are no subcontexts and no 0x298 valid word;
//! * the root is a single level of 8-byte dual directory entries
//!   (`_nv040765rm`), each spanning `big page << 10`; below it one table of
//!   small (4 KiB) page entries (`_nv040780rm`).
//!
//! Not settled from the binary, so a parameter here: the big page size.
//! `_nv040636rm` picks 128 KiB or 64 KiB from a registry override, GPU
//! properties +0x92c/+0x965 and KernelGmmu+0x4e8, whose GM200 values were not
//! traced. [`Layout::big_page_shift`] takes 16 or 17.
//!
//! Deviation, declared: 580 writes the tables through BAR2; a caller without a
//! BAR2 space writes [`Space::writes`] through the PRAMIN window instead.
//! The bytes are the same.
//!
//! Refused here: mappings past the first directory entry's span (64 or
//! 128 MiB from the start), more than [`MAPPINGS`] mappings, addresses that
//! are not 4 KiB aligned, system memory at or above 2^40.
use super::legacy_hal::chip::ChipId;
use super::legacy_hal::mmu_v1::{
    encode_inst_pdb, encode_pde_multi, encode_pte, PdeAperture, PdeMultiParams, PdeSize,
    PteAperture, PteParams, NV_MMU_PTE_KIND_PITCH,
};
use nv_rs_abi::NvStatus;

const PAGE: u64 = 0x1000;
/// `_nv052643rm`: the length of the space.
pub const VA_EXTENT: u64 = 0x2000_0000;
/// `_nv052299rm`.
pub const INSTANCE_BLOCK_BYTES: u64 = 0x1000;
/// The chip word `pmu_surface_size` takes for a GM200.
pub const GM200_CHIP_WORD: u16 = 0x1a;
/// The most mappings a space holds (super surface plus three more).
pub const MAPPINGS: usize = 6;

const PDB_LOW: u64 = 0x200;
const PDB_HIGH: u64 = 0x204;
const VA_LIMIT_LOW: u64 = 0x208;
const VA_LIMIT_HIGH: u64 = 0x20c;

/// `_nv040786rm * 0x400`: the first address of the space.
pub const fn va_start(big_page_shift: u8) -> u64 {
    1 << (big_page_shift as u32 + 10)
}

/// The last address of the space.
pub const fn va_limit(big_page_shift: u8) -> u64 {
    va_start(big_page_shift) + VA_EXTENT - 1
}

/// Bytes of the root directory: entries up to the limit's, 8 bytes each,
/// rounded up to a page.
pub const fn directory_bytes(big_page_shift: u8) -> u64 {
    let entries = (va_limit(big_page_shift) >> (big_page_shift as u32 + 10)) + 1;
    (entries * 8 + PAGE - 1) & !(PAGE - 1)
}

/// Bytes of one small page table: one 8-byte entry per 4 KiB of the span.
pub const fn table_bytes(big_page_shift: u8) -> u64 {
    8 << (big_page_shift as u32 - 2)
}

/// Where the space's memory lives, all framebuffer addresses, 4 KiB aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// 16 (64 KiB big pages) or 17 (128 KiB).
    pub big_page_shift: u8,
    pub instance_block: u64,
    /// [`directory_bytes`] at this address.
    pub directory: u64,
    /// [`table_bytes`] at this address: the table of the first span.
    pub table: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Framebuffer: video memory, not volatile.
    Video,
    /// System memory, coherent and volatile.
    System,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub va: u64,
    pub phys: u64,
    pub bytes: u64,
    pub backing: Backing,
}

impl Mapping {
    const fn pages(&self) -> u64 {
        self.bytes.div_ceil(PAGE)
    }
}

pub struct Space {
    layout: Layout,
    next: u64,
    mappings: [Option<Mapping>; MAPPINGS],
}

const fn aligned(address: u64) -> bool {
    address & (PAGE - 1) == 0
}

impl Space {
    pub fn new(layout: Layout) -> Result<Self, NvStatus> {
        let shift = layout.big_page_shift;
        if shift != 16 && shift != 17 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !aligned(layout.instance_block) || !aligned(layout.directory) || !aligned(layout.table) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        // The video-memory address fields hold 25 bits of page number.
        let top = 1u64 << 37;
        if layout.instance_block >= top || layout.directory >= top || layout.table >= top {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(Self {
            layout,
            next: va_start(shift),
            mappings: [None; MAPPINGS],
        })
    }

    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn mappings(&self) -> impl Iterator<Item = &Mapping> {
        self.mappings.iter().flatten()
    }

    /// Maps `bytes` at `phys` at the next free 4 KiB page of the space and
    /// returns its address.
    pub fn map(&mut self, phys: u64, bytes: u64, backing: Backing) -> Result<u64, NvStatus> {
        if bytes == 0 || !aligned(phys) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let top = match backing {
            Backing::Video => 1u64 << 37,
            Backing::System => 1u64 << 40,
        };
        let end = phys.checked_add(bytes).ok_or(NvStatus::INVALID_ARGUMENT)?;
        if end > top {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let slot = self
            .mappings
            .iter()
            .position(Option::is_none)
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        let va = self.next;
        let size = (bytes + PAGE - 1) & !(PAGE - 1);
        let span_end = va_start(self.layout.big_page_shift) * 2;
        if va + size > span_end {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.mappings[slot] = Some(Mapping {
            va,
            phys,
            bytes,
            backing,
        });
        self.next = va + size;
        Ok(va)
    }

    /// The instance block words, in the order 580 writes them: the limit
    /// (0x208, 0x20c), then the root (0x204, 0x200).
    pub fn instance_words(&self) -> [(u64, u32); 4] {
        let shift = self.layout.big_page_shift;
        let pdb = encode_inst_pdb(
            ChipId::Gm200,
            self.layout.directory,
            PdeAperture::VideoMemory,
            false,
            shift == 16,
            0,
            va_limit(shift),
        );
        let base = self.layout.instance_block;
        [
            (base + VA_LIMIT_LOW, pdb.va_limit_208 as u32),
            (base + VA_LIMIT_HIGH, (pdb.va_limit_208 >> 32) as u32),
            (base + PDB_HIGH, pdb.word_204),
            (base + PDB_LOW, pdb.word_200),
        ]
    }

    /// The directory entry of the first span: small table only, big half
    /// invalid.
    pub fn directory_entry(&self) -> (u64, u64) {
        let index =
            va_start(self.layout.big_page_shift) >> (self.layout.big_page_shift as u32 + 10);
        let entry = encode_pde_multi(PdeMultiParams {
            aperture_big: PdeAperture::Invalid,
            size: PdeSize::Full,
            addr_big: 0,
            vol_big: false,
            aperture_small: PdeAperture::VideoMemory,
            vol_small: false,
            addr_small: self.layout.table,
        });
        (self.layout.directory + index * 8, entry)
    }

    /// The page entry for `page` of `mapping`.
    pub fn page_entry(mapping: &Mapping, page: u64) -> u64 {
        let (aperture, volatile) = match mapping.backing {
            Backing::Video => (PteAperture::VideoMemory, false),
            Backing::System => (PteAperture::SysMemCoh, true),
        };
        encode_pte(PteParams {
            valid: true,
            privilege: false,
            read_only: false,
            encrypted: false,
            phys_addr: mapping.phys + page * PAGE,
            peer_id: 0,
            volatile,
            aperture,
            lock: false,
            kind: NV_MMU_PTE_KIND_PITCH,
            comptagline: 0,
            read_disable: false,
            write_disable: false,
        })
    }

    /// Every 32-bit framebuffer write that builds the tables, low word first:
    /// the page entries of each mapping, then the directory entry. The caller
    /// zero-fills the instance block, the directory and the table before, and
    /// writes [`Space::instance_words`], flushes and binds after.
    pub fn writes(
        &self,
        mut write: impl FnMut(u64, u32) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        let start = va_start(self.layout.big_page_shift);
        for mapping in self.mappings() {
            for page in 0..mapping.pages() {
                let index = (mapping.va - start) / PAGE + page;
                let address = self.layout.table + index * 8;
                let entry = Self::page_entry(mapping, page);
                write(address, entry as u32)?;
                write(address + 4, (entry >> 32) as u32)?;
            }
        }
        let (address, entry) = self.directory_entry();
        write(address, entry as u32)?;
        write(address + 4, (entry >> 32) as u32)
    }

    /// The physical address behind `va` if a mapping covers it.
    pub fn translate(&self, va: u64) -> Option<u64> {
        self.mappings()
            .find(|m| va >= m.va && va < m.va + m.pages() * PAGE)
            .map(|m| m.phys + (va - m.va))
    }
}

#[cfg(test)]
#[path = "pmu_vaspace_v1_tests.rs"]
mod tests;
