//! GM20x (Maxwell 2) cold POST: run the VBIOS DEVINIT application on the PMU falcon.
//!
//! Provenance: this module is **not** derived from REA of 580.178.04 and makes no parity
//! claim. It is a port of nouveau (MIT licensed, Linux `drivers/gpu/drm/nouveau`, tree
//! `007722b82`, 2026-12-03):
//! - `nvkm/subdev/devinit/gm200.c` (`gm200_devinit_post`, `pmu_code`, `pmu_data`,
//!   `pmu_args`, `pmu_exec`, `pmu_load`) and `gf100.c` (`0x2240c` bit 1 = posted),
//! - `nvkm/subdev/bios/{base,image,pcir,npde,bit,pmu,shadowrom}.c` (image walk,
//!   `imaged_addr` remap, BIT search, BIT `'I'` / `'p'` tables, PROM window),
//! - `nvkm/falcon/gm200.c` (`gm200_flcn_disable` / `gm200_flcn_enable` /
//!   `gm200_flcn_reset_wait_mem_scrubbing`) and `nvkm/subdev/mc/gf100.c` (PMU = PMC bit 13).
//!
//! Why: in VFIO passthrough the Tesla M40 exposes no expansion ROM, so neither the host
//! BIOS nor OVMF runs its VBIOS. After a host power cycle or a VFIO reset the memory
//! controller is untrained (`0x10f20c` reads `0xbadf3000`, `0x100ce0` reads 0). Stock RM
//! runs devinit itself; this module gives the Maxwell pre-GSP path the same step.
//! Opt-in through the `maxwell_devinit` module parameter.
//!
//! nouveau notice (MIT), reproduced as its license requires:
//!
//! Copyright 2012-2013 Red Hat Inc.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this
//! software and associated documentation files (the "Software"), to deal in the Software
//! without restriction, including without limitation the rights to use, copy, modify,
//! merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//! permit persons to whom the Software is furnished to do so, subject to the following
//! conditions:
//!
//! The above copyright notice and this permission notice shall be included in all copies
//! or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//! INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//! PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE COPYRIGHT HOLDER(S) OR
//! AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//! CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//! OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use super::registers::RegisterIo;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use nv_rs_abi::NvStatus;

/// `NV_PGC6_SCI_SW_INTR0_STATUS_CURR`; bit 1 is set by devinit (`gf100_devinit_preinit`).
pub const REG_POSTED: u32 = 0x2_240c;
pub const POSTED_BIT: u32 = 1 << 1;

/// True when a `REG_POSTED` (`0x2240c`) readback is valid (not a PCIe bus-loss or PRI fault word)
/// and has `POSTED_BIT` set.
pub const fn is_posted(value: u32) -> bool {
    !super::bar0_poll::is_pri_fault_word(value) && value & POSTED_BIT != 0
}
/// BAR0 PROM window (`nvbios_prom_read`), 1 MiB.
pub const PROM_BASE: u32 = 0x30_0000;
pub const PROM_WINDOW: u32 = 0x10_0000;
/// BAR0 mirror of PCI config `0x50`; bit 0 = ROM shadow (`nvkm_pci_rom_shadow`).
pub const PCI_ROM_SHADOW_REG: u32 = 0x8_8050;
/// IFR header signature "NVGI" (`NV_PBUS_IFR_FMT_FIXED0_SIGNATURE_VALUE`).
pub const IFR_SIGNATURE: u32 = 0x4947_564e;
/// FBPA register that reads a PRI fault word (`0xbadf3000`) while the memory controller is
/// untrained; logged after DEVINIT.
pub const REG_FBPA_PROBE: u32 = 0x10_f20c;
/// `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`; reads 0 while the memory controller is untrained.
pub const REG_LOCAL_MEMORY_RANGE: u32 = 0x10_0ce0;

const PMC_ENABLE: u32 = 0x200;
const PMC_ENABLE_PMU: u32 = 0x2000;
const PMU: u32 = 0x10_a000;
const MAX_IMAGES: u32 = 16;
/// PMU table application types (`nvbios_pmuRm` callers).
pub const PMU_APP_PRE_OS: u8 = 0x01;
pub const PMU_APP_DEVINIT: u8 = 0x04;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    NoImage,
    NoBit,
    NoBitI,
    NoPmuApp(u8),
    OutOfBounds(u32),
    Io(NvStatus),
    ScrubTimeout,
    DevinitTimeout,
    /// `PCI_ROM_SHADOW_REG` did not read back the saved value after two writes.
    RomShadowRestore,
}

impl Error {
    /// Compact code for kernel log notes.
    pub const fn code(self) -> u32 {
        match self {
            Self::NoImage => 1,
            Self::NoBit => 2,
            Self::NoBitI => 3,
            Self::NoPmuApp(t) => 0x400 | t as u32,
            Self::OutOfBounds(_) => 5,
            Self::Io(_) => 6,
            Self::ScrubTimeout => 7,
            Self::DevinitTimeout => 8,
            Self::RomShadowRestore => 9,
        }
    }
}

impl From<NvStatus> for Error {
    fn from(s: NvStatus) -> Self {
        Self::Io(s)
    }
}

/// One expansion-ROM image (`struct nvbios_image`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Image {
    pub base: u32,
    pub size: u32,
    pub kind: u8,
    pub last: bool,
}

fn rd16_with<F: FnMut(u32) -> Option<u8>>(rd: &mut F, a: u32) -> Option<u16> {
    Some(u16::from_le_bytes([rd(a)?, rd(a.checked_add(1)?)?]))
}

fn rd32_with<F: FnMut(u32) -> Option<u8>>(rd: &mut F, a: u32) -> Option<u32> {
    Some(u32::from_le_bytes([
        rd(a)?,
        rd(a.checked_add(1)?)?,
        rd(a.checked_add(2)?)?,
        rd(a.checked_add(3)?)?,
    ]))
}

/// `nvbios_imagen` on raw (unremapped) addresses: ROM signature, PCIR, then NPDE for
/// anything but the NVIDIA-specific `0x70` image.
pub fn image_at<F: FnMut(u32) -> Option<u8>>(rd: &mut F, base: u32) -> Option<Image> {
    match rd16_with(rd, base)? {
        0xaa55 | 0xbb77 | 0x4e56 => {}
        _ => return None,
    }
    let ptr = rd16_with(rd, base.checked_add(0x18)?)?;
    if ptr == 0 {
        return None;
    }
    let pcir = base.checked_add(u32::from(ptr))?;
    match rd32_with(rd, pcir)? {
        0x5249_4350 | 0x5349_4752 | 0x5344_504e => {}
        _ => return None,
    }
    let hdr = u32::from(rd16_with(rd, pcir.checked_add(0x0a)?)?);
    let mut size = u32::from(rd16_with(rd, pcir.checked_add(0x10)?)?) * 512;
    let kind = rd(pcir.checked_add(0x14)?)?;
    let mut last = rd(pcir.checked_add(0x15)?)? & 0x80 != 0;
    if kind != 0x70 {
        let npde = pcir.checked_add(hdr)?.checked_add(0x0f)? & !0x0f;
        if rd32_with(rd, npde) == Some(0x4544_504e) {
            size = u32::from(rd16_with(rd, npde.checked_add(0x08)?)?) * 512;
            last = rd(npde.checked_add(0x0a)?)? & 0x80 != 0;
        }
    } else {
        last = true;
    }
    if size == 0 {
        return None;
    }
    Some(Image {
        base,
        size,
        kind,
        last,
    })
}

/// Total length of the image chain starting at 0, as `shadow_image` fetches it.
pub fn rom_extent<F: FnMut(u32) -> Option<u8>>(rd: &mut F, limit: u32) -> Option<u32> {
    let mut base = 0u32;
    let mut n = 0u32;
    loop {
        let img = image_at(rd, base)?;
        let end = base.checked_add(img.size)?;
        if end > limit {
            return None;
        }
        base = end;
        n += 1;
        if img.last || n >= MAX_IMAGES {
            return Some(base);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitEntry {
    pub id: u8,
    pub version: u8,
    pub length: u16,
    pub offset: u32,
}

/// One PMU application from the BIT `'p'` table (`struct nvbios_pmuR`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmuApp {
    pub boot_addr_pmu: u32,
    pub boot_addr: u32,
    pub boot_size: u32,
    pub code_addr_pmu: u32,
    pub code_addr: u32,
    pub code_size: u32,
    pub init_addr_pmu: u32,
    pub data_addr_pmu: u32,
    pub data_addr: u32,
    pub data_size: u32,
    pub args_addr_pmu: u32,
}

/// A shadowed VBIOS with nouveau's address remapping (`nvbios_addr`).
pub struct Rom<'a> {
    data: &'a [u8],
    pub image0_size: u32,
    pub imaged_addr: u32,
    pub bit_offset: u32,
}

impl<'a> Rom<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self, Error> {
        let mut raw = |a: u32| data.get(a as usize).copied();
        let img0 = image_at(&mut raw, 0).ok_or(Error::NoImage)?;
        let mut imaged_addr = 0;
        let mut cur = img0;
        let mut n = 1u32;
        while !cur.last && n < MAX_IMAGES {
            let Some(next_base) = cur.base.checked_add(cur.size) else {
                break;
            };
            let Some(next) = image_at(&mut raw, next_base) else {
                break;
            };
            if next.kind == 0xe0 {
                imaged_addr = next.base;
                break;
            }
            cur = next;
            n += 1;
        }
        let bit_offset = find_bit(data);
        Ok(Self {
            data,
            image0_size: img0.size,
            imaged_addr,
            bit_offset,
        })
    }

    fn addr(&self, addr: u32, size: u32) -> Result<usize, Error> {
        let mut a = addr;
        if a >= self.image0_size && self.imaged_addr != 0 {
            a -= self.image0_size;
            a = a
                .checked_add(self.imaged_addr)
                .ok_or(Error::OutOfBounds(addr))?;
        }
        let end = a.checked_add(size).ok_or(Error::OutOfBounds(addr))?;
        if end as usize > self.data.len() {
            return Err(Error::OutOfBounds(addr));
        }
        Ok(a as usize)
    }

    pub fn rd08(&self, addr: u32) -> Result<u8, Error> {
        let a = self.addr(addr, 1)?;
        Ok(self.data[a])
    }

    pub fn rd16(&self, addr: u32) -> Result<u16, Error> {
        let a = self.addr(addr, 2)?;
        Ok(u16::from_le_bytes([self.data[a], self.data[a + 1]]))
    }

    pub fn rd32(&self, addr: u32) -> Result<u32, Error> {
        let a = self.addr(addr, 4)?;
        Ok(u32::from_le_bytes([
            self.data[a],
            self.data[a + 1],
            self.data[a + 2],
            self.data[a + 3],
        ]))
    }

    /// `bit_entry`.
    pub fn bit_entry(&self, id: u8) -> Result<Option<BitEntry>, Error> {
        if self.bit_offset == 0 {
            return Err(Error::NoBit);
        }
        let b = self.bit_offset;
        let entries = self.rd08(checked_off(b, 10)?)?;
        let step = u32::from(self.rd08(checked_off(b, 9)?)?);
        let mut entry = checked_off(b, 12)?;
        for _ in 0..entries {
            if self.rd08(entry)? == id {
                return Ok(Some(BitEntry {
                    id,
                    version: self.rd08(checked_off(entry, 1)?)?,
                    length: self.rd16(checked_off(entry, 2)?)?,
                    offset: u32::from(self.rd16(checked_off(entry, 4)?)?),
                }));
            }
            entry = checked_off(entry, step)?;
        }
        Ok(None)
    }

    /// `nvbios_pmuRm`.
    pub fn pmu_app(&self, kind: u8) -> Result<Option<PmuApp>, Error> {
        let Some(p) = self.bit_entry(b'p')? else {
            return Ok(None);
        };
        if p.version != 2 || p.length < 4 {
            return Ok(None);
        }
        let table = self.rd32(p.offset)?;
        if table == 0 {
            return Ok(None);
        }
        let ver = self.rd08(table)?;
        if ver != 1 {
            return Err(Error::OutOfBounds(table));
        }
        let hdr = u32::from(self.rd08(checked_off(table, 1)?)?);
        let len = u32::from(self.rd08(checked_off(table, 2)?)?);
        let cnt = u32::from(self.rd08(checked_off(table, 3)?)?);
        if len < 6 {
            return Err(Error::OutOfBounds(table));
        }
        let entries_base = checked_off(table, hdr)?;
        for idx in 0..cnt {
            let off = idx.checked_mul(len).ok_or(Error::OutOfBounds(table))?;
            let e = checked_off(entries_base, off)?;
            let etype = self.rd08(e)?;
            let edata = self.rd32(checked_off(e, 2)?)?;
            if etype != kind || edata == 0 {
                continue;
            }
            let d = edata;
            let boot_addr = checked_off(d, 0x30)?;
            let boot_lo = self.rd32(checked_off(d, 0x18)?)?;
            let boot_size = self
                .rd32(checked_off(d, 0x1c)?)?
                .checked_sub(boot_lo)
                .ok_or(Error::OutOfBounds(d))?;
            let boot_addr_pmu = self
                .rd32(checked_off(d, 0x10)?)?
                .checked_add(boot_lo)
                .ok_or(Error::OutOfBounds(d))?;
            let code_addr_pmu = boot_addr_pmu
                .checked_add(boot_size)
                .ok_or(Error::OutOfBounds(d))?;
            return Ok(Some(PmuApp {
                init_addr_pmu: self.rd32(checked_off(d, 0x08)?)?,
                args_addr_pmu: self.rd32(checked_off(d, 0x0c)?)?,
                boot_addr,
                boot_addr_pmu,
                boot_size,
                code_addr: boot_addr
                    .checked_add(boot_size)
                    .ok_or(Error::OutOfBounds(d))?,
                code_addr_pmu,
                code_size: self.rd32(checked_off(d, 0x20)?)?,
                data_addr: boot_addr
                    .checked_add(self.rd32(checked_off(d, 0x24)?)?)
                    .ok_or(Error::OutOfBounds(d))?,
                data_addr_pmu: self.rd32(checked_off(d, 0x28)?)?,
                data_size: self.rd32(checked_off(d, 0x2c)?)?,
            }));
        }
        Ok(None)
    }
}

fn checked_off(base: u32, off: u32) -> Result<u32, Error> {
    base.checked_add(off).ok_or(Error::OutOfBounds(base))
}

/// `nvbios_findstr(data, size, "\xff\xb8BIT", 5)`; 0 = not found.
fn find_bit(data: &[u8]) -> u32 {
    const SIG: [u8; 5] = [0xff, 0xb8, b'B', b'I', b'T'];
    if data.len() < SIG.len() {
        return 0;
    }
    let mut i = 0usize;
    while i + SIG.len() <= data.len() {
        if data[i] == SIG[0]
            && data[i + 1] == SIG[1]
            && data[i + 2] == SIG[2]
            && data[i + 3] == SIG[3]
            && data[i + 4] == SIG[4]
        {
            return i as u32;
        }
        i += 1;
    }
    0
}

/// Everything `gm200_devinit_post` needs, validated before any register write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub devinit: PmuApp,
    pub preos: Option<PmuApp>,
    /// Error encountered while parsing the optional PRE_OS descriptor, if any; mode 2 ignores
    /// it so an invalid PRE_OS entry cannot block DEVINIT.
    pub preos_err: Option<Error>,
    /// BIT `'I'` +0x14/+0x16: tables used by script opcodes.
    pub tables: (u32, u32),
    /// BIT `'I'` +0x18/+0x1a: boot scripts.
    pub scripts: (u32, u32),
}

pub fn plan(rom: &Rom<'_>) -> Result<Plan, Error> {
    let i = rom.bit_entry(b'I')?.ok_or(Error::NoBitI)?;
    if i.version != 1 || i.length < 0x1c {
        return Err(Error::NoBitI);
    }
    let devinit = rom
        .pmu_app(PMU_APP_DEVINIT)?
        .ok_or(Error::NoPmuApp(PMU_APP_DEVINIT))?;
    let (preos, preos_err) = match rom.pmu_app(PMU_APP_PRE_OS) {
        Ok(app) => (app, None),
        Err(e) => (None, Some(e)),
    };
    let tables = (
        u32::from(rom.rd16(i.offset + 0x14)?),
        u32::from(rom.rd16(i.offset + 0x16)?),
    );
    let scripts = (
        u32::from(rom.rd16(i.offset + 0x18)?),
        u32::from(rom.rd16(i.offset + 0x1a)?),
    );
    // Touch every byte the upload will read, so a truncated ROM fails here, not halfway
    // through the PMU upload. (PRE_OS is checked by `post` when it is to run.)
    preflight_app(rom, &devinit)?;
    preflight_span(rom, tables.0, tables.1)?;
    preflight_span(rom, scripts.0, scripts.1)?;
    Ok(Plan {
        devinit,
        preos,
        preos_err,
        tables,
        scripts,
    })
}

/// Writes `saved` back to `PCI_ROM_SHADOW_REG` and reads it back; one retry. A write that is
/// reported as issued is not proof that the device took it, and a PRI fault word never equals a
/// valid `saved` (the caller rejects a faulted baseline before clearing bit 0).
pub fn restore_rom_shadow<I: RegisterIo>(io: &mut I, saved: u32) -> Result<(), Error> {
    for _ in 0..2 {
        if io.write32(PCI_ROM_SHADOW_REG, saved).is_ok()
            && io.read32(PCI_ROM_SHADOW_REG) == Ok(saved)
        {
            return Ok(());
        }
    }
    Err(Error::RomShadowRestore)
}

/// True when the memory controller looks trained: `REG_FBPA_PROBE` is not a PRI fault word and
/// `REG_LOCAL_MEMORY_RANGE` is neither 0 nor a fault word. Used when a DEVINIT launch on this
/// device was never acknowledged and the GPU now reports POSTED.
pub fn memory_controller_ready<I: RegisterIo>(io: &mut I) -> bool {
    let fbpa = io.read32(REG_FBPA_PROBE);
    let range = io.read32(REG_LOCAL_MEMORY_RANGE);
    matches!((fbpa, range), (Ok(f), Ok(r))
        if !super::bar0_poll::is_pri_fault_word(f)
            && r != 0
            && !super::bar0_poll::is_pri_fault_word(r))
}

/// Number of devices [`DeviceNotes`] can track at once (matches `gpu_registry` 32-GPU cap).
pub const DEVICE_NOTE_SLOTS: usize = 32;

/// Per-device notes that outlive one open (keyed by a nonzero device token such as the PCI
/// device pointer), each with a `u32` payload. Callers serialize access per key; distinct keys
/// claim distinct slots atomically.
pub struct DeviceNotes {
    keys: [AtomicUsize; DEVICE_NOTE_SLOTS],
    values: [AtomicU32; DEVICE_NOTE_SLOTS],
}

impl Default for DeviceNotes {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceNotes {
    pub const fn new() -> Self {
        Self {
            keys: [const { AtomicUsize::new(0) }; DEVICE_NOTE_SLOTS],
            values: [const { AtomicU32::new(0) }; DEVICE_NOTE_SLOTS],
        }
    }

    fn slot(&self, key: usize) -> Option<usize> {
        self.keys
            .iter()
            .position(|k| key != 0 && k.load(Ordering::Acquire) == key)
    }

    /// Records `value` for `key`; false when `key` is 0 or every slot is taken.
    pub fn set(&self, key: usize, value: u32) -> bool {
        if key == 0 {
            return false;
        }
        if let Some(i) = self.slot(key) {
            self.values[i].store(value, Ordering::Release);
            return true;
        }
        for (i, k) in self.keys.iter().enumerate() {
            if k.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                // Only this key's caller reads the slot until it is cleared again.
                self.values[i].store(value, Ordering::Release);
                return true;
            }
        }
        false
    }

    pub fn get(&self, key: usize) -> Option<u32> {
        self.slot(key)
            .map(|i| self.values[i].load(Ordering::Acquire))
    }

    pub fn clear(&self, key: usize) {
        if let Some(i) = self.slot(key) {
            self.keys[i].store(0, Ordering::Release);
        }
    }
}

fn mask<I: RegisterIo>(io: &mut I, reg: u32, clear: u32, set: u32) -> Result<(), Error> {
    let v = io.read32(reg)?;
    if super::bar0_poll::is_pri_fault_word(v) {
        if clear == 0 && set == 0 {
            return Ok(());
        }
        return Err(Error::Io(NvStatus(0xffff)));
    }
    io.write32(reg, (v & !clear) | set)?;
    Ok(())
}

/// `nvkm_falcon_reset` for the GM200 PMU: `gm200_flcn_disable` then `gm200_flcn_enable`.
pub fn pmu_falcon_reset<I: RegisterIo, D: FnMut(u32)>(
    io: &mut I,
    delay_us: &mut D,
) -> Result<(), Error> {
    mask(io, PMU + 0x048, 0x3, 0)?;
    io.write32(PMU + 0x014, 0xffff_ffff)?;
    mask(io, PMC_ENABLE, PMC_ENABLE_PMU, 0)?;
    let _ = io.read32(PMC_ENABLE)?;
    mask(io, PMC_ENABLE, PMC_ENABLE_PMU, PMC_ENABLE_PMU)?;
    let _ = io.read32(PMC_ENABLE)?;
    mask(io, PMU + 0x040, 0, 0)?;
    let mut scrubbed = false;
    for _ in 0..100 {
        let status = io.read32(PMU + 0x10c)?;
        if status == u32::MAX {
            return Err(Error::Io(NvStatus(0xffff)));
        }
        // Reject PRI fault words (e.g. 0xbadf_5000 has bits 2:1 clear).
        if !super::bar0_poll::is_pri_fault_word(status) && status & 0x6 == 0 {
            scrubbed = true;
            break;
        }
        delay_us(100);
    }
    if !scrubbed {
        return Err(Error::ScrubTimeout);
    }
    let boot0 = io.read32(0)?;
    io.write32(PMU + 0x084, boot0)?;
    Ok(())
}

fn pmu_code<I: RegisterIo>(
    rom: &Rom<'_>,
    io: &mut I,
    pmu: u32,
    img: u32,
    len: u32,
    sec: bool,
) -> Result<(), Error> {
    if (pmu & 3) != 0 {
        return Err(Error::OutOfBounds(pmu));
    }
    io.write32(
        PMU + 0x180,
        0x0100_0000 | if sec { 0x1000_0000 } else { 0 } | pmu,
    )?;
    let mut i = 0u32;
    while i < len {
        let addr = pmu.wrapping_add(i);
        if i == 0 || (addr & 0xff) == 0 {
            io.write32(PMU + 0x188, addr >> 8)?;
        }
        io.write32(PMU + 0x184, rom.rd32(img + i)?)?;
        i += 4;
    }
    while (pmu.wrapping_add(i) & 0xff) != 0 {
        io.write32(PMU + 0x184, 0)?;
        i += 4;
    }
    Ok(())
}

fn pmu_data<I: RegisterIo>(
    rom: &Rom<'_>,
    io: &mut I,
    pmu: u32,
    img: u32,
    len: u32,
) -> Result<(), Error> {
    io.write32(PMU + 0x1c0, 0x0100_0000 | pmu)?;
    let mut i = 0u32;
    while i < len {
        io.write32(PMU + 0x1c4, rom.rd32(img + i)?)?;
        i += 4;
    }
    Ok(())
}

fn pmu_args<I: RegisterIo>(io: &mut I, argp: u32, argi: u32) -> Result<u32, Error> {
    io.write32(PMU + 0x1c0, argp)?;
    let base = io.read32(PMU + 0x1c4)?;
    if super::bar0_poll::is_pri_fault_word(base) {
        return Err(Error::Io(NvStatus(0xffff)));
    }
    io.write32(PMU + 0x1c0, base.wrapping_add(argi))?;
    let ptr = io.read32(PMU + 0x1c4)?;
    if super::bar0_poll::is_pri_fault_word(ptr) {
        return Err(Error::Io(NvStatus(0xffff)));
    }
    Ok(ptr)
}

fn pmu_exec<I: RegisterIo>(io: &mut I, init_addr: u32) -> Result<(), Error> {
    io.write32(PMU + 0x104, init_addr)?;
    io.write32(PMU + 0x10c, 0)?;
    io.write32(PMU + 0x100, 0x2)?;
    Ok(())
}

fn pmu_upload<I: RegisterIo>(rom: &Rom<'_>, io: &mut I, app: &PmuApp) -> Result<(), Error> {
    pmu_code(
        rom,
        io,
        app.boot_addr_pmu,
        app.boot_addr,
        app.boot_size,
        false,
    )?;
    pmu_code(
        rom,
        io,
        app.code_addr_pmu,
        app.code_addr,
        app.code_size,
        true,
    )?;
    pmu_data(rom, io, app.data_addr_pmu, app.data_addr, app.data_size)
}

/// Reads the first byte and the complete final word of `len` bytes at `addr`, as the upload
/// will (it reads four bytes even when `len` is not a multiple of four); a span whose end
/// overflows is out of bounds.
fn preflight_span(rom: &Rom<'_>, addr: u32, len: u32) -> Result<(), Error> {
    if len == 0 {
        return Ok(());
    }
    let last = (len.div_ceil(4) - 1)
        .checked_mul(4)
        .and_then(|off| addr.checked_add(off))
        .ok_or(Error::OutOfBounds(addr))?;
    let _ = rom.rd32(last)?;
    let _ = rom.rd08(addr)?;
    Ok(())
}

/// The boot, code and data payloads of a PMU application.
fn preflight_app(rom: &Rom<'_>, app: &PmuApp) -> Result<(), Error> {
    if (app.boot_addr_pmu & 3) != 0 {
        return Err(Error::OutOfBounds(app.boot_addr_pmu));
    }
    if (app.code_addr_pmu & 3) != 0 {
        return Err(Error::OutOfBounds(app.code_addr_pmu));
    }
    preflight_span(rom, app.boot_addr, app.boot_size)?;
    preflight_span(rom, app.code_addr, app.code_size)?;
    preflight_span(rom, app.data_addr, app.data_size)
}

/// What happened to the optional PRE_OS application once DEVINIT had completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreOs {
    /// Not requested, or the VBIOS has no PRE_OS application.
    NotRun,
    /// Started and left running (nouveau does not wait for it either).
    Started,
    /// The PMU reset, upload or start failed. DEVINIT had already completed, so this is
    /// reported separately; the PMU is left in an unknown state for its next owner to reset.
    Failed(Error),
}

/// `gm200_devinit_post(init, post = true)`: upload DEVINIT + tables + scripts to the PMU,
/// run it, and wait up to 2 s for `0x10a040` bit 13. With `run_preos`, also start the
/// PRE_OS application afterwards (`gm200_devinit_preos`), without waiting.
///
/// `Err` means DEVINIT did not complete (or a requested PRE_OS failed preflight before any
/// write). A PRE_OS failure after DEVINIT completed is `Ok(PreOs::Failed(_))`.
pub fn post<I: RegisterIo, D: FnMut(u32)>(
    rom: &Rom<'_>,
    plan: &Plan,
    io: &mut I,
    delay_us: &mut D,
    run_preos: bool,
) -> Result<PreOs, Error> {
    // A requested PRE_OS is checked before the first PMU write; an unused one is not.
    if run_preos {
        if let Some(preos) = &plan.preos {
            preflight_app(rom, preos)?;
        }
    }
    let app = &plan.devinit;
    pmu_falcon_reset(io, delay_us)?;
    pmu_upload(rom, io, app)?;

    let pmu = pmu_args(io, app.args_addr_pmu.wrapping_add(0x08), 0x08)?;
    pmu_data(rom, io, pmu, plan.tables.0, plan.tables.1)?;
    let pmu = pmu_args(io, app.args_addr_pmu.wrapping_add(0x08), 0x10)?;
    pmu_data(rom, io, pmu, plan.scripts.0, plan.scripts.1)?;

    io.write32(PMU + 0x040, 0x0000_5000)?;
    pmu_exec(io, app.init_addr_pmu)?;
    let mut done = false;
    for _ in 0..20_000 {
        let status = io.read32(PMU + 0x040)?;
        if status == u32::MAX {
            return Err(Error::Io(NvStatus(0xffff)));
        }
        // Reject PRI fault words (0xffff_ffff and e.g. 0xbadf_2000 both have bit 13 set).
        if !super::bar0_poll::is_pri_fault_word(status) && status & 0x2000 != 0 {
            done = true;
            break;
        }
        delay_us(100);
    }
    if !done {
        return Err(Error::DevinitTimeout);
    }

    let Some(preos) = plan.preos.filter(|_| run_preos) else {
        return Ok(PreOs::NotRun);
    };
    let started = pmu_falcon_reset(io, delay_us)
        .and_then(|()| pmu_upload(rom, io, &preos))
        .and_then(|()| pmu_exec(io, preos.init_addr_pmu));
    Ok(match started {
        Ok(()) => PreOs::Started,
        Err(e) => PreOs::Failed(e),
    })
}

#[cfg(test)]
#[path = "gm200_devinit_tests.rs"]
mod tests;
