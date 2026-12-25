//! GP100 BIT `C` v2 clock tables: clock domains (+0x08), clock programming
//! (+0x0c), FLL descriptors (+0x10), VIN descriptors (+0x14) and frequency
//! controllers (+0x18).
//!
//! Field layouts are nvgpu's 1.x tables. What differs from GP107:
//! - The clocks table uses HAL 1 with ten domains. GP107 uses HAL 2 with
//!   nine (nvgpu's GP10x table has the same nine); the HAL 1 domain
//!   identities are not public, so domains are reported by index and usage
//!   only. The frequency controllers name GPC0..5 on domain 0, XBAR on 1,
//!   LTC on 2 and SYS on 4 (nvgpu `PARAM0_ID`), which is the best hint.
//! - Clock programs carry two VF entries (GP107: one).
//! - Six GPC FLLs share domain 0; FLLs also clock domains 1, 2 and 4.
//! - Frequency controllers have 34-byte (86.00.41) or 42-byte (86.00.4d)
//!   records and use more nvgpu parameters than GP107's.

use super::gp100_vbios_tables::{table_v10, u16_at, u32_at, Error, Gp100Rom, Result, Table};

pub const DOMAIN_COUNT: usize = 10;
const DOMAIN_BYTES: usize = 9;
const PROGRAM_BYTES: usize = 13 + 4 * 3 + 2 * 2;
const MAX_PROGRAMS: usize = 64;
const MAX_FLLS: usize = 32;
const MAX_VINS: usize = 32;
const MAX_CONTROLLERS: usize = 32;

/// An unused clock program on both images: no flags or frequency, PLL
/// index 0xff, no slaves, no VF entries.
const BLANK_PROGRAM: [u8; PROGRAM_BYTES] = [
    0, 0, 0, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0, 0, 0xff, 0, 0, 0xff, 0, 0, 0xff, 0, 0, 0xff,
    0xff, 0xff, 0xff,
];
/// An unused FLL descriptor on both images.
const BLANK_FLL: [u8; 15] = [0, 0, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0, 0];

/// nvgpu clocks table entry usage (`FLAGS0_USAGE`).
pub const FIXED: u8 = 0;
pub const MASTER: u8 = 1;
pub const SLAVE: u8 = 2;

/// nvgpu clock programming entry type (`FLAGS0_TYPE`).
pub const MASTER_RATIO: u8 = 0;
pub const MASTER_TABLE: u8 = 1;
pub const PROGRAM_SLAVE: u8 = 2;

/// nvgpu clock programming source (`FLAGS0_SOURCE`).
pub const SOURCE_PLL: u8 = 0;
pub const SOURCE_ONE_SOURCE: u8 = 1;
pub const SOURCE_FLL: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockDomain {
    pub index: u8,
    pub usage: u8,
    /// Programs `first..=last` (masters and slaves).
    pub programs: Option<(u8, u8)>,
    /// Slaves: the master domain index.
    pub master: Option<u8>,
    /// Fixed domains: frequency in MHz (param1 bits 15:0).
    pub fixed_mhz: Option<u16>,
    /// param2 low byte: noise-unaware (bits 3:0) and noise-aware (7:4)
    /// ordering indices.
    pub ordering: u8,
}

/// The clocks table (nvgpu `vbios_clocks_table_1x`).
#[derive(Clone, Copy, Debug)]
pub struct ClockDomains {
    domains: [ClockDomain; DOMAIN_COUNT],
    pub hal: u8,
    pub sampling_period_ms: u16,
}

impl ClockDomains {
    pub fn from_rom(rom: &Gp100Rom<'_>) -> Result<Self> {
        let table = Table::ClockDomains;
        let data = rom.clock_table(table, 0x08)?;
        let (header, body, _) = table_v10(table, data, 7, &[DOMAIN_BYTES as u8], 32)?;
        if header[4] != 1 || body.len() != DOMAIN_COUNT * DOMAIN_BYTES {
            return Err(Error::Header(table));
        }
        let usage_of = |index: u8| {
            body.get(usize::from(index) * DOMAIN_BYTES)
                .map(|b| b & 0x1f)
        };
        let mut domains = [ClockDomain {
            index: 0,
            usage: 0,
            programs: None,
            master: None,
            fixed_mhz: None,
            ordering: 0,
        }; DOMAIN_COUNT];
        for (index, (record, out)) in body
            .as_chunks::<DOMAIN_BYTES>()
            .0
            .iter()
            .zip(&mut domains)
            .enumerate()
        {
            let bad = Error::Record(table, index as u8);
            let usage = record[0] & 0x1f;
            // flags0 bits 7:5 and param2 bits 15:8 are clear on both images.
            if record[0] >> 5 != 0 || record[8] != 0 {
                return Err(bad);
            }
            let range = (record[1], record[2]);
            let param1 = u32_at(record, 3);
            *out = ClockDomain {
                index: index as u8,
                usage,
                programs: None,
                master: None,
                fixed_mhz: None,
                ordering: record[7],
            };
            match usage {
                FIXED => {
                    if range != (0xff, 0xff) || param1 & 0xffff == 0 || param1 >> 16 != 0 {
                        return Err(bad);
                    }
                    out.fixed_mhz = Some(param1 as u16);
                }
                // P100 masters have no factory OC delta (param1 zero).
                MASTER => {
                    if range.0 > range.1 || param1 != 0 {
                        return Err(bad);
                    }
                    out.programs = Some(range);
                }
                SLAVE => {
                    let master = record[3] & 0x0f;
                    if range.0 > range.1 || param1 & !0x0f != 0 {
                        return Err(bad);
                    }
                    if usage_of(master) != Some(MASTER) {
                        return Err(Error::Reference(table, index as u8));
                    }
                    out.programs = Some(range);
                    out.master = Some(master);
                }
                _ => return Err(bad),
            }
        }
        Ok(Self {
            domains,
            hal: header[4],
            sampling_period_ms: u16_at(header, 5),
        })
    }

    pub fn domains(&self) -> &[ClockDomain; DOMAIN_COUNT] {
        &self.domains
    }

    pub fn get(&self, index: u8) -> Option<&ClockDomain> {
        self.domains.get(usize::from(index))
    }

    /// The domain whose program range holds `program`.
    pub fn owner(&self, program: u8) -> Option<&ClockDomain> {
        self.domains.iter().find(|d| {
            d.programs
                .is_some_and(|(first, last)| (first..=last).contains(&program))
        })
    }

    pub fn count(&self, usage: u8) -> usize {
        self.domains.iter().filter(|d| d.usage == usage).count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlaveEntry {
    pub domain: u8,
    /// Master-ratio: ratio (bits 7:0). Master-table: frequency in MHz
    /// (bits 13:0).
    pub param: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfEntry {
    pub vfe_equation: u8,
    /// nvgpu `PARAM0_FLL_GAIN_VFE_IDX`.
    pub gain_equation: u8,
}

/// A clock programming entry (nvgpu `vbios_clock_programming_table_1x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockProgram {
    pub index: u8,
    pub kind: u8,
    pub source: u8,
    pub ovoc: bool,
    pub max_mhz: u16,
    /// PLL index (param0) and PLL frequency step (param1).
    pub param0: u8,
    pub param1: u8,
    /// Bytes 5..13, reserved in nvgpu. Nonzero only in the P100 FLL
    /// programs; meaning unknown.
    pub reserved: [u8; 8],
    pub slaves: [SlaveEntry; 4],
    /// Two VF entries on P100. That they follow the two voltage rails is
    /// inferred, not known.
    pub vf: [VfEntry; 2],
}

pub struct ClockPrograms {
    programs: [ClockProgram; MAX_PROGRAMS],
    count: u8,
}

impl ClockPrograms {
    /// Parse the programs and check them against the domains that own them.
    pub fn from_rom(rom: &Gp100Rom<'_>, domains: &ClockDomains) -> Result<Self> {
        let table = Table::ClockPrograms;
        let data = rom.clock_table(table, 0x0c)?;
        let &[0x10, 8, 13, count, 3, 4, 2, 2, ..] = data else {
            return Err(Error::Header(table));
        };
        if count == 0 || usize::from(count) > MAX_PROGRAMS {
            return Err(Error::Header(table));
        }
        let body =
            super::gp100_vbios_tables::records(table, data, 8, PROGRAM_BYTES, usize::from(count))?;
        let empty = ClockProgram {
            index: 0,
            kind: 0,
            source: 0,
            ovoc: false,
            max_mhz: 0,
            param0: 0,
            param1: 0,
            reserved: [0; 8],
            slaves: [SlaveEntry {
                domain: 0,
                param: 0,
            }; 4],
            vf: [VfEntry {
                vfe_equation: 0,
                gain_equation: 0,
            }; 2],
        };
        let mut programs = [empty; MAX_PROGRAMS];
        for (index, (record, out)) in body
            .as_chunks::<PROGRAM_BYTES>()
            .0
            .iter()
            .zip(&mut programs)
            .enumerate()
        {
            let index = index as u8;
            let bad = Error::Record(table, index);
            let slave = |n: usize| SlaveEntry {
                domain: record[13 + 3 * n],
                param: u16_at(record, 14 + 3 * n),
            };
            let vf = |n: usize| VfEntry {
                vfe_equation: record[25 + 2 * n],
                gain_equation: record[26 + 2 * n],
            };
            *out = ClockProgram {
                index,
                kind: record[0] & 0x0f,
                source: (record[0] >> 4) & 7,
                ovoc: record[0] & 0x80 != 0,
                max_mhz: u16_at(record, 1),
                param0: record[3],
                param1: record[4],
                reserved: record[5..13].try_into().unwrap_or([0; 8]),
                slaves: [slave(0), slave(1), slave(2), slave(3)],
                vf: [vf(0), vf(1)],
            };
            let Some(owner) = domains.owner(index) else {
                // Programs no domain owns are blank.
                if !crate::le::idx::eq(record, &BLANK_PROGRAM) {
                    return Err(bad);
                }
                continue;
            };
            let program = *out;
            let is_slave_domain = owner.usage == SLAVE;
            if (program.kind == PROGRAM_SLAVE) != is_slave_domain
                || program.kind > PROGRAM_SLAVE
                || program.source > SOURCE_FLL
                || program.max_mhz == 0
                || program.param1 != 0
                || (program.source != SOURCE_FLL && !crate::le::idx::eq(&program.reserved, &[0; 8]))
            {
                return Err(bad);
            }
            for entry in program.slaves {
                if entry.domain == u8::MAX {
                    if entry.param != 0 {
                        return Err(bad);
                    }
                    continue;
                }
                // Only masters name slaves, and only their own.
                let target = domains
                    .get(entry.domain)
                    .ok_or(Error::Reference(table, index))?;
                if program.kind == PROGRAM_SLAVE || target.master != Some(owner.index) {
                    return Err(Error::Reference(table, index));
                }
                let mask = if program.kind == MASTER_RATIO {
                    0x00ff
                } else {
                    0x3fff
                };
                if entry.param == 0 || entry.param & !mask != 0 {
                    return Err(bad);
                }
            }
            if program.kind == PROGRAM_SLAVE
                && program
                    .vf
                    .iter()
                    .any(|vf| vf.vfe_equation != u8::MAX || vf.gain_equation != u8::MAX)
            {
                return Err(bad);
            }
        }
        // Every master and slave program range lies inside the table.
        for domain in domains.domains() {
            if let Some((_, last)) = domain.programs {
                if last >= count {
                    return Err(Error::Reference(Table::ClockDomains, domain.index));
                }
            }
        }
        Ok(Self { programs, count })
    }

    pub fn programs(&self) -> &[ClockProgram] {
        &self.programs[..usize::from(self.count)]
    }

    /// Every VFE equation index the programs name.
    pub fn vfe_equations(&self) -> impl Iterator<Item = u8> + '_ {
        self.programs()
            .iter()
            .flat_map(|p| p.vf)
            .flat_map(|vf| [vf.vfe_equation, vf.gain_equation])
            .filter(|index| *index != u8::MAX)
    }

    /// The source of the programs of `domain` when they all agree.
    pub fn domain_source(&self, domain: &ClockDomain) -> Option<u8> {
        let (first, last) = domain.programs?;
        let sources = self
            .programs()
            .get(usize::from(first)..=usize::from(last))?;
        let source = sources.first()?.source;
        sources.iter().all(|p| p.source == source).then_some(source)
    }
}

/// An FLL descriptor (nvgpu `fll_descriptor_entry_10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fll {
    pub index: u8,
    pub domain: u8,
    pub device_id: u8,
    pub lut_params: u16,
    pub vin_logic: u8,
    pub vin_sram: u8,
    pub fll_params: u16,
    pub min_freq_vfe_equation: u8,
    pub freq_controller: u8,
    pub ref_freq_mhz: u16,
    pub ffr_cutoff_mhz: u16,
}

impl Fll {
    /// nvgpu `NV_FLL_DESC_FLL_PARAMS_MDIV`.
    pub fn mdiv(&self) -> u8 {
        (self.fll_params & 0x1f) as u8
    }
}

pub struct FllTable {
    flls: [Option<Fll>; MAX_FLLS],
    count: u8,
    pub max_min_freq_mhz: u16,
}

impl FllTable {
    pub fn from_rom(
        rom: &Gp100Rom<'_>,
        domains: &ClockDomains,
        programs: &ClockPrograms,
        vins: &VinTable,
        controllers: &FreqControllers,
    ) -> Result<Self> {
        let table = Table::Fll;
        let data = rom.clock_table(table, 0x10)?;
        let (header, body, stride) = table_v10(table, data, 6, &[15], MAX_FLLS as u8)?;
        let mut flls = [None; MAX_FLLS];
        let mut ids = 0u32;
        for (index, record) in body.chunks_exact(stride).enumerate() {
            let index = index as u8;
            let bad = Error::Record(table, index);
            if record[0] == 0 {
                if !crate::le::idx::eq(record, &BLANK_FLL) {
                    return Err(bad);
                }
                continue;
            }
            let reference = Error::Reference(table, index);
            let fll = Fll {
                index,
                domain: record[1],
                device_id: record[2],
                lut_params: u16_at(record, 3),
                vin_logic: record[5],
                vin_sram: record[6],
                fll_params: u16_at(record, 7),
                min_freq_vfe_equation: record[9],
                freq_controller: record[10],
                ref_freq_mhz: u16_at(record, 11),
                ffr_cutoff_mhz: u16_at(record, 13),
            };
            // Type 1 only; fll_params bits 15:6 clear; MDIV and the
            // reference frequency nonzero.
            if record[0] != 1
                || fll.fll_params & !0x3f != 0
                || fll.mdiv() == 0
                || fll.ref_freq_mhz == 0
            {
                return Err(bad);
            }
            let id = 1u32.checked_shl(u32::from(fll.device_id)).ok_or(bad)?;
            if ids & id != 0 {
                return Err(bad);
            }
            ids |= id;
            // The domain is clocked by FLL programs.
            let domain = domains.get(fll.domain).ok_or(reference)?;
            if programs.domain_source(domain) != Some(SOURCE_FLL) {
                return Err(reference);
            }
            // The logic VIN senses VBIOS volt domain 0, the SRAM VIN domain 1.
            if vins.get(fll.vin_logic).is_none_or(|v| v.volt_domain != 0)
                || vins.get(fll.vin_sram).is_none_or(|v| v.volt_domain != 1)
            {
                return Err(reference);
            }
            // On both images every FLL has a controller on its domain whose
            // nvgpu controller ID equals the FLL device ID.
            if controllers
                .get(fll.freq_controller)
                .is_none_or(|c| c.domain != fll.domain || c.id != fll.device_id)
            {
                return Err(reference);
            }
            flls[usize::from(index)] = Some(fll);
        }
        let count = flls.iter().flatten().count() as u8;
        if count == 0 {
            return Err(Error::Header(table));
        }
        Ok(Self {
            flls,
            count,
            max_min_freq_mhz: u16_at(header, 4),
        })
    }

    pub fn flls(&self) -> impl Iterator<Item = &Fll> {
        self.flls.iter().flatten()
    }

    pub fn count(&self) -> u8 {
        self.count
    }

    pub fn count_on(&self, domain: u8) -> usize {
        self.flls().filter(|f| f.domain == domain).count()
    }

    pub fn vfe_equations(&self) -> impl Iterator<Item = u8> + '_ {
        self.flls()
            .map(|f| f.min_freq_vfe_equation)
            .filter(|index| *index != u8::MAX)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vin {
    pub index: u8,
    pub volt_domain: u8,
    pub device_id: u8,
}

/// VIN descriptors (nvgpu `vin_descriptor_header_10`/`entry_10`).
pub struct VinTable {
    vins: [Option<Vin>; MAX_VINS],
    count: u8,
    /// flags0: calibration revision (bits 2:0) and disable-control (bit 3).
    pub flags0: u8,
    pub vin_cal: u32,
}

impl VinTable {
    pub fn from_rom(rom: &Gp100Rom<'_>) -> Result<Self> {
        let table = Table::Vin;
        let data = rom.clock_table(table, 0x14)?;
        let (header, body, stride) = table_v10(table, data, 9, &[3], MAX_VINS as u8)?;
        // Calibration type V10 (flags0 bits 7:4 zero), as on both images.
        if header[4] >> 4 != 0 {
            return Err(Error::Header(table));
        }
        let mut vins = [None; MAX_VINS];
        let mut ids = 0u32;
        for (index, record) in body.chunks_exact(stride).enumerate() {
            let bad = Error::Record(table, index as u8);
            match record[0] {
                0 => continue,
                1 => {}
                _ => return Err(bad),
            }
            // VBIOS volt domain 0 or 1 of the split-rail HAL.
            let id = 1u32.checked_shl(u32::from(record[2])).ok_or(bad)?;
            if record[1] > 1 || ids & id != 0 {
                return Err(bad);
            }
            ids |= id;
            vins[index] = Some(Vin {
                index: index as u8,
                volt_domain: record[1],
                device_id: record[2],
            });
        }
        let count = vins.iter().flatten().count() as u8;
        if count == 0 {
            return Err(Error::Header(table));
        }
        Ok(Self {
            vins,
            count,
            flags0: header[4],
            vin_cal: u32_at(header, 5),
        })
    }

    pub fn is_active(&self, index: u8) -> bool {
        self.get(index).is_some()
    }

    pub fn get(&self, index: u8) -> Option<&Vin> {
        self.vins.get(usize::from(index))?.as_ref()
    }

    pub fn vins(&self) -> impl Iterator<Item = &Vin> {
        self.vins.iter().flatten()
    }

    pub fn count(&self) -> u8 {
        self.count
    }

    pub fn calibration_revision(&self) -> u8 {
        self.flags0 & 7
    }
}

/// A frequency controller (nvgpu `vbios_fct_1x_entry`). The 42-byte P100
/// records carry eight more bytes that nvgpu's 1.x entry does not define.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreqController {
    pub index: u8,
    pub domain: u8,
    /// nvgpu `PARAM0_ID` (0 SYS, 1 LTC, 2 XBAR, 3..8 GPC0..5, 9 GPCS).
    pub id: u8,
    /// nvgpu `PARAM0_FREQ_MODE` (0 bcast, 1 min, 2 max, 3 avg).
    pub freq_mode: u8,
    pub slowdown_pct_min: u8,
    pub poison: bool,
    /// param2..param8: proportional gain, integral gain, integral decay,
    /// voltage delta min/max, frequency caps, positive hysteresis.
    pub params: [u32; 7],
    /// Bytes 34..42 of a 42-byte record, raw.
    pub extra: [u8; 8],
}

pub struct FreqControllers {
    controllers: [Option<FreqController>; MAX_CONTROLLERS],
    count: u8,
    pub stride: u8,
    pub sampling_period_ms: u16,
}

impl FreqControllers {
    pub fn from_rom(rom: &Gp100Rom<'_>, domains: &ClockDomains) -> Result<Self> {
        let table = Table::FreqControllers;
        let data = rom.clock_table(table, 0x18)?;
        let (header, body, stride) = table_v10(table, data, 6, &[34, 42], MAX_CONTROLLERS as u8)?;
        let mut controllers = [None; MAX_CONTROLLERS];
        let mut ids = 0u32;
        for (index, record) in body.chunks_exact(stride).enumerate() {
            let bad = Error::Record(table, index as u8);
            match record[0] {
                0 => continue,
                1 => {}
                _ => return Err(bad),
            }
            let id = record[2];
            // PI type; param0 bits 15:10 and param1 bits 15:9 clear.
            if id > 9 || record[3] & !3 != 0 || record[5] & !1 != 0 || ids & (1 << id) != 0 {
                return Err(bad);
            }
            ids |= 1 << id;
            // Controllers sit on programmable domains.
            if domains.get(record[1]).is_none_or(|d| d.programs.is_none()) {
                return Err(Error::Reference(table, index as u8));
            }
            let mut extra = [0u8; 8];
            if stride == 42 {
                crate::le::idx::copy(&mut extra, &record[34..42]);
            }
            controllers[index] = Some(FreqController {
                index: index as u8,
                domain: record[1],
                id,
                freq_mode: record[3] & 3,
                slowdown_pct_min: record[4],
                poison: record[5] & 1 != 0,
                params: core::array::from_fn(|n| u32_at(record, 6 + 4 * n)),
                extra,
            });
        }
        let count = controllers.iter().flatten().count() as u8;
        if count == 0 {
            return Err(Error::Header(table));
        }
        Ok(Self {
            controllers,
            count,
            stride: stride as u8,
            sampling_period_ms: u16_at(header, 4),
        })
    }

    pub fn get(&self, index: u8) -> Option<&FreqController> {
        self.controllers.get(usize::from(index))?.as_ref()
    }

    pub fn controllers(&self) -> impl Iterator<Item = &FreqController> {
        self.controllers.iter().flatten()
    }

    pub fn count(&self) -> u8 {
        self.count
    }
}

/// All five clock tables, checked against each other.
pub struct ClockTables {
    pub domains: ClockDomains,
    pub programs: ClockPrograms,
    pub flls: FllTable,
    pub vins: VinTable,
    pub controllers: FreqControllers,
}

impl ClockTables {
    pub fn from_rom(rom: &Gp100Rom<'_>) -> Result<Self> {
        let domains = ClockDomains::from_rom(rom)?;
        let programs = ClockPrograms::from_rom(rom, &domains)?;
        let vins = VinTable::from_rom(rom)?;
        let controllers = FreqControllers::from_rom(rom, &domains)?;
        let flls = FllTable::from_rom(rom, &domains, &programs, &vins, &controllers)?;
        Ok(Self {
            domains,
            programs,
            flls,
            vins,
            controllers,
        })
    }

    pub fn vfe_equations(&self) -> impl Iterator<Item = u8> + '_ {
        self.programs
            .vfe_equations()
            .chain(self.flls.vfe_equations())
    }
}

#[cfg(test)]
pub(super) mod tests {
    extern crate std;
    use super::super::gp100_vbios_tables::fixture::{table, Image};
    use super::*;
    use std::vec::Vec;

    // usage, first, last, byte3 (master / fixed MHz low byte)
    const DOMAINS: [(u8, u8, u8, u8); DOMAIN_COUNT] = [
        (MASTER, 4, 4, 0),
        (SLAVE, 6, 6, 0),
        (SLAVE, 7, 7, 0),
        (FIXED, 0xff, 0xff, 0xcb),
        (SLAVE, 8, 8, 0),
        (SLAVE, 5, 5, 8),
        (FIXED, 0xff, 0xff, 0x58),
        (FIXED, 0xff, 0xff, 0x1c),
        (MASTER, 0, 3, 0),
        (FIXED, 0xff, 0xff, 0x03),
    ];

    fn program(flags: u8, mhz: u16, slaves: &[(u8, u16)], vf: [u8; 4]) -> [u8; PROGRAM_BYTES] {
        let mut r = [0u8; PROGRAM_BYTES];
        r[0] = flags;
        r[1..3].copy_from_slice(&mhz.to_le_bytes());
        for n in 0..4 {
            r[13 + 3 * n] = 0xff;
        }
        for (n, (domain, param)) in slaves.iter().enumerate() {
            r[13 + 3 * n] = *domain;
            r[14 + 3 * n..16 + 3 * n].copy_from_slice(&param.to_le_bytes());
        }
        r[25..29].copy_from_slice(&vf);
        if (flags >> 4) & 7 == SOURCE_FLL {
            r[5] = 0x40;
        }
        r
    }

    /// A P100-shaped C v2 table set: ten HAL-1 domains, nine programs plus
    /// two blank ones, three FLLs (two on domain 0), four VINs, three
    /// controllers.
    pub fn install(image: &mut Image, controller_stride: u8) {
        let rows: Vec<[u8; 9]> = DOMAINS
            .iter()
            .map(|&(usage, first, last, byte3)| [usage, first, last, byte3, 0, 0, 0, 0x10, 0])
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(|r| &r[..]).collect();
        let at = image.put(&table(&[0x10, 7, 9, 10, 1, 0xe8, 3], &refs));
        image.clock_pointer(8, at);

        let table_vf = [2, 0xff, 3, 0xff];
        let programs = [
            program(0x11, 405, &[(5, 810)], table_vf),
            program(0x11, 648, &[(5, 810)], table_vf),
            program(0x11, 810, &[(5, 1080)], table_vf),
            program(0x01, 1080, &[(5, 1296)], table_vf),
            program(0xa0, 1800, &[(1, 0x40), (2, 0x30), (4, 0x20)], [0, 1, 0, 1]),
            program(0x12, 810, &[], [0xff; 4]),
            program(0x22, 1700, &[], [0xff; 4]),
            program(0x22, 1600, &[], [0xff; 4]),
            program(0x22, 1500, &[], [0xff; 4]),
            BLANK_PROGRAM,
            BLANK_PROGRAM,
        ];
        let refs: Vec<&[u8]> = programs.iter().map(|r| &r[..]).collect();
        let at = image.put(&table(&[0x10, 8, 13, 11, 3, 4, 2, 2], &refs));
        image.clock_pointer(0x0c, at);

        // type, domain, id, lut(2), vin logic, vin sram, fll params(2),
        // min-freq VFE, controller, ref MHz(2), cutoff(2)
        let fll = |domain: u8, id: u8, vin: u8, ctrl: u8| {
            [
                1, domain, id, 0x00, 0x06, vin, 3, 0x10, 0, 3, ctrl, 0x95, 0x01, 0, 0,
            ]
        };
        let flls = [fll(0, 3, 0, 0), fll(0, 4, 1, 1), fll(1, 2, 2, 2), BLANK_FLL];
        let refs: Vec<&[u8]> = flls.iter().map(|r| &r[..]).collect();
        let at = image.put(&table(&[0x10, 6, 15, 4, 0x40, 0x04], &refs));
        image.clock_pointer(0x10, at);

        let vins: [&[u8]; 5] = [
            &[1, 0, 3],
            &[1, 0, 4],
            &[1, 0, 2],
            &[1, 1, 10],
            &[0, 0, 0xff],
        ];
        let at = image.put(&table(&[0x10, 9, 3, 5, 0x0a, 0, 0x24, 0x40, 6], &vins));
        image.clock_pointer(0x14, at);

        let stride = usize::from(controller_stride);
        let controller = |domain: u8, id: u8| {
            let mut r = std::vec![0u8; stride];
            r[..6].copy_from_slice(&[1, domain, id, 1, 0, 1]);
            r[7] = 0x20;
            r[0x1a] = 0x4c;
            if stride == 42 {
                r[0x22] = 1;
            }
            r
        };
        let controllers = [controller(0, 3), controller(0, 4), controller(1, 2)];
        let refs: Vec<&[u8]> = controllers.iter().map(|r| &r[..]).collect();
        let at = image.put(&table(&[0x10, 6, controller_stride, 3, 0x64, 0], &refs));
        image.clock_pointer(0x18, at);
    }

    fn parse(image: &Image) -> Result<ClockTables> {
        ClockTables::from_rom(&Gp100Rom::new(&image.rom)?)
    }

    #[test]
    fn gp100_clock_tables_fixture_both_controller_strides() {
        for stride in [34u8, 42] {
            let mut image = Image::new();
            install(&mut image, stride);
            let tables = parse(&image).unwrap();
            let domains = &tables.domains;
            assert_eq!((domains.hal, domains.sampling_period_ms), (1, 1000));
            assert_eq!(
                (
                    domains.count(MASTER),
                    domains.count(SLAVE),
                    domains.count(FIXED)
                ),
                (2, 4, 4)
            );
            assert_eq!(domains.get(5).unwrap().master, Some(8));
            assert_eq!(domains.get(3).unwrap().fixed_mhz, Some(0xcb));
            assert_eq!(tables.programs.programs().len(), 11);
            let mut other = *domains.get(0).unwrap();
            other.programs = Some((0, 11));
            assert_eq!(tables.programs.domain_source(&other), None);
            assert_eq!(
                tables.programs.domain_source(domains.get(0).unwrap()),
                Some(SOURCE_FLL)
            );
            assert_eq!(
                tables.programs.programs()[4].slaves[2],
                SlaveEntry {
                    domain: 4,
                    param: 0x20
                }
            );
            assert_eq!((tables.flls.count(), tables.flls.count_on(0)), (3, 2));
            assert_eq!(tables.flls.max_min_freq_mhz, 0x440);
            assert_eq!(tables.flls.flls().next().unwrap().mdiv(), 16);
            assert_eq!(
                (tables.vins.count(), tables.vins.calibration_revision()),
                (4, 2)
            );
            assert_eq!(
                (tables.controllers.count(), tables.controllers.stride),
                (3, stride)
            );
            assert_eq!(tables.controllers.get(2).unwrap().params[0], 0x2000);
            assert_eq!(
                tables.controllers.get(0).unwrap().extra[0],
                u8::from(stride == 42)
            );
            assert_eq!(tables.vfe_equations().collect::<Vec<_>>().len(), 12 + 3);
        }
    }

    /// Address of the table that BIT `C` points to at `at`.
    pub fn pointer(image: &Image, at: usize) -> usize {
        let c = super::super::gp100_vbios_tables::fixture::CLOCK + at;
        u32::from_le_bytes(image.rom[c..c + 4].try_into().unwrap()) as usize
    }

    #[test]
    fn gp100_clock_tables_reject_other_shapes() {
        // (BIT C pointer, offset in that table, new byte, error)
        let cases: [(usize, usize, u8, Error); 15] = [
            // GP107's HAL 2.
            (8, 4, 2, Error::Header(Table::ClockDomains)),
            // A slave of a slave.
            (
                8,
                7 + 5 * 9 + 3,
                1,
                Error::Reference(Table::ClockDomains, 5),
            ),
            // GP107's one VF entry per program.
            (0x0c, 7, 1, Error::Header(Table::ClockPrograms)),
            // A master-ratio slave entry naming a domain of another master.
            (
                0x0c,
                8 + 4 * 29 + 13,
                5,
                Error::Reference(Table::ClockPrograms, 4),
            ),
            // Reserved bytes in a non-FLL program.
            (0x0c, 8 + 6, 1, Error::Record(Table::ClockPrograms, 0)),
            // A program range past the table.
            (0x0c, 3, 8, Error::Reference(Table::ClockDomains, 4)),
            // An FLL on a PLL-sourced domain.
            (0x10, 6 + 1, 8, Error::Reference(Table::Fll, 0)),
            // An FLL whose logic VIN is disabled.
            (0x10, 6 + 5, 4, Error::Reference(Table::Fll, 0)),
            // Duplicate FLL device ids.
            (0x10, 6 + 15 + 2, 3, Error::Record(Table::Fll, 1)),
            // Frequency-controller stride 36.
            (0x18, 2, 36, Error::Header(Table::FreqControllers)),
            // A logic VIN on volt domain 1.
            (0x10, 6 + 5, 3, Error::Reference(Table::Fll, 0)),
            // An FLL whose controller has another ID.
            (0x10, 6 + 10, 1, Error::Reference(Table::Fll, 0)),
            // A non-blank disabled FLL.
            (0x10, 6 + 3 * 15 + 2, 0, Error::Record(Table::Fll, 3)),
            // A non-blank unowned program.
            (
                0x0c,
                8 + 9 * 29 + 3,
                0,
                Error::Record(Table::ClockPrograms, 9),
            ),
            // VIN calibration type V20.
            (0x14, 4, 0x1a, Error::Header(Table::Vin)),
        ];
        for (table, offset, value, error) in cases {
            let mut image = Image::new();
            install(&mut image, 34);
            let at = pointer(&image, table) + offset;
            image.rom[at] = value;
            assert_eq!(parse(&image).err(), Some(error));
        }
    }
}
