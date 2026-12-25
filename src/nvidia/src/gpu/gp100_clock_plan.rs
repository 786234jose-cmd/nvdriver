//! The four core clocks of a Tesla P100 (GP100) in P0, from the card's own VBIOS.
//!
//! GPC, XBAR, LTC and SYS have FLLs of their own, and the PMU moves them together. For a GPC clock
//! this gives the values of all four:
//! - The GPC domain is the master. Its clock program names the other three as a percentage of it.
//! - An FLL makes steps of `reference / MDIV` MHz (405 / 16 on the P100). Each clock is the highest
//!   step that is not above its percentage.
//! - No clock is below its P0 nominal value or above its P0 maximum. The lowest clock is the first
//!   step at or above the nominal value.
//!
//! [O] NVIDIA's 580 driver sent the PMUs of five P100s 70 different sets of clocks (the recorded
//! points of `gp100_ladder` in #2277). With 99, 97 and 90 % these rules give the slave clocks of all
//! of them, and no other three whole percentages do. In some points the slaves belong to a GPC clock
//! up to three steps above the one sent with them. There the slaves given here are lower than
//! NVIDIA's, never higher.
//!
//! This is arithmetic on parsed tables. It reads and writes no register and gives no voltage: a point
//! can only be used together with the two rail voltages that the card's own tables ask for at it. The
//! memory clock is not part of it; it is fixed on this board.

use super::{
    gp100_clock_domains::{GPC2CLK, LTC2CLK, SYS2CLK, XBAR2CLK},
    gp100_clock_tables::{ClockTables, Fll, MASTER_RATIO},
    gp100_perf_tables::Pstates,
};

/// The clocks of a point, in its order. All are the doubled ("2x") clocks.
pub const CLOCKS: [u32; 4] = [GPC2CLK, XBAR2CLK, LTC2CLK, SYS2CLK];
const GPC: usize = 0;
const XBAR: usize = 1;
const LTC: usize = 2;
const SYS: usize = 3;

/// The VBIOS level of P0 (`Pstate::level`).
const P0_LEVEL: u8 = 15;

/// Why the tables give no plan. The clocks then stay as they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The P-state table has no P0.
    NoP0,
    /// No FLL makes this clock (index in `CLOCKS`).
    NoFll(u8),
    /// This FLL (index in its table) has another step than the ones before it, or makes a clock that
    /// another domain has already.
    Fll(u8),
    /// The GPC domain has more than one program, or one that names no percentages (first program).
    Program(u8),
    /// The GPC program has no percentage for this clock (index in `CLOCKS`).
    NoRatio(u8),
    /// The P0 bounds of this clock (index in `CLOCKS`) hold no FLL step.
    Bounds(u8),
}

/// The output steps of an FLL: `n * reference_mhz / mdiv`. `FllTable` accepts neither of them as 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Steps {
    reference_mhz: u16,
    mdiv: u8,
}

impl Steps {
    /// The highest step that is not above `mhz`. Both are whole MHz, rounded down, as NVIDIA's driver
    /// sends them (step 61 of 405 / 16 is 1544.06 MHz and is sent as 1544).
    fn down(self, mhz: u16) -> u16 {
        let (reference, mdiv) = (u32::from(self.reference_mhz), u32::from(self.mdiv));
        let step = ((u32::from(mhz) + 1) * mdiv - 1) / reference;
        (step * reference / mdiv) as u16
    }

    /// The lowest step that is not below `mhz`, in the same whole MHz. A P-state's clock has 14 bits,
    /// so the step fits.
    fn up(self, mhz: u16) -> u16 {
        let (reference, mdiv) = (u32::from(self.reference_mhz), u32::from(self.mdiv));
        let step = (u32::from(mhz) * mdiv).div_ceil(reference);
        (step * reference / mdiv) as u16
    }
}

/// `CLOCKS` index of the clock that an FLL makes. nvgpu's IDs, see `FreqController::id`: 3 to 9 are GPC.
fn clock_of(fll: &Fll) -> usize {
    match fll.device_id {
        0 => SYS,
        1 => LTC,
        2 => XBAR,
        _ => GPC,
    }
}

/// One clock of the plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Clock {
    percent: u8,
    low_mhz: u16,
    high_mhz: u16,
}

/// The P0 clocks of one card, for every GPC clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockPlan {
    steps: Steps,
    clocks: [Clock; CLOCKS.len()],
}

impl ClockPlan {
    pub fn from_tables(tables: &ClockTables, pstates: &Pstates) -> Result<Self, Refused> {
        let p0 = pstates.by_level(P0_LEVEL).ok_or(Refused::NoP0)?;

        // The FLLs say which domain is which clock, so no domain number is assumed.
        let mut domains = [None; CLOCKS.len()];
        let mut steps = None;
        for fll in tables.flls.flls() {
            let own = Steps {
                reference_mhz: fll.ref_freq_mhz,
                mdiv: fll.mdiv(),
            };
            let clock = clock_of(fll);
            let taken = (0..domains.len()).any(|i| i != clock && domains[i] == Some(fll.domain));
            if taken
                || *domains[clock].get_or_insert(fll.domain) != fll.domain
                || *steps.get_or_insert(own) != own
            {
                return Err(Refused::Fll(fll.index));
            }
        }
        let (Some(steps), Some(gpc)) = (steps, domains[GPC]) else {
            return Err(Refused::NoFll(GPC as u8));
        };

        // One set of percentages fits every recorded point, so a second program is refused, not guessed at.
        let (first, last) = tables
            .domains
            .get(gpc)
            .and_then(|domain| domain.programs)
            .ok_or(Refused::Program(0))?;
        let program = tables
            .programs
            .programs()
            .get(usize::from(first))
            .filter(|program| first == last && program.kind == MASTER_RATIO)
            .ok_or(Refused::Program(first))?;

        let mut clocks = [Clock::default(); CLOCKS.len()];
        for (index, clock) in clocks.iter_mut().enumerate() {
            let domain = domains[index].ok_or(Refused::NoFll(index as u8))?;
            let percent = if index == GPC {
                100
            } else {
                program
                    .slaves
                    .iter()
                    .find(|slave| slave.domain == domain)
                    .and_then(|slave| u8::try_from(slave.param).ok())
                    .ok_or(Refused::NoRatio(index as u8))?
            };
            let bad = Refused::Bounds(index as u8);
            let bounds = p0.clocks.get(usize::from(domain)).ok_or(bad)?;
            // The program ends at `max_mhz`; the voltage curve says nothing about a GPC clock above it.
            let max_mhz = if index == GPC {
                bounds.max_mhz.min(program.max_mhz)
            } else {
                bounds.max_mhz
            };
            *clock = Clock {
                percent,
                low_mhz: steps.up(bounds.nominal_mhz),
                high_mhz: steps.down(max_mhz),
            };
            if clock.low_mhz == 0 || clock.low_mhz > clock.high_mhz {
                return Err(bad);
            }
        }
        Ok(Self { steps, clocks })
    }

    /// The point for a wanted GPC2CLK, in kHz and in the order of `CLOCKS`. The GPC clock is never above
    /// the wanted one, except that nothing is below the P0 nominal clocks: 0 gives those, and
    /// `u32::MAX` gives the highest point of the card.
    pub fn point_khz(&self, gpc2_khz: u32) -> [u32; CLOCKS.len()] {
        let [gpc, ..] = self.clocks;
        // At most `high_mhz`, so it fits.
        let wanted = (gpc2_khz / 1000).min(u32::from(gpc.high_mhz)) as u16;
        let gpc_mhz = self.steps.down(wanted).max(gpc.low_mhz);
        self.clocks.map(|clock| {
            let share = u32::from(gpc_mhz) * u32::from(clock.percent) / 100;
            // Limited first, so it fits.
            let share = share.min(u32::from(clock.high_mhz)) as u16;
            u32::from(self.steps.down(share).max(clock.low_mhz)) * 1000
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    extern crate std;

    use super::super::gp100_clock_tables::{tests as clock_fixture, MASTER_TABLE};
    use super::super::gp100_vbios_tables::{
        fixture::{table, Image},
        Gp100Rom,
    };
    use super::*;
    use std::{vec, vec::Vec};

    /// What a synthetic P100 image says about its clocks.
    struct Card {
        /// Domain and percentage (or MHz in a table program) of the GPC program's slaves.
        slaves: [(u8, u16); 3],
        program_kind: u8,
        program_max_mhz: u16,
        /// Domain, nvgpu ID and MDIV.
        flls: Vec<(u8, u8, u8)>,
        /// Domain, and P0's nominal, lowest and highest MHz. The other domains have 100.
        p0: [(usize, u16, u16, u16); 4],
        level: u8,
    }

    /// The numbers behind the recorded points: the nominal and highest clocks of P0 (the lowest and the
    /// highest points), the FLL step and the percentages.
    fn p100() -> Card {
        Card {
            slaves: [(1, 99), (2, 97), (4, 90)],
            program_kind: MASTER_RATIO,
            program_max_mhz: 3000,
            flls: vec![
                (0, 3, 16),
                (0, 4, 16),
                (0, 8, 16),
                (2, 1, 16),
                (1, 2, 16),
                (4, 0, 16),
            ],
            p0: [
                (0, 810, 405, 2657),
                (1, 1544, 1544, 2657),
                (2, 1544, 1544, 2657),
                (4, 1670, 1670, 2657),
            ],
            level: 15,
        }
    }

    fn image(card: &Card) -> Image {
        let mut image = Image::new();
        clock_fixture::install(&mut image, 34);

        let program = clock_fixture::pointer(&image, 0x0c) + 8 + 4 * 29;
        image.rom[program] = 0xa0 | card.program_kind;
        image.rom[program + 1..program + 3].copy_from_slice(&card.program_max_mhz.to_le_bytes());
        for (n, (domain, param)) in card.slaves.iter().enumerate() {
            let at = program + 13 + 3 * n;
            image.rom[at] = *domain;
            image.rom[at + 1..at + 3].copy_from_slice(&param.to_le_bytes());
        }

        let mut flls = Vec::new();
        let mut controllers = Vec::new();
        for (index, &(domain, id, mdiv)) in card.flls.iter().enumerate() {
            let [low, high] = 405u16.to_le_bytes();
            let index = index as u8;
            flls.push([
                1, domain, id, 0, 0, 0, 3, mdiv, 0, 0xff, index, low, high, 0, 0,
            ]);
            let mut controller = [0u8; 34];
            controller[..3].copy_from_slice(&[1, domain, id]);
            controllers.push(controller);
        }
        let count = card.flls.len() as u8;
        let rows: Vec<&[u8]> = flls.iter().map(|row| &row[..]).collect();
        let at = image.put(&table(&[0x10, 6, 15, count, 0, 0], &rows));
        image.clock_pointer(0x10, at);
        let rows: Vec<&[u8]> = controllers.iter().map(|row| &row[..]).collect();
        let at = image.put(&table(&[0x10, 6, 34, count, 0, 0], &rows));
        image.clock_pointer(0x18, at);

        let mut pstate = vec![card.level, 0, 0];
        for domain in 0..10 {
            let (nominal, min, max) = card
                .p0
                .iter()
                .find(|row| row.0 == domain)
                .map_or((100, 100, 100), |row| (row.1, row.2, row.3));
            pstate.extend_from_slice(&nominal.to_le_bytes());
            pstate.extend_from_slice(&(u32::from(min) | u32::from(max) << 14).to_le_bytes());
        }
        let header = [0x50, 10, 3, 1, 6, 10, 0, card.level, 0, 1];
        let at = image.put(&table(&header, &[&pstate]));
        image.perf_pointer(0, at);
        image
    }

    fn plan(card: &Card) -> Result<ClockPlan, Refused> {
        let image = image(card);
        let rom = Gp100Rom::new(&image.rom).unwrap();
        let tables = ClockTables::from_rom(&rom).unwrap();
        ClockPlan::from_tables(&tables, &Pstates::from_rom(&rom).unwrap())
    }

    /// The plan of a P100.
    pub fn p100_plan() -> ClockPlan {
        plan(&p100()).unwrap()
    }

    #[test]
    fn gp100_clock_plan_gives_the_points_nvidia_sent() {
        let plan = plan(&p100()).unwrap();
        // [O] Sent by NVIDIA's 580 driver, MHz: GPC2, XBAR2, LTC2, SYS2.
        for point in [
            [810u32, 1544, 1544, 1670],
            [1189, 1544, 1544, 1670],
            [1518, 1544, 1544, 1670],
            [1645, 1620, 1594, 1670],
            [1822, 1797, 1746, 1670],
            [1923, 1898, 1847, 1721],
            [2075, 2050, 1999, 1847],
            [2151, 2126, 2075, 1923],
            [2252, 2227, 2176, 2025],
            [2303, 2278, 2227, 2050],
            [2379, 2354, 2303, 2126],
            [2480, 2455, 2404, 2227],
            [2531, 2505, 2455, 2252],
            [2556, 2505, 2455, 2278],
            [2657, 2607, 2556, 2379],
        ] {
            assert_eq!(plan.point_khz(point[0] * 1000), point.map(|mhz| mhz * 1000));
        }
    }

    #[test]
    fn gp100_clock_plan_stays_between_p0_nominal_and_maximum() {
        let plan = plan(&p100()).unwrap();
        let (rest, top) = (plan.point_khz(0), plan.point_khz(u32::MAX));
        assert_eq!(rest, [810_000, 1_544_000, 1_544_000, 1_670_000]);
        assert_eq!(top, [2_657_000, 2_607_000, 2_556_000, 2_379_000]);
        let mut last = rest;
        for wanted in (0..3_000_000).step_by(500) {
            let point = plan.point_khz(wanted);
            assert!(point[GPC] <= wanted.max(rest[GPC]), "{wanted}");
            for clock in 0..CLOCKS.len() {
                assert!((last[clock]..=top[clock]).contains(&point[clock]));
                // A whole number of steps: 405 / 16 MHz, sent as whole MHz.
                let step = (point[clock] / 1000 * 16).div_ceil(405);
                assert_eq!(step * 405 / 16 * 1000, point[clock]);
            }
            last = point;
        }
        assert_eq!(last, top);

        // Nominal clocks between two steps: each lowest clock is the step above, not the one below.
        let mut card = p100();
        for (row, nominal) in card.p0.iter_mut().zip([800, 1545, 1568, 1680]) {
            (row.1, row.2) = (nominal, 405);
        }
        let rest = self::plan(&card).unwrap().point_khz(0);
        assert_eq!(rest, [810_000, 1_569_000, 1_569_000, 1_695_000]);
    }

    #[test]
    fn gp100_clock_plan_takes_the_lower_limit() {
        // The program ends below P0's maximum.
        let mut card = p100();
        card.program_max_mhz = 2400;
        let top = plan(&card).unwrap().point_khz(u32::MAX);
        assert_eq!(top, [2_379_000, 2_354_000, 2_303_000, 2_126_000]);
        // The P0 maximum of one slave is lower than its share.
        let mut card = p100();
        card.p0[1].3 = 2000;
        let top = plan(&card).unwrap().point_khz(u32::MAX);
        assert_eq!(top, [2_657_000, 1_999_000, 2_556_000, 2_379_000]);
        // A slave with the largest percentage a byte holds.
        let mut card = p100();
        card.slaves[2].1 = 255;
        let top = plan(&card).unwrap().point_khz(u32::MAX);
        assert_eq!(top, [2_657_000, 2_607_000, 2_556_000, 2_657_000]);
    }

    #[test]
    fn gp100_clock_plan_refuses_tables_it_does_not_know() {
        let refused = |change: &dyn Fn(&mut Card)| {
            let mut card = p100();
            change(&mut card);
            plan(&card).err()
        };
        assert_eq!(refused(&|_| ()), None);
        assert_eq!(refused(&|c| c.level = 7), Some(Refused::NoP0));
        // No GPC FLL, no SYS FLL.
        assert_eq!(
            refused(&|c| c.flls.retain(|fll| fll.0 != 0)),
            Some(Refused::NoFll(0))
        );
        assert_eq!(refused(&|c| c.flls.truncate(5)), Some(Refused::NoFll(3)));
        // Another step, a GPC FLL on the XBAR domain, and the XBAR and LTC FLLs on one domain.
        assert_eq!(refused(&|c| c.flls[2].2 = 15), Some(Refused::Fll(2)));
        assert_eq!(refused(&|c| c.flls[1].0 = 1), Some(Refused::Fll(1)));
        assert_eq!(refused(&|c| c.flls[4].0 = 2), Some(Refused::Fll(4)));
        // Frequencies instead of percentages.
        assert_eq!(
            refused(&|c| c.program_kind = MASTER_TABLE),
            Some(Refused::Program(4))
        );
        // LTC has no percentage.
        assert_eq!(
            refused(&|c| c.slaves[1] = (1, 97)),
            Some(Refused::NoRatio(2))
        );
        // P0 of SYS: no nominal clock, and nominal and maximum between the same two steps.
        assert_eq!(
            refused(&|c| c.p0[3] = (4, 0, 0, 2657)),
            Some(Refused::Bounds(3))
        );
        assert_eq!(
            refused(&|c| c.p0[3] = (4, 1680, 1670, 1690)),
            Some(Refused::Bounds(3))
        );
        // The GPC program ends below P0's nominal clock.
        assert_eq!(
            refused(&|c| c.program_max_mhz = 800),
            Some(Refused::Bounds(0))
        );
    }

    #[test]
    fn gp100_clock_plan_refuses_a_second_gpc_program() {
        // GPC gets programs 4 and 5. Domain 5, which had program 5, gets 6.
        let mut image = image(&p100());
        let domains = clock_fixture::pointer(&image, 0x08) + 7;
        image.rom[domains + 2] = 5;
        image.rom[domains + 5 * 9 + 1..domains + 5 * 9 + 3].copy_from_slice(&[6, 6]);
        let programs = clock_fixture::pointer(&image, 0x0c) + 8;
        let rom = &mut image.rom;
        rom.copy_within(programs + 4 * 29..programs + 5 * 29, programs + 5 * 29);
        let rom = Gp100Rom::new(&image.rom).unwrap();
        let tables = ClockTables::from_rom(&rom).unwrap();
        assert_eq!(
            ClockPlan::from_tables(&tables, &Pstates::from_rom(&rom).unwrap()),
            Err(Refused::Program(4))
        );
    }
}
