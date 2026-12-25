//! Moves a Tesla P100 (GP100) to another operating point, through messages to its PMU's firmware.
//!
//! An operating point is the four clocks of [`ClockPlan`] and the voltages of the two rails. The
//! firmware sets both when it is asked to. The driver's part is to ask for the right values in the
//! right order, and to stop when an answer is not the expected one:
//! - The clocks come from the card's plan, so none is above the P0 maximum of its VBIOS.
//! - A voltage is one that the rail's regulator can make, within its limits. Any other is refused,
//!   not rounded.
//! - Both rails are read back after the firmware's own controllers were stopped. If one is not
//!   where the caller read it last, nothing is changed: it may have to go the other way.
//! - A higher voltage is asked for before the clocks, and read back before them. A lower one is
//!   asked for after the GPC clock was measured at its new value. A rail that has to rise while
//!   the other one has to fall is refused.
//! - After a refusal nothing more is sent. The caller has to go back to the boot clocks.
//!
//! Whether the voltages are enough for the clocks can't be seen here. They have to come from the
//! voltage curve that the firmware calculates for the card it runs on.
//!
//! [O] The messages are those of NVIDIA's 580 driver, recorded on two P100s
//! (`gp100_operating_point` in #2277). The tests compare them with checksums of the recorded ones.
//! The order differs: NVIDIA sends the clocks before a rising voltage and after a falling one, here
//! it is the other way round. Reading the rails back is an addition too.
//!
//! [O] A clock message also has the voltages of its own point in it. On the way down these are the
//! lower ones already, in NVIDIA's messages as in the ones here. Whether the firmware does something
//! with them before the clock has settled is not known. If it did, the voltage would fall first, as
//! in NVIDIA's order.

use super::{
    gp100_clock_plan::{ClockPlan, CLOCKS},
    gp100_voltage::{VoltageDevice, VoltageTables, DEVICE_PSV, DOMAIN_LOGIC, DOMAIN_SRAM},
    pmu_clk_groups::UNIT_CLK,
    pmu_volt::{
        build_volt_rail_get_voltage_rpc, parse_volt_rail_get_voltage_reply, FUNC_VOLT_SANITY_CHECK,
        FUNC_VOLT_SET_VOLTAGE, RPC_SIZE_VOLT_SET_VOLTAGE, UNIT_VOLT, VOLT_CLIENT_PERF_CORE_VF_SEQ,
    },
};
use crate::le::idx;

/// LOGIC and SRAM, in the order of the firmware's rail numbers.
pub const RAILS: usize = 2;

/// The longest message.
pub const MESSAGE_BYTES: usize = RPC_SIZE_VOLT_SET_VOLTAGE;

const FUNC_CLK_MEASURE: u8 = 0x09;
const FUNC_CLK_LOAD: u8 = 0x0a;
const FUNC_CLK_SET: u8 = 0x0b;
const CLK_MEASURE_BYTES: usize = 0x94;
const CLK_LOAD_BYTES: usize = 0x20;

/// A rail in a message: its number, then the voltage and the lowest one allowed in microvolts.
const RAIL_RECORD: usize = 0x18;
/// The voltage message has room for eight rails.
const RAIL_RECORDS: usize = 8;
/// A clock in a message: its domain and its kHz.
const CLOCK_RECORD: usize = 0x0c;

/// [O] Up to this GPC2CLK the FLLs run without feedback (the limit in NVIDIA's records of all nine
/// FLLs), and the clock may stay below the value asked for.
const OPEN_LOOP_KHZ: u32 = 810_000;
/// The time between two measurements.
pub const MEASURE_GAP_MS: u32 = 100;
/// [O] The firmware's counter changes about once a second. This many good results in a row span
/// more than one change of it.
const STEADY: u32 = 14;
/// [O] A clock was reached after about two seconds. This gives up after eight.
const MEASUREMENTS: u32 = 80;

/// What the move needs from the driver.
pub trait Firmware {
    /// Sends a message to the PMU and puts the reply in its place. True if the PMU answered with
    /// status 0.
    fn call(&mut self, message: &mut [u8]) -> bool;
    /// Waits [`MEASURE_GAP_MS`].
    fn wait(&mut self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The regulator of this rail can't make the voltage, or it is above a limit.
    Voltage(u8),
    /// One rail would have to rise and the other one to fall.
    Mixed,
    /// The PMU refused or did not answer this function.
    Reply(u8),
    /// This rail does not have the voltage it should have, or the PMU has no value for it.
    ReadBack {
        rail: u8,
        expected_uv: u32,
        read_uv: u32,
    },
    /// The GPC clock did not get to its new value.
    NotReached,
}

/// Why a move ended early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped {
    pub error: Error,
    /// A message that sets a voltage or a clock was sent, whatever became of it.
    pub changed: bool,
}

/// The regulators of the two rails.
#[derive(Clone, Copy, Debug)]
pub struct Rails {
    devices: [VoltageDevice; RAILS],
    highest_uv: [u32; RAILS],
}

impl Rails {
    /// `highest_uv` is a limit for each rail on top of the maximum in its regulator's VBIOS record.
    pub fn new(tables: &VoltageTables, highest_uv: [u32; RAILS]) -> Option<Self> {
        let logic = *tables.device_for_domain(DOMAIN_LOGIC)?;
        let sram = *tables.device_for_domain(DOMAIN_SRAM)?;
        Some(Self {
            devices: [logic, sram],
            highest_uv,
        })
    }

    /// The rail can have exactly this voltage.
    fn allows(&self, rail: usize, uv: u32) -> bool {
        let device = &self.devices[rail];
        (device.min_uv..=device.max_uv.min(self.highest_uv[rail])).contains(&uv)
            && nearest(device, uv) == Some(i64::from(uv))
    }
}

/// The voltage of the setting that would be used for `uv`.
fn nearest(device: &VoltageDevice, uv: u32) -> Option<i64> {
    if device.kind == DEVICE_PSV {
        let period = device.pwm_period()?;
        return device.pwm_uv(device.pwm_duty_for(uv, period)?, period);
    }
    // Each code is one step above or below the base. Without a step there is only the base.
    let above_base = i64::from(uv) - i64::from(device.base_uv);
    let step = i64::from(device.scale_uv);
    let code = if step == 0 { 0 } else { above_base / step };
    device.gpio_vid_uv(u8::try_from(code).ok()?)
}

/// The clocks (in the order of [`CLOCKS`]) and voltages of a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    clocks_khz: [u32; CLOCKS.len()],
    rails_uv: [u32; RAILS],
}

impl Point {
    /// The plan's point for a wanted GPC2CLK, with the voltages that the card's curve gives for it.
    pub fn new(
        plan: &ClockPlan,
        gpc2_khz: u32,
        rails: &Rails,
        rails_uv: [u32; RAILS],
    ) -> Result<Self, Error> {
        for (rail, uv) in rails_uv.iter().enumerate() {
            if !rails.allows(rail, *uv) {
                return Err(Error::Voltage(rail as u8));
            }
        }
        Ok(Self {
            clocks_khz: plan.point_khz(gpc2_khz),
            rails_uv,
        })
    }

    fn reached(&self, measured_khz: u32) -> bool {
        let wanted = self.clocks_khz[0];
        // [O] The counter reads up to 0.1 % above the clock that was asked for.
        let near = wanted / 500;
        let low_enough = measured_khz != 0 && measured_khz <= wanted + near;
        low_enough && (wanted <= OPEN_LOOP_KHZ || measured_khz >= wanted - near)
    }
}

/// Moves the card to `to`. `now_uv` are the voltages at which the rails were last read back.
/// `message` is only used during the move.
pub fn move_to<F: Firmware>(
    firmware: &mut F,
    message: &mut [u8; MESSAGE_BYTES],
    now_uv: [u32; RAILS],
    to: &Point,
) -> Result<(), Stopped> {
    let mut run = Run {
        firmware,
        message,
        changed: false,
    };
    let result = run.steps(now_uv, to);
    let changed = run.changed;
    result.map_err(|error| Stopped { error, changed })
}

struct Run<'a, F> {
    firmware: &'a mut F,
    message: &'a mut [u8; MESSAGE_BYTES],
    changed: bool,
}

impl<F: Firmware> Run<'_, F> {
    fn steps(&mut self, now_uv: [u32; RAILS], to: &Point) -> Result<(), Error> {
        let pairs = || now_uv.iter().zip(&to.rails_uv);
        let rises = pairs().any(|(now, to)| to > now);
        let falls = pairs().any(|(now, to)| to < now);
        if rises && falls {
            return Err(Error::Mixed);
        }
        self.stop_controllers()?;
        self.voltage(FUNC_VOLT_SANITY_CHECK, to)?;
        // The controllers may have moved a rail after the caller read it. Then `falls` is wrong.
        self.read_back(now_uv)?;
        if falls {
            self.clocks(to, true)?;
            self.measure(to)?;
            self.set_voltage(to)?;
            self.read_back(to.rails_uv)
        } else {
            self.set_voltage(to)?;
            self.read_back(to.rails_uv)?;
            self.clocks(to, false)?;
            self.measure(to)
        }
    }

    fn start(&mut self, unit: u8, function: u8) {
        idx::zero(self.message);
        self.message[1] = unit;
        self.message[2] = function;
    }

    fn call(&mut self, bytes: usize) -> Result<(), Error> {
        let function = self.message[2];
        if self.firmware.call(&mut self.message[..bytes]) {
            Ok(())
        } else {
            Err(Error::Reply(function))
        }
    }

    /// [O] Before each point the firmware's own frequency controllers are stopped. While they run,
    /// it changes the voltage by itself.
    fn stop_controllers(&mut self) -> Result<(), Error> {
        self.start(UNIT_CLK, FUNC_CLK_LOAD);
        self.message[0x10] = 3;
        self.message[0x1c] = 4;
        self.call(CLK_LOAD_BYTES)
    }

    fn put_rails(&mut self, at: usize, to: &Point) {
        for (rail, uv) in to.rails_uv.iter().enumerate() {
            let record = at + rail * RAIL_RECORD;
            self.message[record] = rail as u8;
            idx::put_u32(self.message, record + 4, *uv);
            idx::put_u32(self.message, record + 8, *uv);
        }
    }

    fn voltage(&mut self, function: u8, to: &Point) -> Result<(), Error> {
        self.start(UNIT_VOLT, function);
        self.message[0x10] = VOLT_CLIENT_PERF_CORE_VF_SEQ;
        self.message[0x14] = RAILS as u8;
        self.put_rails(0x18, to);
        for unused in RAILS..RAIL_RECORDS {
            self.message[0x18 + unused * RAIL_RECORD] = u8::MAX;
        }
        self.call(MESSAGE_BYTES)
    }

    fn set_voltage(&mut self, to: &Point) -> Result<(), Error> {
        self.changed = true;
        self.voltage(FUNC_VOLT_SET_VOLTAGE, to)
    }

    fn read_back(&mut self, rails_uv: [u32; RAILS]) -> Result<(), Error> {
        for (rail, expected_uv) in rails_uv.into_iter().enumerate() {
            let mut message = build_volt_rail_get_voltage_rpc(rail as u8);
            let function = message[2];
            if !self.firmware.call(&mut message) {
                return Err(Error::Reply(function));
            }
            let read_uv = parse_volt_rail_get_voltage_reply(&message);
            if read_uv == 0 || read_uv != expected_uv {
                return Err(Error::ReadBack {
                    rail: rail as u8,
                    expected_uv,
                    read_uv,
                });
            }
        }
        Ok(())
    }

    /// [O] On the way down the clocks are listed in the opposite order.
    fn clocks(&mut self, to: &Point, down: bool) -> Result<(), Error> {
        self.start(UNIT_CLK, FUNC_CLK_SET);
        self.message[0x10] = CLOCKS.len() as u8;
        let last = CLOCKS.len() - 1;
        for (index, (domain, khz)) in CLOCKS.iter().zip(&to.clocks_khz).enumerate() {
            let slot = if down { last - index } else { index };
            let record = 0x14 + slot * CLOCK_RECORD;
            idx::put_u32(self.message, record, *domain);
            idx::put_u32(self.message, record + 4, *khz);
        }
        self.message[0xa4] = RAILS as u8;
        self.put_rails(0xa8, to);
        self.changed = true;
        self.call(MESSAGE_BYTES)
    }

    /// Measures the GPC clock until it stays at the value of `to`.
    fn measure(&mut self, to: &Point) -> Result<(), Error> {
        let domain = CLOCKS[0];
        let mut steady = 0;
        for _ in 0..MEASUREMENTS {
            self.firmware.wait();
            self.start(UNIT_CLK, FUNC_CLK_MEASURE);
            idx::put_u32(self.message, 0x10, domain);
            self.call(CLK_MEASURE_BYTES)?;
            // The reply has one word for each domain bit.
            let khz = idx::u32(self.message, 0x14 + 4 * domain.trailing_zeros() as usize);
            if idx::u32(self.message, 0x10) != domain || !to.reached(khz) {
                steady = 0;
                continue;
            }
            steady += 1;
            if steady == STEADY {
                return Ok(());
            }
        }
        Err(Error::NotReached)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::super::{
        gp100_clock_plan::tests::p100_plan,
        gp100_vbios_tables::{fixture::Image, Gp100Rom},
        gp100_voltage::tests::install,
    };
    use super::*;
    use std::vec::Vec;

    const STOP_CONTROLLERS: (u8, u8) = (0x0d, 0x0a);
    const CHECK: (u8, u8) = (0x0e, 0x05);
    const SET_VOLTAGE: (u8, u8) = (0x0e, 0x02);
    const READ_RAIL: (u8, u8) = (0x0e, 0x04);
    const SET_CLOCKS: (u8, u8) = (0x0d, 0x0b);
    const MEASURE: (u8, u8) = (0x0d, 0x09);

    const BOOT_KHZ: u32 = 499_000;
    const LOW_UV: [u32; RAILS] = [675_000, 681_250];
    const HIGH_UV: [u32; RAILS] = [800_000, 806_250];

    fn rails(highest_uv: u32) -> Rails {
        let mut image = Image::new();
        install(&mut image);
        let rom = Gp100Rom::new(&image.rom).unwrap();
        let tables = VoltageTables::from_rom(&rom).unwrap();
        Rails::new(&tables, [highest_uv; RAILS]).unwrap()
    }

    fn point(gpc2_khz: u32, rails_uv: [u32; RAILS]) -> Point {
        Point::new(&p100_plan(), gpc2_khz, &rails(1_000_000), rails_uv).unwrap()
    }

    /// CRC-32 of a message without its header, which the transport fills.
    fn checksum(message: &[u8]) -> u32 {
        !message[0x10..].iter().fold(u32::MAX, |crc, byte| {
            (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
                (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
            })
        })
    }

    /// The least voltage of both rails that this model allows for a GPC2CLK.
    fn needed_uv(khz: u32) -> u32 {
        match khz {
            0..=500_000 => 0,
            500_001..=1_037_000 => 675_000,
            _ => 800_000,
        }
    }

    /// A PMU that does what it is asked to. The clock follows later, and at no time may a rail be
    /// too low for the higher one of the old and the new clock.
    struct Pmu {
        rails_uv: [u32; RAILS],
        gpc2_khz: u32,
        wanted_khz: u32,
        /// Waits until the clock follows.
        delay: u32,
        left: u32,
        sent: Vec<((u8, u8), u32)>,
        /// The message (counted from 0) that is refused.
        refused: usize,
        /// A rail that does not change.
        stuck: usize,
        /// Where the firmware's controllers bring the card before they stop.
        until_stopped: Option<(u32, [u32; RAILS])>,
    }

    impl Pmu {
        fn at(gpc2_khz: u32, rails_uv: [u32; RAILS]) -> Self {
            Self {
                rails_uv,
                gpc2_khz,
                wanted_khz: gpc2_khz,
                delay: 20,
                left: 0,
                sent: Vec::new(),
                refused: usize::MAX,
                stuck: usize::MAX,
                until_stopped: None,
            }
        }

        fn go(&mut self, to: &Point) -> Result<(), Stopped> {
            let now_uv = self.rails_uv;
            move_to(self, &mut [0x55; MESSAGE_BYTES], now_uv, to)
        }

        /// The messages without repetitions.
        fn order(&self) -> Vec<(u8, u8)> {
            let mut order: Vec<_> = self.sent.iter().map(|sent| sent.0).collect();
            order.dedup();
            order
        }

        fn checksum_of(&self, message: (u8, u8)) -> Option<u32> {
            let sent = self.sent.iter().find(|sent| sent.0 == message)?;
            Some(sent.1)
        }
    }

    impl Firmware for Pmu {
        fn call(&mut self, message: &mut [u8]) -> bool {
            let kind = (message[1], message[2]);
            let index = self.sent.len();
            self.sent.push((kind, checksum(message)));
            if index == self.refused {
                return false;
            }
            match kind {
                STOP_CONTROLLERS => {
                    if let Some((khz, uv)) = self.until_stopped {
                        (self.gpc2_khz, self.wanted_khz) = (khz, khz);
                        self.rails_uv = uv;
                    }
                }
                CHECK => {}
                SET_VOLTAGE => {
                    for rail in (0..RAILS).filter(|rail| *rail != self.stuck) {
                        self.rails_uv[rail] = idx::u32(message, 0x1c + 0x18 * rail);
                    }
                }
                READ_RAIL => {
                    let uv = self.rails_uv[usize::from(message[0x14])];
                    idx::put_u32(message, 0x10, uv);
                }
                SET_CLOCKS => {
                    let mut clocks = (0..4).map(|slot| 0x14 + 0x0c * slot);
                    let gpc = clocks.find(|at| idx::u32(message, *at) == 0x1000);
                    self.wanted_khz = idx::u32(message, gpc.unwrap() + 4);
                    self.left = self.delay;
                }
                MEASURE => {
                    assert_eq!(idx::u32(message, 0x10), 0x1000);
                    idx::put_u32(message, 0x44, self.gpc2_khz);
                }
                _ => panic!("{kind:x?}"),
            }
            let needed = needed_uv(self.gpc2_khz.max(self.wanted_khz));
            assert!(self.rails_uv.iter().all(|uv| *uv >= needed));
            true
        }

        fn wait(&mut self) {
            self.left = self.left.saturating_sub(1);
            if self.left == 0 {
                self.gpc2_khz = self.wanted_khz;
            }
        }
    }

    #[test]
    fn gp100_move_sends_the_recorded_messages() {
        // [O] Points as NVIDIA's 580 driver sent them: GPC2CLK and voltages, with the checksums of
        // the voltage message and of the clock message.
        for (khz, uv, voltage, clocks) in [
            (810_000, LOW_UV, 0x0375_ef53, 0x4ec6_bada),
            (1_037_000, [681_250; 2], 0x8174_857b, 0xb1ee_efb8),
            (1_037_000, [712_500, 718_750], 0x74e2_4bfa, 0x0c15_8392),
        ] {
            let mut pmu = Pmu::at(BOOT_KHZ, [668_750; 2]);
            assert_eq!(pmu.go(&point(khz, uv)), Ok(()));
            assert_eq!(pmu.checksum_of(STOP_CONTROLLERS), Some(0x4a11_68f0));
            assert_eq!(pmu.checksum_of(CHECK), Some(voltage));
            assert_eq!(pmu.checksum_of(SET_VOLTAGE), Some(voltage));
            assert_eq!(pmu.checksum_of(SET_CLOCKS), Some(clocks));
        }
        // The last one of a session, on the way down.
        let mut pmu = Pmu::at(1_037_000, [687_500, 693_750]);
        assert_eq!(pmu.go(&point(810_000, [681_250, 687_500])), Ok(()));
        assert_eq!(pmu.checksum_of(SET_CLOCKS), Some(0x4482_10d9));
    }

    #[test]
    fn gp100_move_never_has_a_clock_without_its_voltage() {
        // The model checks both rails after each message.
        let up = [
            STOP_CONTROLLERS,
            CHECK,
            READ_RAIL,
            SET_VOLTAGE,
            READ_RAIL,
            SET_CLOCKS,
            MEASURE,
        ];
        let down = [
            STOP_CONTROLLERS,
            CHECK,
            READ_RAIL,
            SET_CLOCKS,
            MEASURE,
            SET_VOLTAGE,
            READ_RAIL,
        ];
        let mut pmu = Pmu::at(810_000, LOW_UV);
        assert_eq!(pmu.go(&point(u32::MAX, HIGH_UV)), Ok(()));
        assert_eq!((pmu.gpc2_khz, pmu.rails_uv), (2_657_000, HIGH_UV));
        assert_eq!(pmu.order(), up);
        pmu.sent.clear();
        assert_eq!(pmu.go(&point(0, LOW_UV)), Ok(()));
        assert_eq!((pmu.gpc2_khz, pmu.rails_uv), (810_000, LOW_UV));
        assert_eq!(pmu.order(), down);
        // The same voltages: set and read back before the clocks.
        pmu.sent.clear();
        assert_eq!(pmu.go(&point(1_037_000, LOW_UV)), Ok(()));
        assert_eq!(pmu.order(), up);
        // One rail only.
        pmu.sent.clear();
        assert_eq!(pmu.go(&point(810_000, [675_000; 2])), Ok(()));
        assert_eq!(pmu.order(), down);
    }

    #[test]
    fn gp100_move_ends_at_the_first_refusal() {
        for (from_khz, from_uv, to) in [
            (810_000, LOW_UV, point(u32::MAX, HIGH_UV)),
            (2_657_000, HIGH_UV, point(0, LOW_UV)),
        ] {
            let mut pmu = Pmu::at(from_khz, from_uv);
            assert_eq!(pmu.go(&to), Ok(()));
            let sent = pmu.sent.clone();
            let first_change = sent
                .iter()
                .position(|sent| matches!(sent.0, SET_VOLTAGE | SET_CLOCKS));
            for (index, ((_, function), _)) in sent.iter().enumerate() {
                let mut pmu = Pmu::at(from_khz, from_uv);
                pmu.refused = index;
                let stopped = Stopped {
                    error: Error::Reply(*function),
                    changed: Some(index) >= first_change,
                };
                assert_eq!(pmu.go(&to), Err(stopped));
                assert_eq!(pmu.sent.len(), index + 1);
            }
        }
    }

    #[test]
    fn gp100_move_needs_the_rails_where_they_should_be() {
        let stopped = |rail: usize, expected_uv, read_uv, changed| {
            let error = Error::ReadBack {
                rail: rail as u8,
                expected_uv,
                read_uv,
            };
            Err(Stopped { error, changed })
        };
        let (low, high) = (point(0, LOW_UV), point(u32::MAX, HIGH_UV));
        for rail in 0..RAILS {
            // A rail that does not rise: no clocks.
            let mut pmu = Pmu::at(810_000, LOW_UV);
            pmu.stuck = rail;
            let failed = stopped(rail, HIGH_UV[rail], LOW_UV[rail], true);
            assert_eq!(pmu.go(&high), failed);
            assert_eq!(pmu.checksum_of(SET_CLOCKS), None);
            // Before the move a rail is not where it was, or the caller has no value for it.
            for (uv, to) in [(HIGH_UV[rail] + 6_250, &low), (0, &high)] {
                let mut pmu = Pmu::at(2_657_000, HIGH_UV);
                let mut now_uv = HIGH_UV;
                now_uv[rail] = uv;
                let moved = move_to(&mut pmu, &mut [0; MESSAGE_BYTES], now_uv, to);
                assert_eq!(moved, stopped(rail, uv, HIGH_UV[rail], false));
                assert_eq!(pmu.sent.len(), 3 + rail);
            }
        }
        // The PMU has no value.
        let mut pmu = Pmu::at(BOOT_KHZ, [0; RAILS]);
        assert_eq!(pmu.go(&low), stopped(0, 0, 0, false));
        // One up and one down.
        let mut pmu = Pmu::at(810_000, [681_250, 675_000]);
        let stopped = Stopped {
            error: Error::Mixed,
            changed: false,
        };
        assert_eq!(pmu.go(&point(0, LOW_UV)), Err(stopped));
        assert!(pmu.sent.is_empty());
    }

    #[test]
    fn gp100_move_sees_a_rail_that_moved_before_the_controllers_stopped() {
        // The caller read `LOW_UV`. Then the controllers raise one rail, or both and the clock.
        // For a raised rail each of these points is a way down.
        for (khz, uv) in [
            (810_000, [HIGH_UV[0], LOW_UV[1]]),
            (810_000, [LOW_UV[0], HIGH_UV[1]]),
            (2_657_000, HIGH_UV),
        ] {
            let rail = usize::from(uv[0] == LOW_UV[0]);
            let stopped = Stopped {
                error: Error::ReadBack {
                    rail: rail as u8,
                    expected_uv: LOW_UV[rail],
                    read_uv: HIGH_UV[rail],
                },
                changed: false,
            };
            for to in [LOW_UV, [712_500, 718_750], [675_000; RAILS]] {
                let mut pmu = Pmu::at(810_000, LOW_UV);
                pmu.until_stopped = Some((khz, uv));
                assert_eq!(pmu.go(&point(810_000, to)), Err(stopped));
                assert_eq!(pmu.order(), [STOP_CONTROLLERS, CHECK, READ_RAIL]);
                assert_eq!(pmu.rails_uv, uv);
            }
        }
    }

    #[test]
    fn gp100_move_waits_for_the_clock() {
        // The clock never comes down, so the rails stay up.
        let stopped = Stopped {
            error: Error::NotReached,
            changed: true,
        };
        let mut pmu = Pmu::at(2_657_000, HIGH_UV);
        pmu.delay = u32::MAX;
        assert_eq!(pmu.go(&point(0, LOW_UV)), Err(stopped));
        assert_eq!(pmu.rails_uv, HIGH_UV);
        // Just in time, and one wait too late.
        for (delay, expected) in [(67, Ok(())), (68, Err(stopped))] {
            let mut pmu = Pmu::at(810_000, LOW_UV);
            pmu.delay = delay;
            assert_eq!(pmu.go(&point(u32::MAX, HIGH_UV)), expected);
        }

        // [O] The counter read 2657789 at a GPC2CLK of 2657000.
        let top = point(u32::MAX, HIGH_UV);
        for khz in [2_651_686, 2_657_000, 2_657_789, 2_662_314] {
            assert!(top.reached(khz), "{khz}");
        }
        for khz in [0, 810_000, 2_651_685, 2_662_315, u32::MAX] {
            assert!(!top.reached(khz), "{khz}");
        }
        // At the lowest clock the FLL may stay below.
        let low = point(0, LOW_UV);
        for khz in [1, BOOT_KHZ, 811_620] {
            assert!(low.reached(khz), "{khz}");
        }
        for khz in [0, 811_621] {
            assert!(!low.reached(khz), "{khz}");
        }
    }

    #[test]
    fn gp100_point_takes_only_voltages_the_regulators_can_make() {
        let plan = p100_plan();
        let refused = |rails: &Rails, uv| Point::new(&plan, 0, rails, uv).err();
        let limited = rails(1_000_000);
        for uv in (487_500..=1_000_000).step_by(6_250) {
            assert_eq!(refused(&limited, [uv; RAILS]), None);
            for off in [uv - 1, uv + 1] {
                assert_eq!(refused(&limited, [off, uv]), Some(Error::Voltage(0)));
                assert_eq!(refused(&limited, [uv, off]), Some(Error::Voltage(1)));
            }
        }
        // Above the limit, below the regulator's minimum, and above its maximum without a limit.
        let unlimited = rails(u32::MAX);
        for (rails, uv, rail) in [
            (&limited, [1_006_250, 800_000], 0),
            (&limited, [800_000, 1_006_250], 1),
            (&limited, [481_250, 800_000], 0),
            (&limited, [800_000, 293_750], 1),
            (&limited, [0; RAILS], 0),
            (&unlimited, [1_206_250, 800_000], 0),
            (&unlimited, [1_200_000, 1_306_250], 1),
        ] {
            assert_eq!(refused(rails, uv), Some(Error::Voltage(rail)));
        }
    }

    #[test]
    fn gp100_point_takes_steps_above_and_below_the_base() {
        let plan = p100_plan();
        let mut rails = rails(u32::MAX);
        let base = 800_000_u32;
        rails.devices[0].base_uv = base;
        // The mask leaves the codes 0 to 7.
        rails.devices[0].frequency_hz = 0x07;
        for (step, steps) in [(6_250, 0..=7), (-6_250, -7..=0), (0, 0..=0)] {
            rails.devices[0].scale_uv = step;
            for tenths in -160..=160 {
                let uv = base.saturating_add_signed(tenths * 625);
                let fits = tenths % 10 == 0 && steps.contains(&(tenths / 10));
                let refused = Point::new(&plan, 0, &rails, [uv, 800_000]).err();
                let expected = (!fits).then_some(Error::Voltage(0));
                assert_eq!(refused, expected, "{step} {uv}");
            }
        }
    }
}
