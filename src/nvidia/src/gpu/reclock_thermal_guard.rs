//! Temperature gate for clock changes on chips whose stock thermal and power policy does not run
//! under nvidia_rs (Maxwell pre-GSP: on stock, the PMU firmware enforces the power cap and
//! the thermal slowdown; here nothing does yet).
//!
//! **Divergence: this is nvidia_rs's own safety policy, not derived from 580.178.04.** Stock does
//! not refuse a clock change by temperature in the RM; its PMU throttles afterwards. Until that
//! policy is reproduced, any code that raises a clock (memory reclock first: [`mclk_pll`]) must
//! ask [`reclock_gate`] before the change, and [`must_fall_back`] while it runs.
//!
//! Limits are those of the Tesla M40 24 GB (VBIOS 84.00.56.00.03), read from stock 561.17 with
//! `nvidia-smi -q` on four cards: target 87 C (also in the VBIOS: the table that BIT 'P' v2 +0x50
//! points at, `0x0ae0` in 1/32 C), slowdown 89 C, shutdown 92 C. The gate keeps 2 C below the
//! target and fails closed: no valid sensor reading means no clock change.
//!
//! The reading is [`die_temperature_celsius`] (one register read; GM200's sensor is `0x200f8`).
//!
//! [`mclk_pll`]: crate::gpu::mclk_pll
//! [`die_temperature_celsius`]: crate::gpu::thermal_power::die_temperature_celsius

use crate::gpu::thermal_power::{die_temperature_celsius, DieSensor};

/// Highest temperature at which a clock may be raised: 2 C below the M40's 87 C target.
pub const RECLOCK_MAX_CELSIUS: i32 = 85;

/// What [`reclock_gate`] decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclockGate {
    /// The GPU is at or below [`RECLOCK_MAX_CELSIUS`]: the change may go ahead.
    Allow { celsius: i32 },
    /// The GPU is above [`RECLOCK_MAX_CELSIUS`]: keep the boot clocks.
    TooHot { celsius: i32 },
    /// The sensor gave no valid reading: keep the boot clocks.
    NoReading,
}

impl ReclockGate {
    /// Only [`ReclockGate::Allow`] permits a clock change.
    pub const fn allows(self) -> bool {
        matches!(self, Self::Allow { .. })
    }
}

/// Reads the die temperature of the GPU with `boot0` (`NV_PMC_BOOT_0`) once, through `read`
/// (called with the BAR0 register offset), and decides whether a clock may be raised.
pub fn reclock_gate(boot0: u32, read: impl FnOnce(u32) -> u32) -> ReclockGate {
    match die_temperature_celsius(DieSensor::for_pmc_boot0(boot0), read) {
        None => ReclockGate::NoReading,
        Some(celsius) if celsius > RECLOCK_MAX_CELSIUS => ReclockGate::TooHot { celsius },
        Some(celsius) => ReclockGate::Allow { celsius },
    }
}

/// While running at raised clocks: `true` when the caller must return to the boot clocks
/// (too hot, or the sensor stopped giving valid readings).
pub fn must_fall_back(boot0: u32, read: impl FnOnce(u32) -> u32) -> bool {
    !reclock_gate(boot0, read).allows()
}

#[cfg(test)]
#[path = "reclock_thermal_guard_tests.rs"]
mod tests;
