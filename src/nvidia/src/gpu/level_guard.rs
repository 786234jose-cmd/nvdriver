//! Teardown decisions of the direct bring-up levels (`kernel/acr_bringup.rs`,
//! `kernel/pmu_bringup.rs`, `kernel/adapter_start.rs`) that need no register:
//! kept here so that a host test covers them. Nothing in this module is
//! original behaviour; it is the replacement's own safety policy, written
//! after the review in reports/bringup-level8-9-code-review.md.
use nv_rs_abi::NvStatus;

/// What is known about a device that holds bus addresses of system memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// PCI bus mastering was turned off and the write was confirmed.
    pub mastering_off: bool,
    /// Every Falcon that was given one of the addresses is known stopped:
    /// detached by its own unload, reset with status 0, or read as halted.
    pub falcons_stopped: bool,
    /// Every mapping of the memory in a Falcon address space was removed.
    pub unmapped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// The device can no longer write the memory: free it.
    Free,
    /// It still could: keep the allocation, and say so. A leaked page is
    /// reported; a freed page a Falcon still writes is silent corruption of
    /// whatever the kernel puts there next.
    Leak,
}

/// Whether system memory given to the device may go back to the kernel.
pub const fn dma_release(reach: Reach) -> Release {
    if reach.mastering_off || (reach.falcons_stopped && reach.unmapped) {
        Release::Free
    } else {
        Release::Leak
    }
}

/// The protected-region registers at the points a level samples them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regions {
    /// A load that did not return 0 left SEC2 neither halted nor stopped.
    pub sec2_unconfirmed: bool,
    /// After the unload (or after the load when no unload was due).
    pub set_after_unload: bool,
    /// The unload ran and did not return 0.
    pub unload_failed: bool,
    /// After the cleanup, as the last access of the level.
    pub set_at_end: bool,
}

impl Regions {
    /// The alarm: a region reads as set, or nothing confirms that none will be.
    pub const fn alarm(self) -> bool {
        self.sec2_unconfirmed || self.set_after_unload || self.unload_failed || self.set_at_end
    }
}

/// Whether the unload must run: always after a load that returned 0, when a
/// region was set at entry, and whenever a region reads as set.
pub const fn unload_due(set_at_entry: bool, loaded: bool, set_now: bool) -> bool {
    set_at_entry || loaded || set_now
}

/// The first error of restore steps that were all attempted: the caller runs
/// every step, keeps each result, and reports through this. A failed step
/// must never keep a later one from running.
pub fn first_error<E: Copy, const N: usize>(results: [Result<(), E>; N]) -> Result<(), E> {
    for result in results {
        result?;
    }
    Ok(())
}

/// A wall-clock budget for the optional part of a level (the starts). Once
/// it is spent no further start is made and every wait still running ends at
/// the budget's deadline; the teardown is not under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    deadline_ns: u64,
}

impl Budget {
    /// Default intervals the starts of a level may take together.
    pub const INTERVALS: u32 = 8;
    /// Upper bound of one interval for this purpose (30 s: the largest
    /// default the timeout configuration produces without emulation scale).
    pub const MAX_INTERVAL_US: u32 = 30_000_000;

    pub const fn start(now_ns: u64, default_us: u32) -> Self {
        let interval = if default_us > Self::MAX_INTERVAL_US {
            Self::MAX_INTERVAL_US
        } else {
            default_us
        };
        Self::lasting(now_ns, interval as u64 * Self::INTERVALS as u64)
    }
    /// A budget of `us` microseconds.
    pub const fn lasting(now_ns: u64, us: u64) -> Self {
        Self {
            deadline_ns: now_ns.saturating_add(us.saturating_mul(1000)),
        }
    }
    pub const fn deadline_ns(self) -> u64 {
        self.deadline_ns
    }
    pub const fn spent(self, now_ns: u64) -> bool {
        now_ns >= self.deadline_ns
    }
    /// A wait's own deadline, cut at the budget.
    pub const fn clamp(self, deadline_ns: u64) -> u64 {
        if deadline_ns > self.deadline_ns {
            self.deadline_ns
        } else {
            deadline_ns
        }
    }
}

/// The status a level reports for a cleanup that did not complete.
pub const CLEANUP_INCOMPLETE: NvStatus = NvStatus(0x40);

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    #[test]
    fn memory_is_freed_only_when_the_device_cannot_reach_it() {
        let reach = |mastering_off, falcons_stopped, unmapped| Reach {
            mastering_off,
            falcons_stopped,
            unmapped,
        };
        // Bus mastering off is enough by itself.
        assert_eq!(dma_release(reach(true, false, false)), Release::Free);
        // With it on, a stopped Falcon and no mapping left are both needed.
        assert_eq!(dma_release(reach(false, true, true)), Release::Free);
        assert_eq!(dma_release(reach(false, true, false)), Release::Leak);
        assert_eq!(dma_release(reach(false, false, true)), Release::Leak);
        assert_eq!(dma_release(reach(false, false, false)), Release::Leak);
    }

    #[test]
    fn a_region_set_at_any_sample_raises_the_alarm() {
        let clear = Regions {
            sec2_unconfirmed: false,
            set_after_unload: false,
            unload_failed: false,
            set_at_end: false,
        };
        assert!(!clear.alarm());
        // The case of finding F1: clear at both early samples, set at the end.
        assert!(Regions {
            set_at_end: true,
            ..clear
        }
        .alarm());
        assert!(Regions {
            sec2_unconfirmed: true,
            ..clear
        }
        .alarm());
        assert!(Regions {
            set_after_unload: true,
            ..clear
        }
        .alarm());
        assert!(Regions {
            unload_failed: true,
            ..clear
        }
        .alarm());
        // The unload runs whenever a region reads as set.
        assert!(unload_due(false, false, true));
        assert!(unload_due(false, true, false));
        assert!(unload_due(true, false, false));
        assert!(!unload_due(false, false, false));
    }

    #[test]
    fn the_first_error_of_all_attempted_restores_is_reported() {
        // The shape first-open teardown uses: every write is made, then judged.
        let mut written = Vec::new();
        let mut write = |register: u32, fails: Option<i32>| {
            written.push(register);
            fails.map_or(Ok(()), Err)
        };
        let pmc = write(0x200, Some(-19));
        let bus = write(0x1140, Some(-5));
        assert_eq!(first_error([pmc, bus]), Err(-19));
        assert_eq!(written, [0x200, 0x1140]);
        assert_eq!(first_error([Ok(()), Err(-5)]), Err(-5));
        assert_eq!(first_error::<i32, 2>([Ok(()), Ok(())]), Ok(()));
    }

    #[test]
    fn the_budget_cuts_waits_and_stops_further_starts() {
        let budget = Budget::start(1_000, 4_000_000);
        assert_eq!(budget.deadline_ns(), 1_000 + 32_000_000_000);
        assert!(!budget.spent(32_000_000_999));
        assert!(budget.spent(32_000_001_000));
        // A wait that would end later ends at the budget; an earlier one is kept.
        assert_eq!(budget.clamp(40_000_000_000), budget.deadline_ns());
        assert_eq!(budget.clamp(5_000), 5_000);
        // A scaled default interval does not scale the budget beyond 8 x 30 s.
        let scaled = Budget::start(0, 240_000_000);
        assert_eq!(scaled.deadline_ns(), 240_000_000_000);
        // No overflow at the end of the clock.
        assert_eq!(Budget::start(u64::MAX - 5, 1).deadline_ns(), u64::MAX);
    }
}
