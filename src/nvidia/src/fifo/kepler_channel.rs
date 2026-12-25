//! Kepler GK10x channel control: the register operations that differ from Maxwell.
//!
//! The runlist submission, the instance block bind and unbind and the channel disable are the
//! same as Maxwell's: `encode_runlist_submit_mmio`, `ccsr_bind_mmio`, `ccsr_unbind_mmio` and
//! `ccsr_disable_mmio` in `legacy_hal::fifo`. Kepler's runlist entry is there too,
//! `encode_runlist_channel_v1`.
//!
//! The bodies are those the 470.256.02 FIFO installers select for GK107. nouveau
//! `nvkm/engine/fifo/gk104.c` does the same.
//!
//! This only builds the operations. Nothing here touches a register.
use crate::gpu::legacy_hal::fifo::ccsr_status_reg;
use crate::gpu::legacy_hal::MmioOp;

/// `NV_PFIFO_PREEMPT`.
pub const PREEMPT: u32 = 0x2634;
pub const PREEMPT_PENDING: u32 = 1 << 20;
/// Maxwell sets bit 8 instead.
pub const CCSR_ENABLE_SET: u32 = 1 << 10;
const CCSR_RUNLIST_SHIFT: u32 = 16;
const CCSR_RUNLIST_MASK: u32 = 0xf << CCSR_RUNLIST_SHIFT;

/// Puts the channel on `runlist`. This comes before the bind (`_nv020208rm`). `status` is the
/// value read from `ccsr_status_reg(channel)`.
pub const fn set_runlist(channel: u16, runlist: u8, status: u32) -> Option<MmioOp> {
    if channel > 0xfff || runlist > 0xf {
        return None;
    }
    Some(MmioOp::Write32 {
        reg: ccsr_status_reg(channel as u32),
        val: status & !CCSR_RUNLIST_MASK | (runlist as u32) << CCSR_RUNLIST_SHIFT,
    })
}

/// Enables the channel (`_nv020221rm`). `status` is as in `set_runlist`, read again.
pub const fn enable(channel: u16, status: u32) -> Option<MmioOp> {
    if channel > 0xfff {
        return None;
    }
    Some(MmioOp::Write32 {
        reg: ccsr_status_reg(channel as u32),
        val: status | CCSR_ENABLE_SET,
    })
}

/// Preempts one channel (`_nv020641rm`) and waits until it is off its engine. After a copy
/// engine MMU fault on GK107 this wait ended, but the next runlist submission stayed pending
/// until PFIFO was reset.
pub const fn preempt(channel: u16) -> Option<[MmioOp; 2]> {
    if channel > 0xfff {
        return None;
    }
    Some([
        MmioOp::Write32 {
            reg: PREEMPT,
            val: channel as u32,
        },
        MmioOp::Poll32 {
            reg: PREEMPT,
            mask: PREEMPT_PENDING,
            expect: 0,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::legacy_hal::fifo;

    const fn write(reg: u32, val: u32) -> MmioOp {
        MmioOp::Write32 { reg, val }
    }

    /// The writes that ran channel 3 on runlist 4 (copy engine 0) of an NVS 510 (GK107), with
    /// the instance block at 0x8000000 and the runlist at 0x8002000 in video memory.
    #[test]
    fn a_channel_starts_and_stops_with_the_words_that_ran_on_gk107() {
        assert_eq!(set_runlist(3, 4, 0), Some(write(0x80_001c, 0x0004_0000)));
        assert_eq!(
            fifo::ccsr_bind_mmio(3, 0x800_0000, 0),
            write(0x80_0018, 0x8000_8000)
        );
        assert_eq!(enable(3, 0x1104_0000), Some(write(0x80_001c, 0x1104_0400)));
        assert_eq!(fifo::encode_runlist_channel_v1(3), [3, 0]);
        let submit = |entries| fifo::encode_runlist_submit_mmio(0x8002, 0, entries, 4);
        let pending = MmioOp::Poll32 {
            reg: 0x22a4,
            mask: 1 << 20,
            expect: 0,
        };
        assert_eq!(
            submit(1),
            [write(0x2270, 0x8002), write(0x2274, 0x0040_0001), pending]
        );

        assert_eq!(
            fifo::ccsr_disable_mmio(3, 0x0004_0001),
            write(0x80_001c, 0x0004_0801)
        );
        let idle = MmioOp::Poll32 {
            reg: 0x2634,
            mask: 0x10_0000,
            expect: 0,
        };
        assert_eq!(preempt(3), Some([write(0x2634, 3), idle]));
        assert_eq!(submit(0)[1], write(0x2274, 0x0040_0000));
        assert_eq!(fifo::ccsr_unbind_mmio(3), write(0x80_0018, 0));
    }

    #[test]
    fn a_new_runlist_replaces_only_the_old_one() {
        assert_eq!(
            set_runlist(0xfff, 0xf, 0xfff2_ffff),
            Some(write(0x80_7ffc, 0xffff_ffff))
        );
        assert_eq!(
            set_runlist(0, 0, 0xffff_ffff),
            Some(write(0x80_0004, 0xfff0_ffff))
        );
    }

    #[test]
    fn values_that_do_not_fit_are_refused() {
        assert_eq!(set_runlist(0x1000, 0, 0), None);
        assert_eq!(set_runlist(0, 0x10, 0), None);
        assert_eq!(enable(0x1000, 0), None);
        assert_eq!(preempt(0x1000), None);
    }
}
