// SPDX-License-Identifier: MIT
//! Runs the ACR of driver 580.178.04 on a GP100, which protects the region of video memory that
//! FECS, GPCCS and the PMU get their signed firmware from, and takes everything back.
//!
//! The order is that of Linux v6.8 Nouveau for this chip (`nv130_chipset`: `gm200_acr` on
//! `gm200_pmu`, no SEC2): reset GR and PFIFO, set PGRAPH up, let the high-secure ACR on the PMU
//! protect the region. Nouveau's ACR also loads the two falcons out of it. The one of 580.178.04
//! leaves that to the PMU's own firmware, which this code does not start yet. [`stop`] puts GR in
//! reset, runs linux-firmware's unload image, which releases the region, and restores the
//! registers. NVIDIA's driver binds to the card again after that; it cannot while a region is still
//! protected. Nothing calls this yet.
use super::{
    acr_wpr_region::INDEXED_REGISTER as WPR_INFO,
    bar0_poll::is_pri_fault_word,
    gp100_cold_devinit_pio::{MAILBOX1, SCTL},
    gp100_gr_init::GR_CONFIG,
    gr_golden::FECS_MAILBOX0,
    gv11b_acr,
    legacy_hal::pre_gsp_boot::{
        FALCON_CPUCTL, FECS_FALCON_BASE, GPCCS_FALCON_BASE, NV_PMC_ENABLE as PMC_ENABLE,
    },
    ofa_nvjpg::FALCON_SCTL_OFF as FALCON_SCTL,
    pmu_ls_start::{CPUCTL, DMACTL, MAILBOX0},
    registers::RegisterIo,
};
use crate::{mmu::pramin, rmapi::status::TIMEOUT};
use nv_rs_abi::NvStatus;

pub mod checks;
pub mod graphics;
pub mod memory;
pub mod pmu;

use checks::{check_idle, devices, protects, regions, Bounds};
use graphics::MmuBuffers;
use memory::{AcrImage, Images, Layout};

const PMC_ENABLE_FIFO: u32 = 1 << 8;
/// How long firmware may take to answer.
const ANSWER_NS: u64 = 2_000_000_000;

/// Bring-up notes. The codes are those of the first code that started a Tesla P100 this way, so
/// that logs stay comparable.
pub mod note {
    /// 1 once the PMU took the instance block and the unload bootloader, before anything is
    /// protected.
    pub const PMU_PROOF: u32 = 0x4c47_0031;
    /// PMU mailbox 0 after each ACR run; 0 is success.
    pub const ACR_MAILBOX: u32 = 0x4c47_0033;
    /// Status of the runlist that made the start refuse the card as busy.
    pub const BUSY_RUNLIST: u32 = 0x4c47_0061;
    /// `NV_PMC_ENABLE` after every engine was enabled.
    pub const PMC_ENABLED: u32 = 0x4c47_0152;
    /// 1 when the PMU wants debug signatures.
    pub const PMU_DEBUG: u32 = 0x4c47_0300;
    /// 1 PMU reset, 2 instance bound, 3 bootloader staged, 4 ACR halted with mailbox 0, 5 region 1
    /// is the one asked for.
    pub const LOAD_STAGE: u32 = 0x4c47_0310;
    /// Region asked for, then region 1 as read back: start and end, start and limit, >> 16.
    pub const WPR_REQUESTED: u32 = 0x4c47_0313;
    pub const WPR_READ: u32 = 0x4c47_0315;
    /// Result of each try of the unload: 0 or an errno. There is a second one only after a failure.
    pub const UNLOAD_RESULT: u32 = 0x4c47_0317;
    /// The errno of the PMU's reset after a try, only when it failed. An earlier error of the try
    /// hides it in `UNLOAD_RESULT`.
    pub const UNLOAD_RESET: u32 = 0x4c47_0319;
    /// 0x320..=0x32d, see [`readouts`](super::readouts).
    pub const READOUTS: u32 = 0x4c47_0320;
    /// The [`Stage`](super::Stage) about to run; on a failure the stage, then the errno.
    pub const STAGE: u32 = 0x4c47_0330;
    pub const FAILED_STAGE: u32 = 0x4c47_0331;
    pub const FAILED_ERROR: u32 = 0x4c47_0332;
    /// Regions 1 and 2 >> 16: start and limit before the load, then after the unload.
    pub const WPR_BEFORE_AFTER: u32 = 0x4c47_0344;
    /// Steps of [`stop`](super::stop) that failed, 0 for none: bit 0 GR and PFIFO reset, 1 MMU
    /// buffers, 2 PMU reset or ACR unload, 3 a region is still protected, 4 `NV_PMC_ENABLE`. The
    /// first code had it at 0x350, where `gp100_cold_post` has its notes now.
    pub const STOP_FAILURES: u32 = 0x4c47_0360;
}

/// The steps of [`start`] as `note::STAGE` reports them. `Check` comes first; the gaps are steps of
/// the older code that this one does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Stage {
    Memory = 0,
    PmuProof = 1,
    Reset = 2,
    Enable = 3,
    MmuBuffers = 5,
    GraphicsInit = 8,
    AcrLoad = 9,
    Check = 11,
}

/// Register access with time and notes. `monotonic_ns` must advance across `tick`.
///
/// A write may fail only when the card is gone for good, so that every later access fails too. The
/// kernel's `nv_rs_pci_access` keeps to that: it refuses a register only once the device is removed
/// or disconnected, and neither is ever taken back.
pub trait Host: RegisterIo {
    fn delay_us(&mut self, microseconds: u32);
    fn monotonic_ns(&mut self) -> u64;
    /// Gives the CPU away until the next scheduler tick.
    fn tick(&mut self);
    fn note(&mut self, code: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register(NvStatus),
    /// A register that must read answered with a privilege error, or did not keep its value.
    Fault,
    /// Video memory did not keep what was written.
    Memory,
    Timeout,
    /// A region was protected before the start, or stays protected after the unload.
    Protected,
    /// PFIFO is in use: a runlist has entries, or BAR1 or its USERD window is bound. Or the session
    /// of a [`start`] [needs a stop](Session::needs_stop) first.
    Busy,
    /// The PMU is off, or the device table names no graphics engine.
    Absent,
    /// The firmware images do not fit the falcon or their place.
    Firmware,
    /// ACR mailbox 0 `0x10`: this board accepts none of the signatures.
    Refused,
    /// Any other nonzero ACR mailbox 0.
    Acr(u32),
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        if status == TIMEOUT {
            Self::Timeout
        } else {
            Self::Register(status)
        }
    }
}

impl From<pramin::Error> for Error {
    fn from(error: pramin::Error) -> Self {
        match error {
            pramin::Error::Register(status) => Self::Register(status),
            pramin::Error::Address | pramin::Error::Busy => Self::Memory,
        }
    }
}

impl From<gv11b_acr::Error> for Error {
    fn from(error: gv11b_acr::Error) -> Self {
        match error {
            gv11b_acr::Error::Io(status) => status.into(),
            _ => Self::Firmware,
        }
    }
}

impl Error {
    pub const fn errno(self) -> i32 {
        match self {
            Self::Timeout => -110,
            Self::Protected | Self::Busy => -16,
            Self::Absent => -19,
            Self::Firmware => -22,
            Self::Register(_) | Self::Fault | Self::Memory | Self::Refused | Self::Acr(_) => -5,
        }
    }
}

/// What has to be undone.
#[derive(Debug, Default)]
pub struct Session {
    /// Where everything lies, from the first use of the PMU until everything is put back.
    layout: Option<Layout>,
    regions: [Bounds; 2],
    pmc_enable: u32,
    /// `NV_PMC_ENABLE` bits of GR and PFIFO once they were cycled.
    reset_mask: u32,
    /// What the MMU's buffers were, once they were changed.
    mmu_buffers: Option<MmuBuffers>,
    /// The ACR ran, and no region was seen free since.
    acr_ran: bool,
    protected: bool,
}

impl Session {
    /// Whether [`stop`] has work left: after a good [`start`], and after a start or stop that could
    /// not put everything back. The session keeps what the registers were until that is done, also
    /// when no region is protected any more.
    pub fn needs_stop(&self) -> bool {
        self.layout.is_some()
    }

    /// Whether a region outlived a failed [`start`] or [`stop`], or may have, because the bounds did
    /// not read. NVIDIA's driver cannot start the card then. A power cut frees the region; whether
    /// less does is not known. After a good `start` this is false: `stop` releases that region.
    pub fn still_protected(&self) -> bool {
        self.protected
    }
}

/// What a wait looks at: `None` for a privilege error, which is no answer yet.
fn answer<R: RegisterIo>(io: &mut R, register: u32) -> Result<Option<u32>, Error> {
    let value = io.read32(register)?;
    Ok(Some(value).filter(|value| !is_pri_fault_word(*value)))
}

fn read<R: RegisterIo>(io: &mut R, register: u32) -> Result<u32, Error> {
    answer(io, register)?.ok_or(Error::Fault)
}

fn mask<R: RegisterIo>(io: &mut R, register: u32, mask: u32, value: u32) -> Result<(), Error> {
    let previous = read(io, register)?;
    Ok(io.write32(register, previous & !mask | value & mask)?)
}

/// As [`mask`], for a register whose value does not matter: whatever it reads as goes back.
fn touch<R: RegisterIo>(io: &mut R, register: u32, bits: u32) -> Result<(), Error> {
    let previous = io.read32(register)?;
    Ok(io.write32(register, previous | bits)?)
}

/// Up to 10 ms in steps of 10 us, for the states a falcon reaches at once.
/// `bar0_poll::poll_until_checked` wants the read and the delay as two closures, which cannot both
/// borrow one [`Host`].
fn settle<H: Host>(
    host: &mut H,
    mut ready: impl FnMut(&mut H) -> Result<bool, Error>,
) -> Result<(), Error> {
    for _ in 0..1000 {
        if ready(host)? {
            return Ok(());
        }
        host.delay_us(10);
    }
    Err(Error::Timeout)
}

/// Up to 2 s, for firmware to answer.
fn wait<H: Host>(
    host: &mut H,
    mut answer: impl FnMut(&mut H) -> Result<Option<u32>, Error>,
) -> Result<u32, Error> {
    let start = host.monotonic_ns();
    loop {
        if let Some(value) = answer(host)? {
            return Ok(value);
        }
        if host.monotonic_ns().wrapping_sub(start) >= ANSWER_NS {
            return Err(Error::Timeout);
        }
        host.tick();
    }
}

/// How far a boot got: PMU CPUCTL, mailboxes 0 and 1 and SCTL; region 1 raw; the GPC config; FECS
/// CPUCTL and SCTL; GPCCS CPUCTL and SCTL; FECS mailbox 0; `NV_PMC_ENABLE`; PMU DMACTL.
#[inline(never)]
fn readouts<H: Host>(host: &mut H) {
    // Without it the index could not be put back, so the bounds are left out.
    let index = read(host, WPR_INFO).ok().map(|word| word & 0xf);
    for (code, (select, register)) in (note::READOUTS..).zip([
        (0, CPUCTL),
        (0, MAILBOX0),
        (0, MAILBOX1),
        (0, SCTL),
        (2, WPR_INFO),
        (3, WPR_INFO),
        (0, GR_CONFIG),
        (0, FECS_FALCON_BASE + FALCON_CPUCTL),
        (0, FECS_FALCON_BASE + FALCON_SCTL),
        (0, GPCCS_FALCON_BASE + FALCON_CPUCTL),
        (0, GPCCS_FALCON_BASE + FALCON_SCTL),
        (0, FECS_MAILBOX0),
        (0, PMC_ENABLE),
        (0, DMACTL),
    ]) {
        if select != 0 {
            if index.is_none() {
                continue;
            }
            let _ = host.write32(WPR_INFO, select);
        }
        let value = host.read32(register).unwrap_or(u32::MAX);
        host.note(code, value);
    }
    if let Some(index) = index {
        let _ = host.write32(WPR_INFO, index);
    }
}

/// Runs one step under its stage number.
fn step<H: Host, T>(
    host: &mut H,
    stage: Stage,
    run: impl FnOnce(&mut H) -> Result<T, Error>,
) -> Result<T, Error> {
    host.note(note::STAGE, stage as u32);
    let result = run(host);
    if let Err(error) = &result {
        host.note(note::FAILED_STAGE, stage as u32);
        host.note(note::FAILED_ERROR, error.errno() as u32);
        readouts(host);
    }
    result
}

fn run<H: Host>(
    host: &mut H,
    session: &mut Session,
    layout: Layout,
    images: &Images<'_>,
    init_graphics: impl FnOnce(&mut H) -> Result<(), Error>,
) -> Result<(), Error> {
    step(host, Stage::Memory, |host| {
        memory::write(host, layout, images)
    })?;
    session.layout = Some(layout);
    step(host, Stage::PmuProof, |host| {
        pmu::prove(host, layout, &images.unload)
    })?;
    step(host, Stage::Reset, |host| {
        let bits = devices(host)?.graphics | PMC_ENABLE_FIFO;
        session.reset_mask = bits;
        graphics::cycle(host, bits)
    })?;
    step(host, Stage::Enable, |host| {
        host.write32(PMC_ENABLE, u32::MAX)?;
        let enabled = host.read32(PMC_ENABLE)?;
        host.note(note::PMC_ENABLED, enabled);
        Ok(())
    })?;
    step(host, Stage::MmuBuffers, |host| {
        session.mmu_buffers = Some(MmuBuffers::read(host)?);
        MmuBuffers::of(layout).write(host)
    })?;
    step(host, Stage::GraphicsInit, init_graphics)?;
    step(host, Stage::AcrLoad, |host| {
        pmu::load_acr(host, session, layout, &images.load)
    })
}

/// Sets the graphics engine up and protects the region. `init_graphics` is PGRAPH's setup
/// ([`gp100_gr_init::init`](super::gp100_gr_init::init)). No channel may exist.
///
/// A card with a protected region, or with PFIFO in use, is refused before anything is changed. To
/// read the bounds of the regions, the selector in `WPR_INFO` is written, and it is put back before
/// the refusal.
///
/// On an error [`stop`] has run already, and its own error is only in the notes. So the caller asks
/// [`Session::needs_stop`] and [`Session::still_protected`] after every error.
#[inline(never)]
pub fn start<H: Host>(
    host: &mut H,
    session: &mut Session,
    layout: Layout,
    images: &Images<'_>,
    init_graphics: impl FnOnce(&mut H) -> Result<(), Error>,
) -> Result<(), Error> {
    if session.needs_stop() {
        // It would take what the last start left behind for the card's own values.
        return Err(Error::Busy);
    }
    let (regions, pmc_enable) = step(host, Stage::Check, |host| {
        // Until the bounds are read.
        session.protected = true;
        let found = regions(host)?;
        session.protected = found.into_iter().any(protects);
        if session.protected {
            return Err(Error::Protected);
        }
        check_idle(host)?;
        Ok((found, read(host, PMC_ENABLE)?))
    })?;
    *session = Session {
        regions,
        pmc_enable,
        ..Session::default()
    };
    let result = run(host, session, layout, images, init_graphics);
    if result.is_err() {
        let _ = stop(host, session, Some(images.unload));
    }
    result
}

/// `Error::Protected` also when the bounds cannot be read.
fn check_released<H: Host>(host: &mut H, before: [Bounds; 2]) -> Result<(), Error> {
    let after = regions(host).map_err(|_| Error::Protected)?;
    for (code, (was, now)) in (note::WPR_BEFORE_AFTER..)
        .step_by(4)
        .zip(before.into_iter().zip(after))
    {
        for (code, bound) in (code..).zip([was.0, was.1, now.0, now.1]) {
            host.note(code, (bound >> 16) as u32);
        }
    }
    if after.into_iter().any(protects) {
        return Err(Error::Protected);
    }
    Ok(())
}

/// Takes the PMU back, and with it the region if the ACR ran. Returns how that went and whether the
/// regions are free. A failed try is repeated once, without the image when the regions are free by
/// then. It is not repeated when the board refuses the image: that answer does not change.
#[inline(never)]
fn release<H: Host>(
    host: &mut H,
    session: &Session,
    layout: Layout,
    unload: Option<AcrImage<'_>>,
) -> (Result<(), Error>, Result<(), Error>) {
    let mut attempt = |run_image: bool| {
        let unloaded = if run_image {
            let unloaded = match &unload {
                Some(unload) => pmu::unload_acr(host, layout, unload),
                None => pmu::reset(host).and(Err(Error::Firmware)),
            };
            let errno = unloaded.map_or_else(Error::errno, |()| 0);
            host.note(note::UNLOAD_RESULT, errno as u32);
            unloaded
        } else {
            pmu::reset(host)
        };
        (unloaded, check_released(host, session.regions))
    };
    match attempt(session.acr_ran) {
        done @ ((Ok(()), Ok(())) | (Err(Error::Refused), _)) => done,
        (_, released) => attempt(session.acr_ran && released.is_err()),
    }
}

fn restore_enables<H: Host>(host: &mut H, value: u32) -> Result<(), Error> {
    host.write32(PMC_ENABLE, value)?;
    if host.read32(PMC_ENABLE)? != value {
        return Err(Error::Fault);
    }
    Ok(())
}

/// Puts GR into reset, releases the region and restores the registers. The caller has stopped every
/// channel. Every step runs even when an earlier one failed; the first error is returned. Without
/// `unload` everything else is put back, but the region stays protected. While the session
/// [needs a stop](Session::needs_stop), another call tries all of it again, but without the unload
/// image once the region is free.
#[inline(never)]
pub fn stop<H: Host>(
    host: &mut H,
    session: &mut Session,
    unload: Option<AcrImage<'_>>,
) -> Result<(), Error> {
    // The first use of the PMU comes before every other change that needs undoing.
    let Some(layout) = session.layout else {
        // `start` changed nothing, so a region that it found is not one this can release.
        return if session.protected {
            Err(Error::Protected)
        } else {
            Ok(())
        };
    };
    let mut failures = 0;
    let mut result = Ok(());
    let mut keep = |bit: u32, outcome: Result<(), Error>| {
        if outcome.is_err() {
            failures |= 1 << bit;
            result = result.and(outcome);
        }
    };
    if session.reset_mask != 0 {
        keep(0, graphics::reset(host, session.reset_mask));
    }
    if let Some(buffers) = session.mmu_buffers {
        keep(1, buffers.write(host));
    }
    let (unloaded, released) = release(host, session, layout, unload);
    keep(2, unloaded);
    keep(3, released);
    // Also when GR was not cycled: the reset of the PMU leaves it on.
    keep(4, restore_enables(host, session.pmc_enable));
    session.protected = released.is_err();
    session.acr_ran &= session.protected;
    if failures == 0 {
        *session = Session::default();
    }
    host.note(note::STOP_FAILURES, failures);
    if result.is_err() {
        readouts(host);
    }
    result
}

#[cfg(test)]
#[path = "gp100_secure_boot/card_tests.rs"]
mod card;
#[cfg(test)]
#[path = "gp100_secure_boot_tests.rs"]
mod tests;
