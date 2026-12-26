use core::{
    cell::{Cell, RefCell},
    hint::black_box,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    fan_cooler::{self, PmuFanOwnership},
    gv100_p0_boost::{
        self, GpcClockLock, P0GpcClampNotice, SavedP0State, ThermalTier, NAFLL_GPC, NAFLL_NVD, NAFLL_OFF_SW_FREQ_REQ,
        NAFLL_SYS, NAFLL_XBAR, VID0_PWM_0, VID0_PWM_1,
    },
    gv100_pmu_tables::{self, card_rail::CardRail},
    level_guard, pmu_bar2, pmu_events,
    pmu_fbq::{
        self, FixedSurface, Io, Queue, Transport, COMMAND_ELEMENT, ELEMENTS, HPQ_HEAD, LPQ_HEAD,
        LPQ_OFFSET, MESSAGE_ELEMENT, MSGQ_HEAD, MSGQ_OFFSET, MSGQ_TAIL, REQUEST_OFFSET,
    },
    pmu_irq_service::{self, self as irq},
    pmu_level, pmu_unload, pmu_volt,
    registers::RegisterIo,
};
use nv_rs_core::mmu::bar2_setup::{self, Inputs, Plan, Wait};
use pmu_volt::{
    SS_OFF_VOLT_RAIL_GET_STATUS as BASE, SS_SIZE_VOLT_RAIL_GET_STATUS as SIZE,
    VOLT_RAIL_STATUS_ENTRY_BYTES as ENTRY, VOLT_RAIL_STATUS_HDR_BYTES as HDR,
};
use std::collections::BTreeMap;

mod clock {
    use super::*;
    thread_local! {
        pub static NS: Cell<u64> = const { Cell::new(0) };
    }
    pub struct LinuxClock;
    impl LinuxClock {
        pub fn monotonic_ns(self) -> u64 {
            NS.get()
        }
    }
}

#[derive(Default)]
struct State {
    transport: RefCell<Transport>,
    budget: RefCell<Option<level_guard::Budget>>,
    volt_pacing: RefCell<pmu_volt::VoltAskPacing>,
    status_shape: RefCell<Option<(u32, u16)>>,
    replies_clean: RefCell<bool>,
    power_pacing: RefCell<pmu_volt::PowerReadPacing>,
    input_limits: RefCell<gv100_pmu_tables::PwrInputLimits>,
    input_power_mw: RefCell<[u32; 4]>,
    input_limit_logged: RefCell<bool>,
    power_req_buf: RefCell<Vec<u8>>,
    pmu_vbios: RefCell<Option<PmuVbios>>,
    fan_channel_row: RefCell<Option<(u8, [u8; pmu_volt::THERM_CHANNEL_ENTRY_BYTES])>>,
    fan: RefCell<Option<FanSession>>,
    therm_loaded: RefCell<bool>,
    kernel_state: RefCell<u32>,
    events: RefCell<pmu_events::Tally>,
    deferred: RefCell<u32>,
    reset_pending: RefCell<bool>,
}

struct PmuVbios(Vec<u8>);

impl PmuVbios {
    fn tables(&self) -> Option<gv100_pmu_tables::Vbios<'_>> {
        gv100_pmu_tables::Vbios::new(&self.0, 0, 0x400, 0)
    }

    /// One type-1 fan policy names `channel`, which is provider 5 of GPU device 0.
    fn with_fan_policy(channel: u8) -> Self {
        let mut rom = vec![0u8; 0x400];
        rom[..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
        rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
        rom[12..18].copy_from_slice(&[b'P', 2, 0x60, 0, 0x40, 0]);
        // Thermal devices, thermal channels, fan policies.
        rom[0x54..0x56].copy_from_slice(&[0x00, 0x01]);
        rom[0x88..0x8a].copy_from_slice(&[0x10, 0x01]);
        rom[0x9c..0x9e].copy_from_slice(&[0x00, 0x02]);
        rom[0x100..0x105].copy_from_slice(&[0x10, 4, 3, 1, 1]);
        rom[0x110..0x114].copy_from_slice(&[0x10, 9, 5, 16]);
        for row in rom[0x119..0x169].chunks_exact_mut(5) {
            row.copy_from_slice(&[1, 0, 5, 0, 0]);
        }
        rom[0x200..0x209].copy_from_slice(&[0x10, 4, 54, 1, 1, 0, 0, 200, 0]);
        rom[0x204 + 53] = channel;
        Self(rom)
    }

    /// The policy of `with_fan_policy(0)` with a curve, and the cooler that it names.
    fn with_fan() -> Self {
        let Self(mut rom) = Self::with_fan_policy(0);
        rom[0x209..0x218].copy_from_slice(&[0x42, 0, 0xbe, 0xff, 0x23, 0x2b, 10, 1, 0, 2, 0x80, 0, 50, 50, 50]);
        rom[0x219..0x225].copy_from_slice(&[1, 0, 0x4c, 4, 2, 0, 0x4c, 4, 3, 0, 0x4c, 4]);
        rom[0x204 + 49] = 0xff;
        rom[0x98..0x9a].copy_from_slice(&[0x00, 0x03]);
        rom[0x300..0x304].copy_from_slice(&[0x10, 4, 26, 1]);
        rom[0x304..0x311].copy_from_slice(&[2, 1, 10, 90, 0x3d, 3, 0, 0x10, 0, 0, 9, 0xa8, 0x61]);
        rom[0x311..0x31e].copy_from_slice(&[0, 0xa0, 0x0b, 0xa0, 0x0f, 0, 0x12, 0xb8, 0x0b, 0, 80, 0, 0]);
        // DCB 4.1 and its GPIO table: tach and PWM.
        rom[0x36..0x38].copy_from_slice(&[0x40, 0x03]);
        rom[0x340..0x34c].copy_from_slice(&[0x41, 35, 0, 0, 0, 0, 0xcb, 0xbd, 0xdc, 0x4e, 0x70, 0x03]);
        rom[0x370..0x380].copy_from_slice(&[0x41, 6, 2, 5, 0, 0, 21, 0x3d, 0, 0, 0, 16, 9, 0, 0, 0xa0]);
        Self(rom)
    }
}

// The standalone fixture cannot include the kernel GPU state module.
mod gpu {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PendingPmuVoltRestore {
        pub cur_uv: u32,
        pub target_uv: u32,
    }
}

fn with_parts_transport<R>(state: &State, f: impl FnOnce(&Transport) -> R) -> R {
    f(&state.transport.borrow())
}

fn set_parts_budget(state: &State, budget: Option<level_guard::Budget>) {
    *state.budget.borrow_mut() = budget;
}

const GPC_REQUEST: u32 = NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ;

struct Reg {
    retained_volt: Vec<gpu::PendingPmuVoltRestore>,
    cpuctl: Cell<u32>,
    pwm0: Cell<u32>,
    pwm1: Cell<u32>,
    pwm_reads: Vec<u32>,
    fail_read: Option<u32>,
    icd_sel: Cell<u32>,
    icd_writes: RefCell<Vec<u32>>,
    fan_source: u32,
    fan_reads: usize,
    /// The clock and temperature registers, for the tests that set clocks.
    clocks: BTreeMap<u32, u32>,
    /// Each write to the GPC clock, and the rail at that time.
    gpc_writes: Vec<(u16, u32)>,
}

impl RegisterIo for Reg {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.clocks.contains_key(&offset) || matches!(offset, VID0_PWM_0 | VID0_PWM_1) {
            return Reg::read32(self, offset);
        }
        self.fan_reads += 1;
        Ok(match offset {
            _ if self.fail_read == Some(offset) => return Err(pmu_fbq::INVALID_STATE),
            0x11_8f10 => self.fan_source,
            0x2_04b0 => 0x60,
            other => panic!("unexpected register read {other:#x}"),
        })
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if offset == GPC_REQUEST {
            self.gpc_writes.push(((value >> 4) as u16 & 0x1ff, self.rail_uv()));
        }
        // Only the PMU moves the rail: a direct write to its PWM is lost.
        if !matches!(offset, VID0_PWM_0 | VID0_PWM_1) {
            assert!(self.clocks.insert(offset, value).is_some(), "unexpected register write {offset:#x}");
        }
        Ok(())
    }
}

impl Default for Reg {
    fn default() -> Self {
        Self {
            retained_volt: Vec::new(),
            cpuctl: Cell::new(0),
            pwm0: Cell::new(0x00a0),
            pwm1: Cell::new(0x0043),
            pwm_reads: Vec::new(),
            fail_read: None,
            icd_sel: Cell::new(0),
            icd_writes: RefCell::new(Vec::new()),
            fan_source: 0x0800_0000,
            fan_reads: 0,
            clocks: BTreeMap::new(),
            gpc_writes: Vec::new(),
        }
    }
}

type LockedGpuRegisters = Reg;

impl Reg {
    /// A GV100 at its boot clocks.
    fn set_boot_clocks(&mut self) {
        self.clocks = BTreeMap::from([
            (gv100_p0_boost::PMC_BOOT_0, gv100_p0_boost::BOOT0_GV100),
            (gv100_p0_boost::LDIV_0, 0x8710_0404),
            (gv100_p0_boost::LDIV_1, 0x8710_0404),
            (gv100_p0_boost::THERM_TEMP_C, 50),
            (0x2_0460, 0),
        ]);
        for base in [NAFLL_XBAR, NAFLL_NVD, NAFLL_SYS, NAFLL_GPC] {
            self.clocks.insert(base, gv100_p0_boost::NAFLL_LOCKED_MASK);
            self.clocks.insert(base + NAFLL_OFF_SW_FREQ_REQ, 74 << 4);
        }
    }

    fn gpc_ndiv(&self) -> u16 {
        (self.clocks[&(GPC_REQUEST)] >> 4) as u16 & 0x1ff
    }

    fn rail_uv(&self) -> u32 {
        gv100_p0_boost::vid_pwm_to_rail_uv(self.pwm0.get(), self.pwm1.get()).unwrap()
    }

    fn retain_gv100_p0(&mut self, _: SavedP0State) {}

    fn clear_retained_gv100_p0(&mut self) {}

    fn retain_gv100_idle_pcie_gen(&mut self, _: nv_rs_core::gpu::pcie_bif::PcieSpeed) {}

    fn clear_retained_gv100_idle_pcie_gen(&mut self) {}

    fn clear_retained_gv100_pmu_volt(&mut self) {
        self.retained_volt.clear();
    }

    fn retain_gv100_pmu_volt(&mut self, pending: gpu::PendingPmuVoltRestore) {
        self.retained_volt.push(pending);
    }

    fn retained_gv100_pmu_volt(&self) -> Option<gpu::PendingPmuVoltRestore> {
        self.retained_volt.last().copied()
    }

    fn retained_gv100_p0(&self) -> Option<SavedP0State> {
        None
    }

    fn reserve_gv100_recovery_slot(&mut self) -> bool {
        true
    }

    fn release_clean_gv100_recovery_slot(&mut self) {
        assert!(self.retained_volt.is_empty());
    }

    fn pci_token(&self) -> u32 {
        0
    }
    fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
        if matches!(off, VID0_PWM_0 | VID0_PWM_1) {
            self.pwm_reads.push(off);
        }
        if self.fail_read == Some(off) {
            return Err(pmu_fbq::INVALID_STATE);
        }
        Ok(match off {
            0x0010_a100 => self.cpuctl.get(),
            0x0010_a20c => match self.icd_sel.get() >> 8 {
                0x15 => 0x0002_3695,
                0x14 => 0x0000_ff00,
                0x0e => 0x0000_0042,
                _ => 0,
            },
            fan_cooler::NV_PGC6_SCI_FAN_CFG0 => self.fan_source,
            VID0_PWM_0 => self.pwm0.get(),
            VID0_PWM_1 => self.pwm1.get(),
            other if self.clocks.contains_key(&other) => self.clocks[&other],
            other => panic!("unexpected register read {other:#x}"),
        })
    }
    fn write32(&mut self, off: u32, val: u32) -> Result<(), NvStatus> {
        assert_eq!(off, 0x0010_a200);
        self.icd_sel.set(val);
        self.icd_writes.borrow_mut().push(val);
        Ok(())
    }
}

fn nv_rs_pci_gpu_id(_: u32) -> u32 {
    0
}

thread_local! {
    static POWER_LOGS: RefCell<Vec<(u32, u32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    static SCALE_LOGS: RefCell<Vec<(u32, u32, u32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    static FORBID_SET: Cell<bool> = const { Cell::new(false) };
    static FAN_CONTROL: Cell<bool> = const { Cell::new(true) };
    static FAN_LOGS: RefCell<Vec<(u32, u32, bool)>> = const { RefCell::new(Vec::new()) };
    static POWER_UPLOADS: Cell<usize> = const { Cell::new(0) };
    static CLAMP_LOGS: RefCell<Vec<(u16, u16)>> = const { RefCell::new(Vec::new()) };
}

fn reset_logs() {
    POWER_LOGS.with(|v| v.borrow_mut().clear());
    SCALE_LOGS.with(|v| v.borrow_mut().clear());
    CLAMP_LOGS.with(|v| v.borrow_mut().clear());
    FORBID_SET.set(false);
}

#[test]
fn staged_rail_claim_is_refused_at_unload_entry_and_after_remap() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let io = &mut PmuIo::started(&state, &rpc);
    let base = io.space.surface_offset();
    let claim = io.space.claim_surface().unwrap();
    let mut entry = [0; ENTRY];
    let offset = BASE + HDR as u32;
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Ok(())
    );
    assert_eq!(io.rail_reads, [(offset, ENTRY)]);
    io.rail_reads.clear();
    entry.fill(0x5a);
    let writes = io.bar2_bytes_written;

    unload_entry(io);
    assert_eq!(io.space.surface_offset(), base);
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Err(NvStatus(0x40)),
        "unload entry must reject the acquired claim"
    );
    assert_eq!(runtime_pmu_volt_rail_status(io, 0), (0x84, None));
    assert!(io.posts.is_empty());
    assert!(io.rail_reads.is_empty());
    assert_eq!(io.bar2_bytes_written, writes);

    io.remap_surface();
    assert_eq!(io.space.surface_offset(), base);
    let current = io.space.claim_surface().unwrap();
    assert_ne!(current, claim);
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Err(NvStatus(0x40)),
        "a new mapping at the same extent must reject the old claim"
    );
    assert!(io.rail_reads.is_empty());
    assert_eq!(entry, [0x5a; ENTRY]);
    assert_eq!(
        pmu_read_claimed_surface(io, current, offset, &mut entry),
        Ok(())
    );
    assert_eq!(io.rail_reads, [(offset, ENTRY)]);
}

#[test]
fn rail_claim_lost_during_the_command_refuses_the_readback() {
    for loss in [ClaimLoss::Revoked, ClaimLoss::Remapped] {
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        let base = io.space.surface_offset();
        let claim = io.space.claim_surface().unwrap();
        io.claim_loss_on_reply = Some(loss);

        assert_eq!(
            runtime_pmu_volt_rail_status(io, 0),
            (0x85, None),
            "{loss:?}: the readback must use the claim taken before staging"
        );
        assert!(io.rail_reads.is_empty(), "{loss:?}");
        // The command itself completed, and the surface is still mapped at the
        // same offset, so only the lost claim can have refused the readback.
        assert_eq!(io.posts.len(), 1, "{loss:?}");
        assert!(!io.held(), "{loss:?}");
        assert!(base.is_some());
        assert_eq!(io.space.surface_offset(), base, "{loss:?}");
        match loss {
            ClaimLoss::Revoked => assert_eq!(io.space.claim_surface(), None),
            ClaimLoss::Remapped => assert_ne!(io.space.claim_surface().unwrap(), claim),
        }
    }
}

#[test]
fn surface_address_checks_both_relative_and_absolute_end() {
    let invalid = Err(NvStatus::INVALID_ARGUMENT);
    assert_eq!(pmu_surface_at(0x1000, 8, 4, 4), Ok(0x1004));
    assert_eq!(pmu_surface_at(0x1000, 8, 4, 5), invalid);
    assert_eq!(pmu_surface_at(0, u64::MAX, u32::MAX, 1), invalid);
    assert_eq!(pmu_surface_at(u32::MAX, 8, 1, 1), invalid);
    assert_eq!(pmu_surface_at(u32::MAX - 1, 8, 1, 1), invalid);
}

fn nv_rs_v100_fan_control() -> bool {
    FAN_CONTROL.get()
}

fn nv_rs_fan_start_log(_: u32, step: u32, status: u32, open_fails: bool) {
    FAN_LOGS.with(|v| v.borrow_mut().push((step, status, open_fails)));
}

thread_local! {
    /// What the group upload returns. With `None` it sends nothing.
    static POWER_ACCEPTED: Cell<Option<Option<(u32, u16, u32)>>> = const { Cell::new(None) };
}

fn runtime_pmu_power_upload_groups(io: &mut PmuIo<'_, '_>) -> Option<(u32, u16, u32)> {
    POWER_UPLOADS.set(POWER_UPLOADS.get() + 1);
    let accepted = POWER_ACCEPTED.get()?;
    // The first group and the VFE variables stand for all nine.
    for cmd in [0, 2] {
        assert_eq!(pmu_send_built(io, cmd).0, 0);
    }
    accepted
}

struct StartP0 {
    touched: bool,
    pending_pmu_volt: Option<()>,
}

mod bar1_bringup {
    #[derive(Debug, PartialEq)]
    pub enum RuntimeHoldError {
        Startup(i32),
    }
}

fn scale_logs() -> Vec<(u32, u32, u32, u32, u32)> {
    SCALE_LOGS.with(|v| v.borrow().clone())
}

fn nv_rs_pmu_power_log(_: u32, stage: u32, a: u32, b: u32, c: u32) {
    POWER_LOGS.with(|v| v.borrow_mut().push((stage, a, b, c)));
}

#[allow(clippy::too_many_arguments)]
fn nv_rs_volt_scale_log(
    _: u32,
    diag_load_st: u32,
    get_st: u32,
    set_st: u32,
    boot_uv: u32,
    target_uv: u32,
    _: u32,
    _: u32,
) {
    SCALE_LOGS.with(|v| {
        v.borrow_mut()
            .push((diag_load_st, get_st, set_st, boot_uv, target_uv))
    });
}

fn nv_rs_os_busy_us(us: u32) {
    if FORBID_SET.get() {
        panic!("unexpected VOLT_SET_VOLTAGE delay");
    }
    clock::NS.set(clock::NS.get() + u64::from(us) * 1000);
}

/// What the tick reads from the rest of the driver.
#[derive(Clone, Copy)]
struct Asked {
    gpc_ndiv: u16,
    lock: (GpcClockLock, u32),
    power_limit_mw: u32,
    activity: u32,
    gpu_pct: u32,
    idle_khz: u32,
}

const DEFAULTS: Asked = Asked {
    gpc_ndiv: 172,
    lock: (GpcClockLock::UNLOCKED, 0),
    power_limit_mw: 300_000,
    activity: 0,
    gpu_pct: 100,
    idle_khz: 0,
};

thread_local! {
    static ASKED: Cell<Asked> = const { Cell::new(DEFAULTS) };
}

fn ask(change: impl FnOnce(&mut Asked)) {
    let mut asked = ASKED.get();
    change(&mut asked);
    ASKED.set(asked);
}

fn effective_v100_p0_gpc_ndiv(_: u32, _: Option<gv100_pmu_tables::Gv100VbiosVfProfile>) -> u16 {
    ASKED.get().gpc_ndiv
}

mod pmu_pmgr {
    pub use nv_rs_core::gpu::pmu_pmgr::*;
    pub fn peek_hw_idle_counters(_: &mut super::Reg) -> Option<HwIdleSample> {
        let gpu_pct = super::ASKED.get().gpu_pct;
        Some(HwIdleSample { gpu_pct, mem_pct: 0, raw_gr_busy: gpu_pct, raw_fb_busy: 0 })
    }
    pub fn peek_video_idle_counters(_: &mut super::Reg) -> VideoUtil {
        VideoUtil::default()
    }
}

mod rmapi_node {
    use super::*;
    pub fn gpu_locked_gpc_clocks(_: u32) -> (GpcClockLock, u32) {
        ASKED.get().lock
    }
    pub fn gpu_power_limit_mw(_: u32) -> u32 {
        ASKED.get().power_limit_mw
    }
    pub fn gpu_reported_power_cap_mw(_: u32, _: [u32; 3], _: u32) -> u32 {
        ASKED.get().power_limit_mw
    }
    pub fn gpu_activity_epoch(_: u32) -> u32 {
        ASKED.get().activity
    }
    pub fn set_live_clock_state(_: u32, _: bool, _: u32) {}
    pub fn add_live_power_cap_time(_: u32, _: u64) {}
    pub fn update_live_telemetry(
        _: u32,
        _: u32,
        _: Option<nv_rs_core::gpu::pmu_pmgr::HwUtil>,
        _: Option<u32>,
        _: Option<u32>,
        _: bool,
    ) {
    }
}

mod adapter_start {
    pub fn effective_force_pcie_gen(_: u32) -> u32 {
        0
    }
}

fn nv_rs_idle_pcie_gen() -> bool {
    false
}

// These registers have no memory sensors; `gpu/hbm_temperature.rs` tests the reading.
fn runtime_hbm_temperature(_: &mut Reg) {}

fn step_idle_pcie_speed(
    _: &mut Reg,
    _: nv_rs_core::gpu::pcie_bif::PcieSpeed,
    _: bool,
) -> Result<
    (nv_rs_core::gpu::pcie_bif::PcieSpeed, nv_rs_core::gpu::pcie_bif::PcieSpeed),
    Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
> {
    unreachable!()
}

fn nv_rs_idle_pstate() -> bool {
    true
}

fn nv_rs_idle_pstate_delay_s() -> u32 {
    1
}

fn nv_rs_idle_pstate_gpc_khz() -> u32 {
    ASKED.get().idle_khz
}

fn nv_rs_rmapi_update_power_telemetry(_: u32, _: u8, _: u64, _: u64, _: u32) {}

fn nv_rs_p0_boost_log(_: u32, _: u32, _: u32) {}

fn pmu_open_sample_rings(_: &mut PmuIo<'_, '_>, _: u32) {}

fn log_p0_gpc_clamp(_: u32, requested: u16, applied: u16) {
    CLAMP_LOGS.with(|v| v.borrow_mut().push((requested, applied)));
}

fn runtime_ina3221_poll(_: &mut Reg, _: u32, _: u8) -> Option<u32> {
    None
}

macro_rules! field {
    ($io:ident, volt_rpc_buf) => {
        &mut *$io.rpc.borrow_mut()
    };
    ($io:ident, space) => {
        &mut $io.space
    };
    ($io:ident, $f:ident) => {
        &mut *$io.state.$f.borrow_mut()
    };
}

/* PRODUCTION */

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Silent,
    Reject,
    Before,
    Copy,
    Ack,
    Fw(u8),
    AutoReply,
    ReplyWithClass(u8),
    /// A reply with these flags, this change to its checksum and this firmware status.
    Unclean(u8, u8, u8),
}

const NOTE_PMU_UNLOAD: u32 = 0;
const NOTE_EVENTS: u32 = 0;
const NOTE_EVENT_COUNT: u32 = 0;
const NOTE_P0_RESTORE_INCOMPLETE: u32 = 0;
const NOTE_PMU_VOLT_RESTORE_INCOMPLETE: u32 = 0;

struct Parts {
    notes: Notes,
}

struct Notes;

impl Notes {
    fn note(&self, _: u32, _: u32) {}
}

/// How the claim is lost once the reply is queued.
#[derive(Clone, Copy, Debug)]
enum ClaimLoss {
    Revoked,
    Remapped,
}

struct Post {
    seq: u8,
    command: [u8; 4],
}

fn is_power_read(post: &Post) -> bool {
    matches!(post.command, [_, _, class, 1] if class == gv100_pmu_tables::COPY_OUT.class)
}

#[derive(Clone, Copy, Debug)]
enum SetFault {
    Reject,
    Ack(NvStatus),
    Short,
    Irregular,
    Silent,
}

struct PmuIo<'a, 'b> {
    state: &'a State,
    parts: Parts,
    rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>,
    registers: Reg,
    regs: BTreeMap<u32, u32>,
    surface: Vec<u8>,
    space: pmu_bar2::Space,
    mode: Mode,
    live_uv: u32,
    max_limit_uv: u32,
    rail_writes: Vec<(u32, usize)>,
    bar2_bytes_written: usize,
    command_bytes_written: usize,
    rail_set_bytes_written: usize,
    rail_reads: Vec<(u32, usize)>,
    posts: Vec<Post>,
    rail_set_posts: Vec<u8>,
    rail_set_mode: Option<(usize, Mode)>,
    /// The reply mode of one THERM or FAN command, by class. FAN_LOAD has its load byte there.
    therm_set_mode: Option<(u8, Mode)>,
    /// The reply mode of one PERF command, by its class and copy-out bytes.
    perf_mode: Option<([u8; 2], Mode)>,
    interrupt_passes: usize,
    pwm_on_message: Option<(u32, u32)>,
    auto_replied: usize,
    set_rpcs: Vec<u32>,
    set_fault: Option<(u32, SetFault)>,
    next_ack_error: Option<NvStatus>,
    voltage_gets: usize,
    runtime_get_reply: Option<(usize, Result<u32, NvStatus>)>,
    irregular_voltage_get: bool,
    /// This GET starts a PWM change, or ends the one that is pending.
    pwm_pending_on_get: Option<usize>,
    /// Where the rail ends after a SET, and the PWM period from then on.
    set_lands: Option<(u32, u32)>,
    halt_after_get: bool,
    sync_pwm: bool,
    fail_on_func: Option<u8>,
    fw_on_func: Option<(u8, u8)>,
    number: u16,
    /// The channel whose copy-out record cannot be read.
    copy_out_read_fails: Option<u8>,
    /// The (channel, mW) that the PMU puts into each copy-out.
    copy_out_power: Vec<(u8, u32)>,
    claim_loss_on_reply: Option<ClaimLoss>,
    /// How long the PMU takes for an answer. With `None` neither an answer nor a timeout moves the clock.
    reply_ns: Option<u64>,
    /// The same for a PWR_DEVICE copy-out, if it differs.
    power_reply_ns: Option<u64>,
    deadline_ns: u64,
    /// The PMU answers no command after this many.
    silent_after: Option<usize>,
}

// Standalone host fixture linked against non-test `libnv_rs_core.rlib`, which
// cannot import `pmu_fbq::tests` (`#[cfg(test)]`) frame builders directly.
fn init_message(size: u16) -> [u8; MESSAGE_ELEMENT as usize] {
    let mut msg = [0u8; MESSAGE_ELEMENT as usize];
    msg[0] = 0x0f;
    msg[1] = 0x3c;
    msg[0x20..0x22].copy_from_slice(&0x0100u16.to_le_bytes());
    msg[0x22..0x24].copy_from_slice(&size.to_le_bytes());
    msg[0x24..0x26].copy_from_slice(&0x1234u16.to_le_bytes());
    msg
}

#[allow(clippy::too_many_arguments)]
fn custom_msg(
    unit: u8,
    size: u8,
    length: u16,
    b5: u8,
    b6: u8,
    seq: u8,
    flags: u8,
    number: u16,
) -> [u8; MESSAGE_ELEMENT as usize] {
    let mut msg = [0u8; MESSAGE_ELEMENT as usize];
    msg[0] = unit;
    msg[1] = size;
    msg[3] = seq;
    msg[5] = b5;
    msg[6] = b6;
    msg[0xa..0xc].copy_from_slice(&length.to_le_bytes());
    msg[0xc..0xe].copy_from_slice(&number.to_le_bytes());
    msg[0x14] = seq;
    msg[0x15] = flags;
    let covered = ((usize::from(length) + 7) & !3).min(msg.len());
    let mut sum = 0u16;
    for chunk in msg[..covered].chunks_exact(2) {
        sum = sum.wrapping_add(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    msg[0xe..0x10].copy_from_slice(&0u16.wrapping_sub(sum).to_le_bytes());
    msg
}

impl<'a, 'b> PmuIo<'a, 'b> {
    fn service_gate(&mut self) -> irq::Gate {
        irq::Gate::running(*self.state.kernel_state.borrow())
    }
    fn started(state: &'a State, rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>) -> Self {
        Self::started_with_command_bytes(state, rpc, 0x0400)
    }

    fn started_with_command_bytes(
        state: &'a State,
        rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>,
        command_bytes: u16,
    ) -> Self {
        let mut io = Self {
            state,
            parts: Parts { notes: Notes },
            rpc,
            registers: Reg::default(),
            regs: BTreeMap::from([
                (MSGQ_TAIL, 0),
                (MSGQ_HEAD, 1),
                (LPQ_HEAD, 0),
                (HPQ_HEAD, 0),
                (irq::IRQSTAT, irq::BIT_MESSAGE),
                (irq::IRQMASK, 0x387d),
                (irq::IRQDEST, 0x1_0072),
                (irq::MAILBOX0, 0),
            ]),
            surface: vec![0xa5; (BASE + SIZE) as usize],
            space: pmu_bar2::Space::new(0x2000, 2),
            mode: Mode::AutoReply,
            live_uv: 800_000,
            max_limit_uv: 875_000,
            rail_writes: Vec::new(),
            bar2_bytes_written: 0,
            command_bytes_written: 0,
            rail_set_bytes_written: 0,
            rail_reads: Vec::new(),
            posts: Vec::new(),
            rail_set_posts: Vec::new(),
            rail_set_mode: None,
            therm_set_mode: None,
            perf_mode: None,
            interrupt_passes: 0,
            pwm_on_message: None,
            auto_replied: 0,
            set_rpcs: Vec::new(),
            set_fault: None,
            next_ack_error: None,
            voltage_gets: 0,
            runtime_get_reply: None,
            irregular_voltage_get: false,
            pwm_pending_on_get: None,
            set_lands: None,
            halt_after_get: false,
            sync_pwm: false,
            fail_on_func: None,
            fw_on_func: None,
            number: 1,
            copy_out_read_fails: None,
            copy_out_power: Vec::new(),
            claim_loss_on_reply: None,
            reply_ns: None,
            power_reply_ns: None,
            deadline_ns: 0,
            silent_after: None,
        };
        io.map_surface();
        let init = init_message(command_bytes);
        io.surface[MSGQ_OFFSET as usize..][..MESSAGE_ELEMENT as usize].copy_from_slice(&init);
        let mut t = state.transport.borrow_mut();
        assert_eq!(t.receive_init(&mut io), Ok(NvStatus::OK));
        t.interrupt_entry = Some(irq::Gate::running(irq::STATE_INIT_DONE));
        *state.status_shape.borrow_mut() = Some((1, 1));
        io
    }

    fn budget_spent(&self) -> bool {
        self.state.budget.borrow().is_some_and(|budget| budget.spent(clock::NS.get()))
    }

    fn held(&self) -> bool {
        self.surface_held(FixedSurface::VoltRailStatus)
    }

    fn surface_held(&self, surface: FixedSurface) -> bool {
        self.state.transport.borrow().is_fixed_surface_held(surface)
    }

    fn status_bytes_written(&self) -> usize {
        self.rail_writes.iter().map(|(_, n)| *n).sum()
    }

    fn map_surface(&mut self) {
        let plan = v100_plan();
        let mut bus = Quiet::new();
        let space = &mut self.space;
        space.instance_block_zero(&mut bus, &plan, 0x5000).unwrap();
        space
            .surface_zero(&mut bus, &plan, 0x100_0000, self.surface.len() as u64)
            .unwrap();
        assert_eq!(space.map_begin(&mut bus, &plan), Ok(Ok(pmu_bar2::VA_START)));
        assert_eq!(space.map_finish(&mut bus, &plan), Ok(NvStatus::OK));
        space.surface_cpu_map(&mut bus, &plan).unwrap();
    }

    fn remap_surface(&mut self) {
        assert_eq!(
            self.space
                .unmap(&mut Quiet::new(), &v100_plan(), pmu_bar2::VA_START),
            Ok(NvStatus::OK)
        );
        self.space.release().unwrap();
        self.map_surface();
    }

    fn surface_at(&self, off: u32, n: usize) -> Result<u32, NvStatus> {
        pmu_surface_at(
            self.space.surface_offset().unwrap(),
            self.surface.len() as u64,
            off,
            n,
        )
    }

    fn bar2_bytes(&mut self, off: u32, n: usize, f: impl Fn(usize) -> u8) -> Result<(), NvStatus> {
        let off = off - self.space.surface_offset().unwrap();
        if off >= BASE && off < BASE + SIZE {
            self.rail_writes.push((off, n));
        }
        let start = off as usize;
        let overlap = |base: u32, end: u32| {
            (start + n)
                .min(end as usize)
                .saturating_sub(start.max(base as usize))
        };
        self.bar2_bytes_written += n;
        self.command_bytes_written += overlap(pmu_fbq::HPQ_OFFSET, MSGQ_OFFSET);
        let rail = pmu_volt::SS_OFF_VOLT_RAIL_SET;
        self.rail_set_bytes_written += overlap(rail, rail + pmu_volt::SS_SIZE_VOLT_RAIL_SET);
        for (i, dst) in self.surface[start..][..n].iter_mut().enumerate() {
            *dst = f(i);
        }
        Ok(())
    }

    fn bar2_read_bytes(&mut self, off: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        let off = off - self.space.surface_offset().unwrap();
        if self.copy_out_read_fails.map(gv100_pmu_tables::copy_out_power_at) == Some(off) {
            return Err(NvStatus(0xffff));
        }
        if off >= BASE && off < BASE + SIZE {
            self.rail_reads.push((off, out.len()));
        }
        out.copy_from_slice(&self.surface[off as usize..][..out.len()]);
        Ok(())
    }

    fn enqueue_raw(&mut self, raw: &[u8; MESSAGE_ELEMENT as usize]) {
        let head = self.regs[&MSGQ_HEAD];
        let at = (MSGQ_OFFSET + head * MESSAGE_ELEMENT) as usize;
        self.surface[at..at + MESSAGE_ELEMENT as usize].copy_from_slice(raw);
        self.regs.insert(MSGQ_HEAD, (head + 1) % ELEMENTS);
        self.regs.insert(irq::IRQSTAT, irq::BIT_MESSAGE);
    }

    fn reply_frame(&mut self, seq: u8) -> [u8; MESSAGE_ELEMENT as usize] {
        self.reply_frame_with_flags(seq, 0)
    }

    fn reply_frame_with_flags(&mut self, seq: u8, flags: u8) -> [u8; MESSAGE_ELEMENT as usize] {
        let num = self.number;
        self.number += 1;
        custom_msg(0x0f, 24, 20, 0x0f, 4, seq, flags, num)
    }

    fn enqueue_reply(&mut self, seq: u8) {
        let msg = self.reply_frame(seq);
        self.enqueue_raw(&msg);
    }

    fn is_rail_group(&self, req: usize) -> bool {
        self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_BOARDOBJ_GRP_CMD
            && self.surface[req + 0x10] == pmu_volt::CLASS_VOLT_RAIL
    }

    fn posted_reply_mode(&self) -> Mode {
        if let Some((class, mode)) = self.therm_set_mode
            && self.posts.last().is_some_and(|post| matches!(post.command, [0x12 | 0x14, _, of, 0] if of == class))
        {
            return mode;
        }
        if let Some((command, mode)) = self.perf_mode
            && self.posts.last().is_some_and(|post| post.command[0] == 0x13 && post.command[2..] == command)
        {
            return mode;
        }
        self.rail_set_mode
            .filter(|(ordinal, _)| {
                self.rail_set_posts.len() == *ordinal && self.rail_set_posts.last() == self.posts.last().map(|post| &post.seq)
            })
            .map_or(self.mode, |(_, mode)| mode)
    }

    fn set_synced_uv(&mut self, uv: u32) {
        self.live_uv = uv;
        let period = self.registers.pwm0.get() & 0x0fff;
        // The PMU rounds up to the next PWM step.
        let duty = (u64::from(uv - 300_000) * u64::from(period)).div_ceil(1_000_000);
        self.registers.pwm1.set(duty as u32);
    }

    fn record_set_reply(&mut self, target: u32) {
        if let Some((uv, period)) = self.set_lands {
            self.registers.pwm0.set(period);
            self.set_synced_uv(uv);
        } else if self.sync_pwm {
            self.set_synced_uv(target);
        } else {
            self.live_uv = target;
        }
    }

    fn fault_for_set(&self, target: Option<u32>) -> Option<SetFault> {
        self.set_fault
            .filter(|&(fault_uv, _)| Some(fault_uv) == target)
            .map(|(_, fault)| fault)
    }

    fn is_voltage_get(&self, req: usize) -> bool {
        self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_VOLT_RAIL_GET_VOLTAGE
    }

    fn volt_set_target(&self, req: usize) -> Option<u32> {
        (self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_VOLT_SET_VOLTAGE)
            .then(|| u32::from_le_bytes(self.surface[req + 0x1c..req + 0x20].try_into().unwrap()))
    }
}

impl Io for PmuIo<'_, '_> {
    type Timeout = ();

    fn read32(&mut self, r: u32) -> Result<u32, NvStatus> {
        if self.mode == Mode::Before && r == MSGQ_HEAD {
            return Err(pmu_fbq::INVALID_STATE);
        }
        Ok(*self.regs.get(&r).unwrap_or(&0))
    }

    fn write32(&mut self, r: u32, v: u32) -> Result<(), NvStatus> {
        if r == LPQ_HEAD || r == HPQ_HEAD {
            let queue_off = if r == LPQ_HEAD {
                LPQ_OFFSET
            } else {
                pmu_fbq::HPQ_OFFSET
            };
            let prev = self.regs[&r];
            let start = queue_off + prev * COMMAND_ELEMENT;
            let req = (start + REQUEST_OFFSET) as usize;
            let func = self.surface[req + 2];
            let set_target = self.volt_set_target(req);
            let set_fault = self.fault_for_set(set_target);
            if self.mode == Mode::Reject
                || self.fail_on_func == Some(func)
                || matches!(set_fault, Some(SetFault::Reject))
            {
                return Err(pmu_fbq::INVALID_STATE);
            }
            let seq = self.surface[start as usize + 0xb];
            self.posts.push(Post {
                seq,
                command: [
                    self.surface[req + 1],
                    func,
                    self.surface[req + 0x10],
                    self.surface[req + 0x11],
                ],
            });
            if self.is_voltage_get(req) {
                self.voltage_gets += 1;
            }
            if self.is_rail_group(req) && self.surface[req + 0x11] == 0 {
                self.rail_set_posts.push(seq);
            }
            if matches!(self.posted_reply_mode(), Mode::Silent | Mode::Before)
                || matches!(set_fault, Some(SetFault::Silent))
                || self.silent_after.is_some_and(|posts| self.posts.len() > posts)
            {
                self.auto_replied = self.posts.len();
            }
            if let Some(target) = set_target {
                self.set_rpcs.push(target);
            }
        }
        if self.mode == Mode::Ack && r == irq::IRQSCLR {
            return Err(pmu_fbq::INVALID_STATE);
        }
        if r == irq::IRQSCLR {
            if let Some(error) = self.next_ack_error.take() {
                return Err(error);
            }
            let cur = self.regs[&irq::IRQSTAT];
            self.regs.insert(irq::IRQSTAT, cur & !v);
        } else if r == irq::IRQSSET {
            let cur = self.regs[&irq::IRQSTAT];
            self.regs.insert(irq::IRQSTAT, cur | v);
        } else {
            self.regs.insert(r, v);
        }
        Ok(())
    }

    fn surface_read(&mut self, o: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        if o < MSGQ_OFFSET && self.mode == Mode::Copy {
            return Err(pmu_fbq::INVALID_STATE);
        }
        out.copy_from_slice(&self.surface[o as usize..][..out.len()]);
        Ok(())
    }

    fn surface_write(&mut self, o: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.bar2_bytes(self.surface_at(o, bytes.len())?, bytes.len(), |i| bytes[i])
    }

    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }

    fn timeout_start(&mut self) -> Result<(), NvStatus> {
        let own = clock::NS.get() + 4_000_000_000;
        self.deadline_ns = self.state.budget.borrow().map_or(own, |budget| budget.clamp(own));
        Ok(())
    }

    fn timeout_check(&mut self, _: &mut (), _: u32) -> Result<NvStatus, NvStatus> {
        if self.reply_ns.is_some() {
            clock::NS.set(clock::NS.get().max(self.deadline_ns));
        }
        Ok(pmu_fbq::TIMEOUT)
    }

    fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
        self.interrupt_passes += 1;
        if self.mode == Mode::Before || self.regs[&MSGQ_HEAD] != self.regs[&MSGQ_TAIL] {
            if let Some((period, duty)) = self.pwm_on_message.take() {
                self.registers.pwm0.set(period);
                self.registers.pwm1.set(duty);
            }
            self.regs.insert(irq::IRQSTAT, irq::BIT_MESSAGE);
            return Ok(true);
        }
        if matches!(self.mode, Mode::Silent | Mode::Reject)
            || self.posts.len() <= self.auto_replied
        {
            return Ok(false);
        }
        let power = self.posts.last().is_some_and(|post| is_power_read(post));
        if let Some(reply_ns) = self.power_reply_ns.filter(|_| power).or(self.reply_ns) {
            let at_ns = clock::NS.get() + reply_ns;
            if at_ns > self.deadline_ns {
                return Ok(false);
            }
            clock::NS.set(at_ns);
        }
        self.auto_replied = self.posts.len();
        let idx = (self.regs[&LPQ_HEAD] + ELEMENTS - 1) % ELEMENTS;
        let at = (LPQ_OFFSET + idx * COMMAND_ELEMENT + REQUEST_OFFSET) as usize;
        let func = self.surface[at + 2];
        let copy_out = self.surface[at + 0x11];
        if copy_out == 1 && self.surface[at + 0x10] == gv100_pmu_tables::COPY_OUT.class {
            for &(channel, mw) in &self.copy_out_power {
                let row = gv100_pmu_tables::COPY_OUT.surface as usize + 0x10 + 0x60 * usize::from(channel);
                self.surface[row + 0xc..][..4].copy_from_slice(&mw.to_le_bytes());
            }
        }
        if copy_out == 1 && self.surface[at + 0x10] == 0x19 {
            // The PMU writes the row also when its reply is lost on the way.
            let row = gv100_pmu_tables::vfe_var_status_at(0).unwrap() as usize;
            self.surface[row] = 7;
            self.surface[row + 0x10..][..4].copy_from_slice(&1949u32.to_le_bytes());
        }
        self.surface[at + 5] = if let Some((target_func, fw)) = self.fw_on_func {
            if func == target_func { fw } else { 0 }
        } else if let Mode::Fw(fw) | Mode::Unclean(_, _, fw) = self.posted_reply_mode() {
            fw
        } else {
            0
        };
        let is_voltage_get = self.is_voltage_get(at);
        let set_target = self.volt_set_target(at);
        let get_reply = self
            .runtime_get_reply
            .filter(|(get, _)| is_voltage_get && *get == self.voltage_gets)
            .map(|(_, reply)| reply);
        if is_voltage_get {
            let uv = get_reply.and_then(Result::ok).unwrap_or(self.live_uv);
            self.surface[at + 16..at + 20].copy_from_slice(&uv.to_le_bytes());
            if self.pwm_pending_on_get == Some(self.voltage_gets) {
                self.registers
                    .pwm1
                    .set(self.registers.pwm1.get() ^ (1 << 31));
            }
            if self.halt_after_get {
                self.fw_on_func = Some((pmu_volt::FUNC_BOARDOBJ_GRP_CMD, 0x41));
                self.registers.cpuctl.set(0x10);
            }
        } else if let Some(target) = set_target {
            self.record_set_reply(target);
        } else if self.is_rail_group(at) && copy_out == 1 {
            let entry = BASE as usize + HDR;
            self.surface[entry + 12..entry + 16].copy_from_slice(&self.live_uv.to_le_bytes());
            self.surface[entry + 32..entry + 36]
                .copy_from_slice(&self.max_limit_uv.to_le_bytes());
        }
        if let Mode::ReplyWithClass(reply_class) = self.mode {
            assert_ne!(reply_class, self.surface[at + 0x10]);
            // The LPQ post is visible. Change the echoed class before queuing the reply.
            self.surface[at + 0x10] = reply_class;
        }
        let seq = self.posts.last().unwrap().seq;
        if let Mode::Unclean(flags, bad_checksum, _) = self.posted_reply_mode() {
            let mut frame = custom_msg(0x0f, 24, 20, 0x0f, 4, seq, flags, self.number);
            frame[0xe] ^= bad_checksum;
            self.number += 1;
            self.enqueue_raw(&frame);
        } else {
            let fault = get_reply
                .and_then(Result::err)
                .map(SetFault::Ack)
                .or_else(|| self.fault_for_set(set_target));
            let short = matches!(fault, Some(SetFault::Short));
            let irregular = matches!(fault, Some(SetFault::Irregular))
                || (is_voltage_get && self.irregular_voltage_get);
            let mut frame = self.reply_frame_with_flags(seq, if short { 2 } else { 0 });
            frame[0xe] ^= u8::from(irregular);
            if let Some(SetFault::Ack(error)) = fault {
                self.next_ack_error = Some(error);
            }
            self.enqueue_raw(&frame);
        }
        match self.claim_loss_on_reply {
            Some(ClaimLoss::Revoked) => self.space.revoke_surface_claims(),
            Some(ClaimLoss::Remapped) => self.remap_surface(),
            None => {}
        }
        Ok(true)
    }

    fn init_done(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }

    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }

    fn falcon_lookup(&mut self, _: u32) -> Result<Option<bool>, NvStatus> {
        Ok(None)
    }

    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Ok(0x1010)
    }

    fn event(
        &mut self,
        _: Option<&'static pmu_events::Handler>,
        message: &[u8; MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        self.state.events.borrow_mut().count(message);
        Ok(NvStatus::OK)
    }
}

#[test]
fn perf_set_diagnostic_requires_a_full_clean_acknowledgment() {
    for (mode, command, reply, expected_status, expected_class) in [
        (Mode::AutoReply, 0, None, 0, Some(0x1c)),
        (Mode::AutoReply, 1, None, 0, Some(0x1b)),
        (Mode::ReplyWithClass(0x1a), 2, None, 0, Some(0x19)),
        (Mode::AutoReply, 3, None, 0, Some(0x1a)),
        (Mode::Silent, 2, Some((2, 0)), 0, None),
        (Mode::Silent, 2, Some((0, 1)), 0, None),
        (Mode::Fw(2), 2, None, NvStatus::INVALID_ARGUMENT.0, None),
        (Mode::Silent, 2, None, pmu_fbq::TIMEOUT.0, None),
        (
            Mode::Reject,
            2,
            None,
            0x8000_0000 | pmu_fbq::INVALID_STATE.0,
            None,
        ),
        (Mode::AutoReply, gv100_pmu_tables::COPY_OUT_CMD, None, 0, None),
        (Mode::Silent, gv100_pmu_tables::COPY_OUT_CMD, Some((2, 0)), 0x8000_0000, None),
        (Mode::Silent, gv100_pmu_tables::COPY_OUT_CMD, Some((0, 1)), 0x8000_0000, None),
    ] {
        reset_logs();
        let state = State::default();
        state
            .power_req_buf
            .borrow_mut()
            .resize(gv100_pmu_tables::REQUEST_MAX, 0);
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started_with_command_bytes(&state, &rpc, 0x0600);
        io.mode = mode;
        if let Some((flags, bad_checksum)) = reply {
            // The new transport will publish sequence 1 before it services this response.
            let mut frame = custom_msg(0x0f, 24, 20, 0x0f, 4, 1, flags, 1);
            frame[0x0e] ^= bad_checksum;
            io.enqueue_raw(&frame);
        }
        assert_eq!(
            pmu_send_built(&mut io, command),
            (expected_status, 0),
            "{mode:?}"
        );
        if let Mode::ReplyWithClass(reply_class) = mode {
            assert_eq!(state.power_req_buf.borrow()[0x10], reply_class);
        }
        POWER_LOGS.with(|logs| {
            let expected: Vec<_> = expected_class
                .into_iter()
                .map(|class| (10, class, 0, 0))
                .collect();
            assert_eq!(*logs.borrow(), expected, "{mode:?}");
        });
    }
}

#[test]
fn silent_timeout_guards_status_surface_and_late_reply_recovers() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    io.mode = Mode::Silent;
    let (st1, rail1) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st1, pmu_fbq::TIMEOUT.0);
    assert!(rail1.is_none());
    assert!(io.held());
    assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    assert_eq!(io.command_bytes_written, COMMAND_ELEMENT as usize);

    // Retry while held: zero BAR2 writes, zero command posts, returns STATE_IN_USE.
    io.rail_writes.clear();
    let bytes_before = io.bar2_bytes_written;
    let posts_before = io.posts.len();
    io.mode = Mode::Reject;
    let (st2, rail2) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st2, pmu_fbq::STATE_IN_USE.0);
    assert!(rail2.is_none());
    assert_eq!(io.status_bytes_written(), 0);
    assert_eq!(io.bar2_bytes_written, bytes_before, "BAR2 writes on refusal");
    assert_eq!(io.posts.len(), posts_before);
    assert!(io.held());

    // Enqueue late reply for seq 1; retry retires it and proceeds to stage & succeed.
    io.enqueue_reply(1);
    io.mode = Mode::AutoReply;
    let (st3, rail3) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st3, 0);
    let parsed = rail3.expect("expected parsed rail status");
    assert_eq!((parsed.cur_uv, parsed.max_limit_uv), (800_000, 875_000));
    assert!(!io.held());
    assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    assert_eq!(io.rail_reads, vec![(BASE + HDR as u32, ENTRY)]);
}

#[test]
fn truncated_foreign_reply_keeps_volt_rail_owner_held_and_blocks_rewrite() {
    for &(size, length) in &[
        (16u8, 12u16),
        (20, 16),
        (21, 17),
        (24, 12),
        (24, 16),
        (24, 17),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);

        // 1. Cancel LPQ VOLT_RAIL_GET_STATUS (seq 1).
        io.mode = Mode::Silent;
        let (st0, _) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st0, pmu_fbq::TIMEOUT.0);
        assert!(io.held());

        // 2. Cancel HPQ inline RPC (seq 2).
        let mut hpq = [0u8; 0x20];
        hpq[1] = pmu_fbq::UNIT_INIT;
        hpq[2] = 0x09;
        let hpq_res = {
            let transport = field!(io, transport);
            transport.execute_on(&mut io, Queue::High, &mut hpq)
        };
        assert_eq!(hpq_res, Ok(pmu_fbq::TIMEOUT));

        // 3. Seed self.message[20]=1 with non-reply event (0xf, 5), then enqueue
        //    a truncated (0xf, 4) reply for seq 2.
        io.rail_writes.clear();
        let num1 = io.number;
        io.number += 1;
        let num2 = io.number;
        io.number += 1;
        let seed = custom_msg(0x0f, 24, 20, 0x0f, 5, 1, 0, num1);
        let trunc = custom_msg(0x0f, size, length, 0x0f, 4, 2, 0, num2);
        io.enqueue_raw(&seed);
        io.enqueue_raw(&trunc);
        io.mode = Mode::Reject;

        let (st, rail) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st, 0x80 | (pmu_fbq::NOT_SUPPORTED.0 & 0x7f), "{size}/{length}");
        assert!(rail.is_none());
        assert!(io.held(), "{size}/{length}");
        assert_eq!(io.status_bytes_written(), 0, "{size}/{length}");

        // 4. Valid 24-byte reply for foreign seq 2 retires only seq 2; owner 1 stays held.
        io.enqueue_reply(2);
        let (st_foreign, rail_foreign) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_foreign, pmu_fbq::STATE_IN_USE.0, "{size}/{length}");
        assert!(rail_foreign.is_none());
        assert!(io.held(), "{size}/{length}");
        assert_eq!(io.status_bytes_written(), 0, "{size}/{length}");

        // 5. Genuine 24-byte reply for seq 1 clears owner and permits restaging.
        io.enqueue_reply(1);
        io.mode = Mode::AutoReply;
        let (st_ok, rail_ok) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_ok, 0);
        assert!(rail_ok.is_some());
        assert!(!io.held());
        assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    }
}

#[test]
fn all_three_callers_block_restaging_and_volt_set_while_held() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.max_limit_uv = 875_000;

    // Seed held owner via silent status call.
    io.mode = Mode::Silent;
    let (st0, _) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st0, pmu_fbq::TIMEOUT.0);
    assert!(io.held());

    // 1) Startup caller (`runtime_pmu_volt_init_and_scale`): zero status writes, zero SET.
    io.rail_writes.clear();
    io.set_rpcs.clear();
    FORBID_SET.set(true);
    io.mode = Mode::AutoReply;
    let init = runtime_pmu_volt_init_and_scale(&mut io, 850_000);
    assert!(!init.raised);
    assert_eq!(init.verified_uv, Some(800_000), "no request went out");
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());
    let logs = scale_logs();
    assert_eq!(logs.last().unwrap().1, 0);
    assert_eq!(logs.last().unwrap().2, 0xee00 | pmu_fbq::STATE_IN_USE.0);

    // 2) Live caller (`runtime_pmu_volt_ask`): zero status writes, zero SET, answered=false.
    clock::NS.set(5_000_000_000);
    let (observed_uv, _, answered) = runtime_pmu_volt_ask(&mut io, 0, Some(800_000), 850_000, true);
    assert!(!answered);
    assert_eq!(observed_uv, Some(800_000));
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());

    // 3) Restore caller (`runtime_pmu_volt_restore_to`): Err(cur_uv), zero status writes/SET.
    let rest = runtime_pmu_volt_restore_to(&mut io, 800_000, 750_000, true);
    assert_eq!(rest, Err(800_000));
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());
    FORBID_SET.set(false);

    // 4) After genuine late reply retires seq 1, live ask issues VOLT_SET and
    //    publication recording and auto-reply both agree on the stepped target.
    io.enqueue_reply(1);
    let (stepped_uv, _, stepped_answered) =
        runtime_pmu_volt_ask(&mut io, 0, Some(800_000), 825_000, true);
    assert!(stepped_answered);
    assert_eq!(stepped_uv, Some(825_000));
    assert!(!io.held());
    assert_eq!(io.set_rpcs, vec![825_000]);
    assert_eq!(io.live_uv, 825_000);
}

#[test]
fn volt_load_uses_shared_encoder_and_checks_halt_on_error() {
    for (name, fail_load, fw_err, cpuctl, expected) in [
        ("ok", false, None, 0u32, (0u32, 0u32)),
        ("fw_56", false, Some(1u8), 0x10, (0x56, 0x56)),
        ("fw_65", false, Some(4u8), 0x00, (0x65, 0x65)),
        ("err_c0", true, None, 0x10, (0xc0, 0xc0)),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.mode = Mode::AutoReply;
        io.registers.cpuctl.set(cpuctl);
        if fail_load {
            io.fail_on_func = Some(pmu_volt::FUNC_VOLT_LOAD);
        }
        if let Some(fw) = fw_err {
            io.fw_on_func = Some((pmu_volt::FUNC_VOLT_LOAD, fw));
        }

        let res = runtime_pmu_volt_load(&mut io, None);
        assert_eq!(res, expected, "case {name}");
        assert_eq!(
            io.state.transport.borrow().has_failed(),
            expected.0 != 0 && cpuctl == 0x10,
            "halt latch case {name}"
        );
    }
}

#[test]
fn therm_channel_group_takes_only_the_fan_policy_row_from_the_rom() {
    const SIZE: usize = pmu_volt::SS_SIZE_THERM_CHANNEL_SET as usize;
    // Header and sixteen startup rows: device 0, provider 0, no range, 125 C.
    let mut startup = [0u8; SIZE];
    startup[..12].copy_from_slice(&[2, 0xff, 0x23, 0, 16, 0, 0, 0, 0xff, 0xff, 0, 0]);
    for row in startup[0x30..0x330].chunks_exact_mut(0x30) {
        (row[0], row[0x11]) = (1, 0x7d);
    }
    let with_rom_row = |slot: usize| {
        let mut group = startup;
        let row = &mut group[0x30 + slot * 0x30..][..0x30];
        // Unity scaling, range valid, -40 to 150 C, provider 5.
        (row[0x07], row[0x0a], row[0x0d], row[0x0e], row[0x0f]) = (1, 1, 0xd8, 0xff, 0xff);
        (row[0x11], row[0x25]) = (0x96, 5);
        group
    };
    let mut broken = PmuVbios::with_fan_policy(0);
    broken.0[0x110] = 0x20;
    for (name, image, rom_slot) in [
        ("no image", None, None),
        ("no policy names a channel", Some(PmuVbios::with_fan_policy(0xff)), None),
        ("bad channel table", Some(broken), None),
        ("no BIT header", Some(PmuVbios(vec![0; 0x400])), None),
        ("channel 0", Some(PmuVbios::with_fan_policy(0)), Some(0)),
        ("channel 15", Some(PmuVbios::with_fan_policy(15)), Some(15)),
    ] {
        reset_logs();
        let want = rom_slot.map_or(startup, with_rom_row);
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        state.pmu_vbios.replace(image);
        // The second load is the one at teardown, after the image is dropped. It sends the
        // groups only if the PMU did not accept both before.
        for (sends, load) in [(1, "startup"), (2, "teardown")] {
            state.therm_loaded.replace(false);
            let at = pmu_volt::SS_OFF_THERM_CHANNEL_SET as usize;
            io.surface[at..at + SIZE].fill(0xa5);
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{name}, {load}");
            assert!(io.surface[at..at + SIZE] == want, "{name}, {load}");
            let sent = io.posts.iter().filter(|p| p.command == [0x14, 0, 0x23, 0]);
            assert_eq!(sent.count(), sends, "{name}, {load}");
            state.pmu_vbios.replace(None);
        }
        let logged = POWER_LOGS.with(|v| v.borrow().clone());
        let line = rom_slot.map(|slot| (11, slot as u32, 5, 0));
        assert_eq!(logged, line.map_or(vec![], |line| vec![line; 2]), "{name}");
    }
}

#[test]
fn therm_channel_row_is_logged_only_after_two_clean_replies() {
    let modes = [
        (Mode::Fw(1), 0x56),
        (Mode::Silent, 0x65),
        // The load goes on after these two, as before.
        (Mode::Unclean(2, 0, 0), 0),
        (Mode::Unclean(0, 1, 0), 0),
    ];
    for (class, (mode, want)) in [pmu_volt::CLASS_THERM_DEVICE, pmu_volt::CLASS_THERM_CHANNEL]
        .into_iter()
        .flat_map(|class| modes.map(|case| (class, case)))
    {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        state.pmu_vbios.replace(Some(PmuVbios::with_fan_policy(0)));
        io.therm_set_mode = Some((class, mode));
        let diag = if want == 0 { 0 } else { 0x0800_0000 | want };
        assert_eq!(runtime_pmu_volt_load(io, None), (want, diag), "{class:#x} {mode:?}");
        assert!(POWER_LOGS.with(|v| v.borrow().is_empty()), "{class:#x} {mode:?}");
    }
}

#[test]
fn silent_therm_set_refuses_the_next_load_before_staging_until_a_clean_late_reply() {
    for (class, surface, posts) in [
        (pmu_volt::CLASS_THERM_DEVICE, FixedSurface::ThermDeviceSet, 1),
        (pmu_volt::CLASS_THERM_CHANNEL, FixedSurface::ThermChannelSet, 2),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        let load = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, None);
        io.therm_set_mode = Some((class, Mode::Silent));
        assert_eq!(load(io), (0x65, 0x0800_0065));
        assert_eq!(io.posts.len(), posts);
        assert!(io.surface_held(surface));
        let owner = io.posts[posts - 1].seq;
        io.therm_set_mode = None;

        assert_without_bar2_or_posts(io, load, (0x63, 0x0800_0063), 1);
        let mut corrupt = io.reply_frame(owner);
        corrupt[0xe] ^= 0xff;
        io.enqueue_raw(&corrupt);
        assert_without_bar2_or_posts(io, load, (0xc0, 0x0800_00c0), 1);
        assert!(io.surface_held(surface));

        io.enqueue_reply(owner);
        assert_eq!(load(io), (0, 0));
        assert_eq!(io.posts.len(), posts + 7);
        assert!(!io.surface_held(surface));
    }
}

impl pmu_unload::Io for PmuIo<'_, '_> {
    fn memory_system_quiesce(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn reset_after_failure(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn surface_cpu_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn surface_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn buffer_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

const FAN_ON: [u8; 4] = [0x12, 1, 1, 0];
const FAN_OFF: [u8; 4] = [0x12, 1, 0, 0];
const COOLERS: [u8; 4] = [0x12, 0, 0x16, 0];
const POLICIES: [u8; 4] = [0x12, 0, 0x17, 0];
const DETACH: [u8; 4] = [0x0f, 1, 0, 0];

fn with_fan_image(image: Option<PmuVbios>, test: impl FnOnce(&mut PmuIo<'_, '_>)) {
    let state = State::default();
    state.pmu_vbios.replace(image);
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    test(&mut PmuIo::started(&state, &rpc));
}

#[test]
fn only_a_board_with_a_usable_fan_gets_a_fan_session() {
    let mut passive = PmuVbios::with_fan();
    // Empty tables, and no fan pin in the DCB (SD-144).
    (passive.0[0x204], passive.0[0x304], passive.0[0x37c]) = (0, 0, 0xff);
    let mut unknown = PmuVbios::with_fan();
    unknown.0[0x204] = 2;
    for (name, image, source, opens, reads) in [
        ("no image", None, 0x0800_0000, false, 0),
        ("passive", Some(passive), 0x0800_0000, false, 0),
        ("unknown policy", Some(unknown), 0x0800_0000, false, 0),
        ("fan source off", Some(PmuVbios::with_fan()), 0, false, 2),
        ("fan", Some(PmuVbios::with_fan()), 0x0800_0000, true, 2),
    ] {
        with_fan_image(image, |io| {
            io.registers.fan_source = source;
            assert_eq!(pmu_fan_session_open(io).is_ok(), opens, "{name}");
            assert_eq!((io.registers.fan_reads, io.posts.len()), (reads, 0), "{name}");
            let class = io.state.fan.borrow().as_ref().map(|fan| fan.cooling.vbios(&io.state.transport.borrow(), io));
            assert_eq!(class, opens.then_some(fan_cooler::VbiosCoolingConfig::Active { sci_fan: true }), "{name}");
            // A second open keeps the session and what it posted.
            io.state.fan.borrow_mut().as_mut().map(|fan| fan.posted = true);
            assert_eq!(pmu_fan_session_open(io).is_ok(), opens, "{name}");
            assert_eq!(io.state.fan.borrow().as_ref().map(|fan| fan.posted), opens.then_some(true), "{name}");
            // The image outlives start-up only for the close of a fan session.
            startup_end(io);
            assert_eq!(io.state.pmu_vbios.borrow().is_some(), opens, "{name}");
        });
    }
}

#[test]
fn fan_group_set_stages_the_whole_group_and_records_that_it_was_posted() {
    use gv100_pmu_tables::{Gv100FanPolicyGroupMode::*, GV100_FAN_COOLER_GROUP, GV100_FAN_POLICY_GROUP};
    use pmu_fbq::PmuFanLoadReply::*;
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        pmu_fan_session_open(io).unwrap();
        assert!(fan_cooler::PmuFanIo::pmu_fan_identity(io, &Transport::default()).is_none());
        let mut fan = io.state.fan.take().unwrap();
        for (mode, command, group, row, rom_v1) in [
            (None, COOLERS, GV100_FAN_COOLER_GROUP, 0x50, 0),
            (Some(InitialRomV1), POLICIES, GV100_FAN_POLICY_GROUP, 0x70, 1),
            (Some(RestoreRomV1), POLICIES, GV100_FAN_POLICY_GROUP, 0x70, 0),
        ] {
            let (at, size) = (group.surface as usize, group.region as usize);
            io.surface[at - 1..at + size + 1].fill(0xa5);
            fan.posted = false;
            assert_eq!(pmu_fan_group_set(io, 0, &mut fan, mode), AckOk);
            assert_eq!((fan.posted, io.posts.last().unwrap().command), (true, command));
            // Stock asks for one row of scratch memory.
            let element = LPQ_OFFSET + (io.regs[&LPQ_HEAD] - 1) * COMMAND_ELEMENT;
            assert_eq!(usize::from(io.surface[element as usize + 4]), (0x14 + row + 0x17) & !3);
            // One object in slot 0, 31 empty rows, nothing outside the group.
            let image = &io.surface[at..at + size];
            assert_eq!(image[..0x10], [1, 0xff, group.class, 0, 1, 0, 0, 0, 1, 0, 0, 0, rom_v1, 0, 0, 0]);
            assert!(image[0x10] != 0 && image[0x10 + row..].iter().all(|byte| *byte == 0));
            assert_eq!((io.surface[at - 1], io.surface[at + size]), (0xa5, 0xa5));
        }
        // An unanswered SET counts as posted and keeps its area, not the other one.
        fan.posted = false;
        io.therm_set_mode = Some((COOLERS[2], Mode::Silent));
        assert_eq!(pmu_fan_group_set(io, 0, &mut fan, None), Uncertain(0x8000_0065));
        assert!(fan.posted);
        let again = |io: &mut PmuIo<'_, '_>| pmu_fan_group_set(io, 0, &mut fan, None);
        assert_without_bar2_or_posts(io, again, Rejected(0x63), 1);
        // A write that fails in the middle of a group sends nothing.
        let (whole, posts) = (io.surface.len(), io.posts.len());
        io.surface.truncate(GV100_FAN_POLICY_GROUP.surface as usize + 0x80);
        fan.posted = false;
        assert_eq!(pmu_fan_group_set(io, 0, &mut fan, Some(RestoreRomV1)), Rejected(0x84));
        assert_eq!((io.posts.len(), fan.posted), (posts, false));
        io.surface.resize(whole, 0);
        // Without the image there is nothing to stage.
        io.state.pmu_vbios.take();
        let policies = |io: &mut PmuIo<'_, '_>| pmu_fan_group_set(io, 0, &mut fan, Some(RestoreRomV1));
        assert_without_bar2_or_posts(io, policies, Rejected(0x84), 0);
        assert!(!fan.posted);
    });
}

/// Runs the start-up end and the real unload with `image`. `start` is what the driver did with the fan before.
fn unload_with_fan(
    image: Option<PmuVbios>,
    start: impl FnOnce(&mut PmuIo<'_, '_>),
    check: impl FnOnce(&mut PmuIo<'_, '_>, &[[u8; 4]], Option<(u32, u32, u32)>),
) {
    reset_logs();
    let state = State::default();
    state.kernel_state.replace(irq::STATE_INIT_DONE);
    state.pmu_vbios.replace(image);
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let io = &mut PmuIo::started(&state, &rpc);
    start(io);
    startup_end(io);
    let (opened, reads) = (io.posts.len(), io.registers.fan_reads);
    assert!(pmu_unload_step(io).detached);
    assert_eq!(io.registers.fan_reads, reads, "register read at close");
    let sent: Vec<_> = io.posts[opened..].iter().map(|post| post.command).collect();
    let logs = POWER_LOGS.with(|v| v.borrow().clone());
    assert!(logs.len() <= 1 && logs.iter().all(|line| line.0 == 12));
    check(io, &sent, logs.first().map(|&(_, load, coolers, policies)| (load, coolers, policies)));
}

/// Turns the fan on in stock's order, but goes on after a failure.
fn fan_on(io: &mut PmuIo<'_, '_>) {
    pmu_fan_session_open(io).unwrap();
    let mut fan = io.state.fan.take().unwrap();
    let initial = gv100_pmu_tables::Gv100FanPolicyGroupMode::InitialRomV1;
    for mode in [None, Some(initial)] {
        let _ = pmu_fan_group_set(io, 0, &mut fan, mode);
    }
    let _ = fan.cooling.load_pmu_fan(&mut io.state.transport.borrow_mut(), io);
    io.state.fan.replace(Some(fan));
}

fn fan_ownership(io: &PmuIo<'_, '_>) -> PmuFanOwnership {
    let fan = io.state.fan.borrow();
    fan.as_ref().unwrap().cooling.ownership(&io.state.transport.borrow(), io).unwrap()
}

#[test]
fn fan_close_turns_the_fan_off_and_restores_both_groups_before_the_detach() {
    const GROUPS: std::ops::Range<usize> = 0x1_0650..0x1_1e70;
    let open = RefCell::new(Vec::new());
    let start = |io: &mut PmuIo<'_, '_>| {
        fan_on(io);
        assert_eq!(fan_ownership(io), PmuFanOwnership::Loaded);
        open.replace(io.surface[GROUPS].to_vec());
        io.surface[GROUPS].fill(0xa5);
    };
    unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
        assert_eq!(sent, [FAN_OFF, COOLERS, POLICIES, DETACH]);
        assert_eq!(log, Some((0, 0, 0)));
        assert_eq!(fan_ownership(io), PmuFanOwnership::NotLoaded);
        // Only the ROM v1 byte of the policy header differs from the open.
        let mut want = open.take();
        assert_eq!((want[2], want[0xa12], want[0xa1c]), (0x16, 0x17, 1));
        want[0xa1c] = 0;
        assert!(io.surface[GROUPS] == want);
    });
}

#[test]
fn failed_fan_close_follows_stock_and_never_stops_the_detach() {
    const NOT_SENT: u32 = u32::MAX;
    const LATE: u32 = 0x8000_0065;
    let all: &[_] = &[FAN_OFF, COOLERS, POLICIES, DETACH];
    let off_only: &[_] = &[FAN_OFF, DETACH];
    for (command, mode, want_sent, want_log) in [
        (FAN_OFF, Mode::Fw(1), off_only, (0x56, NOT_SENT, NOT_SENT)),
        (FAN_OFF, Mode::Silent, off_only, (LATE, NOT_SENT, NOT_SENT)),
        (FAN_OFF, Mode::Unclean(0, 1, 0), off_only, (0x8000_0000, NOT_SENT, NOT_SENT)),
        (COOLERS, Mode::Fw(1), all, (0, 0x56, 0)),
        (COOLERS, Mode::Silent, all, (0, LATE, 0)),
        (POLICIES, Mode::Fw(1), all, (0, 0, 0x56)),
        (POLICIES, Mode::Silent, all, (0, 0, LATE)),
    ] {
        let start = |io: &mut PmuIo<'_, '_>| {
            fan_on(io);
            io.therm_set_mode = Some((command[2], mode));
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
            assert_eq!((sent, log), (want_sent, Some(want_log)), "{command:?} {mode:?}");
            let off = fan_ownership(io) == PmuFanOwnership::NotLoaded;
            assert_eq!(off, command != FAN_OFF, "{command:?} {mode:?}");
        });
    }
    // The open failed at one command. The close is sent all the same, but not into an area that the PMU may still
    // read, and no policies unless the PMU accepted the coolers.
    for (command, mode, want_sent, want_log) in [
        (FAN_ON, Mode::Silent, all, (0, 0, 0)),
        (FAN_ON, Mode::Fw(1), all, (0, 0, 0)),
        (COOLERS, Mode::Fw(1), all, (0, 0, 0)),
        (COOLERS, Mode::Silent, off_only, (0, 0x63, 0x40)),
    ] {
        let start = |io: &mut PmuIo<'_, '_>| {
            io.therm_set_mode = Some((command[2], mode));
            fan_on(io);
            let policies = io.posts.iter().any(|post| post.command == POLICIES);
            let held = fan_ownership(io).is_held();
            assert_eq!((policies, held), (command == FAN_ON, !matches!((command, mode), (FAN_ON, Mode::Fw(_)))));
            io.therm_set_mode = None;
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
            assert_eq!((sent, log), (want_sent, Some(want_log)), "{command:?} {mode:?}");
            assert_eq!(fan_ownership(io), PmuFanOwnership::NotLoaded);
        });
    }
}

#[test]
fn failed_fan_stop_checks_for_a_halted_pmu() {
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        reset_logs();
        fan_on(io);
        io.therm_set_mode = Some((FAN_OFF[2], Mode::Silent));
        io.registers.cpuctl.set(0x10);
        teardown_gv100_pmu_fan(io);
        assert!(io.state.transport.borrow().is_falcon_halted());
    });
}

#[test]
fn unload_sends_no_fan_command_without_a_fan_session_of_its_own() {
    let start = |io: &mut PmuIo<'_, '_>| pmu_fan_session_open(io).unwrap();
    unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
        assert_eq!((sent, log), (&[DETACH][..], None), "nothing posted");
    });
    // FAN_LOAD(1) alone is enough for the close, also if the PMU refused it.
    for refusal in [None, Some(Mode::Fw(1)), Some(Mode::Fw(2))] {
        let start = |io: &mut PmuIo<'_, '_>| {
            pmu_fan_session_open(io).unwrap();
            io.therm_set_mode = refusal.map(|mode| (FAN_ON[2], mode));
            let mut fan = io.state.fan.take().unwrap();
            assert_eq!(pmu_fan_load_on(io, &mut fan) != 0, refusal.is_some());
            io.state.fan.replace(Some(fan));
            io.therm_set_mode = None;
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
            assert_eq!((sent, log), (&[FAN_OFF, COOLERS, POLICIES, DETACH][..], Some((0, 0, 0))));
        });
    }
    // A session that was opened on another transport cannot send here.
    let mut foreign = None;
    unload_with_fan(Some(PmuVbios::with_fan()), start, |io, _, _| foreign = io.state.fan.take());
    let start = |io: &mut PmuIo<'_, '_>| drop(io.state.fan.replace(foreign));
    unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
        assert_eq!(sent, [DETACH]);
        assert_eq!(log, Some((pmu_fbq::INVALID_STATE.0, u32::MAX, u32::MAX)));
    });
}

const THERM: [[u8; 4]; 2] = [[0x14, 0, 0x22, 0], [0x14, 0, 0x23, 0]];

#[test]
fn fan_start_sends_the_therm_groups_once_and_then_stock_s_three_commands() {
    for volt_load in [false, true] {
        let start = |io: &mut PmuIo<'_, '_>| {
            pmu_fan_session_open(io).unwrap();
            if volt_load {
                assert_eq!(runtime_pmu_volt_load(io, None), (0, 0));
            }
            let posts = io.posts.len();
            assert_eq!(pmu_fan_start_commands(io, 0), (6, 0));
            let sent: Vec<_> = io.posts[posts..].iter().map(|post| post.command).collect();
            let therm = &THERM[..if volt_load { 0 } else { 2 }];
            assert_eq!(sent, [therm, &[COOLERS, POLICIES, FAN_ON]].concat());
            assert_eq!(io.surface[0x1_106c], 1, "ROM v1 byte of the policies");
            let fan = io.state.fan.borrow();
            assert!(fan.as_ref().unwrap().cooling.cooling_confirmed(&io.state.transport.borrow(), io));
            reset_logs();
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
            assert_eq!((sent, log), (&[FAN_OFF, COOLERS, POLICIES, DETACH][..], Some((0, 0, 0))));
        });
    }
}

#[test]
fn a_failed_command_ends_the_fan_start() {
    let all = [THERM[0], THERM[1], COOLERS, POLICIES, FAN_ON];
    for (index, step) in [3, 3, 4, 5, 6].into_iter().enumerate() {
        for (mode, status) in [
            (Mode::Fw(1), 0x56),
            (Mode::Fw(0x15), 0x56),
            (Mode::Fw(2), 0x1f),
            (Mode::Silent, 0x8000_0065),
            (Mode::Unclean(0, 1, 0), 0x8000_0000),
            (Mode::Unclean(0, 1, 1), 0x8000_0056),
        ] {
            // An unclean reply for the device does not stop the THERM load before the channels.
            let sent = if index == 0 && status == 0x8000_0000 { 2 } else { index + 1 };
            with_fan_image(Some(PmuVbios::with_fan()), |io| {
                pmu_fan_session_open(io).unwrap();
                io.therm_set_mode = Some((all[index][2], mode));
                assert_eq!(pmu_fan_start_commands(io, 0), (step, status), "{index} {mode:?}");
                let posts: Vec<_> = io.posts.iter().map(|post| post.command).collect();
                assert_eq!(posts, all[..sent], "{index} {mode:?}");
                // The session stays, so that the close knows what was posted.
                assert_eq!(io.state.fan.borrow().as_ref().map(|fan| fan.posted), Some(index >= 2));
            });
        }
    }
}

/// The fan start as the start-up runs it: how many commands it sent, its log line, and whether the open fails.
fn start_fan(io: &mut PmuIo<'_, '_>) -> (usize, Option<(u32, u32, bool)>, bool) {
    FAN_LOGS.take();
    POWER_UPLOADS.set(0);
    let (posts, mut result) = (io.posts.len(), Ok(()));
    let mut st = StartP0 { touched: false, pending_pmu_volt: Some(()) };
    assert!(startup_fan(io, true, &mut st, &mut result).is_none());
    // With the voltage still raised, a failed open keeps the clock and PWM record of the start for the next one.
    assert_eq!(st.touched, result.is_err());
    assert!(matches!(result, Ok(()) | Err(bar1_bringup::RuntimeHoldError::Startup(-5))));
    // A failed open does not wait for the optional power groups.
    assert_eq!(POWER_UPLOADS.get(), usize::from(result.is_ok()));
    let logs = FAN_LOGS.take();
    assert!(logs.len() <= 1);
    (io.posts.len() - posts, logs.first().copied(), result.is_err())
}

#[test]
fn only_0_and_0x56_let_the_open_go_on() {
    let commands = [(THERM[0], 3), (THERM[1], 3), (FAN_ON, 6)];
    for (mode, status, fails) in [
        (Mode::Ack, 0, false),
        (Mode::Fw(1), 0x56, false),
        (Mode::Fw(2), 0x1f, true),
        (Mode::Silent, 0x8000_0065, true),
        (Mode::Unclean(0, 1, 0), 0x8000_0000, true),
        (Mode::Unclean(0, 1, 1), 0x8000_0056, true),
    ] {
        commands.into_iter().for_each(|(command, step)| with_fan_image(Some(PmuVbios::with_fan()), |io| {
            let step = if status == 0 { 6 } else { step };
            io.therm_set_mode = Some((command[2], mode));
            // Only a failure looks for a halted PMU, so that the close does not wait for it. A SET looks by itself.
            io.registers.cpuctl.set(if command == FAN_ON { 0x10 } else { 0 });
            let (_, log, open_fails) = start_fan(io);
            assert_eq!((log, open_fails), (Some((step, status, fails)), fails), "{command:x?} {mode:?}");
            assert_eq!(io.state.transport.borrow().is_falcon_halted(), fails && command == FAN_ON, "{command:x?} {mode:?}");
            // Both the session and the image are there for the close.
            assert!(io.state.fan.borrow().is_some() && io.state.pmu_vbios.borrow().is_some());
        }));
    }
}

#[test]
fn without_a_fan_session_no_command_is_sent_and_all_but_a_passive_board_log_it() {
    let mut passive = PmuVbios::with_fan();
    (passive.0[0x204], passive.0[0x304], passive.0[0x37c]) = (0, 0, 0xff);
    let mut unknown = PmuVbios::with_fan();
    unknown.0[0x204] = 2;
    let fan = 0x1900_03e8;
    for (name, image, source, control, log) in [
        ("passive", Some(passive), Some(fan), true, None),
        ("unknown", Some(unknown), Some(fan), true, Some((2, 0x56, false))),
        ("fan, failed register read", Some(PmuVbios::with_fan()), None, true, Some((2, 0x56, false))),
        ("fan, controller off", Some(PmuVbios::with_fan()), Some(0), true, Some((2, 0x56, false))),
        ("no image, fan controller off", None, Some(0x0100_00d8), true, Some((1, 0x56, false))),
        ("no image, fan controller on", None, Some(fan), true, Some((1, 0x40, true))),
        ("no image, register fault", None, Some(0xbad0_0100), true, Some((1, 0x40, true))),
        ("no image, failed read", None, None, true, Some((1, 0x40, true))),
        ("no image, parameter off", None, Some(fan), false, Some((0, 0x56, false))),
        ("fan, parameter off", Some(PmuVbios::with_fan()), Some(fan), false, Some((0, 0x56, false))),
    ] {
        with_fan_image(image, |io| {
            io.registers.fan_source = source.unwrap_or(0);
            io.registers.fail_read = source.is_none().then_some(fan_cooler::NV_PGC6_SCI_FAN_CFG0);
            FAN_CONTROL.set(control);
            let got = start_fan(io);
            FAN_CONTROL.set(true);
            assert_eq!(got, (0, log, log.is_some_and(|line: (_, _, bool)| line.2)), "{name}");
            assert!(io.state.fan.borrow().is_none() && io.state.pmu_vbios.borrow().is_none(), "{name}");
        });
    }
}

/// The start asks the PMU for the speed fuse once, and only when it took the power groups and each reply was complete
/// and regular: without the groups the PMU has no VFE variables whose state it could tell. Its row counts by the same
/// rule.
#[test]
fn the_speed_fuse_needs_accepted_groups_and_complete_replies() {
    const FIRST: [u8; 2] = [0x1c, 0];
    const VARIABLES: [u8; 2] = [0x19, 0];
    const STATUS: [u8; 2] = [0x19, 1];
    const SHORT: Mode = Mode::Unclean(2, 0, 0);
    const IRREGULAR: Mode = Mode::Unclean(0, 1, 0);
    // The third number is the count of power reads already done: at its end, the start sends none.
    let taken = Some((1, 1, u32::MAX));
    for (accepted, reply, requests, answered) in [
        (None, None, 0, false),
        (taken, None, 1, true),
        (taken, Some((FIRST, SHORT)), 0, false),
        (taken, Some((VARIABLES, SHORT)), 0, false),
        (taken, Some((VARIABLES, IRREGULAR)), 0, false),
        (taken, Some((STATUS, SHORT)), 1, false),
        (taken, Some((STATUS, IRREGULAR)), 1, false),
        (taken, Some((STATUS, Mode::Fw(2))), 1, false),
        (taken, Some((STATUS, Mode::Silent)), 1, false),
    ] {
        runtime_case(693_750, |io| {
            io.state.pmu_vbios.replace(Some(PmuVbios(curve_rom::rom())));
            io.state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
            io.registers.fan_source = 0;
            io.perf_mode = reply;
            POWER_ACCEPTED.set(Some(accepted));
            start_up(io);
            POWER_ACCEPTED.set(None);
            let asked = io.posts.iter().filter(|post| matches!(post.command, [0x13, _, 0x19, 1])).count();
            assert_eq!(asked, requests, "{accepted:?} {reply:?}");
            // The curve of the made-up tables at 1290 and 1530 MHz, with the PMU's fuse or with the VBIOS default.
            let default = vec![(24, 1700, 912_500, 0)];
            let expected = if answered { vec![(25, 0, 1949, 0), (24, 1949, 781_250, 0)] } else { default };
            let logs: Vec<_> = POWER_LOGS.with(|logs| {
                logs.borrow().iter().copied().filter(|log| matches!(log.0, 24 | 25)).collect()
            });
            assert_eq!(logs, expected, "{accepted:?} {reply:?}");
        });
    }
}

#[test]
fn a_command_that_cannot_be_sent_does_not_count_as_not_supported() {
    for (therm_loaded, step) in [(false, 3), (true, 4)] {
        let state = State::default();
        state.pmu_vbios.replace(Some(PmuVbios::with_fan()));
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        // More command memory than the driver can use: every command is refused with 0x56 before it is sent.
        let io = &mut PmuIo::started_with_command_bytes(&state, &rpc, 0xf000);
        pmu_fan_session_open(io).unwrap();
        state.therm_loaded.replace(therm_loaded);
        assert_eq!(pmu_fan_start_commands(io, 0), (step, 0x8000_0056));
        // Nor does such a FAN_LOAD(1) add to what was posted, or take from it.
        let mut fan = state.fan.take().unwrap();
        fan.posted = therm_loaded;
        assert_ne!(pmu_fan_load_on(io, &mut fan), 0);
        assert_eq!(fan.posted, therm_loaded);
        assert!(io.posts.is_empty());
    }
}

#[test]
fn a_later_voltage_load_sends_the_therm_groups_only_until_both_are_accepted() {
    let commands = |io: &PmuIo<'_, '_>, from: usize| -> Vec<_> {
        io.posts[from..].iter().map(|post| post.command).collect()
    };
    let not_accepted = THERM.into_iter().flat_map(|command| {
        [(Mode::Fw(1), 0x56), (Mode::Unclean(0, 1, 0), 0)].map(|(mode, st)| Some((command[2], mode, st)))
    });
    for first in [None].into_iter().chain(not_accepted) {
        with_fan_image(Some(PmuVbios::with_fan()), |io| {
            if let Some((class, mode, st)) = first {
                io.therm_set_mode = Some((class, mode));
                let diag = if st == 0 { 0 } else { 0x0800_0000 | st };
                assert_eq!(runtime_pmu_volt_load(io, None), (st, diag), "{first:x?}");
                io.therm_set_mode = None;
            }
            let from = io.posts.len();
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{first:x?}");
            let accepted = commands(io, from);
            assert_eq!(accepted[..2], THERM, "{first:x?}");
            // A start-up retry, then the restore at teardown: the same commands without the groups.
            let from = io.posts.len();
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{first:x?}");
            assert_eq!(commands(io, from), accepted[2..], "{first:x?}");
            let from = io.posts.len();
            io.sync_pwm = true;
            io.set_synced_uv(800_000);
            assert_eq!(runtime_pmu_volt_restore_to(io, 800_000, 725_000, false), Ok(()), "{first:x?}");
            assert!(commands(io, from).starts_with(&accepted[2..]), "{first:x?}");
        });
    }
}

#[test]
fn pacing_and_halt_margins_preserved_across_pre_and_post_retirement_errors() {
    const S: u64 = 1_000_000_000;
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    io.mode = Mode::Silent;
    clock::NS.set(0);
    assert_eq!(
        runtime_pmu_volt_step_live(&mut io, Some(800_000), 850_000),
        Some(800_000)
    );
    assert!(io.held());

    // Sustained pre-retirement service error (Before -> 0xc0) keeps exponential backoff.
    io.mode = Mode::Before;
    let mut now = 0u64;
    for expected_wait_s in [1u64, 2, 4, 8, 16, 32, 32] {
        let due = now + expected_wait_s * S;
        assert!(!io.state.volt_pacing.borrow().due(due - 1));
        assert!(io.state.volt_pacing.borrow().due(due));
        clock::NS.set(due);
        assert_eq!(
            runtime_pmu_volt_step_live(&mut io, Some(800_000), 850_000),
            Some(800_000)
        );
        assert!(io.held());
        now = due;
    }

    // Unconfirmed/PRI-fault CPUCTL does not latch transport failure.
    reset_logs();
    for cpuctl in [0u32, 0xbad0_0010, u32::MAX] {
        io.registers.cpuctl.set(cpuctl);
        assert!(!pmu_handle_if_halted(&mut io, 0));
        assert!(!io.state.transport.borrow().has_failed());
        assert!(!io.state.transport.borrow().is_falcon_halted());
    }
    // Confirmed halt (0x10) latches failure and clears cached status shape.
    *io.state.status_shape.borrow_mut() = Some((1, 2));
    io.registers.cpuctl.set(0x10);
    assert!(pmu_handle_if_halted(&mut io, 0));
    assert!(io.state.transport.borrow().has_failed());
    assert!(io.state.transport.borrow().is_falcon_halted());
    assert!(io.state.status_shape.borrow().is_none());
    // A voltage request found the halt: there is no power reading from here on either.
    assert!(io.state.power_pacing.borrow().has_failed());
    assert!(pmu_handle_if_halted(&mut io, 0));
    assert_eq!(*io.registers.icd_writes.borrow(), [0x1508, 0x1408, 0x0e08]);
    POWER_LOGS.with(|logs| {
        assert_eq!(logs.borrow().as_slice(), &[(6, 0x0002_3695, 0xff00, 0x42)]);
    });

    // Post-retirement Ack error on a fresh transport resets backoff (`answered=true`).
    let state2 = State::default();
    let mut io2 = PmuIo::started(&state2, &rpc);
    io2.mode = Mode::Ack;
    clock::NS.set(2 * S);
    let (_, _, answered2) = runtime_pmu_volt_ask(&mut io2, 0, Some(800_000), 850_000, true);
    assert!(answered2);
    assert!(!io2.held());

    reset_logs();
    io2.state.transport.borrow_mut().mark_failed();
    *io2.state.status_shape.borrow_mut() = Some((1, 2));
    io2.registers.cpuctl.set(0xbad0_0010);
    assert!(!pmu_handle_if_halted(&mut io2, 0));
    assert!(io2.state.transport.borrow().has_failed());
    assert!(!io2.state.transport.borrow().is_falcon_halted());
    assert_eq!(*io2.state.status_shape.borrow(), Some((1, 2)));

    io2.registers.cpuctl.set(0x10);
    assert!(pmu_handle_if_halted(&mut io2, 0));
    assert!(io2.state.transport.borrow().has_failed());
    assert!(io2.state.transport.borrow().is_falcon_halted());
    assert!(io2.state.status_shape.borrow().is_none());
    assert!(io2.registers.icd_writes.borrow().is_empty());
    POWER_LOGS.with(|logs| assert!(logs.borrow().is_empty()));
}

#[test]
fn pmgr_startup_requires_readable_copy_out_sample() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state
        .power_req_buf
        .borrow_mut()
        .resize(gv100_pmu_tables::REQUEST_MAX, 0);
    let sets = gv100_pmu_tables::GROUPS.len() as u32;
    *state.budget.borrow_mut() = Some(level_guard::Budget::lasting(0, 17));
    *state.status_shape.borrow_mut() = None;
    reset_logs();

    // Nobody asked the PMU yet. Then the groups went out (`pmu_upload_groups_sequence`).
    let mut input_limits = [gv100_pmu_tables::PwrInputLimit { channel: 6, limit_mw: 175_000 }; 4];
    // The PMU does not have this one. No reading waits for it, but the log names it once.
    input_limits[1].channel = 3;
    *state.input_limits.borrow_mut() = input_limits;
    assert!(!pmu_inputs_unwatched(&mut io));
    state.power_pacing.borrow_mut().ask();
    assert!(pmu_inputs_unwatched(&mut io));

    // The model answers the COPY_OUT and leaves the zero-filled record readable.
    runtime_pmu_power_poll_status(&mut io, 0x41, 1, sets);
    // So the first tick has a reading, and the limits are watched before it.
    assert!(!pmu_inputs_unwatched(&mut io));
    assert_eq!(*state.status_shape.borrow(), Some((0x41, 1)));
    assert_eq!(io.posts.len(), 3);
    assert_eq!(*state.budget.borrow(), Some(level_guard::Budget::lasting(0, 17)));
    POWER_LOGS.with(|logs| {
        let logs = logs.borrow();
        assert!(logs.contains(&(5, sets + 1, 0, 0)));
        assert_eq!(logs.last(), Some(&(7, sets + 3, 0, 0)));
    });

    *state.status_shape.borrow_mut() = None;
    // The row of the input counts as much as the total.
    io.copy_out_read_fails = Some(6);
    reset_logs();
    runtime_pmu_power_poll_status(&mut io, 0x41, 1, sets);

    // The PMU works, so the tick tries again, but not at once.
    assert_eq!(*state.status_shape.borrow(), Some((0x41, 1)));
    assert_eq!(*state.budget.borrow(), Some(level_guard::Budget::lasting(0, 17)));
    assert_eq!(io.posts.len(), 4);
    assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
    assert!(!state.transport.borrow().has_failed());
    assert_eq!(pmu_power_read(&mut io), None);
    assert_eq!(io.posts.len(), 4);
    POWER_LOGS.with(|logs| {
        assert_eq!(
            logs.borrow().as_slice(),
            &[(22, 3, 175_000, 1), (4, sets + 1, 0, 0), (8, 0xffff, 0, 0), (7, sets, 0, 0)]
        );
    });
    io.copy_out_read_fails = None;
    clock::NS.set(clock::NS.get() + 1_000_000_000);
    assert!(pmu_inputs_unwatched(&mut io));
    assert_eq!(pmu_power_read(&mut io), Some(0));
    assert!(!pmu_inputs_unwatched(&mut io));

    // A PMU that halted in the start-up gets no request.
    *state.status_shape.borrow_mut() = None;
    io.registers.cpuctl.set(0x10);
    runtime_pmu_power_poll_status(&mut io, 0x41, 1, sets);
    assert_eq!(*state.status_shape.borrow(), None);
    assert!(pmu_inputs_unwatched(&mut io));
    // Without input limits there is nothing to watch.
    *state.input_limits.borrow_mut() = Default::default();
    assert!(!pmu_inputs_unwatched(&mut io));

    // A first sample that fails is the first failed read: the next one waits 1 s, not 2 s.
    let state = State::default();
    let mut io = PmuIo::started(&state, &rpc);
    state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    *state.input_limits.borrow_mut() = input_limits;
    state.power_pacing.borrow_mut().ask();
    io.copy_out_read_fails = Some(0);
    runtime_pmu_power_poll_status(&mut io, 0x41, 1, sets);
    let now = clock::NS.get();
    assert!(!state.power_pacing.borrow().due(now + 999_999_999));
    assert!(state.power_pacing.borrow().due(now + 1_000_000_000));
    assert!(pmu_inputs_unwatched(&mut io));

    // A halt says nothing about the power of a board whose PMU nobody asked.
    let state = State::default();
    let mut io = PmuIo::started(&state, &rpc);
    *state.input_limits.borrow_mut() = input_limits;
    io.registers.cpuctl.set(0x10);
    assert!(pmu_handle_if_halted(&mut io, 0));
    assert!(!pmu_inputs_unwatched(&mut io));
}

#[test]
fn power_reads_start_again_after_a_failure_unless_the_pmu_is_silent_or_halted() {
    const S: u64 = 1_000_000_000;
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    io.copy_out_power = vec![(0, 200_000)];
    let stage_8 = || POWER_LOGS.with(|logs| logs.borrow().iter().filter(|log| log.0 == 8).count());
    reset_logs();
    clock::NS.set(S);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));

    // One timeout. The voltage requests wait too, so that the thread is not blocked twice.
    io.mode = Mode::Silent;
    assert_eq!(pmu_power_read(&mut io), None);
    POWER_LOGS.with(|logs| assert!(logs.borrow().contains(&(8, pmu_fbq::TIMEOUT.0, 0, 0))));
    assert!(!state.volt_pacing.borrow().due(S));
    let (late, posts) = (io.posts.last().unwrap().seq, io.posts.len());
    // The PMU would answer a new request, but the old one can still act: nothing is sent and the
    // copy-out region is not touched, however long it takes.
    io.mode = Mode::AutoReply;
    io.auto_replied = posts;
    let written = io.bar2_bytes_written;
    for now in [S, 2 * S, 100 * S] {
        clock::NS.set(now);
        assert_eq!(pmu_power_read(&mut io), None);
    }
    assert_eq!((io.posts.len(), io.bar2_bytes_written), (posts, written));
    // Its late reply is no reading, but lets the next request out.
    io.enqueue_reply(late);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));
    assert_eq!(io.posts.len(), posts + 1);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));
    assert_eq!(stage_8(), 1);

    // Failures that the PMU answers: 1 s, 2 s, ... between the requests, and one log line.
    io.copy_out_read_fails = Some(0);
    let posts = io.posts.len();
    for (now, sent) in [(200, 1), (200, 1), (201, 2), (202, 2), (203, 3), (206, 3), (207, 4)] {
        clock::NS.set(now * S);
        assert_eq!(pmu_power_read(&mut io), None);
        assert_eq!(io.posts.len(), posts + sent, "{now} s");
    }
    // Refused requests, and short or irregular replies, blocked nobody either, so the voltage requests
    // do not wait. The record would show 200 W.
    io.copy_out_read_fails = None;
    let modes = [(215, Mode::Fw(2)), (231, Mode::Unclean(2, 0, 0)), (263, Mode::Unclean(0, 1, 0))];
    for (sent, (now, mode)) in (posts + 5..).zip(modes) {
        io.mode = mode;
        clock::NS.set(now * S);
        assert_eq!(pmu_power_read(&mut io), None, "{mode:?}");
        assert_eq!(io.posts.len(), sent);
    }
    assert_eq!(stage_8(), 2);
    assert!(state.volt_pacing.borrow().due(200 * S));
    // The first full reply is a reading again.
    io.mode = Mode::AutoReply;
    clock::NS.set(295 * S);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));

    // A halted PMU, and a transport that failed otherwise, get nothing more.
    for halted in [true, false] {
        let state = State::default();
        let mut io = PmuIo::started(&state, &rpc);
        state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
        if halted {
            io.registers.cpuctl.set(0x10);
        } else {
            state.transport.borrow_mut().mark_failed();
        }
        assert_eq!(pmu_power_read(&mut io), None);
        let (posts, written) = (io.posts.len(), io.bar2_bytes_written);
        clock::NS.set(clock::NS.get() + 100 * S);
        assert_eq!(pmu_power_read(&mut io), None);
        assert_eq!((io.posts.len(), io.bar2_bytes_written), (posts, written));
    }
}

#[test]
fn power_reads_wait_for_an_open_voltage_request() {
    const S: u64 = 1_000_000_000;
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    *state.input_limits.borrow_mut() =
        [gv100_pmu_tables::PwrInputLimit { channel: 3, limit_mw: 66_000 }; 4];
    *state.status_shape.borrow_mut() = Some((0x9, 1));
    state.power_pacing.borrow_mut().ask();
    io.copy_out_power = vec![(0, 200_000)];
    reset_logs();
    clock::NS.set(S);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));
    assert!(!pmu_inputs_unwatched(&mut io));

    io.mode = Mode::Silent;
    assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, pmu_fbq::TIMEOUT.0);
    let (late, posts) = (io.posts.last().unwrap().seq, io.posts.len());
    // The PMU would answer a power read, but none is sent. The first tick already has the floor.
    io.mode = Mode::AutoReply;
    io.auto_replied = posts;
    let written = io.bar2_bytes_written;
    for ms in [1_000, 1_200, 2_000, 2_200, 4_000, 8_000, 9_000] {
        clock::NS.set(ms * 1_000_000);
        assert_eq!(pmu_power_read(&mut io), None);
        assert!(pmu_inputs_unwatched(&mut io), "{ms} ms");
    }
    assert_eq!((io.posts.len(), io.bar2_bytes_written), (posts, written));
    // The voltage request's own line, and one for the reads that were not sent.
    let lines = [(9, pmu_fbq::TIMEOUT.0, 0, 0), (8, pmu_fbq::STATE_IN_USE.0, 0, 0)];
    POWER_LOGS.with(|logs| assert_eq!(*logs.borrow(), lines));
    // The late reply costs no more than its lateness: the wait did not grow meanwhile.
    clock::NS.set(9 * S + S / 5);
    io.enqueue_reply(late);
    assert_eq!(pmu_power_read(&mut io), Some(200_000));
    assert!(!pmu_inputs_unwatched(&mut io));
    assert_eq!(io.posts.len(), posts + 1);
}

#[test]
fn an_open_request_does_not_hide_a_halted_pmu() {
    // The PMU halts before the first read that is held back, or later.
    for later in [false, true] {
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.mode = Mode::Silent;
        assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, pmu_fbq::TIMEOUT.0);
        let posts = io.posts.len();
        reset_logs();
        if later {
            for _ in 0..3 {
                clock::NS.set(clock::NS.get() + 1_000_000_000);
                assert_eq!(pmu_power_read(&mut io), None);
            }
            // While the PMU runs, the held-back tries change nothing: each tick may ask.
            assert!(state.power_pacing.borrow().due(clock::NS.get()));
            assert!(state.status_shape.borrow().is_some());
        }
        io.registers.cpuctl.set(0x10);
        assert_eq!(pmu_power_read(&mut io), None);
        assert!(state.transport.borrow().is_falcon_halted(), "later: {later}");
        assert!(state.status_shape.borrow().is_none());
        assert_eq!(io.posts.len(), posts);
        // One line in a series, from its first read.
        let first = (8, pmu_fbq::STATE_IN_USE.0, if later { 0 } else { 0x10 }, 0);
        POWER_LOGS.with(|logs| {
            assert_eq!(logs.borrow().iter().filter(|log| log.0 == 8).collect::<Vec<_>>(), [&first]);
        });
    }
}

#[test]
fn power_input_limits_use_the_rows_of_the_same_copy_out() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    let limit = |channel, limit_mw| gv100_pmu_tables::PwrInputLimit { channel, limit_mw };
    // Channel 0, 3 and 6: the total, input 0 and inputs 1 and 2. 5 is only a part of 6.
    let mut read = |mask, limits, rows: &[(u8, u32)], fails| {
        reset_logs();
        *state.status_shape.borrow_mut() = Some((mask, 1));
        *state.input_limits.borrow_mut() = limits;
        *state.input_limit_logged.borrow_mut() = false;
        io.copy_out_power = rows.to_vec();
        io.copy_out_read_fails = fails;
        let posts = io.posts.len();
        let total = pmu_power_read(&mut io);
        assert_eq!(io.posts.len(), posts + 1);
        // Twice: one line in a session.
        let limited = total.map(|total| {
            let first = pmu_check_input_limits(&mut io, 250_000, total);
            assert_eq!(pmu_check_input_limits(&mut io, 250_000, total), first);
            first
        });
        assert_eq!(io.posts.len(), posts + 1);
        (limited, POWER_LOGS.with(|logs| logs.borrow().clone()))
    };
    let quadro = [limit(3, 66_000), limit(6, 175_000), limit(0, 0), limit(0, 0)];
    let rows = [(0, 250_000), (3, 50_000), (5, 131_000), (6, 200_000)];
    // 175 W is 7/8 of 200 W, and 40 W is 4/5 of 50 W.
    assert_eq!(read(0x83ff, quadro, &rows, None), (Some(218_750), vec![(23, 6, 200_000, 250_000)]));
    let low = [limit(3, 40_000), quadro[1], limit(0, 0), limit(0, 0)];
    assert_eq!(read(0x83ff, low, &rows, None), (Some(200_000), vec![(23, 3, 50_000, 250_000)]));
    // No limits, at the limit, inputs that take no power, and inputs that the PMU was not asked for.
    let at_limit = [(0, 241_000), (3, 66_000), (6, 175_000)];
    for (mask, limits, rows, fails) in [
        (0x83ff, Default::default(), &rows[..], None),
        (0x83ff, quadro, &at_limit[..], None),
        (0x83ff, quadro, &[(0, 250_000), (3, 0), (6, 0)], None),
        (0x83b7, quadro, &rows[..], None),
        (0x83bf, quadro, &rows[..], Some(6)),
    ] {
        assert_eq!(read(mask, limits, rows, fails), (Some(rows[0].1), vec![]));
    }
    // A row that cannot be read leaves no reading at all, and the log has the status of that.
    for fails in [0, 3, 6] {
        assert_eq!(read(0x83ff, quadro, &rows, Some(fails)), (None, vec![(8, 0xffff, 0, 0)]));
        // The next full reply is a reading again.
        clock::NS.set(clock::NS.get() + 1_000_000_000);
        assert_eq!(read(0x83ff, quadro, &rows, None).0, Some(218_750));
    }
}

#[test]
fn answered_fw_errors_and_pre_publication_failures_do_not_hold_surface() {
    for mode in [
        Mode::Fw(4),
        Mode::Fw(0x13),
        Mode::Fw(1),
        Mode::Reject,
        Mode::Copy,
        Mode::Ack,
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.mode = mode;
        let (st, rail) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_ne!(st, 0, "mode {mode:?}");
        assert!(rail.is_none(), "mode {mode:?}");
        assert!(!io.held(), "mode {mode:?} must not hold surface");

        io.rail_writes.clear();
        io.mode = Mode::AutoReply;
        let (st_ok, rail_ok) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_ok, 0, "mode {mode:?}");
        assert!(rail_ok.is_some(), "mode {mode:?}");
        assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    }
}

const RAIL_SET: FixedSurface = FixedSurface::VoltRailSet;
const RAIL_SET_TIMEOUTS: [(usize, u32); 2] = [(1, 0x6500), (2, 0x0400_6500)];

fn with_rail_set_mode(ordinal: usize, mode: Mode, test: impl FnOnce(&mut PmuIo<'_, '_>)) {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.rail_set_mode = Some((ordinal, mode));
    test(&mut io);
}

fn assert_without_bar2_or_posts<T: std::fmt::Debug + PartialEq>(
    io: &mut PmuIo<'_, '_>,
    call: impl FnOnce(&mut PmuIo<'_, '_>) -> T,
    expected: T,
    passes: usize,
) {
    let before = (io.bar2_bytes_written, io.posts.len(), io.interrupt_passes);
    let result = call(io);
    assert_eq!(io.bar2_bytes_written, before.0, "BAR2 writes on refusal");
    assert_eq!(io.posts.len(), before.1);
    assert_eq!(io.interrupt_passes - before.2, passes, "interrupt passes");
    assert_eq!(result, expected);
}

#[test]
fn silent_rail_sets_refuse_before_staging_until_exact_late_reply() {
    for (ordinal, diag) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Silent, |io| {
            assert_eq!(runtime_pmu_volt_load(io, None), (0x65, diag));
            assert_eq!(io.posts.len(), 3 + ordinal);
            assert_eq!(io.rail_set_posts.len(), ordinal);
            let owner = io.rail_set_posts[ordinal - 1];
            assert!(io.surface_held(RAIL_SET), "SET {ordinal}");
            let retry = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, Some(725_000));

            assert_without_bar2_or_posts(io, retry, (0x63, 0x6300), 1);
            assert_without_bar2_or_posts(
                io,
                |io| runtime_pmu_volt_restore_to(io, 800_000, 725_000, false),
                Err(800_000),
                1,
            );

            // STATUS is independent, including retirement of its own silent request.
            let (command_before, rail_before) =
                (io.command_bytes_written, io.rail_set_bytes_written);
            let (st, status) = runtime_pmu_volt_rail_status(io, 0);
            assert_eq!(st, 0);
            assert_eq!(
                status.map(|r| (r.cur_uv, r.max_limit_uv)),
                Some((800_000, 875_000))
            );
            assert_eq!(
                io.command_bytes_written - command_before,
                COMMAND_ELEMENT as usize
            );
            assert_eq!(io.rail_set_bytes_written, rail_before);
            assert!(io.surface_held(RAIL_SET));
            io.mode = Mode::Silent;
            assert_eq!(runtime_pmu_volt_rail_status(io, 0).0, 0x65);
            assert!(io.held());
            let foreign = io.posts.last().unwrap().seq;
            assert_ne!(foreign, owner);
            io.mode = Mode::AutoReply;
            io.enqueue_reply(foreign);
            assert_without_bar2_or_posts(io, retry, (0x63, 0x6300), 1);
            assert!(!io.held());
            assert!(io.surface_held(RAIL_SET));

            let mut corrupt = io.reply_frame(owner);
            corrupt[0xe] ^= 0xff;
            io.enqueue_raw(&corrupt);
            assert_without_bar2_or_posts(io, retry, (0xc0, 0xc000), 1);
            assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
            assert!(io.surface_held(RAIL_SET));

            // A queued matching reply makes validation order observable.
            io.enqueue_reply(owner);
            let valid_pwm = io.registers.pwm0.replace(0);
            assert_without_bar2_or_posts(io, retry, (0x80, 0x80), 0);
            assert!(io.surface_held(RAIL_SET));
            io.registers.pwm0.set(valid_pwm);

            let posts_before = io.posts.len();
            assert_eq!(retry(io), (0, 0));
            assert_eq!(io.posts.len() - posts_before, 5, "no THERM group twice");
            assert_eq!(io.rail_set_posts.len(), ordinal + 2);
            assert!(io.rail_set_bytes_written > rail_before);
            assert!(!io.surface_held(RAIL_SET));
        });
    }
}

#[test]
fn completed_rail_set_timeout_status_allows_retry_with_status_surface_held() {
    for (ordinal, diag) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Fw(4), |io| {
            io.mode = Mode::Silent;
            assert_eq!(runtime_pmu_volt_rail_status(io, 0).0, 0x65);
            assert!(io.held());
            io.mode = Mode::AutoReply;

            assert_eq!(runtime_pmu_volt_load(io, None), (0x65, diag));
            assert_eq!(io.rail_set_posts.len(), ordinal);
            assert!(!io.surface_held(RAIL_SET));
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0));
            assert_eq!(io.rail_set_posts.len(), ordinal + 2);
            assert!(io.held());
        });
    }
}

#[test]
fn pmgr_timeout_does_not_retire_voltage_status() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state
        .power_req_buf
        .borrow_mut()
        .resize(gv100_pmu_tables::REQUEST_MAX, 0);
    *state.budget.borrow_mut() = Some(level_guard::Budget::lasting(0, u64::MAX));

    io.mode = Mode::Silent;
    assert_eq!(
        runtime_pmu_volt_rail_status(&mut io, 0).0,
        pmu_fbq::TIMEOUT.0
    );
    assert!(io.held());
    let voltage_seq = io.posts[0].seq;

    // The PMU would answer the power poll of the start-up, but the voltage request can still act: nothing is sent.
    let sets = gv100_pmu_tables::GROUPS.len() as u32;
    *state.input_limits.borrow_mut() = [gv100_pmu_tables::PwrInputLimit { channel: 0, limit_mw: 66_000 }; 4];
    state.power_pacing.borrow_mut().ask();
    *state.status_shape.borrow_mut() = None;
    io.mode = Mode::AutoReply;
    io.auto_replied = 1;
    let written = io.bar2_bytes_written;
    runtime_pmu_power_poll_status(&mut io, 1, 1, sets);
    assert_eq!(*state.status_shape.borrow(), Some((1, 1)));
    assert_eq!((io.posts.len(), io.bar2_bytes_written), (1, written));
    assert_eq!(*state.budget.borrow(), Some(level_guard::Budget::lasting(0, u64::MAX)));
    // That is a failed reading: the inputs are not watched, so the tick has the floor.
    assert!(pmu_inputs_unwatched(&mut io));
    let in_use = (8, pmu_fbq::STATE_IN_USE.0, 0, 0);
    POWER_LOGS.with(|logs| assert_eq!(logs.borrow()[1..], [in_use, (7, sets, 0, 0)]));

    // Not through `pmu_power_read`, which waits for the voltage reply too.
    io.mode = Mode::Silent;
    let sent = pmu_send_built(&mut io, gv100_pmu_tables::COPY_OUT_CMD);
    assert_eq!(sent.0, pmu_fbq::TIMEOUT.0);
    assert_eq!(io.posts.len(), 2);
    let copy_out = [
        0x18,
        pmu_volt::FUNC_BOARDOBJ_GRP_CMD,
        gv100_pmu_tables::COPY_OUT.class,
        1,
    ];
    for post in &io.posts[1..] {
        assert_eq!(post.command, copy_out, "PMGR sequence {}", post.seq);
    }
    let pmgr_seq = io.posts[1].seq;
    assert_ne!(pmgr_seq, voltage_seq);

    // The next try is due 1 s after the start-up. It sends nothing either, and the log has one line.
    io.mode = Mode::AutoReply;
    io.auto_replied = 2;
    let due = clock::NS.get() + 1_000_000_000;
    clock::NS.set(due);
    assert_eq!(pmu_power_read(&mut io), None);
    assert_eq!(io.posts.len(), 2);
    assert!(!state.transport.borrow().has_failed());
    POWER_LOGS.with(|logs| {
        assert_eq!(logs.borrow().iter().filter(|entry| entry.0 == 8).collect::<Vec<_>>(), [&in_use]);
    });

    io.rail_writes.clear();
    for status in [pmu_fbq::STATE_IN_USE.0, 0x80 | pmu_fbq::NOT_SUPPORTED.0] {
        io.enqueue_reply(pmgr_seq);
        assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, status);
        assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
        assert!(io.held());
    }
    assert_eq!(io.status_bytes_written(), 0);
    assert_eq!(io.posts.len(), 2);
    assert_eq!(pmu_power_read(&mut io), None);

    // The first due tick after the voltage reply reads again.
    io.enqueue_reply(voltage_seq);
    assert_eq!(pmu_power_read(&mut io), Some(0));
    assert_eq!(io.posts.len(), 3);
    assert!(!io.held() && !pmu_inputs_unwatched(&mut io));
    assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, 0);
}

#[test]
fn vid_pair_reads_both_words_in_order_on_error() {
    let mut regs = Reg {
        fail_read: Some(VID0_PWM_0),
        ..Reg::default()
    };
    assert_eq!(read_vid0_pwm_pair(&mut regs), (u32::MAX, 0x43));
    assert_eq!(regs.pwm_reads, [VID0_PWM_0, VID0_PWM_1]);
}

#[test]
fn voltage_load_validates_pwm_before_service_and_after_retirement() {
    let load = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, None);
    for live in [false, true] {
        for duty in [0, 160] {
            with_rail_set_mode(1, Mode::Silent, |io| {
                if live {
                    io.mode = Mode::Silent;
                    let mut rpc = [0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE];
                    pmu_volt::init_volt_set_voltage_rpc(
                        &mut rpc,
                        pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ,
                        0,
                        825_000,
                    );
                    let tr = &mut *io.state.transport.borrow_mut();
                    assert_eq!(tr.execute(io, &mut rpc), Ok(pmu_fbq::TIMEOUT));
                    assert!(tr.has_unretired_voltage_set());
                } else {
                    assert_eq!(load(io), (0x65, 0x6500));
                    assert!(io.surface_held(RAIL_SET));
                }
                io.rail_set_mode = None;
                io.mode = Mode::AutoReply;
                assert_without_bar2_or_posts(io, load, (0x63, 0x6300), 1);
                io.enqueue_reply(io.posts.last().unwrap().seq);

                // This reply must remain queued across all entry paths until PWM is valid.
                let tail = io.regs[&MSGQ_TAIL];
                io.registers.pwm0.set(0);
                assert_without_bar2_or_posts(io, load, (0x80, 0x80), 0);
                assert_without_bar2_or_posts(
                    io,
                    |io| runtime_pmu_volt_init_and_scale(io, 825_000).loaded,
                    false,
                    0,
                );
                assert_eq!(scale_logs().last().unwrap().0, 0x80);
                assert_without_bar2_or_posts(
                    io,
                    |io| runtime_pmu_volt_restore_to(io, 825_000, 750_000, false),
                    Err(825_000),
                    0,
                );
                assert_eq!(io.regs[&MSGQ_TAIL], tail);
                assert_ne!(io.regs[&MSGQ_HEAD], tail);

                io.registers.pwm0.set(160);
                io.registers.pwm_reads.clear();
                io.pwm_on_message = Some((320, duty));
                if duty == 0 {
                    assert_without_bar2_or_posts(io, load, (0x80, 0x80), 1);
                } else {
                    let before = (io.posts.len(), io.interrupt_passes);
                    assert_eq!(load(io), (0, 0));
                    // The load that got no answer had sent the two THERM groups.
                    let posts = if live { 7 } else { 5 };
                    assert_eq!(io.posts.len() - before.0, posts);
                    assert_eq!(io.interrupt_passes - before.1, posts + 1);
                    // Firmware payload fields for VOLT_DEVICE_PWM.rawPeriod and VOLT_RAIL.bootVoltageuV.
                    let device =
                        pmu_volt::SS_OFF_VOLT_DEVICE_SET as usize + pmu_volt::VOLT_DEVICE_HDR_BYTES;
                    let rail =
                        pmu_volt::SS_OFF_VOLT_RAIL_SET as usize + pmu_volt::VOLT_RAIL_HDR_BYTES;
                    assert_eq!(nv_rs_core::le::idx::u32(&io.surface, device + 0x1c), 320);
                    assert_eq!(nv_rs_core::le::idx::u32(&io.surface, rail + 0x38), 800_000);
                }
                assert_eq!(
                    io.registers.pwm_reads,
                    [VID0_PWM_0, VID0_PWM_1, VID0_PWM_0, VID0_PWM_1],
                );
                assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
                assert!(!io
                    .state
                    .transport
                    .borrow()
                    .has_unretired_voltage_mutation_or_rail_set());

                if duty != 0 {
                    io.registers.pwm_reads.clear();
                    let passes = io.interrupt_passes;
                    assert_eq!(load(io), (0, 0));
                    assert_eq!(io.interrupt_passes - passes, 5);
                    assert_eq!(io.registers.pwm_reads, [VID0_PWM_0, VID0_PWM_1]);
                }
            });
        }
    }
}

#[test]
fn startup_and_restore_preserve_rollback_after_published_error() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.set_fault = Some((850_000, SetFault::Ack(pmu_fbq::INVALID_STATE)));

    let startup = runtime_pmu_volt_init_and_scale(&mut io, 850_000);
    assert!(startup.loaded);
    assert!(!startup.raised);
    assert_eq!(startup.verified_uv, None);
    assert!(startup.volt_ambig_or_changed);
    assert_eq!(startup.rollback_uv, 850_000);

    let original_target = startup.orig_uv;
    io.set_fault = Some((original_target, SetFault::Ack(pmu_fbq::INVALID_STATE)));
    assert_eq!(original_target, 800_000);
    assert_eq!(
        runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, original_target, true),
        Err(850_000)
    );
    assert_eq!(io.set_rpcs, [825_000, 850_000, 825_000, original_target]);

    // The fault left the final request ambiguous. Retry from the last settled step.
    io.set_synced_uv(825_000);
    io.set_fault = None;
    assert_eq!(
        runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, original_target, true),
        Ok(())
    );
    assert_eq!(
        io.set_rpcs,
        [825_000, 850_000, 825_000, original_target, original_target]
    );
}

#[test]
fn strict_get_rejects_irregular_full_copy() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    assert_eq!(
        runtime_pmu_volt_get_live_uv_status(&mut io, 0),
        (0, Some(800_000))
    );
    io.irregular_voltage_get = true;
    assert_eq!(
        runtime_pmu_volt_get_live_uv_status(&mut io, 0),
        (pmu_fbq::INVALID_STATE.0, None)
    );
    assert_eq!(io.voltage_gets, 2);
}

#[test]
fn startup_requires_clean_set_replies_and_retains_only_published_debt() {
    for (fault, expected_upper, expected_posts) in [
        (SetFault::Reject, 825_000, &[825_000][..]),
        (SetFault::Short, 850_000, &[825_000, 850_000][..]),
        (SetFault::Irregular, 850_000, &[825_000, 850_000][..]),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.sync_pwm = true;
        io.set_synced_uv(800_000);
        io.set_fault = Some((850_000, fault));

        // A mistaken success would post a third SET even though the fixture's PWM stays flat.
        let startup = runtime_pmu_volt_init_and_scale(&mut io, 875_000);
        assert_eq!(scale_logs().last().unwrap().2, 0x40, "{fault:?}");
        assert!(startup.loaded, "{fault:?}");
        assert!(!startup.raised, "{fault:?}");
        assert!(startup.volt_ambig_or_changed, "{fault:?}");
        assert_eq!(startup.orig_uv, 800_000, "{fault:?}");
        assert_eq!(startup.rollback_uv, expected_upper, "{fault:?}");
        // Also with `Reject`: the PMU acknowledged 825,000 uV, but nothing measured it.
        assert_eq!(startup.verified_uv, None, "{fault:?}");
        assert_eq!(io.set_rpcs, expected_posts, "{fault:?}");
        assert_eq!(io.voltage_gets, 1, "{fault:?}");
    }
}

#[test]
fn a_therm_group_that_cannot_be_staged_ends_the_fan_start() {
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        pmu_fan_session_open(io).unwrap();
        // The surface ends inside the area of the device group, so its staging write fails.
        io.surface.truncate(pmu_volt::SS_OFF_THERM_DEVICE_SET as usize + 4);
        assert_eq!(pmu_fan_start_commands(io, 0), (3, 0x86));
        assert!(io.posts.is_empty() && !*io.state.therm_loaded.borrow());
    });
}

#[test]
fn a_stopped_pmu_gives_0xc0_for_the_first_step_that_is_not_sent() {
    for (therm_loaded, step) in [(false, 3), (true, 4)] {
        with_fan_image(Some(PmuVbios::with_fan()), |io| {
            pmu_fan_session_open(io).unwrap();
            io.state.therm_loaded.replace(therm_loaded);
            io.state.transport.borrow_mut().mark_falcon_halted();
            assert_eq!(pmu_fan_start_commands(io, 0), (step, 0xc0));
            assert!(io.posts.is_empty());
        });
    }
}

#[test]
fn loaded_restore_holds_its_target_until_live_set_retires() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.set_fault = Some((825_000, SetFault::Silent));

    let startup = runtime_pmu_volt_init_and_scale(&mut io, 825_000);
    assert!(startup.loaded);
    assert_eq!(startup.orig_uv, 800_000);
    assert_eq!(startup.rollback_uv, 825_000);
    assert_eq!(io.set_rpcs, [825_000]);
    assert!(state.transport.borrow().has_unretired_voltage_set());

    let restore = |io: &mut PmuIo<'_, '_>| {
        runtime_pmu_volt_restore_to(io, startup.rollback_uv, startup.orig_uv, true)
    };
    assert_without_bar2_or_posts(&mut io, restore, Err(825_000), 1);
    let late = io.posts.last().unwrap().seq;
    // The unanswered SET did raise the rail, so the restore has to lower it.
    io.set_synced_uv(825_000);
    io.enqueue_reply(late);
    assert_eq!(restore(&mut io), Ok(()));
    assert!(!state.transport.borrow().has_unretired_voltage_set());
    assert_eq!((io.set_rpcs.as_slice(), io.live_uv), ([825_000, 800_000].as_slice(), 800_000));
    // At its target, it has nothing left to send.
    assert_eq!(restore(&mut io), Ok(()));
    assert_eq!(io.set_rpcs.len(), 2);
}
fn runtime_case(uv: u32, run: impl FnOnce(&mut PmuIo<'_, '_>)) {
    let state = State::default();
    // The runtime starts after the PMU's INIT message. Before it, a tick takes no messages.
    state.kernel_state.replace(irq::STATE_INIT_DONE);
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started_with_command_bytes(&state, &rpc, 0x0600);
    reset_logs();
    clock::NS.set(0);
    io.sync_pwm = true;
    io.set_synced_uv(uv);
    run(&mut io);
}

const S: u64 = 1_000_000_000;

/// The start with this boot rail, which 1290 MHz needs raised to 750 mV, as `run_runtime_engines` makes it.
fn start_up(io: &mut PmuIo<'_, '_>) -> (RuntimeP0State, bool, Option<u32>) {
    start_up_to(io, 750_000)
}

fn start_up_to(io: &mut PmuIo<'_, '_>, target_uv: u32) -> (RuntimeP0State, bool, Option<u32>) {
    let mut st = RuntimeP0State {
        baseline: Some(SavedP0State {
            vid_pwm0: io.registers.pwm0.get(),
            vid_pwm1: io.registers.pwm1.get(),
            ldiv0: 0x8710_0404,
            ldiv1: 0x8710_0404,
            orig_ndiv: [74; 4],
            max_gpc_ndiv: 0,
            cur_gpc_ndiv: 0,
            cur_vid_duty: 0,
            tier: ThermalTier::Full,
            fabric_pending: false,
        }),
        touched: false,
        boost_dirty: false,
        pending_pmu_volt: io.registers.retained_gv100_pmu_volt(),
        pmu_volt_loaded: false,
        start_volt_missed: false,
        start_volt_tries: 0,
        start_volt_pacing: pmu_volt::VoltAskPacing::new(),
        restore: None,
        clamp_notice: P0GpcClampNotice::new(),
    };
    let (raised, live) = runtime_startup_pmu_volt_and_pmgr(io, target_uv, true, &mut st, &mut Ok(()));
    // Without a voltage to raise to, the start asks nothing of the PMU's voltage unit.
    assert_eq!(st.pmu_volt_loaded, target_uv != 0);
    (st, raised, live)
}

/// What the 1 Hz tick asks for at `now_ns`: 1290 MHz. Returns also the number of commands sent.
fn retry_at(io: &mut PmuIo<'_, '_>, now_ns: u64, st: &mut RuntimeP0State, live: &mut Option<u32>) -> (bool, usize) {
    let (state, posts) = (io.state, io.posts.len());
    clock::NS.set(now_ns);
    let of_tick = st.tick_budget();
    set_parts_budget(state, of_tick);
    let raised = retry_startup_volt(io, state, (650_000 << 32) | 1_050_000, 172, st, live);
    assert_eq!(state.budget.take(), of_tick);
    (raised, io.posts.len() - posts)
}

/// The boot rail is 693.75 mV, but the PMU refuses a SET of the start or does not answer it.
#[test]
fn a_rail_that_the_start_did_not_raise_is_raised_later() {
    for (silent, recovers) in [(false, true), (true, true), (false, false)] {
        runtime_case(693_750, |io| {
            if silent {
                io.set_fault = Some((743_750, SetFault::Silent));
            } else {
                io.fw_on_func = Some((pmu_volt::FUNC_VOLT_SET_VOLTAGE, 1));
                io.set_lands = Some((693_750, 160));
            }
            let (mut st, raised, mut live) = start_up(io);
            assert!(!raised);
            // The fault stays, and the 1 Hz tick asks for 70 s.
            let ask = |io: &mut PmuIo<'_, '_>, st: &mut _, live: &mut _, seconds: std::ops::Range<u64>| {
                let mut tries = Vec::new();
                for second in seconds {
                    let (raised, posts) = retry_at(io, second * S, st, live);
                    assert!(!raised, "{silent} {second}");
                    if posts != 0 {
                        tries.push(second);
                    }
                }
                tries
            };
            let tries = ask(io, &mut st, &mut live, 0..70);
            if silent {
                // The lost SET may still act, so nothing is sent before its late reply.
                assert!(tries.is_empty());
                io.set_fault = None;
                io.set_synced_uv(743_750);
                io.enqueue_reply(io.posts.last().unwrap().seq);
            } else {
                assert_eq!(tries, [0, 1, 3, 7, 15, 31, 63]);
            }
            if !recovers {
                // The eighth try is the last one, also if the PMU would answer again.
                assert_eq!(ask(io, &mut st, &mut live, 70..200), [95]);
                (io.fw_on_func, io.set_lands) = (None, None);
                assert!(ask(io, &mut st, &mut live, 200..400).is_empty());
                return;
            }
            (io.fw_on_func, io.set_lands) = (None, None);
            assert!(retry_at(io, 100 * S, &mut st, &mut live).0, "{silent}");
            assert_eq!((io.live_uv, live), (750_000, Some(750_000)), "{silent}");
            // The unload goes back to the boot voltage.
            assert_eq!(st.pending_pmu_volt.unwrap().target_uv, 693_750, "{silent}");
        });
    }
}

#[test]
fn a_start_that_sent_no_raise_or_raised_the_rail_is_not_tried_again() {
    // A record of an earlier open, and the first reading of this start fails its check: nothing was sent.
    runtime_case(693_750, |io| {
        let inherited = gpu::PendingPmuVoltRestore { cur_uv: 750_000, target_uv: 693_750 };
        io.registers.retained_volt.push(inherited);
        io.pwm_pending_on_get = Some(1);
        let (mut st, raised, mut live) = start_up(io);
        assert_eq!((raised, live, io.voltage_gets), (false, None, 1));
        // The reading works again, but this start has no raise to repeat. The record stays for the unload.
        io.pwm_pending_on_get = None;
        io.set_synced_uv(693_750);
        for second in 0..70 {
            assert_eq!(retry_at(io, second * S, &mut st, &mut live), (false, 0));
        }
        assert!(io.set_rpcs.is_empty());
        assert_eq!(st.pending_pmu_volt, Some(inherited));
        assert_eq!(io.registers.retained_volt, [inherited]);
    });
    runtime_case(693_750, |io| {
        let (st, raised, live) = start_up(io);
        assert_eq!((raised, live, st.start_volt_tries), (true, Some(750_000), 0));
    });
}

#[test]
fn a_late_raise_counts_only_if_the_rail_is_measured_high_enough() {
    // The PMU acknowledges each SET, but the rail ends at 718.75 mV: enough for the nominal PWM check, not for 1290 MHz.
    runtime_case(693_750, |io| {
        io.set_lands = Some((718_750, 160));
        let (mut st, raised, mut live) = start_up(io);
        assert_eq!((raised, live), (false, Some(718_750)));
        let (raised, posts) = retry_at(io, 0, &mut st, &mut live);
        assert!(!raised && posts != 0);
        assert_eq!(live, Some(718_750));
        // Nor does a voltage from before the call count.
        live = Some(750_000);
        assert!(!retry_at(io, 2 * S, &mut st, &mut live).0);
        assert_eq!(live, Some(718_750));
        // The acknowledgment is there, the reading after it is not.
        io.set_lands = None;
        io.runtime_get_reply = Some((io.voltage_gets + 2, Err(NvStatus::OK)));
        assert!(!retry_at(io, 5 * S, &mut st, &mut live).0);
        assert_eq!((io.live_uv, live), (750_000, None));
        // The rail is there. Its measurement alone is enough.
        let sets = io.set_rpcs.len();
        assert!(retry_at(io, 10 * S, &mut st, &mut live).0);
        assert_eq!((io.set_rpcs.len(), live), (sets, Some(750_000)));
    });
}

#[test]
fn a_late_raise_never_holds_the_runtime_thread_for_long() {
    let failed_start = |io: &mut PmuIo<'_, '_>| {
        io.fw_on_func = Some((pmu_volt::FUNC_VOLT_SET_VOLTAGE, 1));
        io.set_lands = Some((668_750, 160));
        let (st, raised, live) = start_up(io);
        assert!(!raised);
        (io.fw_on_func, io.set_lands) = (None, None);
        (st, live)
    };
    // The PMU takes this long for each answer, or for ever. At 999.5 ms the last answer comes just in time, and the
    // 2 ms in which the rail settles come after it.
    let mut longest = 0;
    for reply_us in [1_000, 500_000, 999_500, 1_000_000, 1_500_000, 3_900_000, u64::from(u32::MAX)] {
        runtime_case(668_750, |io| {
            let (mut st, mut live) = failed_start(io);
            io.reply_ns = Some(reply_us * 1000);
            for second in (0..200).step_by(5) {
                let _ = retry_at(io, second * S, &mut st, &mut live);
                longest = longest.max(clock::NS.get() - second * S);
            }
        });
    }
    assert_eq!(longest, 4_002_000_000);
    // At 1 s the answer to the second of four SETs comes 2 ms too late, because the rail settles for 2 ms after the
    // first. Nothing more is sent before that answer.
    runtime_case(668_750, |io| {
        let (mut st, mut live) = failed_start(io);
        io.set_rpcs.clear();
        io.reply_ns = Some(S);
        assert!(!retry_at(io, 0, &mut st, &mut live).0);
        assert_eq!((io.set_rpcs.as_slice(), live), ([693_750, 718_750].as_slice(), None));
        assert_eq!(clock::NS.get(), 4 * S);
        assert!(io.state.transport.borrow().has_unretired_voltage_set());
        // If the GPU closes now, the unload finds the voltage that was sent in the record and lowers the rail.
        let record = st.pending_pmu_volt.unwrap();
        assert_eq!((record.cur_uv, record.target_uv), (718_750, 668_750));
        assert_eq!(io.registers.retained_gv100_pmu_volt(), Some(record));
        assert_eq!(retry_at(io, 6 * S, &mut st, &mut live), (false, 0));
        // With the late answer the next try goes on from the voltage that it measures.
        io.set_synced_uv(718_750);
        io.enqueue_reply(io.posts.last().unwrap().seq);
        assert!(!retry_at(io, 10 * S, &mut st, &mut live).0);
        assert_eq!(io.set_rpcs, [693_750, 718_750, 743_750, 750_000]);
        assert!(io.state.transport.borrow().has_unretired_voltage_set());
        io.set_synced_uv(750_000);
        io.enqueue_reply(io.posts.last().unwrap().seq);
        assert!(retry_at(io, 20 * S, &mut st, &mut live).0);
        assert_eq!((io.set_rpcs.len(), live), (4, Some(750_000)));
        io.reply_ns = None;
        let record = st.pending_pmu_volt.unwrap();
        assert_eq!(runtime_pmu_volt_restore_to(io, record.cur_uv, record.target_uv, true), Ok(()));
        assert_eq!(io.live_uv, 668_750);
    });
}

/// The state that `run_runtime_engines` keeps between its ticks.
struct Runtime {
    p0_state: RuntimeP0State,
    tick_aux: TickAux,
    volt_raised: bool,
    boot_volt_cap: u16,
}

/// A start that asks for 1290 MHz and `target_uv`, up to its first tick.
fn started(io: &mut PmuIo<'_, '_>, target_uv: u32) -> Runtime {
    ASKED.set(DEFAULTS);
    io.registers.set_boot_clocks();
    io.state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    let (pwm0, pwm1) = read_vid0_pwm_pair(&mut io.registers);
    let boot_volt_cap = gv100_p0_boost::boot_volt_max_gpc_ndiv_for_pwm(pwm0, pwm1);
    let (mut p0_state, volt_raised, live_volt_uv) = start_up_to(io, target_uv);
    let ndiv = 172;
    let start_ndiv = startup_gpc_within_power_cap(io, false, ndiv);
    let supported = rail_supports_ndiv(volt_raised, live_volt_uv, start_ndiv);
    let regs = &mut io.registers;
    let step = runtime_startup_p0_boost(regs, start_ndiv, supported, boot_volt_cap, &mut p0_state, &mut None);
    let tick_aux = TickAux {
        slow_tick_div: 0,
        wake_pending: false,
        wake_fallback_cap: u16::MAX,
        pending_idle_volt_ndiv: 0,
        last_target_gpc: step.applied,
        last_req_gpc: ndiv,
        pending_idle_volt_uv: 0,
        live_mclk_khz: 0,
        last_activity_epoch: 0,
        last_clock_lock_epoch: 0,
        last_hw_util: None,
        saved_idle_pcie_gen: None,
        idle_gov: pmu_pmgr::IdlePstateGovernor::new(),
        power_cap_gov: nv_rs_core::gpu::thermal_power::PowerCapGovernor::new(300_000, 74, step.applied),
        live_volt_uv,
        applied_gpc_ndiv: step.applied,
        pending_volt_drop_uv: None,
    };
    Runtime { p0_state, tick_aux, volt_raised, boot_volt_cap }
}

/// One tick, 200 ms after the last one. Returns how long it takes.
fn tick_once(io: &mut PmuIo<'_, '_>, run: &mut Runtime) -> u64 {
    let start = clock::NS.get() + S / 5;
    clock::NS.set(start);
    tick(io, run);
    assert_eq!(*io.state.budget.borrow(), None);
    clock::NS.get() - start
}

fn seconds(io: &mut PmuIo<'_, '_>, run: &mut Runtime, seconds: u64) {
    for _ in 0..5 * seconds {
        tick_once(io, run);
    }
}

fn unload(io: &mut PmuIo<'_, '_>, run: &Runtime) {
    let RuntimeP0State { restore, baseline, touched, pending_pmu_volt, pmu_volt_loaded, .. } = &run.p0_state;
    let (restore, baseline) = (restore.as_ref(), baseline.as_ref());
    teardown_gv100_p0_and_volt(io, restore, baseline, *touched, pending_pmu_volt.as_ref(), *pmu_volt_loaded);
}

type Writer = (&'static str, fn(&mut PmuIo<'_, '_>, &mut Runtime));

/// Each way in which the driver sets the GPC clock after the start. Each ends with the highest clock that is allowed.
const WRITERS: [Writer; 8] = [
    ("retune in the 1 Hz tick", |io, run| {
        // A boost that failed left the clock low. The retune writes it again.
        io.registers.clocks.insert(GPC_REQUEST, 100 << 4);
        run.p0_state.boost_dirty = true;
        seconds(io, run, 2);
    }),
    ("clock lock", |io, run| {
        for (epoch, max_ndiv) in [(1, 90), (2, 204)] {
            ask(|asked| asked.lock = (GpcClockLock { min_ndiv: max_ndiv, max_ndiv }, epoch));
            seconds(io, run, 2);
        }
    }),
    ("power limit without a reading", |io, run| {
        *io.state.status_shape.borrow_mut() = None;
        for power_limit_mw in [150_000, 300_000] {
            ask(|asked| asked.power_limit_mw = power_limit_mw);
            seconds(io, run, 2);
        }
    }),
    ("power limit with a reading", |io, run| {
        for mw in [400_000, 100_000] {
            io.copy_out_power = vec![(0, mw)];
            seconds(io, run, 10);
        }
    }),
    ("thermal step and its release", |io, run| {
        // The ceiling of the thermal guard is too high.
        for celsius in [82, 50] {
            io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, celsius);
            let st = run.p0_state.restore.as_mut().unwrap();
            (st.max_gpc_ndiv, st.cur_gpc_ndiv) = (204, st.cur_gpc_ndiv.min(100));
            seconds(io, run, 2);
        }
    }),
    ("wake from idle", |io, run| {
        ask(|asked| asked.gpu_pct = 0);
        seconds(io, run, 3);
        assert_eq!(run.tick_aux.idle_gov.mode(), pmu_pmgr::IdlePstateMode::LowPower);
        assert_eq!(io.registers.gpc_ndiv(), 74);
        ask(|asked| (asked.gpu_pct, asked.activity) = (100, asked.activity + 1));
        seconds(io, run, 2);
        assert_eq!(io.registers.gpc_ndiv(), run.boot_volt_cap);
        // A clock lock wakes it too.
        ask(|asked| asked.gpu_pct = 0);
        seconds(io, run, 3);
        ask(|asked| asked.lock = (GpcClockLock { min_ndiv: 204, max_ndiv: 204 }, 1));
        seconds(io, run, 2);
    }),
    ("idle step to a high idle clock", |io, run| {
        // From a lower clock, so that the step has something to write.
        io.registers.clocks.insert(GPC_REQUEST, 100 << 4);
        ask(|asked| (asked.gpu_pct, asked.idle_khz) = (0, 1_290_000));
        seconds(io, run, 3);
        assert_eq!(run.tick_aux.idle_gov.mode(), pmu_pmgr::IdlePstateMode::LowPower);
    }),
    ("PWM fallback of a halted PMU", |io, run| {
        ask(|asked| asked.gpu_pct = 0);
        seconds(io, run, 3);
        io.state.transport.borrow_mut().mark_falcon_halted();
        ask(|asked| (asked.gpu_pct, asked.lock) = (100, (GpcClockLock { min_ndiv: 204, max_ndiv: 204 }, 1)));
        seconds(io, run, 3);
        ask(|asked| (asked.gpu_pct, asked.idle_khz) = (0, 1_290_000));
        seconds(io, run, 3);
    }),
];

/// The PMU acknowledges each SET of the raise, but the rail stays at a voltage in between. The clock stays at the cap
/// of the boot rail in each writer, and goes up only after the rail was measured high enough.
#[test]
fn no_writer_sets_a_clock_that_the_measured_rail_does_not_carry() {
    for (boot_uv, cap, left_uv) in [
        (693_750, 148, 700_000),
        (693_750, 148, 718_750),
        (693_750, 148, 743_750),
        (668_750, 124, 718_750),
    ] {
        for ((writer, act), power_limit_mw) in WRITERS.into_iter().flat_map(|writer| [(writer, 300_000), (writer, 0)]) {
            if power_limit_mw == 0 && writer.starts_with("power limit") {
                continue;
            }
            runtime_case(boot_uv, |io| {
                io.set_lands = Some((left_uv, 160));
                let mut run = started(io, 750_000);
                // Without a power limit its ceiling, which starts at the boot clock, does not hide a missing check.
                ask(|asked| asked.power_limit_mw = power_limit_mw);
                let name = format!("{writer}, boot {boot_uv}, left at {left_uv}, limit {power_limit_mw}");
                assert_eq!((run.boot_volt_cap, run.volt_raised, io.registers.gpc_ndiv()), (cap, false, cap), "{name}");
                seconds(io, &mut run, 1);
                io.registers.gpc_writes.clear();
                act(io, &mut run);
                assert!(!run.volt_raised && io.registers.rail_uv() == left_uv, "{name}");
                let fallback = wake_pwm_fallback_cap(&mut io.registers, run.boot_volt_cap, 0);
                assert_eq!(fallback, Some(cap), "{name}");
                let highest = io.registers.gpc_writes.iter().map(|(ndiv, _)| *ndiv).max();
                assert_eq!((highest, io.registers.gpc_ndiv()), (Some(cap), cap), "{name}");
                if !io.state.transport.borrow().has_failed() {
                    // The PMU does what it acknowledges.
                    io.set_lands = None;
                    ask(|asked| *asked = Asked { lock: (GpcClockLock::UNLOCKED, 9), ..DEFAULTS });
                    io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, 50);
                    io.copy_out_power = vec![(0, 100_000)];
                    seconds(io, &mut run, 70);
                    assert!(run.volt_raised, "{name}");
                    assert_eq!((io.registers.gpc_ndiv(), io.registers.rail_uv()), (172, 750_000), "{name}");
                    for (ndiv, uv) in &io.registers.gpc_writes {
                        assert!(*ndiv <= cap || *uv >= 750_000, "{name}: {ndiv} at {uv}");
                    }
                }
                // The unload writes the boot clocks.
                io.registers.gpc_writes.clear();
                unload(io, &run);
                assert!(io.registers.gpc_writes.iter().all(|(ndiv, _)| *ndiv <= 172), "{name}");
                assert_eq!(io.registers.gpc_ndiv(), 74, "{name}");
            });
        }
    }
}

/// The PMU stops to answer after any number of commands, also between the late raise and the voltage step to idle that
/// it allows. A GR reset that waits for the end of the tick is given up after 5 s.
#[test]
fn all_pmu_waits_of_a_tick_share_one_budget_after_a_missed_raise() {
    let mut longest = (0, 0, 0);
    let mut kept_reading = false;
    for reply_ms in [1, 90, 400] {
        for answered in 0..60 {
            runtime_case(693_750, |io| {
                io.set_lands = Some((718_750, 160));
                let mut run = started(io, 750_000);
                io.set_lands = None;
                io.copy_out_power = vec![(0, 100_000)];
                io.reply_ns = Some(reply_ms * 1_000_000);
                io.silent_after = Some(io.posts.len() + answered);
                // The first tick has the late raise and the step to idle. Then the GPU works and pauses in turns.
                for second in 0..40 {
                    ask(|asked| asked.gpu_pct = if second % 8 < 4 { 0 } else { 100 });
                    for _ in 0..5 {
                        let raised = run.volt_raised;
                        let ns = tick_once(io, &mut run);
                        longest = longest.max((ns, reply_ms, answered));
                        // A tick without time for the power reading does not give it up.
                        let lost = io.state.power_pacing.borrow().has_failed();
                        kept_reading |= !raised && run.volt_raised && ns > 3 * S && !lost;
                    }
                }
            });
        }
    }
    // One PMU wait of 4 s and the settle times of the clocks and the rail.
    assert!((4 * S..4 * S + S / 10).contains(&longest.0), "{longest:?}");
    assert!(kept_reading);
    // After a start that raised the rail nothing changes.
    runtime_case(693_750, |io| {
        let run = started(io, 750_000);
        assert!(run.volt_raised && run.p0_state.tick_budget().is_none());
        assert_eq!(io.registers.gpc_ndiv(), 172);
    });
}

/// In one tick a retry raises the rail and the power reading after it gets no answer before the deadline of the tick.
/// Without input limits the ceiling of the power limit stays, so no voltage drop follows the reading. With them it goes
/// to the floor.
#[test]
fn a_late_raise_and_a_power_reading_without_an_answer_keep_the_power_ceiling() {
    let mut seen = 0;
    for (answered, limits) in (0..40).flat_map(|answered| [(answered, false), (answered, true)]) {
        runtime_case(693_750, |io| {
            // 1425 MHz needs 837.5 mV.
            io.set_lands = Some((718_750, 160));
            let mut run = started(io, 837_500);
            io.set_lands = None;
            if limits {
                watch_an_input(io);
            }
            ask(|asked| (asked.gpc_ndiv, asked.power_limit_mw) = (190, 150_000));
            io.reply_ns = Some(20_000_000);
            io.silent_after = Some(io.posts.len() + answered);
            let posts = io.posts.len();
            let ns = tick_once(io, &mut run);
            assert!(ns < 4 * S + S / 10, "{answered}: {ns}");
            let safe = |io: &PmuIo<'_, '_>| {
                pmu_volt::target_volt_uv_for_ndiv(io.registers.gpc_ndiv()) <= io.registers.rail_uv()
            };
            // Only the cases in which the reading is the first command without an answer.
            if !run.volt_raised || !io.posts.last().is_some_and(is_power_read) || io.posts.len() - posts != answered + 1 {
                return;
            }
            seen += 1;
            assert!(ns >= 4 * S && io.state.status_shape.borrow().is_some() && safe(io));
            assert_eq!(io.state.power_pacing.borrow().is_cut(), !limits);
            if !limits {
                assert_eq!((run.tick_aux.pending_volt_drop_uv, io.registers.rail_uv()), (None, 837_500));
                return;
            }
            // The drop is due, but the unanswered reading was the last command. The clock is down already.
            assert_eq!(run.tick_aux.pending_volt_drop_uv, Some(750_000));
            assert_eq!((io.posts.len() - posts, io.registers.rail_uv()), (answered + 1, 837_500));
            assert_eq!(io.registers.gpc_ndiv(), 74);
            // After a lost reading the voltage requests wait for 1 s too.
            io.silent_after = None;
            tick_once(io, &mut run);
            assert_eq!((run.tick_aux.pending_volt_drop_uv, io.registers.rail_uv()), (Some(750_000), 837_500));
            assert!(safe(io));
            seconds(io, &mut run, 1);
            assert_eq!((run.tick_aux.pending_volt_drop_uv, io.registers.rail_uv()), (None, 750_000));
            assert!(safe(io));
        });
    }
    assert_eq!(seen, 2);
}

/// A Tesla on its boot rail is asked for more than that rail carries, while the power limit holds the clock lower. The
/// request does not lift that limit, the clock goes back to what the rail carries now, and the log says once what holds
/// the request.
#[test]
fn a_request_above_the_boot_rail_does_not_pass_the_power_limit() {
    // The rail at the request, and the clock that it carries.
    for (rail_uv, carried) in [(718_750, 172), (693_750, 148)] {
        runtime_case(718_750, |io| {
            let mut run = started(io, 0);
            assert_eq!((run.volt_raised, run.boot_volt_cap, io.registers.gpc_ndiv()), (false, 172, 172));
            io.copy_out_power = vec![(0, 400_000)];
            while io.registers.gpc_ndiv() >= 148 {
                seconds(io, &mut run, 1);
            }
            let held = io.registers.gpc_ndiv();
            // So close below the limit the cap stays where it is.
            io.copy_out_power = vec![(0, 299_000)];
            io.set_synced_uv(rail_uv);
            io.registers.gpc_writes.clear();
            ask(|asked| asked.gpc_ndiv = 186);
            seconds(io, &mut run, 2);
            assert!(io.registers.gpc_writes.iter().all(|(ndiv, _)| *ndiv <= held), "{:?}", io.registers.gpc_writes);
            assert_eq!((io.registers.gpc_ndiv(), run.tick_aux.last_target_gpc), (held, carried));
            io.copy_out_power = vec![(0, 100_000)];
            seconds(io, &mut run, 20);
            assert_eq!((io.registers.gpc_ndiv(), io.registers.rail_uv()), (carried, rail_uv));
            assert_eq!(CLAMP_LOGS.with(|v| v.borrow().clone()), [(186, carried)]);
        });
    }
}

/// The rail carries the clock that runs.
fn assert_rail_carries_the_clock(io: &PmuIo<'_, '_>, name: &str) {
    let (ndiv, uv) = (io.registers.gpc_ndiv(), io.registers.rail_uv());
    assert!(pmu_volt::target_volt_uv_for_ndiv(ndiv) <= uv, "{name}: {ndiv} at {uv}");
}

/// A request for a lower clock takes the rail down after the clock, to what the new clock needs. If the driver does not
/// know the rail, it measures it first. The lowest clock here is below the limit of the boot rail, so that the power
/// limit does not raise it again.
#[test]
fn the_rail_follows_a_request_for_a_lower_clock() {
    for (known, ndiv, uv) in [true, false]
        .into_iter()
        .flat_map(|known| [(186, 818_750), (172, 750_000), (140, 750_000)].map(|(ndiv, uv)| (known, ndiv, uv)))
    {
        runtime_case(693_750, |io| {
            let name = format!("rail known {known}, request {ndiv}");
            let mut run = started(io, 750_000);
            io.copy_out_power = vec![(0, 100_000)];
            ask(|asked| asked.gpc_ndiv = 192);
            seconds(io, &mut run, 3);
            assert_eq!((io.registers.gpc_ndiv(), io.registers.rail_uv()), (192, 843_750), "{name}");
            if !known {
                run.tick_aux.live_volt_uv = None;
            }
            ask(|asked| asked.gpc_ndiv = ndiv);
            for _ in 0..15 {
                tick_once(io, &mut run);
                assert_rail_carries_the_clock(io, &name);
            }
            assert_eq!((io.registers.gpc_ndiv(), io.registers.rail_uv()), (ndiv, uv), "{name}");
            for (ndiv, uv) in &io.registers.gpc_writes {
                assert!(pmu_volt::target_volt_uv_for_ndiv(*ndiv) <= *uv, "{name}: {ndiv} at {uv}");
            }
        });
    }
}

/// A voltage drop still waits, but the clock is not the one that it was for: the driver has set a higher one, or the
/// register reads a higher one than the driver set. The rail stays up as long as that clock runs.
#[test]
fn a_waiting_voltage_drop_does_not_go_below_the_running_clock() {
    for (asked_ndiv, read_ndiv) in [(192, 192), (172, 192)] {
        runtime_case(693_750, |io| {
            let name = format!("asked {asked_ndiv}, reads {read_ndiv}");
            let mut run = started(io, 750_000);
            io.copy_out_power = vec![(0, 100_000)];
            ask(|asked| asked.gpc_ndiv = asked_ndiv);
            seconds(io, &mut run, 3);
            assert_eq!(io.registers.gpc_ndiv(), asked_ndiv, "{name}");
            let request = io.registers.clocks[&GPC_REQUEST];
            io.registers.clocks.insert(GPC_REQUEST, request & !(0x1ff << 4) | read_ndiv << 4);
            io.set_synced_uv(843_750);
            (run.tick_aux.live_volt_uv, run.tick_aux.pending_volt_drop_uv) = (Some(843_750), Some(750_000));
            for _ in 0..15 {
                tick_once(io, &mut run);
                assert_rail_carries_the_clock(io, &name);
            }
            // Then the clock is the requested one, and the rail has what it needs.
            let needed = pmu_volt::target_volt_uv_for_ndiv(asked_ndiv);
            assert_eq!((io.registers.gpc_ndiv(), io.registers.rail_uv()), (asked_ndiv, needed), "{name}");
        });
    }
}

/// A tick without time for a power reading leaves the ceiling of the power limit where it is.
#[test]
fn a_tick_without_time_for_a_power_reading_keeps_the_power_ceiling() {
    runtime_case(693_750, |io| {
        io.set_lands = Some((693_750, 160));
        let mut run = started(io, 750_000);
        watch_an_input(io);
        // Above the limit: the ceiling goes down.
        io.copy_out_power = vec![(0, 320_000)];
        seconds(io, &mut run, 1);
        let ceiling = run.tick_aux.power_cap_gov.ceiling(300_000);
        assert!(74 < ceiling && ceiling < 148);
        // The next 1 Hz tick asks the PMU for the voltage, which takes the time of the tick.
        run.p0_state.start_volt_tries = 0;
        (run.volt_raised, run.tick_aux.wake_fallback_cap) = (true, 148);
        io.reply_ns = Some(1);
        io.silent_after = Some(io.posts.len());
        assert!(tick_once(io, &mut run) >= 4 * S);
        assert_eq!(run.tick_aux.power_cap_gov.ceiling(300_000), ceiling);
        assert!(io.registers.gpc_ndiv() <= ceiling && !io.state.power_pacing.borrow().has_failed());
        // The next tick has the time, but the voltage request has no answer: no read, and the floor.
        tick_once(io, &mut run);
        assert!(io.state.power_pacing.borrow().has_failed());
        assert_eq!(io.registers.gpc_ndiv(), 74);
    });
}

/// A board with a limit on an input, whose PMU was asked for its power.
fn watch_an_input(io: &PmuIo<'_, '_>) {
    *io.state.input_limits.borrow_mut() = [gv100_pmu_tables::PwrInputLimit { channel: 3, limit_mw: 66_000 }; 4];
    *io.state.status_shape.borrow_mut() = Some((0x9, 1));
    io.state.power_pacing.borrow_mut().ask();
}

/// A voltage request gets no answer. Until the late reply the real tick keeps the clock at the floor.
#[test]
fn a_tick_without_a_power_reading_takes_the_clock_to_the_floor() {
    runtime_case(693_750, |io| {
        let mut run = started(io, 750_000);
        watch_an_input(io);
        io.copy_out_power = vec![(0, 100_000)];
        seconds(io, &mut run, 1);
        assert_eq!(io.registers.gpc_ndiv(), 172);
        // In the first tick, under load. A voltage request is open, so no power read goes out.
        io.mode = Mode::Silent;
        assert_eq!(runtime_pmu_volt_rail_status(io, 0).0, pmu_fbq::TIMEOUT.0);
        io.mode = Mode::AutoReply;
        io.auto_replied = io.posts.len();
        let (late, posts) = (io.posts.last().unwrap().seq, io.posts.len());
        tick_once(io, &mut run);
        assert_eq!((io.registers.gpc_ndiv(), io.posts.len()), (74, posts));
        seconds(io, &mut run, 5);
        assert_eq!((io.registers.gpc_ndiv(), io.posts.len()), (74, posts));
        io.enqueue_reply(late);
        // The total alone, far below the limit, does not lift the floor. With the row of the input it goes, also at 0 mW.
        io.copy_out_read_fails = Some(3);
        seconds(io, &mut run, 5);
        assert!(io.posts.len() > posts);
        assert_eq!(io.registers.gpc_ndiv(), 74);
        io.copy_out_read_fails = None;
        seconds(io, &mut run, 15);
        assert_eq!(io.registers.gpc_ndiv(), 172);

        // While idle after a hot spell. The wake ends the thermal limit in the same tick. The PMU answers, so
        // the wake confirms the rail and only the power cap holds the clock.
        io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, 82);
        seconds(io, &mut run, 2);
        assert!(io.registers.gpc_ndiv() < 172);
        ask(|asked| asked.gpu_pct = 0);
        seconds(io, &mut run, 3);
        assert_eq!(run.tick_aux.idle_gov.mode(), pmu_pmgr::IdlePstateMode::LowPower);
        io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, 50);
        io.copy_out_read_fails = Some(0);
        seconds(io, &mut run, 1);
        io.registers.gpc_writes.clear();
        ask(|asked| (asked.gpu_pct, asked.activity) = (100, asked.activity + 1));
        seconds(io, &mut run, 2);
        assert_eq!(run.tick_aux.idle_gov.mode(), pmu_pmgr::IdlePstateMode::Active);
        // Nor does a target clock of 0 for a while lift the floor, though a cap of 0 means "no limit".
        for ndiv in [0, 172] {
            ask(|asked| asked.gpc_ndiv = ndiv);
            seconds(io, &mut run, 1);
        }
        assert!(io.registers.gpc_writes.iter().all(|(ndiv, _)| *ndiv <= 74), "{:?}", io.registers.gpc_writes);
    });
}

/// Fills the message queue with limit messages, as the PMU does while it holds a power limit.
fn enqueue_limit_messages(io: &mut PmuIo<'_, '_>) {
    for _ in 1..ELEMENTS {
        let number = io.number;
        io.number += 1;
        io.enqueue_raw(&custom_msg(0x13, 24, 20, 0x13, 0, 0, 0, number));
    }
}

/// A tick without a request takes the messages all the same. Otherwise the queue fills up, and the PMU waits for room.
#[test]
fn a_tick_that_asks_nothing_empties_the_message_queue() {
    runtime_case(800_000, |io| {
        let mut run = started(io, 750_000);
        *io.state.status_shape.borrow_mut() = None;
        seconds(io, &mut run, 1);
        let (asked, before) = (io.posts.len(), io.state.events.borrow().total());
        for ticks in 1..=3 {
            enqueue_limit_messages(io);
            assert_eq!(tick_once(io, &mut run), 0);
            assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
            assert_eq!(io.state.events.borrow().total() - before, ticks * (ELEMENTS - 1));
        }
        assert_eq!(io.posts.len(), asked);
        assert!(!io.state.transport.borrow().has_failed());
    });
}

/// The pass that fails on a halted PMU ends the transport in the same tick. A failed pass alone does not.
#[test]
fn a_tick_that_asks_nothing_finds_a_halted_pmu() {
    for (cpuctl, failed) in [(0, false), (0x10, true)] {
        runtime_case(800_000, |io| {
            let mut run = started(io, 750_000);
            *io.state.status_shape.borrow_mut() = None;
            seconds(io, &mut run, 1);
            enqueue_limit_messages(io);
            io.next_ack_error = Some(pmu_fbq::INVALID_STATE);
            io.registers.cpuctl.set(cpuctl);
            tick_once(io, &mut run);
            assert_eq!(io.state.transport.borrow().has_failed(), failed);
            let passes = io.interrupt_passes;
            tick_once(io, &mut run);
            assert_eq!(io.interrupt_passes > passes, !failed);
        });
    }
}

/// On a board with input limits a start without a power reading does not raise the clock (SD-186). The ticks do, once
/// they have one. A board without such limits starts at the full clock, and so does one whose power the CPU reads.
#[test]
fn a_start_without_a_power_reading_stays_at_the_floor() {
    runtime_case(693_750, |io| {
        watch_an_input(io);
        assert_eq!(startup_gpc_within_power_cap(io, true, 172), 172);
        assert_eq!(startup_gpc_within_power_cap(io, false, 40), 40);
        io.copy_out_power = vec![(0, 100_000)];
        io.copy_out_read_fails = Some(0);
        let mut run = started(io, 750_000);
        assert_eq!((io.registers.gpc_ndiv(), run.tick_aux.applied_gpc_ndiv), (74, 74));
        // A start that applied no clock without a reading still caps tick 0 at 74; INA3221 leaves it uncapped.
        let mut g = nv_rs_core::gpu::thermal_power::PowerCapGovernor::new(300_000, 74, 0);
        seed_power_cap_gov(io, true, &mut g, 0);
        assert_eq!(g.ceiling(300_000), u16::MAX);
        seed_power_cap_gov(io, false, &mut g, 0);
        assert_eq!(g.ceiling(300_000), 74);
        (run.tick_aux.power_cap_gov, run.tick_aux.applied_gpc_ndiv, run.tick_aux.last_req_gpc) = (g, 0, 0);
        io.registers.gpc_writes.clear();
        tick_once(io, &mut run);
        assert!(io.registers.gpc_writes.iter().all(|(n, _)| *n <= 74), "{:?}", io.registers.gpc_writes);
        seconds(io, &mut run, 1);
        assert_eq!(io.registers.gpc_ndiv(), 74);
        io.copy_out_read_fails = None;
        seconds(io, &mut run, 10);
        assert_eq!(io.registers.gpc_ndiv(), 172);
    });
    runtime_case(693_750, |io| {
        started(io, 750_000);
        assert_eq!(io.registers.gpc_ndiv(), 172);
    });
    // A PMU that is dead or not ready before the first group still marks understood tables as asked
    // (with no false stage-3 log); tables the driver does not understand leave before asking.
    let mut rom = vec![0u8; 0x400];
    for (at, b) in [
        (8, &[12u8, 6, 1, 0, b'P', 2, 0x70, 0, 0x40, 0][..]), (0x36, &[0, 1]), (0x237, &[0xcb]),
        (0x100, &[0x41, 35, 0, 0, 0x40, 1, 0xcb, 0xbd, 0xdc, 0x4e, 0x60, 1, 0, 0, 0, 0, 0, 0, 0x80, 1]),
        (0x140, &[0x41, 6, 2, 4, 0, 1, 0xe2, 3, 0, 0x30, 0xe4, 3, 0, 0x10]),
        (0x160, &[0x41, 6, 2, 5, 0, 0, 28, 0xcb, 0, 0x16, 0, 29, 0xff]), (0x180, &[0x40, 4, 1, 4, 0x4e, 0x80]),
    ] {
        rom[at..at + b.len()].copy_from_slice(b);
    }
    for (slot, at, b) in [
        (0x00, 0x200usize, &[0x50u8, 6, 3, 0, 6, 0][..]), (0x20, 0x210, &[0x30, 8, 22, 0, 24, 0]),
        (0x28, 0x220, &[0x20, 8, 21, 1, 0, 0, 0, 0, 0x11, 0, 1]), (0x2c, 0x250, &[0x30, 39, 54, 0]),
        (0x38, 0x280, &[0x10, 8, 4, 0, 4, 0]), (0x3c, 0x290, &[0x20, 10, 16, 1, 0, 0, 0, 0, 0, 0, 1]),
        (0x40, 0x2b0, &[0x20, 6, 25, 0]), (0x4c, 0x2d0, &[0x10, 4, 3, 0]), (0x6c, 0x2c0, &[0x50, 4]),
    ] {
        rom[0x40 + slot..0x44 + slot].copy_from_slice(&(at as u32).to_le_bytes());
        rom[at..at + b.len()].copy_from_slice(b);
    }
    for (dead, bad) in [(true, false), (false, false), (false, true)] {
        runtime_case(693_750, |io| {
            io.state.input_limits.borrow_mut()[0] = gv100_pmu_tables::PwrInputLimit { channel: 3, limit_mw: 66_000 };
            if dead {
                io.state.transport.borrow_mut().mark_falcon_halted();
            } else if !bad {
                *io.state.transport.borrow_mut() = Transport::default();
            }
            rom[0x220] = if bad { 0x10 } else { 0x20 };
            reset_logs();
            let vb = gv100_pmu_tables::Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
            assert_eq!(pmu_upload_groups_sequence(io, 1, &vb), None);
            let logs = if bad { vec![(3, 7, 4, 0), (7, 0, 0, 0)] } else { vec![(2, 1, 0, 0), (7, 0, 0, 0)] };
            POWER_LOGS.with(|l| assert_eq!(*l.borrow(), logs));
            let want = (!bad, if bad { 172 } else { 74 });
            assert_eq!((pmu_inputs_unwatched(io), startup_gpc_within_power_cap(io, false, 172)), want);
        });
    }
}

/// The idle clock set above the floor follows the cap (SD-186), and rises again only with the next load.
#[test]
fn an_idle_clock_above_the_floor_goes_down_without_a_power_reading() {
    runtime_case(693_750, |io| {
        let mut run = started(io, 750_000);
        watch_an_input(io);
        io.copy_out_power = vec![(0, 100_000)];
        ask(|asked| (asked.gpu_pct, asked.idle_khz) = (0, 1_200_000));
        seconds(io, &mut run, 3);
        assert_eq!(run.tick_aux.idle_gov.mode(), pmu_pmgr::IdlePstateMode::LowPower);
        assert_eq!(io.registers.gpc_ndiv(), 160);
        io.copy_out_read_fails = Some(0);
        seconds(io, &mut run, 2);
        assert_eq!(io.registers.gpc_ndiv(), 74);
        io.copy_out_read_fails = None;
        seconds(io, &mut run, 10);
        assert_eq!(io.registers.gpc_ndiv(), 74);
        ask(|asked| (asked.gpu_pct, asked.activity) = (100, asked.activity + 1));
        seconds(io, &mut run, 10);
        assert_eq!(io.registers.gpc_ndiv(), 172);
    });
}

/// The rail carries the full clock and the PMU answers. Only the kept power cap holds the clock in a tick that skips
/// the power read.
#[test]
fn a_skipped_power_reading_does_not_raise_the_clock() {
    runtime_case(693_750, |io| {
        let mut run = started(io, 750_000);
        run.p0_state.start_volt_missed = true;
        io.copy_out_power = vec![(0, 320_000)];
        seconds(io, &mut run, 1);
        let ceiling = run.tick_aux.power_cap_gov.ceiling(300_000);
        assert!(74 < ceiling && ceiling < 148);
        // The next 1 Hz tick has to measure the rail, and its two answers leave too little time for the read.
        run.tick_aux.wake_fallback_cap = 148;
        run.tick_aux.live_volt_uv = None;
        io.copy_out_power = vec![(0, 100_000)];
        io.reply_ns = Some(6 * S / 5);
        let posts = io.posts.len();
        tick_once(io, &mut run);
        assert_eq!((io.posts.len(), run.tick_aux.wake_fallback_cap), (posts + 2, u16::MAX));
        assert_eq!((io.registers.rail_uv(), io.registers.gpc_ndiv()), (750_000, ceiling));
        assert!(!io.state.power_pacing.borrow().has_failed());
        tick_once(io, &mut run);
        assert!(io.registers.gpc_ndiv() > ceiling);
    });
}

/// Without input limits a power read that failed leaves no ceiling behind: the clock goes back to the target.
#[test]
fn a_failed_power_reading_ends_the_ceiling_of_a_board_without_input_limits() {
    runtime_case(693_750, |io| {
        let mut run = started(io, 750_000);
        io.copy_out_power = vec![(0, 320_000)];
        seconds(io, &mut run, 1);
        assert!(io.registers.gpc_ndiv() < 172);
        io.copy_out_read_fails = Some(0);
        tick_once(io, &mut run);
        assert!(io.state.power_pacing.borrow().has_failed() && !io.state.power_pacing.borrow().is_cut());
        seconds(io, &mut run, 1);
        assert_eq!(io.registers.gpc_ndiv(), 172);
    });
}

#[test]
fn a_voltage_step_without_time_left_sends_nothing() {
    runtime_case(800_000, |io| {
        *io.state.budget.borrow_mut() = Some(level_guard::Budget::lasting(0, 0));
        assert_eq!(runtime_pmu_volt_step_live(io, Some(800_000), 750_000), Some(800_000));
        assert!(io.posts.is_empty());
        io.state.budget.take();
        assert_eq!(runtime_pmu_volt_step_live(io, Some(800_000), 750_000), Some(750_000));
    });
}

fn ensure_runtime_floor(
    io: &mut PmuIo<'_, '_>,
    floor: u32,
    pending: &mut Option<gpu::PendingPmuVoltRestore>,
    cached: &mut Option<u32>,
) -> bool {
    let state = io.state;
    runtime_pmu_volt_ensure_for_ndiv(
        io,
        state,
        (725_000u64 << 32) | 1_050_000,
        (u64::from(floor) << 32) | 100,
        pending,
        cached,
    )
}

#[test]
fn runtime_drop_steps_from_fresh_rail_and_requires_pwm_corroboration() {
    for sync_pwm in [false, true] {
        runtime_case(830_000, |io| {
            io.sync_pwm = sync_pwm;
            let (confirmed, _, _) = runtime_pmu_volt_ask(io, 0, Some(825_000), 800_000, false);
            // 830,000 uV is 831,250 on the PWM, and a step is at most 25 mV from there.
            assert_eq!(io.set_rpcs, [806_250, 800_000]);
            assert_eq!(io.voltage_gets, 2);
            assert_eq!(confirmed, sync_pwm.then_some(800_000));
        });
    }
}

#[test]
fn runtime_direction_uses_fresh_voltage_instead_of_stale_step_cache() {
    runtime_case(808_000, |io| {
        assert_eq!(runtime_pmu_volt_step_dir(io, None, 800_000, true), (Some(808_000), Some(812_500)));
    });
    runtime_case(900_000, |io| {
        let mut live = Some(750_000);
        assert!(ensure_runtime_floor(io, 787_500, &mut None, &mut live));
        assert_eq!(live, Some(900_000));
        assert!(io.set_rpcs.is_empty());
        assert_eq!((io.posts.len(), io.voltage_gets), (2, 1));
    });
    runtime_case(700_000, |io| {
        for cached in [Some(850_000), Some(750_000), None] {
            assert_eq!(runtime_pmu_volt_step_live(io, cached, 750_000), Some(700_000));
        }
        assert!(io.set_rpcs.is_empty());
        assert_eq!((io.posts.len(), io.voltage_gets), (6, 3));
    });
}

#[test]
fn runtime_ask_checks_pwm_bracket_and_refuses_straddles() {
    // GET and PWM straddle 750 mV. Neither direction can safely post.
    runtime_case(750_000, |io| {
        io.registers.pwm0.set(320);
        io.registers.pwm1.set(145); // 753,125 uV
        io.live_uv = 749_999;
        for raise_only in [true, false] {
            assert_eq!(
                runtime_pmu_volt_ask(io, 0, None, 750_000, raise_only),
                (None, Some(753_125), true)
            );
        }
        assert_eq!((io.posts.len(), io.voltage_gets), (4, 2));
        assert!(io.set_rpcs.is_empty());
    });
    // One quantum of disagreement, trigger still pending, and a duty
    // change during GET all invalidate the starting sample.
    for (uv, pwm1, pending_on_get) in [
        (756_250, 72, None),
        (750_000, 72 | (1 << 31), None),
        (750_000, 72, Some(1)),
    ] {
        runtime_case(750_000, |io| {
            io.live_uv = uv;
            io.registers.pwm1.set(pwm1);
            io.pwm_pending_on_get = pending_on_get;
            assert_eq!(
                runtime_pmu_volt_ask(io, 0, Some(750_000), 775_000, true),
                (None, Some(uv), true)
            );
            assert!(io.set_rpcs.is_empty());
            assert_eq!((io.posts.len(), io.voltage_gets), (2, 1));
        });
    }
}

#[test]
fn runtime_steps_report_the_rail_and_the_highest_voltage_sent() {
    let fw = |status| Some(SetFault::Ack(NvStatus(status)));
    // (from, to, fault at 800,000 uV, rail limit, SETs, result)
    for (from, to, fault, limit, sets, result) in [
        (750_000, 825_000, None, u32::MAX, &[775_000, 800_000, 825_000][..], (Some(825_000), Some(825_000))),
        (825_000, 781_250, None, u32::MAX, &[800_000, 781_250], (Some(781_250), Some(800_000))),
        (750_000, 825_000, None, 800_000, &[775_000, 800_000], (Some(800_000), Some(800_000))),
        // A raise starts from the lower of the two values, here 745,000 and 750,000 uV.
        (745_000, 800_000, None, u32::MAX, &[770_000, 795_000, 800_000], (Some(800_000), Some(800_000))),
        // Known limit: between two PWM steps, the rail ends above a lower target, so it is not confirmed.
        (825_000, 780_000, None, u32::MAX, &[800_000, 780_000], (None, Some(800_000))),
        // Not sent, so it is not part of the record.
        (750_000, 825_000, Some(SetFault::Reject), u32::MAX, &[775_000], (None, Some(775_000))),
        (750_000, 825_000, Some(SetFault::Silent), u32::MAX, &[775_000, 800_000], (None, Some(800_000))),
        (825_000, 781_250, Some(SetFault::Short), u32::MAX, &[800_000], (None, Some(800_000))),
        (750_000, 825_000, fw(86), u32::MAX, &[775_000, 800_000], (None, Some(800_000))),
    ] {
        runtime_case(from, |io| {
            io.set_fault = fault.map(|fault| (800_000, fault));
            io.max_limit_uv = limit;
            assert_eq!(runtime_pmu_volt_step_dir(io, Some(from), to, to > from), result, "{from} {fault:?}");
            assert_eq!(io.set_rpcs, sets, "{from} {fault:?}");
        });
    }
}

#[test]
fn a_runtime_step_counts_only_as_far_as_it_is_measured() {
    // (from, to, SET refused, voltage and PWM period after it, result); 1,300,000 uV is no valid reading.
    for (from, to, refused, lands, result) in [
        (750_000, 800_000, true, (781_250, 160), (Some(781_250), Some(781_250), true)),
        (750_000, 800_000, true, (1_300_000, 160), (None, Some(775_000), false)),
        (750_000, 800_000, true, (775_000, 320), (None, Some(775_000), false)),
        (750_000, 800_000, true, (787_500, 320), (None, Some(787_500), false)),
        (800_000, 780_000, true, (779_000, 160), (None, Some(781_250), true)),
        (750_000, 775_000, false, (775_000, 320), (None, Some(775_000), true)),
        (750_000, 775_000, false, (787_500, 320), (None, Some(787_500), true)),
        (750_000, 775_000, false, (781_250, 160), (Some(781_250), Some(781_250), true)),
        (800_000, 810_000, false, (808_000, 160), (None, Some(812_500), true)),
    ] {
        runtime_case(from, |io| {
            io.fw_on_func = refused.then_some((pmu_volt::FUNC_VOLT_SET_VOLTAGE, 1));
            io.set_lands = Some(lands);
            assert_eq!(runtime_pmu_volt_ask(io, 0, Some(from), to, to > from), result, "{lands:?}");
            assert_eq!((io.set_rpcs.len(), io.voltage_gets), (1, 2));
        });
    }
}

#[test]
fn the_rail_for_a_clock_follows_it_down_to_the_boot_rail() {
    let boot = |target_uv| Some(gpu::PendingPmuVoltRestore { cur_uv: 843_750, target_uv });
    let rail = |ndiv, override_uv, boot: Option<gpu::PendingPmuVoltRestore>| {
        runtime_rail_uv_for_ndiv((650_000, 1_050_000), override_uv, boot.as_ref(), ndiv)
    };
    assert_eq!(rail(192, 0, boot(718_750)), Some(843_750));
    assert_eq!(rail(172, 0, boot(718_750)), Some(750_000));
    assert_eq!(rail(172, 0, None), Some(750_000));
    // Not below the rail that the unload restores, and a fixed rail stays where it is.
    assert_eq!(rail(172, 0, boot(768_750)), Some(768_750));
    assert_eq!(rail(172, 850_000, boot(718_750)), Some(850_000));
    // The floor of the VBIOS counts too, its ceiling limits both, and a fixed rail stays in the safe range.
    assert_eq!(runtime_rail_uv_for_ndiv((762_500, 1_050_000), 0, boot(718_750).as_ref(), 172), Some(762_500));
    assert_eq!(runtime_rail_uv_for_ndiv((650_000, 875_000), 0, boot(900_000).as_ref(), 172), Some(875_000));
    assert_eq!(rail(172, 1_200_000, None), Some(1_050_000));
    // The ceiling of the VBIOS refuses the clock.
    assert_eq!(runtime_rail_uv_for_ndiv((650_000, 800_000), 0, None, 192), None);
    // Only a rail above it has to come down. An unknown one counts as above.
    for (live, drop) in [(Some(843_750), Some(750_000)), (None, Some(750_000)), (Some(750_000), None)] {
        assert_eq!(waiting_volt_drop(Some(750_000), live), drop);
    }
    assert_eq!(waiting_volt_drop(None, Some(843_750)), None);
}

#[test]
fn runtime_ensure_keeps_the_highest_voltage_and_no_unconfirmed_one() {
    // (rail, its limit, cached, highest voltage kept before, SET fault, cached after, highest after)
    for (rail, limit, mut cached, kept, fault, after, highest) in [
        (900_000, 1_000_000, None, 750_000, None, Some(900_000), 900_000),
        (750_000, 1_000_000, Some(750_000), 850_000, None, Some(775_000), 850_000),
        (750_000, 1_000_000, Some(750_000), 750_000, Some((775_000, SetFault::Short)), None, 775_000),
        (750_000, 770_000, Some(750_000), 750_000, None, Some(750_000), 750_000),
        // The first SET is not sent. The start measurement, 760,000 and 762,500 uV, is above the cached voltage.
        (760_000, 1_000_000, Some(750_000), 750_000, Some((775_000, SetFault::Reject)), None, 762_500),
    ] {
        runtime_case(rail, |io| {
            (io.set_fault, io.max_limit_uv) = (fault, limit);
            let mut pending = Some(gpu::PendingPmuVoltRestore { cur_uv: kept, target_uv: 725_000 });
            let granted = ensure_runtime_floor(io, 775_000, &mut pending, &mut cached);
            assert_eq!((granted, cached), (after.is_some_and(|uv| uv >= 775_000), after));
            assert_eq!(pending.unwrap().cur_uv, highest);
        });
    }
}

#[test]
fn runtime_ensure_distinguishes_provider_failure_from_firmware_completion() {
    const SECOND: u64 = 1_000_000_000;
    for (fw, provider, grant, gets, answered) in [
        (0, Some(NvStatus::OK), false, 1, false),
        (1, Some(NvStatus(86)), false, 1, false),
        (1, None, true, 2, true),
        (4, Some(pmu_fbq::TIMEOUT), false, 1, false),
        (4, None, true, 2, false),
    ] {
        runtime_case(750_000, |io| {
            io.fw_on_func = Some((pmu_volt::FUNC_VOLT_SET_VOLTAGE, fw));
            if let Some(status) = provider {
                io.set_fault = Some((775_000, SetFault::Ack(status)));
            }
            io.state.volt_pacing.borrow_mut().record(0, false);
            clock::NS.set(SECOND);
            let mut live = None;
            let mut pending = Some(gpu::PendingPmuVoltRestore { cur_uv: 750_000, target_uv: 725_000 });
            let expected = pending.map(|p| gpu::PendingPmuVoltRestore { cur_uv: 775_000, ..p });
            assert_eq!(ensure_runtime_floor(io, 775_000, &mut pending, &mut live), grant);
            assert_eq!(live, grant.then_some(775_000));
            assert_eq!(pending, expected);
            assert_eq!(io.registers.retained_volt, [expected.unwrap()]);
            assert_eq!(io.set_rpcs, [775_000]);
            assert_eq!((io.posts.len(), io.voltage_gets), (2 + gets, gets));

            let early = 3 * SECOND - 1;
            assert_eq!(io.state.volt_pacing.borrow().due(early), answered);
            assert!(io.state.volt_pacing.borrow().due(early + 1));
            if !grant {
                let passes = io.interrupt_passes;
                let bytes = io.bar2_bytes_written;
                clock::NS.set(early);
                assert!(!ensure_runtime_floor(io, 775_000, &mut pending, &mut live));
                assert_eq!((io.posts.len(), io.interrupt_passes), (2 + gets, passes));
                assert_eq!(io.bar2_bytes_written, bytes);
                assert_eq!(io.registers.retained_volt, [expected.unwrap()]);
            }
        });
    }
}

#[test]
fn runtime_ensure_accounts_for_partial_and_final_measurement_outcomes() {
    for (target, fault, observed, upper, expected_sets, gets) in [
        (
            825_000,
            Some(SetFault::Reject),
            None,
            775_000,
            &[775_000][..],
            1,
        ),
        (
            825_000,
            Some(SetFault::Short),
            None,
            800_000,
            &[775_000, 800_000][..],
            1,
        ),
        (775_000, None, Some(775_001), 775_001, &[775_000][..], 2),
        (775_000, None, Some(774_999), 775_000, &[775_000][..], 2),
        (775_000, None, Some(781_250), 781_250, &[775_000][..], 2),
    ] {
        runtime_case(750_000, |io| {
            io.set_fault = fault.map(|f| (800_000, f));
            io.runtime_get_reply = observed.map(|uv| (2, Ok(uv)));
            let confirmed = observed.map(|uv| uv.min(775_000)).filter(|_| upper < 781_250);
            let mut live = Some(725_000);
            let mut pending = Some(gpu::PendingPmuVoltRestore {
                cur_uv: 750_000,
                target_uv: 725_000,
            });
            assert_eq!(
                ensure_runtime_floor(io, target, &mut pending, &mut live),
                confirmed == Some(775_000)
            );
            assert_eq!(live, confirmed);
            assert_eq!(pending.unwrap().cur_uv, upper);
            assert_eq!(io.registers.retained_volt, [pending.unwrap()]);
            assert_eq!(io.set_rpcs, expected_sets);
            assert_eq!(io.voltage_gets, gets);
        });
    }
}

#[test]
fn runtime_ensure_drops_cached_credit_when_prior_set_retires_before_status_timeout() {
    runtime_case(750_000, |io| {
        io.mode = Mode::Silent;
        assert_eq!(
            pmu_exec_volt_set_strict(io, 0, 775_000),
            (Ok(pmu_fbq::TIMEOUT), true, false)
        );
        assert!(io.state.transport.borrow().has_unretired_voltage_set());

        let mut cached = Some(850_000);
        let seq = io.posts[0].seq;
        assert!(!ensure_runtime_floor(io, 775_000, &mut None, &mut cached));
        assert_eq!(cached, None);
        assert_eq!(io.posts.len(), 1);

        io.enqueue_reply(seq);
        clock::NS.set(1_000_000_000);
        cached = Some(850_000);
        assert!(!ensure_runtime_floor(io, 775_000, &mut None, &mut cached));
        assert_eq!(cached, None);
        assert!(!io.state.transport.borrow().has_unretired_voltage_set());
        assert!(io.held());
        assert_eq!((io.posts.len(), io.voltage_gets), (2, 0));
        assert_eq!(io.set_rpcs, [775_000]);
    });
}

#[test]
fn runtime_voltage_is_unknown_after_an_unanswered_set_or_a_halt() {
    let ask = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_ask(io, 0, Some(750_000), 775_000, true);
    let step = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_step_dir(io, Some(750_000), 775_000, true);
    // The SET may still take effect later, so no reading follows it.
    runtime_case(750_000, |io| {
        io.set_fault = Some((775_000, SetFault::Silent));
        assert_eq!(ask(io), (None, Some(775_000), false));
        assert_eq!((io.set_rpcs.as_slice(), io.voltage_gets), ([775_000].as_slice(), 1));
        // Nor does an older value count, before the next request is due or once the late answer is there.
        io.state.volt_pacing.borrow_mut().record(0, false);
        assert_without_bar2_or_posts(io, step, (None, None), 0);
        io.enqueue_reply(io.posts[2].seq);
        io.mode = Mode::Silent;
        assert_eq!(ask(io), (None, None, false));
        assert!(!io.state.transport.borrow().has_unretired_voltage_set());
    });
    // The PMU halts during the status request.
    runtime_case(750_000, |io| {
        io.mode = Mode::Fw(0x41);
        io.registers.cpuctl.set(0x10);
        assert_eq!(ask(io), (None, None, false));
        // The failure stays recorded, also when CPUCTL no longer shows the halt.
        io.registers.cpuctl.set(0);
        io.state.volt_pacing.borrow_mut().record(0, false);
        assert_without_bar2_or_posts(io, step, (None, None), 0);
    });
}

#[test]
fn loaded_restore_sends_nothing_to_a_halted_pmu() {
    runtime_case(825_000, |io| {
        io.registers.cpuctl.set(0x10);
        let restore = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_restore_to(io, 825_000, 800_000, true);
        assert_without_bar2_or_posts(io, restore, Err(825_000), 0);
    });
}

#[test]
fn final_measurement_must_corroborate_both_startup_and_restore() {
    // 808,000 uV lies between two PWM steps: the PWM shows 812,500, only 808,000 is proven.
    for (target, upper, pending_pwm) in [
        (825_000, 825_000, false),
        (825_000, 825_000, true),
        (808_000, 812_500, false),
    ] {
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.sync_pwm = true;
        io.set_synced_uv(800_000);
        io.pwm_pending_on_get = pending_pwm.then_some(2);

        let startup = runtime_pmu_volt_init_and_scale(&mut io, target);
        assert_eq!(io.set_rpcs, [target]);
        assert_eq!(startup.raised, !pending_pwm);
        assert_eq!(startup.verified_uv, (!pending_pwm).then_some(target));
        assert_eq!(startup.orig_uv, 800_000);
        assert_eq!(startup.rollback_uv, upper);

        io.set_synced_uv(target);
        io.pwm_pending_on_get = pending_pwm.then_some(4);
        assert_eq!(
            runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, startup.orig_uv, true),
            if pending_pwm { Err(upper) } else { Ok(()) }
        );
        assert_eq!(io.voltage_gets, 4);
        assert_eq!(io.set_rpcs, [target, startup.orig_uv]);
    }
}

#[test]
fn startup_reports_no_raise_unless_the_rail_reached_the_target() {
    // Boot voltage, target, (voltage, PWM period) after the SET; confirmed voltage, restore start.
    for (boot, target, lands, verified, rollback) in [
        // The rail stops within one PWM step below the target, or goes too far.
        (800_000, 825_000, Some((820_000, 160)), Some(820_000), 825_000),
        (800_000, 825_000, Some((850_000, 160)), Some(850_000), 850_000),
        // The PWM stays where it was, or its period changes.
        (803_000, 806_250, Some((806_250, 160)), Some(806_250), 806_250),
        (800_000, 825_000, Some((850_000, 80)), None, 850_000),
        // No SET: the target lies between the PMU's value and the PWM's, or only the PWM's is in the range.
        (803_000, 805_000, None, Some(803_000), 803_000),
        (648_000, 825_000, None, None, pmu_volt::BOOT_VOLT_UV),
    ] {
        runtime_case(boot, |io| {
            io.set_lands = lands;
            let startup = runtime_pmu_volt_init_and_scale(io, target);
            assert!(startup.loaded && !startup.raised, "{boot} -> {target}");
            assert_eq!(io.set_rpcs.len(), usize::from(lands.is_some()), "{boot} -> {target}");
            assert_eq!((startup.verified_uv, startup.rollback_uv), (verified, rollback), "{boot} -> {target}");
        });
    }
    // The PWM change ends only while the PMU reads the boot voltage.
    runtime_case(800_000, |io| {
        io.registers.pwm1.set(io.registers.pwm1.get() | (1 << 31));
        io.pwm_pending_on_get = Some(1);
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, None, 0));
    });
    // The PMU halts after the boot reading, before a SET. The reading still counts.
    runtime_case(800_000, |io| {
        io.halt_after_get = true;
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert!(io.state.transport.borrow().has_failed());
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, Some(800_000), 0));
    });
    // The PMU refuses the boot reading.
    runtime_case(pmu_volt::BOOT_VOLT_UV, |io| {
        io.fw_on_func = Some((pmu_volt::FUNC_VOLT_RAIL_GET_VOLTAGE, 0x41));
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, None, 0));
    });
}

#[test]
fn startup_keeps_no_restore_if_a_rail_set_is_unanswered() {
    for (ordinal, _) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Silent, |io| {
            let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
            assert!(io.surface_held(RAIL_SET), "SET {ordinal}");
            assert!(!startup.loaded && !startup.volt_ambig_or_changed, "SET {ordinal}");
        });
    }
}

#[test]
fn restore_succeeds_only_if_the_rail_is_measured_at_its_target() {
    // Rail, kept voltage, target, (voltage, PWM period) after a SET; the SETs sent, the result.
    for (rail, kept, target, lands, sets, result) in [
        // The rail ends elsewhere, or the PWM period changes. The highest voltage is kept.
        (825_000, 850_000, 800_000, Some((812_500, 160)), &[800_000][..], Err(850_000)),
        (823_000, 800_000, 800_000, Some((812_500, 160)), &[800_000], Err(825_000)),
        (825_000, 825_000, 800_000, Some((846_000, 160)), &[800_000], Err(850_000)),
        (825_000, 800_000, 800_000, Some((800_000, 80)), &[800_000], Err(825_000)),
        (825_000, 825_000, 800_000, Some((846_000, 80)), &[800_000], Err(846_000)),
        // Only the PMU's value, or only the PWM's, is within one step of the target.
        (825_000, 825_000, 800_000, Some((804_000, 160)), &[800_000], Err(825_000)),
        (825_000, 825_000, 801_000, Some((794_000, 160)), &[801_000], Err(825_000)),
        // The PWM is up to one step above the PMU's value. The value farther from the target counts.
        (823_000, 825_000, 793_750, None, &[800_000, 793_750], Ok(())),
        (803_000, 806_250, 831_250, None, &[828_000], Ok(())),
        (803_000, 806_250, 800_000, None, &[800_000], Ok(())),
    ] {
        runtime_case(rail, |io| {
            io.set_lands = lands;
            assert_eq!(runtime_pmu_volt_restore_to(io, kept, target, true), result, "{rail} -> {target}");
            assert_eq!(io.set_rpcs, sets, "{rail} -> {target}");
        });
    }
    // At its target, one reading is all it needs, also if the PMU would refuse the rail status.
    runtime_case(800_000, |io| {
        io.fw_on_func = Some((pmu_volt::FUNC_BOARDOBJ_GRP_CMD, 0x41));
        assert_eq!(runtime_pmu_volt_restore_to(io, 800_000, 800_000, true), Ok(()));
        assert_eq!((io.posts.len(), io.voltage_gets), (1, 1));
    });
    // A SET upwards without an answer may still raise the rail.
    runtime_case(650_000, |io| {
        io.set_fault = Some((675_000, SetFault::Silent));
        assert_eq!(runtime_pmu_volt_restore_to(io, 650_000, 700_000, true), Err(675_000));
    });
    // No SET: it would exceed the rail's limit, or the PMU and the PWM disagree at the start.
    for (limit, pmu_uv, kept) in
        [(820_000, 850_000, 850_000), (875_000, 800_000, 850_000), (875_000, 860_000, 860_000)]
    {
        runtime_case(850_000, |io| {
            (io.max_limit_uv, io.live_uv) = (limit, pmu_uv);
            assert_eq!(runtime_pmu_volt_restore_to(io, 850_000, 800_000, true), Err(kept));
            assert!(io.set_rpcs.is_empty());
        });
    }
}

#[test]
fn runtime_ask_requires_clean_initial_final_and_reconciled_gets() {
    for (get, firmware_set_error) in [(1, false), (2, false), (2, true)] {
        runtime_case(750_000, |io| {
            io.runtime_get_reply = Some((get, Err(NvStatus::OK)));
            if firmware_set_error {
                io.fw_on_func = Some((pmu_volt::FUNC_VOLT_SET_VOLTAGE, 1));
            }
            assert_eq!(
                runtime_pmu_volt_ask(io, 0, None, 775_000, true),
                (None, (get == 2).then_some(775_000), false)
            );
            assert_eq!(io.voltage_gets, get);
            assert_eq!(io.posts.len(), if get == 1 { 2 } else { 4 });
            assert_eq!(io.set_rpcs.len(), get - 1);
        });
    }
}

/// Heat lowers an overclock, and ends while the rail evidence is missing (`None`) or too low. The next ordinary
/// retune writes the capped clock and keeps it as the ceiling. The clock must still come back.
#[test]
fn a_held_boost_comes_back_after_the_retune_at_the_capped_clock() {
    for (rail, silent_s) in [(None, 0), (Some(750_000), 0), (None, 10), (Some(750_000), 10)] {
        runtime_case(693_750, |io| {
            let case = format!("rail {rail:?}, silent {silent_s} s");
            let mut run = started(io, 750_000);
            ask(|asked| asked.gpc_ndiv = 190);
            io.copy_out_power = vec![(0, 100_000)];
            seconds(io, &mut run, 10);
            assert_eq!(io.registers.gpc_ndiv(), 190, "{case}");
            // The power limit has lowered it a little: the retune then leaves it alone, also while hot.
            io.copy_out_power = vec![(0, 320_000)];
            tick_once(io, &mut run);
            io.copy_out_power = vec![(0, 295_000)];
            seconds(io, &mut run, 1);
            assert_eq!((io.registers.gpc_ndiv(), run.tick_aux.applied_gpc_ndiv), (185, 185), "{case}");
            io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, 78);
            seconds(io, &mut run, 2);
            assert_eq!(io.registers.gpc_ndiv(), 180, "{case}");
            // Close to the limit: the power governor raises nothing, so the retune comes first.
            io.copy_out_power = vec![(0, 295_000)];
            seconds(io, &mut run, 1);
            match rail {
                Some(uv) => {
                    io.set_synced_uv(uv);
                    run.tick_aux.live_volt_uv = Some(uv);
                }
                None => run.tick_aux.live_volt_uv = None,
            }
            io.registers.clocks.insert(gv100_p0_boost::THERM_TEMP_C, 50);
            while run.p0_state.restore.as_ref().unwrap().tier != ThermalTier::Full {
                tick_once(io, &mut run);
            }
            // The thermal step released the tier. The ceiling of the power limit is still that of the hot spell, so the
            // step holds nothing back. A retune can come for another reason, for example after a failed clock write.
            let max = run.p0_state.restore.as_ref().unwrap().max_gpc_ndiv;
            assert_eq!((run.p0_state.boost_dirty, io.registers.gpc_ndiv(), max), (false, 180, 190), "{case}");
            run.p0_state.boost_dirty = true;
            io.registers.gpc_writes.clear();
            while run.p0_state.boost_dirty {
                tick_once(io, &mut run);
            }
            // The retune went down to the capped clock and replaced the saved ceiling. The power step of the same tick
            // measures the rail and goes up again, within the power ceiling of the hot spell. The target is kept.
            let max = run.p0_state.restore.as_ref().unwrap().max_gpc_ndiv;
            assert!(io.registers.gpc_writes.iter().any(|w| w.0 <= 172), "{case}");
            assert_eq!((io.registers.gpc_ndiv(), max, run.tick_aux.last_target_gpc), (180, 180, 190), "{case}");
            io.copy_out_power = vec![(0, 100_000)];
            if silent_s != 0 {
                io.silent_after = Some(io.posts.len());
                seconds(io, &mut run, silent_s);
                io.silent_after = None;
                io.enqueue_reply(io.posts.last().unwrap().seq);
            }
            seconds(io, &mut run, 70);
            assert_eq!(io.registers.gpc_ndiv(), 190, "{case}");
            assert!(io.registers.rail_uv() >= pmu_volt::target_volt_uv_for_ndiv(190), "{case}");
        });
    }
}

/// After a missed raise a tick has one deadline. A power reading that it cuts short, and that would have come in the
/// normal time of a PMU command, is no failed one on a board without input limits. A PMU that no longer answers is.
#[test]
fn a_power_reading_cut_short_by_the_tick_deadline_does_not_end_power_polling() {
    runtime_case(693_750, |io| {
        io.set_lands = Some((718_750, 160));
        let mut run = started(io, 750_000);
        io.set_lands = None;
        io.copy_out_power = vec![(0, 100_000)];
        // The late raise of the first tick takes 1.75 s. The reading gets the rest, 2.25 s, and needs 2.5 s.
        (io.reply_ns, io.power_reply_ns) = (Some(350_000_000), Some(2_500_000_000));
        let posts = io.posts.len();
        let ns = tick_once(io, &mut run);
        let reads = io.posts[posts..].iter().filter(|post| is_power_read(post)).count();
        assert!(run.volt_raised && reads == 1 && ns >= 4 * S, "{} {reads} {ns}", run.volt_raised);
        (io.reply_ns, io.power_reply_ns) = (None, None);
        io.auto_replied = io.posts.len();
        // Until the next try the ceiling stays, here below the target. Without a reading and at the default power limit
        // the governor would go to the target at once.
        let (late, posts, ndiv) = (io.posts.last().unwrap().seq, io.posts.len(), io.registers.gpc_ndiv());
        for _ in 0..4 {
            tick_once(io, &mut run);
            assert_eq!((io.registers.gpc_ndiv(), io.state.power_pacing.borrow().is_cut()), (ndiv, true));
        }
        assert!(ndiv < 172, "{ndiv}");
        // That try finds no answer: now the reading has failed. The copy-out region is not written before the answer.
        seconds(io, &mut run, 1);
        assert!(!io.state.power_pacing.borrow().is_cut() && !io.posts[posts..].iter().any(is_power_read));
        io.enqueue_reply(late);
        let posts = io.posts.len();
        seconds(io, &mut run, 5);
        let reads = io.posts[posts..].iter().filter(|post| is_power_read(post)).count();
        assert!(reads > 0 && !io.state.power_pacing.borrow().has_failed(), "power reads in the next 5 s: {reads}");
        // Now the PMU is silent for good. A tick without voltage work gives the reading its full time, and it fails.
        (io.reply_ns, io.silent_after) = (Some(1), Some(io.posts.len()));
        seconds(io, &mut run, 1);
        assert!(io.state.power_pacing.borrow().has_failed());
    });
}
