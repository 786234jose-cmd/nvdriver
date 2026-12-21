//! CPU timeout configuration at the adapter factory boundary.
use crate::{
    acr_bringup, bar1_bringup, device_software, fifo_bringup,
    firmware_pack::{self, LoadedPack},
    gpu::{GpuLease, LockedGpuRegisters},
    gpu_registry, gr_bringup,
    hypervisor::BuildProduct,
    irq::ColdRegistration,
    nvdec_bringup, pmu_bringup, runtime_threads,
    scheduling::{Diagnostics, ThreadServices},
    thread_state, timeout_runtime,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    bringup::ExecutedStatus,
    bus_stage, mc_load, mc_reset,
    stage::{self, Nv033863Record, Sanity},
    thread_timeout::Node,
    timer::init as timer_init,
};
// used only by the codegen audit's PMU wrappers (see `PmuWaitError`)
#[cfg(feature = "codegen_audit")]
use crate::pci::{PmuStartup, PmuStartupOwner};
#[cfg(feature = "codegen_audit")]
use nv_rs_core::gpu::{pmu_sequence, pmu_wait, timeout};
use nv_rs_core::mmu::{bar2_setup, placement, pramin};

unsafe extern "C" {
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_hardware_inventory() -> bool;
    fn nv_rs_bringup_level() -> u32;
    fn nv_rs_bringup_bar1() -> bool;
    fn nv_rs_runtime_engines() -> bool;
    fn nv_rs_pascal_cold_post_unverified() -> bool;
    fn nv_rs_nvlink_enabled() -> bool;
    fn nv_rs_bringup_note(pci: *mut core::ffi::c_void, code: u32, value: u32);
    fn nv_rs_legacy_fw_log(pci: *mut core::ffi::c_void, what: *const u8, err: i32);
    fn nv_rs_open_trace_enabled() -> i32;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_vram_limit_mb() -> u32;
    fn nv_rs_vram_limit_mb_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_force_pcie_gen() -> u32;
    fn nv_rs_force_pcie_gen_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_p100_hbm_ndiv() -> u32;
    fn nv_rs_p100_hbm_ndiv_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_hbm_clock_arch_log(
        arch_id: u32,
        from_khz: u32,
        to_khz: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        lock_us: u32,
    );
    fn nv_rs_gddr5x_timing_profile() -> u32;
    fn nv_rs_gddr5x_timing_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_gddr5x_timing_log(profile: u32, from_t0: u32, to_t0: u32, from_t1: u32, to_t1: u32);
    fn nv_rs_pci_bdf(
        pci: *mut core::ffi::c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        func: *mut u8,
    ) -> bool;
    fn nv_rs_pci_upstream_max_gen(pci: *mut core::ffi::c_void) -> u32;
    fn nv_rs_pci_upstream_get_target_gen(pci: *mut core::ffi::c_void) -> u32;
    fn nv_rs_pci_upstream_set_target_gen(pci: *mut core::ffi::c_void, target_gen: u32) -> i32;
    fn nv_rs_pci_is_removed(pci: *mut core::ffi::c_void) -> bool;
    fn nv_rs_pci_is_hang_quarantined(pci: *mut core::ffi::c_void) -> bool;
    fn nv_rs_pci_bar2_map(pci: *mut core::ffi::c_void, bytes: u64) -> i32;
    fn nv_rs_pci_bar2_unmap(pci: *mut core::ffi::c_void);
    fn nv_rs_hardware_inventory_log(pci: *mut core::ffi::c_void, offset: u32, value: u32);
    fn nv_rs_hardware_inventory_firmware(
        pci: *mut core::ffi::c_void,
        error: i32,
        records: u32,
        bytes: u32,
    );
    #[cfg(nv_rs_edu_guest)]
    fn vm_verify_open_irq(pci: *mut core::ffi::c_void, mode: u32) -> i32;
}

struct ApiGuard;

impl ApiGuard {
    unsafe fn acquire() -> Self {
        unsafe {
            nv_rs_rm_api_lock();
            Self
        }
    }
}

impl Drop for ApiGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }
}

// The ordinary startup path has no diagnostic callbacks. If configuration
// requests one, return the service error rather than claiming it executed.
struct UnavailableDiagnostics;
impl Diagnostics for UnavailableDiagnostics {
    fn print_node(&mut self, _: &Node) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn configured_timeout(&mut self, _: u64) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn assert_timeout(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn log_yield(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus(0x51) => -12,
        NvStatus::NOT_SUPPORTED => -95,
        _ => -5,
    }
}

/// Configure the first software graph under its operation lock. The caller
/// supplies the real entry point address for the registry trace.
/// # Safety
/// The caller holds the selected adapter's access policy in process context.
/// Lock order is GPU operation, then software manager. Registration, clock
/// reads, current-entry reset, and release do not reenter the manager.
pub unsafe fn configure_timeout(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    caller: u64,
) -> Result<(), i32> {
    unsafe {
        configure_timeout_with(lease, guard, |registry, view| {
            let mut services = ThreadServices::new(UnavailableDiagnostics);
            let mut current = registry
                .enter(0, caller, &mut services)
                .map_err(status_errno)?
                .ok_or(-95)?;
            initialize_timeout(view, &mut current, &mut services)
        })
    }
}

unsafe fn configure_timeout_with(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    configure: impl FnOnce(&thread_state::Registry, device_software::View<'_>) -> Result<(), i32>,
) -> Result<(), i32> {
    unsafe {
        runtime_threads::with_configuration(|registry| {
            device_software::with(lease, guard, |view| {
                match view.record.phase() {
                    timeout_runtime::Phase::Configured => return Ok(()),
                    timeout_runtime::Phase::Fresh => {}
                    _ => return Err(-5),
                }
                configure(registry, view)
            })
            .map_err(|error| error.kernel)?
        })?
    }
}

fn initialize_timeout(
    mut view: device_software::View<'_>,
    current: &mut thread_state::Entry<'_>,
    services: &mut ThreadServices<UnavailableDiagnostics>,
) -> Result<(), i32> {
    let mut product = BuildProduct::current().map_err(|_| -95)?;
    view.initialize_timeout(current, &mut product, services)
        .map_err(|error| match error {
            timeout_runtime::Error::Parent(errno) => errno,
            timeout_runtime::Error::Service(status) => status_errno(status),
            _ => -5,
        })
}

/// Read-only GV100 registers logged for bring-up when the module parameter
/// asks for it: identity, interrupt and engine enables, PTIMER, the FIFO
/// configuration with its PBDMA runlist masks, the 64 device-info words, the
/// local memory range and the control and security words of the PMU, SEC2,
/// FECS and GPCCS Falcons. Each entry is a first offset and a word count.
static INVENTORY: [(u32, u32); 23] = [
    (0x0000_0000, 2),
    (0x0000_0a00, 1),
    (0x0000_0100, 2),
    (0x0000_0140, 2),
    (0x0000_0200, 1),
    (0x0000_1100, 1),
    (0x0000_1140, 1),
    (0x0000_9080, 1),
    (0x0000_9400, 1),
    (0x0000_9410, 1),
    (0x0008_8000, 4),
    (0x0000_2004, 1),
    (0x0000_2390, 16),
    (0x0002_2700, 64),
    (0x0010_0ce0, 1),
    (0x0010_a100, 1),
    (0x0010_a240, 1),
    (0x0008_7100, 1),
    (0x0008_7240, 1),
    (0x0040_9100, 1),
    (0x0040_9240, 1),
    (0x0041_a100, 1),
    (0x0041_a240, 1),
];

/// Diagnostic only. It performs no writes and is not part of initialization.
fn log_register_inventory(lease: &GpuLease) -> Result<(), i32> {
    let mut guard = unsafe { lease.lock_register_io() }?;
    for &(first, count) in INVENTORY.iter() {
        for index in 0..count {
            let offset = first + index * 4;
            let value = guard.read(offset)?;
            unsafe { nv_rs_hardware_inventory_log(guard.pci_token(), offset, value) };
        }
    }
    Ok(())
}

/// Diagnostic only. It performs no writes and is not part of initialization.
fn log_inventory(lease: &GpuLease) -> Result<(), i32> {
    log_register_inventory(lease)?;
    // Report whether the packed firmware container is installed and well
    // formed. Nothing is decoded or sent to the GPU here.
    let guard = unsafe { lease.lock_register_io() }?;
    let pci = guard.pci_token();
    drop(guard);
    let (error, records, bytes) = match unsafe { LoadedPack::request_gv100(pci) } {
        Ok(loaded) => match loaded.pack() {
            Ok(pack) => (0, pack.len(), loaded.size() as u32),
            Err(_) => (-22, 0, 0),
        },
        Err(firmware_pack::Error::Request(error)) => (error, 0, 0),
        Err(firmware_pack::Error::Format(_)) => (-22, 0, 0),
    };
    unsafe { nv_rs_hardware_inventory_firmware(pci, error, records, bytes) };
    Ok(())
}

struct McRegisters<'a>(&'a mut LockedGpuRegisters);
impl nv_rs_core::gpu::registers::RegisterIo for McRegisters<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(offset, value)
    }
}
impl mc_load::Io for McRegisters<'_> {
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
}

/// Note codes logged by the first-open hardware bring-up stages.
const NOTE_MC_RESET: u32 = 0x4d43_0003;
const NOTE_MC_RESET_ENABLE: u32 = 0x4d43_0004;
const NOTE_CE_PREBOND: u32 = 0x5343_0002;
const NOTE_RESET_DIAGNOSTIC: u32 = 0x4d43_00d0;
const NOTE_MC_LOAD: u32 = 0x4d43_0001;
/// The PMC enable word or the bus interrupt mask could not be written back
/// at the end of first-open teardown (or the registers could not be locked
/// for it): the value that PMC enable should have.
const NOTE_RESTORE_FAILED: u32 = 0x4d43_00fe;

/// Services of the first-open engine reset _nv043609rm for the unified
/// first-open stage path. The full reset reaches only the register, delay
/// and bus methods; the partial-reset callees have no provider here.
pub(crate) struct McReset<'a>(pub(crate) &'a mut LockedGpuRegisters);
impl McReset<'_> {
    fn note(&mut self, value: u32) {
        unsafe { nv_rs_bringup_note(self.0.pci_token(), NOTE_RESET_DIAGNOSTIC, value) };
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for McReset<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(offset, value)
    }
}
impl bus_stage::Diagnostics for McReset<'_> {
    fn log(&mut self, _module: u32, location: u32) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn log_status(
        &mut self,
        _module: u32,
        location: u32,
        _status: NvStatus,
    ) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn log_bus_timeout(
        &mut self,
        _module: u32,
        location: u32,
        address: u32,
        detail: u32,
        _bit0: u32,
    ) -> Result<(), NvStatus> {
        self.note(location);
        self.note(address);
        self.note(detail);
        Ok(())
    }
    fn assert_failed(&mut self, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
    fn nv046747(&mut self, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
    fn nv046752(&mut self, _level: u32, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
}
/// The function at OBJBUS+220 uses none of these; StateLoad proper does, and
/// its providers (BAR2 instance block, system-memory flush, GPU+22c8 object)
/// do not exist yet.
impl bus_stage::LoadServices for McReset<'_> {
    fn nv030976(&mut self, _region: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_5c8(&mut self, _region: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_1f80_slot_4e8(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bar2_instance_address(&mut self) -> Result<u64, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bar2_instance_aperture(&mut self) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv039553(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv036619(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_22c8_11d8_present(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv019282(&mut self, _id: u32, _byte: u8) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv019141(&mut self, _id: u32, _byte: u8) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}
impl mc_reset::Services for McReset<'_> {
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    /// Needs the FIFO engine table; only the partial reset asks for it.
    fn fifo_engine_reset_bit(
        &mut self,
        _descriptor: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    /// Needs the constructed timer object; only the partial reset calls it.
    fn timer_slot_180(&mut self, _argument: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    /// _nv018640rm on a bus object as its GV100 constructor leaves it: the
    /// function reads only the interrupt mask word at OBJBUS+668.
    fn bus_slot_220(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let state = bus_stage::State {
            bus_460: 0,
            bus_461: 0,
            bus_467: 0,
            bus_469: 0,
            bus_5e4: 0,
            bus_5e8: 0,
            bus_5f0: 0,
            bus_664: 0,
            bus_668: bus_stage::INTERRUPT_MASK_AT_CONSTRUCT,
            gpu_4dd8: 0,
            gpu_1ec0_4384: 0,
        };
        let (_, status) = bus_stage::load_slot_220(self, state)?;
        Ok(ExecutedStatus::completed(status))
    }
    fn log_status(
        &mut self,
        _module: u32,
        location: u32,
        _status: NvStatus,
    ) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn nv046747(&mut self, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
}
const NOTE_TIMER_INIT: u32 = 0x544d_0001;
const NOTE_TIMER_DIAGNOSTIC: u32 = 0x544d_00d0;

struct TimerInit<'a> {
    registers: &'a mut LockedGpuRegisters,
    clock: crate::clock::LinuxClock,
}
impl nv_rs_core::gpu::registers::RegisterIo for TimerInit<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}
impl timer_init::Io for TimerInit<'_> {
    fn system_time(&mut self) -> Result<timer_init::SystemTime, NvStatus> {
        Ok(self.clock.system_time())
    }
    fn diagnostic(&mut self, event: timer_init::Diagnostic) -> Result<(), NvStatus> {
        let value = match event {
            timer_init::Diagnostic::ControlMessage4e => 0x4e,
            timer_init::Diagnostic::ControlMessage50 => 0x50,
            timer_init::Diagnostic::Assertion50 => 0x1050,
        };
        unsafe { nv_rs_bringup_note(self.registers.pci_token(), NOTE_TIMER_DIAGNOSTIC, value) };
        Ok(())
    }
}

/// GV100 timer StateInitLocked _nv059663rm. The timer object is not
/// constructed here: its byte 24e is the value the GV100 property initializer
/// _nv005844rm selects (clear) and its busy word starts at zero as the
/// original constructor leaves it.
fn timer_init_locked(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<NvStatus, i32> {
    let selection = unsafe {
        device_software::with(lease, guard, |view| {
            view.parent.with_image(|image| timer_init::Selection {
                gpu_90b: image[0x90b] != 0,
                timer_24e: false,
                gpu_998: image[0x998] != 0,
                gpu_69e4: u32::from_le_bytes([
                    image[0x69e4],
                    image[0x69e5],
                    image[0x69e6],
                    image[0x69e7],
                ]),
                gpu_e01: image[0xe01] != 0,
            })
        })
    }
    .map_err(|error| error.kernel)??;
    let mut state = timer_init::InitState::from_owner(0);
    let mut io = TimerInit {
        registers: guard,
        clock: crate::clock::LinuxClock,
    };
    timer_init::initialize_locked(&mut io, &mut state, &selection)
        .map(|executed| executed.status())
        .map_err(status_errno)
}

/// Note codes of the BAR2 bring-up level.
const NOTE_BAR2_STAGE: u32 = 0x4232_0001;
const NOTE_BAR2_BLOCK: u32 = 0x4232_0002;
const NOTE_BAR2_SELF_MAP: u32 = 0x4232_0003;
const NOTE_BAR2_PRAMIN: u32 = 0x4232_0004;
const NOTE_BAR2_VERIFY: u32 = 0x4232_0005;
const NOTE_BAR2_TEARDOWN: u32 = 0x4232_0006;

/// Placement notes. 0x10 to 0x17 carry the register words the placement is
/// computed from, in the order of `placement_register`; the fault-buffer
/// words are the value of the last read.
const NOTE_PLACEMENT_INPUT: u32 = 0x4232_0010;
const NOTE_PLACEMENT_CLASS: u32 = 0x4232_0018;
const NOTE_PLACEMENT_HIDDEN_LIMIT: u32 = 0x4232_0020;
/// Addresses are noted in 4 KiB pages.
const NOTE_PLACEMENT_RESERVED_BASE: u32 = 0x4232_0021;
const NOTE_PLACEMENT_RESERVED_SIZE: u32 = 0x4232_0022;
const NOTE_PLACEMENT_COMPTAG_STORE: u32 = 0x4232_0023;
const NOTE_PLACEMENT_MMU_READ_PAGE: u32 = 0x4232_0024;
const NOTE_PLACEMENT_MMU_WRITE_PAGE: u32 = 0x4232_0025;
const NOTE_PLACEMENT_FLUSH_PAGE: u32 = 0x4232_0026;
const NOTE_PLACEMENT_TEST_PAGE: u32 = 0x4232_0027;
const NOTE_PLACEMENT_WPR_SIZED: u32 = 0x4232_0028;
/// Base of the internal heap region with the cross-object sizes taken as
/// zero, which is the highest base the original can have.
const NOTE_PLACEMENT_INTERNAL_BASE: u32 = 0x4232_0029;
const NOTE_PLACEMENT_REFUSAL: u32 = 0x4232_002f;
/// Refusal reasons of the placement (value of `NOTE_PLACEMENT_REFUSAL`).
const REFUSAL_NOT_3D_CONTROLLER: u32 = 1;
const REFUSAL_REGISTER_WORD: u32 = 2;
/// Detail: `placement_error_code`.
const REFUSAL_PLACEMENT: u32 = 3;
/// The placement registers in note order. A match and not a table: the
/// module must not reference statics through the GOT.
const fn placement_register(index: usize) -> u32 {
    match index {
        0 => placement::FRAMEBUFFER_RANGE,
        1 => placement::ACCESS_COUNTER_ENTRIES,
        2 => FAULT_BUFFER_0_SIZE,
        3 => FAULT_BUFFER_1_SIZE,
        4 => placement::FIFO_CHANNELS,
        5 => placement::COPY_ENGINE_0_CAPABILITIES,
        6 => placement::LTC_GEOMETRY,
        _ => placement::LTC_COUNT,
    }
}
const FAULT_BUFFER_0_SIZE: u32 = 0x10_0e34;
const FAULT_BUFFER_1_SIZE: u32 = 0x10_0e48;
/// PCI configuration word 8 (revision and class code) in the BAR0 mirror.
const PCI_CLASS_REGISTER: u32 = 0x8_8008;
const PRAMIN_WINDOW_REGISTER: u32 = 0x1700;

struct Bar2Io<'a> {
    registers: &'a mut LockedGpuRegisters,
    default_us: u32,
    deadline_ns: u64,
}
impl bar2_setup::Io for Bar2Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::read32(self.registers, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::write32(self.registers, offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        crate::bar2_io::read32(self.registers.pci_token(), offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        crate::bar2_io::write32(self.registers.pci_token(), offset, value)
    }
    /// The mapping is uncached, so stores are not buffered.
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        self.deadline_ns = crate::clock::LinuxClock
            .monotonic_ns()
            .saturating_add(u64::from(self.default_us) * 1000);
    }
    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        if crate::clock::LinuxClock.monotonic_ns() < self.deadline_ns {
            NvStatus::OK
        } else {
            bar2_setup::TIMEOUT
        }
    }
    /// The memory system's level-2 cache service (_nv041683rm) is not
    /// implemented, so the pattern test stops at its first use.
    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

/// Register access of the placement chain. It remembers the first and the
/// last value read from each placement register.
struct PlacementIo<'a> {
    registers: &'a mut LockedGpuRegisters,
    first: [Option<u32>; 8],
    last: [u32; 8],
}
impl nv_rs_core::gpu::registers::RegisterIo for PlacementIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = nv_rs_core::gpu::registers::RegisterIo::read32(self.registers, offset)?;
        let mut index = 0;
        while index < 8 {
            if placement_register(index) == offset {
                self.first[index].get_or_insert(value);
                self.last[index] = value;
            }
            index += 1;
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::write32(self.registers, offset, value)
    }
}
impl nv_rs_core::gpu::gmmu_fault_buffer_size::Services for PlacementIo<'_> {
    /// Only the rewrite form of _nv040937rm logs; its predicates are clear here.
    fn log(&mut self, _module: u32, _location: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv046745(&mut self, _line: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

fn placement_error_code(error: placement::Error) -> u32 {
    match error {
        placement::Error::Asserted(line) => 0x1000_0000 | line,
        placement::Error::Status(status) => 0x2000_0000 | status,
        placement::Error::Levels(error) => 0x3000_0000 | (bar2_error_code(error) & 0xff),
        placement::Error::Regions => 0x4000_0000,
        placement::Error::NoSpace => 0x5000_0000,
        placement::Error::Capacity => 0x6000_0000,
        placement::Error::Foreign => 0x7000_0000,
        placement::Error::Register(status) => 0x8000_0000 | status.0,
    }
}

/// The first-open placement from the registers of this board, read in the
/// original order: LTC count and framebuffer range (region table,
/// _nv043988rm), LTC geometry (_nv045238rm), then the hidden-range chain of
/// _nv039316rm, which also rewrites the two fault-buffer size registers with
/// bit 30 set as _nv040937rm does. Those two registers are written back
/// afterwards if that changed them.
///
/// Refused, with the reason noted: a board whose PCI base/sub-class is neither
/// 3D controller (`0x030200`, headless Tesla V100) nor VGA controller
/// (`0x030000`, display-equipped Quadro GV100 / TITAN V), a register word with
/// the PRI error signature, and every input for which the original asserts or
/// fails. On `0x030000` boards with display not fused off (`0x21c04` bit 0 == 0),
/// `first_open_with_display` adds the 64 KiB `DisplayInstanceMemory` prefix
/// (`_nv037477rm`), any active `VGA_WORKSPACE_BASE` (`0x625f04`) reservation
/// (`_nv060370rm` / `_nv044084rm`), and the 4-head ISO internal-heap
/// reservation (`_nv043815rm`).
/// Assumed and not checked here: no registry override of the original
/// (RMBug1848110War, RMBar2ApertureSizeMB, RMSetMmuDummyPageSize,
/// OverrideFbSize, instance-location overrides), the GV100 defaults of the
/// objects this path does not construct (`HiddenConfig::GV100_FIRST_OPEN`),
/// and no retired page inside the top of the internal heap region.
#[inline(never)]
fn compute_placement(
    guard: &mut LockedGpuRegisters,
    verified_display: Option<placement::VerifiedDisplayClass>,
) -> Result<placement::Placement, i32> {
    let pci = guard.pci_token();
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let refuse = |reason, detail| {
        note(NOTE_PLACEMENT_REFUSAL, reason);
        note(NOTE_PLACEMENT_REFUSAL, detail);
        note(NOTE_BAR2_STAGE, 0xffff_0001);
        Err(-95)
    };
    let verified = match verified_display {
        Some(v) => v,
        None => match placement::verify_vga_display_class(guard.read(PCI_CLASS_REGISTER), || {
            guard.read(placement::DISPLAY_FUSE)
        }) {
            Ok(v) => v,
            Err(placement::DisplayVerifyError::BadRegisterWord(reg)) => {
                return refuse(REFUSAL_REGISTER_WORD, reg);
            }
            Err(placement::DisplayVerifyError::Io { errno, .. }) => return Err(errno),
        },
    };
    let class = verified.pci_class;
    note(NOTE_PLACEMENT_CLASS, class);
    let base_class = class >> 8;
    if base_class != 0x03_0200 && base_class != 0x03_0000 {
        return refuse(REFUSAL_NOT_3D_CONTROLLER, class);
    }
    // Reuse the VGA display classification verified during pre_init before mc_reset /
    // mc_load ran so display-aware placement is always consistent with PDISP state.
    let (display, vga_workspace) = match verified.vga_display_present {
        Some(true) => {
            let vga = guard.read(placement::VGA_WORKSPACE_BASE)?;
            if vga == u32::MAX || vga >> 20 == 0xbad {
                return refuse(REFUSAL_REGISTER_WORD, placement::VGA_WORKSPACE_BASE);
            }
            (Some(placement::DisplayReservation::GV100), Some(vga))
        }
        Some(false) | None => (None, None),
    };
    let mut io = PlacementIo {
        registers: guard,
        first: [None; 8],
        last: [0; 8],
    };
    let read = |io: &mut PlacementIo, offset| {
        nv_rs_core::gpu::registers::RegisterIo::read32(io, offset).map_err(|_| -5)
    };
    let ltc_count = read(&mut io, placement::LTC_COUNT)?;
    let framebuffer_range = read(&mut io, placement::FRAMEBUFFER_RANGE)?;
    let ltc_geometry = read(&mut io, placement::LTC_GEOMETRY)?;
    let hidden =
        placement::hidden_aperture_bytes(&mut io, placement::HiddenConfig::GV100_FIRST_OPEN);
    let (first, last) = (io.first, io.last);
    // _nv040937rm leaves bit 30 set; this path leaves the registers as found.
    let mut index = 2;
    while index < 4 {
        if let Some(found) = first[index] {
            if found != last[index] {
                guard.write(placement_register(index), found)?;
            }
        }
        index += 1;
    }
    // A read the PRI hub rejected returns 0xbadXXXXX.
    let mut rejected = None;
    let mut index = 0;
    while index < 8 {
        note(NOTE_PLACEMENT_INPUT + index as u32, last[index]);
        if first[index].is_some() && last[index] >> 20 == 0xbad && rejected.is_none() {
            rejected = Some(placement_register(index));
        }
        index += 1;
    }
    if let Some(register) = rejected {
        return refuse(REFUSAL_REGISTER_WORD, register);
    }
    let computed = hidden.and_then(|hidden_bytes| {
        placement::first_open_with_display(
            placement::Inputs {
                framebuffer_range,
                hidden_bytes,
                ltc_geometry,
                ltc_count,
                workaround: false,
                attribute_bytes: 0,
                other_heap_bytes: 0,
            },
            display,
            vga_workspace,
        )
    });
    let computed = match computed {
        Ok(computed) => computed,
        Err(error) => return refuse(REFUSAL_PLACEMENT, placement_error_code(error)),
    };
    let pages = |address: u64| (address >> 12) as u32;
    note(
        NOTE_PLACEMENT_HIDDEN_LIMIT,
        computed.ranges.hidden_limit as u32,
    );
    note(NOTE_PLACEMENT_RESERVED_BASE, pages(computed.reserved_base));
    note(NOTE_PLACEMENT_RESERVED_SIZE, computed.reserved_size as u32);
    note(
        NOTE_PLACEMENT_COMPTAG_STORE,
        computed.comptag_store.map_or(0, pages),
    );
    note(NOTE_PLACEMENT_MMU_READ_PAGE, pages(computed.mmu_read_page));
    note(
        NOTE_PLACEMENT_MMU_WRITE_PAGE,
        pages(computed.mmu_write_page),
    );
    note(NOTE_PLACEMENT_FLUSH_PAGE, pages(computed.flush_page));
    note(NOTE_PLACEMENT_TEST_PAGE, pages(computed.test_page));
    note(
        NOTE_PLACEMENT_WPR_SIZED,
        computed.later_wpr_sized_request.map_or(0xffff_ffff, pages),
    );
    note(NOTE_PLACEMENT_INTERNAL_BASE, pages(computed.internal_base));
    Ok(computed)
}

fn bar2_error_code(error: bar2_setup::Error) -> u32 {
    match error {
        bar2_setup::Error::Unsupported => 1,
        bar2_setup::Error::Layout => 2,
        bar2_setup::Error::Address => 3,
        bar2_setup::Error::Window(_) => 4,
        bar2_setup::Error::Verify(_) => 5,
        bar2_setup::Error::Register(status) => 0x1000_0000 | status.0,
        bar2_setup::Error::Timeout(wait) => 0x2000_0000 | wait.line(),
        bar2_setup::Error::Wait(wait, _) => 0x3000_0000 | wait.line(),
        bar2_setup::Error::Cache(status) => 0x5000_0000 | status.0,
    }
}

/// Levels 5 to 9 when they run with BAR2 bound, and their results.
struct Upper<'a> {
    firmware: Option<&'a Result<LoadedPack, crate::firmware_pack::Error>>,
    /// The level asked for: 7, 8 or 9.
    level: u32,
    /// Whether `upper_levels` was reached.
    ran: bool,
    nvdec: Option<Result<(), i32>>,
    fifo: Option<Result<(), i32>>,
    graphics: Option<Result<(), i32>>,
    acr: Option<Result<(), i32>>,
    pmu: Option<Result<(), i32>>,
    runtime_retirement: Option<bar1_bringup::RuntimeRetirement>,
}

/// Levels 5 and 6 inside the BAR2 step, with level 7, level 8 or level 9.
///
/// Level 7 runs Graphics InitLocked, StateLoad and StateUnload
/// (`gr_bringup`) between the host load and the host unload of level 6, on
/// the heap as level 6 has it alone. No ACR routine is called at level 7.
///
/// Level 8 is the ACR level and does not run the Graphics level: the
/// requests the original makes before the runlist buffers come first on the
/// heap model (`acr_bringup::place_first`); when they cannot be made, level 6
/// runs on the heap as it does alone and level 8 refuses.
///
/// Level 9 places the same requests and then runs the ACR level between the
/// host load and the host unload of level 6, with `pmu_bringup` inside it
/// between the ACR load and the ACR unload: the host stays loaded and the
/// regions stay set while Graphics is loaded and the firmware processors are
/// started, as in the original.
#[inline(never)]
fn upper_levels(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    plan: &bar2_setup::Plan,
    computed: &placement::Placement,
    upper: &mut Upper<'_>,
) -> Option<bar1_bringup::RuntimeRetirement> {
    let pci = guard.pci_token();
    upper.ran = true;
    let acr = upper.level >= 8;
    let top_not_run = |pci| {
        if acr {
            acr_bringup::not_run(pci);
            if upper.level >= 9 {
                pmu_bringup::not_run(pci);
            }
        } else {
            gr_bringup::not_run(pci);
        }
    };
    let Some(firmware) = upper.firmware else {
        top_not_run(pci);
        return None;
    };
    let nvdec = nvdec_bringup::run(lease, guard, firmware);
    upper.nvdec = Some(nvdec.map(|_| ()));
    let Ok(nvdec_present) = nvdec else {
        unsafe { nv_rs_bringup_note(pci, fifo_bringup::NOTE_STAGE, fifo_bringup::STAGE_NOT_RUN) };
        top_not_run(pci);
        return None;
    };
    let mut heap = computed.heap_after_test().ok();
    if !acr {
        let mut graphics = gr_bringup::Level::new(lease, firmware, computed);
        let fifo = fifo_bringup::run(lease, guard, heap, Some(&mut graphics));
        upper.fifo = Some(fifo.map(|_| ()));
        // The host load did not complete, so the level was not called.
        upper.graphics = Some(graphics.result.unwrap_or_else(|| {
            gr_bringup::not_run(pci);
            Err(-95)
        }));
        return None;
    }
    let mut placed = None;
    if let Some((after, first)) = heap
        .as_ref()
        .and_then(|model| acr_bringup::place_first(pci, model, nvdec_present))
    {
        heap = Some(after);
        placed = Some(first);
    }
    if upper.level >= 9 {
        let mut level = pmu_bringup::Level {
            lease,
            firmware,
            plan,
            computed,
            placed,
            acr: None,
            result: None,
            runtime_retirement: None,
            skip_reset: None,
            falcons_started: false,
        };
        let fifo = fifo_bringup::run(lease, guard, heap, Some(&mut level));
        upper.fifo = Some(fifo.map(|_| ()));
        level.post_unload(guard);
        // Without a completed host load neither level was called.
        upper.acr = Some(level.acr.unwrap_or_else(|| {
            acr_bringup::not_run(pci);
            Err(-95)
        }));
        upper.pmu = Some(level.result.unwrap_or_else(|| {
            pmu_bringup::not_run(pci);
            Err(-95)
        }));
        return level.runtime_retirement;
    }
    let fifo = fifo_bringup::run(lease, guard, heap, None);
    upper.fifo = Some(fifo.map(|_| ()));
    match fifo {
        Ok(after) => {
            upper.acr = Some(acr_bringup::run(
                lease,
                guard,
                firmware,
                plan,
                computed.comptag_store,
                after,
                placed,
                None,
            ));
        }
        Err(_) => acr_bringup::not_run(pci),
    }
    None
}

/// Bring-up level 4: the BAR2 part of the GV100 KernelBus InitLocked body
/// (_nv039592rm) on the placement computed from this board's registers
/// (`compute_placement`), a read of the first page-directory words through
/// the new BAR2 mapping and through PRAMIN, then the unbind tail and the
/// saved window. Framebuffer words it wrote stay written. On success it
/// returns the heap model after the test page was released, from which a
/// later level places its own requests.
///
/// With `upper`, levels 5 to 8 run while the space is bound, between the
/// read-back diagnostics and the unbind tail, as the original has BAR2 bound
/// from KernelBus InitLocked on. The register accesses of each level are the
/// same either way.
///
/// With `bar1` (module parameter `bringup_bar1`), the BAR1 option
/// (`bar1_bringup::run`) follows while the space is still bound, and its
/// result is stored there. Without it no BAR1 access is made and the
/// function is as it was for levels 4 to 9.
#[inline(never)]
fn bar2_diag_verify(
    pci: *mut core::ffi::c_void,
    io: &mut Bar2Io<'_>,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
) {
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let offset = plan.page_levels_va() as u32;
    for word in [offset, offset + 4] {
        match bar2_setup::Io::bar2_read32(io, word) {
            Ok(value) => note(NOTE_BAR2_SELF_MAP, value),
            Err(status) => note(NOTE_BAR2_SELF_MAP, 0x8000_0000 | status.0),
        }
    }
    let directory = plan.page_directory();
    let through_pramin =
        bar2_setup::Io::write32(io, PRAMIN_WINDOW_REGISTER, (directory >> 16) as u32).and_then(
            |()| {
                let low = bar2_setup::Io::read32(io, 0x70_0000 + (directory & 0xffff) as u32)?;
                let high = bar2_setup::Io::read32(io, 0x70_0004 + (directory & 0xffff) as u32)?;
                Ok((low, high))
            },
        );
    match through_pramin {
        Ok((low, high)) => {
            note(NOTE_BAR2_PRAMIN, low);
            note(NOTE_BAR2_PRAMIN, high);
        }
        Err(status) => note(NOTE_BAR2_PRAMIN, 0x8000_0000 | status.0),
    }
    *window = pramin::Window::new();
    let verified = bar2_setup::set_default_window(io, window, plan)
        .and_then(|()| bar2_setup::verify(io, window, plan));
    note(
        NOTE_BAR2_VERIFY,
        match verified {
            Ok(()) => 0,
            Err(error) => bar2_error_code(error),
        },
    );
}

#[inline(never)]
fn bar2_setup_run(
    pci: *mut core::ffi::c_void,
    io: &mut Bar2Io<'_>,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
) -> Result<(), bar2_setup::Error> {
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let mut outcome = bar2_setup::set_default_window(io, window, plan);
    note(NOTE_BAR2_STAGE, 0x0001_0000 | u32::from(outcome.is_err()));
    if outcome.is_ok() {
        outcome = bar2_setup::setup_gpu_va_space(io, window, plan);
        note(NOTE_BAR2_STAGE, 0x0002_0000 | u32::from(outcome.is_err()));
    }
    if outcome.is_ok() {
        outcome = bar2_setup::commit(io, window, plan);
        note(NOTE_BAR2_STAGE, 0x0003_0000 | u32::from(outcome.is_err()));
    }
    outcome
}

pub(super) fn bar1_diagnostic_status(
    bar2_setup: Result<(), bar2_setup::Error>,
    runtime_retirement: Result<(), i32>,
) -> Result<(), i32> {
    bar2_setup.map_err(|_| -95).and(runtime_retirement)
}

fn finish_stage_teardown(
    runtime_retirement: Option<bar1_bringup::RuntimeRetirement>,
    teardown: impl FnOnce() -> Result<(), i32>,
) -> Result<(), i32> {
    let teardown_result = teardown();
    if let Some(retirement) = runtime_retirement {
        return retirement.startup.and(Err(retirement.error));
    }
    teardown_result
}

#[inline(never)]
fn bar2_default_us(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<u32, i32> {
    unsafe {
        device_software::with(lease, guard, |mut view| {
            view.with_timeout_data(|data| data.default_us)
        })
    }
    .map_err(|error| error.kernel)?
    .map_err(|_| -95)
}

#[inline(never)]
fn bar2_run_and_verify(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    default_us: u32,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
) -> Result<(), bar2_setup::Error> {
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let mut io = Bar2Io {
        registers: guard,
        default_us,
        deadline_ns: 0,
    };
    let outcome = bar2_setup_run(pci, &mut io, window, plan);
    if let Err(error) = outcome {
        note(NOTE_BAR2_STAGE, bar2_error_code(error));
    }
    if let Ok(block) = bar2_setup::Io::read32(&mut io, 0x1714) {
        note(NOTE_BAR2_BLOCK, block);
    }
    if outcome.is_ok() {
        bar2_diag_verify(pci, &mut io, window, plan);
    }
    outcome
}

#[inline(never)]
fn bar2_bringup(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    verified_display: Option<placement::VerifiedDisplayClass>,
    upper: Option<&mut Upper<'_>>,
    bar1: Option<&mut Option<Result<(), i32>>>,
) -> Result<Option<placement::InternalHeap<4>>, i32> {
    let pci = guard.pci_token();
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let default_us = bar2_default_us(lease, guard)?;
    recover_pramin_window(pci, guard)?;
    let saved_window = guard.read(PRAMIN_WINDOW_REGISTER)?;
    let computed = compute_placement(guard, verified_display)?;
    let inputs = bar2_setup::Inputs {
        visible_limit: computed.ranges.visible_limit,
        hidden_base: computed.ranges.hidden_base,
        hidden_limit: computed.ranges.hidden_limit,
        rm_aperture_limit: placement::DEFAULT_RM_APERTURE_LIMIT,
        // `bar2_setup::Plan` places [BAR1_inst, BAR2_inst, PD, PT] starting at
        // `reserved_base`. On display-enabled GV100 SKUs, DisplayInstanceMemory
        // precedes BAR1_inst inside `[computed.reserved_base .. bar1_instance_block())`;
        // on headless Tesla V100 `layout.bar1_instance == 0` so this is identical.
        reserved_base: computed.bar1_instance_block(),
        // _nv039600rm: MemoryManager+830 megabytes less 1 MiB.
        default_window: (computed.megabytes << 20) - 0x10_0000,
        flush_page: computed.flush_page,
        verify_page: computed.test_page,
    };
    let plan = match bar2_setup::Plan::new(inputs) {
        Ok(plan) => plan,
        Err(error) => {
            note(NOTE_BAR2_STAGE, 0xffff_0002);
            note(NOTE_BAR2_STAGE, bar2_error_code(error));
            return Err(-95);
        }
    };
    let mapped = unsafe { nv_rs_pci_bar2_map(pci, plan.bar2_mapping_bytes()) };
    if mapped != 0 {
        note(NOTE_BAR2_STAGE, 0xffff_0003);
        return Err(mapped);
    }
    let mut window = pramin::Window::new();
    let outcome = bar2_run_and_verify(pci, guard, default_us, &mut window, &plan);
    let runtime_retirement = match (upper, &outcome) {
        (Some(upper), Ok(())) => {
            upper.runtime_retirement = upper_levels(lease, guard, &plan, &computed, upper);
            upper.runtime_retirement
        }
        _ => None,
    };
    if let Some(bar1) = bar1 {
        let retired = runtime_retirement.map_or(Ok(()), |retirement| Err(retirement.error));
        *bar1 = Some(match bar1_diagnostic_status(outcome, retired) {
            Ok(()) => bar1_bringup::run(guard, &plan, &computed, default_us),
            Err(error) => {
                bar1_bringup::not_run(pci);
                Err(error)
            }
        });
    }
    teardown_bar2(
        guard,
        default_us,
        saved_window,
        &mut window,
        &plan,
        runtime_retirement,
    )?;
    outcome.map_err(|_| -5)?;
    Ok(computed.heap_after_test().ok())
}

#[inline(never)]
fn teardown_bar2(
    guard: &mut LockedGpuRegisters,
    default_us: u32,
    saved_window: u32,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
    runtime_retirement: Option<bar1_bringup::RuntimeRetirement>,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut io = Bar2Io {
        registers: guard,
        default_us,
        deadline_ns: 0,
    };
    let torn_down = if runtime_retirement.is_some() {
        bar2_setup::unbind_checked(&mut io)
    } else {
        bar2_setup::teardown(&mut io, window, plan)
    };
    let status = torn_down.map_or_else(bar2_error_code, |()| 0);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_BAR2_TEARDOWN, status);
        nv_rs_pci_bar2_unmap(pci);
    }
    let restored = if crate::gpu::pramin_verify_restore(
        pci,
        guard,
        saved_window,
        |g, w| g.write(PRAMIN_WINDOW_REGISTER, w).is_ok(),
        |g| g.read(PRAMIN_WINDOW_REGISTER).ok(),
    ) {
        Ok(())
    } else {
        Err(-5)
    };
    #[cfg(not(nv_rs_edu_guest))]
    if let (Ok(()), Some(retirement)) = (torn_down, runtime_retirement) {
        unsafe { crate::rmapi_node::confirm_runtime_bar2_disabled(retirement.slot) };
    }
    restored.and(torn_down.map_err(|_| -5))
}

/// Unified owner of the GPU lock interval and hardware bring-up stages for
/// the unicast first-open stage wrappers (`stage::pre_init` / `_nv031503rm`,
/// `stage::init` / `_nv031501rm`, `stage::load` / `_nv031502rm`) and teardown.
///
/// The original takes every GPU lock for the INIT module. This owner takes
/// the selected GPU's operation mutex while the caller holds the RM API lock.
///
/// `level == 0` keeps the default no-write gate: `stage::pre_init` runs the
/// retained GPU image sanity check and stops at `state_pre_init` with
/// `NvStatus::NOT_SUPPORTED` (`-EOPNOTSUPP`), performing zero register writes.
///
/// `level >= 1` (selected by `bringup=1..=9` or `runtime_engines=1` which sets
/// `level = 9`) executes the real GV100 hardware bring-up stages through the
/// faithful unicast stage pipeline:
/// - `stage::pre_init` (`_nv031503rm`): sanity gate, cold-POST VBIOS PMU
///   Devinit (`_nv031121rm` / `_nv000283rm`) if `0x2240c` bit 1 is clear,
///   PMC/BUS register save, and pre-stage engine reset (`_nv043609rm`,
///   level >= 3).
/// - `stage::init` (`_nv031501rm`): `OBJMC` engine enable (`mc_load::load`)
///   and `OBJTMR` `StateInitLocked` (`timer_init_locked`, level >= 2).
/// - `stage::load` (`_nv031502rm`): `KernelBus` BAR2 setup (`bar2_bringup`,
///   level >= 4), Levels 5–9 (`nvdec_bringup`, `fifo_bringup`, `gr_bringup` +
///   golden GR context, `acr_bringup`, `pmu_bringup` + SEC2/FECS/GPCCS),
///   `bar1_bringup` (when `bringup_bar1=1` or persistent `run_runtime_hold`
///   when `runtime_engines=1`), reverse-order engine unload, and the faithful
///   `stage::load` tail (`gpu_e01`, `nv038618`, `gpu_4de7_and_52f9`,
///   `link_encryption`, `attach_mask`, `set_system_encryption`,
///   `record_init_status`).
/// - `teardown()`: optional post-bring-up inventory pass, unconditional
///   `PMC_ENABLE` / `BUS_INTR_EN_0` restore, and ACR WPR region check.
struct StageOwner<'a> {
    lease: &'a GpuLease,
    guard: Option<LockedGpuRegisters>,
    firmware: Option<Result<LoadedPack, firmware_pack::Error>>,
    level: u32,
    runtime: bool,
    inventory: bool,
    bar1_option: bool,
    pci_token: *mut core::ffi::c_void,
    probed_gpu: stage::ProbedGpu,
    verified_display: Option<placement::VerifiedDisplayClass>,
    gpu_1f70_190a: Option<bool>,
    gpu_52fc: bool,
    gpu_6d29: bool,
    gpu_e01: bool,
    gpu_4de7_and_52f9: bool,
    system_encryption: bool,
    saved_regs: Option<(u32, u32)>,
    mc_reset_status: Option<Result<NvStatus, NvStatus>>,
    mc_load_status: Option<Result<NvStatus, NvStatus>>,
    timer_status: Option<Result<NvStatus, i32>>,
    bar2_result: Option<Result<Option<placement::InternalHeap<4>>, i32>>,
    nvdec_result: Option<Result<(), i32>>,
    fifo_result: Option<Result<(), i32>>,
    graphics_result: Option<Result<(), i32>>,
    acr_result: Option<Result<(), i32>>,
    pmu_result: Option<Result<(), i32>>,
    runtime_retirement: Option<bar1_bringup::RuntimeRetirement>,
    bar1_result: Option<Result<(), i32>>,
    upper_ran: bool,
    stage_errno: Option<i32>,
}

impl<'a> StageOwner<'a> {
    fn new(
        lease: &'a GpuLease,
        firmware: Option<Result<LoadedPack, firmware_pack::Error>>,
        level: u32,
        runtime: bool,
        inventory: bool,
        bar1_option: bool,
    ) -> Self {
        Self {
            lease,
            guard: None,
            firmware,
            level,
            runtime,
            inventory,
            bar1_option,
            pci_token: core::ptr::null_mut(),
            probed_gpu: stage::ProbedGpu {
                gpu_id: 0,
                init_attempted: false,
                init_status: NvStatus::OK,
            },
            verified_display: None,
            gpu_1f70_190a: None,
            gpu_52fc: false,
            gpu_6d29: false,
            gpu_e01: false,
            gpu_4de7_and_52f9: false,
            system_encryption: false,
            saved_regs: None,
            mc_reset_status: None,
            mc_load_status: None,
            timer_status: None,
            bar2_result: None,
            nvdec_result: None,
            fifo_result: None,
            graphics_result: None,
            acr_result: None,
            pmu_result: None,
            runtime_retirement: None,
            bar1_result: None,
            upper_ran: false,
            stage_errno: None,
        }
    }

    fn note_status(pci: *mut core::ffi::c_void, code: u32, status: Result<NvStatus, NvStatus>) {
        let value = match status {
            Ok(status) => status.0,
            Err(status) => 0x8000_0000 | status.0,
        };
        unsafe { nv_rs_bringup_note(pci, code, value) };
    }

    #[inline(never)]
    fn run_pre_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        self.pci_token = guard.pci_token();
        // Original _nv000790rm pre-stage order:
        // 1. PTIMER InitLocked (line 649) so PTIMER ticks for Devinit delays.
        // 2. Cold-POST via VBIOS PMU Devinit (_nv000283rm, line 741) if 0x2240c bit 1 is clear.
        // 3. Engine reset (_nv043609rm, step 15 A.4).
        #[cfg(not(nv_rs_edu_guest))]
        {
            let pre_devinit = guard.read(nv_rs_core::gpu::vbios_devinit::REG_DEVINIT_COMPLETED);
            let verified_cold_reset =
                matches!(pre_devinit, Ok(w) if crate::gpu::is_verified_cold_reset_word(w));
            let needs_cold_post = matches!(
                pre_devinit
                    .ok()
                    .and_then(nv_rs_core::gpu::vbios_devinit::decode_devinit_posted_word),
                Some(false)
            );
            if needs_cold_post {
                let _ = timer_init_locked(self.lease, guard);
                crate::devinit_bringup::cold_post_if_needed(guard, self.firmware.as_ref());
            }
            if verified_cold_reset {
                guard.retire_gv100_recovery_after_verified_reset();
            }
        }
        let image_fields = unsafe {
            device_software::with(self.lease, guard, |view| {
                view.parent.with_image(|image| {
                    let word = |at: usize| {
                        u32::from_le_bytes([image[at], image[at + 1], image[at + 2], image[at + 3]])
                    };
                    (
                        image[0x52fc] != 0,
                        image[0x6d29] != 0,
                        image[0xe01] != 0,
                        image[0x4de7] != 0 && image[0x52f9] != 0,
                        word(0xca4),
                        word(0x69e4),
                        word(0xdec),
                    )
                })
            })
        };
        let (gpu_52fc, gpu_6d29, gpu_e01, gpu_4de7_and_52f9, gpu_id, gpu_69e4, gpu_dec) =
            match image_fields {
                Ok(Ok(fields)) => fields,
                Ok(Err(errno)) => {
                    self.stage_errno = Some(errno);
                    return Err(NvStatus(0x40));
                }
                Err(error) => {
                    self.stage_errno = Some(error.kernel);
                    return Err(NvStatus(0x40));
                }
            };
        self.gpu_52fc = gpu_52fc;
        self.gpu_6d29 = gpu_6d29;
        self.gpu_e01 = gpu_e01;
        self.gpu_4de7_and_52f9 = gpu_4de7_and_52f9;
        self.probed_gpu.gpu_id = gpu_id;
        // On VGA-class GV100 boards with display not fused off (`0x21c04` bit 0 == 0),
        // stock 580.178.04 instantiates OBJDISP (`gpu+0x1f70`) with `+0x190a == 0`,
        // keeping `PMC_ENABLE` bit 30 (`PDISP`) enabled across `mc_reset` and `mc_load`.
        // Verify PCI class and (for VGA) display fuse once before mutating any engine
        // state, failing closed on unreadable/PRI-error registers so PDISP is never
        // cleared on a display-equipped board, and reuse the verified result in
        // `compute_placement`.
        #[cfg(not(nv_rs_edu_guest))]
        {
            let verified_display =
                match placement::verify_vga_display_class(guard.read(PCI_CLASS_REGISTER), || {
                    guard.read(placement::DISPLAY_FUSE)
                }) {
                    Ok(v) => v,
                    Err(err) => {
                        self.stage_errno = Some(err.errno());
                        return Err(NvStatus(0x40));
                    }
                };
            self.verified_display = Some(verified_display);
            self.gpu_1f70_190a = verified_display.mc_gpu_1f70_190a();
        }
        let saved = match guard.read(mc_load::PMC_ENABLE) {
            Ok(v) => v,
            Err(errno) => {
                self.stage_errno = Some(errno);
                return Err(NvStatus(0x40));
            }
        };
        let saved_bus_mask = match guard.read(bus_stage::BUS_INTR_EN_0) {
            Ok(v) => v,
            Err(errno) => {
                self.stage_errno = Some(errno);
                return Err(NvStatus(0x40));
            }
        };
        self.saved_regs = Some((saved, saved_bus_mask));
        if self.level >= 3 && unsafe { nv_rs_runtime_engines() } {
            // CEs were left disabled with another PCE2LCE map (warm handoff, #134): bond the
            // bring-up record (#500) before they run. If it does not read back, stop here,
            // before the engine reset releases the CEs; teardown restores the saved
            // NV_PMC_ENABLE, which has every CE bit clear, so they stay held.
            // With nvlink=0 it still repairs a half-written map left by an earlier failed step.
            match nv_rs_core::gpu::nvlink_gv100::prebond_gv100_ce_pce2lce(guard, unsafe {
                nv_rs_nvlink_enabled()
            }) {
                Ok(false) => {}
                Ok(true) => unsafe { nv_rs_bringup_note(self.pci_token, NOTE_CE_PREBOND, 1) },
                Err(status) => {
                    unsafe { nv_rs_bringup_note(self.pci_token, NOTE_CE_PREBOND, 2) };
                    return Err(status);
                }
            }
        }
        if self.level >= 3 {
            let mut state = mc_reset::State {
                gpu_96c: 0,
                gpu_de8: 0,
                mc_1c0: 0,
                kernel_bif_2358: 0,
                intr_16d0: 0,
            };
            let reset = mc_reset::reset_engines(
                &mut McReset(guard),
                mc_reset::Inputs {
                    gpu_1f70_190a: self.gpu_1f70_190a,
                    gpu_52fc,
                    gpu_6d29,
                    gpu_2328_7f9: None,
                    gpu_69e4,
                    gpu_dec,
                },
                &mut state,
                mc_reset::EngineList::all(),
                0,
            );
            Self::note_status(self.pci_token, NOTE_MC_RESET, reset);
            unsafe { nv_rs_bringup_note(self.pci_token, NOTE_MC_RESET_ENABLE, state.gpu_de8) };
            self.mc_reset_status = Some(reset);
        }
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn run_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        let outcome = match self.mc_reset_status {
            None | Some(Ok(NvStatus::OK)) => mc_load::load(
                &mut McRegisters(guard),
                mc_load::Inputs {
                    gpu_1f70_190a: self.gpu_1f70_190a,
                    gpu_52fc: self.gpu_52fc,
                    gpu_6d29: self.gpu_6d29,
                },
            ),
            Some(Ok(status)) | Some(Err(status)) => Err(status),
        };
        Self::note_status(self.pci_token, NOTE_MC_LOAD, outcome);
        self.mc_load_status = Some(outcome);
        if self.level >= 2 && outcome == Ok(NvStatus::OK) {
            let timer = timer_init_locked(self.lease, guard);
            Self::note_status(
                self.pci_token,
                NOTE_TIMER_INIT,
                timer.map_err(|_| NvStatus::NOT_SUPPORTED),
            );
            self.timer_status = Some(timer);
        }
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn run_load(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        let pci = self.pci_token;
        let outcome = self.mc_load_status.unwrap_or(Err(NvStatus::NOT_SUPPORTED));
        // Levels 7 to 9 keep BAR2 bound until their own end, so levels 5 and
        // up run inside the BAR2 step (`upper_levels`); otherwise they follow it.
        let mut upper = Upper {
            firmware: self.firmware.as_ref(),
            level: self.level,
            ran: false,
            nvdec: None,
            fifo: None,
            graphics: None,
            acr: None,
            pmu: None,
            runtime_retirement: None,
        };
        let mut bar1: Option<Result<(), i32>> = None;
        let bar2 = if self.level >= 4 && outcome == Ok(NvStatus::OK) {
            Some(bar2_bringup(
                self.lease,
                guard,
                self.verified_display,
                if self.level >= 7 {
                    Some(&mut upper)
                } else {
                    None
                },
                if self.bar1_option {
                    Some(&mut bar1)
                } else {
                    None
                },
            ))
        } else {
            if self.bar1_option {
                // The option needs the bound BAR2 space of level 4.
                bar1_bringup::not_run(pci);
                bar1 = Some(Err(-95));
            }
            None
        };
        let ran = upper.ran;
        let (upper_nvdec, upper_fifo, graphics, acr, pmu) = (
            upper.nvdec,
            upper.fifo,
            upper.graphics,
            upper.acr,
            upper.pmu,
        );
        let nvdec = match &self.firmware {
            _ if ran => upper_nvdec,
            Some(firmware) if self.level >= 5 && outcome == Ok(NvStatus::OK) => {
                Some(nvdec_bringup::run(self.lease, guard, firmware).map(|_| ()))
            }
            _ => None,
        };
        // After level 5 completed, on the heap model level 4 computed.
        let fifo = match (&bar2, &nvdec) {
            _ if ran => upper_fifo,
            (Some(Ok(heap)), Some(Ok(()))) if self.level >= 6 => {
                Some(fifo_bringup::run(self.lease, guard, *heap, None).map(|_| ()))
            }
            _ => {
                if self.level >= 6 {
                    unsafe {
                        nv_rs_bringup_note(
                            pci,
                            fifo_bringup::NOTE_STAGE,
                            fifo_bringup::STAGE_NOT_RUN,
                        )
                    };
                }
                None
            }
        };
        if self.level >= 8 && !ran {
            acr_bringup::not_run(pci);
            if self.level >= 9 {
                pmu_bringup::not_run(pci);
            }
        } else if self.level == 7 && !ran {
            gr_bringup::not_run(pci);
        }
        self.upper_ran = ran;
        self.bar2_result = bar2;
        self.nvdec_result = nvdec;
        self.fifo_result = fifo;
        self.graphics_result = graphics;
        self.acr_result = acr;
        self.pmu_result = pmu;
        self.runtime_retirement = upper.runtime_retirement;
        self.bar1_result = bar1;
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn teardown(&mut self) -> Result<(), i32> {
        let Some((saved, saved_bus_mask)) = self.saved_regs.take() else {
            return Ok(());
        };
        // (Review finding F6.) The inventory is logged with the level's state,
        // as before, but its failure no longer skips the restores: both writes
        // are attempted whatever the inventory, the lock or the other write
        // returned, and the first error is reported afterwards.
        let inventory_result = if self.inventory {
            log_inventory(self.lease)
        } else {
            Ok(())
        };
        let mut regions_clear = true;
        let restored = match unsafe { self.lease.lock_register_io() }
            .or_else(|_| unsafe { self.lease.lock_register_io() })
        {
            Ok(mut guard) => {
                // A failed CE map step leaves CE0..CE8 held on a map that may be half written
                // (#500). Do not release them here unless the map reads back as the default or
                // a stock record. Another chip, and a GV100 with no CE held, write `saved` as
                // before.
                let saved = if self.level >= 3 {
                    nv_rs_core::gpu::nvlink_gv100::gv100_ce_teardown_pmc_enable(&mut guard, saved)
                } else {
                    saved
                };
                let pmc = guard.write(mc_load::PMC_ENABLE, saved);
                unsafe { nv_rs_os_busy_us(2) };
                let bus = if self.mc_reset_status.is_some() {
                    guard.write(bus_stage::BUS_INTR_EN_0, saved_bus_mask)
                } else {
                    Ok(())
                };
                let restored = nv_rs_core::gpu::level_guard::first_error([pmc, bus]);
                // Levels 8 and 9: the protected regions once more, as the last
                // register access of the run.
                if self.level >= 8 && self.upper_ran {
                    regions_clear = acr_bringup::regions_clear_at_end(&mut guard);
                }
                restored
            }
            Err(error) => Err(error),
        };
        if restored.is_err() && !self.pci_token.is_null() {
            unsafe { nv_rs_bringup_note(self.pci_token, NOTE_RESTORE_FAILED, saved) };
        }
        inventory_result?;
        restored?;
        if !regions_clear {
            return Err(-5);
        }
        Ok(())
    }

    #[inline(never)]
    fn finish_result(
        &mut self,
        pre_init_outcome: Result<NvStatus, NvStatus>,
        init_outcome: Option<Result<NvStatus, NvStatus>>,
        load_outcome: Option<Result<NvStatus, NvStatus>>,
    ) -> Result<(), i32> {
        finish_stage_teardown(self.runtime_retirement, || self.teardown())?;
        if let Some(errno) = self.stage_errno {
            return Err(errno);
        }
        if let Some(outcome) = self.mc_load_status {
            match outcome {
                Ok(NvStatus::OK) => {}
                Ok(status) | Err(status) => return Err(status_errno(status)),
            }
        }
        match self.timer_status {
            None | Some(Ok(NvStatus::OK)) => {}
            Some(Ok(status)) => return Err(status_errno(status)),
            Some(Err(error)) => return Err(error),
        }
        self.bar2_result
            .map_or(Ok(()), |result| result.map(|_| ()))?;
        self.nvdec_result.unwrap_or(Ok(()))?;
        self.fifo_result.unwrap_or(Ok(()))?;
        self.graphics_result.unwrap_or(Ok(()))?;
        self.acr_result.unwrap_or(Ok(()))?;
        self.pmu_result.unwrap_or(Ok(()))?;
        self.bar1_result.unwrap_or(Ok(()))?;
        let pre_status = pre_init_outcome.map_err(status_errno)?;
        if pre_status != NvStatus::OK {
            return Err(status_errno(pre_status));
        }
        if let Some(outcome) = init_outcome {
            let status = outcome.map_err(status_errno)?;
            if status != NvStatus::OK {
                return Err(status_errno(status));
            }
        }
        if let Some(outcome) = load_outcome {
            let status = outcome.map_err(status_errno)?;
            if status != NvStatus::OK {
                return Err(status_errno(status));
            }
        }
        if self.runtime {
            Ok(())
        } else {
            Err(-95)
        }
    }
}

impl stage::Services for StageOwner<'_> {
    fn acquire_gpu_locks(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.guard.is_some() {
            return Err(NvStatus::INVALID_LOCK_STATE);
        }
        // First open runs on one sleepable task, which also drops the guard.
        let guard = unsafe { self.lease.lock_register_io() };
        self.guard = Some(guard.map_err(|_| NvStatus(0x40))?);
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }
    fn release_gpu_locks(&mut self) {
        self.guard = None;
    }
    fn sanity(&mut self) -> Result<Sanity, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        unsafe {
            device_software::with(self.lease, guard, |view| {
                view.parent.with_image(|image| Sanity {
                    gpu_908: u32::from_le_bytes([
                        image[0x908],
                        image[0x909],
                        image[0x90a],
                        image[0x90b],
                    ]),
                    connected_915: image[0x915] != 0,
                    gpu_917: image[0x917] != 0,
                    gpu_918: u16::from_le_bytes([image[0x918], image[0x919]]),
                    gpu_91d: image[0x91d] != 0,
                })
            })
        }
        .map_err(|_| NvStatus(0x40))?
        .map_err(|_| NvStatus(0x40))
    }
    fn state_pre_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_pre_init()
    }
    fn state_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_init()
    }
    fn state_load(&mut self, _flags: u32) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_load()
    }
    fn record_init_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let mut table = [self.probed_gpu];
        let _ = stage::set_init_status(&mut table, self.probed_gpu.gpu_id, status);
        self.probed_gpu = table[0];
        Ok(())
    }
    fn gpu_e01(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.gpu_e01)
    }
    fn nv038618(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(false)
    }
    fn nv033863(&mut self) -> Result<Option<Nv033863Record>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv026825(&mut self, _: Nv033863Record) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_4de7_and_52f9(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.gpu_4de7_and_52f9)
    }
    fn instance_3b124(&mut self) -> Result<Option<bool>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv060518(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn link_encryption(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(false)
    }
    fn attach_mask(&mut self) -> Result<u32, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(1)
    }
    fn system_encryption(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.system_encryption)
    }
    fn set_system_encryption(&mut self, enabled: bool) -> Result<(), NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.system_encryption = enabled;
        Ok(())
    }
    fn diagnostic(&mut self, _: stage::Diagnostic) {}
}

#[inline(never)]
pub(crate) fn effective_force_pcie_gen(pci: *mut core::ffi::c_void) -> u32 {
    let global = unsafe { nv_rs_force_pcie_gen() };
    let (mut domain, mut bus, mut dev, mut func) = (0u16, 0u8, 0u8, 0u8);
    if unsafe { nv_rs_pci_bdf(pci, &mut domain, &mut bus, &mut dev, &mut func) } {
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
        let n =
            unsafe { nv_rs_force_pcie_gen_map_copy(buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
        if n > 0 {
            let slice = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), n) };
            return nv_rs_core::gpu::pcie_bif::effective_pcie_gen_for_bdf(
                global, slice, domain, bus, dev, func,
            );
        }
    }
    global
}

/// Applies the opt-in `force_pcie_gen` / `force_pcie_gen_map` override (#168), clamping to both
/// the GPU's `device_max` and the upstream root port / bridge `PCI_EXP_LNKCAP` max speed.
/// Returns `Some((before, target, after))` if a link speed transition was attempted and succeeded.
#[inline(never)]
pub(crate) fn apply_opt_in_pcie_gen_override<R: nv_rs_core::gpu::registers::RegisterIo>(
    pci: *mut core::ffi::c_void,
    io: &mut R,
    device_max: nv_rs_core::gpu::pcie_bif::PcieSpeed,
    delay_us: impl FnMut(u32),
) -> Option<(
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
)> {
    let req_gen = effective_force_pcie_gen(pci);
    let upstream_raw = unsafe { nv_rs_pci_upstream_max_gen(pci) };
    let res = nv_rs_core::gpu::pcie_bif::apply_pcie_gen_override_with_upstream(
        req_gen,
        device_max,
        upstream_raw,
        || unsafe { nv_rs_pci_upstream_get_target_gen(pci) },
        |target_gen| unsafe { nv_rs_pci_upstream_set_target_gen(pci, target_gen) },
        io,
        delay_us,
    );
    if req_gen >= 2 {
        let packed = match res {
            Some((b, t, a)) => (b as u32) | ((t as u32) << 8) | ((a as u32) << 16) | 0x8000_0000,
            None => req_gen & 0xff,
        };
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02c8, packed) };
    }
    res
}

#[inline(never)]
fn run_first_open_stages(
    lease: &GpuLease,
    inventory: bool,
    runtime: bool,
    level: u32,
) -> Result<(), i32> {
    #[cfg(not(nv_rs_edu_guest))]
    if level >= 1 {
        unsafe { crate::rmapi_node::check_pci_runtime_recovery(lease.pci_token()) }?;
    }
    if inventory {
        log_inventory(lease)?;
    }
    // Opt-in PCIe link-speed override for Volta / CMP 100-210 & legacy hosts (#168).
    #[cfg(not(nv_rs_edu_guest))]
    if level >= 1 {
        let pci = lease.pci_token();
        if effective_force_pcie_gen(pci) >= 2 {
            let mut guard = unsafe { lease.lock_register_io() }?;
            let _ = apply_opt_in_pcie_gen_override(
                pci,
                &mut guard,
                nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
                &mut |us| unsafe { nv_rs_os_busy_us(us) },
            );
        }
    }
    // Level 4+ needs the firmware container (level 4 can run cold-POST Devinit
    // on an un-posted GV100 before BAR2 placement; level 5+ loads ACR/PMU).
    // Request it while the register lock is not held (`request_firmware` may sleep).
    let firmware = if level >= 4 {
        let pci = unsafe { lease.lock_register_io() }?.pci_token();
        Some(unsafe { LoadedPack::request_gv100(pci) })
    } else {
        None
    };
    let bar1_option = unsafe { nv_rs_bringup_bar1() };
    let mut stages = StageOwner::new(lease, firmware, level, runtime, inventory, bar1_option);
    let pre_init_outcome = stage::pre_init(&mut stages);
    let mut init_outcome = None;
    let mut load_outcome = None;
    if level >= 1 && pre_init_outcome == Ok(NvStatus::OK) {
        let init = stage::init(&mut stages);
        init_outcome = Some(init);
        if init == Ok(NvStatus::OK) {
            load_outcome = Some(stage::load(&mut stages, 0));
        }
    }
    stages.finish_result(pre_init_outcome, init_outcome, load_outcome)
}

/// Note codes for Maxwell (`GM107`–`GM206`) & Pascal (`GP100`–`GP108`) pre-GSP bring-up.
const NOTE_LEGACY_CHIP: u32 = 0x4c47_0001;
const NOTE_LEGACY_STAGE: u32 = 0x4c47_0002;
const NOTE_LEGACY_ACR: u32 = 0x4c47_0003;
const NOTE_LEGACY_FECS_SZ: u32 = 0x4c47_0004;
const NOTE_LEGACY_FW: u32 = 0x4c47_0005;
const NOTE_LEGACY_ACR_MB0: u32 = 0x4c47_0006;
const NOTE_LEGACY_HBM_RESTORE_FAIL: u32 = 0x4c47_0007;
const NOTE_LEGACY_HBM_LOCK_FAIL: u32 = 0x4c47_0008;
const NOTE_LEGACY_INA3221: u32 = 0x4c47_0024;
const NOTE_LEGACY_ACR_UNLOAD_ROLLBACK: u32 = 0x4c47_00a3;

const LEGACY_ACR_MAX_IMAGE: usize = 24_576;

struct LegacyAcrScratch {
    ws: nv_rs_core::gpu::firmware_unpack::Workspace,
    image: [u8; LEGACY_ACR_MAX_IMAGE],
    meta: [u8; 64],
}

/// Loads and runs the REA-verified Maxwell/Pascal ACR HS Falcon binary from the packed
/// `gm20x.fw` / `gp100.fw` / `gp10x.fw` container onto `falcon_base` (`0x10a000` PMU or
/// `0x087000` SEC2), returning `MAILBOX0` after Falcon halt.
///
/// When `wpr` is `Some((wpr_start, wpr_size))`, patches `FLCN_ACR_DESC` at `os_data_off + 0x200`
/// and enables physical FBIF DMA on PMU (`0x10ae00..0x10ae24`) before kicking ACR HS.
struct PreparedLegacyAcrHs {
    img_len: usize,
    os_code_off: usize,
    os_code_sz: usize,
    os_data_off: usize,
    os_data_sz: usize,
    app_code_off: usize,
    app_code_sz: usize,
}

#[inline(never)]
fn prepare_legacy_acr_hs_image(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    acr_bundle: u32,
    sig_bundle: u32,
    require_sig: bool,
    gm200: bool,
    falcon_base: u32,
    scratch: &mut LegacyAcrScratch,
) -> Result<PreparedLegacyAcrHs, i32> {
    use nv_rs_core::gpu::firmware_unpack::{self, Limits};

    let img_rec = pack.tagged(acr_bundle, 0x23).ok_or(-2)?;
    let hdr_rec = pack.tagged(acr_bundle, 0x18).ok_or(-2)?;
    let limits = Limits {
        max_output: LEGACY_ACR_MAX_IMAGE,
        max_blocks: 1024,
        max_symbols: 1_000_000,
    };
    let img_len = firmware_unpack::unpack(
        img_rec.header,
        img_rec.stored,
        &mut scratch.image,
        &mut scratch.ws,
        limits,
    )
    .map_err(|_| -22)?
    .bytes();
    let hdr_len = firmware_unpack::unpack(
        hdr_rec.header,
        hdr_rec.stored,
        &mut scratch.meta,
        &mut scratch.ws,
        Limits {
            max_output: 64,
            max_blocks: 64,
            max_symbols: 4096,
        },
    )
    .map_err(|_| -22)?
    .bytes();
    if img_len == 0 || hdr_len < 36 {
        return Err(-22);
    }

    let rd32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let os_code_off = rd32(&scratch.meta, 0) as usize;
    let os_code_sz = rd32(&scratch.meta, 4) as usize;
    let os_data_off = rd32(&scratch.meta, 8) as usize;
    let os_data_sz = rd32(&scratch.meta, 12) as usize;
    let app_code_off = rd32(&scratch.meta, 20) as usize;
    let app_code_sz = rd32(&scratch.meta, 24) as usize;

    if (os_code_off & 3) != 0
        || (os_code_sz & 3) != 0
        || (app_code_off & 3) != 0
        || (app_code_sz & 3) != 0
        || (os_data_off & 3) != 0
        || (os_data_sz & 3) != 0
        || os_code_off
            .checked_add(os_code_sz)
            .is_none_or(|e| e > img_len)
        || app_code_off
            .checked_add(app_code_sz)
            .is_none_or(|e| e > img_len)
        || os_data_off
            .checked_add(os_data_sz)
            .is_none_or(|e| e > img_len)
    {
        return Err(-22);
    }

    // Patch 16-byte HS signature (prod tag 0x3d when SCP debug-mode bit is clear, else dbg 0x39).
    if !gm200 {
        // Upstream behavior for every chip except GM200: best-effort debug-fuse read at
        // `falcon_base + 0x1008` and a silent skip when the patch location is out of range.
        if let Some(loc_rec) = pack.tagged(sig_bundle, 0x3b) {
            if loc_rec.stored.len() >= 4 {
                let patch_loc = rd32(loc_rec.stored, 0) as usize;
                let scp_ctl = guard.read(falcon_base + 0x1008).unwrap_or(0);
                let is_debug = (scp_ctl & (1 << 20)) != 0;
                let sig_rec = if is_debug {
                    pack.tagged(sig_bundle, 0x39)
                        .or_else(|| pack.tagged(sig_bundle, 0x3d))
                } else {
                    pack.tagged(sig_bundle, 0x3d)
                        .or_else(|| pack.tagged(sig_bundle, 0x39))
                };
                if let Some(sig) = sig_rec {
                    if sig.stored.len() >= 16
                        && patch_loc.checked_add(16).is_some_and(|e| e <= img_len)
                    {
                        for i in 0..16 {
                            scratch.image[patch_loc + i] = sig.stored[i];
                        }
                    }
                }
            }
        }
        return Ok(PreparedLegacyAcrHs {
            img_len,
            os_code_off,
            os_code_sz,
            os_data_off,
            os_data_sz,
            app_code_off,
            app_code_sz,
        });
    }
    // GM200: `NV_PPWR_PMU_SCP_CTL_STAT` is `0x10ac08` (`firmware_signature::read_debug_fuse`),
    // NOT `base + 0x1008`. Propagate transport errors and reject PRI fault words before
    // selecting prod vs debug mode, and refuse a patch location outside the loaded sections.
    let loc_rec = pack.tagged(sig_bundle, 0x3b);
    let scp_ctl = guard.read(0x10_ac08)?;
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(scp_ctl) {
        return Err(-5);
    }
    let is_debug = (scp_ctl >> 20) & 1 != 0;
    let sig_rec = if is_debug {
        pack.tagged(sig_bundle, 0x39)
            .or_else(|| pack.tagged(sig_bundle, 0x3d))
    } else {
        pack.tagged(sig_bundle, 0x3d)
            .or_else(|| pack.tagged(sig_bundle, 0x39))
    };
    match (loc_rec, sig_rec) {
        (Some(loc_rec), Some(sig)) => {
            if loc_rec.stored.len() < 4 || sig.stored.len() < 16 {
                return Err(-22);
            }
            let patch_loc = rd32(loc_rec.stored, 0) as usize;
            let patch_end = patch_loc.checked_add(16).ok_or(-22)?;
            if patch_end > img_len {
                return Err(-22);
            }
            let in_section = |off: usize, sz: usize| -> bool {
                off.checked_add(sz)
                    .is_some_and(|end| patch_loc >= off && patch_end <= end)
            };
            if !in_section(os_code_off, os_code_sz)
                && !in_section(app_code_off, app_code_sz)
                && !in_section(os_data_off, os_data_sz)
            {
                return Err(-22);
            }
            for i in 0..16 {
                scratch.image[patch_loc + i] = core::hint::black_box(sig.stored[i]);
            }
        }
        _ if require_sig => return Err(-2),
        _ => {}
    }

    Ok(PreparedLegacyAcrHs {
        img_len,
        os_code_off,
        os_code_sz,
        os_data_off,
        os_data_sz,
        app_code_off,
        app_code_sz,
    })
}

struct LegacyAcrScratchGuard(*mut LegacyAcrScratch);

impl LegacyAcrScratchGuard {
    fn as_mut(&mut self) -> Option<&mut LegacyAcrScratch> {
        if self.0.is_null() {
            None
        } else {
            Some(unsafe { &mut *self.0 })
        }
    }
}

impl Drop for LegacyAcrScratchGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe extern "C" {
                fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
            }
            let _ = unsafe { nv_rs_clock_store_free(self.0.cast()) };
        }
    }
}

#[inline(never)]
fn preflight_legacy_acr_hs_pack(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    acr_bundle: u32,
    sig_bundle: u32,
    scratch: &mut LegacyAcrScratch,
) -> Result<(), i32> {
    let _ = prepare_legacy_acr_hs_image(
        guard, pack, acr_bundle, sig_bundle, true, true, 0x10_a000, scratch,
    )?;
    Ok(())
}

#[inline(never)]
fn preflight_gm200_acr_pack(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    scratch: &mut LegacyAcrScratch,
) -> Result<(), i32> {
    use nv_rs_core::gpu::legacy_hal::chip::ChipId;
    let (u_bundle, u_sig) = ChipId::Gm200.acr_unload_bundles().ok_or(-22)?;
    preflight_legacy_acr_hs_pack(guard, pack, u_bundle, u_sig, scratch)?;
    let (acr_bundle, sig_bundle) = ChipId::Gm200.acr_firmware_bundles().ok_or(-22)?;
    let load_prep = prepare_legacy_acr_hs_image(
        guard, pack, acr_bundle, sig_bundle, true, true, 0x10_a000, scratch,
    )?;
    let load_desc = load_prep.os_data_off.checked_add(0x200).ok_or(-22)?;
    if load_desc.checked_add(0x78).ok_or(-22)? > load_prep.img_len
        || 0x200 + 0x78 > load_prep.os_data_sz
    {
        return Err(-22);
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_legacy_acr_hs_falcon(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    acr_bundle: u32,
    sig_bundle: u32,
    falcon_base: u32,
    gm200: bool,
    wpr: Option<(u64, u32, u64)>,
    mut started_out: Option<&mut bool>,
    reserved_scratch: Option<&mut LegacyAcrScratch>,
) -> Result<u32, i32> {
    let _owned_scratch: LegacyAcrScratchGuard;
    let scratch = if let Some(s) = reserved_scratch {
        _owned_scratch = LegacyAcrScratchGuard(core::ptr::null_mut());
        s
    } else {
        unsafe extern "C" {
            fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
        }
        let ptr = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<LegacyAcrScratch>()) }
            .cast::<LegacyAcrScratch>();
        if ptr.is_null() {
            return Err(-12);
        }
        _owned_scratch = LegacyAcrScratchGuard(ptr);
        unsafe { &mut *ptr }
    };

    let PreparedLegacyAcrHs {
        img_len,
        os_code_off,
        os_code_sz,
        os_data_off,
        os_data_sz,
        app_code_off,
        app_code_sz,
    } = prepare_legacy_acr_hs_image(
        guard,
        pack,
        acr_bundle,
        sig_bundle,
        false,
        gm200,
        falcon_base,
        scratch,
    )?;
    let rd32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };

    // Patch FLCN_ACR_DESC at `os_data_off + 0x200` when configuring WPR1 on Maxwell2/Pascal.
    if let Some((wpr_start, wpr_size, wpr_shadow)) = wpr {
        let desc = os_data_off.checked_add(0x200).ok_or(-22)?;
        if desc.checked_add(0x78).ok_or(-22)? > img_len || 0x200 + 0x78 > os_data_sz {
            return Err(-22);
        }
        let mut wr_u32 = |off: usize, val: u32| {
            let bytes = val.to_le_bytes();
            for i in 0..4 {
                scratch.image[desc + off + i] = core::hint::black_box(bytes[i]);
            }
        };
        let wpr_end = wpr_start.wrapping_add(u64::from(wpr_size));
        wr_u32(0x10, 1); // wpr_region_id = 1
        wr_u32(0x14, 0); // wpr_offset = 0
        wr_u32(0x1c, 2); // regions.no_regions = 2
        wr_u32(0x20, (wpr_start >> 8) as u32);
        wr_u32(0x24, (wpr_end >> 8) as u32);
        wr_u32(0x28, 1); // region_id = 1
        wr_u32(0x2c, 0x0c); // read_mask (LSF)
        wr_u32(0x30, 0x0c); // write_mask (LSF)
        wr_u32(0x34, 0x02); // client_mask (region 1)
        wr_u32(0x38, (wpr_shadow >> 8) as u32); // shadow_mem_start_address
        wr_u32(0x58, 0);
        wr_u32(0x60, 0);
        wr_u32(0x64, 0);
    }

    // GM200 only: reset the PMU Falcon cleanly before loading the HS image (`NV_PMC_ENABLE`
    // bit 13) and enable physical FBIF. Every other chip keeps the upstream sequence
    // (no reset here; GP102..GP108 run their `0x10a3c0` PMU PRI reset after ACR).
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let gm200_pmu = gm200 && falcon_base == 0x10_a000;
    if gm200_pmu {
        let pmc = guard.read(0x200)?;
        if is_pri_fault_word(pmc) {
            return Err(-5);
        }
        guard.write(0x200, pmc & !(1 << 13))?;
        let _ = guard.read(0x200)?;
        unsafe { nv_rs_os_busy_us(10) };
        guard.write(0x200, pmc | (1 << 13))?;
        let _ = guard.read(0x200)?;
        unsafe { nv_rs_os_busy_us(10) };
    }

    // Wait for Falcon IMEM/DMEM scrubbing idle (`DMACTL` bits 2:1). GM200 rejects PRI faults
    // and a scrub timeout; other chips keep the upstream best-effort wait.
    let mut scrub_idle = false;
    for _ in 0..10_000 {
        let dma = guard.read(falcon_base + 0x10c)?;
        if gm200 && is_pri_fault_word(dma) {
            return Err(-5);
        }
        if (dma & 0x6) == 0 {
            scrub_idle = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if gm200 && !scrub_idle {
        return Err(-110);
    }

    if gm200_pmu {
        // Clear pending IRQs and allow physical FB DMA without a bound context.
        guard.write(0x10_a014, u32::MAX)?;
        guard.write(0x10_a10c, 0)?;
        let fbif_ctl = guard.read(0x10_ae24)?;
        if is_pri_fault_word(fbif_ctl) {
            return Err(-5);
        }
        guard.write(0x10_ae24, fbif_ctl | 0x80)?;
        for i in 0..8u32 {
            guard.write(0x10_ae00 + i * 4, 0x4)?; // PHYSICAL + LOCAL_FB
        }
    }

    // Helper: upload a 4-byte aligned IMEM slice (with optional SEC bit for HS app code).
    let mut load_imem =
        |dst_off: usize, src_off: usize, len: usize, sec: bool| -> Result<(), i32> {
            if src_off + len > img_len {
                return Err(-22);
            }
            let sec_bit = if sec { 1u32 << 28 } else { 0 };
            guard.write(
                falcon_base + 0x180,
                (dst_off as u32 & 0xffff) | (1 << 24) | sec_bit,
            )?;
            let mut off = 0usize;
            while off < len {
                if (gm200 && off == 0) || (dst_off + off) % 256 == 0 {
                    guard.write(falcon_base + 0x188, ((dst_off + off) >> 8) as u32)?;
                }
                let w = rd32(&scratch.image, src_off + off);
                guard.write(falcon_base + 0x184, w)?;
                off += 4;
            }
            Ok(())
        };

    load_imem(os_code_off, os_code_off, os_code_sz, false)?;
    load_imem(app_code_off, app_code_off, app_code_sz, true)?;

    // Upload OS/app data into DMEM (`DMEMC` +0x1c0 auto-inc, `DMEMD` +0x1c4).
    if os_data_off + os_data_sz > img_len {
        return Err(-22);
    }
    guard.write(falcon_base + 0x1c0, 1 << 24)?;
    let mut off = 0usize;
    while off < os_data_sz {
        let w = rd32(&scratch.image, os_data_off + off);
        guard.write(falcon_base + 0x1c4, w)?;
        off += 4;
    }

    // Kick Falcon HS execution at BOOTVEC=0 and wait for CPUCTL.HALTED (bit 4).
    if !gm200 {
        // Upstream sequence for every chip except GM200.
        if let Some(started) = started_out.as_deref_mut() {
            *started = true;
        }
        guard.write(falcon_base + 0x040, 0)?;
        guard.write(falcon_base + 0x104, 0)?;
        guard.write(falcon_base + 0x100, 0x2)?;
        for _ in 0..200_000 {
            let cpuctl = guard.read(falcon_base + 0x100)?;
            if (cpuctl & 0x10) != 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        return guard.read(falcon_base + 0x040);
    }
    guard.write(falcon_base + 0x040, 0xdead_beef)?;
    guard.write(falcon_base + 0x104, 0)?;
    let cpuctl_pre = guard.read(falcon_base + 0x100)?;
    if is_pri_fault_word(cpuctl_pre) {
        return Err(-5);
    }
    if let Some(started) = started_out.as_deref_mut() {
        *started = true;
    }
    if (cpuctl_pre & 0x40) != 0 {
        guard.write(falcon_base + 0x130, 0x2)?;
    } else {
        guard.write(falcon_base + 0x100, 0x2)?;
    }
    let mut halted = false;
    for _ in 0..200_000 {
        let cpuctl = guard.read(falcon_base + 0x100)?;
        if is_pri_fault_word(cpuctl) {
            return Err(-5);
        }
        if (cpuctl & 0x10) != 0 {
            halted = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !halted {
        return Err(-110);
    }
    let mb0 = guard.read(falcon_base + 0x040)?;
    if is_pri_fault_word(mb0) {
        return Err(-5);
    }
    Ok(mb0)
}

const GM200_NETLIST_DESC: u32 = 0x0114_82b8;
const GM200_FECS_SIG_DESC: u32 = 0x0114_8ac8;
const GM200_FECS_BL_IMG_DESC: u32 = 0x0114_92f0;
const GM200_FECS_BL_META_DESC: u32 = 0x0114_93f8;
const GM200_GPCCS_SIG_DESC: u32 = 0x0114_9c80;
const GM200_GPCCS_BL_IMG_DESC: u32 = 0x0114_a478;
const GM200_GPCCS_BL_META_DESC: u32 = 0x0114_a568;
const GM200_PMU_SIG_DESC: u32 = 0x0114_b0d8;
const GM200_PMU_LS_BUNDLE: u32 = 0x0114_3790;
const GM200_PMU_OS_VERSION: u32 = 0x0249_8436;
const GM200_WPR1_BYTES: u32 = 0x8_0000; // 512 KiB (PMU LS + FECS LS + GPCCS LS)

fn gm200_pmu_args_offset(dmem_bytes: u32) -> Result<u32, i32> {
    if !(0x30..=0x1_0000).contains(&dmem_bytes) {
        return Err(-5);
    }
    Ok(dmem_bytes - 0x30)
}

struct Gm200GrScratch {
    ws: nv_rs_core::gpu::firmware_unpack::Workspace,
    netlist: [u8; 0x1_8000],
    netlist_len: usize,
    fecs_sig: [u8; 256],
    fecs_sig_len: usize,
    fecs_bl: [u8; 512],
    fecs_bl_len: usize,
    fecs_meta: [u8; 32],
    fecs_meta_len: usize,
    gpccs_sig: [u8; 256],
    gpccs_sig_len: usize,
    gpccs_bl: [u8; 512],
    gpccs_bl_len: usize,
    gpccs_meta: [u8; 32],
    gpccs_meta_len: usize,
    pmu_sig: [u8; 256],
    pmu_sig_len: usize,
    pmu_loader: [u8; 1024],
    pmu_loader_len: usize,
    wpr_blob: [u8; 0x4_8000],
    gpc_tpc_counts: [u8; 32],
    gpc_count: u8,
    tpc_count: u8,
    zcull_ctx_size: u64,
    pm_ctx_size: u64,
    preempt_ctx_size: u64,
}

struct Gm200GrScratchGuard(*mut Gm200GrScratch);
impl Drop for Gm200GrScratchGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe extern "C" {
                fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
            }
            let _ = unsafe { nv_rs_clock_store_free(self.0.cast()) };
        }
    }
}

/// Repairs a PRAMIN window left dirty by an earlier failed restore, or fails the open.
#[inline(never)]
fn recover_pramin_window(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Result<(), i32> {
    if crate::gpu::pramin_recover_if_dirty(
        pci,
        guard,
        |g, w| g.write(PRAMIN_WINDOW_REGISTER, w).is_ok(),
        |g| g.read(PRAMIN_WINDOW_REGISTER).ok(),
    ) {
        Ok(())
    } else {
        Err(-5)
    }
}

#[inline(never)]
fn gm200_pramin_select_checked(guard: &mut LockedGpuRegisters, win: u32) -> Result<(), i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    guard.write(0x1700, win)?;
    let rb = guard.read(0x1700)?;
    if is_pri_fault_word(rb) || rb != win {
        return Err(-5);
    }
    Ok(())
}

#[inline(never)]
fn gm200_pramin_write_bytes(
    guard: &mut LockedGpuRegisters,
    vram_phys: u64,
    data: &[u8],
) -> Result<(), i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let pci = guard.pci_token();
    let _pramin = guard.try_lock_pramin()?;
    let saved = guard.read(0x1700)?;
    if is_pri_fault_word(saved) {
        return Err(-5);
    }
    let mut cur_win = u32::MAX;
    let mut off = 0usize;
    let mut res = Ok(());
    while off < data.len() {
        let addr = vram_phys + off as u64;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            if let Err(e) = gm200_pramin_select_checked(guard, win) {
                res = Err(e);
                break;
            }
            cur_win = win;
        }
        let b0 = data[off];
        let b1 = if off + 1 < data.len() {
            data[off + 1]
        } else {
            0
        };
        let b2 = if off + 2 < data.len() {
            data[off + 2]
        } else {
            0
        };
        let b3 = if off + 3 < data.len() {
            data[off + 3]
        } else {
            0
        };
        let w = u32::from_le_bytes([b0, b1, b2, b3]);
        if let Err(e) = guard.write(0x70_0000 + ((addr & 0xffff) as u32), w) {
            res = Err(e);
            break;
        }
        off += 4;
    }
    let restore_res = if crate::gpu::pramin_verify_restore(
        pci,
        guard,
        saved,
        |g, w| g.write(0x1700, w).is_ok(),
        |g| g.read(0x1700).ok(),
    ) {
        Ok(())
    } else {
        Err(-5)
    };
    res?;
    restore_res?;
    guard.write(0x7_0000, 1)?;
    let mut flushed = false;
    for _ in 0..10_000 {
        let v = guard.read(0x7_0000)?;
        if is_pri_fault_word(v) {
            return Err(-5);
        }
        if (v & 1) == 0 {
            flushed = true;
            break;
        }
    }
    if !flushed {
        return Err(-110);
    }
    Ok(())
}

#[inline(never)]
fn gm200_pramin_zero_bytes(
    guard: &mut LockedGpuRegisters,
    vram_phys: u64,
    len: usize,
) -> Result<(), i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let pci = guard.pci_token();
    let _pramin = guard.try_lock_pramin()?;
    let saved = guard.read(0x1700)?;
    if is_pri_fault_word(saved) {
        return Err(-5);
    }
    let mut cur_win = u32::MAX;
    let mut off = 0usize;
    let mut res = Ok(());
    while off < len {
        let addr = vram_phys + off as u64;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            if let Err(e) = gm200_pramin_select_checked(guard, win) {
                res = Err(e);
                break;
            }
            cur_win = win;
        }
        if let Err(e) = guard.write(0x70_0000 + ((addr & 0xffff) as u32), 0) {
            res = Err(e);
            break;
        }
        off += 4;
    }
    let restore_res = if crate::gpu::pramin_verify_restore(
        pci,
        guard,
        saved,
        |g, w| g.write(0x1700, w).is_ok(),
        |g| g.read(0x1700).ok(),
    ) {
        Ok(())
    } else {
        Err(-5)
    };
    res?;
    restore_res?;
    guard.write(0x7_0000, 1)?;
    let mut flushed = false;
    for _ in 0..10_000 {
        let v = guard.read(0x7_0000)?;
        if is_pri_fault_word(v) {
            return Err(-5);
        }
        if (v & 1) == 0 {
            flushed = true;
            break;
        }
    }
    if !flushed {
        return Err(-110);
    }
    Ok(())
}

#[inline(never)]
fn gm200_pramin_read_bytes(
    guard: &mut LockedGpuRegisters,
    vram_phys: u64,
    out: &mut [u8],
) -> Result<(), i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let pci = guard.pci_token();
    let _pramin = guard.try_lock_pramin()?;
    let saved = guard.read(0x1700)?;
    if is_pri_fault_word(saved) {
        return Err(-5);
    }
    let mut cur_win = u32::MAX;
    let mut off = 0usize;
    let mut res = Ok(());
    while off < out.len() {
        let addr = vram_phys + off as u64;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            if let Err(e) = gm200_pramin_select_checked(guard, win) {
                res = Err(e);
                break;
            }
            cur_win = win;
        }
        let w = match guard.read(0x70_0000 + ((addr & 0xffff) as u32)) {
            Ok(v) if !is_pri_fault_word(v) => v.to_le_bytes(),
            Ok(_) => {
                res = Err(-5);
                break;
            }
            Err(e) => {
                res = Err(e);
                break;
            }
        };
        for i in 0..4 {
            if off + i < out.len() {
                out[off + i] = core::hint::black_box(w[i]);
            }
        }
        off += 4;
    }
    let restore_res = if crate::gpu::pramin_verify_restore(
        pci,
        guard,
        saved,
        |g, w| g.write(0x1700, w).is_ok(),
        |g| g.read(0x1700).ok(),
    ) {
        Ok(())
    } else {
        Err(-5)
    };
    res?;
    restore_res?;
    Ok(())
}

#[inline(never)]
fn gm200_pmu_write_dmem(
    guard: &mut LockedGpuRegisters,
    offset: u32,
    bytes: &[u8],
) -> Result<(), i32> {
    // On Maxwell2 (GM200), `0x10a268` (DMEM_BOUNDARY) does not exist and reads 0;
    // setting bit 28 (`PROTECTED`) from Level-0 CPU rejects the write.
    let raw_bnd = guard.read(0x10_a268).unwrap_or(0);
    let boundary = if raw_bnd != 0 && (raw_bnd >> 20) != 0xbad {
        raw_bnd << 8
    } else {
        u32::MAX
    };
    let protected = offset.wrapping_add(bytes.len() as u32) > boundary;
    let mode = if protected { 1u32 << 28 } else { 0 };
    guard.write(0x10_a1c0, (offset & 0xffff) | (1 << 24) | mode)?;
    let mut off = 0usize;
    while off < bytes.len() {
        let b0 = bytes[off];
        let b1 = if off + 1 < bytes.len() {
            bytes[off + 1]
        } else {
            0
        };
        let b2 = if off + 2 < bytes.len() {
            bytes[off + 2]
        } else {
            0
        };
        let b3 = if off + 3 < bytes.len() {
            bytes[off + 3]
        } else {
            0
        };
        guard.write(0x10_a1c4, u32::from_le_bytes([b0, b1, b2, b3]))?;
        if protected {
            let _ = guard.read(0x10_a1c0)?;
        }
        off += 4;
    }
    Ok(())
}

#[inline(never)]
fn gm200_pmu_read_dmem(
    guard: &mut LockedGpuRegisters,
    offset: u32,
    out: &mut [u8],
) -> Result<(), i32> {
    let raw_bnd = guard.read(0x10_a268).unwrap_or(0);
    let boundary = if raw_bnd != 0 && (raw_bnd >> 20) != 0xbad {
        raw_bnd << 8
    } else {
        u32::MAX
    };
    let protected = offset >= boundary;
    let mode = if protected { 1u32 << 28 } else { 0 };
    guard.write(0x10_a1c0, (offset & 0xffff) | (1 << 25) | mode)?;
    let mut off = 0usize;
    while off < out.len() {
        let w = guard.read(0x10_a1c4)?.to_le_bytes();
        for i in 0..4 {
            if off + i < out.len() {
                out[off + i] = core::hint::black_box(w[i]);
            }
        }
        if protected {
            let _ = guard.read(0x10_a1c0)?;
        }
        off += 4;
    }
    Ok(())
}

#[inline(never)]
fn gm200_pmu_dmem_rpc(
    guard: &mut LockedGpuRegisters,
    cmdq_off: u32,
    cmdq_end: u32,
    msgq_off: u32,
    msgq_end: u32,
    dmem_ptr: u32,
    seq: u8,
    req: &[u8; 24],
) -> Result<u32, i32> {
    use nv_rs_core::gpu::pmu_fbq;
    const CMDQ0_HEAD: u32 = 0x10_a4a0;

    let mut req_buf = [0u8; 24];
    for i in 0..24 {
        req_buf[i] = core::hint::black_box(req[i]);
    }
    req_buf[4] = pmu_fbq::STATUS_PRESET;
    gm200_pmu_write_dmem(guard, dmem_ptr, &req_buf)?;

    // `_nv052441rm` 12-byte DMEM RPC queue frame:
    // [unit_id, size=0x0c, ctrl_flags=0x01, seq, cmd_type=0, flags=req[0], 0, 0, dmem_ptr(le32)]
    let ptr_le = dmem_ptr.to_le_bytes();
    let frame: [u8; 12] = [
        req_buf[1], 0x0c, 0x01, seq, 0x00, req_buf[0], 0x00, 0x00, ptr_le[0], ptr_le[1], ptr_le[2],
        ptr_le[3],
    ];
    let mut head = guard.read(CMDQ0_HEAD)?;
    if head < cmdq_off || head >= cmdq_end || (head & 3) != 0 {
        return Err(-5);
    }
    if head + 12 + 4 > cmdq_end {
        let rewind: [u8; 4] = [0, 4, 0, 0];
        gm200_pmu_write_dmem(guard, head, &rewind)?;
        head = cmdq_off;
    }
    gm200_pmu_write_dmem(guard, head, &frame)?;
    guard.write(CMDQ0_HEAD, head + 12)?;

    for _ in 0..200_000 {
        let mhead = guard.read(pmu_fbq::MSGQ_HEAD)?;
        let mut mtail = guard.read(pmu_fbq::MSGQ_TAIL)?;
        if mhead != mtail {
            if mhead < msgq_off
                || mhead >= msgq_end
                || mtail < msgq_off
                || mtail >= msgq_end
                || (mhead & 3) != 0
                || (mtail & 3) != 0
                || mtail.checked_add(4).is_none_or(|e| e > msgq_end)
            {
                return Err(-5);
            }
            let mut mhdr = [0u8; 4];
            gm200_pmu_read_dmem(guard, mtail, &mut mhdr)?;
            if mhdr[0] == 0 {
                if mtail == msgq_off || mhead == msgq_off {
                    return Err(-5);
                }
                mtail = msgq_off;
                if mtail.checked_add(4).is_none_or(|e| e > msgq_end) {
                    return Err(-5);
                }
                gm200_pmu_read_dmem(guard, mtail, &mut mhdr)?;
                if mhdr[0] == 0 {
                    return Err(-5);
                }
            }
            let raw_len = u32::from(mhdr[1]);
            if !(4..=64).contains(&raw_len) {
                return Err(-5);
            }
            let adv = (raw_len + 3) & !3;
            let frame_end = mtail.checked_add(adv).ok_or(-5)?;
            if frame_end > msgq_end || (mhead > mtail && frame_end > mhead) {
                return Err(-5);
            }
            let mlen = raw_len as usize;
            let mut msg = [0u8; 64];
            gm200_pmu_read_dmem(guard, mtail, &mut msg[..mlen])?;
            let next_tail = if frame_end < msgq_end {
                frame_end
            } else {
                msgq_off
            };
            guard.write(pmu_fbq::MSGQ_TAIL, next_tail)?;
            let _ = guard.write(0x10_a004, 0x40);
            let is_rpc_reply = mlen >= 22 && msg[5] == 0x0f && msg[6] == 0x04 && msg[20] == seq;
            let is_unit_rpc_reply =
                mlen >= 8 && msg[0] == req_buf[1] && msg[3] == seq && msg[4] == 0x00;
            if is_rpc_reply || is_unit_rpc_reply {
                let mut reply = [0u8; 24];
                gm200_pmu_read_dmem(guard, dmem_ptr, &mut reply)?;
                let st_word = u32::from_le_bytes([reply[4], reply[5], reply[6], reply[7]]);
                if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(st_word) {
                    return Err(-5);
                }
                // `RM_PMU_RPC_HEADER`: byte 4 carries `STATUS_PRESET` (`0x1b`) / execution
                // marker while byte 5 carries `flcnStatus` (`0` = `FLCN_OK`), matching
                // `pmu_fbq.rs:765` and `gm200_pmu_fbq_rpc`.
                return Ok(u32::from(reply[5]));
            }
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    Err(-110)
}

#[inline(never)]
fn gm200_pmu_fbq_rpc(
    guard: &mut LockedGpuRegisters,
    surface_phys: u64,
    heap_off: u16,
    seq: u8,
    req: &[u8; 24],
) -> Result<u8, i32> {
    use nv_rs_core::gpu::pmu_fbq;
    let mut req_buf = [0u8; 24];
    for i in 0..24 {
        req_buf[i] = core::hint::black_box(req[i]);
    }
    req_buf[4] = pmu_fbq::STATUS_PRESET;
    let idx = guard.read(pmu_fbq::LPQ_HEAD)?;
    if idx >= pmu_fbq::ELEMENTS {
        return Err(-5);
    }
    let (hdr, _) = pmu_fbq::command_header(idx, heap_off, seq, &req_buf).ok_or(-22)?;
    let elem_phys = surface_phys + u64::from(pmu_fbq::LPQ_OFFSET + idx * pmu_fbq::COMMAND_ELEMENT);
    gm200_pramin_zero_bytes(guard, elem_phys, 0x80)?;
    gm200_pramin_write_bytes(guard, elem_phys, &hdr)?;
    gm200_pramin_write_bytes(
        guard,
        elem_phys + u64::from(pmu_fbq::REQUEST_OFFSET),
        &req_buf,
    )?;
    guard.write(pmu_fbq::LPQ_HEAD, (idx + 1) % pmu_fbq::ELEMENTS)?;
    for _ in 0..200_000 {
        let head = guard.read(pmu_fbq::MSGQ_HEAD)?;
        let tail = guard.read(pmu_fbq::MSGQ_TAIL)?;
        if head >= pmu_fbq::ELEMENTS || tail >= pmu_fbq::ELEMENTS {
            return Err(-5);
        }
        if head != tail {
            let mut msg = [0u8; 64];
            let msg_phys =
                surface_phys + u64::from(pmu_fbq::MSGQ_OFFSET + tail * pmu_fbq::MESSAGE_ELEMENT);
            gm200_pramin_read_bytes(guard, msg_phys, &mut msg)?;
            let parsed = pmu_fbq::MessageElement::parse(&msg);
            let taken = usize::from(parsed.bytes).max(4);
            if u32::from(parsed.length) + 4 >= pmu_fbq::MESSAGE_ELEMENT
                || parsed.unit == 0
                || parsed.unit >= pmu_fbq::UNIT_LIMIT
                || parsed.bytes > pmu_fbq::MESSAGE_BYTES_LIMIT
                || (parsed.length == 0 && taken > 4)
                || usize::from(parsed.length) + 4 > taken
            {
                return Err(-5);
            }
            guard.write(pmu_fbq::MSGQ_TAIL, (tail + 1) % pmu_fbq::ELEMENTS)?;
            // `MessageElement::parse` reads class at +4..+8 and sequence at +0x14;
            // require the declared frame span to cover those fields before accepting a reply.
            let reply_fields_in_frame = taken >= 0x16 && usize::from(parsed.length) + 4 >= 0x16;
            if reply_fields_in_frame && parsed.is_reply && parsed.sequence == seq {
                let mut reply = [0u8; 24];
                gm200_pramin_read_bytes(
                    guard,
                    elem_phys + u64::from(pmu_fbq::REQUEST_OFFSET),
                    &mut reply,
                )?;
                let st_word = u32::from_le_bytes([reply[4], reply[5], reply[6], reply[7]]);
                if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(st_word) {
                    return Err(-5);
                }
                return Ok(reply[5]);
            }
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    Err(-110)
}

#[inline(never)]
fn gm200_boot_pmu_ls_and_bootstrap_gr(
    guard: &mut LockedGpuRegisters,
    wpr_start: u64,
    pmu_bl_imem_off: u32,
    expected_args_off: u32,
) -> Result<Option<(nv_rs_core::gpu::pmu_init::Layout, u32, u64)>, i32> {
    use nv_rs_core::gpu::{
        evo_v0205::{
            mmu_invalidate_pdb_vidmem, v1_inst_block_words, v1_pde_big_vidmem, v1_pte_vidmem,
        },
        pmu_fbq, pmu_ls_start,
    };

    const PMU_SURFACE_VA: u64 = 0x0400_0000;
    // `_nv052176rm` (Maxwell/GP100/GP102): super-surface size = 0x7_9500 (backed by 512 KiB).
    const PMU_SURFACE_BYTES: u32 = 0x7_9500;

    // Layout inside the 1 MiB scratch window `[wpr_start - 2 MiB .. wpr_start - 1 MiB)`:
    // - `pmu_inst`    (4 KiB):   wpr_start - 0x20_0000
    // - `pmu_pdb`     (4 KiB):   wpr_start - 0x1f_f000
    // - `pmu_pt`      (8 KiB):   wpr_start - 0x1f_8000 (big-page PT for VA [0..128 MiB))
    // - `pmu_surface` (512 KiB): wpr_start - 0x18_0000 (512 KiB aligned, mapped at VA 0x0400_0000)
    let pmu_inst = wpr_start.saturating_sub(0x20_0000);
    let pmu_pdb = pmu_inst + 0x1000;
    let pmu_pt = pmu_inst + 0x8000;
    let pmu_surface = wpr_start.saturating_sub(0x18_0000);

    gm200_pramin_zero_bytes(guard, pmu_inst, 0x1000)?;
    gm200_pramin_zero_bytes(guard, pmu_pdb, 0x1000)?;
    gm200_pramin_zero_bytes(guard, pmu_pt, 0x2000)?;
    gm200_pramin_zero_bytes(guard, pmu_surface, 0x8_0000)?;
    let surf_le = pmu_surface.to_le_bytes();
    gm200_pramin_write_bytes(
        guard,
        pmu_surface + pmu_ls_start::SURFACE_ADDRESS_OFFSET,
        &surf_le,
    )?;

    // Build Maxwell MMU v1 page table (128 KiB big pages) mapping VA 0x0400_0000..0x0408_0000 -> pmu_surface.
    let mut pte_bytes = [0u8; 32];
    for p in 0..4usize {
        let pte = v1_pte_vidmem(pmu_surface + (p as u64) * 0x2_0000, true);
        pte_bytes[p * 8..p * 8 + 4].copy_from_slice(&pte[0].to_le_bytes());
        pte_bytes[p * 8 + 4..p * 8 + 8].copy_from_slice(&pte[1].to_le_bytes());
    }
    // Big-page index 0x0400_0000 / 0x2_0000 = 512 -> offset 512 * 8 = 0x1000 inside pmu_pt.
    gm200_pramin_write_bytes(guard, pmu_pt + 0x1000, &pte_bytes)?;
    let pde0 = v1_pde_big_vidmem(pmu_pt);
    let mut pde_bytes = [0u8; 8];
    pde_bytes[0..4].copy_from_slice(&pde0[0].to_le_bytes());
    pde_bytes[4..8].copy_from_slice(&pde0[1].to_le_bytes());
    gm200_pramin_write_bytes(guard, pmu_pdb, &pde_bytes)?;
    let inst_words = v1_inst_block_words(pmu_pdb, 0x0800_0000);
    let mut inst_bytes = [0u8; 16];
    for i in 0..4 {
        inst_bytes[i * 4..i * 4 + 4].copy_from_slice(&inst_words[i].to_le_bytes());
    }
    gm200_pramin_write_bytes(guard, pmu_inst + 0x200, &inst_bytes)?;

    // Flush MMU TLB for PMU PDB before binding (`_nv040645rm` -> `_nv040946rm` -> `_nv040669rm`):
    // poll `PRI_FIFO_SPACE` (`0x10_0c80[23:16] != 0`) first, then wait for `PRI_FIFO_EMPTY` (`bit 15`).
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let mut space_ok = false;
    for _ in 0..10_000 {
        let ctrl = guard.read(0x10_0c80)?;
        if is_pri_fault_word(ctrl) {
            return Err(-5);
        }
        if (ctrl & 0x00ff_0000) != 0 {
            space_ok = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !space_ok {
        return Err(-110);
    }
    guard.write(0x10_0cb8, mmu_invalidate_pdb_vidmem(pmu_pdb))?;
    guard.write(0x10_0cbc, 0x8000_0001)?;
    let mut inv_done = false;
    for _ in 0..10_000 {
        let ctrl = guard.read(0x10_0c80)?;
        if is_pri_fault_word(ctrl) {
            return Err(-5);
        }
        if (ctrl & 0x8000) != 0 {
            inv_done = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !inv_done {
        return Err(-110);
    }

    // Bind PMU instance block (`0x10a480`) and configure FBIF apertures (`[4, 0, 4, 5, 6]`).
    let itfen = guard.read(pmu_ls_start::ITFEN)?;
    if is_pri_fault_word(itfen) {
        return Err(-5);
    }
    guard.write(pmu_ls_start::ITFEN, itfen | 1)?;
    let dbg1 = guard.read(pmu_ls_start::DEBUG1)?;
    if is_pri_fault_word(dbg1) {
        return Err(-5);
    }
    guard.write(pmu_ls_start::DEBUG1, dbg1 | 0x1_0000)?;
    guard.write(
        pmu_ls_start::INSTANCE,
        pmu_ls_start::instance_word(pmu_inst),
    )?;
    let mut bound = false;
    for _ in 0..50_000 {
        let bind_done = guard.read(pmu_ls_start::BIND_DONE)?;
        if is_pri_fault_word(bind_done) {
            return Err(-5);
        }
        if (bind_done & 1) != 0 {
            bound = true;
            break;
        }
        let st = guard.read(pmu_ls_start::BIND_STATE)?;
        if is_pri_fault_word(st) {
            return Err(-5);
        }
        match (st >> 12) & 7 {
            2 => {
                guard.write(pmu_ls_start::CTXACK, 1)?;
            }
            5 => {
                guard.write(pmu_ls_start::CTXACK, 2)?;
            }
            _ => {}
        }
        if (st & 2) != 0 {
            bound = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !bound {
        return Err(-110);
    }
    guard.write(pmu_ls_start::IRQSCLR, pmu_ls_start::IRQ_CONTEXT_SWITCH)?;
    let fbif_ctl = guard.read(0x10_ae24)?;
    if is_pri_fault_word(fbif_ctl) {
        return Err(-5);
    }
    guard.write(0x10_ae24, fbif_ctl | 0x80)?;
    for (idx, val) in [4u32, 0, 4, 5, 6].into_iter().enumerate() {
        guard.write(pmu_ls_start::TRANSFER_INDEX + (idx as u32) * 4, val)?;
    }

    // Write 48-byte PMU LS arguments at top of DMEM (`dmem_bytes - 0x30`) and start PMU LS.
    // `_nv051947rm`: flag bit 2 (`0x4`) MUST match `OBJFUSE+150` (`(0x21c04 & 1) == 0`,
    // i.e. display hardware present); GM200 PMU LS halts if they disagree.
    let pmu_hwcfg = guard.read(pmu_ls_start::HWCFG)?;
    if is_pri_fault_word(pmu_hwcfg) {
        return Err(-5);
    }
    let dmem_bytes = pmu_ls_start::dmem_bytes(pmu_hwcfg);
    let args_off = gm200_pmu_args_offset(dmem_bytes)?;
    if args_off != expected_args_off {
        return Err(-5);
    }
    let disp_fuse = guard.read(0x2_1c04)?;
    if is_pri_fault_word(disp_fuse) {
        return Err(-5);
    }
    let disp_present = (disp_fuse & 1) == 0;
    let args = pmu_ls_start::Arguments {
        cpu_frequency_hz: 200_000_000,
        surface_address: PMU_SURFACE_VA,
        surface_params: (pmu_ls_start::DMA_INDEX_VIRTUAL << 29) | PMU_SURFACE_BYTES,
        flags: if disp_present { 4 } else { 0 },
        word_cb0: 0,
    }
    .to_bytes();
    gm200_pmu_write_dmem(guard, args_off, &args)?;
    guard.write(pmu_fbq::MSGQ_HEAD, 0)?;
    guard.write(pmu_fbq::MSGQ_TAIL, 0)?;
    guard.write(pmu_ls_start::IRQMCLR, pmu_ls_start::IRQMCLR_ALL)?;
    guard.write(pmu_ls_start::IRQDEST, pmu_ls_start::IRQDEST_VALUE)?;
    guard.write(pmu_ls_start::IRQMSET, pmu_ls_start::IRQMSET_VALUE)?;
    guard.write(pmu_ls_start::BOOTVEC, pmu_bl_imem_off)?;
    let ctl = guard.read(pmu_ls_start::CPUCTL)?;
    if is_pri_fault_word(ctl) {
        return Err(-5);
    }
    guard.write(pmu_ls_start::CPUCTL, ctl | 2)?;
    // `NV_PPWR_FALCON_CPUCTL_ALIAS` (`0x10a130`) is write-only (`-W-4R`) on Maxwell Falcon v5;
    // reading it can return a PRI fault word (`0xbadf*`). Write `STARTCPU` (`2`) directly.
    guard.write(pmu_ls_start::CPUCTL_ALIAS, 2)?;
    guard.write(pmu_ls_start::OS, GM200_PMU_OS_VERSION)?;

    // Wait for PMU INIT message on MSGQ (`0x10a4c8 != 0x10a4cc`).
    // Ignore the transient mid-init window where DMEM mode has programmed one pointer
    // (>= 0x100) while the other is still 0.
    let mut got_init = false;
    let mut head = 0u32;
    let mut tail = 0u32;
    for _ in 0..200_000 {
        head = guard.read(pmu_fbq::MSGQ_HEAD)?;
        tail = guard.read(pmu_fbq::MSGQ_TAIL)?;
        if is_pri_fault_word(head) || is_pri_fault_word(tail) {
            return Err(-5);
        }
        let fbq_ready = head < pmu_fbq::ELEMENTS && tail < pmu_fbq::ELEMENTS && head != tail;
        let dmem_ready = head >= 0x100 && tail >= 0x100 && head != tail;
        if fbq_ready || dmem_ready {
            got_init = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !got_init {
        return Err(-110);
    }

    if head < pmu_fbq::ELEMENTS && tail < pmu_fbq::ELEMENTS {
        // FBQ transport (R580 PMU super-surface): parse InitMessage and send ACR region + FECS + GPCCS.
        let mut init_bytes = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        gm200_pramin_read_bytes(
            guard,
            pmu_surface + u64::from(pmu_fbq::MSGQ_OFFSET + tail * pmu_fbq::MESSAGE_ELEMENT),
            &mut init_bytes,
        )?;
        let init = pmu_fbq::InitMessage::parse(&init_bytes).ok_or(-5)?;
        guard.write(pmu_fbq::MSGQ_TAIL, (tail + 1) % pmu_fbq::ELEMENTS)?;
        if init.status != 0 {
            return Err(-5);
        }
        use nv_rs_core::gpu::pmu_command_memory::{Allocation, CommandMemory};
        // `CommandMemory` tracks up to 128 x 32-byte blocks (4096 bytes); GM200 R580 PMU
        // advertises a larger DMEM heap, so bound the window we hand to `CommandMemory::new`
        // by both physical PMU DMEM (`dmem_bytes`) and the 4 KiB allocator cap while only
        // allocating a single 44-byte RPC buffer.
        let mem_off = u32::from(init.memory_offset);
        if mem_off >= dmem_bytes {
            return Err(-5);
        }
        let heap_window = u32::from(init.memory_bytes)
            .min(dmem_bytes - mem_off)
            .min(4096);
        let mut cmd_mem = CommandMemory::new(mem_off, heap_window).map_err(|_| -5)?;
        let heap_bytes = ((24usize + 0x17) & !3) as u16;
        let heap_off = match cmd_mem.allocate(heap_bytes) {
            Allocation::Allocated { offset } => u16::try_from(offset).map_err(|_| -5)?,
            _ => return Err(-5),
        };
        if u32::from(heap_off)
            .checked_add(u32::from(heap_bytes))
            .is_none_or(|end| end > dmem_bytes)
        {
            return Err(-5);
        }
        if gm200_pmu_fbq_rpc(
            guard,
            pmu_surface,
            heap_off,
            1,
            &pmu_fbq::region_request(1, 0),
        )? != 0
        {
            return Err(-5);
        }
        if gm200_pmu_fbq_rpc(
            guard,
            pmu_surface,
            heap_off,
            2,
            &pmu_fbq::bootstrap_request(pmu_fbq::FALCON_FECS, true),
        )? != 0
        {
            return Err(-5);
        }
        if gm200_pmu_fbq_rpc(
            guard,
            pmu_surface,
            heap_off,
            3,
            &pmu_fbq::bootstrap_request(pmu_fbq::FALCON_GPCCS, true),
        )? != 0
        {
            return Err(-5);
        }
        return Ok(None);
    }

    // DMEM queue transport (GM200 `0x114f668`): validate DMEM cursor, `pmu_init::decode`
    // framing, status, and DMEM queue/pool bounds BEFORE reading payload or advancing MSGQ_TAIL.
    let dmem_limit = dmem_bytes.min(0x1_0000);
    if tail < 0x100
        || (tail & 3) != 0
        || head < 0x100
        || (head & 3) != 0
        || head > dmem_limit
        || tail.checked_add(4).is_none_or(|e| e > dmem_limit)
    {
        return Err(-5);
    }
    let mut hdr = [0u8; 64];
    gm200_pmu_read_dmem(guard, tail, &mut hdr[..4])?;
    let init_len = u32::from(hdr[1]);
    if hdr[0] != pmu_fbq::UNIT_INIT || !(0x27..=64).contains(&init_len) {
        return Err(-5);
    }
    let adv = (init_len + 3) & !3;
    let init_end = tail.checked_add(adv).ok_or(-5)?;
    if init_end > dmem_limit || (head > tail && init_end > head) {
        return Err(-5);
    }
    gm200_pmu_read_dmem(guard, tail, &mut hdr[..init_len as usize])?;
    if hdr[6] != 0 || hdr[0x26] != 0 {
        return Err(-5);
    }
    // `pmu_init::decode` layout (payload starts at `hdr[4..]`):
    // +0x10 (hdr[0x14]): q0_size, +0x12 (hdr[0x16]): q1_size, +0x14 (hdr[0x18]): msgq_size,
    // +0x18 (hdr[0x1c]): q_base,  +0x1c (hdr[0x20]): dmem_pool_off, +0x1e (hdr[0x22]): pool_bytes.
    let q0_size = u32::from(u16::from_le_bytes([hdr[0x14], hdr[0x15]]));
    let q1_size = u32::from(u16::from_le_bytes([hdr[0x16], hdr[0x17]]));
    let msgq_size = u32::from(u16::from_le_bytes([hdr[0x18], hdr[0x19]]));
    let q_base = u32::from(u16::from_le_bytes([hdr[0x1c], hdr[0x1d]]));
    let pool_off = u32::from(u16::from_le_bytes([hdr[0x20], hdr[0x21]]));
    let pool_bytes = u32::from(u16::from_le_bytes([hdr[0x22], hdr[0x23]]));
    if q0_size < 32
        || msgq_size < 32
        || (q_base & 3) != 0
        || (q0_size & 3) != 0
        || (q1_size & 3) != 0
        || (msgq_size & 3) != 0
        || pool_bytes < 24
        || (pool_off & 3) != 0
    {
        return Err(-5);
    }
    let cmdq_off = q_base;
    let cmdq_end = cmdq_off.checked_add(q0_size).ok_or(-5)?;
    let msgq_off = cmdq_end.checked_add(q1_size).ok_or(-5)?;
    let msgq_end = msgq_off.checked_add(msgq_size).ok_or(-5)?;
    if msgq_end > dmem_limit
        || tail < msgq_off
        || init_end > msgq_end
        || head < msgq_off
        || head >= msgq_end
    {
        return Err(-5);
    }
    let pool_end = pool_off.checked_add(pool_bytes).ok_or(-5)?;
    if pool_end > dmem_limit || (pool_off < msgq_end && pool_end > cmdq_off) {
        return Err(-5);
    }
    let next_tail = if init_end < msgq_end {
        init_end
    } else {
        msgq_off
    };
    guard.write(pmu_fbq::MSGQ_TAIL, next_tail)?;
    let _ = guard.write(0x10_a004, 0x40);

    if gm200_pmu_dmem_rpc(
        guard,
        cmdq_off,
        cmdq_end,
        msgq_off,
        msgq_end,
        pool_off,
        1,
        &pmu_fbq::region_request(1, 0),
    )? != 0
    {
        return Err(-5);
    }
    if gm200_pmu_dmem_rpc(
        guard,
        cmdq_off,
        cmdq_end,
        msgq_off,
        msgq_end,
        pool_off,
        2,
        &pmu_fbq::bootstrap_request(pmu_fbq::FALCON_FECS, true),
    )? != 0
    {
        return Err(-5);
    }
    if gm200_pmu_dmem_rpc(
        guard,
        cmdq_off,
        cmdq_end,
        msgq_off,
        msgq_end,
        pool_off,
        3,
        &pmu_fbq::bootstrap_request(pmu_fbq::FALCON_GPCCS, true),
    )? != 0
    {
        return Err(-5);
    }
    let pmu_layout = nv_rs_core::gpu::pmu_init::Layout {
        base: u16::from_le_bytes([hdr[0x1c], hdr[0x1d]]),
        queue_bytes: [
            u16::from_le_bytes([hdr[0x14], hdr[0x15]]),
            u16::from_le_bytes([hdr[0x16], hdr[0x17]]),
            u16::from_le_bytes([hdr[0x18], hdr[0x19]]),
        ],
        pool_offset: u16::from_le_bytes([hdr[0x20], hdr[0x21]]),
        pool_bytes: u16::from_le_bytes([hdr[0x22], hdr[0x23]]),
    };
    Ok(Some((pmu_layout, dmem_bytes, pmu_surface)))
}

#[inline(never)]
fn gm200_unpack_direct(
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    desc: u32,
    ws: &mut nv_rs_core::gpu::firmware_unpack::Workspace,
    out: &mut [u8],
) -> Result<usize, i32> {
    use nv_rs_core::gpu::firmware_unpack::{self, Limits};
    let rec = pack.descriptor(desc).ok_or(-2)?;
    let decoded = firmware_unpack::unpack(
        rec.header,
        rec.stored,
        out,
        ws,
        Limits {
            max_output: out.len(),
            max_blocks: 2048,
            max_symbols: 2_000_000,
        },
    )
    .map_err(|_| -22)?;
    Ok(decoded.bytes())
}

#[inline(never)]
fn gm200_unpack_tagged(
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    bundle: u32,
    tag: u32,
    ws: &mut nv_rs_core::gpu::firmware_unpack::Workspace,
    out: &mut [u8],
) -> Result<usize, i32> {
    use nv_rs_core::gpu::firmware_unpack::{self, Limits};
    let rec = pack.tagged(bundle, tag).ok_or(-2)?;
    let decoded = firmware_unpack::unpack(
        rec.header,
        rec.stored,
        out,
        ws,
        Limits {
            max_output: out.len(),
            max_blocks: 4096,
            max_symbols: 8_000_000,
        },
    )
    .map_err(|_| -22)?;
    Ok(decoded.bytes())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AcrUnloadOutcome {
    Unlocked,
    RemainsLockedDesktop,
}

/// Runs GM200 ACR HS unload on PMU (`0x10a000`), verifying mailbox status and WPR1 unlock.
/// On desktop GM200 silicon (`BAR0[0x12e0]` bit 1 == 0), `0x1140bb8` halts cleanly with
/// `mb0 == 0x1f` (precondition refused) without unlocking WPR1 (`RemainsLockedDesktop`);
/// subsequent HS Level-3 `ACR_LOAD` (`0x11432b8`) re-authenticates WPR1 cleanly with `mb0 == 0`.
/// Reads GM200 WPR1 `ADDR_LO`/`ADDR_HI` via `0x100cd4` selectors `2`/`3`, rejecting
/// PRI-fault words (`0xffff_ffff`, `0xbad*`) and selector mismatches before classifying
/// whether WPR1 is locked (`lo <= hi && lo != 0`).
#[inline(never)]
fn gm200_read_wpr1_locked(guard: &mut LockedGpuRegisters) -> Result<bool, i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    guard.write(0x10_0cd4, 2)?;
    let lo_raw = guard.read(0x10_0cd4)?;
    guard.write(0x10_0cd4, 3)?;
    let hi_raw = guard.read(0x10_0cd4)?;
    if is_pri_fault_word(lo_raw)
        || is_pri_fault_word(hi_raw)
        || (lo_raw & 0xf) != 2
        || (hi_raw & 0xf) != 3
    {
        return Err(-5);
    }
    let wpr_lo = lo_raw >> 4;
    let wpr_hi = hi_raw >> 4;
    Ok(wpr_lo <= wpr_hi && wpr_lo != 0)
}

#[inline(never)]
fn gm200_acr_unload_verified(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    reserved_scratch: Option<&mut LegacyAcrScratch>,
) -> Result<AcrUnloadOutcome, i32> {
    use nv_rs_core::gpu::legacy_hal::chip::ChipId;
    let (u_bundle, u_sig) = ChipId::Gm200.acr_unload_bundles().ok_or(-22)?;
    let mb0 = run_legacy_acr_hs_falcon(
        guard,
        pack,
        u_bundle,
        u_sig,
        0x10_a000,
        true,
        None,
        None,
        reserved_scratch,
    )?;
    unsafe { nv_rs_bringup_note(pci, 0x4c47_00a2, mb0) };
    if mb0 == 0x1f {
        return Ok(AcrUnloadOutcome::RemainsLockedDesktop);
    }
    if mb0 != 0 {
        return Err(-5);
    }
    if gm200_read_wpr1_locked(guard)? {
        return Err(-5);
    }
    Ok(AcrUnloadOutcome::Unlocked)
}

/// Top-of-VRAM bytes reserved for GM200 EVO instmem + WPR1 + WPR1 shadow + PMU LS surfaces
/// (`phys_top - 8 MiB .. phys_top`).
const GM200_FIRMWARE_VRAM_RESERVE: u64 = 0x0080_0000;

#[inline(never)]
fn gm200_unpack_wpr_inputs(
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    scratch: &mut Gm200GrScratch,
) -> Result<(), i32> {
    scratch.netlist_len = gm200_unpack_direct(
        pack,
        GM200_NETLIST_DESC,
        &mut scratch.ws,
        &mut scratch.netlist,
    )?;
    scratch.fecs_sig_len = gm200_unpack_direct(
        pack,
        GM200_FECS_SIG_DESC,
        &mut scratch.ws,
        &mut scratch.fecs_sig,
    )?;
    scratch.fecs_bl_len = gm200_unpack_direct(
        pack,
        GM200_FECS_BL_IMG_DESC,
        &mut scratch.ws,
        &mut scratch.fecs_bl,
    )?;
    scratch.fecs_meta_len = gm200_unpack_direct(
        pack,
        GM200_FECS_BL_META_DESC,
        &mut scratch.ws,
        &mut scratch.fecs_meta,
    )?;
    scratch.gpccs_sig_len = gm200_unpack_direct(
        pack,
        GM200_GPCCS_SIG_DESC,
        &mut scratch.ws,
        &mut scratch.gpccs_sig,
    )?;
    scratch.gpccs_bl_len = gm200_unpack_direct(
        pack,
        GM200_GPCCS_BL_IMG_DESC,
        &mut scratch.ws,
        &mut scratch.gpccs_bl,
    )?;
    scratch.gpccs_meta_len = gm200_unpack_direct(
        pack,
        GM200_GPCCS_BL_META_DESC,
        &mut scratch.ws,
        &mut scratch.gpccs_meta,
    )?;
    scratch.pmu_sig_len = gm200_unpack_direct(
        pack,
        GM200_PMU_SIG_DESC,
        &mut scratch.ws,
        &mut scratch.pmu_sig,
    )?;
    scratch.pmu_loader_len = gm200_unpack_tagged(
        pack,
        GM200_PMU_LS_BUNDLE,
        0x12,
        &mut scratch.ws,
        &mut scratch.pmu_loader,
    )?;
    Ok(())
}

#[inline(never)]
fn gm200_validate_pmu_loader_ranges(
    pmu_loader: &nv_rs_core::gpu::lsf_entry::Loader,
    pmu_img_bytes: u32,
) -> Result<(), i32> {
    let img = u64::from(pmu_img_bytes);
    let app_size = u64::from(pmu_loader.app_size);
    let aligned =
        ((pmu_loader.app_start | pmu_loader.code_offset | pmu_loader.data_offset) & 255) == 0;
    let bl_aligned = pmu_loader
        .bootloader_size
        .checked_add(255)
        .map(|v| u64::from(v & !255));
    let data_off_aligned = pmu_loader
        .data_offset
        .checked_add(255)
        .map(|v| u64::from(v & !255));
    let app_size_aligned = pmu_loader
        .app_size
        .checked_add(255)
        .map(|v| u64::from(v & !255));
    let img_aligned = img.checked_add(255).map(|v| v & !255);
    let lsb_ok = match (bl_aligned, data_off_aligned, app_size_aligned, img_aligned) {
        (Some(bl), Some(code_span), Some(app_aligned), Some(img_al)) => {
            u64::from(pmu_loader.bootloader_size) <= img
                && bl <= img_al
                && app_aligned
                    .checked_sub(code_span)
                    .and_then(|lsb_data| bl.checked_add(code_span)?.checked_add(lsb_data))
                    .is_some_and(|total| total <= img_al)
        }
        _ => false,
    };
    let app_ok = u64::from(pmu_loader.app_start)
        .checked_add(app_size)
        .is_some_and(|end| end <= img);
    let code_in_app = u64::from(pmu_loader.code_offset)
        .checked_add(u64::from(pmu_loader.code_size))
        .is_some_and(|end| end <= app_size);
    let data_in_app = u64::from(pmu_loader.data_offset)
        .checked_add(u64::from(pmu_loader.data_size))
        .is_some_and(|end| end <= app_size);
    let code_ok = u64::from(pmu_loader.app_start)
        .checked_add(u64::from(pmu_loader.code_offset))
        .and_then(|start| start.checked_add(u64::from(pmu_loader.code_size)))
        .is_some_and(|end| end <= img);
    let data_ok = u64::from(pmu_loader.app_start)
        .checked_add(u64::from(pmu_loader.data_offset))
        .and_then(|start| start.checked_add(u64::from(pmu_loader.data_size)))
        .is_some_and(|end| end <= img);
    if !aligned || !lsb_ok || !app_ok || !code_in_app || !data_in_app || !code_ok || !data_ok {
        return Err(-22);
    }
    Ok(())
}

#[inline(never)]
fn gm200_validate_netlist_regions(scratch: &Gm200GrScratch) -> Result<(), i32> {
    use nv_rs_core::gpu::gr_netlist::{Limits as NetLimits, Netlist};
    let netlist = Netlist::parse(
        &scratch.netlist[..scratch.netlist_len],
        NetLimits {
            max_bytes: scratch.netlist_len,
            max_regions: 64,
        },
    )
    .map_err(|_| -22)?;
    let r4 = netlist.get(4).ok_or(-22)?;
    let r5 = netlist.get(5).ok_or(-22)?;
    let r7 = netlist.get(7).ok_or(-22)?;
    if r4.bytes.is_empty()
        || r5.bytes.is_empty()
        || r7.bytes.is_empty()
        || (r4.bytes.len() & 7) != 0
        || (r5.bytes.len() % 12) != 0
        || (r7.bytes.len() & 7) != 0
    {
        return Err(-22);
    }
    // Region 6 (`sw_nonctx`) is in the 580 GM200 netlist; without it GR would start unprepared.
    let nonctx = netlist.get(6).ok_or(-5)?;
    if nonctx.bytes.is_empty() || (nonctx.bytes.len() & 7) != 0 {
        return Err(-22);
    }
    Ok(())
}

#[inline(never)]
fn gm200_write_pmu_wpr_slot(
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    wpr_start: u64,
    pmu_args_off: u32,
    cursor: u32,
    scratch: &mut Gm200GrScratch,
) -> Result<(u32, u32), i32> {
    use nv_rs_core::gpu::{
        lsf_entry::{BootstrapOwner, Entry, Loader, Policy},
        lsf_image::Signature,
    };
    let pmu_img_rec = pack.tagged(GM200_PMU_LS_BUNDLE, 0x23).ok_or(-2)?;
    let pmu_img_bytes = pmu_img_rec.header.decoded_size;
    let pmu_loader =
        Loader::parse(&scratch.pmu_loader[..scratch.pmu_loader_len]).map_err(|_| -22)?;
    let pmu_sig = Signature::parse(&scratch.pmu_sig[..scratch.pmu_sig_len]).map_err(|_| -22)?;
    if pmu_sig.falcon_id() != 0 {
        return Err(-22);
    }
    let pmu_bl_imem_off = pmu_loader.bootloader_imem_offset;
    gm200_validate_pmu_loader_ranges(&pmu_loader, pmu_img_bytes)?;
    let policy = Policy {
        bootstrap_owner: BootstrapOwner::None, // 0 = PMU
        falcon_3a2: false,
        owner_513: false,
    };
    let mut pmu_entry = Entry::from_loader(pmu_sig, pmu_loader, pmu_img_bytes, policy);
    let pmu_pl = pmu_entry.place(cursor).map_err(|_| -22)?;
    let end = pmu_pl.next_offset as usize;
    if end > scratch.wpr_blob.len() || end > GM200_WPR1_BYTES as usize {
        return Err(-12);
    }
    for b in scratch.wpr_blob[cursor as usize..end].iter_mut() {
        *b = core::hint::black_box(0);
    }
    {
        let (hdr_area, rest) = scratch.wpr_blob.split_at_mut(pmu_pl.lsb_offset as usize);
        pmu_entry
            .write_headers(&mut hdr_area[0..24], &mut rest[0..240], true)
            .map_err(|_| -22)?;
    }
    let pmu_decoded = gm200_unpack_tagged(
        pack,
        GM200_PMU_LS_BUNDLE,
        0x23,
        &mut scratch.ws,
        &mut scratch.wpr_blob
            [pmu_pl.image_offset as usize..pmu_pl.image_offset as usize + pmu_img_bytes as usize],
    )?;
    if pmu_decoded != pmu_img_bytes as usize {
        return Err(-22);
    }
    pmu_entry
        .write_boot_descriptor(
            wpr_start,
            0,
            Some(pmu_args_off),
            &mut scratch.wpr_blob[pmu_pl.bootloader_data_offset as usize
                ..pmu_pl.bootloader_data_offset as usize + 84],
        )
        .map_err(|_| -22)?;
    Ok((pmu_pl.next_offset, pmu_bl_imem_off))
}

#[inline(never)]
fn gm200_write_gr_wpr_slot(
    kind: nv_rs_core::gpu::lsf_image::Kind,
    slot: usize,
    start_offset: u32,
    wpr_start: u64,
    scratch: &mut Gm200GrScratch,
) -> Result<u32, i32> {
    use nv_rs_core::gpu::{
        gr_images::{Architecture, Images},
        gr_netlist::{Limits as NetLimits, Netlist},
        lsf_entry::{BootstrapOwner, Entry, Policy},
        lsf_image::{Assets, Kind, Plan},
    };
    let netlist = Netlist::parse(
        &scratch.netlist[..scratch.netlist_len],
        NetLimits {
            max_bytes: scratch.netlist_len,
            max_regions: 64,
        },
    )
    .map_err(|_| -22)?;
    let images = Images::from_selected(&netlist, 3, Architecture::Falcon).map_err(|_| -22)?;
    let assets = match kind {
        Kind::Fecs => Assets {
            bootloader: &scratch.fecs_bl[..scratch.fecs_bl_len],
            metadata: &scratch.fecs_meta[..scratch.fecs_meta_len],
            signature: &scratch.fecs_sig[..scratch.fecs_sig_len],
        },
        Kind::Gpccs => Assets {
            bootloader: &scratch.gpccs_bl[..scratch.gpccs_bl_len],
            metadata: &scratch.gpccs_meta[..scratch.gpccs_meta_len],
            signature: &scratch.gpccs_sig[..scratch.gpccs_sig_len],
        },
    };
    let plan = Plan::selected_gv100(&images, kind, assets, 1, false).map_err(|_| -22)?;
    let policy = Policy {
        bootstrap_owner: BootstrapOwner::None, // 0 = PMU
        falcon_3a2: false,
        owner_513: false,
    };
    let mut entry = Entry::from_plan(&plan, policy);
    let pl = entry.place(start_offset).map_err(|_| -22)?;
    let end = pl.next_offset as usize;
    if end > scratch.wpr_blob.len() || end > GM200_WPR1_BYTES as usize {
        return Err(-12);
    }
    for b in scratch.wpr_blob[start_offset as usize..end].iter_mut() {
        *b = core::hint::black_box(0);
    }
    {
        let (hdr_area, rest) = scratch.wpr_blob.split_at_mut(pl.lsb_offset as usize);
        let h = slot * 24;
        entry
            .write_headers(&mut hdr_area[h..h + 24], &mut rest[0..240], true)
            .map_err(|_| -22)?;
    }
    plan.assemble(
        &mut scratch.wpr_blob
            [pl.image_offset as usize..pl.image_offset as usize + entry.image_bytes() as usize],
    )
    .map_err(|_| -22)?;
    entry
        .write_boot_descriptor(
            wpr_start,
            0,
            None,
            &mut scratch.wpr_blob
                [pl.bootloader_data_offset as usize..pl.bootloader_data_offset as usize + 84],
        )
        .map_err(|_| -22)?;
    Ok(pl.next_offset)
}

#[inline(never)]
fn gm200_compose_wpr1_blob(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    phys_vram_bytes: u64,
    scratch: &mut Gm200GrScratch,
) -> Result<(usize, u64, u32, u32), i32> {
    use nv_rs_core::gpu::{lsf_entry, lsf_image::Kind, pmu_ls_start};

    // 1. Unpack GM200 netlist + PMU/FECS/GPCCS bootloaders & LSF signatures from gm20x.fw.
    gm200_unpack_wpr_inputs(pack, scratch)?;
    // Validate required golden-context replay regions (4, 5, 6, 7) BEFORE any MMU/PMC write or WPR1 lock.
    gm200_validate_netlist_regions(scratch)?;

    let phys_top = phys_vram_bytes & !0x000f_ffff;
    if phys_top < 0x0400_0000 {
        return Err(-12);
    }
    let wpr_start = phys_top - 0x0040_0000;
    let pmu_hwcfg = guard.read(pmu_ls_start::HWCFG)?;
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(pmu_hwcfg) {
        return Err(-5);
    }
    let pmu_args_off = gm200_pmu_args_offset(pmu_ls_start::dmem_bytes(pmu_hwcfg))?;

    let cursor = lsf_entry::initial_cursor(3, 0).map_err(|_| -22)?;
    if (cursor as usize) > scratch.wpr_blob.len() || (cursor as usize) > GM200_WPR1_BYTES as usize {
        return Err(-12);
    }
    for b in scratch.wpr_blob[..cursor as usize].iter_mut() {
        *b = core::hint::black_box(0);
    }
    // Write PMU (slot 0), FECS (slot 1), GPCCS (slot 2), and terminator (slot 3).
    let (after_pmu, pmu_bl_imem_off) =
        gm200_write_pmu_wpr_slot(pack, wpr_start, pmu_args_off, cursor, scratch)?;
    let after_fecs = gm200_write_gr_wpr_slot(Kind::Fecs, 1, after_pmu, wpr_start, scratch)?;
    let after_gpccs = gm200_write_gr_wpr_slot(Kind::Gpccs, 2, after_fecs, wpr_start, scratch)?;
    // Terminator at slot 3 (+72): falcon_id = 0xffff_ffff.
    for i in 0..4 {
        scratch.wpr_blob[72 + i] = core::hint::black_box(0xff);
    }
    let total_blob = (after_gpccs.checked_add(0xfff).ok_or(-22)? & !0xfff) as usize;
    if total_blob > scratch.wpr_blob.len() || total_blob > GM200_WPR1_BYTES as usize {
        return Err(-12);
    }
    for b in scratch.wpr_blob[after_gpccs as usize..total_blob].iter_mut() {
        *b = core::hint::black_box(0);
    }
    Ok((total_blob, wpr_start, pmu_bl_imem_off, pmu_args_off))
}

#[inline(never)]
fn gm200_replay_sw_nonctx(
    guard: &mut LockedGpuRegisters,
    scratch: &Gm200GrScratch,
) -> Result<(), i32> {
    use nv_rs_core::gpu::gr_netlist::{Limits as NetLimits, Netlist};
    let netlist = Netlist::parse(
        &scratch.netlist[..scratch.netlist_len],
        NetLimits {
            max_bytes: scratch.netlist_len,
            max_regions: 64,
        },
    )
    .map_err(|_| -22)?;
    if let Some(nonctx) = netlist.get(6) {
        let mut off = 0usize;
        while off + 8 <= nonctx.bytes.len() {
            let reg = u32::from_le_bytes([
                nonctx.bytes[off],
                nonctx.bytes[off + 1],
                nonctx.bytes[off + 2],
                nonctx.bytes[off + 3],
            ]);
            let val = u32::from_le_bytes([
                nonctx.bytes[off + 4],
                nonctx.bytes[off + 5],
                nonctx.bytes[off + 6],
                nonctx.bytes[off + 7],
            ]);
            guard.write(reg, val)?;
            off += 8;
        }
    }
    Ok(())
}

/// Composes GM200 WPR1 (`PMU` + `FECS` + `GPCCS` LS images), writes it to VRAM via PRAMIN,
/// replays `sw_nonctx`, runs PMU ACR HS to lock WPR1 and bootstrap PMU LS, starts PMU LS and
/// issues `UNIT_ACR` region + FECS/GPCCS bootstrap commands, starts FECS & GPCCS in LS mode,
/// queries `FECS_METHOD_DISCOVER_IMAGE_SIZE`, and populates `scratch` for golden init.
/// Sets `*wpr1_locked = true` as soon as ACR HS locks WPR1 so callers always unlock WPR1 on error.
#[inline(never)]
fn gm200_boot_acr_and_fecs(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    phys_vram_bytes: u64,
    scratch: &mut Gm200GrScratch,
    acr_scratch: &mut LegacyAcrScratch,
    wpr1_locked: &mut bool,
    acr_falcon_halted: &mut bool,
    pmu_layout_out: &mut Option<(nv_rs_core::gpu::pmu_init::Layout, u32, u64)>,
) -> Result<u64, i32> {
    use nv_rs_core::gpu::legacy_hal::{chip::ChipId, pre_gsp_boot};

    let (total_blob, wpr_start, pmu_bl_imem_off, pmu_args_off) =
        gm200_compose_wpr1_blob(guard, pack, phys_vram_bytes, scratch)?;

    // Establish before any MMU/PMC write, engine reset, or WPR1 shadow upload that the loaded
    // pack carries valid, unpackable GM200 ACR unload and load images (including the load
    // image's 0x278-byte FLCN_ACR_DESC window at `os_data_off + 0x200`).
    preflight_gm200_acr_pack(guard, pack, acr_scratch)?;

    // 2. Enable per-VAS big-page-size bit (`0x100c80[11]`), ensure PFIFO/PGRAPH/PMU/CE enabled
    //    (keeping PDISP bit 30 untouched!), and reset PGRAPH cleanly.
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let mmu_ctrl = guard.read(0x10_0c80)?;
    if is_pri_fault_word(mmu_ctrl) {
        return Err(-5);
    }
    if (mmu_ctrl & 0x800) == 0 {
        guard.write(0x10_0c80, mmu_ctrl | 0x800)?;
        let _ = guard.read(0x10_0c80)?;
    }
    let pmc = guard.read(0x200)?;
    if is_pri_fault_word(pmc) {
        return Err(-5);
    }
    let want_pmc = pmc | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 13) | (1 << 21);
    if want_pmc != pmc {
        guard.write(0x200, want_pmc)?;
        let _ = guard.read(0x200)?;
        unsafe { nv_rs_os_busy_us(20) };
    }

    // If WPR1 is already locked from a prior unclean session, unlock and verify it first via ACR unload.
    // Mark `*wpr1_locked = true` on either a locked region or unreadable WPR1 bounds so a stale-lock
    // recovery error or unreadable state never falls through to generic runtime activation.
    let stale_wpr1_locked = match gm200_read_wpr1_locked(guard) {
        Ok(locked) => locked,
        Err(err) => {
            *wpr1_locked = true;
            return Err(err);
        }
    };
    if stale_wpr1_locked {
        *wpr1_locked = true;
        *acr_falcon_halted = false;
        let outcome = gm200_acr_unload_verified(pci, guard, pack, Some(acr_scratch))?;
        *acr_falcon_halted = true;
        match outcome {
            AcrUnloadOutcome::Unlocked => {
                *wpr1_locked = false;
            }
            AcrUnloadOutcome::RemainsLockedDesktop => {}
        }
    }

    // Pulse PFIFO + PGRAPH + CE0..2 reset (`NV_PMC_ENABLE` bits 6, 7, 8, 12, 21 — leaving
    // PMU bit 13 and PDISP bit 30 untouched) + clear pending GR/PFIFO interrupts so any
    // wedged PFIFO/PBDMA/FECS state from a prior session is cleanly reset.
    let reset_mask = (1 << 6) | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 21);
    gm200_pulse_pmc_reset(
        guard,
        pmc,
        want_pmc,
        reset_mask,
        |g, r| g.read(r),
        |g, r, v| g.write(r, v),
        |us| unsafe { nv_rs_os_busy_us(us) },
    )?;
    guard.write(0x7_0000, 1)?;
    let mut flushed = false;
    for _ in 0..10_000 {
        let fl = guard.read(0x7_0000)?;
        if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(fl) {
            return Err(-5);
        }
        if (fl & 1) == 0 {
            flushed = true;
            break;
        }
    }
    if !flushed {
        return Err(-110);
    }
    let _ = guard.write(0x40_0100, 0xffff_ffff);
    let _ = guard.write(0x2100, 0xffff_ffff);

    // 3. Write composed WPR1 image into shadow VRAM (`wpr_shadow = wpr_start - 1 MiB`) so ACR HS
    //    locks WPR1, copies shadow -> primary WPR1, verifies LSF signatures, and bootstraps PMU LS.
    let wpr_shadow = wpr_start.saturating_sub(0x10_0000);
    gm200_pramin_write_bytes(guard, wpr_shadow, &scratch.wpr_blob[..total_blob])?;

    // 4. Release FECS/GPCCS ctxsw reset (`0x409614`) BEFORE replaying `sw_nonctx` and syncing
    //    GPC MMU / FB / LTC config so PRI writes into SYS/GPC/BE units are not dropped while
    //    `SYS/GPC/BE_CONTEXT_RESET` is still asserted after `NV_PMC_ENABLE` reset.
    guard.write(0x40_9614, 0x70)?;
    let _ = guard.read(0x40_9614)?;
    unsafe { nv_rs_os_busy_us(10) };
    guard.write(0x40_9614, 0x770)?;
    let _ = guard.read(0x40_9614)?;
    unsafe { nv_rs_os_busy_us(10) };
    let read_checked = |g: &mut LockedGpuRegisters, reg: u32| -> Result<u32, i32> {
        let v = g.read(reg)?;
        if is_pri_fault_word(v) {
            return Err(-5);
        }
        Ok(v)
    };
    let mmu_now = read_checked(guard, 0x10_0c80)?;
    guard.write(0x41_8880, 0xf300_187f & mmu_now)?;
    guard.write(0x41_8890, 0)?;
    guard.write(0x41_8894, 0)?;
    gm200_replay_sw_nonctx(guard, scratch)?;
    let fb_cfg0 = read_checked(guard, 0x10_0800)?;
    guard.write(0x41_88ac, fb_cfg0)?;
    // `_nv033559rm` (`OBJGR+0xe88` in `grStateLoad`): mirror `NV_PFB_PRI_MMU_DEBUG_CTRL`
    // (`0x100cc4[18:17]`) into `NV_PGRAPH_PRI_GPCS_MMU_DEBUG_CTRL` (`0x4188b0[18:17]`), which
    // encodes the MMU debug buffer size (0=4K, 1=64K, 2=128K), NOT the big-page size.
    // `LiveEngine::init_maxwell_userd_bar1` later programs both `0x100cc4` and `0x4188b0`
    // together with the allocated debug buffer addresses.
    let fb_dbg_ctrl = read_checked(guard, 0x10_0cc4)?;
    let gpc_dbg_ctrl = read_checked(guard, 0x41_88b0)?;
    guard.write(0x41_88b0, (gpc_dbg_ctrl & 0xfff9_ffff) | (fb_dbg_ctrl & 0x0006_0000))?;
    let fb_cfg1 = read_checked(guard, 0x10_0804)?;
    guard.write(0x41_833c, fb_cfg1)?;
    let raw_ltc = read_checked(guard, 0x12_006c)?;
    let ltc_cnt = (raw_ltc & 0xf).min(8);
    if ltc_cnt != 0 {
        let w0 = read_checked(guard, 0x40_8850)?;
        guard.write(0x40_8850, (w0 & !0xf) | ltc_cnt)?;
        let w1 = read_checked(guard, 0x40_8958)?;
        guard.write(0x40_8958, (w1 & !0xf) | ltc_cnt)?;
    }
    guard.write(0x40_0500, 0x0001_0001)?;
    guard.write(0x40_0100, 0xffff_ffff)?;
    guard.write(0x40_013c, 0x0039_01f3)?;

    // 5. Run GM200 ACR HS on PMU (`0x10a000`): authenticates WPR1, locks WPR1, bootstraps PMU LS.
    //    Pass `wpr1_locked` as `started_out` and clear `*acr_falcon_halted` until the runner
    //    confirms Falcon halt so a halt timeout never skips unload based on an unlocked snapshot.
    let (acr_bundle, sig_bundle) = ChipId::Gm200.acr_firmware_bundles().ok_or(-22)?;
    *acr_falcon_halted = false;
    let mb0 = run_legacy_acr_hs_falcon(
        guard,
        pack,
        acr_bundle,
        sig_bundle,
        0x10_a000,
        true,
        Some((wpr_start, GM200_WPR1_BYTES, wpr_shadow)),
        Some(wpr1_locked),
        Some(acr_scratch),
    )?;
    *acr_falcon_halted = true;
    unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_MB0, mb0) };
    if mb0 != 0 {
        let mb1 = guard.read(0x10_a044).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0007, mb1) };
        return Err(-5);
    }
    *wpr1_locked = true;

    // 5b. Start PMU LS (bootstrapped into LS mode by ACR_LOAD) and send UNIT_ACR
    //     region + FECS/GPCCS bootstrap requests so PMU loads FECS & GPCCS in LS mode.
    let pmu_layout =
        gm200_boot_pmu_ls_and_bootstrap_gr(guard, wpr_start, pmu_bl_imem_off, pmu_args_off)?;
    unsafe { nv_rs_bringup_note(pci, 0x4c47_00a4, 1) };

    // 6. Start LS-bootstrapped FECS & GPCCS (`falcon_ls_start::fecs_start` / `gpccs_start` +
    //    `gr_fecs_start`: clear mailbox 0 via 0x409840, program 0x409a20 = 0x80000002,
    //    enable IRQs, start CPU via CPUCTL_ALIAS +0x130, wait for mailbox 0 == 1).
    let ctxsw_ctl = read_checked(guard, 0x40_9044)?;
    guard.write(0x40_9044, ctxsw_ctl & !(1 << 31))?;
    guard.write(0x40_9840, u32::MAX)?;
    guard.write(0x40_9800, 0)?;
    guard.write(0x40_9804, 1)?;
    guard.write(0x40_9818, 0)?;
    guard.write(0x40_910c, 0)?;
    guard.write(0x40_9a20, 0x8000_0002)?;
    guard.write(0x40_9010, 0xffd2)?;
    guard.write(0x40_901c, 0xfff2)?;
    guard.write(0x41_a10c, 0)?;
    guard.write(0x41_a010, 0xffd2)?;
    guard.write(0x41_a01c, 0xfff2)?;
    guard.write(0x40_9130, 0x2)?;
    guard.write(0x41_a130, 0x2)?;
    // Enable FECS (`CTXEN | MTHDEN`) and GPCCS (`CTXEN`) falcon interfaces after start.
    let fecs_itf = read_checked(guard, 0x40_9048)?;
    guard.write(0x40_9048, fecs_itf | 3)?;
    let gpccs_itf = read_checked(guard, 0x41_a048)?;
    guard.write(0x41_a048, gpccs_itf | 1)?;
    let mut fecs_ready = false;
    for _ in 0..50_000 {
        let m = guard.read(0x40_9800)?;
        if is_pri_fault_word(m) {
            return Err(-5);
        }
        if m == 1 || m == 0x55 {
            fecs_ready = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    if !fecs_ready {
        return Err(-110);
    }
    unsafe { nv_rs_bringup_note(pci, 0x4c47_00a5, 1) };
    if fecs_ready {
        // `_nv033527rm` + `_nv032220rm` + `_nv032224rm`: FECS watchdog timeout (`0x409500 = data`,
        // `0x409504 = method 0x21`, no wait), Maxwell host interrupt enable (`0x409c24 = 0xe0000`),
        // and PGRAPH FE/MEMFMT/MME/SKED/DS/PD/SCC HWW ESR enables.
        guard.write(0x40_9800, 0)?;
        guard.write(0x40_9500, 0x3fff_ffff)?;
        guard.write(0x40_9504, 0x21)?;
        guard.write(0x40_9c24, 0x000e_0000)?;
        guard.write(0x40_4000, 0xc000_0000)?;
        guard.write(0x40_4600, 0xc000_0000)?;
        guard.write(0x40_4490, 0xc000_0000)?;
        guard.write(0x40_7020, 0x4000_0000)?;
        guard.write(0x40_8030, 0xc000_0000)?;
        guard.write(0x40_6018, 0xc000_0000)?;
        guard.write(0x40_5840, 0xc000_0000)?;
        guard.write(0x40_5844, 0x00ff_ffff)?;
        // `_nv032233rm` (+0xf58), `_nv032236rm` (+0xf60), `_nv032215rm` (+0xf50),
        // and `_nv033426rm` (+0x10b0, GM200-only `0x400054 = 0x2c350f63`).
        guard.write(0x40_5848, 0xc000_0000)?;
        let w = read_checked(guard, 0x40_584c)?;
        guard.write(0x40_584c, w | 3)?;
        guard.write(0x40_0054, 0x2c35_0f63)?;
        // `_nv033298rm`: PGRAPH exception clear/enables + `_nv027658rm` (`0x2a04`) +
        // `_nv027667rm` (`0x4012c + p*0x2000 = 0x000f_4240`, 1_000_000).
        for reg in [
            0x40_0108, 0x40_0138, 0x40_0118, 0x40_0130, 0x40_011c, 0x40_0134,
        ] {
            guard.write(reg, 0xffff_ffff)?;
        }
        let bar1_lo = read_checked(guard, 0x8_8014)?;
        let bar1_hi = read_checked(guard, 0x8_8018)?;
        guard.write(0x12d0, (bar1_lo >> 26) | ((bar1_hi & 0xff) << 6))?;
        guard.write(0x2a0c, 0x803f_ffff)?;
        let w = read_checked(guard, 0x2a04)?;
        guard.write(0x2a04, w | 0x3fff_ffff)?;
        for p in 0u32..3 {
            guard.write(0x4_012c + p * 0x2000, 0x000f_4240)?;
        }
    }

    // 7. Probe GM200 GPC/TPC/PPC floorsweep for golden context initialization,
    //    rejecting PRI-fault readbacks before issuing per-GPC/TPC/PPC register writes.
    let raw_gpcs = guard.read(0x40_9604)?;
    if is_pri_fault_word(raw_gpcs) {
        return Err(-5);
    }
    let num_gpcs = (raw_gpcs & 0x1f).min(6) as usize;
    let mut total_tpcs = 0u8;
    let mut gpc_ppcs = [0u32; 6];
    for g in 0..num_gpcs {
        // `_nv033435rm`: `NV_PGRAPH_PRI_GPCn_GPCCS_FS_GPC` (`0x502608 + g * 0x8000`)
        // carries `NUM_AVAILABLE_TPCS` in `[4:0]` and `NUM_AVAILABLE_PPCS` in `[20:16]`.
        let raw_fs = guard.read(0x50_2608 + (g as u32) * 0x8000)?;
        if is_pri_fault_word(raw_fs) {
            return Err(-5);
        }
        let tpc = (raw_fs & 0x1f).min(4) as u8;
        scratch.gpc_tpc_counts[g] = tpc;
        gpc_ppcs[g] = ((raw_fs >> 16) & 0x1f).min(4);
        total_tpcs = total_tpcs.saturating_add(tpc);
    }
    scratch.gpc_count = num_gpcs as u8;
    scratch.tpc_count = total_tpcs;
    if fecs_ready {
        // `_nv033298rm` (`grStateLoad`): per-PPC, per-GPC, per-TPC, and per-LTC HWW/exception
        // enables (`_nv032397rm`, `_nv032403rm`, `_nv033549rm`, `_nv033185rm`).
        for g in 0..num_gpcs {
            let gpc_base = 0x50_0000u32 + (g as u32) * 0x8000;
            let ppc_cnt = gpc_ppcs[g];
            for p in 0..ppc_cnt {
                let _ = guard.write(gpc_base + 0x3000 + p * 0x200 + 0x38, 0xc000_0000);
            }
            let tpcs = u32::from(scratch.gpc_tpc_counts[g]);
            if tpcs != 0 {
                let _ = guard.write(gpc_base + 0x420, 0xc000_0000);
                let _ = guard.write(gpc_base + 0x900, 0xc000_0000);
                let _ = guard.write(gpc_base + 0x824, 0xc000_0000);
            }
            let _ = guard.write(gpc_base + 0x1028, 0xc000_0000);
            for t in 0..tpcs {
                let tpc_base = gpc_base + 0x4000 + t * 0x800;
                let _ = guard.write(tpc_base + 0x508, 0xffff_ffff);
                let _ = guard.write(tpc_base + 0x50c, 0xffff_ffff);
                let _ = guard.write(gpc_base + 0x84, 0xc000_0000);
                let _ = guard.write(tpc_base + 0x430, 0x403f_0000);
                for half in 0u32..2 {
                    let _ = guard.write(tpc_base + 0x610, 1);
                    let _ = guard.write(tpc_base + 0x72c + (half << 7), 4);
                }
            }
            let _ = guard.write(gpc_base + 0x2c90, 0xffff_ffff);
            let _ = guard.write(gpc_base + 0x2c94, 0xffff_ffff);
        }
        for l in 0..ltc_cnt {
            let base = 0x41_0144u32 + l * 0x800;
            let _ = guard.write(base, 0x4000_0000);
            let _ = guard.write(base - 0xd4, 0x4000_0000);
            let _ = guard.write(base + 0xc0, 0xffff_ffff);
            let _ = guard.write(base + 0xc4, 0xffff_ffff);
        }
        // `_nv033717rm`: GM200 GPC MMU bit 25:24 enable.
        let v = read_checked(guard, 0x41_88a4)?;
        guard.write(0x41_88a4, v | 0x0300_0000)?;
    }

    // 8. Query real GR context buffer sizes via FECS methods:
    //    `0x10` (MAIN), `0x16` (ZCULL), `0x25` (PM), `0x1a` (PREEMPT)
    //    (`0x409500` = data, `0x409504` = method push, polling mailbox 0 != 0).
    let query_fecs_size = |guard: &mut LockedGpuRegisters, method: u32| -> Result<u64, i32> {
        guard.write(0x40_9840, u32::MAX)?;
        guard.write(0x40_9800, 0)?;
        guard.write(0x40_9500, 0)?;
        guard.write(0x40_9504, method)?;
        for _ in 0..50_000 {
            let v = guard.read(0x40_9800)?;
            if v != 0 {
                if v >= 0x1000 && (v & 3) == 0 && !is_pri_fault_word(v) {
                    return Ok(u64::from(v));
                }
                return Err(-5);
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        Err(-110)
    };
    let main_size = query_fecs_size(guard, pre_gsp_boot::FECS_METHOD_DISCOVER_IMAGE_SIZE)?;
    scratch.zcull_ctx_size = query_fecs_size(guard, 0x16)?;
    // Optional PM/PREEMPT queries: stop after an unconfirmed timeout so a late reply to `0x25`
    // cannot be misread as the reply to `0x1a`.
    match query_fecs_size(guard, 0x25) {
        Ok(pm_sz) => {
            scratch.pm_ctx_size = pm_sz;
            scratch.preempt_ctx_size = query_fecs_size(guard, 0x1a).unwrap_or(0);
        }
        Err(_) => {
            scratch.pm_ctx_size = 0;
            scratch.preempt_ctx_size = 0;
        }
    }
    *pmu_layout_out = pmu_layout;
    Ok(main_size)
}

/// Executes a slice of `legacy_hal::MmioOp` against a locked BAR0 register guard,
/// returning the last read value (if any). A poll that reads a lost BAR0 or never
/// matches reports `-5` (`-EIO`) / `-110` (`-ETIMEDOUT`) instead of continuing
/// silently with a stale readback.
#[inline(never)]
fn exec_legacy_mmio_ops(
    guard: &mut LockedGpuRegisters,
    ops: &[nv_rs_core::gpu::legacy_hal::MmioOp],
) -> Result<u32, i32> {
    use nv_rs_core::gpu::legacy_hal::MmioOp;
    nv_rs_core::gpu::legacy_hal::pre_gsp_boot::exec_mmio_ops(
        |op| match op {
            MmioOp::Write32 { reg, val } => guard.write(reg, val).map(|()| 0),
            MmioOp::Read32 { reg } => guard.read(reg),
            MmioOp::Poll32 { .. } => Err(-22),
        },
        ops,
        || unsafe { nv_rs_os_busy_us(1) },
    )
    .map_err(|error| match error {
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::Register(errno) => errno,
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::BusLost => -5,
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::Timeout => -110,
    })
}

/// Live pre-GSP bring-up for Maxwell (`GM107`–`GM206`) and Pascal (`GP100`–`GP108`),
/// wired directly to `nv_rs_core::gpu::legacy_hal::{chip, mmu_v1, mmu_v2_pascal, pre_gsp_boot, fifo}`.
///
/// GV100 (Volta) never enters this function and remains 100% on the existing faithful
/// `run_first_open_stages` path.
#[inline(never)]
fn boot_maxwell_pascal_pre_gsp(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    level: u32,
    runtime: bool,
) -> Result<(), i32> {
    use nv_rs_core::gpu::legacy_hal::chip::ChipId;
    if !runtime || level == 0 || profile.id != ChipId::Gp100 {
        return boot_maxwell_pascal_pre_gsp_inner(lease, profile, level, runtime);
    }
    let mut guard = unsafe { lease.lock_register_io()? };
    let owner_slot = crate::gpu_registry::key_for(lease)?.index() as usize;
    PascalFlushOwnerStore::prepare(owner_slot, &mut guard)?;
    let page = match PascalFlushPage::allocate(owner_slot, &mut guard) {
        Ok(page) => page,
        Err(error) => {
            PascalFlushOwnerStore::cancel(owner_slot, guard.pci_token());
            return Err(error);
        }
    };
    let configured = page.program(&mut guard);
    if let Err(error) = configured {
        return retire_pascal_flush_page(page, &mut guard).and(Err(error));
    }
    drop(guard);

    let result = boot_maxwell_pascal_pre_gsp_inner(lease, profile, level, runtime);
    let mut guard = match unsafe { lease.lock_register_io() } {
        Ok(guard) => guard,
        Err(error) => {
            if let Err(page) = PascalFlushOwnerStore::retain_reserved(page) {
                return Err(PascalFlushRetireFailure {
                    error: -16,
                    owner: Some(page),
                }
                .preserve());
            }
            return Err(error);
        }
    };
    let retired = retire_pascal_flush_page(page, &mut guard);
    result.and(retired)
}

fn retire_pascal_flush_page(
    page: PascalFlushPage,
    guard: &mut LockedGpuRegisters,
) -> Result<(), i32> {
    match page.retire(guard) {
        Ok(()) => Ok(()),
        Err(failure) => Err(failure.preserve()),
    }
}

#[allow(dead_code)] // backing/mapping tokens document and retain the force-close ownership set
struct PascalFlushPage {
    owner_slot: usize,
    pci: *mut core::ffi::c_void,
    dma: crate::dma::LinuxDma,
    backing: nv_rs_core::dma::Backing,
    mapping: nv_rs_core::dma::DeviceMapping,
}

enum PascalFlushOwnerState {
    Reserved(*mut core::ffi::c_void),
    Retiring(*mut core::ffi::c_void),
    Retained(PascalFlushPage),
    RetainedConflict(PascalFlushPage, PascalFlushPage),
    MarkerConflict(*mut core::ffi::c_void, PascalFlushPage),
}

struct PascalFlushOwnerStore(
    core::cell::UnsafeCell<[Option<PascalFlushOwnerState>; crate::gpu_registry::MAX_GPUS]>,
);

// Every access is serialized by the same IRQ-saving registry lock that owns
// the stable GPU slot index. DMA cleanup and MMIO happen only after releasing it.
unsafe impl Sync for PascalFlushOwnerStore {}

static PASCAL_FLUSH_OWNERS: PascalFlushOwnerStore = PascalFlushOwnerStore(
    core::cell::UnsafeCell::new([const { None }; crate::gpu_registry::MAX_GPUS]),
);

impl PascalFlushOwnerStore {
    fn lock() -> usize {
        unsafe extern "C" {
            fn nv_rs_gpu_registry_lock() -> usize;
        }
        unsafe { nv_rs_gpu_registry_lock() }
    }

    fn unlock(flags: usize) {
        unsafe extern "C" {
            fn nv_rs_gpu_registry_unlock(flags: usize);
        }
        unsafe { nv_rs_gpu_registry_unlock(flags) }
    }

    fn prepare(slot: usize, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let pci = guard.pci_token();
        let flags = Self::lock();
        let slots = unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() };
        let target = &mut slots[slot];
        let retained = match target.take() {
            None => {
                *target = Some(PascalFlushOwnerState::Reserved(pci));
                None
            }
            Some(PascalFlushOwnerState::Retained(page)) if page.pci == pci => {
                *target = Some(PascalFlushOwnerState::Retiring(pci));
                Some(page)
            }
            Some(state) => {
                *target = Some(state);
                Self::unlock(flags);
                return Err(-16);
            }
        };
        Self::unlock(flags);
        if let Some(page) = retained {
            match page.retire_unreserved(guard) {
                Ok(()) => Self::transition_marker(slot, pci, true, None)?,
                Err(failure) => {
                    let error = failure.error;
                    Self::transition_marker(slot, pci, false, failure.owner)?;
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn cancel(slot: usize, pci: *mut core::ffi::c_void) {
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        if matches!(target, Some(PascalFlushOwnerState::Reserved(owner)) if *owner == pci) {
            *target = None;
        }
        Self::unlock(flags);
    }

    fn begin_retire(page: &PascalFlushPage) -> Result<(), i32> {
        let slot = page.owner_slot;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        let result = match target {
            Some(PascalFlushOwnerState::Reserved(pci)) if *pci == page.pci => {
                *target = Some(PascalFlushOwnerState::Retiring(page.pci));
                Ok(())
            }
            _ => Err(-16),
        };
        Self::unlock(flags);
        result
    }

    fn retain_reserved(page: PascalFlushPage) -> Result<(), PascalFlushPage> {
        let slot = page.owner_slot;
        let pci = page.pci;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        if matches!(target, Some(PascalFlushOwnerState::Reserved(owner)) if *owner == pci) {
            *target = Some(PascalFlushOwnerState::Retained(page));
            Self::unlock(flags);
            return Ok(());
        }
        Self::unlock(flags);
        Err(page)
    }

    fn transition_marker(
        slot: usize,
        pci: *mut core::ffi::c_void,
        reserve: bool,
        retained: Option<PascalFlushPage>,
    ) -> Result<(), i32> {
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        let result = if matches!(target, Some(PascalFlushOwnerState::Retiring(owner)) if *owner == pci)
        {
            *target = retained
                .map(PascalFlushOwnerState::Retained)
                .or_else(|| reserve.then_some(PascalFlushOwnerState::Reserved(pci)));
            Ok(())
        } else {
            Err(-16)
        };
        Self::unlock(flags);
        result
    }

    fn retain_retiring(page: PascalFlushPage) {
        let slot = page.owner_slot;
        let pci = page.pci;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        *target = match target.take() {
            Some(PascalFlushOwnerState::Retiring(owner)) if owner == pci => {
                Some(PascalFlushOwnerState::Retained(page))
            }
            Some(PascalFlushOwnerState::Retained(prior)) => {
                Some(PascalFlushOwnerState::RetainedConflict(prior, page))
            }
            Some(PascalFlushOwnerState::Reserved(owner))
            | Some(PascalFlushOwnerState::Retiring(owner)) => {
                Some(PascalFlushOwnerState::MarkerConflict(owner, page))
            }
            Some(PascalFlushOwnerState::RetainedConflict(first, second)) => {
                // A conflict state rejects every new prepare, so a third owner
                // cannot be produced through the serialized runtime path.
                *target = Some(PascalFlushOwnerState::RetainedConflict(first, second));
                Self::unlock(flags);
                return;
            }
            Some(PascalFlushOwnerState::MarkerConflict(owner, prior)) => {
                *target = Some(PascalFlushOwnerState::MarkerConflict(owner, prior));
                Self::unlock(flags);
                return;
            }
            None => Some(PascalFlushOwnerState::Retained(page)),
        };
        Self::unlock(flags);
    }
}

struct PascalFlushRetireFailure {
    error: i32,
    owner: Option<PascalFlushPage>,
}

impl PascalFlushRetireFailure {
    fn preserve(self) -> i32 {
        let error = self.error;
        if let Some(owner) = self.owner {
            PascalFlushOwnerStore::retain_retiring(owner);
        }
        error
    }
}

impl PascalFlushPage {
    fn allocate(owner_slot: usize, guard: &mut LockedGpuRegisters) -> Result<Self, i32> {
        use nv_rs_core::dma::Backend;
        use nv_rs_core::gpu::acr_inputs::FLUSH_BYTES;
        let mut dma = unsafe { crate::dma::LinuxDma::from_owned_pci(guard.pci_token(), 32) }
            .map_err(|error| error.0)?;
        let backing = match dma.allocate(FLUSH_BYTES, FLUSH_BYTES) {
            Ok(backing) => backing,
            Err(error) => return dma.close_in_place().map_err(|e| e.0).and(Err(error.0)),
        };
        let mapping = match dma.map(&backing) {
            Ok(mapping) => mapping,
            Err(error) => {
                dma.release(&backing).map_err(|e| e.0)?;
                dma.close_in_place().map_err(|e| e.0)?;
                return Err(error.0);
            }
        };
        if mapping.address == 0
            || mapping.address % FLUSH_BYTES != 0
            || mapping
                .address
                .checked_add(FLUSH_BYTES)
                .is_none_or(|end| end > 1u64 << 32)
        {
            dma.unmap(&backing, &mapping).map_err(|e| e.0)?;
            dma.release(&backing).map_err(|e| e.0)?;
            dma.close_in_place().map_err(|e| e.0)?;
            return Err(-22);
        }
        Ok(Self {
            owner_slot,
            pci: guard.pci_token(),
            dma,
            backing,
            mapping,
        })
    }

    fn program(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        use nv_rs_core::gpu::acr_inputs::{FLUSH_ADDRESS_REGISTER, FLUSH_ADDRESS_SHIFT};
        let previous = guard.read(FLUSH_ADDRESS_REGISTER)?;
        let address = (self.mapping.address >> FLUSH_ADDRESS_SHIFT) as u32;
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00e0, previous) };
        guard.write(FLUSH_ADDRESS_REGISTER, address)?;
        if guard.read(FLUSH_ADDRESS_REGISTER)? != address {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00e1, address) };
        Ok(())
    }

    fn retire(self, guard: &mut LockedGpuRegisters) -> Result<(), PascalFlushRetireFailure> {
        if let Err(error) = PascalFlushOwnerStore::begin_retire(&self) {
            return Err(PascalFlushRetireFailure {
                error,
                owner: Some(self),
            });
        }
        let slot = self.owner_slot;
        let pci = self.pci;
        match self.retire_unreserved(guard) {
            Ok(()) => PascalFlushOwnerStore::transition_marker(slot, pci, false, None)
                .map_err(|error| PascalFlushRetireFailure { error, owner: None }),
            Err(failure) => Err(failure),
        }
    }

    fn retire_unreserved(
        mut self,
        guard: &mut LockedGpuRegisters,
    ) -> Result<(), PascalFlushRetireFailure> {
        use nv_rs_core::gpu::acr_inputs::FLUSH_ADDRESS_REGISTER;
        unsafe extern "C" {
            fn nv_rs_pci_quiesce_dma(pci: *mut core::ffi::c_void) -> i32;
        }
        let status = unsafe { nv_rs_pci_quiesce_dma(guard.pci_token()) };
        if status != 0 {
            return Err(PascalFlushRetireFailure {
                error: status,
                owner: Some(self),
            });
        }
        // Do not republish the previous driver's retired IOVA. Keep the
        // new mapping alive if clearing the register cannot be verified.
        let idle = match guard.read(0x88004) {
            Ok(idle) => idle,
            Err(error) => {
                return Err(PascalFlushRetireFailure {
                    error,
                    owner: Some(self),
                })
            }
        };
        if idle == u32::MAX || (idle & 0xfff0_0000) == 0xbad0_0000 || idle & 4 != 0 {
            return Err(PascalFlushRetireFailure {
                error: -5,
                owner: Some(self),
            });
        }
        if let Err(error) = guard.write(FLUSH_ADDRESS_REGISTER, 0) {
            return Err(PascalFlushRetireFailure {
                error,
                owner: Some(self),
            });
        }
        match guard.read(FLUSH_ADDRESS_REGISTER) {
            Ok(0) => {}
            Ok(_) => {
                return Err(PascalFlushRetireFailure {
                    error: -5,
                    owner: Some(self),
                })
            }
            Err(error) => {
                return Err(PascalFlushRetireFailure {
                    error,
                    owner: Some(self),
                })
            }
        }
        // All device reachability checks above have succeeded. Let the one
        // owned DMA context retire its mapping, backing and PCI reference as a
        // single cleanup operation; a partial unmap must never be retried.
        if let Err(error) = unsafe { self.dma.force_close() } {
            return Err(PascalFlushRetireFailure {
                error: error.0,
                owner: Some(self),
            });
        }
        Ok(())
    }
}

#[cfg(not(nv_rs_edu_guest))]
enum LegacyIna3221Poll {
    /// Monitor responded with valid TI INA3221 Mfg/Die IDs; sample is `Some(mw)` when in range.
    Identified(Option<u32>),
    /// Bus error, NACK, or unexpected Mfg/Die IDs, with a compact diagnostic reason and
    /// `NV_PMGR_I2C_OVERRIDE` readback byte after attempting bit-bang enable (`0x07`).
    Unavailable {
        code: u8,
        override_rb: u8,
        retryable: bool,
    },
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn poll_legacy_ina3221(
    lease: &GpuLease,
    cfg: nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221,
    probe_override: bool,
    is_gm200: bool,
) -> LegacyIna3221Poll {
    use nv_rs_core::gpu::pmgr_i2c::{
        ina3221_read_board_power_fxp8_8, ina3221_read_board_power_hw_fxp8_8, port_reg, I2cError,
        INA3221_DIE_ID_3221, INA3221_MFG_ID_TI, OFF_OVERRIDE, OVERRIDE_SCL_OUT, OVERRIDE_SDA_OUT,
        OVERRIDE_SIGNALS_ENABLE,
    };
    use nv_rs_core::gpu::registers::RegisterIo;

    let Ok(mut regs) = (unsafe { lease.lock_register_io() }) else {
        return LegacyIna3221Poll::Unavailable {
            code: 1,
            override_rb: 0,
            retryable: true,
        };
    };
    let shunts = [
        u32::from(cfg.shunts_fxp8_8[0]),
        u32::from(cfg.shunts_fxp8_8[1]),
        u32::from(cfg.shunts_fxp8_8[2]),
    ];
    let res = if is_gm200 {
        match ina3221_read_board_power_hw_fxp8_8(
            &mut regs,
            u32::from(cfg.port),
            cfg.addr_7bit,
            shunts,
            |us| unsafe { nv_rs_os_busy_us(us) },
        ) {
            Ok(reading) => Ok(reading),
            Err(I2cError::BusBusy) => Err(I2cError::BusBusy),
            Err(_) => ina3221_read_board_power_fxp8_8(
                &mut regs,
                u32::from(cfg.port),
                cfg.addr_7bit,
                shunts,
                &mut |us| unsafe { nv_rs_os_busy_us(us) },
            ),
        }
    } else {
        ina3221_read_board_power_fxp8_8(
            &mut regs,
            u32::from(cfg.port),
            cfg.addr_7bit,
            shunts,
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
    };
    match res {
        Ok(reading) => {
            if reading.mfg_id != INA3221_MFG_ID_TI || reading.die_id != INA3221_DIE_ID_3221 {
                return LegacyIna3221Poll::Unavailable {
                    code: 7,
                    override_rb: 0,
                    retryable: false,
                };
            }
            let mw = (100..=450_000)
                .contains(&reading.total_mw)
                .then_some(reading.total_mw);
            LegacyIna3221Poll::Identified(mw)
        }
        Err(err) => {
            let (code, retryable) = match err {
                I2cError::InvalidPort => (2, false),
                I2cError::BusError => (3, false),
                I2cError::NoAck => (4, true),
                I2cError::Timeout => (5, true),
                I2cError::BusBusy => (6, true),
            };
            let override_rb = if probe_override && !matches!(err, I2cError::BusBusy) {
                if let Some(ov_reg) = port_reg(u32::from(cfg.port), OFF_OVERRIDE) {
                    if let Ok(prev) = regs.read32(ov_reg) {
                        let _ = regs.write32(
                            ov_reg,
                            OVERRIDE_SIGNALS_ENABLE | OVERRIDE_SCL_OUT | OVERRIDE_SDA_OUT,
                        );
                        let rb = regs.read32(ov_reg).unwrap_or(0) as u8;
                        let _ = regs.write32(ov_reg, prev & !OVERRIDE_SIGNALS_ENABLE);
                        rb
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                0
            };
            LegacyIna3221Poll::Unavailable {
                code,
                override_rb,
                retryable,
            }
        }
    }
}

#[inline(never)]
#[cfg(not(nv_rs_edu_guest))]
fn log_i2c2_lock_probe(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    base_note: u32,
) {
    let cntl = guard.read(0x00_d040).unwrap_or(u32::MAX);
    let mut packed = 0u32;
    for (i, v) in [7u32, 6, 5, 4].into_iter().enumerate() {
        let _ = guard.write(0x00_d054, v);
        let rb = guard.read(0x00_d054).unwrap_or(0xff) & 0xff;
        packed |= rb << (i * 8);
    }
    let _ = guard.write(0x00_d054, 0x03);
    // Read-only reads of SCTL (0x10a240) and SCTL1 (0x10a250); NEVER writes 0x10a250.
    let sctl = guard.read(0x10_a240).unwrap_or(u32::MAX);
    let sctl1 = guard.read(0x10_a250).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, base_note, cntl);
        nv_rs_bringup_note(pci, base_note + 1, packed);
        nv_rs_bringup_note(pci, base_note + 2, sctl);
        nv_rs_bringup_note(pci, base_note + 3, sctl1);
    }
}

#[inline(never)]
#[cfg(not(nv_rs_edu_guest))]
fn dump_gm200_baseline_snapshot(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    base_note: u32,
) {
    static REGS: [u32; 50] = [
        // Voltage & thermal
        0x02_0340, 0x02_0344, 0x02_00f8,
        // Core clock / PLL / mux
        0x00_e800, 0x00_e804, 0x13_7100, 0x13_717c, 0x13_71d0, 0x13_71d4, 0x13_71d8, 0x13_726c,
        0x13_7000, 0x13_7004, 0x13_7140, 0x13_7120, 0x13_73f4,
        // All 6 FBPA training status registers
        0x11_0974, 0x11_1974, 0x11_2974, 0x11_3974, 0x11_4974, 0x11_5974,
        // FBPA / FBIO / DRAMPLL state
        0x10_f200, 0x10_f344, 0x10_f348, 0x10_f800, 0x10_f830, 0x10_f978,
        0x13_2000, 0x13_2004, 0x13_2020, 0x13_2024, 0x13_202c, 0x13_2030, 0x13_2034,
        // PMGR I2C1/I2C2 (CPU-side visibility) & PMU/PBUS
        0x00_d034, 0x00_d040, 0x00_d048, 0x00_d054, 0x00_d058, 0x10_a100, 0x00_1700,
        // FBHUB, self-refresh, training cmds & MMU ctrl
        0x10_0770, 0x10_0778, 0x10_f090, 0x10_f210, 0x10_f910, 0x10_f914, 0x10_f698, 0x10_0c80,
    ];
    for (idx, &reg) in REGS.iter().enumerate() {
        unsafe {
            nv_rs_bringup_note(
                pci,
                base_note + idx as u32,
                guard.read(reg).unwrap_or(u32::MAX),
            );
        }
    }
}

#[inline(never)]
#[cfg(not(nv_rs_edu_guest))]
fn probe_gm200_pramin_ro_control(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    base_note: u32,
    vram_addr: u64,
) -> bool {
    const PRAMIN_WIN_REG: u32 = 0x0000_1700;
    const PRAMIN_DATA: u32 = 0x0070_0000;
    let Ok(_pramin) = guard.try_lock_pramin() else {
        unsafe { nv_rs_bringup_note(pci, base_note, 0x8000) };
        return false;
    };
    let Ok(saved_win) = guard.read(PRAMIN_WIN_REG) else {
        unsafe { nv_rs_bringup_note(pci, base_note, 0x8001) };
        return false;
    };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(saved_win) {
        unsafe { nv_rs_bringup_note(pci, base_note, 0x8001) };
        return false;
    }
    let win = (vram_addr >> 16) as u32;
    let off = (vram_addr & 0xfffc) as u32;
    if guard.write(PRAMIN_WIN_REG, win).is_err() {
        unsafe { nv_rs_bringup_note(pci, base_note, 0x8002) };
        return false;
    }
    let win_rb = guard.read(PRAMIN_WIN_REG).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, base_note, win_rb) };
    let val = guard.read(PRAMIN_DATA + off).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, base_note + 1, val) };
    let restore_ok = crate::gpu::pramin_verify_restore(
        pci,
        guard,
        saved_win,
        |g, w| g.write(PRAMIN_WIN_REG, w).is_ok(),
        |g| g.read(PRAMIN_WIN_REG).ok(),
    );
    let ok = restore_ok
        && win_rb == win
        && val != u32::MAX
        && !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(val);
    unsafe { nv_rs_bringup_note(pci, base_note + 2, u32::from(ok)) };
    ok
}

#[inline(never)]
#[cfg(not(nv_rs_edu_guest))]
fn dump_gm200_mclk_post_regs(pci: *mut core::ffi::c_void, guard: &mut LockedGpuRegisters) {
    for (idx, reg) in [
        0x02_0344u32,
        0x10_f200,
        0x10_f800,
        0x10_f978,
        0x11_0974,
        0x11_1974,
        0x00_1620,
        0x00_26f0,
        0x10_a7c4,
        0x10_a100,
        0x13_73f4,
    ]
    .into_iter()
    .enumerate()
    {
        unsafe {
            nv_rs_bringup_note(
                pci,
                0x4c47_02f0 + idx as u32,
                guard.read(reg).unwrap_or(u32::MAX),
            );
        }
    }
}

#[inline(never)]
#[cfg(not(nv_rs_edu_guest))]
fn probe_gm200_single_pramin_dword(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    vram_addr: u64,
) -> bool {
    const PRAMIN_WIN_REG: u32 = 0x0000_1700;
    const PRAMIN_DATA: u32 = 0x0070_0000;
    const NV_UFLUSH_FB_FLUSH: u32 = 0x0007_0000;
    const PATTERN: u32 = 0xa5a5_5a5a;

    unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 1) };
    let Ok(_pramin) = guard.try_lock_pramin() else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8000) };
        return false;
    };
    let Ok(saved_win) = guard.read(PRAMIN_WIN_REG) else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8001) };
        return false;
    };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(saved_win) {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8001) };
        return false;
    }
    let restore = |g: &mut LockedGpuRegisters| {
        crate::gpu::pramin_verify_restore(
            pci,
            g,
            saved_win,
            |g, w| g.write(PRAMIN_WIN_REG, w).is_ok(),
            |g| g.read(PRAMIN_WIN_REG).ok(),
        )
    };
    let win = (vram_addr >> 16) as u32;
    let off = (vram_addr & 0xfffc) as u32;
    if guard.write(PRAMIN_WIN_REG, win).is_err() {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8002) };
        return false;
    }
    let orig = guard.read(PRAMIN_DATA + off).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_02fc, orig);
    }
    if orig == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig) {
        let _ = restore(guard);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8003) };
        return false;
    }
    unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 2) };
    let _ = guard.write(PRAMIN_DATA + off, PATTERN);
    let _ = guard.write(NV_UFLUSH_FB_FLUSH, 1);
    for _ in 0..1_000u32 {
        match guard.read(NV_UFLUSH_FB_FLUSH) {
            Ok(v) if v == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) => {
                let _ = restore(guard);
                unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8005) };
                return false;
            }
            Ok(v) if (v & 1) == 0 => break,
            Err(_) => {
                let _ = restore(guard);
                unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8005) };
                return false;
            }
            _ => unsafe { nv_rs_os_busy_us(1) },
        }
    }
    unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 3) };
    let got = guard.read(PRAMIN_DATA + off).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_02fd, got) };
    if got == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(got) {
        let _ = restore(guard);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8004) };
        return false;
    }
    let _ = guard.write(PRAMIN_DATA + off, orig);
    let _ = guard.write(NV_UFLUSH_FB_FLUSH, 1);
    for _ in 0..1_000u32 {
        match guard.read(NV_UFLUSH_FB_FLUSH) {
            Ok(v) if v == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) => {
                let _ = restore(guard);
                unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8006) };
                return false;
            }
            Ok(v) if (v & 1) == 0 => break,
            Err(_) => {
                let _ = restore(guard);
                unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 0x8006) };
                return false;
            }
            _ => unsafe { nv_rs_os_busy_us(1) },
        }
    }
    let restore_ok = restore(guard);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_02fb, 4) };
    restore_ok && got == PATTERN
}

#[inline(never)]
fn scan_legacy_ina3221(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    cfg: nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221,
) -> Option<(nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221, Option<u32>)> {
    let mut regs = unsafe { lease.lock_register_io() }.ok()?;
    let (port, addr, reading) = match nv_rs_core::gpu::pmgr_i2c::ina3221_find_fxp8_8(
        &mut regs,
        u32::from(cfg.port),
        cfg.addr_7bit,
        [
            u32::from(cfg.shunts_fxp8_8[0]),
            u32::from(cfg.shunts_fxp8_8[1]),
            u32::from(cfg.shunts_fxp8_8[2]),
        ],
        |us| unsafe { nv_rs_os_busy_us(us) },
    ) {
        Some(found) => found,
        None => {
            let mut idle_mask = 0u32;
            for &port in &nv_rs_core::gpu::pmgr_i2c::INA3221_PROBE_PORTS {
                if let Ok(snap) = nv_rs_core::gpu::pmgr_i2c::snapshot_port(&mut regs, port) {
                    if snap.lines_idle_high() && port < 32 {
                        idle_mask |= 1u32 << port;
                    }
                }
            }
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0025, idle_mask) };
            return None;
        }
    };
    let mw = (100..=450_000).contains(&reading.total_mw).then_some(reading.total_mw);
    let mut found = cfg;
    found.port = port as u8;
    found.addr_7bit = addr;
    Some((found, mw))
}

#[inline(never)]
fn legacy_pre_bringup_clocks(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    chip_id: nv_rs_core::gpu::legacy_hal::chip::ChipId,
    guard: &mut LockedGpuRegisters,
) -> Result<(), i32> {
    // Opt-in GP100 (Tesla P100 / CMP 100-100) HBM2 clock override (default 0=stock, #1 #170).
    // Any pending baseline from an earlier failed restore or unverified tune lives in `KernelGpu`
    // (outliving this call) and MUST be restored before any new tuning or ACR/FECS bring-up.
    if chip_id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100 {
        if let Some(pending) = lease.gp100_hbm_baseline() {
            if restore_gp100_hbm_baseline(pci, guard, pending) {
                lease.clear_gp100_hbm_baseline();
            } else {
                return Err(-5);
            }
        }
        if !lease.reserve_gp100_hbm_slot() {
            // Retained baseline table full: leave GP100 at stock rather than tuning without recovery storage.
        } else {
            match apply_opt_in_gp100_hbm(pci, guard) {
                Gp100HbmTuneOutcome::Unchanged => {
                    lease.release_unused_gp100_hbm_slot();
                }
                Gp100HbmTuneOutcome::Tuned { baseline } => {
                    lease.record_gp100_hbm_baseline(baseline);
                }
                Gp100HbmTuneOutcome::FailedUnverified { baseline } => {
                    lease.record_gp100_hbm_baseline(baseline);
                    if restore_gp100_hbm_baseline(pci, guard, baseline) {
                        lease.clear_gp100_hbm_baseline();
                    }
                    return Err(-5);
                }
            }
        }
    }
    // Opt-in Pascal GP102/GP104 GDDR5X runtime memory-timing tightening (#171).
    // Any pending baseline from an earlier failed restore or failed rollback lives in
    // `RETAINED_GDDR5X_BASELINES` (outliving this call) and MUST be restored before any
    // new tuning or ACR/FECS bring-up.
    if chip_id.is_pascal() {
        if let Some(pending) = load_retained_gddr5x_baseline(pci) {
            if nv_rs_core::gpu::gddr5x_timings::restore_baseline(guard, &pending).is_ok() {
                clear_retained_gddr5x_baseline(pci);
            } else {
                return Err(-5);
            }
        }
        match apply_opt_in_gddr5x_timings(pci, guard) {
            Gddr5xApplyOutcome::Unchanged => {}
            Gddr5xApplyOutcome::Applied(snap) => {
                retain_gddr5x_baseline(pci, snap);
            }
            Gddr5xApplyOutcome::RollbackFailed(snap) => {
                retain_gddr5x_baseline(pci, snap);
                if nv_rs_core::gpu::gddr5x_timings::restore_baseline(guard, &snap).is_ok() {
                    clear_retained_gddr5x_baseline(pci);
                }
                return Err(-5);
            }
        }
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn run_gm200_pre_acr_devinit(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    pre_acr_ina: Option<nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221>,
) -> Result<(), i32> {
    unsafe extern "C" {
        fn nv_rs_maxwell_devinit() -> u32;
    }
    let devinit_mode = unsafe { nv_rs_maxwell_devinit() };
    if devinit_mode != 0 {
        log_i2c2_lock_probe(pci, guard, 0x4c47_04a0);
    }
    crate::maxwell_devinit::run(guard, devinit_mode)?;
    if devinit_mode != 0 {
        log_i2c2_lock_probe(pci, guard, 0x4c47_04a4);
        log_gm200_gpio_therm_snapshot(pci, guard, 0x4c47_0620);
        let cfg_opt = pre_acr_ina.or_else(|| read_prom_ina3221_direct(guard));
        if let Some(cfg) = cfg_opt {
            log_pre_acr_ina3221(pci, guard, cfg);
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_04e0, 0xdead_0002) };
        }
    }
    Ok(())
}

#[inline(never)]
fn log_legacy_fw_load_result(
    pci: *mut core::ffi::c_void,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    legacy_fw: &Result<LoadedPack, firmware_pack::Error>,
) {
    match legacy_fw {
        Ok(loaded) => {
            let count = loaded.pack().map(|p| p.len()).unwrap_or(0);
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_FW, count) };
        }
        Err(error) => {
            let errno = match error {
                firmware_pack::Error::Request(code) => *code,
                firmware_pack::Error::Format(_) => -22,
            };
            let what = profile.id.missing_firmware_log();
            unsafe {
                nv_rs_bringup_note(pci, NOTE_LEGACY_FW, 0);
                nv_rs_legacy_fw_log(pci, what.as_ptr(), errno);
            }
        }
    }
}

#[inline(never)]
fn resolve_legacy_vram_bytes(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    runtime: bool,
    legacy_fw: &Result<LoadedPack, firmware_pack::Error>,
) -> Result<(Option<u64>, u64, u16), i32> {
    let family = if profile.id.is_pascal() {
        nv_rs_core::gpu::chip_arch::ArchFamily::Pascal
    } else if profile.id.is_maxwell_gen1() {
        nv_rs_core::gpu::chip_arch::ArchFamily::Maxwell1
    } else {
        nv_rs_core::gpu::chip_arch::ArchFamily::Maxwell2
    };
    #[cfg(nv_rs_edu_guest)]
    let posted_vram = None;
    #[cfg(not(nv_rs_edu_guest))]
    let posted_vram = if runtime
        && matches!(
            profile.id,
            nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp104
                | nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp107
                | nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp106
                | nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp108
        )
    {
        // SAFETY: nv_rs_pascal_cold_post_unverified (gpu_owner.c) takes no arguments and only
        // returns a read-only (0400) module parameter that is fixed once the module is loaded.
        let allow_unverified = unsafe { nv_rs_pascal_cold_post_unverified() };
        crate::devinit_bringup::gp104_runtime_vram(
            guard,
            lease.device()?,
            allow_unverified,
            legacy_fw,
        )?
    } else {
        None
    };
    let probed_vram_bytes = posted_vram.or_else(|| {
        nv_rs_core::mmu::vram::read_vram_bytes_for_family(family, |reg| guard.read(reg).ok())
    });
    let probed = probed_vram_bytes.is_some();
    let pci_device = lease.device()?;
    match nv_rs_core::mmu::vram::legacy_runtime_capacity(
        profile.id,
        pci_device,
        probed,
        probed_vram_bytes.unwrap_or(0),
        effective_vram_limit_mb(pci),
    ) {
        Some(bytes) => Ok((probed_vram_bytes, bytes, pci_device)),
        None => {
            if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100 {
                if let Some(pending) = lease.gp100_hbm_baseline() {
                    if restore_gp100_hbm_baseline(pci, guard, pending) {
                        lease.clear_gp100_hbm_baseline();
                    }
                }
            }
            Err(-5)
        }
    }
}

#[inline(never)]
fn boot_maxwell_pascal_pre_gsp_inner(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    level: u32,
    runtime: bool,
) -> Result<(), i32> {
    use nv_rs_core::gpu::legacy_hal::{chip::ChipId, mmu_v2_pascal, pre_gsp_boot, MmioOp};

    let pci = lease.pci_token();
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_bus_master(pci: *mut core::ffi::c_void, enable: bool) -> i32;
        }
        let _ = nv_rs_pci_bus_master(pci, true);
        open_trace_note(pci, 0x06);
        nv_rs_bringup_note(pci, NOTE_LEGACY_CHIP, profile.hal_index);
        nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 1);
    }
    if level == 0 {
        return Err(-95);
    }
    #[cfg(not(nv_rs_edu_guest))]
    if runtime {
        let _api = unsafe { ApiGuard::acquire() };
        unsafe { crate::rmapi_node::check_pci_runtime_recovery(pci) }?;
    }
    // Load the Maxwell/Pascal pre-GSP firmware pack (gm20x.fw / gp100.fw / gp10x.fw) in
    // sleepable context before locking BAR0 register I/O.
    let legacy_fw = unsafe { LoadedPack::request_legacy(pci, profile.id) };
    log_legacy_fw_load_result(pci, profile, &legacy_fw);

    // Fetch VBIOS INA3221 config before taking the register I/O lock to respect lock ordering.
    #[cfg(not(nv_rs_edu_guest))]
    let pre_acr_ina = if runtime && profile.id == ChipId::Gm200 {
        unsafe { crate::rmapi_node::legacy_ina3221_config(pci) }
    } else {
        None
    };
    let mut guard = unsafe { lease.lock_register_io() }?;

    // A GM200 that no firmware has started (a Tesla M40 passed through to a VM) has no memory yet:
    // opt-in cold start before anything is sized (`maxwell_devinit` module parameter, off).
    #[cfg(not(nv_rs_edu_guest))]
    if runtime && profile.id == ChipId::Gm200 {
        run_gm200_pre_acr_devinit(pci, &mut guard, pre_acr_ina)?;
    }

    // A window restore that failed in an earlier session must be repaired before PRAMIN is used.
    recover_pramin_window(pci, &mut guard)?;

    // 0. 3-tier VRAM sizing (Maxwell: per-FBPA CSTATUS sum of `_nv043986rm`/`_nv043987rm`,
    //    Pascal `0x100ce0` bitfield; stock uses `_nv041679rm` from GP102, GP100 takes `_nv043987rm`),
    //    NV_PMC_ENABLE (0x200) & NV_PTOP_DEVICE_INFO (0x22700, _nv028142rm) runlist discovery.
    let (probed_vram_bytes, vram_bytes, pci_device) =
        resolve_legacy_vram_bytes(pci, lease, &mut guard, profile, runtime, &legacy_fw)?;
    let probed = probed_vram_bytes.is_some();
    // USERD-BAR1 eligibility keeps the base semantics for every legacy chip
    // (physically probed and clamped to at least 256 MiB); it is deliberately
    // independent of the GP100 admission gate above.
    // USERD eligibility uses the base pre-promotion computation: the
    // probed value (or the absent-probe fallback) clamped by the limit.
    // A small measured probe must NOT be promoted by the RM fallback when
    // deciding whether USERD BAR1 setup may run.
    let eligible_bytes = nv_rs_core::mmu::vram::clamp_vram_bytes(
        probed_vram_bytes.unwrap_or(16 * 1024 * 1024 * 1024),
        effective_vram_limit_mb(pci),
    );
    let userd_eligible =
        nv_rs_core::mmu::vram::legacy_userd_eligible(probed_vram_bytes.is_some(), eligible_bytes);
    // Opt-in PCIe link-speed override (Gen1->Gen2/Gen3 for P104-100/P106-100/CMP 100-100, #168).
    let _ = apply_opt_in_pcie_gen_override(
        pci,
        &mut guard,
        nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
        |us| unsafe { nv_rs_os_busy_us(us) },
    );
    legacy_pre_bringup_clocks(pci, lease, profile.id, &mut guard)?;

    let mut gm200_scratch = Gm200GrScratchGuard(core::ptr::null_mut());
    let mut gm200_acr_scratch = LegacyAcrScratchGuard(core::ptr::null_mut());
    let mut gm200_pmu = crate::gm200_pmu_script::StoreGuard::empty();
    let mut gm200_memclk_switched = false;
    let mut gm200_orig_vid_duty: Option<u32> = None;
    let mut gm200_gpio6_active = false;
    let mut gm200_pramin_fault = false;
    let mut gm200_gate_uncertain = guard.gm200_gate_uncertain();
    let mut gm200_fecs_ready = false;
    let mut gm200_wpr1_locked = false;
    let mut runtime_vram_bytes = vram_bytes;

    let init_res: Result<u64, i32> = (|| {
        let _pmc_enable = guard.read(0x0000_0200).unwrap_or(0);
        let _ptop = pre_gsp_boot::parse_ptop_device_info(|reg| guard.read(reg).ok());
        // CE0 serves runlist 4 and CE2 shares runlist 0 with GR0 on the GTX 750 Ti, the Quadro
        // K1200, the Tesla M10, the GTX 850M and the Quadro M2000M.
        if runtime
            && profile.id == ChipId::Gm107
            && matches!(pci_device, 0x1380 | 0x1391 | 0x13b0 | 0x13bc | 0x13bd)
        {
            mc_load::enable_gm107_copy_engines(&mut McRegisters(&mut guard))
                .map_err(status_errno)?;
        }
        // GM10x (GM107/GM108) lacks GM20x's per-VAS big-page bit (0x100c80 bit 11) and
        // selects 128 KiB big pages globally at init (`_nv045759rm`, #1337): clear `0x100c80`
        // bit 0 and set broadcast LTC `0x17e264` bit 1 before any page directory is bound.
        if runtime && profile.id.is_maxwell_gen1() {
            nv_rs_core::gpu::legacy_hal::mmu_v1::init_gm10x_big_page_128k(
                profile.id,
                &mut McRegisters(&mut guard),
            )
            .map_err(status_errno)?;
        }

        // GM200 full cold-boot path: ACR WPR1 + FECS/GPCCS LS boot + sw_nonctx + size discovery.
        // Place WPR1/PMU at the top of verified physical VRAM and reserve that 8 MiB ceiling above
        // `runtime_vram_bytes` so `vram_limit_mb` cannot cause runtime runlists to overlap live PMU.
        // Firmware prerequisites (`gm20x.fw` + probed VRAM >= 64 MiB) are mandatory for GM200
        // runtime activation so a missing/corrupt pack never publishes a golden-less runtime.
        if runtime && profile.id == ChipId::Gm200 {
            let phys_vram = probed_vram_bytes.ok_or(-19)?;
            let loaded = legacy_fw.as_ref().map_err(|_| -2)?;
            let pack = loaded.pack().map_err(|_| -22)?;
            let phys_top = phys_vram & !0x000f_ffff;
            if phys_top < 0x0400_0000 {
                return Err(-22);
            }
            unsafe extern "C" {
                fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
            }
            let ptr = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<Gm200GrScratch>()) }
                .cast::<Gm200GrScratch>();
            if ptr.is_null() {
                return Err(-12);
            }
            gm200_scratch = Gm200GrScratchGuard(ptr);
            let acr_ptr =
                unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<LegacyAcrScratch>()) }
                    .cast::<LegacyAcrScratch>();
            if acr_ptr.is_null() {
                return Err(-12);
            }
            gm200_acr_scratch = LegacyAcrScratchGuard(acr_ptr);
            let scratch = unsafe { &mut *ptr };
            let acr_scratch = unsafe { &mut *acr_ptr };
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR, 0x10_a000) };
            if gm200_gate_uncertain {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0005) };
                return Err(-5);
            }
            let mut gm200_acr_halted = true;
            let mut gm200_pmu_layout = None;
            let gm200_boot = gm200_boot_acr_and_fecs(
                pci,
                &mut guard,
                &pack,
                phys_vram,
                scratch,
                acr_scratch,
                &mut gm200_wpr1_locked,
                &mut gm200_acr_halted,
                &mut gm200_pmu_layout,
            )
            .and_then(|sz| {
                // Keep default-off mode (0) 100% free of extra allocations, MMIO, or logs.
                #[cfg(not(nv_rs_edu_guest))]
                {
                    unsafe extern "C" {
                        fn nv_rs_gm200_pmu_script_test() -> u32;
                        fn nv_rs_gm200_memclk_mhz() -> u32;
                        fn nv_rs_gm200_memclk_probe() -> u32;
                        fn nv_rs_gm200_p0_vid() -> u32;
                    }
                    let mode = unsafe { nv_rs_gm200_pmu_script_test() };
                    let mclk_req = unsafe { nv_rs_gm200_memclk_mhz() };
                    let mclk_probe = unsafe { nv_rs_gm200_memclk_probe() };
                    let p0_vid = unsafe { nv_rs_gm200_p0_vid() };
                    let mut pmu_layout_saved = false;
                    if mode != 0 || mclk_req != 0 {
                        log_i2c2_lock_probe(pci, &mut guard, 0x4c47_04a8);
                        log_gm200_gpio_therm_snapshot(pci, &mut guard, 0x4c47_0630);
                        dump_gm200_baseline_snapshot(pci, &mut guard, 0x4c47_0400);
                        if mclk_probe != 0 {
                            let pre_lo = probe_gm200_pramin_ro_control(
                                pci,
                                &mut guard,
                                0x4c47_0480,
                                0x1000_0000,
                            );
                            let pre_hi = probe_gm200_pramin_ro_control(
                                pci,
                                &mut guard,
                                0x4c47_0484,
                                phys_top.saturating_sub(0x0400_0000),
                            );
                            if mclk_req != 0 && (!pre_lo || !pre_hi) {
                                return Err(-5);
                            }
                        }
                        for (idx, reg) in [
                            0x13_7120u32,
                            0x00_1620,
                            0x00_26f0,
                            0x10_a7c4,
                            0x13_73f4,
                            0x13_2000,
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            unsafe {
                                nv_rs_bringup_note(
                                    pci,
                                    0x4c47_02c2 + idx as u32,
                                    guard.read(reg).unwrap_or(u32::MAX),
                                );
                            }
                        }
                    }
                    if mode != 0 {
                        if mode == 1 || mode == 2 || mode == 3 {
                            if let Some((layout, dmem_bytes, pmu_surface)) = gm200_pmu_layout {
                                if let Err(err) = gm200_pmu.save_layout_with_surface(
                                    layout,
                                    dmem_bytes,
                                    pmu_surface,
                                ) {
                                    crate::gm200_pmu_script::log_save_error(pci, err);
                                    return Err(err);
                                }
                                pmu_layout_saved = true;
                            }
                        }
                        if mode == 3 {
                            if let Err(err) = crate::gm200_pmu_script::probe_m40_ina3221_via_pmu_seq(
                                &mut guard,
                                &mut gm200_pmu,
                            ) {
                                return Err(err);
                            }
                        } else if let Err((err, uncertain)) =
                            crate::gm200_pmu_script::run_smoke_test(&mut guard, &mut gm200_pmu, mode)
                        {
                            if uncertain {
                                gm200_gate_uncertain = true;
                                guard.set_gm200_gate_uncertain(true);
                            }
                            return Err(err);
                        }
                    }
                    // Opt-in M40 GPIO 6/10 boot-time test (324/405 MHz, boot voltage, pre-MCLK, pre-CUDA).
                    // Mode 1 (control): write 0x00d638=0x2000, latch 0x00d604=1, leave GPIO 6 at 0x2000.
                    // Mode 2 (test):    write 0x00d638=0x2000, 0x00d628=0x3000, latch 0x00d604=1.
                    {
                        unsafe extern "C" {
                            fn nv_rs_gm200_gpio6() -> u32;
                        }
                        let gpio6_mode = unsafe { nv_rs_gm200_gpio6() };
                        if gpio6_mode != 0 {
                            if gm200_apply_gpio6_locked(pci, &mut guard, gpio6_mode).is_err() {
                                return Err(-5);
                            }
                            gm200_gpio6_active = true;
                        }
                    }
                    if mclk_req != 0 {
                        let target = nv_rs_core::gpu::m40_memclk_up::M40MemclkTarget::from_mhz(
                            mclk_req,
                        );
                        if pci_device != nv_rs_core::gpu::gm200_clock_boost::PCI_DEVICE_TESLA_M40
                            || target.is_none()
                        {
                            unsafe { nv_rs_bringup_note(pci, 0x4c47_02e0, mclk_req | 0x8005_0000) };
                            return Err(-22);
                        } else if let Some(target) = target {
                            if !pmu_layout_saved {
                                if let Some((layout, dmem_bytes, pmu_surface)) = gm200_pmu_layout {
                                    if let Err(err) = gm200_pmu.save_layout_with_surface(
                                        layout,
                                        dmem_bytes,
                                        pmu_surface,
                                    ) {
                                        crate::gm200_pmu_script::log_save_error(pci, err);
                                        return Err(err);
                                    }
                                    pmu_layout_saved = true;
                                }
                            }
                            // Load GDDR5 M0205/M0209 training pattern RAM before H1 training triggers.
                            let ramcfg_strap =
                                (guard.read(0x10_1000).unwrap_or(0) & 0x3c) >> 2;
                            let guard_cell = core::cell::RefCell::new(&mut guard);
                            let train_res =
                                nv_rs_core::gpu::m40_memclk_up::init_train_patterns_from_prom(
                                    ramcfg_strap,
                                    &mut |addr| {
                                        u32::try_from(addr)
                                            .ok()
                                            .and_then(|off| guard_cell.borrow_mut().read(off).ok())
                                            .unwrap_or(u32::MAX)
                                    },
                                    &mut |reg, val| guard_cell.borrow_mut().write(reg, val).is_ok(),
                                );
                            match train_res {
                                Ok(count) => unsafe {
                                    nv_rs_bringup_note(pci, 0x4c47_0490, count);
                                },
                                Err(_) => {
                                    unsafe { nv_rs_bringup_note(pci, 0x4c47_0490, 0xdead_0001) };
                                    return Err(-5);
                                }
                            }
                            let idx_rb = guard.read(0x10_f968).unwrap_or(u32::MAX);
                            unsafe { nv_rs_bringup_note(pci, 0x4c47_0491, idx_rb) };
                            if idx_rb == u32::MAX
                                || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(idx_rb)
                            {
                                return Err(-5);
                            }
                            // Replicate stock `_nv045448rm` (`fbStateLoad` @ 0x480d5c, right before
                            // `_nv045451rm`): clear GDDR5 MR4 bits [10:9] (`0x600`, active-LOW
                            // RDCRC/WRCRC disable) so cold `0x0040_076f` becomes stock `0x0040_016f`.
                            {
                                const FBPA_MR4: u32 = 0x10_f33c;
                                let orig_mr4 = guard.read(FBPA_MR4).unwrap_or(u32::MAX);
                                unsafe { nv_rs_bringup_note(pci, 0x4c47_04c8, orig_mr4) };
                                if orig_mr4 == u32::MAX
                                    || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig_mr4)
                                {
                                    return Err(-5);
                                }
                                let new_mr4 = orig_mr4 & !0x0000_0600;
                                if new_mr4 != orig_mr4 && guard.write(FBPA_MR4, new_mr4).is_err() {
                                    return Err(-5);
                                }
                                let rb_mr4 = guard.read(FBPA_MR4).unwrap_or(u32::MAX);
                                unsafe { nv_rs_bringup_note(pci, 0x4c47_04c9, rb_mr4) };
                                if rb_mr4 == u32::MAX
                                    || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(rb_mr4)
                                {
                                    return Err(-5);
                                }
                            }
                            // Replicate stock `_nv045451rm` + `_nv045822rm` FBIO shadow-bank init
                            // for Bank 2 (1300-4100 MHz, `m40_vbios.bin` RAMMAP @ 0xca84, RAMCFG=7).
                            // Cold SBR only initializes Bank 0; `0x10f67c`/`0x10f708`/`0x10f6a0`/
                            // `0x10f6a4` are uninitialized in Bank 2 when `UP_STEPS` switches `0x10f65c`.
                            if ramcfg_strap == 7 {
                                static BANK2_REGS: [(u32, u32); 8] = [
                                    (0x10_f67c, 0xffff_0000),
                                    (0x10_f708, 0x0003_0660),
                                    (0x10_f6a0, 0x0000_0000),
                                    (0x10_f6a4, 0x0000_0000),
                                    (0x10_f6a8, 0x0303_0303),
                                    (0x10_f6ac, 0x0303_0303),
                                    (0x10_f6b0, 0x0000_0000),
                                    (0x10_f6b4, 0x0000_0000),
                                ];
                                let orig_65c = guard.read(0x10_f65c).unwrap_or(u32::MAX);
                                unsafe { nv_rs_bringup_note(pci, 0x4c47_04b0, orig_65c) };
                                if orig_65c == u32::MAX
                                    || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig_65c)
                                {
                                    return Err(-5);
                                }
                                if guard.write(0x10_f65c, (orig_65c & 0x0f) | 0x20).is_err() {
                                    return Err(-5);
                                }
                                let mut bi = 0usize;
                                while bi < BANK2_REGS.len() {
                                    let (reg, _val) = BANK2_REGS[bi];
                                    unsafe {
                                        nv_rs_bringup_note(
                                            pci,
                                            0x4c47_04b1 + bi as u32,
                                            guard.read(reg).unwrap_or(u32::MAX),
                                        );
                                    }
                                    bi += 1;
                                }
                                let mut wi = 0usize;
                                while wi < BANK2_REGS.len() {
                                    let (reg, val) = BANK2_REGS[wi];
                                    if guard.write(reg, val).is_err() {
                                        let _ = guard.write(0x10_f65c, orig_65c);
                                        return Err(-5);
                                    }
                                    wi += 1;
                                }
                                let mut ri = 0usize;
                                while ri < 4 {
                                    let (reg, _val) = BANK2_REGS[ri];
                                    unsafe {
                                        nv_rs_bringup_note(
                                            pci,
                                            0x4c47_04b9 + ri as u32,
                                            guard.read(reg).unwrap_or(u32::MAX),
                                        );
                                    }
                                    ri += 1;
                                }
                                if guard.write(0x10_f65c, orig_65c).is_err() {
                                    return Err(-5);
                                }
                                unsafe {
                                    nv_rs_bringup_note(
                                        pci,
                                        0x4c47_04bd,
                                        guard.read(0x10_f65c).unwrap_or(u32::MAX),
                                    );
                                }
                            }
                            // Opt-in stock P0 VID0 raise (`_nv059266rm` sequence, VBIOS VDT v5.0
                            // period=0x6c, P0 duty=0x50 = 1099.6 mV, approved cap 0x68 = 1249.5 mV,
                            // VBIOS max_uv=1275 mV / 0x6c).
                            if p0_vid == 1 {
                                unsafe extern "C" {
                                    fn nv_rs_gm200_vid_duty() -> u32;
                                }
                                const VID0_PERIOD: u32 = 0x02_0340;
                                const VID0_DUTY: u32 = 0x02_0344;
                                const P0_PERIOD: u32 = 0x0000_006c;
                                const P0_DUTY: u32 = 0x0000_0050;
                                const MAX_APPROVED_DUTY: u32 = 0x0000_0068;
                                let req_duty = unsafe { nv_rs_gm200_vid_duty() };
                                let target_duty = if req_duty == 0 {
                                    P0_DUTY
                                } else if (P0_DUTY..=MAX_APPROVED_DUTY).contains(&req_duty) {
                                    req_duty
                                } else {
                                    return Err(-22);
                                };
                                let p_raw = guard.read(VID0_PERIOD).unwrap_or(u32::MAX);
                                let d_raw = guard.read(VID0_DUTY).unwrap_or(u32::MAX);
                                unsafe {
                                    nv_rs_bringup_note(pci, 0x4c47_04c0, p_raw);
                                    nv_rs_bringup_note(pci, 0x4c47_04c1, d_raw);
                                }
                                let p_val = p_raw & 0xfff;
                                let d_val = d_raw & 0xfff;
                                if p_raw == u32::MAX
                                    || d_raw == u32::MAX
                                    || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(p_raw)
                                    || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(d_raw)
                                    || p_val != P0_PERIOD
                                    || (d_raw & 0x8000_0000) != 0
                                    || d_val < 0x20
                                    || d_val > target_duty
                                {
                                    return Err(-22);
                                }
                                gm200_orig_vid_duty = Some(d_val);
                                if guard
                                    .write(VID0_PERIOD, (p_raw & 0xffff_f000) | P0_PERIOD)
                                    .is_err()
                                {
                                    return Err(-5);
                                }
                                if guard
                                    .write(
                                        VID0_DUTY,
                                        (d_raw & 0xffff_f000) | target_duty | 0x8000_0000,
                                    )
                                    .is_err()
                                {
                                    return Err(-5);
                                }
                                let mut latched = u32::MAX;
                                for _ in 0..500 {
                                    let v = guard.read(VID0_DUTY).unwrap_or(u32::MAX);
                                    latched = v;
                                    if v != u32::MAX && (v & 0x8000_0000) == 0 {
                                        break;
                                    }
                                    unsafe { nv_rs_os_busy_us(10) };
                                }
                                unsafe { nv_rs_bringup_note(pci, 0x4c47_04c2, latched) };
                                if latched == u32::MAX
                                    || (latched & 0x8000_0000) != 0
                                    || (latched & 0xfff) != target_duty
                                {
                                    return Err(-110);
                                }
                                unsafe { nv_rs_os_busy_us(2_000) };
                            }
                            for (i, reg) in [
                                0x10_fc20u32,
                                0x10_fc24,
                                0x10_fc7c,
                                0x10_fb20,
                                0x10_fb24,
                                0x10_fb7c,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                unsafe {
                                    nv_rs_bringup_note(
                                        pci,
                                        0x4c47_0492 + i as u32,
                                        guard.read(reg).unwrap_or(u32::MAX),
                                    );
                                }
                            }
                            match crate::gm200_pmu_script::run_memclk_up(
                                &mut guard,
                                &mut gm200_pmu,
                                target,
                            ) {
                                Ok(()) => {
                                    gm200_memclk_switched = true;
                                    dump_gm200_mclk_post_regs(pci, &mut guard);
                                    dump_gm200_baseline_snapshot(pci, &mut guard, 0x4c47_0440);
                                    for (i, reg) in [
                                        0x10_fc20u32,
                                        0x10_fc24,
                                        0x10_fc7c,
                                        0x10_fb20,
                                        0x10_fb24,
                                        0x10_fb7c,
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    {
                                        unsafe {
                                            nv_rs_bringup_note(
                                                pci,
                                                0x4c47_0498 + i as u32,
                                                guard.read(reg).unwrap_or(u32::MAX),
                                            );
                                        }
                                    }
                                    if mclk_probe == 2 {
                                        let ok = probe_gm200_single_pramin_dword(
                                            pci,
                                            &mut guard,
                                            phys_top.saturating_sub(0x0400_0000),
                                        );
                                        unsafe {
                                            nv_rs_bringup_note(pci, 0x4c47_048f, u32::from(ok));
                                        }
                                        if !ok {
                                            gm200_pramin_fault = true;
                                        }
                                    } else if mclk_probe == 3 {
                                        let ok_a = probe_gm200_pramin_ro_control(
                                            pci,
                                            &mut guard,
                                            0x4c47_048c,
                                            phys_top.saturating_sub(0x0400_0000),
                                        );
                                        let ok_b = ok_a
                                            && probe_gm200_pramin_ro_control(
                                                pci,
                                                &mut guard,
                                                0x4c47_04ac,
                                                phys_top.saturating_sub(0x03f0_0000),
                                            );
                                        unsafe {
                                            nv_rs_bringup_note(
                                                pci,
                                                0x4c47_048f,
                                                u32::from(ok_a && ok_b),
                                            );
                                        }
                                        if !ok_a || !ok_b {
                                            gm200_pramin_fault = true;
                                        }
                                    }
                                    if mclk_probe != 0 {
                                        unsafe {
                                            nv_rs_bringup_note(pci, 0x4c47_02fe, mclk_probe);
                                        }
                                        return Err(-125);
                                    }
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PollTimeout(st)) => {
                                    gm200_memclk_switched = true;
                                    dump_gm200_mclk_post_regs(pci, &mut guard);
                                    dump_gm200_baseline_snapshot(pci, &mut guard, 0x4c47_0440);
                                    for (i, reg) in [
                                        0x10_fc20u32,
                                        0x10_fc24,
                                        0x10_fc7c,
                                        0x10_fb20,
                                        0x10_fb24,
                                        0x10_fb7c,
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    {
                                        unsafe {
                                            nv_rs_bringup_note(
                                                pci,
                                                0x4c47_0498 + i as u32,
                                                guard.read(reg).unwrap_or(u32::MAX),
                                            );
                                        }
                                    }
                                    unsafe {
                                        nv_rs_bringup_note(
                                            pci,
                                            0x4c47_02e0,
                                            target.mhz() | 0x4000_0000,
                                        );
                                        nv_rs_bringup_note(pci, 0x4c47_02e3, st);
                                    }
                                    let is_scoped_t2_0x3f =
                                        crate::gm200_pmu_script::is_verified_m40_trigger2_0x3f(
                                            st,
                                            &mut |r| guard.read(r).ok(),
                                        );
                                    if mclk_probe == 2 && is_scoped_t2_0x3f {
                                        let ok = probe_gm200_single_pramin_dword(
                                            pci,
                                            &mut guard,
                                            phys_top.saturating_sub(0x0400_0000),
                                        );
                                        unsafe {
                                            nv_rs_bringup_note(pci, 0x4c47_048f, u32::from(ok));
                                        }
                                        if !ok {
                                            gm200_pramin_fault = true;
                                        }
                                    } else if mclk_probe == 3 && is_scoped_t2_0x3f {
                                        // Decisive L2 cache-hit vs DRAM probe: RO only (no write, no
                                        // 0x70000 flush). Probe A (`0x5_fc00_0000`) was pre-warmed by
                                        // `pre_hi`; Probe B (`0x5_fc10_0000`, +1 MiB) is guaranteed
                                        // L2-cold.
                                        let ok_a = probe_gm200_pramin_ro_control(
                                            pci,
                                            &mut guard,
                                            0x4c47_048c,
                                            phys_top.saturating_sub(0x0400_0000),
                                        );
                                        let ok_b = ok_a
                                            && probe_gm200_pramin_ro_control(
                                                pci,
                                                &mut guard,
                                                0x4c47_04ac,
                                                phys_top.saturating_sub(0x03f0_0000),
                                            );
                                        unsafe {
                                            nv_rs_bringup_note(
                                                pci,
                                                0x4c47_048f,
                                                u32::from(ok_a && ok_b),
                                            );
                                        }
                                        if !ok_a || !ok_b {
                                            gm200_pramin_fault = true;
                                        }
                                    } else if mclk_probe == 0 && is_scoped_t2_0x3f {
                                        // Trigger 2 (`0xa40e_0000`) always leaves `0x0a` on all 6 FBPAs
                                        // (stock `_nv044272rm` ignores it and `run23` proved `0xa5a55a5a`
                                        // VRAM r/w/verify passes at 3004.679 MHz). Verify RO PRAMIN
                                        // before continuing into CUDA runtime.
                                        let ro_ok = probe_gm200_pramin_ro_control(
                                            pci,
                                            &mut guard,
                                            0x4c47_048c,
                                            phys_top.saturating_sub(0x0400_0000),
                                        );
                                        if ro_ok {
                                            return Ok(sz);
                                        }
                                        gm200_pramin_fault = true;
                                    }
                                    return Err(-5);
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PostSendGateUncertain(err)) => {
                                    gm200_gate_uncertain = true;
                                    guard.set_gm200_gate_uncertain(true);
                                    unsafe {
                                        nv_rs_bringup_note(
                                            pci,
                                            0x4c47_02e0,
                                            target.mhz() | 0x8007_0000,
                                        );
                                    }
                                    return Err(err);
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PreSend(err)) => {
                                    unsafe {
                                        nv_rs_bringup_note(
                                            pci,
                                            0x4c47_02e0,
                                            target.mhz() | 0x8006_0000,
                                        );
                                    }
                                    return Err(err);
                                }
                            }
                        }
                    }
                    if !pmu_layout_saved && (mode != 0 || mclk_req != 0 || runtime) {
                        if let Some((layout, dmem_bytes, pmu_surface)) = gm200_pmu_layout {
                            if gm200_pmu
                                .save_layout_with_surface(layout, dmem_bytes, pmu_surface)
                                .is_ok()
                            {
                                pmu_layout_saved = true;
                            }
                        }
                    }
                }
                #[cfg(nv_rs_edu_guest)]
                let _ = gm200_pmu_layout;
                Ok(sz)
            });
            match gm200_boot {
                Ok(sz) => {
                    gm200_fecs_ready = true;
                    runtime_vram_bytes =
                        vram_bytes.min(phys_top.saturating_sub(GM200_FIRMWARE_VRAM_RESERVE));
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_LEGACY_FECS_SZ, sz as u32);
                        nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 2);
                    }
                    return Ok(sz);
                }
                Err(err) => {
                    unsafe { nv_rs_bringup_note(pci, 0x4c47_00a1, err as u32) };
                    if gm200_gate_uncertain {
                        gm200_pmu.mark_stopped();
                        unsafe { nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0001) };
                    } else if gm200_wpr1_locked {
                        let mut mclk_down_failed = false;
                        #[cfg(not(nv_rs_edu_guest))]
                        if gm200_memclk_switched {
                            unsafe { nv_rs_os_busy_us(500) };
                            match crate::gm200_pmu_script::run_memclk_down(
                                &mut guard,
                                &mut gm200_pmu,
                            ) {
                                Ok(()) => {
                                    gm200_memclk_switched = false;
                                    if gm200_pramin_fault
                                        && !probe_gm200_pramin_ro_control(
                                            pci,
                                            &mut guard,
                                            0x4c47_0488,
                                            phys_top.saturating_sub(0x0400_0000),
                                        )
                                    {
                                        mclk_down_failed = true;
                                    }
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PostSendGateUncertain(_)) => {
                                    gm200_gate_uncertain = true;
                                    guard.set_gm200_gate_uncertain(true);
                                    mclk_down_failed = true;
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PollTimeout(st)) => {
                                    unsafe { nv_rs_bringup_note(pci, 0x4c47_02e3, st) };
                                    mclk_down_failed = true;
                                }
                                Err(crate::gm200_pmu_script::MemclkRunError::PreSend(e)) => {
                                    unsafe { nv_rs_bringup_note(pci, 0x4c47_02e0, 0x8006_0195) };
                                    unsafe { nv_rs_bringup_note(pci, 0x4c47_02e6, e as u32) };
                                    mclk_down_failed = true;
                                }
                            }
                        }
                        #[cfg(not(nv_rs_edu_guest))]
                        if !mclk_down_failed && !gm200_gate_uncertain {
                            if let Some(orig_duty) = gm200_orig_vid_duty.take() {
                                const VID0_DUTY: u32 = 0x02_0344;
                                if let Ok(cur) = guard.read(VID0_DUTY) {
                                    if (cur & 0x8000_0000) == 0
                                        && guard
                                            .write(
                                                VID0_DUTY,
                                                (cur & 0xffff_f000)
                                                    | (orig_duty & 0xfff)
                                                    | 0x8000_0000,
                                            )
                                            .is_ok()
                                    {
                                        let mut rb = u32::MAX;
                                        for _ in 0..500 {
                                            let v = guard.read(VID0_DUTY).unwrap_or(u32::MAX);
                                            rb = v;
                                            if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v)
                                                || (v & 0x8000_0000) == 0
                                            {
                                                break;
                                            }
                                            unsafe { nv_rs_os_busy_us(10) };
                                        }
                                        unsafe {
                                            nv_rs_bringup_note(pci, 0x4c47_04c3, rb);
                                            if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(rb) {
                                                nv_rs_os_busy_us(1_000);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if let Some(orig_duty) = gm200_orig_vid_duty {
                            // Explicitly record that elevated VID0 PWM was intentionally retained
                            // because DOWN_STEPS failed or GATE state is uncertain.
                            unsafe {
                                nv_rs_bringup_note(pci, 0x4c47_04c4, orig_duty | 0x8000_0000);
                            }
                        }
                        if gm200_gate_uncertain {
                            gm200_pmu.mark_stopped();
                            unsafe { nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0002) };
                        } else if mclk_down_failed {
                            gm200_pmu.mark_stopped();
                            unsafe { nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0012) };
                        } else if gm200_acr_halted && gm200_read_wpr1_locked(&mut guard) == Ok(false) {
                            gm200_pmu.mark_stopped();
                            gm200_wpr1_locked = false;
                        } else {
                            gm200_pmu.mark_stopped();
                            match gm200_acr_unload_verified(
                                pci,
                                &mut guard,
                                &pack,
                                Some(acr_scratch),
                            ) {
                                Ok(AcrUnloadOutcome::Unlocked) => {
                                    gm200_wpr1_locked = false;
                                }
                                Ok(AcrUnloadOutcome::RemainsLockedDesktop) => unsafe {
                                    nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, 0x1f);
                                },
                                Err(uerr) => unsafe {
                                    nv_rs_bringup_note(
                                        pci,
                                        NOTE_LEGACY_ACR_UNLOAD_ROLLBACK,
                                        uerr as u32,
                                    );
                                },
                            }
                        }
                    }
                    return Err(err);
                }
            }
        }

        // 1. ACR bootstrap plan (`_nv016915rm` GM10X unsupported, `_nv016827rm` GM20X PMU,
        //    `_nv016828rm` GP100 PMU, `_nv016888rm` GP102..GP108 SEC2) + WPR1 bounds query
        //    + live HS Falcon ACR execution when the extracted firmware pack is installed.
        match pre_gsp_boot::acr_bootstrap_plan(profile.id) {
            Ok(plan) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR, plan.falcon_base) };
                let wpr_ops = pre_gsp_boot::encode_wpr_query_mmio();
                let _ = exec_legacy_mmio_ops(&mut guard, &wpr_ops)?;
                if let Ok(loaded) = &legacy_fw {
                    if let Ok(pack) = loaded.pack() {
                        if let Some((acr_bundle, sig_bundle)) = profile.id.acr_firmware_bundles() {
                            if let Ok(mb0) = run_legacy_acr_hs_falcon(
                                &mut guard,
                                &pack,
                                acr_bundle,
                                sig_bundle,
                                plan.falcon_base,
                                profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gm200,
                                None,
                                None,
                                None,
                            ) {
                                unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_MB0, mb0) };
                            }
                        }
                    }
                }
            }
            Err(_) => {
                // GM107/GM108: ACR not supported (`0x56`), proceed cleanly without ACR.
                unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR, 0) };
            }
        }

        // 2. PMU PRI engine reset (`_nv052252rm` on GP102..GP108: `0x10a3c0` + 10 readbacks).
        if profile.pmu_pri_reset {
            let mut pmu_ops = [MmioOp::Read32 { reg: 0 }; 11];
            if let Ok(n) = pre_gsp_boot::pmu_pri_reset_mmio(profile.id, false, &mut pmu_ops) {
                let _ = exec_legacy_mmio_ops(&mut guard, &pmu_ops[..n])?;
            }
        }

        // 3. Pascal `0xb069` single-queue replayable fault interrupt (`_nv040696rm`: `0x160 = 0x200`).
        if profile.id.is_pascal() {
            if let Ok(op) =
                mmu_v2_pascal::fault_intr_mmio(mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE, true)
            {
                let _ = exec_legacy_mmio_ops(&mut guard, &[op])?;
            }
        }

        // 4. FECS golden context size discovery (`FECS_METHOD_DISCOVER_IMAGE_SIZE = 0x10`).
        // Poll `MAILBOX(0)` until non-zero (bounded 1 ms) before concluding FECS returned
        // no size; pass 0 when absent so `activate_legacy` uses its internal `0x18_0000`
        // allocation fallback without marking bit 0 of `gr_ctx_measured_mask`.
        let fecs_ops =
            pre_gsp_boot::fecs_method_push_mmio(pre_gsp_boot::FECS_METHOD_DISCOVER_IMAGE_SIZE, 0);
        let mut fecs_size = exec_legacy_mmio_ops(&mut guard, &fecs_ops)?;
        if fecs_size == 0 {
            for _ in 0..1000u32 {
                unsafe { nv_rs_os_busy_us(1) };
                fecs_size = exec_legacy_mmio_ops(&mut guard, &fecs_ops[3..4])?;
                if fecs_size != 0 {
                    break;
                }
            }
        }
        let main_ctx_size = if fecs_size >= 0x1000
            && (fecs_size & 3) == 0
            && !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(fecs_size)
        {
            // Existing pre-GSP bring-up pushes FECS method 0x04 (`halt_pipeline`, not
            // `FECS_METHOD_WFI_GOLDEN_SAVE` 0x09) with data 0 when FECS returned a valid size.
            // Keep the wire sequence unchanged until stock 580 evidence settles whether 0x04
            // should be dropped (#1918); full golden-save bring-up is tracked separately.
            let halt_ops =
                pre_gsp_boot::fecs_method_push_mmio(pre_gsp_boot::FECS_METHOD_HALT_PIPELINE, 0);
            let _ = exec_legacy_mmio_ops(&mut guard, &halt_ops);
            u64::from(fecs_size)
        } else {
            0
        };
        unsafe {
            nv_rs_bringup_note(pci, NOTE_LEGACY_FECS_SZ, main_ctx_size as u32);
            nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 2);
        }
        Ok(main_ctx_size)
    })();
    let main_ctx_size = match init_res {
        Ok(sz) => sz,
        Err(err) => {
            if let Some(base) = lease.gp100_hbm_baseline() {
                if restore_gp100_hbm_baseline(pci, &mut guard, base) {
                    lease.clear_gp100_hbm_baseline();
                }
            }
            if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut guard, &snap).is_ok() {
                    clear_retained_gddr5x_baseline(pci);
                }
            }
            #[cfg(not(nv_rs_edu_guest))]
            gm200_restore_gpio6_if_active(pci, &mut guard, &mut gm200_gpio6_active);
            return Err(err);
        }
    };

    drop(guard);

    #[cfg(not(nv_rs_edu_guest))]
    if runtime {
        unsafe extern "C" {
            fn nv_rs_runtime_park_wait(pci: *mut core::ffi::c_void) -> i32;
            fn nv_rs_runtime_gr_reset_complete(pci: *mut core::ffi::c_void, rc: i32);
            fn nv_rs_runtime_hshub_complete(pci: *mut core::ffi::c_void, rc: i32);
        }
        unsafe {
            // `nv_rs_runtime_park_wait` drops the RM API lock while parked and takes it
            // again at stop, so the caller must own it across activate, park and
            // deactivate, as the GV100 path (`ApiGuard`) and `ga10x::open` do. Without
            // it this thread exits holding the lock and the next remove deadlocks.
            let _api = ApiGuard::acquire();
            let gm200_golden = if gm200_fecs_ready && !gm200_scratch.0.is_null() {
                let s = &*gm200_scratch.0;
                nv_rs_core::gpu::gr_netlist::Netlist::parse(
                    &s.netlist[..s.netlist_len],
                    nv_rs_core::gpu::gr_netlist::Limits {
                        max_bytes: s.netlist_len,
                        max_regions: 64,
                    },
                )
                .ok()
                .map(|nl| nv_rs_core::gpu::gr_golden::GoldenRegions {
                    sw_bundle_init: nl.get(4).map_or(&[][..], |r| r.bytes),
                    sw_ctx_load: nl.get(5).map_or(&[][..], |r| r.bytes),
                    sw_method_init: nl.get(7).map_or(&[][..], |r| r.bytes),
                    sw_veid_bundle_init: &[],
                    gpc_tpc_counts: s.gpc_tpc_counts,
                    gpc_count: s.gpc_count,
                    tpc_count: s.tpc_count,
                })
            } else {
                None
            };
            let gm200_extra_ctx = if gm200_fecs_ready && !gm200_scratch.0.is_null() {
                let s = &*gm200_scratch.0;
                [s.zcull_ctx_size, s.pm_ctx_size, s.preempt_ctx_size]
            } else {
                [0; 3]
            };
            let activate_res = crate::rmapi_node::activate_legacy_runtime(
                pci,
                profile,
                main_ctx_size,
                gm200_extra_ctx,
                runtime_vram_bytes,
                probed,
                userd_eligible,
                gm200_golden.as_ref(),
            );
            drop(gm200_scratch);
            if let Err(act_err) = activate_res {
                if gm200_wpr1_locked {
                    if !crate::rmapi_node::is_engine_retired(pci) {
                        // Do not reset PMU via ACR unload while engine retirement is unconfirmed.
                        nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, (-16i32) as u32);
                    } else {
                        let unload_res = match &legacy_fw {
                            Ok(loaded) => match (loaded.pack(), lease.lock_register_io()) {
                            (Ok(pack), Ok(mut g)) => {
                                let mut mclk_down_failed = false;
                                #[cfg(not(nv_rs_edu_guest))]
                                if gm200_memclk_switched {
                                    match crate::gm200_pmu_script::run_memclk_down(
                                        &mut g,
                                        &mut gm200_pmu,
                                    ) {
                                        Ok(()) => {
                                            gm200_memclk_switched = false;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PostSendGateUncertain(_)) => {
                                            gm200_gate_uncertain = true;
                                            g.set_gm200_gate_uncertain(true);
                                            mclk_down_failed = true;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PollTimeout(st)) => {
                                            nv_rs_bringup_note(pci, 0x4c47_02e3, st);
                                            mclk_down_failed = true;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PreSend(e)) => {
                                            nv_rs_bringup_note(pci, 0x4c47_02e6, e as u32);
                                            mclk_down_failed = true;
                                        }
                                    }
                                }
                                if gm200_gate_uncertain {
                                    gm200_pmu.mark_stopped();
                                    nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0003);
                                    Err(-5)
                                } else if mclk_down_failed {
                                    gm200_pmu.mark_stopped();
                                    nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0013);
                                    Err(-5)
                                } else {
                                    gm200_pmu.mark_stopped();
                                    gm200_acr_unload_verified(
                                        pci,
                                        &mut g,
                                        &pack,
                                        gm200_acr_scratch.as_mut(),
                                    )
                                }
                            }
                                (Err(_), _) => Err(-22),
                                (_, Err(e)) => Err(e),
                            },
                            Err(_) => Err(-2),
                        };
                        match unload_res {
                            Ok(AcrUnloadOutcome::Unlocked) => {
                                nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, 0);
                            }
                            Ok(AcrUnloadOutcome::RemainsLockedDesktop) => {
                                nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, 0x1f);
                            }
                            Err(e) => {
                                nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, e as u32);
                            }
                        }
                    }
                }
                #[cfg(not(nv_rs_edu_guest))]
                if gm200_gpio6_active {
                    if let Ok(mut g) = unsafe { lease.lock_register_io() } {
                        gm200_restore_gpio6_if_active(pci, &mut g, &mut gm200_gpio6_active);
                    } else {
                        nv_rs_bringup_note(pci, 0x4c47_078f, 0xdead_0001);
                    }
                }
                return Err(act_err);
            }
            #[cfg(not(nv_rs_edu_guest))]
            let (gm200_clock_attempted, gm200_mclk_may_bypass) = if profile.id == ChipId::Gm200 {
                gm200_clock_boot_or_retry(lease, pci_device)
            } else {
                (false, false)
            };
            #[cfg(not(nv_rs_edu_guest))]
            let (mut gm200_saved_hub_plls, gm200_hub_init_err) = if profile.id == ChipId::Gm200 {
                gm200_enable_hub_plls_checked(pci, lease, pci_device, gm200_clock_attempted)
            } else {
                (None, None)
            };
            #[cfg(nv_rs_edu_guest)]
            let gm200_hub_init_err: Option<i32> = None;
            #[cfg(not(nv_rs_edu_guest))]
            let mut gm200_cg_saved: Option<crate::ga10x_gsp::Heap<Gm200CgSaved>> =
                if profile.id == ChipId::Gm200 && gm200_hub_init_err.is_none() {
                    unsafe extern "C" {
                        fn nv_rs_gm200_cg() -> u32;
                    }
                    let cg_mode = unsafe { nv_rs_gm200_cg() };
                    if cg_mode != 0 {
                        apply_gm200_clock_gating(pci, lease, cg_mode)
                    } else {
                        None
                    }
                } else {
                    None
                };
            #[cfg(not(nv_rs_edu_guest))]
            if profile.id == ChipId::Gm200 && gm200_hub_init_err.is_none() {
                gm200_apply_gating_params(pci, lease, gm200_saved_hub_plls.is_some());
                gm200_log_fbhub_snap(pci, lease);
            }
            #[cfg(nv_rs_edu_guest)]
            let (gm200_clock_attempted, gm200_mclk_may_bypass) = (false, false);
            let sample_gm200_mclk_override = |lease: &GpuLease| -> u32 {
                if profile.id != ChipId::Gm200 || !gm200_mclk_may_bypass {
                    return 0;
                }
                lease
                    .lock_register_io()
                    .ok()
                    .and_then(|mut g| {
                        nv_rs_core::gpu::gm200_clock_boost::verified_onesrc_mclk_khz(&mut g)
                    })
                    .unwrap_or(0)
            };
            let mut legacy_ina3221 = crate::rmapi_node::legacy_ina3221_config(pci);
            // Retain PMU INA3221 config even when ACR/PMU LS locks CPU I2C2 (`retryable=false`);
            // update it if `scan_legacy_ina3221` discovers a different `(port, addr)`.
            let mut gm200_pmu_ina_cfg = if profile.id == ChipId::Gm200 {
                legacy_ina3221
            } else {
                None
            };
            let init_power_mw = match legacy_ina3221 {
                None => {
                    nv_rs_bringup_note(pci, NOTE_LEGACY_INA3221, 0xff00_0000);
                    None
                }
                Some(cfg) => {
                    let hdr = (u32::from(cfg.port) << 24) | (u32::from(cfg.addr_7bit) << 16);
                    match poll_legacy_ina3221(lease, cfg, true, profile.id == ChipId::Gm200) {
                        LegacyIna3221Poll::Identified(mw) => {
                            nv_rs_bringup_note(pci, NOTE_LEGACY_INA3221, hdr);
                            if let Some(v) = mw {
                                nv_rs_bringup_note(pci, 0x4c47_0026, v);
                            }
                            mw
                        }
                        LegacyIna3221Poll::Unavailable {
                            code,
                            override_rb,
                            retryable,
                        } => {
                            if code == 4 || code == 7 {
                                if let Some((found, mw)) = scan_legacy_ina3221(pci, lease, cfg) {
                                    let fhdr = (u32::from(found.port) << 24)
                                        | (u32::from(found.addr_7bit) << 16);
                                    nv_rs_bringup_note(pci, NOTE_LEGACY_INA3221, fhdr);
                                    legacy_ina3221 = Some(found);
                                    if profile.id == ChipId::Gm200 {
                                        gm200_pmu_ina_cfg = Some(found);
                                    }
                                    mw
                                } else {
                                    nv_rs_bringup_note(
                                        pci,
                                        NOTE_LEGACY_INA3221,
                                        hdr | (u32::from(code) << 8) | u32::from(override_rb),
                                    );
                                    if !retryable {
                                        legacy_ina3221 = None;
                                    }
                                    None
                                }
                            } else {
                                nv_rs_bringup_note(
                                    pci,
                                    NOTE_LEGACY_INA3221,
                                    hdr | (u32::from(code) << 8) | u32::from(override_rb),
                                );
                                if !retryable {
                                    legacy_ina3221 = None;
                                }
                                None
                            }
                        }
                    }
                }
            };
            crate::rmapi_node::update_live_telemetry(
                pci,
                sample_gm200_mclk_override(lease),
                None,
                init_power_mw,
                None,
            );
            nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 3);
            let mut park_err: Option<i32> = gm200_hub_init_err;
            let mut park_tick: u32 = 0;
            let mut last_pmu_power_mw: Option<u32> = None;
            let mut park_gpu_io_lost = false;
            #[cfg(not(nv_rs_edu_guest))]
            let mut gm200_park_ctx = Gm200ParkCtx::new(pci, lease, profile.id == ChipId::Gm200);
            if park_err.is_none() {
            loop {
                match nv_rs_runtime_park_wait(pci) {
                    0 => break,
                    1 => {
                        nv_rs_runtime_gr_reset_complete(pci, -95);
                        crate::rmapi_engine::notify_gr_reset_complete(pci);
                    }
                    2 => {
                        park_tick = park_tick.wrapping_add(1);
                        if !park_gpu_io_lost
                            && (nv_rs_pci_is_removed(pci) || nv_rs_pci_is_hang_quarantined(pci))
                        {
                            park_gpu_io_lost = true;
                            #[cfg(not(nv_rs_edu_guest))]
                            {
                                gm200_park_ctx.gpu_io_lost = true;
                            }
                            last_pmu_power_mw = None;
                            crate::rmapi_node::update_live_telemetry(pci, 0, None, None, None);
                        }
                        if park_gpu_io_lost {
                            continue;
                        }
                        let hw_power_mw = if profile.id == ChipId::Gm200
                            && !gm200_gate_uncertain
                            && gm200_pmu_ina_cfg.is_some()
                        {
                            #[cfg(not(nv_rs_edu_guest))]
                            {
                                last_pmu_power_mw = gm200_park_poll_step(
                                    &mut gm200_park_ctx,
                                    &mut gm200_pmu,
                                    gm200_pmu_ina_cfg,
                                    park_tick,
                                    last_pmu_power_mw,
                                );
                                if gm200_park_ctx.gpu_io_lost {
                                    park_gpu_io_lost = true;
                                }
                            }
                            #[cfg(nv_rs_edu_guest)]
                            if park_tick == 1 || park_tick.is_multiple_of(2) {
                                if let (Some(cfg), Ok(mut g)) =
                                    (gm200_pmu_ina_cfg, lease.lock_register_io())
                                {
                                    last_pmu_power_mw =
                                        crate::gm200_pmu_script::poll_m40_ina3221_via_unit_i2c(
                                            pci,
                                            &mut g,
                                            &mut gm200_pmu,
                                            cfg,
                                            false,
                                            false,
                                            gm200_pramin_read_bytes,
                                        )
                                        .map(|t| t.total_mw);
                                }
                            }
                            last_pmu_power_mw
                        } else {
                            legacy_ina3221.and_then(|cfg| {
                                match poll_legacy_ina3221(
                                    lease,
                                    cfg,
                                    false,
                                    profile.id == ChipId::Gm200,
                                ) {
                                    LegacyIna3221Poll::Identified(mw) => mw,
                                    LegacyIna3221Poll::Unavailable { .. } => None,
                                }
                            })
                        };
                        if park_gpu_io_lost {
                            crate::rmapi_node::update_live_telemetry(pci, 0, None, None, None);
                            continue;
                        }
                        crate::rmapi_node::update_live_telemetry(
                            pci,
                            sample_gm200_mclk_override(lease),
                            None,
                            hw_power_mw,
                            None,
                        );
                        unsafe extern "C" {
                            fn nv_rs_rm_api_trylock() -> bool;
                            fn nv_rs_rm_api_unlock();
                            fn nv_rs_rmapi_node_trylock() -> i32;
                            fn nv_rs_rmapi_node_unlock();
                        }
                        if nv_rs_rm_api_trylock() {
                            if nv_rs_rmapi_node_trylock() != 0 {
                                crate::rmapi_node::pmu_control_tick_for_pci(pci, hw_power_mw);
                                nv_rs_rmapi_node_unlock();
                            }
                            nv_rs_rm_api_unlock();
                        }
                    }
                    3 => nv_rs_runtime_hshub_complete(pci, -95),
                    rc => {
                        if rc < 0 {
                            park_err = Some(rc);
                        }
                        break;
                    }
                }
            }
            }
            // Invalidate live power telemetry on legacy runtime retirement so a stopped
            // producer never leaves a stale reading in RMAPI GPU facts.
            crate::rmapi_node::update_live_telemetry(pci, 0, None, None, None);
            #[cfg(not(nv_rs_edu_guest))]
            if profile.id == ChipId::Gm200 {
                gm200_park_ctx.counters.log(pci);
            }
            // Quiesce PFIFO/PGRAPH/channels at steady P0 clocks BEFORE tearing down hub/core PLLs
            // or OneSrc dividers (avoids task-4098 0xbad00100 PRI fault during live GR drain).
            park_gpu_io_lost |= nv_rs_pci_is_removed(pci);
            let retired = crate::rmapi_node::deactivate_runtime(pci);
            park_gpu_io_lost |= nv_rs_pci_is_hang_quarantined(pci) || nv_rs_pci_is_removed(pci);
            #[cfg(not(nv_rs_edu_guest))]
            if retired.is_err() && !park_gpu_io_lost && profile.id == ChipId::Gm200 {
                gm200_log_gr_retire_fault(pci, lease);
            }
            #[cfg(not(nv_rs_edu_guest))]
            let mut restore_err: Option<i32> = gm200_post_retire_restore(
                &mut gm200_park_ctx,
                retired.is_ok() && !gm200_gate_uncertain && !park_gpu_io_lost,
                gm200_clock_attempted,
                gm200_mclk_may_bypass,
                &mut gm200_saved_hub_plls,
            );
            #[cfg(nv_rs_edu_guest)]
            let mut restore_err: Option<i32> = None;
            if profile.id.is_pascal() {
                match lease.lock_register_io() {
                    Ok(mut g) => {
                        if let Some(base) = lease.gp100_hbm_baseline() {
                            if restore_gp100_hbm_baseline(pci, &mut g, base) {
                                lease.clear_gp100_hbm_baseline();
                            } else {
                                restore_err = Some(-5);
                            }
                        }
                        if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                            if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut g, &snap)
                                .is_ok()
                            {
                                clear_retained_gddr5x_baseline(pci);
                            } else if restore_err.is_none() {
                                restore_err = Some(-5);
                            }
                        }
                        if let Ok(op) = mmu_v2_pascal::fault_intr_mmio(
                            mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE,
                            false,
                        ) {
                            let _ = exec_legacy_mmio_ops(&mut g, &[op]);
                        }
                    }
                    Err(err) => {
                        if lease.gp100_hbm_baseline().is_some() {
                            nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_LOCK_FAIL, err as u32);
                            restore_err = Some(err);
                        }
                        if load_retained_gddr5x_baseline(pci).is_some() && restore_err.is_none() {
                            restore_err = Some(err);
                        }
                    }
                }
            }
            #[cfg(not(nv_rs_edu_guest))]
            if retired.is_ok() && !gm200_gate_uncertain && !park_gpu_io_lost && profile.id == ChipId::Gm200 {
                gm200_restore_gating_params(pci, lease);
            }
            #[cfg(not(nv_rs_edu_guest))]
            if retired.is_ok() && !gm200_gate_uncertain && !park_gpu_io_lost {
                if let Some(saved) = gm200_cg_saved.take() {
                    let _ = restore_gm200_clock_gating(pci, lease, saved.as_ref());
                }
            }
            // Unlock GM200 WPR1 on teardown via ACR unload ONLY once runtime engine retirement is
            // confirmed; resetting PMU while runlists/channels remain unretired is unsafe.
            let mut unload_err: Option<i32> = None;
            if gm200_wpr1_locked {
                if park_gpu_io_lost {
                    gm200_pmu.mark_stopped();
                    nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0024);
                    unload_err = Some(-19);
                } else if let Err(ret_err) = retired {
                    nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_UNLOAD_ROLLBACK, ret_err as u32);
                } else {
                    let res = match &legacy_fw {
                        Ok(loaded) => match (loaded.pack(), lease.lock_register_io()) {
                            (Ok(pack), Ok(mut g)) => {
                                let mut mclk_down_failed = false;
                                #[cfg(not(nv_rs_edu_guest))]
                                if gm200_memclk_switched {
                                    match crate::gm200_pmu_script::run_memclk_down(
                                        &mut g,
                                        &mut gm200_pmu,
                                    ) {
                                        Ok(()) => {
                                            gm200_memclk_switched = false;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PostSendGateUncertain(_)) => {
                                            gm200_gate_uncertain = true;
                                            g.set_gm200_gate_uncertain(true);
                                            restore_err = restore_err.or(Some(-5));
                                            mclk_down_failed = true;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PreSend(e)) => {
                                            restore_err = restore_err.or(Some(e));
                                            mclk_down_failed = true;
                                        }
                                        Err(crate::gm200_pmu_script::MemclkRunError::PollTimeout(st)) => {
                                            nv_rs_bringup_note(pci, 0x4c47_02e3, st);
                                            restore_err = restore_err.or(Some(-5));
                                            mclk_down_failed = true;
                                        }
                                    }
                                }
                                #[cfg(not(nv_rs_edu_guest))]
                                if !mclk_down_failed && !gm200_gate_uncertain {
                                    if let Some(orig_duty) = gm200_orig_vid_duty.take() {
                                        const VID0_DUTY: u32 = 0x02_0344;
                                        if let Ok(cur) = g.read(VID0_DUTY) {
                                            if (cur & 0x8000_0000) == 0
                                                && g.write(
                                                    VID0_DUTY,
                                                    (cur & 0xffff_f000)
                                                        | (orig_duty & 0xfff)
                                                        | 0x8000_0000,
                                                )
                                                .is_ok()
                                            {
                                                let mut rb = u32::MAX;
                                                for _ in 0..500 {
                                                    let v = g.read(VID0_DUTY).unwrap_or(u32::MAX);
                                                    rb = v;
                                                    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v)
                                                        || (v & 0x8000_0000) == 0
                                                    {
                                                        break;
                                                    }
                                                    nv_rs_os_busy_us(10);
                                                }
                                                nv_rs_bringup_note(pci, 0x4c47_04c3, rb);
                                                if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(rb) {
                                                    nv_rs_os_busy_us(1_000);
                                                }
                                            }
                                        }
                                    }
                                } else if let Some(orig_duty) = gm200_orig_vid_duty {
                                    nv_rs_bringup_note(pci, 0x4c47_04c4, orig_duty | 0x8000_0000);
                                }
                                if gm200_gate_uncertain {
                                    gm200_pmu.mark_stopped();
                                    nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0004);
                                    Err(-5)
                                } else if mclk_down_failed {
                                    gm200_pmu.mark_stopped();
                                    nv_rs_bringup_note(pci, 0x4c47_02ef, 0xdead_0014);
                                    Err(-5)
                                } else {
                                    gm200_pmu.mark_stopped();
                                    gm200_acr_unload_verified(
                                        pci,
                                        &mut g,
                                        &pack,
                                        gm200_acr_scratch.as_mut(),
                                    )
                                }
                            }
                            (Err(_), _) => Err(-22),
                            (_, Err(e)) => Err(e),
                        },
                        Err(_) => Err(-2),
                    };
                    match res {
                        Ok(AcrUnloadOutcome::Unlocked) => {}
                        Ok(AcrUnloadOutcome::RemainsLockedDesktop) => {
                            // Desktop GM200 (`BAR0[0x12e0]` bit 1 == 0): `0x1140bb8` halts with
                            // `mb0 == 0x1f` without unlocking WPR1; subsequent HS Level-3 `ACR_LOAD`
                            // re-authenticates WPR1 cleanly.
                        }
                        Err(e) => {
                            unload_err = Some(e);
                        }
                    }
                }
            }
            #[cfg(not(nv_rs_edu_guest))]
            if gm200_gpio6_active && retired.is_ok() && !gm200_gate_uncertain {
                if let Ok(mut g) = unsafe { lease.lock_register_io() } {
                    gm200_restore_gpio6_if_active(pci, &mut g, &mut gm200_gpio6_active);
                } else {
                    nv_rs_bringup_note(pci, 0x4c47_078f, 0xdead_0002);
                }
            }
            return restore_err.or(park_err).or(unload_err).map_or(retired, Err);
        }
    }

    let mut restore_err: Option<i32> = None;
    #[cfg(not(nv_rs_edu_guest))]
    if gm200_gpio6_active {
        if let Ok(mut g) = unsafe { lease.lock_register_io() } {
            gm200_restore_gpio6_if_active(pci, &mut g, &mut gm200_gpio6_active);
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0xdead_0003) };
        }
    }
    let has_gp100_hbm = lease.gp100_hbm_baseline().is_some();
    let has_gddr5x = load_retained_gddr5x_baseline(pci).is_some();
    if has_gp100_hbm || has_gddr5x {
        match unsafe { lease.lock_register_io() } {
            Ok(mut g) => {
                if let Some(base) = lease.gp100_hbm_baseline() {
                    if restore_gp100_hbm_baseline(pci, &mut g, base) {
                        lease.clear_gp100_hbm_baseline();
                    } else {
                        restore_err = Some(-5);
                    }
                }
                if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                    if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut g, &snap).is_ok() {
                        clear_retained_gddr5x_baseline(pci);
                    } else if restore_err.is_none() {
                        restore_err = Some(-5);
                    }
                }
            }
            Err(err) => {
                if has_gp100_hbm {
                    unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_LOCK_FAIL, err as u32) };
                }
                restore_err = Some(err);
            }
        }
    }

    if let Some(err) = restore_err {
        Err(err)
    } else if runtime {
        Ok(())
    } else {
        Err(-95)
    }
}

/// Parses VBIOS INA3221 config directly from PROM (`0x30_0000`) for pre-ACR reads
/// before `activate_legacy_runtime` populates `facts.vbios_ina3221`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn read_prom_ina3221_direct(
    guard: &mut crate::gpu::LockedGpuRegisters,
) -> Option<nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221> {
    nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ina3221(|off| {
        guard.read(off as u32).unwrap_or(u32::MAX)
    })
}

/// Logs 10 known-safe GM200 GPIO/NV_THERM registers at `base..base+10` (read-only).
#[cfg(not(nv_rs_edu_guest))]
const GM200_ACTIVE_CG_TABLES: &[u32] = &[
    0x1000,
    0x2000,
    0x20000,
    0x10_0000,
    0x10_4000,
    0x10_5000,
    0x10_6000,
    0x10_a000,
    0x10_f000,
    0x13_b000,
    0x14_0000,
    0x40_0000,
    0x40_0001,
    0x40_0002,
    0x40_0003,
];

// Adds the 4 remaining non-0xbadf powered tables (XVE 0x0, 0x8b000, 0x10c000, PLTCG 0x120000).
#[cfg(not(nv_rs_edu_guest))]
const GM200_ALL_POWERED_CG_TABLES: &[u32] = &[
    0x0,
    0x1000,
    0x2000,
    0x20000,
    0x8_b000,
    0x10_0000,
    0x10_4000,
    0x10_5000,
    0x10_6000,
    0x10_a000,
    0x10_c000,
    0x10_f000,
    0x12_0000,
    0x13_b000,
    0x14_0000,
    0x40_0000,
    0x40_0001,
    0x40_0002,
    0x40_0003,
];

#[cfg(not(nv_rs_edu_guest))]
const GM200_BLCG_MAX_SAVED: usize = 96;

#[cfg(not(nv_rs_edu_guest))]
struct Gm200CgSaved {
    mode: u32,
    count: usize,
    regs: [u32; GM200_BLCG_MAX_SAVED],
    orig: [u32; GM200_BLCG_MAX_SAVED],
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_clock_gating(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    mode: u32,
) -> Option<crate::ga10x_gsp::Heap<Gm200CgSaved>> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    use nv_rs_core::gpu::clock_gating_gm200_tables::{BLCG, SLCG};
    let Ok(mut g) = (unsafe { lease.lock_register_io() }) else {
        return None;
    };
    // Allocate the save buffer before touching any CG register so OOM leaves hardware unchanged
    // and teardown never skips restoration after writes occurred.
    // SAFETY: `Gm200CgSaved` holds only integers and integer arrays, so all-zero is a valid value.
    let mut saved = unsafe { crate::ga10x_gsp::Heap::<Gm200CgSaved>::zeroed() }?;
    saved.get().mode = mode;
    let do_blcg = mode == 1 || mode == 2 || mode == 4;
    let do_slcg = mode == 1 || mode == 3 || mode == 4;
    let tables: &[u32] = if mode == 4 {
        GM200_ALL_POWERED_CG_TABLES
    } else {
        GM200_ACTIVE_CG_TABLES
    };
    let mut writes = 0u32;
    for &tbl in tables {
        if do_blcg {
            if let Some((_, entries)) = BLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, val) in *entries {
                    // Save original BLCG value before overwriting; skip saving if PRI faulted so
                    // teardown never zeroes or replays a bogus value.
                    let s = saved.get();
                    if s.count < GM200_BLCG_MAX_SAVED {
                        if let Ok(orig) = g.read(reg) {
                            if !is_pri_fault_word(orig) {
                                s.regs[s.count] = reg;
                                s.orig[s.count] = orig;
                                s.count += 1;
                            }
                        }
                    }
                    if g.write(reg, val).is_ok() {
                        writes = writes.saturating_add(1);
                    }
                }
            }
        }
        if do_slcg {
            if let Some((_, entries)) = SLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, first, _) in *entries {
                    if g.write(reg, first).is_ok() {
                        writes = writes.saturating_add(1);
                    }
                }
            }
        }
    }
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0710, ((mode & 0xff) << 16) | (writes & 0xffff)) };
    if writes == 0 {
        None
    } else {
        Some(saved)
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn restore_gm200_clock_gating(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    saved: &Gm200CgSaved,
) -> Result<(), i32> {
    use nv_rs_core::gpu::clock_gating_gm200_tables::SLCG;
    let mut g = unsafe { lease.lock_register_io() }?;
    let mode = saved.mode;
    let do_slcg = mode == 1 || mode == 3 || mode == 4;
    let tables: &[u32] = if mode == 4 {
        GM200_ALL_POWERED_CG_TABLES
    } else {
        GM200_ACTIVE_CG_TABLES
    };
    let mut writes = 0u32;
    for &tbl in tables.iter().rev() {
        if do_slcg {
            if let Some((_, entries)) = SLCG.iter().find(|e| e.0 == tbl) {
                for &(reg, _, second) in *entries {
                    if g.write(reg, second).is_ok() {
                        writes = writes.saturating_add(1);
                    }
                }
            }
        }
    }
    // Restore saved original BLCG values in reverse order (never unconditionally zero).
    let n = saved.count.min(GM200_BLCG_MAX_SAVED);
    for i in (0..n).rev() {
        if g.write(saved.regs[i], saved.orig[i]).is_ok() {
            writes = writes.saturating_add(1);
        }
    }
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0711, ((mode & 0xff) << 16) | (writes & 0xffff)) };
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200ElcgSaved {
    mode: u32,
    mask: u32,
    orig: [u32; 24],
    r288_ok: bool,
    r28c_ok: bool,
    r288: u32,
    r28c: u32,
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_elcg_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    mode: u32,
) -> Option<Gm200ElcgSaved> {
    let mut saved = Gm200ElcgSaved {
        mode,
        mask: 0,
        orig: [0; 24],
        r288_ok: false,
        r28c_ok: false,
        r288: 0,
        r28c: 0,
    };
    let mut writes = 0u32;
    let is_bad = |v: u32| nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v);
    for i in 0..24usize {
        let reg = 0x02_0200 + (i as u32) * 4;
        let v = g.read(reg).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0720 + i as u32, v) };
        if is_bad(v) {
            continue;
        }
        saved.orig[i] = v;
        if mode == 1 || mode == 3 || mode == 4 {
            // mode=1: init + enable all 24 slots (legacy).
            // mode=3: init-only (bit 4) on all 24 slots.
            // mode=4: stock 580 M40 capture match — enable slots 0..8, init-only 8..24.
            let init_v = (v & 0xff00_00cc) | 0x0000_2210;
            let final_v = if mode == 1 || (mode == 4 && i < 8) {
                (init_v & !0x33) | 0x01
            } else {
                init_v
            };
            if g.write(reg, final_v).is_ok() {
                saved.mask |= 1u32 << i;
                writes = writes.saturating_add(1);
            }
        }
    }
    let r288 = g.read(0x02_0288).unwrap_or(u32::MAX);
    let r28c = g.read(0x02_028c).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0738, r288);
        nv_rs_bringup_note(pci, 0x4c47_0739, r28c);
        nv_rs_bringup_note(pci, 0x4c47_073a, g.read(0x02_14a8).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_073b, g.read(0x13_7000).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_073c, g.read(0x13_7004).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_073d, g.read(0x13_700c).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_073e, g.read(0x13_7014).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_073f, g.read(0x13_7018).unwrap_or(u32::MAX));
    }
    if mode == 1 || mode == 3 || mode == 4 {
        if !is_bad(r288) && g.write(0x02_0288, 0).is_ok() {
            saved.r288 = r288;
            saved.r288_ok = true;
            writes = writes.saturating_add(1);
        }
        if !is_bad(r28c) && g.write(0x02_028c, 0).is_ok() {
            saved.r28c = r28c;
            saved.r28c_ok = true;
            writes = writes.saturating_add(1);
        }
    }
    let rb0 = g.read(0x02_0200).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0740, ((mode & 0xff) << 16) | (writes & 0xffff));
        nv_rs_bringup_note(pci, 0x4c47_0741, rb0);
    }
    if (mode == 1 || mode == 3 || mode == 4) && writes > 0 {
        Some(saved)
    } else {
        None
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200ParkCounters {
    cap_trip_count: u32,
    cap_held_ticks: u32,
    cap_last_reason: u8,
    gpio9_samples: u16,
    gpio9_low_samples: u16,
    gpc_min_mhz: u16,
    gpc_max_mhz: u16,
    gpc_sum_mhz: u32,
    gpc_samples: u16,
    gpc_bkt_hi: u16,
    gpc_bkt_mid: u16,
    gpc_bkt_lo: u16,
    gpc_timeouts: u16,
}

#[cfg(not(nv_rs_edu_guest))]
impl Gm200ParkCounters {
    const fn new() -> Self {
        Self {
            cap_trip_count: 0,
            cap_held_ticks: 0,
            cap_last_reason: 0,
            gpio9_samples: 0,
            gpio9_low_samples: 0,
            gpc_min_mhz: u16::MAX,
            gpc_max_mhz: 0,
            gpc_sum_mhz: 0,
            gpc_samples: 0,
            gpc_bkt_hi: 0,
            gpc_bkt_mid: 0,
            gpc_bkt_lo: 0,
            gpc_timeouts: 0,
        }
    }

    #[inline(never)]
    fn log(&self, pci: *mut core::ffi::c_void) {
        if self.gpio9_samples == 0 && self.cap_trip_count == 0 && self.gpc_samples == 0 && self.gpc_timeouts == 0 {
            return;
        }
        let min_m = if self.gpc_samples > 0 { self.gpc_min_mhz } else { 0 };
        let avg_m = if self.gpc_samples > 0 {
            self.gpc_sum_mhz / u32::from(self.gpc_samples)
        } else {
            0
        };
        unsafe {
            nv_rs_bringup_note(pci, 0x4c47_0792, self.cap_trip_count);
            nv_rs_bringup_note(
                pci,
                0x4c47_0793,
                (u32::from(self.cap_last_reason) << 24) | (self.cap_held_ticks & 0x00ff_ffff),
            );
            nv_rs_bringup_note(
                pci,
                0x4c47_0794,
                (u32::from(self.gpio9_low_samples) << 16) | u32::from(self.gpio9_samples),
            );
            nv_rs_bringup_note(
                pci,
                0x4c47_0795,
                (u32::from(min_m) << 16) | u32::from(self.gpc_max_mhz),
            );
            nv_rs_bringup_note(
                pci,
                0x4c47_0796,
                (u32::from(self.gpc_bkt_hi) << 16) | u32::from(self.gpc_bkt_mid),
            );
            nv_rs_bringup_note(
                pci,
                0x4c47_0797,
                (u32::from(self.gpc_timeouts) << 20)
                    | (u32::from(self.gpc_bkt_lo.min(0xff)) << 12)
                    | (avg_m & 0x0fff),
            );
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_log_gr_retire_fault(pci: *mut core::ffi::c_void, lease: &GpuLease) {
    if let Ok(mut g) = unsafe { lease.lock_register_io() } {
        for (i, reg) in [0x00_0200u32, 0x40_0700, 0x40_9b00, 0x40_060c]
            .into_iter()
            .enumerate()
        {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_02c2 + i as u32, g.read(reg).unwrap_or(u32::MAX)) };
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_log_napll_regs(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    base_note: u32,
) {
    for (i, reg) in [
        0x13_7000u32,
        0x13_7004,
        0x13_7008,
        0x13_700c,
        0x13_7010,
        0x13_7014,
        0x13_7018,
        0x13_701c,
        0x13_28a0,
        0x13_7400,
        0x13_7404,
    ]
    .into_iter()
    .enumerate()
    {
        unsafe { nv_rs_bringup_note(pci, base_note + i as u32, g.read(reg).unwrap_or(u32::MAX)) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200ParkCtx<'a> {
    pci: *mut core::ffi::c_void,
    lease: &'a GpuLease,
    is_gm200: bool,
    pwr_cap_en: bool,
    fast_park: bool,
    napll_en: bool,
    gpu_io_lost: bool,
    cap_state: Gm200PwrCapState,
    counters: Gm200ParkCounters,
}

#[cfg(not(nv_rs_edu_guest))]
impl<'a> Gm200ParkCtx<'a> {
    #[inline(never)]
    fn new(pci: *mut core::ffi::c_void, lease: &'a GpuLease, is_gm200: bool) -> Self {
        let (pwr_cap_en, fast_park, napll_en) = if is_gm200 {
            unsafe extern "C" {
                fn nv_rs_gm200_pwr_cap() -> u32;
                fn nv_rs_gm200_park_ms() -> u32;
                fn nv_rs_gm200_napll() -> u32;
            }
            unsafe {
                (
                    nv_rs_gm200_pwr_cap() == 1,
                    nv_rs_gm200_park_ms() != 0,
                    nv_rs_gm200_napll() != 0,
                )
            }
        } else {
            (false, false, false)
        };
        Self {
            pci,
            lease,
            is_gm200,
            pwr_cap_en,
            fast_park,
            napll_en,
            gpu_io_lost: false,
            cap_state: Gm200PwrCapState::new(),
            counters: Gm200ParkCounters::new(),
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_park_poll_step(
    ctx: &mut Gm200ParkCtx<'_>,
    gm200_pmu: &mut crate::gm200_pmu_script::StoreGuard,
    ina_cfg: Option<nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221>,
    park_tick: u32,
    _prev_mw: Option<u32>,
) -> Option<u32> {
    // SAFETY: `ctx.pci` is a live leased PCI pointer for the duration of the runtime thread.
    if ctx.gpu_io_lost
        || unsafe { nv_rs_pci_is_removed(ctx.pci) || nv_rs_pci_is_hang_quarantined(ctx.pci) }
    {
        ctx.gpu_io_lost = true;
        return None;
    }
    let fast_mode = ctx.fast_park || ctx.pwr_cap_en || ctx.napll_en;
    let Some(cfg) = ina_cfg else {
        ctx.cap_state.missed_ticks = ctx.cap_state.missed_ticks.saturating_add(1);
        if ctx.cap_state.missed_ticks >= 3 {
            ctx.cap_state.telem_lost = true;
        }
        return None;
    };
    let Ok(mut g) = (unsafe { ctx.lease.lock_register_io() }) else {
        ctx.cap_state.missed_ticks = ctx.cap_state.missed_ticks.saturating_add(1);
        if ctx.cap_state.missed_ticks >= 3 {
            ctx.cap_state.telem_lost = true;
        }
        return None;
    };
    let fast_only = fast_mode && park_tick != 1 && !park_tick.is_multiple_of(8);
    let telem = crate::gm200_pmu_script::poll_m40_ina3221_via_unit_i2c(
        ctx.pci,
        &mut g,
        gm200_pmu,
        cfg,
        false,
        fast_only,
        gm200_pramin_read_bytes,
    );
    if gm200_pmu.i2c_disabled() {
        ctx.cap_state.telem_lost = true;
    }
    // SAFETY: `ctx.pci` is a live leased PCI pointer for the duration of the runtime thread.
    if unsafe { nv_rs_pci_is_removed(ctx.pci) } {
        ctx.gpu_io_lost = true;
        return None;
    }
    let mw = telem.as_ref().map(|t| t.total_mw);
    gm200_park_account_and_cap(
        ctx.pci,
        &mut g,
        ctx.pwr_cap_en,
        fast_mode,
        park_tick,
        &mut ctx.cap_state,
        &mut ctx.counters,
        telem.as_ref(),
    );
    mw
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_post_retire_restore(
    ctx: &mut Gm200ParkCtx<'_>,
    allow_hw: bool,
    clock_attempted: bool,
    mclk_may_bypass: bool,
    saved_hub_plls: &mut Option<nv_rs_core::gpu::gm200_clock_boost::SavedGm200HubPlls>,
) -> Option<i32> {
    if !allow_hw {
        return None;
    }
    if ctx.cap_state.capped {
        if let Ok(mut g) = unsafe { ctx.lease.lock_register_io() } {
            gm200_pwr_cap_release(ctx.pci, &mut g, &mut ctx.cap_state);
        }
    }
    let mut restore_err: Option<i32> = None;
    if let Some(mut hub_saved) = saved_hub_plls.take() {
        match unsafe { ctx.lease.lock_register_io() } {
            Ok(mut g) => {
                if !nv_rs_core::gpu::gm200_clock_boost::restore_m40_hub_plls(
                    &mut g,
                    &mut hub_saved,
                    &mut |us| unsafe { nv_rs_os_busy_us(us) },
                ) {
                    unsafe { nv_rs_bringup_note(ctx.pci, 0x4c47_04df, 0xdead_0001) };
                    restore_err = restore_err.or(Some(-5));
                }
            }
            Err(e) => {
                unsafe {
                    nv_rs_bringup_note(ctx.pci, 0x4c47_04df, 0xdead_8000 | (e as u32 & 0x7fff))
                };
                restore_err = restore_err.or(Some(e));
            }
        }
    }
    if ctx.is_gm200 && clock_attempted {
        gm200_clock_teardown_restore(ctx.pci, ctx.lease, mclk_may_bypass, &mut restore_err);
        if restore_err.is_some() {
            unsafe { nv_rs_bringup_note(ctx.pci, 0x4c47_02c1, 0xdead_0001) };
        }
    }
    restore_err
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gm200_park_account_and_cap(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    pwr_cap_en: bool,
    sample_dfs: bool,
    park_tick: u32,
    st: &mut Gm200PwrCapState,
    cnt: &mut Gm200ParkCounters,
    telem: Option<&nv_rs_core::gpu::pmgr_i2c::Ina3221Telemetry>,
) {
    // SAFETY: `pci` is a live leased PCI pointer passed from the runtime thread.
    if unsafe { nv_rs_pci_is_removed(pci) } {
        return;
    }
    let d794 = g.read(0x00_d794).unwrap_or(u32::MAX);
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(d794) {
        // SAFETY: `pci` is a live leased PCI pointer passed from the runtime thread.
        if unsafe { nv_rs_pci_is_removed(pci) } {
            return;
        }
    } else {
        cnt.gpio9_samples = cnt.gpio9_samples.saturating_add(1);
        if (d794 & 0x200) == 0 {
            cnt.gpio9_low_samples = cnt.gpio9_low_samples.saturating_add(1);
        }
    }
    if pwr_cap_en {
        let was_capped = st.capped;
        let reason = gm200_pwr_cap_step(pci, g, st, telem);
        if !was_capped && st.capped {
            cnt.cap_trip_count = cnt.cap_trip_count.saturating_add(1);
            cnt.cap_last_reason = reason as u8;
        }
        if st.capped {
            cnt.cap_held_ticks = cnt.cap_held_ticks.saturating_add(1);
        }
    }
    if sample_dfs && !st.telem_lost && (park_tick == 1 || park_tick.is_multiple_of(8)) {
        let raw_2x = measure_gm200_clk_khz_2x(g, 0x13_4124, 0x13_4128, 0x0000_0000);
        if raw_2x == u32::MAX || (raw_2x & 0x8000_0000) != 0 {
            cnt.gpc_timeouts = cnt.gpc_timeouts.saturating_add(1);
        } else {
            let mhz_1x = (raw_2x / 2000).min(u16::MAX as u32) as u16;
            cnt.gpc_samples = cnt.gpc_samples.saturating_add(1);
            cnt.gpc_sum_mhz = cnt.gpc_sum_mhz.saturating_add(u32::from(mhz_1x));
            if mhz_1x < cnt.gpc_min_mhz {
                cnt.gpc_min_mhz = mhz_1x;
            }
            if mhz_1x > cnt.gpc_max_mhz {
                cnt.gpc_max_mhz = mhz_1x;
            }
            if mhz_1x >= 1080 {
                cnt.gpc_bkt_hi = cnt.gpc_bkt_hi.saturating_add(1);
            } else if mhz_1x >= 950 {
                cnt.gpc_bkt_mid = cnt.gpc_bkt_mid.saturating_add(1);
            } else {
                cnt.gpc_bkt_lo = cnt.gpc_bkt_lo.saturating_add(1);
            }
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200PwrCapState {
    capped: bool,
    clean_ticks: u8,
    missed_ticks: u8,
    telem_lost: bool,
    orig_alt_src: u32,
    orig_sel_vco: u32,
}

#[cfg(not(nv_rs_edu_guest))]
impl Gm200PwrCapState {
    const fn new() -> Self {
        Self {
            capped: false,
            clean_ticks: 0,
            missed_ticks: 0,
            telem_lost: false,
            orig_alt_src: 0,
            orig_sel_vco: 0,
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_pwr_cap_release(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    st: &mut Gm200PwrCapState,
) {
    const SEL_VCO: u32 = 0x13_7100;
    const GPC_ALT_SRC: u32 = 0x13_7160;
    if !st.capped {
        return;
    }
    let ok = g.write(SEL_VCO, st.orig_sel_vco).is_ok()
        && g.write(GPC_ALT_SRC, st.orig_alt_src).is_ok();
    if ok {
        st.capped = false;
        st.clean_ticks = 0;
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0791, 1) };
    } else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0791, 0xdead_0001) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_pwr_cap_step(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    st: &mut Gm200PwrCapState,
    telem: Option<&nv_rs_core::gpu::pmgr_i2c::Ina3221Telemetry>,
) -> u32 {
    const SEL_VCO: u32 = 0x13_7100;
    const GPC_ALT_SRC: u32 = 0x13_7160;
    const GPC_MUX_BIT: u32 = 1 << 0;
    const SOURCE_PLL_BIT: u32 = 1 << 28;
    // Complementary SW headroom limits below m40_vbios.bin PWR_POLICY v0x30 (TOT=240W vs 250W
    // board policy; INA3221 AVG=16 nominal 13.44ms window). HW alarms remain untouched.
    const LIM_CH1_MW: u32 = 66_000;
    const LIM_CH2_MW: u32 = 87_000;
    const LIM_CH3_MW: u32 = 113_000;
    const LIM_TOT_MW: u32 = 240_000;
    let mut reason = 0u32;
    let total_mw = match telem {
        Some(t) if (100..=450_000).contains(&t.total_mw) => {
            st.missed_ticks = 0;
            if t.ch_mw[0] > LIM_CH1_MW {
                reason |= 1;
            }
            if t.ch_mw[1] > LIM_CH2_MW {
                reason |= 2;
            }
            if t.ch_mw[2] > LIM_CH3_MW {
                reason |= 4;
            }
            if t.total_mw > LIM_TOT_MW {
                reason |= 8;
            }
            t.total_mw
        }
        _ => {
            st.missed_ticks = st.missed_ticks.saturating_add(1);
            if st.missed_ticks >= 3 {
                st.telem_lost = true;
            }
            if !st.telem_lost {
                return 0;
            }
            reason |= 0x10;
            0
        }
    };
    if st.telem_lost {
        reason |= 0x10;
    }
    if reason != 0 {
        st.clean_ticks = 0;
        if !st.capped {
            let alt = g.read(GPC_ALT_SRC).unwrap_or(u32::MAX);
            let vco = g.read(SEL_VCO).unwrap_or(u32::MAX);
            if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(alt)
                || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(vco)
                || (alt & SOURCE_PLL_BIT) == 0
                || (vco & GPC_MUX_BIT) == 0
            {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_079f, reason) };
                return reason;
            }
            st.orig_alt_src = alt;
            st.orig_sel_vco = vco;
            // Glitchless flip to OneSrc bypass while keeping GPCPLL locked; roll back on partial write.
            if g.write(GPC_ALT_SRC, alt & !SOURCE_PLL_BIT).is_ok() {
                if g.write(SEL_VCO, vco & !GPC_MUX_BIT).is_ok() {
                    st.capped = true;
                    unsafe {
                        nv_rs_bringup_note(pci, 0x4c47_0790, (reason << 24) | (total_mw / 1000));
                    }
                } else {
                    let _ = g.write(GPC_ALT_SRC, alt);
                    unsafe { nv_rs_bringup_note(pci, 0x4c47_079f, 0xdead_0002) };
                }
            }
        }
    } else if st.capped && let Some(t) = telem {
        let low = t.ch_mw[0] <= (LIM_CH1_MW * 9) / 10
            && t.ch_mw[1] <= (LIM_CH2_MW * 9) / 10
            && t.ch_mw[2] <= (LIM_CH3_MW * 9) / 10
            && t.total_mw <= (LIM_TOT_MW * 9) / 10;
        if low {
            st.clean_ticks = st.clean_ticks.saturating_add(1);
            if st.clean_ticks >= 2 {
                gm200_pwr_cap_release(pci, g, st);
            }
        } else {
            st.clean_ticks = 0;
        }
    }
    reason
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_poll_gpio_trigger_clear(g: &mut crate::gpu::LockedGpuRegisters) -> bool {
    for _ in 0..2000u32 {
        match g.read(0x00_d604) {
            Ok(v) if v != u32::MAX
                && !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v)
                && (v & 1) == 0 =>
            {
                return true;
            }
            Ok(v) if v == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) => {
                return false;
            }
            Err(_) => return false,
            _ => unsafe { nv_rs_os_busy_us(1) },
        }
    }
    false
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_restore_gpio6_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
) -> bool {
    const GPIO6: u32 = 0x00_d628;
    const GPIO10: u32 = 0x00_d638;
    const GPIO_TRIG: u32 = 0x00_d604;
    let cur10 = g.read(GPIO10).unwrap_or(u32::MAX);
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(cur10) {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0002_0003) };
        return false;
    }
    // Keep GPIO 10 low (0x2000) before latching GPIO 6 back to 0x2000; never latch if any write fails.
    let mut ok = if cur10 != 0x0000_2000 {
        g.write(GPIO10, 0x0000_2000).is_ok()
    } else {
        true
    };
    if ok {
        ok = g.write(GPIO6, 0x0000_2000).is_ok();
    }
    if ok {
        ok = g.write(GPIO_TRIG, 0x0000_0001).is_ok();
    }
    if ok {
        ok = gm200_poll_gpio_trigger_clear(g);
    }
    // Exact 580 `_nv056275rm(r13, 0x14)` 20 us settle delay for GPIO 10 path (GPIO 6 is 0 us).
    unsafe { nv_rs_os_busy_us(20) };
    let v6 = g.read(GPIO6).unwrap_or(u32::MAX);
    let v10_mid = g.read(GPIO10).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0786, v6);
        nv_rs_bringup_note(pci, 0x4c47_0788, v10_mid);
    }
    if !ok || v6 != 0x0000_2000 || v10_mid != 0x0000_2000 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0002_0001) };
        return false;
    }
    // Restore 0x00d638 = 0x3000 WITHOUT latching 0x00d604.
    let wr10_ok = g.write(GPIO10, 0x0000_3000).is_ok();
    let v10_end = g.read(GPIO10).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0787, v10_end) };
    if !wr10_ok || v10_end != 0x0000_3000 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0002_0002) };
        return false;
    }
    true
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_restore_gpio6_if_active(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    active: &mut bool,
) {
    if *active {
        let _ = gm200_restore_gpio6_locked(pci, g);
        *active = false;
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_apply_gpio6_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    mode: u32,
) -> Result<(), ()> {
    const GPIO_BASE: u32 = 0x00_d610;
    const GPIO6: u32 = 0x00_d628;
    const GPIO10: u32 = 0x00_d638;
    const GPIO_TRIG: u32 = 0x00_d604;
    if mode != 1 && mode != 2 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0001) };
        return Err(());
    }
    let trig_pre = g.read(GPIO_TRIG).unwrap_or(u32::MAX);
    if trig_pre != 0 {
        unsafe {
            nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0002);
            nv_rs_bringup_note(pci, 0x4c47_0785, trig_pre);
        }
        return Err(());
    }
    let mut orig = [0u32; 32];
    for p in 0..32usize {
        let v = g.read(GPIO_BASE + (p as u32) * 4).unwrap_or(u32::MAX);
        if v == u32::MAX || nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) {
            unsafe {
                nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0003 | ((p as u32) << 8));
                nv_rs_bringup_note(pci, 0x4c47_0785, v);
            }
            return Err(());
        }
        orig[p] = v;
        let is_pwm_pin = (p == 0 && (v & !0x4000) == 0x0000_205d)
            || (p == 25 && (v & !0x4000) == 0x0000_2059);
        if p != 6 && p != 10 && !is_pwm_pin && (((v >> 12) ^ (v >> 14)) & 1) != 0 {
            unsafe {
                nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0004 | ((p as u32) << 8));
                nv_rs_bringup_note(pci, 0x4c47_0784, ((p as u32) << 16) | (v & 0xffff));
            }
            return Err(());
        }
    }
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0780, (mode << 16) | (orig[6] & 0xffff));
        nv_rs_bringup_note(pci, 0x4c47_0781, orig[10]);
    }
    if orig[6] != 0x0000_2000 || orig[10] != 0x0000_3000 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0005) };
        return Err(());
    }
    // Exact sequence: GPIO 10 = 0x2000, optional GPIO 6 = 0x3000 (mode 2 only), latch 0x00d604=1,
    // poll bit 0 clear, wait 20 us (`_nv056275rm(r13, 0x14)`).
    let mut ok = g.write(GPIO10, 0x0000_2000).is_ok();
    if ok && mode == 2 {
        ok = g.write(GPIO6, 0x0000_3000).is_ok();
    }
    if ok {
        ok = g.write(GPIO_TRIG, 0x0000_0001).is_ok();
    }
    if ok {
        ok = gm200_poll_gpio_trigger_clear(g);
    }
    unsafe { nv_rs_os_busy_us(20) };
    let trig_post = g.read(GPIO_TRIG).unwrap_or(u32::MAX);
    let mut post6 = u32::MAX;
    let mut post10 = u32::MAX;
    let mut changed_other = false;
    for p in 0..32usize {
        let v = g.read(GPIO_BASE + (p as u32) * 4).unwrap_or(u32::MAX);
        if p == 6 {
            post6 = v;
        } else if p == 10 {
            post10 = v;
        } else if v != orig[p] {
            let pwm_in_only = ((p == 0 && (orig[p] & !0x4000) == 0x0000_205d)
                || (p == 25 && (orig[p] & !0x4000) == 0x0000_2059))
                && (v ^ orig[p]) == 0x4000;
            if !pwm_in_only {
                changed_other = true;
            }
            unsafe {
                nv_rs_bringup_note(pci, 0x4c47_0784, ((p as u32) << 16) | (orig[p] & 0xffff));
                nv_rs_bringup_note(pci, 0x4c47_0785, v);
            }
        }
    }
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0782, post6);
        nv_rs_bringup_note(pci, 0x4c47_0783, post10);
    }
    let exp6 = if mode == 2 { 0x0000_7000 } else { 0x0000_2000 };
    if !ok || trig_post != 0 || post6 != exp6 || post10 != 0x0000_2000 || changed_other {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_078f, 0x0001_0006) };
        let _ = gm200_restore_gpio6_locked(pci, g);
        return Err(());
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200SavedGating {
    elcg: Option<Gm200ElcgSaved>,
    hub2: Option<Gm200Hub2Saved>,
    ltc244: Option<u32>,
    mmu_c80: Option<(u32, u32)>,
    fbpa_10f584: Option<u32>,
    fbpa_10f160: Option<u32>,
    ptrim_1371c8: Option<u32>,
    ptrim_1371cc: Option<u32>,
    cbc_17e278: Option<u32>,
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn ensure_gm200_gating_slot(g: &mut crate::gpu::LockedGpuRegisters) -> *mut Gm200SavedGating {
    unsafe extern "C" {
        fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
    }
    let cur = g.gm200_gating_ptr().cast::<Gm200SavedGating>();
    if !cur.is_null() {
        return cur;
    }
    let raw = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<Gm200SavedGating>()) }
        .cast::<Gm200SavedGating>();
    if !raw.is_null() {
        unsafe {
            core::ptr::write(
                raw,
                Gm200SavedGating {
                    elcg: None,
                    hub2: None,
                    ltc244: None,
                    mmu_c80: None,
                    fbpa_10f584: None,
                    fbpa_10f160: None,
                    ptrim_1371c8: None,
                    ptrim_1371cc: None,
                    cbc_17e278: None,
                },
            );
        }
        g.set_gm200_gating_ptr(raw.cast());
    }
    raw
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_enable_hub_plls_checked(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    pci_device: u16,
    gm200_clock_attempted: bool,
) -> (
    Option<nv_rs_core::gpu::gm200_clock_boost::SavedGm200HubPlls>,
    Option<i32>,
) {
    unsafe extern "C" {
        fn nv_rs_gm200_p0_hub() -> u32;
    }
    let hub_mode = unsafe { nv_rs_gm200_p0_hub() };
    if !(1..=13).contains(&hub_mode) {
        return (None, None);
    }
    if !gm200_clock_attempted {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_04de, 0xdead_0001) };
        return (None, Some(-5));
    }
    match unsafe { lease.lock_register_io() } {
        Ok(mut g) => match nv_rs_core::gpu::gm200_clock_boost::enable_m40_hub_plls_mode(
            &mut g,
            pci_device,
            hub_mode,
            &mut |us| unsafe { nv_rs_os_busy_us(us) },
            &mut |k, v| unsafe { nv_rs_bringup_note(pci, k, v) },
        ) {
            Ok(s) => (Some(s), None),
            Err(code) => {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_04de, 0xdead_0000 | code) };
                (None, Some(-5))
            }
        },
        Err(e) => {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_04de, 0xdead_8000 | (e as u32 & 0x7fff)) };
            (None, Some(if e < 0 { e } else { -5 }))
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_log_fbhub_snap(pci: *mut core::ffi::c_void, lease: &GpuLease) {
    // Read-only FBHUB / FBIO / FBPA diagnostic snapshot for comparison vs stock 580
    // (0x100710/14 shift cleanly only at 3505 MHz; zero writes).
    if let Ok(mut g) = unsafe { lease.lock_register_io() } {
        const SNAP: [(u32, u32); 10] = [
            (0x4c47_08c0, 0x10_0710),
            (0x4c47_08c1, 0x10_0714),
            (0x4c47_08c2, 0x10_fb04),
            (0x4c47_08c3, 0x10_fb08),
            (0x4c47_08c4, 0x10_fb14),
            (0x4c47_08c5, 0x10_fb18),
            (0x4c47_08c6, 0x10_f958),
            (0x4c47_08c7, 0x10_f95c),
            (0x4c47_08c8, 0x10_f960),
            (0x4c47_08c9, 0x10_f964),
        ];
        for (note, reg) in SNAP {
            let v = g.read(reg).unwrap_or(u32::MAX);
            unsafe { nv_rs_bringup_note(pci, note, v) };
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_rmw_saved(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    reg: u32,
    clear_mask: u32,
    set_mask: u32,
    note_pre: u32,
    note_post: u32,
) -> Option<u32> {
    let orig = g.read(reg).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, note_pre, orig) };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig) {
        return None;
    }
    let target = (orig & !clear_mask) | set_mask;
    if target == orig {
        unsafe { nv_rs_bringup_note(pci, note_post, orig) };
        return None;
    }
    if g.write(reg, target).is_err() {
        return None;
    }
    let post = g.read(reg).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, note_post, post) };
    Some(orig)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_l2_flush_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
) -> bool {
    let num_ltcs = g.read(0x12_006c).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_07dc, num_ltcs) };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(num_ltcs) || num_ltcs == 0 || num_ltcs > 16 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_07dd, 0xdead_0001) };
        return false;
    }
    let mut run_cmd = |cmd_reg: u32, val: u32, poll_base: u32, step: u32| -> (bool, u32) {
        if g.write(cmd_reg, val).is_err() {
            return (false, (step << 16) | 0x0f00);
        }
        for i in 0..num_ltcs {
            let poll_reg = poll_base + i * 0x2000;
            let mut done = false;
            for _ in 0..100_000u32 {
                let v = g.read(poll_reg).unwrap_or(u32::MAX);
                if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) {
                    return (false, (step << 16) | ((i & 0xff) << 8) | 0xee);
                }
                if (v & 1) == 0 {
                    done = true;
                    break;
                }
            }
            if !done {
                return (false, (step << 16) | ((i & 0xff) << 8) | 0x77);
            }
        }
        (true, 0)
    };
    let (ok_2a4, err_2a4) = run_cmd(0x17_e2a4, 0x7001_0301, 0x14_02a4, 1);
    let (ok_2a0, err_2a0) = if ok_2a4 {
        run_cmd(0x17_e2a0, 0x7000_0301, 0x14_02a0, 2)
    } else {
        (false, 0)
    };
    let status = u32::from(ok_2a0) | (u32::from(ok_2a4) << 1) | err_2a4 | err_2a0;
    let post_2a4 = g.read(0x17_e2a4).unwrap_or(u32::MAX);
    let post_2a0 = g.read(0x17_e2a0).unwrap_or(u32::MAX);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_07dd, status);
        nv_rs_bringup_note(pci, 0x4c47_07de, post_2a4);
        nv_rs_bringup_note(pci, 0x4c47_07df, post_2a0);
    }
    ok_2a4 && ok_2a0
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_apply_gating_params(pci: *mut core::ffi::c_void, lease: &GpuLease, hub_ok: bool) {
    unsafe extern "C" {
        fn nv_rs_gm200_elcg() -> u32;
        fn nv_rs_gm200_hub2() -> u32;
        fn nv_rs_gm200_ltc244() -> u32;
        fn nv_rs_gm200_l2_flush() -> u32;
        fn nv_rs_gm200_fbpa_fix() -> u32;
        fn nv_rs_gm200_cbc_base() -> u32;
    }
    let elcg_mode = unsafe { nv_rs_gm200_elcg() };
    let hub2_mode = unsafe { nv_rs_gm200_hub2() };
    let ltc244_mode = unsafe { nv_rs_gm200_ltc244() };
    let l2_flush_mode = unsafe { nv_rs_gm200_l2_flush() };
    let fbpa_fix = unsafe { nv_rs_gm200_fbpa_fix() };
    let cbc_mode = unsafe { nv_rs_gm200_cbc_base() };
    let mut act_flags = u32::from(hub_ok);
    if elcg_mode == 0
        && hub2_mode == 0
        && ltc244_mode == 0
        && l2_flush_mode == 0
        && fbpa_fix == 0
        && cbc_mode == 0
    {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0770, act_flags) };
        return;
    }
    let Ok(mut g) = (unsafe { lease.lock_register_io() }) else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0770, 0xdead_0001 | (act_flags << 8)) };
        return;
    };
    if g.gm200_gate_uncertain() {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0770, 0xdead_0002 | (act_flags << 8)) };
        return;
    }
    let mut slot = g.gm200_gating_ptr().cast::<Gm200SavedGating>();
    if elcg_mode != 0 {
        let already = !slot.is_null() && unsafe { (*slot).elcg.is_some() };
        if already {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0743, 0x0001_0001) };
        } else if let Some(s) = apply_gm200_elcg_locked(pci, &mut g, elcg_mode) {
            if slot.is_null() {
                slot = ensure_gm200_gating_slot(&mut g);
            }
            if !slot.is_null() {
                unsafe { (*slot).elcg = Some(s) };
                act_flags |= 1 << 1;
            } else {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_0743, 0x0001_000c) };
            }
        }
    }
    if hub2_mode != 0 {
        let already = !slot.is_null() && unsafe { (*slot).hub2.is_some() };
        if already {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_0001) };
        } else if let Some(s) = apply_gm200_hub2_locked(pci, &mut g, hub2_mode) {
            if slot.is_null() {
                slot = ensure_gm200_gating_slot(&mut g);
            }
            if !slot.is_null() {
                unsafe { (*slot).hub2 = Some(s) };
                act_flags |= 1 << 2;
            } else {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_000c) };
            }
        }
    }
    if (ltc244_mode & 1) != 0 {
        let already = !slot.is_null() && unsafe { (*slot).ltc244.is_some() };
        if already {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0003_0001) };
        } else if let Some(orig) = apply_gm200_ltc244_locked(pci, &mut g) {
            if slot.is_null() {
                slot = ensure_gm200_gating_slot(&mut g);
            }
            if !slot.is_null() {
                unsafe { (*slot).ltc244 = Some(orig) };
                act_flags |= 1 << 3;
            } else {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0003_000c) };
            }
        }
    }
    if (ltc244_mode & 2) != 0 {
        let already = !slot.is_null() && unsafe { (*slot).mmu_c80.is_some() };
        if already {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0004_0001) };
        } else if let Some(saved_pair) = gm200_apply_mmu_c80_bit12(
            &mut g,
            |g, reg| g.read(reg).map_err(|_| ()),
            |g, reg, val| g.write(reg, val).map_err(|_| ()),
            |code, val| unsafe { nv_rs_bringup_note(pci, code, val) },
        ) {
            if slot.is_null() {
                slot = ensure_gm200_gating_slot(&mut g);
            }
            if !slot.is_null() {
                unsafe { (*slot).mmu_c80 = Some(saved_pair) };
                act_flags |= 1 << 4;
            } else {
                // Roll back so an untracked mutation never persists across teardown.
                let _ = gm200_restore_mmu_c80_bit12(
                    saved_pair,
                    &mut g,
                    |g, reg| g.read(reg).map_err(|_| ()),
                    |g, reg, val| g.write(reg, val).map_err(|_| ()),
                    |code, val| unsafe { nv_rs_bringup_note(pci, code, val) },
                );
                unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0004_000c) };
            }
        }
    }
    if (fbpa_fix & 1) != 0 {
        let already = !slot.is_null() && unsafe { (*slot).fbpa_10f584.is_some() };
        if !already {
            if let Some(orig) = apply_gm200_rmw_saved(
                pci,
                &mut g,
                0x10_f584,
                0x1100_0000,
                0x0400_0000,
                0x4c47_07d0,
                0x4c47_07d1,
            ) {
                if slot.is_null() {
                    slot = ensure_gm200_gating_slot(&mut g);
                }
                if !slot.is_null() {
                    unsafe { (*slot).fbpa_10f584 = Some(orig) };
                    act_flags |= 1 << 5;
                } else {
                    let _ = g.write(0x10_f584, orig);
                }
            }
        }
    }
    if (fbpa_fix & 2) != 0 {
        let already = !slot.is_null() && unsafe { (*slot).fbpa_10f160.is_some() };
        if !already {
            if let Some(orig) = apply_gm200_rmw_saved(
                pci,
                &mut g,
                0x10_f160,
                0,
                0x10,
                0x4c47_07d2,
                0x4c47_07d3,
            ) {
                if slot.is_null() {
                    slot = ensure_gm200_gating_slot(&mut g);
                }
                if !slot.is_null() {
                    unsafe { (*slot).fbpa_10f160 = Some(orig) };
                    act_flags |= 1 << 6;
                } else {
                    let _ = g.write(0x10_f160, orig);
                }
            }
        }
    }
    if (fbpa_fix & 4) != 0 {
        let mut any_ok = false;
        let already_c8 = !slot.is_null() && unsafe { (*slot).ptrim_1371c8.is_some() };
        if !already_c8 {
            let v = g.read(0x13_71c8).unwrap_or(u32::MAX);
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d4, v) };
            if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) && (v & 0x1003_0003) != 0 {
                if let Some(orig) = apply_gm200_rmw_saved(
                    pci,
                    &mut g,
                    0x13_71c8,
                    0x1003_0003,
                    0,
                    0x4c47_07d4,
                    0x4c47_07d5,
                ) {
                    if slot.is_null() {
                        slot = ensure_gm200_gating_slot(&mut g);
                    }
                    if !slot.is_null() {
                        unsafe { (*slot).ptrim_1371c8 = Some(orig) };
                        any_ok = true;
                    } else {
                        let _ = g.write(0x13_71c8, orig);
                    }
                }
            }
        }
        let already_cc = !slot.is_null() && unsafe { (*slot).ptrim_1371cc.is_some() };
        if !already_cc {
            let v = g.read(0x13_71cc).unwrap_or(u32::MAX);
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d6, v) };
            if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v) && (v & 0x1003_0003) != 0 {
                if let Some(orig) = apply_gm200_rmw_saved(
                    pci,
                    &mut g,
                    0x13_71cc,
                    0x1003_0003,
                    0,
                    0x4c47_07d6,
                    0x4c47_07d7,
                ) {
                    if slot.is_null() {
                        slot = ensure_gm200_gating_slot(&mut g);
                    }
                    if !slot.is_null() {
                        unsafe { (*slot).ptrim_1371cc = Some(orig) };
                        any_ok = true;
                    } else {
                        let _ = g.write(0x13_71cc, orig);
                    }
                }
            }
        }
        if any_ok {
            act_flags |= 1 << 7;
        }
    }
    if l2_flush_mode != 0 && apply_gm200_l2_flush_locked(pci, &mut g) {
        act_flags |= 1 << 8;
    }
    if (cbc_mode & 1) != 0 {
        let already = !slot.is_null() && unsafe { (*slot).cbc_17e278.is_some() };
        if !already {
            let orig = g.read(0x17_e278).unwrap_or(u32::MAX);
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07e0, orig) };
            if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig) {
                let target = 0x000f_fe20u32;
                if g.write(0x17_e278, target).is_ok() {
                    let post = g.read(0x17_e278).unwrap_or(u32::MAX);
                    unsafe { nv_rs_bringup_note(pci, 0x4c47_07e1, post) };
                    if post == target {
                        if slot.is_null() {
                            slot = ensure_gm200_gating_slot(&mut g);
                        }
                        if !slot.is_null() {
                            unsafe { (*slot).cbc_17e278 = Some(orig) };
                            act_flags |= 1 << 9;
                        } else {
                            let _ = g.write(0x17_e278, orig);
                        }
                    } else {
                        let _ = g.write(0x17_e278, orig);
                    }
                }
            }
        }
    }
    if (cbc_mode & 2) != 0 {
        let mut zbc_ok = true;
        for idx in 0..16u32 {
            zbc_ok &= g.write(0x17_e338, idx).is_ok();
            for off in [0x17_e33cu32, 0x17_e340, 0x17_e344, 0x17_e348, 0x17_e34c] {
                zbc_ok &= g.write(off, 0).is_ok();
            }
        }
        let idx_post = g.read(0x17_e338).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_07e2, idx_post) };
        if zbc_ok && idx_post == 0xf {
            act_flags |= 1 << 10;
        }
    }
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_07d8, g.read(0x17_e324).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_07d9, g.read(0x17_e368).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_07da, g.read(0x10_0cac).unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, 0x4c47_07db, g.read(0x10_0cb4).unwrap_or(u32::MAX));
    }
    let req_flags = unsafe {
        unsafe extern "C" {
            fn nv_rs_gm200_p0_hub() -> u32;
        }
        u32::from((1..=13).contains(&nv_rs_gm200_p0_hub()))
    } | (u32::from(elcg_mode == 1 || elcg_mode == 3 || elcg_mode == 4) << 1)
        | (u32::from(hub2_mode == 1) << 2)
        | (u32::from((ltc244_mode & 1) != 0) << 3)
        | (u32::from((ltc244_mode & 2) != 0) << 4)
        | (u32::from((fbpa_fix & 1) != 0) << 5)
        | (u32::from((fbpa_fix & 2) != 0) << 6)
        | (u32::from((fbpa_fix & 4) != 0) << 7)
        | (u32::from(l2_flush_mode != 0) << 8)
        | (u32::from((cbc_mode & 1) != 0) << 9)
        | (u32::from((cbc_mode & 2) != 0) << 10);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0770, (req_flags << 16) | act_flags) };
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_restore_gating_params(pci: *mut core::ffi::c_void, lease: &GpuLease) {
    unsafe extern "C" {
        fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
    }
    let Ok(mut g) = (unsafe { lease.lock_register_io() }) else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0xdead_0002) };
        return;
    };
    let slot = g.gm200_gating_ptr().cast::<Gm200SavedGating>();
    if slot.is_null() {
        return;
    }
    let st = unsafe { &mut *slot };
    if let Some(saved_pair) = st.mmu_c80 {
        if gm200_restore_mmu_c80_bit12(
            saved_pair,
            &mut g,
            |g, reg| g.read(reg).map_err(|_| ()),
            |g, reg, val| g.write(reg, val).map_err(|_| ()),
            |code, val| unsafe { nv_rs_bringup_note(pci, code, val) },
        ) {
            st.mmu_c80 = None;
        }
    }
    if let Some(orig244) = st.ltc244 {
        if g.write(0x17_e244, orig244).is_ok() {
            st.ltc244 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076e, orig244) };
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0003_0005) };
        }
    }
    if let Some(saved) = st.hub2.as_ref() {
        let mut ok = g.write(0x13_7270, saved.orig_270).is_ok();
        if saved.orig_180 != 0x2000_0003 {
            ok &= g.write(0x13_7180, saved.orig_180).is_ok();
        }
        if ok {
            let orig_270 = saved.orig_270;
            st.hub2 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076a, orig_270) };
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_0005) };
        }
    }
    if let Some(saved) = st.elcg.as_ref() {
        let mut ok = true;
        let mut writes = 0u32;
        if saved.r28c_ok {
            if g.write(0x02_028c, saved.r28c).is_ok() {
                writes += 1;
            } else {
                ok = false;
            }
        }
        if saved.r288_ok {
            if g.write(0x02_0288, saved.r288).is_ok() {
                writes += 1;
            } else {
                ok = false;
            }
        }
        for i in (0..24usize).rev() {
            if (saved.mask & (1u32 << i)) != 0 {
                let reg = 0x02_0200 + (i as u32) * 4;
                if g.write(reg, saved.orig[i]).is_ok() {
                    writes += 1;
                } else {
                    ok = false;
                }
            }
        }
        let mode = saved.mode;
        if ok {
            st.elcg = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0742, ((mode & 0xff) << 16) | writes) };
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0743, 0x0001_0005) };
        }
    }
    if let Some(orig) = st.ptrim_1371cc {
        if g.write(0x13_71cc, orig).is_ok() {
            st.ptrim_1371cc = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d7, orig) };
        }
    }
    if let Some(orig) = st.ptrim_1371c8 {
        if g.write(0x13_71c8, orig).is_ok() {
            st.ptrim_1371c8 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d5, orig) };
        }
    }
    if let Some(orig) = st.fbpa_10f160 {
        if g.write(0x10_f160, orig).is_ok() {
            st.fbpa_10f160 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d3, orig) };
        }
    }
    if let Some(orig) = st.fbpa_10f584 {
        if g.write(0x10_f584, orig).is_ok() {
            st.fbpa_10f584 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07d1, orig) };
        }
    }
    if let Some(orig) = st.cbc_17e278 {
        if g.write(0x17_e278, orig).is_ok() {
            st.cbc_17e278 = None;
            unsafe { nv_rs_bringup_note(pci, 0x4c47_07e1, orig) };
        }
    }
    if st.mmu_c80.is_none()
        && st.ltc244.is_none()
        && st.hub2.is_none()
        && st.elcg.is_none()
        && st.fbpa_10f584.is_none()
        && st.fbpa_10f160.is_none()
        && st.ptrim_1371c8.is_none()
        && st.ptrim_1371cc.is_none()
        && st.cbc_17e278.is_none()
    {
        g.set_gm200_gating_ptr(core::ptr::null_mut());
        let _ = unsafe { nv_rs_clock_store_free(slot.cast()) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct Gm200Hub2Saved {
    orig_180: u32,
    orig_270: u32,
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn measure_gm200_clk_khz_2x(
    g: &mut crate::gpu::LockedGpuRegisters,
    cfg_reg: u32,
    data_reg: u32,
    src_cmd: u32,
) -> u32 {
    let mut last_prev = 0u32;
    for _attempt in 0..2u32 {
        if g.write(cfg_reg, src_cmd | 0x0101_0000).is_err() {
            return u32::MAX;
        }
        let mut zeroed = false;
        for _ in 0..10u32 {
            unsafe { nv_rs_os_busy_us(1) };
            let raw = g.read(data_reg).unwrap_or(u32::MAX);
            if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(raw) {
                return u32::MAX;
            }
            if (raw & 0x000f_ffff) == 0 {
                zeroed = true;
                break;
            }
        }
        if !zeroed {
            unsafe { nv_rs_os_busy_us(2) };
            continue;
        }
        if g.write(cfg_reg, src_cmd | 0x0011_0000 | 0x0438).is_err() {
            return u32::MAX;
        }
        let mut prev = 0u32;
        let mut same = 0u32;
        for _ in 0..200u32 {
            unsafe { nv_rs_os_busy_us(10) };
            let raw = g.read(data_reg).unwrap_or(u32::MAX);
            if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(raw) {
                return u32::MAX;
            }
            let c = raw & 0x000f_ffff;
            if c == 0 {
                continue;
            }
            if c == prev {
                same += 1;
                if same >= 4 {
                    return c.saturating_mul(50);
                }
            } else {
                prev = c;
                same = 0;
            }
        }
        last_prev = prev;
    }
    last_prev.saturating_mul(50) | 0x8000_0000
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_hub2_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
    mode: u32,
) -> Option<Gm200Hub2Saved> {
    static CNTRS: [(u32, u32, u32); 9] = [
        (0x13_4124, 0x13_4128, 0x0000_0000), // GPC2CLK
        (0x13_73c0, 0x13_73c4, 0x1000_0000), // LTC2CLK
        (0x13_73c0, 0x13_73c4, 0x2000_0000), // XBAR2CLK
        (0x13_73b0, 0x13_73b4, 0x0000_0000), // SYS2CLK
        (0x13_73b0, 0x13_73b4, 0x1000_0000), // HUB2CLK
        (0x13_73b0, 0x13_73b4, 0x3000_0000), // NVDCLK
        (0x13_73b8, 0x13_73bc, 0x6000_0000), // PWRCLK
        (0x13_73b8, 0x13_73bc, 0x8000_0000), // HOSTCLK
        (0x13_2128, 0x13_212c, 0x2000_0000), // MCLK
    ];
    for (i, &(cfg, data, src)) in CNTRS.iter().enumerate() {
        let khz = measure_gm200_clk_khz_2x(g, cfg, data, src);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0750 + i as u32, khz) };
    }
    static DUMP: [u32; 13] = [
        0x13_7020, 0x13_7024, 0x13_7180, 0x13_7270, 0x13_71c8, 0x13_72c8, 0x17_e244,
        0x17_e264, 0x10_0c80, 0x13_7010, 0x13_701c, 0x13_28a0, 0x13_7404,
    ];
    for (i, &r) in DUMP.iter().enumerate() {
        let v = g.read(r).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0759 + i as u32, v) };
    }
    if mode != 1 {
        return None;
    }
    let orig_180 = g.read(0x13_7180).unwrap_or(u32::MAX);
    let orig_270 = g.read(0x13_7270).unwrap_or(u32::MAX);
    let is_bad = |v: u32| nv_rs_core::gpu::bar0_poll::is_pri_fault_word(v);
    if is_bad(orig_180) || is_bad(orig_270) {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_0002) };
        return None;
    }
    // Exact 580 P0 HUB2CLK from m40-stock-snapshot-{3004,3505}.json: 0x137180=0x20000003, 0x137270=0x87100001 (1080/540 MHz).
    let mut wrote_any = false;
    if orig_180 != 0x2000_0003 {
        if g.write(0x13_7180, 0x2000_0003).is_ok() {
            wrote_any = true;
        } else {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_0003) };
            return None;
        }
    }
    if g.write(0x13_7270, 0x8710_0001).is_err() {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0002_0004) };
        return if wrote_any {
            Some(Gm200Hub2Saved { orig_180, orig_270 })
        } else {
            None
        };
    }
    unsafe { nv_rs_os_busy_us(100) };
    let post_270 = g.read(0x13_7270).unwrap_or(u32::MAX);
    let hub_khz = measure_gm200_clk_khz_2x(g, 0x13_73b0, 0x13_73b4, 0x1000_0000);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0768, post_270);
        nv_rs_bringup_note(pci, 0x4c47_0769, hub_khz);
    }
    Some(Gm200Hub2Saved { orig_180, orig_270 })
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn apply_gm200_ltc244_locked(
    pci: *mut core::ffi::c_void,
    g: &mut crate::gpu::LockedGpuRegisters,
) -> Option<u32> {
    let orig = g.read(0x17_e244).unwrap_or(u32::MAX);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_076c, orig) };
    if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(orig) {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0003_0002) };
        return None;
    }
    if g.write(0x17_e244, orig | 0x0018_0000).is_ok() {
        let post = g.read(0x17_e244).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076d, post) };
        Some(orig)
    } else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_076f, 0x0003_0004) };
        None
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn log_gm200_gpio_therm_snapshot(
    pci: *mut core::ffi::c_void,
    guard: &mut crate::gpu::LockedGpuRegisters,
    base: u32,
) {
    static REGS: [u32; 10] = [
        0x00_d628, 0x00_d634, 0x00_d638, 0x00_d674, 0x00_d794,
        0x02_0108, 0x02_01e0, 0x02_0200, 0x02_06b8, 0x02_0780,
    ];
    for (i, &r) in REGS.iter().enumerate() {
        let v = guard.read(r).unwrap_or(u32::MAX);
        unsafe { nv_rs_bringup_note(pci, base + i as u32, v) };
    }
}

/// One-shot pre-ACR INA3221 baseline read on GM200 while I2C2 is still CPU-writable.
/// Uses `0x4c47_04e0` (`(mfg << 16) | die`), `0x4c47_04e1` (`total_mw`), and
/// `0x4c47_0600..0x4c47_0613` (`(reg << 16) | val` read-only dump of `0xfe,0xff,0x00..0x11`).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn log_pre_acr_ina3221(
    pci: *mut core::ffi::c_void,
    guard: &mut crate::gpu::LockedGpuRegisters,
    cfg: nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221,
) {
    use nv_rs_core::gpu::pmgr_i2c::{
        i2c_hw_read_reg16_be_gm200, ina3221_read_board_power_fxp8_8,
        ina3221_read_board_power_hw_fxp8_8, I2cError,
    };
    let shunts = [
        u32::from(cfg.shunts_fxp8_8[0]),
        u32::from(cfg.shunts_fxp8_8[1]),
        u32::from(cfg.shunts_fxp8_8[2]),
    ];
    let res = match ina3221_read_board_power_hw_fxp8_8(
        guard,
        u32::from(cfg.port),
        cfg.addr_7bit,
        shunts,
        |us| unsafe { nv_rs_os_busy_us(us) },
    ) {
        Ok(reading) => Ok(reading),
        Err(I2cError::BusBusy) => Err(I2cError::BusBusy),
        Err(_) => ina3221_read_board_power_fxp8_8(
            guard,
            u32::from(cfg.port),
            cfg.addr_7bit,
            shunts,
            |us| unsafe { nv_rs_os_busy_us(us) },
        ),
    };
    if let Ok(reading) = res {
        unsafe {
            nv_rs_bringup_note(
                pci,
                0x4c47_04e0,
                (u32::from(reading.mfg_id) << 16) | u32::from(reading.die_id),
            );
            nv_rs_bringup_note(pci, 0x4c47_04e1, reading.total_mw);
        }
        static INA_REGS: [u8; 20] = [
            0xfe, 0xff, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11,
        ];
        for (i, &reg) in INA_REGS.iter().enumerate() {
            let note_val = match i2c_hw_read_reg16_be_gm200(
                guard,
                u32::from(cfg.port),
                cfg.addr_7bit,
                reg,
                &mut |us| unsafe { nv_rs_os_busy_us(us) },
            ) {
                Ok(v) => (u32::from(reg) << 16) | u32::from(v),
                Err(_) => 0xdead_0000 | (u32::from(reg) << 8) | 1,
            };
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0600 + i as u32, note_val) };
        }
    } else {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_04e0, 0xdead_0001) };
    }
}

/// Out-of-line GM200 clock startup / pending-recovery retry helper so
/// `boot_maxwell_pascal_pre_gsp_inner` stays well under the 1024 B kernel frame cap.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_clock_boot_or_retry(lease: &GpuLease, pci_device: u16) -> (bool, bool) {
    unsafe extern "C" {
        fn nv_rs_gm200_core_clock() -> u32;
        fn nv_rs_gm200_gpc_khz() -> u32;
        fn nv_rs_gm200_gpc_allow_vf_max() -> u32;
        fn nv_rs_gm200_napll() -> u32;
        fn nv_rs_gm200_napll_n() -> u32;
        fn nv_rs_gm200_oc_n() -> u32;
        fn nv_rs_gm200_dvfs0_ov() -> u32;
    }
    let raw_mode = unsafe { nv_rs_gm200_core_clock() };
    let req_gpc_khz = unsafe { nv_rs_gm200_gpc_khz() };
    let allow_vf_max = unsafe { nv_rs_gm200_gpc_allow_vf_max() } != 0;
    let napll_mode = unsafe { nv_rs_gm200_napll() };
    let napll_n = if (1..=3).contains(&napll_mode) {
        Some(unsafe { nv_rs_gm200_napll_n() })
    } else {
        None
    };
    let oc_n = unsafe { nv_rs_gm200_oc_n() };
    let dvfs0_ov = unsafe { nv_rs_gm200_dvfs0_ov() };
    let clock_mode = nv_rs_core::gpu::gm200_clock_boost::Gm200ClockMode::from_param(
        raw_mode,
        req_gpc_khz,
    )
    .unwrap_or(nv_rs_core::gpu::gm200_clock_boost::Gm200ClockMode::Off);
    let mut attempted = false;
    let mut mclk_may_bypass = clock_mode.touches_mclk();
    if let Ok(mut g) = unsafe { lease.lock_register_io() } {
        // Always retry a previously retained snapshot if one exists for this verified
        // identity, even when `gm200_core_clock=0`. When off and nothing is retained,
        // `try_load_retained_gm200_clocks` performs zero BAR0 reads or writes.
        let mut ready_for_boost =
            clock_mode != nv_rs_core::gpu::gm200_clock_boost::Gm200ClockMode::Off;
        match g.try_load_retained_gm200_clocks() {
            Err(()) => {
                attempted = true;
                ready_for_boost = false;
            }
            Ok(Some(mut pending)) => {
                attempted = true;
                mclk_may_bypass |= pending.mclk_restore_needed;
                if nv_rs_core::gpu::gm200_clock_boost::restore_gm200_clocks(
                    &mut g,
                    &mut pending,
                    |us| unsafe {
                        nv_rs_os_busy_us(us);
                    },
                )
                .is_ok()
                {
                    g.clear_retained_gm200_clocks();
                } else {
                    let _ = g.retain_gm200_clocks(pending);
                    ready_for_boost = false;
                }
            }
            Ok(None) => {}
        }
        if ready_for_boost && g.reserve_gm200_clock_recovery() {
            attempted = true;
            let vbios_limits = if matches!(
                clock_mode,
                nv_rs_core::gpu::gm200_clock_boost::Gm200ClockMode::GpcPllNoMclk { .. }
            ) {
                nv_rs_core::gpu::gm200_clock_boost::read_prom_gpc_vbios_limits(|addr| {
                    g.read(addr as u32).unwrap_or(u32::MAX)
                })
                .and_then(|mut lim| {
                    if allow_vf_max {
                        let vf_max =
                            nv_rs_core::gpu::gm200_clock_boost::read_prom_gpc_vf_max_khz(|addr| {
                                g.read(addr as u32).unwrap_or(u32::MAX)
                            });
                        match (lim.vpstate_boost_khz, vf_max) {
                            (Some(vp), Some(vf)) if vf >= vp => {
                                lim.vpstate_boost_khz = Some(vf);
                            }
                            _ => {
                                unsafe {
                                    nv_rs_bringup_note(
                                        lease.pci_token(),
                                        0x4c47_04f2,
                                        vf_max.unwrap_or(u32::MAX),
                                    );
                                }
                                return None;
                            }
                        }
                    }
                    Some(lim)
                })
            } else {
                None
            };
            let pci = lease.pci_token();
            let mut flags = (raw_mode & 0xf)
                | (u32::from(vbios_limits.is_some()) << 8)
                | (u32::from(napll_n.is_some()) << 9);
            if napll_n.is_some() {
                gm200_log_napll_regs(pci, &mut g, 0x4c47_07a0);
            }
            if let Some(saved) = nv_rs_core::gpu::gm200_clock_boost::boost_gm200_clocks_mode_napll_ov(
                &mut g,
                pci_device,
                clock_mode,
                vbios_limits.as_ref(),
                napll_n,
                napll_mode,
                dvfs0_ov,
                oc_n,
                &mut |code, val| unsafe { nv_rs_bringup_note(pci, code, val) },
                |us| unsafe {
                    nv_rs_os_busy_us(us);
                },
            ) {
                if napll_n.is_some() {
                    gm200_log_napll_regs(pci, &mut g, 0x4c47_07b0);
                }
                flags |= 0x1_0000
                    | (u32::from(saved.needs_restore()) << 17)
                    | (u32::from(saved.napll_active) << 18);
                unsafe {
                    nv_rs_bringup_note(pci, 0x4c47_02c0, flags);
                    if let Some(ref lim) = vbios_limits {
                        nv_rs_bringup_note(pci, 0x4c47_04f0, g.read(0x13_7004).unwrap_or(u32::MAX));
                        nv_rs_bringup_note(pci, 0x4c47_04f1, lim.vpstate_boost_khz.unwrap_or(0));
                    }
                    log_gm200_gpio_therm_snapshot(pci, &mut g, 0x4c47_0640);
                };
                if saved.needs_restore() {
                    if !g.retain_gm200_clocks(saved) {
                        let mut retry = saved;
                        if nv_rs_core::gpu::gm200_clock_boost::restore_gm200_clocks(
                            &mut g,
                            &mut retry,
                            |us| unsafe {
                                nv_rs_os_busy_us(us);
                            },
                        )
                        .is_ok()
                        {
                            g.clear_retained_gm200_clocks();
                        }
                    }
                } else {
                    g.clear_retained_gm200_clocks();
                }
            } else {
                unsafe {
                    nv_rs_bringup_note(pci, 0x4c47_02c0, flags);
                    for (idx, reg) in [
                        0x00_e800u32,
                        0x00_e804,
                        0x13_7100,
                        0x13_717c,
                        0x13_71d0,
                        0x13_71d4,
                        0x13_71d8,
                        0x13_726c,
                        0x13_7000,
                        0x13_7004,
                        0x13_7140,
                        0x13_7120,
                        0x02_0344,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        nv_rs_bringup_note(
                            pci,
                            0x4c47_02d0 + idx as u32,
                            g.read(reg).unwrap_or(u32::MAX),
                        );
                    }
                }
                g.clear_retained_gm200_clocks();
            }
        }
    }
    (attempted, mclk_may_bypass)
}

/// Out-of-line GM200 clock teardown restore and telemetry refresh helper so
/// `boot_maxwell_pascal_pre_gsp_inner` stays well under the 1024 B kernel frame cap.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm200_clock_teardown_restore(
    pci: *mut core::ffi::c_void,
    lease: &GpuLease,
    gm200_mclk_may_bypass: bool,
    restore_err: &mut Option<i32>,
) {
    match unsafe { lease.lock_register_io() } {
        Ok(mut g) => {
            if let Some(mut saved) = g.retained_gm200_clocks() {
                if nv_rs_core::gpu::gm200_clock_boost::restore_gm200_clocks(
                    &mut g,
                    &mut saved,
                    |us| unsafe {
                        nv_rs_os_busy_us(us);
                    },
                )
                .is_ok()
                {
                    g.clear_retained_gm200_clocks();
                } else {
                    let _ = g.retain_gm200_clocks(saved);
                    *restore_err = Some(-5);
                }
            }
        }
        Err(err) => {
            *restore_err = Some(err);
        }
    }
    let mclk_override = if gm200_mclk_may_bypass {
        unsafe { lease.lock_register_io() }
            .ok()
            .and_then(|mut g| {
                nv_rs_core::gpu::gm200_clock_boost::verified_onesrc_mclk_khz(&mut g)
            })
            .unwrap_or(0)
    } else {
        0
    };
    unsafe {
        crate::rmapi_node::update_live_telemetry(pci, mclk_override, None, None, None);
    }
}

/// Resolves the effective opt-in downward VRAM ceiling (MiB) for `pci`, honoring
/// per-BDF `vram_limit_mb_map` overrides over the global `vram_limit_mb` (#174).
/// Kept `#[inline(never)]` so the 256-byte map buffer stays out of caller frames.
#[inline(never)]
pub(crate) fn effective_vram_limit_mb(pci: *mut core::ffi::c_void) -> u32 {
    let global = unsafe { nv_rs_vram_limit_mb() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_vram_limit_mb_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    if map_len == 0 {
        return global;
    }
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
        let slice = unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
        nv_rs_core::mmu::vram::effective_vram_limit_mb_for_bdf(global, slice, dom, bus, dev, func)
    } else {
        global
    }
}

enum Gp100HbmTuneOutcome {
    Unchanged,
    Tuned {
        baseline: nv_rs_core::gpu::hbm_clock::HbmCoeff,
    },
    FailedUnverified {
        baseline: nv_rs_core::gpu::hbm_clock::HbmCoeff,
    },
}

#[inline(never)]
fn restore_gp100_hbm_baseline(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    base: nv_rs_core::gpu::hbm_clock::HbmCoeff,
) -> bool {
    let ok = nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
        guard,
        &nv_rs_core::gpu::hbm_clock::PROFILE_GP100,
        base,
        |us| unsafe { nv_rs_os_busy_us(us) },
    );
    if !ok {
        unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_RESTORE_FAIL, base.0) };
    }
    ok
}

/// Applies opt-in GP100 (Tesla P100 / CMP 100-100) HBM2 clock override (#1, #170).
/// Kept `#[inline(never)]` so the 256-byte BDF map buffer stays out of the caller's frame.
#[inline(never)]
fn apply_opt_in_gp100_hbm(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Gp100HbmTuneOutcome {
    use nv_rs_core::gpu::hbm_clock::{
        effective_hbm_ndiv_for_bdf, set_hbm_ndiv_for_profile, HbmArch, HbmUnlockStatus,
        PROFILE_GP100,
    };
    let global_ndiv = unsafe { nv_rs_p100_hbm_ndiv() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_p100_hbm_ndiv_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    let target = if map_len > 0
        && unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) }
    {
        let slice = unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
        effective_hbm_ndiv_for_bdf(global_ndiv, slice, dom, bus, dev, func)
    } else if global_ndiv > u32::from(u8::MAX) {
        u8::MAX
    } else {
        global_ndiv as u8
    };
    if target == 0 {
        return Gp100HbmTuneOutcome::Unchanged;
    }
    match set_hbm_ndiv_for_profile(guard, &PROFILE_GP100, target, |us| unsafe {
        nv_rs_os_busy_us(us);
    }) {
        HbmUnlockStatus::Unlocked { from, to, lock_us } => {
            unsafe {
                nv_rs_hbm_clock_arch_log(
                    HbmArch::Gp100.log_id(),
                    PROFILE_GP100.coeff_khz(from),
                    PROFILE_GP100.coeff_khz(to),
                    u32::from(from.ndiv()),
                    u32::from(to.ndiv()),
                    lock_us,
                );
            }
            Gp100HbmTuneOutcome::Tuned { baseline: from }
        }
        HbmUnlockStatus::FailedUnverified { from } => {
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_RESTORE_FAIL, from.0) };
            Gp100HbmTuneOutcome::FailedUnverified { baseline: from }
        }
        _ => Gp100HbmTuneOutcome::Unchanged,
    }
}

struct RetainedGddr5xBaseline {
    bdf_key: core::sync::atomic::AtomicU64,
    boot0: core::sync::atomic::AtomicU32,
    config3: core::sync::atomic::AtomicU32,
    config4: core::sync::atomic::AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_RETAINED_GDDR5X: RetainedGddr5xBaseline = RetainedGddr5xBaseline {
    bdf_key: core::sync::atomic::AtomicU64::new(0),
    boot0: core::sync::atomic::AtomicU32::new(0),
    config3: core::sync::atomic::AtomicU32::new(0),
    config4: core::sync::atomic::AtomicU32::new(0),
};

static RETAINED_GDDR5X_BASELINES: [RetainedGddr5xBaseline; 16] = [EMPTY_RETAINED_GDDR5X; 16];

fn gddr5x_pci_key(pci: *mut core::ffi::c_void) -> u64 {
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
        (1u64 << 63)
            | (u64::from(dom) << 16)
            | (u64::from(bus) << 8)
            | (u64::from(dev) << 3)
            | u64::from(func)
    } else {
        (1u64 << 62) | (pci as usize as u64)
    }
}

fn retain_gddr5x_baseline(
    pci: *mut core::ffi::c_void,
    snap: nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot,
) {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            // Preserve the original factory snapshot if already retained.
            return;
        }
    }
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.boot0.store(snap.boot0, Ordering::Release);
            slot.config3.store(snap.config3, Ordering::Release);
            slot.config4.store(snap.config4, Ordering::Release);
            return;
        }
    }
}

fn load_retained_gddr5x_baseline(
    pci: *mut core::ffi::c_void,
) -> Option<nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot> {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            let boot0 = slot.boot0.load(Ordering::Acquire);
            if boot0 == 0 {
                return None;
            }
            return Some(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot {
                boot0,
                fbio_broadcast: 0,
                timing1_refresh: 0,
                config0: 0,
                config1: 0,
                config2: 0,
                config3: slot.config3.load(Ordering::Acquire),
                config4: slot.config4.load(Ordering::Acquire),
            });
        }
    }
    None
}

fn clear_retained_gddr5x_baseline(pci: *mut core::ffi::c_void) {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.boot0.store(0, Ordering::Release);
            slot.config3.store(0, Ordering::Release);
            slot.config4.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return;
        }
    }
}

enum Gddr5xApplyOutcome {
    Unchanged,
    Applied(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot),
    RollbackFailed(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot),
}

/// Applies opt-in Pascal GP102/GP104 GDDR5X runtime memory timings (#171).
/// Kept `#[inline(never)]` so the 256-byte BDF map buffer stays out of the caller's frame.
#[inline(never)]
fn apply_opt_in_gddr5x_timings(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Gddr5xApplyOutcome {
    use nv_rs_core::gpu::gddr5x_timings::{
        apply_profile, effective_profile_for_bdf, Gddr5xTimingError, Gddr5xTimingProfile,
    };
    let global_raw = unsafe { nv_rs_gddr5x_timing_profile() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_gddr5x_timing_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    let target =
        if map_len > 0 && unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
            let map_slice =
                unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
            effective_profile_for_bdf(global_raw, map_slice, dom, bus, dev, func)
        } else {
            Gddr5xTimingProfile::from_raw(global_raw).unwrap_or(Gddr5xTimingProfile::Stock)
        };
    if target == Gddr5xTimingProfile::Stock {
        return Gddr5xApplyOutcome::Unchanged;
    }
    match apply_profile(guard, target) {
        Ok(outcome) => {
            unsafe {
                nv_rs_gddr5x_timing_log(
                    outcome.profile.as_u32(),
                    u32::from(outcome.from_t0),
                    u32::from(outcome.to_t0),
                    u32::from(outcome.from_t1),
                    u32::from(outcome.to_t1),
                );
            }
            Gddr5xApplyOutcome::Applied(outcome.snapshot)
        }
        Err(Gddr5xTimingError::RollbackFailed { baseline }) => {
            Gddr5xApplyOutcome::RollbackFailed(baseline)
        }
        Err(_) => Gddr5xApplyOutcome::Unchanged,
    }
}

/// Resolves `(runtime_engines, bringup_level)` uniformly across GSP-RM, Maxwell/Pascal,
/// and GV100 bring-up: an explicit `bringup=N` (`N > 0`) diagnostic staging request always
/// takes precedence over the default `runtime_engines=1` runtime mode.
#[inline]
unsafe fn resolve_bringup_mode() -> (bool, u32) {
    let bringup_req = unsafe { nv_rs_bringup_level() };
    let runtime = if bringup_req > 0 {
        false
    } else {
        unsafe { nv_rs_runtime_engines() }
    };
    let level = if runtime { 9 } else { bringup_req };
    (runtime, level)
}

/// Emit an open-path trace step (note `0x4c4700f0`) when the `open_trace`
/// module parameter is enabled. Used to time the sequence between the
/// device-node open and the first legacy bring-up note.
fn open_trace_note(pci: *mut core::ffi::c_void, step: u32) {
    if unsafe { nv_rs_open_trace_enabled() } != 0 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_00f0, step) };
    }
}

/// # Safety
/// A published owner serializes device-node access against destruction of
/// the key storage. This entry runs in sleepable VFS context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_first_open(key: *const gpu_registry::Key) -> i32 {
    unsafe {
        if key.is_null()
            || !(key as usize).is_multiple_of(core::mem::align_of::<gpu_registry::Key>())
        {
            return -22;
        }
        let result: Result<(), i32> = (|| {
            let lease = gpu_registry::acquire(key.read())?;
            open_trace_note(lease.pci_token(), 0x02);
            lease.with_open_power(|| {
                open_trace_note(lease.pci_token(), 0x03);
                // Detect architecture from (PMC_BOOT_0, PMC_BOOT_42):
                // - Turing / Ampere / Ada / Hopper / Blackwell -> GSP-RM firmware loader & live RPC session.
                // - Maxwell (GM107-GM206) / Pascal (GP100-GP108) -> pre-GSP legacy_hal bring-up & runtime.
                // - Volta (GV100) -> existing pre-GSP faithful first-open path (100% unchanged).
                let boot = lease.boot()?;
                open_trace_note(lease.pci_token(), 0x04);
                let boot_id =
                    nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(boot.boot0, boot.boot42);
                if crate::gsp_bringup::is_gsp_rm_arch(&boot_id) {
                    // A GSP-RM card has no pre-GSP stage path, and that path's entry
                    // is the only cold-open caller of the inventory, so record the
                    // read-only registers here. The inventory describes the card,
                    // not the level: `boot_gsp_rm` returns at its level-0 gate
                    // before any other read. No write is made and no GSP register
                    // state is touched. The GV100 firmware container probe stays on
                    // the pre-GSP path, where that container is the one consumed.
                    if nv_rs_hardware_inventory() {
                        log_register_inventory(&lease)?;
                    }
                    let (_runtime, level) = resolve_bringup_mode();
                    return crate::gsp_bringup::boot_gsp_rm(&lease, boot_id, level);
                }
                if let Some(legacy_profile) =
                    nv_rs_core::gpu::legacy_hal::chip::profile_for_pmc_boot(boot.boot0, boot.boot42)
                {
                    open_trace_note(lease.pci_token(), 0x05);
                    // The legacy pre-GSP path never reaches `run_first_open_stages`,
                    // so this is its only cold-open caller of the inventory. Without it
                    // `hardware_inventory=1` logs nothing on Maxwell or Pascal and
                    // `tools/run_hardware_first_open.py` can never satisfy its
                    // `inventory > 0` pass criterion. No write is made and no chip
                    // state is touched; the GV100 firmware container probe stays in
                    // `log_inventory`, where that container is the one consumed.
                    if nv_rs_hardware_inventory() {
                        log_register_inventory(&lease)?;
                    }
                    let (runtime, level) = resolve_bringup_mode();
                    return boot_maxwell_pascal_pre_gsp(&lease, legacy_profile, level, runtime);
                }
                let (pci_token, _irq) = {
                    let mut guard = lease.lock_register_io()?;
                    let pci_token = guard.pci_token();
                    device_software::admit_cold_irq(&lease, &mut guard)?;
                    let irq = ColdRegistration::register(&mut guard)?;
                    #[cfg(nv_rs_edu_guest)]
                    if vm_verify_open_irq(guard.pci_token(), irq.mode()) != 0 {
                        return Err(-5);
                    }
                    (pci_token, irq)
                };
                #[cfg(not(nv_rs_edu_guest))]
                struct ColdIrqPublish(*mut core::ffi::c_void);
                #[cfg(not(nv_rs_edu_guest))]
                impl Drop for ColdIrqPublish {
                    fn drop(&mut self) {
                        crate::rmapi_engine::set_cold_irq_handle(self.0, core::ptr::null_mut());
                    }
                }
                #[cfg(not(nv_rs_edu_guest))]
                crate::rmapi_engine::set_cold_irq_handle(pci_token, _irq.raw_ptr());
                #[cfg(not(nv_rs_edu_guest))]
                let _irq_pub = ColdIrqPublish(pci_token);
                runtime_threads::with(|registry| {
                    let mut services = ThreadServices::new(UnavailableDiagnostics);
                    let mut current = registry
                        .enter(
                            nv_rs_core::gpu::thread_timeout::NODE_DEVICE_INIT,
                            nv_rs_gpu_first_open as *const () as u64,
                            &mut services,
                        )
                        .map_err(status_errno)?
                        .ok_or(-95)?;
                    let _api = ApiGuard::acquire();
                    let mut guard = lease.lock_register_io()?;
                    #[cfg(nv_rs_edu_guest)]
                    let prepared = device_software::prepare_edu(&lease, &mut guard);
                    #[cfg(not(nv_rs_edu_guest))]
                    let prepared = device_software::prepare(&lease, &mut guard);
                    prepared.map_err(|error| error.kernel)?;
                    configure_timeout_with(&lease, &mut guard, |owner, view| {
                        if !core::ptr::eq(owner, current.registry()) {
                            return Err(-19);
                        }
                        initialize_timeout(view, &mut current, &mut services)
                    })?;
                    drop(guard);
                    let inventory = nv_rs_hardware_inventory();
                    let (runtime, level) = resolve_bringup_mode();
                    run_first_open_stages(&lease, inventory, runtime, level)
                })?
            })?
        })();
        result.map_or_else(|error| error, |()| 0)
    }
}

/// The PMU readiness wrappers below are the native-codegen audit's targets (`codegen_audit.rs`,
/// `tools/check_native_codegen.py`): the module itself does not call them.
#[cfg(feature = "codegen_audit")]
#[derive(Debug)]
#[allow(
    dead_code,
    reason = "the payloads are the cause, kept for `Debug`; the audit only compiles the wrappers"
)]
pub(crate) enum PmuWaitError {
    Device(device_software::Error),
    TimeoutAssociation(timeout_runtime::Error),
    Service(NvStatus),
}

/// Drive PMU readiness with the actual timeout record for this locked GPU.
/// # Safety
/// The caller owns the startup phase, same-GPU PMU lifecycle, IRQ dispatcher
/// and any firmware storage. Providers must not reacquire the operation lock.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn wait_pmu_ready(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    services: &mut dyn pmu_wait::Services,
    io: &mut dyn timeout::Io,
    mode: pmu_wait::Mode,
) -> Result<ExecutedStatus, PmuWaitError> {
    unsafe {
        let data = pmu_timeout_data(lease, guard)?;
        pmu_wait::wait(services, io, &data, mode).map_err(PmuWaitError::Service)
    }
}

#[cfg(feature = "codegen_audit")]
unsafe fn pmu_timeout_data(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
) -> Result<timeout::Data, PmuWaitError> {
    unsafe {
        device_software::with(lease, guard, |mut view| {
            view.with_timeout_data(|data| timeout::Data {
                default_us: data.default_us,
                default_flags: data.default_flags,
                gpu: data.gpu,
            })
        })
        .map_err(PmuWaitError::Device)?
        .map_err(PmuWaitError::TimeoutAssociation)
    }
}

/// # Safety
/// The supplied startup owns the serialized services for this GPU for the
/// duration of the wait. Its callbacks must not reacquire the GPU operation lock.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn wait_pmu_startup<O: PmuStartupOwner + ?Sized>(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    startup: &mut PmuStartup<'_, '_, '_, O>,
    io: &mut dyn timeout::Io,
    mode: pmu_wait::Mode,
) -> Result<ExecutedStatus, PmuWaitError> {
    unsafe {
        if !lease.matches_pci(startup.pci_token()) {
            return Err(PmuWaitError::Service(NvStatus(0x40)));
        }
        wait_pmu_ready(lease, guard, startup, io, mode)
    }
}

/// # Safety
/// Same GPU and serialization contract as the startup wait. The completion
/// receiver must remain valid if the command remains in flight after an error.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn submit_pmu_sync<O: PmuStartupOwner + ?Sized>(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    startup: &mut PmuStartup<'_, '_, '_, O>,
    io: &mut dyn timeout::Io,
    request: pmu_sequence::Request<'_>,
    timeout_us: u32,
    flags: u32,
) -> Result<Result<pmu_sequence::Submitted, pmu_sequence::Error>, PmuWaitError> {
    unsafe {
        if !lease.matches_pci(startup.pci_token()) {
            return Err(PmuWaitError::Service(NvStatus(0x40)));
        }
        let data = pmu_timeout_data(lease, guard)?;
        let mut deadline =
            timeout::Token::start(io, &data, timeout_us, flags).map_err(PmuWaitError::Service)?;
        Ok(startup.submit_sync(io, &data, &mut deadline, request))
    }
}

/// Note codes for PM suspend/resume hardware health checks.
const NOTE_PM_ALIVE: u32 = 0x504d_0001;
const NOTE_PM_LOST: u32 = 0x504d_00ee;

/// Validate `PMC_BOOT_0` readback against the probed GPU identity.
/// Mirrors 580.178.04 `nv_check_gpu_state` (`nv.c:4336-4341`): `0xffff_ffff`
/// or a mismatched `PMC_BOOT_0` reports `-ENODEV` (`NV_ERR_GPU_IS_LOST`).
pub const fn verify_boot0_alive(expected_boot0: u32, observed_boot0: u32) -> Result<(), i32> {
    if observed_boot0 == u32::MAX || observed_boot0 == 0 || observed_boot0 != expected_boot0 {
        Err(-19)
    } else {
        Ok(())
    }
}

/// Verify BAR0 `PMC_BOOT_0` is reachable and matches the probed chip across
/// S3/S4 suspend/resume and RTD3 runtime resume.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_verify_alive(storage: *mut crate::gpu::KernelGpu) -> i32 {
    unsafe {
        let lease = match GpuLease::acquire_pinned(storage) {
            Ok(lease) => lease,
            Err(err) => return err,
        };
        let expected = match lease.boot() {
            Ok(boot) => boot.boot0,
            Err(err) => return err,
        };
        let mut guard = match lease.lock_register_io() {
            Ok(guard) => guard,
            Err(err) => return err,
        };
        let observed = match guard.read(0x0000_0000) {
            Ok(val) => val,
            Err(err) => return err,
        };
        match verify_boot0_alive(expected, observed) {
            Ok(()) => {
                // Check NV_PBUS_VBIOS_SCRATCH(4) (0x1410) bit 6 (devinit completed) on resume
                // so cold-POSTed GPUs after D3cold/S3 are flagged for full re-init.
                let vbios_scratch = guard.read(0x0000_1410).unwrap_or(0);
                let devinit_done = (vbios_scratch & (1 << 6)) != 0;
                nv_rs_bringup_note(
                    guard.pci_token(),
                    NOTE_PM_ALIVE,
                    if devinit_done { observed } else { observed | 1 },
                );
                0
            }
            Err(err) => {
                nv_rs_bringup_note(guard.pci_token(), NOTE_PM_LOST, observed);
                err
            }
        }
    }
}

/// Pulses `NV_PMC_ENABLE` (`0x200`) reset for `reset_mask` and verifies both
/// readbacks against the written values, checking only bits that were readable
/// as set immediately before the reset so absent engines cannot fail bring-up.
/// On any write/read error or mismatch, restores `saved_pmc` and returns `Err`.
fn gm200_pulse_pmc_reset<C>(
    ctx: &mut C,
    saved_pmc: u32,
    want_pmc: u32,
    reset_mask: u32,
    mut read: impl FnMut(&mut C, u32) -> Result<u32, i32>,
    mut write: impl FnMut(&mut C, u32, u32) -> Result<(), i32>,
    mut delay_us: impl FnMut(u32),
) -> Result<(), i32> {
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    const NV_PMC_ENABLE: u32 = 0x200;
    let pmc_before = read(ctx, NV_PMC_ENABLE)?;
    if is_pri_fault_word(pmc_before) {
        return Err(-5);
    }
    let check_mask = pmc_before;
    for target in [want_pmc & !reset_mask, want_pmc] {
        if let Err(e) = write(ctx, NV_PMC_ENABLE, target) {
            let _ = write(ctx, NV_PMC_ENABLE, saved_pmc);
            return Err(e);
        }
        match read(ctx, NV_PMC_ENABLE) {
            Ok(rb)
                if !is_pri_fault_word(rb) && (rb & check_mask) == (target & check_mask) => {}
            Ok(_) => {
                let _ = write(ctx, NV_PMC_ENABLE, saved_pmc);
                return Err(-5);
            }
            Err(e) => {
                let _ = write(ctx, NV_PMC_ENABLE, saved_pmc);
                return Err(e);
            }
        }
        delay_us(100);
    }
    Ok(())
}

/// Applies `0x100c80[12]` (`_nv045789rm`) and mirrors the masked result (`0xf300_187f`)
/// into `GPCS_MMU_CTRL` (`0x418880`, matching `_nv033207rm` / `gr_load_sequence::gpc_mmu`)
/// so the HUB and GPC MMUs never diverge on bit 12. Returns `Some((orig_c80, orig_gpc))`
/// only when both registers latched cleanly; otherwise best-effort rolls back `0x100c80`.
#[cfg(any(not(nv_rs_edu_guest), test))]
fn gm200_apply_mmu_c80_bit12<C, R, W, N>(
    ctx: &mut C,
    mut read: R,
    mut write: W,
    mut note: N,
) -> Option<(u32, u32)>
where
    R: FnMut(&mut C, u32) -> Result<u32, ()>,
    W: FnMut(&mut C, u32, u32) -> Result<(), ()>,
    N: FnMut(u32, u32),
{
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    const FB_MMU_CTRL: u32 = 0x10_0c80;
    const GPC_MMU_CTRL: u32 = 0x41_8880;
    const GPC_MMU_MASK: u32 = 0xf300_187f;

    let orig_c80 = read(ctx, FB_MMU_CTRL).unwrap_or(u32::MAX);
    note(0x4c47_076b, orig_c80);
    if is_pri_fault_word(orig_c80) {
        note(0x4c47_076f, 0x0004_0002);
        return None;
    }
    let orig_gpc = read(ctx, GPC_MMU_CTRL).unwrap_or(u32::MAX);
    note(0x4c47_0765, orig_gpc);
    if is_pri_fault_word(orig_gpc) {
        note(0x4c47_076f, 0x0004_0002);
        return None;
    }
    if write(ctx, FB_MMU_CTRL, orig_c80 | 0x1000).is_err() {
        note(0x4c47_076f, 0x0004_0002);
        return None;
    }
    let post_c80 = read(ctx, FB_MMU_CTRL).unwrap_or(u32::MAX);
    note(0x4c47_0767, post_c80);
    if is_pri_fault_word(post_c80) || (post_c80 & 0x1000) == 0 {
        if !is_pri_fault_word(post_c80) {
            let _ = write(ctx, FB_MMU_CTRL, (post_c80 & !0x1000) | (orig_c80 & 0x1000));
        }
        note(0x4c47_076f, 0x0004_0002);
        return None;
    }
    let target_gpc = GPC_MMU_MASK & post_c80;
    if write(ctx, GPC_MMU_CTRL, target_gpc).is_err() {
        let _ = write(ctx, FB_MMU_CTRL, (post_c80 & !0x1000) | (orig_c80 & 0x1000));
        note(0x4c47_076f, 0x0004_0003);
        return None;
    }
    let post_gpc = read(ctx, GPC_MMU_CTRL).unwrap_or(u32::MAX);
    note(0x4c47_0766, post_gpc);
    if is_pri_fault_word(post_gpc) || (post_gpc & 0x1000) == 0 {
        let _ = write(ctx, FB_MMU_CTRL, (post_c80 & !0x1000) | (orig_c80 & 0x1000));
        if !is_pri_fault_word(post_gpc) {
            let _ = write(ctx, GPC_MMU_CTRL, (post_gpc & !0x1000) | (orig_gpc & 0x1000));
        }
        note(0x4c47_076f, 0x0004_0003);
        return None;
    }
    Some((orig_c80, orig_gpc))
}

#[cfg(any(not(nv_rs_edu_guest), test))]
fn gm200_restore_mmu_c80_bit12<C, R, W, N>(
    saved: (u32, u32),
    ctx: &mut C,
    mut read: R,
    mut write: W,
    mut note: N,
) -> bool
where
    R: FnMut(&mut C, u32) -> Result<u32, ()>,
    W: FnMut(&mut C, u32, u32) -> Result<(), ()>,
    N: FnMut(u32, u32),
{
    use nv_rs_core::gpu::bar0_poll::is_pri_fault_word;
    let (orig_c80, orig_gpc) = saved;
    let cur_gpc = read(ctx, 0x41_8880).unwrap_or(u32::MAX);
    let gpc_ok = !is_pri_fault_word(cur_gpc)
        && write(ctx, 0x41_8880, (cur_gpc & !0x1000) | (orig_gpc & 0x1000)).is_ok();
    let cur_c80 = read(ctx, 0x10_0c80).unwrap_or(u32::MAX);
    let c80_ok = !is_pri_fault_word(cur_c80)
        && write(ctx, 0x10_0c80, (cur_c80 & !0x1000) | (orig_c80 & 0x1000)).is_ok();
    if !(gpc_ok && c80_ok) {
        note(0x4c47_076f, 0x0004_0005);
        return false;
    }
    true
}

#[cfg(test)]
mod pm_verify_tests {
    extern crate std as alloc;
    use super::verify_boot0_alive;

    #[test]
    fn bar1_diagnostic_requires_bar2_setup_and_confirmed_runtime_retirement() {
        use super::{bar1_diagnostic_status, bar2_setup};
        use nv_rs_abi::NvStatus;

        assert_eq!(bar1_diagnostic_status(Ok(()), Err(-16)), Err(-16));
        assert_eq!(bar1_diagnostic_status(Ok(()), Ok(())), Ok(()));
        assert_eq!(
            bar1_diagnostic_status(Err(bar2_setup::Error::Register(NvStatus(1))), Ok(())),
            Err(-95)
        );
    }

    #[test]
    fn stage_finishes_teardown_before_returning_runtime_startup_or_retirement_error() {
        for (startup, teardown, expected) in [
            (Ok(()), Ok(()), Err(-16)),
            (Ok(()), Err(-5), Err(-16)),
            (Err(-19), Ok(()), Err(-19)),
            (Err(-19), Err(-5), Err(-19)),
        ] {
            let mut torn_down = false;
            let retirement = super::bar1_bringup::RuntimeRetirement {
                startup,
                error: -16,
                slot: 0,
            };
            let result = super::finish_stage_teardown(Some(retirement), || {
                torn_down = true;
                teardown
            });
            assert!(torn_down);
            assert_eq!(result, expected);
        }
    }

    #[test]
    fn boot0_alive_accepts_exact_match_and_rejects_lost_gpu() {
        const GV100_BOOT0: u32 = 0x1400_00a1;
        assert_eq!(verify_boot0_alive(GV100_BOOT0, GV100_BOOT0), Ok(()));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, u32::MAX), Err(-19));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, 0), Err(-19));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, 0x1680_00a1), Err(-19));
    }

    fn alloc_zeroed_gr_scratch() -> *mut super::Gm200GrScratch {
        let layout = core::alloc::Layout::new::<super::Gm200GrScratch>();
        // SAFETY: `Gm200GrScratch` consists solely of integer/array POD fields and
        // `nv_rs_core::gpu::firmware_unpack::Workspace` which is valid all-zero.
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut super::Gm200GrScratch };
        assert!(!ptr.is_null());
        ptr
    }

    fn free_gr_scratch(ptr: *mut super::Gm200GrScratch) {
        let layout = core::alloc::Layout::new::<super::Gm200GrScratch>();
        // SAFETY: `ptr` was allocated with `alloc_zeroed_gr_scratch` using `layout`.
        unsafe { alloc::alloc::dealloc(ptr as *mut u8, layout) };
    }

    fn build_netlist_bytes(r6_len: usize) -> alloc::vec::Vec<u8> {
        let specs: &[(u32, usize)] = &[(4, 8), (5, 12), (6, r6_len), (7, 8)];
        let hdr_len = 8 + specs.len() * 12;
        let total = hdr_len + specs.iter().map(|(_, n)| *n).sum::<usize>();
        let mut buf = alloc::vec![0u8; total];
        buf[4..8].copy_from_slice(&(specs.len() as u32).to_le_bytes());
        let mut off = hdr_len as u32;
        for (i, &(id, size)) in specs.iter().enumerate() {
            let e = 8 + i * 12;
            buf[e..e + 4].copy_from_slice(&id.to_le_bytes());
            buf[e + 4..e + 8].copy_from_slice(&(size as u32).to_le_bytes());
            buf[e + 8..e + 12].copy_from_slice(&off.to_le_bytes());
            off += size as u32;
        }
        buf
    }

    #[test]
    fn gm200_validate_netlist_regions_rejects_empty_region_6() {
        let ptr = alloc_zeroed_gr_scratch();
        // SAFETY: exclusively owned heap allocation for this test.
        let scratch = unsafe { &mut *ptr };

        let empty_r6 = build_netlist_bytes(0);
        scratch.netlist[..empty_r6.len()].copy_from_slice(&empty_r6);
        scratch.netlist_len = empty_r6.len();
        assert_eq!(super::gm200_validate_netlist_regions(scratch), Err(-22));

        let valid = build_netlist_bytes(8);
        scratch.netlist[..valid.len()].copy_from_slice(&valid);
        scratch.netlist_len = valid.len();
        assert_eq!(super::gm200_validate_netlist_regions(scratch), Ok(()));

        free_gr_scratch(ptr);
    }

    #[test]
    fn gm200_pulse_pmc_reset_verifies_present_bits_and_restores_on_mismatch() {
        let reset_mask = (1 << 6) | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 21);
        let saved_pmc = (1 << 6) | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 13) | (1 << 30);
        let want_pmc = saved_pmc | (1 << 21); // bit 21 absent on chip (reads 0)

        // (a) Absent bit 21 reading 0 on both readbacks succeeds.
        let mut writes = alloc::vec::Vec::new();
        let mut reads = [saved_pmc, saved_pmc & !reset_mask, saved_pmc].into_iter();
        let res = super::gm200_pulse_pmc_reset(
            &mut writes,
            saved_pmc,
            want_pmc,
            reset_mask,
            |_, _| Ok(reads.next().unwrap()),
            |w, _, v| {
                w.push(v);
                Ok(())
            },
            |_| {},
        );
        assert_eq!(res, Ok(()));
        assert_eq!(writes, alloc::vec![want_pmc & !reset_mask, want_pmc]);

        // (b) Assert readback mismatch (bit 12 stuck set) restores saved_pmc and errors.
        writes.clear();
        let mut reads = [saved_pmc, (saved_pmc & !reset_mask) | (1 << 12)].into_iter();
        let res = super::gm200_pulse_pmc_reset(
            &mut writes,
            saved_pmc,
            want_pmc,
            reset_mask,
            |_, _| Ok(reads.next().unwrap()),
            |w, _, v| {
                w.push(v);
                Ok(())
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert_eq!(writes.last(), Some(&saved_pmc));

        // (c) Deassert readback mismatch (bit 12 failed to re-enable) restores saved_pmc.
        writes.clear();
        let mut reads = [saved_pmc, saved_pmc & !reset_mask, saved_pmc & !(1 << 12)].into_iter();
        let res = super::gm200_pulse_pmc_reset(
            &mut writes,
            saved_pmc,
            want_pmc,
            reset_mask,
            |_, _| Ok(reads.next().unwrap()),
            |w, _, v| {
                w.push(v);
                Ok(())
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert_eq!(writes.last(), Some(&saved_pmc));

        // (d) PRI fault word on readback restores saved_pmc and errors.
        writes.clear();
        let mut reads = [saved_pmc, 0xbadf_0000].into_iter();
        let res = super::gm200_pulse_pmc_reset(
            &mut writes,
            saved_pmc,
            want_pmc,
            reset_mask,
            |_, _| Ok(reads.next().unwrap()),
            |w, _, v| {
                w.push(v);
                Ok(())
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert_eq!(writes.last(), Some(&saved_pmc));
    }

    #[test]
    fn gm200_write_pmu_wpr_slot_writes_pmu_args_offset_in_boot_desc() {
        use nv_rs_core::gpu::{
            firmware_pack::{MAGIC, Pack, VERSION},
            lsf_entry::{BootstrapOwner, Entry, Loader, Policy, initial_cursor},
            lsf_image::Signature,
        };

        let pmu_img = alloc::vec![0x33u8; 0x300];
        let mut pack_bytes = alloc::vec::Vec::new();
        let table_end = 48 + 64;
        pack_bytes.extend_from_slice(&MAGIC);
        pack_bytes.extend_from_slice(&VERSION.to_le_bytes());
        pack_bytes.extend_from_slice(&1u32.to_le_bytes());
        pack_bytes.extend_from_slice(&[0x5a; 32]);
        for v in [
            0x1234_5678u32,
            super::GM200_PMU_LS_BUNDLE,
            0x23u32,
            pmu_img.len() as u32,
            pmu_img.len() as u32,
            0u32, // flags: uncompressed stored-only
            table_end as u32,
            0u32,
        ] {
            pack_bytes.extend_from_slice(&v.to_le_bytes());
        }
        pack_bytes.extend_from_slice(&[0u8; 32]);
        pack_bytes.extend_from_slice(&pmu_img);
        let pack = Pack::parse(&pack_bytes).expect("valid synthetic pack");

        let ptr = alloc_zeroed_gr_scratch();
        // SAFETY: exclusively owned heap allocation for this test.
        let scratch = unsafe { &mut *ptr };

        // Minimal v4 Loader descriptor (`0x88` bytes): bl=0x100, app=0x100..0x300,
        // code=0..0x100, data=0x100..0x200.
        let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        put_u32(&mut scratch.pmu_loader, 0x08, 4);
        put_u32(&mut scratch.pmu_loader, 0x58, 0x100); // bootloader_size
        put_u32(&mut scratch.pmu_loader, 0x5c, 0x40); // bootloader_imem_offset
        put_u32(&mut scratch.pmu_loader, 0x64, 0x100); // app_start
        put_u32(&mut scratch.pmu_loader, 0x68, 0x200); // app_size
        put_u32(&mut scratch.pmu_loader, 0x70, 0x10); // app_entry
        put_u32(&mut scratch.pmu_loader, 0x78, 0x0); // code_offset
        put_u32(&mut scratch.pmu_loader, 0x7c, 0x100); // code_size
        put_u32(&mut scratch.pmu_loader, 0x80, 0x100); // data_offset
        put_u32(&mut scratch.pmu_loader, 0x84, 0x100); // data_size
        scratch.pmu_loader_len = 0x88;

        // Valid 192-byte signature for falcon_id 0 (PMU).
        scratch.pmu_sig_len = 192;

        let cursor = initial_cursor(3, 0).expect("cursor");
        let wpr_start = 0x5_fc00_0000u64;
        let pmu_args_off = super::gm200_pmu_args_offset(0x1_0000).expect("args off");
        let (_next, bl_imem_off) =
            super::gm200_write_pmu_wpr_slot(&pack, wpr_start, pmu_args_off, cursor, scratch)
                .expect("gm200_write_pmu_wpr_slot");
        assert_eq!(bl_imem_off, 0x40);

        let loader = Loader::parse(&scratch.pmu_loader[..scratch.pmu_loader_len]).unwrap();
        let sig = Signature::parse(&scratch.pmu_sig[..scratch.pmu_sig_len]).unwrap();
        let policy = Policy {
            bootstrap_owner: BootstrapOwner::None,
            falcon_3a2: false,
            owner_513: false,
        };
        let pl = Entry::from_loader(sig, loader, pmu_img.len() as u32, policy)
            .place(cursor)
            .unwrap();
        let desc = &scratch.wpr_blob
            [pl.bootloader_data_offset as usize..pl.bootloader_data_offset as usize + 84];
        let argc = u32::from_le_bytes(desc[0x4c..0x50].try_into().unwrap());
        let argv_off = u32::from_le_bytes(desc[0x50..0x54].try_into().unwrap());
        assert_eq!(argc, 1);
        assert_eq!(argv_off, pmu_args_off);

        free_gr_scratch(ptr);
    }

    #[test]
    fn gm200_mmu_c80_bit12_syncs_and_restores_gpc_418880() {
        use super::{gm200_apply_mmu_c80_bit12, gm200_restore_mmu_c80_bit12};
        use std::collections::BTreeMap;

        let mut regs = BTreeMap::from([
            (0x10_0c80u32, 0x0020_8801u32),
            (0x41_8880u32, 0x0000_0801u32),
        ]);
        let saved = gm200_apply_mmu_c80_bit12(
            &mut regs,
            |m, r| Ok(*m.get(&r).unwrap()),
            |m, r, v| {
                m.insert(r, v);
                Ok(())
            },
            |_, _| {},
        )
        .expect("apply should succeed");
        assert_eq!(saved, (0x0020_8801, 0x0000_0801));
        assert_eq!(regs[&0x10_0c80], 0x0020_9801);
        assert_eq!(regs[&0x41_8880], 0x0000_1801);

        assert!(gm200_restore_mmu_c80_bit12(
            saved,
            &mut regs,
            |m, r| Ok(*m.get(&r).unwrap()),
            |m, r, v| {
                m.insert(r, v);
                Ok(())
            },
            |_, _| {},
        ));
        assert_eq!(regs[&0x10_0c80], 0x0020_8801);
        assert_eq!(regs[&0x41_8880], 0x0000_0801);
    }

    #[test]
    fn gm200_mmu_c80_bit12_rolls_back_when_gpc_418880_fails() {
        use super::gm200_apply_mmu_c80_bit12;
        use std::collections::BTreeMap;

        let mut regs = BTreeMap::from([
            (0x10_0c80u32, 0x0020_8801u32),
            (0x41_8880u32, 0x0000_0801u32),
        ]);
        let res = gm200_apply_mmu_c80_bit12(
            &mut regs,
            |m, r| Ok(*m.get(&r).unwrap()),
            |m, r, v| {
                if r == 0x41_8880 {
                    return Err(());
                }
                m.insert(r, v);
                Ok(())
            },
            |_, _| {},
        );
        assert_eq!(res, None);
        assert_eq!(regs[&0x10_0c80], 0x0020_8801);
        assert_eq!(regs[&0x41_8880], 0x0000_0801);

        // Faulty 0x418880 read aborts before touching 0x100c80.
        let res2 = gm200_apply_mmu_c80_bit12(
            &mut regs,
            |_, r| Ok(if r == 0x41_8880 { u32::MAX } else { 0x0020_8801 }),
            |m, r, v| {
                m.insert(r, v);
                Ok(())
            },
            |_, _| {},
        );
        assert_eq!(res2, None);
        assert_eq!(regs[&0x10_0c80], 0x0020_8801);
    }
}
