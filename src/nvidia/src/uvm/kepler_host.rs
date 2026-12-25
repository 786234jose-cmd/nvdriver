//! Kepler (`KEPLER_CHANNEL_GPFIFO_A` = `0xa06f`, `KEPLER_CHANNEL_GPFIFO_B` = `0xa16f`)
//! UVM host-channel pushbuffer method encoders, GPFIFO helpers, and timer reader
//! from NVIDIA 470.256.02 `uvm_kepler_host.c`.
//!
//! Pure offline model: nothing here runs on hardware, touches BAR0 directly, or
//! has a live caller yet, so `-EOPNOTSUPP` is not relaxed. Push methods write a
//! contiguous `u32` command stream into a caller-supplied `&mut [u32]` slice (no
//! heap, no stack arrays) and return the number of pushbuffer dwords spanned.
//!
//! ## `[A]` Static RM binary cross-check (Craft Anything MCP, native engine)
//! Target `t_f1a669292097` = 470 `nv-kernel.o_binary`, SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`
//! (bytes read via MCP match ELF `.text` bytes byte-for-byte; `readelf -sW` sizes
//! and small-window `objdump -dr -M intel` cross-checked; builtin lifter output
//! was NOT used for control flow due to unlinked `e8 00 00 00 00` relocs):
//! - `_nv000076rm` at `0x3b4570` (310 B): `native_function_address_show`
//!   `ev_ecd497ce3353792c2ac474affa1502f6c885a3ad8a9681733c4213f6a461330f`,
//!   full-body `native_bytes_show`
//!   `ev_a4ced0078e26ff800d0360ca3804bd2cc18e99ba484f345a626cc3524b2320bb`.
//!   `objdump` shows `cmp edi, 0xa06f` (`81 ff 6f a0 00 00`) at `0x3b4628` in the
//!   Kepler host-class property switch (`0x906f`/`0xa16f`/`0xa06f` neighbors).
//! - `_nv021754rm` at `0x86120` (731 B): `native_function_address_show`
//!   `ev_b9da707fc38755428d66ad91f430c89afe4412ed62616aa20ce31afaa931fd90`,
//!   full-body `native_bytes_show`
//!   `ev_10a2ead9151e5714cabb8bd428e92121f233d8e8e3563d534f3c4c100635166c`.
//!   `objdump` shows Kepler legacy timer offsets at `0x863b0`
//!   `lea rcx, [rax+0x9400]` and `0x863b7` `add rax, 0x9410`, matching
//!   `super::interface_dispatch::usermode_time_bar0_offsets` (`TIME_0`=`0x9400`,
//!   `TIME_1`=`0x9410`).
//! - `_nv022120rm` at `0x417e20` (46 B, RM BAR0 MMIO PDB word write to
//!   `0x100cb8`): `address_show`
//!   `ev_ec6e36f6e2ba6774d02f353bd8dc8666ec71821d1853624ed57622bf00b4da69`,
//!   `bytes_show` `ev_82820f57b8fcdb24d5cbf1060cbe96be43414c8d5f61705c5635a2c50c089194`.
//! - `_nv021829rm` at `0x417800` (255 B, RM BAR0 MMIO TLB trigger `0x100cbc` and
//!   `0x100c80` poll): `address_show`
//!   `ev_3181c4f5a87fe78af35f002baca0adab170406f7138723fcc28f6f8a7d8873de`,
//!   `bytes_show` `ev_d9f37b9644291155feb6ecd07ee011a3ffcad1859b447c0e1bf6aba56aadcde9`.
//!   The last two are the RM BAR0 MMIO TLB invalidate interface (also modeled in
//!   `crate::mmu::kepler_tlb`); they are a DIFFERENT interface from the UVM
//!   pushbuffer `MEM_OP_A`/`MEM_OP_B` methods in this file and are never mixed.
//!
//! ## `[S]` 470.256.02 open-source UVM reference (all line numbers 1-based)
//! Root: `kernel/nvidia-uvm/` in NVIDIA-Linux 470.256.02 (MIT license headers).
//! - `uvm_kepler_host.c` (SHA-256 `feffef8c459d337bd8861693a02a031cd2564578753e6d0bb3ed0014cd38d50d`):
//!   all 24 functions, extracted line ranges recorded in `kepler_host_vectors.rs`.
//!   10 functions carry `_unsupported` in their names (lines 187-247; the task
//!   prose mentioned 11, the source contains 10 — all 10 are modeled).
//! - `uvm_push_macros.h`: `HWVALUE` (39-45, masks field and runs `UVM_ASSERT_MSG`
//!   on width mismatch), `UVM_METHOD_COUNT_MAX` (111, `HWMASK(A06F, DMA,
//!   METHOD_COUNT)` = `0x1fff`), `UVM_METHOD` (113-117), `__NV_PUSH_0U` (124-132),
//!   `__NV_PUSH_1U/2U/4U` (134-166), `__NV_PUSH_NU_NONINC` (223-230, leaves data
//!   dwords untouched and advances `push->next` by `count + 1`),
//!   `NV_PUSH_NU_NONINC` (232-235). Header format is identical to
//!   `super::pushbuffer::{method_inc, method_noninc}` (`SEC_OP` `1<<29` inc or
//!   `3<<29` non-inc, `count` at `28:16`, `subch` at `15:13` = `0` for host,
//!   `address >> 2` at `11:0`), so this module reuses those functions directly.
//! - `uvm_hal_types.h`: `UVM_APERTURE_SYS` (`9`) and `UVM_APERTURE_VID` (`10`)
//!   enum values (45-55 region), `uvm_gpu_phys_address_t`, `uvm_membar_t`
//!   (`NONE=0, GPU=1, SYS=2`).
//! - `uvm_hal.c` `host_table` (145-184): row `.id = KEPLER_CHANNEL_GPFIFO_A`
//!   (`0xa06f`, `cla06f.h:33`) installs every Kepler host method including
//!   `.wait_for_idle = uvm_hal_kepler_host_wait_for_idle_a06f` (`SET_REFERENCE`
//!   method `0x50`, data `0`). Row `.id = KEPLER_CHANNEL_GPFIFO_B` (`0xa16f`,
//!   `cla16f.h:33`) has `.parent_id = KEPLER_CHANNEL_GPFIFO_A` and overrides only
//!   `.wait_for_idle = uvm_hal_kepler_host_wait_for_idle_a16f`, which pushes
//!   `NVA16F_WFI` (`0x78`) data `0`.
//! - `cla06f.h`: `NOP` `0x08` (39), `SEMAPHOREA..D` `0x10/0x14/0x18/0x1c` (41-61),
//!   `NON_STALL_INTERRUPT` `0x20` (62), `MEM_OP_A` `0x28` (64-70),
//!   `MEM_OP_B` `0x2c` (71-86), `SET_REFERENCE` `0x50` (87), `GP_ENTRY*` (91-103).
//! - `cla16f.h`: `WFI` `0x78` (35).
//!
//! ## Side-effect classification (from C source, not assumptions)
//! - Pure pushbuffer (`u32` words into caller slice, `depth`/`membar` unused on
//!   Kepler TLB all/va): `wait_for_idle_a06f`, `wait_for_idle_a16f`, `membar_sys`,
//!   `tlb_invalidate_all`, `tlb_invalidate_va` (redirects via `host_hal` vtable
//!   to `tlb_invalidate_all` at C line 77), `tlb_invalidate_test` (pure push, no
//!   register read!), `noop`, `interrupt`, `semaphore_release`,
//!   `semaphore_acquire`, `init_noop` (0 words).
//! - Pure value / single register write: `set_gpfifo_entry` computes one `u64`
//!   GPFIFO entry returned to caller; `write_gpu_put` performs one 32-bit
//!   `RegisterIo::write32` to the caller-supplied `gpPut` register offset (in 470
//!   `channel_info.gpPut` is a volatile BAR1 doorbell pointer, not push words).
//! - MMIO timer poll via `RegisterIo`: `get_time` reads `TIME_1` (`0x9410`),
//!   `TIME_0` (`0x9400`), `TIME_1` (`0x9410`) until both `TIME_1` reads agree.
//! - Unsupported: the 10 `_unsupported` C functions return `void` and only run
//!   `UVM_ASSERT_MSG(false, ...)`. Rust never panics and never reports fake
//!   success: they return `Err(crate::uvm::status::NOT_SUPPORTED)` (`0x56`) with
//!   0 push words / 0 MMIO. In vectors `asserted == true` and C `void` return is
//!   paired with Rust `Err(NOT_SUPPORTED)`.
//!
//! ## Assertion-to-`Result` contract
//! 470 `UVM_ASSERT_MSG` is non-fatal in debug builds and a no-op in release
//! builds (`uvm_common.h:150-172`). Where C only asserts a caller precondition
//! (aperture VID/SYS, 4 KiB PDB alignment and 28-bit page-frame field width,
//! 4-byte GPU VA/length alignment, 8-bit `OFFSET_UPPER`/`GET_HI` and 21-bit
//! `LENGTH` field widths, `noop` byte size divisible by 4), this Rust model
//! returns `Err(status::INVALID_ARGUMENT)` *before* writing anything. Tests on
//! those vectors verify `vector.asserted == true` and the exact Rust `Err`.
//!
//! ## Differential verification (`[O]` offline only, not executed on silicon)
//! Vectors in `kepler_host_vectors.rs` are produced by
//! `tools/generate_kepler_host_push_oracle.py`, which extracts all 24 C function
//! bodies verbatim, compiles them with `/usr/bin/gcc` and runs them in a temp
//! dir with non-aborting assert hooks and simulated MMIO. Tests run offline in
//! `cargo test` and never read `tmp/` or invoke gcc.

use nv_rs_abi::NvStatus;

use super::pushbuffer::{method_inc, method_noninc, SUBCH_HOST};
use super::status;
use crate::gpu::registers::RegisterIo;
use crate::mmu::Aperture;

/// Method offsets of Kepler host class `A06F` (`cla06f.h:39-87`).
pub const A06F_NOP: u32 = 0x08;
pub const A06F_SEMAPHORE_A: u32 = 0x10;
pub const A06F_NON_STALL_INTERRUPT: u32 = 0x20;
pub const A06F_MEM_OP_A: u32 = 0x28;
pub const A06F_SET_REFERENCE: u32 = 0x50;
/// `NVA16F_WFI` of Kepler host class `A16F` (`cla16f.h:35`).
pub const A16F_WFI: u32 = 0x78;

/// Kepler BAR0 legacy timer register offsets (RM `_nv021754rm` `0x863b0/0x863b7`).
pub const TIME0_BAR0_OFFSET: u32 = 0x9400;
pub const TIME1_BAR0_OFFSET: u32 = 0x9410;

/// `UVM_METHOD_COUNT_MAX` (`0x1fff`) + 1: max dwords spanned by one non-inc NOP.
const NOP_CHUNK_DWORDS: u32 = 0x2000;
/// Physical address + aperture (`uvm_gpu_phys_address_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPhysAddress {
    pub address: u64,
    pub aperture: Aperture,
}

/// Memory-barrier selector of `uvm_membar_t` (unused by Kepler TLB invalidates,
/// which only emit `MEM_OP_A`/`MEM_OP_B` and never insert a `MEMBAR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Membar {
    None,
    Gpu,
    Sys,
}

/// `DRF_NUM` field encoding without assertions (`(value & mask) << shift`).
const fn hw_num(value: u32, shift: u32, mask: u32) -> u32 {
    (value & mask) << shift
}

/// Writes one word via `get_mut` so production code has no panic path on OOB.
fn put(out: &mut [u32], index: usize, word: u32) -> Result<(), NvStatus> {
    match out.get_mut(index) {
        Some(slot) => {
            *slot = word;
            Ok(())
        }
        None => Err(status::BUFFER_TOO_SMALL),
    }
}

/// Emits `NV_PUSH_1U` (one `method_inc` header + one data word = 2 dwords).
fn push_one_u(out: &mut [u32], method: u32, data: u32) -> Result<usize, NvStatus> {
    if out.len() < 2 {
        return Err(status::BUFFER_TOO_SMALL);
    }
    put(out, 0, method_inc(SUBCH_HOST, method, 1))?;
    put(out, 1, data)?;
    Ok(2)
}

/// `uvm_hal_kepler_host_wait_for_idle_a06f` (`uvm_kepler_host.c:32-35`):
/// `NV_PUSH_1U(A06F, SET_REFERENCE, 0)` (`0x50`, method data 0).
pub fn wait_for_idle_a06f(out: &mut [u32]) -> Result<usize, NvStatus> {
    push_one_u(out, A06F_SET_REFERENCE, 0)
}

/// `uvm_hal_kepler_host_wait_for_idle_a16f` (`uvm_kepler_host.c:37-40`):
/// `NV_PUSH_1U(A16F, WFI, 0)` (`0x78`, method data 0). Used by the
/// `KEPLER_CHANNEL_GPFIFO_B` (`0xa16f`) host vtable row (`uvm_hal.c:179-183`).
pub fn wait_for_idle_a16f(out: &mut [u32]) -> Result<usize, NvStatus> {
    push_one_u(out, A16F_WFI, 0)
}

/// `uvm_hal_kepler_host_membar_sys` (`uvm_kepler_host.c:42-46`):
/// `MEM_OP_B` `OPERATION = SYSMEMBAR_FLUSH` (`5` at `31:27` -> `0x2800_0000`).
/// Also installed for `membar_gpu` on Kepler (`uvm_hal.c:153-154`).
pub fn membar_sys(out: &mut [u32]) -> Result<usize, NvStatus> {
    const SYSMEMBAR_FLUSH: u32 = hw_num(5, 27, 0x1f);
    push_one_u(out, A06F_MEM_OP_B, SYSMEMBAR_FLUSH)
}

/// `A06F_MEM_OP_B` method offset (`0x2c`, `cla06f.h:71`).
const A06F_MEM_OP_B: u32 = 0x2c;

/// `TLB_INVALIDATE_ADDR` field (`29:2`): 28-bit page-frame mask/shift.
const TLB_ADDR_MASK: u32 = 0x0fff_ffff;
const TLB_ADDR_SHIFT: u32 = 2;
/// `TLB_INVALIDATE_TARGET` (`31:30`): `VID_MEM` = 0, `SYS_MEM_COHERENT` = 2.
const TLB_TARGET_VID_MEM: u32 = hw_num(0, 30, 0x3);
const TLB_TARGET_SYS_COHERENT: u32 = hw_num(2, 30, 0x3);
/// `MEM_OP_B` for TLB invalidate with `PDB_ONE` (`0:0` = 0); GPC bit filled per call.
const TLB_MEM_OP_B_BASE: u32 = hw_num(9, 27, 0x1f);
/// `MMU_TLB_INVALIDATE_GPC` (`1:1`): `ENABLE` = 0, `DISABLE` = 1 (`1 << 1`).
const TLB_GPC_ENABLE: u32 = hw_num(0, 1, 0x1);
const TLB_GPC_DISABLE: u32 = hw_num(1, 1, 0x1);

/// Validates the PDB preconditions shared by `tlb_invalidate_all` and
/// `tlb_invalidate_test` and returns the `MEM_OP_A` word (`target | addr`).
///
/// Kepler supports only `UVM_APERTURE_VID` (`Aperture::Video`) and
/// `UVM_APERTURE_SYS` (`Aperture::SystemCoherent`); `pdb.address` must be 4 KiB
/// aligned and `(address >> 12)` must fit the 28-bit `TLB_INVALIDATE_ADDR` field
/// (i.e. address below `2^40`).
fn tlb_target_word(pdb: GpuPhysAddress) -> Result<u32, NvStatus> {
    let target = match pdb.aperture {
        Aperture::Video => TLB_TARGET_VID_MEM,
        Aperture::SystemCoherent => TLB_TARGET_SYS_COHERENT,
        Aperture::SystemNonCoherent | Aperture::Peer(_) => {
            return Err(status::INVALID_ARGUMENT);
        }
    };
    if pdb.address & 0xfff != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let frame = pdb.address >> 12;
    if frame > TLB_ADDR_MASK as u64 {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(target | hw_num(frame as u32, TLB_ADDR_SHIFT, TLB_ADDR_MASK))
}

/// Emits `NV_PUSH_2U(A06F, MEM_OP_A, target_pdb, MEM_OP_B, b_word)` = 3 dwords
/// (one header with `count = 2` plus two contiguous method data words).
fn push_tlb_packet(out: &mut [u32], target_pdb: u32, gpc_word: u32) -> Result<usize, NvStatus> {
    if out.len() < 3 {
        return Err(status::BUFFER_TOO_SMALL);
    }
    put(out, 0, method_inc(SUBCH_HOST, A06F_MEM_OP_A, 2))?;
    put(out, 1, target_pdb)?;
    put(out, 2, TLB_MEM_OP_B_BASE | gpc_word)?;
    Ok(3)
}

/// `uvm_hal_kepler_host_tlb_invalidate_all` (`uvm_kepler_host.c:48-72`).
/// Kepler ignores `depth` (Pascal+ feature) and `membar` (`(void)depth`, `(void)membar`).
pub fn tlb_invalidate_all(
    out: &mut [u32],
    pdb: GpuPhysAddress,
    _depth: u32,
    _membar: Membar,
) -> Result<usize, NvStatus> {
    let target_pdb = tlb_target_word(pdb)?;
    push_tlb_packet(out, target_pdb, TLB_GPC_ENABLE)
}

/// `uvm_hal_kepler_host_tlb_invalidate_va` (`uvm_kepler_host.c:74-78`).
/// Kepler has no per-VA invalidate: C calls `host_hal->tlb_invalidate_all`
/// through the vtable (`uvm_hal.c:161` points that slot to
/// `uvm_hal_kepler_host_tlb_invalidate_all`), ignoring `base`, `size`, `page_size`.
pub fn tlb_invalidate_va(
    out: &mut [u32],
    pdb: GpuPhysAddress,
    depth: u32,
    _base: u64,
    _size: u64,
    _page_size: u32,
    membar: Membar,
) -> Result<usize, NvStatus> {
    tlb_invalidate_all(out, pdb, depth, membar)
}

/// `uvm_hal_kepler_host_tlb_invalidate_test` (`uvm_kepler_host.c:80-107`).
/// Pure pushbuffer method (`disable_gpc_invalidate` toggles GPC `ENABLE`/`DISABLE`);
/// no register reads occur in the C body.
pub fn tlb_invalidate_test(
    out: &mut [u32],
    pdb: GpuPhysAddress,
    disable_gpc_invalidate: bool,
) -> Result<usize, NvStatus> {
    let target_pdb = tlb_target_word(pdb)?;
    let gpc = if disable_gpc_invalidate {
        TLB_GPC_DISABLE
    } else {
        TLB_GPC_ENABLE
    };
    push_tlb_packet(out, target_pdb, gpc)
}

/// `uvm_hal_kepler_host_noop` (`uvm_kepler_host.c:109-129`).
///
/// Pads `size_bytes` of push space with non-incrementing `NOP` (`0x08`) packets.
/// Returns the dword span (`size_bytes / 4`); each packet writes one header and
/// skips its `count` data slots in `out` without touching them, exactly like
/// `__NV_PUSH_NU_NONINC` (`uvm_push_macros.h:223-230`). Each chunk covers up to
/// `UVM_METHOD_COUNT_MAX + 1` (`8192`) dwords.
pub fn noop(out: &mut [u32], size_bytes: u32) -> Result<usize, NvStatus> {
    if !size_bytes.is_multiple_of(4) {
        return Err(status::INVALID_ARGUMENT);
    }
    let span = size_bytes / 4;
    if (out.len() as u64) < (span as u64) {
        return Err(status::BUFFER_TOO_SMALL);
    }
    let mut remaining = span;
    let mut pos: usize = 0;
    while remaining > 0 {
        let this_chunk = if remaining > NOP_CHUNK_DWORDS {
            NOP_CHUNK_DWORDS
        } else {
            remaining
        };
        put(
            out,
            pos,
            method_noninc(SUBCH_HOST, A06F_NOP, this_chunk - 1),
        )?;
        pos += this_chunk as usize;
        remaining -= this_chunk;
    }
    Ok(span as usize)
}

/// `uvm_hal_kepler_host_interrupt` (`uvm_kepler_host.c:131-134`):
/// `NV_PUSH_1U(A06F, NON_STALL_INTERRUPT, 0)`.
pub fn interrupt(out: &mut [u32]) -> Result<usize, NvStatus> {
    push_one_u(out, A06F_NON_STALL_INTERRUPT, 0)
}

/// `SEMAPHOREA` `OFFSET_UPPER` field mask (`7:0`).
const SEM_OFFSET_UPPER_MASK: u32 = 0xff;

/// `SEMAPHORED` for release: `OPERATION_RELEASE` (2 at `3:0`), `RELEASE_WFI_DIS`
/// (1 at `20:20`), `RELEASE_SIZE_4BYTE` (1 at `24:24`) -> `0x0110_0002`.
const SEM_D_RELEASE: u32 = hw_num(2, 0, 0xf) | hw_num(1, 20, 1) | hw_num(1, 24, 1);
/// `SEMAPHORED` for acquire: `ACQUIRE_SWITCH_ENABLED` (1 at `12:12`),
/// `OPERATION_ACQ_GEQ` (4 at `3:0`) -> `0x0000_1004`.
const SEM_D_ACQUIRE: u32 = hw_num(1, 12, 1) | hw_num(4, 0, 0xf);

/// Shared `NV_PUSH_4U` body for `semaphore_release` and `semaphore_acquire`
/// (`SEMAPHOREA..D` = `0x10..0x1c` are 4 contiguous dwords -> 5 push words).
fn push_semaphore(
    out: &mut [u32],
    gpu_va: u64,
    payload: u32,
    sem_d: u32,
) -> Result<usize, NvStatus> {
    // C: UVM_ASSERT(!(NvOffset_LO32(gpu_va) & ~HWSHIFTMASK(A06F, SEMAPHOREB, OFFSET_LOWER)))
    // and HWVALUE(A06F, SEMAPHOREA, OFFSET_UPPER, NvOffset_HI32(gpu_va)) width check.
    if gpu_va & 0x3 != 0 || (gpu_va >> 32) > (SEM_OFFSET_UPPER_MASK as u64) {
        return Err(status::INVALID_ARGUMENT);
    }
    if out.len() < 5 {
        return Err(status::BUFFER_TOO_SMALL);
    }
    let lo_field = (gpu_va as u32) & 0xffff_fffc;
    put(out, 0, method_inc(SUBCH_HOST, A06F_SEMAPHORE_A, 4))?;
    put(
        out,
        1,
        hw_num((gpu_va >> 32) as u32, 0, SEM_OFFSET_UPPER_MASK),
    )?;
    put(out, 2, lo_field)?;
    put(out, 3, payload)?;
    put(out, 4, sem_d)?;
    Ok(5)
}

/// `uvm_hal_kepler_host_semaphore_release` (`uvm_kepler_host.c:136-147`).
pub fn semaphore_release(out: &mut [u32], gpu_va: u64, payload: u32) -> Result<usize, NvStatus> {
    push_semaphore(out, gpu_va, payload, SEM_D_RELEASE)
}

/// `uvm_hal_kepler_host_semaphore_acquire` (`uvm_kepler_host.c:149-160`).
pub fn semaphore_acquire(out: &mut [u32], gpu_va: u64, payload: u32) -> Result<usize, NvStatus> {
    push_semaphore(out, gpu_va, payload, SEM_D_ACQUIRE)
}

/// `uvm_hal_kepler_host_set_gpfifo_entry` (`uvm_kepler_host.c:162-176`).
///
/// Computes the 8-byte GPFIFO entry C stores to `*fifo_entry` (kept as a pure
/// return value so callers own the destination slot). `GP_ENTRY0.GET` is `31:2`,
/// `GP_ENTRY1.GET_HI` `7:0`, `PRIV.KERNEL` `1` at `8:8`, `LENGTH` `30:10`.
pub fn set_gpfifo_entry(pushbuffer_va: u64, pushbuffer_length: u32) -> Result<u64, NvStatus> {
    if !pushbuffer_va.is_multiple_of(4) || !pushbuffer_length.is_multiple_of(4) {
        return Err(status::INVALID_ARGUMENT);
    }
    let get_hi = (pushbuffer_va >> 32) as u32;
    let len_words = pushbuffer_length >> 2;
    if (pushbuffer_va >> 32) > u64::from(SEM_OFFSET_UPPER_MASK) || len_words > 0x1f_ffff {
        return Err(status::INVALID_ARGUMENT);
    }
    let low = hw_num(pushbuffer_va as u32, 0, 0xffff_fffc);
    let high = hw_num(get_hi, 0, SEM_OFFSET_UPPER_MASK)
        | hw_num(len_words, 10, 0x1f_ffff)
        | hw_num(1, 8, 1); // NVA06F_GP_ENTRY1_PRIV_KERNEL = 1 at 8:8
    Ok(((high as u64) << 32) | u64::from(low))
}

/// `uvm_hal_kepler_host_write_gpu_put` (`uvm_kepler_host.c:178-181`).
///
/// C executes `UVM_GPU_WRITE_ONCE(*channel->channel_info.gpPut, gpu_put)` — one
/// 32-bit register write and no pushbuffer words. `channel_info.gpPut` points to
/// the channel's mapped PUT doorbell register; the caller passes that register's
/// offset in its `RegisterIo` address space. Errors from `io` are propagated.
pub fn write_gpu_put(
    io: &mut impl RegisterIo,
    gp_put_offset: u32,
    gpu_put: u32,
) -> Result<(), NvStatus> {
    io.write32(gp_put_offset, gpu_put)
}

/// `uvm_hal_kepler_host_init_noop` (`uvm_kepler_host.c:183-185`): empty C body,
/// writes 0 words, touches no MMIO, returns `Ok(0)` dwords.
pub fn init_noop(_out: &mut [u32]) -> Result<usize, NvStatus> {
    Ok(0)
}

/// 470 `uvm_kepler_host_replay_faults_unsupported` (`uvm_kepler_host.c:187-190`):
/// `void` + `UVM_ASSERT_MSG(false, ...)`. Returns `Err(NOT_SUPPORTED)` (never panics).
pub fn replay_faults_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_cancel_faults_global_unsupported` (`uvm_kepler_host.c:192-195`).
pub fn cancel_faults_global_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_cancel_faults_targeted_unsupported` (`uvm_kepler_host.c:197-203`).
pub fn cancel_faults_targeted_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_cancel_faults_va_unsupported` (`uvm_kepler_host.c:205-211`).
pub fn cancel_faults_va_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_host_clear_faulted_channel_sw_method_unsupported` (`:213-218`).
pub fn clear_faulted_channel_sw_method_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_host_clear_faulted_channel_method_unsupported` (`:220-225`).
pub fn clear_faulted_channel_method_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_host_clear_faulted_channel_register_unsupported` (`:227-231`).
pub fn clear_faulted_channel_register_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_access_counter_clear_all_unsupported` (`:233-236`).
pub fn access_counter_clear_all_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_access_counter_clear_type_unsupported` (`:238-241`).
pub fn access_counter_clear_type_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// 470 `uvm_hal_kepler_access_counter_clear_targeted_unsupported` (`:243-247`).
pub fn access_counter_clear_targeted_unsupported() -> Result<(), NvStatus> {
    Err(status::NOT_SUPPORTED)
}

/// `uvm_hal_kepler_get_time` (`uvm_kepler_host.c:249-268`).
///
/// Reads `TIME_1` then `TIME_0` then `TIME_1` until the two `TIME_1` reads match
/// (catches the 4-second high-word wrap-around), returning `TIME_1 << 32 + TIME_0`.
/// Uses Kepler BAR0 offsets `0x9410` / `0x9400`. This loop requires a backend
/// whose `RegisterIo::read32` performs ordered, non-speculative device reads in
/// call order (C interposes `rmb()` barriers between them): the exclusive
/// `&mut` borrow alone provides no CPU/device read barrier and `RegisterIo`
/// itself does not state an ordering guarantee. A future live backend must
/// supply volatile/ordered BAR0 reads before calling this. Read errors from
/// `io` are propagated immediately.
pub fn get_time(io: &mut impl RegisterIo) -> Result<u64, NvStatus> {
    loop {
        let time1_first = io.read32(TIME1_BAR0_OFFSET)?;
        let time0 = io.read32(TIME0_BAR0_OFFSET)?;
        let time1_second = io.read32(TIME1_BAR0_OFFSET)?;
        if time1_second == time1_first {
            return Ok(((time1_first as u64) << 32) + u64::from(time0));
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec;
    use std::vec::Vec;

    mod vectors {
        include!("kepler_host_vectors.rs");
    }

    struct MockIo<'a> {
        script: &'a [(u32, u32)],
        cursor: usize,
        log: Vec<(u8, u32, u32)>,
        fail_io: Option<NvStatus>,
    }

    impl<'a> MockIo<'a> {
        fn new(script: &'a [(u32, u32)]) -> Self {
            Self {
                script,
                cursor: 0,
                log: Vec::new(),
                fail_io: None,
            }
        }

        fn check_log(&self, expected: &[(u8, u32, u32)]) {
            assert_eq!(self.log.len(), expected.len(), "MMIO op count mismatch");
            for (i, (got, want)) in self.log.iter().zip(expected.iter()).enumerate() {
                assert_eq!(got, want, "MMIO op #{i} mismatch");
            }
        }
    }

    impl RegisterIo for MockIo<'_> {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if let Some(err) = self.fail_io {
                return Err(err);
            }
            let &(want_off, val) = self
                .script
                .get(self.cursor)
                .expect("get_time read more times than scripted");
            assert_eq!(offset, want_off, "unexpected read register offset");
            self.cursor += 1;
            self.log.push((0, offset, val));
            Ok(val)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if let Some(err) = self.fail_io {
                return Err(err);
            }
            self.log.push((1, offset, value));
            Ok(())
        }
    }

    fn rust_aperture(c_code: u32) -> Aperture {
        if c_code == vectors::C_AP_VID {
            Aperture::Video
        } else if c_code == vectors::C_AP_SYS {
            Aperture::SystemCoherent
        } else {
            Aperture::SystemNonCoherent
        }
    }

    fn rust_membar(code: u32) -> Membar {
        match code {
            0 => Membar::None,
            1 => Membar::Gpu,
            2 => Membar::Sys,
            _ => Membar::None,
        }
    }

    fn check_rle(out: &[u32], expected_word_count: usize, rle: &[(u32, u32)], label: &str) {
        let mut pos = 0usize;
        for &(word, repeats) in rle {
            for _ in 0..repeats {
                assert!(pos < out.len(), "RLE overrun in {label}");
                assert_eq!(out[pos], word, "word #{pos} mismatch in {label}");
                pos += 1;
            }
        }
        assert_eq!(pos, expected_word_count, "RLE total mismatch in {label}");
    }

    #[test]
    fn all_c_oracle_vectors_match_rust() {
        assert_eq!(vectors::VECTORS.len(), vectors::VECTOR_COUNT);
        assert_eq!(vectors::VECTOR_COUNT, 144);

        let mut seen = [0usize; vectors::FN_IDS_COUNT];
        for v in vectors::VECTORS {
            seen[v.fn_id as usize] += 1;

            if (13..=22).contains(&v.fn_id) {
                let r = match v.fn_id {
                    13 => replay_faults_unsupported(),
                    14 => cancel_faults_global_unsupported(),
                    15 => cancel_faults_targeted_unsupported(),
                    16 => cancel_faults_va_unsupported(),
                    17 => clear_faulted_channel_sw_method_unsupported(),
                    18 => clear_faulted_channel_method_unsupported(),
                    19 => clear_faulted_channel_register_unsupported(),
                    20 => access_counter_clear_all_unsupported(),
                    21 => access_counter_clear_type_unsupported(),
                    22 => access_counter_clear_targeted_unsupported(),
                    _ => unreachable!(),
                };
                assert_eq!(
                    r,
                    Err(status::NOT_SUPPORTED),
                    "unsupported fn_id {}",
                    v.fn_id
                );
                assert!(v.asserted, "C must assert on {}", v.label);
                assert_eq!(v.word_count, 0);
                assert!(v.mmio.is_empty());
                continue;
            }

            let pdb = GpuPhysAddress {
                address: v.address,
                aperture: rust_aperture(v.aperture),
            };

            match v.fn_id {
                10 => {
                    let got = set_gpfifo_entry(v.address, v.payload);
                    if v.asserted {
                        assert_eq!(got, Err(status::INVALID_ARGUMENT), "{}", v.label);
                    } else {
                        assert_eq!(got, Ok(v.fifo_out), "{}", v.label);
                    }
                    assert_eq!(v.word_count, 0);
                    assert!(v.mmio.is_empty());
                }
                11 => {
                    let mut io = MockIo::new(v.script);
                    let r = write_gpu_put(&mut io, v.offset, v.payload);
                    assert_eq!(r, Ok(()), "{}", v.label);
                    io.check_log(v.mmio);
                    assert_eq!(v.word_count, 0);
                }
                23 => {
                    let mut io = MockIo::new(v.script);
                    let got = get_time(&mut io);
                    assert_eq!(got, Ok(v.ret_u64), "{}", v.label);
                    assert_eq!(io.cursor, v.script.len(), "script fully consumed");
                    io.check_log(v.mmio);
                    assert_eq!(v.word_count, 0);
                }
                _ => {
                    let buf_len = (v.word_count as usize).max(16);
                    let mut buf = vec![v.initial_word; buf_len];
                    let res = match v.fn_id {
                        0 => wait_for_idle_a06f(&mut buf),
                        1 => wait_for_idle_a16f(&mut buf),
                        2 => membar_sys(&mut buf),
                        3 => tlb_invalidate_all(&mut buf, pdb, v.depth, rust_membar(v.membar)),
                        4 => tlb_invalidate_va(
                            &mut buf,
                            pdb,
                            v.depth,
                            v.base,
                            v.size,
                            v.page_size,
                            rust_membar(v.membar),
                        ),
                        5 => tlb_invalidate_test(&mut buf, pdb, v.disable_gpc != 0),
                        6 => noop(&mut buf, v.size_bytes),
                        7 => interrupt(&mut buf),
                        8 => semaphore_release(&mut buf, v.address, v.payload),
                        9 => semaphore_acquire(&mut buf, v.address, v.payload),
                        12 => init_noop(&mut buf),
                        other => panic!("unexpected fn_id {other}"),
                    };
                    if v.asserted {
                        assert_eq!(res, Err(status::INVALID_ARGUMENT), "{}", v.label);
                        for (i, &word) in buf.iter().enumerate() {
                            assert_eq!(
                                word, v.initial_word,
                                "word {i} touched on Err in {}",
                                v.label
                            );
                        }
                    } else {
                        let n = res.unwrap_or_else(|e| panic!("{} failed: {e:?}", v.label));
                        assert_eq!(n as u32, v.word_count, "length mismatch in {}", v.label);
                        check_rle(&buf[..n], v.word_count as usize, v.words_rle, v.label);
                        for &word in &buf[n..] {
                            assert_eq!(word, v.initial_word, "wrote past end in {}", v.label);
                        }
                    }
                    assert!(
                        v.mmio.is_empty(),
                        "unexpected MMIO in push case {}",
                        v.label
                    );
                }
            }
        }

        for (fn_id, count) in seen.iter().enumerate() {
            assert!(*count > 0, "fn_id {fn_id} has no oracle vectors");
        }
    }

    #[test]
    fn c_enum_and_offset_constants_match_source() {
        // Values read back from the compiled C enums / macros.
        assert_eq!(vectors::C_AP_PEER0, 0);
        assert_eq!(vectors::C_AP_SYS, 9);
        assert_eq!(vectors::C_AP_VID, 10);
        assert_eq!(vectors::C_AP_DEFAULT, 11);
        assert_eq!(vectors::C_METHOD_COUNT_MAX, 0x1fff);
        assert_eq!(vectors::C_TIME0_OFFSET, TIME0_BAR0_OFFSET);
        assert_eq!(vectors::C_TIME1_OFFSET, TIME1_BAR0_OFFSET);
        assert_eq!(NOP_CHUNK_DWORDS - 1, vectors::C_METHOD_COUNT_MAX);
    }

    #[test]
    fn hand_computed_sanity_encodings() {
        let mut out = [0u32; 8];
        assert_eq!(wait_for_idle_a06f(&mut out).unwrap(), 2);
        assert_eq!(out[0], (1u32 << 29) | (1 << 16) | (0x50 >> 2));
        assert_eq!(out[0], 0x2001_0014);
        assert_eq!(out[1], 0);

        assert_eq!(wait_for_idle_a16f(&mut out).unwrap(), 2);
        assert_eq!(out[0], 0x2001_001e);

        assert_eq!(membar_sys(&mut out).unwrap(), 2);
        assert_eq!(out, [0x2001_000b, 0x2800_0000, 0, 0, 0, 0, 0, 0]);

        assert_eq!(interrupt(&mut out).unwrap(), 2);
        assert_eq!(out[..2], [0x2001_0008, 0]);

        let vid_pdb = GpuPhysAddress {
            address: 0x1234_5000,
            aperture: Aperture::Video,
        };
        assert_eq!(
            tlb_invalidate_all(&mut out, vid_pdb, 0, Membar::None).unwrap(),
            3
        );
        assert_eq!(out[..3], [0x2002_000a, 0x48d14, 0x4800_0000]);

        let sys_pdb = GpuPhysAddress {
            aperture: Aperture::SystemCoherent,
            ..vid_pdb
        };
        assert_eq!(tlb_invalidate_test(&mut out, sys_pdb, true).unwrap(), 3);
        assert_eq!(out[..3], [0x2002_000a, 0x8004_8d14, 0x4800_0002]);

        assert_eq!(
            semaphore_release(&mut out, 0x1_2345_6000, 0x1234_5678).unwrap(),
            5
        );
        assert_eq!(
            out[..5],
            [0x2004_0004, 1, 0x2345_6000, 0x1234_5678, 0x0110_0002]
        );
        assert_eq!(
            semaphore_acquire(&mut out, 0x1_2345_6000, 0x1234_5678).unwrap(),
            5
        );
        assert_eq!(out[4], 0x0000_1004);

        // GPFIFO: GET=0x1000, GET_HI=1, LENGTH=0x400 words at bit 10, PRIV=1<<8.
        assert_eq!(
            set_gpfifo_entry(0x1_0000_1000, 0x1000),
            Ok(0x0010_0101_0000_1000)
        );

        // noop(4) spans 1 dword: non-inc header with count=0 at NOP 0x08.
        let mut nop_buf = [0xdead_beefu32; 4];
        assert_eq!(noop(&mut nop_buf, 4).unwrap(), 1);
        assert_eq!(nop_buf[0], (3u32 << 29) | (0x08 >> 2));
        assert_eq!(nop_buf[1], 0xdead_beef);
        assert_eq!(noop(&mut [], 0).unwrap(), 0);
    }

    #[test]
    fn insufficient_capacity_is_atomic_and_error_codes_exact() {
        let mut buf = [0xaaaa_5555u32; 8];
        assert_eq!(
            wait_for_idle_a06f(&mut buf[..1]),
            Err(status::BUFFER_TOO_SMALL)
        );
        assert_eq!(
            tlb_invalidate_all(
                &mut buf[..2],
                GpuPhysAddress {
                    address: 0x1000,
                    aperture: Aperture::Video
                },
                0,
                Membar::None
            ),
            Err(status::BUFFER_TOO_SMALL)
        );
        assert_eq!(
            semaphore_release(&mut buf[..4], 0x1000, 1),
            Err(status::BUFFER_TOO_SMALL)
        );
        assert_eq!(noop(&mut buf[..3], 16), Err(status::BUFFER_TOO_SMALL));
        for w in &buf {
            assert_eq!(*w, 0xaaaa_5555);
        }

        assert_eq!(status::NOT_SUPPORTED, NvStatus(0x56));
        assert_eq!(status::INVALID_ARGUMENT, NvStatus(0x1f));
        assert_eq!(status::BUFFER_TOO_SMALL, NvStatus(0x02));
    }

    #[test]
    fn invalid_preconditions_return_err_without_panicking() {
        let mut buf = [0u32; 8];
        let bad_ap = GpuPhysAddress {
            address: 0x1000,
            aperture: Aperture::Peer(0),
        };
        assert_eq!(
            tlb_invalidate_all(&mut buf, bad_ap, 0, Membar::None),
            Err(status::INVALID_ARGUMENT)
        );
        let bad_align = GpuPhysAddress {
            address: 0x1002,
            aperture: Aperture::Video,
        };
        assert_eq!(
            tlb_invalidate_test(&mut buf, bad_align, false),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            semaphore_acquire(&mut buf, 0x3, 0),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            semaphore_acquire(&mut buf, 1u64 << 40, 0),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            set_gpfifo_entry(0x1000, 0x800000),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(noop(&mut buf, 6), Err(status::INVALID_ARGUMENT));
    }

    #[test]
    fn register_io_errors_propagate() {
        let err = NvStatus(0x1234);
        let mut read_io = MockIo::new(&[]);
        read_io.fail_io = Some(err);
        assert_eq!(get_time(&mut read_io), Err(err));

        let mut write_io = MockIo::new(&[]);
        write_io.fail_io = Some(err);
        assert_eq!(write_gpu_put(&mut write_io, 0x400, 0xabcd), Err(err));
    }
}
