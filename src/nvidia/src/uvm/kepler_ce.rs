//! Kepler copy-engine pushbuffer methods from NVIDIA 470.256.02
//! `kernel/nvidia-uvm/uvm_kepler_ce.c` (`KEPLER_DMA_COPY_A` = `0xa0b5`, `cla0b5.h:33`).
//!
//! Pure offline model: no MMIO, no live channel submission, no runtime caller yet,
//! so `-EOPNOTSUPP` is not relaxed and no `/dev/nvidia*` node is touched. All
//! push-emitting methods share one convention: they write contiguous 32-bit
//! command dwords into a caller-supplied `&mut [u32]` and return
//! `Ok((words_written, c_return_u32))` (`c_return_u32` is `0` for C `void`
//! functions, `launch_dma_src_dst_type` for `phys_mode`). `plc_mode()` has no push
//! side effect in 470 and returns `u32` directly. On `Err(InvalidArgument)` or
//! `Err(Unsupported)` all argument preflights run before any write, so `out` and
//! `flags` are untouched. On `Err(Capacity)` a bounded cursor never writes out of
//! bounds or panics, and flag consumption is committed only on `Ok`, so caller
//! `flags` are also unchanged and a retry with a larger slice emits identical
//! launch words.
//! No heap, no large stack arrays, no floating point, stack frame far below 1 KiB.
//!
//! ## `[A]` Static RM binary cross-check (Craft Anything MCP, target `t_f1a669292097`)
//! Binary: `tmp/470extract/kernel/nvidia/nv-kernel.o_binary`,
//! SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`
//! (opened via `core_target_open`; `.text` `sh_addr=0`, `sh_offset=0x40` per
//! `LC_ALL=C readelf -SW`, so `file_offset = st_value + 0x40`).
//! Two RM functions that explicitly dispatch on Kepler copy class `0xa0b5`
//! (41141; also listed under `external_class_ids` in
//! `analysis/closed-driver-470/evidence/Kepler470RmControlCatalogue.json`):
//! - `_nv020953rm`: `st_value = 0x85de0`, `size = 826` (`readelf -sW`).
//!   MCP `native_function_address_show` -> `0x85de0`:
//!   `ev_d179babae7e4258fa027588fc6256479661a63c97dac16de679f998528c9b48e`.
//!   MCP `native_bytes_show(0x85de0, 826)` (coverage `complete`, 826 B, file offset
//!   `548384`): `ev_29b2c78a21fe8451e0c657849eed49f98e823963fd88e35d2ff15e3b5164c6c2`.
//!   MCP `native_bytes_show(0x85f20, 32)`:
//!   `ev_cb826b58fc04d9aa678ec2ebe72fb9930586b872c51257ba7e97c7929c41f4a9`, verified
//!   byte-for-byte equal to file bytes at offset `548704` (`0x85f20 + 0x40`).
//!   Small-window `LC_ALL=C objdump -dr -M intel --start-address=0x85f20
//!   --stop-address=0x85f60` shows class-switch compares (with `R_X86_64` relocs;
//!   builtin lifter NOT used for control flow due to unlinked `e8 00 00 00 00`
//!   call placeholders): `0x85f36: 3d b5 a0 00 00  cmp eax,0xa0b5` (branch arm
//!   shared with `0xc1b5`/`0xb0b5`/`0xc0b5`, the copy-class family).
//! - `_nv014220rm`: `st_value = 0xe84b0`, `size = 607` (`readelf -sW`).
//!   MCP `native_function_address_show` -> `0xe84b0`:
//!   `ev_9f1801f51a38f74829edce8d757678d33b6c70d7cbbd19cd86a766f78f873ea2`.
//!   MCP `native_bytes_show(0xe84b0, 607)` (coverage `complete`, 607 B, file offset
//!   `951536`): `ev_6b3165328b47d2bc88263656fe0bea56708acf2719e6714cd94aa21f5738b6f0`,
//!   full 607-byte hex verified equal to file bytes `b[951536:952143]`.
//!   `objdump` small window `0xe8500..0xe8560` shows `0xe8528: 81 fb b5 a0 00 00
//!   cmp ebx,0xa0b5` matching copy-class ladder entries `0xc3b5..0xc8b5`.
//!
//! RM binary cross-check confirms `0xa0b5` as the Kepler copy class family ID;
//! the UVM method stream itself is `[S]` source-defined (470 `nvidia-uvm` open C).
//!
//! ## `[S]` 470.256.02 authoritative sources (1-based line numbers)
//! - `kernel/nvidia-uvm/uvm_kepler_ce.c` (SHA-256 `d64d893b265379fbd07a97200903c4675e51452e53b6b71ce535568d1d47816a`):
//!   19 function bodies in exact source order (`fn_id` 0..18 in vectors):
//!   `init` 29-37, `offset_out` 39-43, `offset_in_out` 45-51,
//!   `kepler_membar_before_semaphore` (static) 55-77, `semaphore_release` 79-98,
//!   `semaphore_reduction_inc` 100-126, `semaphore_timestamp` 128-147,
//!   `kepler_membar_after_transfer` (static) 149-166, `ce_aperture` (static)
//!   168-183, `phys_mode` 185-212, `plc_mode` 214-217, `memcopy` 219-263,
//!   `memcopy_v_to_v` 265-269, `memset_push_phys_mode` (static) 271-278,
//!   `memset_common` (static) 280-323, `memset_1` 325-334, `memset_4` 336-349,
//!   `memset_8` 351-366, `memset_v_4` 368-371. (The task prose listed 18 and
//!   omitted static `kepler_membar_before_semaphore`, which is also modeled.)
//!   Note `init` does NOT bind vtables: it pushes `NV_PUSH_1U(A06F, SET_OBJECT,
//!   gpu->parent->rm_info.ceClass)` (`A06F_SET_OBJECT` method `0x00` on subchannel
//!   0; caller passes `rm_info.ceClass`). All transfer loops are do-while
//!   (`size == 0` still emits one zero-length transfer launch and consumes
//!   `UVM_PUSH_FLAG_CE_NEXT_PIPELINED` on that first operation).
//! - `cla0b5.h` (class `KEPLER_DMA_COPY_A = 0xa0b5`): `SET_SEMAPHORE_A` `0x240`,
//!   `SET_SEMAPHORE_B` `0x244`, `SET_SEMAPHORE_PAYLOAD` `0x248` (37-41);
//!   `SET_SRC_PHYS_MODE` `0x260` / `SET_DST_PHYS_MODE` `0x264` with `TARGET`
//!   `LOCAL_FB=0` / `COHERENT_SYSMEM=1` (42-49); `LAUNCH_DMA` `0x300` and bitfields
//!   (50-97: `DATA_TRANSFER_TYPE` 1:0 NONE=0/PIPELINED=1/NON_PIPELINED=2,
//!   `FLUSH_ENABLE` 2:2, `SEMAPHORE_TYPE` 4:3 ONE_WORD=1/FOUR_WORD=2,
//!   `SRC/DST_MEMORY_LAYOUT` PITCH=1 at 7:7/8:8, `REMAP_ENABLE` 10:10,
//!   `SRC_TYPE` 12:12 / `DST_TYPE` 13:13 PHYSICAL=1 VIRTUAL=0, `SEMAPHORE_REDUCTION`
//!   INC=6 at 17:14, `SIGN` UNSIGNED=1 at 18:18, `ENABLE` 19:19);
//!   `OFFSET_IN_UPPER/LOWER` `0x400/0x404` (`UPPER` 7:0 — 8-bit field width checked
//!   by `HWVALUE` assert!), `OFFSET_OUT_UPPER/LOWER` `0x408/0x40c` (98-105),
//!   `LINE_LENGTH_IN` `0x418` (106); `SET_REMAP_CONST_A` `0x700`,
//!   `SET_REMAP_CONST_B` `0x704`, `SET_REMAP_COMPONENTS` `0x708` (108-157:
//!   `DST_X` `CONST_A=4`/`CONST_B=5`, `DST_Y` `CONST_B=5<<4`, `COMPONENT_SIZE`
//!   ONE=0/FOUR=3<<16, `NUM_DST_COMPONENTS` ONE=0/TWO=1<<24).
//! - `cla06f.h` (`SET_OBJECT` `0x00` line 38, `MEM_OP_B` `0x2c` `SYSMEMBAR_FLUSH`
//!   = `5<<27` lines 71-74, `SET_REFERENCE` `0x50` line 87, `DMA` header fields
//!   `METHOD_ADDRESS` 11:0 / `METHOD_SUBCHANNEL` 15:13 / `METHOD_COUNT` 28:16 /
//!   `SEC_OP` INC_METHOD=1 at 31:29 lines 106-110), `cla16f.h` (`WFI` `0x78`),
//!   `cla06fsubch.h:27` (`NVA06F_SUBCHANNEL_COPY_ENGINE` = 4).
//! - `uvm_push_macros.h`: `HWVALUE` (39-45, runs `UVM_ASSERT_MSG` on field-width
//!   mismatch and masks), `UVM_SUBCHANNEL_HOST=0` (80), `UVM_SUBCHANNEL_CE` (83),
//!   `UVM_SUBCHANNEL_A0B5` (87), `UVM_METHOD` (113-117), `__NV_PUSH_0U` (124-132),
//!   `NV_PUSH_1U..4U` (134-200: one header `method_inc(subch, first_addr, count)`
//!   plus `count` data words, contiguous `+4` methods checked by `BUILD_BUG_ON`).
//! - `uvm_push.h:44-97,280-294`: `uvm_push_flag_t` bit indices
//!   (`CE_NEXT_PIPELINED`=0, `CE_NEXT_MEMBAR_NONE`=1, `CE_NEXT_MEMBAR_GPU`=2),
//!   `flags` bitmap and `uvm_push_get_and_reset_flag` (test-and-clear).
//! - `uvm_kepler_host.c:32-46` and `uvm_hal.c:148-183`: host WFI pushes
//!   `SET_REFERENCE(0)` (host channel A06F) or `WFI(0)` (A16F); Kepler `membar_sys`
//!   AND `membar_gpu` both bind `uvm_hal_kepler_host_membar_sys` ("No MEMBAR GPU
//!   until Pascal", `uvm_hal.c:153-154`) which pushes `MEM_OP_B` `SYSMEMBAR_FLUSH`.
//!   Modeled via `host_a16f: bool` selecting A16F vs A06F host WFI. On Kepler host
//!   WFI/membar push their methods into the same push stream, and those words are
//!   recorded verbatim in the C vectors at their exact positions.
//! - `uvm_hal_types.h:41-55,94-115`: `UVM_APERTURE_SYS=9`, `UVM_APERTURE_VID=10`,
//!   `UVM_APERTURE_MAX=11`, `uvm_gpu_address_t` (`address`, `aperture`,
//!   `is_virtual`) and `uvm_gpu_address_virtual` (sets `aperture = UVM_APERTURE_MAX`,
//!   `is_virtual = true`). `uvm_gpu.h:1262-1265`: `uvm_gpu_is_gk110_plus` predicate.
//! - `uvm_hal.c:65-88` (`ce_table` row `KEPLER_DMA_COPY_A` installs all 14
//!   non-static methods below) and `uvm_hal.h:584-600` (`uvm_ce_hal_struct`).
//!
//! ## Cross-check against `pushbuffer.rs` 580 CE constants (and reuse rules)
//! - Reused unchanged: `super::pushbuffer::{method_inc, SUBCH_COPY_ENGINE}` — 470
//!   `UVM_METHOD(INC_METHOD, subch, addr, count)` bit layout and subchannel 4 are
//!   bit-for-bit identical to 580 (`method_inc(4, 0x300, 1) == 0x2001_80c0`).
//!   Host pushes (`A06F`/`A16F`) use `SUBCH_HOST = 0`.
//! - Reused method offsets with identical numeric values in `cla0b5.h` and
//!   `pushbuffer.rs`: `CE_LAUNCH_DMA` (`0x300`), `CE_OFFSET_IN_UPPER` (`0x400`),
//!   `CE_OFFSET_OUT_UPPER` (`0x408`), `CE_LINE_LENGTH_IN` (`0x418`),
//!   `CE_SET_REMAP_CONST_A` (`0x700`), `CE_SET_REMAP_COMPONENTS` (`0x708`).
//! - Defined locally (absent from `pushbuffer.rs`): `A0B5_SET_SEMAPHORE_A` `0x240`,
//!   `A0B5_SET_SRC_PHYS_MODE` `0x260`, `A0B5_SET_DST_PHYS_MODE` `0x264`,
//!   `A0B5_SET_REMAP_CONST_B` `0x704`.
//! - NOT reused (`clc3b5.h` Maxwell `LAUNCH_DMA` values differ from Kepler `A0B5`):
//!   `pushbuffer.rs` `CE_LAUNCH_MEMCOPY_PIPELINED = 0x185` has bits 0 and 2 set;
//!   on Kepler `A0B5` bit 0 is `PIPELINED` (non-pipelined is `2`, i.e. virt->virt
//!   memcopy launch = `0x182`) and bit 2 is `FLUSH_ENABLE` (`0x185` on Kepler would
//!   be pipelined + flush!). `pushbuffer.rs` `CE_LAUNCH_MEMSET_REMAP = 0x585`
//!   likewise differs from Kepler remap launch (`0x582` virtual / `0x2582`
//!   physical non-pipelined). `pushbuffer.rs::push_ce_memcopy` is also not called
//!   because it hardcodes single-chunk `0x185` flow without `phys_mode`,
//!   pipelined-flag consumption or `kepler_membar_after_transfer`.
//!   `pushbuffer.rs` itself is not modified.
//!
//! ## Assertion-to-`Result` contract and gcc C oracle
//! C `UVM_ASSERT_MSG` is non-terminating in debug builds (release: no-op). Vectors
//! in `kepler_ce_vectors.rs` are generated by
//! `tools/generate_kepler_ce_push_oracle.py` which extracts all 19 function bodies
//! verbatim (plus 3 host WFI/MEMBAR functions), compiles them with `/usr/bin/gcc`
//! against verbatim `uvm_push_macros.h` / `nvmisc.h` DRF macros and pinned
//! `cla0b5.h`/`cla06f.h`/`cla16f.h` headers, records every emitted dword,
//! `flags_out`, `ret_u32` and non-terminating `asserted`. Mapping to Rust:
//! - C `asserted == false` (normal path): Rust returns `Ok(...)` and matches C's
//!   exact words, word count and post-call `flags_out` (`err_kind == 0`).
//! - C `asserted == true` on caller preconditions (aperture not VID/SYS, memset_4/8
//!   `size % 4`/`% 8 != 0`, or 8-bit `OFFSET_*_UPPER` / `SET_SEMAPHORE_A` `UPPER`
//!   field overflow `NvOffset_HI32(x) > 0xff`): Rust returns
//!   `Err(KeplerCePushError::InvalidArgument)` (`err_kind == 1`). Every chunk's
//!   address is preflighted by `validate_chunk_addrs` before the first write, so
//!   even a later chunk crossing `hi32 == 0xff` fails atomically with `out` and
//!   `flags` unchanged and without panicking.
//! - `semaphore_reduction_inc` with `!is_gk110_plus`: C asserts
//!   `uvm_gpu_is_gk110_plus(gpu)` then continues pushing reduction words; Rust
//!   returns `Err(KeplerCePushError::Unsupported)` (`err_kind == 2`), taking
//!   precedence over `InvalidArgument` if both preconditions fail.
//! - Insufficient `out` slice length: `Err(KeplerCePushError::Capacity)`
//!   (`err_kind == 3`, C `asserted == false` because C's `UVM_MAX_PUSH_SIZE` push
//!   ring is large). Caller `flags` stay unchanged on `Capacity`; tests retry every
//!   `Capacity` case with the same `flags` and a full buffer and confirm the C
//!   word stream, `ret_u32` and `flags_out` match a direct call.
//!
//! ## `[O]` Offline verification only (not executed on silicon)
//! All differential checks run offline in `cargo test` from committed vectors
//! (never reading `tmp/` or invoking gcc). Not executed on Kepler hardware, no
//! ring doorbell or live CE channel submit, and no caller in the driver yet.

use super::pushbuffer::{
    method_inc, CE_LAUNCH_DMA, CE_LINE_LENGTH_IN, CE_OFFSET_IN_UPPER, CE_OFFSET_OUT_UPPER,
    CE_SET_REMAP_COMPONENTS, CE_SET_REMAP_CONST_A, SUBCH_COPY_ENGINE, SUBCH_HOST,
};

/// 470 `uvm_aperture_t` values (`uvm_hal_types.h:41-55`).
pub const UVM_APERTURE_SYS: u32 = 9;
pub const UVM_APERTURE_VID: u32 = 10;
pub const UVM_APERTURE_MAX: u32 = 11;

/// 470 push flag bit indices (`uvm_push.h:44-70`, stored as a bitmap).
pub const PUSH_FLAG_CE_NEXT_PIPELINED: u32 = 0;
pub const PUSH_FLAG_CE_NEXT_MEMBAR_NONE: u32 = 1;
pub const PUSH_FLAG_CE_NEXT_MEMBAR_GPU: u32 = 2;

// Method offsets absent from pushbuffer.rs, defined from 470 `cla0b5.h` (lines 37, 42, 46, 110).
pub const A0B5_SET_SEMAPHORE_A: u32 = 0x240; // SET_SEMAPHORE_B = 0x244, SET_SEMAPHORE_PAYLOAD = 0x248
pub const A0B5_SET_SRC_PHYS_MODE: u32 = 0x260;
pub const A0B5_SET_DST_PHYS_MODE: u32 = 0x264;
pub const A0B5_SET_REMAP_CONST_B: u32 = 0x704;

// Host methods used by Kepler `host_hal` callbacks (`cla06f.h:71,87`, `cla16f.h` WFI).
const A06F_SET_OBJECT: u32 = 0x00;
const A06F_MEM_OP_B: u32 = 0x2c;
const A06F_SET_REFERENCE: u32 = 0x50;
const A16F_WFI: u32 = 0x78;
const A06F_MEM_OP_B_SYSMEMBAR_FLUSH: u32 = 5 << 27; // OPERATION field 31:27 (`cla06f.h:73-74`)

// 470 `cla0b5.h` `LAUNCH_DMA` bitfield values (see module doc for 580 differences).
const LAUNCH_DATA_PIPELINED: u32 = 1;
const LAUNCH_DATA_NON_PIPELINED: u32 = 2;
const LAUNCH_FLUSH_ENABLE_TRUE: u32 = 1 << 2;
const LAUNCH_SEM_RELEASE_ONE_WORD: u32 = 1 << 3;
const LAUNCH_SEM_RELEASE_FOUR_WORD: u32 = 2 << 3;
const LAUNCH_SRC_LAYOUT_PITCH: u32 = 1 << 7;
const LAUNCH_DST_LAYOUT_PITCH: u32 = 1 << 8;
const LAUNCH_REMAP_ENABLE_TRUE: u32 = 1 << 10;
const LAUNCH_SRC_TYPE_PHYSICAL: u32 = 1 << 12;
const LAUNCH_DST_TYPE_PHYSICAL: u32 = 1 << 13;
const LAUNCH_REDUCTION_INC: u32 = 6 << 14;
const LAUNCH_REDUCTION_UNSIGNED: u32 = 1 << 18;
const LAUNCH_REDUCTION_ENABLE: u32 = 1 << 19;

// `SET_{SRC,DST}_PHYS_MODE` TARGET field `1:0` (`cla0b5.h:43-49`).
const PHYS_MODE_TARGET_LOCAL_FB: u32 = 0;
const PHYS_MODE_TARGET_COHERENT_SYSMEM: u32 = 1;

// `SET_REMAP_COMPONENTS` fields (`cla0b5.h:113-157`).
const REMAP_DST_X_CONST_A: u32 = 4;
const REMAP_DST_X_CONST_B: u32 = 5;
const REMAP_DST_Y_CONST_B: u32 = 5 << 4;
const REMAP_SIZE_ONE: u32 = 0;
const REMAP_SIZE_FOUR: u32 = 3 << 16;
const REMAP_NUM_DST_ONE: u32 = 0;
const REMAP_NUM_DST_TWO: u32 = 1 << 24;

/// `semaphore_timestamp` payload literal from `uvm_kepler_ce.c:141`.
const SEMAPHORE_TIMESTAMP_PAYLOAD: u32 = 0xdead_beef;
/// Single-chunk `NvU32` maximum for `memcopy` and `memset_common` (`uvm_kepler_ce.c:222,283`).
const MAX_SINGLE_TRANSFER: u64 = 0xFFFF_FFFF;

// Compile-time contiguity checks mirroring 470 `__UVM_ASSERT_CONTIGUOUS_METHODS`
// and `cla0b5.h` adjacent method offsets (`pushbuffer.rs` offsets verified equal).
const _: () = assert!(CE_OFFSET_OUT_UPPER == CE_OFFSET_IN_UPPER + 8);
const _: () = assert!(CE_OFFSET_IN_UPPER + 4 == 0x404);
const _: () = assert!(CE_OFFSET_OUT_UPPER + 4 == 0x40c);
const _: () = assert!(CE_LINE_LENGTH_IN == 0x418);
const _: () = assert!(A0B5_SET_SEMAPHORE_A + 4 == 0x244);
const _: () = assert!(A0B5_SET_SEMAPHORE_A + 8 == 0x248);
const _: () = assert!(A0B5_SET_SRC_PHYS_MODE + 4 == A0B5_SET_DST_PHYS_MODE);
const _: () = assert!(A0B5_SET_REMAP_CONST_B == CE_SET_REMAP_CONST_A + 4);
const _: () = assert!(CE_SET_REMAP_COMPONENTS == CE_SET_REMAP_CONST_A + 8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeplerCePushError {
    /// 470 `UVM_ASSERT_MSG` precondition failed (aperture not VID/SYS, byte size
    /// not divisible by 4 or 8 for memset_4/8/v_4, or 8-bit `*_UPPER` field overflow).
    InvalidArgument,
    /// Feature unsupported on this GPU: semaphore reduction requires GK110+
    /// (`uvm_kepler_ce.c:113`, `uvm_gpu.h:1262-1265`).
    Unsupported,
    /// Caller `&mut [u32]` capacity was exhausted before the full stream fit.
    Capacity,
}

/// Mirror of 470 `uvm_gpu_address_t` (`uvm_hal_types.h:94-125`).
#[derive(Clone, Copy, Debug)]
pub struct KeplerCeAddress {
    pub address: u64,
    pub aperture: u32,
    pub is_virtual: bool,
}

impl KeplerCeAddress {
    pub const fn virtual_address(va: u64) -> Self {
        Self {
            address: va,
            aperture: UVM_APERTURE_MAX,
            is_virtual: true,
        }
    }

    pub const fn physical_address(aperture: u32, pa: u64) -> Self {
        Self {
            address: pa,
            aperture,
            is_virtual: false,
        }
    }
}

/// Bounded push writer over a caller slice. Counts `pos` monotonically; once
/// `pos` exceeds `buf.len()` it sets `failed` and never writes out of bounds.
struct Cursor<'a> {
    buf: &'a mut [u32],
    pos: usize,
    failed: bool,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a mut [u32]) -> Self {
        Self {
            buf,
            pos: 0,
            failed: false,
        }
    }

    fn push(&mut self, word: u32) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = word;
        } else {
            self.failed = true;
        }
        self.pos += 1;
    }

    // 1:1 shapes of 470 NV_PUSH_1U..NV_PUSH_4U on A0B5 (subchannel 4).
    fn push_ce1(&mut self, addr: u32, d0: u32) {
        self.push(method_inc(SUBCH_COPY_ENGINE, addr, 1));
        self.push(d0);
    }

    fn push_ce2(&mut self, addr: u32, d0: u32, d1: u32) {
        self.push(method_inc(SUBCH_COPY_ENGINE, addr, 2));
        self.push(d0);
        self.push(d1);
    }

    fn push_ce3(&mut self, addr: u32, d0: u32, d1: u32, d2: u32) {
        self.push(method_inc(SUBCH_COPY_ENGINE, addr, 3));
        self.push(d0);
        self.push(d1);
        self.push(d2);
    }

    fn push_ce4(&mut self, addr: u32, d0: u32, d1: u32, d2: u32, d3: u32) {
        self.push(method_inc(SUBCH_COPY_ENGINE, addr, 4));
        self.push(d0);
        self.push(d1);
        self.push(d2);
        self.push(d3);
    }

    fn push_host1(&mut self, addr: u32, d0: u32) {
        self.push(method_inc(SUBCH_HOST, addr, 1));
        self.push(d0);
    }

    fn finish(self, ret: u32) -> Result<(usize, u32), KeplerCePushError> {
        if self.failed {
            Err(KeplerCePushError::Capacity)
        } else {
            Ok((self.pos, ret))
        }
    }
}

fn get_and_reset_flag(flags: &mut u32, bit_index: u32) -> bool {
    let mask = 1u32 << bit_index;
    if *flags & mask != 0 {
        *flags &= !mask;
        true
    } else {
        false
    }
}

/// `HWVALUE(..., UPPER, NvOffset_HI32(x))` field width is `7:0` (`cla0b5.h:38,99,103`).
fn hi32_fits_u8(value: u64) -> bool {
    (value >> 32) <= 0xFF
}

/// Preflight every chunk start address of the C `do { ... } while (size > 0)`
/// loop before emitting words or consuming flags. `size` is in C loop elements
/// (bytes for `memcopy`, element count for `memset_common`); `stride_per_elem`
/// is the byte stride per unit (`1` for `memcopy`, `memset_element_size` for memset).
fn validate_chunk_addrs(
    mut addr: u64,
    mut size: u64,
    stride_per_elem: u64,
) -> Result<(), KeplerCePushError> {
    loop {
        if !hi32_fits_u8(addr) {
            return Err(KeplerCePushError::InvalidArgument);
        }
        let chunk = core::cmp::min(size, MAX_SINGLE_TRANSFER) as u32;
        addr = addr.wrapping_add(u64::from(chunk).wrapping_mul(stride_per_elem));
        size -= u64::from(chunk);
        if size == 0 {
            return Ok(());
        }
    }
}

/// Commit a `flags` local copy to the caller only when the operation succeeded,
/// so `Capacity` (or any `Err`) never leaves partially consumed push flags.
fn commit_flags(
    res: Result<(usize, u32), KeplerCePushError>,
    flags: &mut u32,
    local_flags: u32,
) -> Result<(usize, u32), KeplerCePushError> {
    if res.is_ok() {
        *flags = local_flags;
    }
    res
}

fn host_wait_for_idle(cur: &mut Cursor<'_>, host_a16f: bool) {
    // `uvm_kepler_host.c:32-40`: A06F pushes SET_REFERENCE=0, A16F pushes WFI=0.
    if host_a16f {
        cur.push_host1(A16F_WFI, 0);
    } else {
        cur.push_host1(A06F_SET_REFERENCE, 0);
    }
}

fn host_membar_sys(cur: &mut Cursor<'_>) {
    // `uvm_kepler_host.c:42-46`; on Kepler `membar_gpu` is also bound to
    // `uvm_hal_kepler_host_membar_sys` (`uvm_hal.c:153-154`).
    cur.push_host1(A06F_MEM_OP_B, A06F_MEM_OP_B_SYSMEMBAR_FLUSH);
}

/// Function 3 in source order (`uvm_kepler_ce.c:55-77`, static).
/// Returns `use_flush` (whether the semaphore launch includes FLUSH_ENABLE).
fn kepler_membar_before_semaphore(cur: &mut Cursor<'_>, flags: &mut u32, host_a16f: bool) -> bool {
    if get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_MEMBAR_NONE) {
        return false;
    }
    if !get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_MEMBAR_GPU) {
        return true;
    }
    host_wait_for_idle(cur, host_a16f);
    host_membar_sys(cur);
    false
}

/// Function 7 in source order (`uvm_kepler_ce.c:149-166`, static).
fn kepler_membar_after_transfer(cur: &mut Cursor<'_>, flags: &mut u32, host_a16f: bool) {
    if get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_MEMBAR_NONE) {
        return;
    }
    host_wait_for_idle(cur, host_a16f);
    // Consume MEMBAR_GPU if set; on Kepler both branches push membar_sys
    // (`uvm_hal.c:153-154` binds `membar_gpu = uvm_hal_kepler_host_membar_sys`).
    let _ = get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_MEMBAR_GPU);
    host_membar_sys(cur);
}

/// Function 8 in source order (`uvm_kepler_ce.c:168-183`, static).
fn ce_aperture(aperture: u32) -> Result<u32, KeplerCePushError> {
    if aperture == UVM_APERTURE_SYS {
        Ok(PHYS_MODE_TARGET_COHERENT_SYSMEM)
    } else if aperture == UVM_APERTURE_VID {
        Ok(PHYS_MODE_TARGET_LOCAL_FB)
    } else {
        Err(KeplerCePushError::InvalidArgument)
    }
}

fn phys_mode_core(
    cur: &mut Cursor<'_>,
    dst: KeplerCeAddress,
    src: KeplerCeAddress,
) -> Result<u32, KeplerCePushError> {
    // Preflight apertures before emitting anything (virtual addresses skip ce_aperture).
    let src_target = if !src.is_virtual {
        Some(ce_aperture(src.aperture)?)
    } else {
        None
    };
    let dst_target = if !dst.is_virtual {
        Some(ce_aperture(dst.aperture)?)
    } else {
        None
    };

    let src_type = if src.is_virtual {
        0
    } else {
        LAUNCH_SRC_TYPE_PHYSICAL
    };
    let dst_type = if dst.is_virtual {
        0
    } else {
        LAUNCH_DST_TYPE_PHYSICAL
    };
    let launch_dma_src_dst_type = src_type | dst_type;

    if let (Some(st), Some(dt)) = (src_target, dst_target) {
        cur.push_ce2(A0B5_SET_SRC_PHYS_MODE, st, dt);
    } else if let Some(st) = src_target {
        cur.push_ce1(A0B5_SET_SRC_PHYS_MODE, st);
    } else if let Some(dt) = dst_target {
        cur.push_ce1(A0B5_SET_DST_PHYS_MODE, dt);
    }

    Ok(launch_dma_src_dst_type)
}

fn memset_push_phys_mode(
    cur: &mut Cursor<'_>,
    dst: KeplerCeAddress,
) -> Result<u32, KeplerCePushError> {
    if dst.is_virtual {
        return Ok(0); // DST_TYPE VIRTUAL = 0
    }
    let target = ce_aperture(dst.aperture)?;
    cur.push_ce1(A0B5_SET_DST_PHYS_MODE, target);
    Ok(LAUNCH_DST_TYPE_PHYSICAL)
}

fn offset_out_core(cur: &mut Cursor<'_>, offset_out: u64) -> Result<(), KeplerCePushError> {
    if !hi32_fits_u8(offset_out) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    cur.push_ce2(
        CE_OFFSET_OUT_UPPER,
        (offset_out >> 32) as u32,
        offset_out as u32,
    );
    Ok(())
}

fn offset_in_out_core(
    cur: &mut Cursor<'_>,
    offset_in: u64,
    offset_out: u64,
) -> Result<(), KeplerCePushError> {
    if !hi32_fits_u8(offset_in) || !hi32_fits_u8(offset_out) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    cur.push_ce4(
        CE_OFFSET_IN_UPPER,
        (offset_in >> 32) as u32,
        offset_in as u32,
        (offset_out >> 32) as u32,
        offset_out as u32,
    );
    Ok(())
}

fn memset_common_core(
    cur: &mut Cursor<'_>,
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    mut size: u64,
    memset_element_size: u64,
) -> Result<(), KeplerCePushError> {
    if !dst.is_virtual {
        ce_aperture(dst.aperture)?;
    }
    validate_chunk_addrs(dst.address, size, memset_element_size)?;
    let launch_dma_dst_type = memset_push_phys_mode(cur, dst)?;
    let launch_dma_plc_mode = plc_mode();
    let mut first_operation = true;
    let mut dst_address = dst.address;

    loop {
        let memset_this_time = core::cmp::min(size, MAX_SINGLE_TRANSFER) as u32;
        let pipelined_value =
            if first_operation && get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_PIPELINED) {
                LAUNCH_DATA_PIPELINED
            } else {
                LAUNCH_DATA_NON_PIPELINED
            };

        offset_out_core(cur, dst_address)?;
        cur.push_ce1(CE_LINE_LENGTH_IN, memset_this_time);
        cur.push_ce1(
            CE_LAUNCH_DMA,
            LAUNCH_SRC_LAYOUT_PITCH
                | LAUNCH_DST_LAYOUT_PITCH
                | LAUNCH_REMAP_ENABLE_TRUE
                | launch_dma_dst_type
                | launch_dma_plc_mode
                | pipelined_value,
        );

        dst_address =
            dst_address.wrapping_add(u64::from(memset_this_time).wrapping_mul(memset_element_size));
        size -= u64::from(memset_this_time);
        first_operation = false;
        if size == 0 {
            break;
        }
    }

    kepler_membar_after_transfer(cur, flags, host_a16f);
    Ok(())
}

fn memcopy_core(
    cur: &mut Cursor<'_>,
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    src: KeplerCeAddress,
    size: u64,
) -> Result<(), KeplerCePushError> {
    validate_chunk_addrs(src.address, size, 1)?;
    validate_chunk_addrs(dst.address, size, 1)?;
    let launch_dma_src_dst_type = phys_mode_core(cur, dst, src)?;
    let mut dst_address = dst.address;
    let mut src_address = src.address;
    let mut size = size;
    let launch_dma_plc_mode = plc_mode();
    let mut first_operation = true;

    loop {
        let copy_this_time = core::cmp::min(size, MAX_SINGLE_TRANSFER) as u32;
        let pipelined_value =
            if first_operation && get_and_reset_flag(flags, PUSH_FLAG_CE_NEXT_PIPELINED) {
                LAUNCH_DATA_PIPELINED
            } else {
                LAUNCH_DATA_NON_PIPELINED
            };

        offset_in_out_core(cur, src_address, dst_address)?;
        cur.push_ce1(CE_LINE_LENGTH_IN, copy_this_time);
        cur.push_ce1(
            CE_LAUNCH_DMA,
            LAUNCH_SRC_LAYOUT_PITCH
                | LAUNCH_DST_LAYOUT_PITCH
                | launch_dma_src_dst_type
                | launch_dma_plc_mode
                | pipelined_value,
        );

        dst_address = dst_address.wrapping_add(u64::from(copy_this_time));
        src_address = src_address.wrapping_add(u64::from(copy_this_time));
        size -= u64::from(copy_this_time);
        first_operation = false;
        if size == 0 {
            break;
        }
    }

    kepler_membar_after_transfer(cur, flags, host_a16f);
    Ok(())
}

/// Function 1 (`uvm_kepler_ce.c:29-37`): pushes `A06F SET_OBJECT` (`0x00`) with
/// `gpu->parent->rm_info.ceClass` on subchannel 0. It does NOT bind a vtable in
/// Rust — vtable binding is static; `ce_class` is the caller's `rm_info.ceClass`.
pub fn init(out: &mut [u32], ce_class: u32) -> Result<(usize, u32), KeplerCePushError> {
    let mut cur = Cursor::new(out);
    cur.push_host1(A06F_SET_OBJECT, ce_class);
    cur.finish(0)
}

/// Function 2 (`uvm_kepler_ce.c:39-43`).
pub fn offset_out(out: &mut [u32], offset_out: u64) -> Result<(usize, u32), KeplerCePushError> {
    let mut cur = Cursor::new(out);
    offset_out_core(&mut cur, offset_out)?;
    cur.finish(0)
}

/// Function 4 (`uvm_kepler_ce.c:45-51`).
pub fn offset_in_out(
    out: &mut [u32],
    offset_in: u64,
    offset_out: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    let mut cur = Cursor::new(out);
    offset_in_out_core(&mut cur, offset_in, offset_out)?;
    cur.finish(0)
}

/// Function 4 of the non-static list (`uvm_kepler_ce.c:79-98`).
pub fn semaphore_release(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    gpu_va: u64,
    payload: u32,
) -> Result<(usize, u32), KeplerCePushError> {
    if !hi32_fits_u8(gpu_va) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    let use_flush = kepler_membar_before_semaphore(&mut cur, &mut local_flags, host_a16f);
    cur.push_ce3(
        A0B5_SET_SEMAPHORE_A,
        (gpu_va >> 32) as u32,
        gpu_va as u32,
        payload,
    );
    let flush_value = if use_flush {
        LAUNCH_FLUSH_ENABLE_TRUE
    } else {
        0
    };
    cur.push_ce1(
        CE_LAUNCH_DMA,
        flush_value | LAUNCH_SEM_RELEASE_ONE_WORD, // DATA_TRANSFER_TYPE NONE = 0
    );
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:100-126`. `is_gk110_plus` models `uvm_gpu_is_gk110_plus(gpu)`.
pub fn semaphore_reduction_inc(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    is_gk110_plus: bool,
    gpu_va: u64,
    payload: u32,
) -> Result<(usize, u32), KeplerCePushError> {
    if !is_gk110_plus {
        return Err(KeplerCePushError::Unsupported);
    }
    if !hi32_fits_u8(gpu_va) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    let use_flush = kepler_membar_before_semaphore(&mut cur, &mut local_flags, host_a16f);
    cur.push_ce3(
        A0B5_SET_SEMAPHORE_A,
        (gpu_va >> 32) as u32,
        gpu_va as u32,
        payload,
    );
    let flush_value = if use_flush {
        LAUNCH_FLUSH_ENABLE_TRUE
    } else {
        0
    };
    cur.push_ce1(
        CE_LAUNCH_DMA,
        flush_value
            | LAUNCH_SEM_RELEASE_ONE_WORD
            | LAUNCH_REDUCTION_INC
            | LAUNCH_REDUCTION_UNSIGNED
            | LAUNCH_REDUCTION_ENABLE,
    );
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:128-147`.
pub fn semaphore_timestamp(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    gpu_va: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    if !hi32_fits_u8(gpu_va) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    let use_flush = kepler_membar_before_semaphore(&mut cur, &mut local_flags, host_a16f);
    cur.push_ce3(
        A0B5_SET_SEMAPHORE_A,
        (gpu_va >> 32) as u32,
        gpu_va as u32,
        SEMAPHORE_TIMESTAMP_PAYLOAD,
    );
    let flush_value = if use_flush {
        LAUNCH_FLUSH_ENABLE_TRUE
    } else {
        0
    };
    cur.push_ce1(CE_LAUNCH_DMA, flush_value | LAUNCH_SEM_RELEASE_FOUR_WORD);
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:185-212`. Argument order `dst, src` matches the C prototype.
pub fn phys_mode(
    out: &mut [u32],
    dst: KeplerCeAddress,
    src: KeplerCeAddress,
) -> Result<(usize, u32), KeplerCePushError> {
    let mut cur = Cursor::new(out);
    let ret = phys_mode_core(&mut cur, dst, src)?;
    cur.finish(ret)
}

/// `uvm_kepler_ce.c:214-217`: DISABLE_PLC does not exist on Kepler (no words pushed).
pub const fn plc_mode() -> u32 {
    0
}

/// `uvm_kepler_ce.c:219-263`. Do-while loop splits at `0xffff_ffff` bytes.
pub fn memcopy(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    src: KeplerCeAddress,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    memcopy_core(&mut cur, &mut local_flags, host_a16f, dst, src, size)?;
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:265-269`.
pub fn memcopy_v_to_v(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst_va: u64,
    src_va: u64,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    memcopy(
        out,
        flags,
        host_a16f,
        KeplerCeAddress::virtual_address(dst_va),
        KeplerCeAddress::virtual_address(src_va),
        size,
    )
}

/// `uvm_kepler_ce.c:325-334` (`memset_1` size in bytes, no alignment assert).
pub fn memset_1(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    value: u8,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    if !dst.is_virtual {
        ce_aperture(dst.aperture)?;
    }
    validate_chunk_addrs(dst.address, size, 1)?;
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    cur.push_ce2(
        A0B5_SET_REMAP_CONST_B,
        u32::from(value),
        REMAP_DST_X_CONST_B | REMAP_SIZE_ONE | REMAP_NUM_DST_ONE,
    );
    memset_common_core(&mut cur, &mut local_flags, host_a16f, dst, size, 1)?;
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:336-349` (`size` in bytes; C asserts `size % 4 == 0`).
pub fn memset_4(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    value: u32,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    if !size.is_multiple_of(4) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    if !dst.is_virtual {
        ce_aperture(dst.aperture)?;
    }
    validate_chunk_addrs(dst.address, size / 4, 4)?;
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    cur.push_ce2(
        A0B5_SET_REMAP_CONST_B,
        value,
        REMAP_DST_X_CONST_B | REMAP_SIZE_FOUR | REMAP_NUM_DST_ONE,
    );
    memset_common_core(&mut cur, &mut local_flags, host_a16f, dst, size / 4, 4)?;
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:351-366` (`size` in bytes; C asserts `size % 8 == 0`).
pub fn memset_8(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst: KeplerCeAddress,
    value: u64,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    if !size.is_multiple_of(8) {
        return Err(KeplerCePushError::InvalidArgument);
    }
    if !dst.is_virtual {
        ce_aperture(dst.aperture)?;
    }
    validate_chunk_addrs(dst.address, size / 8, 8)?;
    let mut local_flags = *flags;
    let mut cur = Cursor::new(out);
    cur.push_ce3(
        CE_SET_REMAP_CONST_A,
        value as u32,
        (value >> 32) as u32,
        REMAP_DST_X_CONST_A | REMAP_DST_Y_CONST_B | REMAP_SIZE_FOUR | REMAP_NUM_DST_TWO,
    );
    memset_common_core(&mut cur, &mut local_flags, host_a16f, dst, size / 8, 8)?;
    commit_flags(cur.finish(0), flags, local_flags)
}

/// `uvm_kepler_ce.c:368-371`.
pub fn memset_v_4(
    out: &mut [u32],
    flags: &mut u32,
    host_a16f: bool,
    dst_va: u64,
    value: u32,
    size: u64,
) -> Result<(usize, u32), KeplerCePushError> {
    memset_4(
        out,
        flags,
        host_a16f,
        KeplerCeAddress::virtual_address(dst_va),
        value,
        size,
    )
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec;
    use std::vec::Vec;

    mod vectors {
        include!("kepler_ce_vectors.rs");
    }

    use vectors::{CeVector, VECTORS, VECTOR_COUNT};

    fn run_vector(
        v: &CeVector,
        out: &mut [u32],
        flags: &mut u32,
    ) -> Result<(usize, u32), KeplerCePushError> {
        let dst = KeplerCeAddress {
            address: v.dst_addr,
            aperture: v.dst_ap,
            is_virtual: v.dst_virt,
        };
        let src = KeplerCeAddress {
            address: v.src_addr,
            aperture: v.src_ap,
            is_virtual: v.src_virt,
        };
        // Public operations receive caller `flags` directly so tests verify their
        // own error contract. Only direct private-helper calls stage local flags
        // to match the public wrappers' commit-on-Ok convention.
        match v.fn_id {
            0 => init(out, v.ce_class),
            1 => offset_out(out, v.dst_addr),
            2 => offset_in_out(out, v.src_addr, v.dst_addr),
            3 => {
                let mut cur = Cursor::new(out);
                let mut local_flags = *flags;
                let use_flush =
                    kepler_membar_before_semaphore(&mut cur, &mut local_flags, v.host_a16f);
                let res = cur.finish(u32::from(use_flush));
                if res.is_ok() {
                    *flags = local_flags;
                }
                res
            }
            4 => semaphore_release(out, flags, v.host_a16f, v.dst_addr, v.payload),
            5 => semaphore_reduction_inc(
                out,
                flags,
                v.host_a16f,
                v.is_gk110_plus,
                v.dst_addr,
                v.payload,
            ),
            6 => semaphore_timestamp(out, flags, v.host_a16f, v.dst_addr),
            7 => {
                let mut cur = Cursor::new(out);
                let mut local_flags = *flags;
                kepler_membar_after_transfer(&mut cur, &mut local_flags, v.host_a16f);
                let res = cur.finish(0);
                if res.is_ok() {
                    *flags = local_flags;
                }
                res
            }
            8 => ce_aperture(v.dst_ap).map(|target| (0, target)),
            9 => phys_mode(out, dst, src),
            10 => Ok((0, plc_mode())),
            11 => memcopy(out, flags, v.host_a16f, dst, src, v.size),
            12 => memcopy_v_to_v(out, flags, v.host_a16f, v.dst_addr, v.src_addr, v.size),
            13 => {
                let mut cur = Cursor::new(out);
                let r = memset_push_phys_mode(&mut cur, dst);
                cur.finish(r?)
            }
            14 => {
                let mut cur = Cursor::new(out);
                let mut local_flags = *flags;
                let r = memset_common_core(
                    &mut cur,
                    &mut local_flags,
                    v.host_a16f,
                    dst,
                    v.size,
                    v.elem_size,
                );
                let res = match r {
                    Ok(()) => cur.finish(0),
                    Err(e) => Err(e),
                };
                if res.is_ok() {
                    *flags = local_flags;
                }
                res
            }
            15 => memset_1(out, flags, v.host_a16f, dst, v.value as u8, v.size),
            16 => memset_4(out, flags, v.host_a16f, dst, v.value as u32, v.size),
            17 => memset_8(out, flags, v.host_a16f, dst, v.value, v.size),
            18 => memset_v_4(out, flags, v.host_a16f, v.dst_addr, v.value as u32, v.size),
            other => panic!("unexpected fn_id {other}"),
        }
    }

    #[test]
    fn oracle_vectors_match_gcc_compiled_470_c() {
        assert_eq!(VECTORS.len(), VECTOR_COUNT);
        for id in 0..19u32 {
            assert!(
                VECTORS.iter().any(|v| v.fn_id == id),
                "missing vectors for fn_id {id} ({})",
                vectors::FN_NAMES[id as usize]
            );
        }

        let mut counts_by_fn = [0usize; 19];
        let mut normal_by_fn = [0usize; 19];
        for v in VECTORS {
            counts_by_fn[v.fn_id as usize] += 1;
            if v.err_kind == 0 {
                normal_by_fn[v.fn_id as usize] += 1;
            }
            let mut flags = v.flags_in;
            let mut buf: Vec<u32> = vec![0xA5A5_A5A5; 4096];
            let res = run_vector(v, &mut buf[..v.out_cap], &mut flags);

            match v.err_kind {
                0 => {
                    assert!(
                        !v.asserted,
                        "unexpected C assert on normal case {}",
                        v.label
                    );
                    assert_eq!(
                        res,
                        Ok((v.words.len(), v.ret_u32)),
                        "result mismatch {}",
                        v.label
                    );
                    assert_eq!(
                        &buf[..v.words.len()],
                        v.words,
                        "push words mismatch {}",
                        v.label
                    );
                    assert_eq!(flags, v.flags_out, "flags_out mismatch {}", v.label);
                }
                1 | 2 => {
                    let want_err = if v.err_kind == 1 {
                        KeplerCePushError::InvalidArgument
                    } else {
                        KeplerCePushError::Unsupported
                    };
                    assert!(v.asserted, "expected C assert on error case {}", v.label);
                    assert_eq!(res, Err(want_err), "error mismatch {}", v.label);
                    assert_eq!(
                        flags, v.flags_in,
                        "flags changed on argument error {}",
                        v.label
                    );
                    for word in &buf {
                        assert_eq!(
                            *word, 0xA5A5_A5A5,
                            "partial output written on argument error {}",
                            v.label
                        );
                    }
                }
                3 => {
                    assert_eq!(
                        res,
                        Err(KeplerCePushError::Capacity),
                        "expected Capacity error {}",
                        v.label
                    );
                    assert!(
                        !v.asserted,
                        "C does not assert on Rust slice capacity {}",
                        v.label
                    );
                    assert_eq!(
                        flags, v.flags_in,
                        "flags consumed on Capacity error {}",
                        v.label
                    );
                    // Retry with the caller's (still unchanged) flags and ample capacity.
                    let mut full_buf: Vec<u32> = vec![0u32; 4096];
                    let full_res = run_vector(v, &mut full_buf, &mut flags);
                    assert_eq!(
                        full_res,
                        Ok((v.words.len(), v.ret_u32)),
                        "full-buffer result mismatch {}",
                        v.label
                    );
                    assert_eq!(
                        &full_buf[..v.words.len()],
                        v.words,
                        "full-buffer words mismatch {}",
                        v.label
                    );
                    assert_eq!(flags, v.flags_out);
                }
                other => panic!("bad err_kind {other}"),
            }
        }
        // Every one of the 19 functions has at least one normal (assert-free, Ok) vector.
        for id in 0..19 {
            assert!(counts_by_fn[id] > 0);
            assert!(normal_by_fn[id] > 0, "no normal vector for fn {id}");
        }
    }

    #[test]
    fn independent_hardware_encoding_sanity() {
        // Manual bit math for method headers on A0B5 (subch 4 -> 4<<13 = 0x8000):
        //   header = (1<<29) | (count<<16) | (4<<13) | (method_offset >> 2)
        let mut buf = [0u32; 64];

        // init: subch 0, method 0x00, count 1 -> (1<<29)|(1<<16) = 0x2001_0000
        assert_eq!(init(&mut buf, 0xA0B5), Ok((2, 0)));
        assert_eq!(&buf[..2], &[0x2001_0000, 0x0000_A0B5]);

        // offset_out(0x1_2345_6789): 0x408>>2 = 0x102 -> 0x2002_8102
        assert_eq!(offset_out(&mut buf, 0x1_2345_6789), Ok((3, 0)));
        assert_eq!(&buf[..3], &[0x2002_8102, 0x0000_0001, 0x2345_6789]);

        // offset_in_out: 0x400>>2 = 0x100 -> 0x2004_8100
        assert_eq!(
            offset_in_out(&mut buf, 0x1_1111_1111, 0x2_2222_2222),
            Ok((5, 0))
        );
        assert_eq!(&buf[..5], &[0x2004_8100, 1, 0x1111_1111, 2, 0x2222_2222]);

        // Default semaphore_release: flush bit (1<<2 = 4) | one-word sem (1<<3 = 8) = 0xc.
        let mut flags = 0u32;
        assert_eq!(
            semaphore_release(&mut buf, &mut flags, false, 0x1_0000_1000, 0x1122_3344),
            Ok((6, 0))
        );
        assert_eq!(
            &buf[..6],
            &[
                0x2003_8090,
                1,
                0x1000,
                0x1122_3344,
                0x2001_80c0,
                0x0000_000c
            ]
        );
        assert_eq!(flags, 0);

        // MEMBAR_GPU (bit 2 = 4) triggers host WFI + membar_sys and skips CE flush:
        // host WFI A06F SET_REFERENCE (0x50>>2 = 0x14 -> 0x2001_0014) data 0,
        // membar_sys MEM_OP_B (0x2c>>2 = 0xb -> 0x2001_000b) data 5<<27 = 0x2800_0000.
        let mut flags = 4u32;
        assert_eq!(
            semaphore_release(&mut buf, &mut flags, false, 0x5000, 0xABCD),
            Ok((10, 0))
        );
        assert_eq!(
            &buf[..10],
            &[
                0x2001_0014,
                0,
                0x2001_000b,
                0x2800_0000,
                0x2003_8090,
                0,
                0x5000,
                0xABCD,
                0x2001_80c0,
                0x0000_0008,
            ]
        );
        assert_eq!(flags, 0);

        // MEMBAR_NONE (bit 1 = 2) short-circuits before consuming MEMBAR_GPU (bit 2):
        // both flags set (6) -> after call flags == 4, launch has no flush (0x8).
        let mut flags = 6u32;
        assert_eq!(
            semaphore_timestamp(&mut buf, &mut flags, false, 0x4000),
            Ok((6, 0))
        );
        assert_eq!(
            &buf[..6],
            &[
                0x2003_8090,
                0,
                0x4000,
                0xdead_beef,
                0x2001_80c0,
                0x0000_0010, // FOUR_WORD = 2<<3 = 0x10, no flush
            ]
        );
        assert_eq!(flags, 4);

        // Reduction inc launch bits: INC(6)<<14 | UNSIGNED(1)<<18 | ENABLE(1)<<19
        // = 0x18000 + 0x40000 + 0x80000 = 0xD8000; + one-word 0x8 (+ flush 0x4 if set).
        let mut flags = 2u32; // MEMBAR_NONE -> no flush
        assert_eq!(
            semaphore_reduction_inc(&mut buf, &mut flags, false, true, 0x1000, 0x55),
            Ok((6, 0))
        );
        assert_eq!(buf[5], 0x000D_8008);
        assert_eq!(
            semaphore_reduction_inc(&mut buf, &mut flags, false, false, 0x1000, 0x55),
            Err(KeplerCePushError::Unsupported)
        );

        // memcopy_v_to_v default (non-pipelined, virt->virt, membar sys):
        // Kepler launch = SRC_PITCH(0x80) | DST_PITCH(0x100) | NON_PIPELINED(2) = 0x182
        // (NOT pushbuffer.rs's 580 C3B5 CE_LAUNCH_MEMCOPY_PIPELINED = 0x185!).
        assert_eq!(
            crate::uvm::pushbuffer::CE_LAUNCH_MEMCOPY_PIPELINED,
            0x0185,
            "pushbuffer.rs constant unchanged and intentionally not reused"
        );
        let mut flags = 0u32;
        assert_eq!(
            memcopy_v_to_v(&mut buf, &mut flags, false, 0x1_2000, 0x2_3000, 0x1000),
            Ok((13, 0))
        );
        assert_eq!(
            &buf[..13],
            &[
                0x2004_8100,
                0,
                0x23000,
                0,
                0x12000,
                0x2001_8106,
                0x1000, // LINE_LENGTH_IN: 0x418>>2 = 0x106
                0x2001_80c0,
                0x0000_0182,
                0x2001_0014,
                0,
                0x2001_000b,
                0x2800_0000,
            ]
        );
        // On Kepler 0x185 would mean DATA_TRANSFER_TYPE=1 (pipelined) + FLUSH(bit2):
        assert_eq!(0x185 & 3, LAUNCH_DATA_PIPELINED);
        assert_ne!(0x185 & 4, 0);

        // memset_1 remap: DST_X=CONST_B(5), SIZE=ONE(0), NUM_DST=ONE(0) -> 0x5.
        // Kepler virtual memset non-pipelined launch = 0x80|0x100|0x400|2 = 0x582.
        let mut flags = 0u32;
        let dst = KeplerCeAddress::virtual_address(0x1_0000_4000);
        assert_eq!(
            memset_1(&mut buf, &mut flags, false, dst, 0x44, 1),
            Ok((14, 0))
        );
        assert_eq!(
            &buf[..14],
            &[
                0x2002_81C1,
                0x44,
                0x5, // SET_REMAP_CONST_B 0x704>>2 = 0x1c1, count 2
                0x2002_8102,
                1,
                0x4000,
                0x2001_8106,
                1,
                0x2001_80c0,
                0x0000_0582,
                0x2001_0014,
                0,
                0x2001_000b,
                0x2800_0000,
            ]
        );
    }

    #[test]
    fn preflight_errors_leave_out_and_flags_untouched() {
        let sentinel = 0xDEAD_C0DEu32;
        let mut buf = [sentinel; 64];
        let mut flags = 7u32;

        assert_eq!(
            memset_4(
                &mut buf,
                &mut flags,
                false,
                KeplerCeAddress::virtual_address(0x1000),
                1,
                6
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            memset_8(
                &mut buf,
                &mut flags,
                false,
                KeplerCeAddress::virtual_address(0x1000),
                1,
                4
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            phys_mode(
                &mut buf,
                KeplerCeAddress::physical_address(0, 0x1000),
                KeplerCeAddress::virtual_address(0x2000),
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            offset_in_out(&mut buf, 0x100, 0x100_00000000),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            semaphore_reduction_inc(&mut buf, &mut flags, false, false, 0x1000, 1),
            Err(KeplerCePushError::Unsupported)
        );
        // Physical invalid aperture on memset_1/4/8 must fail before remap words.
        assert_eq!(
            memset_1(
                &mut buf,
                &mut flags,
                false,
                KeplerCeAddress::physical_address(2, 0x1000),
                0x44,
                7
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            memset_4(
                &mut buf,
                &mut flags,
                false,
                KeplerCeAddress::physical_address(11, 0x1000),
                0x44,
                8
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            memset_8(
                &mut buf,
                &mut flags,
                false,
                KeplerCeAddress::physical_address(0, 0x1000),
                0x44,
                16
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        // Mid-chunk hi32 crossing (2nd chunk > 0xff) also fails before any write/flag.
        let mut flags_copy = 7u32;
        assert_eq!(
            memcopy(
                &mut buf,
                &mut flags_copy,
                false,
                KeplerCeAddress::virtual_address(0xFF_00000001),
                KeplerCeAddress::virtual_address(0x1000),
                0x1_0000_0001,
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(
            memcopy(
                &mut buf,
                &mut flags_copy,
                false,
                KeplerCeAddress::physical_address(0, 0x2000),
                KeplerCeAddress::physical_address(0x100, 0x1000),
                0x2000,
            ),
            Err(KeplerCePushError::InvalidArgument)
        );
        assert_eq!(flags_copy, 7);
        for word in &buf {
            assert_eq!(*word, sentinel);
        }
        assert_eq!(flags, 7);

        // Capacity failures leave flags unchanged so a retry emits identical words.
        let mut retry_flags = 1u32; // pipelined flag set
        assert_eq!(
            memcopy_v_to_v(
                &mut buf[..8],
                &mut retry_flags,
                false,
                0x1_2000,
                0x2_3000,
                0x1000,
            ),
            Err(KeplerCePushError::Capacity)
        );
        assert_eq!(retry_flags, 1);
        let mut direct_flags = 1u32;
        let mut direct_out = [0u32; 32];
        let mut retry_out = [0u32; 32];
        let direct = memcopy_v_to_v(
            &mut direct_out,
            &mut direct_flags,
            false,
            0x1_2000,
            0x2_3000,
            0x1000,
        );
        let retry = memcopy_v_to_v(
            &mut retry_out,
            &mut retry_flags,
            false,
            0x1_2000,
            0x2_3000,
            0x1000,
        );
        let (direct_len, direct_ret) = direct.expect("direct call succeeds");
        let (retry_len, retry_ret) = retry.expect("retry call succeeds after Capacity");
        assert_eq!((retry_len, retry_ret), (direct_len, direct_ret));
        assert_eq!(retry_flags, direct_flags);
        for i in 0..direct_len {
            assert_eq!(retry_out[i], direct_out[i]);
        }

        // Capacity failures never write past the caller slice and never panic.
        let mut tiny = [sentinel; 2];
        assert_eq!(
            offset_in_out(&mut tiny, 0x1000, 0x2000),
            Err(KeplerCePushError::Capacity)
        );
        assert_eq!(tiny[0], 0x2004_8100);
        assert_eq!(tiny[1], 0);
        assert_eq!(plc_mode(), 0);
        assert_eq!(ce_aperture(UVM_APERTURE_SYS), Ok(1));
        assert_eq!(ce_aperture(UVM_APERTURE_VID), Ok(0));
        assert_eq!(
            ce_aperture(UVM_APERTURE_MAX),
            Err(KeplerCePushError::InvalidArgument)
        );
    }
}
