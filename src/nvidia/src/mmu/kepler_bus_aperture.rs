//! Kepler GK104 470 `bus*` aperture, BAR1 and instance-block HAL methods (offline).
//!
//! This module ports the complete control flow, stack-local computations, object
//! field updates, error codes and rollback ordering of five methods from the
//! NVIDIA 470.256.02 closed RM binary. It performs no probe/live registration,
//! never opens `/dev/nvidia*`, and never changes the Kepler `-EOPNOTSUPP` gate.
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary` at
//! `tmp/470extract/kernel/nvidia/nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! verified locally with `sha256sum`).
//! Craft Anything target `t_f1a669292097` (open, active); `native_function_address_show`
//! and `native_bytes_show` called per symbol. `native_bytes_show` returned exact
//! `length == st_size` (`hex` length `2*st_size`) and `file_offset = st_value + 0x40`
//! (`.text` `sh_addr = 0`, `sh_offset = 0x40`).
//! Hard byte check: `LC_ALL=C objdump -dr -M intel` over each
//! `[st_value, st_value + size)` window concatenated instruction bytes equals the
//! ELF original slice at `st_value + 0x40` byte-for-byte (lengths 1313/797/2064/
//! 2509/1115, zero gaps/overlaps). Built-in `builtin` lifter pseudocode was NOT
//! used: on this unlinked `.o_binary` it drops blocks after `call e8 00 00 00 00`
//! relocation placeholders.
//!
//! | method (string) | symbol | st_value | size | installer `_nv003085rm` slot | address_show evidence_id | bytes_show evidence_id |
//! |---|---|---:|---:|---|---|---|
//! | `busMapFbAperture_GK104` | `_nv013959rm` | `0xd5f20` | 1313 | `0x2a0` (`0x77e8d7` `R_X86_64_32S`, mask `0x3ebe43f`) | `ev_4f6341b935e337c804b4b624bb4c4cda7571ff115c92b035eb29c7e866a2894e` | `ev_8f0f5e442c1f3ae797b0fa513666eb005b575146bea9c9ae44b48dc4aec528b1` |
//! | `busUnmapFbAperture_GK104` | `_nv014100rm` | `0xd6450` | 797 | `0x2a8` (`0x77e906` `R_X86_64_32S`, mask `0x3ebe43f`) | `ev_64f994f8eb0ed71321658f082e462984ef6770cc90b868a5a2ddb6f1632ab350` | `ev_3fc480f37c6877764cbe6d6f810dd003f5a884ea823be93847e2c017cba2000b` |
//! | `busUpdateRmAperture_GK104` | `_nv014113rm` | `0xd5680` | 2064 | `0x320` (`0x77f41c` `R_X86_64_32S`, `jne 0x77f415` from `0x3ebe43f` mask branch; default stub `_nv014112rm` on `0x20000000` branch) | `ev_1c5b39053835ca20484055afb7a1d28f3d02185f057b0fb2cf6bef9760e07d25` | `ev_7b250a153cf4d2575f5e6343da7f4964a3c08b82327b520f5629d2c7a6f10bae` |
//! | `busInitBar1_GK104` | `_nv013915rm` | `0xd1d20` | 2509 | `0x2b8` (`0x77e964` `R_X86_64_32S`, mask `0x3ebe43f`) | `ev_c3ce7b456391f64b581dfdfdd08f0c556959e109e9fb4b1e854fd52eed7d5c19` | `ev_cc92264332b59a1a6b51aaac0d1ad1b697d44afafc0c54ce8a6e3d62e3ae358b` |
//! | `busInitInstBlk_GK104` | `_nv013928rm` | `0xd1500` | 1115 | `0x2f0` (`0x780c28` `R_X86_64_32S`, mask `0x3fb8000`) | `ev_03bdebe82d50124856754c15614cefe345b2784935bbac34a3d1c4eec88a450b` | `ev_6a0735981b9ee49f28fcb413f1e7ea1d9fd8fe54417210e9311556c93f4c155e` |
//!
//! Address-show evidence ids match `st_value` in every row. Strings at
//! `.rodata` relocations `0x1340ba0`/`0x1340b80`/`0x1340bc0`/`0x1340c20`/`0x1340c40`
//! are respectively `"busMapFbAperture_GK104"`, `"busUnmapFbAperture_GK104"`,
//! `"busUpdateRmAperture_GK104"`, `"busInitBar1_GK104"`, `"busInitInstBlk_GK104"`
//! (file offset `0xac71a0 + addend`). Label argument passed to
//! `_nv023631rm` is this function-name string (`r8`).
//!
//! Private/shared callees traced from `objdump` (PC32 section reloc addend = target - 4):
//! - `_nv023551rm` (7 B) -> `_nv023552rm(rdi, 0)`: queries group/lock state byte.
//! - `_nv023635rm` (212 B): group/class state switch (`esi` 0 or 1).
//! - `_nv023631rm` (237 B): GPU group lock reference counter (`ecx=1` acquire,
//!   `ecx=0` release; returns immediately when GPU count `<= 1`).
//! - `_nv023604rm` (77 B): popcount of `_nv023556rm([dev+0xd04])` GPU mask.
//! - `_nv023556rm` (109 B): class-mask lookup for index `< 0x20`.
//! - `_nv023587rm` (170 B): representative GPU for `[dev+0xd04]` class.
//! - `_nv023586rm` (147 B): mask/cursor iterator; cursor `0..31` bit scan, writes
//!   `cursor = bit + 1` on candidate (or `0x20` when none) and looks up key
//!   `bit + 1` in the global `(ptr, key)` table.
//! - `_nv008822rm` (`0xcfef0`, 640 B, map's `.text+0xcfeec` PC32 call target):
//!   ported here as `map_one_device_gk104` (flag packing, `0x1c0`/`0x1e8` slots,
//!   `_nv029554rm`, `_nv018999rm`, `_nv029562rm`, `_nv029558rm`, and exact
//!   `_nv023635rm` cleanup asymmetry on early returns).
//! - `_nv021954rm` (`0x417f00`, 80 B) and `_nv029590rm` (`0x4277c0`, 104 B):
//!   small pure memdesc aperture/volatile predicates ported as private helpers
//!   (`_nv021954rm` never reads its `rsi` argument).
//! - `_nv035993rm` (`0x440cf0`, 395 B): multi-GPU write wrapper (register in `ecx`,
//!   value in `r8d`), calls `_nv035994rm` per active GPU and ignores write status.
//!   Here the single-domain offline adapter uses `RegisterIo::write32` at the exact
//!   `reg + ebx_delta` offsets and propagates transport `Err` via `?`.
//!
//! Other indirect slots are modeled by `BusApertureHal` (no raw function pointers):
//! - `[bus + 0x170]` bus HAL table slots used: `0x180`, `0x1c0`, `0x1e8` (via subobj),
//!   `0x2a0` (`busMapFbAperture`), `0x2a8` (`busUnmapFbAperture`), `0x2b8`, `0x2c0`,
//!   `0x2c8`, `0x338`, `0x340`, `0x410`, `0x478`, `0x480`, `0x518`, `0x5e0`, `0x690`.
//! - Sub-object table `[ [dev + 0x1fb0] + 0x170 ]` slots `0x5e0`, `0x2a8`, `0x2f8`,
//!   `0x2b0` and subobject `[dev + 0xa0]` vtable slot `0x120`.
//! - MMU/VMM descriptor methods (`slot 0x260` on `[slot_0x250_obj+0x260]`,
//!   `slot 0x70`/`0xf0`/`0x48` on BAR1 segment objects, `slot 0x6c0`/`0x6c8` etc.)
//!   are documented on their individual trait methods with exact `rdi..r9`/stack args.
//!
//! `[S]` nouveau (Linux master, read via `gh api .../nvkm/subdev/bus/...`):
//! `drivers/gpu/drm/nouveau/nvkm/subdev/bus/gf100.c` lines 53-68 (`gf100_bus_init`
//! only clears/masks `0x001100`/`0x001140` interrupt registers) and lines 71-80
//! (`gf100_bus_new` installs `.init`/`.intr` through `nvkm_bus_new_` in
//! `drivers/gpu/drm/nouveau/nvkm/subdev/bus/base.c` lines 37/55). Nouveau has no
//! same-named `busMapFbAperture`/`busUnmapFbAperture`/`busUpdateRmAperture`/
//! `busInitBar1`/`busInitInstBlk` methods in `nvkm/subdev/bus/`; this is RM's
//! internal BAR1/instblk/RM-aperture policy layer. Differences are expected and
//! 470 `[A]` is authoritative here. Register window `0x700200`..`0x70020c` is the
//! instblk PDB/limit BAR0 window (also seen as offset `0x700204`/`0x70020c` under
//! `0x50700xxx` RM controls in `Kepler470RmControlCatalogue.txt`).
//!
//! `[O]` Nothing in this module has been executed on physical silicon. Existing
//! NVS 510 / GT 675MX live notes are unrelated to these five GK104 bodies and are
//! not cited as validation.
//!
//! Untested scope: offline only; `RegisterIo` and `BusApertureHal` are driven by
//! host mocks. `_nv003085rm` installs `_nv013959rm`/`_nv014100rm`/`_nv013915rm`
//! for chip mask `0x3ebe43f` (with `_nv013960rm`/`_nv014101rm`/`_nv013916rm` on the
//! `0x20000000` branch) and `_nv013928rm` for `0x3fb8000` (`_nv013930rm` on
//! `0x23ebe43f`, `_nv013929rm` on `0x1c000000`, common `_nv036501rm` slot family),
//! so GK106/GK107 sharing depends on their HAL slot masks, which are not live
//! wired here. Deep external helpers (`_nv019007rm`, `_nv029554rm`, `_nv018999rm`,
//! `_nv031163rm`/`_nv031176rm` VMM walkers, `_nv022019rm` TLB wrapper) are narrow
//! trait boundaries with exact arguments, not live-linked. In `update`, all four
//! 16B template RMWs, the lookup small loop and `_nv021938rm` selection run here in
//! Rust; the external VMM walker `_nv031163rm` plus its per-page callback chain
//! (`_nv008824rm` 1838 B / `_nv008825rm` and `_nv010208rm`) is a trait boundary fed
//! the fully computed `UpdateVmmCtx` (not inlined in this package). `_nv013969rm`
//! (539 B) called by `bar1` is likewise traced and modeled via `nv013969rm` trait
//! method with its return value ignored exactly as 470 ignores it. No live MMIO or
//! probe and no change to `-EOPNOTSUPP`.

use nv_rs_abi::NvStatus;

use crate::gpu::registers::RegisterIo;

/// Opaque pointer/object token from 470 structures or HAL slot returns.
///
/// Production code treats these strictly as values and never dereferences them.
pub type ObjHandle = u64;

/// NVIDIA 470 `NV_OK`.
pub const NV_OK: u32 = 0;
/// `NV_ERR_INVALID_ARGUMENT` (`0x1f`).
pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
/// `NV_ERR_INSUFFICIENT_RESOURCES` (`0x1a`, instblk helper map failure).
pub const NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
/// `NV_ERR_NOT_SUPPORTED` (`0x56`).
pub const NV_ERR_NOT_SUPPORTED: u32 = 0x56;
/// `NV_ERR_TIMEOUT` (`0x65`), used only if an offline loop budget is exhausted.
pub const NV_ERR_TIMEOUT: u32 = 0x65;
/// `NV_ERR_GENERIC` (`0xffff`).
pub const NV_ERR_GENERIC: u32 = 0xffff;

const MODULE_LOG_TAG: u32 = 0x0e4d_eadc;

const LABEL_MAP: &str = "busMapFbAperture_GK104";
const LABEL_UNMAP: &str = "busUnmapFbAperture_GK104";
const LABEL_INSTBLK: &str = "busInitInstBlk_GK104";
const LABEL_UPDATE: &str = "busUpdateRmAperture_GK104";
const LABEL_BAR1: &str = "busInitBar1_GK104";
/// Default offline budget for `bar1` `'dvsr'` cursor loop (4 GiB per step): 1024 steps = 4 TiB.
pub const DEFAULT_DVSR_ITER_BUDGET: u32 = 1024;

/// Explicit scalar fields of `arg1` (`rdi`, device/GPU object) read or written
/// directly by these five 470 bodies. Larger sub-object graphs stay behind
/// `ObjHandle` tokens and `BusApertureHal` calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeplerDeviceState {
    /// `u32 [arg1 + 0xd04]`: selected class-table index; `0x20` is the 470 sentinel.
    pub class_index_d04: u32,
    /// `u32 [arg1 + 0xcf4]`: GPU bit position used by `shl 1, cl` in `busInitBar1`.
    pub gpu_bit_cf4: u32,
    /// `u32 [arg1 + 0xe70]`: BAR1 init progress/state word zeroed on exit paths.
    pub bar1_state_e70: u32,
    /// `u8 [arg1 + 0xe3a]`: BAR1 post-init hook enable (`_nv013969rm` branch).
    pub flag_e3a: u8,
    /// `u8 [arg1 + 0x2d90]`: BAR1 pre-mapping gate flag.
    pub flag_2d90: u8,
    /// `u32 [arg1 + 0x28d0]`: compared with `4` at `busInitBar1` entry.
    pub bar1_kind_28d0: u32,
    /// `u8 [ [arg1 + 0x1fc8] + 0x272 ]`: byte compared with `1` (`sbb` -> `0x40`).
    pub flag_1fc8_272: u8,
    /// `u8 [ [arg1 + 0x1f00] + 0xa55 ]`.
    pub rc_byte_a55: u8,
    /// `u8 [ [arg1 + 0x1f00] + 0xa56 ]`.
    pub rc_byte_a56: u8,
}

/// Explicit scalar fields of `arg2` (`rsi`, bus object) read or written directly
/// by these 470 bodies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeplerBusState {
    /// Token for the bus object pointer itself (`arg2`); used as `rsi` to `_nv013969rm`.
    pub self_token: ObjHandle,
    /// `qword [arg2 + 0x170]`: bus HAL table pointer token (`rsi` on slot calls).
    pub hal_table_170: ObjHandle,
    /// `u8 [arg2 + 0x8c9]`: BAR1 aperture/size mode flag.
    pub flag_8c9: u8,
    /// `u8 [arg2 + 0x8d4]`: BAR1 branch selector.
    pub flag_8d4: u8,
    /// `u8 [arg2 + 0x8d5]`: written `1` by `busInitBar1` after special map succeeds.
    pub flag_8d5: u8,
    /// `u8 [arg2 + 0x8d7]`: `busInitInstBlk` / `busUpdateRmAperture` branch flag.
    pub flag_8d7: u8,
    /// `u32 [arg2 + 0x2a68]`: compared with `2` in `busUpdateRmAperture`.
    pub kind_2a68: u32,
    /// `u32 [arg2 + 0x2a70]`: compared with `2` in `busUpdateRmAperture`.
    pub kind_2a70: u32,
}

/// Selected fields of the `bus` list object returned by `_nv021770rm([bus+0x8e8], 0)`
/// (`r11` in `bar1`, `[rbp+0x18]` in `instblk`, `[rbp+0x20]` in `update`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeplerBusInfo {
    /// `u64 [info + 0xe38]`: BAR/instblk base or size word (instblk `arg3 == NULL`).
    pub field_e38: u64,
    /// `u8 [info + 0xec9]`: per-instblk update flag.
    pub flag_ec9: u8,
    /// `u64 [info + 0x45b0]`: BAR1 saved base/handle.
    pub field_45b0: u64,
    /// `u64 [info + 0x45b8]`: BAR1 saved size/limit (initialized to `0x80000`).
    pub field_45b8: u64,
}

/// One 56-byte (`0x38`) stride entry at `info + 0x38*idx` used by `busInitBar1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerBar1Slot {
    /// `qword [info + 0x38*idx + 0x18]`.
    pub field_18: ObjHandle,
    /// `qword [info + 0x38*idx + 0x20]` (zeroed on create / failure).
    pub field_20: u64,
    /// `qword [info + 0x38*idx + 0x30]`.
    pub field_30: u64,
}

/// One 216-byte (`0xd8`) stride entry at `bus_info + 0xd8*idx` in `busUpdateRmAperture`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerUpdateSlot {
    /// `qword [rec_base + 0xe88]`: VMM tree/lock object handle (`tree`).
    pub field_e88: ObjHandle,
    /// `qword [rec_base + 0xea0]`: descriptor owner object token (`obj`); `0` is NULL.
    pub field_ea0: ObjHandle,
    /// `u8 [rec_base + 0xec8]`: flag checked with `bus.flag_8d7`.
    pub flag_ec8: u8,
}

/// Small memdesc fields read by 470 `_nv029563rm`, `_nv021954rm` and `_nv029590rm`
/// for the `busInitInstBlk` `arg3 == NULL` path (`arg4` = `rcx` memdesc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerMemDesc {
    /// `u32 [memdesc + 0x68]` aperture/memory kind (`_nv029563rm`).
    pub kind_68: u32,
    /// `u32 [memdesc + 0x6c]` tested against `1` when `kind_68 == 1`.
    pub field_6c: u32,
    /// `u32 [memdesc + 0x74]` nonzero test in `_nv021954rm`.
    pub field_74: u32,
    /// `u32 [memdesc + 0x80]` checked `<= 1` by `_nv029590rm`.
    pub field_80: u32,
}

/// Scalar parameters of `busMapFbAperture_GK104` (`arg5` is `&mut u64`).
#[derive(Clone, Copy, Debug)]
pub struct MapFbApertureArgs {
    /// `arg1` (`rdi`) device handle token.
    pub dev: ObjHandle,
    /// `arg3` (`rdx`).
    pub arg3: ObjHandle,
    /// `arg4` (`rcx`).
    pub arg4: u64,
    /// `arg6` (`r9`) pointer token (used as `_nv029554rm` `r9`).
    pub arg6: ObjHandle,
    /// `*arg6` (`u64` read through `r15` in pass 2 unmap and `_nv029554rm` `r8`).
    pub arg6_pointee: u64,
    /// 7th argument (`[rsp+0x30]` on entry): flags, allowed mask `0xfe` in assert.
    pub flags: u32,
    /// 8th argument (`[rsp+0x38]` on entry).
    pub arg8: u32,
}

/// Scalar parameters of `busUnmapFbAperture_GK104` (470 ignores `arg2` and `arg5`).
#[derive(Clone, Copy, Debug)]
pub struct UnmapFbApertureArgs {
    /// `arg1` (`rdi`) device handle token.
    pub dev: ObjHandle,
    /// `arg3` (`rdx`, `r12`): NULL check `arg3 != 0` only logs an assert.
    pub arg3: u64,
    /// `arg4` (`rcx`): page-aligned with `& !0xfff`.
    pub addr: u64,
    /// `arg6` (`r9d`): flags tested with `0xa0`.
    pub flags: u32,
}

/// Trait boundary for 470 vtable slots, GPU-group lock/manager helpers and deep
/// shared private callees called by the five target methods.
///
/// Every method's doc records the exact 470 symbol/slot and pointer chain. Return
/// `u32` values are raw 470 `eax` status codes (`0` = `NV_OK`), not mapped codes.
pub trait BusApertureHal {
    /// `_nv023551rm(rdi)` -> `al` (`_nv023552rm(rdi, 0)`).
    fn nv023551rm(&mut self, dev: ObjHandle) -> bool;
    /// `_nv023635rm(rdi, esi=flag)`.
    fn nv023635rm(&mut self, dev: ObjHandle, flag: u32);
    /// `_nv023631rm(rdi, esi, edx, ecx, r8=label)` (`ecx=1` acquire, `ecx=0` release).
    fn nv023631rm(&mut self, dev: ObjHandle, esi: u32, edx: u32, ecx: u32, label: &'static str);
    /// `_nv023604rm(rdi)` -> `eax` GPU mask popcount.
    fn nv023604rm(&mut self, dev: ObjHandle) -> u32;
    /// `_nv023556rm(edi=class_idx)` -> `eax` GPU mask for `class_idx < 0x20`.
    fn nv023556rm(&mut self, class_idx: u32) -> u32;
    /// `_nv023587rm(rdi)` -> `rax` representative GPU handle.
    fn nv023587rm(&mut self, dev: ObjHandle) -> ObjHandle;
    /// `_nv023586rm(edi=mask, rsi=cursor)` -> `rax` next device or `0` (NULL);
    /// mutates `*cursor` (`bit+1` or `0x20`).
    fn nv023586rm(&mut self, mask: u32, cursor: &mut u32) -> ObjHandle;

    /// `dword [dev + 0xcf4]`.
    fn dev_cf4(&mut self, dev: ObjHandle) -> u32;
    /// Indirect call `[[dev + 0xa0] + 0x120]` with `rdi = [dev + 0xa0]` -> `al`.
    fn dev_active_120(&mut self, dev: ObjHandle) -> bool;
    /// `byte [dev + 0xab3]` (only loaded by 470 when `dev_active_120` is false).
    fn dev_flag_ab3(&mut self, dev: ObjHandle) -> u8;
    /// `[[dev + 0x1fb0] + 0x170]` pointer token (the `rsi` passed to its slots).
    fn vt_1fb0_170(&mut self, dev: ObjHandle) -> ObjHandle;
    /// `[[dev + 0x1fc8] + 0x170]` pointer token (the `rsi` passed to `_nv019007rm`).
    fn chain_1fc8_170(&mut self, dev: ObjHandle) -> ObjHandle;

    /// `_nv032177rm(edi=tag, esi=code, edx=edx_arg, rcx=rcx_arg, ...)` log/assert call.
    fn log_nv032177rm(&mut self, tag: u32, code: u32, edx: u64, rcx: u64);
    /// `_nv031507rm()` diagnostic trace helper (reads its own return address).
    fn trace_nv031507rm(&mut self);
    /// `_nv031509rm(edi=status)` diagnostic trace helper.
    fn trace_nv031509rm(&mut self, status: u32);

    // ---- busMapFbAperture_GK104 and its private callee _nv008822rm ----
    /// Slot `0x5e0` of bus table (`rdi=dev, rsi=table`).
    fn slot_5e0_call(&mut self, dev: ObjHandle, table: ObjHandle) -> ObjHandle;

    /// `[dev + 0x1fd0]` (`r15` in `_nv008822rm`); `0` means NULL.
    fn map_sub_1fd0(&mut self, dev: ObjHandle) -> ObjHandle;
    /// `[[sub_1fd0 + 0x170] + 0x1c0]` slot called with `rdi=dev` -> `al` bool.
    fn map_sub_slot_1c0(&mut self, dev: ObjHandle, sub_1fd0: ObjHandle) -> bool;
    /// `[[sub_1fd0 + 0x170] + 0x1e8]` slot with `rdi=dev, edx=arg8, rcx=&out_ptr`:
    /// returns `(eax_status, [out_ptr + 0x16c])` (`kind_16c` read only on status 0).
    fn map_sub_slot_1e8(&mut self, dev: ObjHandle, sub_1fd0: ObjHandle, arg8: u32) -> (u32, u32);
    /// `u32 [param2 + 0x74]` read in `_nv008822rm` (`param2` = map's `arg3`).
    fn map_param2_field_74(&mut self, param2: ObjHandle) -> u32;
    /// `_nv029554rm(rdi=&out_slot, rsi=param2, rdx=dev, rcx=arg4, r8=arg6_pointee, r9=arg6)`:
    /// returns `(eax_status, out_ptr)` where `out_ptr` models `*(&out_slot)` read after the call.
    fn nv029554rm(
        &mut self,
        param2: ObjHandle,
        dev: ObjHandle,
        arg4: u64,
        arg6_pointee: u64,
        arg6: ObjHandle,
    ) -> (u32, ObjHandle);
    /// `_nv018999rm` call at `_nv008822rm+0x1ea`: `rdi=dev`, `rsi` from
    /// `[[dev+0x1fc8]+0x170]` chain (`[[[+0x170]+0x170]]`), `rdx=map_ctx`, `rcx=out_ptr`,
    /// `r8=&*arg5` (callee writes `*arg5`, modeled by writing `*arg5_out`), `r9d=out_flags`,
    /// stack `(arg7=0, arg8=kind_code)`. Returns `eax` status.
    fn nv018999rm(
        &mut self,
        dev: ObjHandle,
        map_ctx: ObjHandle,
        out_ptr: ObjHandle,
        arg5_out: &mut u64,
        out_flags: u32,
        kind_code: u32,
    ) -> u32;
    /// `_nv029562rm(rdi=out_ptr)` (return value ignored by `_nv008822rm`).
    fn nv029562rm(&mut self, out_ptr: ObjHandle);
    /// `_nv029558rm(rdi=out_ptr)` (return value ignored by `_nv008822rm`).
    fn nv029558rm(&mut self, out_ptr: ObjHandle);
    /// Slot `0x2a8` (`busUnmapFbAperture`) on `[dev+0x1fb0]` table during map rollback:
    /// `rdi=dev, rsi=table, rdx=arg3, rcx=saved_u64, r8=arg6_pointee, r9d=0x20` -> `eax`.
    fn slot_2a8_call(
        &mut self,
        dev: ObjHandle,
        table: ObjHandle,
        rdx: u64,
        rcx: u64,
        r8: u64,
        r9: u32,
    ) -> u32;

    // ---- busUnmapFbAperture_GK104 ----
    /// `_nv029561rm(rdi=cur_dev, rsi=arg3)` -> `rax` token (`rdx` input to `_nv019007rm`).
    fn nv029561rm(&mut self, dev: ObjHandle, arg3: u64) -> u64;
    /// `_nv019007rm` direct call from unmap: `rdi=cur_dev`, `rsi=[[cur_dev+0x1fc8]+0x170]`,
    /// `rdx=nv029561rm_ret`, `rcx=aligned_addr`, `r8=arg3`, `r9d=0`, stack arg7=`0` -> `eax`.
    fn nv019007rm_unmap(
        &mut self,
        cur_dev: ObjHandle,
        rsi_chain: ObjHandle,
        prep_token: u64,
        aligned_addr: u64,
        arg3: u64,
        r9: u32,
        stack_a7: u64,
    ) -> u32;

    // ---- busInitInstBlk_GK104 ----
    /// Slot `0x690` on `bus.hal_table_170` for `instblk` `arg3==0 && flag_8d7!=0`:
    /// `rdi=arg1, rsi=table, rdx=arg4, rcx=arg5, r8d=arg6, r9d=0` -> `eax`.
    fn inst_slot_690(
        &mut self,
        dev: ObjHandle,
        table: ObjHandle,
        arg4: u64,
        arg5: u64,
        arg6: u32,
        r9: u32,
    ) -> u32;
    /// Slot `0x480` on `bus.hal_table_170` for `instblk`: `rdi=arg1, rsi=table` -> `rax`.
    fn inst_slot_480(&mut self, dev: ObjHandle, table: ObjHandle) -> u64;
    /// Slot `0x478` on `bus.hal_table_170` for `instblk`: `rdi=arg1, rsi=table, rdx` -> `eax`.
    fn inst_slot_478(&mut self, dev: ObjHandle, table: ObjHandle, rdx: u64) -> u32;
    /// `_nv029580rm(rdi=memdesc, rsi=1, rdx=0)` -> `rax` physical address (returned u64).
    fn nv029580rm(&mut self, memdesc_token: ObjHandle, esi: u32, edx: u32) -> u64;
    /// `_nv029593rm(rdi=cur_dev, rsi=arg3)` -> `rax` kernel map handle (`0` = failure).
    fn nv029593rm(&mut self, cur_dev: ObjHandle, arg3: ObjHandle) -> ObjHandle;
    /// Slot `0x2f8` on `[[cur_dev+0x1fb0]+0x170]` (called via `__x86_indirect_thunk_r11`):
    /// `rdi=cur_dev, rsi=table, rdx=map_handle, rcx=arg4, r8=arg5, r9d=arg6`.
    fn inst_sub_slot_2f8(
        &mut self,
        cur_dev: ObjHandle,
        table: ObjHandle,
        rdx: ObjHandle,
        arg4: u64,
        arg5: u64,
        arg6: u32,
    );
    /// `_nv029622rm(rdi=cur_dev, rsi=arg3, edx=1)` (return value ignored by 470).
    fn nv029622rm(&mut self, cur_dev: ObjHandle, arg3: ObjHandle, edx: u32);
    /// Slot `0x2b0` on `[[cur_dev+0x1fb0]+0x170]`: `rdi=cur_dev, rsi=table, rdx=arg3`
    /// (only called when `info.flag_ec9 != 0`; return value ignored).
    fn inst_sub_slot_2b0(&mut self, cur_dev: ObjHandle, table: ObjHandle, arg3: ObjHandle);
}

/// 470 `_nv029563rm` + `_nv021954rm` (`0x417f00`): aperture bits in `0..=3`.
/// `kind == 2 || kind == 5` -> `0`; otherwise `2 + ([memdesc+0x74] != 0)`.
/// Other `kind` values hit a 470 assert log first, then use the same formula.
fn nv021954rm_model<H: BusApertureHal>(hal: &mut H, mem: &KeplerMemDesc) -> u32 {
    if mem.kind_68 == 2 || mem.kind_68 == 5 {
        return 0;
    }
    if mem.kind_68 != 1 {
        hal.log_nv032177rm(0x0e6e_4103, 0x03fc_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    if mem.field_74 != 0 {
        3
    } else {
        2
    }
}

/// 470 `_nv029590rm` (`0x4277c0`): bit-2 (volatile) predicate used at `0xd1810`.
/// Returns true iff `kind_68 == 1 && field_6c == 1`; `field_80 > 1` and kinds other
/// than 1/2 run 470's assert log sequence first and then return false.
fn nv029590rm_model<H: BusApertureHal>(hal: &mut H, mem: &KeplerMemDesc) -> bool {
    if mem.field_80 > 1 {
        hal.log_nv032177rm(0x0e0a_8aea, 0x0f1b_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    if mem.kind_68 == 1 {
        return mem.field_6c == 1;
    }
    if mem.kind_68 != 2 {
        hal.log_nv032177rm(0x0e0a_8aea, 0x0f22_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    false
}

/// Private port of `_nv008822rm` (`0xcfef0`, 640 B), the per-device mapper called by
/// `busMapFbAperture_GK104`. `dev_in` is `rdi` (`rbx`), `param2` is `rsi` (`r13`).
#[allow(clippy::too_many_arguments)]
fn map_one_device_gk104<H: BusApertureHal>(
    hal: &mut H,
    dev_in: ObjHandle,
    param2: ObjHandle,
    map_ctx: ObjHandle,
    arg4: u64,
    arg5_out: &mut u64,
    arg6_pointee: u64,
    arg6_token: ObjHandle,
    flags: u32,
    arg8: u32,
) -> u32 {
    let saved_q = hal.nv023551rm(dev_in);
    let count = hal.nv023604rm(dev_in);
    // rbx is replaced by the representative GPU when count > 1 and !(flags & 0x20).
    let mut dev = dev_in;
    if count > 1 && flags & 0x20 == 0 {
        dev = hal.nv023587rm(dev);
        hal.nv023635rm(dev, 1);
    }

    let mut out_flags = if flags & 0x40 != 0 { 0x8000 } else { 0 };
    let sub = hal.map_sub_1fd0(dev);
    let mut kind_code = u32::MAX;
    if sub != 0 && hal.map_sub_slot_1c0(dev, sub) {
        if arg8 == 0 {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x14b6_0000, 0, 0);
            hal.trace_nv031507rm();
            // d0128 jumps straight to epilogue d0046, skipping `_nv023635rm`.
            return NV_ERR_INVALID_ARGUMENT;
        }
        let (st, kind16c) = hal.map_sub_slot_1e8(dev, sub, arg8);
        if st != 0 {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x14b8_1000, st as u64, 0);
            hal.trace_nv031509rm(st);
            // d0150 also jumps straight to epilogue d0046.
            return st;
        }
        kind_code = kind16c;
    }
    if hal.map_param2_field_74(param2) == 0 {
        out_flags |= 0x10;
    }
    if flags & 0x4 != 0 {
        out_flags |= 0x4000;
    }
    if flags & 0x2 != 0 {
        out_flags |= 0x10000;
    }
    if flags & 0x18 == 0x18 {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x14d6_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    if flags & 0x8 != 0 {
        out_flags |= 0x1;
    } else if flags & 0x10 != 0 {
        out_flags |= 0x2;
    }

    let (create_st, out_ptr) = hal.nv029554rm(param2, dev, arg4, arg6_pointee, arg6_token);
    if create_st != 0 {
        hal.nv023635rm(dev, u32::from(saved_q));
        return create_st;
    }

    let st = hal.nv018999rm(dev, map_ctx, out_ptr, arg5_out, out_flags, kind_code);
    hal.nv029562rm(out_ptr);
    hal.nv029558rm(out_ptr);
    hal.nv023635rm(dev, u32::from(saved_q));
    st
}

enum MapPass1End {
    SingleSuccess,
    ExhaustedSuccess,
    Failed(u32),
}

/// Offline port of `busMapFbAperture_GK104` (`_nv013959rm`, slot `0x2a0`).
///
/// Returns `Ok(NvStatus)` for the executed 470 status (both zero and nonzero);
/// outer `Err` is reserved for provider failures (none on this non-MMIO path). `arg5_out` models the pointed-to `u64` at `arg5` (`r8`).
/// `io` is accepted for a uniform harness: 470 `_nv013959rm` issues no direct
/// `_nv035988rm`/`_nv035993rm` MMIO calls in its own body.
///
/// # Non-atomic failure and caller reconciliation
///
/// Pass-1 failure rollback is stock's non-atomic sequence and preserves stock's
/// raw accumulator OR (`ebx_acc |= [cur_dev + 0xcf4]` at `0xd6003`) tested by `bt`
/// in pass 2. A peer whose `+0xcf4` is `0` can therefore map successfully in pass 1
/// yet receive no pass-2 slot-`0x2a8` unmap when a later peer fails; unmap errors
/// during rollback are logged and ignored. Stateful offline callers must
/// reconcile/unmap affected devices or discard adapter state before retrying or
/// reusing the aperture (pinned by `map_stock_raw_or_cf4_zero_parity`).
///
/// Rollback unmap ownership: the pass-2 slot-`0x2a8` target set is derived solely
/// from the raw-OR accumulator and `bt` bit indices, so a slot-`0x2a8` callback
/// can also name a peer this call never mapped (for example when a `+0xcf4` value
/// sets a bit belonging to a pre-existing peer mapping). Modeled callback order
/// does not prove mapping ownership: stateful HAL adapters must guard pre-existing
/// mappings (e.g. reference-count or track per-call owners) before applying a
/// rollback unmap effect, or reset/discard affected adapter state.
pub fn bus_map_fb_aperture_gk104<B: RegisterIo, H: BusApertureHal>(
    _io: &mut B,
    hal: &mut H,
    dev_state: &KeplerDeviceState,
    bus: &KeplerBusState,
    args: &MapFbApertureArgs,
    arg5_out: &mut u64,
) -> Result<NvStatus, NvStatus> {
    let arg1 = args.dev;
    let saved_lock = hal.nv023551rm(arg1);
    let mut flags = args.flags;
    if flags & 0xffff_ff01 != 0 {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x1179_0000, 0, 0);
        hal.trace_nv031507rm();
    }

    // d5f59: slot 0x5e0 on [arg2+0x170] with rdi=arg1; return value unused.
    hal.slot_5e0_call(arg1, bus.hal_table_170);
    let count = hal.nv023604rm(arg1);
    if count > 1 && flags & 0xa0 == 0 {
        hal.nv023635rm(arg1, 1);
        flags |= 0x20;
    } else {
        hal.nv023635rm(arg1, 0);
    }

    let class_idx = dev_state.class_index_d04;
    let mut cursor1 = 0u32;
    let mut cur_dev;
    let r12_mask: u32;
    let local_1c: u32;

    if class_idx == 0x20 {
        hal.nv023631rm(arg1, 0, 0, 1, LABEL_MAP);
        cur_dev = arg1;
        r12_mask = 0;
        local_1c = 0;
    } else {
        let class_mask = hal.nv023556rm(class_idx);
        let prim_for_shift = hal.nv023587rm(arg1);
        let bit = hal.dev_cf4(prim_for_shift);
        let masked = 0xffff_fffeu32.rotate_left(bit) & class_mask;
        if hal.nv023551rm(arg1) {
            hal.nv023631rm(arg1, 1, 0, 1, LABEL_MAP);
            cur_dev = hal.nv023587rm(arg1);
            hal.nv023635rm(arg1, 0);
            r12_mask = masked;
            local_1c = 1;
        } else {
            hal.nv023631rm(arg1, 0, 0, 1, LABEL_MAP);
            cur_dev = arg1;
            r12_mask = masked;
            local_1c = 0;
        }
    }

    let mut ebx_acc = 0u32;
    let mut saved_u64 = 0u64;
    let mut flags_cur = flags;

    let pass1_end: MapPass1End = 'pass1: loop {
        let mut run_body = true;
        if r12_mask != 0 && !hal.dev_active_120(cur_dev) && hal.dev_flag_ab3(cur_dev) == 0 {
            run_body = false;
        }
        if run_body {
            let tbl = hal.vt_1fb0_170(cur_dev);
            let map_ctx = hal.slot_5e0_call(cur_dev, tbl);
            let status = map_one_device_gk104(
                hal,
                cur_dev,
                args.arg3,
                map_ctx,
                args.arg4,
                arg5_out,
                args.arg6_pointee,
                args.arg6,
                flags_cur,
                args.arg8,
            );
            if ebx_acc == 0 || *arg5_out == saved_u64 {
                // d5ff0
                saved_u64 = *arg5_out;
                flags_cur |= 0x40;
                if status != NV_OK {
                    break 'pass1 MapPass1End::Failed(status);
                }
            } else {
                // d60af mismatch assert: saved_u64 and flags_cur are NOT updated.
                hal.log_nv032177rm(MODULE_LOG_TAG, 0x11a6_0000, 0, 0);
                hal.trace_nv031507rm();
                if status != NV_OK {
                    break 'pass1 MapPass1End::Failed(status);
                }
            }
            // Stock parity (AGENTS.md §1): 470 `0xd6003` is raw bytes
            // `41 0b 9d f4 0c 00 00` = `or ebx, DWORD PTR [r13+0xcf4]`, and pass 2
            // `0xd61c5` (`0f a3 c3`) tests `bt ebx, eax` on the same field.
            // Do not rewrite as `1 << cf4`; stock's raw OR is preserved here.
            ebx_acc |= hal.dev_cf4(cur_dev);
        }
        if local_1c == 0 {
            break 'pass1 MapPass1End::SingleSuccess;
        }
        let next = hal.nv023586rm(r12_mask, &mut cursor1);
        if next == 0 {
            break 'pass1 MapPass1End::ExhaustedSuccess;
        }
        cur_dev = next;
    };

    match pass1_end {
        MapPass1End::SingleSuccess => {
            hal.nv023631rm(arg1, 0, 0, 0, LABEL_MAP);
            hal.nv023635rm(arg1, u32::from(saved_lock));
            Ok(NvStatus(NV_OK))
        }
        MapPass1End::ExhaustedSuccess => {
            hal.nv023635rm(arg1, 1);
            hal.nv023631rm(arg1, 1, 0, 0, LABEL_MAP);
            hal.nv023635rm(arg1, u32::from(saved_lock));
            Ok(NvStatus(NV_OK))
        }
        MapPass1End::Failed(err_status) => {
            if local_1c != 0 {
                hal.nv023635rm(arg1, 1);
                hal.nv023631rm(arg1, 1, 0, 0, LABEL_MAP);
            } else {
                hal.nv023631rm(arg1, 0, 0, 0, LABEL_MAP);
            }
            hal.nv023635rm(arg1, u32::from(saved_lock));
            let cf4 = hal.dev_cf4(cur_dev);
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x11ba_1200, cf4 as u64, saved_u64);

            // Rollback pass 2 (d612b..d63fe): unmap mapped peers via slot 0x2a8.
            let mut cursor2 = 0u32;
            let mask2;
            let loop2_flag;
            let mut cur2;
            if class_idx == 0x20 {
                hal.nv023631rm(arg1, 1, 0, 1, LABEL_MAP);
                mask2 = 0;
                loop2_flag = 0;
                cur2 = arg1;
            } else {
                let cm = hal.nv023556rm(class_idx);
                let prim1 = hal.nv023587rm(arg1);
                let bit1 = hal.dev_cf4(prim1);
                mask2 = 0xffff_fffeu32.rotate_left(bit1) & cm;
                loop2_flag = u32::from(hal.nv023551rm(arg1));
                hal.nv023631rm(arg1, 1, 0, 1, LABEL_MAP);
                let prim2 = hal.nv023587rm(arg1);
                hal.nv023635rm(arg1, 0);
                cur2 = prim2;
            }

            loop {
                let skip2 = mask2 != 0 && !hal.dev_active_120(cur2) && hal.dev_flag_ab3(cur2) == 0;
                if !skip2 {
                    let b = hal.dev_cf4(cur2);
                    if ebx_acc & 1u32.wrapping_shl(b) != 0 {
                        let tbl2 = hal.vt_1fb0_170(cur2);
                        let st = hal.slot_2a8_call(
                            cur2,
                            tbl2,
                            args.arg3,
                            saved_u64,
                            args.arg6_pointee,
                            0x20,
                        );
                        if st != NV_OK {
                            let b2 = hal.dev_cf4(cur2);
                            hal.log_nv032177rm(MODULE_LOG_TAG, 0x11cd_1000, b2 as u64, 0);
                        }
                    }
                }
                let next2 = hal.nv023586rm(mask2, &mut cursor2);
                if next2 == 0 {
                    break;
                }
                cur2 = next2;
            }

            if loop2_flag != 0 {
                hal.nv023635rm(arg1, 1);
            }
            hal.nv023631rm(arg1, 1, 0, 0, LABEL_MAP);
            Ok(NvStatus(err_status))
        }
    }
}

/// Offline port of `busUnmapFbAperture_GK104` (`_nv014100rm`, slot `0x2a8`).
/// 470 ignores `arg2` (`rsi`) and `arg5` (`r8`); `arg3` is only NULL-tested and
/// forwarded to helpers. Aborts on first failing device after group unlocks;
/// previously unmapped devices in the pass are NOT re-mapped (exact 470 behavior).
pub fn bus_unmap_fb_aperture_gk104<B: RegisterIo, H: BusApertureHal>(
    _io: &mut B,
    hal: &mut H,
    dev_state: &KeplerDeviceState,
    args: &UnmapFbApertureArgs,
) -> Result<NvStatus, NvStatus> {
    let arg1 = args.dev;
    let saved_lock = hal.nv023551rm(arg1);
    if args.arg3 == 0 {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x11e5_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    let aligned = args.addr & !0xfff;
    let count = hal.nv023604rm(arg1);
    if count > 1 && args.flags & 0xa0 == 0 {
        hal.nv023635rm(arg1, 1);
    } else {
        hal.nv023635rm(arg1, 0);
    }

    let class_idx = dev_state.class_index_d04;
    let mut cursor = 0u32;
    let mut cur_dev;
    let mask: u32;
    let loop_flag: u32;

    if class_idx == 0x20 {
        hal.nv023631rm(arg1, 0, 0, 1, LABEL_UNMAP);
        cur_dev = arg1;
        mask = 0;
        loop_flag = 0;
    } else {
        let cm = hal.nv023556rm(class_idx);
        let prim = hal.nv023587rm(arg1);
        let bit = hal.dev_cf4(prim);
        mask = 0xffff_fffeu32.rotate_left(bit) & cm;
        if hal.nv023551rm(arg1) {
            hal.nv023631rm(arg1, 1, 0, 1, LABEL_UNMAP);
            cur_dev = hal.nv023587rm(arg1);
            hal.nv023635rm(arg1, 0);
            loop_flag = 1;
        } else {
            hal.nv023631rm(arg1, 0, 0, 1, LABEL_UNMAP);
            cur_dev = arg1;
            loop_flag = 0;
        }
    }

    loop {
        let mut run_body = true;
        if mask != 0 && !hal.dev_active_120(cur_dev) && hal.dev_flag_ab3(cur_dev) == 0 {
            run_body = false;
        }
        if run_body {
            let tbl = hal.vt_1fb0_170(cur_dev);
            let sub_obj = hal.slot_5e0_call(cur_dev, tbl);
            let status = if sub_obj == 0 {
                NV_ERR_GENERIC
            } else {
                let prep = hal.nv029561rm(cur_dev, args.arg3);
                let chain = hal.chain_1fc8_170(cur_dev);
                hal.nv019007rm_unmap(cur_dev, chain, prep, aligned, args.arg3, 0, 0)
            };
            if status != NV_OK {
                if loop_flag != 0 {
                    hal.nv023635rm(arg1, 1);
                    hal.nv023631rm(arg1, 1, 0, 0, LABEL_UNMAP);
                } else {
                    hal.nv023631rm(arg1, 0, 0, 0, LABEL_UNMAP);
                }
                let cf4 = hal.dev_cf4(cur_dev);
                hal.log_nv032177rm(MODULE_LOG_TAG, 0x1213_1200, cf4 as u64, aligned);
                hal.nv023635rm(arg1, u32::from(saved_lock));
                return Ok(NvStatus(status));
            }
        }
        if loop_flag == 0 {
            break;
        }
        let next = hal.nv023586rm(mask, &mut cursor);
        if next == 0 {
            break;
        }
        cur_dev = next;
    }

    if loop_flag != 0 {
        // d66c8 exhaustion path calls `_nv023635rm(1)` and unlock with esi=1.
        hal.nv023635rm(arg1, 1);
        hal.nv023631rm(arg1, 1, 0, 0, LABEL_UNMAP);
    } else {
        hal.nv023631rm(arg1, 0, 0, 0, LABEL_UNMAP);
    }
    hal.nv023635rm(arg1, u32::from(saved_lock));
    Ok(NvStatus(NV_OK))
}

/// Dedicated offline diagnostic code logged when the post-write-error slot `0x478`
/// selector restore attempt itself fails (`0x06a1_4780` is not a 470 log site).
const OFFLINE_RESTORE_FAIL_CODE: u32 = 0x06a1_4780;

/// Offline `RegisterIo` adapter write helper: on a provider write error, attempt
/// to restore the saved window selector via the closing slot `0x478` (`first_480`)
/// while preserving the original transport `Err(NvStatus)` for the caller. A
/// nonzero restore status is logged (`OFFLINE_RESTORE_FAIL_CODE` plus
/// `_nv031509rm` trace); restoration is best-effort, not guaranteed.
/// 470's `_nv035993rm` path is void and never takes this offline provider branch.
fn inst_write_restore_window<B: RegisterIo, H: BusApertureHal>(
    io: &mut B,
    hal: &mut H,
    arg1: ObjHandle,
    tbl: ObjHandle,
    first_480: u64,
    reg: u32,
    val: u32,
) -> Result<(), NvStatus> {
    match io.write32(reg, val) {
        Ok(()) => Ok(()),
        Err(e) => {
            let restore_st = hal.inst_slot_478(arg1, tbl, first_480);
            if restore_st != NV_OK {
                hal.log_nv032177rm(
                    MODULE_LOG_TAG,
                    OFFLINE_RESTORE_FAIL_CODE,
                    restore_st as u64,
                    u64::from(e.0),
                );
                hal.trace_nv031509rm(restore_st);
            }
            Err(e)
        }
    }
}

/// Scalar parameters of `busInitInstBlk_GK104` (`arg4` is also the memdesc token).
#[derive(Clone, Copy, Debug)]
pub struct InitInstBlkArgs {
    /// `arg1` (`rdi`) device token.
    pub dev: ObjHandle,
    /// `arg3` (`rdx`, `rbx`): `0` selects BAR0 `0x7002xx` window writes; nonzero
    /// selects the per-GPU sub-HAL slot loop.
    pub arg3: ObjHandle,
    /// `arg4` (`rcx`): memdesc token.
    pub arg4: u64,
    /// `arg5` (`r8`): VA limit input word (`low | 0xfff`, `high >> 32 & 0xff`).
    pub arg5: u64,
    /// `arg6` (`r9d`): flags passed to slot `0x690` and slot `0x2f8`.
    pub arg6: u32,
}

/// Offline port of `busInitInstBlk_GK104` (`_nv013928rm`, slot `0x2f0`).
///
/// `info` is the `_nv021770rm([bus+0x8e8], 0)` list-0 object supplied by the
/// caller; `memdesc` supplies fields `+0x68/+0x6c/+0x74/+0x80` of `arg4`.
///
/// MMIO divergence boundary (offline adapter): 470's `_nv035993rm` fans writes
/// out to GPUs in the group and discards write status. Here each write goes to
/// `RegisterIo::write32` in the exact 470 register/value order and a transport
/// outer provider `Err` after `inst_write_restore_window` attempts a best-effort
/// selector restore via slot `0x478` (already issued data writes are not undone;
/// a failed restore is logged with `OFFLINE_RESTORE_FAIL_CODE` = `0x06a1_4780`
/// and callers must then reconcile or reset the selector adapter). Inner
/// `Ok(NvStatus)` always carries 470/executed statuses.
///
/// Selector uncertainty contract on outer `Err`: because the HAL log callback is
/// not guaranteed to surface diagnostics to the caller, an outer `Err(e)` from
/// this function does not tell the caller whether the selector restore succeeded
/// (both restored and failed restores can return the same `Err(e)`). Unless the
/// caller can independently verify the selector after an outer `Err(e)`, it must
/// treat the register selector as uncertain and re-establish a known baseline or
/// reset/discard the selector adapter before unrelated register accesses. Retrying
/// `bus_init_instblk_gk104` alone only reselects its own window and does not restore
/// the original baseline for other consumers.
pub fn bus_init_instblk_gk104<B: RegisterIo, H: BusApertureHal>(
    io: &mut B,
    hal: &mut H,
    dev_state: &KeplerDeviceState,
    bus: &KeplerBusState,
    info: &KeplerBusInfo,
    memdesc: &KeplerMemDesc,
    args: &InitInstBlkArgs,
) -> Result<NvStatus, NvStatus> {
    let arg1 = args.dev;
    let arg3 = args.arg3;
    if arg3 != 0 {
        let class_idx = dev_state.class_index_d04;
        let mut cursor = 0u32;
        let mut cur_dev;
        let r13_mask: u32;
        let loop_flag: u32;

        if class_idx == 0x20 {
            hal.nv023631rm(arg1, 0, 0, 1, LABEL_INSTBLK);
            cur_dev = arg1;
            r13_mask = 0;
            loop_flag = 0;
        } else {
            let cm = hal.nv023556rm(class_idx);
            let prim1 = hal.nv023587rm(arg1);
            let bit = hal.dev_cf4(prim1);
            r13_mask = 0xffff_fffeu32.rotate_left(bit) & cm;
            if hal.nv023551rm(arg1) {
                hal.nv023631rm(arg1, 1, 0, 1, LABEL_INSTBLK);
                cur_dev = hal.nv023587rm(arg1);
                hal.nv023635rm(arg1, 0);
                loop_flag = 1;
            } else {
                cur_dev = arg1;
                hal.nv023631rm(arg1, 0, 0, 1, LABEL_INSTBLK);
                loop_flag = 0;
            }
        }

        loop {
            let skip =
                r13_mask != 0 && !hal.dev_active_120(cur_dev) && hal.dev_flag_ab3(cur_dev) == 0;
            if !skip {
                let tbl = hal.vt_1fb0_170(cur_dev);
                let map_h = hal.nv029593rm(cur_dev, arg3);
                if map_h == 0 {
                    // d18a8: `_nv023635rm(arg1, loop_flag)`, unlock with esi=loop_flag,
                    // return 0x1a without iterating remaining GPUs.
                    hal.nv023635rm(arg1, loop_flag);
                    hal.nv023631rm(arg1, loop_flag, 0, 0, LABEL_INSTBLK);
                    return Ok(NvStatus(NV_ERR_INSUFFICIENT_RESOURCES));
                }
                hal.inst_sub_slot_2f8(cur_dev, tbl, map_h, args.arg4, args.arg5, args.arg6);
                hal.nv029622rm(cur_dev, arg3, 1);
                if info.flag_ec9 != 0 {
                    hal.inst_sub_slot_2b0(cur_dev, tbl, arg3);
                }
            }
            if loop_flag != 0 {
                let next = hal.nv023586rm(r13_mask, &mut cursor);
                if next == 0 {
                    hal.nv023635rm(arg1, 1);
                    break;
                }
                cur_dev = next;
                continue;
            }
            break;
        }
        hal.nv023631rm(arg1, loop_flag, 0, 0, LABEL_INSTBLK);
        return Ok(NvStatus(NV_OK));
    }

    // arg3 == NULL path (d16e8).
    let tbl = bus.hal_table_170;
    if bus.flag_8d7 != 0 {
        let st = hal.inst_slot_690(arg1, tbl, args.arg4, args.arg5, args.arg6, 0);
        // Executed NVIDIA status (even nonzero such as 0xffff) is the inner value.
        return Ok(NvStatus(st));
    }

    let first_480 = hal.inst_slot_480(arg1, tbl);
    let st1 = hal.inst_slot_478(arg1, tbl, info.field_e38 & !0xffff);
    if st1 != NV_OK {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x0389_1000, st1 as u64, 0);
        hal.trace_nv031509rm(st1);
        return Ok(NvStatus(st1));
    }

    let second_480 = hal.inst_slot_480(arg1, tbl);
    let ebx = (info.field_e38 as u32).wrapping_sub(second_480 as u32);

    // Exact 470 write order: 0x208, 0x20c, 0x204, 0x200.
    inst_write_restore_window(
        io,
        hal,
        arg1,
        tbl,
        first_480,
        ebx.wrapping_add(0x700208),
        (args.arg5 as u32) | 0xfff,
    )?;
    inst_write_restore_window(
        io,
        hal,
        arg1,
        tbl,
        first_480,
        ebx.wrapping_add(0x70020c),
        ((args.arg5 >> 32) & 0xff) as u32,
    )?;
    let phys_hi = hal.nv029580rm(args.arg4, 1, 0);
    inst_write_restore_window(
        io,
        hal,
        arg1,
        tbl,
        first_480,
        ebx.wrapping_add(0x700204),
        ((phys_hi >> 32) & 0xff) as u32,
    )?;

    let ap_bits = nv021954rm_model(hal, memdesc);
    let volatile = nv029590rm_model(hal, memdesc);
    let phys_lo = hal.nv029580rm(args.arg4, 1, 0);
    let word_200 = (((phys_lo >> 12) << 12) as u32) | ((u32::from(volatile)) << 2) | (ap_bits & 3);
    inst_write_restore_window(
        io,
        hal,
        arg1,
        tbl,
        first_480,
        ebx.wrapping_add(0x700200),
        word_200,
    )?;

    let st2 = hal.inst_slot_478(arg1, tbl, first_480);
    if st2 != NV_OK {
        // No rollback of the four register writes on second slot-0x478 failure.
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x0396_1000, st2 as u64, 0);
        hal.trace_nv031509rm(st2);
        return Ok(NvStatus(st2));
    }
    Ok(NvStatus(NV_OK))
}

/// `desc = [obj + 0x20]` scalar bitfield parameters used by the four template RMW
/// sequences directly inside `_nv014113rm` (`0xd5889..0xd59b1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerUpdateDesc {
    /// `u32 [desc + 0x08]` mask for RMW #1.
    pub u32_08: u32,
    /// `u16 [desc + 0x0c]` shift for RMW #1.
    pub u16_0c: u16,
    /// `u16 [desc + 0x0e]` byte offset in 16B template for RMW #1.
    pub u16_0e: u16,
    /// `u8 [desc + 0x10]` bit source (`^ 1`) for RMW #1.
    pub u8_10: u8,
    /// `u32 [desc + 0x18]` extract mask after RMW #3.
    pub u32_18: u32,
    /// `u32 [desc + 0x1c]` write mask for RMW #3.
    pub u32_1c: u32,
    /// `u16 [desc + 0x20]` shift for RMW #3 and extraction.
    pub u16_20: u16,
    /// `u16 [desc + 0x22]` byte offset in template for RMW #3.
    pub u16_22: u16,
    /// `u8 [desc + 0x24]` entry count in 2-byte table `desc + 0x28`.
    pub u8_24: u8,
    /// `u32 [desc + 0x100]` mask for RMW #2 (`obj_kind != 3` path).
    pub u32_100: u32,
    /// `u16 [desc + 0x104]` shift for RMW #2.
    pub u16_104: u16,
    /// `u16 [desc + 0x106]` byte offset in template for RMW #2.
    pub u16_106: u16,
    /// `u8 [desc + 0x108]` XOR byte applied to `_nv029590rm` result in RMW #2.
    pub u8_108: u8,
    /// `u32 [desc + 0x180]` mask for RMW #4.
    pub u32_180: u32,
    /// `u16 [desc + 0x184]` shift for RMW #4.
    pub u16_184: u16,
    /// `u16 [desc + 0x186]` byte offset in template for RMW #4.
    pub u16_186: u16,
    /// `u32 [desc + 0x1a4]` pure-AND mask on `obj_kind == 3` path.
    pub u32_1a4: u32,
    /// `u16 [desc + 0x1aa]` byte offset in template for pure-AND path.
    pub u16_1aa: u16,
}

/// `obj` fields read directly by `busUpdateRmAperture` (`obj = slot.field_ea0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerUpdateObj {
    /// `u32 [obj + 0x00]`: compared with `3` at `0xd58a9`.
    pub kind_00: u32,
    /// `u64 [obj + 0x08]`: first argument to `_nv031149rm(obj_8, 0xc)`.
    pub field_08: ObjHandle,
    /// `qword [obj + 0x20]` token (`desc` base pointer used for `_nv021938rm` offsets).
    pub desc_token: ObjHandle,
}

/// Descriptor context assembled by the main body of `busUpdateRmAperture` and
/// passed to the `_nv031163rm` VMM walker trait method (`cb_desc` / `ctx_d0` view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateVmmCtx {
    /// `ctx_d0+0x00` = `obj`; `ctx_a0+0x08` = `dev` (passed in `dev` arg too).
    pub obj: ObjHandle,
    /// `ctx_d0+0x08`: key returned by slot `0x260`.
    pub key: u32,
    /// `ctx_d0+0x28` 16B template (`tpl`) with all four RMWs applied.
    pub tpl: [u32; 4],
    /// `ctx_d0+0x38`: `_nv021938rm(desc, slot10)` token (`0` when it returns NULL).
    pub sel_token: u64,
    /// `cb_desc[0]`: result of `_nv031149rm(obj+0x08, 0xc)`.
    pub node_fmt: ObjHandle,
    /// `ctx_a0+0x28`: `idx0` stored in attached context.
    pub idx0: u32,
}

/// Parameters of `busUpdateRmAperture_GK104` (6 SysV register arguments).
#[derive(Clone, Copy, Debug)]
pub struct UpdateRmApertureArgs {
    /// `arg1` (`rdi`, `dev`).
    pub dev: ObjHandle,
    /// `arg3` (`rdx`, memdesc token).
    pub arg3: ObjHandle,
    /// `arg4` (`rcx`, request base address).
    pub req_addr: u64,
    /// `arg5` (`r8`, length: must be nonzero and 4 KiB aligned).
    pub len: u64,
    /// `arg6` (`r9d`, flags).
    pub flags: u32,
}

/// Trait methods for `busUpdateRmAperture_GK104` and `busInitBar1_GK104`.
pub trait BusApertureRmHal: BusApertureHal {
    /// `_nv040628rm(rdi=dev)` -> `eax` candidate aperture index.
    fn nv040628rm(&mut self, dev: ObjHandle) -> u32;
    /// `_nv040637rm(rdi=dev)` -> `al` (`!= 0` zeroes `idx0`).
    fn nv040637rm(&mut self, dev: ObjHandle) -> bool;
    /// `_nv029576rm(rdi=arg3, rsi=dev)` -> `rax` (`md`); note `rsi` is `dev`.
    fn nv029576rm(&mut self, arg3: ObjHandle, dev: ObjHandle) -> ObjHandle;
    /// `_nv019021rm(rdi=&ap_state, rsi=md, edx=sel)` (local 40B state used only by
    /// the external `_nv031163rm` walker callback). Records `(md, sel)`.
    fn nv019021rm(&mut self, md: ObjHandle, sel: u32);
    /// `_nv031175rm(rdi=tree, rsi=ctx_token)` (`attach_token != 0` for first attach
    /// to `&ctx_a0`, `0` for clear `rsi=0`). Returns 470 `eax` (`0x40` if tree NULL).
    fn nv031175rm(&mut self, tree: ObjHandle, attach_token: u64) -> u32;
    /// `_nv031176rm(rdi=tree, rsi=start_va, rdx=end_va, ecx=0)` -> `eax` status.
    fn nv031176rm(&mut self, tree: ObjHandle, start_va: u64, end_va: u64, ecx: u32) -> u32;
    /// `_nv031149rm(rdi=obj_field_08, rsi=0xc)` -> `rax` (`node_fmt`).
    fn nv031149rm(&mut self, obj_field_08: ObjHandle, key: u32) -> ObjHandle;
    /// Slot `0x260` on `iface = [[dev + 0x1fb8] + 0x250]`: adapter/mock derives `iface`
    /// from `dev` and calls `[iface + 0x260](rdi=iface, rsi=arg3)` -> `eax` key.
    fn update_iface_slot_260(&mut self, dev: ObjHandle, arg3: ObjHandle) -> u32;
    /// `_nv029587rm(rdi=arg3, rsi=[arg3])` -> `eax` (internally slot `0x3e8`).
    fn nv029587rm(&mut self, arg3: ObjHandle) -> u32;
    /// Vtable `0x338` on `bus.hal_table_170`: `rdi=dev, rsi=vt, rdx=&out58`.
    /// Returns `(eax_status, out58_value)`.
    fn update_slot_338(&mut self, dev: ObjHandle, vt: ObjHandle) -> (u32, u64);
    /// `_nv031163rm(rdi=tree, rsi=start_va, rdx=end_va, rcx=&cb_desc)` with our
    /// assembled `ctx` -> `eax` status. Non-fatal status handling stays in caller.
    fn nv031163rm(
        &mut self,
        tree: ObjHandle,
        start_va: u64,
        end_va: u64,
        ctx: &UpdateVmmCtx,
    ) -> u32;
    /// Vtable `0x340` on `bus.hal_table_170`: `rdi=dev, rsi=vt, rdx=out58`. Return ignored.
    fn update_slot_340(&mut self, dev: ObjHandle, vt: ObjHandle, out58: u64);
    /// `_nv033164rm()` (`os_flush_cpu_write_combine_buffer()`).
    fn nv033164rm(&mut self);
    /// `_nv029564rm(rdi=p_a50)` -> `u32` (`[p+0x68]==2` -> 1, otherwise 2; NULL logs and returns 2).
    fn nv029564rm(&mut self, p_a50: ObjHandle) -> u32;
    /// Vtable `0x410` on `bus.hal_table_170` (via `__x86_indirect_thunk_rcx`):
    /// `rdi=dev, rsi=vt, edx=mode`. Return ignored.
    fn update_slot_410(&mut self, dev: ObjHandle, vt: ObjHandle, mode: u32);
    /// `_nv022019rm` from update's GPU loop: `rdi=cur`, `rsi` = double `+0x250` chain
    /// from `cur+0x1fb8`, `rdx` = `+0xa68` qword and `ecx` = `+0xa64` dword from
    /// `*[cur+0x1fb0] + idx*128`, `r8d=1, r9d=0`, stack arg7 = `2`. Return ignored.
    fn nv022019rm_update(
        &mut self,
        cur: ObjHandle,
        idx: u32,
        rsi_chain: ObjHandle,
        rdx_a68: u64,
        ecx_a64: u32,
        r8: u32,
        r9: u32,
        stack7: u64,
    );
    /// `rsi = *(*(*(cur+0x1fb8)+0x250)+0x250)` double `+0x250` chain token.
    fn chain_update_rsi(&mut self, cur: ObjHandle) -> ObjHandle;
    /// `qword [ *(cur+0x1fb0) + idx*128 + 0xa68 ]`.
    fn update_field_a68(&mut self, cur: ObjHandle, idx: usize) -> u64;
    /// `dword [ *(cur+0x1fb0) + idx*128 + 0xa64 ]`.
    fn update_field_a64(&mut self, cur: ObjHandle, idx: usize) -> u32;

    // ---- busInitBar1_GK104 indirect slots and helpers ----
    /// `bus_hal` slot `0x70` allocation: `rsi=0x90f1, rdx=0, rcx=bit_mask, r8=0,
    /// r9=lim30-1`, stack `[0,0,0,alloc_flags,&entry.field_18]`. Returns `(eax, entry_field_18)`.
    fn bar1_alloc_slot_70(
        &mut self,
        alloc_obj: ObjHandle,
        bit_mask: u32,
        r9_lim: u64,
        alloc_flags: u32,
    ) -> (u32, ObjHandle);
    /// `[[entry.field_18 + 0x68] + 0xf0]` call (`rdi = [entry.field_18+0x68]`). Returns `alloc2` (`r10`).
    fn bar1_slot_f0(&mut self, p1: ObjHandle) -> ObjHandle;
    /// `alloc2` slot `0x48`: `rdi=alloc2, rsi=0, rdx=lim30-0x1001` -> `eax`.
    fn bar1_alloc2_slot_48(&mut self, alloc2: ObjHandle, rdx_lim: u64) -> u32;
    /// `bus_hal` slot `0x180`: `rdi=dev, rsi=bus_hal, rdx=1` -> `rax` (`max_lim`).
    fn bar1_slot_180(&mut self, dev: ObjHandle, bus_hal: ObjHandle, rdx: u32) -> u64;
    /// `'dvsr'` slot `[alloc2 + 0x8]`: `esi=0x72737664`, `s34/s40/s38` in-out pointers,
    /// `r9d=1`, stack `(arg7=1, arg8=&out_p, arg9=0, arg10=0)`. `out` models the
    /// pointer written to `S(0x48)` and the two u64s read from `[p]`/`[p+8]`.
    fn bar1_dvsr(
        &mut self,
        alloc2: ObjHandle,
        s34: &mut u32,
        s40: &mut u64,
        s38: &mut u64,
        out: &mut Bar1DvsrOut,
    ) -> u32;
    /// `bus_hal` slot `0x2c0` rollback (`_nv013800rm`): `rdi=dev, rsi=bus_hal, edx=bar_idx`.
    /// Inside 470 it loads `rsi = [entry+0x18]`, calls free slot `0x78` and stores `0`
    /// to `[entry+0x18]` (`0xd29c7`). `slot_18` models that in/out `+0x18` handle.
    fn bar1_slot_2c0(
        &mut self,
        dev: ObjHandle,
        bus_hal: ObjHandle,
        bar_idx: u32,
        slot_18: &mut ObjHandle,
    );
    /// `[[cur + 0x1fb0] + 0x170]` slot `0x518`: `rdi=cur, rsi=table`. Return ignored.
    fn bar1_slot_518(&mut self, cur: ObjHandle, table: ObjHandle);
    /// `[[dev + 0x1f28] + 0x170]` table pointer for first `slot 0x2a8` (`rsi`).
    fn bar1_tbl_1f28_170(&mut self, dev: ObjHandle) -> ObjHandle;
    /// First `slot 0x2a8` on `rsi_t`: `rdi=dev, rsi=rsi_t` -> `rax` handle (`0` = NULL).
    fn bar1_slot_2a8_first(&mut self, dev: ObjHandle, rsi_t: ObjHandle) -> ObjHandle;
    /// `u64 [handle + 0x28]` preloaded into `S(0x48)`/`out1`.
    fn bar1_handle_field_28(&mut self, handle: ObjHandle) -> u64;
    /// `bus_hal` slot `0x2a0`: `rdi=dev, rsi=bus_hal, rdx=handle, rcx=0,
    /// r8=&out0, r9=&out1, stack=[0x60, 0]`. Mutates `*out0` and `*out1`; returns `eax`.
    fn bar1_slot_2a0_map(
        &mut self,
        dev: ObjHandle,
        bus_hal: ObjHandle,
        handle: ObjHandle,
        out0: &mut u64,
        out1: &mut u64,
    ) -> u32;
    /// Second `slot 0x2a8` on `bus_hal`: `rdi=dev, rsi=bus_hal, rdx=handle, rcx=out0,
    /// r8=out1, r9d=0xa0`. Return ignored.
    fn bar1_slot_2a8_second(
        &mut self,
        dev: ObjHandle,
        bus_hal: ObjHandle,
        handle: ObjHandle,
        out0: u64,
        out1: u64,
        r9: u32,
    );
    /// `bus_hal` slot `0x2c8`: **`rdi=bus_hal, rsi=dev`** (order differs from `0x2c0`) -> `eax`.
    fn bar1_slot_2c8(&mut self, bus_hal: ObjHandle, dev: ObjHandle) -> u32;
    /// `_nv013969rm(rdi=dev, rsi=bus)` after successful `slot 0x2c8` when `dev.flag_e3a != 0`.
    /// Return ignored.
    fn nv013969rm(&mut self, dev: ObjHandle, bus_token: ObjHandle);
    /// `_nv021770rm([owner_dev+0x1fb0]+0x8e8, 0)` result's `+0x45b0` field.
    fn bar1_info_45b0_of(&mut self, owner_dev: ObjHandle) -> u64;
    /// Writes `[sib_bar1_info + 0x45b0]` and `+0x45b8` for sibling `cur_sib`
    /// (lookup `_nv021770rm([cur_sib->1fb0+8e8], 0)` inside).
    fn bar1_write_sibling_info(&mut self, cur_sib: ObjHandle, base: u64, val_45b8: u64);
    /// `slot 0x88` on `P2 = [[p1 + 0x68]]` (`p1 = [bar1_info + 0x18]`): `rsi=0x80000,
    /// rdx=0x10000, rcx=0, r8=lim_clamped, r9=0`, stack `(flag_arg7, &info.field_45b0)`.
    /// Writes `*out_45b0` and returns `eax`.
    fn bar1_slot_88(
        &mut self,
        p1: ObjHandle,
        lim_clamped: u64,
        flag_arg7: u64,
        out_45b0: &mut u64,
    ) -> u32;
}

/// `'dvsr'` loop output model (`S(0x48)` pointer and `[p]`/`[p+8]` u64 pair).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bar1DvsrOut {
    /// Pointer token written by callee to `S(0x48)`.
    pub p: ObjHandle,
    /// `u64 [p + 0]`.
    pub f0: u64,
    /// `u64 [p + 0x08]`.
    pub f8: u64,
}

/// Parameters of `busInitBar1_GK104`.
#[derive(Clone, Copy, Debug)]
pub struct InitBar1Args {
    /// `arg1` (`rdi`) device handle token.
    pub dev: ObjHandle,
    /// `arg3` (`edx`, `bar_idx`).
    pub bar_idx: u32,
}

#[inline]
fn tpl_word_mut(tpl: &mut [u32; 4], byte_off: u16) -> Option<&mut u32> {
    if byte_off & 3 != 0 {
        return None;
    }
    tpl.get_mut(usize::from(byte_off / 4))
}

/// `_nv021938rm(desc, kind)` offset table (`kind=1 -> +0x70`, `2 -> +0xb0`,
/// `3|4 -> +0x30`, otherwise assert `0x770000` and NULL `0`).
fn nv021938rm_off<H: BusApertureHal>(hal: &mut H, kind: u32) -> u64 {
    match kind {
        1 => 0x70,
        2 => 0xb0,
        3 | 4 => 0x30,
        _ => {
            hal.log_nv032177rm(0x0e6b_1fd1, 0x0077_0000, 0, 0);
            hal.trace_nv031507rm();
            0
        }
    }
}

fn nv029563rm_kind<H: BusApertureHal>(hal: &mut H, md: ObjHandle, kind_68: u32) -> u32 {
    if md == 0 {
        hal.log_nv032177rm(0x0e0a_8aea, 0x0f6b_0000, 0, 0);
        hal.trace_nv031507rm();
        0
    } else {
        kind_68
    }
}

/// Offline port of `busUpdateRmAperture_GK104` (`_nv014113rm`, slot `0x320`).
///
/// 470's own body performs no direct `_nv035988rm`/`_nv035993rm` MMIO calls (`io`
/// kept for uniform test harness). VMM range walkers `_nv031163rm`/`_nv031176rm`
/// are narrow trait boundaries; the 16B template and `cb_desc`/`ctx_d0` values
/// assembled by `_nv014113rm` itself are computed here bit-for-bit and passed to
/// `nv031163rm`. The external per-page walker callback `_nv008824rm`/`_nv008825rm`
/// is not inlined into this offline package (see header `[O]`/unknowns).
///
/// # Attachment disposition on immediate errors
///
/// On the `obj == NULL` (`0x1f`) and slot-`0x338` failure returns, stock
/// `_nv014113rm` returns after a successful tree attach without reaching the
/// common `d5a05` detach, so the tree remains attached to its `ctx_a0` slot.
/// Preserving 470's modeled order, this method does not clear it on those exits.
/// Callers supplying a stateful offline `BusApertureRmHal` adapter own recovery
/// before reusing that tree: either call `hal.nv031175rm(tree, 0)` explicitly or
/// discard/reset the adapter's tree state. (On a first-attach failure the attach
/// itself failed and no attachment was established.)
#[allow(clippy::too_many_arguments)]
pub fn bus_update_rm_aperture_gk104<B: RegisterIo, H: BusApertureRmHal>(
    _io: &mut B,
    hal: &mut H,
    dev_state: &KeplerDeviceState,
    bus: &KeplerBusState,
    update_slots: &[KeplerUpdateSlot],
    obj: &KeplerUpdateObj,
    desc: &KeplerUpdateDesc,
    desc_table: &[u8],
    memdesc: &KeplerMemDesc,
    bus_a38: &[ObjHandle],
    bus_a50: &[ObjHandle],
    args: &UpdateRmApertureArgs,
) -> Result<NvStatus, NvStatus> {
    let dev = args.dev;
    let flags = args.flags;

    // idx0 = (flags & 8) ? nv040628rm(dev) : 0; cleared if nv040637rm(dev) != 0.
    let mut idx0 = hal.nv040628rm(dev);
    if flags & 8 == 0 {
        idx0 = 0;
    }
    if hal.nv040637rm(dev) {
        idx0 = 0;
    }

    let len = args.len;
    if len == 0 || (len & 0xfff) != 0 {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x10a6_2000, len, 0);
        return Ok(NvStatus(NV_ERR_INVALID_ARGUMENT));
    }
    if flags & 2 != 0 && flags & 4 == 0 {
        return Ok(NvStatus(NV_OK));
    }

    let start_va = args.req_addr & !0xfffu64;
    let end_va = args.req_addr.wrapping_add(len).wrapping_add(0xfff) & !0xfffu64;
    let end_va = end_va.wrapping_sub(1);

    let md = hal.nv029576rm(args.arg3, dev);
    let sel: u32 = if idx0 == 0 {
        if nv029563rm_kind(hal, md, memdesc.kind_68) == 2 {
            2
        } else {
            1
        }
    } else {
        1
    };
    hal.nv019021rm(md, sel);

    let idx = idx0 as usize;
    let slot = update_slots.get(idx).copied().unwrap_or_default();
    let tree = slot.field_e88;

    // First attach: `_nv031175rm(tree, &ctx_a0)` (`attach_token = 1` nonzero).
    let st_attach = hal.nv031175rm(tree, 1);
    if st_attach != NV_OK {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x10c3_1000, st_attach as u64, 0);
        hal.trace_nv031509rm(st_attach);
        return Ok(NvStatus(st_attach));
    }

    let mut slot58_val = 0u64;
    let saved_status: u32 = if flags & 4 != 0 {
        let st176 = hal.nv031176rm(tree, start_va, end_va, 0);
        if st176 != NV_OK {
            // d5c99: log(0x10d01422, edx=0, rcx=st, r8=tree, r9=start, stack=end)
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x10d0_1422, st176 as u64, end_va);
            // Non-fatal: saved_status holds error and flow continues to d5a05.
        }
        st176
    } else {
        // Main map path: obj must be non-NULL (stock leaves tree attached on return!).
        if slot.field_ea0 == 0 {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x10d8_0000, 0, 0);
            // `_nv031513rm(4)` is a 2-byte `repz ret` no-op.
            return Ok(NvStatus(NV_ERR_INVALID_ARGUMENT));
        }
        let node_fmt = hal.nv031149rm(obj.field_08, 0xc);
        let key = hal.update_iface_slot_260(dev, args.arg3);
        // d5863 pointer chain note: iface is `[[dev+0x1fb8]+0x250]`; mock records key call.

        let mut tpl = [0u32; 4];
        // RMW #1 (0xd5889): `(b ^ 1) << sh` (byte xor on low byte).
        if let Some(w) = tpl_word_mut(&mut tpl, desc.u16_0e) {
            let b = (desc.u8_10 ^ 1) as u32;
            *w = (*w & desc.u32_08) | b.wrapping_shl(u32::from(desc.u16_0c));
        }

        if obj.kind_00 != 3 {
            let vol = nv029590rm_model(hal, memdesc);
            let al2 = (u32::from(vol) ^ u32::from(desc.u8_108)) & 0xff;
            if let Some(w) = tpl_word_mut(&mut tpl, desc.u16_106) {
                *w = (*w & desc.u32_100) | al2.wrapping_shl(u32::from(desc.u16_104));
            }
        } else {
            // Branch K (0xd5d48): `_nv029590rm(arg3)` first.
            let vol = nv029590rm_model(hal, memdesc);
            if !vol && key != 1 {
                hal.log_nv032177rm(MODULE_LOG_TAG, 0x10f7_0000, 0, 0);
                hal.trace_nv031507rm();
            }
            if let Some(w) = tpl_word_mut(&mut tpl, desc.u16_1aa) {
                *w &= desc.u32_1a4;
            }
        }

        // RMW #3 (0xd58ea): value byte from `table[key*2 + 1]`.
        let t_idx = (key as usize).wrapping_mul(2);
        let tbl_val = desc_table.get(t_idx.wrapping_add(1)).copied().unwrap_or(0);
        let mut p3_word_idx = None;
        if desc.u16_22 & 3 == 0 {
            let i = usize::from(desc.u16_22 / 4);
            if i < 4 {
                p3_word_idx = Some(i);
                let w = &mut tpl[i];
                *w = (*w & desc.u32_1c) | u32::from(tbl_val).wrapping_shl(u32::from(desc.u16_20));
            }
        }

        // d5919..d596e small table loop: slot10 initially `flags & 4`.
        let mut slot10 = flags & 4;
        let mut field_val = 0u32;
        if let Some(i) = p3_word_idx {
            field_val = (tpl[i] & desc.u32_18) >> (u32::from(desc.u16_20) & 31);
        }
        let count = usize::from(desc.u8_24);
        if count == 0 {
            slot10 = 0;
        } else {
            for i in 0..count {
                let en = desc_table.get(2 * i).copied().unwrap_or(0);
                let bv = desc_table.get(2 * i + 1).copied().unwrap_or(0);
                if en != 0 && u32::from(bv) == field_val {
                    slot10 = i as u32;
                    break;
                }
            }
        }

        let off_sel = nv021938rm_off(hal, slot10);
        let sel_token = if off_sel == 0 {
            0
        } else {
            obj.desc_token.wrapping_add(off_sel)
        };

        let r587 = hal.nv029587rm(args.arg3);
        if let Some(w) = tpl_word_mut(&mut tpl, desc.u16_186) {
            *w = (*w & desc.u32_180) | r587.wrapping_shl(u32::from(desc.u16_184));
        }

        let need_338 = (bus.kind_2a70 == 2 || bus.kind_2a68 == 2)
            && bus.flag_8d7 == 0
            && bus_a38.get(idx).copied().unwrap_or(0) == 0
            && idx0 == 0;
        if need_338 {
            let (st338, out58) = hal.update_slot_338(dev, bus.hal_table_170);
            slot58_val = out58;
            if st338 != NV_OK {
                // 0x338 failure returns immediately WITHOUT clearing tree attach.
                hal.log_nv032177rm(MODULE_LOG_TAG, 0x1124_0000, 0, 0);
                hal.trace_nv031507rm();
                return Ok(NvStatus(st338));
            }
        }

        let ctx = UpdateVmmCtx {
            obj: slot.field_ea0,
            key,
            tpl,
            sel_token,
            node_fmt,
            idx0,
        };
        let st163 = hal.nv031163rm(tree, start_va, end_va, &ctx);
        if st163 != NV_OK {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x1127_0000, st163 as u64, 0);
            hal.trace_nv031507rm();
        }
        st163
    };

    // Common BB d5a05: clear tree attach. Failure overrides saved_status and returns early.
    let st_clr = hal.nv031175rm(tree, 0);
    if st_clr != NV_OK {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x112a_1000, st_clr as u64, 0);
        hal.trace_nv031509rm(st_clr);
        return Ok(NvStatus(st_clr));
    }

    if slot.flag_ec8 != 0 && bus.flag_8d7 == 0 {
        hal.update_slot_340(dev, bus.hal_table_170, slot58_val);
    }

    if flags & 1 == 0 {
        return Ok(NvStatus(saved_status));
    }

    // flags & 1: flush WC, mode from `_nv029564rm`, slot 0x410, then GPU loop.
    hal.nv033164rm();
    let p_a50 = bus_a50.get(idx).copied().unwrap_or(0);
    let mode = hal.nv029564rm(p_a50);
    hal.update_slot_410(dev, bus.hal_table_170, mode);

    let class_idx = dev_state.class_index_d04;
    let mut cursor = 0u32;
    let iter_mask: u32;
    let loop_flag: u32;
    let mut cur;

    if class_idx == 0x20 {
        hal.nv023631rm(dev, 0, 1, 1, LABEL_UPDATE);
        iter_mask = 0;
        loop_flag = 0;
        cur = dev;
    } else {
        let m1 = hal.nv023556rm(class_idx);
        let p_shift = hal.nv023587rm(dev);
        let sh = hal.dev_cf4(p_shift);
        iter_mask = 0xffff_fffeu32.rotate_left(sh) & m1;
        if hal.nv023551rm(dev) {
            // Case B1
            hal.nv023631rm(dev, 1, 1, 1, LABEL_UPDATE);
            let tmp_p = hal.nv023587rm(dev);
            hal.nv023635rm(dev, 0);
            loop_flag = 1;
            cur = tmp_p;
        } else {
            // Case B2
            hal.nv023631rm(dev, 0, 1, 1, LABEL_UPDATE);
            loop_flag = 0;
            cur = dev;
        }
    }

    loop {
        let skip = iter_mask != 0 && !hal.dev_active_120(cur) && hal.dev_flag_ab3(cur) == 0;
        if !skip {
            // rsi chain and a68/a64 fields from cur; chain tokens via hal getters on dev fields.
            let rsi_chain = hal.chain_update_rsi(cur);
            let rdx_a68 = hal.update_field_a68(cur, idx);
            let ecx_a64 = hal.update_field_a64(cur, idx);
            hal.nv022019rm_update(cur, idx as u32, rsi_chain, rdx_a68, ecx_a64, 1, 0, 2);
        }
        if loop_flag == 0 {
            break;
        }
        let next = hal.nv023586rm(iter_mask, &mut cursor);
        if next == 0 {
            hal.nv023635rm(dev, 1);
            break;
        }
        cur = next;
    }
    hal.nv023631rm(dev, loop_flag, 1, 0, LABEL_UPDATE);

    Ok(NvStatus(saved_status))
}

fn bar1_for_each_sibling<H: BusApertureRmHal>(
    hal: &mut H,
    dev: ObjHandle,
    class_idx: u32,
    mut visit: impl FnMut(&mut H, ObjHandle),
) {
    let mut cursor = 0u32;
    let mask: u32;
    let saved_al: u32;
    let mut cur;

    if class_idx == 0x20 {
        hal.nv023631rm(dev, 1, 1, 1, LABEL_BAR1);
        mask = 0;
        saved_al = 0;
        cur = dev;
    } else {
        let cm = hal.nv023556rm(class_idx);
        let r1 = hal.nv023587rm(dev);
        mask = 0xffff_fffeu32.rotate_left(hal.dev_cf4(r1)) & cm;
        saved_al = u32::from(hal.nv023551rm(dev));
        hal.nv023631rm(dev, 1, 1, 1, LABEL_BAR1);
        cur = hal.nv023587rm(dev);
        hal.nv023635rm(dev, 0);
    }

    loop {
        let skip = mask != 0 && !hal.dev_active_120(cur) && hal.dev_flag_ab3(cur) == 0;
        if !skip {
            visit(hal, cur);
        }
        let next = hal.nv023586rm(mask, &mut cursor);
        if next == 0 {
            break;
        }
        cur = next;
    }

    if saved_al != 0 {
        hal.nv023635rm(dev, 1);
    }
    hal.nv023631rm(dev, 1, 1, 0, LABEL_BAR1);
}

fn bar1_rollback_d21a0<H: BusApertureRmHal>(
    hal: &mut H,
    dev_state: &mut KeplerDeviceState,
    bus: &KeplerBusState,
    dev: ObjHandle,
    bar_idx: u32,
    err: u32,
    entry: &mut KeplerBar1Slot,
) -> Result<NvStatus, NvStatus> {
    // Slot 0x2c0 (`_nv013800rm` at `0xd29c7`) stores 0 to `[entry+0x18]` on teardown.
    hal.bar1_slot_2c0(dev, bus.hal_table_170, bar_idx, &mut entry.field_18);
    bar1_for_each_sibling(hal, dev, dev_state.class_index_d04, |hal, cur| {
        let tbl = hal.vt_1fb0_170(cur);
        hal.bar1_slot_518(cur, tbl);
    });
    dev_state.bar1_state_e70 = 0;
    Ok(NvStatus(err))
}

fn bar1_finalize_d1f00<H: BusApertureRmHal>(
    hal: &mut H,
    dev_state: &mut KeplerDeviceState,
    bus: &KeplerBusState,
    info: &KeplerBusInfo,
    dev: ObjHandle,
) -> Result<NvStatus, NvStatus> {
    let bar1_base = info.field_45b0;
    let bar1_45b8 = info.field_45b8;
    let rep = hal.nv023587rm(dev);
    if dev != rep || bus.flag_8c9 != 0 {
        dev_state.bar1_state_e70 = 0;
        return Ok(NvStatus(NV_OK));
    }

    bar1_for_each_sibling(hal, dev, dev_state.class_index_d04, |hal, cur| {
        hal.bar1_write_sibling_info(cur, bar1_base, bar1_45b8);
    });
    dev_state.bar1_state_e70 = 0;
    Ok(NvStatus(NV_OK))
}

fn bar1_slot2c8_and_finalize<H: BusApertureRmHal>(
    hal: &mut H,
    dev_state: &mut KeplerDeviceState,
    bus: &KeplerBusState,
    info: &KeplerBusInfo,
    dev: ObjHandle,
    bar_idx: u32,
    entry: &mut KeplerBar1Slot,
) -> Result<NvStatus, NvStatus> {
    // slot 0x2c8: rdi=bus_hal, rsi=dev (reversed argument order vs slot 0x2c0).
    let st = hal.bar1_slot_2c8(bus.hal_table_170, dev);
    if st != NV_OK {
        return bar1_rollback_d21a0(hal, dev_state, bus, dev, bar_idx, st, entry);
    }
    if dev_state.flag_e3a != 0 {
        hal.nv013969rm(dev, bus.self_token);
    }
    bar1_finalize_d1f00(hal, dev_state, bus, info, dev)
}

/// `d1dc0` block (`bus.flag_8c9 == 0` guard and `slot 0x88` call). Returns `Err(st)`
/// after logging `0x5cf1000` when `slot 0x88` fails (caller runs `d21a0` rollback).
fn bar1_slot88_prep<H: BusApertureRmHal>(
    hal: &mut H,
    bus: &KeplerBusState,
    info: &mut KeplerBusInfo,
    slots: &[KeplerBar1Slot],
    dev: ObjHandle,
    lim_minus_1001: u64,
) -> Result<(), u32> {
    if bus.flag_8c9 != 0 {
        return Ok(());
    }
    let rep1 = hal.nv023587rm(dev);
    let rep45_before = hal.bar1_info_45b0_of(rep1);
    let rep2 = hal.nv023587rm(dev);
    let copied = dev != rep2;
    if copied {
        info.field_45b0 = rep45_before;
    }
    info.field_45b8 = 0x80000;
    let flag_arg7 = if copied { 0x400 } else { 0 };
    let lim_clamped = lim_minus_1001.min(0x3_ffff_ffff);
    let p1 = slots.first().map(|s| s.field_18).unwrap_or(0);
    let st = hal.bar1_slot_88(p1, lim_clamped, flag_arg7, &mut info.field_45b0);
    if st != NV_OK {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x05cf_1000, st as u64, 0);
        return Err(st);
    }
    let rep45_after = hal.bar1_info_45b0_of(rep1);
    if rep45_after != info.field_45b0 {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x05d3_0000, 0, 0);
        hal.trace_nv031507rm();
    }
    Ok(())
}

/// Offline port of `busInitBar1_GK104` (`_nv013915rm`, slot `0x2b8`).
///
/// `slots` models the 56-byte stride records rooted at `bar1_info` (`slots[i]`
/// corresponds to `bar1_info + 56*i`, so `slots[0].field_18` is `[bar1_info+0x18]`).
/// `dvsr_offline_budget` bounds the offline `'dvsr'` loop for host safety; 470's
/// own cursor advances by 4 GiB per iteration toward `entry.field_30`. Exhausting
/// this host-only budget runs the `d21a0` rollback (slot `0x2c0` teardown clears
/// `field_18` so retry re-initializes) and returns inner `NV_ERR_TIMEOUT` (`0x65`).
#[allow(clippy::too_many_arguments)]
pub fn bus_init_bar1_gk104<B: RegisterIo, H: BusApertureRmHal>(
    _io: &mut B,
    hal: &mut H,
    dev_state: &mut KeplerDeviceState,
    bus: &mut KeplerBusState,
    info: &mut KeplerBusInfo,
    slots: &mut [KeplerBar1Slot],
    bar1_alloc_obj: ObjHandle,
    args: &InitBar1Args,
    dvsr_offline_budget: u32,
) -> Result<NvStatus, NvStatus> {
    let dev = args.dev;
    let bar_idx = args.bar_idx;
    let bi = bar_idx as usize;

    if dev_state.bar1_kind_28d0 == 4 {
        return bar1_finalize_d1f00(hal, dev_state, bus, info, dev);
    }
    // Offline slice bound guard (after the `0x28d0 == 4` path that never touches slots):
    // prevents OOB indices from allocating handles that cannot be stored/released.
    if bi >= slots.len() {
        return Ok(NvStatus(NV_ERR_INVALID_ARGUMENT));
    }
    if slots[bi].field_18 != 0 {
        // Genuinely initialized slot: returns 0 with no field writes/calls. All
        // failure/timeout rollback paths below clear `field_18` via slot 0x2c0.
        return Ok(NvStatus(NV_OK));
    }

    // d1f38 main allocation path.
    if let Some(s) = slots.get_mut(bi) {
        s.field_20 = 0;
    }
    let flags_base = if dev_state.flag_1fc8_272 == 0 {
        0x40800c1u32
    } else {
        0x4080081u32
    };
    let lim30 = slots.get(bi).map(|s| s.field_30).unwrap_or(0);
    if bus.flag_8c9 == 0 {
        dev_state.bar1_state_e70 = 0;
    }
    let alloc_flags = flags_base | if bar_idx != 0 { 0x8000_0000 } else { 0 };
    let bit_mask = 1u32.wrapping_shl(dev_state.gpu_bit_cf4);
    let (st70, entry_18) =
        hal.bar1_alloc_slot_70(bar1_alloc_obj, bit_mask, lim30.wrapping_sub(1), alloc_flags);
    if st70 != NV_OK {
        // d2657: only log 0x4e60000, clear entry.field_18 = 0 and return error directly.
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x04e6_0000, 0, 0);
        if let Some(s) = slots.get_mut(bi) {
            s.field_18 = 0;
        }
        return Ok(NvStatus(st70));
    }
    if let Some(s) = slots.get_mut(bi) {
        s.field_18 = entry_18;
    }

    let alloc2 = hal.bar1_slot_f0(entry_18);
    let lim_minus = lim30.wrapping_sub(0x1001);
    let st48 = hal.bar1_alloc2_slot_48(alloc2, lim_minus);
    if st48 != NV_OK {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x04fb_0000, 0, 0);
        return bar1_rollback_d21a0(hal, dev_state, bus, dev, bar_idx, st48, &mut slots[bi]);
    }

    let max_lim = hal.bar1_slot_180(dev, bus.hal_table_170, 1);
    if lim30 > max_lim {
        hal.log_nv032177rm(MODULE_LOG_TAG, 0x0505_0000, 0, 0);
        hal.trace_nv031507rm();
    }

    if bar_idx != 0 {
        if dev_state.flag_2d90 != 0 && lim30 != 0 {
            // 'dvsr' loop (only reached when flag_2d90 != 0 and bar_idx != 0).
            let mut s34: u32 = 0x10;
            let mut s38: u64 = 0x10000;
            let mut s40: u64 = 0;
            let mut out = Bar1DvsrOut { p: 0, f0: 0, f8: 0 };
            let mut used = 0u32;
            loop {
                if used >= dvsr_offline_budget {
                    // Offline host budget guard (not a 470 status branch).
                    return bar1_rollback_d21a0(
                        hal,
                        dev_state,
                        bus,
                        dev,
                        bar_idx,
                        NV_ERR_TIMEOUT,
                        &mut slots[bi],
                    );
                }
                used = used.wrapping_add(1);
                let st_d = hal.bar1_dvsr(alloc2, &mut s34, &mut s40, &mut s38, &mut out);
                if st_d != NV_OK {
                    hal.log_nv032177rm(MODULE_LOG_TAG, 0x0547_2200, s40, s38);
                    hal.log_nv032177rm(MODULE_LOG_TAG, 0x0556_0000, 0, 0);
                    hal.trace_nv031507rm();
                    return bar1_rollback_d21a0(
                        hal,
                        dev_state,
                        bus,
                        dev,
                        bar_idx,
                        st_d,
                        &mut slots[bi],
                    );
                }
                let expected_end = s40.wrapping_add(s38).wrapping_sub(1);
                if out.f0 != s40 || out.f8 != expected_end {
                    // d2588: expected_end is stack arg7 on 470 (rcx carries it in offline log).
                    hal.log_nv032177rm(MODULE_LOG_TAG, 0x054f_2222, 0, expected_end);
                    hal.log_nv032177rm(MODULE_LOG_TAG, 0x0556_0000, 0, 0);
                    hal.trace_nv031507rm();
                    return bar1_rollback_d21a0(
                        hal,
                        dev_state,
                        bus,
                        dev,
                        bar_idx,
                        NV_ERR_GENERIC,
                        &mut slots[bi],
                    );
                }
                s40 = out.f0.wrapping_add(0x1_0000_0000);
                if s40 >= lim30 {
                    break;
                }
            }
        }
        // All bar_idx != 0 exits from d2685/d23a2/d2693 reach slot 0x2c8 directly.
        return bar1_slot2c8_and_finalize(hal, dev_state, bus, info, dev, bar_idx, &mut slots[bi]);
    }

    // bar_idx == 0 paths.
    if bus.flag_8d4 != 0 {
        // d230b block (both d1d90 and d22f0 reach it iff bar_idx==0 && flag_8d4!=0).
        let rsi_t = hal.bar1_tbl_1f28_170(dev);
        let handle = hal.bar1_slot_2a8_first(dev, rsi_t);
        if handle == 0 {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x05a5_0000, 0, 0);
            dev_state.bar1_state_e70 = 0;
            return Ok(NvStatus(NV_OK));
        }
        let mut out0 = 0u64;
        let mut out1 = hal.bar1_handle_field_28(handle);
        let st_a0 = hal.bar1_slot_2a0_map(dev, bus.hal_table_170, handle, &mut out0, &mut out1);
        if st_a0 != NV_OK {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x0589_2100, out1, st_a0 as u64);
            return bar1_rollback_d21a0(hal, dev_state, bus, dev, bar_idx, st_a0, &mut slots[bi]);
        }
        if out0 != 0 {
            hal.log_nv032177rm(MODULE_LOG_TAG, 0x0597_2100, out0, 0);
            hal.bar1_slot_2a8_second(dev, bus.hal_table_170, handle, out0, out1, 0xa0);
            dev_state.bar1_state_e70 = 0;
            return Ok(NvStatus(NV_OK));
        }
        bus.flag_8d5 = 1;
    }

    // Shared bar_idx==0 fallthrough (d1d9e/d23a2 with bar_idx==0).
    if !(dev_state.rc_byte_a56 != 0 && dev_state.rc_byte_a55 != 0) {
        if let Err(st88) = bar1_slot88_prep(hal, bus, info, slots, dev, lim_minus) {
            return bar1_rollback_d21a0(hal, dev_state, bus, dev, bar_idx, st88, &mut slots[bi]);
        }
    }
    bar1_slot2c8_and_finalize(hal, dev_state, bus, info, dev, bar_idx, &mut slots[bi])
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::{BTreeMap, VecDeque};
    use std::{vec, vec::Vec};

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RegEv {
        Write(u32, u32),
        Read(u32, u32),
    }

    struct MockIo {
        regs: BTreeMap<u32, u32>,
        log: Vec<RegEv>,
        reads_script: VecDeque<u32>,
        write_calls: usize,
        read_calls: usize,
        fail_write_at: Option<(usize, NvStatus)>,
        fail_read_at: Option<(usize, NvStatus)>,
    }

    impl MockIo {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                log: Vec::new(),
                reads_script: VecDeque::new(),
                write_calls: 0,
                read_calls: 0,
                fail_write_at: None,
                fail_read_at: None,
            }
        }

        fn writes(&self) -> Vec<(u32, u32)> {
            self.log
                .iter()
                .filter_map(|e| match *e {
                    RegEv::Write(r, v) => Some((r, v)),
                    RegEv::Read(..) => None,
                })
                .collect()
        }
    }

    impl RegisterIo for MockIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            let idx = self.read_calls;
            self.read_calls += 1;
            if let Some((n, st)) = self.fail_read_at {
                if n == idx {
                    return Err(st);
                }
            }
            let val = self
                .reads_script
                .pop_front()
                .unwrap_or_else(|| self.regs.get(&offset).copied().unwrap_or(0));
            self.regs.insert(offset, val);
            self.log.push(RegEv::Read(offset, val));
            Ok(val)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            let idx = self.write_calls;
            self.write_calls += 1;
            if let Some((n, st)) = self.fail_write_at {
                if n == idx {
                    return Err(st);
                }
            }
            self.regs.insert(offset, value);
            self.log.push(RegEv::Write(offset, value));
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Op {
        S551,
        S635,
        S631,
        S604,
        S556,
        S587,
        S586,
        Act120,
        Log,
        Tr507,
        Tr509,
        Slot5e0,
        Map1c0,
        Map1e8,
        Map9554,
        Map18999,
        Map9562,
        Map9558,
        Slot2a8,
        Unm9561,
        Unm9007,
        I690,
        I480,
        I478,
        I9580,
        I9593,
        Sub2f8,
        I9622,
        Sub2b0,
        S40628,
        S40637,
        S29576,
        S19021,
        S31175,
        S31176,
        S31149,
        Up260,
        S29587,
        Up338,
        S31163,
        Up340,
        Flush33164,
        S29564,
        Up410,
        Tlb22019,
        BSlot70,
        BSlotF0,
        BSlot48,
        BSlot180,
        BDvsr,
        BSlot2c0,
        BSlot518,
        B2a8First,
        B2a0,
        B2a8Second,
        BSlot2c8,
        B13969,
        BInfo45b0,
        BWriteSib,
        BSlot88,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Call {
        op: Op,
        args: [u64; 8],
        label: Option<&'static str>,
    }

    fn ev(op: Op, args: &[u64]) -> Call {
        let mut a = [0u64; 8];
        for (i, v) in args.iter().enumerate() {
            a[i] = *v;
        }
        Call {
            op,
            args: a,
            label: None,
        }
    }

    fn evl(op: Op, args: &[u64], label: &'static str) -> Call {
        Call {
            op,
            args: ev(op, args).args,
            label: Some(label),
        }
    }

    #[derive(Clone, Copy)]
    struct MockDev {
        handle: ObjHandle,
        cf4: u32,
        active120: bool,
        flag_ab3: u8,
        tbl1fb0: ObjHandle,
        chain1fc8: ObjHandle,
        sub1fd0: ObjHandle,
        slot1c0: bool,
        upd_rsi: ObjHandle,
        upd_a68: u64,
        upd_a64: u32,
    }

    struct MockHal {
        devs: Vec<MockDev>,
        iter_keys: Vec<(u32, ObjHandle)>,
        class_mask: u32,
        primary_handle: ObjHandle,
        gpu_count: u32,
        q551: VecDeque<bool>,
        calls: Vec<Call>,
        default_sub5e0: ObjHandle,
        q_sub5e0: VecDeque<ObjHandle>,
        slot_1e8_st: VecDeque<(u32, u32)>,
        f74: u32,
        q_9554: VecDeque<(u32, ObjHandle)>,
        q_arg5_write: VecDeque<u64>,
        q_18999_st: VecDeque<u32>,
        q_2a8_st: VecDeque<u32>,
        q_9007_st: VecDeque<u32>,
        q_480: VecDeque<u64>,
        q_478_st: VecDeque<u32>,
        q_690_st: VecDeque<u32>,
        q_phys: VecDeque<u64>,
        q_9593: VecDeque<ObjHandle>,
        v_628: u32,
        v_637: bool,
        q_9576: VecDeque<ObjHandle>,
        q_31175: VecDeque<u32>,
        tree_attached: BTreeMap<ObjHandle, bool>,
        q_31176: VecDeque<u32>,
        q_31149: VecDeque<ObjHandle>,
        q_260: VecDeque<u32>,
        q_29587: VecDeque<u32>,
        q_338: VecDeque<(u32, u64)>,
        q_31163: VecDeque<u32>,
        vmm_ctxs: Vec<UpdateVmmCtx>,
        q_29564: VecDeque<u32>,
        q_bar70: VecDeque<(u32, ObjHandle)>,
        q_bar_f0: VecDeque<ObjHandle>,
        q_bar48: VecDeque<u32>,
        q_bar180: VecDeque<u64>,
        q_dvsr: VecDeque<(u32, u64, u64, u64)>,
        q_first_2a8: VecDeque<ObjHandle>,
        h28_val: u64,
        q_bar_2a0: VecDeque<(u32, u64, u64)>,
        q_bar_2c8: VecDeque<u32>,
        rep45_q: VecDeque<u64>,
        q_bar_88: VecDeque<(u32, u64)>,
    }

    impl MockHal {
        fn new() -> Self {
            Self {
                devs: vec![
                    MockDev {
                        handle: 100,
                        cf4: 0,
                        active120: true,
                        flag_ab3: 0,
                        tbl1fb0: 0x1fb0100,
                        chain1fc8: 0x1fc8100,
                        sub1fd0: 0,
                        slot1c0: false,
                        upd_rsi: 0x250_250,
                        upd_a68: 0xa6800,
                        upd_a64: 0xa6400,
                    },
                    MockDev {
                        handle: 200,
                        cf4: 1,
                        active120: true,
                        flag_ab3: 0,
                        tbl1fb0: 0x1fb0200,
                        chain1fc8: 0x1fc8200,
                        sub1fd0: 0,
                        slot1c0: false,
                        upd_rsi: 0x250_250,
                        upd_a68: 0xa6800,
                        upd_a64: 0xa6400,
                    },
                    MockDev {
                        handle: 300,
                        cf4: 2,
                        active120: true,
                        flag_ab3: 0,
                        tbl1fb0: 0x1fb0300,
                        chain1fc8: 0x1fc8300,
                        sub1fd0: 0,
                        slot1c0: false,
                        upd_rsi: 0x250_250,
                        upd_a68: 0xa6800,
                        upd_a64: 0xa6400,
                    },
                ],
                iter_keys: vec![(1, 100), (2, 200), (3, 300)],
                class_mask: 0x07,
                primary_handle: 100,
                gpu_count: 1,
                q551: VecDeque::new(),
                calls: Vec::new(),
                default_sub5e0: 0x5555,
                q_sub5e0: VecDeque::new(),
                slot_1e8_st: VecDeque::new(),
                f74: 0,
                q_9554: VecDeque::new(),
                q_arg5_write: VecDeque::new(),
                q_18999_st: VecDeque::new(),
                q_2a8_st: VecDeque::new(),
                q_9007_st: VecDeque::new(),
                q_480: VecDeque::new(),
                q_478_st: VecDeque::new(),
                q_690_st: VecDeque::new(),
                q_phys: VecDeque::new(),
                q_9593: VecDeque::new(),
                v_628: 0,
                v_637: false,
                q_9576: VecDeque::new(),
                q_31175: VecDeque::new(),
                tree_attached: BTreeMap::new(),
                q_31176: VecDeque::new(),
                q_31149: VecDeque::new(),
                q_260: VecDeque::new(),
                q_29587: VecDeque::new(),
                q_338: VecDeque::new(),
                q_31163: VecDeque::new(),
                vmm_ctxs: Vec::new(),
                q_29564: VecDeque::new(),
                q_bar70: VecDeque::new(),
                q_bar_f0: VecDeque::new(),
                q_bar48: VecDeque::new(),
                q_bar180: VecDeque::new(),
                q_dvsr: VecDeque::new(),
                q_first_2a8: VecDeque::new(),
                h28_val: 0x2828,
                q_bar_2a0: VecDeque::new(),
                q_bar_2c8: VecDeque::new(),
                rep45_q: VecDeque::new(),
                q_bar_88: VecDeque::new(),
            }
        }

        fn push(&mut self, op: Op, args: &[u64]) {
            self.calls.push(ev(op, args));
        }

        fn dev(&self, h: ObjHandle) -> MockDev {
            for d in &self.devs {
                if d.handle == h {
                    return *d;
                }
            }
            self.devs[0]
        }
    }

    impl BusApertureHal for MockHal {
        fn nv023551rm(&mut self, dev: ObjHandle) -> bool {
            self.push(Op::S551, &[dev]);
            self.q551.pop_front().unwrap_or(false)
        }
        fn nv023635rm(&mut self, dev: ObjHandle, flag: u32) {
            self.push(Op::S635, &[dev, flag as u64]);
        }
        fn nv023631rm(
            &mut self,
            dev: ObjHandle,
            esi: u32,
            edx: u32,
            ecx: u32,
            label: &'static str,
        ) {
            self.calls.push(evl(
                Op::S631,
                &[dev, esi as u64, edx as u64, ecx as u64],
                label,
            ));
        }
        fn nv023604rm(&mut self, dev: ObjHandle) -> u32 {
            self.push(Op::S604, &[dev]);
            self.gpu_count
        }
        fn nv023556rm(&mut self, class_idx: u32) -> u32 {
            self.push(Op::S556, &[class_idx as u64]);
            self.class_mask
        }
        fn nv023587rm(&mut self, dev: ObjHandle) -> ObjHandle {
            self.push(Op::S587, &[dev]);
            self.primary_handle
        }
        fn nv023586rm(&mut self, mask: u32, cursor: &mut u32) -> ObjHandle {
            self.push(Op::S586, &[mask as u64, *cursor as u64]);
            let c = *cursor;
            if c > 31 {
                *cursor = 0x20;
                return 0;
            }
            let mut b = c;
            while b < 32 {
                if mask & (1u32 << b) != 0 {
                    break;
                }
                b += 1;
            }
            if b >= 32 {
                *cursor = 0x20;
                return 0;
            }
            *cursor = b + 1;
            for (k, h) in &self.iter_keys {
                if *k == b + 1 && *h != 0 {
                    return *h;
                }
            }
            0
        }
        fn dev_cf4(&mut self, dev: ObjHandle) -> u32 {
            self.dev(dev).cf4
        }
        fn dev_active_120(&mut self, dev: ObjHandle) -> bool {
            self.push(Op::Act120, &[dev]);
            self.dev(dev).active120
        }
        fn dev_flag_ab3(&mut self, dev: ObjHandle) -> u8 {
            self.dev(dev).flag_ab3
        }
        fn vt_1fb0_170(&mut self, dev: ObjHandle) -> ObjHandle {
            self.dev(dev).tbl1fb0
        }
        fn chain_1fc8_170(&mut self, dev: ObjHandle) -> ObjHandle {
            self.dev(dev).chain1fc8
        }
        fn log_nv032177rm(&mut self, tag: u32, code: u32, edx: u64, rcx: u64) {
            self.push(Op::Log, &[tag as u64, code as u64, edx, rcx]);
        }
        fn trace_nv031507rm(&mut self) {
            self.push(Op::Tr507, &[]);
        }
        fn trace_nv031509rm(&mut self, status: u32) {
            self.push(Op::Tr509, &[status as u64]);
        }
        fn slot_5e0_call(&mut self, dev: ObjHandle, table: ObjHandle) -> ObjHandle {
            self.push(Op::Slot5e0, &[dev, table]);
            self.q_sub5e0.pop_front().unwrap_or(self.default_sub5e0)
        }
        fn map_sub_1fd0(&mut self, dev: ObjHandle) -> ObjHandle {
            self.dev(dev).sub1fd0
        }
        fn map_sub_slot_1c0(&mut self, dev: ObjHandle, sub_1fd0: ObjHandle) -> bool {
            self.push(Op::Map1c0, &[dev, sub_1fd0]);
            self.dev(dev).slot1c0
        }
        fn map_sub_slot_1e8(
            &mut self,
            dev: ObjHandle,
            sub_1fd0: ObjHandle,
            arg8: u32,
        ) -> (u32, u32) {
            self.push(Op::Map1e8, &[dev, sub_1fd0, arg8 as u64]);
            self.slot_1e8_st.pop_front().unwrap_or((0, 0))
        }
        fn map_param2_field_74(&mut self, _param2: ObjHandle) -> u32 {
            self.f74
        }
        fn nv029554rm(
            &mut self,
            param2: ObjHandle,
            dev: ObjHandle,
            arg4: u64,
            r8: u64,
            r9: ObjHandle,
        ) -> (u32, ObjHandle) {
            self.push(Op::Map9554, &[param2, dev, arg4, r8, r9]);
            self.q_9554.pop_front().unwrap_or((0, 0xabc0))
        }
        fn nv018999rm(
            &mut self,
            dev: ObjHandle,
            map_ctx: ObjHandle,
            out_ptr: ObjHandle,
            arg5_out: &mut u64,
            out_flags: u32,
            kind_code: u32,
        ) -> u32 {
            self.push(
                Op::Map18999,
                &[dev, map_ctx, out_ptr, out_flags as u64, kind_code as u64],
            );
            if let Some(v) = self.q_arg5_write.pop_front() {
                *arg5_out = v;
            }
            self.q_18999_st.pop_front().unwrap_or(0)
        }
        fn nv029562rm(&mut self, out_ptr: ObjHandle) {
            self.push(Op::Map9562, &[out_ptr]);
        }
        fn nv029558rm(&mut self, out_ptr: ObjHandle) {
            self.push(Op::Map9558, &[out_ptr]);
        }
        fn slot_2a8_call(
            &mut self,
            dev: ObjHandle,
            table: ObjHandle,
            rdx: u64,
            rcx: u64,
            r8: u64,
            r9: u32,
        ) -> u32 {
            self.push(Op::Slot2a8, &[dev, table, rdx, rcx, r8, r9 as u64]);
            self.q_2a8_st.pop_front().unwrap_or(0)
        }
        fn nv029561rm(&mut self, dev: ObjHandle, arg3: u64) -> u64 {
            self.push(Op::Unm9561, &[dev, arg3]);
            0x9561
        }
        fn nv019007rm_unmap(
            &mut self,
            cur_dev: ObjHandle,
            rsi_chain: ObjHandle,
            prep_token: u64,
            aligned_addr: u64,
            arg3: u64,
            r9: u32,
            stack_a7: u64,
        ) -> u32 {
            self.push(
                Op::Unm9007,
                &[cur_dev, rsi_chain, prep_token, aligned_addr, arg3, stack_a7],
            );
            let _ = r9;
            self.q_9007_st.pop_front().unwrap_or(0)
        }
        fn inst_slot_690(
            &mut self,
            dev: ObjHandle,
            table: ObjHandle,
            arg4: u64,
            arg5: u64,
            arg6: u32,
            r9: u32,
        ) -> u32 {
            self.push(Op::I690, &[dev, table, arg4, arg5, arg6 as u64, r9 as u64]);
            self.q_690_st.pop_front().unwrap_or(0)
        }
        fn inst_slot_480(&mut self, dev: ObjHandle, table: ObjHandle) -> u64 {
            self.push(Op::I480, &[dev, table]);
            self.q_480.pop_front().unwrap_or(0)
        }
        fn inst_slot_478(&mut self, dev: ObjHandle, table: ObjHandle, rdx: u64) -> u32 {
            self.push(Op::I478, &[dev, table, rdx]);
            self.q_478_st.pop_front().unwrap_or(0)
        }
        fn nv029580rm(&mut self, memdesc_token: ObjHandle, esi: u32, edx: u32) -> u64 {
            self.push(Op::I9580, &[memdesc_token, esi as u64, edx as u64]);
            self.q_phys.pop_front().unwrap_or(0)
        }
        fn nv029593rm(&mut self, cur_dev: ObjHandle, arg3: ObjHandle) -> ObjHandle {
            self.push(Op::I9593, &[cur_dev, arg3]);
            self.q_9593.pop_front().unwrap_or(0x7777)
        }
        fn inst_sub_slot_2f8(
            &mut self,
            cur_dev: ObjHandle,
            table: ObjHandle,
            rdx: ObjHandle,
            arg4: u64,
            arg5: u64,
            arg6: u32,
        ) {
            self.push(Op::Sub2f8, &[cur_dev, table, rdx, arg4, arg5, arg6 as u64]);
        }
        fn nv029622rm(&mut self, cur_dev: ObjHandle, arg3: ObjHandle, edx: u32) {
            self.push(Op::I9622, &[cur_dev, arg3, edx as u64]);
        }
        fn inst_sub_slot_2b0(&mut self, cur_dev: ObjHandle, table: ObjHandle, arg3: ObjHandle) {
            self.push(Op::Sub2b0, &[cur_dev, table, arg3]);
        }
    }

    impl BusApertureRmHal for MockHal {
        fn nv040628rm(&mut self, dev: ObjHandle) -> u32 {
            self.push(Op::S40628, &[dev]);
            self.v_628
        }
        fn nv040637rm(&mut self, dev: ObjHandle) -> bool {
            self.push(Op::S40637, &[dev]);
            self.v_637
        }
        fn nv029576rm(&mut self, arg3: ObjHandle, dev: ObjHandle) -> ObjHandle {
            self.push(Op::S29576, &[arg3, dev]);
            self.q_9576.pop_front().unwrap_or(arg3)
        }
        fn nv019021rm(&mut self, md: ObjHandle, sel: u32) {
            self.push(Op::S19021, &[md, sel as u64]);
        }
        fn nv031175rm(&mut self, tree: ObjHandle, attach_token: u64) -> u32 {
            self.push(Op::S31175, &[tree, attach_token]);
            let st = self
                .q_31175
                .pop_front()
                .unwrap_or(if tree == 0 { 0x40 } else { 0 });
            if tree != 0 && st == 0 {
                self.tree_attached.insert(tree, attach_token != 0);
            }
            st
        }
        fn nv031176rm(&mut self, tree: ObjHandle, start_va: u64, end_va: u64, ecx: u32) -> u32 {
            self.push(Op::S31176, &[tree, start_va, end_va, ecx as u64]);
            self.q_31176.pop_front().unwrap_or(0)
        }
        fn nv031149rm(&mut self, obj_field_08: ObjHandle, key: u32) -> ObjHandle {
            self.push(Op::S31149, &[obj_field_08, key as u64]);
            self.q_31149.pop_front().unwrap_or(0x1490)
        }
        fn update_iface_slot_260(&mut self, dev: ObjHandle, arg3: ObjHandle) -> u32 {
            self.push(Op::Up260, &[dev, arg3]);
            self.q_260.pop_front().unwrap_or(0)
        }
        fn nv029587rm(&mut self, arg3: ObjHandle) -> u32 {
            self.push(Op::S29587, &[arg3]);
            self.q_29587.pop_front().unwrap_or(0)
        }
        fn update_slot_338(&mut self, dev: ObjHandle, vt: ObjHandle) -> (u32, u64) {
            self.push(Op::Up338, &[dev, vt]);
            self.q_338.pop_front().unwrap_or((0, 0))
        }
        fn nv031163rm(
            &mut self,
            tree: ObjHandle,
            start_va: u64,
            end_va: u64,
            ctx: &UpdateVmmCtx,
        ) -> u32 {
            self.push(Op::S31163, &[tree, start_va, end_va]);
            self.vmm_ctxs.push(*ctx);
            self.q_31163.pop_front().unwrap_or(0)
        }
        fn update_slot_340(&mut self, dev: ObjHandle, vt: ObjHandle, out58: u64) {
            self.push(Op::Up340, &[dev, vt, out58]);
        }
        fn nv033164rm(&mut self) {
            self.push(Op::Flush33164, &[]);
        }
        fn nv029564rm(&mut self, p_a50: ObjHandle) -> u32 {
            self.push(Op::S29564, &[p_a50]);
            self.q_29564.pop_front().unwrap_or(2)
        }
        fn update_slot_410(&mut self, dev: ObjHandle, vt: ObjHandle, mode: u32) {
            self.push(Op::Up410, &[dev, vt, mode as u64]);
        }
        fn nv022019rm_update(
            &mut self,
            cur: ObjHandle,
            _idx: u32,
            rsi_chain: ObjHandle,
            rdx_a68: u64,
            ecx_a64: u32,
            r8: u32,
            r9: u32,
            stack7: u64,
        ) {
            self.push(
                Op::Tlb22019,
                &[
                    cur,
                    rsi_chain,
                    rdx_a68,
                    ecx_a64 as u64,
                    r8 as u64,
                    r9 as u64,
                    stack7,
                ],
            );
        }
        fn chain_update_rsi(&mut self, cur: ObjHandle) -> ObjHandle {
            self.dev(cur).upd_rsi
        }
        fn update_field_a68(&mut self, cur: ObjHandle, _idx: usize) -> u64 {
            self.dev(cur).upd_a68
        }
        fn update_field_a64(&mut self, cur: ObjHandle, _idx: usize) -> u32 {
            self.dev(cur).upd_a64
        }
        fn bar1_alloc_slot_70(
            &mut self,
            alloc_obj: ObjHandle,
            bit_mask: u32,
            r9_lim: u64,
            alloc_flags: u32,
        ) -> (u32, ObjHandle) {
            self.push(
                Op::BSlot70,
                &[alloc_obj, bit_mask as u64, r9_lim, alloc_flags as u64],
            );
            self.q_bar70.pop_front().unwrap_or((0, 0x7001))
        }
        fn bar1_slot_f0(&mut self, p1: ObjHandle) -> ObjHandle {
            self.push(Op::BSlotF0, &[p1]);
            self.q_bar_f0.pop_front().unwrap_or(0xa110)
        }
        fn bar1_alloc2_slot_48(&mut self, alloc2: ObjHandle, rdx_lim: u64) -> u32 {
            self.push(Op::BSlot48, &[alloc2, rdx_lim]);
            self.q_bar48.pop_front().unwrap_or(0)
        }
        fn bar1_slot_180(&mut self, dev: ObjHandle, bus_hal: ObjHandle, rdx: u32) -> u64 {
            self.push(Op::BSlot180, &[dev, bus_hal, rdx as u64]);
            self.q_bar180.pop_front().unwrap_or(0xffff_ffff)
        }
        fn bar1_dvsr(
            &mut self,
            alloc2: ObjHandle,
            s34: &mut u32,
            s40: &mut u64,
            s38: &mut u64,
            out: &mut Bar1DvsrOut,
        ) -> u32 {
            self.push(Op::BDvsr, &[alloc2, *s34 as u64, *s40, *s38]);
            if let Some((st, ns38, f0, f8)) = self.q_dvsr.pop_front() {
                *s38 = ns38;
                out.p = 0xd00d;
                out.f0 = f0;
                out.f8 = f8;
                st
            } else {
                out.p = 0xd00d;
                out.f0 = *s40;
                out.f8 = s40.wrapping_add(*s38).wrapping_sub(1);
                0
            }
        }
        fn bar1_slot_2c0(
            &mut self,
            dev: ObjHandle,
            bus_hal: ObjHandle,
            bar_idx: u32,
            slot_18: &mut ObjHandle,
        ) {
            self.push(Op::BSlot2c0, &[dev, bus_hal, bar_idx as u64]);
            // Models _nv013800rm (`0xd29c7` mov qword [entry+0x18], 0).
            *slot_18 = 0;
        }
        fn bar1_slot_518(&mut self, cur: ObjHandle, table: ObjHandle) {
            self.push(Op::BSlot518, &[cur, table]);
        }
        fn bar1_tbl_1f28_170(&mut self, _dev: ObjHandle) -> ObjHandle {
            0x1f28170
        }
        fn bar1_slot_2a8_first(&mut self, dev: ObjHandle, rsi_t: ObjHandle) -> ObjHandle {
            self.push(Op::B2a8First, &[dev, rsi_t]);
            self.q_first_2a8.pop_front().unwrap_or(0x2a80001)
        }
        fn bar1_handle_field_28(&mut self, _handle: ObjHandle) -> u64 {
            self.h28_val
        }
        fn bar1_slot_2a0_map(
            &mut self,
            dev: ObjHandle,
            bus_hal: ObjHandle,
            handle: ObjHandle,
            out0: &mut u64,
            out1: &mut u64,
        ) -> u32 {
            self.push(Op::B2a0, &[dev, bus_hal, handle, *out0, *out1]);
            if let Some((st, n0, n1)) = self.q_bar_2a0.pop_front() {
                *out0 = n0;
                *out1 = n1;
                st
            } else {
                0
            }
        }
        fn bar1_slot_2a8_second(
            &mut self,
            dev: ObjHandle,
            bus_hal: ObjHandle,
            handle: ObjHandle,
            out0: u64,
            out1: u64,
            r9: u32,
        ) {
            self.push(
                Op::B2a8Second,
                &[dev, bus_hal, handle, out0, out1, r9 as u64],
            );
        }
        fn bar1_slot_2c8(&mut self, bus_hal: ObjHandle, dev: ObjHandle) -> u32 {
            self.push(Op::BSlot2c8, &[bus_hal, dev]);
            self.q_bar_2c8.pop_front().unwrap_or(0)
        }
        fn nv013969rm(&mut self, dev: ObjHandle, bus_token: ObjHandle) {
            self.push(Op::B13969, &[dev, bus_token]);
        }
        fn bar1_info_45b0_of(&mut self, owner_dev: ObjHandle) -> u64 {
            self.push(Op::BInfo45b0, &[owner_dev]);
            self.rep45_q.pop_front().unwrap_or(0x450000)
        }
        fn bar1_write_sibling_info(&mut self, cur_sib: ObjHandle, base: u64, val_45b8: u64) {
            self.push(Op::BWriteSib, &[cur_sib, base, val_45b8]);
        }
        fn bar1_slot_88(
            &mut self,
            p1: ObjHandle,
            lim_clamped: u64,
            flag_arg7: u64,
            out_45b0: &mut u64,
        ) -> u32 {
            self.push(Op::BSlot88, &[p1, lim_clamped, flag_arg7, *out_45b0]);
            if let Some((st, nb)) = self.q_bar_88.pop_front() {
                *out_45b0 = nb;
                st
            } else {
                *out_45b0 = 0xbb00;
                0
            }
        }
    }

    fn inst_dev_state() -> KeplerDeviceState {
        KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        }
    }

    fn map_args() -> MapFbApertureArgs {
        MapFbApertureArgs {
            dev: 100,
            arg3: 0x333,
            arg4: 0x444,
            arg6: 0x666,
            arg6_pointee: 0x99,
            flags: 0,
            arg8: 1,
        }
    }

    #[test]
    fn instblk_mmio_happy_writes_exact_order_values_and_brackets() {
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 0,
            ..Default::default()
        };
        let info = KeplerBusInfo {
            field_e38: 0x123456789,
            flag_ec9: 0,
            ..Default::default()
        };
        let mem = KeplerMemDesc {
            kind_68: 1,
            field_6c: 1,
            field_74: 1,
            field_80: 0,
        };
        let args = InitInstBlkArgs {
            dev: 100,
            arg3: 0,
            arg4: 0xdead,
            arg5: 0x000012abcdeff001,
            arg6: 0x77,
        };
        hal.q_480.extend([0x1111_2222_3333_4444, 0x5678]);
        hal.q_478_st.extend([0, 0]);
        hal.q_phys
            .extend([0x0000_1a2b_0000_0000, 0x0000_0008_1234_5678]);

        let r = bus_init_instblk_gk104(
            &mut io,
            &mut hal,
            &inst_dev_state(),
            &bus,
            &info,
            &mem,
            &args,
        );
        assert_eq!(r, Ok(NvStatus(NV_OK)));
        assert_eq!(
            io.log,
            vec![
                RegEv::Write(0x23b51319, 0xcdefffff),
                RegEv::Write(0x23b5131d, 0x000000ab),
                RegEv::Write(0x23b51315, 0x0000002b),
                RegEv::Write(0x23b51311, 0x12345007),
            ]
        );
        assert_eq!(io.regs.get(&0x23b51311), Some(&0x12345007));
        assert_eq!(
            hal.calls,
            vec![
                ev(Op::I480, &[100, 0x170]),
                ev(Op::I478, &[100, 0x170, 0x123450000]),
                ev(Op::I480, &[100, 0x170]),
                ev(Op::I9580, &[0xdead, 1, 0]),
                ev(Op::I9580, &[0xdead, 1, 0]),
                ev(Op::I478, &[100, 0x170, 0x1111_2222_3333_4444]),
            ]
        );
    }

    #[test]
    fn instblk_mmio_aperture_volatile_and_error_paths() {
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 0,
            ..Default::default()
        };
        let info = KeplerBusInfo {
            field_e38: 0x123456789,
            ..Default::default()
        };
        let args = InitInstBlkArgs {
            dev: 100,
            arg3: 0,
            arg4: 0xdead,
            arg5: 0x1000,
            arg6: 0,
        };

        // kind=2 -> ap_bits 0, volatile false even with field_6c=1.
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        let mem = KeplerMemDesc {
            kind_68: 2,
            field_6c: 1,
            field_74: 0,
            field_80: 1,
        };
        hal.q_480.extend([5, 0x5678]);
        hal.q_phys.extend([0, 0x12345678]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(io.writes()[3], (0x23b51311, 0x12345000));

        // kind=3 -> log 0x03fc0000 (ap=2), then field_80>1 log 0x0f1b0000 and kind!=1,2 log 0x0f220000.
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        let mem2 = KeplerMemDesc {
            kind_68: 3,
            field_6c: 1,
            field_74: 0,
            field_80: 2,
        };
        hal.q_480.extend([5, 0x5678]);
        hal.q_phys.extend([0, 0x12345678]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem2,
                &args
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(io.writes()[3], (0x23b51311, 0x12345002));
        let logs: Vec<u64> = hal
            .calls
            .iter()
            .filter(|c| c.op == Op::Log)
            .map(|c| c.args[1])
            .collect();
        assert_eq!(logs, vec![0x03fc_0000, 0x0f1b_0000, 0x0f22_0000]);

        // First slot 0x478 fails -> 0x3891000 log, trace509, NO MMIO writes.
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        hal.q_480.push_back(0x55);
        hal.q_478_st.push_back(0x40);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(0x40))
        );
        assert!(io.log.is_empty());
        assert_eq!(hal.calls.last(), Some(&ev(Op::Tr509, &[0x40])));

        // Second slot 0x478 fails after all 4 writes -> 0x3961000 log and writes remain (no rollback).
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        hal.q_480.extend([9, 0x5678]);
        hal.q_478_st.extend([0, 0x53]);
        hal.q_phys.extend([0, 0x8000_0000]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(0x53))
        );
        assert_eq!(io.writes().len(), 4);
        assert_eq!(hal.calls.last(), Some(&ev(Op::Tr509, &[0x53])));

        // Injected RegisterIo transport error on 3rd write (index 2): first two writes logged, aborts before PDB words.
        let mut io = MockIo::new();
        io.fail_write_at = Some((2, NvStatus(0xffff)));
        let mut hal = MockHal::new();
        hal.q_480.extend([9, 0x5678]);
        hal.q_478_st.extend([0, 0]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem,
                &args
            ),
            Err(NvStatus(0xffff))
        );
        assert_eq!(io.writes(), vec![(0x23b51319, 0x1fff), (0x23b5131d, 0)]);
        assert_eq!(hal.calls.iter().filter(|c| c.op == Op::I9580).count(), 1);
        assert_eq!(hal.calls.last(), Some(&ev(Op::I478, &[100, 0x170, 9])));

        // flag_8d7 != 0 branch -> slot 0x690 direct return.
        let bus2 = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 1,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.q_690_st.push_back(0x56);
        let mut io = MockIo::new();
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus2,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(0x56))
        );
        assert_eq!(
            hal.calls,
            vec![ev(Op::I690, &[100, 0x170, 0xdead, 0x1000, 0, 0])]
        );
        assert!(io.log.is_empty());
    }

    #[test]
    fn instblk_single_pass_and_skip_branch() {
        let info = KeplerBusInfo {
            flag_ec9: 1,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            ..Default::default()
        };
        let mem = KeplerMemDesc::default();
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        let args = InitInstBlkArgs {
            dev: 100,
            arg3: 0xbeef,
            arg4: 0x111,
            arg5: 0x222,
            arg6: 0x33,
        };
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(
            hal.calls,
            vec![
                evl(Op::S631, &[100, 0, 0, 1], LABEL_INSTBLK),
                ev(Op::I9593, &[100, 0xbeef]),
                ev(Op::Sub2f8, &[100, 0x1fb0100, 0x7777, 0x111, 0x222, 0x33]),
                ev(Op::I9622, &[100, 0xbeef, 1]),
                ev(Op::Sub2b0, &[100, 0x1fb0100, 0xbeef]),
                evl(Op::S631, &[100, 0, 0, 0], LABEL_INSTBLK),
            ]
        );
        assert!(io.log.is_empty());

        // Non-0x20 class, query_551 false -> loop_flag=0 and mask != 0 so inactive device is skipped.
        let mut hal = MockHal::new();
        hal.class_mask = 0x02;
        hal.devs[0].active120 = false;
        hal.devs[0].flag_ab3 = 0;
        let ds = KeplerDeviceState {
            class_index_d04: 4,
            ..Default::default()
        };
        hal.q551.push_back(false);
        assert_eq!(
            bus_init_instblk_gk104(&mut io, &mut hal, &ds, &bus, &info, &mem, &args),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal.calls.iter().any(|c| c.op == Op::I9593));
        assert_eq!(
            hal.calls[hal.calls.len() - 1],
            evl(Op::S631, &[100, 0, 0, 0], LABEL_INSTBLK)
        );
    }

    #[test]
    fn instblk_multi_gpu_cursor_sequence_and_0x1arollback() {
        // mask = rol(0xfffffffe,0)&6 = 6; initial cur_dev = primary(100), then S586 keys 2,3 -> handles 200,300.
        let mut hal = MockHal::new();
        hal.class_mask = 0x06;
        hal.q551.push_back(true);
        let ds = KeplerDeviceState {
            class_index_d04: 3,
            ..Default::default()
        };
        let info = KeplerBusInfo {
            flag_ec9: 0,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            ..Default::default()
        };
        let mem = KeplerMemDesc::default();
        let mut io = MockIo::new();
        let args = InitInstBlkArgs {
            dev: 100,
            arg3: 0xbeef,
            arg4: 0x111,
            arg5: 0x222,
            arg6: 0x33,
        };
        assert_eq!(
            bus_init_instblk_gk104(&mut io, &mut hal, &ds, &bus, &info, &mem, &args),
            Ok(NvStatus(NV_OK))
        );
        let cursors: Vec<(u64, u64)> = hal
            .calls
            .iter()
            .filter(|c| c.op == Op::S586)
            .map(|c| (c.args[0], c.args[1]))
            .collect();
        assert_eq!(cursors, vec![(6, 0), (6, 2), (6, 3)]);
        let devs_seen: Vec<u64> = hal
            .calls
            .iter()
            .filter(|c| c.op == Op::I9593)
            .map(|c| c.args[0])
            .collect();
        assert_eq!(devs_seen, vec![100, 200, 300]);
        assert_eq!(
            hal.calls[hal.calls.len() - 2..],
            vec![
                ev(Op::S635, &[100, 1]),
                evl(Op::S631, &[100, 1, 0, 0], LABEL_INSTBLK),
            ]
        );

        // Failure on 2nd device's nv029593rm -> 0x1a and exact rollback, no 3rd device body.
        let mut hal2 = MockHal::new();
        hal2.class_mask = 0x06;
        hal2.q551.push_back(true);
        hal2.q_9593.extend([0x7777, 0]);
        let info2 = KeplerBusInfo::default();
        let mut io2 = MockIo::new();
        assert_eq!(
            bus_init_instblk_gk104(&mut io2, &mut hal2, &ds, &bus, &info2, &mem, &args),
            Ok(NvStatus(NV_ERR_INSUFFICIENT_RESOURCES))
        );
        assert_eq!(
            hal2.calls[hal2.calls.len() - 2..],
            vec![
                ev(Op::S635, &[100, 1]),
                evl(Op::S631, &[100, 1, 0, 0], LABEL_INSTBLK),
            ]
        );
        let devs2: Vec<u64> = hal2
            .calls
            .iter()
            .filter(|c| c.op == Op::I9593)
            .map(|c| c.args[0])
            .collect();
        assert_eq!(devs2, vec![100, 200]);
    }

    #[test]
    fn map_single_pass_ok_and_flag_assert_no_mismatch() {
        // class 0x20, count=1, flags=0 -> single pass local_1c=0, one device, returns 0 after group unlock (0,0,0) and S635(saved).
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        let bus = KeplerBusState {
            hal_table_170: 0x7770,
            ..Default::default()
        };
        hal.q_arg5_write.push_back(0xdead_beef_0000_1000);
        let mut a5 = 0u64;
        assert_eq!(
            bus_map_fb_aperture_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus,
                &map_args(),
                &mut a5
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(a5, 0xdead_beef_0000_1000);
        assert!(io.log.is_empty());
        assert_eq!(
            hal.calls,
            vec![
                ev(Op::S551, &[100]),
                ev(Op::Slot5e0, &[100, 0x7770]),
                ev(Op::S604, &[100]),
                ev(Op::S635, &[100, 0]),
                evl(Op::S631, &[100, 0, 0, 1], LABEL_MAP),
                ev(Op::Slot5e0, &[100, 0x1fb0100]),
                // _nv008822rm internals: S551, S604 (count=1), map_sub_1fd0=0 -> default path, f74=0 -> +0x10, nv029554rm, nv018999rm(flags=0x10, kind=0xffffffff), S635
                ev(Op::S551, &[100]),
                ev(Op::S604, &[100]),
                ev(Op::Map9554, &[0x333, 100, 0x444, 0x99, 0x666]),
                ev(Op::Map18999, &[100, 0x5555, 0xabc0, 0x10, 0xffff_ffff]),
                ev(Op::Map9562, &[0xabc0]),
                ev(Op::Map9558, &[0xabc0]),
                ev(Op::S635, &[100, 0]), // saved_q false -> esi=0 (helper cleanup)
                evl(Op::S631, &[100, 0, 0, 0], LABEL_MAP),
                ev(Op::S635, &[100, 0]), // outer restore saved_lock=false
            ]
        );
    }

    #[test]
    fn map_slot1e8_flags_and_early_return_without_unlock() {
        // Directly test private _nv008822rm flag packing with slot 0x1c0 true and 0x1e8 returning kind=0x123.
        let mut hal = MockHal::new();
        hal.devs[0].sub1fd0 = 0x555;
        hal.devs[0].slot1c0 = true;
        hal.f74 = 0;
        hal.slot_1e8_st.push_back((0, 0x123));
        let mut a5 = 0x111u64;
        let st = map_one_device_gk104(
            &mut hal, 100, 0x333, 0x777, 0x444, &mut a5, 0x99, 0x666, 0x46, 0x99,
        );
        assert_eq!(st, 0);
        let m189 = hal.calls.iter().find(|c| c.op == Op::Map18999).unwrap();
        assert_eq!(
            *m189,
            ev(Op::Map18999, &[100, 0x777, 0xabc0, 0x1c010, 0x123])
        );

        // flags=0x18 (both 0x8 and 0x10) logs 0x14d60000 and only sets bit 0 (skips bit 1).
        let mut hal2 = MockHal::new();
        hal2.f74 = 1;
        let mut a5b = 0u64;
        assert_eq!(
            map_one_device_gk104(
                &mut hal2, 100, 0x333, 0x777, 0x444, &mut a5b, 0x99, 0x666, 0x18, 1
            ),
            0
        );
        assert_eq!(
            hal2.calls
                .iter()
                .find(|c| c.op == Op::Map18999)
                .unwrap()
                .args[3],
            0x1
        );
        assert!(hal2
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x14d6_0000));

        // arg8 == 0 with sub1fd0 present and slot1c0 true -> returns 0x1f and SKIPS final S635(dev, saved_q).
        let mut hal3 = MockHal::new();
        hal3.devs[0].sub1fd0 = 0x555;
        hal3.devs[0].slot1c0 = true;
        let mut a5c = 0u64;
        assert_eq!(
            map_one_device_gk104(&mut hal3, 100, 0x333, 0x777, 0x444, &mut a5c, 0x99, 0x666, 0, 0),
            0x1f
        );
        assert!(!hal3.calls.iter().any(|c| c.op == Op::S635));
        assert!(hal3
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x14b6_0000));

        // slot 0x1e8 status error -> returns status and skips final S635; calls trace509.
        let mut hal4 = MockHal::new();
        hal4.devs[0].sub1fd0 = 0x555;
        hal4.devs[0].slot1c0 = true;
        hal4.slot_1e8_st.push_back((0x63, 0));
        let mut a5d = 0u64;
        assert_eq!(
            map_one_device_gk104(&mut hal4, 100, 0x333, 0x777, 0x444, &mut a5d, 0x99, 0x666, 0, 5),
            0x63
        );
        assert!(!hal4.calls.iter().any(|c| c.op == Op::S635));
        assert_eq!(hal4.calls.last(), Some(&ev(Op::Tr509, &[0x63])));

        // nv029554rm create failure -> runs S635(dev, saved_q) and returns create status without calling 0x18999.
        let mut hal5 = MockHal::new();
        hal5.q_9554.push_back((0x51, 0));
        let mut a5e = 0u64;
        assert_eq!(
            map_one_device_gk104(&mut hal5, 100, 0x333, 0x777, 0x444, &mut a5e, 0x99, 0x666, 0, 1),
            0x51
        );
        assert_eq!(hal5.calls.last(), Some(&ev(Op::S635, &[100, 0])));
        assert!(!hal5.calls.iter().any(|c| c.op == Op::Map18999));
    }

    #[test]
    fn map_multi_device_rollback_exact_sequence() {
        let ds = KeplerDeviceState {
            class_index_d04: 4,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.primary_handle = 300; // cf4(300) = 4; rol(0xfffffffe, 4) & 0x0f = 0x0f
        hal.class_mask = 0x0f;
        // S551 order: outer saved_lock=true; pass1 query551=true (loop path); helper#1 false; helper#2 false; pass2 loop2_flag=false.
        hal.q551.extend([true, true, false, false, false]);
        hal.q_arg5_write.extend([0xaaaa000, 0xaaaa000]);
        hal.q_18999_st.extend([0, 0x1f]); // first map OK, second map fails 0x1f
        hal.q_2a8_st.push_back(0x44); // rollback unmap failure logged and ignored

        let mut io = MockIo::new();
        let bus = KeplerBusState {
            hal_table_170: 0x7770,
            ..Default::default()
        };
        let mut a5 = 0u64;
        let r = bus_map_fb_aperture_gk104(&mut io, &mut hal, &ds, &bus, &map_args(), &mut a5);
        assert_eq!(r, Ok(NvStatus(0x1f)));
        assert!(io.log.is_empty());

        // Slot 0x2a8 rollback unmap must be called ONLY on cur2=200 (cf4=2 bit set in ebx_acc=4),
        // with rcx=saved_u64=0xaaaa000 and r9=0x20, and its 0x44 error must be logged with code 0x11cd1000.
        let s2a8: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::Slot2a8).collect();
        assert_eq!(s2a8.len(), 1);
        assert_eq!(
            *s2a8[0],
            ev(Op::Slot2a8, &[200, 0x1fb0200, 0x333, 0xaaaa000, 0x99, 0x20])
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x11cd_1000 && c.args[2] == 1));
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x11ba_1200));

        // Final two calls: group unlock (1,0,0) with NO trailing S635(saved_lock), returning original 0x1f.
        assert_eq!(
            hal.calls[hal.calls.len() - 1],
            evl(Op::S631, &[100, 1, 0, 0], LABEL_MAP)
        );
        // Earlier `_nv023635rm(arg1, saved_lock=true)` before pass 2 ran exactly once after failure.
        let s635_restore = hal
            .calls
            .iter()
            .filter(|c| c.op == Op::S635 && c.args[0] == 100 && c.args[1] == 1)
            .count();
        assert_eq!(s635_restore, 2); // one S635(arg1,1) after Failed when local_1c=1, plus outer S635(arg1, saved_lock=1)
    }

    #[test]
    fn map_arg5_mismatch_logs_and_continues_to_exhaustion() {
        let ds = KeplerDeviceState {
            class_index_d04: 4,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.primary_handle = 300;
        hal.class_mask = 0x0f;
        // saved_lock=false, pass1 query551=true; all inner helper S551s default false; loop exhausts.
        hal.q551.extend([false, true]);
        hal.q_arg5_write.extend([0x1111000, 0x2222000]); // two bodies then mismatch on 2nd
        hal.q_18999_st.extend([0, 0]);
        let mut io = MockIo::new();
        let bus = KeplerBusState {
            hal_table_170: 0x7770,
            ..Default::default()
        };
        let mut a5 = 0u64;
        assert_eq!(
            bus_map_fb_aperture_gk104(&mut io, &mut hal, &ds, &bus, &map_args(), &mut a5),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x11a6_0000));
        assert!(!hal.calls.iter().any(|c| c.op == Op::Slot2a8)); // no rollback on success
        assert_eq!(
            hal.calls[hal.calls.len() - 3..],
            vec![
                ev(Op::S635, &[100, 1]), // d62d8 exhaustion path
                evl(Op::S631, &[100, 1, 0, 0], LABEL_MAP),
                ev(Op::S635, &[100, 0]), // restore saved_lock=false
            ]
        );
    }

    #[test]
    fn map_early_flags_and_count_gt1_0xa0branch() {
        let mut hal = MockHal::new();
        hal.gpu_count = 3;
        let bus = KeplerBusState {
            hal_table_170: 0x7770,
            ..Default::default()
        };
        let mut args = map_args();
        args.flags = 0x101; // bit 0 set -> logs 0x11790000; 0xa0 mask clear -> count>1 branch sets flags|=0x20 and S635(1)
        let mut io = MockIo::new();
        let mut a5 = 0u64;
        assert_eq!(
            bus_map_fb_aperture_gk104(&mut io, &mut hal, &inst_dev_state(), &bus, &args, &mut a5),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x1179_0000));
        // 4th call after S551, Log, Tr507, Slot5e0: S604 then S635(100, 1) (not S635(100, 0)).
        let s635: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::S635).collect();
        assert_eq!(s635[0], &ev(Op::S635, &[100, 1]));
        assert!(io.log.is_empty());
    }

    #[test]
    fn unmap_happy_aligned_and_arg3_null_log() {
        let mut io = MockIo::new();
        let mut hal = MockHal::new();
        hal.gpu_count = 2;
        // flags & 0xa0 == 0 and count>1 -> S635(1) branch (skips S635(0)).
        let args = UnmapFbApertureArgs {
            dev: 100,
            arg3: 0,
            addr: 0x1234_5678_9abc,
            flags: 0,
        };
        assert_eq!(
            bus_unmap_fb_aperture_gk104(&mut io, &mut hal, &inst_dev_state(), &args),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x11e5_0000));
        assert!(hal.calls.iter().any(|c| c.op == Op::S635 && c.args[1] == 1));
        // arg3 == 0 still calls nv019007rm with r8=arg3=0 and aligned rcx; slot 5e0 default 0x5555 != 0.
        let u9007: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::Unm9007).collect();
        assert_eq!(u9007.len(), 1);
        assert_eq!(
            *u9007[0],
            ev(
                Op::Unm9007,
                &[100, 0x1fc8100, 0x9561, 0x1234_5678_9000, 0, 0]
            )
        );
        assert_eq!(
            hal.calls[hal.calls.len() - 2..],
            vec![
                evl(Op::S631, &[100, 0, 0, 0], LABEL_UNMAP),
                ev(Op::S635, &[100, 0]),
            ]
        );
        assert!(io.log.is_empty());
    }

    #[test]
    fn unmap_error_null_subobj_and_multi_pass_rollback_order() {
        // slot 5e0 returns 0 -> status 0xffff, log 0x12131200 with edx=cur_dev.cf4, rcx=aligned addr.
        let mut hal = MockHal::new();
        hal.q_sub5e0.push_back(0);
        let mut io = MockIo::new();
        let args = UnmapFbApertureArgs {
            dev: 100,
            arg3: 0x555,
            addr: 0x8888,
            flags: 0x20,
        };
        assert_eq!(
            bus_unmap_fb_aperture_gk104(&mut io, &mut hal, &inst_dev_state(), &args),
            Ok(NvStatus(0xffff))
        );
        assert!(hal.calls.iter().any(|c| c.op == Op::Log
            && c.args[1] == 0x1213_1200
            && c.args[2] == 0
            && c.args[3] == 0x8000));
        assert_eq!(
            hal.calls[hal.calls.len() - 3..],
            vec![
                evl(Op::S631, &[100, 0, 0, 0], LABEL_UNMAP),
                hal.calls[hal.calls.len() - 2].clone(),
                ev(Op::S635, &[100, 0]),
            ]
        );

        // Multi-pass loop_flag=1: mask = rol(0xfffffffe, cf4(primary=100)=0) & class_mask(0x06) = 6.
        // cur_dev initial = primary = 100 (processed first, OK). S586(6,0) -> key2 -> handle 200 (2nd, FAIL).
        // loop_flag=1 error branch: S635(1) -> S631(1,0,0) -> Log(0x12131200) -> S635(saved_lock) -> return st (0x53). No 3rd device!
        let mut hal2 = MockHal::new();
        hal2.class_mask = 0x06;
        hal2.q551.extend([true, true]); // outer saved_lock=true; setup query551=true
        hal2.q_9007_st.extend([0, 0x53]);
        let ds = KeplerDeviceState {
            class_index_d04: 5,
            ..Default::default()
        };
        let args2 = UnmapFbApertureArgs {
            dev: 100,
            arg3: 0x555,
            addr: 0x8888,
            flags: 0x20,
        };
        assert_eq!(
            bus_unmap_fb_aperture_gk104(&mut io, &mut hal2, &ds, &args2),
            Ok(NvStatus(0x53))
        );
        let unmaps: Vec<u64> = hal2
            .calls
            .iter()
            .filter(|c| c.op == Op::Unm9007)
            .map(|c| c.args[0])
            .collect();
        assert_eq!(unmaps, vec![100, 200]);
        let tail = &hal2.calls[hal2.calls.len() - 4..];
        assert_eq!(
            tail,
            [
                ev(Op::S635, &[100, 1]),
                evl(Op::S631, &[100, 1, 0, 0], LABEL_UNMAP),
                ev(Op::Log, &[0x0e4d_eadc, 0x1213_1200, 1, 0x8000]),
                ev(Op::S635, &[100, 1]),
            ]
        );
    }

    fn upd_desc_n() -> KeplerUpdateDesc {
        KeplerUpdateDesc {
            u32_08: 0xffff_ff00,
            u16_0c: 3,
            u16_0e: 0,
            u8_10: 0,
            u32_18: 0x0000_00f0,
            u32_1c: 0xffff_ff00,
            u16_20: 4,
            u16_22: 8,
            u8_24: 6,
            u32_100: 0xffff_ff00,
            u16_104: 8,
            u16_106: 4,
            u8_108: 2,
            u32_180: 0xffff_ffff,
            u16_184: 5,
            u16_186: 12,
            u32_1a4: 0,
            u16_1aa: 0,
        }
    }

    fn upd_table_n() -> Vec<u8> {
        let mut t = vec![0u8; 32];
        // i=0: en=0, val=10 (disabled, must be skipped even though value matches field 0xa)
        t[0] = 0;
        t[1] = 10;
        // i=1: en=1, val=7 (wrong value)
        t[2] = 1;
        t[3] = 7;
        // i=2: en=1, val=10 (first valid match -> slot10 = index 2)
        t[4] = 1;
        t[5] = 10;
        // key=7 -> table[key*2+1] = table[15] = 0x2a
        t[15] = 0x2a;
        t
    }

    fn upd_args(flags: u32) -> UpdateRmApertureArgs {
        UpdateRmApertureArgs {
            dev: 100,
            arg3: 0x3003,
            req_addr: 0x1234_5678,
            len: 0x4000,
            flags,
        }
    }

    fn upd_mem() -> KeplerMemDesc {
        KeplerMemDesc {
            kind_68: 1,
            field_6c: 1,
            field_74: 0,
            field_80: 0,
        }
    }

    #[test]
    fn update_len_and_early_flag_gates() {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            ..Default::default()
        };
        let obj = KeplerUpdateObj {
            kind_00: 0,
            field_08: 0x88,
            desc_token: 0x1000,
        };
        let uslots = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0x888,
            flag_ec8: 1,
        }];
        let mem = upd_mem();
        let io = &mut MockIo::new();
        let mut hal = MockHal::new();

        let mut a = upd_args(0);
        a.len = 0;
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem,
                &[],
                &[],
                &a
            ),
            Ok(NvStatus(0x1f))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10a6_2000 && c.args[2] == 0));
        assert!(!hal.calls.iter().any(|c| c.op == Op::S31175));

        hal.calls.clear();
        let mut a2 = upd_args(2);
        a2.len = 0x1001;
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem,
                &[],
                &[],
                &a2
            ),
            Ok(NvStatus(0x1f))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[2] == 0x1001));

        // flags=2 with flags&4==0 -> returns Ok immediately after idx0 queries, before nv029576rm/attach.
        hal.calls.clear();
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem,
                &[],
                &[],
                &upd_args(2)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal
            .calls
            .iter()
            .any(|c| c.op == Op::S29576 || c.op == Op::S31175));

        // len non-4k-aligned when flags&2 early-return would otherwise apply: length check comes first!
        let mut a3 = upd_args(2);
        a3.len = 3;
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem,
                &[],
                &[],
                &a3
            ),
            Ok(NvStatus(0x1f))
        );
    }

    #[test]
    fn update_branch_n_tpl_and_cleanup_exact() {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 0,
            ..Default::default()
        };
        let obj = KeplerUpdateObj {
            kind_00: 1,
            field_08: 0x88,
            desc_token: 0x1000,
        };
        let uslots = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0x888,
            flag_ec8: 1,
        }];
        let mem = upd_mem();
        let tbl = upd_table_n();
        let mut hal = MockHal::new();
        hal.q_260.push_back(7); // key = 7
        hal.q_29587.push_back(0x33);
        let io = &mut MockIo::new();

        // flags = 1 -> after main map & detach, flags&1 loop Case A runs once.
        let r = bus_update_rm_aperture_gk104(
            io,
            &mut hal,
            &ds,
            &bus,
            &uslots,
            &obj,
            &upd_desc_n(),
            &tbl,
            &mem,
            &[],
            &[],
            &upd_args(1),
        );
        assert_eq!(r, Ok(NvStatus(NV_OK)));
        assert_eq!(hal.vmm_ctxs.len(), 1);
        let ctx = hal.vmm_ctxs[0];
        assert_eq!(ctx.tpl, [0x8, 0x300, 0x2a0, 0x660]);
        assert_eq!(ctx.sel_token, 0x1000 + 0xb0); // slot10 = 2 -> _nv021938rm kind 2 -> +0xb0
        assert_eq!(ctx.key, 7);
        assert_eq!(ctx.node_fmt, 0x1490);
        assert_eq!(ctx.idx0, 0);
        assert_eq!(hal.tree_attached.get(&0x777), Some(&false));
        assert!(io.log.is_empty());

        // Must have called nv031176rm? No flags&4==0 -> S31163 called with (tree, start, end).
        let s163: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::S31163).collect();
        assert_eq!(
            s163,
            vec![&ev(Op::S31163, &[0x777, 0x1234_5000, 0x1234_9fff])]
        );
        // Case A flags&1 loop: one Tlb22019 on cur=100 with exact constants, no S586, unlock (0,1,0).
        let tlbs: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::Tlb22019).collect();
        assert_eq!(tlbs.len(), 1);
        assert_eq!(tlbs[0].args, [100, 0x250_250, 0xa6800, 0xa6400, 1, 0, 2, 0]);
        assert!(!hal.calls.iter().any(|c| c.op == Op::S586));
        assert_eq!(
            hal.calls[hal.calls.len() - 1],
            evl(Op::S631, &[100, 0, 1, 0], LABEL_UPDATE)
        );
    }

    #[test]
    fn update_branch_k_and_sel_kind0_and_table_cases() {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            ..Default::default()
        };
        let obj = KeplerUpdateObj {
            kind_00: 3,
            field_08: 0x88,
            desc_token: 0x2000,
        };
        let uslots = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0x888,
            flag_ec8: 0,
        }];
        let mem2 = KeplerMemDesc {
            kind_68: 2,
            field_6c: 0,
            field_74: 0,
            field_80: 0,
        };
        // Branch K desc: RMW1 u8_10=2, shift1 -> b=3, w0=6; pure AND mask 0xfffffffc at off0 -> w0=4.
        let desc = KeplerUpdateDesc {
            u32_08: 0xffff_ffff,
            u16_0c: 1,
            u16_0e: 0,
            u8_10: 2,
            u32_18: 0xffff_ffff,
            u32_1c: 0xffff_ffff,
            u16_20: 2,
            u16_22: 4,
            u8_24: 2,
            u16_1aa: 0,
            u32_1a4: 0xffff_fffc,
            u16_186: 8,
            u16_184: 1,
            u32_180: 0xffff_ffff,
            ..Default::default()
        };
        let mut tbl = vec![0u8; 16];
        tbl[3] = 0x11; // key=3 -> table[key*2+1] = table[7]? key=3 -> 3*2+1 = 7 -> set t[7]=0x11
        tbl[7] = 0x11;
        let mut hal = MockHal::new();
        hal.q_260.push_back(3);
        hal.q_29587.push_back(0x7);
        let io = &mut MockIo::new();
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &desc,
                &tbl,
                &mem2,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(NV_OK))
        );
        // field_val = (w1 & 0xffffffff) >> 2 = 0x44 >> 2 = 0x11 = 17. Make table entry i=1 val=0x11 (indices 2,3):
        let ctx = hal.vmm_ctxs[0];
        // entry i=1 had t[2]=0 -> no match; slot10 stayed flags&4=0 -> _nv021938rm(0) logs 0x00770000 and sel_token=0!
        assert_eq!(ctx.tpl[0], 4);
        assert_eq!(ctx.tpl[1], 0x44);
        assert_eq!(ctx.sel_token, 0);
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x0077_0000));
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10f7_0000)); // !vol (kind=2) and key!=1
        assert_eq!(hal.tree_attached.get(&0x777), Some(&false));

        // Match at i=1 -> slot10=1 -> sel kind 1 -> +0x70. Set t[2]=1, t[3]=0x11.
        let mut tbl2 = tbl.clone();
        tbl2[2] = 1;
        tbl2[3] = 0x11;
        let mut hal2 = MockHal::new();
        hal2.q_260.push_back(3);
        hal2.q_29587.push_back(0x7);
        let memk1 = KeplerMemDesc {
            kind_68: 1,
            field_6c: 1,
            ..Default::default()
        }; // vol=true -> skips 0x10f70000 even key!=1
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal2,
                &ds,
                &bus,
                &uslots,
                &obj,
                &desc,
                &tbl2,
                &memk1,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal2.vmm_ctxs[0].sel_token, 0x2000 + 0x70);
        assert!(!hal2
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10f7_0000));

        // count == 0 -> slot10=0 -> NULL and 0x00770000 log. Also test key==1 with !vol skips 0x10f70000 log.
        let mut d3 = desc;
        d3.u8_24 = 0;
        let mut hal3 = MockHal::new();
        hal3.q_260.push_back(1);
        hal3.q_29587.push_back(0x7);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal3,
                &ds,
                &bus,
                &uslots,
                &obj,
                &d3,
                &tbl,
                &mem2,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal3.vmm_ctxs[0].sel_token, 0);
        assert!(!hal3
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10f7_0000));
    }

    #[test]
    fn update_idx0_sel_and_flags4_nonfatal_error_and_clear_fail() {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 1,
            ..Default::default()
        }; // flag_8d7=1 skips 0x340
        let obj = KeplerUpdateObj {
            kind_00: 1,
            field_08: 0x88,
            desc_token: 0x1000,
        };
        let uslots = [
            KeplerUpdateSlot {
                field_e88: 0x777,
                field_ea0: 0x888,
                flag_ec8: 1,
            },
            KeplerUpdateSlot {
                field_e88: 0x778,
                field_ea0: 0x889,
                flag_ec8: 1,
            },
            KeplerUpdateSlot {
                field_e88: 0x779,
                field_ea0: 0x88a,
                flag_ec8: 1,
            },
        ];
        // idx0 selection: v_628 = 2, flags=8 (bit3 set) & !v_637 -> idx0 = 2 (uses uslots[2] tree 0x779, sel=1 even when mem.kind==2).
        let mut hal = MockHal::new();
        hal.v_628 = 2;
        let mem2 = KeplerMemDesc {
            kind_68: 2,
            ..Default::default()
        };
        let io = &mut MockIo::new();
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem2,
                &[],
                &[],
                &upd_args(8)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::S19021 && c.args[1] == 1)); // sel = 1
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::S31175 && c.args[0] == 0x779 && c.args[1] == 1));

        // v_637 = true forces idx0 = 0 -> kind_68==2 yields sel=2 when idx0==0.
        let mut hal0 = MockHal::new();
        hal0.v_628 = 2;
        hal0.v_637 = true;
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal0,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem2,
                &[],
                &[],
                &upd_args(8)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal0
            .calls
            .iter()
            .any(|c| c.op == Op::S19021 && c.args[1] == 2));

        // flags&4 path (`flags = 5` = bit2 | bit0): nv031176rm returns nonfatal 0x65 -> log 0x10d01422, clears tree,
        // runs flags&1 Case A loop, and returns Err(0x65). tree_attached ends false.
        let mut hal4 = MockHal::new();
        hal4.q_31176.push_back(0x65);
        let bus4 = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 0,
            ..Default::default()
        };
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal4,
                &ds,
                &bus4,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem2,
                &[],
                &[],
                &upd_args(5)
            ),
            Ok(NvStatus(0x65))
        );
        assert!(hal4
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10d0_1422));
        assert!(hal4.calls.iter().any(|c| c.op == Op::Tlb22019));
        assert_eq!(hal4.tree_attached.get(&0x777), Some(&false));

        // Second _nv031175rm (clear) fails with 0x40 -> overrides 0x65, logs 0x112a1000, trace509(0x40),
        // skips 0x340 and flags&1 loop, returns 0x40.
        let mut hal5 = MockHal::new();
        hal5.q_31176.push_back(0x65);
        hal5.q_31175.extend([0, 0x40]);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal5,
                &ds,
                &bus4,
                &uslots,
                &obj,
                &upd_desc_n(),
                &[],
                &mem2,
                &[],
                &[],
                &upd_args(5)
            ),
            Ok(NvStatus(0x40))
        );
        assert!(hal5
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x112a_1000));
        assert_eq!(hal5.calls.last(), Some(&ev(Op::Tr509, &[0x40])));
        assert!(!hal5
            .calls
            .iter()
            .any(|c| c.op == Op::Up340 || c.op == Op::Flush33164 || c.op == Op::Tlb22019));
    }

    #[test]
    fn update_slot338_gates_out58_and_stock_tree_left_attached_on_errors() {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            ..Default::default()
        };
        let obj = KeplerUpdateObj {
            kind_00: 1,
            field_08: 0x88,
            desc_token: 0x1000,
        };
        let uslots = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0x888,
            flag_ec8: 1,
        }];
        let mem = upd_mem();
        let io = &mut MockIo::new();

        // need_338 true: kind_2a70==2, flag_8d7==0, bus_a38[0]==0, idx0==0.
        let bus338 = KeplerBusState {
            hal_table_170: 0x170,
            kind_2a70: 2,
            flag_8d7: 0,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.q_338.push_back((0, 0xbeef)); // 0x338 OK -> writes out58 = 0xbeef
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus338,
                &uslots,
                &obj,
                &upd_desc_n(),
                &upd_table_n(),
                &mem,
                &[0],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Up340 && c.args[2] == 0xbeef));

        // 0x338 fails 0x56 -> immediate return Err(0x56), tree stays attached (stock), no S31163, no 0x340.
        let mut hal2 = MockHal::new();
        hal2.q_338.push_back((0x56, 0x111));
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal2,
                &ds,
                &bus338,
                &uslots,
                &obj,
                &upd_desc_n(),
                &upd_table_n(),
                &mem,
                &[0],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(0x56))
        );
        assert_eq!(hal2.tree_attached.get(&0x777), Some(&true));
        assert!(!hal2
            .calls
            .iter()
            .any(|c| c.op == Op::S31163 || c.op == Op::Up340));
        assert!(hal2
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x1124_0000));

        // need_338 false when bus_a38[idx] != 0 -> skips 0x338 (tree cleaned normally).
        let mut hal3 = MockHal::new();
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal3,
                &ds,
                &bus338,
                &uslots,
                &obj,
                &upd_desc_n(),
                &upd_table_n(),
                &mem,
                &[0x1234],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal3.calls.iter().any(|c| c.op == Op::Up338));

        // obj == NULL (flags&4==0): returns 0x1f, logs 0x10d80000, leaves tree attached (stock).
        let obj_null = KeplerUpdateObj {
            kind_00: 0,
            field_08: 0,
            desc_token: 0,
        };
        let uslots_n = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0,
            flag_ec8: 0,
        }];
        let mut hal4 = MockHal::new();
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal4,
                &ds,
                &bus338,
                &uslots_n,
                &obj_null,
                &upd_desc_n(),
                &[],
                &mem,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(0x1f))
        );
        assert_eq!(hal4.tree_attached.get(&0x777), Some(&true));
        assert!(hal4
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10d8_0000));

        // First attach fails (status 0x40): returns 0x40 with log 0x10c31000 and trace509, tree not attached.
        let mut hal5 = MockHal::new();
        hal5.q_31175.push_back(0x40);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal5,
                &ds,
                &bus338,
                &uslots,
                &obj,
                &upd_desc_n(),
                &upd_table_n(),
                &mem,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(0x40))
        );
        assert_eq!(hal5.tree_attached.get(&0x777), None);
        assert!(hal5
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x10c3_1000));

        // nv031163rm non-fatal status 0x51 -> logs 0x11270000, still detaches and reaches 0x340, returns 0x51.
        let mut hal6 = MockHal::new();
        hal6.q_31163.push_back(0x51);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal6,
                &ds,
                &bus338,
                &uslots,
                &obj,
                &upd_desc_n(),
                &upd_table_n(),
                &mem,
                &[],
                &[],
                &upd_args(0)
            ),
            Ok(NvStatus(0x51))
        );
        assert_eq!(hal6.tree_attached.get(&0x777), Some(&false));
        assert!(hal6
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x1127_0000));
    }

    #[test]
    fn update_flags1_loop_cases_b1_and_b2() {
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 1,
            ..Default::default()
        };
        let obj = KeplerUpdateObj {
            kind_00: 1,
            field_08: 0x88,
            desc_token: 0x1000,
        };
        let uslots = [KeplerUpdateSlot {
            field_e88: 0x777,
            field_ea0: 0x888,
            flag_ec8: 1,
        }];
        let mem = upd_mem();
        let tbl = upd_table_n();
        let io = &mut MockIo::new();

        // Case B1: class != 0x20, q551 true -> iter_mask = rol(0xfffffffe, cf4(primary=100)=0) & class_mask(0x07) = 6.
        // loop_flag = 1, initial cur = second nv023587rm = primary_handle (100). S586 from cursor 0 -> bit1 key2 -> 200...
        let ds = KeplerDeviceState {
            class_index_d04: 4,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.class_mask = 0x04; // rol(...,0)&4 = 4 (bit2 -> key3 -> handle 300)
        hal.q551.push_back(true);
        hal.q_29564.push_back(1);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &tbl,
                &mem,
                &[],
                &[0x900],
                &upd_args(1)
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Up410 && c.args[2] == 1));
        assert!(hal.calls.iter().any(|c| c.op == Op::Flush33164));
        let tlb_devs: Vec<u64> = hal
            .calls
            .iter()
            .filter(|c| c.op == Op::Tlb22019)
            .map(|c| c.args[0])
            .collect();
        assert_eq!(tlb_devs, vec![100, 300]); // initial candidate 100, then S586 mask=4 cursor=0 -> key3 -> 300
        assert_eq!(
            hal.calls[hal.calls.len() - 3..],
            vec![
                ev(Op::S586, &[4, 3]), // S586 from cursor=3 finds none -> returns 0 (last S586 before S635)
                ev(Op::S635, &[100, 1]),
                evl(Op::S631, &[100, 1, 1, 0], LABEL_UPDATE),
            ]
        );

        // Case B2: q551 false -> loop_flag=0, initial cur = dev(100), processes once, no S586, unlock (0,1,0), returns nonfatal status preserved.
        let mut hal2 = MockHal::new();
        hal2.class_mask = 0x04;
        hal2.q551.push_back(false);
        assert_eq!(
            bus_update_rm_aperture_gk104(
                io,
                &mut hal2,
                &ds,
                &bus,
                &uslots,
                &obj,
                &upd_desc_n(),
                &tbl,
                &mem,
                &[],
                &[],
                &upd_args(1)
            ),
            Ok(NvStatus(NV_OK))
        );
        let tlbs2: Vec<u64> = hal2
            .calls
            .iter()
            .filter(|c| c.op == Op::Tlb22019)
            .map(|c| c.args[0])
            .collect();
        assert_eq!(tlbs2, vec![100]);
        assert!(!hal2.calls.iter().any(|c| c.op == Op::S586));
        assert_eq!(
            hal2.calls.last(),
            Some(&evl(Op::S631, &[100, 0, 1, 0], LABEL_UPDATE))
        );
    }

    fn bar1_harness() -> (
        KeplerDeviceState,
        KeplerBusState,
        KeplerBusInfo,
        Vec<KeplerBar1Slot>,
    ) {
        let ds = KeplerDeviceState {
            class_index_d04: 0x20,
            bar1_state_e70: 0x99,
            ..Default::default()
        };
        let bus = KeplerBusState {
            hal_table_170: 0x170,
            self_token: 0xbeef,
            flag_8d7: 0,
            ..Default::default()
        };
        let info = KeplerBusInfo {
            field_45b0: 0x1234_5000,
            field_45b8: 0x80000,
            ..Default::default()
        };
        let slots = vec![
            KeplerBar1Slot {
                field_18: 0,
                field_20: 7,
                field_30: 0x8000_2000,
            },
            KeplerBar1Slot {
                field_18: 0,
                field_20: 9,
                field_30: 0x4000_0001,
            },
        ];
        (ds, bus, info, slots)
    }

    fn run_bar1(
        hal: &mut MockHal,
        ds: &mut KeplerDeviceState,
        bus: &mut KeplerBusState,
        info: &mut KeplerBusInfo,
        slots: &mut [KeplerBar1Slot],
        bar_idx: u32,
        budget: u32,
    ) -> Result<NvStatus, NvStatus> {
        let mut io = MockIo::new();
        let args = InitBar1Args { dev: 100, bar_idx };
        let r = bus_init_bar1_gk104(&mut io, hal, ds, bus, info, slots, 0xa11000, &args, budget);
        // Assert no direct MMIO ever happened on any bar1 path in these tests.
        assert!(io.log.is_empty());
        r
    }

    #[test]
    fn bar1_entry_kind4_and_already_initialized() {
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        ds.bar1_kind_28d0 = 4;
        // dev(100) != primary_handle(100)? Set primary_handle default 100 -> dev == rep and bus.flag_8c9=0 -> sibling loop runs!
        // Set bus.flag_8c9 = 1 so finalize returns immediately after clearing e70 without sibling loop.
        bus.flag_8c9 = 1;
        let mut hal = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal
            .calls
            .iter()
            .any(|c| c.op == Op::BSlot70 || c.op == Op::BSlot2c8));
        assert_eq!(ds.bar1_state_e70, 0);

        // Already initialized: kind != 4 and slots[0].field_18 != 0 -> Ok with zero calls and e70 untouched.
        let (mut ds2, mut bus2, mut info2, mut slots2) = bar1_harness();
        slots2[0].field_18 = 0x555;
        ds2.bar1_state_e70 = 0x77;
        let mut hal2 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal2.calls.is_empty());
        assert_eq!(ds2.bar1_state_e70, 0x77);
        assert_eq!(slots2[0].field_20, 7);
    }

    #[test]
    fn bar1_slot70_fail_direct_and_happy_arg_order() {
        // slot 0x70 failure: only log 0x4e60000, entry.field_18 = 0, returns st; NO rollback, e70 preserved (flag_8c9=1).
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        bus.flag_8c9 = 1;
        ds.gpu_bit_cf4 = 3;
        let mut hal = MockHal::new();
        hal.q_bar70.push_back((0x51, 0x999));
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x51))
        );
        assert_eq!(slots[0].field_18, 0);
        assert_eq!(ds.bar1_state_e70, 0x99); // untouched on slot 0x70 failure (bus.flag_8c9==1 skipped d22d8 clear)
        assert!(!hal
            .calls
            .iter()
            .any(|c| c.op == Op::BSlot2c0 || c.op == Op::S631 || c.op == Op::BSlot2c8));
        // slot 0x70 args: bit_mask = 1<<3 = 8, r9_lim = lim30-1 = 0x80001fff, alloc_flags = 0x40800c1 (flag_1fc8_272=0, bar_idx=0).
        assert_eq!(
            hal.calls[0],
            ev(Op::BSlot70, &[0xa11000, 8, 0x80001fff, 0x40800c1])
        );

        // Happy path to slot 2c8 and finalize: bus.flag_8c9 = 1 -> slot 0x88 skipped, e3a=1 calls _nv013969rm,
        // dev==rep & flag_8c9!=0 clears e70 and returns 0.
        let (mut ds2, mut bus2, mut info2, mut slots2) = bar1_harness();
        bus2.flag_8c9 = 1;
        ds2.flag_e3a = 1;
        ds2.gpu_bit_cf4 = 2;
        let mut hal2 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(ds2.bar1_state_e70, 0);
        assert_eq!(slots2[0].field_18, 0x7001);
        assert_eq!(slots2[0].field_20, 0);
        assert_eq!(
            hal2.calls[0],
            ev(Op::BSlot70, &[0xa11000, 4, 0x80001fff, 0x40800c1])
        );
        assert_eq!(hal2.calls[1], ev(Op::BSlotF0, &[0x7001]));
        assert_eq!(hal2.calls[2], ev(Op::BSlot48, &[0xa110, 0x80000fff]));
        assert_eq!(hal2.calls[3], ev(Op::BSlot180, &[100, 0x170, 1]));
        assert_eq!(hal2.calls[4], ev(Op::BSlot2c8, &[0x170, 100])); // rdi=bus_hal, rsi=dev!
        assert_eq!(hal2.calls[5], ev(Op::B13969, &[100, 0xbeef]));
        assert_eq!(hal2.calls[6], ev(Op::S587, &[100]));
        assert_eq!(hal2.calls.len(), 7);

        // slot 0x2c8 failure: NO log before rollback; first rollback call is BSlot2c0 with (dev, bus_hal, bar_idx) reversed vs 2c8.
        let (mut ds3, mut bus3, mut info3, mut slots3) = bar1_harness();
        bus3.flag_8c9 = 1;
        let mut hal3 = MockHal::new();
        hal3.q_bar_2c8.push_back(0x44);
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds3,
                &mut bus3,
                &mut info3,
                &mut slots3,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x44))
        );
        assert_eq!(hal3.calls[4], ev(Op::BSlot2c8, &[0x170, 100]));
        assert_eq!(hal3.calls[5], ev(Op::BSlot2c0, &[100, 0x170, 0]));
        assert!(!hal3.calls.iter().any(|c| c.op == Op::Log));
        assert_eq!(ds3.bar1_state_e70, 0);
        // On 0x20 class rollback loop mask=0 -> slot 0x518 called once on cur=100 then unlock (1,1,0).
        assert!(hal3
            .calls
            .iter()
            .any(|c| c.op == Op::BSlot518 && c.args[0] == 100));
        assert_eq!(
            hal3.calls[hal3.calls.len() - 1],
            evl(Op::S631, &[100, 1, 1, 0], LABEL_BAR1)
        );
    }

    #[test]
    fn bar1_d230b_slot2a8_and_2a0_paths() {
        // First slot 0x2a8 returns NULL -> log 0x5a50000, clear e70, return 0 (no 2a0, no 2c8).
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        bus.flag_8d4 = 1;
        ds.bar1_state_e70 = 0x42;
        let mut hal = MockHal::new();
        hal.q_first_2a8.push_back(0);
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::B2a8First && c.args[1] == 0x1f28170));
        assert!(hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x05a5_0000));
        assert!(!hal
            .calls
            .iter()
            .any(|c| c.op == Op::B2a0 || c.op == Op::BSlot2c8));
        assert_eq!(ds.bar1_state_e70, 0);

        // slot 0x2a0 error -> log 0x5892100 (out1, err), full rollback, returns error.
        let (mut ds2, mut bus2, mut info2, mut slots2) = bar1_harness();
        bus2.flag_8d4 = 1;
        let mut hal2 = MockHal::new();
        hal2.q_bar_2a0.push_back((0x45, 0x123, 0x9999));
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x45))
        );
        assert!(hal2.calls.iter().any(|c| c.op == Op::Log
            && c.args[1] == 0x0589_2100
            && c.args[2] == 0x9999
            && c.args[3] == 0x45));
        assert!(hal2.calls.iter().any(|c| c.op == Op::BSlot2c0));
        assert_eq!(ds2.bar1_state_e70, 0);

        // slot 0x2a0 OK but out0 != 0 -> log 0x5972100, second 0x2a8 on bus_hal with r9=0xa0, clear e70, return 0.
        let (mut ds3, mut bus3, mut info3, mut slots3) = bar1_harness();
        bus3.flag_8d4 = 1;
        let mut hal3 = MockHal::new();
        hal3.h28_val = 0x28ab;
        hal3.q_bar_2a0.push_back((0, 0x7777, 0x1234)); // out0=0x7777 != 0, out1 updated 0x1234
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds3,
                &mut bus3,
                &mut info3,
                &mut slots3,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal3
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x0597_2100 && c.args[2] == 0x7777));
        assert!(hal3.calls.iter().any(|c| c.op == Op::B2a8Second
            && c.args == [100, 0x170, 0x2a80001, 0x7777, 0x1234, 0xa0, 0, 0]));
        assert!(!hal3.calls.iter().any(|c| c.op == Op::BSlot2c8));
        assert_eq!(ds3.bar1_state_e70, 0);

        // slot 0x2a0 OK and out0 == 0 -> sets bus.flag_8d5 = 1 and falls through to slot 2c8.
        let (mut ds4, mut bus4, mut info4, mut slots4) = bar1_harness();
        bus4.flag_8d4 = 1;
        bus4.flag_8c9 = 1;
        let mut hal4 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds4,
                &mut bus4,
                &mut info4,
                &mut slots4,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(bus4.flag_8d5, 1);
        assert!(hal4.calls.iter().any(|c| c.op == Op::BSlot2c8));
    }

    #[test]
    fn bar1_slot88_prep_and_clamp_mismatch_and_failure() {
        // bus.flag_8d4=0, bus.flag_8c9=0, rc flags zero -> d1dc0 runs slot 0x88 with flag_arg7=0x400 (dev != rep2 primary=200).
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        info.field_45b0 = 0x1111;
        info.field_45b8 = 0;
        let mut hal = MockHal::new();
        hal.primary_handle = 200;
        // rep45 reads: before copy = 0xaaaa, after call = 0xbbbb; slot 0x88 writes out 0xbbbb.
        hal.rep45_q.extend([0xaaaa, 0xbbbb]);
        hal.q_bar_88.push_back((0, 0xbbbb));
        // Set bar1_state_e70 nonzero to ensure e70 cleared via finalize (dev != rep2 -> dev!=rep path).
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        let s88 = hal.calls.iter().find(|c| c.op == Op::BSlot88).unwrap();
        assert_eq!(s88.args[0], slots[0].field_18); // p1 = [bar1_info + 0x18] = entry_18 from alloc (0x7001)
        assert_eq!(s88.args[1], 0x80000fff); // min(lim30-0x1001, 0x3ffffffff)
        assert_eq!(s88.args[2], 0x400); // flag_arg7 copied=1 -> 0x400
        assert_eq!(info.field_45b0, 0xbbbb);
        assert_eq!(info.field_45b8, 0x80000);
        assert!(!hal
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x05d3_0000));

        // Non-fatal rep base mismatch after slot 0x88 -> log 0x05d30000 + trace507 and still succeeds.
        let (mut ds2, mut bus2, mut info2, mut slots2) = bar1_harness();
        let mut hal2 = MockHal::new();
        hal2.primary_handle = 200;
        hal2.rep45_q.extend([0xaaaa, 0xcccc]);
        hal2.q_bar_88.push_back((0, 0xbbbb));
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal2
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x05d3_0000));

        // Wrapping lim30 - 0x1001 clamp: lim30 = 0x1000 -> lim_minus wraps u64::MAX -> clamped = 0x3ffffffff.
        slots[0].field_18 = 0;
        slots[0].field_30 = 0x1000;
        let mut hal3 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(
            hal3.calls
                .iter()
                .find(|c| c.op == Op::BSlot88)
                .unwrap()
                .args[1],
            0x3ffffffff
        );

        // slot 0x88 fails -> log 0x05cf1000, full rollback, returns st 0x57.
        let (mut ds4, mut bus4, mut info4, mut slots4) = bar1_harness();
        let mut hal4 = MockHal::new();
        hal4.q_bar_88.push_back((0x57, 0));
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds4,
                &mut bus4,
                &mut info4,
                &mut slots4,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x57))
        );
        assert!(hal4
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x05cf_1000));
        assert!(hal4.calls.iter().any(|c| c.op == Op::BSlot2c0));
        assert_eq!(ds4.bar1_state_e70, 0);
    }

    #[test]
    fn bar1_dvsr_loop_steps_mismatch_error_and_budget() {
        // bar_idx=1, flag_2d90=1, lim30 = 0x100000001 -> 2 iterations at 4 GiB steps.
        let (mut ds, mut bus, mut info, _unused_slots) = bar1_harness();
        ds.flag_2d90 = 1;
        bus.flag_8c9 = 1;
        let mut slots = vec![
            KeplerBar1Slot {
                field_18: 0,
                field_20: 0,
                field_30: 0,
            },
            KeplerBar1Slot {
                field_18: 0,
                field_20: 0,
                field_30: 0x100000001,
            },
        ];
        let mut hal = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        let dvsr_calls: Vec<&Call> = hal.calls.iter().filter(|c| c.op == Op::BDvsr).collect();
        assert_eq!(dvsr_calls.len(), 2);
        assert_eq!(dvsr_calls[0].args[2], 0); // s40 on iter 0 = 0
        assert_eq!(dvsr_calls[1].args[2], 0x100000000); // s40 on iter 1 = 4 GiB
                                                        // bar_idx=1 -> alloc_flags = 0x4080081 (flag_1fc8_272 !=0? flag=0 -> base 0x40800c1) | 0x80000000 = 0x840800c1.
        assert_eq!(hal.calls[0].args[3], 0x8408_00c1);

        slots[1].field_18 = 0;
        // dvsr mismatch on iter 0 -> fixed 0xffff return, log 0x054f2222 (expected_end=0xffff), full rollback.
        let mut hal2 = MockHal::new();
        hal2.q_dvsr
            .push_back((0, 0x10000, 0x9999_0000, 0x9999_ffff));
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0xffff))
        );
        assert!(hal2.calls.iter().any(|c| c.op == Op::Log
            && c.args[1] == 0x054f_2222
            && c.args[2] == 0
            && c.args[3] == 0xffff));
        assert!(hal2.calls.iter().any(|c| c.op == Op::BSlot2c0));
        assert_eq!(ds.bar1_state_e70, 0);

        slots[1].field_18 = 0;
        // dvsr call returns nonzero st 0x3b -> returns 0x3b after 0x5472200 and 0x5560000 logs and rollback.
        let mut hal3 = MockHal::new();
        hal3.q_dvsr.push_back((0x3b, 0x10000, 0, 0));
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x3b))
        );
        assert!(hal3
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x0547_2200));
        assert!(hal3.calls.iter().any(|c| c.op == Op::BSlot2c0));

        slots[1].field_18 = 0;
        // Offline budget = 1 -> host timeout runs rollback (slot 0x2c0 clears field_18),
        // returns inner 0x65, and a retry with sufficient budget re-initializes.
        let mut hal4 = MockHal::new();
        assert_eq!(
            run_bar1(&mut hal4, &mut ds, &mut bus, &mut info, &mut slots, 1, 1),
            Ok(NvStatus(0x65))
        );
        assert_eq!(hal4.calls.iter().filter(|c| c.op == Op::BDvsr).count(), 1);
        assert!(hal4.calls.iter().any(|c| c.op == Op::BSlot2c0));
        assert_eq!(slots[1].field_18, 0);
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal4.calls.iter().filter(|c| c.op == Op::BDvsr).count(), 3);

        slots[1].field_18 = 0;
        // flag_48/70 error: bar_idx != 0 but flag_2d90 == 0 -> skips dvsr entirely and calls slot 2c8.
        ds.flag_2d90 = 0;
        let mut hal5 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal5,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal5.calls.iter().any(|c| c.op == Op::BDvsr));
        assert!(hal5.calls.iter().any(|c| c.op == Op::BSlot2c8));
    }

    #[test]
    fn bar1_sibling_sync_loop_0x20and_saved_al() {
        // Direct kind==4 entry with dev==rep and flag_8c9=0 -> sibling loop.
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        ds.bar1_kind_28d0 = 4;
        info.field_45b0 = 0xdead_0000;
        info.field_45b8 = 0x90000;
        let mut hal = MockHal::new(); // class 0x20 default
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(
            hal.calls
                .iter()
                .any(|c| c.op == Op::BWriteSib
                    && c.args == [100, 0xdead_0000, 0x90000, 0, 0, 0, 0, 0])
        );
        assert_eq!(
            hal.calls.iter().filter(|c| c.op == Op::BWriteSib).count(),
            1
        );
        assert_eq!(
            hal.calls.last(),
            Some(&evl(Op::S631, &[100, 1, 1, 0], LABEL_BAR1))
        );

        // Non-0x20 class with saved_al = 1 -> S635(1) before release. Also test sibling iteration over peers.
        let mut hal2 = MockHal::new();
        hal2.primary_handle = 100; // dev == rep
        hal2.class_mask = 0x06; // mask = rol(0xfffffffe, cf4(100)=0) & 6 = 6
        hal2.q551.push_back(true); // saved_al = 1
        let mut ds2 = ds.clone();
        ds2.class_index_d04 = 5;
        let mut info2 = info.clone();
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus,
                &mut info2,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(hal2
            .calls
            .iter()
            .any(|c| c.op == Op::S635 && c.args == [100, 1, 0, 0, 0, 0, 0, 0]));
        assert!(hal2.calls.iter().any(|c| c.op == Op::BWriteSib));
    }

    #[test]
    fn instblk_provider_err_vs_executed_status_and_window_restore() {
        let info = KeplerBusInfo {
            field_e38: 0x123456789,
            ..Default::default()
        };
        let mem = KeplerMemDesc {
            kind_68: 1,
            field_6c: 1,
            field_74: 1,
            field_80: 0,
        };
        let args = InitInstBlkArgs {
            dev: 100,
            arg3: 0,
            arg4: 0xdead,
            arg5: 0x1000,
            arg6: 0,
        };

        let bus690 = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 1,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.q_690_st.push_back(0xffff);
        let mut io = MockIo::new();
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io,
                &mut hal,
                &inst_dev_state(),
                &bus690,
                &info,
                &mem,
                &args
            ),
            Ok(NvStatus(0xffff))
        );
        assert!(io.log.is_empty());

        let bus0 = KeplerBusState {
            hal_table_170: 0x170,
            flag_8d7: 0,
            ..Default::default()
        };
        let mut io2 = MockIo::new();
        io2.fail_write_at = Some((0, NvStatus(0xffff)));
        let mut hal2 = MockHal::new();
        hal2.q_480.extend([0x1111, 0x5678]);
        hal2.q_478_st.extend([0, 0x99]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io2,
                &mut hal2,
                &inst_dev_state(),
                &bus0,
                &info,
                &mem,
                &args
            ),
            Err(NvStatus(0xffff))
        );
        assert!(io2.log.is_empty());
        assert_eq!(
            hal2.calls[hal2.calls.len() - 3..],
            [
                ev(Op::I478, &[100, 0x170, 0x1111]),
                ev(Op::Log, &[0x0e4d_eadc, 0x06a1_4780, 0x99, 0xffff]),
                ev(Op::Tr509, &[0x99]),
            ]
        );

        let mut io3 = MockIo::new();
        io3.fail_write_at = Some((3, NvStatus(0x777)));
        let mut hal3 = MockHal::new();
        hal3.q_480.extend([0x1111, 0x5678]);
        hal3.q_478_st.extend([0, 0]);
        assert_eq!(
            bus_init_instblk_gk104(
                &mut io3,
                &mut hal3,
                &inst_dev_state(),
                &bus0,
                &info,
                &mem,
                &args
            ),
            Err(NvStatus(0x777))
        );
        assert_eq!(io3.writes().len(), 3);
        assert_eq!(
            hal3.calls.last(),
            Some(&ev(Op::I478, &[100, 0x170, 0x1111]))
        );
        assert!(!hal3
            .calls
            .iter()
            .any(|c| c.op == Op::Log && c.args[1] == 0x06a1_4780));
    }

    #[test]
    fn map_stock_raw_or_cf4_zero_parity() {
        // Pins 470 `0xd6003` raw `or ebx, [r13+0xcf4]` behavior for a GPU with cf4=0:
        // ORing position 0 leaves ebx_acc unchanged (0), so pass-2 `bt` finds no bits set.
        let ds = KeplerDeviceState {
            class_index_d04: 4,
            ..Default::default()
        };
        let mut hal = MockHal::new();
        hal.primary_handle = 100;
        hal.class_mask = 0x03;
        hal.q551.extend([false, true, false]);
        hal.q_arg5_write.extend([0xaaaa000, 0xaaaa000]);
        hal.q_18999_st.extend([0, 0x1f]);

        let mut io = MockIo::new();
        let bus = KeplerBusState {
            hal_table_170: 0x7770,
            ..Default::default()
        };
        let mut a5 = 0u64;
        assert_eq!(
            bus_map_fb_aperture_gk104(&mut io, &mut hal, &ds, &bus, &map_args(), &mut a5),
            Ok(NvStatus(0x1f))
        );
        assert!(!hal.calls.iter().any(|c| c.op == Op::Slot2a8));
        assert_eq!(a5, 0xaaaa000);
    }

    #[test]
    fn bar1_rollback_all_causes_retry_reinitializes() {
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        bus.flag_8c9 = 1;
        let mut hal = MockHal::new();
        hal.q_bar48.push_back(0x33);
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x33))
        );
        assert_eq!(slots[0].field_18, 0);
        assert_eq!(hal.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 1);
        assert_eq!(
            run_bar1(
                &mut hal,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 2);

        let (mut ds2, mut bus2, mut info2, mut slots2) = bar1_harness();
        bus2.flag_8d4 = 1;
        bus2.flag_8c9 = 1;
        let mut hal2 = MockHal::new();
        hal2.q_bar_2a0.push_back((0x45, 0, 0x1234));
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x45))
        );
        assert_eq!(slots2[0].field_18, 0);
        assert_eq!(
            run_bar1(
                &mut hal2,
                &mut ds2,
                &mut bus2,
                &mut info2,
                &mut slots2,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal2.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 2);

        let (mut ds3, mut bus3, mut info3, mut slots3) = bar1_harness();
        let mut hal3 = MockHal::new();
        hal3.q_bar_88.push_back((0x57, 0));
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds3,
                &mut bus3,
                &mut info3,
                &mut slots3,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x57))
        );
        assert_eq!(slots3[0].field_18, 0);
        bus3.flag_8c9 = 1;
        assert_eq!(
            run_bar1(
                &mut hal3,
                &mut ds3,
                &mut bus3,
                &mut info3,
                &mut slots3,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal3.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 2);

        let (mut ds4, mut bus4, mut info4, mut slots4) = bar1_harness();
        bus4.flag_8c9 = 1;
        let mut hal4 = MockHal::new();
        hal4.q_bar_2c8.push_back(0x44);
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds4,
                &mut bus4,
                &mut info4,
                &mut slots4,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x44))
        );
        assert_eq!(slots4[0].field_18, 0);
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds4,
                &mut bus4,
                &mut info4,
                &mut slots4,
                0,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal4.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 2);

        let (mut ds5, mut bus5, mut info5, _s5) = bar1_harness();
        ds5.flag_2d90 = 1;
        bus5.flag_8c9 = 1;
        let mut slots5 = vec![
            KeplerBar1Slot {
                field_18: 0,
                field_20: 0,
                field_30: 0,
            },
            KeplerBar1Slot {
                field_18: 0,
                field_20: 0,
                field_30: 0x1_0000_0001,
            },
        ];
        let mut hal5 = MockHal::new();
        hal5.q_dvsr.push_back((0x3b, 0x10000, 0, 0));
        assert_eq!(
            run_bar1(
                &mut hal5,
                &mut ds5,
                &mut bus5,
                &mut info5,
                &mut slots5,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(0x3b))
        );
        assert_eq!(slots5[1].field_18, 0);
        assert_eq!(
            run_bar1(
                &mut hal5,
                &mut ds5,
                &mut bus5,
                &mut info5,
                &mut slots5,
                1,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert_eq!(hal5.calls.iter().filter(|c| c.op == Op::BSlot70).count(), 2);
    }

    #[test]
    fn bar1_bar_idx_oob_guard_and_kind4_fastpath() {
        let (mut ds, mut bus, mut info, mut slots) = bar1_harness();
        for f2d90 in [0u8, 1u8] {
            ds.flag_2d90 = f2d90;
            let mut hal = MockHal::new();
            assert_eq!(
                run_bar1(
                    &mut hal,
                    &mut ds,
                    &mut bus,
                    &mut info,
                    &mut slots,
                    5,
                    DEFAULT_DVSR_ITER_BUDGET
                ),
                Ok(NvStatus(NV_ERR_INVALID_ARGUMENT))
            );
            assert!(!hal.calls.iter().any(|c| c.op == Op::BSlot70));
        }
        let mut hal_b = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal_b,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                2,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_ERR_INVALID_ARGUMENT))
        );
        assert!(!hal_b.calls.iter().any(|c| c.op == Op::BSlot70));

        ds.bar1_kind_28d0 = 4;
        bus.flag_8c9 = 1;
        let mut hal4 = MockHal::new();
        assert_eq!(
            run_bar1(
                &mut hal4,
                &mut ds,
                &mut bus,
                &mut info,
                &mut slots,
                99,
                DEFAULT_DVSR_ITER_BUDGET
            ),
            Ok(NvStatus(NV_OK))
        );
        assert!(!hal4
            .calls
            .iter()
            .any(|c| c.op == Op::BSlot70 || c.op == Op::BSlot2c8));
    }
}
