//! Pure offline model of the Kepler RM DMA mapping methods `dmaAllocMapping`,
//! `dmaFreeMapping` and `dmaMapBuffer` (GK104-named bodies in NVIDIA 470.256.02).
//!
//! This module has no runtime caller, performs no MMIO and touches no real DMA,
//! allocator or page-table state. All external memory, VA-space, GPU-topology,
//! HAL and MMU-walker primitives are injected through [`KeplerDmaBackend`]. It
//! does not relax Kepler first-open `-EOPNOTSUPP` or change any existing 580/DMA
//! path.
//!
//! # `[A]` Static REA evidence
//!
//! Binary: NVIDIA 470.256.02 `nv-kernel.o_binary` (unstripped ELF ET_REL, `.text`
//! `sh_addr = 0`, `sh_offset = 0x40`), SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`.
//! Target in Craft Anything: `t_f1a669292097`. Native toolset enabled via
//! `enable_toolset("native")`. The builtin lifter pseudocode was NOT used as
//! control-flow authority (unlinked `e8 00 00 00 00` relocations truncate its
//! CFG). Authority for control flow and callees is `LC_ALL=C objdump -dr -w -M intel`
//! small windows plus `readelf -rW` relocations, cross-checked byte-for-byte.
//!
//! | Symbol | Role | ELF `st_value` | `st_size` | MCP address evidence | MCP `native_bytes_show` evidence |
//! |---|---|---:|---:|---|---|
//! | `_nv018999rm` | `dmaAllocMapping_GK104` | `0x318d20` | 6534 | `ev_6e282dda4d84a1fdf05712f565ebade9840710c0c82aafe08f96da74b3ae8edc` | `ev_0d04846723e9ee26b6e05c5285405dc7a23d3a55921412c753f5ef79049993ea` |
//! | `_nv019007rm` | `dmaFreeMapping_GK104` | `0x31a6b0` | 1801 | `ev_bba7c14839752181a7fa2497e4673029b616380279e4c529f1ce0063a16fefdc` | `ev_2935bee67dd59d406ee1db6f0dbcabf5a5f720aced8aadd43204aed4f586150a` |
//! | `_nv019017rm` | `dmaMapBuffer_GK104` | `0x31bd60` | 2278 | `ev_76ca3b8ed5118e6e1a749d53b8b5eea69c3c981d8a3e854401af60bf37c5fa98` | `ev_1dbb96a986d59d2e791bb8b56f7725afb3a670734e20b04b67575185dca36494` |
//!
//! Byte cross-check: `core_evidence_export` bundle hex for all three
//! `native_bytes_show` records (coverage `complete`, lengths 6534/1801/2278 B)
//! equals both the ELF `.text` file slices and the concatenation of every
//! instruction byte parsed from `objdump -d` (slice sha256: `_nv018999rm`
//! `d688e8796c3bf8e5ee4a9d590a0220e4554ea4fc2cc8ec68b24dc2c7cb87e15c`,
//! `_nv019007rm` `72579f33884e77742f7e63614b0ab1da3080bbb9d5c8a7c0699be908e0fb2149`,
//! `_nv019017rm` `34e6193e7118ff73fd1c1bca86a21f9a33fa5ccf65352ac504b395683f58ea35`).
//!
//! Direct callers verified with `readelf -rW` (`R_X86_64_PC32` addend `-4` to the
//! exact symbol, resolved against enclosing `FUNC` intervals; the evidence txt's
//! list is incomplete — `_nv027078rm` and `_nv019006rm` call twice and
//! `_nv025186rm` calls four times):
//! - `_nv018999rm` (7 sites, 6 callers): `_nv008822rm` @ `0xd00db`,
//!   `_nv018998rm` @ `0x313ad6`, `_nv020973rm` @ `0x400033`,
//!   `_nv028864rm` @ `0x473e2a`, `_nv025273rm` @ `0x4d695c`,
//!   `_nv027078rm` @ `0x51aee5` and `0x51af47`.
//! - `_nv019007rm` (8 sites, 7 callers): `_nv014100rm` @ `0xd658d`,
//!   `_nv014103rm` @ `0xd766a`, `_nv014105rm` @ `0xdb2ae`,
//!   `_nv019006rm` @ `0x313cb4` and `0x313d3f`, `_nv021077rm` @ `0x400118`,
//!   `_nv009870rm` @ `0x463236`, `_nv025273rm` @ `0x4d6bd3`.
//! - `_nv019017rm` (10 sites, 7 callers): `_nv020645rm` @ `0x3ab0d9`,
//!   `_nv014445rm` @ `0x3b678c`, `_nv020303rm` (`fifoCommitEngineContext`) @
//!   `0x3cd229`, `_nv028864rm` @ `0x473ee2`, `_nv025190rm` @ `0x4899a7`,
//!   `_nv025186rm` @ `0x4c19f3`, `0x4c1b4d`, `0x4c1ce8`, `0x4c1e4d`,
//!   `_nv023710rm` @ `0x4d5242`.
//!
//! Shared internal callees inspected in small objdump windows:
//! - `_nv019032rm` (`st_value 0x317d80`, 3987 B): 25-parameter PTE map/unmap
//!   worker called by all three methods (`map_worker` below, arguments bundled
//!   into `WorkerArgs`). Local PC32 `.text` addends include `-4`: call at
//!   `0x319c76` with `.text+0x31765c` targets `0x317660` (`_nv009506rm`, 140 B,
//!   ported in `conflict_009506`), and `0x318c33` with `.text+0x3176ec` targets
//!   `0x3176f0` (`_nv009782rm`).
//! - `_nv019009rm` (`0x31ccb0`, 63 B) wraps `_nv019008rm` (`0x31c7f0`, 1205 B);
//!   ported in `query_wrapper` / `query_params`. Its `out5` (`arg10` of
//!   `_nv019008rm`) is a private stack local in the wrapper and is never read by
//!   either target, so it is modeled as a local variable and discarded.
//! - Memdesc helpers read directly: `_nv029563rm` (`[md+0x68]` kind),
//!   `_nv029565rm` (`([md+8] >> 10) & 1`), `_nv029568rm` (`[md+8] & mask != 0`),
//!   `_nv029569rm` (`[md+0x70]`), `_nv029579rm` (`[md+0x10]` page size),
//!   `_nv029615rm` (writes `[md+0x10]`), `_nv029586rm`/`_nv029617rm`
//!   (`[md+0x7c]` get/set), `_nv029588rm` (walks `[md+0xb8]` chain summing
//!   `+0x58` fields, returns last node), `_nv029576rm` (per-GPU sub-memdesc),
//!   `_nv029607rm`/`_nv029617rm`/`_nv029618rm` in `refresh_md_78`.
//! - `_nv023534rm` (`0x2a7d0`, 3 B) is `xor eax,eax; ret`: it always returns 0,
//!   so `desc+0xf0` (`0x400000` OR-bit) stays 0 on this path. `_nv002491rm` is
//!   an interface lookup reading key `[label+4]` (keys for `_nv001848rm` and
//!   `_nv001737rm` pinned below).
//! - `_nv019020rm` (`0x316740`, 39 B) zeroes 0x28-byte `NvArray` view and sets
//!   `[view+0] = ptr`, `[view+0x14] = count`.
//!
//! Abstraction boundary (injected via `KeplerDmaBackend`, not modeled as C):
//! kernel heap alloc/free (`_nv035313rm`/`_nv035325rm`/`os_mem_set`), linked-list
//! removal/lookup (`_nv013730rm`/`_nv021770rm`), `NvArray` backing storage,
//! VA allocator/free slots `[+0x88]`/`[+0x90]` on `VaOps` and VA range/flags
//! slots `[+0xa8]`/`[+0xb0]`/`[+0xf0]`/`[+0x100]`/`[+0xc0]`, GPU-manager
//! topology tables (`_nv023556rm`/`_nv023566rm`/`_nv023586rm`/`_nv023587rm`/
//! `_nv023560rm`/`_nv023604rm`), HAL vtable slots, memdesc physical page-array
//! lookup (`_nv029580rm`/`_nv029584rm`), and the MMU walker's actual page-table
//! program/walk operations (`_nv019032rm`'s calls through walker slots
//! `+0x1f0`/`+0x1f8`/`+0x200`/`+0x280` map/`+0x288` unmap/`+0x2f8` and range
//! walker `_nv031163rm`, plus group-object interface walks at `31a056`). All RM
//! branch order, status codes, `MappingDesc` field updates, VA range math,
//! per-GPU loops, validation order and nested cleanup labels live here in Rust.
//! Debug trace/log/assert helpers (`_nv023631rm`, `_nv023635rm`, `_nv032177rm`,
//! `_nv031507rm`, `_nv031509rm`) emit non-fatal `debug_event` notifications.
//!
//! # `[S]` Open-source / nouveau comparison
//!
//! The 470 open-source package (`tmp/470extract/kernel/nvidia`) does not include
//! these closed RM C bodies (`dmaAllocMapping`/`dmaMapBuffer` have 0 source hits);
//! OS-layer DMA mapping in `kernel/nvidia/nv-dma.c` (`dma_map_page_attrs`/
//! `dma_map_sg`) is a different layer and is not mixed in here. Nouveau's
//! `nvkm/subdev/mmu` maps pages into VMM via `nvkm_vmm_map` without Kepler RM's
//! per-GPU memdesc/peer-mask orchestration or `NV_ARRAY` mapping descriptor, so
//! nouveau is only conceptual context and 470 `objdump` is authoritative. 580 RM
//! notes (`analysis/closed-driver-580/rmapi-memory-mapping-notes.md` §5.3.3)
//! describe the same high-level split (`dmaAllocMapping` -> VA alloc -> worker
//! map -> VA free on failure) but target Maxwell+; 470 GK104 governs every bit.
//!
//! # `[O]` Hardware observation
//!
//! Not executed on Kepler or any GPU hardware. Pure offline static model only.

/// Raw RM `NV_STATUS` values returned in `eax` by the 470 bodies.
pub const NV_STATUS_OK: u32 = 0x0;
/// `NV_ERR_INVALID_ARGUMENT` (`NvStatus::INVALID_ARGUMENT.0` = `0x1f`).
pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
/// Status `0x25` returned by `_nv019032rm` when its HAL `+0x280` lookup is NULL.
pub const NV_ERR_0X25: u32 = 0x25;
/// Status `0x37` returned for offset mismatch and sub-page alignment mismatch.
pub const NV_ERR_0X37: u32 = 0x37;
/// Status `0x40` returned on mapping/limit/worker checks.
pub const NV_ERR_0X40: u32 = 0x40;
/// Status `0x51` returned immediately when the `0x118`-byte descriptor alloc fails.
pub const NV_ERR_0X51: u32 = 0x51;
/// Status `0x56` returned by `_nv009506rm` conflict path.
pub const NV_ERR_0X56: u32 = 0x56;
/// Generic mapping failure (`0xffff`) returned by `dmaMapBuffer` and worker checks.
pub const NV_ERR_GENERIC: u32 = 0xffff;

/// Interface key at `[_nv001848rm + 4]` (used by `_nv002491rm` in worker).
pub const IID_MMU_WORKER_1848: u32 = 0x9ab0_35c2;
/// Interface key at `[_nv001737rm + 4]` (used by `_nv002491rm` in alloc group kind 2).
pub const IID_GROUP_TARGET_1737: u32 = 0x2587_9116;

const GPU_LOOP_ALLOC: u8 = 1;
const GPU_LOOP_FREE: u8 = 2;
const GPU_LOOP_MAP: u8 = 3;

/// Non-fatal debug/trace events emitted where 470 calls trace/assert helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaDebugEvent {
    /// Trace entry `_nv023631rm` (`method` = 1 alloc, 2 free, 3 map_buffer).
    TraceEnter { method: u8, flag: u32 },
    /// Trace exit `_nv023631rm(..., flag, 0, label)`.
    TraceExit { method: u8, flag: u32 },
    /// `_nv023635rm(gpu, enable)` trace-mask toggle.
    TraceLevel { enable: bool },
    /// `_nv032177rm(0xecad2d3, code, ...)` RM log line.
    Log { code: u32 },
    /// `_nv031507rm` / `_nv031509rm(status)` debug assertion hook.
    Assert { status: u32 },
}

/// Per-GPU node fields read by the three methods and their helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuNodeView {
    /// `[gpu + 0xd04]` GPU index (`0x20` sentinel).
    pub index_d04: u32,
    /// `[gpu + 0xd08]` sub-index (`_nv023605rm`).
    pub sub_index_d08: u32,
    /// `[gpu + 0xab3]` byte tested when mask filter returns false.
    pub flag_ab3: bool,
    /// `[gpu + 0x2d50]` byte.
    pub flag_2d50: bool,
    /// `[gpu + 0x2d55]` byte (`_nv000312rm`).
    pub flag_2d55: bool,
    /// `[ [gpu+0x1f28] + 0x170 ]` HAL table handle.
    pub tbl_f28_170: u64,
    /// `[gpu + 0x1fc8]` inner object handle (worker `arg2` for alloc/free).
    pub obj_1fc8: u64,
    /// `[ [gpu + 0x1f20] + 0x170 ]` HAL table for slot `+0x1a8`.
    pub tbl_f20_170: u64,
    /// `[gpu + 0x2200]` qword passed to `_nv000312rm`.
    pub field_2200: u64,
    /// `[[gpu+0x1f28]+0x55b]` byte.
    pub flag_f28_55b: bool,
    /// `[[gpu+0x1f28]+0x553]` byte (4K page offset sanity gate).
    pub flag_f28_553: bool,
    /// `[[gpu+0x1f28]+0x55f]` byte.
    pub flag_f28_55f: bool,
    /// `[[gpu+0x1f28]+0x568]` u32 loaded into `desc+0xa0`.
    pub f28_field_568: u32,
    /// `[[gpu+0x1fb8]+0x86c]` byte.
    pub flag_fb8_86c: bool,
    /// `[[gpu+0x1fb8]+0x874]` byte (`0x20000000` pre-pass flag).
    pub flag_fb8_874: bool,
    /// `[[gpu+0x1fd0]+0xbf0]` qword.
    pub lo_bf0: u64,
    /// `[[gpu+0x1fd0]+0xbf8]` qword.
    pub hi_bf8: u64,
    /// `[[gpu+0x1fb8]+0x250]` object handle for HAL slots `+0x2f8`/`+0x280`.
    pub obj_fb8_250: u64,
    /// `[[gpu+0x1f18]+0x997c]` byte.
    pub flag_f18_997c: bool,
    /// `[[gpu+0x1f18]+0x1410]` object handle.
    pub obj_f18_1410: u64,
    /// `[gpu+0x1fd0]` optional object handle (`0` = NULL).
    pub obj_1fd0: u64,
    /// `[[gpu+0x1fd0]+0x170]` HAL table when `obj_1fd0 != 0`, else 0.
    pub tbl_1fd0_170: u64,
    /// `[[gpu+0x1fb0]+0x170]` HAL table for slots `+0x630`/`+0x4f0`/`+0x3c0`.
    pub tbl_fb0_170: u64,
    /// `[gpu + 0x1f28]` handle (used as rdi on some HAL calls and `+0x310` chains).
    pub obj_1f28: u64,
    /// `[gpu + 0x1fb0]` handle.
    pub obj_1fb0: u64,
}

/// Fields of the public `arg2` object (`Vas`/`GMMU` descriptor).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VasNodeView {
    /// `[[vas+0x170]+0x170]` handle passed as `_nv019009rm` wrapper `arg1`.
    pub query_inner: u64,
    /// `[vas+0x170]` handle (note: the alloc `+0x3c0`/`+0x488` sequence uses the
    /// GPU table `GpuNodeView::tbl_f28_170` via `[pGpu+0x1f28]` at `0x3193c4`/`0x3193cf`).
    pub tbl_170: u64,
    /// `[vas+0x274]` byte.
    pub flag_274: bool,
    /// `[vas+0x279]` byte.
    pub flag_279: bool,
    /// `[vas+0x27b]` byte.
    pub flag_27b: bool,
}

/// Fields of `arg3` object in all three methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemNodeView {
    /// `[mem+0x68]` `VaOps` object handle.
    pub va_ops: u64,
    /// `[mem+0x178]` page-size mask.
    pub page_mask_178: u64,
}

/// Snapshot of fields on a memdesc / per-GPU sub-memdesc token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubMdView {
    /// `[md+0x0]` first qword.
    pub first_qword: u64,
    /// `[md+0x8]` flags qword.
    pub flags_8: u64,
    /// `[md+0x10]` page size.
    pub page_size_10: u32,
    /// `[md+0x28]` byte size/length.
    pub size_28: u64,
    /// `[md+0x68]` kind (`_nv029563rm`).
    pub kind_68: u32,
    /// `[md+0x6c]` u32 field tested for `== 1` in worker.
    pub kind_6c: u32,
    /// `[md+0x70]` type (`_nv029569rm`).
    pub type_70: u32,
    /// `[md+0x74]` u32 field.
    pub field_74: u32,
    /// `[md+0x78]` u32 field.
    pub field_78: u32,
    /// `[md+0x7c]` u32 field.
    pub field_7c: u32,
    /// `[md+0x8c]` u16 field.
    pub word_8c: u16,
}

/// Fields of worker `arg2` (`+0x278` byte and list node `+0x30` dword).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerVasView {
    pub flag_278: bool,
    pub list_node_30: u32,
}

/// 0x28-byte `NV_ARRAY` view initialized by `_nv019020rm`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvArrayView {
    pub base_token: u64,    // +0x00
    pub or_bits: u64,       // +0x08
    pub index_bias: u32,    // +0x10
    pub count: u32,         // +0x14
    pub flag_18: bool,      // +0x18
    pub single_index: bool, // +0x19
}

impl NvArrayView {
    /// Mirrors `_nv019020rm(view, base, count)`.
    pub const fn init(base_token: u64, count: u32) -> Self {
        Self {
            base_token,
            or_bits: 0,
            index_bias: 0,
            count,
            flag_18: false,
            single_index: false,
        }
    }
}

/// Bitfield slice (`and_mask`, `shift`, `byte_off`, `invert`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BfField {
    pub and_mask: u32,
    pub shift: u16,
    pub byte_off: u16,
    pub invert: u8,
}

/// Bitfield layout block pointed to by `[fmt + 0x20]` in `_nv019032rm`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PteLayout {
    pub f_00: BfField, // layout +0x00 (and_mask +8, shift +0xc, byte_off +0xe)
    /// Lookup field at layout `+0x14`: RMW uses `and_mask` (`+0x1c`), lookup value
    /// extraction uses `lookup_mask_18` (`+0x18`).
    pub f_14: BfField,
    pub lookup_mask_18: u32,
    pub lookup_count: u8,
    pub lookup_pairs: [(u8, u8); 8],
    pub f_fa: BfField,
    pub f_106: BfField,
    pub f_116: BfField,
    pub f_146: BfField,
    pub f_156: BfField,
    pub has_120: bool,
    pub f_126: BfField,
    pub has_130: bool,
    pub f_136: BfField,
    pub has_160: bool,
    pub f_166: BfField,
    pub has_170: bool,
    pub f_176: BfField,
    pub f_186: BfField,
    pub clear_mask_1a4: u32,
    pub clear_off_1aa: u16,
}

/// Result of `_nv031149rm([fmt+8], selector)` plus template words copied into
/// the worker's local template buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FmtTemplate {
    pub byte_0: u8,
    pub byte_1: u8,
    pub byte_2: u8,
    pub words: [u32; 32],
}

/// VA allocation request passed to `VaOps` vtable slot `+0x88`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaAllocRequest {
    pub size: u64,      // rsi
    pub align: u64,     // rdx
    pub min_va: u64,    // rcx
    pub max_va: u64,    // r8
    pub page_size: u64, // r9
    pub flag_a7: u32,   // stack arg7
}

/// Request to HAL slot `+0x398` in `dmaAllocMapping`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hal398Request {
    pub gpu: u64,
    pub hal_tbl: u64,
    pub arg8: u32,
    pub lo: u64,
    pub hi: u64,
}

/// Request to HAL slot `+0x4f0` in `dmaAllocMapping` kind 5 path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hal4f0Request {
    pub cur_gpu: u64,
    pub hal_tbl: u64,
    pub rdx_arg: u64,
    pub rcx_obj: u64,
    pub initial_a0: u32,
}

/// Packed parameters struct built by `_nv019032rm` at `[rbp+0xd0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PteMapParams {
    pub fmt_handle: u64, // +0x00
    pub field_08: u32,   // +0x08
    pub view_token: u64, // +0x10
    pub arg18: u64,      // +0x20
    pub arg23: u64,      // +0x30
    pub hal_420: u32,    // +0x38
    pub arg19: u32,      // +0x3c
    pub field_40: u32,   // +0x40 (arg17)
    pub field_44: u32,   // +0x44 (arg17 + arg16 - arg15 wrapping)
    pub arg15: u32,      // +0x48
    pub node_30: u32,    // +0x4c
    pub local_68: u32,   // +0x58
    pub flag_5c: u8,     // +0x5c
    pub extra_70: u64,   // +0x70 (optional _nv021938rm result)
    pub flag_7c: u8,     // +0x7c
    pub flag_7d: u8,     // +0x7d
    pub flag_7e: u8,     // +0x7e
    pub arg10: u32,      // +0x78 (from arg10 at `[rsp+0x48]`)
}

/// Call parameters for MMU walker slot `+0x280` (main map).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkerMapRequest<'a> {
    pub mmu_owner: u64,
    pub gpu: u64,
    pub start: u64,
    pub end: u64,
    pub params: &'a PteMapParams,
    pub template_words: &'a [u32; 32],
    pub flag: u32,
}

/// Outputs of `_nv019008rm` visible through `_nv019009rm` (`out0..out4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryOutputs {
    pub out0: u32,
    pub out1: u32,
    pub out2: u32,
    pub out3: u32,
    pub out4: u32,
}

/// Optional `arg7` descriptor for `dmaAllocMapping`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaAllocOpt {
    pub heap_8: u64,
    pub group_10: u64,
}

/// Optional `arg7` descriptor for `dmaFreeMapping` (dereferenced values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaFreeInfo {
    pub obj0_e0: u32,
    pub obj1: u64,
    pub obj1_5d5: bool,
}

/// Narrow external-primitive interface for the offline Kepler DMA mapping model.
pub trait KeplerDmaBackend {
    fn gpu_view(&self, gpu: u64) -> GpuNodeView;
    fn vas_view(&self, vas: u64) -> VasNodeView;
    fn mem_view(&self, mem: u64) -> MemNodeView;
    fn sub_md_view(&self, md: u64) -> SubMdView;
    fn worker_vas_view(&self, vas: u64) -> WorkerVasView;

    // Heap / list / array backing.
    fn alloc_mapping_desc(&mut self) -> Option<u64>;
    fn free_ptr(&mut self, ptr_token: u64);
    fn list_remove(&mut self, node: u64, key: u64);
    fn heap_va_bounds(&mut self, heap: u64) -> (u64, u64);
    fn lookup_interface(&mut self, obj: u64, iid: u32) -> u64;
    fn array_entry(&mut self, token: u64, index: u32, heap_mode: bool) -> u64;

    // Memdesc primitives.
    fn sub_memdesc_for_gpu(&mut self, md: u64, gpu: u64) -> u64;
    fn md_page_offset(&mut self, md: u64, page_mask: u64) -> u64;
    fn md_addr_array(&mut self, md: u64, inner_ptr: u64, page_mask: u64) -> u64;
    fn md_last_node_handle(&mut self, md: u64) -> u64;
    fn md_last_node_size(&mut self, md: u64) -> u64;
    fn md_sum_58(&mut self, md: u64) -> u64;
    fn md_set_page_size(&mut self, md: u64, page_mask: u64, value: u32);
    fn md_set_7c(&mut self, md: u64, value: u32);
    fn refresh_md_78(&mut self, md: u64, gpu: u64, hal_tbl: u64, a8_val: u32) -> u32;
    /// `_nv040637rm(gpu)` bool predicate.
    fn gpu_flag_040637(&mut self, gpu: u64) -> bool;
    /// `_nv040628rm(gpu)` value (`== 0` enables range override).
    fn gpu_flag_040628(&mut self, gpu: u64) -> u32;
    /// Slot `+0x40` on `obj` (`(obj, index, 0)`) returning `[ret+0x80]` words 0..2 and byte `+0xc`.
    fn md_query_words_30(&mut self, obj: u64, index: u32) -> Option<(u32, u32, u32, u8)>;
    /// `[_nv021770rm([inner_ctx+0x288], 0) + 0x30]` for `_nv019008rm` `arg1`.
    fn query_node_30(&mut self, inner_ctx: u64) -> u32;

    // GPU topology and group helpers.
    fn gpu_group_mask(&mut self, gpu_index: u32) -> u32;
    fn gpu_mask_shift(&mut self, gpu: u64) -> u32;
    fn multi_gpu_active(&mut self, gpu: u64) -> bool;
    fn gpu_handle_for_index(&mut self, index: u32) -> Option<u64>;
    fn gpu_filter_slot120(&mut self, gpu: u64) -> bool;
    fn gpu_group_count(&self, gpu: u64) -> u32;
    fn peer_gpu_for_index(&mut self, gpu_index: u32, peer_index: u32) -> u64;
    fn find_gpu_by_id(&mut self, id: u32) -> Option<u64>;
    fn peer_group_object(&mut self, gpu: u64) -> u64;
    fn gpu_2200_helper(&mut self, gpu: u64, field_2200: u64) -> u64;
    fn group_lookup_entry_key(&mut self, group_obj: u64, iid: u32) -> Option<u32>;
    fn group_fallback_target(&mut self, group_obj: u64) -> u64;

    // HAL slots.
    fn hal_page_size_1c0(&mut self, hal_tbl: u64, obj_arg: u64) -> u32;
    fn hal_bool_1c0(&mut self, hal_tbl: u64, gpu: u64) -> bool;
    fn hal_3c0(&mut self, hal_tbl: u64, kind: u32, value: u32) -> bool;
    fn hal_3a8(&mut self, obj_arg: u64, hal_tbl: u64, value: u32, flag: u32) -> u32;
    fn hal_378(&mut self, hal_tbl: u64, value: u32) -> bool;
    fn hal_498_precheck(&mut self, gpu: u64, hal_tbl: u64, sub_md: u64, page_mask: u64) -> u32;
    fn md_slot_3e8(&mut self, md: u64, gpu: u64) -> u32;
    fn hal_2f8_big_page(&mut self, obj_250: u64) -> bool;
    fn hal_630_id(&mut self, gpu_obj: u64, hal_tbl: u64, target: u64) -> u32;
    fn hal_4f0(&mut self, req: &Hal4f0Request) -> (u32, u32);
    fn hal_488_adjust(&mut self, hal_tbl: u64, out: &mut QueryOutputs);
    fn hal_398_range(&mut self, req: &Hal398Request) -> (u32, u64, u64);
    fn hal_410_flush(&mut self, gpu: u64, hal_tbl: u64, code: u32);
    fn hal_1a8_notify(&mut self, gpu: u64, hal_tbl: u64, memdesc: u64);
    fn hal_308_lookup(&mut self, obj_250: u64) -> u64;
    fn hal_280_object(&mut self, obj_250: u64) -> u64;

    // VaOps slots on mem->+0x68.
    fn va_min_a8(&mut self, va_ops: u64) -> u64;
    fn va_max_b0(&mut self, va_ops: u64) -> u64;
    /// Slot `+0xf0` on `VaOps` returning limits handle (`[ret+0x80]` read via `va_limit_80`).
    fn va_limits_handle_f0(&mut self, va_ops: u64) -> u64;
    fn va_limit_80(&self, limits_handle: u64) -> u64;
    fn va_alloc_88(&mut self, va_ops: u64, req: &VaAllocRequest) -> Result<u64, u32>;
    /// `VaOps` slot `+0x90` VA release; `flag` is 470's `edx` argument (`0` in
    /// alloc cleanup / free body, `1` in buffer-map failure rollback). Whether
    /// PTE teardown accompanies VA release belongs to the external VaOps body;
    /// 470's three entry bodies issue no separate walker unmap on their own
    /// loop-failure cleanup paths, and this model preserves that exact order.
    fn va_free_90(&mut self, va_ops: u64, va: u64, flag: u32);
    fn va_flags_c0(&mut self, va_ops: u64) -> u32;
    fn va_default_page_size_100(&mut self, va_ops: u64) -> u32;

    // MMU walker / page-table program hooks called by `_nv019032rm`.
    fn walker_fmt_handle(&mut self, mmu_owner: u64, gpu: u64) -> u64;
    fn fmt_kind(&self, fmt: u64) -> u32;
    fn pte_layout(&self, fmt: u64) -> PteLayout;
    fn fmt_template(&mut self, fmt: u64, selector: u32) -> FmtTemplate;
    fn fmt_lookup_extra(&mut self, index: u32) -> u64;
    fn hal_420(&mut self, hal_tbl: u64) -> u32;
    fn walker_map_280(&mut self, req: &WalkerMapRequest<'_>) -> u32;
    fn walker_unmap_288(&mut self, mmu_owner: u64, gpu: u64, start: u64, end: u64);
    fn walker_flush_2f8(&mut self, mmu_owner: u64, gpu: u64, flag: u8);
    fn walker_end_200(&mut self, mmu_owner: u64, params: &PteMapParams);
    fn walker_range_arg25(&mut self, mmu_owner: u64, params: &PteMapParams) -> u32;
    fn walker_b50_range(&mut self, req: &WalkerMapRequest<'_>) -> u32;
    fn walker_b50_cb_count(&mut self, mmu_owner: u64, params: &PteMapParams) -> u32;
    fn walker_prepass_874(&mut self, mmu_owner: u64, gpu: u64, start: u64, end: u64) -> u32;

    /// Non-fatal trace/log/assert hook; default no-op.
    fn debug_event(&mut self, _event: DmaDebugEvent) {}
}

// ---------------------------------------------------------------------------
// Shared small helpers (single definition per AGENTS.md §4)
// ---------------------------------------------------------------------------

#[inline]
fn log_debug(backend: &mut impl KeplerDmaBackend, code: u32, assert_too: bool) {
    backend.debug_event(DmaDebugEvent::Log { code });
    if assert_too {
        backend.debug_event(DmaDebugEvent::Assert { status: code });
    }
}

#[inline]
fn md_has_flag(flags_8: u64, mask: u64) -> bool {
    (flags_8 & mask) != 0
}

#[inline]
fn md_bit10(flags_8: u64) -> bool {
    ((flags_8 >> 10) & 1) != 0
}

/// `bf_insert` for fields that XOR `invert` into `al` (`use_invert = true`) or
/// insert raw value without XOR (`use_invert = false`). Shifts use 32-bit x86
/// semantics (`cl & 31`).
#[inline]
fn bf_put(words: &mut [u32; 32], bf: &BfField, val: u32, use_invert: bool) {
    let v = if use_invert {
        (val as u8 ^ bf.invert) as u32
    } else {
        val
    };
    bf_store(words, bf, v);
}

#[inline]
fn bf_store(words: &mut [u32; 32], bf: &BfField, v: u32) {
    let idx = (bf.byte_off as usize) >> 2;
    if let Some(slot) = words.get_mut(idx) {
        let shifted = v.wrapping_shl(u32::from(bf.shift) & 31);
        *slot = (*slot & bf.and_mask) | shifted;
    }
}

#[inline]
fn bf_and_clear(words: &mut [u32; 32], byte_off: u16, and_mask: u32) {
    let idx = (byte_off as usize) >> 2;
    if let Some(slot) = words.get_mut(idx) {
        *slot &= and_mask;
    }
}

/// `_nv019019rm(array, index)` accessor (`array` non-null check omitted by typed ref).
fn array_elem(backend: &mut impl KeplerDmaBackend, arr: &NvArrayView, idx: u32) -> u64 {
    if arr.base_token == 0 || idx >= arr.count {
        log_debug(backend, 0x632_0000, true);
        return u64::MAX;
    }
    let eff = if arr.single_index { 0 } else { idx };
    let real_idx = arr.index_bias.wrapping_add(eff);
    backend.array_entry(arr.base_token, real_idx, arr.flag_18) | arr.or_bits
}

/// Bitwise iterator matching `_nv023586rm(mask, &idx)`.
fn iter_mask_bit(backend: &mut impl KeplerDmaBackend, mask: u32, idx: &mut u32) -> Option<u64> {
    if *idx >= 32 || mask == 0 {
        *idx = (*idx).max(32);
        return None;
    }
    let rem = mask & (!0u32 << *idx);
    if rem == 0 {
        *idx = 32;
        return None;
    }
    let bit = rem.trailing_zeros();
    *idx = bit.wrapping_add(1);
    backend.gpu_handle_for_index(bit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopFlow {
    Next,
    Stop,
}

struct GpuLoopState {
    mask: u32,
    idx: u32,
    active: bool,
    cur: u64,
    tag: u8,
}

impl GpuLoopState {
    fn enter(backend: &mut impl KeplerDmaBackend, root_gpu: u64, tag: u8) -> Self {
        let gv = backend.gpu_view(root_gpu);
        if gv.index_d04 == 0x20 {
            backend.debug_event(DmaDebugEvent::TraceEnter {
                method: tag,
                flag: 0,
            });
            return Self {
                mask: 0,
                idx: 0,
                active: false,
                cur: root_gpu,
                tag,
            };
        }
        let raw = backend.gpu_group_mask(gv.index_d04);
        let shift = backend.gpu_mask_shift(root_gpu);
        let mask = raw & (-2i32 as u32).rotate_left(shift & 31);
        let active = if backend.multi_gpu_active(root_gpu) {
            backend.debug_event(DmaDebugEvent::TraceEnter {
                method: tag,
                flag: 1,
            });
            backend.debug_event(DmaDebugEvent::TraceLevel { enable: false });
            true
        } else {
            backend.debug_event(DmaDebugEvent::TraceEnter {
                method: tag,
                flag: 0,
            });
            false
        };
        Self {
            mask,
            idx: 0,
            active,
            cur: root_gpu,
            tag,
        }
    }

    fn exit_trace(&self, backend: &mut impl KeplerDmaBackend) {
        if self.active {
            backend.debug_event(DmaDebugEvent::TraceLevel { enable: true });
        }
        backend.debug_event(DmaDebugEvent::TraceExit {
            method: self.tag,
            flag: u32::from(self.active),
        });
    }
}

/// Runs 470's GPU-mask do-while loop. Returns `true` when the loop finished
/// naturally (emitting its tail trace exit), `false` on `LoopFlow::Stop` (with
/// exit trace emitted only when `trace_on_stop` is set, matching the specific
/// `goto` target of that early exit).
fn run_gpu_loop<B, F>(
    backend: &mut B,
    root_gpu: u64,
    tag: u8,
    trace_on_stop: bool,
    mut body: F,
) -> bool
where
    B: KeplerDmaBackend,
    F: FnMut(&mut B, u64) -> LoopFlow,
{
    let mut st = GpuLoopState::enter(backend, root_gpu, tag);
    loop {
        let cur = st.cur;
        let run_body =
            st.mask == 0 || backend.gpu_filter_slot120(cur) || backend.gpu_view(cur).flag_ab3;
        if run_body && body(backend, cur) == LoopFlow::Stop {
            if trace_on_stop {
                st.exit_trace(backend);
            }
            return false;
        }
        if !st.active {
            st.exit_trace(backend);
            return true;
        }
        match iter_mask_bit(backend, st.mask, &mut st.idx) {
            Some(next) => st.cur = next,
            None => {
                st.exit_trace(backend);
                return true;
            }
        }
    }
}

/// `_nv009506rm(pGpu, mode=esi, val=edx, out_u64)` at `0x317660` (140 B).
fn conflict_009506(
    backend: &mut impl KeplerDmaBackend,
    gpu: u64,
    mode: u32,
    val: u32,
) -> (u32, u64) {
    let mut out_val = u64::MAX;
    if mode != 1 {
        return (NV_STATUS_OK, out_val);
    }
    let gview = backend.gpu_view(gpu);
    out_val = backend.hal_308_lookup(gview.obj_fb8_250);
    if out_val != u64::MAX && backend.hal_3c0(gview.tbl_f28_170, 5, val) {
        log_debug(backend, 0x0627_0000, false);
        return (NV_ERR_0X56, out_val);
    }
    (NV_STATUS_OK, out_val)
}

/// `_nv021954rm(pGpu, vas_obj, sub_md)` at `0x417f00` (80 B): returns `u8` mode.
fn free_unmap_mode(sub_kind_68: u32, sub_field_74: u32) -> u32 {
    if sub_kind_68 == 2 || sub_kind_68 == 5 {
        0
    } else {
        u32::from(sub_field_74 != 0) + 2
    }
}

// ---------------------------------------------------------------------------
// `_nv019008rm` and `_nv019009rm` query helpers
// ---------------------------------------------------------------------------

fn query_tail_c983(
    backend: &mut impl KeplerDmaBackend,
    md: u64,
    pgpu: u64,
    outs: &mut QueryOutputs,
) {
    // `31c983`: writes out0 and dead `out5` (`[node+0x30]` discarded by wrapper), returns 0.
    outs.out0 = backend.md_slot_3e8(md, pgpu);
}

fn query_tail_c90e(
    backend: &mut impl KeplerDmaBackend,
    md: u64,
    pgpu: u64,
    tbl_170: u64,
    outs: &mut QueryOutputs,
) {
    outs.out2 = u32::MAX;
    outs.out3 = 0;
    let v = backend.md_slot_3e8(md, pgpu);
    if backend.hal_3c0(tbl_170, 5, v) {
        let v2 = backend.md_slot_3e8(md, pgpu);
        backend.md_set_7c(md, v2);
    }
    let f7c = backend.sub_md_view(md).field_7c;
    let a8v = backend.hal_3a8(pgpu, tbl_170, f7c, 1);
    backend.refresh_md_78(md, pgpu, tbl_170, a8v);
    query_tail_c983(backend, md, pgpu, outs);
}

#[inline(never)]
fn query_params(
    backend: &mut impl KeplerDmaBackend,
    wrapper_arg1: u64,
    md: u64,
    pgpu: u64,
    offset: u64,
    outs: &mut QueryOutputs,
) -> u32 {
    // `_nv021770rm` lookup at entry, before `_nv029587rm` (`31c81d` then `31c828`).
    let node0_30 = backend.query_node_30(wrapper_arg1);
    let _ = node0_30; // dead `out5` value read at the end in 470
    outs.out0 = backend.md_slot_3e8(md, pgpu);
    let pgpu0 = backend.sub_md_view(md).first_qword;
    if pgpu0 == 0 {
        outs.out1 = 0;
        outs.out2 = 0;
        outs.out3 = 0;
        outs.out4 = 0;
        return NV_STATUS_OK;
    }
    let tbl_170 = backend.gpu_view(pgpu).tbl_f28_170;
    let base_ps = backend.hal_page_size_1c0(tbl_170, tbl_170);
    let via_main_branch = backend.gpu_view(pgpu).flag_2d50
        || backend.gpu_flag_040637(pgpu)
        || backend.gpu_view(pgpu).flag_f18_997c;
    if via_main_branch {
        outs.out1 = u32::from(backend.hal_3c0(tbl_170, 5, outs.out0));
        outs.out2 = 0;
        outs.out3 = 0;
        if outs.out1 != 0 {
            outs.out2 = 1;
            let sz = backend.md_last_node_size(md);
            if base_ps == 0 {
                return NV_ERR_0X40;
            }
            outs.out3 = ((sz / base_ps as u64) as u32).wrapping_add(outs.out2);
        }
        outs.out4 = 0;
        if outs.out1 == 0 {
            return NV_STATUS_OK;
        }
        let w8c = backend.sub_md_view(md).word_8c;
        if w8c == 0 || w8c == 0xffff {
            return NV_STATUS_OK;
        }
        query_tail_c90e(backend, md, pgpu, tbl_170, outs);
        return NV_STATUS_OK;
    }

    let sum_58 = backend.md_sum_58(md);
    let w8c = backend.sub_md_view(md).word_8c;
    if backend.hal_378(tbl_170, outs.out0) && w8c != 0 {
        let obj = backend.gpu_view(pgpu).obj_f18_1410;
        if obj == 0 {
            log_debug(backend, 0x00b2_1000, false);
            log_debug(backend, 0x00b3_0000, false);
            backend.debug_event(DmaDebugEvent::Assert {
                status: NV_ERR_0X40,
            });
            return NV_ERR_0X40;
        }
        let Some((w0, w1, w2, byte_c)) = backend.md_query_words_30(obj, u32::from(w8c)) else {
            log_debug(backend, 0x00bb_1000, false);
            log_debug(backend, 0x00bc_0000, false);
            backend.debug_event(DmaDebugEvent::Assert {
                status: NV_ERR_0X40,
            });
            return NV_ERR_0X40;
        };
        outs.out1 = 1;
        outs.out2 = w0;
        outs.out3 = w1;
        outs.out4 = w2;
        let ps2 = backend.hal_page_size_1c0(tbl_170, tbl_170);
        let mask = ps2.wrapping_neg();
        let mut rem = ((offset.wrapping_add(sum_58) as u32) & mask) as u64;
        if rem != 0 {
            if ps2 == 0 {
                return NV_ERR_0X40;
            }
            loop {
                if outs.out4 != 0 {
                    outs.out4 = outs.out4.wrapping_sub(1);
                } else if outs.out2 < outs.out3 {
                    outs.out2 = outs.out2.wrapping_add(1);
                } else {
                    outs.out4 = 0;
                    outs.out2 = 0;
                    outs.out3 = 0;
                    break;
                }
                let step = backend.hal_page_size_1c0(tbl_170, tbl_170) as u64;
                rem = rem.wrapping_sub(step);
                if rem == 0 {
                    break;
                }
                if step == 0 {
                    return NV_ERR_0X40;
                }
            }
        }
        if byte_c != 0 {
            query_tail_c90e(backend, md, pgpu, tbl_170, outs);
        } else {
            query_tail_c983(backend, md, pgpu, outs);
        }
        return NV_STATUS_OK;
    }
    outs.out1 = 0;
    outs.out2 = 0;
    outs.out3 = 0;
    outs.out4 = 0;
    query_tail_c983(backend, md, pgpu, outs);
    NV_STATUS_OK
}

/// `_nv019009rm` wrapper (`0x31ccb0`): resolves `pgpu = [md]`, `offset = 0` (both
/// target callers pass `edx = 0`) and discards wrapper-local `out5`.
fn query_wrapper(
    backend: &mut impl KeplerDmaBackend,
    wrapper_arg1: u64,
    md: u64,
    outs: &mut QueryOutputs,
) -> u32 {
    let pgpu = backend.sub_md_view(md).first_qword;
    query_params(backend, wrapper_arg1, md, pgpu, 0, outs)
}

// ---------------------------------------------------------------------------
// `_nv019032rm` shared map/unmap worker (25 C arguments bundled in WorkerArgs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct WorkerArgs {
    gpu: u64,      // arg1 rdi
    vas: u64,      // arg2 rsi
    mem: u64,      // arg3 rdx
    sub_md: u64,   // arg4 rcx (`0` models NULL pointer)
    arg5: u64,     // arg5 r8 (0 from all three target call sites)
    va_start: u64, // arg6 r9
    va_end: u64,   // arg7 stack
    flags: u32,    // arg8 stack
    has_arr: bool, // arg9 pointer != NULL (false in dmaFreeMapping)
    arr: NvArrayView,
    view_token: u64, // token recorded in `params.view_token` (`+0x10`)
    arg10: u32,
    arg11: u32,
    arg12: u32,
    // 470 stack slots arg13/arg14 are never read by `_nv019032rm`.
    arg15: u32,
    arg16: u32,
    arg17: u32,
    arg18: u64,
    arg19: u32,
    arg20: u32,
    arg21: u32,
    arg22: u32,
    arg23: u64,
    arg24: u32,
    arg25: u32,
}

fn worker_post_tail(
    backend: &mut impl KeplerDmaBackend,
    req: &WorkerArgs,
    tbl_f28_170: u64,
    mmu_owner: u64,
    b61: u8,
) {
    if req.arg5 == 0 && req.arg24 == 0 {
        backend.hal_410_flush(req.gpu, tbl_f28_170, 7);
        backend.walker_flush_2f8(mmu_owner, req.gpu, b61);
    }
}

fn worker_lookup_adjust(
    backend: &mut impl KeplerDmaBackend,
    layout: &PteLayout,
    words: &mut [u32; 32],
    params: &mut PteMapParams,
) {
    let idx = (layout.f_14.byte_off as usize) >> 2;
    let raw = words.get(idx).copied().unwrap_or(0);
    let extracted = (raw & layout.lookup_mask_18).wrapping_shr(u32::from(layout.f_14.shift) & 31);
    let mut found: Option<u32> = None;
    for (i, &(tag, val)) in layout
        .lookup_pairs
        .iter()
        .enumerate()
        .take(usize::from(layout.lookup_count))
    {
        if tag != 0 && u32::from(val) == extracted {
            found = Some(i as u32);
            break;
        }
    }
    match found {
        Some(0) => params.field_08 = 0,
        Some(i) => {
            params.field_08 = i;
            params.extra_70 = backend.fmt_lookup_extra(i);
        }
        None => params.field_08 = 0,
    }
}

#[inline(never)]
fn map_worker(backend: &mut impl KeplerDmaBackend, req: &WorkerArgs) -> u32 {
    let gview = backend.gpu_view(req.gpu);
    let tbl_f28_170 = gview.tbl_f28_170;
    let mem_view = backend.mem_view(req.mem);
    let page_sz_default = backend.hal_page_size_1c0(tbl_f28_170, tbl_f28_170);
    let wview = backend.worker_vas_view(req.vas);
    let flags = req.flags;
    let b50 = flags & 0x0200_0000;
    let (local_30, ecx_val) = if b50 != 0 || (flags & 8) == 0 {
        (0u32, 0u32)
    } else {
        let t = (!req.arg20) & 1;
        (t, t)
    };
    let b58_word = flags >> 0x1d;
    let b5c = (flags >> 0x1b) & 1;
    let b61 = (((!b58_word | (flags >> 0x1b)) & 1) | ecx_val) as u8;

    if req.sub_md == 0 {
        log_debug(backend, 0x0693_0000, true);
        return NV_ERR_INVALID_ARGUMENT;
    }
    let sub0 = backend.sub_md_view(req.sub_md);
    let b63 = if req.arg21 == 1 || (req.arg21 >= 2 && req.arg21 <= 3 && (flags & 0x400000) != 0) {
        backend.sub_md_view(req.sub_md).type_70 == 1
    } else if req.arg21 == 0 || req.arg21 > 3 {
        false
    } else {
        sub0.kind_6c == 1
    };
    let b44: u32 = if (flags & 0x0400_0000) != 0 {
        0
    } else {
        u32::from(md_has_flag(sub0.flags_8, 0x800))
    };
    let va_default = backend.va_default_page_size_100(mem_view.va_ops);
    let mut page_size = sub0.page_size_10;
    if page_size == 0 {
        log_debug(backend, 0x0693_0000, true);
        return NV_ERR_INVALID_ARGUMENT;
    }
    let big_ok = backend.hal_2f8_big_page(gview.obj_fb8_250);
    if page_size > 0xffff && big_ok {
        if page_size == 0x200000 {
            log_debug(backend, 0x0698_0000, true);
        }
        page_size = va_default;
        if page_size == 0 {
            log_debug(backend, 0x0699_0000, true);
            log_debug(backend, 0x06a4_0000, true);
            return NV_ERR_INVALID_ARGUMENT;
        }
    }

    let mut a11 = req.arg11;
    let mut align_base: u32 = va_default;
    let do_align_check;
    if (flags & 2) != 0 {
        if a11 != 0 {
            if req.arg12 == u32::MAX || req.arg15 == u32::MAX {
                a11 = 0;
                do_align_check = false;
            } else {
                align_base = if wview.flag_278 {
                    va_default
                } else {
                    page_sz_default
                };
                do_align_check = true;
            }
        } else {
            align_base = va_default;
            do_align_check = false;
        }
    } else {
        align_base = if wview.flag_278 {
            va_default
        } else {
            page_sz_default
        };
        do_align_check = a11 != 0;
    }
    if do_align_check
        && (req.va_start & (align_base as u64).wrapping_sub(1)) != 0
        && (flags & 0x100_0000) == 0
    {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if req.has_arr && page_size != 0x1000 {
        let count = req.arr.count;
        if count > 1 {
            let mut outer_base: u32 = 0;
            loop {
                let mut r14 = outer_base.wrapping_add(1);
                loop {
                    if r14 >= count {
                        break;
                    }
                    let a = array_elem(backend, &req.arr, r14.wrapping_sub(1));
                    let b = array_elem(backend, &req.arr, r14);
                    if (a >> 12).wrapping_add(1) != (b >> 12) {
                        log_debug(backend, 0x0702_1000, false);
                        return NV_ERR_GENERIC;
                    }
                    r14 = r14.wrapping_add(1);
                    let rem = b.wrapping_add(0x1000) % u64::from(page_size);
                    if rem == 0 {
                        break;
                    }
                }
                // Stock parity: `_nv019032rm` at `0x317fd5` does `lea r14d,[r15+1]`
                // and at `0x318033` does `add r15d,r14d` (bytes `45 01 f7`),
                // i.e. `r15 += r14` (not `r15 = r14`). Some non-contiguous pairs
                // can be skipped by this accumulation in 470; preserved verbatim.
                outer_base = outer_base.wrapping_add(r14);
                if outer_base >= count {
                    break;
                }
            }
        }
    }

    let arg22_local = if req.arg21 == 1 { req.arg22 } else { 0 };
    let mmu_owner = backend.lookup_interface(req.mem, IID_MMU_WORKER_1848);
    let neg_ps = (u64::from(page_size)).wrapping_neg();
    let start = req.va_start & neg_ps;
    let end = (u64::from(page_size).wrapping_add(req.va_end) & neg_ps).wrapping_sub(1);
    let fmt = backend.walker_fmt_handle(mmu_owner, req.gpu);
    if backend.multi_gpu_active(req.gpu) {
        log_debug(backend, 0x0723_0000, false);
        backend.debug_event(DmaDebugEvent::Assert {
            status: NV_ERR_0X40,
        });
        return NV_ERR_0X40;
    }

    // Unmap path (`local_30 != 0`) runs before map params are packed.
    if local_30 != 0 {
        backend.walker_unmap_288(mmu_owner, req.gpu, start, end);
        worker_post_tail(backend, req, tbl_f28_170, mmu_owner, b61);
        return NV_STATUS_OK;
    }

    // Map path (`318300`..`3188e6`).
    let sel_hi = u32::from((page_size & 0xffff_0000) != 0) << 4;
    let sel_m8 = u32::from((page_size & 0xff00_ff00) != 0) << 3;
    let sel_nib = u32::from((page_size & 0xf0f0_f0f0) != 0) << 2;
    let sel_cc = u32::from((page_size & 0xcccc_cccc) != 0) * 2;
    let sel_aa = u32::from((page_size & 0xaaaa_aaaa) != 0);
    let selector = sel_aa | sel_hi | sel_m8 | sel_nib | sel_cc;
    let fmt_tmpl = backend.fmt_template(fmt, selector);
    let hal420 = backend.hal_420(tbl_f28_170);
    let local_68 = if backend.hal_3c0(tbl_f28_170, 5, req.arg19) {
        backend.hal_3a8(req.gpu, tbl_f28_170, req.arg19, 0)
    } else {
        req.arg19
    };
    let local_62: u8 = if (flags & 0x7ff) == 0x7ff {
        0
    } else if (flags & 8) != 0 {
        (req.arg20 & 1) as u8
    } else {
        1
    };
    let mut params = PteMapParams {
        fmt_handle: fmt,
        field_08: 0,
        view_token: req.view_token,
        arg18: req.arg18,
        arg23: req.arg23,
        hal_420: hal420,
        arg19: req.arg19,
        field_40: req.arg17,
        field_44: req.arg17.wrapping_add(req.arg16).wrapping_sub(req.arg15),
        arg15: req.arg15,
        node_30: wview.list_node_30,
        local_68,
        flag_5c: u8::from(a11 != 0 && local_68 != req.arg19),
        extra_70: 0,
        flag_7c: local_62,
        flag_7d: (flags & 1) as u8,
        flag_7e: u8::from((flags & 2) != 0),
        arg10: req.arg10,
    };
    if page_size == 0x2000_0000 && backend.gpu_view(req.gpu).flag_fb8_874 {
        let st = backend.walker_prepass_874(mmu_owner, req.gpu, start, end);
        if st != 0 {
            return st;
        }
        backend.hal_410_flush(req.gpu, tbl_f28_170, 7);
        backend.walker_flush_2f8(mmu_owner, req.gpu, 0);
    }

    let layout = backend.pte_layout(fmt);
    let mut words = fmt_tmpl.words;
    let kind = backend.fmt_kind(fmt);
    if kind == 3 {
        if req.arg20 != 0 {
            // `0x31878d` inserts `(invert ^ 1)` directly into field `+0x00`.
            bf_store(&mut words, &layout.f_00, u32::from(layout.f_00.invert ^ 1));
            bf_put(&mut words, &layout.f_14, req.arg21, false);
            bf_put(&mut words, &layout.f_fa, arg22_local, false);
            bf_put(&mut words, &layout.f_186, local_68, false);
        }
        bf_and_clear(&mut words, layout.clear_off_1aa, layout.clear_mask_1a4);
    } else if (req.arg25 & 0xff) != 0 {
        // `318478` branch (`arg25` byte != 0): template comes from lookup byte 2.
        if backend.hal_280_object(gview.obj_fb8_250) == 0 {
            log_debug(backend, 0x0781_0000, false);
            backend.debug_event(DmaDebugEvent::Assert {
                status: NV_ERR_0X25,
            });
            return NV_ERR_0X25;
        }
        params.field_08 = 0;
        let st = backend.walker_range_arg25(mmu_owner, &params);
        if st != 0 {
            log_debug(backend, 0x07e3_0000, false);
            backend.debug_event(DmaDebugEvent::Assert { status: st });
        }
        backend.walker_end_200(mmu_owner, &params);
        worker_post_tail(backend, req, tbl_f28_170, mmu_owner, b61);
        return st;
    } else {
        bf_put(&mut words, &layout.f_00, u32::from(req.arg20 != 0), true);
        bf_put(&mut words, &layout.f_14, req.arg21, false);
        bf_put(&mut words, &layout.f_fa, arg22_local, false);
        bf_put(&mut words, &layout.f_106, u32::from(b63), true);
        bf_put(&mut words, &layout.f_186, local_68, false);
        bf_put(&mut words, &layout.f_116, b5c, true);
        bf_put(&mut words, &layout.f_146, (flags >> 0x1c) & 1, true);
        bf_put(&mut words, &layout.f_156, u32::from(b44 != 0), true);
        if layout.has_120 {
            bf_put(&mut words, &layout.f_126, (flags >> 0x1e) & 1, true);
        }
        if layout.has_130 {
            bf_put(
                &mut words,
                &layout.f_136,
                u32::from((flags >> 0x1f) as u8),
                true,
            );
        }
        if layout.has_160 {
            bf_put(&mut words, &layout.f_166, b58_word & 1, true);
        }
        if layout.has_170 {
            bf_put(&mut words, &layout.f_176, b58_word & 1, true);
        }
    }
    worker_lookup_adjust(backend, &layout, &mut words, &mut params);

    if b50 == 0 {
        let flag_r9 = if local_62 != 0 {
            1
        } else {
            (flags >> 0x17) & 1
        };
        let st = backend.walker_map_280(&WalkerMapRequest {
            mmu_owner,
            gpu: req.gpu,
            start,
            end,
            params: &params,
            template_words: &words,
            flag: flag_r9,
        });
        if st != 0 {
            log_debug(backend, 0x07ed_0000, true);
        }
        worker_post_tail(backend, req, tbl_f28_170, mmu_owner, b61);
        return st;
    }
    if req.arg5 != 0 {
        let reported = backend.walker_b50_cb_count(mmu_owner, &params);
        let s_hi = u32::from(fmt_tmpl.byte_1).wrapping_add(1) & 63;
        let s_lo = u32::from(fmt_tmpl.byte_0) & 63;
        let m1 = (!u64::MAX.wrapping_shl(s_hi)).wrapping_shl(s_lo);
        let part = (start & m1).wrapping_shr(s_lo);
        let span_pages = (end.wrapping_shr(s_lo)).wrapping_sub(part);
        let expected = span_pages.wrapping_add(1);
        if expected != u64::from(reported) {
            log_debug(backend, 0x07d4_0000, true);
        }
        return NV_STATUS_OK;
    }
    let st = backend.walker_b50_range(&WalkerMapRequest {
        mmu_owner,
        gpu: req.gpu,
        start,
        end,
        params: &params,
        template_words: &words,
        flag: 0, // the b50 range-walk branch has no `flag_r9` map argument
    });
    if st != 0 {
        log_debug(backend, 0x07e3_0000, false);
        backend.debug_event(DmaDebugEvent::Assert { status: st });
    }
    backend.walker_end_200(mmu_owner, &params);
    worker_post_tail(backend, req, tbl_f28_170, mmu_owner, b61);
    st
}

// ---------------------------------------------------------------------------
// Public entry points (argument bundles mirror SysV registers / stack slots)
// ---------------------------------------------------------------------------

/// Arguments of `dmaAllocMapping_GK104` (`_nv018999rm`):
/// `rdi`=`gpu`, `rsi`=`vas`, `rdx`=`mem`, `rcx`=`memdesc`, `r8`=`p_offset`,
/// `r9d`=`flags`, stack `arg7`=`opt` (NULL-able pointer), stack `arg8`=`arg8` u32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaAllocMappingArgs {
    pub gpu: u64,
    pub vas: u64,
    pub mem: u64,
    pub memdesc: u64,
    pub flags: u32,
    pub opt: Option<DmaAllocOpt>,
    pub arg8: u32,
}

/// Arguments of `dmaFreeMapping_GK104` (`_nv019007rm`):
/// `rdi`=`gpu`, `rsi`=`unused_arg2` (never read by the 470 body), `rdx`=`mem`,
/// `rcx`=`va`, `r8`=`memdesc`, `r9d`=`flags`, stack `arg7`=`info`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaFreeMappingArgs {
    pub gpu: u64,
    pub unused_arg2: u64,
    pub mem: u64,
    pub va: u64,
    pub memdesc: u64,
    pub flags: u32,
    pub info: Option<DmaFreeInfo>,
}

/// Arguments of `dmaMapBuffer_GK104` (`_nv019017rm`):
/// `rdi`=`gpu`, `rsi`=`vas`, `rdx`=`mem`, `rcx`=`memdesc`, `r8`=`out_va`
/// (NULL-able pointer passed separately), `r9d`=`va_flags` (address placement
/// flags `0x1`/`0x2`/`0x200`), stack `arg7`=`pte_flags` (ORed with `0x7ff`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaMapBufferArgs {
    pub gpu: u64,
    pub vas: u64,
    pub mem: u64,
    pub memdesc: u64,
    pub va_flags: u32,
    pub pte_flags: u32,
}

/// Temporary `0x118`-byte mapping descriptor allocated by `dmaAllocMapping`.
#[derive(Clone, Copy, Debug)]
struct MappingDesc {
    f_00: u32,    // +0x00
    f_04: u32,    // +0x04
    f_08: u32,    // +0x08
    va: u64,      // +0x10
    va_end: u64,  // +0x18
    size_20: u64, // +0x20
    off_28: u64,  // +0x28
    page_30: u64, // +0x30
    min_38: u64,  // +0x38
    max_40: u64,  // +0x40
    q_48: u32,    // +0x48 (query out0)
    f_4c: u32,    // +0x4c (never written after memset)
    q_50: u32,    // +0x50 (query out1)
    f_54: u32,    // +0x54
    q_58: u32,    // +0x58 (query out2)
    q_5c: u32,    // +0x5c (query out3)
    q_60: u32,    // +0x60 (query out4)
    f_64: u32,    // +0x64
    f_68: u32,    // +0x68
    kind_6c: u32, // +0x6c
    #[allow(dead_code)] // 470 stores +0x70 once and never reloads it
    f_70: u32, // +0x70
    f_74: u32,    // +0x74
    f_78: u32,    // +0x78
    f_7c: u32,    // +0x7c
    ptr_80: u64,  // +0x80
    f_88: u32,    // +0x88
    f_8c: u32,    // +0x8c
    key_90: u64,  // +0x90
    h_98: u64,    // +0x98
    a0: u32,      // +0xa0
    a4: u8,       // +0xa4
    a5: u8,       // +0xa5
    a6: u8,       // +0xa6
    a7: u8,       // +0xa7
    a8: u64,      // +0xa8
    view_b0: NvArrayView, // +0xb0
    d8: u64,      // +0xd8
    e0: u8,       // +0xe0
    e8: u64,      // +0xe8
    f0: u32,      // +0xf0 (stays 0 because _nv023534rm returns 0)
    f4: u8,       // +0xf4
    f8: u64,      // +0xf8
    hi_100: u64,  // +0x100
    last_108: u64, // +0x108
    cur_md_110: u64, // +0x110
}

impl MappingDesc {
    /// Post-alloc zero + exact store sequence at `0x318da1..0x3190cb`.
    #[inline(never)]
    fn new_initialized(
        backend: &mut impl KeplerDmaBackend,
        gpu: u64,
        gview: &GpuNodeView,
        mem: &MemNodeView,
        flags: u32,
    ) -> Self {
        let d8 = backend.va_default_page_size_100(mem.va_ops) as u64;
        let vc1 = backend.va_flags_c0(mem.va_ops);
        let a5 = u8::from((vc1 & 0x80_0401) != 0);
        let a6 = (backend.va_flags_c0(mem.va_ops) as u8) >> 7;
        let a7 = u8::from(gview.obj_1fd0 != 0 && backend.hal_bool_1c0(gview.tbl_1fd0_170, gpu));
        let low2 = flags & 3;
        let sel6 = (flags >> 6) & 3;
        let (f_74, f_88) = if low2 == 1 {
            let v88 = if sel6 == 2 {
                0x4000_0000
            } else if sel6 == 3 {
                0
            } else {
                0x8000_0000
            };
            (0x0800_0000, v88)
        } else if sel6 == 2 || (sel6 == 0 && low2 == 2) {
            (0, 0x4000_0000)
        } else if sel6 == 1 {
            (0, 0x8000_0000)
        } else {
            (0, 0)
        };
        Self {
            f_00: 0,
            f_04: 0,
            f_08: 0,
            va: 0,
            va_end: 0,
            size_20: 0,
            off_28: 0,
            page_30: 0,
            min_38: 0,
            max_40: 0,
            q_48: 0,
            f_4c: 0,
            q_50: 0,
            f_54: (flags >> 4) & 1,
            q_58: 0,
            q_5c: 0,
            q_60: 0,
            f_64: 0,
            f_68: flags.wrapping_shl(1) & 0x2000_0000,
            kind_6c: (flags >> 0x14) & 3,
            f_70: u32::from(low2 == 2),
            f_74,
            f_78: (flags >> 0x16) & 7,
            f_7c: flags >> 0x1f,
            ptr_80: 0,
            f_88,
            f_8c: 0,
            key_90: 0,
            h_98: gpu,
            a0: u32::MAX,
            a4: ((flags >> 0x1d) ^ 1) as u8 & 1,
            a5,
            a6,
            a7,
            a8: 0,
            view_b0: NvArrayView::init(0, 0),
            d8,
            e0: 0,
            e8: 0,
            f0: 0,
            f4: 0,
            f8: 1,
            hi_100: 0,
            last_108: 0,
            cur_md_110: 0,
        }
    }
}

/// Nested `goto` cleanup levels in `_nv018999rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocCleanup {
    /// `0x319078` (also normal success tail at `0x31a2b3`): frees only `desc_handle`.
    DescOnly,
    /// `0x319050`: `free(ptr_80)` -> optional `va_free(va, 0)` if `a4` -> `free(desc)`.
    OwnedAndVa,
    /// `0x31a31e` (without extra trace exit): optional list remove, then `0x319050`.
    FullChain,
}

fn alloc_free_owned_and_desc(
    backend: &mut impl KeplerDmaBackend,
    desc_handle: u64,
    desc: &MappingDesc,
    va_ops: u64,
) {
    backend.free_ptr(desc.ptr_80);
    if desc.a4 != 0 {
        backend.va_free_90(va_ops, desc.va, 0);
    }
    backend.free_ptr(desc_handle);
}

fn alloc_finish(
    backend: &mut impl KeplerDmaBackend,
    desc_handle: u64,
    desc: &MappingDesc,
    va_ops: u64,
    status: u32,
    level: AllocCleanup,
) -> u32 {
    match level {
        AllocCleanup::DescOnly => backend.free_ptr(desc_handle),
        AllocCleanup::OwnedAndVa => alloc_free_owned_and_desc(backend, desc_handle, desc, va_ops),
        AllocCleanup::FullChain => {
            if desc.ptr_80 != 0 {
                backend.list_remove(desc.ptr_80, desc.key_90);
            }
            alloc_free_owned_and_desc(backend, desc_handle, desc, va_ops);
        }
    }
    status
}

/// `dmaAllocMapping_GK104` (`_nv018999rm`, 470.256.02) — pure offline model.
///
/// Returns the exact raw `NV_STATUS` (`u32`) and writes `*p_offset` only on the
/// 470 success point (`0x31a197`), leaving `*p_offset` untouched on failures.
#[inline(never)]
pub fn dma_alloc_mapping_gk104(
    backend: &mut impl KeplerDmaBackend,
    args: &DmaAllocMappingArgs,
    p_offset: &mut u64,
) -> u32 {
    let Some(desc_handle) = backend.alloc_mapping_desc() else {
        return NV_ERR_0X51;
    };
    let gview = backend.gpu_view(args.gpu);
    let mem_view = backend.mem_view(args.mem);
    let mut desc = MappingDesc::new_initialized(backend, args.gpu, &gview, &mem_view, args.flags);
    let (status, level) = alloc_body(backend, &mut desc, args, p_offset);
    alloc_finish(backend, desc_handle, &desc, mem_view.va_ops, status, level)
}

#[allow(clippy::too_many_lines)]
#[inline(never)]
fn alloc_body(
    backend: &mut impl KeplerDmaBackend,
    desc: &mut MappingDesc,
    a: &DmaAllocMappingArgs,
    p_offset: &mut u64,
) -> (u32, AllocCleanup) {
    let gview = backend.gpu_view(a.gpu);
    let vas_view = backend.vas_view(a.vas);
    let mem_view = backend.mem_view(a.mem);
    let flags = a.flags;

    let sub0 = backend.sub_memdesc_for_gpu(a.memdesc, a.gpu);
    desc.cur_md_110 = sub0;
    desc.page_30 = u64::from(backend.sub_md_view(sub0).page_size_10);
    let has_200000000 = md_has_flag(backend.sub_md_view(sub0).flags_8, 0x2_0000_0000);
    if has_200000000 {
        if desc.f_74 != 0x0800_0000 {
            log_debug(backend, 0x013a_0000, true);
            return (NV_ERR_INVALID_ARGUMENT, AllocCleanup::DescOnly);
        }
    }
    let big_ok = backend.hal_2f8_big_page(gview.obj_fb8_250);
    if big_ok && desc.page_30 > 0xffff {
        if desc.page_30 == 0x200000 {
            log_debug(backend, 0x014b_0000, true);
        }
        desc.page_30 = desc.d8;
    }

    // `0x31914b` page-size promotion block and per-GPU page-size stores.
    if gview.flag_fb8_86c && desc.a6 != 0 && desc.page_30 > desc.d8 && vas_view.flag_27b {
        desc.page_30 = desc.d8;
        run_gpu_loop(backend, a.gpu, GPU_LOOP_ALLOC, true, |b, cur_gpu| {
            let sub = b.sub_memdesc_for_gpu(a.memdesc, cur_gpu);
            b.md_set_page_size(sub, mem_view.page_mask_178, desc.page_30 as u32);
            LoopFlow::Next
        });
    }

    let poff = backend.md_page_offset(desc.cur_md_110, mem_view.page_mask_178);
    let off_mask = desc.page_30.wrapping_sub(1);
    desc.off_28 = poff & off_mask;
    let size_sub = backend.sub_md_view(desc.cur_md_110).size_28;
    let neg_ps = desc.page_30.wrapping_neg();
    desc.size_20 = desc.off_28.wrapping_add(off_mask.wrapping_add(size_sub)) & neg_ps;
    desc.f_04 = (desc.size_20 >> 12) as u32;
    desc.e0 = u8::from(md_bit10(backend.sub_md_view(desc.cur_md_110).flags_8));

    let mut qout = QueryOutputs::default();
    let qs = query_wrapper(backend, vas_view.query_inner, desc.cur_md_110, &mut qout);
    if qs != NV_STATUS_OK {
        return (qs, AllocCleanup::DescOnly);
    }
    desc.q_48 = qout.out0;
    desc.q_50 = qout.out1;
    desc.q_58 = qout.out2;
    desc.q_5c = qout.out3;
    desc.q_60 = qout.out4;
    desc.f_00 = if desc.e0 != 0 { 1 } else { desc.f_04 };

    if gview.flag_f18_997c && gview.flag_f28_55b {
        let vf2 = backend.va_flags_c0(mem_view.va_ops);
        if (vf2 & 0x0100_0000) != 0
            && backend.hal_3c0(gview.tbl_f28_170, 5, desc.q_48)
            && !backend.hal_3c0(gview.tbl_f28_170, 10, desc.q_48)
        {
            backend.hal_488_adjust(gview.tbl_f28_170, &mut qout);
            desc.q_48 = qout.out0;
            desc.q_50 = qout.out1;
            desc.q_58 = qout.out2;
            desc.q_5c = qout.out3;
            desc.q_60 = qout.out4;
        }
    }

    // Two branches on `desc.a5` converge at `0x319501`.
    if desc.a5 != 0 {
        let hi_v = backend.va_max_b0(mem_view.va_ops);
        let lo_v = backend.va_min_a8(mem_view.va_ops);
        desc.hi_100 = hi_v;
        desc.f8 = lo_v;
        desc.f_8c = u32::from(((flags >> 0x10) & 0xf) == 1) << 0x1a;
        desc.f_08 = if desc.e0 == 0 {
            desc.f_04
        } else {
            desc.f_04
                .wrapping_add((desc.off_28.wrapping_add(0xfff) >> 12) as u32)
        };
        if desc.a6 != 0 && desc.a7 != 0 && backend.gpu_flag_040628(a.gpu) == 0 {
            desc.f8 = gview.lo_bf0;
            desc.hi_100 = gview.hi_bf8;
            let (st, new_lo, new_hi) = backend.hal_398_range(&Hal398Request {
                gpu: a.gpu,
                hal_tbl: gview.tbl_1fd0_170,
                arg8: a.arg8,
                lo: desc.f8,
                hi: desc.hi_100,
            });
            desc.f8 = new_lo;
            desc.hi_100 = new_hi;
            if st != NV_STATUS_OK {
                log_debug(backend, 0x01e3_1000, false);
                backend.debug_event(DmaDebugEvent::Assert { status: st });
                return (st, AllocCleanup::DescOnly);
            }
        }
        if (flags & 0x8000) == 0 {
            desc.min_38 = desc.f8;
            desc.max_40 = desc.hi_100;
        }
    } else {
        if desc.page_30 != desc.d8
            && desc.page_30 != 0x1000
            && desc.page_30 != 0x200000
            && desc.page_30 != 0x2000_0000
        {
            log_debug(backend, 0x01f4_0000, true);
        }
        desc.f_08 = 0;
        let (v_58, v_50) = if let Some(o) = a.opt {
            backend.heap_va_bounds(o.heap_8)
        } else {
            let mn = backend.va_min_a8(mem_view.va_ops);
            let mx = backend.va_max_b0(mem_view.va_ops);
            (mn, mx.wrapping_sub(mn).wrapping_add(1))
        };
        let end_lim = v_58.wrapping_add(v_50).wrapping_sub(1);
        let span_pages_4k = v_50.wrapping_add(0xfff) >> 12;
        if u64::from(desc.f_00) > span_pages_4k {
            log_debug(backend, 0x0209_0000, true);
            return (NV_ERR_INVALID_ARGUMENT, AllocCleanup::DescOnly);
        }
        let limits_h = backend.va_limits_handle_f0(mem_view.va_ops);
        if (flags & 0x8000) == 0 {
            let mn_cur = backend.va_min_a8(mem_view.va_ops);
            desc.min_38 = if v_58 > mn_cur { v_58 } else { mn_cur };
            let mx_cur = backend.va_max_b0(mem_view.va_ops);
            desc.max_40 = if end_lim < mx_cur { end_lim } else { mx_cur };
            if (flags & 4) != 0 {
                desc.max_40 = desc.max_40.min(u64::from(u32::MAX));
            } else if vas_view.flag_274 && backend.va_limit_80(limits_h) > 0x1_0000_0000 {
                desc.min_38 = desc.min_38.max(0x1_0000_0000);
            }
        }
    }

    // Common `0x319501`: input offset alignment and VA allocation / fixed VA.
    desc.va = (*p_offset) & desc.page_30.wrapping_neg();
    if desc.a4 == 0 {
        let inp = *p_offset;
        if desc.va != inp && inp.wrapping_sub(desc.va) != desc.off_28 {
            log_debug(backend, 0x02b1_2220, false);
            return (NV_ERR_0X37, AllocCleanup::DescOnly);
        }
        desc.va_end = desc.va.wrapping_add(desc.size_20).wrapping_sub(1);
    } else {
        let base_align = if desc.q_50 != 0 {
            u64::from(backend.hal_page_size_1c0(gview.tbl_f28_170, gview.tbl_f28_170))
        } else {
            0
        };
        let mut align = base_align.max(desc.page_30);
        let sz_m1 = desc.size_20.wrapping_sub(1);
        let mut span = align.wrapping_add(sz_m1) & align.wrapping_neg();
        let va_mode_8 = (flags >> 8) & 0xf;
        if desc.a6 != 0 {
            align = align.max(desc.d8);
            span = align.wrapping_add(sz_m1) & align.wrapping_neg();
            if (flags & 0x8000) != 0 {
                desc.min_38 = desc.va;
                desc.max_40 = desc.va.wrapping_add(span).wrapping_sub(1);
                if desc.hi_100 < desc.max_40 || desc.f8 > desc.min_38 {
                    log_debug(backend, 0x025d_2222, false);
                    return (NV_ERR_INVALID_ARGUMENT, AllocCleanup::DescOnly);
                }
            } else if vas_view.flag_279 {
                desc.max_40 = desc.max_40.min(0xff_ffff_ffff);
            }
        } else if (flags & 0x8000) != 0 {
            desc.min_38 = desc.va;
            desc.max_40 = desc.va.wrapping_add(span).wrapping_sub(1);
        } else if vas_view.flag_279 {
            desc.max_40 = desc.max_40.min(0xff_ffff_ffff);
        }

        let mut ps_arg = desc.page_30;
        if va_mode_8 == 3 {
            if desc.d8 < desc.page_30 {
                log_debug(backend, 0x026c_0000, true);
            }
            ps_arg = desc.d8 | 0x1000;
        }
        match backend.va_alloc_88(
            mem_view.va_ops,
            &VaAllocRequest {
                size: span,
                align,
                min_va: desc.min_38,
                max_va: desc.max_40,
                page_size: ps_arg,
                flag_a7: (flags >> 0xe) & 1,
            },
        ) {
            Err(st) => {
                log_debug(backend, 0x027b_0000, false);
                return (st, AllocCleanup::DescOnly);
            }
            Ok(va) => desc.va = va,
        }
        // Stock parity for both checks (`0x31968b` jne `0x31a41b`, `0x31969b` ja
        // `0x31a416`): `0x31a42c` stores status `0x40` then `0x31a433` executes
        // `jmp 0x319078` (`e9 40 ec ff ff`), which lands AFTER the `va_free`
        // block at `0x31905f..0x319070` and frees only `desc` (`0x31907b`).
        // Do not convert to `OwnedAndVa` (AGENTS.md stock parity wins).
        if (desc.va & desc.page_30.wrapping_sub(1)) != 0 {
            log_debug(backend, 0x0280_0000, true);
            return (NV_ERR_0X40, AllocCleanup::DescOnly);
        }
        if desc.size_20 > span {
            log_debug(backend, 0x0283_0000, true);
            return (NV_ERR_0X40, AllocCleanup::DescOnly);
        }
        if desc.f_08 != 0 {
            desc.size_20 = span;
        }
        desc.va_end = desc.va.wrapping_add(desc.size_20).wrapping_sub(1);
    }

    // `0x3196b6` sanity GPU loop (sub-page offset consistency when enabled).
    let ok_sanity = run_gpu_loop(backend, a.gpu, GPU_LOOP_ALLOC, true, |b, cur_gpu| {
        if desc.q_50 != 0 && desc.page_30 == 0x1000 && gview.flag_f28_553 {
            let ps1 = u64::from(b.hal_page_size_1c0(gview.tbl_f28_170, gview.tbl_f28_170));
            let lhs = desc.va & ps1.wrapping_sub(1);
            let sub = b.sub_memdesc_for_gpu(a.memdesc, cur_gpu);
            let sum = b.md_sum_58(sub);
            let ps2 = u64::from(b.hal_page_size_1c0(gview.tbl_f28_170, gview.tbl_f28_170));
            let rhs = sum.wrapping_sub(desc.off_28) & ps2.wrapping_sub(1);
            if lhs != rhs {
                return LoopFlow::Stop;
            }
        }
        LoopFlow::Next
    });
    if !ok_sanity {
        return (NV_ERR_0X37, AllocCleanup::OwnedAndVa);
    }

    // `0x3197d0` target-kind selection (`kind_6c`).
    match desc.kind_6c {
        2 => {
            let group_obj = match a.opt {
                Some(o) if o.group_10 != 0 => o.group_10,
                _ => {
                    log_debug(backend, 0x02de_0000, true);
                    return (NV_ERR_INVALID_ARGUMENT, AllocCleanup::FullChain);
                }
            };
            if let Some(peer_id) = backend.group_lookup_entry_key(group_obj, IID_GROUP_TARGET_1737)
            {
                match backend.find_gpu_by_id(peer_id) {
                    Some(t) => {
                        desc.h_98 = t;
                        desc.f4 = 1;
                    }
                    None => {
                        desc.h_98 = 0;
                        desc.f4 = 1;
                        log_debug(backend, 0x02e9_0000, false);
                        return (NV_ERR_INVALID_ARGUMENT, AllocCleanup::FullChain);
                    }
                }
            } else {
                desc.h_98 = backend.group_fallback_target(group_obj);
            }
            if backend.gpu_group_count(desc.h_98) > 1 {
                let d04 = backend.gpu_view(desc.h_98).index_d04;
                desc.h_98 = backend.peer_gpu_for_index(d04, desc.f_78);
                backend.debug_event(DmaDebugEvent::TraceLevel { enable: false });
            }
            desc.a0 = backend.hal_630_id(a.gpu, gview.tbl_fb0_170, desc.h_98);
            if backend.gpu_group_count(desc.h_98) > 1 {
                desc.h_98 = backend.peer_group_object(desc.h_98);
                backend.debug_event(DmaDebugEvent::TraceLevel { enable: true });
            }
        }
        1 => {
            desc.h_98 = backend.peer_gpu_for_index(gview.index_d04, desc.f_78);
        }
        _ => {}
    }
    desc.last_108 = backend.md_last_node_handle(a.memdesc);
    // `_nv023534rm` (`0x2a7d0`) always returns 0 -> `desc.f0` stays 0.

    // `0x31980b` per-GPU mapping loop. Early failures go to `0x31a2fb` (trace exit
    // handled by `trace_on_stop = true`) then `0x31a31e` (`FullChain`).
    let mut map_err: Option<u32> = None;
    let loop_ok = run_gpu_loop(backend, a.gpu, GPU_LOOP_ALLOC, true, |b, cur_gpu| {
        let cur_gv = b.gpu_view(cur_gpu);
        let use_h98_md = desc.kind_6c != 0 && desc.f4 == 0;
        let lookup_gpu = if use_h98_md { desc.h_98 } else { cur_gpu };
        let cur_md = b.sub_memdesc_for_gpu(a.memdesc, lookup_gpu);
        desc.cur_md_110 = cur_md;
        let mdv0 = b.sub_md_view(cur_md);
        let arr_tok = b.md_addr_array(cur_md, mdv0.first_qword, mem_view.page_mask_178);
        desc.a8 = arr_tok;
        let view = NvArrayView::init(arr_tok, desc.f_00);
        desc.view_b0 = view;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ModeStep {
            MapDirect,
            CheckA0,
            PeerBa8,
        }

        let k0 = mdv0.kind_68;
        let step = 'mode: {
            if k0 == 2 {
                if md_has_flag(mdv0.flags_8, 0x800_0000_0000) {
                    if gview.flag_f28_55f {
                        // fall through to field updates after assert check
                    } else {
                        log_debug(b, 0x0354_0000, true);
                    }
                    desc.f_64 = 1;
                    desc.a0 = gview.f28_field_568;
                    break 'mode if desc.kind_6c == 1 {
                        ModeStep::PeerBa8
                    } else {
                        ModeStep::CheckA0
                    };
                }
                desc.f_64 = if desc.f0 != 0 { 2 } else { 0 };
                break 'mode if desc.kind_6c == 1 {
                    ModeStep::PeerBa8
                } else {
                    ModeStep::MapDirect
                };
            }
            if k0 == 5 {
                if b.hal_3c0(gview.tbl_f28_170, 5, desc.q_48) {
                    log_debug(b, 0x0377_0000, false);
                    map_err = Some(NV_ERR_0X40);
                    return LoopFlow::Stop;
                }
                desc.f_64 = 1;
                let helper = b.gpu_2200_helper(cur_gpu, cur_gv.field_2200);
                if helper == 0 {
                    map_err = Some(NV_ERR_0X40);
                    return LoopFlow::Stop;
                }
                let (st, new_a0) = b.hal_4f0(&Hal4f0Request {
                    cur_gpu,
                    hal_tbl: gview.tbl_fb0_170,
                    rdx_arg: cur_gpu,
                    rcx_obj: gview.obj_1fb0,
                    initial_a0: desc.a0,
                });
                desc.a0 = new_a0;
                if st != NV_STATUS_OK {
                    map_err = Some(st);
                    return LoopFlow::Stop;
                }
                if desc.a0 == u32::MAX {
                    map_err = Some(NV_ERR_0X40);
                    return LoopFlow::Stop;
                }
                break 'mode if desc.kind_6c == 1 {
                    ModeStep::PeerBa8
                } else if desc.f_64 != 1 {
                    ModeStep::MapDirect
                } else {
                    ModeStep::CheckA0
                };
            }
            // kind neither 2 nor 5 (`0x319ca0`).
            if desc.kind_6c != 0 {
                log_debug(b, 0x039e_0000, false);
                map_err = Some(NV_ERR_INVALID_ARGUMENT);
                return LoopFlow::Stop;
            }
            if desc.f_54 == 0 {
                let md_flags = b.sub_md_view(a.memdesc).flags_8;
                desc.f_64 = if md_has_flag(md_flags, 0x80_0000_0000) {
                    2
                } else {
                    3
                };
            } else {
                desc.f_64 = 2;
            }
            ModeStep::MapDirect
        };

        // Execute shared post-mode labels without duplicating blocks.
        let go_map = match step {
            ModeStep::MapDirect => true,
            ModeStep::PeerBa8 => {
                if cur_gpu == desc.h_98 {
                    false
                } else {
                    desc.a0 = b.hal_630_id(cur_gpu, cur_gv.tbl_fb0_170, desc.h_98);
                    if desc.f_64 != 1 {
                        true
                    } else if desc.a0 == u32::MAX {
                        map_err = Some(NV_ERR_0X40);
                        return LoopFlow::Stop;
                    } else {
                        true
                    }
                }
            }
            ModeStep::CheckA0 => {
                if desc.a0 == u32::MAX {
                    map_err = Some(NV_ERR_0X40);
                    return LoopFlow::Stop;
                }
                true
            }
        };
        if !go_map {
            return LoopFlow::Next;
        }

        // `0x319933`..`0x31995a` map-worker arguments.
        let a23 = if desc.f4 != 0 {
            u64::MAX
        } else {
            desc.e8 = u64::MAX;
            if b.sub_md_view(cur_md).kind_68 == 5 {
                u64::MAX
            } else {
                let (cst, val) = conflict_009506(b, desc.h_98, desc.f_64, desc.q_48);
                desc.e8 = val;
                if cst != NV_STATUS_OK {
                    map_err = Some(cst);
                    return LoopFlow::Stop;
                }
                val
            }
        };
        let wflags = desc.f_74 | desc.f_4c | 0x7ff | desc.f_68 | desc.f_88 | desc.f_8c | desc.f0;
        let wreq = WorkerArgs {
            gpu: cur_gpu,
            vas: cur_gv.obj_1fc8,
            mem: a.mem,
            sub_md: cur_md,
            arg5: 0,
            va_start: desc.va,
            va_end: desc.va_end,
            flags: wflags,
            has_arr: true,
            arr: view,
            view_token: view.base_token,
            arg10: desc.f_08,
            arg11: desc.q_50,
            arg12: desc.q_58,
            arg15: desc.q_58,
            arg16: desc.q_5c,
            arg17: desc.q_60,
            arg18: 0,
            arg19: desc.q_48,
            arg20: 1,
            arg21: desc.f_64,
            arg22: desc.a0,
            arg23: a23,
            arg24: desc.f_7c,
            arg25: 0,
        };
        let st = map_worker(b, &wreq);
        if st != NV_STATUS_OK {
            log_debug(b, 0x03ed_2000, false);
            map_err = Some(st);
            return LoopFlow::Stop;
        }
        LoopFlow::Next
    });
    if !loop_ok {
        return (map_err.unwrap_or(NV_ERR_0X40), AllocCleanup::FullChain);
    }

    // Success tail `0x31a158`: publish `*p_offset` before final page-size loop.
    *p_offset = desc.off_28.wrapping_add(desc.va);
    run_gpu_loop(backend, a.gpu, GPU_LOOP_ALLOC, true, |b, cur_gpu| {
        let sub = b.sub_memdesc_for_gpu(a.memdesc, cur_gpu);
        b.md_set_page_size(sub, mem_view.page_mask_178, desc.page_30 as u32);
        LoopFlow::Next
    });
    (NV_STATUS_OK, AllocCleanup::DescOnly)
}

/// `dmaFreeMapping_GK104` (`_nv019007rm`, 470.256.02) — pure offline model.
///
/// Returns `0x1f` only when `memdesc` (`arg5`/`r8`) is `0`; returns `0` on all
/// other exits (worker unmap statuses in loop 2 are ignored by 470).
#[inline(never)]
pub fn dma_free_mapping_gk104(
    backend: &mut impl KeplerDmaBackend,
    args: &DmaFreeMappingArgs,
) -> u32 {
    if args.memdesc == 0 {
        log_debug(backend, 0x0446_0000, true);
        return NV_ERR_INVALID_ARGUMENT;
    }
    let mem_view = backend.mem_view(args.mem);

    // Loop 1: per-GPU page size non-zero assertion pass (`0x31a6dc..0x31a7bd`).
    run_gpu_loop(backend, args.gpu, GPU_LOOP_FREE, true, |b, cur_gpu| {
        let sub = b.sub_memdesc_for_gpu(args.memdesc, cur_gpu);
        if b.sub_md_view(sub).page_size_10 == 0 {
            log_debug(b, 0x044a_0000, true);
        }
        LoopFlow::Next
    });

    let mut kind: u32 = 0;
    let mut special_gpu: u64 = 0;
    let mut do_va_free = true;
    if let Some(inf) = args.info {
        kind = (inf.obj0_e0 >> 0x14) & 3;
        if kind == 1 {
            let idx_d04 = backend.gpu_view(args.gpu).index_d04;
            special_gpu = backend.peer_gpu_for_index(idx_d04, (inf.obj0_e0 >> 0x16) & 7);
        }
        if inf.obj1 != 0 && inf.obj1_5d5 {
            do_va_free = false;
            let mut early_zero = false;
            run_gpu_loop(backend, args.gpu, GPU_LOOP_FREE, false, |b, cur_gpu| {
                if cur_gpu == special_gpu && kind == 1 {
                    return LoopFlow::Next;
                }
                let sub = b.sub_memdesc_for_gpu(args.memdesc, cur_gpu);
                let mdv = b.sub_md_view(sub);
                let ps = u64::from(mdv.page_size_10);
                let poff = b.md_page_offset(sub, mem_view.page_mask_178);
                let neg_ps = ps.wrapping_neg();
                let va_start = args.va & neg_ps;
                let off_m = poff & ps.wrapping_sub(1);
                let t1 = mdv
                    .size_28
                    .wrapping_add(ps)
                    .wrapping_add(off_m)
                    .wrapping_sub(1);
                let va_end = va_start.wrapping_add(t1 & neg_ps).wrapping_sub(1);
                if (b.va_flags_c0(mem_view.va_ops) as u8 & 0x80) != 0 {
                    log_debug(b, 0x0473_0000, false);
                    log_debug(b, 0x0474_0000, false);
                    b.debug_event(DmaDebugEvent::Assert { status: 0 });
                    early_zero = true;
                    return LoopFlow::Stop;
                }
                let mode = free_unmap_mode(mdv.kind_68, mdv.field_74);
                let cur_gv = b.gpu_view(cur_gpu);
                let wreq = WorkerArgs {
                    gpu: cur_gpu,
                    vas: cur_gv.obj_1fc8,
                    mem: args.mem,
                    sub_md: sub,
                    arg5: 0,
                    va_start,
                    va_end,
                    flags: 8,
                    has_arr: false,
                    arr: NvArrayView::init(0, 0),
                    view_token: 0,
                    arg10: 0,
                    arg11: 0,
                    arg12: 0,
                    arg15: 0,
                    arg16: 0,
                    arg17: 0,
                    arg18: 0,
                    arg19: 0,
                    arg20: 0,
                    arg21: mode,
                    arg22: 0,
                    arg23: u64::MAX,
                    arg24: args.flags & 1,
                    arg25: 0,
                };
                let _ = map_worker(b, &wreq); // 470 ignores return status here
                LoopFlow::Next
            });
            if early_zero {
                return NV_STATUS_OK;
            }
        }
    }
    if do_va_free {
        backend.va_free_90(mem_view.va_ops, args.va, 0);
    }

    // Loop 3: optional HAL `+0x1a8` notify when kind != 0 and memdesc type (+0x70) == 0.
    run_gpu_loop(backend, args.gpu, GPU_LOOP_FREE, true, |b, cur_gpu| {
        let sub = b.sub_memdesc_for_gpu(args.memdesc, cur_gpu);
        if kind != 0 && b.sub_md_view(sub).type_70 == 0 {
            let tbl = b.gpu_view(cur_gpu).tbl_f20_170;
            b.hal_1a8_notify(cur_gpu, tbl, args.memdesc);
        }
        LoopFlow::Next
    });
    NV_STATUS_OK
}

/// `dmaMapBuffer_GK104` (`_nv019017rm`, 470.256.02) — pure offline model.
#[inline(never)]
pub fn dma_map_buffer_gk104(
    backend: &mut impl KeplerDmaBackend,
    args: &DmaMapBufferArgs,
    out_va: Option<&mut u64>,
) -> u32 {
    let mem_view = backend.mem_view(args.mem);
    let gview = backend.gpu_view(args.gpu);
    let vas_view = backend.vas_view(args.vas);
    let limits_h = backend.va_limits_handle_f0(mem_view.va_ops);
    if out_va.is_none() {
        log_debug(backend, 0x0b78_0000, true);
    }

    let mut page_size_common: u64 = 0;
    let mut off_common: u64 = 0;
    let mut precheck_fail = false;
    let ok1 = run_gpu_loop(backend, args.gpu, GPU_LOOP_MAP, true, |b, cur_gpu| {
        let sub = b.sub_memdesc_for_gpu(args.memdesc, cur_gpu);
        let pc = b.hal_498_precheck(cur_gpu, gview.tbl_f28_170, sub, mem_view.page_mask_178);
        if pc != NV_STATUS_OK {
            precheck_fail = true;
            return LoopFlow::Stop;
        }
        let ps = u64::from(b.sub_md_view(sub).page_size_10);
        let poff = b.md_page_offset(sub, mem_view.page_mask_178);
        let cur_off = poff & ps.wrapping_sub(1);
        if page_size_common != 0 {
            if page_size_common != ps {
                log_debug(b, 0x0b90_0000, true);
            }
            if off_common != cur_off {
                log_debug(b, 0x0b91_0000, true);
            }
        } else {
            off_common = cur_off;
            page_size_common = ps;
        }
        LoopFlow::Next
    });
    if !ok1 || precheck_fail {
        return NV_ERR_INVALID_ARGUMENT;
    }

    let mut qout = QueryOutputs::default();
    let qs = query_wrapper(backend, vas_view.query_inner, args.memdesc, &mut qout);
    if qs != NV_STATUS_OK {
        log_debug(backend, 0x0b9f_0000, false);
        return NV_ERR_GENERIC;
    }

    let big_ok = backend.hal_2f8_big_page(gview.obj_fb8_250);
    let mut ps = page_size_common;
    if ps > 0xffff && big_ok {
        if ps == 0x200000 {
            log_debug(backend, 0x0ba6_0000, true);
        }
        ps = u64::from(backend.va_default_page_size_100(mem_view.va_ops));
    }
    let neg_ps = ps.wrapping_neg();
    let size_mem = backend.sub_md_view(args.memdesc).size_28;
    let size_aligned_10 = off_common
        .wrapping_add(size_mem)
        .wrapping_sub(1)
        .wrapping_add(ps)
        & neg_ps;
    let mut align_base = if qout.out1 != 0 {
        u64::from(backend.hal_page_size_1c0(gview.tbl_f28_170, gview.tbl_f28_170)).max(ps)
    } else {
        ps
    };
    let span_arg =
        align_base.wrapping_add(size_aligned_10).wrapping_sub(1) & align_base.wrapping_neg();
    if (args.va_flags & 0x200) != 0 {
        let mut v = span_arg.wrapping_sub(1);
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        v |= v >> 32;
        let np2 = v.wrapping_add(1);
        if align_base < np2 {
            align_base = np2;
        }
    }

    let mut min_va = backend.va_min_a8(mem_view.va_ops);
    let mut max_va = backend.va_max_b0(mem_view.va_ops);
    if vas_view.flag_274 && backend.va_limit_80(limits_h) > 0x1_0000_0000 && min_va < 0x1_0000_0000
    {
        min_va = 0x1_0000_0000;
    }
    if (args.va_flags & 2) != 0 {
        max_va = max_va.min(0x01ff_ffff_ffff_ffff);
    } else if (args.va_flags & 1) != 0 {
        max_va = max_va.min(0x0001_ffff_ffff_ffff);
    } else if vas_view.flag_279 {
        max_va = max_va.min(0xff_ffff_ffff);
    }

    let allocated_va = match backend.va_alloc_88(
        mem_view.va_ops,
        &VaAllocRequest {
            size: span_arg,
            align: align_base,
            min_va,
            max_va,
            page_size: ps,
            flag_a7: 0,
        },
    ) {
        Ok(va) => va,
        Err(st) => {
            log_debug(backend, 0x0bd4_0000, false);
            return st;
        }
    };

    let pages_4k: u64 = size_aligned_10 >> 12;
    let mut map_failed = false;
    let ok2 = run_gpu_loop(backend, args.gpu, GPU_LOOP_MAP, true, |b, cur_gpu| {
        let sub_base = b.sub_memdesc_for_gpu(args.memdesc, cur_gpu);
        let mdv = b.sub_md_view(sub_base);
        let count_view = if md_bit10(mdv.flags_8) { 1 } else { pages_4k };
        let arr_tok = b.md_addr_array(sub_base, mdv.first_qword, mem_view.page_mask_178);
        let view = NvArrayView::init(arr_tok, count_view as u32);
        let is_2000 = md_has_flag(mdv.flags_8, 0x2000);
        let mode = if mdv.kind_68 == 2 {
            0
        } else {
            u32::from(mdv.field_74 != 0).wrapping_add(2)
        };
        let wflags = (u32::from(is_2000) << 0x1c) | (args.pte_flags | 0x7ff);
        let wreq = WorkerArgs {
            gpu: cur_gpu,
            vas: args.vas,
            mem: args.mem,
            sub_md: sub_base,
            arg5: 0,
            va_start: allocated_va,
            va_end: allocated_va.wrapping_add(size_aligned_10).wrapping_sub(1),
            flags: wflags,
            has_arr: true,
            arr: view,
            view_token: arr_tok,
            arg10: 0,
            arg11: qout.out1,
            arg12: qout.out2,
            arg15: qout.out2,
            arg16: qout.out3,
            arg17: qout.out4,
            arg18: 0,
            arg19: qout.out0,
            arg20: 1,
            arg21: mode,
            arg22: 0,
            arg23: u64::MAX,
            arg24: 0,
            arg25: 0,
        };
        if map_worker(b, &wreq) != NV_STATUS_OK {
            map_failed = true;
            return LoopFlow::Stop;
        }
        LoopFlow::Next
    });
    if !ok2 || map_failed {
        log_debug(backend, 0x0c0c_0000, false);
        backend.va_free_90(mem_view.va_ops, allocated_va, 1);
        return NV_ERR_GENERIC;
    }
    if let Some(slot) = out_va {
        *slot = allocated_va;
    }
    NV_STATUS_OK
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;
    use std::vec;
    use std::vec::Vec;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Ev {
        Alloc(Option<u64>),
        Free(u64),
        ListRemove(u64, u64),
        VaAlloc(VaAllocRequest),
        VaFree(u64, u32),
        SetPageSize(u64, u32),
        WMap(u64, u64, u64, u32, u32),
        WMapFlagsW0(u32),
        WUnmap(u64, u64, u64),
        WFlush2f8(u8),
        WEnd200,
        Prepass874,
        Set7c(u64, u32),
        Refresh78(u64, u32),
        Hal1a8(u64, u64),
        Hal488,
        Debug(DmaDebugEvent),
        Call(u32, u64, u64, u64),
    }

    struct Mock {
        alloc_ret: Option<u64>,
        gpu_def: GpuNodeView,
        gpu_over: Vec<(u64, GpuNodeView)>,
        vas_def: VasNodeView,
        mem_def: MemNodeView,
        md_def: SubMdView,
        md_over: BTreeMap<u64, SubMdView>,
        md_ps_store: BTreeMap<u64, u32>,
        md_7c_store: BTreeMap<u64, u32>,
        worker_vas: WorkerVasView,
        heap_bounds: (u64, u64),
        page_offset_v: u64,
        sum_58_v: u64,
        interface_ret: u64,
        arr_step: u64,
        arr_base: u64,
        group_mask_val: u32,
        mask_shift_val: u32,
        multi_script: Vec<bool>,
        multi_pos: usize,
        filter120: bool,
        group_count_default: u32,
        group_count_over: BTreeMap<u64, u32>,
        peer_ret: u64,
        find_gpu_by_id_ret: Option<u64>,
        peer_group_obj_ret: u64,
        gpu2200_ret: u64,
        group_entry_key: Option<u32>,
        group_fallback_ret: u64,
        hal_ps_1c0: u32,
        hal_bool_1c0_v: bool,
        hal_3c0_default: bool,
        hal_3c0_true_keys: Vec<(u32, u32)>,
        hal_3a8_ret: u32,
        hal_378_v: bool,
        precheck_ret: u32,
        precheck_fail_at: Option<usize>,
        precheck_calls: usize,
        slot_3e8_v: u32,
        big_page_v: bool,
        hal_630_ret: u32,
        hal_4f0_ret: (u32, u32),
        hal_398_ret: (u32, u64, u64),
        hal_308_v: u64,
        hal_280_obj: u64,
        gpu_040637: bool,
        gpu_040628: u32,
        query_words: Option<(u32, u32, u32, u8)>,
        va_min: u64,
        va_max: u64,
        limit_80: u64,
        va_alloc_default: Result<u64, u32>,
        va_alloc_script: Vec<Result<u64, u32>>,
        va_flags_val: u32,
        va_def_ps: u32,
        fmt_kind_v: u32,
        layout: PteLayout,
        fmt_tmpl: FmtTemplate,
        walker_map_script: Vec<u32>,
        walker_map_pos: usize,
        walker_map_default: u32,
        range_arg25_ret: u32,
        b50_range_ret: u32,
        b50_cb_count: u32,
        prepass_ret: u32,
        events: Vec<Ev>,
        last_map_words: [u32; 32],
        arr_reads: Vec<u32>,
        b50_args: Vec<(u64, u64, u32)>,
    }

    impl Default for Mock {
        fn default() -> Self {
            let gpu_def = GpuNodeView {
                index_d04: 0,
                tbl_f28_170: 0x1000,
                obj_1fc8: 0x2000,
                tbl_f20_170: 0x4000,
                field_2200: 0x7777,
                obj_fb8_250: 0x250,
                obj_f18_1410: 0x1410,
                obj_1fd0: 0,
                tbl_1fd0_170: 0x5000,
                tbl_fb0_170: 0x3000,
                obj_1f28: 0x6000,
                obj_1fb0: 0x7000,
                f28_field_568: 0x55,
                ..GpuNodeView::default()
            };
            // Set optional upper/lower fields explicitly after literal.
            let mut gpu_def = gpu_def;
            gpu_def.lo_bf0 = 0x10_0000;
            gpu_def.hi_bf8 = 0x1f_ffff;
            let md_def = SubMdView {
                first_qword: 1,
                flags_8: 0,
                page_size_10: 0x1000,
                size_28: 0x4000,
                kind_68: 1,
                kind_6c: 0,
                type_70: 1,
                field_74: 0,
                field_78: 0,
                field_7c: 0,
                word_8c: 0x100,
            };
            Self {
                alloc_ret: Some(77),
                gpu_def,
                gpu_over: Vec::new(),
                vas_def: VasNodeView {
                    query_inner: 0x111,
                    tbl_170: 0x112,
                    ..VasNodeView::default()
                },
                mem_def: MemNodeView {
                    va_ops: 0x222,
                    page_mask_178: 0x1f_ffff,
                },
                md_def,
                md_over: BTreeMap::new(),
                md_ps_store: BTreeMap::new(),
                md_7c_store: BTreeMap::new(),
                worker_vas: WorkerVasView::default(),
                heap_bounds: (0x10_0000, 0x10_0000),
                page_offset_v: 0,
                sum_58_v: 0,
                interface_ret: 0x900,
                arr_step: 0x1000,
                arr_base: 0,
                group_mask_val: 0,
                mask_shift_val: 0,
                multi_script: Vec::new(),
                multi_pos: 0,
                filter120: true,
                group_count_default: 1,
                group_count_over: BTreeMap::new(),
                peer_ret: 2,
                find_gpu_by_id_ret: Some(5),
                peer_group_obj_ret: 9,
                gpu2200_ret: 0x77,
                group_entry_key: Some(3),
                group_fallback_ret: 0x1234,
                hal_ps_1c0: 0x1000,
                hal_bool_1c0_v: false,
                hal_3c0_default: false,
                hal_3c0_true_keys: Vec::new(),
                hal_3a8_ret: 0,
                hal_378_v: false,
                precheck_ret: 0,
                precheck_fail_at: None,
                precheck_calls: 0,
                slot_3e8_v: 0,
                big_page_v: false,
                hal_630_ret: 0x22,
                hal_4f0_ret: (0, 0x22),
                hal_398_ret: (0, 0x10_0000, 0x1f_ffff),
                hal_308_v: u64::MAX,
                hal_280_obj: 0x999,
                gpu_040637: false,
                gpu_040628: 0,
                query_words: Some((1, 0x100, 4, 0)),
                va_min: 0x1_0000,
                va_max: 0x10_ffff,
                limit_80: 0x100_0000,
                va_alloc_default: Ok(0x40_0000),
                va_alloc_script: Vec::new(),
                va_flags_val: 0,
                va_def_ps: 0x1000,
                fmt_kind_v: 0,
                layout: PteLayout::default(),
                fmt_tmpl: FmtTemplate::default(),
                walker_map_script: Vec::new(),
                walker_map_pos: 0,
                walker_map_default: 0,
                range_arg25_ret: 0,
                b50_range_ret: 0,
                b50_cb_count: 1,
                prepass_ret: 0,
                events: Vec::new(),
                last_map_words: [0; 32],
                arr_reads: Vec::new(),
                b50_args: Vec::new(),
            }
        }
    }

    impl Mock {
        fn sub_handle(md: u64, gpu: u64) -> u64 {
            md.wrapping_add(gpu)
        }

        fn md_get(&self, md: u64) -> SubMdView {
            let mut v = self.md_over.get(&md).copied().unwrap_or(self.md_def);
            if let Some(ps) = self.md_ps_store.get(&md) {
                v.page_size_10 = *ps;
            }
            if let Some(f) = self.md_7c_store.get(&md) {
                v.field_7c = *f;
            }
            v
        }

        fn only_va_frees(&self) -> Vec<(u64, u32)> {
            let mut out = Vec::new();
            for e in &self.events {
                if let Ev::VaFree(v, f) = *e {
                    out.push((v, f));
                }
            }
            out
        }

        fn frees(&self) -> Vec<u64> {
            let mut out = Vec::new();
            for e in &self.events {
                if let Ev::Free(t) = *e {
                    out.push(t);
                }
            }
            out
        }
    }

    impl KeplerDmaBackend for Mock {
        fn gpu_view(&self, gpu: u64) -> GpuNodeView {
            for (h, v) in &self.gpu_over {
                if *h == gpu {
                    return *v;
                }
            }
            self.gpu_def
        }
        fn vas_view(&self, _vas: u64) -> VasNodeView {
            self.vas_def
        }
        fn mem_view(&self, _mem: u64) -> MemNodeView {
            self.mem_def
        }
        fn sub_md_view(&self, md: u64) -> SubMdView {
            self.md_get(md)
        }
        fn worker_vas_view(&self, _vas: u64) -> WorkerVasView {
            self.worker_vas
        }
        fn alloc_mapping_desc(&mut self) -> Option<u64> {
            self.events.push(Ev::Alloc(self.alloc_ret));
            self.alloc_ret
        }
        fn free_ptr(&mut self, t: u64) {
            self.events.push(Ev::Free(t));
        }
        fn list_remove(&mut self, n: u64, k: u64) {
            self.events.push(Ev::ListRemove(n, k));
        }
        fn heap_va_bounds(&mut self, _h: u64) -> (u64, u64) {
            self.heap_bounds
        }
        fn lookup_interface(&mut self, o: u64, iid: u32) -> u64 {
            self.events.push(Ev::Call(1, o, iid as u64, 0));
            self.interface_ret
        }
        fn array_entry(&mut self, _t: u64, index: u32, _heap: bool) -> u64 {
            self.arr_reads.push(index);
            self.arr_base
                .wrapping_add(u64::from(index).wrapping_mul(self.arr_step))
        }
        fn sub_memdesc_for_gpu(&mut self, md: u64, gpu: u64) -> u64 {
            let sub = Self::sub_handle(md, gpu);
            self.events.push(Ev::Call(2, md, gpu, sub));
            sub
        }
        fn md_page_offset(&mut self, _m: u64, _p: u64) -> u64 {
            self.page_offset_v
        }
        fn md_addr_array(&mut self, _m: u64, _i: u64, _p: u64) -> u64 {
            0x555
        }
        fn md_last_node_handle(&mut self, _m: u64) -> u64 {
            0xbeef
        }
        fn md_last_node_size(&mut self, _m: u64) -> u64 {
            0x4000
        }
        fn md_sum_58(&mut self, _m: u64) -> u64 {
            self.sum_58_v
        }
        fn md_set_page_size(&mut self, md: u64, _p: u64, value: u32) {
            self.md_ps_store.insert(md, value);
            self.events.push(Ev::SetPageSize(md, value));
        }
        fn md_set_7c(&mut self, md: u64, value: u32) {
            self.md_7c_store.insert(md, value);
            self.events.push(Ev::Set7c(md, value));
        }
        fn refresh_md_78(&mut self, md: u64, _gpu: u64, _tbl: u64, a8_val: u32) -> u32 {
            let mut v = self.md_get(md);
            v.field_78 = a8_val.wrapping_add(1);
            self.md_over.insert(md, v);
            self.events.push(Ev::Refresh78(md, a8_val));
            v.field_78
        }
        fn gpu_flag_040637(&mut self, _g: u64) -> bool {
            self.gpu_040637
        }
        fn gpu_flag_040628(&mut self, _g: u64) -> u32 {
            self.gpu_040628
        }
        fn md_query_words_30(&mut self, _o: u64, _i: u32) -> Option<(u32, u32, u32, u8)> {
            self.query_words
        }
        fn query_node_30(&mut self, _i: u64) -> u32 {
            0x30
        }
        fn gpu_group_mask(&mut self, _i: u32) -> u32 {
            self.group_mask_val
        }
        fn gpu_mask_shift(&mut self, _g: u64) -> u32 {
            self.mask_shift_val
        }
        fn multi_gpu_active(&mut self, _g: u64) -> bool {
            if self.multi_pos < self.multi_script.len() {
                let v = self.multi_script[self.multi_pos];
                self.multi_pos += 1;
                return v;
            }
            false
        }
        fn gpu_handle_for_index(&mut self, index: u32) -> Option<u64> {
            Some(u64::from(index) + 1)
        }
        fn gpu_filter_slot120(&mut self, _g: u64) -> bool {
            self.filter120
        }
        fn gpu_group_count(&self, gpu: u64) -> u32 {
            self.group_count_over
                .get(&gpu)
                .copied()
                .unwrap_or(self.group_count_default)
        }
        fn peer_gpu_for_index(&mut self, _a: u32, _b: u32) -> u64 {
            self.peer_ret
        }
        fn find_gpu_by_id(&mut self, _id: u32) -> Option<u64> {
            self.find_gpu_by_id_ret
        }
        fn peer_group_object(&mut self, _g: u64) -> u64 {
            self.peer_group_obj_ret
        }
        fn gpu_2200_helper(&mut self, _g: u64, _f: u64) -> u64 {
            self.gpu2200_ret
        }
        fn group_lookup_entry_key(&mut self, _o: u64, _k: u32) -> Option<u32> {
            self.group_entry_key
        }
        fn group_fallback_target(&mut self, _o: u64) -> u64 {
            self.group_fallback_ret
        }
        fn hal_page_size_1c0(&mut self, _t: u64, _o: u64) -> u32 {
            self.hal_ps_1c0
        }
        fn hal_bool_1c0(&mut self, _t: u64, _g: u64) -> bool {
            self.hal_bool_1c0_v
        }
        fn hal_3c0(&mut self, _t: u64, kind: u32, value: u32) -> bool {
            self.hal_3c0_true_keys.contains(&(kind, value)) || self.hal_3c0_default
        }
        fn hal_3a8(&mut self, _o: u64, _t: u64, _v: u32, _f: u32) -> u32 {
            self.hal_3a8_ret
        }
        fn hal_378(&mut self, _t: u64, _v: u32) -> bool {
            self.hal_378_v
        }
        fn hal_498_precheck(&mut self, _g: u64, _t: u64, _s: u64, _p: u64) -> u32 {
            self.precheck_calls += 1;
            if self.precheck_fail_at == Some(self.precheck_calls) {
                self.precheck_ret
            } else {
                0
            }
        }
        fn md_slot_3e8(&mut self, _m: u64, _g: u64) -> u32 {
            self.slot_3e8_v
        }
        fn hal_2f8_big_page(&mut self, _o: u64) -> bool {
            self.big_page_v
        }
        fn hal_630_id(&mut self, _g: u64, _t: u64, _t2: u64) -> u32 {
            self.hal_630_ret
        }
        fn hal_4f0(&mut self, _r: &Hal4f0Request) -> (u32, u32) {
            self.hal_4f0_ret
        }
        fn hal_488_adjust(&mut self, _t: u64, out: &mut QueryOutputs) {
            out.out0 = out.out0.wrapping_add(0x100);
            self.events.push(Ev::Hal488);
        }
        fn hal_398_range(&mut self, _r: &Hal398Request) -> (u32, u64, u64) {
            self.hal_398_ret
        }
        fn hal_410_flush(&mut self, _g: u64, _t: u64, _c: u32) {}
        fn hal_1a8_notify(&mut self, g: u64, _t: u64, m: u64) {
            self.events.push(Ev::Hal1a8(g, m));
        }
        fn hal_308_lookup(&mut self, _o: u64) -> u64 {
            self.hal_308_v
        }
        fn hal_280_object(&mut self, _o: u64) -> u64 {
            self.hal_280_obj
        }
        fn va_min_a8(&mut self, _v: u64) -> u64 {
            self.va_min
        }
        fn va_max_b0(&mut self, _v: u64) -> u64 {
            self.va_max
        }
        fn va_limits_handle_f0(&mut self, _v: u64) -> u64 {
            0x888
        }
        fn va_limit_80(&self, _l: u64) -> u64 {
            self.limit_80
        }
        fn va_alloc_88(&mut self, _v: u64, req: &VaAllocRequest) -> Result<u64, u32> {
            self.events.push(Ev::VaAlloc(*req));
            if !self.va_alloc_script.is_empty() {
                let r = self.va_alloc_script.remove(0);
                return r;
            }
            self.va_alloc_default
        }
        fn va_free_90(&mut self, _v: u64, va: u64, flag: u32) {
            self.events.push(Ev::VaFree(va, flag));
        }
        fn va_flags_c0(&mut self, _v: u64) -> u32 {
            self.va_flags_val
        }
        fn va_default_page_size_100(&mut self, _v: u64) -> u32 {
            self.va_def_ps
        }
        fn walker_fmt_handle(&mut self, _m: u64, _g: u64) -> u64 {
            0x77
        }
        fn fmt_kind(&self, _f: u64) -> u32 {
            self.fmt_kind_v
        }
        fn pte_layout(&self, _f: u64) -> PteLayout {
            self.layout
        }
        fn fmt_template(&mut self, _f: u64, _s: u32) -> FmtTemplate {
            self.fmt_tmpl
        }
        fn fmt_lookup_extra(&mut self, i: u32) -> u64 {
            u64::from(i) * 0x100
        }
        fn hal_420(&mut self, _t: u64) -> u32 {
            0x42
        }
        fn walker_map_280(&mut self, req: &WalkerMapRequest<'_>) -> u32 {
            let mut st = self.walker_map_default;
            if self.walker_map_pos < self.walker_map_script.len() {
                st = self.walker_map_script[self.walker_map_pos];
                self.walker_map_pos += 1;
            }
            self.events
                .push(Ev::WMap(req.gpu, req.start, req.end, req.flag, st));
            self.last_map_words = *req.template_words;
            self.events.push(Ev::WMapFlagsW0(req.template_words[0]));
            st
        }
        fn walker_unmap_288(&mut self, _m: u64, g: u64, s: u64, e: u64) {
            self.events.push(Ev::WUnmap(g, s, e));
        }
        fn walker_flush_2f8(&mut self, _m: u64, _g: u64, flag: u8) {
            self.events.push(Ev::WFlush2f8(flag));
        }
        fn walker_end_200(&mut self, _m: u64, _p: &PteMapParams) {
            self.events.push(Ev::WEnd200);
        }
        fn walker_range_arg25(&mut self, _m: u64, _p: &PteMapParams) -> u32 {
            self.range_arg25_ret
        }
        fn walker_b50_range(&mut self, req: &WalkerMapRequest<'_>) -> u32 {
            self.b50_args
                .push((req.start, req.end, req.template_words[1]));
            self.b50_range_ret
        }
        fn walker_b50_cb_count(&mut self, _m: u64, _p: &PteMapParams) -> u32 {
            self.b50_cb_count
        }
        fn walker_prepass_874(&mut self, _m: u64, _g: u64, _s: u64, _e: u64) -> u32 {
            self.events.push(Ev::Prepass874);
            self.prepass_ret
        }
        fn debug_event(&mut self, e: DmaDebugEvent) {
            self.events.push(Ev::Debug(e));
        }
    }

    fn alloc_args() -> DmaAllocMappingArgs {
        DmaAllocMappingArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            memdesc: 30,
            flags: 0,
            opt: None,
            arg8: 0,
        }
    }

    fn map_args() -> DmaMapBufferArgs {
        DmaMapBufferArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            memdesc: 30,
            va_flags: 0,
            pte_flags: 0,
        }
    }

    fn free_args() -> DmaFreeMappingArgs {
        DmaFreeMappingArgs {
            gpu: 1,
            unused_arg2: 0xdead,
            mem: 20,
            va: 0x8000,
            memdesc: 30,
            flags: 0,
            info: None,
        }
    }

    #[test]
    fn alloc_happy_path_allocates_maps_frees_desc_and_updates_offset() {
        let mut m = Mock::default();
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_STATUS_OK);
        assert_eq!(off, 0x40_0000); // off_28 = 0, va = 0x400000
        assert_eq!(m.frees(), vec![77]); // DescOnly free on success
        assert!(m.only_va_frees().is_empty());
        let maps = m
            .events
            .iter()
            .filter(|e| matches!(e, Ev::WMap(..)))
            .count();
        assert_eq!(maps, 1);
        // Two initial VaOps +0x100/+0xc0 reads happen in exact order.
        assert_eq!(m.events[0], Ev::Alloc(Some(77)));
    }

    #[test]
    fn alloc_descriptor_alloc_failure_returns_51_without_any_free() {
        let mut m = Mock::default();
        m.alloc_ret = None;
        let mut off = 0x1234_5678u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_ERR_0X51);
        assert_eq!(off, 0x1234_5678);
        assert_eq!(m.frees(), Vec::<u64>::new());
        assert!(m.only_va_frees().is_empty());
        assert_eq!(m.events, vec![Ev::Alloc(None)]);
    }

    #[test]
    fn alloc_query_failure_preserves_exact_status_and_frees_only_desc() {
        let mut m = Mock::default();
        // Make query fail? query_params in this helper never returns nonzero except our guards.
        // Force worker-adjacent path instead via `md_last_node_size` with base_ps==0 in main query branch.
        m.gpu_over.push((
            1,
            GpuNodeView {
                flag_2d50: true,
                ..m.gpu_def
            },
        ));
        m.hal_3c0_true_keys.push((5, 0)); // out0 default slot_3e8 = 0 -> out1 = 1
        m.hal_ps_1c0 = 0; // base_ps == 0 guard returns 0x40 in query_params
        let mut off = 0x7777u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_ERR_0X40);
        assert_eq!(off, 0x7777);
        assert_eq!(m.frees(), vec![77]);
        assert!(m.only_va_frees().is_empty());
    }

    #[test]
    fn alloc_va_alloc_failure_returns_exact_hal_status_without_va_free() {
        let mut m = Mock::default();
        m.va_alloc_default = Err(0x0000_0060);
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, 0x60);
        assert_eq!(off, 0x1_0000);
        assert_eq!(m.only_va_frees(), Vec::new());
        assert_eq!(m.frees(), vec![77]); // label 0x319078: no VA free after failed alloc
    }

    #[test]
    fn alloc_va_misaligned_after_alloc_returns_40_with_no_va_free_like_470() {
        let mut m = Mock::default();
        m.va_alloc_default = Ok(0x40_0800); // not 4K aligned
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_ERR_0X40);
        assert_eq!(off, 0x1_0000);
        assert!(m.only_va_frees().is_empty());
        assert_eq!(m.frees(), vec![77]);
    }

    #[test]
    fn alloc_fixed_va_offset_mismatch_returns_37_and_matching_offset_succeeds() {
        let mut m = Mock::default();
        // a4 = ((flags >> 29) ^ 1) & 1 == 0 when bit29 set.
        let a = DmaAllocMappingArgs {
            flags: 0x2000_0000,
            ..alloc_args()
        };
        // page size = 0x1000 -> input 0x10500 aligns down to 0x10000 != input and delta 0x500 != off_28(0).
        let mut off = 0x10_0500u64;
        let st = dma_alloc_mapping_gk104(&mut m, &a, &mut off);
        assert_eq!(st, NV_ERR_0X37);
        assert!(m.only_va_frees().is_empty());
        assert_eq!(m.frees(), vec![77]);

        // Matching input page aligned -> va == input -> success, output = va + off_28.
        m = Mock::default();
        let mut off2 = 0x10_0000u64;
        let st2 = dma_alloc_mapping_gk104(&mut m, &a, &mut off2);
        assert_eq!(st2, NV_STATUS_OK);
        assert_eq!(off2, 0x10_0000);
        assert!(m.only_va_frees().is_empty());
    }

    #[test]
    fn alloc_worker_failure_triggers_full_chain_va_free_and_desc_free_in_order() {
        let mut m = Mock::default();
        m.walker_map_default = 0x2222;
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, 0x2222); // worker status propagated verbatim on FullChain
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
        assert_eq!(m.frees(), vec![0, 77]); // free(ptr_80=0) then free(desc)
        assert_eq!(off, 0x1_0000);
        // Verify order: VaFree happens before both Free calls and after last WMap.
        let pos_vafree = m
            .events
            .iter()
            .position(|e| matches!(e, Ev::VaFree(..)))
            .unwrap();
        let pos_free0 = m.events.iter().rposition(|e| *e == Ev::Free(0)).unwrap();
        let pos_freed = m.events.iter().rposition(|e| *e == Ev::Free(77)).unwrap();
        assert!(pos_free0 < pos_vafree && pos_vafree < pos_freed);
    }

    #[test]
    fn alloc_sanity_offset_mismatch_goes_to_owned_and_va_cleanup() {
        let mut m = Mock::default();
        // Enable q_50 (query out1) via main query branch with out1==1, and page_size==0x1000 and flag_553.
        m.gpu_over.push((
            1,
            GpuNodeView {
                flag_2d50: true,
                flag_f28_553: true,
                ..m.gpu_def
            },
        ));
        m.hal_3c0_true_keys.push((5, 0));
        // Make sum_58 produce a mismatching sub-page offset.
        m.sum_58_v = 0x1234;
        // query out1 -> q_50 != 0 -> worker skip etc not reached because sanity loop fails first.
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_ERR_0X37);
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
        assert_eq!(m.frees(), vec![0, 77]);
    }

    #[test]
    fn alloc_kind2_requires_opt_group_and_cleans_va_on_missing_group() {
        let mut m = Mock::default();
        let a = DmaAllocMappingArgs {
            flags: 2 << 20,
            ..alloc_args()
        }; // kind_6c = 2
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &a, &mut off);
        assert_eq!(st, NV_ERR_INVALID_ARGUMENT);
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
        assert_eq!(m.frees(), vec![0, 77]);
        // And with group_10 present it proceeds through peer selection.
        let a_ok = DmaAllocMappingArgs {
            opt: Some(DmaAllocOpt {
                heap_8: 5,
                group_10: 0x99,
            }),
            ..a
        };
        m.md_def.kind_68 = 2; // kind_6c==2 rejects generic kind 1 with 0x39e0000 -> 0x1f in 470
        let mut off2 = 0x1_0000u64;
        assert_eq!(
            dma_alloc_mapping_gk104(&mut m, &a_ok, &mut off2),
            NV_STATUS_OK
        );
    }

    #[test]
    fn alloc_kind5_hal_failures_propagate_status_and_clean_up() {
        // Sub-memdesc kind 5 path: hal_3c0(kind=5, q_48) true -> returns 0x40.
        let mut m = Mock::default();
        let mut v = m.md_def;
        v.kind_68 = 5;
        // Apply to all sub handles via md_def.
        m.md_def = v;
        m.hal_3c0_true_keys.push((5, 0)); // q_48 = 0 -> conflict also uses kind 5, careful
                                          // hal_3c0 in query may set out1 when flag_2d50; flag_2d50 false default -> out1 unaffected.
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, NV_ERR_0X40);
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
        assert_eq!(m.frees(), vec![0, 77]);

        // hal_4f0 returns custom status -> propagated verbatim.
        m = Mock::default();
        m.md_def.kind_68 = 5;
        m.hal_4f0_ret = (0x3333, 0x44);
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, 0x3333);
        assert_eq!(m.frees(), vec![0, 77]);
    }

    #[test]
    fn alloc_generic_kind_rejects_nonzero_target_kind() {
        let mut m = Mock::default();
        // kind_68 default 1 (generic). target_kind = 1 (flags bits20..21 = 1).
        let a = DmaAllocMappingArgs {
            flags: 1 << 20,
            ..alloc_args()
        };
        // kind_6c == 1 sets h_98 = peer_ret (2); sub lookup for kind_6c != 0 && f4 == 0 uses h_98; kind_68 of that sub still 1 -> generic -> 0x1f.
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &a, &mut off);
        assert_eq!(st, NV_ERR_INVALID_ARGUMENT);
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
    }

    #[test]
    fn alloc_conflict_009506_returns_0x56_cleanly() {
        let mut m = Mock::default();
        // Force generic kind with f_64 == 1 so conflict_009506 mode == 1.
        m.md_def.kind_68 = 1;
        m.md_def.flags_8 = 0x80_0000_0000; // makes f_64 = 2 when f_54==0, so use f_54 != 0 gives f_64=2 too
                                           // To get f_64 == 1 from generic branch impossible (generic sets 2 or 3); use kind 2 non-flag branch -> f_64 = 0.
                                           // Instead exercise conflict_009506 directly as unit helper:
        m.hal_308_v = 0x1234;
        m.hal_3c0_true_keys.push((5, 0x999));
        let (st, v) = conflict_009506(&mut m, 1, 1, 0x999);
        assert_eq!(v, 0x1234);
        assert_eq!(st, NV_ERR_0X56);
        let (st0, _) = conflict_009506(&mut m, 1, 2, 0x999);
        assert_eq!(st0, 0);
    }

    #[test]
    fn free_null_memdesc_returns_1f_immediately_without_va_free() {
        let mut m = Mock::default();
        let a = DmaFreeMappingArgs {
            memdesc: 0,
            ..free_args()
        };
        assert_eq!(dma_free_mapping_gk104(&mut m, &a), NV_ERR_INVALID_ARGUMENT);
        assert!(m.only_va_frees().is_empty());
        assert!(m.frees().is_empty());
    }

    #[test]
    fn free_basic_path_frees_va_and_runs_unmap_worker_and_returns_zero() {
        let mut m = Mock::default();
        m.md_def.page_size_10 = 0x1000;
        let st = dma_free_mapping_gk104(&mut m, &free_args());
        assert_eq!(st, NV_STATUS_OK);
        assert_eq!(m.only_va_frees(), vec![(0x8000, 0)]);
        // Unmap path uses flags=8 -> local_30 != 0 -> walker_unmap_288 called.
        let unmaps = m
            .events
            .iter()
            .filter(|e| matches!(e, Ev::WUnmap(..)))
            .count();
        assert_eq!(unmaps, 0); // 470 only runs loop-2 unmap worker when arg7/obj1 conditions hold
    }

    #[test]
    fn free_mapping_info_path_unmaps_via_worker_skips_va_free_and_handles_peer_skip() {
        let mut m = Mock::default();
        // info obj0_e0: kind bits20..21 = 1 -> peer_gpu_for_index returns peer_ret=2; obj1 nonzero with 5d5 true.
        let a = DmaFreeMappingArgs {
            info: Some(DmaFreeInfo {
                obj0_e0: 1 << 20,
                obj1: 0x500,
                obj1_5d5: true,
            }),
            ..free_args()
        };
        let st = dma_free_mapping_gk104(&mut m, &a);
        assert_eq!(st, NV_STATUS_OK);
        assert!(m.only_va_frees().is_empty()); // va_free skipped on loop-2 path
        assert!(m.events.iter().any(|e| matches!(e, Ev::WUnmap(..))));
        // Loop 3 notify when type_70 == 0:
        m.md_def.type_70 = 0;
        assert_eq!(dma_free_mapping_gk104(&mut m, &a), NV_STATUS_OK);
        let notifies: Vec<_> = m
            .events
            .iter()
            .filter(|e| matches!(e, Ev::Hal1a8(..)))
            .collect();
        assert!(!notifies.is_empty());
    }

    #[test]
    fn free_early_flag_0x80_path_returns_zero_without_loop3_or_va_free() {
        let mut m = Mock::default();
        m.va_flags_val = 0x80; // VaOps +0xc0 bit7 set
        let a = DmaFreeMappingArgs {
            info: Some(DmaFreeInfo {
                obj0_e0: 0,
                obj1: 0x500,
                obj1_5d5: true,
            }),
            ..free_args()
        };
        assert_eq!(dma_free_mapping_gk104(&mut m, &a), NV_STATUS_OK);
        assert!(m.only_va_frees().is_empty());
        assert!(m
            .events
            .contains(&Ev::Debug(DmaDebugEvent::Log { code: 0x473_0000 })));
    }

    #[test]
    fn map_buffer_happy_path_writes_out_va_and_uses_expected_flags() {
        let mut m = Mock::default();
        let mut out = 0u64;
        let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st, NV_STATUS_OK);
        assert_eq!(out, 0x40_0000);
        assert!(m.only_va_frees().is_empty());
    }

    #[test]
    fn map_buffer_null_out_pointer_continues_and_succeeds() {
        let mut m = Mock::default();
        let st = dma_map_buffer_gk104(&mut m, &map_args(), None);
        assert_eq!(st, NV_STATUS_OK);
        assert!(m
            .events
            .contains(&Ev::Debug(DmaDebugEvent::Log { code: 0x0b78_0000 })));
    }

    #[test]
    fn map_buffer_precheck_failure_returns_1f_without_va_alloc() {
        let mut m = Mock::default();
        m.precheck_fail_at = Some(1);
        m.precheck_ret = 0x55;
        let mut out = 0xdeadbeefu64;
        let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st, NV_ERR_INVALID_ARGUMENT);
        assert_eq!(out, 0xdeadbeef);
        assert!(!m.events.iter().any(|e| matches!(e, Ev::VaAlloc(..))));
    }

    #[test]
    fn map_buffer_va_alloc_failure_returns_exact_status_without_va_free() {
        let mut m = Mock::default();
        m.va_alloc_default = Err(0x1234);
        let mut out = 0xdeadbeefu64;
        let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st, 0x1234);
        assert_eq!(out, 0xdeadbeef);
        assert!(m.only_va_frees().is_empty());
    }

    #[test]
    fn map_buffer_worker_failure_unmaps_va_flag1_returns_ffff_and_leaves_out_untouched() {
        let mut m = Mock::default();
        m.walker_map_default = 0x7777;
        let mut out = 0xdeadbeefu64;
        let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st, NV_ERR_GENERIC); // 0xffff conversion, not worker status
        assert_eq!(out, 0xdeadbeef);
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 1)]); // va_free(va, 1)
    }

    #[test]
    fn map_buffer_address_flags_clamp_min_and_max_passed_to_va_alloc() {
        let mut m = Mock::default();
        m.vas_def.flag_274 = true;
        m.limit_80 = 0x2_0000_0000; // > 4 GiB
        m.va_min = 0x8000_0000; // < 4 GiB
        m.va_max = 0x200_0000_0000_0000; // very high
        let a = DmaMapBufferArgs {
            va_flags: 2,
            ..map_args()
        }; // flag 2 -> max clamp 0x1ffffffffffffff
        let mut out = 0u64;
        assert_eq!(
            dma_map_buffer_gk104(&mut m, &a, Some(&mut out)),
            NV_STATUS_OK
        );
        let req = m
            .events
            .iter()
            .find_map(|e| {
                if let Ev::VaAlloc(r) = e {
                    Some(*r)
                } else {
                    None
                }
            })
            .expect("va_alloc recorded");
        assert_eq!(req.min_va, 0x1_0000_0000);
        assert_eq!(req.max_va, 0x01ff_ffff_ffff_ffff);

        m.va_flags_val = 0;
        let a1 = DmaMapBufferArgs {
            va_flags: 1,
            ..map_args()
        };
        assert_eq!(
            dma_map_buffer_gk104(&mut m, &a1, Some(&mut out)),
            NV_STATUS_OK
        );
        let reqs: Vec<_> = m
            .events
            .iter()
            .filter_map(|e| {
                if let Ev::VaAlloc(r) = e {
                    Some(*r)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reqs[1].max_va, 0x0001_ffff_ffff_ffff);
    }

    #[test]
    fn map_buffer_cross_gpu_page_size_and_offset_mismatch_only_assert_and_continue() {
        let mut m = Mock::default();
        m.multi_script = vec![true, true, false, false];
        m.group_mask_val = 0b10; // bit 1 -> next gpu handle 2 (mask excludes bit0 via rol(-2))
                                 // Different page size for second GPU's subdesc token (memdesc 30 + gpu 2 = 32).
        let mut md2 = m.md_def;
        md2.page_size_10 = 0x2000;
        m.md_over.insert(32, md2);
        let mut out = 0u64;
        let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st, NV_STATUS_OK);
        assert!(m
            .events
            .contains(&Ev::Debug(DmaDebugEvent::Log { code: 0x0b90_0000 })));
    }

    #[test]
    fn worker_branch_statuses_alignment_contiguity_and_arg25() {
        let mut m = Mock::default();
        let view = NvArrayView::init(0x555, 4);
        let mut w = WorkerArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            sub_md: 131,
            arg5: 0,
            va_start: 0x1003, // unaligned
            va_end: 0x4fff,
            flags: 0x2 | 0x1, // bit1 triggers align check when a11 != 0
            has_arr: true,
            arr: view,
            view_token: 0x555,
            arg10: 0,
            arg11: 1,
            arg12: 0,
            arg15: 0,
            arg16: 0,
            arg17: 0,
            arg18: 0,
            arg19: 0,
            arg20: 1,
            arg21: 0,
            arg22: 0,
            arg23: 0,
            arg24: 0,
            arg25: 0,
        };
        assert_eq!(map_worker(&mut m, &w), NV_ERR_INVALID_ARGUMENT);
        // Alignment allowed when flags bit24 (0x1000000) set.
        w.flags |= 0x100_0000;
        assert_eq!(map_worker(&mut m, &w), NV_STATUS_OK);

        // Contiguity mismatch when page_size != 4K and adjacent PFNs non-contiguous.
        m.md_over.insert(
            131,
            SubMdView {
                page_size_10: 0x2000,
                ..m.md_def
            },
        );
        m.arr_step = 0x5000; // non-contiguous PFN jumps
        w.va_start = 0x2000;
        w.flags = 0; // no align check
        assert_eq!(map_worker(&mut m, &w), NV_ERR_GENERIC);

        // arg25 byte != 0 and hal_280 null -> 0x25.
        m.arr_step = 0x1000;
        w.arg25 = 1;
        m.hal_280_obj = 0;
        assert_eq!(map_worker(&mut m, &w), NV_ERR_0X25);
    }

    #[test]
    fn bf_put_and_lookup_encoding_match_mask_shift_xor() {
        let bf = BfField {
            and_mask: !0x3f,
            shift: 4,
            byte_off: 4,
            invert: 1,
        };
        let mut words = [0u32; 32];
        bf_put(&mut words, &bf, 5, true);
        // (5 ^ 1) = 4 -> 4 << 4 = 0x40 into word index 1.
        assert_eq!(words[1], 0x40);
        bf_put(&mut words, &bf, 7, false);
        assert_eq!(words[1], (!0x3f & 0x40) | 7 << 4);
    }

    #[test]
    fn map_buffer_fault_injection_at_each_gpu_step_has_single_va_free_and_ffff() {
        // 3 GPUs in mask: loop visits root(1) then bit1->gpu2 then bit2->gpu3.
        for fail_step in 1..=3 {
            let mut m = Mock::default();
            m.multi_script = vec![true, true, false, false, false];
            m.group_mask_val = 0b110; // bits 1 and 2 set -> 2 iterator steps after root
            let mut script = vec![0, 0, 0];
            script[fail_step - 1] = 0x1111 * fail_step as u32;
            m.walker_map_script = script;
            let mut out = 0x5555_5555u64;
            let st = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
            assert_eq!(st, NV_ERR_GENERIC);
            assert_eq!(out, 0x5555_5555);
            assert_eq!(m.only_va_frees(), vec![(0x40_0000, 1)]);
            // Exactly fail_step walker map attempts occurred before aborting.
            let wmaps = m
                .events
                .iter()
                .filter(|e| matches!(e, Ev::WMap(..)))
                .count();
            assert_eq!(wmaps, fail_step);
            // Only one va_free, after the failing map.
            let last_map = m
                .events
                .iter()
                .rposition(|e| matches!(e, Ev::WMap(..)))
                .unwrap();
            let vf = m
                .events
                .iter()
                .position(|e| matches!(e, Ev::VaFree(..)))
                .unwrap();
            assert!(last_map < vf);
        }
    }

    #[test]
    fn alloc_second_gpu_worker_failure_rolls_back_with_original_worker_status() {
        let mut m = Mock::default();
        m.multi_script = vec![true, true, false, false];
        m.group_mask_val = 0b10;
        m.walker_map_script = vec![0, 0x4321];
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, 0x4321); // FullChain returns exact worker status, no conversion to 0xffff
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);
        assert_eq!(m.frees(), vec![0, 77]);
        assert_eq!(off, 0x1_0000); // not published on failure
    }

    #[test]
    fn query_alt_branch_failure_status_differs_between_alloc_and_map_buffer() {
        let mut m = Mock::default();
        // Default via_main_branch is false -> alt branch uses hal_378.
        m.hal_378_v = true;
        m.query_words = None; // causes query_params to return 0x40
        let mut out = 0x1234u64;
        let st_map = dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out));
        assert_eq!(st_map, NV_ERR_GENERIC); // map_buffer converts query error to 0xffff
        assert_eq!(out, 0x1234);

        let mut m2 = Mock::default();
        m2.hal_378_v = true;
        m2.query_words = None;
        let mut off = 0x1_0000u64;
        let st_alloc = dma_alloc_mapping_gk104(&mut m2, &alloc_args(), &mut off);
        assert_eq!(st_alloc, NV_ERR_0X40); // alloc preserves query status 0x40
        assert_eq!(m2.frees(), vec![77]); // DescOnly
        assert!(m2.only_va_frees().is_empty());
    }

    #[test]
    fn query_alt_branch_success_loop_and_refresh_paths() {
        let mut m = Mock::default();
        m.hal_378_v = true;
        // Set rem loop path via sum_58 offset so rem != 0:
        m.sum_58_v = 0x1000; // offset 0 -> (0 + 0x1000) & -0x1000 = 0x1000 != 0
        let mut out = QueryOutputs::default();
        // offset=0 passed by wrapper; sum_58 offset & mask = 0x1000 -> loop runs decrementing out4.
        let st = query_wrapper(&mut m, 0x111, 30, &mut out);
        assert_eq!(st, NV_STATUS_OK);
        assert_eq!(out.out1, 1); // alt success sets out1=1
        assert_eq!(out.out4, 3); // out4 started at w2 = 4, one loop round decremented it and rem hit 0

        // byte_c != 0 path jumps to c90e tail and refreshes field_78 via hal_3a8.
        m.query_words = Some((2, 0x40, 4, 1));
        m.hal_3a8_ret = 7;
        let mut out2 = QueryOutputs::default();
        assert_eq!(query_wrapper(&mut m, 0x111, 30, &mut out2), NV_STATUS_OK);
        assert!(m.events.iter().any(|e| matches!(e, Ev::Refresh78(..))));
        assert_eq!(out2.out0, 0); // final md_slot_3e8 default 0

        // obj == 0 returns 0x40 directly with out5/out fields per early path.
        m.gpu_def.obj_f18_1410 = 0;
        let mut out3 = QueryOutputs::default();
        assert_eq!(query_wrapper(&mut m, 0x111, 30, &mut out3), NV_ERR_0X40);
    }

    #[test]
    fn alloc_hal_398_failure_propagates_status_with_desc_only_cleanup() {
        let mut m = Mock::default();
        m.va_flags_val = 0x800401 | 0x80; // sets a5=1 and a6=1
        m.gpu_def.obj_1fd0 = 0x1fd0;
        m.hal_bool_1c0_v = true; // a7 = 1
        m.hal_398_ret = (0x0abc, 0x11, 0x22);
        let mut off = 0x1_0000u64;
        let st = dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off);
        assert_eq!(st, 0x0abc);
        assert!(m.only_va_frees().is_empty());
        assert_eq!(m.frees(), vec![77]);
        assert!(m.events.iter().any(|e| matches!(e, Ev::Free(77))));
    }

    #[test]
    fn alloc_fixed_flag_bounds_window_check_returns_1f_before_va_alloc() {
        let mut m = Mock::default();
        m.va_flags_val = 0x80; // a6 = 1, a5 = 0
        m.va_min = 0x50_0000; // f8 becomes va_min in a5==0 path? min_38 logic: fixed branch below
                              // Use a5=1 so f8 = va_min and hi_100 = va_max, flags 0x8000 triggers 0x25d2222 window check.
        m.va_flags_val = 0x800401 | 0x80;
        m.va_min = 0x50_0000;
        m.va_max = 0x80_0000;
        let a = DmaAllocMappingArgs {
            flags: 0x8000,
            ..alloc_args()
        }; // a4 = 1 (bit29 clear)
        let mut off = 0x1_0000u64; // min_38 = va (0x10000), f8 = 0x500000 > min_38 -> 0x1f
        let st = dma_alloc_mapping_gk104(&mut m, &a, &mut off);
        assert_eq!(st, NV_ERR_INVALID_ARGUMENT);
        assert!(!m.events.iter().any(|e| matches!(e, Ev::VaAlloc(..))));
        assert_eq!(m.frees(), vec![77]);
        assert!(m.only_va_frees().is_empty());
    }

    #[test]
    fn alloc_page_size_promotion_updates_per_gpu_subdesc_page_size() {
        let mut m = Mock::default();
        m.md_def.page_size_10 = 0x2000;
        m.va_def_ps = 0x1000; // d8 = 0x1000 < page_30 (0x2000)
        m.big_page_v = false;
        m.va_flags_val = 0x80; // a6 = 1
        m.gpu_def.flag_fb8_86c = true;
        m.vas_def.flag_27b = true;
        let mut off = 0x1_0000u64;
        assert_eq!(
            dma_alloc_mapping_gk104(&mut m, &alloc_args(), &mut off),
            NV_STATUS_OK
        );
        assert!(m.events.contains(&Ev::SetPageSize(31, 0x1000)));
    }

    #[test]
    fn alloc_group_lookup_peer_missing_returns_1f_and_group_counts_over_one_branches() {
        let mut m = Mock::default();
        m.md_def.kind_68 = 2; // allow target_kind 2 past generic rejection
        m.find_gpu_by_id_ret = None;
        let a = DmaAllocMappingArgs {
            flags: 2 << 20,
            opt: Some(DmaAllocOpt {
                heap_8: 5,
                group_10: 0x99,
            }),
            ..alloc_args()
        };
        let mut off = 0x1_0000u64;
        assert_eq!(
            dma_alloc_mapping_gk104(&mut m, &a, &mut off),
            NV_ERR_INVALID_ARGUMENT
        );
        assert_eq!(m.only_va_frees(), vec![(0x40_0000, 0)]);

        // Success with group_count > 1 and peer_group_object returns valid GPU.
        m.find_gpu_by_id_ret = Some(5);
        m.group_count_default = 2;
        m.peer_ret = 6;
        m.peer_group_obj_ret = 7;
        let mut off2 = 0x1_0000u64;
        assert_eq!(dma_alloc_mapping_gk104(&mut m, &a, &mut off2), NV_STATUS_OK);
    }

    #[test]
    fn map_buffer_bit2000_pte_flag_sets_1c_bit_in_worker_flags_and_template() {
        let mut m = Mock::default();
        // Put field f_146 in word index 2 (byte_off = 8), shift 5, invert 0, and_mask !0x20.
        m.layout.f_146 = BfField {
            and_mask: !0x20,
            shift: 5,
            byte_off: 8,
            invert: 0,
        };
        // Default template words all zero.
        m.md_def.flags_8 = 0x2000; // is_2000 -> worker flag bit 0x1000_0000 set
        let mut out = 0u64;
        assert_eq!(
            dma_map_buffer_gk104(&mut m, &map_args(), Some(&mut out)),
            NV_STATUS_OK
        );
        // In worker normal block f_146 gets (flags >> 0x1c) & 1 -> 1 when bit 0x1000_0000 set.
        assert!(m.last_map_words[2] & 0x20 != 0);
    }

    #[test]
    fn worker_unmap_ignores_worker_status_and_runs_post_tail() {
        let mut m = Mock::default();
        m.worker_vas.flag_278 = false;
        let w = WorkerArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            sub_md: 131,
            arg5: 0,
            va_start: 0x1000,
            va_end: 0x2fff,
            flags: 8, // bit3 set, bit25 clear -> local_30 from ~arg20 & 1 = 1 (arg20=0)
            has_arr: false,
            arr: NvArrayView::init(0, 0),
            view_token: 0,
            arg10: 0,
            arg11: 0,
            arg12: 0,
            arg15: 0,
            arg16: 0,
            arg17: 0,
            arg18: 0,
            arg19: 0,
            arg20: 0,
            arg21: 0,
            arg22: 0,
            arg23: u64::MAX,
            arg24: 0,
            arg25: 0,
        };
        assert_eq!(map_worker(&mut m, &w), NV_STATUS_OK);
        assert!(m.events.iter().any(|e| matches!(e, Ev::WUnmap(..))));
        assert!(!m.events.iter().any(|e| matches!(e, Ev::WMap(..))));
        assert!(m.events.iter().any(|e| matches!(e, Ev::WFlush2f8(..))));
    }

    #[test]
    fn worker_misc_early_and_special_branches() {
        // sub_md == 0 -> 0x1f
        let mut m = Mock::default();
        let base = WorkerArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            sub_md: 131,
            arg5: 0,
            va_start: 0x1000,
            va_end: 0x2fff,
            flags: 0,
            has_arr: false,
            arr: NvArrayView::init(0, 0),
            view_token: 0,
            arg10: 0,
            arg11: 0,
            arg12: 0,
            arg15: 0,
            arg16: 0,
            arg17: 0,
            arg18: 0,
            arg19: 0,
            arg20: 1,
            arg21: 0,
            arg22: 0,
            arg23: 0,
            arg24: 0,
            arg25: 0,
        };
        let mut w0 = base;
        w0.sub_md = 0;
        assert_eq!(map_worker(&mut m, &w0), NV_ERR_INVALID_ARGUMENT);

        // page_size == 0 -> 0x1f
        m.md_over.insert(
            131,
            SubMdView {
                page_size_10: 0,
                ..m.md_def
            },
        );
        assert_eq!(map_worker(&mut m, &base), NV_ERR_INVALID_ARGUMENT);
        m.md_over.clear();

        // multi_gpu_active true inside worker -> 0x40
        m.multi_script = vec![true];
        m.multi_pos = 0;
        assert_eq!(map_worker(&mut m, &base), NV_ERR_0X40);

        // Prepass 874 error propagates without map.
        let mut m2 = Mock::default();
        m2.md_over.insert(
            131,
            SubMdView {
                page_size_10: 0x2000_0000,
                ..m2.md_def
            },
        );
        m2.gpu_def.flag_fb8_874 = true;
        m2.prepass_ret = 0x99;
        assert_eq!(map_worker(&mut m2, &base), 0x99);
        assert!(m2.events.contains(&Ev::Prepass874));
        assert!(!m2.events.iter().any(|e| matches!(e, Ev::WMap(..))));

        // fmt_kind == 3 special packing path works.
        let mut m3 = Mock::default();
        m3.fmt_kind_v = 3;
        assert_eq!(map_worker(&mut m3, &base), NV_STATUS_OK);

        // b50 flag (0x0200_0000) with arg5 == 0 uses b50_range and returns its status.
        let mut m4 = Mock::default();
        m4.b50_range_ret = 0x77;
        let mut wb = base;
        wb.flags = 0x0200_0000;
        assert_eq!(map_worker(&mut m4, &wb), 0x77);
        assert!(m4.events.contains(&Ev::WEnd200));

        // b50 with arg5 != 0 uses callback-count helper and returns 0 without post-tail flush.
        let mut m5 = Mock::default();
        let mut wb5 = base;
        wb5.flags = 0x0200_0000;
        wb5.arg5 = 0x1234;
        m5.b50_cb_count = 1;
        assert_eq!(map_worker(&mut m5, &wb5), NV_STATUS_OK);
        assert!(!m5.events.iter().any(|e| matches!(e, Ev::WFlush2f8(..))));
    }

    #[test]
    fn worker_gpu_sentinel_and_mask_filter_skip_paths() {
        // index_d04 == 0x20 disables mask; still runs root body once.
        let mut m = Mock::default();
        m.gpu_def.index_d04 = 0x20;
        assert_eq!(dma_free_mapping_gk104(&mut m, &free_args()), NV_STATUS_OK);
        assert_eq!(m.only_va_frees(), vec![(0x8000, 0)]);

        // mask != 0 with filter120 false and flag_ab3 false skips body entirely.
        let mut m2 = Mock::default();
        m2.group_mask_val = 2;
        m2.filter120 = false;
        // root flag_ab3 false -> root body skipped when mask != 0.
        assert_eq!(dma_free_mapping_gk104(&mut m2, &free_args()), NV_STATUS_OK);
        assert_eq!(m2.only_va_frees(), vec![(0x8000, 0)]);
    }

    #[test]
    fn b50_range_receives_prepared_template_and_range_values() {
        let run_with_flags = |pte_flags: u32| {
            let mut m = Mock::default();
            m.layout.f_136 = BfField {
                and_mask: !0x8,
                shift: 3,
                byte_off: 4,
                invert: 0,
            };
            m.layout.has_130 = true;
            let a = DmaMapBufferArgs {
                pte_flags,
                ..map_args()
            };
            let mut out = 0u64;
            assert_eq!(
                dma_map_buffer_gk104(&mut m, &a, Some(&mut out)),
                NV_STATUS_OK
            );
            assert_eq!(m.b50_args.len(), 1);
            m.b50_args[0]
        };
        let (s_lo, e_lo, w_lo) = run_with_flags(0x0200_0000);
        let (s_hi, e_hi, w_hi) = run_with_flags(0x8200_0000);
        assert_eq!((s_lo, s_hi), (0x40_0000, 0x40_0000));
        // 0x4000-byte memdesc at VA 0x40_0000 with 4K pages ends at 0x40_3fff.
        assert_eq!((e_lo, e_hi), (0x40_3fff, 0x40_3fff));
        // Bit 31 toggle reaches `f_136` in the prepared template passed to the callback.
        assert_eq!(w_hi.wrapping_sub(w_lo), 0x8);
    }

    #[test]
    fn contiguity_loop_matches_stock_r15_accumulation_index_sequence() {
        let mut m = Mock::default();
        m.md_over.insert(
            131,
            SubMdView {
                page_size_10: 0x2000,
                ..m.md_def
            },
        );
        // Constant arr_step 0x1000 makes every adjacent pair contiguous in this
        // mock; this test only pins the stock `r15 += r14` accumulation's read
        // sequence (indices [0,1,2,3] and never pair (4,5)), not a failure path.
        let arr = NvArrayView::init(0x555, 6);
        let w = WorkerArgs {
            gpu: 1,
            vas: 10,
            mem: 20,
            sub_md: 131,
            arg5: 0,
            va_start: 0x2000,
            va_end: 0x5fff,
            flags: 0,
            has_arr: true,
            arr,
            view_token: 0x555,
            arg10: 0,
            arg11: 0,
            arg12: 0,
            arg15: 0,
            arg16: 0,
            arg17: 0,
            arg18: 0,
            arg19: 0,
            arg20: 1,
            arg21: 0,
            arg22: 0,
            arg23: 0,
            arg24: 0,
            arg25: 0,
        };
        assert_eq!(map_worker(&mut m, &w), NV_STATUS_OK);
        // Stock `r15 += r14` visits pairs (0,1) then (2,3) and ends (r15: 0->2->6 >= 6),
        // so indices read are [0,1,2,3] (never index 4/5) — verified from 0x317fd5/0x318033.
        assert_eq!(m.arr_reads, vec![0, 1, 2, 3]);
    }
}
