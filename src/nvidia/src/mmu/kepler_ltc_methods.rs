//! Kepler 470 LTC geometry cache, tag/count sub-table methods, big-page mode switch,
//! and offline execution entry points for the existing `kepler_ltc` / `kepler_big_page`
//! pure encoders.
//!
//! Pure offline methods and `RegisterIo` sequences: nothing here installs a live vtable,
//! touches `/dev/nvidia*`, unlocks `-EOPNOTSUPP`, or changes any 580 MMU path.
//!
//! `[A]` NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`),
//! verified with Craft Anything MCP `native_function_address_show` +
//! `native_bytes_show` and cross-checked with `readelf -sW` and
//! `LC_ALL=C objdump -dr -M intel`. For every symbol below, the MCP `hex` bytes
//! (exact `length == size`) equal both the file `.text` bytes at `sh_offset (0x40) +
//! st_value` and the concatenated instruction bytes printed by `objdump`:
//!
//! - `_nv030809rm`: `st_value = 0x34ae40`, size 35 B.
//!   Installer `_nv003073rm` (`st_value = 0x884390`, 27916 B), HAL slot `+0x1000`
//!   on the table rooted at `[obj+0x1b8]`: store instruction `0x88a7ed`
//!   (`mov QWORD PTR [r12+0x1000], ...`, `R_X86_64_32S _nv030809rm` at `0x88a7f5`).
//!   Installer-local gate `0x88a7e5: test edi, 0xfb8000` / `0x88a7eb: je 0x88a800`
//!   (chip bits `{15, 16, 17, 19, 20, 21, 22, 23}`).
//!   Body: `rdi += 0x2910`, calls read helper `_nv035988rm` (`0x440ee0`) with
//!   `ecx = 0x17e8dc`, `esi = 0`, `edx = 0`, `r8d = 0`; returns raw `eax`
//!   (`mov eax, eax` zero-extends to `rax`, `ret`). No `0xffff_ffff` or `0xbad*`
//!   filtering in this body. MCP evidence: address
//!   `ev_2f34af64bd08087e39bce19ae21d3cc6f93d9d0ca0023bc689bca2303e2a2e36`, bytes
//!   `ev_446cb992ebc6d7472099c282a9be2864abea9b959571eed3d70d0fe427b25f0f`.
//!
//! - `_nv030314rm`: `st_value = 0x34ae70`, size 101 B.
//!   Installer `_nv003073rm`, HAL slot `+0x1008`: store instruction `0x88a1b1`
//!   (`mov QWORD PTR [r12+0x1008], ...`, `R_X86_64_32S _nv030314rm` at `0x88a1b9`).
//!   Predecessor computes `word [rbx+0x10] >> 5` (`0x88a17b..0x88a18a` and
//!   `0x88a1c1`); local gate `0x88a1aa: test eax, 0x3fb8000` / `0x88a1af: je
//!   0x88a1d0` (`0x3fb8000` = `0xfb8000` chip bits plus bits 24 and 25).
//!   Body (2nd arg `rsi` is the object holding `+0x1458`, not `rdi`):
//!   - `0x34ae71: cmp byte [rsi+0x1458], 0` / `0x34ae7b: jne 0x34aed3` early exit:
//!     cache already valid returns immediately with zero slot calls, zero MMIO
//!     reads and zero field writes (void return).
//!   - On miss: `rsi = [rsi+0x1b8]` (`0x34ae7d`), `rax = [rsi+0x1000]` (`0x34ae84`),
//!     `call __x86_indirect_thunk_rax` at `0x34ae8b` (retpoline-indirect call to
//!     slot `+0x1000`, whose Kepler installation above is `_nv030809rm`).
//!   - Exact store order after the slot call returns `v` in `eax`:
//!     1. `byte [obj+0x1458] = 1` (`0x34ae94`, byte store first);
//!     2. `u32 [obj+0x145c] = (v >> 16) & 0xff` (`0x34aeaa`);
//!     3. `u32 [obj+0x1460] = 0x200 << ((v >> 24) & 0xf)` (`shl edx, cl` at
//!        `0x34aeb5` where `cl = (v >> 24) & 0xf` is `0..=15`, store `0x34aeb7`);
//!     4. `u32 [obj+0x146c] = v & 0xffff` (`and eax, 0xffff` at `0x34aebf`, store
//!        at `0x34aec7` — low 16 bits go to `+0x146c`, not `+0x1464`);
//!     5. `u32 [obj+0x1464] = v >> 28` (`shr edx, 0x1c` at `0x34aec4`, store
//!        `0x34aecd` — top 4 bits go to `+0x1464`).
//!        MCP evidence: address
//!        `ev_0d633fc9f4f5109f3b1a159ec7c843a90e84431e8f4c743ae47dc1249c5926f1`, bytes
//!        `ev_9f9a1fd78b3258ab07d404e4f8856296b3662ab0204a21536e5de16cbb484e77`.
//!
//! - `_nv030913rm`: `st_value = 0x34ab60`, size 27 B.
//!   Installer `_nv003073rm`, HAL slot `+0x1030`: store instruction `0x88a76e`
//!   (`mov QWORD PTR [r12+0x1030], ...`, `R_X86_64_32S _nv030913rm` at `0x88a776`).
//!   Predecessor path condition `cmp cx, 1` at `0x88a730`; local gate
//!   `0x88a764: test esi, 0xfb8000` / `0x88a76c: je 0x88a790`.
//!   Body: `r8d = edx` (value is the 3rd argument `tag_base` in `edx`), `rdi +=
//!   0x2910`, `ecx = 0x17e8d4`, tail `jmp _nv035993rm` (write helper `0x440cf0`)
//!   at `0x34ab76`. Writes unmasked `tag_base` to `0x17e8d4`. MCP evidence:
//!   address `ev_74fdc71d428392a598ccc10d3b8815ac836f679c809f1ff79e1d1ccb07de9c5a`,
//!   bytes `ev_516ac92d8ea693b83e76346f615b331a8d403c0ba288f82ecd4b8727dcd0a6ce`.
//!
//! - `_nv030964rm`: `st_value = 0x34b350`, size 73 B.
//!   Installed by a different installer, `_nv003077rm` (`st_value = 0x87efa0`,
//!   13456 B), slot `+0xc60` on that installer's table: store instruction
//!   `0x880223` (`mov QWORD PTR [rdi+0xc60], ...`, `R_X86_64_32S _nv030964rm` at
//!   `0x88022a`). Predecessor `0x8801fb..0x880208`: `word [rsi+0x10] >> 5 == 0`
//!   (`shr dx, 5; test dx, dx; jne`); local gate `0x880217: test edx, 0xfb8000` /
//!   `0x88021d: je 0x880f80`.
//!   Body: `ebx = rdi + 0x2910`, `edx &= 0x1f` (`count & 0x1f` from 3rd arg `edx`),
//!   saved in `r12d`. First calls `_nv035993rm` with `ecx = 0x17e8d8` and
//!   `r8d = count & 0x1f` (`call` at `0x34b376`), then unconditionally loads
//!   `ecx = 0x100800` and `r8d = r12d` and tail-jumps `_nv035993rm` (`jmp` at
//!   `0x34b394`). There are no other register accesses and no branch on the first
//!   helper's `eax` between the two writes. MCP evidence: address
//!   `ev_1f0857adb89626cbf54db875962e858f32fe904a8c8ec7895d28667827e543b5`, bytes
//!   `ev_f3704bd98edfd55951fc94881668a61a30bd5d5d714eb0595d31dfb06e0a18d7`.
//!
//! - `_nv030945rm`: `st_value = 0x34b100`, size 244 B (Kepler big-page selector
//!   already encoded by P02 in `kepler_big_page.rs`). `bytes` is the 3rd argument
//!   in `edx`: `0x10000` (`cmp` at `0x34b100`) RMWs `0x100c80 |= 1` then `0x17e8c0
//!   &= !2`; `0x20000` (`cmp` at `0x34b10d`) RMWs `0x100c80 &= !1` then `0x17e8c0
//!   |= 2` via read helper `_nv035988rm` and write helper `_nv035993rm` on
//!   `rdi + 0x2910`. Any other `bytes` calls `_nv032177rm` (`0x34b18c`, immediate
//!   `edi = 0x0eeac1f7`, `esi = 0x19740000` — neither has a relocation, so they
//!   are numeric log/assert tokens, not string pointers) and tail-jumps
//!   `_nv031507rm` (`0x34b192`), which loads the caller return address into `rdi`
//!   and tail-jumps `_nv035934rm` into a fatal assert path. MCP evidence: address
//!   `ev_c584b5e1a050110d9a27c3dd2f127bfe788a1a37fe093f38e0486594ef9dc051`, bytes
//!   `ev_ff3aa4d02357134dbff28d1dfada356774e53bc8842fc0504bb26a4c0a72de92`.
//!
//! Lifter limitation (why raw MCP bytes + objdump were used): on this unlinked
//! `.o_binary` the Craft Anything builtin lifter resolves `call e8 00 00 00 00`
//! targets incorrectly and drops basic blocks (`_nv030314rm` was reduced to 9
//! instructions, omitting every cache-field store; `native_xrefs_list` also
//! reports 0). `native_function_study` / `pseudocode` / `instructions_list` were
//! deliberately not used as function truth. All branch/call targets above come
//! from relocation-annotated `objdump -dr -M intel`.
//!
//! `[S]` nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/ltc/` (Linux master, read-only
//! via `gh api repos/torvalds/linux/contents/...`):
//! - `gf100.c:213,220` (`gf100_ltc_oneinit`): `slice = nvkm_rd32(device, 0x17e8dc) >> 28`
//!   then `ltc->lts_nr = slice;`. This confirms `v >> 28` stored at
//!   `+0x1464` is the LTS/slice count (`lts_nr` in nouveau, which 470 also reads at
//!   `+0x1464` in `_nv031119rm`). nouveau only uses bits `31:28` of `0x17e8dc`
//!   here and does not cache or decode the lower fields; field names for
//!   `+0x145c`, `+0x1460` and `+0x146c` are intentionally left as raw bit
//!   descriptions rather than guessed.
//! - `gf100.c:233` (`gf100_ltc_init`) and `gk104.c:34` (`gk104_ltc_init`):
//!   `nvkm_wr32(device, 0x17e8d4, ltc->tag_base)` — same register `0x17e8d4` and
//!   unmasked base word as `_nv030913rm`.
//! - `gf100.c:232` and `gk104.c:32-33`: nouveau writes unmasked `ltc->ltc_nr` to
//!   `0x17e8d8` (and `gk104.c` additionally writes `0x17e000`); 470 `_nv030964rm`
//!   masks `count & 0x1f` and writes `0x17e8d8` then `0x100800` (not `0x17e000`).
//! - `gf100.c:229-234` and `gk104.c:30-35`: nouveau derives `lpg128` from bit 0 of
//!   `0x100c80` and masks bit 1 of `0x17e8c0`; 470 `_nv030945rm` instead switches
//!   both `0x100c80` bit 0 and `0x17e8c0` bit 1 from `bytes` (`0x10000`/`0x20000`).
//!
//! Deliberate offline adaptations vs 470 (no hardware touched):
//! - BAR0 base `obj + 0x2910` and MMIO helper error plumbing are abstracted by
//!   `RegisterIo`; `Ok(v)` models the raw register readback. `_nv030809rm` itself
//!   does not filter `0xffff_ffff`/`0xbad*` words, so `ltc_read_17e8dc_slot` and
//!   `KeplerLtcSlot1000` pass them through unchanged.
//! - Chip/family gates belong to the installers (`0xfb8000` / `0x3fb8000` above),
//!   not the function bodies; they are exposed only as documentation constants
//!   and are not re-checked on every method call. The `+0x1458` check IS inside
//!   `_nv030314rm` and is enforced on every `ltc_geometry_cached_method` call.
//! - `_nv030945rm` invalid `bytes` halts via `_nv032177rm`/`_nv031507rm` after
//!   zero MMIO; this offline port returns `Err(ExecError::Register(
//!   NvStatus::INVALID_ARGUMENT))` with zero MMIO instead of a fatal assert.
//!
//! `[O]` Untested scope: never executed on hardware or on a live Kepler GPU. Not
//! modeled: live vtable installation (`[obj+0x1b8]` table memory and `[obj+0x2910]`
//! register context), real LTC sub-object memory layout (fields live in the
//! offline `KeplerLtcCacheState` struct, with original offsets documented per
//! field), MMIO lock/lifecycle guards, and `-EOPNOTSUPP` (left unchanged).

use crate::gpu::legacy_hal::mmu_v1::NV_PFB_PRI_MMU_CTRL;
use crate::gpu::legacy_hal::pre_gsp_boot::{exec_mmio_ops, ExecError};
use crate::gpu::legacy_hal::{readable_u32, MmioOp};
use crate::gpu::registers::RegisterIo;
use crate::mmu::kepler_big_page::{self, LTC_BIG_PAGE_CTRL};
use crate::mmu::kepler_ltc::{self, LtcInvalidateStage};
use crate::mmu::kepler_tlb::NV_ERR_TIMEOUT;
use nv_rs_abi::NvStatus;

/// `_nv030809rm` geometry register (`0x17e8dc`), adjacent to `kepler_ltc`'s
/// `0x17e8c8`..`0x17e8d0` CBC window and `kepler_big_page::LTC_BIG_PAGE_CTRL`.
pub const LTC_GEOMETRY_INFO_REG: u32 = 0x17_e8dc;
/// `_nv030913rm` tag base register (`0x17e8d4`).
pub const LTC_TAG_BASE_REG: u32 = 0x17_e8d4;
/// `_nv030964rm` first destination (`0x17e8d8`).
pub const LTC_COUNT_REG_17E8D8: u32 = 0x17_e8d8;
/// `_nv030964rm` second destination (`0x100800`).
pub const LTC_COUNT_REG_100800: u32 = 0x10_0800;
/// `_nv030964rm` count mask (`and edx, 0x1f`).
pub const LTC_COUNT_MASK: u32 = 0x1f;

/// HAL slot offset in `_nv003073rm`'s table for `_nv030809rm`.
pub const SLOT_LTC_READ_GEOMETRY_1000: u32 = 0x1000;
/// HAL slot offset in `_nv003073rm`'s table for `_nv030314rm`.
pub const SLOT_LTC_CACHE_GEOMETRY_1008: u32 = 0x1008;
/// HAL slot offset in `_nv003073rm`'s table for `_nv030913rm`.
pub const SLOT_LTC_WRITE_TAG_BASE_1030: u32 = 0x1030;
/// HAL slot offset in `_nv003077rm`'s table for `_nv030964rm`.
pub const FB_SLOT_LTC_WRITE_COUNT_0C60: u32 = 0x0c60;

/// Installer-only chip mask for `_nv030809rm`, `_nv030913rm`, `_nv030964rm`
/// (bits `{15, 16, 17, 19, 20, 21, 22, 23}`). Never tested inside method bodies.
pub const INSTALL_CHIP_MASK_FB8000: u32 = 0x00fb_8000;
/// Installer-only chip mask for `_nv030314rm` (adds bits 24 and 25).
pub const INSTALL_CHIP_MASK_3FB8000: u32 = 0x03fb_8000;

/// `_nv030945rm` `bytes` argument for 64 KiB mode (`0x10000`, `cmp` at `0x34b100`).
pub const BIG_PAGE_BYTES_64K: u32 = 0x1_0000;
/// `_nv030945rm` `bytes` argument for 128 KiB big-page mode (`0x20000`).
pub const BIG_PAGE_BYTES_128K: u32 = 0x2_0000;

/// Reads `0x17e8dc` once through `RegisterIo` — the `_nv030809rm` slot `+0x1000`
/// target. Returns the raw register word without `readable_u32` filtering
/// (`0xffff_ffff` and `0xbad0_0000` are returned as `Ok` just like 470's `eax`).
pub fn ltc_read_17e8dc_slot<I: RegisterIo + ?Sized>(io: &mut I) -> Result<u32, NvStatus> {
    io.read32(LTC_GEOMETRY_INFO_REG)
}

/// Models the indirect call through HAL table slot `+0x1000`
/// (`[ [obj+0x1b8] + 0x1000 ]` invoked via `__x86_indirect_thunk_rax` in
/// `_nv030314rm`). Keeping this behind a trait preserves indirect dispatch:
/// tests inject a custom source to count slot calls independently of MMIO.
pub trait LtcGeometrySource {
    fn read_17e8dc<I: RegisterIo + ?Sized>(&mut self, io: &mut I) -> Result<u32, NvStatus>;
}

/// Default slot `+0x1000` implementation matching `_nv003073rm`'s `0xfb8000`
/// branch (`_nv030809rm`): reads `0x17e8dc` and returns the raw word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerLtcSlot1000;

impl LtcGeometrySource for KeplerLtcSlot1000 {
    fn read_17e8dc<I: RegisterIo + ?Sized>(&mut self, io: &mut I) -> Result<u32, NvStatus> {
        ltc_read_17e8dc_slot(io)
    }
}

/// Offline state for the LTC geometry cache fields of `_nv030314rm`. Fields are
/// stored in ascending original-offset order; `new()` starts all zero/uncached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeplerLtcCacheState {
    /// Byte `[obj+0x1458]`: cache-valid flag (`false` = 0, `true` = 1).
    pub cached: bool,
    /// u32 `[obj+0x145c]`: `(v >> 16) & 0xff`.
    pub field_145c: u32,
    /// u32 `[obj+0x1460]`: `0x200 << ((v >> 24) & 0xf)` (`0x200..=0x0100_0000`).
    pub field_1460: u32,
    /// u32 `[obj+0x1464]`: `v >> 28` (nouveau `gf100.c:213,220` `slice`/`lts_nr`).
    pub field_1464: u32,
    /// u32 `[obj+0x146c]`: `v & 0xffff` (low 16 bits, stored before `+0x1464`).
    pub field_146c: u32,
}

impl KeplerLtcCacheState {
    pub const fn new() -> Self {
        Self {
            cached: false,
            field_145c: 0,
            field_1460: 0,
            field_1464: 0,
            field_146c: 0,
        }
    }
}

/// Identifies one field written by `_nv030314rm`'s miss path, so a sink can also
/// observe the exact store order without simulating memory addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtcCacheField {
    /// Byte `+0x1458` (written with value `1`).
    Cached1458,
    /// u32 `+0x145c`.
    Word145c,
    /// u32 `+0x1460`.
    Word1460,
    /// u32 `+0x146c` (4th store in 470, before `Word1464`).
    Word146c,
    /// u32 `+0x1464` (5th store in 470).
    Word1464,
}

/// Destination for `_nv030314rm` cache-field stores. `KeplerLtcCacheState` is the
/// default sink; tests supply a recording sink to assert 470's exact write order.
pub trait LtcStateSink {
    fn is_cached(&self) -> bool;
    fn store_field(&mut self, field: LtcCacheField, value: u32);
}

impl LtcStateSink for KeplerLtcCacheState {
    fn is_cached(&self) -> bool {
        self.cached
    }

    fn store_field(&mut self, field: LtcCacheField, value: u32) {
        match field {
            LtcCacheField::Cached1458 => self.cached = value != 0,
            LtcCacheField::Word145c => self.field_145c = value,
            LtcCacheField::Word1460 => self.field_1460 = value,
            LtcCacheField::Word146c => self.field_146c = value,
            LtcCacheField::Word1464 => self.field_1464 = value,
        }
    }
}

/// `_nv030314rm` (slot `+0x1008` target): lazily reads LTC geometry via slot
/// `+0x1000` (`src`) once and caches the five decoded values.
///
/// If `is_cached()` is already true (`byte [obj+0x1458] != 0`), returns `Ok(())`
/// immediately without calling `src`, touching `io`, or writing any field. On
/// the first call `src.read_17e8dc(io)` runs once; only on `Ok(v)` are the five
/// fields stored in 470's exact order (`+0x1458`, `+0x145c`, `+0x1460`, `+0x146c`,
/// `+0x1464`). On `Err` from the slot source no field is modified and `cached`
/// stays false. `0x200u32 << ((v >> 24) & 0xf)` never overflows (`0x200 << 15 ==
/// 0x0100_0000`) and never panics with `overflow-checks` on.
pub fn ltc_geometry_cached_method<I, S, Src>(
    state: &mut S,
    src: &mut Src,
    io: &mut I,
) -> Result<(), NvStatus>
where
    I: RegisterIo + ?Sized,
    S: LtcStateSink + ?Sized,
    Src: LtcGeometrySource + ?Sized,
{
    if state.is_cached() {
        return Ok(());
    }
    let v = src.read_17e8dc(io)?;
    state.store_field(LtcCacheField::Cached1458, 1);
    state.store_field(LtcCacheField::Word145c, (v >> 16) & 0xff);
    state.store_field(LtcCacheField::Word1460, 0x200u32 << ((v >> 24) & 0xf));
    state.store_field(LtcCacheField::Word146c, v & 0xffff);
    state.store_field(LtcCacheField::Word1464, v >> 28);
    Ok(())
}

/// `_nv030913rm` (slot `+0x1030` target): writes unmasked `tag_base` (470 `edx`,
/// 3rd argument) to `0x17e8d4`.
pub fn ltc_tag_base_write_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    tag_base: u32,
) -> Result<(), NvStatus> {
    io.write32(LTC_TAG_BASE_REG, tag_base)
}

/// `_nv030964rm` (`_nv003077rm` slot `+0xc60` target): writes `count & 0x1f` to
/// `0x17e8d8` and then the same value to `0x100800`, in that strict order.
///
/// 470 ignores the first `_nv035993rm` return and issues the second write
/// unconditionally, so both writes are always attempted here in order; the
/// returned `Result` reports the first write's error if it failed, otherwise the
/// second write's result.
pub fn ltc_zbc_count_write_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    count: u32,
) -> Result<(), NvStatus> {
    let masked = count & LTC_COUNT_MASK;
    let first = io.write32(LTC_COUNT_REG_17E8D8, masked);
    let second = io.write32(LTC_COUNT_REG_100800, masked);
    first.and(second)
}

/// Thin shared bridge onto the repo's existing `exec_mmio_ops` loop
/// (`legacy_hal::pre_gsp_boot::exec_mmio_ops`), following the same adapter shape
/// as `kernel/adapter_start.rs`: `Poll32` is decomposed by `exec_mmio_ops` into
/// `Read32` iterations with `MMIO_POLL_ITERATIONS` (10,000) bound and `BusLost` /
/// `Timeout` detection. Offline delay callback is a no-op (no wall-clock sleep).
fn apply_mmio_ops<I: RegisterIo + ?Sized>(
    io: &mut I,
    ops: &[MmioOp],
) -> Result<u32, ExecError<NvStatus>> {
    exec_mmio_ops(
        |op| match op {
            MmioOp::Write32 { reg, val } => io.write32(reg, val).map(|()| 0),
            MmioOp::Read32 { reg } => io.read32(reg),
            MmioOp::Poll32 { .. } => Err(NvStatus::INVALID_ARGUMENT),
        },
        ops,
        || {},
    )
}

/// Executes a single encoder-produced `MmioOp` (or `Poll32`) through
/// `apply_mmio_ops` without heap allocation.
fn apply_one_mmio_op<I: RegisterIo + ?Sized>(
    io: &mut I,
    op: &MmioOp,
) -> Result<u32, ExecError<NvStatus>> {
    apply_mmio_ops(io, core::slice::from_ref(op))
}

/// `_nv030945rm`: big-page size/mode switch. Reads `0x100c80` and `0x17e8c0`,
/// encodes both RMW words with `kepler_big_page::set_size` (reusing its bit
/// positions and `readable_u32` check), and applies the two writes in 470's
/// order (`0x100c80` then `0x17e8c0`).
///
/// `bytes` validity is checked before any MMIO read, matching 470's early
/// `cmp edx, 0x10000` / `cmp edx, 0x20000`. For invalid `bytes`, 470 logs and
/// enters `_nv031507rm`/`_nv035934rm` fatal assert handling; offline this returns
/// `Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))` with zero MMIO. For
/// unreadable snapshots (`0xffff_ffff` or `0xbad*`) `set_size` returns `None` and
/// this returns `Err(ExecError::BusLost)` with zero writes. The `0x17e8c0` read is
/// hoisted before the `0x100c80` write; the two RMW targets are independent
/// registers, so final register values and the write order are unchanged.
pub fn ltc_big_page_mode_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    bytes: u32,
) -> Result<(), ExecError<NvStatus>> {
    if bytes != BIG_PAGE_BYTES_64K && bytes != BIG_PAGE_BYTES_128K {
        return Err(ExecError::Register(NvStatus::INVALID_ARGUMENT));
    }
    let mmu = io
        .read32(NV_PFB_PRI_MMU_CTRL)
        .map_err(ExecError::Register)?;
    let ltc = io.read32(LTC_BIG_PAGE_CTRL).map_err(ExecError::Register)?;
    if !readable_u32(mmu) || !readable_u32(ltc) {
        return Err(ExecError::BusLost);
    }
    let ops = kepler_big_page::set_size(bytes, mmu, ltc).ok_or(ExecError::BusLost)?;
    apply_mmio_ops(io, &ops).map(|_| ())
}

/// Offline execution entry point for `kepler_ltc::cbc_clear` (3 writes to
/// `0x17e8cc`, `0x17e8d0`, `0x17e8c8`). Takes the encoder's `ctrl` snapshot (a
/// caller wanting live 470 read-after-start/limit timing supplies a fresh
/// snapshot read after the range writes). `None` from the encoder (unreadable
/// `ctrl`) maps to `Err(ExecError::BusLost)` with zero MMIO writes.
pub fn ltc_cbc_clear_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    ctrl: u32,
    start: u32,
    limit: u32,
) -> Result<(), ExecError<NvStatus>> {
    let ops = kepler_ltc::cbc_clear(ctrl, start, limit).ok_or(ExecError::BusLost)?;
    apply_mmio_ops(io, &ops).map(|_| ())
}

/// Offline execution entry point for `kepler_ltc::zbc_clear_color`: applies only
/// the `ops[..used]` prefix (never the fixed-array filler tail). Encoder `None`
/// maps to `Err(ExecError::BusLost)` when `ctrl` is not a readable BAR0 word
/// (`!readable_u32(ctrl)`, e.g. `0xffff_ffff` or `0xbad*`), and otherwise to
/// `Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))` (`index >= 16`,
/// `count > 4`, or short `colors`). Both error paths issue zero MMIO writes.
pub fn ltc_zbc_clear_color_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    ctrl: u32,
    index: u32,
    count: u32,
    colors: &[u32],
) -> Result<(), ExecError<NvStatus>> {
    let (ops, used) = kepler_ltc::zbc_clear_color(ctrl, index, count, colors).ok_or_else(|| {
        if readable_u32(ctrl) {
            ExecError::Register(NvStatus::INVALID_ARGUMENT)
        } else {
            ExecError::BusLost
        }
    })?;
    apply_mmio_ops(io, &ops[..used]).map(|_| ())
}

/// Offline execution entry point for `kepler_ltc::zbc_clear_depth` (2 writes to
/// `0x17ea44` and `0x17ea58`).
pub fn ltc_zbc_clear_depth_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    ctrl: u32,
    index: u32,
    depth: u32,
) -> Result<(), ExecError<NvStatus>> {
    let ops = kepler_ltc::zbc_clear_depth(ctrl, index, depth).ok_or_else(|| {
        if readable_u32(ctrl) {
            ExecError::Register(NvStatus::INVALID_ARGUMENT)
        } else {
            ExecError::BusLost
        }
    })?;
    apply_mmio_ops(io, &ops).map(|_| ())
}

/// Offline stage execution of `_nv030705rm` via `kepler_ltc::ltc_invalidate_write`
/// and `kepler_ltc::ltc_invalidate_poll`: writes the stage command register (if
/// the stage is enabled; `Pre` with `flags & LTC_INV_TWO_STAGE_FLAG == 0` has
/// neither write nor polls) and then runs per-slice `Poll32` for `0..slice_count`.
/// First timeout or MMIO failure aborts the remaining slices and returns the
/// `exec_mmio_ops` error (`ExecError::Timeout` corresponds to 470 `NV_ERR_TIMEOUT`
/// `0x65`).
pub fn ltc_invalidate_stage_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    flags: u32,
    stage: LtcInvalidateStage,
    slice_count: u32,
) -> Result<(), ExecError<NvStatus>> {
    if let Some(cmd) = kepler_ltc::ltc_invalidate_write(flags, stage) {
        apply_one_mmio_op(io, &cmd)?;
        for slice in 0..slice_count {
            if let Some(poll) = kepler_ltc::ltc_invalidate_poll(flags, stage, slice, slice_count) {
                apply_one_mmio_op(io, &poll)?;
            } else {
                return Err(ExecError::Register(NvStatus::INVALID_ARGUMENT));
            }
        }
        Ok(())
    } else {
        Ok(())
    }
}

/// Offline full invalidate (`_nv030705rm` slot `+0xf60` sequencing): runs `Pre`
/// (when `flags & LTC_INV_TWO_STAGE_FLAG != 0`) and then `Main`. A `Pre` timeout
/// aborts before `Main` is written or polled, matching 470's `0x65` abort.
pub fn ltc_invalidate_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    flags: u32,
    slice_count: u32,
) -> Result<(), ExecError<NvStatus>> {
    ltc_invalidate_stage_method(io, flags, LtcInvalidateStage::Pre, slice_count)?;
    ltc_invalidate_stage_method(io, flags, LtcInvalidateStage::Main, slice_count)
}

/// Offline method-level port of `_nv029994rm` (slot `+0x1088` clear-mode loop)
/// built from `kepler_ltc::ltc_clear_write`, `ltc_clear_poll` and
/// `ltc_clear_inner_continues`:
///
/// - Invalid `mode` (`ltc_clear_write` returns `None`) returns
///   `Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))` (`0x1f`) with zero
///   MMIO, matching 470's `0x1f` return.
/// - Writes the `0x17e8c8` mode word first (even when `ltc_count == 0` or
///   `lts_count == 0`), then loops `c` in `0..ltc_count`, `s` in `0..lts_count`.
/// - Each unit poll runs through `exec_mmio_ops` (`Poll32` mask `1` for mode 0,
///   `2` for mode 1). On `ExecError::Timeout` (470 `0x65`), `last_status` becomes
///   `NV_ERR_TIMEOUT` and `ltc_clear_inner_continues(0x65)` is false, so the
///   inner `s` loop breaks (remaining units of this `c` are skipped) while the
///   outer `c` loop continues. On success `last_status` resets to `0`, matching
///   470's `ecx = eax` accumulator after every `_nv035989rm` call.
/// - `Ok(last_status)` returns the status of the last executed unit poll (`0` if
///   none ran), mirroring 470's `eax` return value.
pub fn ltc_clear_mode_method<I: RegisterIo + ?Sized>(
    io: &mut I,
    mode: u32,
    ltc_count: u32,
    lts_count: u32,
) -> Result<u32, ExecError<NvStatus>> {
    let cmd =
        kepler_ltc::ltc_clear_write(mode).ok_or(ExecError::Register(NvStatus::INVALID_ARGUMENT))?;
    apply_one_mmio_op(io, &cmd)?;
    if lts_count == 0 {
        return Ok(0);
    }
    let mut last_status = 0u32;
    for c in 0..ltc_count {
        for s in 0..lts_count {
            let poll = kepler_ltc::ltc_clear_poll(mode, c, s, ltc_count, lts_count)
                .ok_or(ExecError::Register(NvStatus::INVALID_ARGUMENT))?;
            match apply_one_mmio_op(io, &poll) {
                Ok(_) => last_status = 0,
                Err(ExecError::Timeout) => {
                    let status = NV_ERR_TIMEOUT;
                    last_status = status;
                    if !kepler_ltc::ltc_clear_inner_continues(status) {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }
    Ok(last_status)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::vec;
    use std::vec::Vec;

    const READ_17E8DC: u32 = 0x17_e8dc;
    const WRITE_TAG_BASE: u32 = 0x17_e8d4;
    const WRITE_COUNT_A: u32 = 0x17_e8d8;
    const WRITE_COUNT_B: u32 = 0x10_0800;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum IoEvent {
        Read(u32, u32),
        Write(u32, u32),
    }

    struct MockIo {
        events: Vec<IoEvent>,
        read_count: usize,
        record_reads: bool,
        script: Vec<u32>,
        cursor: usize,
        default_read: u32,
        read_err: Option<NvStatus>,
        fail_write_reg: Option<u32>,
    }

    impl Default for MockIo {
        fn default() -> Self {
            Self {
                events: Vec::new(),
                read_count: 0,
                record_reads: true,
                script: Vec::new(),
                cursor: 0,
                default_read: 0,
                read_err: None,
                fail_write_reg: None,
            }
        }
    }

    impl MockIo {
        fn with_reads(values: &[u32]) -> Self {
            Self {
                script: values.to_vec(),
                ..Self::default()
            }
        }
    }

    impl RegisterIo for MockIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if let Some(e) = self.read_err {
                return Err(e);
            }
            let value = if self.cursor < self.script.len() {
                let v = self.script[self.cursor];
                self.cursor += 1;
                v
            } else {
                self.default_read
            };
            self.read_count += 1;
            if self.record_reads {
                self.events.push(IoEvent::Read(offset, value));
            }
            Ok(value)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.events.push(IoEvent::Write(offset, value));
            if self.fail_write_reg == Some(offset) {
                Err(NvStatus(0x51))
            } else {
                Ok(())
            }
        }
    }

    struct MockSource {
        words: Vec<u32>,
        calls: usize,
        trace: Option<Rc<RefCell<Vec<(u32, u32)>>>>,
    }

    impl MockSource {
        fn new(words: &[u32]) -> Self {
            Self {
                words: words.to_vec(),
                calls: 0,
                trace: None,
            }
        }
    }

    impl LtcGeometrySource for MockSource {
        fn read_17e8dc<I: RegisterIo + ?Sized>(&mut self, _io: &mut I) -> Result<u32, NvStatus> {
            let idx = self.calls;
            self.calls += 1;
            let pos = if idx < self.words.len() {
                idx
            } else {
                self.words.len() - 1
            };
            let word = self.words[pos];
            if let Some(t) = &self.trace {
                t.borrow_mut().push((0, word));
            }
            Ok(word)
        }
    }

    struct RecordingSink {
        cached: bool,
        trace: Rc<RefCell<Vec<(u32, u32)>>>,
    }

    impl LtcStateSink for RecordingSink {
        fn is_cached(&self) -> bool {
            self.cached
        }

        fn store_field(&mut self, field: LtcCacheField, value: u32) {
            let tag = match field {
                LtcCacheField::Cached1458 => {
                    self.cached = value != 0;
                    0x1458
                }
                LtcCacheField::Word145c => 0x145c,
                LtcCacheField::Word1460 => 0x1460,
                LtcCacheField::Word146c => 0x146c,
                LtcCacheField::Word1464 => 0x1464,
            };
            self.trace.borrow_mut().push((tag, value));
        }
    }

    #[test]
    fn read_17e8dc_slot_returns_raw_word_including_bus_patterns() {
        for v in [0x0000_0000u32, 0x1234_5678, 0xffff_ffff, 0xbad0_0000] {
            let mut io = MockIo {
                default_read: v,
                ..MockIo::default()
            };
            assert_eq!(ltc_read_17e8dc_slot(&mut io), Ok(v));
            assert_eq!(io.events, vec![IoEvent::Read(READ_17E8DC, v)]);

            let mut io2 = MockIo {
                default_read: v,
                ..MockIo::default()
            };
            let mut slot = KeplerLtcSlot1000;
            assert_eq!(slot.read_17e8dc(&mut io2), Ok(v));
            assert_eq!(io2.events, vec![IoEvent::Read(READ_17E8DC, v)]);
        }

        let mut failing = MockIo {
            read_err: Some(NvStatus(0x3d)),
            ..MockIo::default()
        };
        assert_eq!(ltc_read_17e8dc_slot(&mut failing), Err(NvStatus(0x3d)));
        assert!(failing.events.is_empty());
    }

    #[test]
    fn geometry_cache_miss_calls_slot_once_and_hit_short_circuits() {
        // v = 0xa5b2_3c4d -> [0x145c]=0xb2, [0x1460]=0x200<<5=0x4000,
        // [0x146c]=0x3c4d, [0x1464]=0xa.
        let mut state = KeplerLtcCacheState::new();
        let mut src = MockSource::new(&[0xa5b2_3c4d, 0x1234_5678]);
        let mut io = MockIo {
            default_read: 0xdead_beef,
            ..MockIo::default()
        };
        assert_eq!(
            ltc_geometry_cached_method(&mut state, &mut src, &mut io),
            Ok(())
        );
        assert_eq!(src.calls, 1);
        assert_eq!(
            state,
            KeplerLtcCacheState {
                cached: true,
                field_145c: 0xb2,
                field_1460: 0x0000_4000,
                field_1464: 0xa,
                field_146c: 0x3c4d,
            }
        );
        // MockSource does not touch io; slot indirection is real trait dispatch.
        assert!(io.events.is_empty());

        // Second call with a different source word and changed MMIO readback:
        // slot calls stay at 1 and all fields stay at the first decoded values.
        let before = state;
        assert_eq!(
            ltc_geometry_cached_method(&mut state, &mut src, &mut io),
            Ok(())
        );
        assert_eq!(src.calls, 1);
        assert_eq!(state, before);
        assert!(io.events.is_empty());
    }

    #[test]
    fn geometry_cache_with_default_slot_1000_reads_17e8dc_once() {
        let v = 0x2f80_7abcu32;
        let mut io = MockIo {
            default_read: v,
            ..MockIo::default()
        };
        let mut slot = KeplerLtcSlot1000;
        let mut state = KeplerLtcCacheState::new();
        assert_eq!(
            ltc_geometry_cached_method(&mut state, &mut slot, &mut io),
            Ok(())
        );
        assert_eq!(io.events, vec![IoEvent::Read(0x17e8dc, 0x2f80_7abc)]);

        // External register value changes, cache hit must not read 0x17e8dc again.
        io.default_read = 0xdead_beef;
        assert_eq!(
            ltc_geometry_cached_method(&mut state, &mut slot, &mut io),
            Ok(())
        );
        assert_eq!(io.events, vec![IoEvent::Read(0x17e8dc, 0x2f80_7abc)]);
        assert_eq!(state.field_145c, 0x80);
        assert_eq!(state.field_1460, 0x200u32 << 0xf);
        assert_eq!(state.field_146c, 0x7abc);
        assert_eq!(state.field_1464, 2);
    }

    #[test]
    fn geometry_exact_store_order_and_error_atomicity() {
        let trace = Rc::new(RefCell::new(Vec::new()));
        let mut src = MockSource {
            words: vec![0xf123_4567],
            calls: 0,
            trace: Some(Rc::clone(&trace)),
        };
        let mut sink = RecordingSink {
            cached: false,
            trace,
        };
        let mut io = MockIo::default();
        assert_eq!(
            ltc_geometry_cached_method(&mut sink, &mut src, &mut io),
            Ok(())
        );
        // Tag 0 = slot call (returning v); then exact 470 store offsets and
        // values: 0x1458 byte=1, 0x145c, 0x1460, 0x146c (before 0x1464!), 0x1464.
        assert_eq!(
            *sink.trace.borrow(),
            vec![
                (0, 0xf123_4567),
                (0x1458, 1),
                (0x145c, 0x23),
                (0x1460, 0x400),
                (0x146c, 0x4567),
                (0x1464, 0xf),
            ]
        );
        assert_eq!(src.calls, 1);

        struct FailSource;
        impl LtcGeometrySource for FailSource {
            fn read_17e8dc<I: RegisterIo + ?Sized>(
                &mut self,
                _io: &mut I,
            ) -> Result<u32, NvStatus> {
                Err(NvStatus(0x40))
            }
        }
        let mut fresh = KeplerLtcCacheState::new();
        let mut io2 = MockIo::default();
        assert_eq!(
            ltc_geometry_cached_method(&mut fresh, &mut FailSource, &mut io2),
            Err(NvStatus(0x40))
        );
        assert_eq!(fresh, KeplerLtcCacheState::new());
        assert!(io2.events.is_empty());

        // Pre-set cached = true with zero fields also skips the slot completely.
        let mut pre_cached = KeplerLtcCacheState {
            cached: true,
            ..KeplerLtcCacheState::new()
        };
        assert_eq!(
            ltc_geometry_cached_method(&mut pre_cached, &mut FailSource, &mut io2),
            Ok(())
        );
        assert_eq!(pre_cached.field_1464, 0);
    }

    #[test]
    fn geometry_decode_boundaries_and_shift_safety() {
        assert_eq!(0x200u32 << 15, 0x0100_0000);

        // Exact literal vectors: (v, field_145c, field_1460, field_1464, field_146c).
        let cases = [
            (0x0000_0000u32, 0x00u32, 0x0000_0200u32, 0x0u32, 0x0000u32),
            (0x0100_0000u32, 0x00u32, 0x0000_0400u32, 0x0u32, 0x0000u32),
            (0x0f34_12a5u32, 0x34u32, 0x0100_0000u32, 0x0u32, 0x12a5u32),
            (0x1f80_ab9cu32, 0x80u32, 0x0100_0000u32, 0x1u32, 0xab9cu32),
            (0xff00_0001u32, 0x00u32, 0x0100_0000u32, 0xfu32, 0x0001u32),
            (0xffffffffu32, 0xffu32, 0x0100_0000u32, 0xfu32, 0xffffu32),
        ];
        for (v, f145c, f1460, f1464, f146c) in cases {
            let mut state = KeplerLtcCacheState::new();
            let mut src = MockSource::new(&[v]);
            let mut io = MockIo::default();
            assert_eq!(
                ltc_geometry_cached_method(&mut state, &mut src, &mut io),
                Ok(())
            );
            assert!(state.cached);
            assert_eq!(state.field_145c, f145c);
            assert_eq!(state.field_1460, f1460);
            assert_eq!(state.field_1464, f1464);
            assert_eq!(state.field_146c, f146c);
        }

        // Exhaustive shift nibble 0..=15 and top nibble 0, 1, 0xf plus PRNG words.
        for top in [0u32, 1, 0xf] {
            for nibble in 0u32..16 {
                let v = (top << 28) | (nibble << 24) | 0x005a_a55a;
                let mut state = KeplerLtcCacheState::new();
                let mut src = MockSource::new(&[v]);
                let mut io = MockIo::default();
                ltc_geometry_cached_method(&mut state, &mut src, &mut io).unwrap();
                assert_eq!(state.field_145c, 0x5a);
                assert_eq!(state.field_1460, 0x200u32 << nibble);
                assert_eq!(state.field_1464, top);
                assert_eq!(state.field_146c, 0xa55a);
            }
        }
        let mut x = 0x9e37_79b9u32;
        for _ in 0..64 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let mut state = KeplerLtcCacheState::new();
            let mut src = MockSource::new(&[x]);
            let mut io = MockIo::default();
            ltc_geometry_cached_method(&mut state, &mut src, &mut io).unwrap();
            assert_eq!(state.field_145c, (x >> 16) & 0xff);
            assert_eq!(state.field_1460, 0x200u32 << ((x >> 24) & 0xf));
            assert_eq!(state.field_1464, x >> 28);
            assert_eq!(state.field_146c, x & 0xffff);
        }
    }

    #[test]
    fn tag_base_write_method_writes_unmasked_17e8d4() {
        for tag_base in [0u32, 0x0001_0000, 0x1234_5000, 0xffff_ffff] {
            let mut io = MockIo::default();
            assert_eq!(ltc_tag_base_write_method(&mut io, tag_base), Ok(()));
            assert_eq!(io.events, vec![IoEvent::Write(WRITE_TAG_BASE, tag_base)]);
        }
    }

    #[test]
    fn zbc_count_write_masks_and_double_writes_in_strict_order() {
        for (count, expected) in [
            (0u32, 0u32),
            (0x1f, 0x1f),
            (0x20, 0),
            (0xff, 0x1f),
            (0x1234_5689, 0x09),
            (u32::MAX, 0x1f),
        ] {
            let mut io = MockIo::default();
            assert_eq!(ltc_zbc_count_write_method(&mut io, count), Ok(()));
            assert_eq!(
                io.events,
                vec![
                    IoEvent::Write(WRITE_COUNT_A, expected),
                    IoEvent::Write(WRITE_COUNT_B, expected),
                ]
            );
        }

        // 470 ignores the first write helper's status: second write still runs.
        let mut io = MockIo {
            fail_write_reg: Some(WRITE_COUNT_A),
            ..MockIo::default()
        };
        assert_eq!(
            ltc_zbc_count_write_method(&mut io, 0x3f),
            Err(NvStatus(0x51))
        );
        assert_eq!(
            io.events,
            vec![
                IoEvent::Write(WRITE_COUNT_A, 0x1f),
                IoEvent::Write(WRITE_COUNT_B, 0x1f),
            ]
        );
    }

    #[test]
    fn big_page_mode_method_matches_470_and_set_size() {
        // 0x10000 -> 0x100c80 bit 0 set, 0x17e8c0 bit 1 clear.
        let mmu64 = 0x0020_8000u32;
        let ltc_in = 0x3f80_0ff3u32;
        let mut io = MockIo::with_reads(&[mmu64, ltc_in]);
        assert_eq!(ltc_big_page_mode_method(&mut io, 0x1_0000), Ok(()));
        let expected64 = kepler_big_page::set_size(0x1_0000, mmu64, ltc_in).unwrap();
        assert_eq!(
            expected64,
            [
                MmioOp::Write32 {
                    reg: 0x10_0c80,
                    val: 0x0020_8001
                },
                MmioOp::Write32 {
                    reg: 0x17_e8c0,
                    val: 0x3f80_0ff1
                },
            ]
        );
        assert_eq!(
            io.events,
            vec![
                IoEvent::Read(0x10_0c80, mmu64),
                IoEvent::Read(0x17_e8c0, ltc_in),
                IoEvent::Write(0x10_0c80, 0x0020_8001),
                IoEvent::Write(0x17_e8c0, 0x3f80_0ff1),
            ]
        );

        // 0x20000 -> 0x100c80 bit 0 clear, 0x17e8c0 bit 1 set.
        let mmu128 = 0x0020_8001u32;
        let ltc64 = 0x3f80_0ff1u32;
        let mut io2 = MockIo::with_reads(&[mmu128, ltc64]);
        assert_eq!(ltc_big_page_mode_method(&mut io2, 0x2_0000), Ok(()));
        assert_eq!(
            io2.events,
            vec![
                IoEvent::Read(0x10_0c80, mmu128),
                IoEvent::Read(0x17_e8c0, ltc64),
                IoEvent::Write(0x10_0c80, 0x0020_8000),
                IoEvent::Write(0x17_e8c0, 0x3f80_0ff3),
            ]
        );

        // Invalid bytes: zero MMIO at all (470 branches before reading).
        for bad in [0u32, 0x1000, 0x4_0000, u32::MAX] {
            let mut bad_io = MockIo::default();
            assert_eq!(
                ltc_big_page_mode_method(&mut bad_io, bad),
                Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))
            );
            assert!(bad_io.events.is_empty());
        }

        // Bus-error readback from MMIO: BusLost and zero writes.
        let mut lost = MockIo::with_reads(&[0xffff_ffff, 0x3f80_0ff3]);
        assert_eq!(
            ltc_big_page_mode_method(&mut lost, 0x1_0000),
            Err(ExecError::BusLost)
        );
        assert_eq!(
            lost.events,
            vec![
                IoEvent::Read(0x10_0c80, 0xffff_ffff),
                IoEvent::Read(0x17_e8c0, 0x3f80_0ff3),
            ]
        );
    }

    #[test]
    fn cbc_and_zbc_encoders_execute_through_register_io() {
        let mut io = MockIo::default();
        assert_eq!(
            ltc_cbc_clear_method(&mut io, 0x3c00_00a8, 0x12_3456, 0x0000_4321),
            Ok(())
        );
        assert_eq!(
            io.events,
            vec![
                IoEvent::Write(0x17_e8cc, 0x3456),
                IoEvent::Write(0x17_e8d0, 0x4321),
                IoEvent::Write(0x17_e8c8, 0x3c00_00ac),
            ]
        );

        let mut lost = MockIo::default();
        assert_eq!(
            ltc_cbc_clear_method(&mut lost, 0xbad0_0000, 1, 2),
            Err(ExecError::BusLost)
        );
        assert!(lost.events.is_empty());

        // zbc_clear_color: only ops[..used] (1 + count) execute, tail filler skipped.
        let mut color_io = MockIo::default();
        assert_eq!(
            ltc_zbc_clear_color_method(
                &mut color_io,
                0x1000_00f8,
                3,
                2,
                &[0x1122_3344, 0x5566_7788]
            ),
            Ok(())
        );
        assert_eq!(
            color_io.events,
            vec![
                IoEvent::Write(0x17_ea44, 0x1000_00f3),
                IoEvent::Write(0x17_ea48, 0x1122_3344),
                IoEvent::Write(0x17_ea4c, 0x5566_7788),
            ]
        );

        let mut bad_color = MockIo::default();
        assert_eq!(
            ltc_zbc_clear_color_method(&mut bad_color, 0x1000, 3, 5, &[0; 4]),
            Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))
        );
        assert!(bad_color.events.is_empty());

        // Unreadable ctrl is reported as BusLost, distinct from an invalid argument.
        let mut lost_color = MockIo::default();
        assert_eq!(
            ltc_zbc_clear_color_method(&mut lost_color, 0xbad0_0000, 3, 0, &[]),
            Err(ExecError::BusLost)
        );
        assert!(lost_color.events.is_empty());

        let mut depth_io = MockIo::default();
        assert_eq!(
            ltc_zbc_clear_depth_method(&mut depth_io, 0x2000_0007, 0xf, 0xcafe_babe),
            Ok(())
        );
        assert_eq!(
            depth_io.events,
            vec![
                IoEvent::Write(0x17_ea44, 0x2000_000f),
                IoEvent::Write(0x17_ea58, 0xcafe_babe),
            ]
        );
    }

    #[test]
    fn ltc_invalidate_two_stage_and_pre_timeout_aborts_main() {
        let flags = 0x11u32; // bit 0 -> word 0x7000_0001, | 0x0300 -> 0x7000_0301; bit 4 -> Pre.
        assert_eq!(kepler_ltc::ltc_invalidate_word(flags), 0x7000_0301);
        // Two-stage Pre then Main, 2 slices each, multi-round poll values.
        let mut io = MockIo::with_reads(&[1, 0, 0, 1, 0, 0]);
        assert_eq!(ltc_invalidate_method(&mut io, flags, 2), Ok(()));
        assert_eq!(
            io.events,
            vec![
                IoEvent::Write(0x17_e914, 0x7000_0301),
                IoEvent::Read(0x14_0914, 1),
                IoEvent::Read(0x14_0914, 0),
                IoEvent::Read(0x14_2914, 0),
                IoEvent::Write(0x17_e910, 0x7000_0301),
                IoEvent::Read(0x14_0910, 1),
                IoEvent::Read(0x14_0910, 0),
                IoEvent::Read(0x14_2910, 0),
            ]
        );

        // Without flag 0x10, Pre is completely skipped even via ltc_invalidate_method.
        let mut single = MockIo::default();
        assert_eq!(ltc_invalidate_method(&mut single, 0x1, 1), Ok(()));
        assert_eq!(
            single.events,
            vec![
                IoEvent::Write(0x17_e910, 0x7000_0301),
                IoEvent::Read(0x14_0910, 0),
            ]
        );

        // Pre slice-0 never clears: bounded at MMIO_POLL_ITERATIONS (10_000)
        // reads, Timeout error, slice 1 never polled and Main never written.
        let mut stuck = MockIo {
            default_read: 1,
            record_reads: false,
            ..MockIo::default()
        };
        assert_eq!(
            ltc_invalidate_method(&mut stuck, flags, 2),
            Err(ExecError::Timeout)
        );
        assert_eq!(stuck.read_count, 10_000);
        assert_eq!(stuck.events, vec![IoEvent::Write(0x17_e914, 0x7000_0301)]);

        assert!(kepler_ltc::ltc_poll_timed_out(NV_ERR_TIMEOUT));
        assert!(kepler_ltc::poll_bits_clear(0, 1));
        assert!(!kepler_ltc::poll_bits_clear(1, 1));
    }

    #[test]
    fn clear_mode_method_loops_polls_and_skips_inner_after_timeout() {
        // Mode 0 -> write 1 to 0x17e8c8, poll mask 1 at 0x1410c8 + c*0x2000 + s*0x400.
        let mut ok_io = MockIo::default();
        assert_eq!(ltc_clear_mode_method(&mut ok_io, 0, 1, 2), Ok(0));
        assert_eq!(
            ok_io.events,
            vec![
                IoEvent::Write(0x17_e8c8, 1),
                IoEvent::Read(0x14_10c8, 0),
                IoEvent::Read(0x14_14c8, 0),
            ]
        );

        // Invalid mode 2 -> INVALID_ARGUMENT (0x1f) and zero MMIO (470 parity).
        let mut bad = MockIo::default();
        assert_eq!(
            ltc_clear_mode_method(&mut bad, 2, 1, 1),
            Err(ExecError::Register(NvStatus::INVALID_ARGUMENT))
        );
        assert_eq!(NvStatus::INVALID_ARGUMENT.0, 0x1f);
        assert!(bad.events.is_empty());

        // lts_count == 0: the mode write still happens once and no polls run.
        let mut empty = MockIo::default();
        assert_eq!(ltc_clear_mode_method(&mut empty, 1, 3, 0), Ok(0));
        assert_eq!(empty.events, vec![IoEvent::Write(0x17_e8c8, 2)]);

        // Mode 1 (mask 2), ltc_count=2, lts_count=2:
        // c=0,s=0 times out (10_000 busy reads of 2) -> inner s loop breaks
        // (skipping c=0,s=1 at 0x1414c8); outer advances to c=1 at 0x1430c8
        // and 0x1434c8 which succeed and overwrite last_status with 0.
        let mut script = vec![2u32; 10_000];
        script.extend_from_slice(&[0, 0]);
        let mut timeout_io = MockIo::with_reads(&script);
        timeout_io.record_reads = false;
        assert_eq!(ltc_clear_mode_method(&mut timeout_io, 1, 2, 2), Ok(0));
        assert_eq!(timeout_io.events, vec![IoEvent::Write(0x17_e8c8, 2)]);
        assert_eq!(timeout_io.read_count, 10_002);
        assert_eq!(timeout_io.cursor, 10_002);
    }
}
