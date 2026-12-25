//! Kepler GK10x LTC color-block (CBC) and ZBC clear, LTC invalidate, and LTS
//! clear-wait value encoders: pure value encoders.
//!
//! Maxwell LTC uses different registers (`0x17e26c`/`0x17e270`/`0x17e274` for CBC and
//! `0x17e338`/`0x17e33c..`/`0x17e34c` for ZBC in nouveau `gm107.c`), so the Maxwell
//! sequence cannot be reused here. These encoders target the Kepler `0x17e8c8..`
//! and `0x17ea44..` registers only.
//!
//! Only builds values; nothing calls it yet, and no register access changed.
//!
//! `[A]` NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`):
//! the LTC HAL constructor `_nv002850rm` (`0x88b0a0`, called from `_nv003545rm`)
//! tail-calls installer `_nv003073rm` (`st_value = 0x884390`, 27916 B) on the HAL
//! table rooted through `[obj+0x1b8]`. For the chip group with
//! `([info+0x10] >> 5) == 0` and `(1 << [info+0x10]) & 0xfb8000 != 0` (the Kepler
//! group that uses the `0x17e8xx`/`0x17eaxx` LTC registers), `_nv003073rm` stores:
//! - `_nv030633rm` (`st_value = 0x34ac90`, 129 B) at table offset `+0x1058`
//!   (store at `0x88a22f`, relocation `R_X86_64_32S _nv030633rm`).
//! - `_nv031001rm` (`st_value = 0x3482c0`, 267 B) at `+0x1190` (store at
//!   `0x88a5c4`, relocation `R_X86_64_32S _nv031001rm`).
//! - `_nv031005rm` (`st_value = 0x3483d0`, 136 B) at `+0x1198` (store at
//!   `0x88a6a1`, relocation `R_X86_64_32S _nv031005rm`).
//!
//! In the superset group `& 0x1ffb8000` (which contains `0xfb8000`), slot `+0x11c8`
//! is `_nv030516rm` (`0x3493e0`, 6 B: `mov eax, 0x10; ret`, i.e. ZBC index limit 16,
//! stored at `0x88704b`); the other `+0x11c8` candidate `_nv030515rm` (`0x369bd0`)
//! returns `0x1f` (31). All three functions access BAR0 through `[obj+0x2910]`
//! with read helper `_nv035988rm` (`0x440ee0`) and write helper `_nv035993rm`
//! (`0x440cf0`, the same helper pair used for `_nv030945rm`).
//!
//! Key bodies from `objdump -dr -M intel`:
//! - `_nv030633rm`: `and edx, 0x1ffff` then write `0x17e8cc`; `and r8d, 0x1ffff`
//!   (`r8d = ecx` = limit) then write `0x17e8d0`; read `0x17e8c8`, `or eax, 0x4`,
//!   tail-jump write `0x17e8c8`. There is no comparison between `start` and `limit`.
//! - `_nv031001rm`: indirect call `[ [rsi+0x1b8] + 0x11c8 ]` (limit 16 on Kepler),
//!   unsigned `cmp r14d, eax; jae` (`r14d = edx` = index); `cmp r13b, 0x4; ja`
//!   (`r13b` = low 8 bits of `r8d` = count). Either failure calls `_nv032177rm`
//!   (`esi = 0x0f9b0000` or `0x0f9c0000`) and `_nv031507rm` and jumps back into the
//!   main path (`0x3482fd` / `0x34839e`). Main path reads `0x17ea44`, computes
//!   `(ctrl & 0xfffffff0) | (index & 0xf)`, writes `0x17ea44`, then loops
//!   `count & 0xff` times writing `colors[k]` to `0x17ea48 + 4*k`
//!   (`0x17ea48`, `0x17ea4c`, `0x17ea50`, `0x17ea54` for `count = 4`); `count == 0`
//!   skips only the color loop, after doing the `0x17ea44` RMW.
//! - `_nv031005rm`: `cmp edx, 0xf; ja` -> `_nv032177rm` (`esi = 0x0fb40000`) and
//!   `_nv031507rm`, then `jmp 0x3483e3` back into the main path. Main path RMWs
//!   `0x17ea44 = (ctrl & !0xf) | (index & 0xf)` and writes `0x17ea58 = depth`
//!   (`r13d = ecx`).
//!
//! `[S]` nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/ltc/`:
//! - `gk104.c` (`gk104_ltc`): `.cbc_clear = gf100_ltc_cbc_clear`, `.zbc_color = 16`,
//!   `.zbc_depth = 16`, `.zbc_clear_color = gf100_ltc_zbc_clear_color`,
//!   `.zbc_clear_depth = gf100_ltc_zbc_clear_depth`.
//! - `gf100.c`: `gf100_ltc_cbc_clear` writes unmasked `start` to `0x17e8cc`,
//!   `limit` to `0x17e8d0`, then overwrites `0x17e8c8` with `4` (no RMW).
//!   470 instead truncates `start`/`limit` to `0x1ffff` and sets bit 2 via RMW on
//!   `0x17e8c8`. `gf100_ltc_zbc_clear_color` does `nvkm_mask(0x17ea44, 0xf, i)`
//!   and always writes 4 color words; `gf100_ltc_zbc_clear_depth` does
//!   `nvkm_mask(0x17ea44, 0xf, i)` and writes `0x17ea58` (same register behavior
//!   as 470's main path).
//! - `gm107.c`: Maxwell uses `0x17e270`/`0x17e274`/`0x17e26c` and
//!   `0x17e338`/`0x17e33c..0x17e348`/`0x17e34c`, which do not apply to Kepler.
//!
//! Deliberate differences from 470's out-of-range handling:
//! - 470 logs (`_nv032177rm`/`_nv031507rm`) and continues on out-of-range ZBC
//!   `index` (masked with `0xf`) or `count` (low byte `count & 0xff` loop count);
//!   these encoders return `None` for `index >= 16` or `count > 4` and never emit
//!   register writes for rejected inputs. Callers supply `colors` separately, so
//!   the `count & 0xff` overrun writes of 470 are never reproduced.
//! - `start`/`limit` beyond 17 bits are truncated with `0x1ffff` exactly like
//!   470 (not rejected), and `start > limit` is not refused (470 has no such check).
//!
//! Follow-up functions from the same `_nv003073rm` Kepler `0xfb8000` branch
//! (`[A]`, verified with `objdump -dr -M intel` symbol relocations; CRAFT native
//! `function_study` lifter stops at zero-displacement relocatable calls in this
//! `.o`, so branch/call edges below come from relocation-annotated disassembly):
//! - Slot `+0x0f60` = `_nv030705rm` (`st_value = 0x34a360`, 598 B; store at
//!   `0x88a581`, `R_X86_64_32S _nv030705rm` at `0x88a589`, reached from the
//!   `t10 == 0` path at `0x889326: je 88a570` then `0x88a579: test edx,0xfb8000`).
//!   - Runtime early-return guard (excluded from the pure encoders; a live caller
//!     owns it): after `_nv039880rm` timer setup (`0x34a388`), byte `[obj+0xad1]`
//!     != 0 (`0x34a38d`), qword `[obj+0xad0]` & `0xffff000000` != 0 (`0x34a39a`/
//!     `0x34a3a4`), byte `[obj+0xad5]` != 0 (`0x34a3b1`), or byte `[obj+0xafe]`
//!     != 0 (`0x34a3be`) jumps to `0x34a4f0` (`xor r12d,r12d`) and returns `0`
//!     with no MMIO.
//!   - `ltc_nr` = vtable `+0xcb8` callback result in `r15d` (`0x34a3d5`).
//!   - Control word `word` (`flags` in `edx`/`r12d`):
//!     `flags & 1` -> `and eax,1; cmp eax,1; sbb eax,eax; and eax,0x90000000;
//!     add eax,0x70000001` (`0x34a3e4..0x34a3f4`) gives `0x70000001` when set and
//!     `0x90000000 + 0x70000001 = 1` (32-bit wrap) when clear. Then conditional
//!     `or 0x10000000` (`flags & 4`, `cmovne` at `0x34a405`), `or 0x20000000`
//!     (`flags & 8`, `0x34a414`), `or 0x40000000` (`flags & 2`, `0x34a423`), and
//!     `or ah, 3` (`0x34a430`, i.e. `| 0x0300`). Bits >= 5 of `flags` are never
//!     read (`and r12d, 0x10` at `0x34a433` destroys higher bits for the branch).
//!   - `flags & 0x10 != 0` (`0x34a43d`): writes `0x17e914 = word` via
//!     `_nv035993rm` (`0x34a44f`) even when `ltc_nr == 0`; for `c` in `0..ltc_nr`
//!     polls `0x140914 + (c << 13)` (`shl r14d, 0xd` at `0x34a467`, base add at
//!     `0x34a46b`) with `test al, 1` (`0x34a4a8`) until bit 0 is 0. When all
//!     slices finish (or immediately when `ltc_nr == 0`), writes
//!     `0x17e910 = word` (`0x34a4cb` or `0x34a4e5`).
//!   - `flags & 0x10 == 0`: writes `0x17e910 = word` once (`0x34a518`) and skips
//!     `0x17e914`/`0x140914` completely.
//!   - Main poll loop polls `0x140910 + (c << 13)` (`0x34a534`) with
//!     `test al, 1` (`0x34a56c`) for `c` in `0..ltc_nr` (`jb` at `0x34a57a`).
//!   - Timeout: on busy reads it calls `_nv039876rm` (`0x34a48e` / `0x34a552`)
//!     and yields via `_nv033319rm`; it compares the saved status against
//!     **exactly `0x65`** (`cmp r12d, 0x65` at `0x34a478` and `0x34a540`, `0x65` =
//!     `NV_ERR_TIMEOUT`), not against any nonzero status. On `0x65` in `Pre` it
//!     logs via `_nv032177rm` (`0x34a5ac`, `esi = 0x16900000`) and jumps to
//!     `0x34a4f3` returning `r12d` = `0x65` — so `Main` is **not** written or
//!     polled. On `0x65` in `Main` it logs (`0x34a594`, `esi = 0x16ba0000`) and
//!     jumps to `0x34a4f3` returning `0x65`, aborting remaining slices (neither
//!     skip-current-slice). Full success reaches `0x34a4f0` (`xor r12d,r12d`)
//!     and returns `0`. `_nv039876rm` (`0x446840`, 355 B) itself can return `0`,
//!     `0x65` (also on byte `[obj+0xafe] != 0`), or a non-`0x65` status from
//!     `_nv039842rm`; non-`0x65` nonzero statuses do not exit these loops.
//! - Slot `+0x1060` = `_nv031119rm` (`st_value = 0x34ad20`, 276 B; store at
//!   `0x88a28e`, `R_X86_64_32S _nv031119rm` at `0x88a296`, reached from
//!   `0x8893f9: test di, di; je 88a280` then `test esi, 0xfb8000` at `0x88a284`).
//!   - Calls vtable `+0x1008` (`0x34ad48`), reads LTS count from `[ctx+0x1464]`
//!     (`0x34ad4d` into `[rbp+4]`), gets LTC count from vtable `+0xcb8`
//!     (`0x34ad80` into `[rbp+0xc]`).
//!   - Double loop (`c` in `0..ltc_nr` at `[rbp+8]`, `s` in `0..lts_nr` in
//!     `r15d`): address `0x1410c8 + (c << 13) + s * 0x400` (`shl r12d, 0xd` at
//!     `0x34ada6`, `add r12d, 0x1410c8` at `0x34adaa`, `add r12d, 0x400` at
//!     `0x34adeb`, all 32-bit register ops that wrap on overflow).
//!   - Tests `al & 4` (`test al, 0x4` at `0x34ade3`); bit 2 == 0 advances `s`.
//!     When bit 2 is 1, calls `_nv039876rm` (`0x34adbf`); only `eax == 0x65`
//!     (`0x34adc4`) exits the inner poll, logging via `_nv032177rm` (`0x34ae2d`,
//!     `esi = 0x18821110`) and jumping to `0x34ade7` to advance to the next `s`.
//!     Other statuses increment the retry counter `ebx` (`0x34adc9`), yield
//!     `_nv033319rm` and re-read. Function returns `void` (`0x34ae04` epilogue).
//! - Slot `+0x1088` = `_nv029994rm` (`st_value = 0x34b670`, 347 B; store at
//!   `0x886a30`, `R_X86_64_32S _nv029994rm` at `0x886a38`, after `si = w10 >> 5`
//!   zero check at `0x886a0e..0x886a15` and `test edx, 0xfb8000` at `0x886a24`).
//!   - Calls vtable `+0xcb8` (`ltc_nr` at `0x34b694`) and `+0xcc8` (inner count at
//!     `0x34b6ae`) **before** checking `mode` in `edx`/`r13d` (no MMIO in either).
//!   - `mode == 0` (`0x34b6b9: je 34b7c0`): sets `r13d = 1`; `mode == 1`:
//!     `r13d = 2` (`0x34b6c9`); writes `r13d` to `0x17e8c8` via `_nv035993rm`
//!     (`0x34b6e8`). Other `mode` values log via `_nv032177rm`/`_nv031507rm`
//!     (`0x34b79c`/`0x34b7a1`), set `ecx = 0x1f` (`NV_ERR_INVALID_ARGUMENT`) at
//!     `0x34b7a6` and return at `0x34b7ab` **without any register write**.
//!   - Per `(c, s)` address `0x1410c8 + (c << 13) + (s * 0x400)` (`shl r9d, 0xd`
//!     at `0x34b70f`, `lea r14d, [r9+0x1410c8]` at `0x34b716`, `add r14d, 0x400`
//!     at `0x34b72c`), calls `_nv035989rm` (`0x34b746`) with `ecx = r13d` (mask
//!     `1` or `2`) and `r8d = 0` (expected). `_nv035989rm` (`0x440f70`, 196 B) in
//!     its default path polls `(read32(reg) & mask) == expected`
//!     (`and eax, r13d; cmp eax, r14d` at `0x440ff0`/`0x440ff3`), returning `0`
//!     on match or `0x65` on `_nv039876rm` timeout (`0x440fd9`); its alternate
//!     path (`[ [ [rbx+0x1f88] ] + 0x578 ] != 0`, `0x441010`) calls `_nv037778rm`
//!     with `r8d = 0x3e8` (1000 ms) and returns `0` unconditionally.
//!   - Exact return/loop behavior of `_nv029994rm`: `ecx` starts at `0`
//!     (`0x34b6f0`). After each `_nv035989rm` call `ecx = eax` (`0x34b74e`).
//!     Non-`0x65` results continue to `s + 1` (`jne 0x34b728`); **`0x65` logs via
//!     `_nv032177rm` (`0x34b764`, `esi = 0x1ab31000`) and falls through to the
//!     outer increment at `0x34b76c`**, skipping the rest of the inner loop for
//!     that `c` (it does not continue inner `s`). The function returns `ecx` in
//!     `eax` (`0x34b779`): the status of the **last executed inner poll** (or `0`
//!     if none ran after init, or a prior `0x65` preserved across empty inner
//!     loops until another poll overwrites `ecx`). It is not "first failure
//!     returns `0x65`" and not "always the final outer iteration's failure".
//!
//! `[S]` nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/ltc/` (Linux master):
//! - `gf100.c` `gf100_ltc_cbc_wait`: loops `ltc->ltc_nr` x `ltc->lts_nr` at
//!   `0x1410c8 + c*0x2000 + s*0x400` and waits up to 2000 ms for the **whole word**
//!   to be zero (`if (!nvkm_rd32(device, addr)) break;`). 470 `_nv031119rm` tests
//!   only bit 2 (`0x4`), and on timeout logs and advances to the next `(c, s)`
//!   with a `void` return, whereas nouveau's timeout breaks out of the inner
//!   loop. `gk104.c` `gk104_ltc` sets `.cbc_wait = gf100_ltc_cbc_wait`, `.cbc_clear
//!   = gf100_ltc_cbc_clear`, `.invalidate = gf100_ltc_invalidate` and `.flush =
//!   gf100_ltc_flush`, confirming GK104 uses these same LTS/CBC addresses.
//! - `gf100.c` `gf100_ltc_invalidate` writes `1` to **`0x70004`** and waits for
//!   `(val & 3) == 0` at `0x70004`; `gf100_ltc_flush` writes `1` to **`0x70010`**
//!   and waits for `(val & 3) == 0` at `0x70010`. 470 `_nv030705rm` uses a
//!   different register family: LTC-local `0x17e914`/`0x17e910` command writes
//!   and per-slice `0x140914`/`0x140910` polls for **bit 0** (`mask = 1`), not
//!   `0x70004`/`0x70010`.
//! - `0x17e8c8` command writes in `_nv029994rm` (`1` for mode 0, `2` for mode 1,
//!   polling with mask `1` or `2` at `0x1410c8...`) differ from `cbc_clear`'s
//!   `ctrl | 4` RMW and from nouveau's `0x17e8c8 = 4`.
//!
//! Pure-encoder boundary choices vs 470 (no MMIO, no logs, no yield):
//! - `_nv030705rm`'s GPU lifecycle early-return guard is left to the future
//!   runtime caller. Out-of-bounds `slice` (`slice >= slice_count`) and 32-bit
//!   address overflow return `None` (470 shifts/adds in 32-bit registers without
//!   overflow checks and relies on `ltc_nr`).
//! - `_nv031119rm` out-of-bounds `ltc_idx >= ltc_count`, `lts_idx >= lts_count`,
//!   or 32-bit address overflow return `None`; callers apply 470's timeout
//!   policy (log and advance to the next unit) using `ltc_poll_timed_out`.
//! - `_nv029994rm` `mode > 1` corresponds to `None` from `ltc_clear_*` (470 logs
//!   and returns `0x1f` = `NvStatus::INVALID_ARGUMENT` with zero MMIO).
//!
//! `[O]` No measured register words from these encoders; this code has not run
//! on hardware. Not covered: real-card GK104/GK106 invalidate/flush and CBC/ZBC
//! wait timings, post-clear VRAM contents, multi-slice concurrency, interrupt
//! and lock interactions, and runtime callers.
use crate::gpu::legacy_hal::{readable_u32, MmioOp};
use crate::mmu::kepler_tlb::NV_ERR_TIMEOUT;

pub const LTC_CBC_CTRL: u32 = 0x17_e8c8;
pub const LTC_CBC_START: u32 = 0x17_e8cc;
pub const LTC_CBC_LIMIT: u32 = 0x17_e8d0;
pub const LTC_CBC_RANGE_MASK: u32 = 0x1_ffff;
pub const LTC_CBC_CLEAR_BIT: u32 = 1 << 2;

pub const ZBC_INDEX_CTRL: u32 = 0x17_ea44;
pub const ZBC_COLOR_BASE: u32 = 0x17_ea48;
pub const ZBC_DEPTH: u32 = 0x17_ea58;
pub const ZBC_INDEX_MASK: u32 = 0xf;
/// ZBC entry count from 470 `+0x11c8` = `_nv030516rm` (16) and nouveau
/// `.zbc_color = 16` / `.zbc_depth = 16`.
pub const ZBC_INDEX_LIMIT: u32 = 16;
/// Maximum color words per 470 `zbc_clear_color` call (`cmp r13b, 4`).
pub const ZBC_COLOR_MAX_COUNT: u32 = 4;

/// LTS status window base shared by `_nv031119rm` and `_nv029994rm`
/// (`0x1410c8 + c*0x2000 + s*0x400`).
pub const LTS_STATUS_BASE: u32 = 0x14_10c8;
/// Per-LTC outer register window stride (`shl ..., 0xd`).
pub const LTC_SLICE_STRIDE: u32 = 0x2000;
/// Per-LTS inner register stride (`add ..., 0x400`).
pub const LTS_STRIDE: u32 = 0x400;

/// `_nv030705rm` main command register (`0x17e910`).
pub const LTC_INV_CTRL: u32 = 0x17_e910;
/// `_nv030705rm` extra pre-stage command register (`0x17e914`).
pub const LTC_INV_PRE_CTRL: u32 = 0x17_e914;
/// `_nv030705rm` main per-slice poll base (`0x140910`).
pub const LTC_INV_POLL_BASE: u32 = 0x14_0910;
/// `_nv030705rm` extra pre-stage per-slice poll base (`0x140914`).
pub const LTC_INV_PRE_POLL_BASE: u32 = 0x14_0914;
/// `_nv030705rm` `flags` bit 4: run the `0x17e914`/`0x140914` stage before Main.
pub const LTC_INV_TWO_STAGE_FLAG: u32 = 1 << 4;
/// `_nv030705rm` busy mask: bit 0 (`test al, 1`), cleared when complete.
pub const LTC_INV_BUSY_MASK: u32 = 1;

const fn write(reg: u32, val: u32) -> MmioOp {
    MmioOp::Write32 { reg, val }
}

/// `Poll32` with `expect = 0` (`MmioOp` matches `value & mask == expect`), the
/// exact poll condition for all three completion loops in this file.
const fn poll_zero(reg: u32, mask: u32) -> MmioOp {
    MmioOp::Poll32 {
        reg,
        mask,
        expect: 0,
    }
}

/// Shared pure predicate for `MmioOp::Poll32 { mask, expect: 0 }` on a supplied
/// register readback (`(value & mask) == 0`), so callers do not re-open-code
/// the mask test. Note `MmioOp` execution may also treat `0xffff_ffff` as bus
/// lost; stock's bit tests themselves do not check `readable_u32`.
pub const fn poll_bits_clear(value: u32, mask: u32) -> bool {
    value & mask == 0
}

/// Shared `status == 0x65` (`NV_ERR_TIMEOUT`) test used by all three loops.
/// Stock compares against `0x65` specifically rather than `status != 0`:
/// other nonzero statuses from `_nv039876rm` keep the loops polling.
pub const fn ltc_poll_timed_out(status: u32) -> bool {
    status == NV_ERR_TIMEOUT
}

/// Checked 32-bit register address `0x1410c8 + ltc_idx*0x2000 + lts_idx*0x400`.
/// Returns `None` for out-of-range indices or when a 32-bit shift/add would
/// wrap (470 uses wrapping 32-bit `shl`/`add` over runtime bounds instead).
const fn lts_status_addr(
    ltc_idx: u32,
    lts_idx: u32,
    ltc_count: u32,
    lts_count: u32,
) -> Option<u32> {
    if ltc_idx >= ltc_count || lts_idx >= lts_count {
        return None;
    }
    let c_off = match ltc_idx.checked_mul(LTC_SLICE_STRIDE) {
        Some(v) => v,
        None => return None,
    };
    let s_off = match lts_idx.checked_mul(LTS_STRIDE) {
        Some(v) => v,
        None => return None,
    };
    match c_off.checked_add(LTS_STATUS_BASE) {
        Some(base) => base.checked_add(s_off),
        None => None,
    }
}

/// Stages of `_nv030705rm` (HAL slot `+0xf60`). Execute `Pre` first and `Main`
/// second; `Pre` only runs when `flags & LTC_INV_TWO_STAGE_FLAG != 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtcInvalidateStage {
    /// Extra two-stage prefix (`0x17e914` write, `0x140914 + c*0x2000` polls).
    Pre,
    /// Main stage always present (`0x17e910` write, `0x140910 + c*0x2000` polls).
    Main,
}

impl LtcInvalidateStage {
    const fn ctrl_reg(self) -> u32 {
        match self {
            LtcInvalidateStage::Pre => LTC_INV_PRE_CTRL,
            LtcInvalidateStage::Main => LTC_INV_CTRL,
        }
    }

    const fn poll_base(self) -> u32 {
        match self {
            LtcInvalidateStage::Pre => LTC_INV_PRE_POLL_BASE,
            LtcInvalidateStage::Main => LTC_INV_POLL_BASE,
        }
    }

    const fn enabled(self, flags: u32) -> bool {
        match self {
            LtcInvalidateStage::Pre => flags & LTC_INV_TWO_STAGE_FLAG != 0,
            LtcInvalidateStage::Main => true,
        }
    }
}

/// `_nv030705rm` LTC invalidate/flush control word from `flags` (slot `+0xf60`).
///
/// - `flags & 1 != 0` -> `0x7000_0001` base; `flags & 1 == 0` -> `0x0000_0001`
///   (exact result of the `sbb`/`and 0x90000000`/`add 0x70000001` wrap).
/// - `flags & 4` sets bit 28 (`0x1000_0000`), `flags & 8` sets bit 29
///   (`0x2000_0000`), `flags & 2` sets bit 30 (`0x4000_0000`).
/// - Always ORs `0x0300` (`or ah, 3`).
///
/// Bits 5 and above of `flags` are ignored, matching 470.
pub const fn ltc_invalidate_word(flags: u32) -> u32 {
    let mut word = if flags & 1 != 0 { 0x7000_0001 } else { 1 };
    if flags & 4 != 0 {
        word |= 0x1000_0000;
    }
    if flags & 8 != 0 {
        word |= 0x2000_0000;
    }
    if flags & 2 != 0 {
        word |= 0x4000_0000;
    }
    word | 0x0300
}

/// Command `Write32` for one stage of `_nv030705rm`: writes `0x17e914` (`Pre`)
/// or `0x17e910` (`Main`) with [`ltc_invalidate_word`]. Returns `None` for
/// `Pre` when `flags & 0x10 == 0`.
///
/// Like 470, these control writes do not depend on `ltc_nr`: when `ltc_nr == 0`,
/// 470 still performs the enabled stage write(s) and skips only their polls.
/// On `0x65` timeout in `Pre` (`ltc_poll_timed_out`), 470 logs and returns
/// `0x65` without issuing the `Main` write.
pub const fn ltc_invalidate_write(flags: u32, stage: LtcInvalidateStage) -> Option<MmioOp> {
    if !stage.enabled(flags) {
        return None;
    }
    Some(write(stage.ctrl_reg(), ltc_invalidate_word(flags)))
}

/// Per-slice completion `Poll32` for `_nv030705rm`: `0x140914 + slice*0x2000`
/// (`Pre`) or `0x140910 + slice*0x2000` (`Main`), `mask = 1`, `expect = 0`.
///
/// Returns `None` when the stage is disabled (`Pre` without `flags & 0x10`),
/// `slice >= slice_count`, or the 32-bit address computation would overflow
/// (470 relies on the runtime `ltc_nr` bound and wraps 32-bit arithmetic).
/// On `0x65` timeout 470 aborts the whole function with `0x65` (remaining
/// slices of this stage, and `Main` after a `Pre` timeout, are not run).
pub const fn ltc_invalidate_poll(
    flags: u32,
    stage: LtcInvalidateStage,
    slice: u32,
    slice_count: u32,
) -> Option<MmioOp> {
    if !stage.enabled(flags) || slice >= slice_count {
        return None;
    }
    match slice.checked_mul(LTC_SLICE_STRIDE) {
        Some(off) => match off.checked_add(stage.poll_base()) {
            Some(reg) => Some(poll_zero(reg, LTC_INV_BUSY_MASK)),
            None => None,
        },
        None => None,
    }
}

/// `_nv031119rm` CBC wait per-unit poll (`+0x1060`): polls
/// `0x1410c8 + ltc_idx*0x2000 + lts_idx*0x400` for bit 2 (`LTC_CBC_CLEAR_BIT` =
/// `4`) to clear (`test al, 0x4`, `mask = 4`, `expect = 0`).
///
/// Returns `None` when `ltc_idx >= ltc_count`, `lts_idx >= lts_count`, or the
/// 32-bit address arithmetic overflows (470 wraps 32-bit addresses and loops
/// over runtime `ltc_nr` and `[ctx+0x1464]`). Timeout policy difference vs
/// nouveau: 470 logs on `ltc_poll_timed_out(status)` and skips to the next
/// `(c, s)` unit, and the function returns `void` (nouveau waits for the whole
/// word to be zero and breaks the inner loop on timeout).
pub const fn cbc_wait_poll(
    ltc_idx: u32,
    lts_idx: u32,
    ltc_count: u32,
    lts_count: u32,
) -> Option<MmioOp> {
    match lts_status_addr(ltc_idx, lts_idx, ltc_count, lts_count) {
        Some(reg) => Some(poll_zero(reg, LTC_CBC_CLEAR_BIT)),
        None => None,
    }
}

/// `_nv029994rm` mode word (`+0x1088`): `Some(1)` for `mode == 0`, `Some(2)` for
/// `mode == 1`, `None` otherwise. In 470 `r13d` holds this single value for
/// both the `0x17e8c8` write data (`r8d`) and the poll mask (`ecx`).
///
/// `None` corresponds to 470's unsigned `mode > 1` path (any `mode` other than
/// 0 or 1, including values with the top bit set), which logs via
/// `_nv032177rm`/`_nv031507rm` and returns `0x1f` (`NV_ERR_INVALID_ARGUMENT`,
/// `NvStatus::INVALID_ARGUMENT.0`) with **no** register writes.
pub const fn ltc_clear_mode_word(mode: u32) -> Option<u32> {
    match mode {
        0 => Some(1),
        1 => Some(2),
        _ => None,
    }
}

/// `_nv029994rm` command write to `LTC_CBC_CTRL` (`0x17e8c8`) of `1` (mode 0) or
/// `2` (mode 1); `None` (no write) for any other `mode`.
pub const fn ltc_clear_write(mode: u32) -> Option<MmioOp> {
    match ltc_clear_mode_word(mode) {
        Some(word) => Some(write(LTC_CBC_CTRL, word)),
        None => None,
    }
}

/// `_nv029994rm` per-unit masked poll via `_nv035989rm` (`expected = 0`):
/// `0x1410c8 + ltc_idx*0x2000 + lts_idx*0x400`, `mask = 1` (mode 0) or `2`
/// (mode 1), `expect = 0`.
///
/// Returns `None` when `mode` is not 0/1, indices are out of range
/// (`ltc_idx >= ltc_count` or `lts_idx >= lts_count`), or the address would
/// overflow u32. `ltc_clear_write` still returns `Some` for a valid mode even
/// when `ltc_count == 0` or `lts_count == 0` (470 writes `0x17e8c8` before its
/// loops), while `ltc_clear_poll` returns `None` when either count is zero
/// because no unit poll runs.
pub const fn ltc_clear_poll(
    mode: u32,
    ltc_idx: u32,
    lts_idx: u32,
    ltc_count: u32,
    lts_count: u32,
) -> Option<MmioOp> {
    let mask = match ltc_clear_mode_word(mode) {
        Some(word) => word,
        None => return None,
    };
    match lts_status_addr(ltc_idx, lts_idx, ltc_count, lts_count) {
        Some(reg) => Some(poll_zero(reg, mask)),
        None => None,
    }
}

/// Whether `_nv029994rm` continues the inner `s` loop after a `_nv035989rm`
/// return status (`true` -> `s + 1`, `false` -> advance outer `c`).
///
/// Only `poll_status == 0x65` (`ltc_poll_timed_out`) breaks the inner loop; in
/// 470 that branch logs `_nv032177rm` and falls through to `0x34b76c` (outer
/// `c` increment), **skipping the remaining inner `s` of the current `c`**.
/// The function's `ecx` accumulator is set to `poll_status` on every executed
/// inner poll and initialized to `0`, so its return value is the status of the
/// last executed inner poll (`0` if none ran, or a prior `0x65` carried across
/// outer iterations whose inner loops execute no polls).
pub const fn ltc_clear_inner_continues(poll_status: u32) -> bool {
    !ltc_poll_timed_out(poll_status)
}

/// Shared `0x17ea44` RMW value and input check for the two ZBC clear encoders.
/// `ctrl` is the caller-supplied readback of `ZBC_INDEX_CTRL`; unreadable BAR0
/// values (`0xffff_ffff` or `0xbad*` prefix, per `readable_u32`) or an index
/// outside `0..16` return `None`.
const fn zbc_index_word(ctrl: u32, index: u32) -> Option<u32> {
    if !readable_u32(ctrl) || index >= ZBC_INDEX_LIMIT {
        return None;
    }
    Some((ctrl & !ZBC_INDEX_MASK) | (index & ZBC_INDEX_MASK))
}

/// Kepler CBC clear start (`_nv030633rm` / vtable `+0x1058`): writes masked
/// `start` to `0x17e8cc`, masked `limit` to `0x17e8d0`, then writes `ctrl | 4`
/// to `0x17e8c8`. This pure encoder takes a supplied `ctrl` snapshot, which must
/// pass `readable_u32`. A live caller matching 470 must write start and limit
/// first, then read `0x17e8c8` and use only the last encoded write for the RMW.
/// `start`/`limit` are truncated to 17 bits and `start > limit`
/// is not rejected, matching 470. Differs from nouveau `gf100_ltc_cbc_clear`,
/// which writes unmasked `start`/`limit` and stores `4` without RMW.
pub const fn cbc_clear(ctrl: u32, start: u32, limit: u32) -> Option<[MmioOp; 3]> {
    if !readable_u32(ctrl) {
        return None;
    }
    Some([
        write(LTC_CBC_START, start & LTC_CBC_RANGE_MASK),
        write(LTC_CBC_LIMIT, limit & LTC_CBC_RANGE_MASK),
        write(LTC_CBC_CTRL, ctrl | LTC_CBC_CLEAR_BIT),
    ])
}

/// Kepler ZBC clear color (`_nv031001rm` / vtable `+0x1190`).
///
/// `ctrl` is the `0x17ea44` readback used for the RMW `(ctrl & !0xf) | index`.
/// `count` may be `0..=4` (`count == 0` performs only the `0x17ea44` RMW, as
/// 470 does). Returns `Some((ops, used))` with `used = 1 + count as usize`: only
/// `ops[..used]` is the sequence to execute (`ops[0]` writes `0x17ea44`, followed
/// by `colors[0..count]` written to `0x17ea48 + 4*k`); the remaining tail slots
/// are filler and must not be executed.
///
/// Returns `None` when `!readable_u32(ctrl)`, `index >= 16`, `count > 4`, or
/// `colors.len() < count as usize`. Unlike 470 (which logs and continues with a
/// masked index / `count & 0xff` loop count), invalid inputs produce no writes.
pub const fn zbc_clear_color(
    ctrl: u32,
    index: u32,
    count: u32,
    colors: &[u32],
) -> Option<([MmioOp; 5], usize)> {
    let word = match zbc_index_word(ctrl, index) {
        Some(word) => word,
        None => return None,
    };
    if count > ZBC_COLOR_MAX_COUNT {
        return None;
    }
    let n = count as usize;
    if colors.len() < n {
        return None;
    }
    let mut ops = [
        write(ZBC_INDEX_CTRL, word),
        write(ZBC_COLOR_BASE, 0),
        write(ZBC_COLOR_BASE + 4, 0),
        write(ZBC_COLOR_BASE + 8, 0),
        write(ZBC_COLOR_BASE + 12, 0),
    ];
    let mut k = 0;
    while k < n {
        ops[k + 1] = write(ZBC_COLOR_BASE + 4 * k as u32, colors[k]);
        k += 1;
    }
    Some((ops, n + 1))
}

/// Kepler ZBC clear depth (`_nv031005rm` / vtable `+0x1198`):
/// `0x17ea44 = (ctrl & !0xf) | index`, then `0x17ea58 = depth`.
/// Returns `None` for `!readable_u32(ctrl)` or `index >= 16` (where 470 logs via
/// `_nv032177rm`/`_nv031507rm` and continues with `index & 0xf`). `depth` is an
/// opaque data word and is not range-checked. Matches nouveau
/// `gf100_ltc_zbc_clear_depth` for valid `index`.
pub const fn zbc_clear_depth(ctrl: u32, index: u32, depth: u32) -> Option<[MmioOp; 2]> {
    let word = match zbc_index_word(ctrl, index) {
        Some(word) => word,
        None => return None,
    };
    Some([write(ZBC_INDEX_CTRL, word), write(ZBC_DEPTH, depth)])
}

#[cfg(test)]
mod tests {
    use super::*;

    const CTRL: u32 = 0x3c00_00a8;

    #[test]
    fn cbc_clear_masks_range_and_preserves_ctrl_bits() {
        assert_eq!(
            cbc_clear(CTRL, 0x12_3456, 0x0000_4321),
            Some([
                write(0x17_e8cc, 0x3456),
                write(0x17_e8d0, 0x04321),
                write(0x17_e8c8, CTRL | 4),
            ])
        );
        // Bit 2 already set stays set, and other ctrl bits are untouched.
        assert_eq!(
            cbc_clear(CTRL | 4, 0, 0x1_ffff),
            Some([
                write(0x17_e8cc, 0),
                write(0x17_e8d0, 0x1_ffff),
                write(0x17_e8c8, CTRL | 4),
            ])
        );
    }

    #[test]
    fn cbc_clear_truncates_17_bits_and_does_not_order_check() {
        // Nouveau gf100_ltc_cbc_clear would write these unmasked; 470 masks them.
        assert_eq!(
            cbc_clear(0, 0x2_0000, u32::MAX),
            Some([
                write(0x17_e8cc, 0),
                write(0x17_e8d0, 0x1_ffff),
                write(0x17_e8c8, 4),
            ])
        );
        // 470 has no start > limit comparison.
        assert_eq!(
            cbc_clear(0, 0x1_ffff, 1),
            Some([
                write(0x17_e8cc, 0x1_ffff),
                write(0x17_e8d0, 1),
                write(0x17_e8c8, 4),
            ])
        );
        assert_eq!(cbc_clear(u32::MAX, 0, 0), None);
        assert_eq!(cbc_clear(0xbadf_0000, 0, 0), None);
    }

    #[test]
    fn zbc_clear_color_writes_index_rmw_then_requested_colors() {
        let colors = [
            0x1111_1111,
            0x2222_2222,
            0x3333_3333,
            0x4444_4444,
            0x5555_5555,
        ];
        let (ops, used) = zbc_clear_color(0x1234_567b, 0xf, 4, &colors).unwrap();
        assert_eq!(used, 5);
        assert_eq!(
            &ops[..used],
            &[
                write(0x17_ea44, 0x1234_567f),
                write(0x17_ea48, 0x1111_1111),
                write(0x17_ea4c, 0x2222_2222),
                write(0x17_ea50, 0x3333_3333),
                write(0x17_ea54, 0x4444_4444),
            ]
        );
        // Only the requested count is written; extra slice elements are ignored.
        let (ops, used) = zbc_clear_color(0xffff_fff0, 5, 2, &colors).unwrap();
        assert_eq!(used, 3);
        assert_eq!(
            &ops[..used],
            &[
                write(0x17_ea44, 0xffff_fff5),
                write(0x17_ea48, 0x1111_1111),
                write(0x17_ea4c, 0x2222_2222),
            ]
        );
    }

    #[test]
    fn zbc_clear_color_zero_count_still_rmw_writes_index() {
        let (ops, used) = zbc_clear_color(0x1000_0003, 3, 0, &[]).unwrap();
        assert_eq!(used, 1);
        assert_eq!(&ops[..used], &[write(0x17_ea44, 0x1000_0003)]);
    }

    #[test]
    fn zbc_clear_color_rejects_out_of_range_or_bad_inputs() {
        let colors = [1, 2, 3, 4];
        assert_eq!(zbc_clear_color(CTRL, 16, 1, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0x20, 1, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0, 5, &colors), None);
        // 470's `count & 0xff` wrap is deliberately refused, not reproduced.
        assert_eq!(zbc_clear_color(CTRL, 0, 256, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0, 3, &colors[..2]), None);
        assert_eq!(zbc_clear_color(u32::MAX, 0, 1, &colors), None);
        assert_eq!(zbc_clear_color(0xbad0_0000, 0, 1, &colors), None);
    }

    #[test]
    fn zbc_clear_depth_matches_rmw_and_depth_write() {
        assert_eq!(
            zbc_clear_depth(0x1234_5678, 0, 0xdead_beef),
            Some([write(0x17_ea44, 0x1234_5670), write(0x17_ea58, 0xdead_beef)])
        );
        assert_eq!(
            zbc_clear_depth(0x1234_5678, 15, u32::MAX),
            Some([write(0x17_ea44, 0x1234_567f), write(0x17_ea58, u32::MAX)])
        );
        assert_eq!(zbc_clear_depth(CTRL, 16, 0), None);
        assert_eq!(zbc_clear_depth(CTRL, u32::MAX, 0), None);
        assert_eq!(zbc_clear_depth(u32::MAX, 1, 0), None);
        assert_eq!(zbc_clear_depth(0xbad0_1234, 1, 0), None);
    }

    #[test]
    fn encoders_are_const_evaluable() {
        const CBC: Option<[MmioOp; 3]> = cbc_clear(0, 1, 2);
        const DEPTH: Option<[MmioOp; 2]> = zbc_clear_depth(0, 1, 2);
        assert!(CBC.is_some());
        assert!(DEPTH.is_some());
    }

    fn poll(reg: u32, mask: u32) -> MmioOp {
        MmioOp::Poll32 {
            reg,
            mask,
            expect: 0,
        }
    }

    #[test]
    fn ltc_invalidate_word_matches_asm_sbb_formula() {
        // Literal sequence from _nv030705rm 0x34a3e4..0x34a433:
        // and eax,1; cmp eax,1; sbb eax,eax; and eax,0x90000000;
        // add eax,0x70000001 (wrapping); cmovne or bits 28/29/30; or ah, 3.
        let asm_word = |flags: u32| {
            let bit0 = flags & 1;
            let sbb = if bit0 < 1 { u32::MAX } else { 0 };
            let mut eax = (sbb & 0x9000_0000).wrapping_add(0x7000_0001);
            if flags & 4 != 0 {
                eax |= 0x1000_0000;
            }
            if flags & 8 != 0 {
                eax |= 0x2000_0000;
            }
            if flags & 2 != 0 {
                eax |= 0x4000_0000;
            }
            eax | 0x0300
        };
        for low in 0u32..32 {
            for flags in [low, low | 0x20, low | 0x8000_0000, low | 0xffff_ffe0] {
                assert_eq!(ltc_invalidate_word(flags), asm_word(flags));
            }
        }

        assert_eq!(ltc_invalidate_word(0), 0x0000_0301);
        assert_eq!(ltc_invalidate_word(1), 0x7000_0301);
        assert_eq!(ltc_invalidate_word(2), 0x4000_0301);
        assert_eq!(ltc_invalidate_word(4), 0x1000_0301);
        assert_eq!(ltc_invalidate_word(8), 0x2000_0301);
        // 0x7000_0001 already has bits 28..30 set, so flags bits 1..3 add nothing.
        assert_eq!(ltc_invalidate_word(0x0f), 0x7000_0301);
        assert_eq!(ltc_invalidate_word(0x1e), 0x7000_0301);
        // Bit 4 selects stages, not word bits; bits >= 5 are ignored.
        assert_eq!(ltc_invalidate_word(0x10), 0x0301);
        assert_eq!(ltc_invalidate_word(u32::MAX), ltc_invalidate_word(0x1f));
    }

    #[test]
    fn ltc_invalidate_stage_writes_and_polls_match_470() {
        let flags = LTC_INV_TWO_STAGE_FLAG | 1;
        let word = 0x7000_0301;
        assert_eq!(
            ltc_invalidate_write(flags, LtcInvalidateStage::Pre),
            Some(write(0x17_e914, word))
        );
        assert_eq!(
            ltc_invalidate_write(flags, LtcInvalidateStage::Main),
            Some(write(0x17_e910, word))
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Pre, 0, 3),
            Some(poll(0x14_0914, 1))
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Pre, 1, 3),
            Some(poll(0x14_2914, 1))
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Pre, 2, 3),
            Some(poll(0x14_4914, 1))
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Main, 0, 3),
            Some(poll(0x14_0910, 1))
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Main, 2, 3),
            Some(poll(0x14_4910, 1))
        );

        // flags & 0x10 == 0 skips Pre entirely and only writes/polls Main.
        let single = 0x0f;
        assert_eq!(ltc_invalidate_write(single, LtcInvalidateStage::Pre), None);
        assert_eq!(
            ltc_invalidate_poll(single, LtcInvalidateStage::Pre, 0, 4),
            None
        );
        assert_eq!(
            ltc_invalidate_write(single, LtcInvalidateStage::Main),
            Some(write(0x17_e910, 0x7000_0301))
        );

        // ltc_nr == 0 still performs stage control write(s), zero polls.
        assert!(ltc_invalidate_write(flags, LtcInvalidateStage::Pre).is_some());
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Pre, 0, 0),
            None
        );
        assert_eq!(
            ltc_invalidate_poll(flags, LtcInvalidateStage::Main, 3, 3),
            None
        );

        // 32-bit address wrap refused (0x7ff5f is the last fitting slice).
        assert_eq!(
            ltc_invalidate_poll(u32::MAX, LtcInvalidateStage::Pre, 0x7ff5f, u32::MAX),
            Some(poll(0xffff_e914, 1))
        );
        assert_eq!(
            ltc_invalidate_poll(u32::MAX, LtcInvalidateStage::Pre, 0x7ff60, u32::MAX),
            None
        );
        assert_eq!(
            ltc_invalidate_poll(0, LtcInvalidateStage::Main, u32::MAX, u32::MAX),
            None
        );
    }

    #[test]
    fn poll_bits_clear_and_timeout_status_are_exact() {
        assert!(poll_bits_clear(0, LTC_INV_BUSY_MASK));
        assert!(!poll_bits_clear(1, LTC_INV_BUSY_MASK));
        assert!(poll_bits_clear(2, LTC_INV_BUSY_MASK));
        // Only masked bits matter, not the whole word.
        assert!(poll_bits_clear(u32::MAX ^ 4, LTC_CBC_CLEAR_BIT));
        assert!(!poll_bits_clear(4, LTC_CBC_CLEAR_BIT));
        assert!(poll_bits_clear(0xffff_fffb, 4));

        // Stock compares against 0x65 specifically, not generic nonzero.
        assert!(ltc_poll_timed_out(NV_ERR_TIMEOUT));
        assert!(ltc_poll_timed_out(0x65));
        assert!(!ltc_poll_timed_out(0));
        assert!(!ltc_poll_timed_out(0x10));
        assert!(!ltc_poll_timed_out(0x0f));
    }

    #[test]
    fn cbc_wait_poll_tests_bit2_with_lts_strides_and_bounds() {
        assert_eq!(
            cbc_wait_poll(0, 0, 1, 1),
            Some(poll(0x14_10c8, LTC_CBC_CLEAR_BIT))
        );
        assert_eq!(
            cbc_wait_poll(1, 2, 2, 4),
            Some(poll(0x14_38c8, 4)) // 0x1410c8 + 0x2000 + 2*0x400
        );
        // Bit 2 clear completes even when other bits (e.g. bit 0) are set;
        // nouveau's gf100_ltc_cbc_wait instead requires the whole word == 0.
        assert!(poll_bits_clear(1, LTC_CBC_CLEAR_BIT));
        assert!(!poll_bits_clear(5, LTC_CBC_CLEAR_BIT));
        assert!(!poll_bits_clear(4, LTC_CBC_CLEAR_BIT));

        assert_eq!(cbc_wait_poll(1, 0, 1, 1), None);
        assert_eq!(cbc_wait_poll(0, 1, 1, 1), None);
        assert_eq!(cbc_wait_poll(0, 0, 0, 1), None);
        assert_eq!(cbc_wait_poll(0, 0, 1, 0), None);

        // 32-bit overflow guards: c<<13 and base + c*0x2000 + s*0x400.
        assert_eq!(cbc_wait_poll(0x80000, 0, u32::MAX, 1), None);
        assert_eq!(
            cbc_wait_poll(0, 0x3ffafb, 1, u32::MAX),
            Some(poll(0xffff_fcc8, 4))
        );
        assert_eq!(cbc_wait_poll(0, 0x3ffafc, 1, u32::MAX), None);
        assert_eq!(cbc_wait_poll(u32::MAX, 0, u32::MAX, 1), None);
    }

    #[test]
    fn ltc_clear_mode_command_and_masked_polls_match_470() {
        assert_eq!(ltc_clear_mode_word(0), Some(1));
        assert_eq!(ltc_clear_mode_word(1), Some(2));
        assert_eq!(ltc_clear_mode_word(2), None);
        assert_eq!(ltc_clear_mode_word(u32::MAX), None);

        assert_eq!(ltc_clear_write(0), Some(write(0x17_e8c8, 1)));
        assert_eq!(ltc_clear_write(1), Some(write(0x17_e8c8, 2)));
        assert_eq!(ltc_clear_write(2), None);
        assert_eq!(ltc_clear_write(0x8000_0000), None);

        assert_eq!(ltc_clear_poll(0, 0, 0, 1, 1), Some(poll(0x14_10c8, 1)));
        assert_eq!(ltc_clear_poll(1, 0, 0, 1, 1), Some(poll(0x14_10c8, 2)));
        assert_eq!(
            ltc_clear_poll(1, 1, 1, 2, 2),
            Some(poll(0x14_34c8, 2)) // 0x1410c8 + 0x2000 + 0x400
        );
        assert_eq!(
            ltc_clear_poll(0, 2, 3, 3, 4),
            Some(poll(0x14_5cc8, 1)) // 0x1410c8 + 2*0x2000 + 3*0x400
        );
        assert!(poll_bits_clear(0, 1));
        assert!(poll_bits_clear(2, 1)); // mask 1 ignores bit 1
        assert!(!poll_bits_clear(2, 2)); // mask 2 tests bit 1

        // Invalid mode refuses both command write and unit poll.
        assert_eq!(ltc_clear_poll(2, 0, 0, 4, 4), None);
        // Valid mode still writes 0x17e8c8 before seeing zero LTC/LTS counts.
        assert!(ltc_clear_write(1).is_some());
        assert_eq!(ltc_clear_poll(1, 0, 0, 0, 4), None);
        assert_eq!(ltc_clear_poll(1, 0, 0, 4, 0), None);
        assert_eq!(ltc_clear_poll(1, 0, 4, 4, 4), None);
        assert_eq!(ltc_clear_poll(1, 0, 0x3ffafc, 1, u32::MAX), None);
    }

    #[test]
    fn ltc_clear_timeout_breaks_inner_and_keeps_last_poll_status() {
        assert!(ltc_clear_inner_continues(0));
        assert!(ltc_clear_inner_continues(0x10)); // only 0x65 breaks inner loop
        assert!(!ltc_clear_inner_continues(NV_ERR_TIMEOUT));

        // Model 470's ecx accumulator (init 0) and inner break to outer c.
        let run = |units: &[&[u32]]| {
            let mut ecx = 0u32;
            for inner in units {
                for &status in *inner {
                    ecx = status; // mov ecx, eax at 0x34b74e
                    if !ltc_clear_inner_continues(status) {
                        break; // 0x34b769 -> 0x34b76c outer increment
                    }
                }
            }
            ecx
        };
        // Earlier timeout is overwritten by a later outer slice's polls.
        assert_eq!(run(&[&[0x65], &[0, 0]]), 0);
        // Trailing timeout is returned as 0x65.
        assert_eq!(run(&[&[0, 0], &[0x65, 0]]), 0x65);
        // Empty inner slices do not execute a poll, so a prior 0x65 survives.
        assert_eq!(run(&[&[0x65], &[], &[]]), 0x65);
        assert_eq!(run(&[]), 0);
    }

    #[test]
    fn invalidate_stage_helpers_are_const_evaluable() {
        const W: u32 = ltc_invalidate_word(1);
        const P: Option<MmioOp> = ltc_invalidate_poll(0x11, LtcInvalidateStage::Pre, 1, 2);
        const C: Option<MmioOp> = cbc_wait_poll(0, 0, 1, 1);
        assert_eq!(W, 0x7000_0301);
        assert!(P.is_some());
        assert!(C.is_some());
    }
}
