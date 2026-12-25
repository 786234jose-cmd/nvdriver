//! Kepler GK10x (MMU `Ver1`) pure offline PTE/PDE encoders, geometry, and decoders.
//!
//! Bit layout is `dev_mmu.h` (`NV_MMU_PDE_*` / `NV_MMU_PTE_*`); page tables are
//! two-level, 8-byte entries, 40-bit VA (`uvm_kepler_mmu.c:25-35`), not the
//! retracted one-level "Ver0" hypothesis. `depth` is 0 (PDE) or 1 (PTE);
//! `page_table_depth` returns the **leaf depth index** `1`, not a level count.
//!
//! `uvm_hal_mmu_mode_kepler(big_page_size)` (`uvm_kepler_mmu.c:353-360`) asserts
//! `big_page_size` in `{64 KiB, 128 KiB}` and returns `&kepler_64_mmu_mode_hal`
//! (`317-333`) iff `big_page_size == UVM_PAGE_SIZE_64K`, else (the `else` branch,
//! including non-64 KiB arguments after assertion failure) returns
//! `&kepler_128_mmu_mode_hal` (`335-351`). The 14 `uvm_mmu_mode_hal` operations
//! (`uvm_mmu.h:188-257`) and their Kepler bindings are:
//!  1. `NvU64 (*make_pte)(uvm_aperture_t, NvU64, uvm_prot_t, NvU64)` -> `make_pte_kepler` (both)
//!  2. `NvU64 (*make_sked_reflected_pte)(void)` -> `make_sked_reflected_pte_kepler` (both)
//!  3. `NvU64 (*make_sparse_pte)(void)` -> `make_sparse_pte_kepler_unsupported` (both)
//!  4. `NvU64 (*unmapped_pte)(NvU32 page_size)` -> `unmapped_pte_kepler` (both)
//!  5. `NvU64 (*poisoned_pte)(void)` -> `poisoned_pte_kepler` (both)
//!  6. `void (*make_pde)(void *, uvm_mmu_page_table_alloc_t **, NvU32 depth)` -> `make_pde_kepler` (both)
//!  7. `NvLength (*entry_size)(NvU32 depth)` -> `entry_size_kepler` (both)
//!  8. `NvU32 (*entries_per_index)(NvU32 depth)` -> `entries_per_index_kepler` (both)
//!  9. `NvLength (*entry_offset)(NvU32 depth, NvU32 page_size)` -> `entry_offset_kepler` (both)
//! 10. `NvU32 (*index_bits)(NvU32 depth, NvU32 page_size)` -> `index_bits_kepler_64` / `_128`
//! 11. `NvU32 (*num_va_bits)(void)` -> `num_va_bits_kepler` (both, 40)
//! 12. `NvLength (*allocation_size)(NvU32 depth, NvU32 page_size)` -> `allocation_size_kepler_64` / `_128`
//! 13. `NvU32 (*page_table_depth)(NvU32 page_size)` -> `page_table_depth_kepler` (both, leaf index 1)
//! 14. `NvU32 (*page_sizes)(void)` -> `page_sizes_kepler_64` (`0x11000`) / `page_sizes_kepler_128` (`0x21000`)
//!
//! `[A]` NVIDIA 470.256.02 `nv-kernel.o_binary` (SHA-256
//! `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run` SHA-256
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! `_nv030945rm` ELF `st_value = 0x34b100`, `st_size = 244` B (`.text` has
//! `sh_addr = 0`, `sh_offset = 0x40`, so file offset `0x34b140`). Craft Anything
//! MCP target `t_f1a669292097` cross-check:
//! - `native_function_address_show` -> `0x34b100`, evidence
//!   `ev_c584b5e1a050110d9a27c3dd2f127bfe788a1a37fe093f38e0486594ef9dc051`;
//! - `native_bytes_show` (`0x34b100`, length 244, `coverage.status = complete`)
//!   -> evidence `ev_ff3aa4d02357134dbff28d1dfada356774e53bc8842fc0504bb26a4c0a72de92`,
//!   verified byte-for-byte equal to the ELF bytes at `0x34b140` and to
//!   `LC_ALL=C objdump -dr -M intel --start-address=0x34b100 --stop-address=0x34b1f4`.
//!
//! Small-window objdump with `.rela.text` `R_X86_64_PC32` relocations resolved
//! (`_nv035988rm` BAR0 read, `_nv035993rm` BAR0 write; builtin lifter pseudocode
//! was not used as authority because unlinked `e8 00 00 00 00` calls truncate
//! its CFG and `native_xrefs_list` does not resolve ELF relocations):
//! - `bytes == 0x10000` (`0x34b1a0`): `NV_PFB_PRI_MMU_CTRL` (`0x100c80`) `|= 1`
//!   (write at `0x34b1d0`), then `LTC_BIG_PAGE_CTRL` (`0x17e8c0`) `&= ~2` (write via
//!   `0x34b1ef` jump to `0x34b174`).
//! - `bytes == 0x20000` (`0x34b115`): `0x100c80 &= ~1` (write at `0x34b145`), then
//!   `0x17e8c0 |= 2` (write at `0x34b174`).
//!
//! Both branches write MMU first then LTC and match `mmu::kepler_big_page::set_size`
//! bit sequences unchanged. `kepler_pte` itself needs no `_nv*rm` PTE encoder:
//! 470 UVM encoders are in `nvidia-uvm` (`uvm_kepler_mmu.c`).
//!
//! `[S]` 470 UVM `nvidia-uvm/uvm_kepler_mmu.c` (SHA-256
//! `a16a267691114ed45a6e96e39481d54abca6d9f0f548c1e662263711bc27e700`), line ranges:
//! `entries_per_index_kepler` 47-53, `entry_offset_kepler` 55-61,
//! `big_half_pde_kepler` 63-84, `small_half_pde_kepler` 86-107,
//! `make_pde_kepler` 109-117, `entry_size_kepler` 119-123,
//! `index_bits_kepler_64` 125-141, `index_bits_kepler_128` 143-159,
//! `num_va_bits_kepler` 161-164, `allocation_size_kepler_64/128` 166-174,
//! `page_table_depth_kepler` 176-179, `page_sizes_kepler_128` 181-184,
//! `page_sizes_kepler_64` 186-189, `unmapped_pte_kepler` 191-204,
//! `make_pte_kepler` 206-280, `make_sked_reflected_pte_kepler` 282-290,
//! `poisoned_pte_kepler` 292-308, `make_sparse_pte_kepler_unsupported` 311-315,
//! `uvm_hal_mmu_mode_kepler` 353-360. Field macros: `hwref/kepler/gk104/dev_mmu.h`
//! (SHA-256 `6e2a52b9e5c8f9e918961c68f41039a7d2482ec5f8f668863e4182fd32fdbe78`).
//! Field-width/assert rules come from `uvm_push_macros.h:48-53` (`HWVALUE64`:
//! `DRF_NUM64` masks to the field and `UVM_ASSERT_MSG` fires if `_v` exceeds the
//! mask; `address` is shifted right by 12 first so low 12 bits are never checked
//! for alignment), `uvm_mmu.h:173-186` (`UVM_MMU_PTE_FLAGS_MASK = 3`), and
//! `uvm_hal_types.h` (`UVM_APERTURE_PEER_0..7 = 0..7`, `PEER_MAX = 8`, `SYS = 9`,
//! `VID = 10`; `UVM_APERTURE_PEER_ID` asserts `aperture < PEER_MAX`).
//!
//! Oracle: `tools/generate_kepler_mmu_v1_oracle.py` extracts the 470 C functions
//! and `kepler_64/128_mmu_mode_hal` tables unmodified, compiles them with local
//! `gcc -std=gnu11 -O2` against real `dev_mmu.h` and a non-aborting `UVM_ASSERT*`
//! counter shim, and executes them in a temp directory to produce
//! `kepler_mmu_v1_vectors.rs` (compiled-C output, never hand-filled).
//! Convention: `assert_ok == 1` (zero 470 assertions fired) corresponds to Rust
//! `Some(c_bits)`; `assert_ok == 0` (470 contract assertion fired, including
//! `make_sparse_pte_kepler_unsupported` whose release fallback is poisoned PTE)
//! corresponds to `None` for `Option` APIs. Pure value decoding `decode_*` keeps
//! its stricter structural value contract (re-encode equality).
//!
//! `[O]` Not executed on Kepler or any GPU hardware in this package (the NVS 510
//! words below are pre-existing historical `[O]` notes from #2728). Tests only
//! read the committed vectors and never read local 470 source trees. Nothing
//! here has a runtime caller, touches a register or page table, enables Kepler
//! first open, or lifts `-EOPNOTSUPP`.

use crate::mmu::{Aperture, Protection};

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_128K: u64 = 1 << 17;
pub const NUM_VA_BITS: u32 = 40;
pub const ENTRY_SIZE: u64 = 8;
pub const PDE_DEPTH: u32 = 0;
/// `UVM_PAGE_SIZE_AGNOSTIC` (`uvm_mmu.h:36`): valid for depth 0 `index_bits`.
pub const UVM_PAGE_SIZE_AGNOSTIC: u64 = 0;
/// `MMU_BIG` / `MMU_SMALL` (`uvm_kepler_mmu.c:44-45`) for `entry_offset`.
pub const MMU_BIG: u64 = 0;
pub const MMU_SMALL: u64 = 1;

/// `NV_MMU_PDE_*`: one 64-bit entry with the BIG half in bits 31:0 and the
/// SMALL half in bits 63:32. `PDE_SIZE` is bits 3:2 (`FULL` = 0).
pub const PDE_APERTURE_BIG_INVALID: u64 = 0;
pub const PDE_APERTURE_BIG_VIDEO: u64 = 1;
pub const PDE_APERTURE_BIG_SYS_COHERENT: u64 = 2;
pub const PDE_APERTURE_SMALL_INVALID: u64 = 0 << 32;
pub const PDE_APERTURE_SMALL_VIDEO: u64 = 1 << 32;
pub const PDE_APERTURE_SMALL_SYS_COHERENT: u64 = 2 << 32;
pub const PDE_VOL_SMALL: u64 = 1 << 34;
pub const PDE_VOL_BIG: u64 = 1 << 35;

/// `NV_MMU_PTE_*`.
pub const PTE_VALID: u64 = 1 << 0;
pub const PTE_PRIVILEGE: u64 = 1 << 1;
pub const PTE_READ_ONLY: u64 = 1 << 2;
pub const PTE_ENCRYPTED: u64 = 1 << 3;
pub const PTE_VOL: u64 = 1 << 32;
pub const PTE_APERTURE_SHIFT: u32 = 33;
pub const PTE_APERTURE_VIDEO: u64 = 0 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_PEER: u64 = 1 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_SYS_COHERENT: u64 = 2 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_SYS_NON_COHERENT: u64 = 3 << PTE_APERTURE_SHIFT;
pub const PTE_LOCK: u64 = 1 << 35;
pub const PTE_KIND_SHIFT: u32 = 36;
pub const PTE_KIND_PITCH: u64 = 0;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;
pub const PTE_COMPTAGLINE_SHIFT: u32 = 44;
pub const PTE_READ_DISABLE: u64 = 1 << 62;
pub const PTE_WRITE_DISABLE: u64 = 1 << 63;

/// `NV_MMU_PDE_ADDRESS_SHIFT` and `NV_MMU_PTE_ADDRESS_SHIFT`: physical addresses
/// are shifted right by 12 before being placed in the entry. SYS has 28 frame
/// bits (bits 31:4, 40-bit physical); VID and PEER have 25 (bits 28:4, 37-bit
/// vidmem) plus the 3-bit peer ID in bits 31:29.
pub const ADDRESS_SHIFT: u32 = 12;
/// Bit offset of the low half's `ADDRESS_*` field (bits 31:4, frame << 4).
pub const ADDRESS_FIELD_SHIFT: u32 = 4;
/// Bit offset of the SMALL half's `ADDRESS_*` field (bits 63:36).
pub const SMALL_ADDRESS_FIELD_SHIFT: u32 = 36;
pub const SYS_FRAME_BITS: u32 = 28;
pub const VID_FRAME_BITS: u32 = 25;
pub const PTE_PEER_ID_SHIFT: u32 = 29;

/// `UVM_MMU_PTE_FLAGS_*`: `ACCESS_COUNTERS_DISABLED` is accepted by the 470
/// assertion (`MASK = (1 << 2) - 1`) but ignored by `make_pte_kepler`.
pub const PTE_FLAGS_CACHED: u8 = 1 << 0;
pub const PTE_FLAGS_ACCESS_COUNTERS_DISABLED: u8 = 1 << 1;
pub const PTE_FLAGS_MASK: u8 = (1 << 2) - 1;

/// Physical address used by `poisoned_pte_kepler`: 37-bit and page-aligned.
pub const POISON_PHYS: u64 = 0x001b_ad00_0000;

const SYS_FRAME_MASK: u64 = (1 << SYS_FRAME_BITS) - 1;
const VID_FRAME_MASK: u64 = (1 << VID_FRAME_BITS) - 1;

/// Frame number (`phys >> 12`) for SYS/VID/PEER apertures, or `None` for
/// `SystemNonCoherent` and frames exceeding 28 SYS / 25 VID bits (`HWVALUE64`
/// `UVM_ASSERT_MSG` width check). Low 12 address bits are NOT checked because
/// 470 shifts `address >>= 12` before `HWVALUE64` (drops them, no assert).
const fn frame(aperture: Aperture, phys: u64) -> Option<u64> {
    let bits = match aperture {
        Aperture::SystemCoherent => SYS_FRAME_BITS,
        Aperture::Video | Aperture::Peer(_) => VID_FRAME_BITS,
        Aperture::SystemNonCoherent => return None,
    };
    let frame = phys >> ADDRESS_SHIFT;
    if frame >> bits != 0 {
        return None;
    }
    Some(frame)
}

/// `unmapped_pte_kepler` (`uvm_kepler_mmu.c:191-204`). 4 KiB returns `0`; every
/// non-4 KiB `page_size` returns `PRIVILEGE` (`VOL = 0`) with no page-size assert
/// — 470 has no invalid `page_size` rejection here. (470 vs 580 formula: both
/// use the exact same `if page_size == 4K { 0 } else { PRIVILEGE }` body, so this
/// delegates to `uvm::mmu_v1::unmapped_pte`.)
pub const fn unmapped_pte(page_size: u64) -> Option<u64> {
    Some(crate::uvm::mmu_v1::unmapped_pte(page_size))
}

/// `index_bits_kepler_64` / `index_bits_kepler_128` (`uvm_kepler_mmu.c:125-159`):
/// `None` when 470 asserts (`depth >= 2`, or `page_size` outside `{4K, big}`
/// except depth 0 `UVM_PAGE_SIZE_AGNOSTIC` = 0); otherwise delegates to the
/// shared Maxwell `index_bits` formula (identical bit counts once valid).
pub const fn index_bits(depth: u32, page_size: u64, big_128k: bool) -> Option<u32> {
    let big_size = if big_128k { PAGE_128K } else { PAGE_64K };
    let valid_size = page_size == PAGE_4K
        || page_size == big_size
        || (depth == 0 && page_size == UVM_PAGE_SIZE_AGNOSTIC);
    if depth >= 2 || !valid_size {
        return None;
    }
    Some(crate::uvm::mmu_v1::index_bits(depth, page_size, big_128k))
}

/// `entries_per_index_kepler` (`uvm_kepler_mmu.c:47-53`): 2 at depth 0 (dual PDE
/// halves), 1 at depth 1; `None` when 470 `UVM_ASSERT(depth < 2)` fails.
pub const fn entries_per_index(depth: u32) -> Option<u32> {
    match depth {
        0 => Some(2),
        1 => Some(1),
        _ => None,
    }
}

/// `entry_offset_kepler` (`uvm_kepler_mmu.c:55-61`): `MMU_SMALL` (1) only for
/// `(depth == 0 && page_size == 4 KiB)`, else `MMU_BIG` (0); `None` for depth >= 2.
pub const fn entry_offset(depth: u32, page_size: u64) -> Option<u64> {
    if depth >= 2 {
        return None;
    }
    Some(if depth == 0 && page_size == PAGE_4K {
        MMU_SMALL
    } else {
        MMU_BIG
    })
}

/// `entry_size_kepler` (`uvm_kepler_mmu.c:119-123`): 8 bytes for depth 0/1.
pub const fn entry_size(depth: u32) -> Option<u64> {
    match depth {
        0 | 1 => Some(ENTRY_SIZE),
        _ => None,
    }
}

/// `allocation_size_kepler_64/128` (`uvm_kepler_mmu.c:166-174`):
/// `entry_size(depth) << index_bits(depth, page_size)`; `None` when either
/// helper's 470 assertion would fire.
pub const fn allocation_size(depth: u32, page_size: u64, big_128k: bool) -> Option<u64> {
    match (entry_size(depth), index_bits(depth, page_size, big_128k)) {
        (Some(size), Some(bits)) => Some(size << bits),
        _ => None,
    }
}

/// `page_table_depth_kepler` (`uvm_kepler_mmu.c:176-179`): ignores `page_size`
/// and returns the leaf page-table **depth index** `1` (depth 0 is PDE, depth 1
/// is PTE), not the number of page-table levels.
pub const fn page_table_depth(_page_size: u64) -> u32 {
    1
}

/// `page_sizes_kepler_64`: `UVM_PAGE_SIZE_64K | UVM_PAGE_SIZE_4K` (`0x11000`).
pub const fn page_sizes_64() -> u32 {
    (PAGE_64K as u32) | (PAGE_4K as u32)
}

/// `page_sizes_kepler_128`: `UVM_PAGE_SIZE_128K | UVM_PAGE_SIZE_4K` (`0x21000`).
pub const fn page_sizes_128() -> u32 {
    (PAGE_128K as u32) | (PAGE_4K as u32)
}

/// `make_pte_kepler` (`uvm_kepler_mmu.c:206-280`). `None` exactly when a 470
/// `UVM_ASSERT`/`UVM_ASSERT_MSG`/`HWVALUE64` assertion fires:
/// - `flags & !PTE_FLAGS_MASK != 0` (line 212); bit 1 (`ACCESS_COUNTERS_DISABLED`)
///   is allowed and ignored;
/// - `aperture` is `SystemNonCoherent` (unsupported aperture branch, line 257)
///   or `Peer(id)` with `id > 7` (`UVM_APERTURE_PEER_ID` `< PEER_MAX` assert);
/// - `phys >> 12` exceeds the 28-bit SYS or 25-bit VID/PEER `HWVALUE64` field.
///
/// Unaligned low 12 bits are dropped (`phys >> 12`), matching 470. `ReadWrite`
/// and `ReadWriteAtomic` are identical (`READ_ONLY`/`WRITE_DISABLE` both clear).
/// Bit packing delegates to the shared Ver1 `uvm::mmu_v1::assemble_pte` (the
/// formula is identical to 580 Maxwell for accepted inputs).
pub const fn make_pte(aperture: Aperture, phys: u64, prot: Protection, flags: u8) -> Option<u64> {
    if flags & !PTE_FLAGS_MASK != 0 {
        return None;
    }
    let read_only = matches!(prot, Protection::ReadOnly);
    let cached = flags & PTE_FLAGS_CACHED != 0;
    match aperture {
        Aperture::SystemCoherent => match frame(aperture, phys) {
            Some(f) => Some(crate::uvm::mmu_v1::assemble_pte(
                f,
                SYS_FRAME_MASK,
                PTE_APERTURE_SYS_COHERENT,
                read_only,
                cached,
            )),
            None => None,
        },
        Aperture::Video => match frame(aperture, phys) {
            Some(f) => Some(crate::uvm::mmu_v1::assemble_pte(
                f,
                VID_FRAME_MASK,
                PTE_APERTURE_VIDEO,
                read_only,
                cached,
            )),
            None => None,
        },
        Aperture::Peer(id) => {
            if id > 7 {
                return None;
            }
            match frame(aperture, phys) {
                Some(f) => Some(crate::uvm::mmu_v1::assemble_pte(
                    f,
                    VID_FRAME_MASK,
                    PTE_APERTURE_PEER | ((id as u64) << PTE_PEER_ID_SHIFT),
                    read_only,
                    cached,
                )),
                None => None,
            }
        }
        Aperture::SystemNonCoherent => None,
    }
}

/// `poisoned_pte_kepler` (`uvm_kepler_mmu.c:292-308`): VID `0x1bad000000`,
/// `ReadOnly`, uncached (`VOL = 1`), plus `PRIVILEGE`.
pub const fn poisoned_pte() -> Option<u64> {
    match make_pte(Aperture::Video, POISON_PHYS, Protection::ReadOnly, 0) {
        Some(pte) => Some(pte | PTE_PRIVILEGE),
        None => None,
    }
}

/// `make_sked_reflected_pte_kepler` (`uvm_kepler_mmu.c:282-290`): `VALID` |
/// `KIND = SMSKED_MESSAGE`; formula identical to Maxwell (delegated).
pub const fn make_sked_reflected_pte() -> u64 {
    crate::uvm::mmu_v1::make_sked_reflected_pte()
}

/// `make_sparse_pte_kepler_unsupported` (`uvm_kepler_mmu.c:311-315`): sparse
/// mappings are unsupported on pre-Pascal GPUs — the C body always executes
/// `UVM_ASSERT_MSG(0, ...)` (`assert_ok = 0` in the compiled oracle) and only
/// falls back to `poisoned_pte_kepler()` in release builds. `None` encodes that
/// assertion-level rejection.
pub const fn make_sparse_pte() -> Option<u64> {
    None
}

/// One half of `make_pde_kepler` via 470 `big_half_pde_kepler` /
/// `small_half_pde_kepler` (`uvm_kepler_mmu.c:63-107`): `None` on a half 470
/// asserts on (aperture other than SYS/VID, or frame exceeding the 28/25-bit
/// `HWVALUE64` field). Low 12 bits of `phys` are dropped. Present SYS/VID halves
/// share their bit formula with Maxwell (`uvm::mmu_v1::pde_half_bits`).
const fn pde_half(phys: u64, aperture: Aperture, small: bool) -> Option<u64> {
    if frame(aperture, phys).is_none() {
        return None;
    }
    match aperture {
        Aperture::SystemCoherent | Aperture::Video => Some(crate::uvm::mmu_v1::pde_half_bits(
            phys,
            matches!(aperture, Aperture::Video),
            small,
        )),
        // 470 big/small_half_pde_kepler default branch: UVM_ASSERT_MSG(0, ...).
        _ => None,
    }
}

/// `make_pde_kepler` (`uvm_kepler_mmu.c:109-117`): `depth` must be 0 (470
/// `UVM_ASSERT(depth == 0)`); `PDE_SIZE` is `FULL` (0). Either half may be
/// `None` (`NULL` `phys_allocs` slot), leaving aperture `INVALID` and `VOL` 0.
pub const fn make_pde(
    depth: u32,
    big: Option<(u64, Aperture)>,
    small: Option<(u64, Aperture)>,
) -> Option<u64> {
    if depth != PDE_DEPTH {
        return None;
    }
    let mut pde = 0u64;
    if let Some((phys, aperture)) = big {
        match pde_half(phys, aperture, false) {
            Some(bits) => pde |= bits,
            None => return None,
        }
    }
    if let Some((phys, aperture)) = small {
        match pde_half(phys, aperture, true) {
            Some(bits) => pde |= bits,
            None => return None,
        }
    }
    Some(pde)
}

/// A decoded Kepler PTE. `Mapped.privileged` is true for `poisoned_pte`;
/// `UnmappedBig` is the `PRIVILEGE`-marked invalid big-page entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pte {
    Unmapped4K,
    UnmappedBig,
    Reflected,
    Mapped {
        aperture: Aperture,
        phys: u64,
        protection: Protection,
        cached: bool,
        privileged: bool,
    },
}

/// A decoded Kepler PDE (BIG and SMALL halves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pde {
    pub big: Option<(u64, Aperture)>,
    pub small: Option<(u64, Aperture)>,
}

/// Decodes a PTE value, rejecting invalid apertures, non-`PITCH` kinds except
/// the reflected form, and any reserved or inconsistent field. `WRITE_DISABLE`
/// (bit 63, L1/GCC-only in UVM) is accepted independently of `READ_ONLY`
/// (bit 2), so hardware-only read-only entries decode too. Structural value
/// decoder: re-encodes with page-aligned `phys` and compares exact bits.
pub const fn decode_pte(bits: u64) -> Option<Pte> {
    if bits == 0 {
        return Some(Pte::Unmapped4K);
    }
    if bits == PTE_PRIVILEGE {
        return Some(Pte::UnmappedBig);
    }
    if bits == make_sked_reflected_pte() {
        return Some(Pte::Reflected);
    }
    if bits & PTE_VALID == 0 {
        return None;
    }

    let frame_bits = (bits >> ADDRESS_FIELD_SHIFT) & SYS_FRAME_MASK;
    let peer = ((bits >> PTE_PEER_ID_SHIFT) & 7) as u8;
    let aperture = match (bits >> PTE_APERTURE_SHIFT) & 3 {
        0 => Aperture::Video,
        1 => Aperture::Peer(peer),
        2 => Aperture::SystemCoherent,
        _ => return None,
    };
    let frame_mask = match aperture {
        Aperture::SystemCoherent => SYS_FRAME_MASK,
        _ => VID_FRAME_MASK,
    };
    let phys = (frame_bits & frame_mask) << ADDRESS_SHIFT;
    let protection = if bits & PTE_READ_ONLY != 0 {
        Protection::ReadOnly
    } else {
        Protection::ReadWrite
    };
    let cached = bits & PTE_VOL == 0;
    let privileged = bits & PTE_PRIVILEGE != 0;
    let flags = if cached { PTE_FLAGS_CACHED } else { 0 };

    // Re-encode to check every remaining field (ENCRYPTED, LOCK, KIND,
    // COMPTAGLINE, READ_DISABLE, peer bits on VID, address width).
    match make_pte(aperture, phys, protection, flags) {
        Some(expected)
            if (expected | if privileged { PTE_PRIVILEGE } else { 0 }) & !PTE_WRITE_DISABLE
                == bits & !PTE_WRITE_DISABLE =>
        {
            Some(Pte::Mapped {
                aperture,
                phys,
                protection,
                cached,
                privileged,
            })
        }
        _ => None,
    }
}

const fn pde_half_fields(
    bits: u64,
    aperture_bits: u64,
    field_shift: u32,
) -> Option<(u64, Aperture)> {
    match aperture_bits {
        1 => Some((
            ((bits >> field_shift) & VID_FRAME_MASK) << ADDRESS_SHIFT,
            Aperture::Video,
        )),
        2 => Some((
            ((bits >> field_shift) & SYS_FRAME_MASK) << ADDRESS_SHIFT,
            Aperture::SystemCoherent,
        )),
        _ => None,
    }
}

/// Decodes one 64-bit PDE value. Re-encoding through `make_pde` checks `SIZE`,
/// `VOL` and every reserved bit. Pure value decoding, no hardware access.
pub const fn decode_pde(bits: u64) -> Option<Pde> {
    let big = pde_half_fields(bits, bits & 3, ADDRESS_FIELD_SHIFT);
    let small = pde_half_fields(bits, (bits >> 32) & 3, SMALL_ADDRESS_FIELD_SHIFT);
    match make_pde(PDE_DEPTH, big, small) {
        Some(expected) if expected == bits => Some(Pde { big, small }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod vectors {
        include!("kepler_mmu_v1_vectors.rs");
    }

    fn rust_ap(code: u32) -> Aperture {
        match code {
            0 => Aperture::Video,
            1 => Aperture::SystemCoherent,
            2 => Aperture::SystemNonCoherent,
            3..=10 => Aperture::Peer((code - 3) as u8),
            11 => Aperture::Peer(8),
            _ => panic!("unexpected aperture code {code}"),
        }
    }

    fn rust_prot(code: u32) -> Protection {
        match code {
            0 => Protection::ReadOnly,
            1 => Protection::ReadWrite,
            2 => Protection::ReadWriteAtomic,
            _ => panic!("unexpected prot code {code}"),
        }
    }

    fn pde_half_input(code: u32, phys: u64) -> Option<(u64, Aperture)> {
        if code == u32::MAX {
            None
        } else {
            Some((phys, rust_ap(code)))
        }
    }

    fn expect_option(assert_ok: u32, value: u64) -> Option<u64> {
        if assert_ok != 0 {
            Some(value)
        } else {
            None
        }
    }

    #[test]
    fn oracle_vectors_make_pte_match_compiled_470_c() {
        assert!(!vectors::PTE_VECTORS.is_empty());
        for &(ap, phys, prot, flags, assert_ok, c_pte) in vectors::PTE_VECTORS {
            let got = make_pte(rust_ap(ap), phys, rust_prot(prot), flags as u8);
            assert_eq!(
                got,
                expect_option(assert_ok, c_pte),
                "PTE ap={ap} phys={phys:#x} prot={prot} flags={flags:#x}"
            );
        }
        // Extra u8 peer ids beyond the vector codes are rejected by the same id > 7 rule.
        assert_eq!(
            make_pte(Aperture::Peer(9), 0x1000, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(Aperture::Peer(255), 0x1000, Protection::ReadWrite, 0),
            None
        );
    }

    #[test]
    fn oracle_vectors_make_pde_and_halves_match_compiled_470_c() {
        assert!(!vectors::PDE_VECTORS.is_empty());
        assert!(!vectors::PDE_HALF_VECTORS.is_empty());
        for &(depth, big_ap, big_phys, small_ap, small_phys, assert_ok, c_pde) in
            vectors::PDE_VECTORS
        {
            let got = make_pde(
                depth,
                pde_half_input(big_ap, big_phys),
                pde_half_input(small_ap, small_phys),
            );
            assert_eq!(
                got,
                expect_option(assert_ok, c_pde),
                "PDE depth={depth} big=({big_ap},{big_phys:#x}) small=({small_ap},{small_phys:#x})"
            );
        }
        for &(is_small, ap, phys, assert_ok, c_half) in vectors::PDE_HALF_VECTORS {
            let small = is_small != 0;
            if ap == u32::MAX {
                // NULL phys_alloc returns 0 with no assertion in 470.
                assert_eq!(assert_ok, 1);
                assert_eq!(c_half, 0);
            } else {
                let got = pde_half(phys, rust_ap(ap), small);
                assert_eq!(
                    got,
                    expect_option(assert_ok, c_half),
                    "pde_half small={small} ap={ap} phys={phys:#x}"
                );
            }
        }
    }

    #[test]
    fn oracle_vectors_unmapped_and_fixed_ptes_match_compiled_470_c() {
        assert!(!vectors::UNMAPPED_PTE_VECTORS.is_empty());
        for &(page_size, assert_ok, c_pte) in vectors::UNMAPPED_PTE_VECTORS {
            assert_eq!(
                unmapped_pte(page_size),
                expect_option(assert_ok, c_pte),
                "unmapped_pte({page_size:#x})"
            );
        }
        // Non-u32 page sizes are still non-4K to the Rust formula.
        assert_eq!(unmapped_pte(1 << 40), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(u64::MAX), Some(PTE_PRIVILEGE));

        assert_eq!(vectors::POISONED_PTE_C.0, 1);
        assert_eq!(poisoned_pte(), Some(vectors::POISONED_PTE_C.1));
        assert_eq!(make_sked_reflected_pte(), vectors::SKED_REFLECTED_PTE_C);
        assert_eq!(vectors::SPARSE_PTE_C.0, 0, "sparse must fail 470 assertion");
        assert_eq!(make_sparse_pte(), None);
        // Recorded release-build C fallback after the sparse assert is poisoned PTE.
        assert_eq!(vectors::SPARSE_PTE_C.1, vectors::POISONED_PTE_C.1);
    }

    #[test]
    fn oracle_vectors_geometry_and_hal_slots_match_compiled_470_c() {
        assert_eq!(vectors::NUM_VA_BITS_C, NUM_VA_BITS);
        assert_eq!(vectors::PAGE_SIZES_64_C, page_sizes_64());
        assert_eq!(vectors::PAGE_SIZES_128_C, page_sizes_128());
        assert_eq!(page_sizes_64(), 0x1_1000);
        assert_eq!(page_sizes_128(), 0x2_1000);

        // 470 uvm_hal_mmu_mode_kepler: returns kepler_64 table iff arg == 64K,
        // otherwise kepler_128 table (the `else` branch).
        for &(mode_arg, depth, page_size, assert_ok, c_bits) in vectors::INDEX_BITS_VECTORS {
            let big_128k = mode_arg as u64 != PAGE_64K;
            assert_eq!(
                index_bits(depth, page_size as u64, big_128k),
                expect_option(assert_ok, c_bits as u64).map(|v| v as u32),
                "index_bits mode={mode_arg:#x} depth={depth} ps={page_size:#x}"
            );
        }
        for &(mode_arg, depth, assert_ok, c_val) in vectors::ENTRIES_PER_INDEX_VECTORS {
            assert_eq!(
                entries_per_index(depth),
                expect_option(assert_ok, c_val as u64).map(|v| v as u32),
                "entries_per_index mode={mode_arg:#x} depth={depth}"
            );
        }
        for &(mode_arg, depth, page_size, assert_ok, c_val) in vectors::ENTRY_OFFSET_VECTORS {
            assert_eq!(
                entry_offset(depth, page_size as u64),
                expect_option(assert_ok, c_val),
                "entry_offset mode={mode_arg:#x} depth={depth} ps={page_size:#x}"
            );
        }
        for &(mode_arg, depth, assert_ok, c_val) in vectors::ENTRY_SIZE_VECTORS {
            assert_eq!(
                entry_size(depth),
                expect_option(assert_ok, c_val),
                "entry_size mode={mode_arg:#x} depth={depth}"
            );
        }
        for &(mode_arg, depth, page_size, assert_ok, c_val) in vectors::ALLOCATION_SIZE_VECTORS {
            let big_128k = mode_arg as u64 != PAGE_64K;
            assert_eq!(
                allocation_size(depth, page_size as u64, big_128k),
                expect_option(assert_ok, c_val),
                "allocation_size mode={mode_arg:#x} depth={depth} ps={page_size:#x}"
            );
        }
        assert!(!vectors::PAGE_TABLE_DEPTH_VECTORS.is_empty());
        for &(mode_arg, page_size, c_depth) in vectors::PAGE_TABLE_DEPTH_VECTORS {
            let _ = mode_arg;
            // Leaf depth index 1 (PDE depth 0, PTE depth 1), not level count 2.
            assert_eq!(page_table_depth(page_size as u64), c_depth);
            assert_eq!(c_depth, 1);
        }
    }

    #[test]
    fn unmapped_pte_marks_all_non_4k_pages_privileged_without_vol() {
        assert_eq!(unmapped_pte(PAGE_4K), Some(0));
        assert_eq!(unmapped_pte(PAGE_64K), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(PAGE_128K), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(1 << 15), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(0), Some(PTE_PRIVILEGE));
        assert_eq!(decode_pte(PTE_PRIVILEGE), Some(Pte::UnmappedBig));
        assert_eq!(decode_pte(0), Some(Pte::Unmapped4K));
        // VOL=1 on an invalid entry would mean sparse.
        assert_eq!(decode_pte(PTE_PRIVILEGE | PTE_VOL), None);
    }

    #[test]
    fn poisoned_reflected_and_sparse_values_match_470_uvm() {
        assert_eq!(poisoned_pte(), Some(0x8000_0001_1bad_0007));
        assert_eq!(make_sked_reflected_pte(), 0x0000_0ca0_0000_0001);
        assert_eq!(make_sparse_pte(), None);
        assert_eq!(
            decode_pte(poisoned_pte().unwrap()),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: POISON_PHYS,
                protection: Protection::ReadOnly,
                cached: false,
                privileged: true,
            })
        );
        assert_eq!(decode_pte(make_sked_reflected_pte()), Some(Pte::Reflected));
    }

    #[test]
    fn make_pte_matches_470_uvm_encodings() {
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0x1_2345_6000,
                Protection::ReadWrite,
                0
            ),
            Some(0x0000_0005_0123_4561)
        );
        assert_eq!(
            make_pte(
                Aperture::Video,
                0x7fdf_0000,
                Protection::ReadOnly,
                PTE_FLAGS_CACHED
            ),
            Some(0x8000_0000_007f_df05)
        );
        assert_eq!(
            make_pte(
                Aperture::Peer(3),
                0x8000_1000,
                Protection::ReadWrite,
                PTE_FLAGS_CACHED
            ),
            Some(0x0000_0002_6080_0011)
        );
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0xff_ffff_f000,
                Protection::ReadWrite,
                0
            ),
            Some(0x0000_0005_ffff_fff1)
        );
        assert_eq!(
            make_pte(Aperture::Video, 0x1f_ffff_f000, Protection::ReadWrite, 0),
            Some(0x0000_0001_1fff_fff1)
        );
        assert_eq!(
            make_pte(
                Aperture::Video,
                0x818_0000,
                Protection::ReadWriteAtomic,
                PTE_FLAGS_ACCESS_COUNTERS_DISABLED
            ),
            make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 0)
        );
    }

    #[test]
    fn make_pte_truncates_low_12_bits_and_rejects_470_assertions() {
        // 470 shifts address >>= 12 before HWVALUE64: low 12 bits are dropped,
        // never checked for alignment.
        for ap in [Aperture::Video, Aperture::SystemCoherent, Aperture::Peer(2)] {
            assert_eq!(
                make_pte(ap, 0x818_0001, Protection::ReadWrite, 0),
                make_pte(ap, 0x818_0000, Protection::ReadWrite, 0)
            );
            assert_eq!(
                make_pte(ap, 0x818_0fff, Protection::ReadWrite, 0),
                make_pte(ap, 0x818_0000, Protection::ReadWrite, 0)
            );
        }
        // 37-bit VID/PEER and 40-bit SYS top addresses with low bits set.
        assert!(make_pte(Aperture::Video, 0x1f_ffff_ffff, Protection::ReadWrite, 0).is_some());
        assert!(make_pte(
            Aperture::SystemCoherent,
            0xff_ffff_ffff,
            Protection::ReadWrite,
            0
        )
        .is_some());

        // HWVALUE64 field-width asserts (VID 25 frame bits, SYS 28 frame bits).
        assert_eq!(
            make_pte(Aperture::Video, 0x20_0000_0000, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0x100_0000_0000,
                Protection::ReadWrite,
                0
            ),
            None
        );
        assert_eq!(
            make_pte(Aperture::Peer(8), 0x8000_1000, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(
                Aperture::SystemNonCoherent,
                0x8000_1000,
                Protection::ReadWrite,
                0
            ),
            None
        );
        assert_eq!(
            make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 4),
            None
        );
    }

    #[test]
    fn decode_pte_rejects_invalid_words_and_round_trips() {
        for (aperture, phys, prot, flags) in [
            (
                Aperture::SystemCoherent,
                0x1_2345_6000u64,
                Protection::ReadWrite,
                0u8,
            ),
            (
                Aperture::Video,
                0x7fdf_0000,
                Protection::ReadOnly,
                PTE_FLAGS_CACHED,
            ),
            (Aperture::Peer(7), 0x1f_ffff_f000, Protection::ReadWrite, 0),
        ] {
            let bits = make_pte(aperture, phys, prot, flags).unwrap();
            assert_eq!(
                decode_pte(bits),
                Some(Pte::Mapped {
                    aperture,
                    phys,
                    protection: prot,
                    cached: flags & PTE_FLAGS_CACHED != 0,
                    privileged: false,
                })
            );
        }
        let valid = make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 0).unwrap();
        for bad in [
            valid | PTE_ENCRYPTED,
            valid | PTE_LOCK,
            valid | PTE_READ_DISABLE,
            valid | (1 << PTE_KIND_SHIFT),
            valid | (1 << PTE_COMPTAGLINE_SHIFT),
            valid | (1 << PTE_PEER_ID_SHIFT),
            valid | PTE_APERTURE_SYS_NON_COHERENT,
            u64::MAX,
            0xbadf_1000_badf_1000,
        ] {
            assert_eq!(decode_pte(bad), None, "bad word {bad:#x}");
        }
    }

    #[test]
    fn bar0_bad_prefix_address_values_still_round_trip() {
        let phys = 0xba_d000_0000u64;
        assert_eq!(
            make_pte(Aperture::SystemCoherent, phys, Protection::ReadWrite, 0),
            Some(0x0000_0005_bad0_0001)
        );
        assert_eq!(
            decode_pte(0x0000_0005_bad0_0001),
            Some(Pte::Mapped {
                aperture: Aperture::SystemCoherent,
                phys,
                protection: Protection::ReadWrite,
                cached: false,
                privileged: false,
            })
        );
        assert_eq!(
            make_pde(PDE_DEPTH, Some((phys, Aperture::SystemCoherent)), None),
            Some(0x0000_0008_bad0_0002)
        );
        assert_eq!(
            make_pde(PDE_DEPTH, None, Some((phys, Aperture::SystemCoherent))),
            Some(0xbad0_0006_0000_0000)
        );
    }

    /// `[O]` Words the NVS 510 (GK107) MMU accepted and rejected historically
    /// (`mmu::kepler_big_page::tests::the_maxwell_page_tables_ran_on_gk107`).
    #[test]
    fn nv_s510_measured_words_decode() {
        assert_eq!(
            decode_pte(0x8_1801),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: 0x818_0000,
                protection: Protection::ReadWrite,
                cached: true,
                privileged: false,
            })
        );
        assert_eq!(
            decode_pte(0x8_1805),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: 0x818_0000,
                protection: Protection::ReadOnly,
                cached: true,
                privileged: false,
            })
        );
        assert_eq!(decode_pte(2), Some(Pte::UnmappedBig));
        let hw_pde = 0x0008_0401_0008_0801;
        let uvm_pde = make_pde(
            PDE_DEPTH,
            Some((0x808_0000, Aperture::Video)),
            Some((0x804_0000, Aperture::Video)),
        )
        .unwrap();
        assert_eq!(uvm_pde, hw_pde | PDE_VOL_BIG | PDE_VOL_SMALL);
        assert_eq!(decode_pde(hw_pde), None);
    }

    #[test]
    fn make_pde_builds_independent_halves() {
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                Some((0x7ffe_0000, Aperture::Video)),
                Some((0x1_0000_1000, Aperture::SystemCoherent))
            ),
            Some(0x0100_001e_007f_fe01)
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                Some((0x1_0000_0000, Aperture::SystemCoherent)),
                None
            ),
            Some(0x0000_0008_0100_0002)
        );
        assert_eq!(
            make_pde(PDE_DEPTH, None, Some((0x7ffe_0000, Aperture::Video))),
            Some(0x007f_fe05_0000_0000)
        );
        assert_eq!(make_pde(PDE_DEPTH, None, None), Some(0));
        assert_eq!(
            decode_pde(0),
            Some(Pde {
                big: None,
                small: None
            })
        );
    }

    #[test]
    fn make_pde_and_decode_pde_reject_illegal_fields_and_addresses() {
        assert_eq!(make_pde(1, None, None), None);
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x20_0000_0000, Aperture::Video)), None),
            None
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                None,
                Some((0x100_0000_0000, Aperture::SystemCoherent))
            ),
            None
        );
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x8000_1000, Aperture::Peer(0))), None),
            None
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                None,
                Some((0x8000_1000, Aperture::SystemNonCoherent))
            ),
            None
        );
        // Unaligned PDE base is shifted right by 12, just like 470 C.
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x7ffe_0001, Aperture::Video)), None),
            make_pde(PDE_DEPTH, Some((0x7ffe_0000, Aperture::Video)), None)
        );

        let valid = make_pde(
            PDE_DEPTH,
            Some((0x808_0000, Aperture::Video)),
            Some((0x804_0000, Aperture::Video)),
        )
        .unwrap();
        assert_eq!(valid, 0x0008_040d_0008_0801);
        assert_eq!(
            decode_pde(valid),
            Some(Pde {
                big: Some((0x808_0000, Aperture::Video)),
                small: Some((0x804_0000, Aperture::Video)),
            })
        );
        for bad in [
            valid | (1 << 2),
            valid ^ PDE_VOL_BIG,
            (valid ^ PDE_APERTURE_SMALL_VIDEO) | PDE_VOL_SMALL,
            valid | 3,
            valid | (3 << 32),
            u64::MAX,
            0xbadf_1000_0000_0000,
        ] {
            assert_eq!(decode_pde(bad), None, "bad word {bad:#x}");
        }
    }

    #[test]
    fn shared_constants_and_maxwell_formulas_agree() {
        assert_eq!(PAGE_4K, crate::uvm::mmu_v1::PAGE_4K);
        assert_eq!(PAGE_64K, crate::uvm::mmu_v1::PAGE_64K);
        assert_eq!(PAGE_128K, crate::uvm::mmu_v1::PAGE_128K);
        assert_eq!(PTE_VOL, crate::uvm::mmu_v1::PTE_VOL_TRUE);
        assert_eq!(
            PTE_WRITE_DISABLE,
            crate::uvm::mmu_v1::PTE_WRITE_DISABLE_TRUE
        );
        assert_eq!(PDE_VOL_BIG, crate::uvm::mmu_v1::PDE_VOL_BIG_TRUE);
        assert_eq!(PDE_VOL_SMALL, crate::uvm::mmu_v1::PDE_VOL_SMALL_TRUE);
        // Formula-identical inputs give identical bits to 580 Maxwell encoders.
        for (ap, mm_ap) in [
            (Aperture::Video, crate::uvm::mmu_v1::Aperture::Video),
            (
                Aperture::SystemCoherent,
                crate::uvm::mmu_v1::Aperture::SystemCoherent,
            ),
        ] {
            for cached in [false, true] {
                assert_eq!(
                    make_pte(
                        ap,
                        0x1_2345_6000,
                        Protection::ReadOnly,
                        if cached { 1 } else { 0 }
                    ),
                    Some(crate::uvm::mmu_v1::make_pte(
                        mm_ap,
                        0x1_2345_6000,
                        crate::uvm::va_space::Protection::ReadOnly,
                        cached,
                    ))
                );
            }
        }
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn xorshift_round_trip_and_rejection_properties() {
        let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
        for _ in 0..8192 {
            let ap_pick = rng.next() % 10;
            let ap = match ap_pick {
                0..=3 => Aperture::Video,
                4..=6 => Aperture::SystemCoherent,
                _ => Aperture::Peer((rng.next() % 8) as u8),
            };
            let frame_mask = match ap {
                Aperture::SystemCoherent => SYS_FRAME_MASK,
                _ => VID_FRAME_MASK,
            };
            // Mix aligned and unaligned physical addresses inside the aperture width.
            let mut phys = rng.next() & frame_mask << ADDRESS_SHIFT;
            if rng.next() & 1 != 0 {
                phys |= rng.next() & 0xfff;
            }
            let prot = match rng.next() % 3 {
                0 => Protection::ReadOnly,
                1 => Protection::ReadWrite,
                _ => Protection::ReadWriteAtomic,
            };
            let flags = (rng.next() % 4) as u8;
            let bits = make_pte(ap, phys, prot, flags).unwrap();
            let expected_prot = if prot == Protection::ReadOnly {
                Protection::ReadOnly
            } else {
                Protection::ReadWrite
            };
            assert_eq!(
                decode_pte(bits),
                Some(Pte::Mapped {
                    aperture: ap,
                    phys: phys & !0xfff,
                    protection: expected_prot,
                    cached: flags & PTE_FLAGS_CACHED != 0,
                    privileged: false,
                })
            );

            // Round-trip success within contract implies make_pte never returns None here.
            assert!(decode_pte(bits | PTE_ENCRYPTED).is_none());
            assert!(decode_pte(bits | PTE_LOCK).is_none());

            // Rejections outside supported aperture/width/flag contract.
            assert_eq!(
                make_pte(Aperture::SystemNonCoherent, phys, prot, flags & 3),
                None
            );
            assert_eq!(
                make_pte(
                    Aperture::Peer(8 + (rng.next() % 248) as u8),
                    phys,
                    prot,
                    flags & 3
                ),
                None
            );
            assert_eq!(
                make_pte(
                    Aperture::Video,
                    (1u64 << 37) | (rng.next() & 0xffff),
                    prot,
                    flags & 3
                ),
                None
            );
            assert_eq!(
                make_pte(ap, (1u64 << 40) | (rng.next() & 0xffff), prot, flags & 3),
                None
            );
            assert_eq!(make_pte(ap, phys, prot, 4 | (flags & 3)), None);

            // PDE round-trip and SIZE/aperture corruption rejections.
            let mk_half = |r: &mut XorShift64| -> Option<(u64, Aperture)> {
                if r.next().is_multiple_of(3) {
                    return None;
                }
                if r.next() & 1 == 0 {
                    Some((
                        (r.next() & VID_FRAME_MASK) << ADDRESS_SHIFT,
                        Aperture::Video,
                    ))
                } else {
                    Some((
                        (r.next() & SYS_FRAME_MASK) << ADDRESS_SHIFT,
                        Aperture::SystemCoherent,
                    ))
                }
            };
            let big = mk_half(&mut rng);
            let small = mk_half(&mut rng);
            let pde = make_pde(0, big, small).unwrap();
            assert_eq!(decode_pde(pde), Some(Pde { big, small }));
            assert_eq!(decode_pde(pde | 4), None, "PDE_SIZE != FULL rejected");
            assert_eq!(decode_pde(pde | 3), None, "APERTURE_BIG=3 rejected");
        }
    }
}
