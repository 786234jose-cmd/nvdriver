//! Kepler GK10x (MMU `Ver1`) offline page-table buffer edits, mapping plans and rollback.
//!
//! This is a pure memory model over caller-owned `u64` page-table slices. It does not
//! allocate, map or free page tables, touch a register, submit a push, invalidate a TLB,
//! or have a runtime caller. Kepler first open keeps returning `-EOPNOTSUPP`.
//! The caller owns table allocation, initialization and teardown: 470 `phys_mem_init`
//! zeroes a new leaf table before `write_gpu_state` writes its PDE, while this model
//! only plans slot stores and never zeroes or frees a table. Replacing a PDE half leaves
//! the old child table untouched.
//!
//! A PTE table is assumed to be reachable through exactly one PDE half. `build_map_ops`
//! rejects reusing it under another PDE index, `build_unmap_ops` requires the selected
//! PDE half to point at it, and `apply_ops` tracks the parent count in op order: a PDE
//! op that would leave more than one reference is rejected before it is written, and a
//! PTE op requires exactly one current parent reference. The plan carries no PDE index
//! for PTE ops, so a caller that moves the reference to a different PDE index between
//! build and apply must rebuild the plan; direct edits to a detached leaf remain
//! available through `install_pte`/`unmap_pte`.
//!
//! The two table depths are the 470 UVM depths: `0` is a PDE table and `1` is a PTE
//! table (`page_table_depth_kepler` returns the leaf depth index `1`, not a level
//! count). The page sizes are 4 KiB and the mode's big page (`64 KiB` when
//! `big_128k == false`, `128 KiB` when `big_128k == true`).
//!
//! # GPU slot layout (not the host `entries[]` layout)
//!
//! 470's `entries_per_index_kepler` returns `2` at depth 0 and `1` at depth 1, and
//! `entry_offset_kepler` returns `MMU_SMALL` (`1`) only for `depth == 0 && page_size ==
//! 4K`, else `MMU_BIG` (`0`). Those are the **host-side** `uvm_page_directory_t::entries[]`
//! child-pointer slots: `index_to_entry` (`uvm_mmu.c:300-304`) computes
//! `entries_per_index * index + entry_offset`. The GPU PDE itself is one 64-bit word
//! with the BIG half in bits 31:0 and the SMALL half in bits 63:32, and 470 always
//! re-writes it whole (`uvm_mmu.h:236-239`: "This is used to index the host copy only.
//! GPU PDEs are always entirely re-written using make_pde"). A GPU table therefore has
//! `1 << index_bits` `u64` slots (`allocation_size / 8`), one slot per index; the
//! depth-0 buffer is **not** `entries_per_index << index_bits` words. [`KeplerTable`]
//! checks exactly that GPU slot count, and [`host_entry_slot`] / [`host_entries_count`]
//! expose the separate host layout only for documentation and tests.
//!
//! # Write order read from 470 `uvm_mmu.c`
//!
//! - A PDE or PTE update is a **single 64-bit store of the new value**; 470 does not
//!   clear the old value first and then store the new one. `pde_write` builds both
//!   halves from the host entries and calls `pde_fill`, which does one `memset_8` of the
//!   whole entry (`uvm_mmu.c:307-367, 380-400`). `pde_clear` first updates the host `entries[]`
//!   pointer (`host_pde_clear`, `402-408`), then `pde_write` writes the whole PDE with
//!   the remaining half (`410-413`).
//! - A mapping that has to create child tables is ordered: zero the new child tables,
//!   membar, write PDEs **bottom-up** (deepest first), membar, TLB invalidate
//!   (`write_gpu_state`, `uvm_mmu.c:477-564`). PTEs are written by the caller afterwards
//!   (`uvm_page_table_range_vec_write_ptes`, `1542-1637`), and the TLB invalidate follows
//!   the PTE writes. [`build_map_ops`] follows that order: if the PDE half is absent it
//!   emits the PDE op first, then the PTE ops in increasing VA order. [`rollback_ops`]
//!   is the strict reverse: PTE ops in decreasing order, then the PDE op.
//! - When a whole PTE table is released, 470 clears the parent PDE and frees the table
//!   (`uvm_page_tree_put_ptes_async`, `781-880`); it does not write per-PTE clears for
//!   the freed table. A range clear in a live table writes `invalid_pte = 0`
//!   (`uvm_page_table_range_vec_clear_ptes`, `1443-1511`). This model follows the
//!   package contract instead: [`unmap_pte`] / [`build_unmap_ops`] write the HAL's
//!   `unmapped_pte(page_size)` value (`4K -> 0`, big -> `PRIVILEGE`), which is the same
//!   as `0` for 4K and is the "unmapped big PTE" that stops a 4K walk for big pages
//!   (`uvm_mmu.h:202-216`). PDE teardown is a separate PDE half clear, not part of the
//!   PTE unmap plan.
//!
//! # `[S]` 470 UVM sources (read-only; never copied into this repository)
//!
//! `nvidia-uvm/uvm_kepler_mmu.c` (SHA-256
//! `a16a267691114ed45a6e96e39481d54abca6d9f0f548c1e662263711bc27e700`):
//! `entries_per_index_kepler` 47-53, `entry_offset_kepler` 55-61,
//! `big_half_pde_kepler` 63-84, `small_half_pde_kepler` 86-107, `make_pde_kepler`
//! 109-117, `entry_size_kepler` 119-123, `index_bits_kepler_64` 125-141,
//! `index_bits_kepler_128` 143-159, `num_va_bits_kepler` 161-164,
//! `allocation_size_kepler_64/128` 166-174, `page_table_depth_kepler` 176-179,
//! `page_sizes_kepler_128/64` 181-189, `unmapped_pte_kepler` 191-204,
//! `make_pte_kepler` 206-280, `uvm_hal_mmu_mode_kepler` 353-360.
//!
//! `nvidia-uvm/uvm_mmu.c`: `phys_mem_init` 211-233, `entry_index_from_vaddr` 294-298,
//! `index_to_entry` 300-304, `pde_fill` 307-367, `host_pde_write` 370-378,
//! `pde_write` 380-400, `host_pde_clear` 402-408, `pde_clear` 410-413,
//! `write_gpu_state` 477-564, `uvm_page_tree_put_ptes_async` 781-880,
//! `try_get_ptes` 901-987, `uvm_page_table_range_vec_clear_ptes` 1443-1511,
//! `uvm_page_table_range_vec_write_ptes` 1542-1637.
//!
//! `nvidia-uvm/uvm_mmu.h`: `uvm_mmu_mode_hal_struct` 188-256; `make_pde` 223-227;
//! `entries_per_index` 233-234; `entry_offset` 236-239; `index_bits` 241-243;
//! `unmapped_pte` comments 202-216; `uvm_page_table_range_entry_address` 573-583
//! (GPU slot = `start_index + entry_index`, i.e. one `u64` per index).
//!
//! `nvidia-uvm/hwref/kepler/gk104/dev_mmu.h`: `NV_MMU_PDE_APERTURE_BIG` 29-33,
//! `NV_MMU_PDE_SIZE` 34-38, `NV_MMU_PDE_ADDRESS_BIG_SYS/VID` 39-41,
//! `NV_MMU_PDE_APERTURE_SMALL` 43-47, `NV_MMU_PDE_VOL_SMALL/BIG` 48-53,
//! `NV_MMU_PDE_ADDRESS_SMALL_SYS/VID` 54-56, `NV_MMU_PDE_ADDRESS_SHIFT` 58,
//! `NV_MMU_PTE_VALID` 61-63, `NV_MMU_PTE_PRIVILEGE` 64-66,
//! `NV_MMU_PTE_ADDRESS_SYS/VID` 73-75, `NV_MMU_PTE_VOL` 84-86,
//! `NV_MMU_PTE_APERTURE` 87-91, `NV_MMU_PTE_ADDRESS_SHIFT` 102.
//!
//! Index geometry is reused from `kepler_pte` (P02, calibrated against compiled 470 C)
//! and `gpu::legacy_hal::mmu_v1::walk_va` (the same 40-bit, 2-level index split as 470
//! `index_bits_kepler_64/128`); no index or encoding formula is rewritten here.
//!
//! # `[A]` 470.256.02 `nv-kernel.o_binary`
//!
//! Target `t_f1a669292097` (`SHA-256
//! f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`). This package
//! has no RM binary function caller: the page-table entry rules are the 470 UVM C
//! functions above. The related RM big-page selector `_nv030945rm` was still checked
//! through Craft Anything MCP: `native_function_address_show("_nv030945rm")` returned
//! `0x34b100` (evidence
//! `ev_c584b5e1a050110d9a27c3dd2f127bfe788a1a37fe093f38e0486594ef9dc051`), matching
//! `LC_ALL=C readelf -sW` `st_value = 0x34b100`, `st_size = 244`; `native_bytes_show`
//! (`0x34b100`, length 244, `coverage.status = complete`) returned evidence
//! `ev_ff3aa4d02357134dbff28d1dfada356774e53bc8842fc0504bb26a4c0a72de92`, byte-for-byte
//! equal to the ELF bytes at file offset `0x34b140` and to
//! `LC_ALL=C objdump -dr -M intel --start-address=0x34b100 --stop-address=0x34b1f4`
//! (small window only; the builtin lifter is not used as authority because unlinked
//! `e8 00 00 00 00` calls truncate its CFG and `native_xrefs_list` does not resolve ELF
//! relocations). The disassembly shows the two branches `bytes == 0x10000` and
//! `bytes == 0x20000` setting/clearing `NV_PFB_PRI_MMU_CTRL` bit 0 (`0x100c80`) and
//! `LTC_BIG_PAGE_CTRL` bit 1 (`0x17e8c0`), the same MMU-then-LTC order as
//! `kepler_big_page::set_size`. This module only takes the resulting `big_128k` boolean;
//! it never performs those register writes.
//!
//! # `[S]` nouveau comparison
//!
//! `drivers/gpu/drm/nouveau/nvkm/subdev/mmu/vmmgk104.c` (torvalds/linux master, fetched
//! read-only through the GitHub API): `gk104_vmm_lpt_invalid` writes `BIT_ULL(1)`
//! (`PRIV.`) for invalid large PTEs (lines 24-29), matching 470
//! `unmapped_pte_kepler`'s big-page `PRIVILEGE` bit; `gk104_vmm_desc_17_12` (SPT 15,
//! PGD 13), `gk104_vmm_desc_17_17` (LPT 10, PGD 13), `gk104_vmm_desc_16_12` (SPT 14,
//! PGD 14) and `gk104_vmm_desc_16_16` (LPT 10, PGD 14) (lines 36-56) match
//! `index_bits_kepler_128/64`. Where nouveau and 470 differ in wording, 470 is the
//! authority. nouveau has no equivalent of the offline plan/rollback model.
//!
//! # Offline strictness (not a stock divergence)
//!
//! 470's `make_pte_kepler` shifts `address >>= 12` and only asserts the field width
//! (`HWVALUE64`); it does not assert 4 KiB or big-page alignment, and `make_pde_kepler`
//! likewise drops the low 12 bits. This model rejects a physical address not aligned to
//! the table's page size (4 KiB for a PDE child-table base) with `UnalignedPhys`, so an
//! offline plan cannot silently truncate an address. It also rejects mapping over any
//! slot that does not decode as one of the two HAL unmapped values (`0`/`Unmapped4K`
//! or `PRIVILEGE`/`UnmappedBig`; a fresh 470 PTE table is zeroed even for big pages)
//! unless `replace` is set; 470 relies on host `entries[]` ownership/refcounts instead. Neither check has a
//! runtime path, so there is no `docs/STOCK_DIVERGENCES.md` entry.
//!
//! `[O]` Pure in-memory model only. Not run on Kepler or any GPU hardware; no MMIO,
//! probe, BAR1, physical page allocation or live TLB operation; no runtime caller; no
//! change to `-EOPNOTSUPP`. Tests never read the local 470 source tree.

use super::kepler_pte::{self, PAGE_128K, PAGE_4K, PAGE_64K, PDE_DEPTH, PTE_FLAGS_MASK};
use super::{Aperture, Protection};

/// PTE table depth (`page_table_depth_kepler` returns this leaf depth index).
pub const PTE_DEPTH: u32 = 1;
/// [`PageTableOp::level`] value for a PDE table.
pub const PDE_LEVEL: u8 = 0;
/// [`PageTableOp::level`] value for a PTE table.
pub const PTE_LEVEL: u8 = 1;

/// Why a page-table edit, plan or rollback was refused.
///
/// Single-entry operations and plan builders report before a write. `apply_ops` and
/// `rollback_ops_prefix` validate and write one op at a time, so a later refusal can
/// leave earlier ops applied; callers roll back the applied prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageTableError {
    /// Depth was not 0 (PDE) or 1 (PTE).
    InvalidDepth,
    /// Page size is not 4 KiB or the selected mode's big page.
    InvalidPageSize,
    /// The caller's slice length is not the table's GPU slot count.
    InvalidTableLength,
    /// VA is not aligned to the table's page size.
    UnalignedVa,
    /// VA is outside Kepler's 40-bit address space.
    VaOutOfRange,
    /// Entry index is outside the table.
    EntryIndexOutOfRange,
    /// A PDE entry does not decode through `kepler_pte::decode_pde`.
    InvalidEntry,
    /// The target PTE slot, or PDE half, already holds a non-unmapped value.
    EntryOccupied,
    /// The PDE half points at a different child table than this model's PTE table.
    PdeConflict,
    /// A range has zero pages.
    RangeEmpty,
    /// A range leaves the single PTE table (or its PDE index).
    RangeCrossesTable,
    /// The caller's `PageTableOp` buffer is too small for the plan.
    InsufficientCapacity,
    /// Physical address is not aligned to the page size (or 4 KiB for a PDE half).
    UnalignedPhys,
    /// Physical address does not fit the aperture's frame field.
    InvalidPhys,
    /// Aperture is not valid for this entry kind (SYS/VID for a PDE, or PTE
    /// SYS/VID/PEER 0..7).
    InvalidAperture,
    /// `PteSpec::flags` has bits outside `kepler_pte::PTE_FLAGS_MASK`.
    InvalidFlags,
    /// A [`PageTableOp`] level is not [`PDE_LEVEL`] or [`PTE_LEVEL`].
    WrongOpLevel,
    /// Apply/rollback found a slot that no longer matches the plan snapshot.
    StalePlan,
    /// A partial rollback count is larger than the plan slice.
    InvalidOpCount,
    /// `pde_mut`/`pte_mut` replaced a table with a different depth, page size or mode.
    MismatchedGeometry,
}

/// An error from [`apply_ops`] or rollback together with how many ops completed
/// before the failure, so the caller always knows the exact state to recover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanProgressError {
    /// The reason the operation stopped.
    pub error: PageTableError,
    /// For [`apply_ops`]: number of ops from `ops[0]` already applied. Recover with
    /// `rollback_ops_prefix(tables, ops, err.completed)`.
    ///
    /// For [`rollback_ops_prefix`]: number of ops already rolled back from the end of
    /// `ops[..applied]` in reverse order. The still-applied remaining prefix is
    /// `ops[..applied - err.completed]`, so resuming with
    /// `rollback_ops_prefix(tables, ops, applied - err.completed)` continues it.
    pub completed: usize,
}

const fn progress_err(error: PageTableError, completed: usize) -> PlanProgressError {
    PlanProgressError { error, completed }
}

/// Geometry of one Kepler V1 table: depth, mapping page size and big-page mode.
///
/// `page_size` is always the page size being mapped (`4 KiB` or the mode's big page),
/// never `UVM_PAGE_SIZE_AGNOSTIC`; the model always knows which mapping size a table
/// belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableSpec {
    depth: u32,
    page_size: u64,
    big_128k: bool,
}

impl TableSpec {
    /// Builds a table geometry. [`TableSpec::validate`] checks it.
    pub const fn new(depth: u32, page_size: u64, big_128k: bool) -> Self {
        Self {
            depth,
            page_size,
            big_128k,
        }
    }

    /// `true` selects the 128 KiB big-page mode, `false` the 64 KiB mode.
    pub const fn big_128k(self) -> bool {
        self.big_128k
    }

    /// Depth 0 (PDE) or 1 (PTE).
    pub const fn depth(self) -> u32 {
        self.depth
    }

    /// Mapping page size in bytes.
    pub const fn page_size(self) -> u64 {
        self.page_size
    }

    /// The mode's big page size: 128 KiB or 64 KiB.
    pub const fn big_page_size(self) -> u64 {
        if self.big_128k {
            PAGE_128K
        } else {
            PAGE_64K
        }
    }

    /// Checks depth and page size against 470's `index_bits_kepler_64/128` asserts.
    pub const fn validate(self) -> Result<(), PageTableError> {
        if self.depth >= 2 {
            return Err(PageTableError::InvalidDepth);
        }
        let big = self.big_page_size();
        if self.page_size != PAGE_4K && self.page_size != big {
            return Err(PageTableError::InvalidPageSize);
        }
        match kepler_pte::index_bits(self.depth, self.page_size, self.big_128k) {
            Some(_) => Ok(()),
            None => Err(PageTableError::InvalidPageSize),
        }
    }

    /// 470 `index_bits_kepler_64/128` for this depth and page size.
    pub const fn index_bits(self) -> Option<u32> {
        match self.validate() {
            Ok(()) => kepler_pte::index_bits(self.depth, self.page_size, self.big_128k),
            Err(_) => None,
        }
    }

    /// Number of `u64` slots in the **GPU** table: `1 << index_bits`.
    ///
    /// This is `allocation_size / 8`, not `entries_per_index << index_bits`; see the
    /// module header for the host `entries[]` distinction.
    pub const fn entry_count(self) -> Option<usize> {
        match self.index_bits() {
            Some(bits) if bits < usize::BITS => Some(1usize << bits),
            _ => None,
        }
    }

    /// Table allocation size in bytes (`entry_size << index_bits`, 8-byte entries).
    pub const fn table_bytes(self) -> Option<u64> {
        kepler_pte::allocation_size(self.depth, self.page_size, self.big_128k)
    }

    /// 470 `entries_per_index_kepler`: 2 host child-pointer slots at depth 0, 1 at
    /// depth 1. This is **not** the number of GPU `u64` slots per index.
    pub const fn entries_per_index(self) -> Option<u32> {
        kepler_pte::entries_per_index(self.depth)
    }

    /// 470 `entry_offset_kepler`: `MMU_SMALL` (`1`) only for depth 0 + 4 KiB, else
    /// `MMU_BIG` (`0`). It selects a PDE half for the host `entries[]` layout.
    pub const fn entry_offset(self) -> Option<u64> {
        kepler_pte::entry_offset(self.depth, self.page_size)
    }

    /// Number of host-side `entries[]` child-pointer slots:
    /// `entries_per_index << index_bits`. Larger than [`TableSpec::entry_count`] at
    /// depth 0 because each PDE index has a big and a small child pointer.
    pub const fn host_entries_count(self) -> Option<usize> {
        match (self.entries_per_index(), self.entry_count()) {
            (Some(per), Some(count)) => match (per as usize).checked_mul(count) {
                Some(value) => Some(value),
                None => None,
            },
            _ => None,
        }
    }
}

/// A caller-owned GPU page-table buffer plus its geometry.
///
/// The slice length must be exactly [`TableSpec::entry_count`] `u64` slots; a short,
/// empty or oversized slice is refused by [`KeplerTable::new`] before any operation.
pub struct KeplerTable<'a> {
    entries: &'a mut [u64],
    spec: TableSpec,
}

impl<'a> KeplerTable<'a> {
    /// Borrows a table after checking its geometry and exact GPU slot count.
    pub fn new(entries: &'a mut [u64], spec: TableSpec) -> Result<Self, PageTableError> {
        spec.validate()?;
        let expected = spec.entry_count().ok_or(PageTableError::InvalidPageSize)?;
        if entries.len() != expected {
            return Err(PageTableError::InvalidTableLength);
        }
        Ok(Self { entries, spec })
    }

    /// The table geometry.
    pub fn spec(&self) -> TableSpec {
        self.spec
    }

    /// Read-only view of the GPU slots.
    pub fn entries(&self) -> &[u64] {
        self.entries
    }

    /// Reads one GPU slot.
    pub fn entry(&self, index: usize) -> Result<u64, PageTableError> {
        read_slot(self, index)
    }
}

/// A PDE table and its one PTE table, plus the PTE table's physical location.
///
/// The PTE table's physical address/aperture are caller-supplied metadata for a real
/// page table allocation; this model never allocates or dereferences it. The PDE table
/// and PTE table must use the same depth/page size/big-page mode. `pde_mut`/`pte_mut`
/// can replace a table, so plan/apply/rollback re-check this geometry before use.
pub struct KeplerPageTables<'a> {
    pde: KeplerTable<'a>,
    pte: KeplerTable<'a>,
    pte_phys: u64,
    pte_aperture: Aperture,
}

impl<'a> KeplerPageTables<'a> {
    /// Builds the two-level model, validating both table lengths and the PTE table
    /// physical metadata (4 KiB aligned, SYS/VID aperture, frame width).
    pub fn new(
        pde: &'a mut [u64],
        pte: &'a mut [u64],
        page_size: u64,
        big_128k: bool,
        pte_phys: u64,
        pte_aperture: Aperture,
    ) -> Result<Self, PageTableError> {
        let pde = KeplerTable::new(pde, TableSpec::new(PDE_DEPTH, page_size, big_128k))?;
        let pte = KeplerTable::new(pte, TableSpec::new(PTE_DEPTH, page_size, big_128k))?;
        let half = PdeHalf {
            phys: pte_phys,
            aperture: pte_aperture,
        };
        validate_pde_half(half)?;
        Ok(Self {
            pde,
            pte,
            pte_phys,
            pte_aperture,
        })
    }

    /// The PDE table.
    pub fn pde(&self) -> &KeplerTable<'a> {
        &self.pde
    }

    /// The PTE table.
    pub fn pte(&self) -> &KeplerTable<'a> {
        &self.pte
    }

    /// Mutable PDE table (for PDE half edits before/after a plan).
    pub fn pde_mut(&mut self) -> &mut KeplerTable<'a> {
        &mut self.pde
    }

    /// Mutable PTE table (for PTE edits before/after a plan).
    pub fn pte_mut(&mut self) -> &mut KeplerTable<'a> {
        &mut self.pte
    }

    /// The PTE table's caller-supplied physical address.
    pub fn pte_phys(&self) -> u64 {
        self.pte_phys
    }

    /// The PTE table's caller-supplied aperture.
    pub fn pte_aperture(&self) -> Aperture {
        self.pte_aperture
    }

    fn table(&self, level: u8) -> Result<&KeplerTable<'a>, PageTableError> {
        match level {
            PDE_LEVEL => Ok(&self.pde),
            PTE_LEVEL => Ok(&self.pte),
            _ => Err(PageTableError::WrongOpLevel),
        }
    }

    fn table_mut(&mut self, level: u8) -> Result<&mut KeplerTable<'a>, PageTableError> {
        match level {
            PDE_LEVEL => Ok(&mut self.pde),
            PTE_LEVEL => Ok(&mut self.pte),
            _ => Err(PageTableError::WrongOpLevel),
        }
    }

    /// Re-checks the pair after a caller may have replaced a table through
    /// [`KeplerPageTables::pde_mut`] / [`KeplerPageTables::pte_mut`].
    fn require_geometry(&self) -> Result<(), PageTableError> {
        if self.pde.spec.depth != PDE_DEPTH
            || self.pte.spec.depth != PTE_DEPTH
            || self.pde.spec.page_size != self.pte.spec.page_size
            || self.pde.spec.big_128k != self.pte.spec.big_128k
        {
            return Err(PageTableError::MismatchedGeometry);
        }
        Ok(())
    }
}

/// One half of a Kepler PDE: a child-table physical address and its aperture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdeHalf {
    /// 4 KiB-aligned child page-table physical address.
    pub phys: u64,
    /// `SystemCoherent` or `Video`.
    pub aperture: Aperture,
}

/// Which half of a 64-bit PDE to edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdeHalfKind {
    /// Bits 31:0 (`big_half_pde_kepler`); used for the mode's big pages.
    Big,
    /// Bits 63:32 (`small_half_pde_kepler`); used for 4 KiB pages.
    Small,
}

impl PdeHalfKind {
    /// The half 470 `entry_offset_kepler` selects for this page size: 4 KiB uses the
    /// small half, the mode's big page uses the big half.
    pub const fn for_page_size(page_size: u64) -> Result<Self, PageTableError> {
        if page_size != PAGE_4K && page_size != PAGE_64K && page_size != PAGE_128K {
            return Err(PageTableError::InvalidPageSize);
        }
        match kepler_pte::entry_offset(PDE_DEPTH, page_size) {
            Some(kepler_pte::MMU_SMALL) => Ok(Self::Small),
            Some(kepler_pte::MMU_BIG) => Ok(Self::Big),
            _ => Err(PageTableError::InvalidPageSize),
        }
    }
}

/// Decoded big and small halves of a PDE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdeHalves {
    /// Bits 31:0, or `None` when the big half is invalid.
    pub big: Option<PdeHalf>,
    /// Bits 63:32, or `None` when the small half is invalid.
    pub small: Option<PdeHalf>,
}

/// Encoding parameters for one Kepler PTE, matching `make_pte_kepler`'s four inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PteSpec {
    /// SYS, VID or PEER 0..7 (`make_pte_kepler` rejects other apertures).
    pub aperture: Aperture,
    /// Page-aligned physical address (4 KiB for 4 KiB PTEs, the big page size for
    /// big PTEs).
    pub phys: u64,
    /// Access protection.
    pub protection: Protection,
    /// `UVM_MMU_PTE_FLAGS_*` bits; only `PTE_FLAGS_MASK` is accepted.
    pub flags: u8,
}

/// One planned GPU slot write, used for forward apply and reverse rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageTableOp {
    /// [`PDE_LEVEL`] (0) or [`PTE_LEVEL`] (1).
    pub level: u8,
    /// GPU slot index in the table selected by `level`.
    pub entry_index: usize,
    /// Value the slot held when the plan was built; restored by rollback.
    pub old_entry: u64,
    /// Value to store on apply.
    pub new_entry: u64,
}

/// Request for a contiguous page-range mapping plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapRequest {
    /// Page-aligned base VA.
    pub va: u64,
    /// Number of pages; must be at least 1 and fit the PTE table.
    pub pages: usize,
    /// Page-aligned physical base of the first page.
    pub phys: u64,
    /// Aperture for every PTE.
    pub aperture: Aperture,
    /// Protection for every PTE.
    pub protection: Protection,
    /// `UVM_MMU_PTE_FLAGS_*` bits for every PTE.
    pub flags: u8,
    /// Overwrite occupied PTE slots and a PDE half that points elsewhere. Replacing a
    /// PDE half does not clear or free the old child table.
    pub replace: bool,
}

/// Request for a contiguous page-range unmapping plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnmapRequest {
    /// Page-aligned base VA.
    pub va: u64,
    /// Number of pages; must be at least 1 and fit the PTE table.
    pub pages: usize,
}

/// Reads one GPU slot, returning an error instead of panicking on a short index.
pub fn read_slot(table: &KeplerTable<'_>, index: usize) -> Result<u64, PageTableError> {
    table
        .entries
        .get(index)
        .copied()
        .ok_or(PageTableError::EntryIndexOutOfRange)
}

fn require_depth(table: &KeplerTable<'_>, depth: u32) -> Result<(), PageTableError> {
    if table.spec.depth == depth {
        Ok(())
    } else {
        Err(PageTableError::InvalidDepth)
    }
}

fn write_entry(
    table: &mut KeplerTable<'_>,
    index: usize,
    new_entry: u64,
) -> Result<(), PageTableError> {
    let slot = table
        .entries
        .get_mut(index)
        .ok_or(PageTableError::EntryIndexOutOfRange)?;
    *slot = new_entry;
    Ok(())
}

/// Computes the 470 index for `va` at `spec.depth` and the GPU slot index.
///
/// Reuses `walk_va` for the 40-bit / two-level split, then applies the table's
/// alignment, page-size and index-bound checks. A GPU slot is the index itself
/// (`uvm_page_table_range_entry_address`, `uvm_mmu.h:573-583`).
pub fn va_index(va: u64, spec: TableSpec) -> Result<u32, PageTableError> {
    spec.validate()?;
    if (va >> kepler_pte::NUM_VA_BITS) != 0 {
        return Err(PageTableError::VaOutOfRange);
    }
    if va & (spec.page_size - 1) != 0 {
        return Err(PageTableError::UnalignedVa);
    }
    let big_shift = if spec.big_128k { 17 } else { 16 };
    let walk = match crate::gpu::legacy_hal::mmu_v1::walk_va(va, big_shift) {
        Ok(walk) => walk,
        Err(_) => return Err(PageTableError::VaOutOfRange),
    };
    let index = match spec.depth {
        PDE_DEPTH => walk.pde_index,
        PTE_DEPTH if spec.page_size == PAGE_4K => walk.small_pte_index,
        PTE_DEPTH => walk.big_pte_index,
        _ => return Err(PageTableError::InvalidDepth),
    };
    slot_for_index(index, spec)?;
    Ok(index)
}

/// Maps an already computed index to its GPU slot, checking the table's index bound.
pub fn slot_for_index(index: u32, spec: TableSpec) -> Result<usize, PageTableError> {
    let count = spec.entry_count().ok_or(PageTableError::InvalidPageSize)?;
    if (index as usize) >= count {
        return Err(PageTableError::EntryIndexOutOfRange);
    }
    Ok(index as usize)
}

/// Computes the GPU slot for `va` (the index itself for the one-`u64`-per-index GPU
/// layout).
pub fn va_slot(va: u64, spec: TableSpec) -> Result<usize, PageTableError> {
    let index = va_index(va, spec)?;
    slot_for_index(index, spec)
}

/// 470 `index_to_entry` (`uvm_mmu.c:300-304`) for UVM's **host** `entries[]` array:
/// `entries_per_index * index + entry_offset`. This is not the GPU slot returned by
/// [`va_slot`]; it is exposed to document and test the distinction.
pub fn host_entry_slot(index: u32, spec: TableSpec) -> Result<usize, PageTableError> {
    let per = spec
        .entries_per_index()
        .ok_or(PageTableError::InvalidDepth)?;
    let offset = spec.entry_offset().ok_or(PageTableError::InvalidDepth)?;
    let count = spec.entry_count().ok_or(PageTableError::InvalidPageSize)?;
    let slot = index
        .checked_mul(per)
        .and_then(|value| (value as usize).checked_add(offset as usize))
        .ok_or(PageTableError::EntryIndexOutOfRange)?;
    let host_count = (per as usize)
        .checked_mul(count)
        .ok_or(PageTableError::EntryIndexOutOfRange)?;
    if slot >= host_count {
        return Err(PageTableError::EntryIndexOutOfRange);
    }
    Ok(slot)
}

fn validate_pde_half(half: PdeHalf) -> Result<(), PageTableError> {
    if !matches!(half.aperture, Aperture::SystemCoherent | Aperture::Video) {
        return Err(PageTableError::InvalidAperture);
    }
    if half.phys & (PAGE_4K - 1) != 0 {
        return Err(PageTableError::UnalignedPhys);
    }
    if kepler_pte::make_pde(PDE_DEPTH, Some((half.phys, half.aperture)), None).is_none() {
        return Err(PageTableError::InvalidPhys);
    }
    Ok(())
}

fn encode_pte(spec: PteSpec, page_size: u64) -> Result<u64, PageTableError> {
    if spec.flags & !PTE_FLAGS_MASK != 0 {
        return Err(PageTableError::InvalidFlags);
    }
    match spec.aperture {
        Aperture::SystemCoherent | Aperture::Video => {}
        Aperture::Peer(id) if id <= 7 => {}
        _ => return Err(PageTableError::InvalidAperture),
    }
    if spec.phys & (page_size - 1) != 0 {
        return Err(PageTableError::UnalignedPhys);
    }
    kepler_pte::make_pte(spec.aperture, spec.phys, spec.protection, spec.flags)
        .ok_or(PageTableError::InvalidPhys)
}

fn unmapped_for(page_size: u64) -> Result<u64, PageTableError> {
    kepler_pte::unmapped_pte(page_size).ok_or(PageTableError::InvalidPageSize)
}

/// True for either HAL "no mapping" PTE: `0` (`Unmapped4K`) or `PRIVILEGE`
/// (`UnmappedBig`). A fresh 470 PTE table is zeroed even for big pages, so both
/// values are empty slots for the conflict check; a valid/reflected/corrupt value is
/// occupied.
fn is_unmapped(value: u64) -> bool {
    matches!(
        kepler_pte::decode_pte(value),
        Some(kepler_pte::Pte::Unmapped4K | kepler_pte::Pte::UnmappedBig)
    )
}

/// Counts PDE halves that reference this model's PTE table, optionally ignoring one
/// expected target half. Used to reject aliasing a PTE table under another PDE index
/// and to detect a cleared/redirected parent before applying a PTE-only plan.
fn count_parent_references(
    tables: &KeplerPageTables<'_>,
    ignore: Option<(u32, PdeHalfKind)>,
) -> usize {
    let target = (tables.pte_phys, tables.pte_aperture);
    let mut count = 0usize;
    for (index, bits) in tables.pde.entries().iter().enumerate() {
        let Some(pde) = kepler_pte::decode_pde(*bits) else {
            continue;
        };
        if let Some(value) = pde.big {
            if value == target && ignore != Some((index as u32, PdeHalfKind::Big)) {
                count = count.saturating_add(1);
            }
        }
        if let Some(value) = pde.small {
            if value == target && ignore != Some((index as u32, PdeHalfKind::Small)) {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

fn pde_entry_references(bits: u64, target: (u64, Aperture)) -> usize {
    match kepler_pte::decode_pde(bits) {
        Some(pde) => {
            let mut count = 0usize;
            if pde.big == Some(target) {
                count = count.saturating_add(1);
            }
            if pde.small == Some(target) {
                count = count.saturating_add(1);
            }
            count
        }
        None => 0,
    }
}

/// Requires the selected PDE half to point at this model's PTE table.
fn require_parent_pte_table(
    tables: &KeplerPageTables<'_>,
    pde_index: u32,
) -> Result<(), PageTableError> {
    let bits = read_slot(&tables.pde, pde_index as usize)?;
    let decoded = kepler_pte::decode_pde(bits).ok_or(PageTableError::InvalidEntry)?;
    let kind = PdeHalfKind::for_page_size(tables.pte.spec.page_size)?;
    let existing = match kind {
        PdeHalfKind::Big => decoded.big,
        PdeHalfKind::Small => decoded.small,
    };
    let target = (tables.pte_phys, tables.pte_aperture);
    match existing {
        Some(value) if value == target => Ok(()),
        _ => Err(PageTableError::PdeConflict),
    }
}

/// Reads both PDE halves, decoding through `kepler_pte::decode_pde`.
pub fn pde_halves(table: &KeplerTable<'_>, index: usize) -> Result<PdeHalves, PageTableError> {
    require_depth(table, PDE_DEPTH)?;
    let bits = read_slot(table, index)?;
    let pde = kepler_pte::decode_pde(bits).ok_or(PageTableError::InvalidEntry)?;
    Ok(PdeHalves {
        big: pde.big.map(|(phys, aperture)| PdeHalf { phys, aperture }),
        small: pde.small.map(|(phys, aperture)| PdeHalf { phys, aperture }),
    })
}

/// Writes one PDE half, preserving the other half.
///
/// The new PDE is a single 64-bit store built by `kepler_pte::make_pde`, matching 470
/// `pde_write`/`pde_fill` (no separate clear-then-write). An occupied half is refused
/// unless `replace` is set. Returns the old entry.
pub fn write_pde_half(
    table: &mut KeplerTable<'_>,
    index: usize,
    kind: PdeHalfKind,
    half: PdeHalf,
    replace: bool,
) -> Result<u64, PageTableError> {
    require_depth(table, PDE_DEPTH)?;
    validate_pde_half(half)?;
    let old = read_slot(table, index)?;
    let decoded = kepler_pte::decode_pde(old).ok_or(PageTableError::InvalidEntry)?;
    let current = match kind {
        PdeHalfKind::Big => decoded.big,
        PdeHalfKind::Small => decoded.small,
    };
    if current.is_some() && !replace {
        return Err(PageTableError::EntryOccupied);
    }
    let (big, small) = match kind {
        PdeHalfKind::Big => (Some((half.phys, half.aperture)), decoded.small),
        PdeHalfKind::Small => (decoded.big, Some((half.phys, half.aperture))),
    };
    let new_entry =
        kepler_pte::make_pde(PDE_DEPTH, big, small).ok_or(PageTableError::InvalidPhys)?;
    write_entry(table, index, new_entry)?;
    Ok(old)
}

/// Writes the PDE big half (bits 31:0), preserving the small half.
pub fn write_pde_big_half(
    table: &mut KeplerTable<'_>,
    index: usize,
    half: PdeHalf,
    replace: bool,
) -> Result<u64, PageTableError> {
    write_pde_half(table, index, PdeHalfKind::Big, half, replace)
}

/// Writes the PDE small half (bits 63:32), preserving the big half.
pub fn write_pde_small_half(
    table: &mut KeplerTable<'_>,
    index: usize,
    half: PdeHalf,
    replace: bool,
) -> Result<u64, PageTableError> {
    write_pde_half(table, index, PdeHalfKind::Small, half, replace)
}

/// Clears one PDE half, preserving the other half (470 `pde_clear`/`host_pde_clear`
/// leaves the remaining half and writes the whole PDE once).
pub fn clear_pde_half(
    table: &mut KeplerTable<'_>,
    index: usize,
    kind: PdeHalfKind,
) -> Result<u64, PageTableError> {
    require_depth(table, PDE_DEPTH)?;
    let old = read_slot(table, index)?;
    let decoded = kepler_pte::decode_pde(old).ok_or(PageTableError::InvalidEntry)?;
    let (big, small) = match kind {
        PdeHalfKind::Big => (None, decoded.small),
        PdeHalfKind::Small => (decoded.big, None),
    };
    let new_entry =
        kepler_pte::make_pde(PDE_DEPTH, big, small).ok_or(PageTableError::InvalidPhys)?;
    write_entry(table, index, new_entry)?;
    Ok(old)
}

/// Writes an unmapped PDE (`make_pde` with both halves `NULL`), which is `0`.
///
/// Refuses to overwrite a mapped PDE unless `replace` is set. Returns the old entry.
pub fn write_unmapped_pde(
    table: &mut KeplerTable<'_>,
    index: usize,
    replace: bool,
) -> Result<u64, PageTableError> {
    require_depth(table, PDE_DEPTH)?;
    let old = read_slot(table, index)?;
    let decoded = kepler_pte::decode_pde(old).ok_or(PageTableError::InvalidEntry)?;
    if (decoded.big.is_some() || decoded.small.is_some()) && !replace {
        return Err(PageTableError::EntryOccupied);
    }
    let new_entry =
        kepler_pte::make_pde(PDE_DEPTH, None, None).ok_or(PageTableError::InvalidPhys)?;
    write_entry(table, index, new_entry)?;
    Ok(old)
}

/// Installs one PTE at `index` in a depth-1 table.
///
/// The PTE is encoded by P02's `kepler_pte::make_pte`. An occupied slot (anything that
/// does not decode as `Pte::Unmapped4K` or `Pte::UnmappedBig`; a fresh 470 PTE table is
/// zeroed even for big pages) is refused unless `replace` is set. Returns the old entry.
pub fn install_pte(
    table: &mut KeplerTable<'_>,
    index: usize,
    spec: PteSpec,
    replace: bool,
) -> Result<u64, PageTableError> {
    require_depth(table, PTE_DEPTH)?;
    let page_size = table.spec.page_size;
    let new_entry = encode_pte(spec, page_size)?;
    let old = read_slot(table, index)?;
    if !is_unmapped(old) && !replace {
        return Err(PageTableError::EntryOccupied);
    }
    write_entry(table, index, new_entry)?;
    Ok(old)
}

/// Unmaps one PTE by writing `unmapped_pte(page_size)` (`0` for 4 KiB, `PRIVILEGE` for
/// a big page). Idempotent; returns the old entry.
pub fn unmap_pte(table: &mut KeplerTable<'_>, index: usize) -> Result<u64, PageTableError> {
    require_depth(table, PTE_DEPTH)?;
    let new_entry = unmapped_for(table.spec.page_size)?;
    let old = read_slot(table, index)?;
    write_entry(table, index, new_entry)?;
    Ok(old)
}

/// Fills `count` consecutive slots from `start` with `value`, checking the whole range
/// before the first store.
pub fn fill_entries(
    table: &mut KeplerTable<'_>,
    start: usize,
    count: usize,
    value: u64,
) -> Result<(), PageTableError> {
    let end = start
        .checked_add(count)
        .ok_or(PageTableError::EntryIndexOutOfRange)?;
    if end > table.entries.len() {
        return Err(PageTableError::EntryIndexOutOfRange);
    }
    let mut i = start;
    while i < end {
        match table.entries.get_mut(i) {
            Some(slot) => *slot = value,
            None => return Err(PageTableError::EntryIndexOutOfRange),
        }
        i += 1;
    }
    Ok(())
}

fn page_offset(index: usize, page_size: u64) -> Result<u64, PageTableError> {
    let index_u64 = u64::try_from(index).map_err(|_| PageTableError::RangeCrossesTable)?;
    index_u64
        .checked_mul(page_size)
        .ok_or(PageTableError::VaOutOfRange)
}

fn range_last_offset(pages: usize, page_size: u64) -> Result<u64, PageTableError> {
    if pages == 0 {
        return Err(PageTableError::RangeEmpty);
    }
    page_offset(pages - 1, page_size)
}

fn check_pte_range(
    tables: &KeplerPageTables<'_>,
    va: u64,
    pages: usize,
) -> Result<u32, PageTableError> {
    let page_size = tables.pte.spec.page_size;
    let last_offset = range_last_offset(pages, page_size)?;
    let last_va = va
        .checked_add(last_offset)
        .ok_or(PageTableError::VaOutOfRange)?;
    let first_index = va_index(va, tables.pte.spec)?;
    let last_index = va_index(last_va, tables.pte.spec)?;
    let end = (first_index as usize)
        .checked_add(pages)
        .ok_or(PageTableError::RangeCrossesTable)?;
    if end > tables.pte.entries.len() || last_index as usize != end - 1 {
        return Err(PageTableError::RangeCrossesTable);
    }
    let pde_index = va_index(va, tables.pde.spec)?;
    let last_pde_index = va_index(last_va, tables.pde.spec)?;
    if pde_index != last_pde_index {
        return Err(PageTableError::RangeCrossesTable);
    }
    Ok(pde_index)
}

fn map_page_at(
    tables: &KeplerPageTables<'_>,
    request: MapRequest,
    page: usize,
) -> Result<(u32, u64, u64), PageTableError> {
    let page_size = tables.pte.spec.page_size;
    let offset = page_offset(page, page_size)?;
    let va = request
        .va
        .checked_add(offset)
        .ok_or(PageTableError::VaOutOfRange)?;
    let phys = request
        .phys
        .checked_add(offset)
        .ok_or(PageTableError::InvalidPhys)?;
    let index = va_index(va, tables.pte.spec)?;
    let old = read_slot(&tables.pte, index as usize)?;
    if !is_unmapped(old) && !request.replace {
        return Err(PageTableError::EntryOccupied);
    }
    let new_entry = encode_pte(
        PteSpec {
            aperture: request.aperture,
            phys,
            protection: request.protection,
            flags: request.flags,
        },
        page_size,
    )?;
    Ok((index, old, new_entry))
}

/// Builds a zero-side-effect mapping plan for `request.pages` pages.
///
/// The table slices are only read. The plan goes to `ops`; `Ok(n)` is the number of
/// ops written. If the target PDE half is absent (or points at another table and
/// `replace` is set), the plan has `n = pages + 1` with the PDE op first, then the PTE
/// ops in increasing VA order, matching 470 `write_gpu_state` + PTE writes. With the
/// PDE half already pointing at this PTE table, `n = pages`.
///
/// Any invalid input, alignment/conflict/capacity error leaves both the tables and the
/// `ops` buffer untouched. No `Vec` is allocated. Reusing this PTE table under another
/// PDE index is refused. When the PDE half already points at this PTE table the plan
/// has only PTE ops (`n = pages`), so the caller must keep that specific parent link
/// stable until `apply_ops`; `apply_ops` can verify that the table still has exactly one
/// parent reference, but cannot recover the intended PDE index from a PTE op alone.
pub fn build_map_ops(
    tables: &KeplerPageTables<'_>,
    request: MapRequest,
    ops: &mut [PageTableOp],
) -> Result<usize, PageTableError> {
    tables.require_geometry()?;
    let page_size = tables.pte.spec.page_size;
    let pde_index = check_pte_range(tables, request.va, request.pages)?;
    let pde_bits = read_slot(&tables.pde, pde_index as usize)?;
    let decoded = kepler_pte::decode_pde(pde_bits).ok_or(PageTableError::InvalidEntry)?;
    let half_kind = PdeHalfKind::for_page_size(page_size)?;
    let pte_half = PdeHalf {
        phys: tables.pte_phys,
        aperture: tables.pte_aperture,
    };
    validate_pde_half(pte_half)?;
    let existing = match half_kind {
        PdeHalfKind::Big => decoded.big,
        PdeHalfKind::Small => decoded.small,
    };
    // This PTE table may be referenced by only the selected PDE half; reusing it under
    // another PDE index (or the other half of the same index) would alias unrelated VAs.
    if count_parent_references(tables, Some((pde_index, half_kind))) != 0 {
        return Err(PageTableError::PdeConflict);
    }
    let need_pde_op = match existing {
        None => true,
        Some((phys, aperture)) if phys == pte_half.phys && aperture == pte_half.aperture => false,
        Some(_) => {
            if request.replace {
                true
            } else {
                return Err(PageTableError::PdeConflict);
            }
        }
    };
    let new_pde = if need_pde_op {
        let (big, small) = match half_kind {
            PdeHalfKind::Big => (Some((pte_half.phys, pte_half.aperture)), decoded.small),
            PdeHalfKind::Small => (decoded.big, Some((pte_half.phys, pte_half.aperture))),
        };
        Some(kepler_pte::make_pde(PDE_DEPTH, big, small).ok_or(PageTableError::InvalidPhys)?)
    } else {
        None
    };

    for i in 0..request.pages {
        let _ = map_page_at(tables, request, i)?;
    }

    let extra = if need_pde_op { 1usize } else { 0usize };
    let needed = request
        .pages
        .checked_add(extra)
        .ok_or(PageTableError::InsufficientCapacity)?;
    if ops.len() < needed {
        return Err(PageTableError::InsufficientCapacity);
    }

    let mut n = 0usize;
    if let Some(new_entry) = new_pde {
        let slot = ops.get_mut(n).ok_or(PageTableError::InsufficientCapacity)?;
        *slot = PageTableOp {
            level: PDE_LEVEL,
            entry_index: pde_index as usize,
            old_entry: pde_bits,
            new_entry,
        };
        n += 1;
    }
    for i in 0..request.pages {
        let (index, old, new_entry) = map_page_at(tables, request, i)?;
        let slot = ops.get_mut(n).ok_or(PageTableError::InsufficientCapacity)?;
        *slot = PageTableOp {
            level: PTE_LEVEL,
            entry_index: index as usize,
            old_entry: old,
            new_entry,
        };
        n += 1;
    }
    Ok(n)
}

/// Builds a zero-side-effect unmapping plan for `request.pages` pages.
///
/// Each op writes `unmapped_pte(page_size)` to one PTE slot; `n = pages`. No PDE op is
/// emitted (470 clears a freed table's parent PDE separately in `put_ptes`). Any error
/// leaves both tables and `ops` untouched. The selected PDE half must currently point at
/// this model's PTE table and be its only reference; an absent, mismatched or aliased
/// parent is refused. Use `unmap_pte` for a direct edit to a detached leaf.
pub fn build_unmap_ops(
    tables: &KeplerPageTables<'_>,
    request: UnmapRequest,
    ops: &mut [PageTableOp],
) -> Result<usize, PageTableError> {
    tables.require_geometry()?;
    let page_size = tables.pte.spec.page_size;
    let pde_index = check_pte_range(tables, request.va, request.pages)?;
    require_parent_pte_table(tables, pde_index)?;
    if count_parent_references(tables, None) != 1 {
        return Err(PageTableError::PdeConflict);
    }
    let new_entry = unmapped_for(page_size)?;
    if ops.len() < request.pages {
        return Err(PageTableError::InsufficientCapacity);
    }
    let mut n = 0usize;
    for i in 0..request.pages {
        let offset = page_offset(i, page_size)?;
        let va_i = request
            .va
            .checked_add(offset)
            .ok_or(PageTableError::VaOutOfRange)?;
        let index = va_index(va_i, tables.pte.spec)?;
        let old = read_slot(&tables.pte, index as usize)?;
        let slot = ops.get_mut(n).ok_or(PageTableError::InsufficientCapacity)?;
        *slot = PageTableOp {
            level: PTE_LEVEL,
            entry_index: index as usize,
            old_entry: old,
            new_entry,
        };
        n += 1;
    }
    Ok(n)
}

fn current_entry(
    tables: &KeplerPageTables<'_>,
    level: u8,
    index: usize,
) -> Result<u64, PageTableError> {
    let table = tables.table(level)?;
    table
        .entries
        .get(index)
        .copied()
        .ok_or(PageTableError::EntryIndexOutOfRange)
}

/// Applies `ops` in forward order, validating and writing one op at a time.
///
/// A stale op (current value not equal to `old_entry`) or a bad level/index returns an
/// error with [`PlanProgressError::completed`] equal to the number of ops already
/// applied; roll back that prefix with `rollback_ops_prefix(tables, ops, err.completed)`.
/// Repeated targets are allowed when each op's `old_entry` matches the value left by
/// the previous op (a sequential update of one slot); an inconsistent duplicate fails
/// at the later op with `StalePlan`.
///
/// The parent reference count is tracked in op order. A PDE op that would leave more
/// than one reference to this model's PTE table is rejected before it is written; a PTE
/// op requires exactly one current parent reference. This rejects two independently
/// built fresh plans that would alias the same PTE table under two PDE indices.
pub fn apply_ops(
    tables: &mut KeplerPageTables<'_>,
    ops: &[PageTableOp],
) -> Result<(), PlanProgressError> {
    tables
        .require_geometry()
        .map_err(|error| progress_err(error, 0))?;
    let mut parent_refs = count_parent_references(tables, None);
    for (completed, op) in ops.iter().enumerate() {
        let current = current_entry(tables, op.level, op.entry_index)
            .map_err(|error| progress_err(error, completed))?;
        if current != op.old_entry {
            return Err(progress_err(PageTableError::StalePlan, completed));
        }
        if op.level == PDE_LEVEL {
            let target = (tables.pte_phys, tables.pte_aperture);
            let old_refs = pde_entry_references(op.old_entry, target);
            let new_refs = pde_entry_references(op.new_entry, target);
            let next = parent_refs
                .checked_sub(old_refs)
                .ok_or_else(|| progress_err(PageTableError::PdeConflict, completed))?
                .checked_add(new_refs)
                .ok_or_else(|| progress_err(PageTableError::PdeConflict, completed))?;
            if next > 1 {
                return Err(progress_err(PageTableError::PdeConflict, completed));
            }
            parent_refs = next;
        } else if parent_refs != 1 {
            return Err(progress_err(PageTableError::PdeConflict, completed));
        }
        let table = tables
            .table_mut(op.level)
            .map_err(|error| progress_err(error, completed))?;
        write_entry(table, op.entry_index, op.new_entry)
            .map_err(|error| progress_err(error, completed))?;
    }
    Ok(())
}

/// Restores the first `applied` ops in strict reverse order, validating and writing one
/// op at a time, reporting the number of ops rolled back on failure.
///
/// This is the partial-rollback helper: after applying `ops[..applied]`, pass the same
/// prefix and count. `applied == 0` is a no-op. Rollback restores only the slots listed
/// in the plan; it does not recreate a parent PDE link that a caller cleared or changed.
/// On `Err(err)` (`StalePlan` or a bad level/index), `err.completed` ops have already
/// been rolled back from the tail of `ops[..applied]`; the remaining prefix to roll
/// back is `ops[..applied - err.completed]`, so calling
/// `rollback_ops_prefix(tables, ops, applied - err.completed)` resumes it.
pub fn rollback_ops_prefix(
    tables: &mut KeplerPageTables<'_>,
    ops: &[PageTableOp],
    applied: usize,
) -> Result<(), PlanProgressError> {
    tables
        .require_geometry()
        .map_err(|error| progress_err(error, 0))?;
    if applied > ops.len() {
        return Err(progress_err(PageTableError::InvalidOpCount, 0));
    }
    for (completed, op) in ops[..applied].iter().rev().enumerate() {
        let current = current_entry(tables, op.level, op.entry_index)
            .map_err(|error| progress_err(error, completed))?;
        if current != op.new_entry {
            return Err(progress_err(PageTableError::StalePlan, completed));
        }
        let table = tables
            .table_mut(op.level)
            .map_err(|error| progress_err(error, completed))?;
        write_entry(table, op.entry_index, op.old_entry)
            .map_err(|error| progress_err(error, completed))?;
    }
    Ok(())
}

/// Restores every op in strict reverse order. Equivalent to
/// [`rollback_ops_prefix`] with `applied == ops.len()`.
pub fn rollback_ops(
    tables: &mut KeplerPageTables<'_>,
    ops: &[PageTableOp],
) -> Result<(), PlanProgressError> {
    rollback_ops_prefix(tables, ops, ops.len())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::kepler_pte::{
        self, PAGE_128K, PAGE_4K, PAGE_64K, PDE_DEPTH, PTE_FLAGS_ACCESS_COUNTERS_DISABLED,
        PTE_FLAGS_CACHED,
    };
    use super::*;
    use crate::mmu::{Aperture, Protection};
    use std::vec::Vec;

    const PTE_PHYS: u64 = 0x1000_0000;
    const PTE_APERTURE: Aperture = Aperture::SystemCoherent;
    const MAP_PHYS: u64 = 0x2000_0000;

    fn vec_of(count: usize, value: u64) -> Vec<u64> {
        let mut values = Vec::new();
        values.resize(count, value);
        values
    }

    fn ops_of(count: usize) -> Vec<PageTableOp> {
        let sentinel = PageTableOp {
            level: 0xff,
            entry_index: usize::MAX,
            old_entry: 0x1111_1111_1111_1111,
            new_entry: 0x2222_2222_2222_2222,
        };
        let mut ops = Vec::new();
        ops.resize(count, sentinel);
        ops
    }

    fn assert_ops_sentinel(ops: &[PageTableOp]) {
        for op in ops {
            assert_eq!(op.level, 0xff);
            assert_eq!(op.entry_index, usize::MAX);
            assert_eq!(op.old_entry, 0x1111_1111_1111_1111);
            assert_eq!(op.new_entry, 0x2222_2222_2222_2222);
        }
    }

    fn buffers(page_size: u64, big_128k: bool, pte_fill: u64) -> (Vec<u64>, Vec<u64>) {
        let pde_spec = TableSpec::new(PDE_DEPTH, page_size, big_128k);
        let pte_spec = TableSpec::new(PTE_DEPTH, page_size, big_128k);
        (
            vec_of(pde_spec.entry_count().unwrap(), 0),
            vec_of(pte_spec.entry_count().unwrap(), pte_fill),
        )
    }

    fn pte_spec(phys: u64, aperture: Aperture, protection: Protection, flags: u8) -> PteSpec {
        PteSpec {
            aperture,
            phys,
            protection,
            flags,
        }
    }

    fn pte_bits(spec: PteSpec) -> u64 {
        kepler_pte::make_pte(spec.aperture, spec.phys, spec.protection, spec.flags).unwrap()
    }

    fn pde_bits(big: Option<PdeHalf>, small: Option<PdeHalf>) -> u64 {
        kepler_pte::make_pde(
            PDE_DEPTH,
            big.map(|half| (half.phys, half.aperture)),
            small.map(|half| (half.phys, half.aperture)),
        )
        .unwrap()
    }

    fn snapshot(tables: &KeplerPageTables<'_>) -> (Vec<u64>, Vec<u64>) {
        (
            tables.pde().entries().to_vec(),
            tables.pte().entries().to_vec(),
        )
    }

    fn assert_snapshot(tables: &KeplerPageTables<'_>, before: &(Vec<u64>, Vec<u64>)) {
        assert_eq!(tables.pde().entries(), before.0.as_slice());
        assert_eq!(tables.pte().entries(), before.1.as_slice());
    }

    fn install_pte_table_pde(tables: &mut KeplerPageTables<'_>, va: u64) {
        let pde_spec = tables.pde().spec();
        let index = va_index(va, pde_spec).unwrap() as usize;
        let kind = PdeHalfKind::for_page_size(tables.pte().spec().page_size()).unwrap();
        let half = PdeHalf {
            phys: tables.pte_phys(),
            aperture: tables.pte_aperture(),
        };
        write_pde_half(tables.pde_mut(), index, kind, half, false).unwrap();
    }

    fn check_vectors(spec: TableSpec, vectors: &[(u64, u32)]) {
        for &(va, expected) in vectors {
            assert_eq!(va_index(va, spec), Ok(expected), "va={va:#x}");
            assert_eq!(va_slot(va, spec), Ok(expected as usize), "va={va:#x}");
        }
    }

    fn assert_geometry(
        depth: u32,
        page_size: u64,
        big_128k: bool,
        bits: u32,
        count: usize,
        bytes: u64,
        per: u32,
        offset: u64,
        host: usize,
    ) {
        let spec = TableSpec::new(depth, page_size, big_128k);
        assert_eq!(spec.index_bits(), Some(bits));
        assert_eq!(spec.entry_count(), Some(count));
        assert_eq!(spec.table_bytes(), Some(bytes));
        assert_eq!(spec.entries_per_index(), Some(per));
        assert_eq!(spec.entry_offset(), Some(offset));
        assert_eq!(spec.host_entries_count(), Some(host));
    }

    #[test]
    fn geometry_matches_470_allocation_and_host_entries() {
        // 64 KiB big-page mode.
        assert_geometry(0, PAGE_4K, false, 14, 16_384, 131_072, 2, 1, 32_768);
        assert_geometry(0, PAGE_64K, false, 14, 16_384, 131_072, 2, 0, 32_768);
        assert_geometry(1, PAGE_4K, false, 14, 16_384, 131_072, 1, 0, 16_384);
        assert_geometry(1, PAGE_64K, false, 10, 1_024, 8_192, 1, 0, 1_024);
        // 128 KiB big-page mode.
        assert_geometry(0, PAGE_4K, true, 13, 8_192, 65_536, 2, 1, 16_384);
        assert_geometry(0, PAGE_128K, true, 13, 8_192, 65_536, 2, 0, 16_384);
        assert_geometry(1, PAGE_4K, true, 15, 32_768, 262_144, 1, 0, 32_768);
        assert_geometry(1, PAGE_128K, true, 10, 1_024, 8_192, 1, 0, 1_024);

        assert_eq!(
            TableSpec::new(2, PAGE_4K, false).validate(),
            Err(PageTableError::InvalidDepth)
        );
        assert_eq!(
            TableSpec::new(0, PAGE_128K, false).validate(),
            Err(PageTableError::InvalidPageSize)
        );
        assert_eq!(
            TableSpec::new(0, PAGE_64K, true).validate(),
            Err(PageTableError::InvalidPageSize)
        );
        assert_eq!(
            TableSpec::new(1, PAGE_128K, false).validate(),
            Err(PageTableError::InvalidPageSize)
        );
        // This model always knows the mapping page size; agnostic is not accepted.
        assert_eq!(
            TableSpec::new(0, kepler_pte::UVM_PAGE_SIZE_AGNOSTIC, false).validate(),
            Err(PageTableError::InvalidPageSize)
        );

        assert_eq!(PdeHalfKind::for_page_size(PAGE_4K), Ok(PdeHalfKind::Small));
        assert_eq!(PdeHalfKind::for_page_size(PAGE_64K), Ok(PdeHalfKind::Big));
        assert_eq!(PdeHalfKind::for_page_size(PAGE_128K), Ok(PdeHalfKind::Big));
        assert_eq!(
            PdeHalfKind::for_page_size(0),
            Err(PageTableError::InvalidPageSize)
        );
        assert_eq!(
            PdeHalfKind::for_page_size(1 << 15),
            Err(PageTableError::InvalidPageSize)
        );

        // Host entries[] slot (uvm_mmu.c index_to_entry) is not the GPU slot.
        let d0_4k = TableSpec::new(0, PAGE_4K, false);
        let d0_64k = TableSpec::new(0, PAGE_64K, false);
        let d1_4k = TableSpec::new(1, PAGE_4K, false);
        assert_eq!(host_entry_slot(5, d0_4k), Ok(11));
        assert_eq!(host_entry_slot(5, d0_64k), Ok(10));
        assert_eq!(host_entry_slot(5, d1_4k), Ok(5));
        assert_eq!(va_slot(5u64 << 26, d0_4k), Ok(5));
        assert_eq!(va_slot(5u64 << 26, d0_64k), Ok(5));
        assert_eq!(
            host_entry_slot(16_384, d1_4k),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            host_entry_slot(16_384, d0_4k),
            Err(PageTableError::EntryIndexOutOfRange)
        );
    }

    #[test]
    fn index_vectors_match_470_index_bits() {
        // Python-computed from the 470 formulas:
        // 64K mode depth0: (va >> 26) & 0x3fff; depth1 4K: (va >> 12) & 0x3fff;
        // depth1 64K: (va >> 16) & 0x3ff.
        // 128K mode depth0: (va >> 27) & 0x1fff; depth1 4K: (va >> 12) & 0x7fff;
        // depth1 128K: (va >> 17) & 0x3ff.
        let v4_64_d0: [(u64, u32); 11] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0000_1000, 0x0),
            (0x0000_0001_0000, 0x0),
            (0x0000_0002_0000, 0x0),
            (0x0000_0200_0000, 0x0),
            (0x0000_0400_0000, 0x1),
            (0x0000_0400_1000, 0x1),
            (0x0000_0080_0000_0000, 0x2000),
            (0x0000_00ff_ffff_f000, 0x3fff),
            (0x0000_0008_0000_0000, 0x200),
            (0x0000_0010_0000_0000, 0x400),
        ];
        let v4_64_d1: [(u64, u32); 11] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0000_1000, 0x1),
            (0x0000_0001_0000, 0x10),
            (0x0000_0002_0000, 0x20),
            (0x0000_0200_0000, 0x2000),
            (0x0000_0400_0000, 0x0),
            (0x0000_0400_1000, 0x1),
            (0x0000_0080_0000_0000, 0x0),
            (0x0000_00ff_ffff_f000, 0x3fff),
            (0x0000_0008_0000_0000, 0x0),
            (0x0000_0010_0000_0000, 0x0),
        ];
        let v64_64_d0: [(u64, u32); 9] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0001_0000, 0x0),
            (0x0000_0002_0000, 0x0),
            (0x0000_0200_0000, 0x0),
            (0x0000_0400_0000, 0x1),
            (0x0000_0080_0000_0000, 0x2000),
            (0x0000_00ff_ffff_0000, 0x3fff),
            (0x0000_0008_0000_0000, 0x200),
            (0x0000_0010_0000_0000, 0x400),
        ];
        let v64_64_d1: [(u64, u32); 9] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0001_0000, 0x1),
            (0x0000_0002_0000, 0x2),
            (0x0000_0200_0000, 0x200),
            (0x0000_0400_0000, 0x0),
            (0x0000_0080_0000_0000, 0x0),
            (0x0000_00ff_ffff_0000, 0x3ff),
            (0x0000_0008_0000_0000, 0x0),
            (0x0000_0010_0000_0000, 0x0),
        ];
        let v4_128_d0: [(u64, u32); 11] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0000_1000, 0x0),
            (0x0000_0001_0000, 0x0),
            (0x0000_0002_0000, 0x0),
            (0x0000_0200_0000, 0x0),
            (0x0000_0400_0000, 0x0),
            (0x0000_0400_1000, 0x0),
            (0x0000_0080_0000_0000, 0x1000),
            (0x0000_00ff_ffff_f000, 0x1fff),
            (0x0000_0008_0000_0000, 0x100),
            (0x0000_0010_0000_0000, 0x200),
        ];
        let v4_128_d1: [(u64, u32); 11] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0000_1000, 0x1),
            (0x0000_0001_0000, 0x10),
            (0x0000_0002_0000, 0x20),
            (0x0000_0200_0000, 0x2000),
            (0x0000_0400_0000, 0x4000),
            (0x0000_0400_1000, 0x4001),
            (0x0000_0080_0000_0000, 0x0),
            (0x0000_00ff_ffff_f000, 0x7fff),
            (0x0000_0008_0000_0000, 0x0),
            (0x0000_0010_0000_0000, 0x0),
        ];
        let v128_128_d0: [(u64, u32); 7] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0002_0000, 0x0),
            (0x0000_0400_0000, 0x0),
            (0x0000_0080_0000_0000, 0x1000),
            (0x0000_00ff_fffe_0000, 0x1fff),
            (0x0000_0008_0000_0000, 0x100),
            (0x0000_0010_0000_0000, 0x200),
        ];
        let v128_128_d1: [(u64, u32); 7] = [
            (0x0000_0000_0000, 0x0),
            (0x0000_0002_0000, 0x1),
            (0x0000_0400_0000, 0x200),
            (0x0000_0080_0000_0000, 0x0),
            (0x0000_00ff_fffe_0000, 0x3ff),
            (0x0000_0008_0000_0000, 0x0),
            (0x0000_0010_0000_0000, 0x0),
        ];

        check_vectors(TableSpec::new(0, PAGE_4K, false), &v4_64_d0);
        check_vectors(TableSpec::new(1, PAGE_4K, false), &v4_64_d1);
        check_vectors(TableSpec::new(0, PAGE_64K, false), &v64_64_d0);
        check_vectors(TableSpec::new(1, PAGE_64K, false), &v64_64_d1);
        check_vectors(TableSpec::new(0, PAGE_4K, true), &v4_128_d0);
        check_vectors(TableSpec::new(1, PAGE_4K, true), &v4_128_d1);
        check_vectors(TableSpec::new(0, PAGE_128K, true), &v128_128_d0);
        check_vectors(TableSpec::new(1, PAGE_128K, true), &v128_128_d1);
    }

    #[test]
    fn table_length_is_exact_gpu_slot_count() {
        let spec = TableSpec::new(1, PAGE_4K, false);
        let count = spec.entry_count().unwrap();
        let mut exact = vec_of(count, 0);
        assert!(KeplerTable::new(&mut exact, spec).is_ok());

        let mut short = vec_of(count - 1, 0xaa);
        assert_eq!(
            KeplerTable::new(&mut short, spec).err(),
            Some(PageTableError::InvalidTableLength)
        );
        assert!(short.iter().all(|&value| value == 0xaa));

        let mut empty: [u64; 0] = [];
        assert_eq!(
            KeplerTable::new(&mut empty, spec).err(),
            Some(PageTableError::InvalidTableLength)
        );

        let mut long = vec_of(count + 1, 0xbb);
        assert_eq!(
            KeplerTable::new(&mut long, spec).err(),
            Some(PageTableError::InvalidTableLength)
        );
        assert!(long.iter().all(|&value| value == 0xbb));

        let spec_128 = TableSpec::new(1, PAGE_4K, true);
        let mut mode_mismatch = vec_of(count, 0xcc);
        assert_eq!(
            KeplerTable::new(&mut mode_mismatch, spec_128).err(),
            Some(PageTableError::InvalidTableLength)
        );
        assert!(mode_mismatch.iter().all(|&value| value == 0xcc));

        // Host entries[] count (2 * 16384) is not the GPU slot count.
        let d0 = TableSpec::new(0, PAGE_4K, false);
        assert_eq!(d0.entry_count(), Some(16_384));
        assert_eq!(d0.host_entries_count(), Some(32_768));
        let mut host_sized = vec_of(32_768, 0xdd);
        assert_eq!(
            KeplerTable::new(&mut host_sized, d0).err(),
            Some(PageTableError::InvalidTableLength)
        );
        assert!(host_sized.iter().all(|&value| value == 0xdd));
    }

    #[test]
    fn va_rejections_do_not_touch_table() {
        let spec4 = TableSpec::new(1, PAGE_4K, false);
        let count = spec4.entry_count().unwrap();
        let mut buf = vec_of(count, 0x1111_2222_3333_4444);
        let mut table = KeplerTable::new(&mut buf, spec4).unwrap();
        let before = table.entries().to_vec();

        assert_eq!(va_index(0x1001, spec4), Err(PageTableError::UnalignedVa));
        assert_eq!(
            va_index(0x1000, TableSpec::new(1, PAGE_64K, false)),
            Err(PageTableError::UnalignedVa)
        );
        assert_eq!(
            va_index(0x10000, TableSpec::new(1, PAGE_128K, true)),
            Err(PageTableError::UnalignedVa)
        );
        assert_eq!(va_index(1 << 40, spec4), Err(PageTableError::VaOutOfRange));
        assert_eq!(
            va_index((1 << 40) + 0x1000, spec4),
            Err(PageTableError::VaOutOfRange)
        );
        assert_eq!(va_index(0x0000_00ff_ffff_f000, spec4), Ok(0x3fff));
        assert_eq!(
            slot_for_index(count as u32, spec4),
            Err(PageTableError::EntryIndexOutOfRange)
        );

        assert_eq!(
            read_slot(&table, count),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            install_pte(
                &mut table,
                count,
                pte_spec(PTE_PHYS, Aperture::Video, Protection::ReadWrite, 0),
                false
            ),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            unmap_pte(&mut table, count),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, count, 1, 0),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, usize::MAX, 1, 0),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, 0, count + 1, 0),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(table.entries(), before.as_slice());

        let pde_spec = TableSpec::new(0, PAGE_4K, false);
        let mut pde_buf = vec_of(pde_spec.entry_count().unwrap(), 0);
        let mut pde = KeplerTable::new(&mut pde_buf, pde_spec).unwrap();
        let pde_before = pde.entries().to_vec();
        assert_eq!(
            pde_halves(&pde, 16_384),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            write_unmapped_pde(&mut pde, 16_384, false),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(pde.entries(), pde_before.as_slice());
    }

    #[test]
    fn pde_big_small_both_and_unmapped_readback() {
        let spec = TableSpec::new(0, PAGE_4K, false);
        let mut buf = vec_of(spec.entry_count().unwrap(), 0);
        let mut table = KeplerTable::new(&mut buf, spec).unwrap();
        let big = PdeHalf {
            phys: 0x1000_0000,
            aperture: Aperture::Video,
        };
        let small = PdeHalf {
            phys: 0x2000_0000,
            aperture: Aperture::SystemCoherent,
        };

        assert_eq!(write_pde_big_half(&mut table, 1, big, false), Ok(0));
        assert_eq!(table.entries()[1], pde_bits(Some(big), None));
        assert_eq!(
            pde_halves(&table, 1),
            Ok(PdeHalves {
                big: Some(big),
                small: None
            })
        );

        assert_eq!(write_pde_small_half(&mut table, 2, small, false), Ok(0));
        assert_eq!(table.entries()[2], pde_bits(None, Some(small)));
        assert_eq!(
            pde_halves(&table, 2),
            Ok(PdeHalves {
                big: None,
                small: Some(small)
            })
        );

        assert_eq!(write_pde_big_half(&mut table, 3, big, false), Ok(0));
        let big_only = table.entries()[3];
        assert_eq!(
            write_pde_small_half(&mut table, 3, small, false),
            Ok(big_only)
        );
        let both = pde_bits(Some(big), Some(small));
        assert_eq!(table.entries()[3], both);
        assert_eq!(
            pde_halves(&table, 3),
            Ok(PdeHalves {
                big: Some(big),
                small: Some(small)
            })
        );

        assert_eq!(
            write_unmapped_pde(&mut table, 3, false),
            Err(PageTableError::EntryOccupied)
        );
        assert_eq!(table.entries()[3], both);
        assert_eq!(write_unmapped_pde(&mut table, 3, true), Ok(both));
        assert_eq!(table.entries()[3], 0);
        assert_eq!(
            pde_halves(&table, 3),
            Ok(PdeHalves {
                big: None,
                small: None
            })
        );
        assert_eq!(write_unmapped_pde(&mut table, 4, false), Ok(0));
        assert_eq!(table.entries()[4], 0);

        assert_eq!(write_pde_big_half(&mut table, 5, big, false), Ok(0));
        assert_eq!(
            write_pde_small_half(&mut table, 5, small, false),
            Ok(pde_bits(Some(big), None))
        );
        assert_eq!(clear_pde_half(&mut table, 5, PdeHalfKind::Big), Ok(both));
        assert_eq!(table.entries()[5], pde_bits(None, Some(small)));
        assert_eq!(
            clear_pde_half(&mut table, 5, PdeHalfKind::Small),
            Ok(pde_bits(None, Some(small)))
        );
        assert_eq!(table.entries()[5], 0);

        assert_eq!(
            write_pde_big_half(&mut table, 1, small, false),
            Err(PageTableError::EntryOccupied)
        );
        assert_eq!(table.entries()[1], pde_bits(Some(big), None));
        assert_eq!(
            write_pde_big_half(&mut table, 1, small, true),
            Ok(pde_bits(Some(big), None))
        );
        assert_eq!(table.entries()[1], pde_bits(Some(small), None));

        let invalid = [
            (
                PdeHalf {
                    phys: 0x1001,
                    aperture: Aperture::Video,
                },
                PageTableError::UnalignedPhys,
            ),
            (
                PdeHalf {
                    phys: 0x20_0000_0000,
                    aperture: Aperture::Video,
                },
                PageTableError::InvalidPhys,
            ),
            (
                PdeHalf {
                    phys: 0x1000_0000,
                    aperture: Aperture::Peer(0),
                },
                PageTableError::InvalidAperture,
            ),
            (
                PdeHalf {
                    phys: 0x1000_0000,
                    aperture: Aperture::SystemNonCoherent,
                },
                PageTableError::InvalidAperture,
            ),
        ];
        for (half, expected) in invalid {
            assert_eq!(
                write_pde_big_half(&mut table, 6, half, false),
                Err(expected)
            );
            assert_eq!(table.entries()[6], 0);
        }

        // 128 KiB mode has the same one-u64 PDE layout with 2^13 slots.
        let spec_128 = TableSpec::new(0, PAGE_128K, true);
        let mut buf_128 = vec_of(spec_128.entry_count().unwrap(), 0);
        let mut table_128 = KeplerTable::new(&mut buf_128, spec_128).unwrap();
        assert_eq!(write_pde_big_half(&mut table_128, 0, big, false), Ok(0));
        assert_eq!(
            write_pde_small_half(&mut table_128, 0, small, false),
            Ok(pde_bits(Some(big), None))
        );
        assert_eq!(table_128.entries()[0], both);
        assert_eq!(
            pde_halves(&table_128, 0),
            Ok(PdeHalves {
                big: Some(big),
                small: Some(small)
            })
        );
    }

    #[test]
    fn pte_install_and_unmap_4k_and_big() {
        let spec = TableSpec::new(1, PAGE_4K, false);
        let mut buf = vec_of(spec.entry_count().unwrap(), 0);
        let mut table = KeplerTable::new(&mut buf, spec).unwrap();
        let a = pte_spec(
            0x1000_0000,
            Aperture::Video,
            Protection::ReadWrite,
            PTE_FLAGS_CACHED,
        );
        let a_bits = pte_bits(a);
        assert_eq!(install_pte(&mut table, 7, a, false), Ok(0));
        assert_eq!(table.entries()[7], a_bits);
        let b = pte_spec(0x2000_0000, Aperture::Video, Protection::ReadWrite, 0);
        assert_eq!(
            install_pte(&mut table, 7, b, false),
            Err(PageTableError::EntryOccupied)
        );
        assert_eq!(table.entries()[7], a_bits);
        let b_bits = pte_bits(b);
        assert_eq!(install_pte(&mut table, 7, b, true), Ok(a_bits));
        assert_eq!(table.entries()[7], b_bits);
        assert_eq!(unmap_pte(&mut table, 7), Ok(b_bits));
        assert_eq!(table.entries()[7], 0);
        assert_eq!(unmap_pte(&mut table, 7), Ok(0));
        assert_eq!(install_pte(&mut table, 7, a, false), Ok(0));

        // 4 KiB in 128 KiB mode uses a 15-bit PTE index and still unmaps to 0.
        let spec_128 = TableSpec::new(1, PAGE_4K, true);
        let mut buf_128 = vec_of(spec_128.entry_count().unwrap(), 0);
        let mut table_128 = KeplerTable::new(&mut buf_128, spec_128).unwrap();
        assert_eq!(install_pte(&mut table_128, 0x4000, a, false), Ok(0));
        assert_eq!(table_128.entries()[0x4000], a_bits);
        assert_eq!(unmap_pte(&mut table_128, 0x4000), Ok(a_bits));
        assert_eq!(table_128.entries()[0x4000], 0);

        // Big pages: a fresh 470 PTE table is zeroed, so both 0 and PRIVILEGE are
        // empty; unmap writes the HAL big-page value 2.
        for (page_size, big_128k) in [(PAGE_64K, false), (PAGE_128K, true)] {
            let spec_big = TableSpec::new(1, page_size, big_128k);
            let mut buf_big = vec_of(spec_big.entry_count().unwrap(), 0);
            let mut table_big = KeplerTable::new(&mut buf_big, spec_big).unwrap();
            let big_pte = pte_spec(
                0x2000_0000,
                Aperture::SystemCoherent,
                Protection::ReadOnly,
                0,
            );
            let big_bits = pte_bits(big_pte);
            assert_eq!(install_pte(&mut table_big, 3, big_pte, false), Ok(0));
            assert_eq!(table_big.entries()[3], big_bits);
            assert_eq!(unmap_pte(&mut table_big, 3), Ok(big_bits));
            assert_eq!(table_big.entries()[3], 2);
            assert_eq!(install_pte(&mut table_big, 3, big_pte, false), Ok(2));
            assert_eq!(table_big.entries()[3], big_bits);
            // 0 (Unmapped4K) is also an empty big slot.
            assert_eq!(fill_entries(&mut table_big, 4, 1, 0), Ok(()));
            assert_eq!(install_pte(&mut table_big, 4, big_pte, false), Ok(0));
            assert_eq!(table_big.entries()[4], big_bits);
            // A valid big PTE is a conflict without replace.
            assert_eq!(
                install_pte(&mut table_big, 4, big_pte, false),
                Err(PageTableError::EntryOccupied)
            );
        }

        // Alignment, aperture, flags and physical width checks leave the table alone.
        let mut buf2 = vec_of(spec.entry_count().unwrap(), 0x9999);
        let mut table2 = KeplerTable::new(&mut buf2, spec).unwrap();
        let before = table2.entries().to_vec();
        let invalid = [
            (
                pte_spec(0x1001, Aperture::Video, Protection::ReadWrite, 0),
                PageTableError::UnalignedPhys,
            ),
            (
                pte_spec(0x20_0000_0000, Aperture::Video, Protection::ReadWrite, 0),
                PageTableError::InvalidPhys,
            ),
            (
                pte_spec(
                    0x100_0000_0000,
                    Aperture::SystemCoherent,
                    Protection::ReadWrite,
                    0,
                ),
                PageTableError::InvalidPhys,
            ),
            (
                pte_spec(
                    0x1000_0000,
                    Aperture::SystemNonCoherent,
                    Protection::ReadWrite,
                    0,
                ),
                PageTableError::InvalidAperture,
            ),
            (
                pte_spec(0x1000_0000, Aperture::Peer(8), Protection::ReadWrite, 0),
                PageTableError::InvalidAperture,
            ),
            (
                pte_spec(0x1000_0000, Aperture::Video, Protection::ReadWrite, 4),
                PageTableError::InvalidFlags,
            ),
        ];
        for (bad, expected) in invalid {
            assert_eq!(install_pte(&mut table2, 0, bad, false), Err(expected));
            assert_eq!(table2.entries(), before.as_slice());
        }
        assert_eq!(
            install_pte(
                &mut table2,
                0,
                pte_spec(0x1000_0000, Aperture::Peer(7), Protection::ReadWrite, 0),
                true
            ),
            Ok(0x9999)
        );
        assert_eq!(
            install_pte(
                &mut table2,
                1,
                pte_spec(
                    0x1000_0000,
                    Aperture::Video,
                    Protection::ReadWrite,
                    PTE_FLAGS_CACHED | PTE_FLAGS_ACCESS_COUNTERS_DISABLED
                ),
                true
            ),
            Ok(0x9999)
        );
        assert_eq!(
            install_pte(&mut table2, 16_384, a, false),
            Err(PageTableError::EntryIndexOutOfRange)
        );

        // 64K big table rejects a 4K-aligned but not 64K-aligned physical address.
        let spec_64k = TableSpec::new(1, PAGE_64K, false);
        let mut buf_64k = vec_of(spec_64k.entry_count().unwrap(), 0);
        let mut table_64k = KeplerTable::new(&mut buf_64k, spec_64k).unwrap();
        assert_eq!(
            install_pte(
                &mut table_64k,
                0,
                pte_spec(0x1000, Aperture::Video, Protection::ReadWrite, 0),
                false
            ),
            Err(PageTableError::UnalignedPhys)
        );
        assert_eq!(
            install_pte(
                &mut table_64k,
                0,
                pte_spec(0x10000, Aperture::Video, Protection::ReadWrite, 0),
                false
            ),
            Ok(0)
        );

        // 128K big table rejects 64K-only alignment.
        let spec_128k = TableSpec::new(1, PAGE_128K, true);
        let mut buf_128k = vec_of(spec_128k.entry_count().unwrap(), 0);
        let mut table_128k = KeplerTable::new(&mut buf_128k, spec_128k).unwrap();
        assert_eq!(
            install_pte(
                &mut table_128k,
                0,
                pte_spec(0x10000, Aperture::Video, Protection::ReadWrite, 0),
                false
            ),
            Err(PageTableError::UnalignedPhys)
        );
        assert_eq!(
            install_pte(
                &mut table_128k,
                0,
                pte_spec(0x20000, Aperture::Video, Protection::ReadWrite, 0),
                false
            ),
            Ok(0)
        );

        // Depth mismatch is refused without writes.
        let pde_spec = TableSpec::new(0, PAGE_4K, false);
        let mut pde_buf = vec_of(pde_spec.entry_count().unwrap(), 0);
        let mut pde = KeplerTable::new(&mut pde_buf, pde_spec).unwrap();
        assert_eq!(
            install_pte(&mut pde, 0, a, false),
            Err(PageTableError::InvalidDepth)
        );
        assert_eq!(unmap_pte(&mut pde, 0), Err(PageTableError::InvalidDepth));
        assert_eq!(
            write_pde_half(
                &mut table,
                0,
                PdeHalfKind::Big,
                PdeHalf {
                    phys: PTE_PHYS,
                    aperture: Aperture::Video
                },
                false
            ),
            Err(PageTableError::InvalidDepth)
        );
        assert_eq!(
            clear_pde_half(&mut table, 0, PdeHalfKind::Big),
            Err(PageTableError::InvalidDepth)
        );
        assert_eq!(
            write_unmapped_pde(&mut table, 0, false),
            Err(PageTableError::InvalidDepth)
        );
        assert_eq!(pde_halves(&table, 0), Err(PageTableError::InvalidDepth));
    }

    fn map_request(va: u64, pages: usize, phys: u64, replace: bool) -> MapRequest {
        MapRequest {
            va,
            pages,
            phys,
            aperture: Aperture::Video,
            protection: Protection::ReadWrite,
            flags: 0,
            replace,
        }
    }

    fn exercise_map(page_size: u64, big_128k: bool, va: u64, pages: usize, phys: u64) {
        let (mut pde, mut pte) = buffers(page_size, big_128k, 0);
        let mut tables = KeplerPageTables::new(
            &mut pde,
            &mut pte,
            page_size,
            big_128k,
            PTE_PHYS,
            PTE_APERTURE,
        )
        .unwrap();
        let before = snapshot(&tables);
        let mut ops = ops_of(pages + 1);
        let n = build_map_ops(&tables, map_request(va, pages, phys, false), &mut ops).unwrap();
        assert_eq!(n, pages + 1);
        assert_eq!(ops[0].level, PDE_LEVEL);
        assert_eq!(
            ops[0].entry_index,
            va_index(va, tables.pde().spec()).unwrap() as usize
        );
        assert_snapshot(&tables, &before);

        apply_ops(&mut tables, &ops[..n]).unwrap();
        let half = PdeHalf {
            phys: PTE_PHYS,
            aperture: PTE_APERTURE,
        };
        let expected_pde = match PdeHalfKind::for_page_size(page_size).unwrap() {
            PdeHalfKind::Big => pde_bits(Some(half), None),
            PdeHalfKind::Small => pde_bits(None, Some(half)),
        };
        assert_eq!(tables.pde().entries()[ops[0].entry_index], expected_pde);
        for i in 0..pages {
            let op = ops[1 + i];
            assert_eq!(op.level, PTE_LEVEL);
            let offset = page_offset(i, page_size).unwrap();
            let expected =
                kepler_pte::make_pte(Aperture::Video, phys + offset, Protection::ReadWrite, 0)
                    .unwrap();
            assert_eq!(tables.pte().entries()[op.entry_index], expected);
        }
        rollback_ops(&mut tables, &ops[..n]).unwrap();
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn map_plan_installs_pde_first_and_rolls_back_all_modes() {
        exercise_map(PAGE_4K, false, 0x400_0000, 4, MAP_PHYS);
        exercise_map(PAGE_4K, true, 0x400_0000, 4, MAP_PHYS);
        exercise_map(PAGE_64K, false, 0x200_0000, 3, MAP_PHYS);
        exercise_map(PAGE_128K, true, 0x400_0000, 3, MAP_PHYS);
    }

    fn exercise_existing_pde_map(page_size: u64, big_128k: bool, va: u64, pages: usize, phys: u64) {
        let (mut pde, mut pte) = buffers(page_size, big_128k, 0);
        let mut tables = KeplerPageTables::new(
            &mut pde,
            &mut pte,
            page_size,
            big_128k,
            PTE_PHYS,
            PTE_APERTURE,
        )
        .unwrap();
        install_pte_table_pde(&mut tables, va);
        let before = snapshot(&tables);
        let mut ops = ops_of(pages);
        let n = build_map_ops(&tables, map_request(va, pages, phys, false), &mut ops).unwrap();
        assert_eq!(n, pages);
        for op in &ops[..n] {
            assert_eq!(op.level, PTE_LEVEL);
        }
        assert_snapshot(&tables, &before);
        apply_ops(&mut tables, &ops[..n]).unwrap();
        for (i, op) in ops.iter().take(pages).enumerate() {
            let offset = page_offset(i, page_size).unwrap();
            let expected =
                kepler_pte::make_pte(Aperture::Video, phys + offset, Protection::ReadWrite, 0)
                    .unwrap();
            assert_eq!(tables.pte().entries()[op.entry_index], expected);
        }
        rollback_ops(&mut tables, &ops[..n]).unwrap();
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn map_plan_with_existing_pde_has_n_ops() {
        exercise_existing_pde_map(PAGE_4K, false, 0x400_0000, 4, MAP_PHYS);
        exercise_existing_pde_map(PAGE_4K, true, 0x400_0000, 4, MAP_PHYS);
        exercise_existing_pde_map(PAGE_64K, false, 0x200_0000, 3, MAP_PHYS);
        exercise_existing_pde_map(PAGE_128K, true, 0x400_0000, 3, MAP_PHYS);
    }

    fn exercise_pte_conflict(conflict_offset: usize) {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let first = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let existing = pte_spec(0x3000_0000, Aperture::Video, Protection::ReadWrite, 0);
        install_pte(tables.pte_mut(), first + conflict_offset, existing, false).unwrap();
        let before = snapshot(&tables);
        let mut ops = ops_of(4);
        assert_eq!(
            build_map_ops(&tables, map_request(va, 4, MAP_PHYS, false), &mut ops),
            Err(PageTableError::EntryOccupied)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);
    }

    #[test]
    fn plan_conflicts_leave_tables_and_ops_untouched() {
        exercise_pte_conflict(0);
        exercise_pte_conflict(2);
        exercise_pte_conflict(3);

        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        let pde_index = va_index(va, TableSpec::new(PDE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        write_pde_half(
            tables.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            PdeHalf {
                phys: 0x3000_0000,
                aperture: PTE_APERTURE,
            },
            false,
        )
        .unwrap();
        let before = snapshot(&tables);
        let mut ops = ops_of(5);
        assert_eq!(
            build_map_ops(&tables, map_request(va, 4, MAP_PHYS, false), &mut ops),
            Err(PageTableError::PdeConflict)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);

        let (mut pde2, mut pte2) = buffers(PAGE_4K, false, 0);
        let mut tables2 =
            KeplerPageTables::new(&mut pde2, &mut pte2, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        fill_entries(tables2.pde_mut(), pde_index, 1, u64::MAX).unwrap();
        let before2 = snapshot(&tables2);
        let mut ops2 = ops_of(5);
        assert_eq!(
            build_map_ops(&tables2, map_request(va, 4, MAP_PHYS, false), &mut ops2),
            Err(PageTableError::InvalidEntry)
        );
        assert_snapshot(&tables2, &before2);
        assert_ops_sentinel(&ops2);
    }

    fn expect_map_error(
        tables: &KeplerPageTables<'_>,
        request: MapRequest,
        ops: &mut [PageTableOp],
        expected: PageTableError,
    ) {
        let before = snapshot(tables);
        assert_eq!(build_map_ops(tables, request, ops), Err(expected));
        assert_snapshot(tables, &before);
        assert_ops_sentinel(ops);
    }

    fn expect_unmap_error(
        tables: &KeplerPageTables<'_>,
        request: UnmapRequest,
        ops: &mut [PageTableOp],
        expected: PageTableError,
    ) {
        let before = snapshot(tables);
        assert_eq!(build_unmap_ops(tables, request, ops), Err(expected));
        assert_snapshot(tables, &before);
        assert_ops_sentinel(ops);
    }

    #[test]
    fn plan_capacity_and_range_errors_leave_tables_and_ops_untouched() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);

        let mut ops3 = ops_of(3);
        expect_map_error(
            &tables,
            map_request(va, 4, MAP_PHYS, false),
            &mut ops3,
            PageTableError::InsufficientCapacity,
        );
        let mut ops1 = ops_of(1);
        expect_map_error(
            &tables,
            map_request(va, 0, MAP_PHYS, false),
            &mut ops1,
            PageTableError::RangeEmpty,
        );
        let mut ops_cross = ops_of(2);
        expect_map_error(
            &tables,
            map_request(0x03ff_f000, 2, MAP_PHYS, false),
            &mut ops_cross,
            PageTableError::RangeCrossesTable,
        );
        let mut ops_unaligned = ops_of(1);
        expect_map_error(
            &tables,
            map_request(0x1001, 1, MAP_PHYS, false),
            &mut ops_unaligned,
            PageTableError::UnalignedVa,
        );
        let mut ops_high = ops_of(1);
        expect_map_error(
            &tables,
            map_request(1 << 40, 1, MAP_PHYS, false),
            &mut ops_high,
            PageTableError::VaOutOfRange,
        );
        let mut ops_phys = ops_of(1);
        expect_map_error(
            &tables,
            map_request(va, 1, 0x1001, false),
            &mut ops_phys,
            PageTableError::UnalignedPhys,
        );
        let mut ops_phys_hi = ops_of(1);
        expect_map_error(
            &tables,
            map_request(va, 1, 0x20_0000_0000, false),
            &mut ops_phys_hi,
            PageTableError::InvalidPhys,
        );
        let mut ops_flags = ops_of(1);
        let mut bad_flags = map_request(va, 1, MAP_PHYS, false);
        bad_flags.flags = 4;
        expect_map_error(
            &tables,
            bad_flags,
            &mut ops_flags,
            PageTableError::InvalidFlags,
        );
        let mut ops_aperture = ops_of(1);
        let mut bad_aperture = map_request(va, 1, MAP_PHYS, false);
        bad_aperture.aperture = Aperture::SystemNonCoherent;
        expect_map_error(
            &tables,
            bad_aperture,
            &mut ops_aperture,
            PageTableError::InvalidAperture,
        );

        // A fresh PDE needs pages + 1 ops; a pages-sized buffer is too small.
        let (mut pde2, mut pte2) = buffers(PAGE_4K, false, 0);
        let tables2 =
            KeplerPageTables::new(&mut pde2, &mut pte2, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let mut ops4 = ops_of(4);
        expect_map_error(
            &tables2,
            map_request(va, 4, MAP_PHYS, false),
            &mut ops4,
            PageTableError::InsufficientCapacity,
        );

        let mut unmap_short = ops_of(1);
        expect_unmap_error(
            &tables,
            UnmapRequest { va, pages: 2 },
            &mut unmap_short,
            PageTableError::InsufficientCapacity,
        );
        let mut unmap_empty = ops_of(1);
        expect_unmap_error(
            &tables,
            UnmapRequest { va, pages: 0 },
            &mut unmap_empty,
            PageTableError::RangeEmpty,
        );
        let mut unmap_cross = ops_of(2);
        expect_unmap_error(
            &tables,
            UnmapRequest {
                va: 0x03ff_f000,
                pages: 2,
            },
            &mut unmap_cross,
            PageTableError::RangeCrossesTable,
        );
        let mut unmap_unaligned = ops_of(1);
        expect_unmap_error(
            &tables,
            UnmapRequest {
                va: 0x1001,
                pages: 1,
            },
            &mut unmap_unaligned,
            PageTableError::UnalignedVa,
        );
    }

    fn exercise_partial_rollback(
        page_size: u64,
        big_128k: bool,
        va: u64,
        pages: usize,
        phys: u64,
        fresh_pde: bool,
        applied: usize,
    ) {
        let (mut pde, mut pte) = buffers(page_size, big_128k, 0);
        let mut tables = KeplerPageTables::new(
            &mut pde,
            &mut pte,
            page_size,
            big_128k,
            PTE_PHYS,
            PTE_APERTURE,
        )
        .unwrap();
        if !fresh_pde {
            install_pte_table_pde(&mut tables, va);
        }
        let before = snapshot(&tables);
        let capacity = pages + if fresh_pde { 1 } else { 0 };
        let mut ops = ops_of(capacity);
        let n = build_map_ops(&tables, map_request(va, pages, phys, false), &mut ops).unwrap();
        assert_eq!(n, capacity);
        assert!(applied <= n);

        apply_ops(&mut tables, &ops[..applied]).unwrap();
        for (i, op) in ops[..n].iter().enumerate() {
            let entries = match op.level {
                PDE_LEVEL => tables.pde().entries(),
                PTE_LEVEL => tables.pte().entries(),
                _ => panic!("unexpected level"),
            };
            let expected = if i < applied {
                op.new_entry
            } else {
                op.old_entry
            };
            assert_eq!(entries[op.entry_index], expected);
        }
        rollback_ops_prefix(&mut tables, &ops, applied).unwrap();
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn partial_rollback_restores_snapshot_at_every_prefix() {
        for applied in 0..=4 {
            exercise_partial_rollback(PAGE_4K, false, 0x400_0000, 4, MAP_PHYS, false, applied);
            exercise_partial_rollback(PAGE_4K, true, 0x400_0000, 4, MAP_PHYS, false, applied);
        }
        for applied in 0..=5 {
            exercise_partial_rollback(PAGE_4K, false, 0x400_0000, 4, MAP_PHYS, true, applied);
            exercise_partial_rollback(PAGE_4K, true, 0x400_0000, 4, MAP_PHYS, true, applied);
        }
        for applied in 0..=4 {
            exercise_partial_rollback(PAGE_64K, false, 0x200_0000, 3, MAP_PHYS, true, applied);
            exercise_partial_rollback(PAGE_128K, true, 0x400_0000, 3, MAP_PHYS, true, applied);
        }
    }

    fn exercise_unmap(page_size: u64, big_128k: bool, va: u64, pages: usize, phys: u64) {
        let fill = kepler_pte::unmapped_pte(page_size).unwrap();
        let (mut pde, mut pte) = buffers(page_size, big_128k, fill);
        let mut tables = KeplerPageTables::new(
            &mut pde,
            &mut pte,
            page_size,
            big_128k,
            PTE_PHYS,
            PTE_APERTURE,
        )
        .unwrap();
        install_pte_table_pde(&mut tables, va);
        let pte_geometry = TableSpec::new(PTE_DEPTH, page_size, big_128k);
        for i in 0..pages {
            let offset = page_offset(i, page_size).unwrap();
            let index = va_index(va + offset, pte_geometry).unwrap() as usize;
            let spec = pte_spec(phys + offset, Aperture::Video, Protection::ReadWrite, 0);
            install_pte(tables.pte_mut(), index, spec, false).unwrap();
        }
        let before = snapshot(&tables);
        let mut ops = ops_of(pages);
        let n = build_unmap_ops(&tables, UnmapRequest { va, pages }, &mut ops).unwrap();
        assert_eq!(n, pages);
        for (i, op) in ops.iter().take(pages).enumerate() {
            let offset = page_offset(i, page_size).unwrap();
            let expected_old = pte_bits(pte_spec(
                phys + offset,
                Aperture::Video,
                Protection::ReadWrite,
                0,
            ));
            assert_eq!(op.level, PTE_LEVEL);
            assert_eq!(op.old_entry, expected_old);
            assert_eq!(op.new_entry, fill);
        }
        assert_snapshot(&tables, &before);
        apply_ops(&mut tables, &ops[..n]).unwrap();
        for op in &ops[..n] {
            assert_eq!(tables.pte().entries()[op.entry_index], fill);
        }
        rollback_ops(&mut tables, &ops[..n]).unwrap();
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn unmap_plan_writes_hal_unmapped_and_rolls_back() {
        exercise_unmap(PAGE_4K, false, 0x400_0000, 4, MAP_PHYS);
        exercise_unmap(PAGE_4K, true, 0x400_0000, 4, MAP_PHYS);
        exercise_unmap(PAGE_64K, false, 0x200_0000, 3, MAP_PHYS);
        exercise_unmap(PAGE_128K, true, 0x400_0000, 3, MAP_PHYS);
    }

    #[test]
    fn unmapped_values_are_zero_for_4k_and_privilege_for_big() {
        assert_eq!(kepler_pte::unmapped_pte(PAGE_4K), Some(0));
        assert_eq!(kepler_pte::unmapped_pte(PAGE_64K), Some(2));
        assert_eq!(kepler_pte::unmapped_pte(PAGE_128K), Some(2));

        let spec4 = TableSpec::new(1, PAGE_4K, false);
        let mut buf4 = vec_of(spec4.entry_count().unwrap(), 0);
        let mut table4 = KeplerTable::new(&mut buf4, spec4).unwrap();
        let p = pte_spec(PTE_PHYS, Aperture::Video, Protection::ReadWrite, 0);
        let p_bits = pte_bits(p);
        assert_eq!(install_pte(&mut table4, 0, p, false), Ok(0));
        assert_eq!(unmap_pte(&mut table4, 0), Ok(p_bits));
        assert_eq!(table4.entries()[0], 0);

        let spec_big = TableSpec::new(1, PAGE_64K, false);
        let mut buf_big = vec_of(spec_big.entry_count().unwrap(), 0);
        let mut table_big = KeplerTable::new(&mut buf_big, spec_big).unwrap();
        assert_eq!(install_pte(&mut table_big, 0, p, false), Ok(0));
        assert_eq!(unmap_pte(&mut table_big, 0), Ok(p_bits));
        assert_eq!(table_big.entries()[0], 2);
    }

    #[test]
    fn fill_entries_checks_bounds_before_writing() {
        let spec = TableSpec::new(1, PAGE_4K, false);
        let count = spec.entry_count().unwrap();
        let mut buf = vec_of(count, 0);
        let mut table = KeplerTable::new(&mut buf, spec).unwrap();
        assert_eq!(fill_entries(&mut table, 10, 5, 0x1234), Ok(()));
        for (i, &value) in table.entries().iter().enumerate() {
            let expected = if (10..15).contains(&i) { 0x1234 } else { 0 };
            assert_eq!(value, expected);
        }
        assert_eq!(fill_entries(&mut table, 0, count, 0x55), Ok(()));
        assert!(table.entries().iter().all(|&value| value == 0x55));
        assert_eq!(fill_entries(&mut table, count, 0, 0x66), Ok(()));
        assert!(table.entries().iter().all(|&value| value == 0x55));
        let before = table.entries().to_vec();
        assert_eq!(
            fill_entries(&mut table, count, 1, 0x66),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, count - 1, 2, 0x66),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, usize::MAX, 1, 0x66),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(
            fill_entries(&mut table, 0, count + 1, 0x66),
            Err(PageTableError::EntryIndexOutOfRange)
        );
        assert_eq!(table.entries(), before.as_slice());

        let pde_spec = TableSpec::new(0, PAGE_4K, false);
        let mut pde_buf = vec_of(pde_spec.entry_count().unwrap(), 0);
        let mut pde = KeplerTable::new(&mut pde_buf, pde_spec).unwrap();
        assert_eq!(fill_entries(&mut pde, 2, 3, 0x77), Ok(()));
        assert_eq!(pde.entries()[2], 0x77);
        assert_eq!(pde.entries()[3], 0x77);
        assert_eq!(pde.entries()[4], 0x77);
        assert_eq!(pde.entries()[1], 0);
        assert_eq!(pde.entries()[5], 0);
    }

    #[test]
    fn apply_and_rollback_reject_stale_or_bad_plans() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let mut ops = ops_of(3);
        let n = build_map_ops(&tables, map_request(va, 3, MAP_PHYS, false), &mut ops).unwrap();
        assert_eq!(n, 3);

        let replacement = pte_spec(0x3000_0000, Aperture::Video, Protection::ReadWrite, 0);
        install_pte(tables.pte_mut(), ops[0].entry_index, replacement, true).unwrap();
        let mutated = snapshot(&tables);
        assert_eq!(
            apply_ops(&mut tables, &ops[..n]),
            Err(progress_err(PageTableError::StalePlan, 0))
        );
        assert_snapshot(&tables, &mutated);

        let (mut pde2, mut pte2) = buffers(PAGE_4K, false, 0);
        let mut tables2 =
            KeplerPageTables::new(&mut pde2, &mut pte2, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        install_pte_table_pde(&mut tables2, va);
        let mut ops2 = ops_of(3);
        let n2 = build_map_ops(&tables2, map_request(va, 3, MAP_PHYS, false), &mut ops2).unwrap();
        assert_eq!(n2, 3);
        apply_ops(&mut tables2, &ops2[..n2]).unwrap();
        install_pte(
            tables2.pte_mut(),
            ops2[n2 - 1].entry_index,
            replacement,
            true,
        )
        .unwrap();
        let mutated2 = snapshot(&tables2);
        assert_eq!(
            rollback_ops(&mut tables2, &ops2[..n2]),
            Err(progress_err(PageTableError::StalePlan, 0))
        );
        assert_snapshot(&tables2, &mutated2);

        let bad_level = PageTableOp {
            level: 2,
            entry_index: 0,
            old_entry: 0,
            new_entry: 1,
        };
        let before = snapshot(&tables2);
        assert_eq!(
            apply_ops(&mut tables2, &[bad_level]),
            Err(progress_err(PageTableError::WrongOpLevel, 0))
        );
        assert_eq!(
            rollback_ops(&mut tables2, &[bad_level]),
            Err(progress_err(PageTableError::WrongOpLevel, 0))
        );
        assert_eq!(
            rollback_ops_prefix(&mut tables2, &ops2[..n2], n2 + 1),
            Err(progress_err(PageTableError::InvalidOpCount, 0))
        );
        assert_snapshot(&tables2, &before);

        let out_of_range = PageTableOp {
            level: PTE_LEVEL,
            entry_index: 16_384,
            old_entry: 0,
            new_entry: 0,
        };
        assert_eq!(
            apply_ops(&mut tables2, &[out_of_range]),
            Err(progress_err(PageTableError::EntryIndexOutOfRange, 0))
        );
        assert_snapshot(&tables2, &before);
    }

    #[test]
    fn replace_plan_records_old_entries_and_rolls_back() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let first = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let old = pte_spec(0x3000_0000, Aperture::Video, Protection::ReadWrite, 0);
        install_pte(tables.pte_mut(), first + 1, old, false).unwrap();
        let old_bits = pte_bits(old);
        let before = snapshot(&tables);
        let mut ops = ops_of(4);
        let n = build_map_ops(&tables, map_request(va, 4, MAP_PHYS, true), &mut ops).unwrap();
        assert_eq!(n, 4);
        assert_eq!(ops[1].old_entry, old_bits);
        apply_ops(&mut tables, &ops[..n]).unwrap();
        let offset = page_offset(1, PAGE_4K).unwrap();
        let new_bits =
            kepler_pte::make_pte(Aperture::Video, MAP_PHYS + offset, Protection::ReadWrite, 0)
                .unwrap();
        assert_eq!(tables.pte().entries()[first + 1], new_bits);
        rollback_ops(&mut tables, &ops[..n]).unwrap();
        assert_snapshot(&tables, &before);

        let (mut pde2, mut pte2) = buffers(PAGE_4K, false, 0);
        let mut tables2 =
            KeplerPageTables::new(&mut pde2, &mut pte2, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let pde_index = va_index(va, TableSpec::new(PDE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let other = PdeHalf {
            phys: 0x3000_0000,
            aperture: PTE_APERTURE,
        };
        write_pde_half(
            tables2.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            other,
            false,
        )
        .unwrap();
        let before2 = snapshot(&tables2);
        let mut ops2 = ops_of(5);
        let n2 = build_map_ops(&tables2, map_request(va, 4, MAP_PHYS, true), &mut ops2).unwrap();
        assert_eq!(n2, 5);
        assert_eq!(ops2[0].level, PDE_LEVEL);
        assert_eq!(ops2[0].old_entry, pde_bits(None, Some(other)));
        let wanted = PdeHalf {
            phys: PTE_PHYS,
            aperture: PTE_APERTURE,
        };
        assert_eq!(ops2[0].new_entry, pde_bits(None, Some(wanted)));
        apply_ops(&mut tables2, &ops2[..n2]).unwrap();
        assert_eq!(
            tables2.pde().entries()[pde_index],
            pde_bits(None, Some(wanted))
        );
        rollback_ops(&mut tables2, &ops2[..n2]).unwrap();
        assert_snapshot(&tables2, &before2);
    }

    #[test]
    fn page_table_pair_constructor_checks_metadata_and_lengths() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        assert_eq!(
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, 0x1001, PTE_APERTURE).err(),
            Some(PageTableError::UnalignedPhys)
        );
        assert!(pde.iter().all(|&value| value == 0));
        assert!(pte.iter().all(|&value| value == 0));
        assert_eq!(
            KeplerPageTables::new(
                &mut pde,
                &mut pte,
                PAGE_4K,
                false,
                0x20_0000_0000,
                Aperture::Video
            )
            .err(),
            Some(PageTableError::InvalidPhys)
        );
        assert_eq!(
            KeplerPageTables::new(
                &mut pde,
                &mut pte,
                PAGE_4K,
                false,
                PTE_PHYS,
                Aperture::Peer(0)
            )
            .err(),
            Some(PageTableError::InvalidAperture)
        );
        assert_eq!(
            KeplerPageTables::new(
                &mut pde,
                &mut pte,
                PAGE_4K,
                false,
                PTE_PHYS,
                Aperture::SystemNonCoherent
            )
            .err(),
            Some(PageTableError::InvalidAperture)
        );
        let mut short_pde = vec_of(16_383, 0);
        let mut short_pte = vec_of(16_384, 0);
        assert_eq!(
            KeplerPageTables::new(
                &mut short_pde,
                &mut short_pte,
                PAGE_4K,
                false,
                PTE_PHYS,
                PTE_APERTURE
            )
            .err(),
            Some(PageTableError::InvalidTableLength)
        );
        let mut ok_pde = vec_of(16_384, 0);
        let mut short_pte2 = vec_of(16_383, 0);
        assert_eq!(
            KeplerPageTables::new(
                &mut ok_pde,
                &mut short_pte2,
                PAGE_4K,
                false,
                PTE_PHYS,
                PTE_APERTURE
            )
            .err(),
            Some(PageTableError::InvalidTableLength)
        );
    }

    #[test]
    fn apply_handles_repeated_target_slots_sequentially() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let slot = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let duplicate = [
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 1,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 0x11,
            },
        ];
        let before = snapshot(&tables);
        let err = apply_ops(&mut tables, &duplicate).unwrap_err();
        assert_eq!(err, progress_err(PageTableError::StalePlan, 1));
        assert_eq!(tables.pte().entries()[slot], 1);
        rollback_ops_prefix(&mut tables, &duplicate, err.completed).unwrap();
        assert_snapshot(&tables, &before);

        let chained = [
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 1,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 1,
                new_entry: 0x11,
            },
        ];
        assert_eq!(apply_ops(&mut tables, &chained), Ok(()));
        assert_eq!(tables.pte().entries()[slot], 0x11);
        rollback_ops(&mut tables, &chained).unwrap();
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn apply_mid_plan_stale_failure_can_roll_back_prefix() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let mut ops = ops_of(3);
        let n = build_map_ops(&tables, map_request(va, 3, MAP_PHYS, false), &mut ops).unwrap();
        assert_eq!(n, 3);
        let replacement = pte_spec(0x3000_0000, Aperture::Video, Protection::ReadWrite, 0);
        install_pte(tables.pte_mut(), ops[1].entry_index, replacement, true).unwrap();
        let mutated = snapshot(&tables);
        let err = apply_ops(&mut tables, &ops[..n]).unwrap_err();
        assert_eq!(err, progress_err(PageTableError::StalePlan, 1));
        assert_eq!(tables.pte().entries()[ops[0].entry_index], ops[0].new_entry);
        rollback_ops_prefix(&mut tables, &ops, err.completed).unwrap();
        assert_snapshot(&tables, &mutated);
    }

    #[test]
    fn rollback_rejects_duplicate_targets_after_stale_plan() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let slot = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let duplicate = [
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 1,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 0x11,
            },
        ];
        let before = snapshot(&tables);
        assert_eq!(
            rollback_ops(&mut tables, &duplicate),
            Err(progress_err(PageTableError::StalePlan, 0))
        );
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn unmap_plan_requires_parent_pte_table() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        let pte_index = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let spec = pte_spec(MAP_PHYS, Aperture::Video, Protection::ReadWrite, 0);
        install_pte(tables.pte_mut(), pte_index, spec, false).unwrap();
        let before = snapshot(&tables);
        let mut ops = ops_of(1);
        assert_eq!(
            build_unmap_ops(&tables, UnmapRequest { va, pages: 1 }, &mut ops),
            Err(PageTableError::PdeConflict)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);
        // A direct leaf edit remains available when the leaf is detached.
        assert_eq!(unmap_pte(tables.pte_mut(), pte_index), Ok(pte_bits(spec)));

        install_pte(tables.pte_mut(), pte_index, spec, false).unwrap();
        let pde_index = va_index(va, TableSpec::new(PDE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        write_pde_half(
            tables.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            PdeHalf {
                phys: 0x3000_0000,
                aperture: PTE_APERTURE,
            },
            false,
        )
        .unwrap();
        let before_mismatch = snapshot(&tables);
        let mut mismatch_ops = ops_of(1);
        assert_eq!(
            build_unmap_ops(&tables, UnmapRequest { va, pages: 1 }, &mut mismatch_ops),
            Err(PageTableError::PdeConflict)
        );
        assert_snapshot(&tables, &before_mismatch);
        assert_ops_sentinel(&mismatch_ops);

        write_pde_half(
            tables.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            PdeHalf {
                phys: PTE_PHYS,
                aperture: PTE_APERTURE,
            },
            true,
        )
        .unwrap();
        let mut ok_ops = ops_of(1);
        let n = build_unmap_ops(&tables, UnmapRequest { va, pages: 1 }, &mut ok_ops).unwrap();
        assert_eq!(n, 1);
        assert_eq!(ok_ops[0].new_entry, 0);
    }

    #[test]
    fn map_plan_rejects_pte_table_alias_under_another_pde_index() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        install_pte_table_pde(&mut tables, 0);
        let before = snapshot(&tables);
        let mut ops = ops_of(2);
        assert_eq!(
            build_map_ops(
                &tables,
                map_request(0x400_1000, 1, MAP_PHYS, false),
                &mut ops
            ),
            Err(PageTableError::PdeConflict)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);
        let mut unmap_ops = ops_of(1);
        assert_eq!(
            build_unmap_ops(
                &tables,
                UnmapRequest {
                    va: 0x400_1000,
                    pages: 1,
                },
                &mut unmap_ops
            ),
            Err(PageTableError::PdeConflict)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&unmap_ops);
    }

    #[test]
    fn apply_rejects_cleared_or_redirected_parent_for_pte_only_plan() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let pde_index = va_index(va, TableSpec::new(PDE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let mut ops = ops_of(2);
        let n = build_map_ops(&tables, map_request(va, 2, MAP_PHYS, false), &mut ops).unwrap();
        assert_eq!(n, 2);
        clear_pde_half(tables.pde_mut(), pde_index, PdeHalfKind::Small).unwrap();
        let before_cleared = snapshot(&tables);
        assert_eq!(
            apply_ops(&mut tables, &ops[..n]),
            Err(progress_err(PageTableError::PdeConflict, 0))
        );
        assert_snapshot(&tables, &before_cleared);

        write_pde_half(
            tables.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            PdeHalf {
                phys: PTE_PHYS,
                aperture: PTE_APERTURE,
            },
            false,
        )
        .unwrap();
        let mut ops2 = ops_of(2);
        let n2 = build_map_ops(&tables, map_request(va, 2, MAP_PHYS, false), &mut ops2).unwrap();
        assert_eq!(n2, 2);
        write_pde_half(
            tables.pde_mut(),
            pde_index,
            PdeHalfKind::Small,
            PdeHalf {
                phys: 0x3000_0000,
                aperture: PTE_APERTURE,
            },
            true,
        )
        .unwrap();
        let before_redirected = snapshot(&tables);
        assert_eq!(
            apply_ops(&mut tables, &ops2[..n2]),
            Err(progress_err(PageTableError::PdeConflict, 0))
        );
        assert_snapshot(&tables, &before_redirected);
    }

    #[test]
    fn plan_and_apply_reject_mismatched_table_geometry() {
        let mut other_pde = vec_of(16_384, 0);
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        *tables.pde_mut() =
            KeplerTable::new(&mut other_pde, TableSpec::new(PDE_DEPTH, PAGE_64K, false)).unwrap();
        let before = snapshot(&tables);
        let mut ops = ops_of(1);
        assert_eq!(
            build_map_ops(
                &tables,
                map_request(0x400_0000, 1, MAP_PHYS, false),
                &mut ops
            ),
            Err(PageTableError::MismatchedGeometry)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);
        assert_eq!(
            build_unmap_ops(
                &tables,
                UnmapRequest {
                    va: 0x400_0000,
                    pages: 1,
                },
                &mut ops
            ),
            Err(PageTableError::MismatchedGeometry)
        );
        assert_snapshot(&tables, &before);
        assert_ops_sentinel(&ops);
        assert_eq!(
            apply_ops(&mut tables, &[]),
            Err(progress_err(PageTableError::MismatchedGeometry, 0))
        );
        assert_eq!(
            rollback_ops(&mut tables, &[]),
            Err(progress_err(PageTableError::MismatchedGeometry, 0))
        );
        assert_snapshot(&tables, &before);
    }

    #[test]
    fn apply_rejects_second_plan_that_would_alias_parent() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let mut ops_a = ops_of(2);
        let mut ops_b = ops_of(2);
        let n_a = build_map_ops(&tables, map_request(0, 1, MAP_PHYS, false), &mut ops_a).unwrap();
        let n_b = build_map_ops(
            &tables,
            map_request(0x400_1000, 1, MAP_PHYS, false),
            &mut ops_b,
        )
        .unwrap();
        assert_eq!((n_a, n_b), (2, 2));

        apply_ops(&mut tables, &ops_a[..n_a]).unwrap();
        let after_a = snapshot(&tables);
        assert_eq!(
            apply_ops(&mut tables, &ops_b[..n_b]),
            Err(progress_err(PageTableError::PdeConflict, 0))
        );
        assert_snapshot(&tables, &after_a);

        rollback_ops(&mut tables, &ops_a[..n_a]).unwrap();
        let empty = snapshot(&tables);
        assert_eq!(apply_ops(&mut tables, &ops_b[..n_b]), Ok(()));
        rollback_ops(&mut tables, &ops_b[..n_b]).unwrap();
        assert_snapshot(&tables, &empty);
    }

    #[test]
    fn incremental_errors_report_completed_progress_for_resume() {
        let (mut pde, mut pte) = buffers(PAGE_4K, false, 0);
        let mut tables =
            KeplerPageTables::new(&mut pde, &mut pte, PAGE_4K, false, PTE_PHYS, PTE_APERTURE)
                .unwrap();
        let va = 0x400_0000;
        install_pte_table_pde(&mut tables, va);
        let slot = va_index(va, TableSpec::new(PTE_DEPTH, PAGE_4K, false)).unwrap() as usize;
        let plan = [
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 1,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 0x11,
            },
        ];

        // Initial slot 0: first op applies, second fails -> completed == 1.
        let initial0 = snapshot(&tables);
        let err0 = apply_ops(&mut tables, &plan).unwrap_err();
        assert_eq!(err0, progress_err(PageTableError::StalePlan, 1));
        rollback_ops_prefix(&mut tables, &plan, err0.completed).unwrap();
        assert_snapshot(&tables, &initial0);

        // Initial slot 1: first op fails immediately -> completed == 0.
        fill_entries(tables.pte_mut(), slot, 1, 1).unwrap();
        let initial1 = snapshot(&tables);
        let err1 = apply_ops(&mut tables, &plan).unwrap_err();
        assert_eq!(err1, progress_err(PageTableError::StalePlan, 0));
        rollback_ops_prefix(&mut tables, &plan, err1.completed).unwrap();
        assert_snapshot(&tables, &initial1);

        // Resume a partially completed reverse rollback:
        // ops[..3] currently applied (slot == 4). First reverse pass undoes op2 (4 -> 77)
        // and then fails on op1 because 77 != 2.
        let chain = [
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 0,
                new_entry: 1,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 1,
                new_entry: 2,
            },
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 2,
                new_entry: 77,
            },
        ];
        // Apply 0 -> 1 -> 2 -> 4 so all three ops are in the applied prefix.
        let clean_chain = [
            chain[0],
            chain[1],
            PageTableOp {
                level: PTE_LEVEL,
                entry_index: slot,
                old_entry: 2,
                new_entry: 4,
            },
        ];
        fill_entries(tables.pte_mut(), slot, 1, 0).unwrap();
        apply_ops(&mut tables, &clean_chain).unwrap();
        assert_eq!(tables.pte().entries()[slot], 4);

        // First reverse step restores old_entry 99, leaving slot != op1.new_entry (2).
        let mut failing_chain = clean_chain;
        failing_chain[2].old_entry = 99;
        let rb_err = rollback_ops_prefix(&mut tables, &failing_chain, 3).unwrap_err();
        assert_eq!(rb_err, progress_err(PageTableError::StalePlan, 1));
        assert_eq!(tables.pte().entries()[slot], 99);

        // Restore external interference to the value op1 expects, then resume remaining prefix.
        fill_entries(tables.pte_mut(), slot, 1, 2).unwrap();
        let remaining = 3 - rb_err.completed;
        assert_eq!(remaining, 2);
        rollback_ops_prefix(&mut tables, &failing_chain, remaining).unwrap();
        assert_eq!(tables.pte().entries()[slot], 0);
    }
}
