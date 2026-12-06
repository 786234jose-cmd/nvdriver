//! The GM200 golden-context scratch instance block: the address space and
//! the instance block words FECS binds to while it saves the golden image.
//!
//! What 580.178.04 does on a GM200 (chip word 0x1a), decoded:
//! * engine pointer: OBJFIFO slot +0x338 is `_nv027695rm` on GM200, which maps
//!   the GR engine tag 0xd334df00 to the words 0x210/0x214 (GV100's
//!   `_nv027696rm` gives the same two); slot +0x340 `_nv027693rm` (shared)
//!   encodes lo = `(va & 0xfffff000) | 4`, hi = `(va >> 32) & 0xff`;
//! * RAMFC: slot +0x5a0 of `_nv005971rm` is an empty function returning 0 on
//!   GM200, so there is no 0xac write (GV100's `_nv028292rm` ORs 0x10000);
//! * no subcontext table (MMU v1 instance block: root and limit only, see
//!   `pmu_vaspace_v1`).
//!
//! The buffers mapped: the main GR context image (FECS size method 0x10), the
//! bundle buffer (info34 << 8 bytes), the page pool and the attribute buffer.
//!
//! Declared, not traced from 580 (the sizes come from an internal control
//! whose handler was not located):
//! * the page pool's bytes: a parameter; [`DEFAULT_PAGEPOOL_BYTES`] is
//!   info44 << 8, the size whose page count `_nv033771rm` writes as 0;
//! * the attribute buffer's bytes: [`attrib_cb_bytes`], 32 bytes per unit of
//!   the beta (info0c) and alpha (info18) regions per TPC, which is how
//!   `_nv031684rm` lays the two regions out (beta first, then alpha);
//! * the space's limit: the `pmu_vaspace_v1` limit, not a channel's.
use super::gr_golden_gm200::{Buffers, Sizes};
use super::pmu_vaspace_v1::{Backing, Space};
use nv_rs_abi::NvStatus;

/// RAMIN words for the GR engine pointer (`_nv027695rm`, tag 0xd334df00).
pub const ENGINE_PTR_LO: u64 = 0x210;
pub const ENGINE_PTR_HI: u64 = 0x214;
/// info44 << 8.
pub const DEFAULT_PAGEPOOL_BYTES: u64 = 0x8000;

/// `_nv027693rm`: (lo, hi) of the engine pointer for a context at `va`.
pub const fn engine_pointer(va: u64) -> (u32, u32) {
    (((va as u32) & 0xffff_f000) | 4, ((va >> 32) as u32) & 0xff)
}

/// The bundle buffer's bytes: info34 pages of 256 bytes.
pub const fn bundle_cb_bytes(sizes: &Sizes) -> u64 {
    (sizes.info34 as u64) << 8
}

/// The attribute buffer's bytes for `tpc_total` TPCs (declared, see above).
pub const fn attrib_cb_bytes(sizes: &Sizes, tpc_total: u32) -> u64 {
    0x20 * (sizes.info0c as u64 + sizes.info18 as u64) * tpc_total as u64
}

/// Framebuffer addresses of the buffers, 4 KiB aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backings {
    pub ctx: u64,
    pub ctx_bytes: u64,
    pub bundle: u64,
    pub bundle_bytes: u64,
    pub pagepool: u64,
    pub pagepool_bytes: u64,
    pub attrib: u64,
    pub attrib_bytes: u64,
}

/// Where [`map_buffers`] put the four buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenMap {
    pub ctx_va: u64,
    /// What `gr_golden_gm200::commit_global_buffers` takes.
    pub buffers: Buffers,
}

/// Maps the buffers into `space` in the order ctx, bundle, page pool,
/// attribute. The caller owns the space (no `memcpy` of it for the kernel
/// gate), writes [`Space::writes`] and then [`instance_words`].
pub fn map_buffers(space: &mut Space, backings: &Backings) -> Result<GoldenMap, NvStatus> {
    let ctx_va = space.map(backings.ctx, backings.ctx_bytes, Backing::Video)?;
    let bundle_va = space.map(backings.bundle, backings.bundle_bytes, Backing::Video)?;
    let pagepool_va = space.map(backings.pagepool, backings.pagepool_bytes, Backing::Video)?;
    let attrib_va = space.map(backings.attrib, backings.attrib_bytes, Backing::Video)?;
    Ok(GoldenMap {
        ctx_va,
        buffers: Buffers {
            pagepool_va,
            pagepool_bytes: backings.pagepool_bytes,
            bundle_va,
            attrib_va,
        },
    })
}

/// Every instance block word after the zero fill: the root and limit
/// (`Space::instance_words`), then the engine pointer.
pub fn instance_words(space: &Space, map: &GoldenMap) -> [(u64, u32); 6] {
    let base = space.layout().instance_block;
    let root = space.instance_words();
    let (lo, hi) = engine_pointer(map.ctx_va);
    [
        root[0],
        root[1],
        root[2],
        root[3],
        (base + ENGINE_PTR_LO, lo),
        (base + ENGINE_PTR_HI, hi),
    ]
}

#[cfg(test)]
#[path = "golden_channel_gm200_tests.rs"]
mod tests;
