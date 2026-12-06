//! GM200 global context buffer commit: the GM20X bodies of the Graphics HAL
//! slots that KernelGraphicsContext `_nv033771rm` (slot +0x168) calls, decoded
//! from `nv-kernel.o_binary` 580.178.04 with the chip word 0x1a.
//!
//! `_nv033771rm` calls, in this order:
//! 1. +0xd30 `_nv031695rm`: page pool;
//! 2. +0xd28 `_nv031693rm`: bundle circular buffer;
//! 3. +0xd38 `_nv031690rm`: attribute buffer base;
//! 4. +0xd40 `_nv031684rm`: attribute sizes and the per-PPC split (after the
//!    +0xd80 `_nv033723rm` clamp).
//!
//! The sizes come from the info object (`_nv029329rm(gr+0x15f8, 0x18)`) that
//! +0xa40 `_nv031721rm` fills. With no registry overrides on a GM200:
//! * +0xb00 `_nv031670rm`: info10 = 0x400, info1c = 0x1000;
//! * info14 = info10, info0c = info10 * 3 / 2, info18 = info1c * 3 / 2;
//! * +0xba0 `_nv031638rm`: info34 = 0x30, info38 = 0x780, info3c = 0x780;
//! * +0x10d8 `_nv031618rm`: info40 = info44 = 0x80.
//!
//! Register writes go through `_nv033833rm`; GPC broadcast is 0x41_8000,
//! TPC broadcast 0x41_9800 and PPC unicast `0x50_0000 + gpc * 0x8000 + 0x3000
//! + ppc * 0x200` (`_nv032754rm`). +0xe20 `_nv033349rm` returns 0xe4.
//!
//! Not traced, so parameters: the GPC/PPC/TPC geometry (`_nv032998rm`,
//! `_nv032999rm`, gpu slot +0x420 keys 0x1c and 0x1e), the byte
//! `gr+0x15c0`, and what sets `Graphics+0x160c` (the commit does nothing when
//! it is 0). The attribute buffer's own size is not computed here.
use super::gr_golden::{Io, GPC_STRIDE, GPC_UNICAST_BASE, PPC_IN_GPC_BASE, PPC_STRIDE};

pub const GPC_BROADCAST: u32 = 0x41_8000;
pub const TPC_BROADCAST: u32 = 0x41_9800;
/// +0xe20 `_nv033349rm` on GM200 (and GV100).
pub const PPC_ALPHA_CB_SIZE: u32 = 0xe4;
pub const MAX_GPC: usize = 8;
pub const MAX_PPC: usize = 4;

/// The info object fields the commit reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub info0c: u32,
    pub info10: u32,
    pub info14: u32,
    pub info18: u32,
    pub info1c: u32,
    pub info34: u32,
    pub info38: u32,
    pub info3c: u32,
    pub info44: u32,
}

impl Sizes {
    /// `_nv031721rm` on a GM200 with no registry overrides.
    pub const fn gm200_defaults() -> Self {
        let info10 = 0x400;
        let info1c = 0x1000;
        Self {
            info0c: info10 + info10 / 2,
            info10,
            info14: info10,
            info18: info1c + info1c / 2,
            info1c,
            info34: 0x30,
            info38: 0x780,
            info3c: 0x780,
            info44: 0x80,
        }
    }

    /// +0xd80 `_nv033723rm`: caps the beta and alpha sizes at
    /// `0xffff / max_tpc_per_ppc` and keeps the defaults at or under them.
    /// A zero divisor leaves the sizes as they are (580 only logs).
    pub fn clamp(&mut self, max_tpc_per_ppc: u32) {
        if max_tpc_per_ppc == 0 {
            return;
        }
        let limit = 0xffff / max_tpc_per_ppc;
        if self.info0c > limit {
            self.info0c = limit;
        }
        if self.info0c < self.info14 {
            self.info14 = self.info0c;
        }
        if self.info18 > limit {
            self.info18 = limit & !3;
        }
        if self.info18 < self.info1c {
            self.info1c = self.info18;
        }
    }
}

/// The floorsweep geometry the attribute split walks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    pub gpc_count: u8,
    /// `_nv032998rm(gpc)`.
    pub ppc_count: [u8; MAX_GPC],
    /// `_nv032999rm(gpc, ppc)`.
    pub ppc_tpcs: [[u8; MAX_PPC]; MAX_GPC],
    /// gpu slot +0x420 key 0x1c: the stride of the 0x41_8ea0 table per GPC.
    pub max_ppc_per_gpc: u8,
    /// gpu slot +0x420 key 0x1e.
    pub max_tpc_per_ppc: u8,
    /// `gr+0x15c0`: beta sized for `max_tpc_per_ppc` instead of the PPC's TPCs.
    /// 0 on GM200 (`_nv005782rm` for chip word 0x1a).
    pub beta_for_max_tpcs: bool,
}

impl Geometry {
    /// Slot +0xc90: the active TPC total.
    pub fn tpc_total(&self) -> u32 {
        let mut total = 0;
        let gpcs = self.ppc_count.iter().zip(self.ppc_tpcs.iter());
        for (&count, tpcs) in gpcs.take(usize::from(self.gpc_count)) {
            for &t in tpcs.iter().take(usize::from(count)) {
                total += u32::from(t);
            }
        }
        total
    }
}

/// The buffers `_nv033771rm` looks up in the context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buffers {
    pub pagepool_va: u64,
    /// The page pool's bytes (`ctx[0x100]->0x30`).
    pub pagepool_bytes: u64,
    pub bundle_va: u64,
    pub attrib_va: u64,
}

const fn ppc_base(gpc: u32, ppc: u32) -> u32 {
    GPC_UNICAST_BASE + gpc * GPC_STRIDE + PPC_IN_GPC_BASE + ppc * PPC_STRIDE
}

/// +0xd30 `_nv031695rm`. `size` is the page count `_nv033771rm` passes.
pub fn commit_pagepool<I: Io>(io: &mut I, va: u64, size: u32) {
    let base = (va >> 8) as u32;
    let size = size & 0xff;
    io.write32(0x40_800c, base);
    io.write32(0x40_8010, 0x8000_0000 | size);
    io.write32(GPC_BROADCAST + 0x1004, base);
    io.write32(GPC_BROADCAST + 0x1008, size);
    io.write32(0x40_64cc, 0x8000_0000 | size);
    io.write32(GPC_BROADCAST + 0xe30, 0x8000_0000 | size);
}

/// +0xd28 `_nv031693rm`.
pub fn commit_bundle<I: Io>(io: &mut I, va: u64, sizes: &Sizes) {
    let base = (va >> 8) as u32;
    let size = 0x8000_0000 | (sizes.info34 & 0x7ff);
    io.write32(0x40_8004, base);
    io.write32(0x40_8008, size);
    io.write32(GPC_BROADCAST + 0xe24, base);
    io.write32(GPC_BROADCAST + 0xe28, size);
    let state = sizes.info34.wrapping_mul(8).min(sizes.info38);
    io.write32(
        0x40_64c8,
        (sizes.info3c & 0xfff) | ((state << 16) & 0x0fff_0000),
    );
}

/// +0xd38 `_nv031690rm`.
pub fn commit_attrib_base<I: Io>(io: &mut I, va: u64) {
    let page = ((va >> 12) as u32) & 0x0fff_ffff;
    io.write32(GPC_BROADCAST + 0x810, 0x8000_0000 | page);
    io.write32(TPC_BROADCAST + 0x48, 0x1000_0000 | page);
    io.write32(TPC_BROADCAST + 0x42c, 0x1000_0000 | page);
}

/// +0xd40 `_nv031684rm` after the +0xd80 clamp (which the caller applies to
/// `sizes`).
pub fn commit_attrib<I: Io>(io: &mut I, sizes: &Sizes, geometry: &Geometry) {
    io.write32(0x40_5830, (sizes.info14 << 16) | (sizes.info1c & 0xffff));
    io.write32(0x40_64c4, (sizes.info1c << 14) | 0xffff);
    let max_tpcs = u32::from(geometry.max_tpc_per_ppc);
    let mut alpha = geometry.tpc_total().wrapping_mul(sizes.info0c);
    let mut beta = 0u32;
    let mut index = 0x3a8u32;
    for gpc in 0..usize::from(geometry.gpc_count).min(MAX_GPC) {
        let mut offset = index * 4;
        for ppc in 0..usize::from(geometry.ppc_count[gpc]).min(MAX_PPC) {
            let tpcs = u32::from(geometry.ppc_tpcs[gpc][ppc]);
            let beta_tpcs = if geometry.beta_for_max_tpcs {
                max_tpcs
            } else {
                tpcs
            };
            let beta_size = sizes.info14.wrapping_mul(beta_tpcs);
            let alpha_size = sizes.info1c.wrapping_mul(tpcs);
            let base = ppc_base(gpc as u32, ppc as u32);
            io.write32(base + 0xc0, beta_size & 0xffff);
            io.write32(base + 0xf4, beta & 0x3f_ffff);
            beta = beta.wrapping_add(beta_tpcs.wrapping_mul(sizes.info0c));
            io.write32(base + PPC_ALPHA_CB_SIZE, alpha_size & 0xffff);
            io.write32(base + 0xf8, alpha & 0x3f_ffff);
            alpha = alpha.wrapping_add(tpcs.wrapping_mul(sizes.info18));
            io.write32(
                GPC_BROADCAST + offset,
                ((beta_size / 3) << 16) | (beta_size & 0xffff),
            );
            offset += 4;
        }
        index += u32::from(geometry.max_ppc_per_gpc);
    }
}

/// `_nv033771rm`'s page count for the page pool: bytes / 256, or 0 when that
/// equals info44.
pub const fn pagepool_size(bytes: u64, sizes: &Sizes) -> u32 {
    let pages = (bytes >> 8) as u32;
    if pages == sizes.info44 {
        0
    } else {
        pages
    }
}

/// `_nv033771rm` with the GM200 slots: nothing when a buffer address is 0
/// (the caller stands in for the `Graphics+0x160c` gate).
pub fn commit_global_buffers<I: Io>(
    io: &mut I,
    buffers: &Buffers,
    sizes: &Sizes,
    geometry: &Geometry,
) -> bool {
    if buffers.pagepool_va == 0 || buffers.bundle_va == 0 || buffers.attrib_va == 0 {
        return false;
    }
    let mut sizes = *sizes;
    sizes.clamp(u32::from(geometry.max_tpc_per_ppc));
    commit_pagepool(
        io,
        buffers.pagepool_va,
        pagepool_size(buffers.pagepool_bytes, &sizes),
    );
    commit_bundle(io, buffers.bundle_va, &sizes);
    commit_attrib_base(io, buffers.attrib_va);
    commit_attrib(io, &sizes, geometry);
    true
}

#[cfg(test)]
#[path = "gr_golden_gm200_tests.rs"]
mod tests;
