//! Exact Maxwell (GM10x/GM20x) 2-level 40-bit MMU V1 page-table entry encoders and geometry,
//! matching NVIDIA 580.178.04 `nvidia-uvm/uvm_maxwell_mmu.c` and `hwref/maxwell/gm107/dev_mmu.h`
//! bit-for-bit.
//!
//! Layout (`uvm_maxwell_mmu.c:25-35`):
//! - 64 KiB big page: Depth 0 = PDE (`39:26`, 14 bits), Depth 1 = PTE Big (`25:16`, 10 bits) / PTE 4K (`25:12`, 14 bits)
//! - 128 KiB big page: Depth 0 = PDE (`39:27`, 13 bits), Depth 1 = PTE Big (`26:17`, 10 bits) / PTE 4K (`26:12`, 15 bits)

use super::va_space::Protection;

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_128K: u64 = 1 << 17;
pub const NUM_VA_BITS: u32 = 40;
/// Physical address width limits for Maxwell MMU v1 PTEs (`uvm_maxwell_mmu.c:213-287`,
/// matching the PFN masks in [`make_pte_kind`] and [`make_pte_sys_non_coherent_kind`]).
pub const SYS_PHYS_BITS: u32 = 40;
pub const VID_PHYS_BITS: u32 = 37;

/// Returns whether `phys` fits without truncation in an MMU v1 PTE for `aperture`.
#[inline]
pub const fn phys_fits(aperture: Aperture, phys: u64) -> bool {
    match aperture {
        Aperture::SystemCoherent => (phys >> SYS_PHYS_BITS) == 0,
        Aperture::Video | Aperture::Peer(_) => (phys >> VID_PHYS_BITS) == 0,
    }
}

/// Returns whether `phys` fits without truncation in an MMU v1 non-coherent sysmem PTE.
#[inline]
pub const fn sys_non_coherent_phys_fits(phys: u64) -> bool {
    (phys >> SYS_PHYS_BITS) == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    Peer(u8),
    SystemCoherent,
}

/// `NV_MMU_PDE_*` (64-bit packed dual PDE: low u32 = BIG, high u32 = SMALL).
pub const PDE_APERTURE_BIG_VIDEO: u64 = 1;
pub const PDE_APERTURE_BIG_SYS_COHERENT: u64 = 2;
pub const PDE_APERTURE_SMALL_VIDEO: u64 = 1 << 32;
pub const PDE_APERTURE_SMALL_SYS_COHERENT: u64 = 2 << 32;
pub const PDE_VOL_SMALL_TRUE: u64 = 1 << 34;
pub const PDE_VOL_BIG_TRUE: u64 = 1 << 35;

/// `NV_MMU_PTE_*` (64-bit Maxwell MMU V1 PTE).
pub const PTE_VALID_TRUE: u64 = 1 << 0;
pub const PTE_PRIVILEGE_TRUE: u64 = 1 << 1;
pub const PTE_READ_ONLY_TRUE: u64 = 1 << 2;
pub const PTE_VOL_TRUE: u64 = 1 << 32;
pub const PTE_APERTURE_VIDEO: u64 = 0 << 33;
pub const PTE_APERTURE_PEER: u64 = 1 << 33;
pub const PTE_APERTURE_SYS_COHERENT: u64 = 2 << 33;
pub const PTE_APERTURE_SYS_NON_COHERENT: u64 = 3 << 33;
pub const PTE_WRITE_DISABLE_TRUE: u64 = 1 << 63;

pub const PTE_KIND_PITCH: u64 = 0x00;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;
pub const PTE_KIND_GENERIC_16BX2: u64 = 0xfe;

/// Exact `index_bits_maxwell_64` / `index_bits_maxwell_128`.
#[inline]
pub const fn index_bits(depth: u32, page_size: u64, big_128k: bool) -> u32 {
    match (depth, big_128k) {
        (0, false) => 14,
        (0, true) => 13,
        (1, false) => {
            if page_size == PAGE_4K {
                14
            } else {
                10
            }
        }
        (1, true) => {
            if page_size == PAGE_4K {
                15
            } else {
                10
            }
        }
        _ => 0,
    }
}

/// Number of PDE entries in a Maxwell MMU v1 page directory (`16384` for 64 KiB big-page mode,
/// `8192` for 128 KiB big-page mode).
#[inline]
pub const fn dir_slots(big_128k: bool) -> usize {
    1 << index_bits(0, PAGE_4K, big_128k)
}

/// Number of 4 KiB PTE entries in a Maxwell MMU v1 small page table (`16384` for 64 KiB big-page
/// mode, `32768` for 128 KiB big-page mode).
#[inline]
pub const fn small_pt_slots(big_128k: bool) -> usize {
    1 << index_bits(1, PAGE_4K, big_128k)
}

/// Byte size of the Maxwell MMU v1 root page directory (`128 KiB` for 64 KiB big-page mode,
/// `64 KiB` for 128 KiB big-page mode).
#[inline]
pub const fn pdb_bytes(big_128k: bool) -> u32 {
    (dir_slots(big_128k) * 8) as u32
}

/// Byte size of a Maxwell MMU v1 4 KiB small page table (`128 KiB` for 64 KiB big-page mode,
/// `256 KiB` for 128 KiB big-page mode).
#[inline]
pub const fn small_pt_bytes(big_128k: bool) -> u32 {
    (small_pt_slots(big_128k) * 8) as u32
}

/// Extracts `(pde_index, pte_4k_index)` for a 40-bit Maxwell MMU v1 virtual address.
#[inline]
pub const fn va_indices_4k(va: u64, big_128k: bool) -> (u16, u16) {
    if big_128k {
        (((va >> 27) & 0x1fff) as u16, ((va >> 12) & 0x7fff) as u16)
    } else {
        (((va >> 26) & 0x3fff) as u16, ((va >> 12) & 0x3fff) as u16)
    }
}

/// Number of 64 KiB (or 128 KiB) big-page PTEs per Maxwell MMU v1 big-page table (`1024 * 8 B = 8 KiB`).
#[inline]
pub const fn big_pt_slots() -> usize {
    1 << 10
}

/// Size in bytes of a Maxwell MMU v1 big-page table (`8 KiB` in both 64 KiB and 128 KiB modes).
#[inline]
pub const fn big_pt_bytes() -> u32 {
    (big_pt_slots() * 8) as u32
}

/// Returns `(pde_idx, pte_idx)` for a 64 KiB (when `!big_128k`) or 128 KiB big-page VA.
#[inline]
pub const fn va_indices_big(va: u64, big_128k: bool) -> (u16, u16) {
    if big_128k {
        (((va >> 27) & 0x1fff) as u16, ((va >> 17) & 0x3ff) as u16)
    } else {
        (((va >> 26) & 0x3fff) as u16, ((va >> 16) & 0x3ff) as u16)
    }
}

/// Derives the `page`-th (`0..16`) 4 KiB Maxwell MMU v1 PTE inside a 64 KiB big PTE.
///
/// Both sysmem and vidmem/peer PTEs place `phys >> 12` starting at bit `4`, so for a
/// 64 KiB-aligned base PTE, OR-ing `(page & 0xf) << 4` adds `page * 0x1000` while preserving
/// valid/privilege/aperture/peer/read-only/volatile/kind bits.
#[inline]
pub const fn split_64k_pte(pte_64k: u64, page: usize) -> u64 {
    pte_64k | (((page as u64) & 0xf) << 4)
}

/// Exact `make_pde_maxwell` (`uvm_maxwell_mmu.c:64-124`).
#[inline]
pub const fn make_pde(big: Option<(u64, bool)>, small: Option<(u64, bool)>) -> u64 {
    let mut pde = 0u64; // SIZE_FULL = 0
    if let Some((phys, is_video)) = big {
        let shifted = phys >> 12;
        pde |= PDE_VOL_BIG_TRUE;
        if is_video {
            pde |= PDE_APERTURE_BIG_VIDEO | ((shifted & 0x01ff_ffff) << 4);
        } else {
            pde |= PDE_APERTURE_BIG_SYS_COHERENT | ((shifted & 0x0fff_ffff) << 4);
        }
    }
    if let Some((phys, is_video)) = small {
        let shifted = phys >> 12;
        pde |= PDE_VOL_SMALL_TRUE;
        if is_video {
            pde |= PDE_APERTURE_SMALL_VIDEO | ((shifted & 0x01ff_ffff) << 36);
        } else {
            pde |= PDE_APERTURE_SMALL_SYS_COHERENT | ((shifted & 0x0fff_ffff) << 36);
        }
    }
    pde
}

/// Exact `make_pte_maxwell` (`uvm_maxwell_mmu.c:213-287`) with explicit `NV_MMU_PTE_KIND_*`.
#[inline]
pub const fn make_pte_kind(
    aperture: Aperture,
    phys: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let mut pte = PTE_VALID_TRUE;
    if matches!(prot, Protection::ReadOnly) {
        pte |= PTE_READ_ONLY_TRUE | PTE_WRITE_DISABLE_TRUE;
    }
    let shifted = phys >> 12;
    match aperture {
        Aperture::SystemCoherent => {
            pte |= ((shifted & 0x0fff_ffff) << 4) | PTE_APERTURE_SYS_COHERENT;
        }
        Aperture::Video => {
            pte |= ((shifted & 0x01ff_ffff) << 4) | PTE_APERTURE_VIDEO;
        }
        Aperture::Peer(id) => {
            pte |= ((shifted & 0x01ff_ffff) << 4) | (((id as u64) & 0x7) << 29) | PTE_APERTURE_PEER;
        }
    }
    if !cached {
        pte |= PTE_VOL_TRUE;
    }
    pte | ((kind & 0xff) << 36)
}

/// Exact `make_pte_maxwell` (`uvm_maxwell_mmu.c:213-287`) with `NV_MMU_PTE_KIND_PITCH`.
#[inline]
pub const fn make_pte(aperture: Aperture, phys: u64, prot: Protection, cached: bool) -> u64 {
    make_pte_kind(aperture, phys, prot, cached, PTE_KIND_PITCH)
}

/// Exact Maxwell MMU v1 PTE for `NV_MMU_PTE_APERTURE_SYSTEM_NON_COHERENT_MEMORY` (`aperture = 3`).
#[inline]
pub const fn make_pte_sys_non_coherent_kind(
    phys: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let mut pte = PTE_VALID_TRUE | PTE_APERTURE_SYS_NON_COHERENT;
    if matches!(prot, Protection::ReadOnly) {
        pte |= PTE_READ_ONLY_TRUE | PTE_WRITE_DISABLE_TRUE;
    }
    pte |= ((phys >> 12) & 0x0fff_ffff) << 4;
    if !cached {
        pte |= PTE_VOL_TRUE;
    }
    pte | ((kind & 0xff) << 36)
}

/// Maxwell MMU v1 PTE for one 4 KiB page of a `UVM_REGISTER_CHANNEL` context buffer,
/// matching [`super::mmu_v2::channel_resource_pte`] (privileged, cached, pitch; read-only
/// for PRIV_ACCESS_MAP ids 10 and 11).
#[inline]
pub const fn channel_resource_pte(id: u32, phys: u64, is_video: bool) -> u64 {
    let prot = if matches!(id, 10 | 11) {
        Protection::ReadOnly
    } else {
        Protection::ReadWriteAtomic
    };
    let aperture = if is_video {
        Aperture::Video
    } else {
        Aperture::SystemCoherent
    };
    make_pte_kind(aperture, phys, prot, true, PTE_KIND_PITCH) | PTE_PRIVILEGE_TRUE
}

/// Exact `make_sked_reflected_pte_maxwell` (`uvm_maxwell_mmu.c:289-297`).
#[inline]
pub const fn make_sked_reflected_pte() -> u64 {
    PTE_VALID_TRUE | (PTE_KIND_SMSKED_MESSAGE << 36)
}

/// Exact `unmapped_pte_maxwell` (`uvm_maxwell_mmu.c:198-211`).
#[inline]
pub const fn unmapped_pte(page_size: u64) -> u64 {
    if page_size == PAGE_4K {
        0
    } else {
        PTE_PRIVILEGE_TRUE
    }
}

/// Exact `poisoned_pte_maxwell` (`uvm_maxwell_mmu.c:299-315`).
#[inline]
pub const fn poisoned_pte() -> u64 {
    const POISON_ADDR: u64 = 0x1bad000000;
    make_pte(Aperture::Video, POISON_ADDR, Protection::ReadOnly, false) | PTE_PRIVILEGE_TRUE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_maxwell_mmu_v1_encodings() {
        assert_eq!(make_sked_reflected_pte(), 0x0000_0ca0_0000_0001);
        assert_eq!(unmapped_pte(PAGE_4K), 0);
        assert_eq!(unmapped_pte(PAGE_64K), 0x2);
        assert_eq!(poisoned_pte(), 0x8000_0001_1bad_0007);

        let sys = make_pte(
            Aperture::SystemCoherent,
            0x1_2345_6000,
            Protection::ReadWriteAtomic,
            false,
        );
        assert_eq!(sys, 0x0000_0005_0123_4561);

        let vid_ro = make_pte(Aperture::Video, 0x0_7fdf_0000, Protection::ReadOnly, true);
        assert_eq!(vid_ro, 0x8000_0000_007f_df05);

        let peer = make_pte(
            Aperture::Peer(3),
            0x0_8000_1000,
            Protection::ReadWrite,
            true,
        );
        assert_eq!(peer, 0x0000_0002_6080_0011);

        let pde = make_pde(Some((0x0_7ffe_0000, true)), Some((0x1_0000_1000, false)));
        assert_eq!(pde, 0x0100_001e_007f_fe01);

        assert_eq!(dir_slots(false), 16384);
        assert_eq!(small_pt_slots(false), 16384);
        assert_eq!(pdb_bytes(false), 128 * 1024);
        assert_eq!(small_pt_bytes(false), 128 * 1024);
        assert_eq!(dir_slots(true), 8192);
        assert_eq!(small_pt_slots(true), 32768);
        assert_eq!(pdb_bytes(true), 64 * 1024);
        assert_eq!(small_pt_bytes(true), 256 * 1024);
        assert_eq!(big_pt_slots(), 1024);
        assert_eq!(big_pt_bytes(), 8 * 1024);

        let va = 0x0000_00f0_0100_6000u64;
        assert_eq!(va_indices_4k(va, false), (0x3c00, 0x1006));
        assert_eq!(va_indices_4k(va, true), (0x1e00, 0x1006));
        assert_eq!(va_indices_big(va, false), (0x3c00, 0x0100));
        assert_eq!(va_indices_big(0x0000_00f0_03ff_0000, false), (0x3c00, 0x03ff));
        assert_eq!(va_indices_big(va, true), (0x1e00, 0x0080));

        let big_vid = make_pte_kind(
            Aperture::Video,
            0x0_7fdf_0000,
            Protection::ReadWrite,
            true,
            PTE_KIND_GENERIC_16BX2,
        );
        for sub in 0..16usize {
            let expected = make_pte_kind(
                Aperture::Video,
                0x0_7fdf_0000 + (sub as u64) * PAGE_4K,
                Protection::ReadWrite,
                true,
                PTE_KIND_GENERIC_16BX2,
            );
            assert_eq!(split_64k_pte(big_vid, sub), expected);
        }
        let big_peer = make_pte(Aperture::Peer(5), 0x0_8000_0000, Protection::ReadOnly, true);
        assert_eq!(
            split_64k_pte(big_peer, 15),
            make_pte(
                Aperture::Peer(5),
                0x0_8000_f000,
                Protection::ReadOnly,
                true,
            )
        );

        let kind_pte = make_pte_kind(
            Aperture::Video,
            0x0_7fdf_0000,
            Protection::ReadWrite,
            true,
            PTE_KIND_GENERIC_16BX2,
        );
        assert_eq!(kind_pte, 0x0000_0fe0_007f_df01);

        let nc_pte = make_pte_sys_non_coherent_kind(
            0x1_2345_6000,
            Protection::ReadWrite,
            false,
            PTE_KIND_PITCH,
        );
        assert_eq!(nc_pte, 0x0000_0007_0123_4561);

        let ctx_pte = channel_resource_pte(0, 0x0_8000_0000, true);
        assert_eq!(ctx_pte, 0x0000_0000_0080_0003);
        let priv_ro = channel_resource_pte(10, 0x0_8000_0000, true);
        assert_eq!(priv_ro, 0x8000_0000_0080_0007);

        assert!(phys_fits(Aperture::SystemCoherent, (1u64 << 40) - PAGE_4K));
        assert!(!phys_fits(Aperture::SystemCoherent, 1u64 << 40));
        assert!(sys_non_coherent_phys_fits((1u64 << 40) - PAGE_4K));
        assert!(!sys_non_coherent_phys_fits(1u64 << 40));
        assert!(phys_fits(Aperture::Video, (1u64 << 37) - PAGE_4K));
        assert!(!phys_fits(Aperture::Video, 1u64 << 37));
        assert!(phys_fits(Aperture::Peer(0), (1u64 << 37) - PAGE_4K));
        assert!(!phys_fits(Aperture::Peer(0), 1u64 << 37));
    }
}
