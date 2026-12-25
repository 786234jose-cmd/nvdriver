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
pub const PTE_WRITE_DISABLE_TRUE: u64 = 1 << 63;

pub const PTE_KIND_PITCH: u64 = 0x00;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;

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

/// Exact `make_pde_maxwell` (`uvm_maxwell_mmu.c:64-124`).
#[inline]
pub const fn make_pde(big: Option<(u64, bool)>, small: Option<(u64, bool)>) -> u64 {
    let mut pde = 0u64; // SIZE_FULL = 0
    if let Some((phys, is_video)) = big {
        pde |= pde_half_bits(phys, is_video, false);
    }
    if let Some((phys, is_video)) = small {
        pde |= pde_half_bits(phys, is_video, true);
    }
    pde
}

/// Shared Ver1 PDE half packing (`phys >> 12` masked to 25 VID / 28 SYS frame
/// bits, aperture, `VOL`): formula is identical in 580 `make_pde_maxwell` and
/// 470 `big_half_pde_kepler`/`small_half_pde_kepler` for VID/SYS present halves.
pub(crate) const fn pde_half_bits(phys: u64, is_video: bool, small: bool) -> u64 {
    let shifted = phys >> 12;
    if small {
        if is_video {
            PDE_VOL_SMALL_TRUE | PDE_APERTURE_SMALL_VIDEO | ((shifted & 0x01ff_ffff) << 36)
        } else {
            PDE_VOL_SMALL_TRUE | PDE_APERTURE_SMALL_SYS_COHERENT | ((shifted & 0x0fff_ffff) << 36)
        }
    } else if is_video {
        PDE_VOL_BIG_TRUE | PDE_APERTURE_BIG_VIDEO | ((shifted & 0x01ff_ffff) << 4)
    } else {
        PDE_VOL_BIG_TRUE | PDE_APERTURE_BIG_SYS_COHERENT | ((shifted & 0x0fff_ffff) << 4)
    }
}

/// Exact `make_pte_maxwell` (`uvm_maxwell_mmu.c:213-287`).
#[inline]
pub const fn make_pte(aperture: Aperture, phys: u64, prot: Protection, cached: bool) -> u64 {
    let shifted = phys >> 12;
    let read_only = matches!(prot, Protection::ReadOnly);
    match aperture {
        Aperture::SystemCoherent => assemble_pte(
            shifted,
            0x0fff_ffff,
            PTE_APERTURE_SYS_COHERENT,
            read_only,
            cached,
        ),
        Aperture::Video => {
            assemble_pte(shifted, 0x01ff_ffff, PTE_APERTURE_VIDEO, read_only, cached)
        }
        Aperture::Peer(id) => assemble_pte(
            shifted,
            0x01ff_ffff,
            PTE_APERTURE_PEER | (((id as u64) & 0x7) << 29),
            read_only,
            cached,
        ),
    }
}

/// Shared Ver1 valid-PTE bit packing (VALID, READ_ONLY/WRITE_DISABLE, frame,
/// aperture/peer bits, VOL, KIND=PITCH): identical in 580 Maxwell and 470
/// Kepler once each caller applies its own aperture/width policy.
pub(crate) const fn assemble_pte(
    frame: u64,
    frame_mask: u64,
    aperture_and_peer_bits: u64,
    read_only: bool,
    cached: bool,
) -> u64 {
    let mut pte = PTE_VALID_TRUE | ((frame & frame_mask) << 4) | aperture_and_peer_bits;
    if read_only {
        pte |= PTE_READ_ONLY_TRUE | PTE_WRITE_DISABLE_TRUE;
    }
    if !cached {
        pte |= PTE_VOL_TRUE;
    }
    pte | (PTE_KIND_PITCH << 36)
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
    }
}
