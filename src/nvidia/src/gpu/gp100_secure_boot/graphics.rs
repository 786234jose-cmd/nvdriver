// SPDX-License-Identifier: MIT
//! GR and PFIFO around the ACR's run: their reset and the MMU's debug buffers.
use super::{mask, memory::Layout, read, Error, Host};
use crate::gpu::{
    gv11b_gr::{
        FB_MMU_CTRL, FB_MMU_DEBUG_CTRL, FB_MMU_DEBUG_RD as FB_MMU_READ,
        FB_MMU_DEBUG_WR as FB_MMU_WRITE,
    },
    legacy_hal::pre_gsp_boot::NV_PMC_ENABLE as PMC_ENABLE,
};

const CTRL_BITS: u32 = 0x1800;
/// The size of the debug buffers in `FB_MMU_DEBUG_CTRL`.
const SIZE_BITS: u32 = 0x6_0000;

/// A reset cycle of the engines with these `NV_PMC_ENABLE` bits.
pub fn cycle<H: Host>(host: &mut H, bits: u32) -> Result<(), Error> {
    for value in [0, bits] {
        mask(host, PMC_ENABLE, bits, value)?;
        host.read32(PMC_ENABLE)?;
        host.delay_us(2);
    }
    Ok(())
}

/// Puts these engines into reset, which stops FECS and GPCCS.
pub fn reset<H: Host>(host: &mut H, bits: u32) -> Result<(), Error> {
    mask(host, PMC_ENABLE, bits, 0)?;
    if read(host, PMC_ENABLE)? & bits != 0 {
        return Err(Error::Fault);
    }
    Ok(())
}

/// The hub MMU's debug buffers, which PGRAPH's setup copies into the GPC MMUs.
const HUB: [u32; 4] = [FB_MMU_CTRL, FB_MMU_DEBUG_CTRL, FB_MMU_WRITE, FB_MMU_READ];
/// From each of these registers to its copy at 0x1fac80, 0x1facc4, 0x1facc8 and 0x1faccc.
/// Nouveau's `gp100_fb_init_unkn` writes the copies on this chip, and does not say who reads them.
/// NVIDIA's driver 580.178.04 writes the same words to both sets of a Tesla P100.
const COPY: u32 = 0xf_a000;
/// The bits that this driver sets; `FB_MMU_CTRL` has status bits too.
const HUB_BITS: [u32; 4] = [CTRL_BITS, SIZE_BITS, u32::MAX, u32::MAX];
/// The same without 0x1fac80, which does not keep every bit: NVIDIA's driver writes 0x208001, and
/// it read as 1 on a running card.
const COPY_BITS: [u32; 4] = [0, SIZE_BITS, u32::MAX, u32::MAX];

/// The words of the registers in `HUB`, and those of their copies. `None` stands for the same
/// words.
#[derive(Clone, Copy, Debug)]
pub struct MmuBuffers {
    hub: [u32; 4],
    copies: Option<[u32; 4]>,
}

fn words<H: Host>(host: &mut H, offset: u32) -> Result<[u32; 4], Error> {
    let mut words = [0; 4];
    for (word, register) in words.iter_mut().zip(HUB) {
        *word = read(host, register + offset)?;
    }
    Ok(words)
}

impl MmuBuffers {
    /// What is set now. The addresses belong to the previous driver.
    pub fn read<H: Host>(host: &mut H) -> Result<Self, Error> {
        Ok(Self {
            hub: words(host, 0)?,
            copies: Some(words(host, COPY)?),
        })
    }

    pub fn of(layout: Layout) -> Self {
        let [write, read] = [layout.mmu_write(), layout.mmu_read()].map(|at| (at >> 8) as u32);
        Self {
            hub: [0x1800, 0x4_0000, write, read],
            copies: None,
        }
    }

    /// Copies that were saved go back also when the first four registers fail. The first error is
    /// returned.
    pub fn write<H: Host>(self, host: &mut H) -> Result<(), Error> {
        let set = write_hub(host, self.hub);
        let copies = match self.copies {
            Some(saved) => saved,
            None => set?,
        };
        let copied = HUB
            .into_iter()
            .zip(copies)
            .try_for_each(|(register, word)| host.write32(register + COPY, word))
            .map_err(Error::from)
            .and_then(|()| kept(host, COPY, copies, COPY_BITS));
        set.and(copied).map(|_| ())
    }
}

/// Returns what the registers read as then.
fn write_hub<H: Host>(host: &mut H, wanted: [u32; 4]) -> Result<[u32; 4], Error> {
    let [control, size, write_at, read_at] = wanted;
    mask(host, FB_MMU_CTRL, CTRL_BITS, control)?;
    host.write32(FB_MMU_WRITE, write_at)?;
    host.write32(FB_MMU_READ, read_at)?;
    mask(host, FB_MMU_DEBUG_CTRL, SIZE_BITS, size)?;
    kept(host, 0, wanted, HUB_BITS)
}

/// Returns what the registers read as when they have these `bits` as wanted.
fn kept<H: Host>(
    host: &mut H,
    offset: u32,
    wanted: [u32; 4],
    bits: [u32; 4],
) -> Result<[u32; 4], Error> {
    let now = words(host, offset)?;
    let mut words = wanted.into_iter().zip(now).zip(bits);
    if words.all(|((wanted, now), bits)| (wanted ^ now) & bits == 0) {
        Ok(now)
    } else {
        Err(Error::Fault)
    }
}
