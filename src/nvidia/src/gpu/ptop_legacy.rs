//! `NV_PTOP_DEVICE_INFO` (`0x22700`) on Kepler..Pascal: engine type -> runlist.
//!
//! Layout as nouveau `gk104_top_oneinit`: each entry word has its kind in bits 1:0
//! (1 DATA, 2 ENUM, 3 ENGINE_TYPE); bit 31 chains the next word into the same
//! engine. ENUM carries the runlist in bits 24:21 when bit 4 is set; ENGINE_TYPE
//! the type in bits 30:2; DATA the instance in bits 29:26. M40 (GM200) table,
//! read 2026-12-05: GR and CE2 on runlist 0, CE0 4, CE1 5, NVDEC 1, NVENC0 2,
//! NVENC1 6, SEC 3.

/// PTOP engine types (nouveau `gk104_top_oneinit`).
pub const TOP_GR: u32 = 0x00;
pub const TOP_CE0: u32 = 0x01;
pub const TOP_CE2: u32 = 0x03;
pub const TOP_SEC: u32 = 0x0d;
pub const TOP_NVENC0: u32 = 0x0e;
pub const TOP_NVENC1: u32 = 0x0f;
pub const TOP_NVDEC: u32 = 0x10;
/// Pascal+: a copy engine whose index is the DATA instance.
pub const TOP_CE: u32 = 0x13;

/// NV2080 engine types this table answers for.
const ENGINE_GR0: u32 = 0x01;
const ENGINE_COPY0: u32 = 0x09;
const ENGINE_NVDEC0: u32 = 0x13;
const ENGINE_NVENC0: u32 = 0x1b;
const ENGINE_NVENC1: u32 = 0x1c;
const ENGINE_SEC2: u32 = 0x26;

/// Runlist per NV2080 engine type (index), `NONE` where the GPU has no such engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Runlists(pub [u8; 64]);

pub const NONE: u8 = 0xff;

impl Runlists {
    pub const fn empty() -> Self {
        Self([NONE; 64])
    }

    /// The runlist of NV2080 engine type `engine`.
    pub fn get(&self, engine: u32) -> Option<u32> {
        let rl = *self.0.get(engine as usize)?;
        (rl != NONE).then_some(u32::from(rl))
    }

    fn set(&mut self, engine: u32, runlist: u32) {
        if let Some(slot) = self.0.get_mut(engine as usize) {
            *slot = runlist as u8;
        }
    }
}

/// NV2080 engine type of a PTOP engine type and instance.
const fn nv2080_engine(top_type: u32, instance: u32) -> Option<u32> {
    match top_type {
        TOP_GR => Some(ENGINE_GR0),
        TOP_CE0..=TOP_CE2 => Some(ENGINE_COPY0 + (top_type - TOP_CE0)),
        TOP_CE if instance < 20 => Some(ENGINE_COPY0 + instance),
        TOP_NVDEC => Some(ENGINE_NVDEC0 + instance),
        // Type 0x0e is instanced on GP100 (NVENC0..2 on separate runlists).
        TOP_NVENC0 => Some(ENGINE_NVENC0 + instance),
        TOP_NVENC1 => Some(ENGINE_NVENC1),
        TOP_SEC => Some(ENGINE_SEC2),
        _ => None,
    }
}

/// Reads the 64 entries through `read32` (BAR0 offset -> value).
/// `None` when a read fails (PRI error or all-ones): an unreadable table is not
/// an empty one, so callers must not cache it.
pub fn runlists(mut read32: impl FnMut(u32) -> u32) -> Option<Runlists> {
    let mut out = Runlists::empty();
    let (mut top_type, mut runlist, mut instance) = (None, None, 0u32);
    for i in 0..64u32 {
        let word = read32(0x2_2700 + i * 4);
        if word >> 20 == 0xbad || word == u32::MAX {
            return None;
        }
        match word & 3 {
            0 => continue,
            1 => instance = (word >> 26) & 0xf,
            2 if word & 0x10 != 0 => runlist = Some((word >> 21) & 0xf),
            3 => top_type = Some((word >> 2) & 0x1fff_ffff),
            _ => {}
        }
        if word & 0x8000_0000 != 0 {
            continue;
        }
        if let (Some(t), Some(rl)) = (top_type, runlist) {
            if let Some(engine) = nv2080_engine(t, instance) {
                out.set(engine, rl);
            }
        }
        (top_type, runlist, instance) = (None, None, 0);
    }
    Some(out)
}

#[cfg(test)]
#[path = "ptop_legacy_tests.rs"]
mod tests;
