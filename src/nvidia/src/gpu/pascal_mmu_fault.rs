//! The log text of an MMU fault that PFIFO reports, in the words of NVIDIA's driver. For a write to an
//! unmapped address on a Tesla P100, 580.178.04 logs `MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_0
//! faulted @ 0xde_adbe0000. Fault is of type FAULT_PDE ACCESS_TYPE_WRITE`.
//!
//! Public sources, both MIT:
//! - Nouveau `nvkm/engine/fifo/gp100.c` (`gp100_fifo_intr_mmu_fault_unit`): the fields of the INFO word.
//! - open-gpu-kernel-modules: the clients (`NV_PFAULT_CLIENT_*` in `hwref/pascal/gp100/dev_fault.h`), the
//!   words for the fault types (`kgmmuGetFaultTypeString_GP100`) and the spelling of the client names
//!   (`kernel_fifo_tu102.c`).

use super::gsp_xid::Line;

/// Fits the longest text.
pub const TEXT_BYTES: usize = 160;

/// Clients of a HUB, by number.
const HUB_CLIENTS: [&[u8]; 0x36] = [
    b"VIP",
    b"CE0",
    b"CE1",
    b"DNISO",
    b"FE",
    b"FECS",
    b"HOST",
    b"HOST_CPU",
    b"HOST_CPU_NB",
    b"ISO",
    b"MMU",
    b"NVDEC0",
    b"",
    b"NVENC1",
    b"NISO",
    b"P2P",
    b"PD",
    b"PERF",
    b"PMU",
    b"RASTERTWOD",
    b"SCC",
    b"SCC_NB",
    b"SEC2",
    b"SSYNC",
    b"CE2",
    b"XV",
    b"MMU_NB",
    b"NVENC0",
    b"DFALCON",
    b"SKED",
    b"AFALCON",
    b"DONT_CARE",
    b"HSCE0",
    b"HSCE1",
    b"HSCE2",
    b"HSCE3",
    b"HSCE4",
    b"HSCE5",
    b"HSCE6",
    b"HSCE7",
    b"HSCE8",
    b"HSCE9",
    b"HSHUB",
    b"PTP_X0",
    b"PTP_X1",
    b"PTP_X2",
    b"PTP_X3",
    b"PTP_X4",
    b"PTP_X5",
    b"PTP_X6",
    b"PTP_X7",
    b"NVENC2",
    b"VPR_SCRUBBER0",
    b"VPR_SCRUBBER1",
];

/// Fault types, by number.
const FAULT_TYPES: [&[u8]; 16] = [
    b"FAULT_PDE",
    b"FAULT_PDE_SIZE",
    b"FAULT_PTE",
    b"FAULT_VA_LIMIT_VIOLATION",
    b"FAULT_UNBOUND_INST_BLOCK",
    b"FAULT_PRIV_VIOLATION",
    b"FAULT_RO_VIOLATION",
    b"",
    b"FAULT_PITCH_MASK_VIOLATION",
    b"FAULT_WORK_CREATION",
    b"FAULT_UNSUPPORTED_APERTURE",
    b"FAULT_COMPRESSION_FAILURE",
    b"FAULT_INFO_TYPE_UNSUPPORTED_KIND",
    b"FAULT_INFO_TYPE_REGION_VIOLATION",
    b"FAULT_INFO_TYPE_POISONED",
    b"FAULT_INFO_TYPE_ATOMIC_VIOLATION",
];

const ACCESS_TYPES: [&[u8]; 4] = [b"READ", b"WRITE", b"ATOMIC", b"PREFETCH"];

/// Name and number of a client of a GPC. Every TPC has an L1, a T1 and a PE.
fn gpc_client(id: u32) -> Option<(&'static [u8], Option<u32>)> {
    const OF_A_TPC: [&[u8]; 3] = [b"L1", b"T1", b"PE"];
    let of_a_tpc = |i: u32, tpc: u32| Some((OF_A_TPC[(i % 3) as usize], Some(tpc + i / 3)));
    match id {
        0x00..=0x0b => of_a_tpc(id, 0),
        0x0c => Some((b"RAST", None)),
        0x0d => Some((b"GCC", None)),
        0x0e => Some((b"GPCCS", None)),
        0x0f..=0x12 => Some((b"PROP", Some(id - 0x0f))),
        0x13 => Some((b"GPM", None)),
        0x14..=0x2b => of_a_tpc(id - 0x14, 4),
        0x30..=0x3b => Some((b"TPCCS", Some(id - 0x30))),
        _ => None,
    }
}

/// Writes the text for a fault at `va` with the INFO word `info`; returns its length. Without `info`
/// the text has the address only. The clients of a GPC belong to the graphics engine; for a client of
/// a HUB the word does not say which engine it worked for.
pub fn text(out: &mut [u8], va: u64, info: Option<u32>) -> usize {
    let mut w = Line { out, len: 0 };
    w.put(b"MMU Fault: ");
    if let Some(info) = info {
        let client = info >> 8 & 0x7f;
        let name = if info & 1 << 20 == 0 {
            w.put(b"ENGINE GRAPHICS GPC");
            w.dec(info >> 24 & 0x1f);
            w.put(b" GPCCLIENT_");
            gpc_client(client)
        } else {
            w.put(b"HUBCLIENT_");
            let name = HUB_CLIENTS
                .get(client as usize)
                .filter(|name| !name.is_empty());
            name.map(|name| (*name, None))
        };
        if let Some((name, number)) = name {
            w.put(name);
            if let Some(number) = number {
                w.byte(b'_');
                w.dec(number);
            }
        } else {
            w.put(b"0x");
            w.hex(u64::from(client), 2);
        }
        w.byte(b' ');
    }
    w.put(b"faulted @ 0x");
    w.hex(va >> 32, 1);
    w.byte(b'_');
    w.hex(va & 0xffff_ffff, 8);
    if let Some(info) = info {
        w.put(b". Fault is of type ");
        let name = FAULT_TYPES
            .get((info & 0x1f) as usize)
            .filter(|name| !name.is_empty());
        w.put(name.copied().unwrap_or(b"UNRECOGNIZED_FAULT"));
        w.put(b" ACCESS_TYPE_");
        match ACCESS_TYPES.get((info >> 16 & 7) as usize) {
            Some(name) => w.put(name),
            None => w.dec(info >> 16 & 7),
        }
    }
    w.len
}

#[cfg(test)]
#[path = "pascal_mmu_fault_tests.rs"]
mod tests;
