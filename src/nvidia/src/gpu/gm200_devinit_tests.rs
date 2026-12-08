extern crate std;
use super::*;
use std::vec;
use std::vec::Vec;

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// One PCI expansion image at `base` with a PCIR at +0x40 (no NPDE).
fn image(b: &mut [u8], base: usize, size_512: u16, kind: u8, last: bool) {
    put16(b, base, 0xaa55);
    put16(b, base + 0x18, 0x40);
    let p = base + 0x40;
    put32(b, p, 0x5249_4350);
    put16(b, p + 0x0a, 0x18);
    put16(b, p + 0x10, size_512);
    b[p + 0x14] = kind;
    b[p + 0x15] = if last { 0x80 } else { 0 };
}

/// A 2-image ROM: image 0 (legacy, 0x2000 bytes) holds BIT; image 1 is type 0xe0 and holds
/// the `'I'` data, PMU table and app, reached through the `imaged_addr` remap.
fn synthetic_rom() -> Vec<u8> {
    let mut b = vec![0u8; 0x4000];
    image(&mut b, 0, 0x10, 0x00, false);
    image(&mut b, 0x2000, 0x10, 0xe0, true);
    // BIT header at 0x100: hdr 12, token size 6, 2 tokens.
    let bit = 0x100;
    b[bit..bit + 5].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T']);
    b[bit + 8] = 12;
    b[bit + 9] = 6;
    b[bit + 10] = 2;
    // Token 'I' v1, len 0x1c, offset 0x200 (in image 0).
    let t = bit + 12;
    b[t] = b'I';
    b[t + 1] = 1;
    put16(&mut b, t + 2, 0x1c);
    put16(&mut b, t + 4, 0x200);
    // Token 'p' v2, len 4, offset 0x220.
    let t = t + 6;
    b[t] = b'p';
    b[t + 1] = 2;
    put16(&mut b, t + 2, 4);
    put16(&mut b, t + 4, 0x220);
    // 'I' data: tables at logical 0x2400 len 8, scripts at 0x2410 len 4.
    put16(&mut b, 0x200 + 0x14, 0x2400);
    put16(&mut b, 0x200 + 0x16, 8);
    put16(&mut b, 0x200 + 0x18, 0x2410);
    put16(&mut b, 0x200 + 0x1a, 4);
    // 'p' -> PMU table pointer, logical 0x2100 (image 1 at physical 0x2000 + 0x100).
    put32(&mut b, 0x220, 0x2100);
    // PMU table (physical 0x2100): ver 1, hdr 4, len 6, cnt 2.
    let pt = 0x2000 + 0x100;
    b[pt..pt + 4].copy_from_slice(&[1, 4, 6, 2]);
    // Entry 0: type 1 (PRE_OS) -> 0x2300; entry 1: type 4 (DEVINIT) -> 0x2200.
    b[pt + 4] = PMU_APP_PRE_OS;
    put32(&mut b, pt + 4 + 2, 0x2300);
    b[pt + 10] = PMU_APP_DEVINIT;
    put32(&mut b, pt + 10 + 2, 0x2200);
    // DEVINIT app header (logical 0x2200 -> physical 0x2200).
    let a = 0x2200;
    put32(&mut b, a + 0x08, 0x40); // init_addr_pmu
    put32(&mut b, a + 0x0c, 0x800); // args_addr_pmu
    put32(&mut b, a + 0x10, 0x0); // boot base pmu
    put32(&mut b, a + 0x18, 0x0); // boot lo
    put32(&mut b, a + 0x1c, 0x8); // boot hi -> boot_size 8
    put32(&mut b, a + 0x20, 0x8); // code_size
    put32(&mut b, a + 0x24, 0x10); // data offset
    put32(&mut b, a + 0x28, 0x400); // data_addr_pmu
    put32(&mut b, a + 0x2c, 0x4); // data_size
    put32(&mut b, a + 0x30, 0xb00710); // boot word 0
    put32(&mut b, a + 0x38, 0xc0de0001); // code word 0
    put32(&mut b, a + 0x40, 0xda7a0001); // data word 0
                                         // PRE_OS app header.
    let a = 0x2300;
    put32(&mut b, a + 0x08, 0x80);
    put32(&mut b, a + 0x1c, 0x4);
    put32(&mut b, a + 0x20, 0x4);
    put32(&mut b, a + 0x24, 0x8);
    put32(&mut b, a + 0x2c, 0x4);
    // tables + scripts payload
    put32(&mut b, 0x2400, 0x7ab1e000);
    put32(&mut b, 0x2404, 0x7ab1e001);
    put32(&mut b, 0x2410, 0x5c417000);
    b
}

#[test]
fn image_walk_and_extent() {
    let b = synthetic_rom();
    let mut rd = |a: u32| b.get(a as usize).copied();
    let i0 = image_at(&mut rd, 0).unwrap();
    assert_eq!((i0.size, i0.kind, i0.last), (0x2000, 0, false));
    assert_eq!(rom_extent(&mut rd, PROM_WINDOW), Some(0x4000));
    assert_eq!(rom_extent(&mut rd, 0x3000), None);
}

#[test]
fn remap_bit_and_pmu_table() {
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    assert_eq!(rom.image0_size, 0x2000);
    assert_eq!(rom.imaged_addr, 0x2000);
    assert_eq!(rom.bit_offset, 0x100);
    let p = plan(&rom).unwrap();
    let d = p.devinit;
    assert_eq!(d.init_addr_pmu, 0x40);
    assert_eq!(d.args_addr_pmu, 0x800);
    assert_eq!((d.boot_addr, d.boot_size, d.boot_addr_pmu), (0x2230, 8, 0));
    assert_eq!((d.code_addr, d.code_size, d.code_addr_pmu), (0x2238, 8, 8));
    assert_eq!(
        (d.data_addr, d.data_size, d.data_addr_pmu),
        (0x2240, 4, 0x400)
    );
    assert_eq!(p.tables, (0x2400, 8));
    assert_eq!(p.scripts, (0x2410, 4));
    assert!(p.preos.is_some());
}

/// `synthetic_rom` with a 4 KiB type-3 image inserted before the 0xe0 image: the logical
/// addresses stay the same, but image 1 now starts at physical 0x3000, so the parser only
/// finds the payloads through a non-identity `Rom::addr` remap.
#[test]
fn remap_moves_payloads_behind_an_inserted_image() {
    let base = synthetic_rom();
    let mut b = vec![0u8; 0x5000];
    b[..0x2000].copy_from_slice(&base[..0x2000]);
    image(&mut b, 0x2000, 0x08, 0x03, false);
    b[0x3000..].copy_from_slice(&base[0x2000..]);
    let rom = Rom::new(&b).unwrap();
    assert_eq!(rom.image0_size, 0x2000);
    assert_eq!(rom.imaged_addr, 0x3000);
    let p = plan(&rom).unwrap();
    assert_eq!(p.devinit.init_addr_pmu, 0x40);
    assert_eq!(p.tables, (0x2400, 8));
    // Logical 0x2400 is physical 0x3400 (the inserted image holds zeros there).
    assert_eq!(rom.rd32(0x2400).unwrap(), 0x7ab1_e000);
    assert_eq!(rom.rd32(p.devinit.code_addr).unwrap(), 0xc0de_0001);
    assert_eq!(u32::from_le_bytes(b[0x2400..0x2404].try_into().unwrap()), 0);
}

#[test]
fn truncated_rom_fails_before_any_write() {
    let mut b = synthetic_rom();
    // Make the DEVINIT code size run past the end of the ROM.
    put32(&mut b, 0x2200 + 0x20, 0x10000);
    let rom = Rom::new(&b).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(_))));
}

#[test]
fn missing_devinit_app() {
    let mut b = synthetic_rom();
    b[0x2100 + 10] = 0x09;
    let rom = Rom::new(&b).unwrap();
    assert_eq!(plan(&rom), Err(Error::NoPmuApp(PMU_APP_DEVINIT)));
}

/// Register mock: records writes, emulates DMEM reads for `pmu_args`, completes scrub
/// immediately and sets `0x10a040` bit 13 once the falcon is started.
#[derive(Default)]
struct Mock {
    writes: Vec<(u32, u32)>,
    started: bool,
    polls_after_start: u32,
}

impl RegisterIo for Mock {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(match offset {
            0x0 => 0x1203_d0a1,
            0x200 => 0xc001_2020,
            0x10a10c => 0,
            0x10a040 => {
                if self.started {
                    self.polls_after_start += 1;
                    if self.polls_after_start > 3 {
                        0x2000
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            // DMEM read port: args pointer table returns 0x900 + index.
            0x10a1c4 => match self.writes.iter().rev().find(|w| w.0 == 0x10a1c0) {
                Some(&(_, 0x808)) => 0x900,
                Some(&(_, a)) => 0x1000 + a,
                None => 0,
            },
            _ => 0,
        })
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if offset == 0x10a100 && value == 2 {
            self.started = true;
        }
        self.writes.push((offset, value));
        Ok(())
    }
}

/// A truncated PRE_OS payload fails a mode-3 POST before the first PMU write, while
/// mode 2 (PRE_OS unused) still plans and posts.
#[test]
fn truncated_preos_fails_mode_3_before_any_write() {
    let mut b = synthetic_rom();
    // PRE_OS code size past the end of the ROM.
    put32(&mut b, 0x2300 + 0x20, 0x10000);
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    let mut io = Mock::default();
    assert!(matches!(
        post(&rom, &p, &mut io, &mut |_| {}, true),
        Err(Error::OutOfBounds(_))
    ));
    assert!(io.writes.is_empty());
    let mut io = Mock::default();
    post(&rom, &p, &mut io, &mut |_| {}, false).unwrap();
}

/// A payload whose end overflows u32 is out of bounds, not an arithmetic overflow.
#[test]
fn overflowing_payload_span_is_out_of_bounds() {
    let mut b = synthetic_rom();
    put32(&mut b, 0x2200 + 0x20, 0xffff_fff0);
    let rom = Rom::new(&b).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(_))));
}

#[test]
fn post_sequence_matches_nouveau_gm200() {
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    let mut io = Mock::default();
    let mut slept = 0u32;
    post(&rom, &p, &mut io, &mut |us| slept += us, false).unwrap();
    let w = &io.writes;
    // Falcon reset: disable (0x48 mask, irq clear, PMC off) then enable (PMC on, 0x40 rmw, 0x84).
    assert_eq!(w[0], (0x10a048, 0));
    assert_eq!(w[1], (0x10a014, 0xffff_ffff));
    assert_eq!(w[2], (0x200, 0xc001_0020));
    assert_eq!(w[3], (0x200, 0xc001_2020));
    assert_eq!(w[4], (0x10a040, 0));
    assert_eq!(w[5], (0x10a084, 0x1203_d0a1));
    // Boot code: non-secure IMEM port, block tag, 2 words, padded to 256 bytes.
    assert_eq!(w[6], (0x10a180, 0x0100_0000));
    assert_eq!(w[7], (0x10a188, 0));
    assert_eq!(w[8], (0x10a184, 0x00b0_0710));
    let imem_boot = w[8..].iter().take_while(|x| x.0 == 0x10a184).count();
    assert_eq!(imem_boot, 64);
    // Secure code upload follows.
    let i = 8 + imem_boot;
    assert_eq!(w[i], (0x10a180, 0x1100_0008));
    assert_eq!(w[i + 1], (0x10a188, 0));
    assert_eq!(w[i + 2], (0x10a184, 0xc0de_0001));
    // DMEM data, args lookups, tables, scripts, start.
    assert!(w.contains(&(0x10a1c0, 0x0100_0400)));
    assert!(w.contains(&(0x10a1c4, 0xda7a_0001)));
    assert!(w.contains(&(0x10a1c0, 0x808)));
    assert!(w.contains(&(0x10a1c0, 0x0100_0000 | (0x1000 + 0x908))));
    assert!(w.contains(&(0x10a1c4, 0x7ab1_e001)));
    assert!(w.contains(&(0x10a1c4, 0x5c41_7000)));
    let tail = &w[w.len() - 4..];
    assert_eq!(
        tail,
        &[
            (0x10a040, 0x5000),
            (0x10a104, 0x40),
            (0x10a10c, 0),
            (0x10a100, 2)
        ]
    );
    assert_eq!(slept, 300);
}

#[test]
fn devinit_timeout_is_reported() {
    struct Never(Mock);
    impl RegisterIo for Never {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            if o == 0x10a040 {
                Ok(0)
            } else {
                self.0.read32(o)
            }
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.0.write32(o, v)
        }
    }
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    let mut io = Never(Mock::default());
    assert_eq!(
        post(&rom, &p, &mut io, &mut |_| {}, false),
        Err(Error::DevinitTimeout)
    );
}

/// Real-ROM check (skipped unless `NV_RS_GM200_ROM` points at a PROM dump).
#[test]
fn real_rom_plan_if_available() {
    let Ok(path) = std::env::var("NV_RS_GM200_ROM") else {
        return;
    };
    let raw = std::fs::read(path).unwrap();
    let mut rd = |a: u32| raw.get(a as usize).copied();
    let len = rom_extent(&mut rd, PROM_WINDOW).expect("image chain");
    let rom = Rom::new(&raw[..len as usize]).unwrap();
    std::println!(
        "extent=0x{len:x} image0=0x{:x} imaged=0x{:x} bit=0x{:x}",
        rom.image0_size,
        rom.imaged_addr,
        rom.bit_offset
    );
    let p = plan(&rom).expect("GM200 devinit plan");
    std::println!("{p:#x?}");
    let gv100 = crate::gpu::vbios_devinit::parse_devinit_from_rom(&raw);
    std::println!(
        "GV100 HS parser on this ROM: {:?}",
        gv100.as_ref().map(|_| "ok")
    );
}

/// Checks an extracted `gm20x.fw` (path in `NV_RS_GM20X_FW`) carries the GM200 GR LS inputs.
#[test]
fn gm20x_pack_has_gm200_gr_ls_inputs_if_available() {
    use crate::gpu::{firmware_pack::Pack, legacy_hal::pre_gsp_boot::gm200_gr_ls as ls};
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    for d in [
        ls::NETLIST,
        ls::FECS_SIGNATURE,
        ls::FECS_BOOT_LOADER,
        ls::FECS_METADATA,
        ls::GPCCS_SIGNATURE,
        ls::GPCCS_BOOT_LOADER,
        ls::GPCCS_METADATA,
    ] {
        assert!(pack.descriptor(d).is_some(), "missing descriptor {d:#x}");
    }
    for (d, falcon) in [(ls::FECS_SIGNATURE, 2u32), (ls::GPCCS_SIGNATURE, 3)] {
        let rec = pack.descriptor(d).unwrap();
        assert_eq!(rec.stored.len(), ls::SIGNATURE_BYTES);
        let o = ls::SIGNATURE_FALCON_ID_OFFSET;
        let id = u32::from_le_bytes([
            rec.stored[o],
            rec.stored[o + 1],
            rec.stored[o + 2],
            rec.stored[o + 3],
        ]);
        assert_eq!(id, falcon);
    }
}

/// Checks an extracted `gm20x.fw` (`NV_RS_GM20X_FW`) carries the GM200 PMU LS RTOS: its
/// signature (falcon id 0) and a descriptor whose application fills the image.
#[test]
fn gm20x_pack_has_gm200_pmu_ls_if_available() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::{self, Workspace},
        legacy_hal::pre_gsp_boot::{gm200_gr_ls, gm200_pmu_ls as pmu},
        lsf_entry::Loader,
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    let sig = pack.descriptor(pmu::SIGNATURE).expect("PMU signature");
    assert_eq!(sig.stored.len(), gm200_gr_ls::SIGNATURE_BYTES);
    let o = gm200_gr_ls::SIGNATURE_FALCON_ID_OFFSET;
    let id = u32::from_le_bytes([
        sig.stored[o],
        sig.stored[o + 1],
        sig.stored[o + 2],
        sig.stored[o + 3],
    ]);
    assert_eq!(id, pmu::FALCON_ID);

    let mut ws: std::boxed::Box<Workspace> = std::boxed::Box::default();
    let mut decode = |d: u32| -> Vec<u8> {
        let rec = pack
            .descriptor(d)
            .unwrap_or_else(|| panic!("missing {d:#x}"));
        let n = rec.header.decoded_size as usize;
        let mut out = vec![0u8; n];
        firmware_unpack::unpack(
            rec.header,
            rec.stored,
            &mut out,
            &mut ws,
            firmware_unpack::Limits {
                max_output: n,
                max_blocks: 4096,
                max_symbols: 1 << 24,
            },
        )
        .expect("unpack");
        out
    };
    let desc = decode(pmu::DESCRIPTOR);
    let image = decode(pmu::IMAGE);
    assert_eq!(desc.len(), 668);
    assert_eq!(image.len(), 154_368);
    let w = |o: usize| u32::from_le_bytes([desc[o], desc[o + 1], desc[o + 2], desc[o + 3]]);
    assert_eq!((w(0), w(4), w(8)), (0x290, image.len() as u32, 4));
    let loader = Loader::parse(&desc).expect("descriptor");
    assert_eq!(loader.app_start + loader.app_size, image.len() as u32);
    assert!(loader.code_offset + loader.code_size <= loader.app_size);
    assert!(loader.data_offset + loader.data_size <= loader.app_size);
}

/// Composes the GM200 WPR image from an extracted `gm20x.fw` (`NV_RS_GM20X_FW`) and checks
/// the header table, LSB headers and placement. Writes the image to `NV_RS_GM200_WPR_OUT` if set.
#[test]
fn gm200_wpr_composes_from_pack_if_available() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::Workspace,
        wpr_blob::{self, Composed},
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    let mut scratch = std::vec![0u8; wpr_blob::gm200_scratch_bytes(&pack).unwrap()];
    let mut output = std::vec![0u8; 256 * 1024];
    let mut workspace = std::boxed::Box::new(Workspace::new());
    let mut composed = Composed::EMPTY;
    let base = 0x5_8000_0000u64;
    wpr_blob::compose_gm200_into(
        &pack,
        base,
        false,
        &mut workspace,
        &mut scratch,
        &mut output,
        &mut composed,
    )
    .expect("compose");
    assert_eq!(composed.count, 2);
    assert_eq!(composed.total_bytes % 4096, 0);
    let w = |o: usize| u32::from_le_bytes(output[o..o + 4].try_into().unwrap());
    // WPR header table: GPCCS (3), FECS (2), terminator.
    let mut ids = std::vec::Vec::new();
    for slot in 0..2 {
        let h = slot * 24;
        ids.push(w(h));
        assert_eq!(w(h + 8), 0, "bootstrap owner must be the PMU");
        assert_eq!(w(h + 12), 0, "nothing is lazy without a PMU RTOS");
        assert_eq!(w(h + 16), 2, "binary version from the v1 signature");
        assert_eq!(w(h + 20), 1, "status COPY");
        let lsb = w(h + 4) as usize;
        assert_eq!(w(lsb + 72), w(h), "LSB signature falcon id");
        let image = w(lsb + 192) as usize;
        assert_eq!(image % 4096, 0);
        assert!(image < composed.total_bytes as usize);
    }
    assert_eq!(ids, [3, 2]);
    assert_eq!(w(48), u32::MAX);
    for placed in composed.clients.iter().flatten() {
        assert!(placed.boot_descriptor);
        std::eprintln!(
            "falcon {} image {:#x} bytes {:#x} lsb {:#x} bl-data {:#x}",
            placed.falcon_id,
            placed.placement.image_offset,
            placed.image_bytes,
            placed.placement.lsb_offset,
            placed.placement.bootloader_data_offset
        );
    }
    std::eprintln!("total {:#x}", composed.total_bytes);
    if let Ok(out) = std::env::var("NV_RS_GM200_WPR_OUT") {
        std::fs::write(out, &output[..composed.total_bytes as usize]).unwrap();
    }
}

/// Composes the 580-style GM200 image with the PMU LS RTOS (`compose_gm200_rtos_into`) from
/// `gm20x.fw` (`NV_RS_GM20X_FW`), with the M40's PMU HWCFG `0x400d40c0` (40 KiB DMEM).
/// Checks order, owner, lazy flags, the PMU image bytes and its argument offset. Writes the
/// image to `NV_RS_GM200_RTOS_WPR_OUT` if set.
#[test]
fn gm200_rtos_wpr_composes_from_pack_if_available() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::{self, Workspace},
        legacy_hal::pre_gsp_boot::gm200_pmu_ls as pmu,
        wpr_blob::{self, Composed},
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    let mut scratch = std::vec![0u8; wpr_blob::gm200_scratch_bytes(&pack).unwrap()];
    let mut output = std::vec![0u8; 256 * 1024];
    let mut workspace = std::boxed::Box::new(Workspace::new());
    let mut composed = Composed::EMPTY;
    let base = 0x5_9804_0000u64;
    const HWCFG: u32 = 0x400d_40c0;
    wpr_blob::compose_gm200_rtos_into(
        &pack,
        base,
        false,
        HWCFG,
        &mut workspace,
        &mut scratch,
        &mut output,
        &mut composed,
    )
    .expect("compose");
    assert_eq!(composed.count, 3);
    assert!(composed.total_bytes as usize <= output.len());
    let w = |o: usize| u32::from_le_bytes(output[o..o + 4].try_into().unwrap());
    let mut ids = std::vec::Vec::new();
    for slot in 0..3 {
        let h = slot * 24;
        let id = w(h);
        ids.push(id);
        assert_eq!(w(h + 8), 0, "bootstrap owner word 0 (PMU)");
        assert_eq!(
            w(h + 12),
            u32::from(id != 0),
            "every client but the PMU is lazy"
        );
        assert_eq!(w(h + 20), 1, "status COPY");
        let lsb = w(h + 4) as usize;
        assert_eq!(w(lsb + 72), id, "LSB signature falcon id");
    }
    assert_eq!(ids, [3, 2, 0]);
    assert_eq!(w(72), u32::MAX);

    let placed = composed
        .clients
        .iter()
        .flatten()
        .find(|c| c.falcon_id == 0)
        .expect("PMU placed");
    assert_eq!(placed.image_bytes, 154_368);
    assert!(placed.boot_descriptor);
    let rec = pack.descriptor(pmu::IMAGE).unwrap();
    let mut image = std::vec![0u8; rec.header.decoded_size as usize];
    let n = image.len();
    firmware_unpack::unpack(
        rec.header,
        rec.stored,
        &mut image,
        &mut workspace,
        firmware_unpack::Limits {
            max_output: n,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .unwrap();
    let at = placed.placement.image_offset as usize;
    assert!(output[at..at + n] == image[..], "PMU image copied verbatim");
    // The PMU boot descriptor (`lsf_entry`): argc = 1 at +0x4c, argv = the argument
    // offset (top of the 40 KiB DMEM minus 0x30) at +0x50.
    let bl = placed.placement.bootloader_data_offset as usize;
    assert_eq!(w(bl + 0x4c), 1, "argc");
    assert_eq!(w(bl + 0x50), 0xa000 - 0x30, "argv");
    for c in composed.clients.iter().flatten() {
        std::eprintln!(
            "falcon {} image {:#x} bytes {:#x} lsb {:#x} bl-data {:#x}",
            c.falcon_id,
            c.placement.image_offset,
            c.image_bytes,
            c.placement.lsb_offset,
            c.placement.bootloader_data_offset
        );
    }
    std::eprintln!("total {:#x}", composed.total_bytes);
    if let Ok(out) = std::env::var("NV_RS_GM200_RTOS_WPR_OUT") {
        std::fs::write(out, &output[..composed.total_bytes as usize]).unwrap();
    }
}

/// Patches the 580 GM20x ACR HS image (`gm20x.fw`, `NV_RS_GM20X_FW`) with the region the
/// kernel picks on a 23040 MiB M40 and checks the V1 descriptor words at data + 0x200.
#[test]
fn gm20x_acr_descriptor_patch_if_available() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::{self, Limits, Workspace},
        gp106_acr::{patch_wpr, WprRegion},
        nvdec_hs_run::Layout,
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse");
    let mut ws = std::boxed::Box::new(Workspace::new());
    let mut decode = |bundle: u32, tag: u32| {
        let rec = pack.tagged(bundle, tag).expect("record");
        let mut out = std::vec![0u8; rec.header.decoded_size as usize];
        let limits = Limits {
            max_output: out.len(),
            max_blocks: 4096,
            max_symbols: 1 << 24,
        };
        firmware_unpack::unpack(rec.header, rec.stored, &mut out, &mut ws, limits).expect("unpack");
        out
    };
    let mut image = decode(0x0114_32b8, 0x23);
    let meta = decode(0x0114_32b8, 0x18);
    let m = |i: usize| u32::from_le_bytes(meta[i * 4..i * 4 + 4].try_into().unwrap());
    let (data_off, data_size) = (m(2), m(3));
    assert_eq!((data_off, data_size), (0x1800, 0xf00));
    let before = image.clone();
    let vram = 23040u64 << 20;
    let shadow = (vram - (128 << 20)) & !0x3_ffff;
    let region = WprRegion {
        primary: shadow + 0x4_0000,
        shadow,
        bytes: 0x4_0000,
        attributes: [12; 2],
    };
    patch_wpr(
        &mut image,
        Layout([m(0), m(1), data_off, data_size, 0, 0, 0, 0, 0]),
        region,
    )
    .unwrap();
    let d = data_off as usize + 0x200;
    let w = |o: usize| u32::from_le_bytes(image[d + o..d + o + 4].try_into().unwrap());
    assert_eq!(w(0x10), 1, "wpr_region_id");
    assert_eq!(w(0x1c), 2, "no_regions");
    assert_eq!(w(0x20), (region.primary >> 8) as u32);
    assert_eq!(w(0x24), ((region.primary + 0x4_0000) >> 8) as u32);
    assert_eq!((w(0x28), w(0x2c), w(0x30), w(0x34)), (1, 12, 12, 2));
    assert_eq!(w(0x38), (shadow >> 8) as u32, "shadow start");
    // Nothing outside the descriptor changes (the HS signature at data + 0xe10 included).
    for (i, (a, b)) in before.iter().zip(&image).enumerate() {
        if a != b {
            assert!((d..d + 0x78).contains(&i), "byte {i:#x} changed");
        }
    }
}

/// The GM200 PMU LS boot words (boot vector, OS word) from an extracted `gm20x.fw`
/// (`NV_RS_GM20X_FW`): the descriptor is version 4 with a single-part image, and the boot
/// vector lies inside the loader's code.
#[test]
fn gm200_pmu_boot_words_from_pack_if_available() {
    use crate::gpu::{
        firmware_pack::Pack, firmware_unpack::Workspace, pmu_level::gm200_pmu_boot_words,
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    let mut ws: std::boxed::Box<Workspace> = std::boxed::Box::default();
    let mut scratch = vec![0u8; 0x1000];
    let words = gm200_pmu_boot_words(&pack, &mut scratch, &mut ws).expect("GM200 PMU boot words");
    std::println!(
        "gm200 pmu boot_vector={:#x} os_version={:#x}",
        words.boot_vector,
        words.os_version
    );
    // The same words the traced V100 Load writes (0x10a104, 0x10a080).
    assert_eq!(words.boot_vector, 0x5e00);
    assert_eq!(words.os_version, 0x249_8436);
}

/// The GM200 GR netlist in `gm20x.fw` (`gm200_gr_ls::NETLIST`) decodes and holds the
/// regions golden context creation replays: 4 (`sw_bundle_init`, 8-byte pairs), 5
/// (`sw_ctx_load`, 12-byte triples) and 7 (`sw_method_init`, 8-byte pairs). Prints every
/// region id and size.
#[test]
fn gm200_netlist_regions_from_pack_if_available() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::{self, Workspace},
        gr_netlist::{Limits, Netlist},
        legacy_hal::pre_gsp_boot::gm200_gr_ls::NETLIST,
    };
    let Ok(path) = std::env::var("NV_RS_GM20X_FW") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read gm20x.fw");
    let pack = Pack::parse(&bytes).expect("parse gm20x.fw");
    let record = pack.descriptor(NETLIST).expect("GM200 netlist record");
    let size = record.header.decoded_size as usize;
    let mut output = vec![0u8; size];
    let mut ws: std::boxed::Box<Workspace> = std::boxed::Box::default();
    firmware_unpack::unpack(
        record.header,
        record.stored,
        &mut output,
        &mut ws,
        firmware_unpack::Limits {
            max_output: size,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .expect("unpack GM200 netlist");
    let netlist = Netlist::parse(
        &output,
        Limits {
            max_bytes: size,
            max_regions: 4096,
        },
    )
    .expect("parse GM200 netlist");
    // NV_RS_DUMP_REGION=<id>: print that region as 8-byte (address, value) pairs.
    if let Some(id) = std::env::var("NV_RS_DUMP_REGION")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        if let Some(region) = netlist.get(id) {
            for pair in region.bytes.as_chunks::<8>().0 {
                let a = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let v = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                std::println!("region {id} {a:#08x} {v:#010x}");
            }
        }
    }
    for region in netlist.regions() {
        std::println!(
            "gm200 netlist region {:#x} offset {:#x} bytes {:#x}",
            region.id,
            region.offset,
            region.bytes.len()
        );
    }
    let bundle = netlist.get(4).expect("region 4").bytes;
    let ctx_load = netlist.get(5).expect("region 5").bytes;
    let method = netlist.get(7).expect("region 7").bytes;
    assert!(!bundle.is_empty() && bundle.len().is_multiple_of(8));
    assert!(!ctx_load.is_empty() && ctx_load.len().is_multiple_of(12));
    assert!(method.len().is_multiple_of(8));
}
