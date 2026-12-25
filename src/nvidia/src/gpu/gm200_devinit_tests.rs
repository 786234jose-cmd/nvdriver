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

#[test]
fn corrupt_pmu_table_and_app_pointers_near_u32_max_return_out_of_bounds() {
    // Table pointer at u32::MAX overflows `table + 1` in debug or wraps to offset 0 in release.
    let mut b = synthetic_rom();
    put32(&mut b, 0x220, u32::MAX);
    let rom = Rom::new(&b).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(_))));

    // Entry length < 6 causes `e + 2` to read past the entry header.
    let mut b = synthetic_rom();
    b[0x2100 + 2] = 4;
    let rom = Rom::new(&b).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(_))));

    // App data pointer near u32::MAX overflows `d + 0x18` in debug or wraps to offset 0 in release.
    let mut b = synthetic_rom();
    put32(&mut b, 0x2100 + 10 + 2, 0xffff_fff0);
    let rom = Rom::new(&b).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(_))));
}

#[test]
fn pri_fault_words_never_complete_scrub_or_devinit() {
    struct FaultReg {
        inner: Mock,
        scrub_word: Option<u32>,
        status_word: Option<u32>,
    }
    impl RegisterIo for FaultReg {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            if o == 0x10a10c {
                if let Some(v) = self.scrub_word {
                    return Ok(v);
                }
            }
            if o == 0x10a040 {
                if let Some(v) = self.status_word {
                    return Ok(v);
                }
            }
            self.inner.read32(o)
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.inner.write32(o, v)
        }
    }

    // 0xbadf_5000 has bits 2:1 clear, so a naive `& 0x6 == 0` check mistakes a PRI fault for scrubbed.
    let mut io = FaultReg {
        inner: Mock::default(),
        scrub_word: Some(0xbadf_5000),
        status_word: None,
    };
    assert_eq!(
        pmu_falcon_reset(&mut io, &mut |_| {}),
        Err(Error::ScrubTimeout)
    );

    // Bus-loss 0xffff_ffff and PRI fault 0xbadf_2000 both have bit 13 set; neither may complete POST
    // or advance into PRE_OS upload/reset.
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    for bad in [u32::MAX, 0xbadf_2000] {
        let mut io = FaultReg {
            inner: Mock::default(),
            scrub_word: None,
            status_word: Some(bad),
        };
        let res = post(&rom, &p, &mut io, &mut |_| {}, true);
        assert!(
            matches!(res, Err(Error::Io(_)) | Err(Error::DevinitTimeout)),
            "bad status {bad:#010x} returned {res:?}"
        );
        let start_writes = io
            .inner
            .writes
            .iter()
            .filter(|&&(reg, val)| reg == 0x10a100 && val == 2)
            .count();
        assert_eq!(start_writes, 1, "PRE_OS must not start after {bad:#010x}");
    }
}

#[test]
fn maxwell_devinit_attempt_guards_pri_faults_like_run() {
    assert!(is_posted(POSTED_BIT));
    assert!(!is_posted(0));
    assert!(!is_posted(u32::MAX));
    assert!(!is_posted(0xbadf_3002));
    assert!(!is_posted(0xbad0_0002));
    let src = include_str!("../../kernel/maxwell_devinit.rs");
    assert!(
        !src.contains("let posted = posted_reg & dv::POSTED_BIT != 0;"),
        "maxwell_devinit::attempt must reject PRI fault words just like run()"
    );
    assert!(
        src.contains("is_pri_fault_word(shadow)"),
        "maxwell_devinit::attempt must not write back a faulted PCI_ROM_SHADOW_REG value"
    );
    let run_body = &src[src.find("pub(crate) fn run(").expect("run() present")..];
    let guard_at = run_body
        .find("if mode > 3")
        .expect("mode > 3 guard present in run()");
    let attempt_at = run_body
        .find("attempt(guard, dev_key, mode)")
        .expect("attempt() call in run()");
    let read_at = run_body
        .find("guard.read(")
        .expect("register read in run()");
    assert!(
        guard_at < attempt_at && guard_at < read_at,
        "maxwell_devinit::run must reject modes above 3 before attempt() or any register access"
    );
    // The guard opens unconditionally (`if mode > 3 {`, no `&&` / `||`) and its whole body is
    // the -EINVAL return.
    let guard_block = &run_body[guard_at..];
    let guard_block = &guard_block[..guard_block.find('}').expect("guard block closes")];
    let (head, body) = guard_block.split_once('{').expect("guard block opens");
    assert_eq!(
        head.trim(),
        "if mode > 3",
        "mode > 3 guard must not be conditional"
    );
    assert_eq!(
        body.trim(),
        "return Err(-22);",
        "mode > 3 guard in run() must return -EINVAL before attempt()"
    );
}

#[test]
fn misaligned_pmu_code_destinations_are_rejected_before_upload() {
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let base = plan(&rom).unwrap();

    // Misaligned DEVINIT boot and code destinations fail preflight before any MMIO.
    for (boot_pmu, code_pmu, bad) in [
        (
            base.devinit.boot_addr_pmu | 1,
            base.devinit.code_addr_pmu,
            base.devinit.boot_addr_pmu | 1,
        ),
        (
            base.devinit.boot_addr_pmu,
            base.devinit.code_addr_pmu | 2,
            base.devinit.code_addr_pmu | 2,
        ),
    ] {
        let mut p = base;
        p.devinit.boot_addr_pmu = boot_pmu;
        p.devinit.code_addr_pmu = code_pmu;
        assert_eq!(
            preflight_app(&rom, &p.devinit),
            Err(Error::OutOfBounds(bad))
        );
    }

    // Misaligned PRE_OS destination fails post(..., run_preos = true) before the first PMU write.
    let mut p = base;
    let mut preos = p.preos.expect("synthetic_rom has preos");
    preos.code_addr_pmu |= 1;
    p.preos = Some(preos);
    let mut io = Mock::default();
    assert_eq!(
        post(&rom, &p, &mut io, &mut |_| {}, true),
        Err(Error::OutOfBounds(preos.code_addr_pmu))
    );
    assert!(
        io.writes.is_empty(),
        "misaligned PRE_OS must fail before any MMIO write"
    );
}

#[test]
fn pmu_args_rejects_pri_fault_words_on_both_pointer_reads() {
    struct FaultArgs {
        reads: [u32; 2],
        idx: usize,
        writes: std::vec::Vec<(u32, u32)>,
    }
    impl RegisterIo for FaultArgs {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            assert_eq!(o, 0x10_a1c4);
            let v = self.reads[self.idx];
            self.idx += 1;
            Ok(v)
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.writes.push((o, v));
            Ok(())
        }
    }

    // First read faulted: must not issue the second indirect address write.
    let mut io1 = FaultArgs {
        reads: [0xbadf_3000, 0x1000],
        idx: 0,
        writes: std::vec::Vec::new(),
    };
    assert_eq!(
        pmu_args(&mut io1, 0x208, 0x08),
        Err(Error::Io(NvStatus(0xffff)))
    );
    assert_eq!(io1.writes, std::vec![(0x10_a1c0, 0x208)]);

    // Second read faulted: must return I/O error instead of handing a fault word to pmu_data.
    let mut io2 = FaultArgs {
        reads: [0x0400, 0xbadf_2000],
        idx: 0,
        writes: std::vec::Vec::new(),
    };
    assert_eq!(
        pmu_args(&mut io2, 0x208, 0x08),
        Err(Error::Io(NvStatus(0xffff)))
    );
    assert_eq!(
        io2.writes,
        std::vec![(0x10_a1c0, 0x208), (0x10_a1c0, 0x0408)]
    );
}

#[test]
fn devinit_rejects_pri_fault_words_on_scrub_and_done_polls() {
    struct FaultReg {
        inner: Mock,
        reg: u32,
        word: u32,
    }
    impl RegisterIo for FaultReg {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            if o == self.reg {
                Ok(self.word)
            } else {
                self.inner.read32(o)
            }
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.inner.write32(o, v)
        }
    }
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    // 0xffff_ffff and 0xbadf_3000 both have bit 13 (0x2000) set; 0xbad0_0000 has bits 2:1 (0x6) clear.
    // A lost card (all ones) ends the wait at once. A fault word may be transient after a reset, so it
    // is polled until the deadline, but never counts as done.
    for (reg, word, expected) in [
        (0x10_a040, u32::MAX, Error::Io(NvStatus(0xffff))),
        (0x10_a10c, u32::MAX, Error::Io(NvStatus(0xffff))),
        (0x10_a040, 0xbadf_3000, Error::DevinitTimeout),
        (0x10_a10c, 0xbad0_0000, Error::ScrubTimeout),
    ] {
        let mut io = FaultReg {
            inner: Mock::default(),
            reg,
            word,
        };
        assert_eq!(
            post(&rom, &p, &mut io, &mut |_| {}, true),
            Err(expected),
            "reg={reg:#x} word={word:#x}"
        );
        assert!(
            !io.inner.writes.contains(&(0x10_a100, 2)) || reg == 0x10_a040,
            "faulted scrub must not launch devinit"
        );
    }
}

/// Scripted `PCI_ROM_SHADOW_REG` readbacks for `restore_rom_shadow`.
struct Shadow {
    reads: std::vec::Vec<u32>,
    writes: std::vec::Vec<(u32, u32)>,
    fail_writes: bool,
}

impl RegisterIo for Shadow {
    fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
        assert_eq!(o, PCI_ROM_SHADOW_REG);
        Ok(self.reads.remove(0))
    }
    fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
        assert_eq!(o, PCI_ROM_SHADOW_REG);
        self.writes.push((o, v));
        if self.fail_writes {
            Err(NvStatus(0xffff))
        } else {
            Ok(())
        }
    }
}

#[test]
fn rom_shadow_restore_is_read_back_and_retried_once() {
    let saved = 0x0000_0001;
    let shadow = |reads: &[u32], fail_writes| Shadow {
        reads: reads.to_vec(),
        writes: std::vec::Vec::new(),
        fail_writes,
    };
    // Sticks on the first write.
    let mut io = shadow(&[saved], false);
    assert_eq!(restore_rom_shadow(&mut io, saved), Ok(()));
    assert_eq!(io.writes.len(), 1);
    // First readback still shows bit 0 clear; the retry sticks.
    let mut io = shadow(&[0, saved], false);
    assert_eq!(restore_rom_shadow(&mut io, saved), Ok(()));
    assert_eq!(io.writes, std::vec![(PCI_ROM_SHADOW_REG, saved); 2]);
    // Never sticks, or reads a PRI fault word: two writes, then an error.
    for bad in [0, 0xbadf_1100, u32::MAX] {
        let mut io = shadow(&[bad, bad], false);
        assert_eq!(
            restore_rom_shadow(&mut io, saved),
            Err(Error::RomShadowRestore)
        );
        assert_eq!(io.writes.len(), 2);
    }
    // A failed write is retried and never read back as success.
    let mut io = shadow(&[], true);
    assert_eq!(
        restore_rom_shadow(&mut io, saved),
        Err(Error::RomShadowRestore)
    );
    assert_eq!(io.writes.len(), 2);
}

#[test]
fn memory_controller_ready_needs_trained_fbpa_and_memory_range() {
    struct Mc(Result<u32, NvStatus>, Result<u32, NvStatus>);
    impl RegisterIo for Mc {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            match o {
                REG_FBPA_PROBE => self.0,
                REG_LOCAL_MEMORY_RANGE => self.1,
                _ => panic!("unexpected read {o:#x}"),
            }
        }
        fn write32(&mut self, o: u32, _: u32) -> Result<(), NvStatus> {
            panic!("unexpected write {o:#x}")
        }
    }
    let err = Err(NvStatus(0xffff));
    for (fbpa, range, ready) in [
        (Ok(0xbadf_3000), Ok(0), false),
        (Ok(0x0000_0010), Ok(0), false),
        (Ok(0xbadf_3000), Ok(0x0000_5a00), false),
        (Ok(0x0000_0010), Ok(0xbadf_1000), false),
        (Ok(u32::MAX), Ok(0x0000_5a00), false),
        (err, Ok(0x0000_5a00), false),
        (Ok(0x0000_0010), err, false),
        (Ok(0x0000_0010), Ok(0x0000_5a00), true),
    ] {
        assert_eq!(
            memory_controller_ready(&mut Mc(fbpa, range)),
            ready,
            "fbpa={fbpa:?} range={range:?}"
        );
    }
}

#[test]
fn device_notes_track_devices_independently() {
    let notes = DeviceNotes::new();
    assert!(!notes.set(0, 1), "key 0 is never recorded");
    assert_eq!(notes.get(0), None);
    assert!(notes.set(0x1000, 7));
    assert!(notes.set(0x2000, 9));
    assert_eq!(notes.get(0x1000), Some(7));
    assert!(
        notes.set(0x1000, 8),
        "updating a recorded key reuses its slot"
    );
    assert_eq!((notes.get(0x1000), notes.get(0x2000)), (Some(8), Some(9)));
    notes.clear(0x1000);
    assert_eq!((notes.get(0x1000), notes.get(0x2000)), (None, Some(9)));
    // Full table: the extra device is refused, and clearing one frees a slot.
    let full = DeviceNotes::new();
    for k in 1..=DEVICE_NOTE_SLOTS {
        assert!(full.set(k, k as u32));
    }
    assert!(!full.set(DEVICE_NOTE_SLOTS + 1, 0));
    full.clear(3);
    assert!(full.set(DEVICE_NOTE_SLOTS + 1, 42));
    assert_eq!(full.get(DEVICE_NOTE_SLOTS + 1), Some(42));
    assert_eq!(full.get(4), Some(4));
}

/// DEVINIT completed, so a PRE_OS reset/upload/start failure is reported as such, not as a
/// failed POST; a working PRE_OS is reported as started, and mode 2 does not run it.
#[test]
fn preos_failure_after_devinit_is_reported_separately() {
    /// Scrub reads a fault word once DEVINIT has been started (the PRE_OS falcon reset).
    struct ScrubFailsAfterStart(Mock);
    impl RegisterIo for ScrubFailsAfterStart {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            if o == 0x10_a10c && self.0.started {
                return Ok(0xbad0_0000);
            }
            self.0.read32(o)
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.0.write32(o, v)
        }
    }
    let b = synthetic_rom();
    let rom = Rom::new(&b).unwrap();
    let p = plan(&rom).unwrap();
    let mut io = ScrubFailsAfterStart(Mock::default());
    assert_eq!(
        post(&rom, &p, &mut io, &mut |_| {}, true),
        Ok(PreOs::Failed(Error::ScrubTimeout))
    );
    let starts = io.0.writes.iter().filter(|w| **w == (0x10_a100, 2)).count();
    assert_eq!(starts, 1, "only DEVINIT was started");

    let mut io = Mock::default();
    assert_eq!(
        post(&rom, &p, &mut io, &mut |_| {}, true),
        Ok(PreOs::Started)
    );
    let starts = io.writes.iter().filter(|w| **w == (0x10_a100, 2)).count();
    assert_eq!(starts, 2, "DEVINIT, then PRE_OS");
    assert_eq!(
        post(&rom, &p, &mut Mock::default(), &mut |_| {}, false),
        Ok(PreOs::NotRun)
    );
}

/// The kernel side (not unit-testable on the host) keeps the three review fixes in place.
#[test]
fn maxwell_devinit_kernel_keeps_restore_retry_and_preos_handoff() {
    let src = include_str!("../../kernel/maxwell_devinit.rs");
    // ROM shadow: every restore is verified; no raw write-back of the saved value remains.
    assert!(!src.contains("guard.write(dv::PCI_ROM_SHADOW_REG, shadow)"));
    assert_eq!(src.matches("dv::restore_rom_shadow(").count(), 3);
    assert!(src.contains("SHADOW_PENDING.set(dev_key, shadow)"));
    let attempt_body = &src[src.find("fn attempt(").unwrap()..];
    let retry_at = attempt_body
        .find("SHADOW_PENDING.get(dev_key)")
        .expect("pending shadow retry in attempt()");
    let posted_rd = attempt_body
        .find("guard.read(dv::REG_POSTED)")
        .expect("REG_POSTED read in attempt()");
    assert!(
        retry_at < posted_rd,
        "pending shadow restore must retry before reading REG_POSTED"
    );
    let shadow_set = attempt_body
        .find("SHADOW_PENDING.set(dev_key, shadow)")
        .expect("shadow slot reserved");
    let shadow_wr = attempt_body
        .find("guard.write(dv::PCI_ROM_SHADOW_REG, shadow & !1)")
        .expect("shadow disable write");
    assert!(
        shadow_set < shadow_wr,
        "shadow recovery slot must be reserved before disabling ROM shadow"
    );
    // Unacknowledged DEVINIT: recorded before the launch, cleared only after post() succeeds,
    // and a posted retry is gated on the memory controller.
    let set_at = src.find("DEVINIT_UNACKED.set(").expect("recorded");
    let post_at = src.find("dv::post(").expect("post call");
    assert!(
        set_at < post_at,
        "DEVINIT must be recorded before it is launched"
    );
    let run_body = &src[src.find("pub(crate) fn run(").unwrap()..src.find("fn attempt(").unwrap()];
    let gate = run_body
        .find("DEVINIT_UNACKED.get(")
        .expect("retry gate in run()");
    let ready = run_body
        .find("dv::memory_controller_ready(")
        .expect("memory check");
    let refuse = run_body[ready..].find("return Err(-5)").expect("refusal") + ready;
    let clear = run_body.find("DEVINIT_UNACKED.clear(").expect("clear");
    assert!(gate < ready && ready < refuse && refuse < clear);
    // PRE_OS: a failure is logged, not returned, and the PMU is reset before ACR reuses it.
    let failed = &src[src
        .find("dv::PreOs::Failed(e) =>")
        .expect("PRE_OS failure arm")..];
    assert!(failed[..failed.find('\n').unwrap()].contains("ST_PREOS_FAILED"));
    let preos_set = src
        .find("PMU_HELD_BY_PREOS.set(dev_key, 1)")
        .expect("PMU ownership reserved before PRE_OS");
    assert!(
        preos_set < post_at,
        "PMU ownership slot must be reserved before starting PRE_OS"
    );
    let adapter = include_str!("../../kernel/adapter_start.rs");
    let acr_fn = &adapter[adapter
        .find("fn run_legacy_acr_hs_falcon(")
        .expect("ACR helper")..];
    let hdr_chk = acr_fn.find("if hdr_len < 36").expect("ACR header check");
    let reset_at = acr_fn
        .find("maxwell_devinit::reset_pmu_before_acr(")
        .expect("PMU reset inside ACR helper");
    let dma_wait = acr_fn
        .find("guard.read(falcon_base + 0x10c)")
        .expect("ACR DMA wait");
    assert!(
        hdr_chk < reset_at && reset_at < dma_wait,
        "PMU reset must run after ACR header validation and before Falcon DMA wait"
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

#[test]
fn plan_isolates_invalid_optional_preos_descriptor() {
    let mut bytes = synthetic_rom();
    // Corrupt only the optional PRE_OS app pointer (`pt = 0x2100`, entry 0 at `pt + 4`).
    put32(&mut bytes, 0x2100 + 4 + 2, 0xffff_fff0);
    let rom = Rom::new(&bytes).unwrap();
    let p = plan(&rom).expect("DEVINIT plan must succeed even when optional PRE_OS is malformed");
    assert!(p.preos.is_none());
    assert!(matches!(p.preos_err, Some(Error::OutOfBounds(_))));
}

#[test]
fn teardown_cleans_gm200_devinit_state_before_removal() {
    let owner_c = include_str!("../../../../kernel-open/nvidia/gpu_owner.c");
    let cleanup_call = owner_c
        .find("nv_rs_gpu_cleanup_gm200_devinit(owner->gpu)")
        .expect("gpu_owner.c calls nv_rs_gpu_cleanup_gm200_devinit");
    let mark_removed = owner_c
        .find("nv_rs_pci_mark_removed(owner->pci)")
        .expect("gpu_owner.c marks PCI removed");
    assert!(
        cleanup_call < mark_removed,
        "GM200 devinit teardown must run while BAR0 is still mapped"
    );
    let devinit_rs = include_str!("../../kernel/maxwell_devinit.rs");
    let td_start = devinit_rs
        .find("pub(crate) fn teardown_device")
        .expect("teardown_device present");
    let td_end = devinit_rs[td_start..]
        .find("pub unsafe extern \"C\" fn nv_rs_gpu_cleanup_gm200_devinit")
        .expect("teardown_device end");
    let td = &devinit_rs[td_start..td_start + td_end];
    assert!(td.contains("restore_rom_shadow("));
    assert!(td.contains("pmu_falcon_reset("));
    assert!(td.contains("SHADOW_PENDING.clear(dev_key)"));
    assert!(td.contains("PMU_HELD_BY_PREOS.clear(dev_key)"));
    assert!(!td.contains("DEVINIT_UNACKED.clear(dev_key)"));
}

#[test]
fn rejects_unsupported_pmu_table_version_and_wrapping_pmu_dest() {
    let mut bad_ver = synthetic_rom();
    bad_ver[0x2100] = 2;
    let rom = Rom::new(&bad_ver).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(0x2100))));

    let mut wrap_pmu = synthetic_rom();
    put32(&mut wrap_pmu, 0x2200 + 0x10, 0xffff_fffc);
    let rom = Rom::new(&wrap_pmu).unwrap();
    assert!(matches!(plan(&rom), Err(Error::OutOfBounds(0x2200))));
}
