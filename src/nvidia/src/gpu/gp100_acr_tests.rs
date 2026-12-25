extern crate std;
use super::*;
use crate::le;
use std::{vec, vec::Vec};

const WPR: u64 = 0x3_f800_0000;

fn file(size: usize, words: &[(usize, u32)]) -> Vec<u8> {
    let mut file = vec![0u8; size];
    for &(offset, value) in words {
        le::set::u32(&mut file, offset, value);
    }
    file
}

/// High-secure header at 0x20, load header at 0x40, signatures at 0x60 (debug) and 0x70
/// (production), image at 0x100. `patch` is the location and index as the header holds them.
fn ucode(magic: u32, version: u32, size: u32, patch: [u32; 2]) -> Vec<u8> {
    let mut words = vec![
        (0, magic),
        (4, version),
        (8, size),
        (12, 0x20),
        (16, 0x100),
        (20, 0x600),
        // The values the 0x10de format points at.
        (0x90, 0x300),
        (0x94, 0),
    ];
    let header = [0x60, 16, 0x70, 16, patch[0], patch[1], 0x40, 0x24];
    let load = [0, 0x100, 0x200, 0x400, 1, 0x100, 0x80];
    words.extend((0..).map(|i| 0x20 + 4 * i).zip(header));
    words.extend((0..).map(|i| 0x40 + 4 * i).zip(load));
    let mut file = file(0x700, &words);
    file[0x60..0x70].fill(0xdb);
    file[0x70..0x80].fill(0xa5);
    file[0x100..].fill(0x11);
    file
}

pub(in crate::gpu) fn early_release() -> Vec<u8> {
    ucode(EARLY_RELEASE_MAGIC, 7, 0, [0x300, 0])
}

pub(in crate::gpu) fn bootloader() -> Vec<u8> {
    let words = [
        (0, EARLY_RELEASE_MAGIC),
        (12, 0x18),
        (16, 0x40),
        (20, 0x200),
        (0x18, 0xfd),
        (0x20, 0x100),
        (0x24, 0x100),
        (0x140, 0x1234_5678),
    ];
    file(0x240, &words)
}

#[test]
fn both_container_formats_give_the_same_firmware() {
    let boot = bootloader();
    let later = ucode(MAGIC, 1, 0x700, [0x90, 0x94]);
    for ucode in [early_release(), later] {
        let acr = AcrFirmware::parse(&ucode, &boot).unwrap();
        assert_eq!(acr.boot_address, 0xfd00);
        assert_eq!(acr.bootloader.len(), 0x100);
        assert_eq!(le::u32(acr.bootloader, 0), 0x1234_5678);
        assert_eq!(acr.image_size(), 0x600);
        assert_eq!(acr.signature_offset, 0x300);
        assert_eq!((acr.production[0], acr.debug[0]), (0xa5, 0xdb));
    }
}

#[test]
fn malformed_files_are_refused() {
    let (good, boot) = (early_release(), bootloader());
    for (offset, value) in [
        (0, 0x1234),
        (12, u32::MAX),
        (16, 0x200),      // image past the end of the file
        (16, 0x3f),       // image over the last byte of the header
        (0x24, 192),      // debug signature size
        (0x2c, 192),      // production signature size
        (0x28, 0x6f8),    // production signature past the end
        (0x30, 0x1fc),    // patch location before the data
        (0x30, 0x5f8),    // patch location across the end of the data
        (0x34, u32::MAX), // signature index
        (0x44, 0),        // no non-secure code
        (0x4c, 0x401),    // data past the image
        (0x48, 0x2f0),    // data off the 256-byte boundary
        (0x44, 0x101),    // non-secure code into the secure code
        (0x40, 0x180),    // non-secure code into the data
        (0x58, 0x101),    // secure code into the data
        (0x50, 2),        // two apps
        (0x54, 0xffff_ff00),
        (0x54, 0x501), // secure code that ends past the image once its start is rounded up
    ] {
        let mut bad = good.clone();
        le::set::u32(&mut bad, offset, value);
        let result = AcrFirmware::parse(&bad, &boot).err();
        assert_eq!(result, Some(Error::Firmware), "{offset:#x} = {value:#x}");
    }
    let bad_boot = [(16, 0x2f), (0x18, 0x0100_0000), (0x20, 0x200), (0x24, 0)];
    for (offset, value) in bad_boot {
        let mut bad = boot.clone();
        le::set::u32(&mut bad, offset, value);
        let result = AcrFirmware::parse(&good, &bad).err();
        assert_eq!(result, Some(Error::Firmware), "{offset:#x} = {value:#x}");
    }
    // An image that begins right behind the header is fine.
    let mut next = boot.clone();
    le::set::u32(&mut next, 16, 0x30);
    assert!(AcrFirmware::parse(&good, &next).is_ok());
    // The later container's version and size are checked.
    for (version, size) in [(2, 0x700), (1, 0x6ff)] {
        let bad = ucode(MAGIC, version, size, [0x90, 0x94]);
        assert!(AcrFirmware::parse(&bad, &boot).is_err());
    }
}

#[test]
fn unload_image_is_the_payload_with_the_chosen_signature() {
    let (ucode, boot) = (early_release(), bootloader());
    let acr = AcrFirmware::parse(&ucode, &boot).unwrap();
    for (debug, signature) in [(false, 0xa5), (true, 0xdb)] {
        let mut out = vec![0u8; 0x600];
        acr.unload_image(debug, &mut out).unwrap();
        let mut expected = vec![0x11u8; 0x600];
        expected[0x300..0x310].fill(signature);
        assert_eq!(out, expected);
        let short = acr.unload_image(debug, &mut out[..0x5ff]);
        assert_eq!(short, Err(Error::Output));
    }
}

#[test]
fn boot_descriptor_points_at_the_bound_address() {
    let (ucode, boot) = (early_release(), bootloader());
    let acr = AcrFirmware::parse(&ucode, &boot).unwrap();
    let mut words = [u32::MAX; BOOT_DESCRIPTOR_WORDS];
    acr.boot_descriptor(0x1_0001_0000, &mut words).unwrap();
    let mut expected = [0; BOOT_DESCRIPTOR_WORDS];
    expected[8] = 1;
    expected[9] = 0x0001_0000;
    expected[10] = 1;
    expected[12] = 0x100;
    expected[13] = 0x100;
    expected[14] = 0x80;
    expected[16] = 0x0001_0200;
    expected[17] = 1;
    expected[18] = 0x400;
    assert_eq!(words, expected);
    // Off the 256-byte boundary, and an image that wraps past the last address.
    for address in [0x1_0080, 0xffff_ffff_ffff_fd00] {
        let result = acr.boot_descriptor(address, &mut words);
        assert_eq!(result, Err(Error::Placement), "{address:#x}");
    }
    assert_eq!(words, expected);
}

/// The records of a 580 load image: code at 0x000, data at 0x200, secure code at 0x700, and the
/// signature behind the version-1 descriptor.
pub(in crate::gpu) struct Records {
    image: Vec<u8>,
    layout: Vec<u8>,
    production: Vec<u8>,
    debug: Vec<u8>,
    patch_location: Vec<u8>,
    signature_index: Vec<u8>,
}

impl Records {
    pub(in crate::gpu) fn new() -> Self {
        let words = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect();
        Self {
            image: vec![0x22; 0x800],
            layout: words(&[0, 0x100, 0x200, 0x400, 1, 0x700, 0x100, 0, 0]),
            production: vec![0xa5; 16],
            debug: vec![0xdb; 16],
            patch_location: words(&[0x480]),
            signature_index: words(&[0]),
        }
    }

    pub(in crate::gpu) fn get(&self) -> LoadRecords<'_> {
        LoadRecords {
            image: &self.image,
            layout: &self.layout,
            production: &self.production,
            debug: &self.debug,
            patch_location: &self.patch_location,
            signature_index: &self.signature_index,
        }
    }
}

const SHADOW: u64 = WPR - 0x10_0000;

#[test]
fn the_580_load_image_names_the_region_and_its_copy() {
    let (records, boot) = (Records::new(), bootloader());
    let acr = AcrFirmware::from_records(&records.get(), &boot).unwrap();
    let mut out = vec![0u8; 0x800];
    acr.load_image_with_shadow(SHADOW, WPR, 0x10_0000, true, &mut out)
        .unwrap();
    let mut expected = vec![0x22u8; 0x800];
    expected[0x480..0x490].fill(0xdb);
    for (offset, value) in [
        (0x210, 1),
        (0x21c, 2),
        (0x220, (WPR >> 8) as u32),
        (0x224, (WPR >> 8) as u32 + 0x1000),
        (0x228, 1),
        (0x22c, 0xc),
        (0x230, 0xc),
        (0x234, 2),
        (0x238, (SHADOW >> 8) as u32),
    ] {
        le::set::u32(&mut expected, 0x200 + offset, value);
    }
    assert_eq!(out, expected);

    let mut descriptor = [0; BOOT_DESCRIPTOR_WORDS];
    acr.boot_descriptor(0x1_0000, &mut descriptor).unwrap();
    assert_eq!(
        descriptor[8..],
        [1, 0x1_0000, 0, 0, 0x100, 0x700, 0x100, 0, 0x1_0200, 0, 0x400]
    );

    for (shadow, wpr, bytes) in [
        (SHADOW - 0x4_0000, WPR, 0x10_0000), // a gap
        (SHADOW + 0x1000, WPR + 0x1000, 0x10_0000),
        (WPR, WPR, 0),
        (0xff_fff0_0000, 0x100_0000_0000, 0x10_0000), // end above 40 bits
    ] {
        let result = acr.load_image_with_shadow(shadow, wpr, bytes, false, &mut out);
        assert_eq!(result, Err(Error::Placement), "{shadow:#x} {wpr:#x}");
    }
}

#[test]
fn damaged_580_records_are_refused() {
    let boot = bootloader();
    let damage: [fn(&mut Records); 7] = [
        |records| records.production.truncate(8),
        |records| records.debug.clear(),
        |records| records.signature_index = vec![1, 0, 0, 0],
        |records| records.patch_location.clear(),
        |records| records.patch_location = vec![0xf8, 5, 0, 0], // across the end of the data
        |records| records.layout[16] = 2,                       // two apps
        |records| records.layout.truncate(24),
    ];
    for (index, damage) in damage.into_iter().enumerate() {
        let mut records = Records::new();
        damage(&mut records);
        let result = AcrFirmware::from_records(&records.get(), &boot).err();
        assert_eq!(result, Some(Error::Firmware), "{index}");
    }
    // A signature on top of the descriptor.
    let mut records = Records::new();
    records.patch_location = vec![0x70, 4, 0, 0];
    let acr = AcrFirmware::from_records(&records.get(), &boot).unwrap();
    let mut out = vec![0u8; 0x800];
    let result = acr.load_image_with_shadow(SHADOW, WPR, 0x10_0000, false, &mut out);
    assert_eq!(result, Err(Error::Firmware));
}

/// The files of a user's own system pass every check. Prints no content.
#[test]
#[ignore = "set NV_RS_GP100_FIRMWARE to gp100.fw and NV_RS_GP100_LINUX_FIRMWARE to nvidia/gp100"]
fn the_installed_firmware_is_accepted() {
    use crate::gpu::{
        firmware_pack::Pack,
        firmware_unpack::{self, Workspace},
    };
    use std::{boxed::Box, env::var_os, fs::read, path::PathBuf};
    let bytes = read(var_os("NV_RS_GP100_FIRMWARE").unwrap()).unwrap();
    let directory = PathBuf::from(var_os("NV_RS_GP100_LINUX_FIRMWARE").unwrap());
    let pack = Pack::parse(&bytes).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let records = [
        0x114_fb60, 0x114_fb78, 0x114_fc50, 0x114_fc68, 0x114_fc80, 0x114_fc98,
    ]
    .map(|descriptor| {
        let record = pack.descriptor(descriptor).unwrap();
        let mut output = vec![0; record.header.decoded_size as usize];
        let limits = firmware_unpack::Limits {
            max_output: output.len(),
            max_blocks: 4096,
            max_symbols: 1 << 24,
        };
        let (header, stored) = (record.header, record.stored);
        firmware_unpack::unpack(header, stored, &mut output, &mut workspace, limits).unwrap();
        output
    });
    let [image, layout, production, debug, patch_location, signature_index] = &records;
    let records = LoadRecords {
        image,
        layout,
        production,
        debug,
        patch_location,
        signature_index,
    };
    let boot = read(directory.join("acr/bl.bin")).unwrap();
    let load = AcrFirmware::from_records(&records, &boot).unwrap();
    let mut out = vec![0; load.image_size()];
    load.load_image_with_shadow(SHADOW, WPR, 0x10_0000, false, &mut out)
        .unwrap();

    let ucode = read(directory.join("acr/ucode_unload.bin")).unwrap();
    let unload = AcrFirmware::parse(&ucode, &boot).unwrap();
    let mut out = vec![0; unload.image_size()];
    unload.unload_image(false, &mut out).unwrap();
}
