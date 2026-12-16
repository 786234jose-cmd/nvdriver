//! VBIOS memory clock table readers, as stock 580.178.04 reads the table for its memory clock
//! entries (`_nv000234rm`, called per entry and strap by `_nv045883rm` at framebuffer init).
//!
//! The table is found through BIT `'P'` data version 2, dword 1 (`BitPerfPtrs::
//! memory_clock_table_ptr`; `_nv037435rm` stores it at VBIOS object +0x3f4). Stock reads data
//! versions 0x10 and 0x11. Layout, from the offsets the readers compute:
//!
//! ```text
//! table:   header (header_size bytes)
//!          entry 0: base part (base_size bytes), then strap_count strap parts (strap_size bytes each)
//!          entry 1: ...
//! ```
//!
//! Original functions reproduced [A]; each is checked against the original's instructions run in
//! Unicorn (`tools/generate_vbios_memclk_oracle.py`, vectors in `vbios_memclk_vectors.rs`):
//! - `_nv060038rm`: the table offset, moved by the image's shift when it lies past the limit;
//! - `_nv013082rm`: the header (`"2b"` first, then a layout chosen by version and header size);
//! - `_nv013080rm`: an entry's base part (layout chosen by version and base size);
//! - `_nv013081rm`: an entry's strap part (layout chosen by version and strap size), for a strap
//!   the caller has already mapped. The mapping itself (`_nv000237rm`, from the strap register
//!   through the BIT `'M'` strap translation table) is not part of this module.
//!
//! Image reads go through [`rom_bit::bios_read`] (`_nv000068rm`). Not reproduced: `_nv060179rm`'s
//! refusal (0x6d) while the VBIOS object's +0x50 flag is set, a state the caller owns.

use super::rom_bit::bios_read;
use nv_rs_abi::NvStatus;

/// Words `_nv013082rm` clears for the header (0x40 bytes).
pub const HEADER_WORDS: usize = 16;
/// Words of the largest base layout, `"2w1d1b2d3b"` (`_nv000234rm` clears 0x24 bytes).
pub const ENTRY_WORDS: usize = 9;
/// Words of the largest strap layout, `"12b1d1w3d1w4b4d"` (`_nv000234rm` clears 0x68 bytes).
pub const STRAP_WORDS: usize = 26;

const NOT_SUPPORTED: NvStatus = NvStatus(0x56);
const GENERIC: NvStatus = NvStatus(0xffff);

/// `_nv060038rm`: the table's offset in the image from the BIT pointer. A pointer past `limit`
/// (VBIOS object +0x1250) is moved by `shift` (+0x124c). A zero pointer means no table.
pub fn table_offset(pointer: u32, limit: u32, shift: u32) -> Result<u32, NvStatus> {
    if pointer == 0 {
        return Err(NOT_SUPPORTED);
    }
    Ok(if limit < pointer {
        pointer.wrapping_add(shift)
    } else {
        pointer
    })
}

/// The table header as `_nv013082rm` unpacks it, one field per word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub fields: [u32; HEADER_WORDS],
}

impl Header {
    pub const fn version(&self) -> u32 {
        self.fields[0]
    }
    pub const fn header_size(&self) -> u32 {
        self.fields[1]
    }
    pub const fn base_size(&self) -> u32 {
        self.fields[2]
    }
    pub const fn strap_size(&self) -> u32 {
        self.fields[3]
    }
    pub const fn strap_count(&self) -> u32 {
        self.fields[4]
    }
    /// `_nv000234rm` refuses an entry index at or past this.
    pub const fn entry_count(&self) -> u32 {
        self.fields[5]
    }

    /// Bytes from one entry to the next.
    fn stride(&self) -> u32 {
        self.strap_count()
            .wrapping_mul(self.strap_size())
            .wrapping_add(self.base_size())
    }
}

fn header_format(version: u32, size: u32) -> Option<&'static [u8]> {
    match version {
        0x10 if size == 8 => Some(b"8b"),
        0x10 if size >= 0xc => Some(b"8b1d"),
        0x11 if size >= 0x1c => Some(b"8b1d2w1d1b1d1b1w"),
        0x11 if size >= 0x1a => Some(b"8b1d2w1d1b1d1b"),
        0x11 if size == 0x15 => Some(b"8b1d2w1d1b"),
        0x11 if size == 0x10 => Some(b"8b1d2w"),
        _ => None,
    }
}

fn entry_format(version: u32, base_size: u32) -> Option<&'static [u8]> {
    match (version, base_size) {
        (0x10, 5) => Some(b"2w1b"),
        (0x10, 9) => Some(b"2w1b1d"),
        (0x10, 0xd) => Some(b"2w1b2d"),
        (0x10, s) if s > 0xd => Some(b"2w1b2d1b"),
        (0x11, 0x11) => Some(b"2w1d1b2d"),
        (0x11, 0x13) => Some(b"2w1d1b2d2b"),
        (0x11, s) if s >= 0x14 => Some(b"2w1d1b2d3b"),
        _ => None,
    }
}

fn strap_format(version: u32, strap_size: u32) -> Option<&'static [u8]> {
    match (version, strap_size) {
        (0x10, 9) => Some(b"1s8b"),
        (0x10, 0xa) => Some(b"1s9b"),
        (0x10, 0xb) => Some(b"1s10b"),
        (0x10, 0xc) => Some(b"1s11b"),
        (0x10, 0xd) => Some(b"1s12b"),
        (0x10, s) if s > 0xd => Some(b"1s13b"),
        (0x11, 8) => Some(b"8b"),
        (0x11, 9) => Some(b"9b"),
        (0x11, 0xa) => Some(b"10b"),
        (0x11, 0xb) => Some(b"11b"),
        (0x11, s) if (0xc..0x34).contains(&s) => Some(b"12b"),
        (0x11, s) if s >= 0x34 => Some(b"12b1d1w3d1w4b4d"),
        _ => None,
    }
}

/// `_nv013082rm`: the header of the table at `offset`. The original ignores the status of both
/// image reads (an out-of-image read leaves zeroed fields, so the version check fails), and
/// refuses with 0xffff a version other than 0x10/0x11 or a header size it has no layout for.
pub fn read_header(image: &[u8], offset: u32) -> Result<Header, NvStatus> {
    let mut fields = [0u32; HEADER_WORDS];
    let _ = bios_read(b"2b", image, offset, &mut fields);
    let format = header_format(fields[0], fields[1]).ok_or(GENERIC)?;
    let _ = bios_read(format, image, offset, &mut fields);
    Ok(Header { fields })
}

/// `_nv013080rm`: the base part of entry `index` of the table at `table`.
pub fn read_entry(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
) -> Result<[u32; ENTRY_WORDS], NvStatus> {
    let format = entry_format(header.version(), header.base_size()).ok_or(GENERIC)?;
    let offset = header
        .stride()
        .wrapping_mul(index)
        .wrapping_add(table)
        .wrapping_add(header.header_size());
    let mut fields = [0u32; ENTRY_WORDS];
    bios_read(format, image, offset, &mut fields)?;
    Ok(fields)
}

/// `_nv013081rm` after its strap mapping: strap part `strap` of entry `index`. A strap at or past
/// the header's strap count is refused with 0xffff before any read.
pub fn read_strap(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
    strap: u32,
) -> Result<[u32; STRAP_WORDS], NvStatus> {
    if strap >= header.strap_count() {
        return Err(GENERIC);
    }
    let format = strap_format(header.version(), header.strap_size()).ok_or(GENERIC)?;
    let offset = header
        .header_size()
        .wrapping_add(header.base_size())
        .wrapping_add(table)
        .wrapping_add(strap.wrapping_mul(header.strap_size()))
        .wrapping_add(index.wrapping_mul(header.stride()));
    let mut fields = [0u32; STRAP_WORDS];
    bios_read(format, image, offset, &mut fields)?;
    Ok(fields)
}

#[cfg(test)]
#[path = "vbios_memclk_tests.rs"]
mod tests;
