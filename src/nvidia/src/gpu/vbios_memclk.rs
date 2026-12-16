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
//! - `_nv000298rm` (called by `_nv000234rm` with the entry's timing index): the memory timing
//!   table (BIT `'P'` pointer at VBIOS object +0x3f0, `_nv060042rm`), version 0x20, with GM200's
//!   framebuffer HAL slot 0x5b0 (`_nv045972rm`) deriving byte fields from the timing words.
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

/// Bytes of one memory clock entry as stock keeps it (`_nv000234rm` clears 0xe0; the framebuffer
/// object holds them at +0x43a0, 16 per strap).
pub const ENTRY_BYTES: usize = 0xe0;
/// Words of the largest timing entry layout, `"11d1w6b4d"`.
pub const TIMING_WORDS: usize = 22;

/// The memory timing table header as `_nv000298rm` reads it (`"6b"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingHeader {
    pub fields: [u32; 6],
}

impl TimingHeader {
    pub const fn version(&self) -> u32 {
        self.fields[0]
    }
    pub const fn header_size(&self) -> u32 {
        self.fields[1]
    }
    pub const fn base_size(&self) -> u32 {
        self.fields[2]
    }
    pub const fn sub_size(&self) -> u32 {
        self.fields[3]
    }
    pub const fn sub_count(&self) -> u32 {
        self.fields[4]
    }
    pub const fn entry_count(&self) -> u32 {
        self.fields[5]
    }

    /// Image offset of entry `index` of the table at `table`.
    fn entry_offset(&self, table: u32, index: u32) -> u32 {
        index
            .wrapping_mul(
                self.sub_size()
                    .wrapping_mul(self.sub_count())
                    .wrapping_add(self.base_size()),
            )
            .wrapping_add(table)
            .wrapping_add(self.header_size())
    }
}

/// What `_nv000298rm` reads from the framebuffer object while it fills an entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimingInputs {
    /// The strap's memory type byte (fb +0x89c5 + strap * 0x24) is 2: field +0x1d comes from
    /// bits 7:6 of timing byte 0 instead of bits 5:4.
    pub type_2: bool,
    /// fb +0x8ce2: fields +0x1e and +0x1f are filled from timing byte 1.
    pub extended: bool,
}

fn timing_format(base_size: u32) -> Option<&'static [u8]> {
    match base_size {
        0x33 => Some(b"11d1w5b"),
        0x40 => Some(b"11d1w6b3d"),
        0x44 => Some(b"11d1w6b4d"),
        s if s >= 0x45 => Some(b"11d1w6b4d"),
        _ => None,
    }
}

/// `_nv060042rm`: the memory timing table's offset (BIT `'P'` pointer kept at VBIOS object
/// +0x3f0), moved like [`table_offset`]; a zero pointer is refused with 0xffff here.
pub fn timing_table_offset(pointer: u32, limit: u32, shift: u32) -> Result<u32, NvStatus> {
    table_offset(pointer, limit, shift).map_err(|_| GENERIC)
}

/// The header of the timing table at `offset` (`_nv000298rm` up to its entry read). Version 0x20
/// is read; version 0x10 goes to stock's `_nv013083rm`, which this module does not reproduce, and
/// is refused here with 0x56 (this module's own status). Other versions, and a version 0x20 header
/// shorter than 6 bytes, are refused with 0xffff as the original does.
pub fn read_timing_header(image: &[u8], offset: u32) -> Result<TimingHeader, NvStatus> {
    let mut fields = [0u32; 6];
    bios_read(b"2b", image, offset, &mut fields)?;
    match fields[0] {
        0x20 => {}
        0x10 => return Err(NOT_SUPPORTED),
        _ => return Err(GENERIC),
    }
    if fields[1] < 6 {
        return Err(GENERIC);
    }
    bios_read(b"6b", image, offset, &mut fields)?;
    Ok(TimingHeader { fields })
}

/// Sub-entry `sub` of timing entry `index` (`"3d"`), as the original stores it: the first word
/// keeps its low 24 bits.
pub fn read_timing_sub(
    image: &[u8],
    header: &TimingHeader,
    table: u32,
    index: u32,
    sub: u32,
) -> Result<[u32; 3], NvStatus> {
    if header.sub_size() < 0xc {
        return Err(GENERIC);
    }
    let offset = header
        .base_size()
        .wrapping_add(header.entry_offset(table, index))
        .wrapping_add(header.sub_size().wrapping_mul(sub));
    let mut fields = [0u32; 3];
    bios_read(b"3d", image, offset, &mut fields)?;
    fields[0] &= 0x00ff_ffff;
    Ok(fields)
}

fn put_u32(entry: &mut [u8; ENTRY_BYTES], at: usize, value: u32) {
    crate::le::idx::put_u32(entry, at, value);
}

/// `_nv045972rm`, GM200's framebuffer HAL slot 0x5b0: byte fields derived from the timing words.
fn gm200_timing_fields(entry: &mut [u8; ENTRY_BYTES]) {
    let w64 = crate::le::idx::u32(entry, 0x64);
    let w68 = crate::le::idx::u32(entry, 0x68);
    let w6c = crate::le::idx::u32(entry, 0x6c);
    let w70 = crate::le::idx::u32(entry, 0x70);
    let w74 = crate::le::idx::u32(entry, 0x74);
    entry[0x13] = w64 as u8;
    entry[0x14] = (w64 >> 8) as u8;
    entry[0x11] = (w6c >> 8) as u8 & 0x7f;
    entry[0x10] = (w6c >> 16) as u8 & 0x7f;
    entry[0x12] = w68 as u8 & 0x7f;
    entry[0x16] = (w64 >> 24) as u8 & 0x7f;
    entry[0x15] = (w64 >> 17) as u8 & 0x7f;
    entry[0x17] = (w68 >> 14) as u8 & 0x3f;
    entry[0x22] = (w68 >> 7) as u8 & 0x7f;
    entry[0x18] = (w68 >> 20) as u8 & 0x3f;
    entry[0x19] = (w74 >> 15) as u8 & 0x3f;
    entry[0x1a] = w70 as u8 & 0x1f;
    entry[0x23] = (w70 >> 9) as u8;
    entry[0x24] = (w70 >> 5) as u8 & 0xf;
}

/// `_nv000298rm` for a version 0x20 timing table on GM200: fills timing entry `index` into
/// `entry` and returns the number of sub-entries the original allocates (read them with
/// [`read_timing_sub`]). On success the original also sets fb +0x8cd2; the caller owns that.
///
/// The sub-entry list pointer (+0xa0) stays 0: the original stores a kernel allocation there.
/// Divergence: with base size 0x33 (`"11d1w5b"`) the original copies the timing words it did not
/// read (+0x90..+0x9b, byte +0x2e) from its uninitialized stack; here they are 0.
pub fn fill_timing(
    image: &[u8],
    header: &TimingHeader,
    table: u32,
    index: u32,
    inputs: TimingInputs,
    entry: &mut [u8; ENTRY_BYTES],
) -> Result<u32, NvStatus> {
    if index >= header.entry_count() {
        return Err(GENERIC);
    }
    let format = timing_format(header.base_size()).ok_or(GENERIC)?;
    let mut t = [0u32; TIMING_WORDS];
    bios_read(format, image, header.entry_offset(table, index), &mut t)?;

    crate::le::idx::zero(&mut entry[0xa0..0xac]);
    put_u32(entry, 0x64, t[0]);
    for (k, &word) in t[1..11].iter().enumerate() {
        put_u32(entry, 0x68 + 4 * k, word);
    }
    put_u32(entry, 0x90, t[18]);
    put_u32(entry, 0x94, t[19]);
    put_u32(entry, 0x98, t[20]);
    put_u32(
        entry,
        0x9c,
        if header.base_size() > 0x43 { t[21] } else { 0 },
    );
    gm200_timing_fields(entry);

    let b11 = t[11];
    entry[0x24] = b11 as u8 & 0x3f;
    entry[0x25] = (b11 >> 6) as u8 & 0x7f;
    let b0 = t[12] as u8;
    entry[0x1c] = b0 & 7;
    entry[0x1d] = if inputs.type_2 {
        b0 >> 6
    } else {
        (b0 >> 4) & 3
    };
    let b1 = t[13] as u8;
    entry[0x1b] = b1 & 3;
    if inputs.extended {
        entry[0x1e] = b1 >> 5;
        entry[0x1f] = (b1 >> 2) & 7;
    }
    let b2 = t[14] as u8;
    entry[0x21] = b2 >> 3;
    entry[0x20] = b2 & 7;
    let b3 = t[15] as u8;
    entry[0x26] = b3 & 7;
    entry[0x2a] = (b3 >> 3) & 1;
    entry[0x2b] = b3 >> 7;
    entry[0x28] = (b3 >> 4) & 7;
    let b4 = t[16] as u8;
    entry[0x27] = b4 & 7;
    entry[0x2c] = (b4 >> 3) & 1;
    entry[0x2d] = b4 >> 7;
    entry[0x29] = (b4 >> 4) & 7;
    entry[0x2e] = t[17] as u8 & 0xf;

    let count = header.sub_count();
    if count != 0 {
        if header.sub_size() < 0xc {
            return Err(GENERIC);
        }
        put_u32(entry, 0xa8, count);
    }
    Ok(count)
}

#[cfg(test)]
#[path = "vbios_memclk_tests.rs"]
mod tests;
