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
//! Original functions reproduced \[A\]; each is checked against the original's instructions run in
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
//! - `_nv000234rm` itself ([`fill_entry`]): one 0xe0-byte memory clock entry from the base and
//!   strap parts (versions 0x10 and 0x11), then its timing fields.
//!
//! - `_nv045883rm` ([`build_entries`]): every entry for every strap, sorted by frequency, and the
//!   feature mask, with the strap mapping (`_nv000237rm`) supplied by the caller.
//!
//! Image reads go through [`rom_bit::bios_read`](super::rom_bit::bios_read) (`_nv000068rm`). Not reproduced: `_nv060179rm`'s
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
/// This module's own status for a version 0x10 timing table, whose reader (`_nv013083rm`) is not
/// reproduced. Not 0x56: `_nv045883rm` gives up on the whole table on 0x56 from an entry.
pub const TIMING_V10_UNPORTED: NvStatus = NvStatus(0x40);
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
    let mut fields = [0u32; STRAP_WORDS];
    read_strap_into(image, header, table, index, strap, &mut fields)?;
    Ok(fields)
}

/// [`read_strap`] into a buffer the caller has preset: words the layout does not cover keep
/// their value (`_nv000234rm` presets word 11 to 0xff for version 0x10).
fn read_strap_into(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
    strap: u32,
    fields: &mut [u32; STRAP_WORDS],
) -> Result<(), NvStatus> {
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
    bios_read(format, image, offset, fields)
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
/// is refused here with [`TIMING_V10_UNPORTED`]. Other versions, and a version 0x20 header
/// shorter than 6 bytes, are refused with 0xffff as the original does.
pub fn read_timing_header(image: &[u8], offset: u32) -> Result<TimingHeader, NvStatus> {
    let mut fields = [0u32; 6];
    bios_read(b"2b", image, offset, &mut fields)?;
    match fields[0] {
        0x20 => {}
        0x10 => return Err(TIMING_V10_UNPORTED),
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

/// Word access to an entry: word `i` is at byte `4 * i`, as the original indexes it.
struct Words<'a>(&'a mut [u8; ENTRY_BYTES]);

impl Words<'_> {
    fn get(&self, i: usize) -> u32 {
        crate::le::idx::u32(self.0, 4 * i)
    }
    fn set(&mut self, i: usize, value: u32) {
        put_u32(self.0, 4 * i, value);
    }
    fn or_if(&mut self, i: usize, test: bool, mask: u32) {
        if test {
            self.set(i, self.get(i) | mask);
        }
    }
    fn clear_if(&mut self, i: usize, test: bool, mask: u32) {
        if test {
            self.set(i, self.get(i) & !mask);
        }
    }
    /// Sets `mask` when `test`, clears it otherwise.
    fn put_if(&mut self, i: usize, test: bool, mask: u32) {
        let w = self.get(i) & !mask;
        self.set(i, if test { w | mask } else { w });
    }
    fn byte(&mut self, at: usize, value: u32) {
        self.0[at] = value as u8;
    }
    fn half(&mut self, at: usize, value: u32) {
        crate::le::idx::put_u16(self.0, at, value as u16);
    }
}

/// Where the tables are, from the VBIOS object (`_nv060038rm` / `_nv060042rm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TablePointers {
    /// Memory clock table pointer (VBIOS object +0x3f4).
    pub memclk: u32,
    /// Memory timing table pointer (+0x3f0).
    pub timing: u32,
    /// Image limit (+0x1250): a pointer past it is moved by `shift` (+0x124c).
    pub limit: u32,
    pub shift: u32,
}

/// Everything else `_nv000234rm` reads besides the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryInputs {
    /// The caller's strap argument, kept in the entry at byte +0xc0.
    pub strap_arg: u8,
    /// The strap part to read, as the strap mapping (`_nv000237rm`) resolves `strap_arg`.
    pub strap: u32,
    /// VBIOS object +0x2c9.
    pub vbios_2c9: bool,
    /// VBIOS object +0x2d7: an entry asking for bit 0x800000 of word 2 without bit 0x400000 is
    /// refused.
    pub vbios_2d7: bool,
    /// Framebuffer inputs to the timing fill, for strap `strap_arg`.
    pub timing: TimingInputs,
}

/// The timing entry an entry names, once filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingRef {
    pub header: TimingHeader,
    pub table: u32,
    pub index: u32,
    /// Sub-entries; read each with [`read_timing_sub`].
    pub count: u32,
}

/// `_nv000234rm` for the GM200 framebuffer: memory clock entry `index` for one strap, into the
/// 0xe0-byte `entry`, then its timing fields (`_nv000298rm`). `Ok(None)`: an entry with no timing
/// (index 0xff), or an unused entry (frequency 0: word 0 is then 0xffffffff). `Ok(Some(_))`: the
/// timing entry was filled and every sub-entry read; stock then sets fb +0x8cd2 and keeps the
/// sub-entries in an allocation, which the caller owns here.
///
/// `entry` holds what the original has written when it fails, so a partial fill is visible.
pub fn fill_entry(
    image: &[u8],
    pointers: TablePointers,
    index: u32,
    inputs: EntryInputs,
    entry: &mut [u8; ENTRY_BYTES],
) -> Result<Option<TimingRef>, NvStatus> {
    let table = table_offset(pointers.memclk, pointers.limit, pointers.shift)?;
    let header = read_header(image, table)?;
    crate::le::idx::zero(entry);
    let mut w = Words(entry);
    w.set(1, 0x0200_0f27);
    w.set(2, 0x0005_0014);
    if index >= header.entry_count() {
        return Err(GENERIC);
    }
    let mut base = [0u32; ENTRY_WORDS];
    let mut strap = [0u32; STRAP_WORDS];
    let timing_index = match header.version() {
        0x10 => {
            strap[11] = 0xff;
            fill_v10(
                image, &header, table, index, inputs, &mut base, &mut strap, &mut w,
            )?
        }
        0x11 => fill_v11(
            image, &header, table, index, inputs, &mut base, &mut strap, &mut w,
        )?,
        _ => return Err(NOT_SUPPORTED),
    };
    let Some(timing_index) = timing_index else {
        return Ok(None);
    };
    w.byte(0xc0, u32::from(inputs.strap_arg));
    if timing_index == 0xff {
        return Ok(None);
    }
    let timing_table = timing_table_offset(pointers.timing, pointers.limit, pointers.shift)?;
    let timing = read_timing_header(image, timing_table)?;
    let count = fill_timing(
        image,
        &timing,
        timing_table,
        timing_index,
        inputs.timing,
        w.0,
    )?;
    for sub in 0..count {
        read_timing_sub(image, &timing, timing_table, timing_index, sub)?;
    }
    Ok(Some(TimingRef {
        header: timing,
        table: timing_table,
        index: timing_index,
        count,
    }))
}

#[allow(clippy::too_many_arguments)]
/// Reads the base and strap parts. `Ok(None)` for an unused entry (word 0 set to 0xffffffff).
fn read_parts(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
    strap: u32,
    base: &mut [u32; ENTRY_WORDS],
    straps: &mut [u32; STRAP_WORDS],
    w: &mut Words<'_>,
) -> Result<Option<()>, NvStatus> {
    *base = read_entry(image, header, table, index).map_err(|_| GENERIC)?;
    if base[1] == 0 {
        w.set(0, 0xffff_ffff);
        return Ok(None);
    }
    read_strap_into(image, header, table, index, strap, straps).map_err(|_| GENERIC)?;
    Ok(Some(()))
}

/// Version 0x10; returns the timing index.
#[allow(clippy::too_many_arguments)]
fn fill_v10(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
    inputs: EntryInputs,
    e: &mut [u32; ENTRY_WORDS],
    s: &mut [u32; STRAP_WORDS],
    w: &mut Words<'_>,
) -> Result<Option<u32>, NvStatus> {
    if read_parts(image, header, table, index, inputs.strap, e, s, w)?.is_none() {
        return Ok(None);
    }
    w.set(0, s[0].wrapping_add(e[1]).wrapping_mul(1000));
    let u = e[2];
    w.or_if(1, u & 1 != 0, 0x18);
    w.or_if(1, u & 2 != 0, 0x0020_0000);
    w.or_if(1, u & 4 != 0, 0x1000_0000);
    w.or_if(1, u & 8 != 0, 0x8000);
    w.or_if(1, u & 0x10 != 0, 0x4000);
    w.or_if(1, u & 0x20 != 0, 0x2000);
    w.or_if(1, u & 0x40 != 0, 0x1000);
    w.or_if(2, u & 0x80 != 0, 0x200);
    let u = e[5];
    w.or_if(2, u & 1 != 0, 0x20);
    w.or_if(2, u & 2 != 0, 0x40);
    w.or_if(2, u & 4 != 0, 0x8_0000);
    w.or_if(2, u & 8 != 0, 0x10_0000);
    let mut word2 = w.get(2);
    pll_fields(w, e[3], &mut word2);
    w.set(2, word2);
    nibbles(w, e[4]);
    let u = s[2];
    w.clear_if(1, u & 1 != 0, 2);
    w.clear_if(1, u & 2 != 0, 0x0200_0000);
    w.clear_if(1, u & 4 != 0, 0x20);
    w.clear_if(1, u & 8 != 0, 0x100);
    w.clear_if(1, u & 0x10 != 0, 4);
    w.or_if(1, u & 0x20 != 0, 0x40_0000);
    w.clear_if(1, u & 0x40 != 0, 1);
    w.or_if(1, u & 0x80 != 0, 0x80);
    let u = s[3];
    w.byte(0x3c, u & 0xf);
    w.or_if(1, u & 0x10 != 0, 0x4000_0000);
    w.or_if(1, u & 0x20 != 0, 0x1_0000);
    w.or_if(1, u & 0x40 != 0, 0x8000_0000);
    let u = s[4];
    w.byte(0x3d, u & 3);
    if u & 8 != 0 {
        w.set(3, (w.get(3) & !0x18) | 0x10);
    }
    w.or_if(1, u & 0x10 != 0, 0x0400_0000);
    w.or_if(1, u & 0x20 != 0, 0x0800_0000);
    let b = s[11] & 0x3f;
    w.byte(0x38, if b == 0x3f { 0xff } else { b });
    let b = s[12] & 0xff;
    w.byte(0x3a, b >> 4);
    w.byte(0x39, b & 0xf);
    w.byte(0x2f, s[5]);
    w.byte(0x30, s[5]);
    w.byte(0x31, s[6]);
    w.byte(0x32, s[7]);
    w.byte(0x33, s[8]);
    let b = s[9] & 0xff;
    w.byte(0x35, b >> 4);
    w.byte(0x34, b & 0xf);
    w.byte(0x36, s[10]);
    w.byte(0x3f, s[13]);
    Ok(Some(s[1]))
}

/// The packed field both versions decode the same way (version 0x10 base word 3, version 0x11
/// base word 4): two 9-bit fields at +0xb0/+0xb2, a 5-bit field at +0xb4, and bits 0..4 of
/// `word2`.
fn pll_fields(w: &mut Words<'_>, u: u32, word2: &mut u32) {
    w.half(0xb0, u & 0x1ff);
    w.half(0xb2, (u >> 9) & 0x1ff);
    if u & 0x4_0000 != 0 {
        *word2 |= 1;
    }
    if u & 0x8_0000 != 0 {
        *word2 |= 2;
    }
    w.byte(0xb4, (u >> 20) & 0x1f);
    if u & 0x0200_0000 == 0 {
        *word2 &= !4;
    }
    if u & 0x0400_0000 != 0 {
        *word2 |= 8;
    }
    if u & 0x0800_0000 == 0 {
        *word2 &= !0x10;
    }
}

/// Six nibbles at +0xb5..+0xba (version 0x10 base word 4, version 0x11 base word 5).
fn nibbles(w: &mut Words<'_>, u: u32) {
    w.byte(0xb5, u & 0xf);
    w.byte(0xb6, (u & 0xff) >> 4);
    w.byte(0xb7, (u >> 8) & 0xf);
    w.byte(0xb8, (u >> 12) & 0xf);
    w.byte(0xb9, (u >> 16) & 0xf);
    w.byte(0xba, (u >> 20) & 0xf);
}

/// `_nv060165rm`: a dword at `offset`; an unreadable one is 0 (the image read zeroes it).
fn dword_at(image: &[u8], offset: u32) -> u32 {
    let mut v = [0u32; 1];
    let _ = bios_read(b"d", image, offset, &mut v);
    v[0]
}

/// Version 0x11; returns the timing index.
#[allow(clippy::too_many_arguments)]
fn fill_v11(
    image: &[u8],
    header: &Header,
    table: u32,
    index: u32,
    inputs: EntryInputs,
    e: &mut [u32; ENTRY_WORDS],
    s: &mut [u32; STRAP_WORDS],
    w: &mut Words<'_>,
) -> Result<Option<u32>, NvStatus> {
    if read_parts(image, header, table, index, inputs.strap, e, s, w)?.is_none() {
        return Ok(None);
    }
    let h = &header.fields;
    w.set(0, e[1].wrapping_mul(1000));
    if h[1] < 0x11 {
        w.set(0x15, e[2]);
    } else {
        // The original only logs a selector at or past the count (h[12], h[14]) and reads anyway.
        w.set(
            0x15,
            dword_at(image, h[11].wrapping_add(((e[6] >> 2) & 3) * 4)),
        );
        if h[1] > 0x15 {
            w.set(0x34, dword_at(image, h[13].wrapping_add((e[8] & 3) * 4)));
        }
    }
    let u = e[3];
    w.or_if(1, u & 1 != 0, 0x20_0000);
    w.or_if(1, u & 2 != 0, 0x1000_0000);
    w.set(0x11, (u >> 2) & 3);
    w.put_if(1, u & 0x80 != 0, 0x0100_0000);
    w.clear_if(2, u & 0x10 != 0, 0x1_0000);
    let v = e[6];
    let mut z = w.get(2);
    if u & 0x40 != 0 {
        z |= 0x40_0000;
        w.set(2, z);
    } else if v & 1 != 0 && inputs.vbios_2d7 {
        return Err(GENERIC);
    }
    if v & 1 != 0 {
        z |= 0x80_0000;
    }
    for (bit, mask) in [
        (0x80, 0x8000_0000u32),
        (0x10, 0x1000_0000),
        (0x20, 0x2000_0000),
    ] {
        z = if v & bit != 0 { z | mask } else { z & !mask };
    }
    if v & 0x40 != 0 {
        z |= 0x4000_0000;
    }
    w.set(0x32, (v >> 1) & 1);
    w.set(0x31, e[7] & 0xff);
    pll_fields(w, e[4], &mut z);
    nibbles(w, e[5]);
    w.set(0x2f, e[5] >> 24);
    w.set(2, z | 0x18_0000);
    let u = s[1];
    w.clear_if(1, u & 1 != 0, 2);
    w.clear_if(1, u & 2 != 0, 0x0200_0000);
    w.clear_if(1, u & 4 != 0, 0x20);
    w.clear_if(1, u & 8 != 0, 0x100);
    w.or_if(1, u & 0x10 != 0, 0x40_0000);
    w.clear_if(1, u & 0x20 != 0, 1);
    w.or_if(1, u & 0x40 != 0, 0x1_0000);
    w.or_if(1, u & 0x80 != 0, 0x8000_0000);
    let u = s[2];
    w.byte(0x3d, u & 3);
    w.or_if(1, u & 8 != 0, 0x0400_0000);
    w.or_if(1, u & 0x10 != 0, 0x0800_0000);
    w.or_if(1, u & 0x20 != 0, 0x4000_0000);
    let t = s[7];
    w.or_if(2, t & 0x10 != 0, 0x4000);
    w.or_if(2, t & 0x20 != 0, 0x20_0000);
    w.or_if(2, u & 0x40 != 0, 0x400);
    w.or_if(2, u & 0x80 != 0, 0x800);
    w.or_if(2, t & 0x40 != 0, 0x8000);
    w.clear_if(2, t & 0x80 != 0, 0x4_0000);
    let u = s[3];
    w.byte(0x3f, u & 0xf);
    w.set(0x12, (u >> 4) & 3);
    w.set(0x13, (u >> 6) & 3);
    w.clear_if(1, w.get(0x12) == 0 && w.get(0x13) == 0, 4);
    w.byte(0x37, 0x19);
    w.byte(0x38, s[4]);
    w.byte(0x36, s[5]);
    let b = s[6] & 0xff;
    w.byte(0x39, b & 0xf);
    w.byte(0x3b, b & 0x7f);
    w.byte(0x3a, b >> 4);
    w.or_if(2, t & 1 != 0, 0x1000);
    w.or_if(2, t & 2 != 0, 0x2000);
    // A value of 3 is only logged.
    w.set(0x16, (t >> 2) & 3);
    let q = s[8];
    let strap_size = h[3];
    if strap_size < 9 {
        w.byte(0xae, 1);
        w.half(0xac, 0x100);
    } else {
        w.byte(0xac, q & 1);
        w.byte(0xad, (q >> 1) & 1);
        w.byte(0xae, (q >> 2) & 3);
        w.or_if(2, q & 0x20 != 0, 0x0100_0000);
    }
    w.or_if(2, q & 0x10 != 0, 0x2_0000);
    if strap_size > 9 {
        w.byte(0x5c, s[9]);
    }
    let g = h[6];
    if inputs.vbios_2c9 || g & 1 != 0 {
        w.set(0x18, u32::from(q & 0x40 == 0) + 1);
    }
    w.or_if(2, q & 0x80 != 0, 0x0800_0000);
    let p = s[10];
    w.or_if(2, p & 1 != 0, 0x80);
    w.or_if(2, p & 2 != 0, 0x0200_0000);
    w.or_if(2, p & 4 != 0, 0x0400_0000);
    w.or_if(3, p & 8 != 0, 1);
    w.byte(0x3e, (p >> 4) & 3);
    w.or_if(3, p & 0x40 != 0, 2);
    w.or_if(3, p & 0x80 != 0, 4);
    if strap_size > 0xb {
        w.byte(0x40, s[11]);
    }
    let w3 = w.get(3) & !0x18;
    if g & 8 == 0 {
        w.set(3, if s[2] & 4 != 0 { w3 | 0x10 } else { w3 });
    } else {
        match (s[23] >> 8) & 3 {
            0 => w.set(3, w3),
            1 => w.set(3, w3 | 8),
            2 => w.set(3, w3 | 0x10),
            _ => return Err(GENERIC),
        }
    }
    Ok(Some(s[0]))
}

/// Entries kept per strap (`_nv045883rm` walks table entries 0..16).
pub const ENTRIES_PER_STRAP: usize = 16;
/// Bytes of one strap's entries: the framebuffer object keeps strap `k`'s entries at
/// +0x43a0 + k * 0xe00.
pub const STRAP_BLOCK_BYTES: usize = ENTRIES_PER_STRAP * ENTRY_BYTES;

/// The framebuffer object fields `_nv045883rm` reads and writes besides the entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemclkState {
    /// fb +0x8ac4: memory clock table header word 8 (`_nv000182rm`), 0 when the header is
    /// unreadable.
    pub header_word8: u32,
    /// fb +0x4388: the feature mask, accumulated into.
    pub features: u64,
    /// fb +0x4390: bit 0 set once the entries are built.
    pub flags: u32,
    /// fb +0x4394: entries kept per strap.
    pub count: u32,
    /// fb +0x8cd2: set by any timing fill.
    pub timing_filled: bool,
}

/// `_nv045883rm` for GM200 (its framebuffer HAL slot 0x758, `_nv045475rm`, does nothing): fills
/// every memory clock entry for `straps` straps into `block` (`straps` * [`STRAP_BLOCK_BYTES`]),
/// keeps the used ones in table order at the front of each strap's block, sorts them by
/// frequency, and builds the feature mask.
///
/// `inputs(strap_arg)` gives the per-strap inputs to [`fill_entry`]; a strap the mapping
/// (`_nv000237rm`) refuses is given as `u32::MAX`, which the strap read refuses the same way.
/// Stock skips all of this when GPU object +0x92b is set, and afterwards clears fb +0x8cf1 for
/// some memory types (fb +0x4384); both stay with the caller.
pub fn build_entries(
    image: &[u8],
    pointers: TablePointers,
    straps: u32,
    inputs: &dyn Fn(u32) -> EntryInputs,
    block: &mut [u8],
    state: &mut MemclkState,
) {
    state.header_word8 = table_offset(pointers.memclk, pointers.limit, pointers.shift)
        .and_then(|table| read_header(image, table))
        .map_or(0, |h| h.fields[8]);
    let mut count = 0u32;
    for index in 0..ENTRIES_PER_STRAP as u32 {
        let mut used = false;
        for strap in 0..straps {
            let entry = slot(block, (count + strap * ENTRIES_PER_STRAP as u32) as usize);
            match fill_entry(image, pointers, index, inputs(strap), entry) {
                Err(NOT_SUPPORTED) => return,
                Err(_) => used = false,
                Ok(timing) => {
                    state.timing_filled |= timing.is_some();
                    used = crate::le::idx::u32(entry, 0) != 0xffff_ffff;
                }
            }
        }
        count += u32::from(used);
    }
    sort_entries(block, straps as usize, count as usize);
    for i in 0..count as usize {
        for strap in 0..straps as usize {
            let at = (i + strap * ENTRIES_PER_STRAP) * ENTRY_BYTES;
            let first = strap * STRAP_BLOCK_BYTES;
            state.features |= entry_features(block, at, first);
            let e = &mut block[at..at + ENTRY_BYTES];
            let w74 = crate::le::idx::u32(e, 0x74);
            crate::le::idx::put_u32(e, 0xd4, w74);
            e[0xd8] = e[0xb5];
            e[0xd9] = e[0xb6];
        }
    }
    if state.features != 0 {
        state.features |= 0x2_0000;
    }
    state.flags |= 1;
    state.count = count;
}

fn slot(block: &mut [u8], slot: usize) -> &mut [u8; ENTRY_BYTES] {
    let at = slot * ENTRY_BYTES;
    (&mut block[at..at + ENTRY_BYTES]).try_into().unwrap()
}

/// Bubble sort of the first `count` entries by frequency (word 0) of strap 0, moving every
/// strap's entries together; each pass stops at the last swap, as stock's does.
fn sort_entries(block: &mut [u8], straps: usize, count: usize) {
    let mut n = count;
    while n >= 2 {
        let mut last = 0;
        for i in 1..n {
            let lo = crate::le::idx::u32(block, (i - 1) * ENTRY_BYTES);
            let hi = crate::le::idx::u32(block, i * ENTRY_BYTES);
            if hi < lo {
                last = i;
                for strap in 0..straps {
                    let a = (i - 1 + strap * ENTRIES_PER_STRAP) * ENTRY_BYTES;
                    for k in 0..ENTRY_BYTES {
                        block.swap(a + k, a + ENTRY_BYTES + k);
                    }
                }
            }
        }
        n = last;
    }
}

/// The feature bits one entry (at byte `at` of `block`) contributes, against its strap's first
/// entry (at `first`).
fn entry_features(block: &[u8], at: usize, first: usize) -> u64 {
    use crate::le::idx::{u16, u32};
    let e = &block[at..at + ENTRY_BYTES];
    let f = &block[first..first + ENTRY_BYTES];
    let w1 = u32(e, 4);
    let w2 = u32(e, 8);
    let mut m = 0u64;
    let mut put = |test: bool, bit: u64| {
        if test {
            m |= bit;
        }
    };
    put(w1 & 1 == 0, 1);
    put(w1 & 2 == 0, 2);
    put(w1 & 0x0200_0000 == 0, 0x0400_0000);
    put(w1 & 4 == 0, 4);
    put(w1 & 8 != 0, 8);
    put(w1 & 0x10 != 0, 0x10);
    put(w1 & 0x200 == 0, 0x200);
    put(w1 & 0x20 == 0, 0x20);
    put(w1 & 0x80 != 0, 0x80);
    put(w1 & 0x4000 != 0, 0x4_0000);
    put(w1 & 0x100 == 0, 0x100);
    put(w1 & 0x40 != 0, 0x40);
    put(w1 & 0x20_0000 != 0, 0x80_0000);
    put(w1 & 0x40_0000 != 0, 0x100_0000);
    put(w1 & 0x1_0000 != 0, 0x10_0000_0000);
    put(w1 & 0x8000_0000 != 0, 0x8_0000_0000);
    for (byte, bit) in [
        (0x12, 0x800u64),
        (0x13, 0x1000),
        (0x17, 0x2000),
        (0x1a, 0x4000),
        (0x1b, 0x400),
        (0x21, 0x0200_0000),
        (0x22, 0x1000_0000),
        (0x23, 0x2000_0000),
        (0x24, 0x2_0000_0000),
        (0x3c, 0x4000_0000),
        (0x3d, 0x10_0000),
        (0x1c, 0x8000),
        (0x1d, 0x1_0000),
    ] {
        put(e[byte] != 0, bit);
    }
    put(w1 & 0x8000 != 0, 0x8_0000);
    put((u32(e, 0xc) ^ u32(f, 0xc)) & 0x18 != 0, 0x20_0000);
    put(e[0x1e] != 0 || e[0x1f] != 0, 0x40_0000);
    put(e[0x20] != 0, 0x100_0000_0000);
    put(w1 & 0x1000_0000 != 0, 0x8000_0000);
    put(e[0x34] != 0, 0x4_0000_0000);
    put(w1 & 0x1000 != 0 || e[0x32] != 0, 0x20_0000_0000);
    put(w1 & 0x0400_0000 != 0, 0x40_0000_0000);
    put(w1 & 0x0800_0000 != 0, 0x80_0000_0000);
    put(u16(e, 0xb0) != 0, 0x200_0000_0000);
    put(u16(e, 0xb2) != 0, 0x400_0000_0000);
    put(w2 & 1 != 0, 0x800_0000_0000);
    put(w2 & 2 != 0, 0x1000_0000_0000);
    put(e[0xb4] != 0, 0x2000_0000_0000);
    put(w2 & 4 != 0, 0x4000_0000_0000);
    put(w2 & 8 != 0, 0x8000_0000_0000);
    put(w2 & 0x10 != 0, 0x1_0000_0000_0000);
    put(e[0xb5] != 0, 0x2_0000_0000_0000);
    put(e[0xb6] != 0, 0x4_0000_0000_0000);
    put(e[0xb7] != 0, 0x8_0000_0000_0000);
    put(e[0xb8] != 0, 0x10_0000_0000_0000);
    put(
        e[0x39] != 0 || e[0x3a] != 0 || e[0x3b] != 0,
        0x20_0000_0000_0000,
    );
    put(e[0x3f] != 0, 0x40_0000_0000_0000);
    put(u32(e, 0xbc) != 0, 0x2000_0000_0000_0000);
    put(
        u32(e, 0x48) != u32(f, 0x48) || u32(e, 0x4c) != u32(f, 0x4c),
        0x100_0000_0000_0000,
    );
    // Stock only logs a strap's first entry lacking bit 0x80000 / 0x100000 of word 2.
    put(
        w2 & 0x8_0000 != 0 && e[0xb9] != f[0xb9],
        0x200_0000_0000_0000,
    );
    put(
        w2 & 0x10_0000 != 0 && e[0xba] != f[0xba],
        0x400_0000_0000_0000,
    );
    put(w2 & 0x0100_0000 != 0, 0x800_0000_0000_0000);
    put(u32(e, 0x60) != 0, 0x1000_0000_0000_0000);
    m
}

#[cfg(test)]
#[path = "vbios_memclk_tests.rs"]
mod tests;
