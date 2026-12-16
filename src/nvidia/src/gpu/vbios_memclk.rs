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
//!   the caller has already mapped ([`map_strap`], `_nv000237rm`).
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
//! - `_nv000237rm` ([`map_strap`]): the strap mapping, from the memory info table
//!   (`_nv000180rm`, [`memory_info`]) matched against the hardware strap and the FB
//!   configurations (`_nv000299rm`, [`parse_fb_configs`]), else the strap translation table. The
//!   hardware strap read (`_nv000354rm`) is the caller's.
//!
//! - `_nv045096rm` ([`entry_for_khz`]): the entry used for a frequency.
//! - GM200's switch target: framebuffer HAL slot 0x5d8 `_nv044293rm` ([`target_entry`], with
//!   slot 0x5e0 `_nv044291rm`) and slot 0x5f0 `_nv044286rm` ([`target_mode_registers`], with
//!   slots 0x5e8 `_nv045566rm` and 0x638 `_nv044288rm`); FB register reads go through the
//!   caller, per-FBPA ones as `_nv045575rm` picks the FBPA.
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
/// This module's own status for a path whose original is not reproduced: a version 0x10 timing
/// table (`_nv013083rm`), the memory type 0xc timing step (`_nv044279rm`). Not 0x56:
/// `_nv045883rm` gives up on the whole table on 0x56 from an entry.
pub const UNPORTED: NvStatus = NvStatus(0x40);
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
/// is refused here with [`UNPORTED`]. Other versions, and a version 0x20 header
/// shorter than 6 bytes, are refused with 0xffff as the original does.
pub fn read_timing_header(image: &[u8], offset: u32) -> Result<TimingHeader, NvStatus> {
    let mut fields = [0u32; 6];
    bios_read(b"2b", image, offset, &mut fields)?;
    match fields[0] {
        0x20 => {}
        0x10 => return Err(UNPORTED),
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
struct Words<'a, const N: usize = ENTRY_BYTES>(&'a mut [u8; N]);

impl<const N: usize> Words<'_, N> {
    fn get(&self, i: usize) -> u32 {
        crate::le::idx::u32(self.0, 4 * i)
    }
    fn set(&mut self, i: usize, value: u32) {
        crate::le::idx::put_u32(self.0, 4 * i, value);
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

/// Bytes of the switch target the GM200 target builders fill (`_nv044293rm` / `_nv044286rm`
/// write up to +0x1a4; the caller's structure is larger).
pub const TARGET_BYTES: usize = 0x1a8;

/// Memory types (fb +0x4384) in stock's set 0x51c100: GDDR5 (8), 0xe, 0xf, 0x10, 0x14, 0x16.
fn in_set_51c100(mem_type: u32) -> bool {
    mem_type < 0x17 && (0x51_c100u32 >> mem_type) & 1 != 0
}

/// `pdep`: the low bits of `bits` placed, in order, at the set bits of `mask`.
fn deposit(mut bits: u32, mask: u32) -> u32 {
    let mut out = 0;
    let mut rest = mask;
    while rest != 0 {
        let low = rest.isolate_lowest_one();
        if bits & 1 != 0 {
            out |= low;
        }
        bits >>= 1;
        rest &= !low;
    }
    out
}

/// What the GM200 target builders read from the framebuffer and GPU objects.
pub struct TargetInputs<'a> {
    /// fb +0x4384.
    pub mem_type: u32,
    /// fb +0x4388.
    pub features: u64,
    /// fb +0x4390.
    pub flags: u32,
    /// fb +0x4394.
    pub count: u32,
    /// fb +0x8cd2.
    pub timing_filled: bool,
    /// fb +0x8cf1.
    pub fb_8cf1: bool,
    /// fb +0x8a80.
    pub straps: u32,
    /// fb +0x8a84: the strap the board booted with.
    pub boot_strap: u32,
    /// The GPU object's FBPA mask (its +0x3a0 method).
    pub gpu_fbpa_mask: u64,
    /// Per strap: the FBPA mask (first word of the strap's 0x28-byte record at fb +0x8a78).
    pub strap_fbpa_mask: &'a dyn Fn(u32) -> u64,
    /// Per strap: u16 at fb +0x89cc + strap * 0x24, in MHz (`_nv044291rm`).
    pub strap_mhz_limit: &'a dyn Fn(u32) -> u16,
}

/// fb +0x89a0 / +0x89a8: the entry last chosen for the boot strap and for any other strap, as a
/// byte offset into the entry block. `_nv044286rm` reads the one for the target's strap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LastEntries {
    pub boot: Option<usize>,
    pub other: Option<usize>,
}

/// `_nv045096rm`: the byte offset, in `block`, of the entry stock uses for `khz` on `strap`: the
/// first of the `count` used entries whose frequency is above `khz - 1000` (u32 arithmetic), else
/// the last one. `None` when no entry is used.
pub fn entry_for_khz(block: &[u8], count: u32, strap: u32, khz: u32) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let first = strap as usize * ENTRIES_PER_STRAP;
    let mut at = 0;
    for slot in first..first + count as usize {
        at = slot * ENTRY_BYTES;
        if khz.wrapping_sub(1000) < crate::le::idx::u32(block, at) {
            break;
        }
    }
    Some(at)
}

/// A register read: `regs(address)`.
/// Register reads: address to value.
pub type Regs<'r> = &'r mut dyn FnMut(u32) -> u32;

/// `_nv045575rm`: register `offset` of the first FBPA both the GPU and `strap` have (0..16),
/// 0 when there is none.
fn fbpa_read(fb: &TargetInputs<'_>, regs: Regs<'_>, offset: u32, strap: u32) -> u32 {
    let mask = fb.gpu_fbpa_mask & (fb.strap_fbpa_mask)(strap);
    match (0..16u32).find(|i| mask >> i & 1 != 0) {
        Some(i) => regs((i + 0x110) * 0x1000 + (offset & 0xfff)),
        None => 0,
    }
}

/// A broadcast FB register (`_nv045583rm` mode 0).
fn fb_read(regs: Regs<'_>, offset: u32) -> u32 {
    regs(0x10_f000 + (offset & 0xfff))
}

/// `_nv044293rm`, GM200's framebuffer HAL slot 0x5d8: the target's fields for `khz` from the entry
/// table and the current FB registers. The target's strap is read from +0x194. `record`
/// (the original's last argument == 1) keeps the chosen entry in `last`.
pub fn target_entry(
    block: &[u8],
    fb: &TargetInputs<'_>,
    regs: Regs<'_>,
    last: &mut LastEntries,
    khz: u32,
    record: bool,
    target: &mut [u8; TARGET_BYTES],
) -> Result<(), NvStatus> {
    let mut t = Words(target);
    let wide = khz > 500_000 && in_set_51c100(fb.mem_type);
    let requested = t.get(0x194 / 4);
    let strap = if fb.straps == 1 || fb.straps <= requested {
        if record {
            last.boot = None;
        }
        fb.boot_strap
    } else {
        if record {
            if requested == fb.boot_strap {
                last.boot = None;
            } else {
                last.other = None;
            }
        }
        requested
    };
    t.set(0x68 / 4, fb.features as u32);
    t.set(0x6c / 4, (fb.features >> 32) as u32);
    t.set(0x70 / 4, fb.flags);
    t.set(0x34 / 4, fbpa_read(fb, regs, 0x300, strap));
    let v = if in_set_51c100(fb.mem_type) {
        fbpa_read(fb, regs, 0x330, strap)
    } else {
        fb_read(regs, 0x304)
    };
    t.set(0x38 / 4, v);
    let at = entry_for_khz(block, fb.count, strap, khz).ok_or(NvStatus(0x4a))?;
    let e = &block[at..at + ENTRY_BYTES];
    let ew = |o: usize| crate::le::idx::u32(e, o);
    t.set(0x74 / 4, ew(4));
    t.set(0x78 / 4, ew(8));
    if fb.mem_type == 0x10 && ew(8) & 0x2_0000 != 0 {
        return Err(NvStatus(0x29));
    }
    for (to, from) in [
        (0x88, 0x36),
        (0x8c, 0x37),
        (0x90, 0x38),
        (0x94, 0x39),
        (0x98, 0x3a),
    ] {
        t.set(to / 4, u32::from(e[from]));
    }
    t.set(0xb8 / 4, u32::from(e[0x5c]));
    t.set(0xbc / 4, ew(0x60));
    let f = fb.features;
    if f & 0x4000_0000 != 0 {
        t.set(0xc0 / 4, u32::from(e[0x3c]));
    }
    if f & 0x10_0000 != 0 {
        t.set(0xc4 / 4, u32::from(e[0x3d]));
    }
    if f >> 54 & 1 != 0 {
        t.set(0xa0 / 4, u32::from(e[0x3f]));
    }
    t.set(0xa4 / 4, ew(0x48));
    t.set(0xa8 / 4, ew(0x4c));
    t.set(0xb4 / 4, ew(0x44));
    if fb.fb_8cf1 {
        t.set(0xac / 4, u32::from(e[0x50]));
    }
    t.set(0xb0 / 4, ew(0x58));
    if record {
        if fb.boot_strap == strap {
            last.boot = Some(at);
        } else {
            last.other = Some(at);
        }
    }
    if f == 0 {
        return Ok(());
    }
    if f & 0x800 != 0 {
        let v = fbpa_read(fb, regs, 0x300, strap);
        let m = fb.mem_type;
        let field = match m {
            7 | 0xc => u32::from(v & 3 == 0) + 2,
            6 | 8 | 0xe..=0x10 => 3,
            0xb => {
                if fb.flags & 8 != 0 {
                    // Read and discarded by the original.
                    fb_read(regs, 0x320);
                    v & 7
                } else {
                    v & 3
                }
            }
            // 2, 3, 10, and (logged) every other type.
            _ => v & 7,
        };
        t.set(0x24 / 4, field);
        t.set(0x28 / 4, u32::from(e[0x12]));
        t.set(0x2c / 4, u32::from(e[0x10]));
    }
    t.byte(0x168, u32::from(e[0x1e]));
    t.byte(0x169, u32::from(e[0x1f]));
    for (to, from) in [
        (0x16c, 0x20),
        (0x114, 0x24),
        (0x118, 0x25),
        (0x11c, 0x21),
        (0x144, 0xac),
        (0x148, 0xad),
        (0x14c, 0xae),
    ] {
        t.set(to / 4, u32::from(e[from]));
    }
    let mut v = fb_read(regs, 0x224);
    if fb.mem_type == 7 || fb.mem_type == 0xc {
        v = v & 0xffe0_ffff | u32::from(e[0x21] & 0x1f) << 16;
    }
    t.set(0xcc / 4, v);
    if !fb.timing_filled {
        timing_from_registers(fb, regs, e, strap, wide, &mut t);
    } else {
        t.set(0xd4 / 4, ew(0x64));
        t.set(0xd8 / 4, ew(0x68));
        t.set(0xdc / 4, ew(0x6c));
        t.set(0xe0 / 4, ew(0x70));
        if wide {
            // `_nv044291rm`, GM200's framebuffer HAL slot 0x5e0.
            let limit = u32::from((fb.strap_mhz_limit)(strap)).wrapping_mul(1000);
            if limit != 0 && khz <= limit {
                t.set(0xe0 / 4, t.get(0xe0 / 4) & 0x00ff_ffff);
            }
        }
        if fb.mem_type == 0xc {
            return Err(UNPORTED);
        }
        for k in 0..7 {
            t.set(0xe4 / 4 + k, ew(0x74 + 4 * k));
        }
        t.set(0x30 / 4, u32::from(e[0x22]));
        t.set(0x154 / 4, u32::from(e[0x15]));
        for k in 0..8 {
            t.set(0x120 / 4 + k, u32::from(e[0x26 + k]));
        }
    }
    t.set(0x100 / 4, fb_read(regs, 0x250));
    Ok(())
}

/// `_nv044293rm`'s fields from the FB registers when no timing table entry was filled.
fn timing_from_registers(
    fb: &TargetInputs<'_>,
    regs: Regs<'_>,
    e: &[u8],
    strap: u32,
    wide: bool,
    t: &mut Words<'_, TARGET_BYTES>,
) {
    let b = |o: usize| u32::from(e[o]);
    t.set(0x154 / 4, b(0x15));
    let v = fb_read(regs, 0x290);
    t.set(0xd0 / 4, v);
    t.set(
        0xd4 / 4,
        b(0x14) << 8 | b(0x13) | v & 0x8000_0000 | (b(0x15) & 0x7f) << 17 | (b(0x16) & 0x7f) << 24,
    );
    if (v >> 8) & 0x1ff < b(0x14) {
        t.set(0xd0 / 4, v & 0xfffe_00ff | b(0x14) << 8);
    }
    let v = fbpa_read(fb, regs, 0x294, strap);
    let mut x = b(0x12);
    if !in_set_51c100(fb.mem_type) && fb.features & 1 != 0 && t.get(0x74 / 4) & 1 == 0 {
        x += 0x7f;
    }
    let mut u = v & 0xffff_ff80 | x & 0x7f;
    if fb.features & 0x1000_0000 == 0 {
        t.set(0x30 / 4, (v >> 7) & 0x7f);
    } else {
        t.set(0x30 / 4, b(0x22));
        u = v & 0xffff_c000 | x & 0x7f | (b(0x22) & 0x7f) << 7;
    }
    t.set(
        0xd8 / 4,
        u & 0xfc00_3fff | (b(0x17) & 0x3f) << 14 | (b(0x18) & 0x3f) << 20,
    );
    let v = fb_read(regs, 0x298);
    let mut v = (u32::from(!wide) | v & 0xffff_fff0) & 0xffff_ff0f;
    if !wide {
        v |= 0x10;
    }
    t.set(
        0xdc / 4,
        v & 0xff80_801f | (b(0x11) & 0x7f) << 8 | (b(0x10) & 0x7f) << 16,
    );
    let v = fb_read(regs, 0x29c);
    t.set(
        0xe0 / 4,
        (b(0x24) & 0xf) << 5 | b(0x1a) & 0x1f | v & 0xfffe_0000 | b(0x23) << 9,
    );
    let v = fb_read(regs, 0x2a0);
    t.set(0xe4 / 4, (b(0x19) & 0x3f) << 15 | v & 0xffe0_7fff);
    t.set(0xe8 / 4, fb_read(regs, 0x2a4));
    t.set(0xec / 4, fb_read(regs, 0x2a8));
}

/// `_nv044286rm`, GM200's framebuffer HAL slot 0x5f0: the DRAM mode register values of the
/// target (+0x34..+0x60), after [`target_entry`]. Reads the entry `last` holds for the target's
/// strap where the features need it; the original dereferences a null entry there, refused here
/// with 0x3d.
pub fn target_mode_registers(
    block: &[u8],
    fb: &TargetInputs<'_>,
    regs: Regs<'_>,
    last: &LastEntries,
    target: &mut [u8; TARGET_BYTES],
) -> Result<(), NvStatus> {
    let mut t = Words(target);
    let strap = t.get(0x194 / 4);
    let chosen = if strap == fb.boot_strap {
        last.boot
    } else {
        last.other
    };
    let entry = |o: usize| -> Result<u32, NvStatus> {
        chosen
            .map(|at| u32::from(block[at + o]))
            .ok_or(NvStatus(0x3d))
    };
    // `_nv045566rm`, GM200's framebuffer HAL slot 0x5e8.
    let (a, b_reg) = if fb.mem_type.wrapping_sub(0xe) < 2 || fb.mem_type == 8 {
        (fbpa_read(fb, regs, 0x330, strap), 0x334)
    } else {
        (fb_read(regs, 0x304), 0x320)
    };
    t.set(0x38 / 4, a | 0x10_0000);
    t.set(0x50 / 4, fb_read(regs, b_reg) | 0x20_0000);
    let v = t.get(0x38 / 4);
    for k in 0..5 {
        t.set(0x3c / 4 + k, v);
    }
    let v = t.get(0x50 / 4);
    for k in 0..3 {
        t.set(0x54 / 4 + k, v);
    }
    let v = fb_read(regs, 0x200);
    t.byte(0x84, (v >> 2) & 1);
    let f = fb.features;
    if f == 0 {
        return Ok(());
    }
    let m = fb.mem_type;
    let g = |t: &Words<'_, TARGET_BYTES>, o: usize| t.get(o / 4);
    // (c, r4, r8, mask, 0x638 argument), as the original keeps them for the steps below.
    let (c, r4, r8, mask, arg);
    match m {
        8 | 0xe..=0x10 => {
            if f & 0x800 != 0 {
                let low = g(&t, 0x30) & 7;
                let cl = g(&t, 0x28).wrapping_sub(5);
                let wr = g(&t, 0x2c);
                let mut v = (cl & 0xf) << 3 | low;
                if m == 0x10 {
                    v |= if wr < 0x15 {
                        wr.wrapping_sub(4).wrapping_mul(0x100) & 0xf00
                    } else {
                        wr.wrapping_sub(0x14).wrapping_mul(0x80) & 0xf00
                    };
                } else {
                    v |= (wr.wrapping_sub(4) & 0xf) << 8;
                }
                t.set(0x34 / 4, v);
            }
            (c, r4, r8, mask, arg) = (0x30, 0, 0xc, 3, 0x80);
        }
        6 => {
            if f & 0x800 != 0 {
                let v = (g(&t, 0x30) & 7) << 9
                    | g(&t, 0x28).wrapping_mul(8) & 0x78
                    | g(&t, 0x2c) >> 1 & 7;
                t.set(0x34 / 4, v);
            }
            (c, r4, r8, mask, arg) = (0, 0, 0xc, 3, 0x80);
        }
        7 | 0xc => {
            let r8_value = if m == 0xc {
                t.set(0x1a4 / 4, fb_read(regs, 0x324));
                t.set(0x150 / 4, fb_read(regs, 0x340));
                0x700
            } else {
                0x244
            };
            r8 = r8_value;
            (c, r4, mask, arg) = mode_registers_ddr(&mut t, m, f, chosen, block)?;
        }
        2 => {
            if f & 0x800 != 0 {
                let v = g(&t, 0x34) & 0xffff_ff88 | g(&t, 0x24) & 7 | (g(&t, 0x28) & 7) << 4;
                t.set(0x34 / 4, v);
            }
            (c, r4, r8, mask, arg) = (0, 0, 0, 0x42, 1);
        }
        3 => {
            if f & 0x800 != 0 {
                let v = g(&t, 0x34) & 0xffff_f188
                    | g(&t, 0x24) & 7
                    | (g(&t, 0x28) & 7) << 4
                    | g(&t, 0x2c).wrapping_sub(1).wrapping_mul(0x200) & 0xe00;
                t.set(0x34 / 4, v);
            }
            (c, r4, r8, mask, arg) = (0, 0, 0x44, 2, 1);
        }
        0xb | 10 => {
            let (cc, rr, scatter) = mode_registers_gddr3(&mut t, m, f, fb.flags);
            if let Some(bits) = scatter {
                let u = deposit(bits, 0xb0);
                t.set(0x48 / 4, g(&t, 0x48) & 0xffff_ff4f | u);
                t.set(0x4c / 4, g(&t, 0x4c) & 0xffff_ff4f | u);
            }
            (c, r4, r8, mask, arg) = (cc, rr, 0xc, 3, 0x40);
        }
        _ => return Err(GENERIC),
    }
    // `_nv044288rm`, GM200's framebuffer HAL slot 0x638.
    if f & 1 != 0 {
        let off = g(&t, 0x74) & 1 != 0;
        let v4c = g(&t, 0x4c);
        match m {
            7 | 0xc => {
                if !off {
                    for o in [0x40, 0x44, 0x48] {
                        t.set(o / 4, g(&t, o) | arg);
                    }
                    t.set(0x4c / 4, arg | v4c);
                } else {
                    for o in [0x44, 0x48] {
                        t.set(o / 4, g(&t, o) & !arg);
                    }
                    t.set(0x4c / 4, !arg & v4c);
                }
            }
            8 | 0xe..=0x10 => {
                if off {
                    t.set(0x4c / 4, arg | v4c);
                } else {
                    t.set(0x48 / 4, g(&t, 0x48) & !arg);
                    t.set(0x4c / 4, !arg & v4c);
                }
            }
            _ => {
                if off {
                    t.set(0x4c / 4, !arg & v4c);
                } else {
                    t.set(0x48 / 4, g(&t, 0x48) | arg);
                    t.set(0x4c / 4, arg | v4c);
                }
            }
        }
    }
    if f & 0x400 != 0 {
        let u = deposit(entry(0x1b)?, mask);
        if m == 2 {
            t.set(0x48 / 4, g(&t, 0x48) & !mask | u);
        }
        t.set(0x4c / 4, u | !mask & g(&t, 0x4c));
    }
    if f & 0x80 != 0 {
        if g(&t, 0x74) & 0x80 == 0 {
            t.set(0x4c / 4, g(&t, 0x4c) & !r4);
        } else {
            t.set(0x48 / 4, g(&t, 0x48) | r4);
            t.set(0x4c / 4, g(&t, 0x4c) | r4);
        }
    }
    if f & 0x1_0000 != 0 {
        let x = entry(0x1d)?;
        let u = deposit(x, c);
        if in_set_51c100(m) {
            if x != 3 {
                for o in [0x3c, 0x40, 0x44, 0x48] {
                    t.set(o / 4, g(&t, o) & !c | u);
                }
            }
            t.set(0x4c / 4, g(&t, 0x4c) & !c | u);
        }
    }
    if f & 0x8000 == 0 {
        return Ok(());
    }
    let x = entry(0x1c)?;
    let picked = if r8 == 0 { 0 } else { deposit(x, r8) };
    t.set(0x60 / 4, picked);
    if picked != 0 {
        for o in [0x3c, 0x40, 0x44, 0x48, 0x4c] {
            t.set(o / 4, g(&t, o) & !r8 | picked);
        }
    } else {
        t.set(0x4c / 4, g(&t, 0x4c) & !r8);
    }
    if m == 7 || m == 0xc {
        for o in [0x3c, 0x40, 0x44, 0x48] {
            t.set(o / 4, g(&t, o) & !r8);
        }
    }
    if fb.flags & 0x100 != 0 {
        t.set(0x50 / 4, 0);
        if picked != 0 {
            for o in [0x58, 0x54, 0x5c] {
                t.set(o / 4, g(&t, o) & !c);
            }
        } else {
            t.set(0x54 / 4, 0);
            t.set(0x58 / 4, 0);
            t.set(0x5c / 4, g(&t, 0x5c) | c);
        }
    }
    Ok(())
}

/// `_nv044286rm` for memory types 7 and 0xc: returns (c, r4, mask, 0x638 argument).
fn mode_registers_ddr(
    t: &mut Words<'_, TARGET_BYTES>,
    m: u32,
    f: u64,
    chosen: Option<usize>,
    block: &[u8],
) -> Result<(u32, u32, u32, u32), NvStatus> {
    if f & 0x800 == 0 {
        return Ok((0, 0, 0, 1));
    }
    let wr = t.get(0x2c / 4);
    let odd = u32::from(t.get(0x24 / 4) != 3) * 2;
    let code = if m == 0xc {
        match wr {
            0x15.. => 0xb,
            0x13..=0x14 => 10,
            0x11..=0x12 => 9,
            0xf..=0x10 => 8,
            0xd..=0xe => 7,
            0xb..=0xc => 6,
            _ => u32::from(wr == 10) * 5,
        }
    } else {
        match wr {
            0x10.. => 0,
            0xe..=0xf => 7,
            0xb..=0xd => 6,
            9..=0xa => 5,
            _ => wr.wrapping_sub(4),
        }
    };
    let cl = t.get(0x28 / 4);
    let kept = t.get(0x34 / 4) & 0xffff_f188;
    t.set(0x34 / 4, kept);
    if m == 0xc {
        let (low, high) = match cl.wrapping_sub(9) {
            d @ 0..8 => ((d * 4) & 4, (d >> 1) << 4),
            _ => match cl {
                0x12 => (0, 0x40),
                0x14 => (4, 0x40),
                0x16 => (0, 0x50),
                0x18 => (4, 0x50),
                _ => (0, 0x60),
            },
        };
        t.set(
            0x34 / 4,
            code.wrapping_sub(5).wrapping_mul(0x200) & 0xe00 | odd | low | kept | high,
        );
    } else {
        t.set(
            0x34 / 4,
            odd | cl.wrapping_sub(4).wrapping_mul(0x10) & 0x70
                | kept
                | cl.wrapping_sub(4) >> 1 & 4
                | (code & 7) << 9,
        );
    }
    if let Some(at) = chosen {
        if f >> 28 & 1 != 0 {
            let b = u32::from(block[at + 0x22]);
            let u = if m == 0xc {
                match b.wrapping_sub(9) {
                    d @ 0..4 => d * 8,
                    _ => match b {
                        0xe => 0x20,
                        0x10 => 0x28,
                        0x12 => 0x30,
                        _ => 0x38,
                    },
                }
            } else {
                deposit(b.wrapping_sub(5), 0x38)
            };
            for o in [0x58, 0x5c] {
                t.set(o / 4, t.get(o / 4) & 0xffff_ffc7 | u);
            }
        }
    }
    Ok((0, 0, 0, 1))
}

/// `_nv044286rm` for memory types 0xb and 10: returns (c, r4, the bits to scatter into mask 0xb0
/// of +0x48/+0x4c when the original does).
fn mode_registers_gddr3(
    t: &mut Words<'_, TARGET_BYTES>,
    m: u32,
    f: u64,
    flags: u32,
) -> (u32, u32, Option<u32>) {
    let (c, r4) = if m == 0xb { (0x80, 0x200) } else { (0, 0) };
    if f & 0x800 == 0 {
        return (c, r4, None);
    }
    let cl = t.get(0x28 / 4);
    let wr = t.get(0x2c / 4);
    let base = (t.get(0x30 / 4) & 7) << 9;
    if m == 10 {
        t.set(0x34 / 4, (cl & 7) << 4 | base | t.get(0x24 / 4) & 7);
        return (c, r4, Some(if wr < 9 { wr.wrapping_sub(3) & 7 } else { 7 }));
    }
    if flags & 8 != 0 {
        t.set(0x34 / 4, t.get(0x24 / 4) & 7 | base | (cl & 7) << 4);
        let (lo, hi) = (t.get(0x58 / 4), t.get(0x5c / 4));
        if cl < 0xf && wr < 0xc {
            t.set(0x58 / 4, lo & !1);
            t.set(0x5c / 4, hi & !1);
        } else {
            t.set(0x58 / 4, lo | 1);
            t.set(0x5c / 4, hi | 1);
        }
        return (c, r4, Some(wr.wrapping_sub(3) & 7));
    }
    let cl_bits = if cl < 0xc {
        (cl & 7) << 4
    } else {
        cl.wrapping_sub(0xc).wrapping_mul(0x10) & 0x70 | 4
    };
    t.set(0x34 / 4, t.get(0x24 / 4) & 3 | base | cl_bits);
    let bits = if flags & 0x10 == 0 {
        match wr {
            0..0xc => wr.wrapping_sub(3) & 7,
            0xc..0xe => 1,
            _ => 3,
        }
    } else {
        match wr {
            0..0xb => wr.wrapping_sub(3) & 7,
            0xb..0xd => 0,
            _ => 1,
        }
    };
    (c, r4, Some(bits))
}

/// Bytes of the framebuffer object from +0x89b0 that the strap code works on: the memory info
/// slots (+0x89b8 + slot * 0x24, slot < 16) overlap the fields after them, as in the original.
pub const STRAP_VIEW_BYTES: usize = 0x248;
/// Bytes of one memory info record.
pub const MEMINFO_RECORD_BYTES: usize = 0x24;

/// Offsets in the strap view (fb +0x89b0 + offset).
mod view {
    /// Nonzero once the memory info table is parsed (the original keeps its allocation here).
    pub const PARSED: usize = 0x00;
    pub const SLOTS: usize = 0x08;
    /// Records parsed (fb +0x8a6c).
    pub const COUNT: usize = 0xbc;
    /// Matching mode, header byte 4 & 7 (fb +0x8a70).
    pub const MODE: usize = 0xc0;
    /// Nonzero once the FB configurations are parsed (fb +0x8a78, the original's allocation).
    pub const CONFIGS: usize = 0xc8;
    /// FB configurations (fb +0x8a80, the strap count everywhere else).
    pub const CONFIG_COUNT: usize = 0xd0;
    /// The configuration with the most FBPAs (fb +0x8a84, the boot strap).
    pub const BOOT: usize = 0xd4;
    /// fb +0x8a88.
    pub const AFTER_BOOT: usize = 0xd8;
}

/// One FB configuration (`_nv000299rm`'s 0x28-byte record; the rest stays zero).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbConfig {
    pub fbpa_mask: u64,
    pub kind: u32,
    pub valid: bool,
}

/// FB configurations kept (types 0..5).
pub const FB_CONFIGS: usize = 5;

/// What the strap code reads from the VBIOS object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StrapVbios {
    /// +0x2c8: a configuration count mismatch is accepted.
    pub flag_2c8: bool,
    /// +0x2e7: the FB configuration table is used.
    pub flag_2e7: bool,
    /// +0x3dc: memory info table, used as is.
    pub meminfo: u32,
    /// +0x3e0: FB configuration table (moved like the other table pointers, `_nv060039rm`).
    pub configs: u32,
    /// +0x3d0: strap translation table, used as is; +0x3cc its last valid value.
    pub xlat: u32,
    pub xlat_max: u32,
    pub limit: u32,
    pub shift: u32,
}

fn byte_at(image: &[u8], offset: u32) -> u32 {
    let mut v = [0u32; 1];
    let _ = bios_read(b"b", image, offset, &mut v);
    v[0]
}

/// `_nv000299rm`: the FB configurations from the VBIOS, into `configs` and the view (count, boot).
/// `gpu_fbpa_mask` is the GPU object's FBPA mask (its +0x3a0 method).
pub fn parse_fb_configs(
    image: &[u8],
    vbios: &StrapVbios,
    gpu_fbpa_mask: u64,
    v: &mut [u8; STRAP_VIEW_BYTES],
    configs: &mut [FbConfig; FB_CONFIGS],
) -> Result<(), NvStatus> {
    use crate::le::idx::{put_u32, u32 as get};
    let single = |v: &mut [u8; STRAP_VIEW_BYTES], configs: &mut [FbConfig; FB_CONFIGS]| {
        put_u32(v, view::CONFIG_COUNT, 1);
        put_u32(v, view::BOOT, 0);
        put_u32(v, view::AFTER_BOOT, 0);
        *configs = [FbConfig::default(); FB_CONFIGS];
        configs[0] = FbConfig {
            fbpa_mask: gpu_fbpa_mask,
            kind: 0,
            valid: true,
        };
        v[view::CONFIGS] = 1;
    };
    if v[view::CONFIGS..view::CONFIGS + 8].iter().any(|&b| b != 0) {
        return Ok(());
    }
    let table = table_offset(vbios.configs, vbios.limit, vbios.shift);
    let table = match table {
        Ok(t) if vbios.flag_2e7 => t,
        _ => {
            single(v, configs);
            return Err(NOT_SUPPORTED);
        }
    };
    if byte_at(image, table) != 0x10 {
        return Err(NOT_SUPPORTED);
    }
    let mut h = [0u32; 4];
    bios_read(b"4b", image, table, &mut h)?;
    let format: &[u8] = match h[2] {
        0 => return Err(GENERIC),
        1 => b"1b",
        _ => b"2b",
    };
    put_u32(v, view::CONFIG_COUNT, 0);
    if h[3] == 0 {
        single(v, configs);
        return Ok(());
    }
    let mut left = gpu_fbpa_mask;
    let mut found = [FbConfig::default(); FB_CONFIGS];
    let mut seen = 0u32;
    let mut e = [0u32; 2];
    for i in 0..h[3] {
        let offset = h[2].wrapping_mul(i).wrapping_add(h[1]).wrapping_add(table);
        bios_read(format, image, offset, &mut e)?;
        let kind = (e[0] & 0xf) as usize;
        let bit = (e[0] & 0xff) >> 4;
        if kind >= FB_CONFIGS || left >> bit & 1 == 0 {
            continue;
        }
        found[kind].kind = if h[2] == 2 {
            match e[1] & 7 {
                0 => 1,
                1 => 2,
                2 => 3,
                6 => 4,
                _ => 0,
            }
        } else {
            0
        };
        if seen & 1 << kind == 0 {
            seen |= 1 << kind;
            let configs_seen = get(v, view::CONFIG_COUNT) + 1;
            put_u32(v, view::CONFIG_COUNT, configs_seen);
        }
        found[kind].fbpa_mask |= gpu_fbpa_mask & 1 << bit;
        left &= !(1u64 << bit);
    }
    let n = get(v, view::CONFIG_COUNT);
    put_u32(v, view::BOOT, 0);
    put_u32(v, view::AFTER_BOOT, 0);
    if n == 0 {
        single(v, configs);
        return Ok(());
    }
    *configs = [FbConfig::default(); FB_CONFIGS];
    let mut best = 0;
    for k in 0..(n as usize).min(FB_CONFIGS) {
        let fbpas = found[k].fbpa_mask.count_ones();
        if fbpas != 0 {
            configs[k] = FbConfig {
                valid: true,
                ..found[k]
            };
            if best < fbpas {
                put_u32(v, view::BOOT, k as u32);
                best = fbpas;
            }
        }
    }
    if n == 1 {
        put_u32(v, view::BOOT, 0);
        put_u32(v, view::AFTER_BOOT, 0);
        configs[0].fbpa_mask = gpu_fbpa_mask;
        configs[0].valid = true;
    }
    v[view::CONFIGS] = 1;
    Ok(())
}

/// Memory types by memory info entry type nibble (`_nv000180rm`); `None`: the entry is skipped.
fn meminfo_type(d0: u32) -> Option<u32> {
    let t = d0 & 0xf;
    Some(match t {
        0 => 3,
        1 => 7,
        2 => 0xb,
        3 => 8,
        4 => 0xc,
        5 => 0xe,
        6 => 0xf,
        7 => 0xd,
        8 => 0x10,
        9 => 0x11,
        10 => 0x12,
        0xb => 0x16,
        0xc => 0x14,
        0xd => 0x15,
        0xe => 0,
        _ => return None,
    })
}

/// `_nv000180rm`: parses the memory info table on first use into `parsed` (one record per entry
/// at most; too small a buffer is refused with 0x51, the original's allocation failure; record
/// byte 0x1b is not written, the original leaves its allocation's content there), then
/// copies the records that match the board's hardware strap `hw_strap` into their slots.
/// `mode4()` is the VBIOS object's +0x170 method, used by matching mode 4.
#[allow(clippy::too_many_arguments)]
pub fn memory_info(
    image: &[u8],
    vbios: &StrapVbios,
    gpu_fbpa_mask: u64,
    hw_strap: u32,
    mode4: &dyn Fn() -> u32,
    v: &mut [u8; STRAP_VIEW_BYTES],
    configs: &mut [FbConfig; FB_CONFIGS],
    parsed: &mut [[u8; MEMINFO_RECORD_BYTES]],
) -> Result<(), NvStatus> {
    use crate::le::idx::{put_u16, put_u32, u32 as get};
    let _ = parse_fb_configs(image, vbios, gpu_fbpa_mask, v, configs);
    // A memory info slot >= 5 overwrites the boot index; the original then writes through it
    // wherever it points. Here a write outside the view is dropped.
    let boot = get(v, view::BOOT) as usize;
    if let Some(b) = boot
        .checked_mul(MEMINFO_RECORD_BYTES)
        .and_then(|at| v.get_mut(view::SLOTS + at + 8))
    {
        *b = hw_strap as u8;
    }
    if v[view::PARSED..view::PARSED + 8].iter().all(|&b| b == 0) {
        let table = vbios.meminfo;
        if table == 0 || byte_at(image, table) != 0x10 {
            return Err(NOT_SUPPORTED);
        }
        let mut h = [0u32; 5];
        bios_read(b"5b", image, table, &mut h)?;
        if h[1] < 5 {
            return Err(GENERIC);
        }
        let format: &[u8] = match h[2] {
            4 => b"1d",
            5 => b"1d1b",
            7..=0xb => b"1d1b1w",
            0xc => b"1d1b1w5b",
            0xe => b"1d1b1w5b1w",
            s if s >= 0x16 => b"1d1b1w5b1w2d",
            _ => return Err(GENERIC),
        };
        if h[3] == 0 {
            return Err(GENERIC);
        }
        if parsed.len() < h[3] as usize {
            return Err(NvStatus(0x51));
        }
        // Kept from here on, as the original keeps its allocation: a failed parse is not redone.
        v[view::PARSED] = 1;
        // The original keeps one buffer for all entries: a short layout leaves the fields it
        // does not read from the entry before.
        let mut e = [0u32; 11];
        let mut n = 0usize;
        for i in 0..h[3] {
            let offset = h[1].wrapping_add(table).wrapping_add(h[2].wrapping_mul(i));
            bios_read(format, image, offset, &mut e)?;
            let Some(kind) = meminfo_type(e[0]) else {
                continue;
            };
            let r = &mut parsed[n];
            let (d0, b) = (e[0], e[1]);
            let top = d0 >> 24;
            put_u32(r, 0, i);
            put_u32(r, 4, kind);
            r[8] = (b & 0x10 | (d0 >> 4) & 0xf) as u8;
            r[9] = (((b >> 6) << 4) & 0x10 | (d0 >> 8) & 0xf) as u8;
            r[0xa] = ((d0 >> 12) & 0xf) as u8;
            r[0xb] = ((d0 >> 16) & 0xf) as u8;
            r[0xc] = ((d0 >> 20) & 0xf) as u8;
            r[0xd] = (top & 7) as u8;
            r[0xe] = (top >> 3 & 1) as u8;
            r[0x12] = (top >> 4 & 1) as u8;
            r[0xf] = (top >> 5 & 1) as u8;
            r[0x10] = (top >> 6 & 1) as u8;
            r[0x11] = (top >> 7) as u8;
            r[0x13] = (b & 0xf) as u8;
            put_u16(r, 0x14, (e[2] & 0x1fff) as u16);
            r[0x16] = (e[2] >> 13 & 1) as u8;
            r[0x17] = (b >> 5 & 1) as u8;
            r[0x18] = e[7] as u8;
            r[0x19] = e[8] as u8;
            r[0x1a] = (e[8] >> 8) as u8;
            put_u32(r, 0x1c, e[9]);
            put_u32(r, 0x20, e[10]);
            n += 1;
        }
        if n == 0 {
            return Err(GENERIC);
        }
        put_u32(v, view::COUNT, n as u32);
        put_u32(v, view::MODE, h[4] & 7);
    }
    let count = get(v, view::COUNT) as usize;
    match get(v, view::MODE) {
        0 => {
            let mut matched = 0u32;
            for r in parsed.iter().take(count) {
                if u32::from(r[8]) == hw_strap {
                    copy_meminfo_slot(v, r);
                    matched += 1;
                }
            }
            if get(v, view::CONFIG_COUNT) != matched && !vbios.flag_2c8 {
                return Err(NvStatus(0x4a));
            }
            Ok(())
        }
        1..=3 => Err(NOT_SUPPORTED),
        4 => {
            let want = mode4();
            let r = parsed
                .iter()
                .take(count)
                .find(|r| crate::le::idx::u32(&r[..], 0) == want)
                .ok_or(NvStatus(0x5b))?;
            copy_meminfo_slot(v, r);
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Copies a memory info record into the slot its byte 0x13 names.
fn copy_meminfo_slot(v: &mut [u8; STRAP_VIEW_BYTES], r: &[u8; MEMINFO_RECORD_BYTES]) {
    let at = view::SLOTS + usize::from(r[0x13]) * MEMINFO_RECORD_BYTES;
    crate::le::idx::copy(&mut v[at..at + MEMINFO_RECORD_BYTES], r);
}

/// `_nv000237rm`: the memory clock strap part for strap argument `strap_arg`, and the largest
/// valid one (VBIOS object +0x3cc). From the memory info slot when [`memory_info`] succeeds,
/// otherwise from the strap translation table (+0x3d0) at the hardware strap, or the hardware
/// strap itself without one. Past the largest: strap 0 and 0xffff.
#[allow(clippy::too_many_arguments)]
pub fn map_strap(
    image: &[u8],
    vbios: &StrapVbios,
    gpu_fbpa_mask: u64,
    hw_strap: u32,
    mode4: &dyn Fn() -> u32,
    strap_arg: u32,
    v: &mut [u8; STRAP_VIEW_BYTES],
    configs: &mut [FbConfig; FB_CONFIGS],
    parsed: &mut [[u8; MEMINFO_RECORD_BYTES]],
) -> (u32, u32, Result<(), NvStatus>) {
    let strap = if memory_info(
        image,
        vbios,
        gpu_fbpa_mask,
        hw_strap,
        mode4,
        v,
        configs,
        parsed,
    )
    .is_ok()
    {
        // A slot past the view reads 0 here; the original reads past its object.
        (strap_arg as usize)
            .checked_mul(MEMINFO_RECORD_BYTES)
            .and_then(|at| v.get(view::SLOTS + at + 9))
            .map_or(0, |&b| u32::from(b))
    } else if vbios.xlat == 0 {
        hw_strap
    } else {
        byte_at(image, vbios.xlat.wrapping_add(hw_strap))
    };
    if strap <= vbios.xlat_max {
        (strap, vbios.xlat_max, Ok(()))
    } else {
        (0, vbios.xlat_max, Err(GENERIC))
    }
}

#[cfg(test)]
#[path = "vbios_memclk_tests.rs"]
mod tests;
