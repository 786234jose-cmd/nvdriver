//! Selected580039507 framebuffer CPU-copy path through the real PRAMIN window.
//! The caller owns the framebuffer range and serializes the complete operation
//! against other window users. This protocol grants no allocation/readiness.
use nv_rs_abi::NvStatus;
pub(crate) const WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x700000;
const CAPACITY: u64 = 0x100000;
pub trait Registers {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Address,
    Busy,
    Register(NvStatus),
}
#[derive(Default)]
pub struct Window {
    cached_base: u64,
    restore: Option<u64>,
}
impl Window {
    pub const fn new() -> Self {
        Self {
            cached_base: 0,
            restore: None,
        }
    }
    pub fn recovery_required(&self) -> bool {
        self.restore.is_some()
    }
    pub fn pending_restore(&self) -> Option<u64> {
        self.restore
    }
    pub fn set_pending_restore(&mut self, base: Option<u64>) {
        self.restore = base;
        if base.is_some() {
            self.cached_base = 0;
        }
    }
    /// Refresh from an actual serialized1700 read before another owner uses
    /// this software cache. Non-VID windows are refused, never repurposed as an
    /// unowned SYS mapping. Pending recovery must be completed first.
    pub fn observe_window(&mut self, raw: u32) -> Result<(), Error> {
        if self.restore.is_some() {
            return Err(Error::Busy);
        }
        if raw & 0x03000000 != 0 {
            return Err(Error::Address);
        }
        self.cached_base = u64::from(raw & 0xffffff) << 16;
        Ok(())
    }
    /// Original 039394 alone: the cached window base, read from 0x1700 once
    /// while the cache is zero.
    pub fn base(&mut self, io: &mut impl Registers) -> Result<u64, Error> {
        if self.restore.is_some() {
            return Err(Error::Busy);
        }
        self.current(io)
    }
    /// Original 039556 alone: move the window and leave it there. The caller
    /// owns the restore, as the BAR2 bootstrap does.
    pub fn set_base(&mut self, io: &mut impl Registers, base: u64) -> Result<(), Error> {
        if self.restore.is_some() {
            return Err(Error::Busy);
        }
        self.select(io, base)
    }
    fn current(&mut self, io: &mut impl Registers) -> Result<u64, Error> {
        if self.cached_base == 0 {
            self.cached_base =
                u64::from(io.read32(WINDOW).map_err(Error::Register)? & 0xffffff) << 16;
        }
        Ok(self.cached_base)
    }
    /// Exact039556 two RMW stores: base24 bits, then VID_MEM target bits25:24.
    fn select(&mut self, io: &mut impl Registers, base: u64) -> Result<(), Error> {
        if base & 0xffff != 0 || base >> 16 > 0xffffff {
            return Err(Error::Address);
        }
        if self.current(io)? != base {
            let previous = io.read32(WINDOW).map_err(Error::Register)?;
            io.write32(WINDOW, (previous & 0xff000000) | ((base >> 16) as u32))
                .map_err(Error::Register)?;
            let selected = io.read32(WINDOW).map_err(Error::Register)?;
            io.write32(WINDOW, selected & 0xfcffffff)
                .map_err(Error::Register)?;
            self.cached_base = base;
        }
        Ok(())
    }
    /// Exact selected FB branch039507:64KiB-aligned window base, up to1MiB
    /// payload per window, word stores, selected bus flush4, then prior base.
    /// Range ownership is a prerequisite; this function only orders register IO.
    /// A failed write may have reached VRAM. Keep its owner until explicit
    /// recovery/quiescence; never interpret a failure as an untouched buffer.
    pub fn write(
        &mut self,
        io: &mut impl Registers,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), Error> {
        if self.restore.is_some() {
            return Err(Error::Busy);
        }
        if bytes.is_empty()
            || bytes.len() & 3 != 0
            || address & 3 != 0
            || address
                .checked_add(bytes.len() as u64)
                .is_none_or(|end| end > 1u64 << 40)
        {
            return Err(Error::Address);
        }
        let original = self.current(io)?;
        self.restore = Some(original);
        let mut copied = 0usize;
        while copied < bytes.len() {
            let physical = address + copied as u64;
            let offset = physical & 0xffff;
            self.select(io, physical & !0xffff)?;
            let count = (CAPACITY - offset).min((bytes.len() - copied) as u64) as usize;
            for (index, word) in bytes[copied..copied + count]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                io.write32(
                    PRAMIN + offset as u32 + (index as u32) * 4,
                    u32::from_le_bytes(*word),
                )
                .map_err(Error::Register)?;
            }
            copied += count;
        }
        // Selected GV100 flags4 FB flush reads a valid PRAMIN window before
        // restoring it. This is not an RM TLB invalidate or channel idle test.
        crate::discard::status(io.read32(PRAMIN).map_err(Error::Register)?);
        self.select(io, original)?;
        self.restore = None;
        Ok(())
    }
    /// Original039508 framebuffer-to-CPU leaf. Reads use the same window/chunk
    /// policy; unlike039507, no additional flags4 flush precedes restoration.
    /// Failure may leave a prefix of the destination filled; do not consume it
    /// as a complete authenticated image until the operation returns success.
    pub fn read(
        &mut self,
        io: &mut impl Registers,
        address: u64,
        bytes: &mut [u8],
    ) -> Result<(), Error> {
        if self.restore.is_some() {
            return Err(Error::Busy);
        }
        if bytes.is_empty()
            || bytes.len() & 3 != 0
            || address & 3 != 0
            || address
                .checked_add(bytes.len() as u64)
                .is_none_or(|end| end > 1u64 << 40)
        {
            return Err(Error::Address);
        }
        let original = self.current(io)?;
        self.restore = Some(original);
        let mut copied = 0usize;
        while copied < bytes.len() {
            let physical = address + copied as u64;
            let offset = physical & 0xffff;
            self.select(io, physical & !0xffff)?;
            let count = (CAPACITY - offset).min((bytes.len() - copied) as u64) as usize;
            for (index, word) in bytes[copied..copied + count]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                *word = io
                    .read32(PRAMIN + offset as u32 + (index as u32) * 4)
                    .map_err(Error::Register)?
                    .to_le_bytes();
            }
            copied += count;
        }
        self.select(io, original)?;
        self.restore = None;
        Ok(())
    }
    /// Restore only the shared window after uncertain IO. This cannot undo a
    /// partially copied image or release allocations/device users.
    pub fn recover(&mut self, io: &mut impl Registers) -> Result<(), Error> {
        if let Some(base) = self.restore {
            // A failed second RMW can leave hardware changed before the cache
            // updates. Force a register read before deciding whether to restore.
            self.cached_base = 0;
            self.select(io, base)?;
            self.restore = None;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
    struct Io {
        raw: u32,
        events: Vec<(u32, Option<u32>)>,
        fail: Option<usize>,
        calls: usize,
    }
    impl Registers for Io {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            self.calls += 1;
            if self.fail == Some(self.calls) {
                return Err(NvStatus(0x65));
            }
            self.events.push((o, None));
            Ok(if o == WINDOW {
                self.raw
            } else {
                o.wrapping_mul(17) ^ 0xdeadbeef
            })
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.calls += 1;
            self.events.push((o, Some(v)));
            if o == WINDOW {
                self.raw = v;
            }
            if self.fail == Some(self.calls) {
                return Err(NvStatus(0x65));
            }
            Ok(())
        }
    }
    fn io() -> Io {
        Io {
            raw: 0xa0000020,
            events: Vec::new(),
            fail: None,
            calls: 0,
        }
    }
    #[test]
    fn real_window_boundaries_flush_and_restore_order() {
        let mut io = io();
        let mut window = Window::new();
        let bytes = std::vec![0x55;0x100008];
        window.write(&mut io, 0x20fff8, &bytes).unwrap();
        assert_eq!(io.raw, 0xa0000020);
        assert!(!window.recovery_required());
        let stores: Vec<_> = io
            .events
            .iter()
            .filter_map(|&(o, v)| v.filter(|_| o != WINDOW).map(|v| (o, v)))
            .collect();
        assert_eq!(stores[0], (0x70fff8, 0x55555555));
        assert!(stores.iter().any(|&(o, _)| o == 0x700000));
        let flush = io
            .events
            .iter()
            .rposition(|e| *e == (PRAMIN, None))
            .unwrap();
        assert!(io.events[flush + 1..]
            .iter()
            .any(|&(o, v)| o == WINDOW && v.is_some()));
    }
    #[test]
    fn every_uncertain_io_retains_recovery_and_no_false_copy_success() {
        let mut baseline = io();
        Window::new()
            .write(&mut baseline, 0x100000, &[1; 16])
            .unwrap();
        for fail in 2..=baseline.calls {
            let mut io = io();
            io.fail = Some(fail);
            let mut window = Window::new();
            assert!(window.write(&mut io, 0x100000, &[1; 16]).is_err());
            assert!(window.recovery_required());
            assert_eq!(window.write(&mut io, 0x100000, &[1; 4]), Err(Error::Busy));
            io.fail = None;
            window.recover(&mut io).unwrap();
            assert_eq!(io.raw, 0xa0000020);
            assert!(!window.recovery_required());
        }
    }
    mod original {
        include!("pramin_vectors.rs");
    }
    #[test]
    fn complete_selected_copy_trace_matches_original_instructions() {
        for &(raw, address, length, expected) in original::VECTORS {
            let mut io = io();
            io.raw = raw;
            let bytes: Vec<u8> = (0..length).map(|i| (i * 13 + 7) as u8).collect();
            Window::new().write(&mut io, address, &bytes).unwrap();
            assert_eq!(
                io.events, expected,
                "raw={raw:x} address={address:x} len={length}"
            );
        }
    }
    mod original_read {
        include!("pramin_read_vectors.rs");
    }
    #[test]
    fn complete_read_trace_and_bytes_match_original_instructions() {
        for &(raw, address, length, expected) in original_read::VECTORS {
            let mut io = io();
            io.raw = raw;
            let mut bytes = std::vec![0;length];
            Window::new().read(&mut io, address, &mut bytes).unwrap();
            assert_eq!(io.events, expected);
            for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let offset = PRAMIN + (address & 0xffff) as u32 + (index as u32) * 4;
                assert_eq!(
                    u32::from_le_bytes(*word),
                    offset.wrapping_mul(17) ^ 0xdeadbeef
                );
            }
        }
    }

    #[test]
    fn pending_restore_import_clears_cache_and_recovers_before_access() {
        let mut io = io();
        let mut window = Window::new();
        assert_eq!(window.base(&mut io).unwrap(), 0x20_0000);
        assert_eq!(window.pending_restore(), None);

        window.set_pending_restore(Some(0x5678_0000));
        assert!(window.recovery_required());
        assert_eq!(window.pending_restore(), Some(0x5678_0000));
        assert_eq!(window.base(&mut io), Err(Error::Busy));
        assert_eq!(window.observe_window(0x0000_1234), Err(Error::Busy));

        window.recover(&mut io).unwrap();
        assert!(!window.recovery_required());
        assert_eq!(window.pending_restore(), None);
        assert_eq!(io.raw & 0x00ff_ffff, 0x0000_5678);
        assert_eq!(window.base(&mut io).unwrap(), 0x5678_0000);
    }
}
