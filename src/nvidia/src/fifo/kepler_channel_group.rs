//! Kepler GK10x/GK110 channel-group timeslice and interleave-level value rules.
//!
//! This covers only the side-effect-free value bounds of the 470.256.02 setters. It does not
//! reproduce their locks, list walks, logging, or per-engine callbacks, and it does not build
//! runlist or register words: none of the three bodies below packs a scale/timeout or interleave
//! bitfield itself (timeslice is stored raw at `group+0x150`, interleave level raw as a `u32` at
//! `group+0x1a0 + engine*4` and `channel+0x820`).
//!
//! `[A]` Static 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`, from
//! `NVIDIA-Linux-x86_64-470.256.02.run`
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`), cross-checked with
//! `objdump -dr -M intel` and `readelf -sW` (Craft Anything's Ghidra/builtin view truncated these
//! functions at their first `ret`, so full `objdump` listings are authoritative here):
//! - `fifoChannelGroupSetTimeslice_GK110` = `_nv020251rm` (`st_value = 0x3da5e0`, 1047 B).
//!   `_nv003584rm` (`0x89da56`) stores `[hal+0x170] = hal`, so `_nv020251rm`'s limit source
//!   `[[arg2+0x170] + 0x9d8]` is FIFO HAL slot `0x9d8`. `_nv003105rm` installs two bodies there:
//!   `_nv020760rm` (`0x891900`, 3 B, `xor eax,eax; ret` -> `0`) at `0x89797f`, and `_nv020761rm`
//!   (`0x3dfb00`, 6 B, `mov eax,0x3c; ret` -> 60) at `0x897fe2`. On the branch installing
//!   `_nv020251rm` at slot `0xb70` (and `_nv020237rm` at `0xb78`), `0x89797f` is the taken store.
//!   `_nv020251rm` calls it and executes `cmp rbx,rax; jae 0x3da660` (`0x3da610`/`0x3da613`,
//!   unsigned `timeslice >= min`). Below `min` it logs (`0x3da63a`) and returns immediate `0x56`
//!   (`mov r9d,0x56` at `0x3da63f`), without writing `group+0x150`. At or above `min` it stores
//!   the unmodified `u64` to `[group+0x150]` (`0x3da660`).
//! - Default group timeslice: `_nv020237rm` (`0x3daa00`, 6 B, `mov eax,0x400; ret`) and
//!   `_nv020238rm` (`0x3e1200`, 6 B, same immediate) both return `0x400` for FIFO HAL slot
//!   `0xb78`. `_nv020168rm` (`0x3a7bf0`) calls slot `0xb78` at `0x3a7cc6`, stores the result to
//!   `[group+0x150]` (`0x3a7ccb`) and passes it as `rcx` to slot `0xb70` (`0x3a7ce3`/`0x3a7ce9`).
//! - `fifoChannelGroupSetInterleaveLevel_GK104` = `_nv020248rm` (`st_value = 0x3d7b80`, 1122 B)
//!   and `fifoChannelSetInterleaveLevel_GK104` = `_nv020268rm` (`st_value = 0x3d7ff0`, 593 B).
//!   Both compare the 32-bit `level` argument (`ecx`) against `2` and branch `ja` on failure:
//!   `0x3d7ba5`/`0x3d7ba8` and `0x3d8003`/`0x3d800e`. Both return `0x1f` (`r9d`/`ebx = 0x1f` at
//!   `0x3d7b84`/`0x3d8009`). Valid levels are `0..=2`; no other upper bound and no shift or mask
//!   is applied before storing `level` into the 32-bit slots (`[group_array+idx*4]` at `0x3d7c3d`,
//!   `[channel+0x820]` at `0x3d7cf2` and `0x3d8068`). `_nv020248rm` also rejects a null group
//!   pointer (`test rdx,rdx; je` at `0x3d7b96`/`0x3d7b9f`) with `0x1f`.
//!
//! `[S]` None: 470's open-source tree ships no Kepler `dev_fifo.h` and nouveau
//! `nvkm/engine/fifo/gk104.c` has no TSG timeslice/interleave-level encoder. Function ownership
//! and names come from `analysis/closed-driver-470/evidence/Kepler470HalBodies.txt` and
//! `analysis/closed-driver-470/KEPLER_FACTS.md` (that file's recorded `0x3f...` addresses are
//! `0x210e0` higher than this `.o_binary`'s ELF `st_value`s).
//!
//! This only builds values. Nothing here touches a register or is called at runtime yet.
use nv_rs_abi::NvStatus;

/// Maximum interleave level accepted by both 470 setters (`cmp ecx,0x2; ja`).
pub const INTERLEAVE_LEVEL_MAX: u32 = 2;
/// Slot `0xb78` default group timeslice (`_nv020237rm`/`_nv020238rm`: `0x400`), in the unit the
/// caller passes through `_nv020251rm` unchanged.
pub const DEFAULT_GROUP_TIMESLICE: u64 = 0x400;
/// FIFO HAL slot `0x9d8` result of `_nv020760rm` (`xor eax,eax; ret`), installed on the branch
/// that also installs `_nv020251rm` at slot `0xb70`.
pub const TIMESLICE_MIN_FROM_020760: u64 = 0;
/// FIFO HAL slot `0x9d8` result of `_nv020761rm` (`mov eax,0x3c; ret`), the alternate `min` body.
pub const TIMESLICE_MIN_FROM_020761: u64 = 0x3c;

/// Validates a group timeslice against `min_timeslice` like `_nv020251rm`'s unsigned
/// `timeslice >= min` compare (`jae`). Below `min` 470 returns immediate `0x56` and stores
/// nothing; at or above `min` 470 accepts the unmodified `u64` (no upper clamp in this body).
pub const fn group_timeslice(timeslice: u64, min_timeslice: u64) -> Result<u64, NvStatus> {
    if timeslice < min_timeslice {
        Err(NvStatus::NOT_SUPPORTED)
    } else {
        Ok(timeslice)
    }
}

/// Validates an interleave level (`0..=2`). Both 470 setters return `0x1f` for `level > 2` and
/// store the unshifted, unmasked level on success.
pub const fn interleave_level(level: u32) -> Result<u32, NvStatus> {
    if level > INTERLEAVE_LEVEL_MAX {
        Err(NvStatus::INVALID_ARGUMENT)
    } else {
        Ok(level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_accepts_exactly_zero_one_two() {
        assert_eq!(interleave_level(0), Ok(0));
        assert_eq!(interleave_level(1), Ok(1));
        assert_eq!(interleave_level(2), Ok(2));
        assert_eq!(INTERLEAVE_LEVEL_MAX, 2);
    }

    #[test]
    fn interleave_rejects_three_and_above_with_0x1f() {
        assert_eq!(interleave_level(3), Err(NvStatus(0x1f)));
        assert_eq!(interleave_level(4), Err(NvStatus(0x1f)));
        assert_eq!(interleave_level(u32::MAX), Err(NvStatus(0x1f)));
        assert_eq!(NvStatus::INVALID_ARGUMENT.0, 0x1f);
    }

    #[test]
    fn group_timeslice_is_unsigned_at_least_min_with_no_upper_clamp() {
        let min60 = TIMESLICE_MIN_FROM_020761;
        assert_eq!(TIMESLICE_MIN_FROM_020761, 0x3c);
        assert_eq!(group_timeslice(0, min60), Err(NvStatus(0x56)));
        assert_eq!(group_timeslice(59, min60), Err(NvStatus(0x56)));
        assert_eq!(group_timeslice(60, min60), Ok(60));
        assert_eq!(group_timeslice(0x400, min60), Ok(0x400));
        assert_eq!(group_timeslice(u64::MAX, min60), Ok(u64::MAX));
        assert_eq!(NvStatus::NOT_SUPPORTED.0, 0x56);

        let min0 = TIMESLICE_MIN_FROM_020760;
        assert_eq!(TIMESLICE_MIN_FROM_020760, 0);
        assert_eq!(group_timeslice(0, min0), Ok(0));
        assert_eq!(group_timeslice(59, min0), Ok(59));
        assert_eq!(group_timeslice(u64::MAX, min0), Ok(u64::MAX));
    }

    #[test]
    fn default_group_timeslice_is_slot_b78_value_0x400() {
        assert_eq!(DEFAULT_GROUP_TIMESLICE, 0x400);
        assert_eq!(
            group_timeslice(DEFAULT_GROUP_TIMESLICE, TIMESLICE_MIN_FROM_020760),
            Ok(0x400)
        );
        assert_eq!(
            group_timeslice(DEFAULT_GROUP_TIMESLICE, TIMESLICE_MIN_FROM_020761),
            Ok(0x400)
        );
    }
}
