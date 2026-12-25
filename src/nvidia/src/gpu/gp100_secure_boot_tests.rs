// SPDX-License-Identifier: MIT
extern crate std;
use super::{
    card::{
        with_images, with_start, with_start_after, Card, FB_MMU_BUFFER_SIZE, FB_MMU_CTRL,
        FB_MMU_READ, FB_MMU_WRITE, MMU_COPY, PMC, PMC_BITS, PMU,
    },
    *,
};
use crate::gpu::legacy_hal::pre_gsp_boot::NV_PMC_ENABLE_PMU_BIT;
use std::vec::Vec;

const DEVICE_TABLE: u32 = 0x2_2700;
const LOST: Error = Error::Register(crate::gpu::stage::GPU_IS_LOST);

#[test]
fn start_protects_the_region_and_stop_releases_it() {
    let mut card = Card::new();
    let init = |card: &mut Card| Ok(card.write32(0x40_0500, 0x1_0001)?);
    with_start_after(&mut card, init, |card, session, unload, result| {
        assert_eq!(result, Ok(()));
        assert!(card.protected());
        assert_eq!(card.regions[..2], [0x3fe_1000, 0x3fe_1e00]);
        assert_eq!(card.get(PMC_ENABLE), PMC_BITS);
        assert_eq!(card.get(FB_MMU_CTRL), 0x0100_9863);
        for set in [0, MMU_COPY] {
            assert_eq!(card.get(FB_MMU_BUFFER_SIZE + set), 0x0004_0011);
            assert_eq!(card.get(FB_MMU_WRITE + set), 0x03fe_2200);
            assert_eq!(card.get(FB_MMU_READ + set), 0x03fe_2400);
        }

        // GR leaves reset before its setup, and the ACR follows the setup.
        let order = [
            (PMC_ENABLE, PMC & !0x1100),
            (PMC_ENABLE, u32::MAX),
            (FB_MMU_READ, 0x03fe_2400),
            (FB_MMU_CTRL + MMU_COPY, 0x0100_9863),
            (FB_MMU_READ + MMU_COPY, 0x03fe_2400),
            (0x40_0500, 0x1_0001),
            (PMU + 0x100, 2),
        ]
        .map(|write| card.position(write));
        assert!(order.is_sorted(), "{order:?}");
        let stages = [11, 0, 1, 2, 3, 5, 8, 9];
        assert_eq!(card.note_values(note::STAGE), stages);
        let steps: Vec<u32> = (1..=5).collect();
        assert_eq!(card.note_values(note::LOAD_STAGE), steps);
        assert_eq!(card.note_values(note::FAILED_STAGE), []);

        card.writes.clear();
        assert_eq!(stop(card, session, Some(unload)), Ok(()));
        card.assert_restored();
        // GR and PFIFO go off first, and they stay off until the unload image is done.
        let enables = card.writes.iter().filter(|write| write.0 == PMC_ENABLE);
        let enables: Vec<u32> = enables.map(|write| write.1).collect();
        let (last, others) = enables.split_last().unwrap();
        assert_eq!(*last, PMC);
        assert!(others.len() > 4 && others.iter().all(|value| value & 0x1100 == 0));
        assert_eq!(card.writes.last(), Some(&(PMC_ENABLE, PMC)));
        assert_eq!(card.note_values(note::UNLOAD_RESULT), [0]);
        assert_eq!(card.note_values(note::STOP_FAILURES), [0]);
        assert_eq!(card.note_values(note::WPR_BEFORE_AFTER + 2), [0xf_ffff]);

        card.writes.clear();
        assert_eq!(stop(card, session, Some(unload)), Ok(()));
        assert_eq!(card.writes, []);
    });
}

#[test]
fn a_failed_step_is_named_and_rolled_back() {
    let check = |change: &dyn Fn(&mut Card), error: Error, stage: Stage| {
        let mut card = Card::new();
        change(&mut card);
        with_start(&mut card, |card, session, unload, result| {
            assert_eq!(result, Err(error));
            card.assert_restored();
            assert_eq!(card.note_values(note::FAILED_STAGE), [stage as u32]);
            let errno = error.errno() as u32;
            assert_eq!(card.note_values(note::FAILED_ERROR), [errno]);
            // Only the refused reset of GR is in the way of the rollback too.
            let unfinished = error == LOST && stage == Stage::Reset;
            assert_eq!(session.needs_stop(), unfinished);
            if unfinished {
                card.refused = None;
                assert_eq!(stop(card, session, Some(unload)), Ok(()));
                card.assert_restored();
            }
            card.writes.clear();
            assert_eq!(stop(card, session, Some(unload)), Ok(()));
            assert_eq!(card.writes, []);
        });
    };
    let refuse = |register, value| move |card: &mut Card| card.refused = Some((register, value));
    check(
        &|card| card.stuck = Some(0x3_fe00_0100),
        Error::Memory,
        Stage::Memory,
    );
    check(
        &|card| card.set(PMU + 0x108, 0),
        Error::Firmware,
        Stage::PmuProof,
    );
    check(&refuse(PMC_ENABLE, PMC & !0x1100), LOST, Stage::Reset);
    check(&refuse(PMC_ENABLE, u32::MAX), LOST, Stage::Enable);
    for register in [FB_MMU_READ, FB_MMU_READ + MMU_COPY] {
        check(&refuse(register, 0x03fe_2400), LOST, Stage::MmuBuffers);
    }
    check(
        &|card| card.load_mailbox = 0x10,
        Error::Refused,
        Stage::AcrLoad,
    );
    check(&|card| card.load_mailbox = 7, Error::Acr(7), Stage::AcrLoad);
    check(
        &|card| card.load_hangs = true,
        Error::Timeout,
        Stage::AcrLoad,
    );
    check(
        &|card| card.limit_error = 0x100,
        Error::Fault,
        Stage::AcrLoad,
    );
    // Fault words in which the bits that are looked at are as wanted: the PMU is off, its memory is
    // scrubbed, it has 64 KiB of instruction memory, the MMU kept what was written.
    let fault = 0xbadf_1100;
    let pmu_off = (PMC_ENABLE, PMC & !NV_PMC_ENABLE_PMU_BIT);
    let answer = |after, bad| move |card: &mut Card| card.bad_after = Some((after, bad));
    let off = answer(pmu_off, (PMC_ENABLE, fault, 1));
    check(&off, Error::Fault, Stage::PmuProof);
    let scrubbed = answer(pmu_off, (PMU + 0x10c, fault, 1000));
    check(&scrubbed, Error::Timeout, Stage::PmuProof);
    let memory = answer(pmu_off, (PMU + 0x108, fault, 1));
    check(&memory, Error::Fault, Stage::PmuProof);
    let size = (FB_MMU_BUFFER_SIZE, 0x0004_0011);
    for register in [FB_MMU_CTRL, FB_MMU_CTRL + MMU_COPY] {
        let kept = answer(size, (register, 0xbadf_1800, 1));
        check(&kept, Error::Fault, Stage::MmuBuffers);
    }
    // The table names no graphics engine: found before anything is written.
    let mut card = Card::new();
    card.set(DEVICE_TABLE + 20, 7);
    with_start(&mut card, |card, _, _, result| {
        assert_eq!(result, Err(Error::Absent));
        card.assert_left_alone();
    });

    let mut card = Card::new();
    let fail = |_: &mut Card| Err(Error::Timeout);
    with_start_after(&mut card, fail, |card, session, _, result| {
        assert_eq!(result, Err(Error::Timeout));
        card.assert_restored();
        assert_eq!(card.note_values(note::FAILED_STAGE), [8]);
        // The ACR never ran, so nothing is unloaded.
        assert_eq!(card.note_values(note::ACR_MAILBOX), []);
        assert!(!session.still_protected());
    });
}

#[test]
fn a_card_that_is_protected_or_in_use_is_left_alone() {
    let init = |_: &mut Card| unreachable!();
    for regions in [[0x100, 0x100, 0, 0], [0, 0, 0x3fe_0000, 0x3fe_0200]] {
        let mut card = Card::new();
        card.regions = regions;
        with_start_after(&mut card, init, |card, session, unload, result| {
            assert_eq!(result, Err(Error::Protected));
            assert!(session.still_protected());
            assert_eq!(stop(card, session, Some(unload)), Err(Error::Protected));
            card.assert_left_alone();
        });
    }
    // Bounds that do not read may be those of a protected region.
    let mut card = Card::new();
    card.bad_reads = Some((WPR_INFO, 0xbadf_1100, usize::MAX));
    with_start_after(&mut card, init, |card, session, unload, result| {
        assert_eq!(result, Err(Error::Fault));
        assert!(session.still_protected());
        assert_eq!(stop(card, session, Some(unload)), Err(Error::Protected));
        card.assert_left_alone();
    });
    let mut card = Card::new();
    card.set(0x2284, 1);
    with_start_after(&mut card, init, |card, session, unload, result| {
        assert_eq!(result, Err(Error::Busy));
        assert!(!session.still_protected());
        assert_eq!(stop(card, session, Some(unload)), Ok(()));
        card.assert_left_alone();
        assert_eq!(card.note_values(note::FAILED_STAGE), [11]);
    });
}

#[test]
fn a_failed_unload_is_tried_once_more() {
    const FAILED: u32 = -5i32 as u32;
    let check = |change: &dyn Fn(&mut Card), result: Result<(), Error>, tries: &[u32]| {
        let mut card = Card::new();
        change(&mut card);
        with_start(&mut card, |card, session, unload, started| {
            assert!(started.is_ok());
            assert!(!session.still_protected());
            assert_eq!(stop(card, session, Some(unload)), result);
            assert_eq!(card.note_values(note::UNLOAD_RESULT), tries);
            assert_eq!(card.protected(), result.is_err());
            assert_eq!(session.still_protected(), result.is_err());
            // Everything else is put back in any case.
            card.assert_registers_restored();
            let bits = match (result, tries) {
                (Ok(()), _) => 0,
                (_, [.., 0]) => 1 << 3,
                _ => 1 << 2 | 1 << 3,
            };
            assert_eq!(card.note_values(note::STOP_FAILURES), [bits]);

            // Another call tries again as long as the region is protected.
            if card.unload_does_nothing {
                assert_eq!(stop(card, session, Some(unload)), result);
                card.unload_does_nothing = false;
            }
            assert_eq!(stop(card, session, Some(unload)), Ok(()));
            assert!(!session.still_protected());
            card.assert_restored();
            card.writes.clear();
            assert_eq!(stop(card, session, Some(unload)), Ok(()));
            assert_eq!(card.writes, []);
        });
    };
    let unload = |mailboxes: &[u32]| {
        let mailboxes = mailboxes.to_vec();
        move |card: &mut Card| card.unload_mailboxes = mailboxes.clone()
    };
    check(&unload(&[9]), Ok(()), &[FAILED, 0]);
    let twice = &[FAILED, FAILED];
    check(&unload(&[9, 7]), Err(Error::Acr(7)), twice);
    check(
        &|card| card.unload_does_nothing = true,
        Err(Error::Protected),
        &[0, 0],
    );
    check(&unload(&[0x10]), Err(Error::Refused), &[FAILED]);
}

#[test]
fn a_failed_reset_after_the_unload_does_not_run_the_image_again() {
    const FAILED: u32 = -5i32 as u32;
    let cases = [
        (0x10, Err(Error::Refused), 1 << 2 | 1 << 3),
        // The region is free, so only the reset is left to repeat.
        (0, Ok(()), 0),
    ];
    for (mailbox, result, failures) in cases {
        let mut card = Card::new();
        with_start(&mut card, |card, session, unload, started| {
            assert!(started.is_ok());
            card.unload_mailboxes = [mailbox].to_vec();
            // The image has halted and its interrupt is cleared: the next reset fails once.
            card.bad_after = Some(((PMU + 0x004, 0x10), (PMC_ENABLE, 0xbadf_1100, 1)));
            assert_eq!(stop(card, session, Some(unload)), result);
            assert_eq!(card.note_values(note::ACR_MAILBOX), [0, mailbox]);
            assert_eq!(card.note_values(note::UNLOAD_RESULT), [FAILED]);
            assert_eq!(card.note_values(note::UNLOAD_RESET), [FAILED]);
            assert_eq!(card.note_values(note::STOP_FAILURES), [failures]);
            assert_eq!(session.needs_stop(), result.is_err());

            assert_eq!(stop(card, session, Some(unload)), Ok(()));
            card.assert_restored();
        });
    }
}

#[test]
fn an_error_on_the_way_back_does_not_hide_the_first_one() {
    let fault = 0xbadf_1100;
    // A bound does not read, and the index cannot be put back.
    let mut card = Card::new();
    card.bad_after = Some(((WPR_INFO, 2), (WPR_INFO, fault, 1)));
    card.refused = Some((WPR_INFO, 0));
    assert_eq!(regions(&mut card), Err(Error::Fault));

    let check = |change: &dyn Fn(&mut Card), error: Error| {
        let mut card = Card::new();
        change(&mut card);
        with_start(&mut card, |_, _, _, result| {
            assert_eq!(result.err(), Some(error));
        });
    };
    // There is no room for the bootloader, and the reset after that fails.
    check(
        &|card| {
            card.set(PMU + 0x108, 0);
            card.bad_after = Some(((PMU + 0x058, 2), (PMC_ENABLE, fault, 1)));
        },
        Error::Firmware,
    );
    // The board refuses the image, and the interrupt of its halt cannot be cleared.
    check(
        &|card| {
            card.load_mailbox = 0x10;
            card.refused = Some((PMU + 0x004, 0x10));
        },
        Error::Refused,
    );

    // An MMU register does not read, and one of the copies cannot be written.
    let mut card = Card::new();
    with_start(&mut card, |card, session, unload, started| {
        assert!(started.is_ok());
        let size = (FB_MMU_BUFFER_SIZE, 0x0002_0011);
        card.bad_after = Some((size, (FB_MMU_READ, fault, 1)));
        card.refused = Some((FB_MMU_READ + MMU_COPY, 0x0123_a500));
        assert_eq!(stop(card, session, Some(unload)), Err(Error::Fault));
        assert_eq!(card.note_values(note::STOP_FAILURES), [1 << 1]);
    });
}

#[test]
fn a_register_that_does_not_answer_is_named_by_the_stop() {
    let engines = (PMC_ENABLE, PMC_BITS & !0x1100);
    // The other MMU registers go back all the same.
    let buffers = (FB_MMU_BUFFER_SIZE, 0x0002_0011);
    for (after, register, failures) in [(engines, PMC_ENABLE, 1), (buffers, FB_MMU_READ, 2)] {
        let mut card = Card::new();
        with_start(&mut card, |card, session, unload, started| {
            assert!(started.is_ok());
            card.bad_after = Some((after, (register, 0xbad0_0200, 1)));
            assert_eq!(stop(card, session, Some(unload)), Err(Error::Fault));
            assert_eq!(card.note_values(note::STOP_FAILURES), [failures]);
            card.assert_restored();
        });
    }
}

#[test]
fn a_restore_that_failed_is_left_for_the_next_stop() {
    // The first read before the MMU's registers are written, and the last write of all.
    let unread = |card: &mut Card| card.bad_reads = Some((FB_MMU_CTRL, 0xbad0_0200, 1));
    let refused = |card: &mut Card| card.refused = Some((PMC_ENABLE, PMC));
    let cases: [(&dyn Fn(&mut Card), Error, u32); 2] =
        [(&unread, Error::Fault, 1 << 1), (&refused, LOST, 1 << 4)];
    for (change, error, failures) in cases {
        let mut card = Card::new();
        let card = &mut card;
        with_images(|layout, images| {
            let mut session = Session::default();
            let session = &mut session;
            let init = |_: &mut Card| Ok(());
            assert_eq!(start(card, session, layout, images, init), Ok(()));
            assert!(session.needs_stop());
            change(card);
            assert_eq!(stop(card, session, Some(images.unload)), Err(error));
            assert_eq!(card.note_values(note::STOP_FAILURES), [failures]);
            assert!(!card.protected() && !session.still_protected());

            // A start now would save the wrong values.
            assert!(session.needs_stop());
            card.writes.clear();
            let result = start(card, session, layout, images, init);
            assert_eq!(result, Err(Error::Busy));
            assert_eq!(card.writes, []);

            card.refused = None;
            assert_eq!(stop(card, session, Some(images.unload)), Ok(()));
            card.assert_restored();
            assert!(!session.needs_stop());
            // The region was free, so the unload image did not run again.
            assert_eq!(card.note_values(note::UNLOAD_RESULT), [0]);
            assert_eq!(start(card, session, layout, images, init), Ok(()));
        });
    }
}

#[test]
fn an_index_that_does_not_read_is_not_written() {
    // The check of the regions fails first, then the notes read the index once more.
    for (times, bounds) in [(1, 1), (2, 0)] {
        let mut card = Card::new();
        card.set(WPR_INFO, 5);
        card.bad_reads = Some((WPR_INFO, 0xbadf_1100, times));
        with_start(&mut card, |card, _, _, result| {
            assert_eq!(result, Err(Error::Fault));
            assert_eq!(card.get(WPR_INFO), 5);
            card.assert_left_alone();
            for (code, notes) in [(3, 1), (4, bounds), (5, bounds), (6, 1), (13, 1)] {
                assert_eq!(card.note_values(note::READOUTS + code).len(), notes);
            }
            assert_eq!(card.writes.is_empty(), bounds == 0);
        });
    }
}

#[test]
fn a_pmu_that_was_off_is_off_after_a_failed_start() {
    let off = PMC & !NV_PMC_ENABLE_PMU_BIT;
    let mut card = Card::new();
    card.set(PMC_ENABLE, off);
    // No room for the bootloader: the start ends before GR and PFIFO are cycled.
    card.set(PMU + 0x108, 0);
    with_start(&mut card, |card, session, _, result| {
        assert_eq!(result, Err(Error::Firmware));
        assert_eq!(card.note_values(note::STOP_FAILURES), [0]);
        assert_eq!(card.get(PMC_ENABLE), off);
        assert!(!session.needs_stop());
    });
}

#[test]
fn without_an_unload_image_the_rest_is_put_back() {
    let mut card = Card::new();
    with_start(&mut card, |card, session, unload, started| {
        assert!(started.is_ok());
        assert_eq!(stop(card, session, None), Err(Error::Firmware));
        assert!(!card.pmu_live);
        assert!(card.protected() && session.still_protected());
        // Only the load ran.
        assert_eq!(card.note_values(note::ACR_MAILBOX), [0]);
        let bits = 1 << 2 | 1 << 3;
        assert_eq!(card.note_values(note::STOP_FAILURES), [bits]);
        card.assert_registers_restored();

        assert_eq!(stop(card, session, Some(unload)), Ok(()));
        assert!(!session.still_protected());
        card.assert_restored();
    });
}

#[test]
fn a_pmu_that_hides_its_registers_is_reset_all_the_same() {
    let mut card = Card::new();
    card.pmu_hides = true;
    card.load_hangs = true;
    with_start(&mut card, |card, session, _, started| {
        // The rollback of the failed start.
        assert_eq!(started, Err(Error::Timeout));
        card.assert_restored();
        assert!(!session.still_protected());
        assert_eq!(card.note_values(note::UNLOAD_RESULT), [0]);
        assert_eq!(card.note_values(note::STOP_FAILURES), [0]);
    });
}

#[test]
fn a_pmu_that_stays_on_was_not_reset() {
    let mut card = Card::new();
    card.pmu_stays_on = true;
    let init = |_: &mut Card| unreachable!();
    with_start_after(&mut card, init, |card, _, _, result| {
        assert_eq!(result, Err(Error::Fault));
        let stage = Stage::PmuProof as u32;
        assert_eq!(card.note_values(note::FAILED_STAGE), [stage]);
        assert!(!card.protected());
    });
}

#[test]
fn a_failed_start_says_when_the_region_stays_protected() {
    for (mailboxes, protected) in [(&[9][..], false), (&[9, 9], true)] {
        let mut card = Card::new();
        // The load protects a region that is not the one asked for.
        card.limit_error = 0x100;
        card.unload_mailboxes = mailboxes.to_vec();
        with_start(&mut card, |card, session, unload, result| {
            assert_eq!(result, Err(Error::Fault));
            assert_eq!(card.protected(), protected);
            assert_eq!(session.still_protected(), protected);
            assert_eq!(stop(card, session, Some(unload)), Ok(()));
            card.assert_restored();
        });
    }
}

#[test]
fn the_debug_fuse_needs_a_running_pmu() {
    for (fuse, expected) in [
        (0x0010_0000, Ok(true)),
        (0x0000_0001, Ok(false)),
        (0xbadf_1100, Err(Error::Fault)),
    ] {
        let mut card = Card::new();
        card.set(PMU + 0xc08, fuse);
        assert_eq!(pmu::debug_mode(&mut card), expected);
        assert!(card.writes.is_empty());
    }
    let mut card = Card::new();
    card.set(PMC_ENABLE, PMC & !NV_PMC_ENABLE_PMU_BIT);
    assert_eq!(pmu::debug_mode(&mut card), Err(Error::Absent));
}
