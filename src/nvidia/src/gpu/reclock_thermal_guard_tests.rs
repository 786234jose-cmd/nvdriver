use super::*;

/// `NV_PMC_BOOT_0` of GM200 (Tesla M40, GTX 980 Ti, Titan X).
const GM200: u32 = 0x1200_00a1;

/// A valid `0x200f8` word for whole degrees: bit 29 set, 1/32 C in bits 16:3.
const fn word(celsius: u32) -> u32 {
    0x2000_0000 | (celsius << 8)
}

fn gate(raw: u32) -> (u32, ReclockGate) {
    let mut seen = 0;
    let decision = reclock_gate(GM200, |reg| {
        seen = reg;
        raw
    });
    (seen, decision)
}

#[test]
fn gm200_reads_its_single_die_sensor() {
    assert_eq!(gate(word(40)).0, 0x2_00f8);
}

#[test]
fn allows_up_to_the_limit_and_refuses_above() {
    assert_eq!(gate(word(25)).1, ReclockGate::Allow { celsius: 25 });
    assert_eq!(gate(word(85)).1, ReclockGate::Allow { celsius: 85 });
    assert_eq!(gate(word(86)).1, ReclockGate::TooHot { celsius: 86 });
    // M40 stock target, slowdown and shutdown.
    assert_eq!(gate(word(87)).1, ReclockGate::TooHot { celsius: 87 });
    assert_eq!(gate(word(89)).1, ReclockGate::TooHot { celsius: 89 });
    assert_eq!(gate(word(92)).1, ReclockGate::TooHot { celsius: 92 });
    // 85.97 C rounds down to 85: still allowed.
    assert_eq!(gate(word(85) | 0xf8).1, ReclockGate::Allow { celsius: 85 });
}

#[test]
fn fails_closed_without_a_reading() {
    for raw in [
        0x0000_1f08, // bits 30:29 clear: sensor invalid
        0xbadf_1100, // PRI error
        u32::MAX,    // lost bus
        word(126),   // outside 1..=125
        0x2000_0000, // 0 C
    ] {
        assert_eq!(gate(raw).1, ReclockGate::NoReading, "{raw:#x}");
        assert!(must_fall_back(GM200, |_| raw), "{raw:#x}");
    }
}

#[test]
fn fall_back_follows_the_gate() {
    assert!(!must_fall_back(GM200, |_| word(70)));
    assert!(!must_fall_back(GM200, |_| word(85)));
    assert!(must_fall_back(GM200, |_| word(86)));
}
