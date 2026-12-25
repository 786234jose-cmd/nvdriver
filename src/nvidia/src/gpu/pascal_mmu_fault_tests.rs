extern crate std;
use super::*;
use std::{format, string::String};

fn line(va: u64, info: Option<u32>) -> String {
    let mut out = [0u8; TEXT_BYTES];
    let len = text(&mut out, va, info);
    String::from_utf8(out[..len].to_vec()).unwrap()
}

/// The three lines that NVIDIA's driver logged on a Tesla P100 for a write, a read and an atomic at an
/// unmapped address.
#[test]
fn an_unmapped_address_reads_as_in_nvidias_log() {
    for (info, access) in [
        (0x0001_0100, "WRITE"),
        (0x0000_0100, "READ"),
        (0x0002_0100, "ATOMIC"),
    ] {
        assert_eq!(
            line(0xde_adbe_0000, Some(info)),
            format!(
                "MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. \
                 Fault is of type FAULT_PDE ACCESS_TYPE_{access}"
            )
        );
    }
}

/// Numbers and names of `dev_fault.h` for GP100, on both sides of every gap in them.
#[test]
fn clients_have_the_names_of_the_gp100_header() {
    for (client, name) in [
        (0x00, "L1_0"),
        (0x05, "PE_1"),
        (0x0b, "PE_3"),
        (0x0c, "RAST"),
        (0x0d, "GCC"),
        (0x0e, "GPCCS"),
        (0x0f, "PROP_0"),
        (0x12, "PROP_3"),
        (0x13, "GPM"),
        (0x14, "L1_4"),
        (0x15, "T1_4"),
        (0x2b, "PE_11"),
        (0x2c, "0x2c"),
        (0x30, "TPCCS_0"),
        (0x3b, "TPCCS_11"),
        (0x3c, "0x3c"),
    ] {
        let text = line(0, Some(5 << 24 | client << 8));
        assert!(
            text.contains(&format!(" GPC5 GPCCLIENT_{name} faulted")),
            "{text}"
        );
    }
    for (client, name) in [
        (0x00, "VIP"),
        (0x01, "CE0"),
        (0x04, "FE"),
        (0x06, "HOST"),
        (0x0c, "0x0c"),
        (0x0d, "NVENC1"),
        (0x12, "PMU"),
        (0x18, "CE2"),
        (0x1d, "SKED"),
        (0x1f, "DONT_CARE"),
        (0x20, "HSCE0"),
        (0x29, "HSCE9"),
        (0x2a, "HSHUB"),
        (0x2b, "PTP_X0"),
        (0x33, "NVENC2"),
        (0x35, "VPR_SCRUBBER1"),
        (0x36, "0x36"),
    ] {
        let text = line(0, Some(1 << 20 | client << 8));
        assert!(
            text.starts_with(&format!("MMU Fault: HUBCLIENT_{name} faulted")),
            "{text}"
        );
    }
}

#[test]
fn types_that_the_header_does_not_name_are_not_guessed() {
    for (info, words) in [
        (2, "FAULT_PTE ACCESS_TYPE_READ"),
        (6 | 1 << 16, "FAULT_RO_VIOLATION ACCESS_TYPE_WRITE"),
        (7, "UNRECOGNIZED_FAULT ACCESS_TYPE_READ"),
        (0x1f | 3 << 16, "UNRECOGNIZED_FAULT ACCESS_TYPE_PREFETCH"),
        (
            0xf | 4 << 16,
            "FAULT_INFO_TYPE_ATOMIC_VIOLATION ACCESS_TYPE_4",
        ),
    ] {
        let text = line(0, Some(info));
        assert!(
            text.ends_with(&format!(". Fault is of type {words}")),
            "{text}"
        );
    }
}

#[test]
fn without_an_info_word_only_the_address_is_said() {
    assert_eq!(line(0x1000, None), "MMU Fault: faulted @ 0x0_00001000");
}

/// Every client and type with the widest address leaves room for the terminating zero of the C caller.
#[test]
fn the_longest_text_fits() {
    for client in 0..0x100u32 {
        for kind in 0..0x20 {
            let info = 0x1f00_0000 | (client >> 7) << 20 | 3 << 16 | (client & 0x7f) << 8 | kind;
            assert!(line(u64::MAX, Some(info)).len() < TEXT_BYTES);
        }
    }
}
