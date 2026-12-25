//! The RPC tables extracted from the releases (`tools/gsp_rpc_profile.py`) against what nvidia_rs has typed in by hand
//! (`gsp_rpc::{func, event}`, `gsp_rpc_codec`'s descriptors), and the decoding of every release's events by name.

use super::base::BASE;
use super::*;
use crate::gpu::{gsp_rpc, gsp_rpc_codec};
use crate::profile::v620_85_02::PROFILE as P620;

#[test]
fn base_is_580_178_04_and_every_profile_carries_its_release() {
    assert_eq!(BASE.release, "580.178.04");
    for p in crate::profile::PROFILES {
        assert_eq!(p.rpc.release, p.version);
    }
}

/// `_gpuRefreshRecoveryActionInLock` (580.178.04 `gpu.c:6976-7050`, 620.85.02 `gpu.c:7501-7610`): the reboot flags
/// first, then BUS_RESET, then DRAIN_P2P, else NONE.
#[test]
fn recovery_action_follows_the_refresh_order() {
    let f = |drain_p2p, gpu_reboot, bus_reset, os_reboot, system_reboot| {
        RecoveryFlags {
            drain_p2p,
            gpu_reboot,
            bus_reset,
            os_reboot,
            system_reboot,
        }
        .action()
    };
    assert_eq!(RecoveryFlags::default().action(), 0);
    assert_eq!(f(true, false, false, false, false), 3);
    assert_eq!(f(true, false, true, false, false), 6);
    assert_eq!(f(true, true, true, false, false), 2);
    assert_eq!(f(true, false, true, true, false), 2);
    assert_eq!(f(true, true, true, true, true), 7);
    assert_eq!(f(false, true, false, false, false), 2);
}

#[test]
fn lookups_by_name_and_number() {
    // 580.178.04 gives 0x1023 to NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE; 615.71.09 and later to TRIGGER_BUGCHECK and
    // move the NVLink one to 0x102d (rpc_global_enums.h of each release)
    assert_eq!(
        BASE.event_name(0x1023),
        Some("NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE")
    );
    assert_eq!(BASE.event("TRIGGER_BUGCHECK"), None);
    for p in crate::profile::PROFILES {
        assert_eq!(
            p.rpc.event("TRIGGER_BUGCHECK"),
            Some(0x1023),
            "{}",
            p.version
        );
        assert_eq!(
            p.rpc.event("NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE"),
            Some(0x102d),
            "{}",
            p.version
        );
    }
    assert_eq!(BASE.function("FREE"), Some(10));
    assert!(BASE.layout("rpc_rc_triggered_v17_02").is_some());
    // the newest version of a request nvidia_rs encodes (ECC_NOTIFIER_WRITE_ACK has no payload structure)
    assert!(BASE.request("rpc_set_guest_system_info").is_some());
    assert!(name_eq("RC_TRIGGERED", "RC_TRIGGERED") && !name_eq("RC_TRIGGERED", "RC_TRIGGERE"));
}

/// `gsp_rpc_codec`'s descriptors are typed in: each one not flagged `r620_addition` must carry 580.178.04's number for
/// its name, each flagged one 620.85.02's, and a flagged one must be new in the 6xx releases.
#[test]
fn codec_descriptors_match_the_extracted_numbering() {
    for d in gsp_rpc_codec::EVENT_DESCRIPTORS
        .iter()
        .filter(|d| !d.sentinel)
    {
        let (abi, what) = if d.r620_addition {
            (P620.rpc, "620.85.02")
        } else {
            (&BASE, "580.178.04")
        };
        assert_eq!(abi.event(d.name), Some(d.id), "event {} in {what}", d.name);
        if d.r620_addition && BASE.event(d.name).is_some() {
            // known in 580.178.04 under another number: renumbered, not added
            assert_ne!(BASE.event(d.name), Some(d.id), "event {}", d.name);
        }
    }
    for d in gsp_rpc_codec::RPC_DESCRIPTORS {
        if d.name.starts_with("NUM_") {
            continue;
        }
        let (abi, what) = if d.r620_addition {
            (P620.rpc, "620.85.02")
        } else {
            (&BASE, "580.178.04")
        };
        assert_eq!(
            abi.function(d.name),
            Some(d.id),
            "function {} in {what}",
            d.name
        );
    }
}

/// `gsp_rpc::event` and `gsp_rpc_codec::event` are two typed-in copies of the same numbers: they must agree.
#[test]
fn gsp_rpc_event_numbers_agree_with_the_codec() {
    use gsp_rpc::event as a;
    use gsp_rpc_codec::event as b;
    for (x, y) in [
        (a::GSP_INIT_DONE, b::GSP_INIT_DONE),
        (a::GSP_RUN_CPU_SEQUENCER, b::GSP_RUN_CPU_SEQUENCER),
        (a::POST_EVENT, b::POST_EVENT),
        (a::RC_TRIGGERED, b::RC_TRIGGERED),
        (a::MMU_FAULT_QUEUED, b::MMU_FAULT_QUEUED),
        (a::OS_ERROR_LOG, b::OS_ERROR_LOG),
        (a::UCODE_LIBOS_PRINT, b::UCODE_LIBOS_PRINT),
        (a::GSP_LOCKDOWN_NOTICE, b::GSP_LOCKDOWN_NOTICE),
        (a::GSP_POST_NOCAT_RECORD, b::GSP_POST_NOCAT_RECORD),
        (a::FECS_ERROR, b::FECS_ERROR),
        (a::RECOVERY_ACTION, b::RECOVERY_ACTION),
        (a::TRIGGER_BUGCHECK, b::TRIGGER_BUGCHECK),
        (a::BIND_BAR2, b::BIND_BAR2),
        (a::FORCED_DRIVER_SHUTDOWN, b::FORCED_DRIVER_SHUTDOWN),
        (a::PMU_HALTED, b::PMU_HALTED),
        (
            a::NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE,
            b::NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE,
        ),
    ] {
        assert_eq!(x, y);
    }
}

fn abis() -> impl Iterator<Item = &'static RpcAbi> {
    core::iter::once(&base::BASE).chain(crate::profile::PROFILES.iter().map(|p| p.rpc))
}

#[test]
fn every_release_is_ported() {
    for abi in abis() {
        assert_eq!(
            unported(abi),
            None,
            "{}: dispatched event not in HANDLED",
            abi.release
        );
        assert_eq!(
            missing_field(abi),
            None,
            "{}: decode reads a field the release lacks",
            abi.release
        );
        // every dispatched event decodes to its own handling, given a payload of its structure's size
        for d in abi.dispatch {
            let size = abi.layout(d.structure).map_or(0, |s| s.bytes as usize);
            // the largest structure is rpc_nvlink_inband_received_data_4096_v17_00 (4100 bytes)
            let zero = [0u8; 8192];
            let e = decode(abi, d.event, &zero[..size.min(zero.len())]);
            assert!(
                !matches!(e, Event::Unexpected { .. } | Event::Truncated { .. }),
                "{}: {} decodes as {:?}",
                abi.release,
                d.name,
                e
            );
        }
    }
    // every HANDLED name is dispatched by some release
    for name in HANDLED {
        let anywhere = abis().any(|a| a.dispatch.iter().any(|d| d.name == *name));
        assert!(anywhere, "{name} is dispatched by no release");
    }
}

#[test]
fn numbering_is_per_release() {
    let base = &base::BASE;
    assert_eq!(base.release, "580.178.04");
    assert_eq!(
        base.event("NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE"),
        Some(0x1023)
    );
    assert_eq!(base.event("TRIGGER_BUGCHECK"), None);
    assert_eq!(base.num_events, 0x1024);
    assert!(matches!(
        decode(base, 0x1023, &[]),
        Event::Absent(Absent {
            name: "NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE",
            ..
        })
    ));
    for p in crate::profile::PROFILES.iter() {
        let abi = p.rpc;
        assert_eq!(abi.release, p.version);
        assert_eq!(abi.event("TRIGGER_BUGCHECK"), Some(0x1023));
        assert_eq!(
            abi.event("NVLINK_ABM_FABRIC_HEALTH_MASK_UPDATE"),
            Some(0x102d)
        );
        assert_eq!(
            decode(abi, 0x1023, &0x1234u32.to_le_bytes()),
            Event::TriggerBugcheck { code: 0x1234 }
        );
        // 615.71.09+ do not dispatch the CPU sequencer or MMU_FAULT_QUEUED: "Unexpected RPC event"
        assert_eq!(
            decode(abi, 0x1002, &[]),
            Event::Unexpected {
                name: Some("GSP_RUN_CPU_SEQUENCER")
            }
        );
        assert!(matches!(decode(abi, 0x1005, &[]), Event::Unexpected { .. }));
    }
    let seq = base.layout("rpc_run_cpu_sequencer_v17_00").unwrap().bytes as usize;
    assert_eq!(
        decode(base, 0x1002, &[0u8; 64][..seq]),
        Event::RunCpuSequencer
    );
    assert_eq!(decode(base, 0x1005, &[]), Event::MmuFaultQueued);
}

/// The 580.178.04 offsets nvidia_rs read before the layouts were extracted (REA of `_kgspRpcDrainEvents`,
/// `kernel/ga10x_gsp.rs`): the extraction agrees.
#[test]
fn base_layouts_match_rea() {
    let post = base::BASE.layout("rpc_post_event_v17_00").unwrap();
    let at = |n| post.field(n).unwrap().offset;
    assert_eq!(
        (
            at("notifyIndex"),
            at("info16"),
            at("status"),
            at("bNotifyList"),
            at("eventData")
        ),
        (0x08, 0x10, 0x14, 0x1c, 0x1d)
    );
    let rc = base::BASE.layout("rpc_rc_triggered_v17_02").unwrap();
    assert_eq!(rc.field("mmuFaultAddrLo").unwrap().offset, 28);
    assert_eq!(rc.field("mmuFaultAddrHi").unwrap().offset, 32);
    assert!(rc.field("rcChannelInfoType").is_none());
}

#[test]
fn post_event_bounds_data_by_both_declared_and_received_lengths() {
    // rpc_post_event_v17_00 ends its fixed fields at byte 29, before C tail padding.
    for abi in [&BASE, P620.rpc] {
        let mut payload = [0u8; 36];
        payload[24..28].copy_from_slice(&3u32.to_le_bytes());
        payload[28..32].copy_from_slice(&[1, 9, 8, 7]);
        let event = gsp_rpc::event::POST_EVENT;
        assert!(matches!(
            decode(abi, event, &payload[..28]),
            Event::Truncated {
                need: 29,
                have: 28,
                ..
            }
        ));
        for len in [29, 31, 32, 36] {
            let Event::PostEvent(post) = decode(abi, event, &payload[..len]) else {
                panic!("expected POST_EVENT for {} at length {len}", abi.release);
            };
            assert!(post.notify_list);
            assert_eq!(post.event_data_size, 3);
            assert_eq!(post.event_data, &payload[29..len.min(32)]);
        }
    }
}

fn rc_payload(abi: &RpcAbi, set: &[(&str, u64)]) -> std::vec::Vec<u8> {
    let st = abi.layout("rpc_rc_triggered_v17_02").unwrap();
    let mut p = std::vec![0u8; st.bytes as usize];
    for (name, v) in set {
        let f = st.field(name).unwrap();
        for i in 0..f.size as usize {
            p[f.offset as usize + i] = (v >> (8 * i)) as u8;
        }
    }
    p
}

extern crate std;

#[test]
fn rc_triggered_follows_each_layout() {
    let fields: &[(&str, u64)] = &[
        ("nv2080EngineType", 1),
        ("chid", 7),
        ("exceptType", 31),
        ("scope", 1),
        ("mmuFaultAddrLo", 0x1000),
        ("mmuFaultAddrHi", 2),
    ];
    let p580 = rc_payload(&base::BASE, fields);
    let e = decode(&base::BASE, 0x1004, &p580);
    let Event::RcTriggered(rc) = e else {
        panic!("{e:?}")
    };
    assert_eq!(
        (rc.chid, rc.except_type, rc.mmu_fault_addr),
        (7, 31, 0x2_0000_1000)
    );
    assert_eq!(
        (rc.channel_info_type, rc.hang_debug_dump_staged),
        (None, None)
    );
    for p in crate::profile::PROFILES.iter() {
        let mut f = fields.to_vec();
        f.push(("rcChannelInfoType", 1));
        f.push(("instblkAddrLo", 0x5000));
        f.push(("instblkAddrHi", 1));
        let payload = rc_payload(p.rpc, &f);
        let e = decode(p.rpc, 0x1004, &payload);
        let Event::RcTriggered(rc) = e else {
            panic!("{e:?}")
        };
        assert_eq!((rc.chid, rc.except_type), (7, 31), "{}", p.version);
        assert_eq!(rc.channel_info_type, Some(1));
        assert_eq!(rc.instblk_addr, Some(0x1_0000_5000));
        assert_eq!(
            rc.hang_debug_dump_staged.is_some(),
            p.rpc
                .layout("rpc_rc_triggered_v17_02")
                .unwrap()
                .field("bHangDebugDumpStaged")
                .is_some()
        );
    }
    // shorter than the structure: dropped, not read past its end
    assert!(matches!(
        decode(&base::BASE, 0x1004, &[0u8; 8]),
        Event::Truncated { .. }
    ));
}

/// A PF record shorter than the structure but holding the fields its handler selects by is decoded: the Xid fields
/// (up to `mmuFaultAddrHi`, byte 36) and, in a layout that has it, the channel info (up to `instblkAperture`, byte 60
/// from 615.71.09). The staged-dump flag (from 620.85.02) and the journal size behind it may be missing and read as
/// absent, also when only part of one is held. Shorter than that it is dropped, so a 615 record never reaches the
/// handler of a release without channel info. A short VF record is dropped whatever it holds.
#[test]
fn rc_triggered_needs_its_xid_and_channel_info_fields() {
    let fields: &[(&str, u64)] = &[
        ("chid", 7),
        ("exceptType", 31),
        ("mmuFaultAddrLo", 0x1000),
        ("mmuFaultAddrHi", 2),
        ("rcJournalBufferSize", 9),
    ];
    let abis = core::iter::once(&base::BASE).chain(crate::profile::PROFILES.iter().map(|p| p.rpc));
    for abi in abis {
        let st = abi.layout("rpc_rc_triggered_v17_02").unwrap();
        let mut f = fields.to_vec();
        if st.field("bHangDebugDumpStaged").is_some() {
            f.push(("bHangDebugDumpStaged", 1));
        }
        let full = rc_payload(abi, &f);
        let journal = st.field("rcJournalBufferSize").unwrap();
        let need = st
            .field("instblkAperture")
            .map_or(36, |f| f.offset + f.size) as usize;
        let short = decode(abi, 0x1004, &full[..need - 1]);
        assert!(
            matches!(short, Event::Truncated { .. }),
            "{}: {short:?}",
            abi.release
        );
        let staged = st.field("bHangDebugDumpStaged");
        let holds = |name: &str, len: usize| {
            st.field(name)
                .is_some_and(|f| (f.offset + f.size) as usize <= len)
        };
        let journal_end = (journal.offset + journal.size) as usize;
        for len in (need..=journal_end).chain([st.bytes as usize]) {
            let e = decode(abi, 0x1004, &full[..len]);
            let Event::RcTriggered(rc) = e else {
                panic!("{} at {len}: {e:?}", abi.release)
            };
            let at = |what: &str| std::format!("{} at {len}: {what}", abi.release);
            assert_eq!(
                (rc.chid, rc.except_type, rc.mmu_fault_addr),
                (7, 31, 0x2_0000_1000),
                "{}",
                at("xid")
            );
            assert_eq!(
                rc.journal_bytes,
                if holds("rcJournalBufferSize", len) {
                    9
                } else {
                    0
                },
                "{}",
                at("journal")
            );
            assert_eq!(
                rc.hang_debug_dump_staged,
                staged
                    .filter(|_| holds("bHangDebugDumpStaged", len))
                    .map(|_| true),
                "{}",
                at("staged")
            );
            assert_eq!(
                rc.channel_info_type.is_some(),
                st.field("rcChannelInfoType").is_some(),
                "{}",
                at("info")
            );
            assert_eq!(
                rc.instblk_aperture.is_some(),
                st.field("instblkAperture").is_some(),
                "{}",
                at("aperture")
            );
        }
        // a VF record must hold the whole fixed part
        let mut vf = f.clone();
        vf.push(("gfid", 3));
        let vf = rc_payload(abi, &vf);
        let fixed = st.field("rcJournalBuffer").map_or(st.bytes, |f| f.offset) as usize;
        assert!(
            matches!(
                decode(abi, 0x1004, &vf[..fixed - 1]),
                Event::Truncated { .. }
            ),
            "{} VF",
            abi.release
        );
        assert!(
            matches!(decode(abi, 0x1004, &vf[..fixed]), Event::RcTriggered(_)),
            "{} VF full",
            abi.release
        );
    }
    // 580.178.04: 36 to 47 bytes (no journal size) decode
    let p580 = rc_payload(&base::BASE, fields);
    for len in 36..48 {
        assert!(
            matches!(
                decode(&base::BASE, 0x1004, &p580[..len]),
                Event::RcTriggered(_)
            ),
            "580 at {len}"
        );
    }
}

/// A future release that renumbers events, moves fields and dispatches a new event: decoding follows its tables,
/// and the new event is reported as not ported (`tools/driver_profile.py` reports the same from `rpc.json`).
#[test]
fn synthetic_future_release() {
    static FIELDS: [Field; 2] = [
        Field {
            name: "pad",
            offset: 0,
            size: 4,
            count: 1,
        },
        Field {
            name: "bugCode",
            offset: 4,
            size: 4,
            count: 1,
        },
    ];
    static FUTURE: RpcAbi = RpcAbi {
        release: "999.1.1",
        num_functions: 300,
        num_events: 0x1100,
        functions: &[("GSP_RM_CONTROL", 76)],
        events: &[("TRIGGER_BUGCHECK", 0x1077), ("SOMETHING_NEW", 0x1078)],
        dispatch: &[
            Dispatch {
                event: 0x1077,
                name: "TRIGGER_BUGCHECK",
                handler: "_kgspRpcGspTriggerBugcheck",
                structure: "rpc_trigger_bugcheck_v99_00",
            },
            Dispatch {
                event: 0x1078,
                name: "SOMETHING_NEW",
                handler: "_kgspRpcSomethingNew",
                structure: "",
            },
        ],
        bootup_unlocked: &[],
        bugcodes: &["Unknown Error"],
        recovery_types: &[("REFRESH", 0), ("GPU_BUS_RESET", 1)],
        boot: Boot {
            guest_system_info: false,
            vgx_version: (0, 0),
            trace_records: 0,
            trace_record_bytes: 0,
        },
        layouts: &[Struct {
            name: "rpc_trigger_bugcheck_v99_00",
            bytes: 8,
            fields: &FIELDS,
        }],
    };
    assert_eq!(
        decode(&FUTURE, 0x1077, &[0, 0, 0, 0, 5, 0, 0, 0]),
        Event::TriggerBugcheck { code: 5 }
    );
    assert_eq!(unported(&FUTURE), Some("SOMETHING_NEW"));
    assert_eq!(missing_field(&FUTURE), None);
    assert_eq!(
        decode(&FUTURE, 0x1078, &[]),
        Event::Unexpected {
            name: Some("SOMETHING_NEW")
        }
    );
    assert_eq!(
        decode(&FUTURE, 0x1023, &[]),
        Event::Unexpected { name: None }
    );
}

#[test]
fn recovery_types_by_name() {
    // 580.178.04 and 615.71.09+ number the same request differently
    let base = &base::BASE;
    assert_eq!(base.recovery_type(2), Some("SYS_REBOOT"));
    assert_eq!(base.recovery_type(3), Some("GPU_REBOOT"));
    assert_eq!(base.recovery_type(4), None);
    for abi in abis() {
        assert_eq!(abi.recovery_type(0), Some("REFRESH"), "{}", abi.release);
        for (name, value) in abi.recovery_types {
            assert!(
                RECOVERY_TYPES.contains(name),
                "{}: {name} = {value}",
                abi.release
            );
            assert_eq!(abi.recovery_type(*value), Some(*name));
        }
        if abi.release != "580.178.04" {
            assert_eq!(
                abi.recovery_type(2),
                Some("SYS_OS_REBOOT"),
                "{}",
                abi.release
            );
            assert_eq!(
                abi.recovery_type(4),
                Some("GPU_BUS_RESET"),
                "{}",
                abi.release
            );
        }
    }
    // a release with a member the handler does not know is not ported
    static NEW: RpcAbi = RpcAbi {
        release: "999.2.0",
        num_functions: 0,
        num_events: 0x1000,
        functions: &[],
        events: &[],
        dispatch: &[],
        bootup_unlocked: &[],
        bugcodes: &[],
        recovery_types: &[("REFRESH", 0), ("GPU_REPLACE", 1)],
        boot: Boot {
            guest_system_info: false,
            vgx_version: (0, 0),
            trace_records: 0,
            trace_record_bytes: 0,
        },
        layouts: &[],
    };
    assert_eq!(unported(&NEW), Some("GPU_REPLACE"));
}

#[test]
fn bugcodes_per_release() {
    for abi in abis() {
        assert_eq!(abi.bugcode(0), "Unknown Error", "{}", abi.release);
        assert_eq!(abi.bugcode(1), "Nv Internal Testing");
        assert_eq!(abi.bugcode(0xffff), "Unknown Error");
    }
}

#[test]
fn active_follows_the_profile() {
    crate::profile::set_thread_override(Some(None));
    assert_eq!(active().release, "580.178.04");
    for p in crate::profile::PROFILES.iter() {
        crate::profile::set_thread_override(Some(Some(*p)));
        assert_eq!(active().release, p.version);
    }
    crate::profile::set_thread_override(None);
}

#[test]
fn a_field_of_another_shape_is_reported() {
    macro_rules! post_event {
        ($h_event_count:expr) => {
            [
                Field {
                    name: "hClient",
                    offset: 0,
                    size: 4,
                    count: 1,
                },
                Field {
                    name: "hEvent",
                    offset: 4,
                    size: 4,
                    count: $h_event_count,
                },
                Field {
                    name: "notifyIndex",
                    offset: 12,
                    size: 4,
                    count: 1,
                },
                Field {
                    name: "data",
                    offset: 16,
                    size: 4,
                    count: 1,
                },
                Field {
                    name: "info16",
                    offset: 20,
                    size: 2,
                    count: 1,
                },
                Field {
                    name: "status",
                    offset: 24,
                    size: 4,
                    count: 1,
                },
                Field {
                    name: "eventDataSize",
                    offset: 28,
                    size: 4,
                    count: 1,
                },
                Field {
                    name: "bNotifyList",
                    offset: 32,
                    size: 1,
                    count: 1,
                },
                Field {
                    name: "eventData",
                    offset: 33,
                    size: 1,
                    count: 0,
                },
            ]
        };
    }
    macro_rules! abi {
        ($fields:expr) => {
            RpcAbi {
                release: "999.2.2",
                num_functions: 300,
                num_events: 0x1100,
                functions: &[("GSP_RM_CONTROL", 76)],
                events: &[("POST_EVENT", 0x1003)],
                dispatch: &[Dispatch {
                    event: 0x1003,
                    name: "POST_EVENT",
                    handler: "_kgspRpcPostEvent",
                    structure: "rpc_post_event_v99_00",
                }],
                bootup_unlocked: &[],
                bugcodes: &["Unknown Error"],
                recovery_types: &[("REFRESH", 0)],
                boot: Boot {
                    guest_system_info: false,
                    vgx_version: (0, 0),
                    trace_records: 0,
                    trace_record_bytes: 0,
                },
                layouts: &[Struct {
                    name: "rpc_post_event_v99_00",
                    bytes: 40,
                    fields: $fields,
                }],
            }
        };
    }
    static ONE: [Field; 9] = post_event!(1);
    static TWO: [Field; 9] = post_event!(2);
    static SCALAR: RpcAbi = abi!(&ONE);
    static ARRAY: RpcAbi = abi!(&TWO);
    assert_eq!(missing_field(&SCALAR), None);
    assert_eq!(missing_field(&ARRAY), Some(("POST_EVENT", "hEvent")));
}
