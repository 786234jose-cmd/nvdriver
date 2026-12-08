use super::*;
use crate::gpu::gr_golden::{FECS_FORCE_CLK, GR_CLK_GATE_CTRL};
use crate::gpu::gr_golden::{
    FECS_METHOD_BIND, FECS_METHOD_GOLDEN_SAVE, FECS_METHOD_PUSH, FECS_METHOD_SAVE, FE_BUNDLE_ADDR,
    FE_CTXSW_USER_STATE, GR_ACTIVITY_PENDING, GR_CUR_CTX, PMC_ENABLE, PMC_ENABLE_GR,
};
extern crate std;
use std::vec::Vec;

struct FakeGr {
    writes: Vec<(u32, u32)>,
    last_fecs_method: u32,
    fail_save: bool,
}

impl FakeGr {
    fn new() -> Self {
        Self {
            writes: Vec::new(),
            last_fecs_method: 0,
            fail_save: false,
        }
    }
    fn position(&self, reg: u32) -> Option<usize> {
        self.writes.iter().position(|w| w.0 == reg)
    }
}

impl Io for FakeGr {
    fn read32(&mut self, offset: u32) -> u32 {
        match offset {
            GR_STATUS => 0,
            GR_CUR_CTX => 0x8058_0000,
            PMC_ENABLE => PMC_ENABLE_GR,
            GR_ACTIVITY_PENDING => 0,
            FE_CTXSW_USER_STATE => 0,
            FE_CTXSW_HALT_REG => 0x1800,
            0x41_8e94 => 0xabcd_1234,
            0x41_9a3c => 0xff,
            FECS_MAILBOX0 => match self.last_fecs_method {
                FECS_METHOD_BIND => 0x10,
                FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE => {
                    if self.fail_save {
                        2
                    } else {
                        1
                    }
                }
                _ => 0,
            },
            _ => 0,
        }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.writes.push((offset, value));
        if offset == FECS_METHOD_PUSH {
            self.last_fecs_method = value;
        }
    }
    fn delay_us(&mut self, _microseconds: u32) {}
}

fn geometry() -> Geometry {
    let mut g = Geometry {
        gpc_count: 1,
        max_ppc_per_gpc: 2,
        max_tpc_per_ppc: 2,
        ..Geometry::default()
    };
    g.ppc_count[0] = 2;
    g.ppc_tpcs[0] = [2, 2, 0, 0];
    g
}

const CTX_LOAD: [u8; 12] = [0x10, 0x58, 0x40, 0, 0, 0, 0, 0, 0x78, 0x56, 0x34, 0x12];
const BUNDLE: [u8; 8] = [0x44, 0x33, 0, 0, 7, 0, 0, 0];
const METHOD: [u8; 8] = [0x97, 0xb1, 0, 0, 9, 0, 0, 0];

fn inputs() -> Inputs<'static> {
    Inputs {
        sw_ctx_load: &CTX_LOAD,
        sw_bundle_init: &BUNDLE,
        sw_method_init: &METHOD,
        buffers: Buffers {
            pagepool_va: 0x400_0000,
            pagepool_bytes: 0x8000,
            bundle_va: 0x406_b000,
            attrib_va: 0x407_6000,
        },
        sizes: Sizes::gm200_defaults(),
        geometry: geometry(),
    }
}

#[test]
fn d48_and_post_init_values() {
    let mut io = FakeGr::new();
    commit_d48(&mut io);
    post_init(&mut io);
    assert_eq!(
        io.writes,
        [
            (0x41_980c, 0x10),
            (0x41_be08, 4),
            (0x40_64c0, 0x8000_0000),
            (0x40_5800, 0x0800_0000),
            (0x41_8c6c, 1),
            (0x41_9c00, 8),
            (0x41_8800, 0x20_0000),
            (0x41_be10, 0x80_0000),
            (0x41_8e94, 0xc423_1234),
            (0x41_8e4c, 0x7000_0000),
            (0x41_9a3c, 0xeb),
            (0x40_8804, 0x400_0000),
        ]
    );
}

#[test]
fn create_runs_in_580_order_without_veid_or_419bd8() {
    let mut io = FakeGr::new();
    let mut swept = 0;
    let mut sweep = |io: &mut FakeGr| {
        swept += 1;
        io.write32(0x40_5b00, 0x1804);
        NvStatus::OK
    };
    let out = create_golden(&mut io, 0x5_8000_0000, &inputs(), &mut sweep);
    assert_eq!(out.status, NvStatus::OK);
    assert_eq!(out.step, 7);
    assert_eq!(swept, 1);
    let ctx = io.position(0x40_5810).unwrap();
    let halt = io
        .writes
        .iter()
        .position(|w| *w == (FE_CTXSW_HALT_REG, 0))
        .unwrap();
    let pagepool = io.position(0x40_800c).unwrap();
    let d48 = io.position(0x41_8c6c).unwrap();
    let sweep_at = io.position(0x40_5b00).unwrap();
    let bundle = io.position(FE_BUNDLE_ADDR).unwrap();
    let method = io.position(0x40_4488).unwrap();
    let tail = io.position(0x41_9a3c).unwrap();
    assert!(ctx < halt && halt < pagepool && pagepool < d48 && d48 < sweep_at);
    assert!(sweep_at < bundle && bundle < method && method < tail);
    assert_eq!(io.writes[ctx], (0x40_5810, 0x1234_5678));
    assert_eq!(io.writes[bundle], (FE_BUNDLE_ADDR, 0x3344));
    assert_eq!(io.writes[method], (0x40_4488, 0x8000_b197));
    // Only one bundle address write: no VEID broadcast.
    assert_eq!(
        io.writes.iter().filter(|w| w.0 == FE_BUNDLE_ADDR).count(),
        1
    );
    assert!(io.position(0x41_9bd8).is_none());
    // FECS: bind, golden save, then bind + save for the unload.
    let methods: Vec<u32> = io
        .writes
        .iter()
        .filter(|w| w.0 == FECS_METHOD_PUSH)
        .map(|w| w.1)
        .collect();
    assert_eq!(methods, [3, 9, 3, 1]);
    // 0x404154 restored after the bundles.
    assert!(io.writes.contains(&(FE_CTXSW_HALT_REG, 0x1800)));
}

#[test]
fn floorsweep_failure_stops_at_step_4_and_restores_halt() {
    let mut io = FakeGr::new();
    let mut sweep = |_: &mut FakeGr| NvStatus::NOT_SUPPORTED;
    let out = create_golden(&mut io, 0x5_8000_0000, &inputs(), &mut sweep);
    assert_eq!(
        (out.status, out.step),
        (NvStatus::NOT_SUPPORTED, 4 | 0x11 << 8)
    );
    // 0x404154 restored, then PMC 0x260 re-enabled after the clear.
    let n = io.writes.len();
    assert_eq!(
        io.writes[n - 2..],
        [(FE_CTXSW_HALT_REG, 0x1800), (0x260, 1)]
    );
    assert!(io.position(0x40_9504).map(|i| io.writes[i].1) == Some(3));
    assert!(!io.writes.contains(&(FECS_METHOD_PUSH, 9)));
}

#[test]
fn missing_buffers_fail_closed() {
    let mut io = FakeGr::new();
    let mut i = inputs();
    i.buffers.attrib_va = 0;
    let mut sweep = |_: &mut FakeGr| NvStatus::OK;
    let out = create_golden(&mut io, 0x5_8000_0000, &i, &mut sweep);
    assert_eq!(
        (out.status, out.step),
        (NvStatus::INVALID_ARGUMENT, 4 | 0x10 << 8)
    );
}

#[test]
fn failed_golden_save_is_step_5() {
    let mut io = FakeGr::new();
    io.fail_save = true;
    let mut sweep = |_: &mut FakeGr| NvStatus::OK;
    let out = create_golden(&mut io, 0x5_8000_0000, &inputs(), &mut sweep);
    assert_eq!(out.step, 5);
    assert_ne!(out.status, NvStatus::OK);
}

#[test]
fn gm200_has_no_force_clock_or_0x400088_writes() {
    let mut io = FakeGr::new();
    let mut sweep = |_: &mut FakeGr| NvStatus::OK;
    let out = create_golden(&mut io, 0x5_8000_0000, &inputs(), &mut sweep);
    assert_eq!(out.status, NvStatus::OK);
    for reg in [GR_CLK_GATE_CTRL, FECS_FORCE_CLK, 0x41_a88c, 0x40_8a14] {
        assert!(io.position(reg).is_none(), "{reg:#x}");
    }
    let reset: Vec<u32> = io
        .writes
        .iter()
        .filter(|w| w.0 == 0x40_9614)
        .map(|w| w.1)
        .collect();
    assert_eq!(reset, [0x70, 0x770]);
    // Halt before the pulse, unhalt after it.
    let halt = io
        .writes
        .iter()
        .position(|w| *w == (0x40_4170, 0x12))
        .unwrap();
    let pulse = io.position(0x40_9614).unwrap();
    let unhalt = io
        .writes
        .iter()
        .position(|w| *w == (0x40_4170, 0x10))
        .unwrap();
    assert!(halt < pulse && pulse < unhalt);
}
