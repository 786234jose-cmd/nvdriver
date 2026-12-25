//! The log behind the utilisation samples of NVML, `0x20802096`
//! (`NV2080_CTRL_CMD_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2`). Layout, units and the rules of the ring are those of
//! `ctrl2080perf.h` and `ctrl2080gpumon.h` in NVIDIA's open-gpu-kernel-modules. The header words and the words of an
//! engine without a process are those of a Tesla P100 under stock 580.178.04 (observed on 2026-12-25).
use crate::le::idx::{put_u32, put_u64, zero};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL`.
const SAMPLES: usize = 72;
/// The type, the size of the ring in bytes, a count that stays 0, and the tracker.
const HEADER_BYTES: usize = 16;
/// A sample is its time and one block for each of FB, GR, NVENC, NVDEC, NVJPG and NVOFA.
const ENGINES: usize = 6;
const FB: usize = 0;
const GR: usize = 1;
const ENGINE_BYTES: usize = 128;
const SAMPLE_BYTES: usize = 8 + ENGINES * ENGINE_BYTES;
/// `NV2080_CTRL_GPUMON_SAMPLE_TYPE_PERFMON_UTIL`.
const PERFMON_UTIL: u8 = 2;
/// `NV2080_GPUMON_PID_INVALID`.
const PID_INVALID: u32 = u32::MAX;
/// Stock's second word of every block, the scale of a vGPU.
const VGPU_SCALE: u32 = 1;
/// A full ring holds at least the last 10 seconds, however often the telemetry runs.
const MIN_GAP_NS: u64 = 10_000_000_000_u64.div_ceil(SAMPLES as u64 - 1);

/// A ring of the last utilisation readings of one GPU. The live telemetry fills it with the values that
/// `0x2080a097` answers (stock divergence SD-254).
pub struct UtilLog {
    /// PTIMER times. PTIMER runs on wall time, like the times of stock.
    times_ns: [u64; SAMPLES],
    fb_pct: [u8; SAMPLES],
    gr_pct: [u8; SAMPLES],
    /// Where the next sample goes.
    place: usize,
    /// How many samples are in the ring; they are the first ones.
    used: usize,
}

impl UtilLog {
    pub const EMPTY: Self = Self {
        times_ns: [0; SAMPLES],
        fb_pct: [0; SAMPLES],
        gr_pct: [0; SAMPLES],
        place: 0,
        used: 0,
    };

    pub fn clear(&mut self) {
        self.place = 0;
        self.used = 0;
    }

    /// Adds a reading, unless the last sample is too fresh.
    pub fn note(&mut self, fb_pct: u32, gr_pct: u32, time_ns: u64) {
        if self.used != 0 {
            let last = self.times_ns[(self.place + SAMPLES - 1) % SAMPLES];
            match time_ns.checked_sub(last) {
                Some(gap) if gap < MIN_GAP_NS => return,
                Some(_) => {}
                // PTIMER was set back: the times in the ring no longer compare with it.
                None => self.clear(),
            }
        }
        self.times_ns[self.place] = time_ns;
        self.fb_pct[self.place] = fb_pct.min(100) as u8;
        self.gr_pct[self.place] = gr_pct.min(100) as u8;
        self.place = (self.place + 1) % SAMPLES;
        self.used = (self.used + 1).min(SAMPLES);
    }

    /// The reply. The tracker is the byte offset of the next sample in the ring: in a full ring that is the oldest
    /// one, else a zeroed one, and the samples are those before it. The count is 0, as stock leaves it with a full
    /// ring. Which process kept an engine busy is not known, so none is named.
    pub fn reply(&self, params: &mut [u8]) -> NvStatus {
        if params.len() != HEADER_BYTES + SAMPLES * SAMPLE_BYTES {
            return status::INVALID_PARAM_STRUCT;
        }
        zero(params);
        params[0] = PERFMON_UTIL;
        put_u32(params, 4, (SAMPLES * SAMPLE_BYTES) as u32);
        put_u32(params, 12, (self.place * SAMPLE_BYTES) as u32);
        for i in 0..self.used {
            let sample = HEADER_BYTES + i * SAMPLE_BYTES;
            put_u64(params, sample, self.times_ns[i]);
            for engine in 0..ENGINES {
                let block = sample + 8 + engine * ENGINE_BYTES;
                let pct = match engine {
                    FB => self.fb_pct[i],
                    GR => self.gr_pct[i],
                    _ => 0,
                };
                put_u32(params, block, u32::from(pct) * 100);
                put_u32(params, block + 4, VGPU_SCALE);
                put_u32(params, block + 8, PID_INVALID);
                put_u32(params, block + 12, PID_INVALID);
            }
        }
        status::OK
    }
}
