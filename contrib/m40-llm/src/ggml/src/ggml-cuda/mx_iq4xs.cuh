// Wave 8: Maxwell (sm_52, no dp4a) MUL_MAT_ID IQ4_XS (K=2048, broadcast src1->ne[1]==1) kernel.
// Replaces q8_1 activation quantization + emulated dp4a (XMAD.S16.S16 / PRMT / I2F) with a
// warp-resident float kvalues_iq4nl[16] LUT queried via 1 SHFL.IDX per nibble + FFMA.FTZ.
//
// Env flag (read once, default 0 = off):
//   GGML_CUDA_IQ4XS_FAST=0 : disabled (fall through to existing dispatch)
//   GGML_CUDA_IQ4XS_FAST=1 : 8 KB swizzled smem (0 bank conflicts on LDS.128), slot=warp,
//                            block=256 (8 warps), RPB=4 (2 passes x R=2 rows/warp),
//                            16 lanes/superblock, uint2 ld.global.cs.v2.u32 streaming loads.
//   GGML_CUDA_IQ4XS_FAST=2 : 0 smem, 0 barrier, __ldg float4 RO-cache X[t],
//                            block=128 (4 warps), R=2 rows/warp (RPB=8),
//                            32 lanes/superblock, uint32_t ld.global.cs.u32 streaming loads,
//                            grid=(ceil(M/8), n_used, T) keeping X[t] (8 KB) hot in 24 KB RO cache.
//
// Zero weight mutation, zero extra persistent VRAM, zero host-side ids reads -> CUDA-graph-capture safe.
#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace mx_iq4xs {

static constexpr int IQ4XS_K        = 2048;
static constexpr int IQ4XS_NSB      = IQ4XS_K / QK_K; // 8 superblocks
static constexpr int IQ4XS_SB_BYTES = 136;
static constexpr int IQ4XS_X_F4     = IQ4XS_K / 4;    // 512 float4s (8 KB)

static_assert(QK_K == 256, "mx_iq4xs expects QK_K == 256");
static_assert(sizeof(block_iq4_xs) == IQ4XS_SB_BYTES, "block_iq4_xs must be 136 bytes");
static_assert(offsetof(block_iq4_xs, d) == 0, "block_iq4_xs::d offset mismatch");
static_assert(offsetof(block_iq4_xs, scales_h) == 2, "block_iq4_xs::scales_h offset mismatch");
static_assert(offsetof(block_iq4_xs, scales_l) == 4, "block_iq4_xs::scales_l offset mismatch");
static_assert(offsetof(block_iq4_xs, qs) == 8, "block_iq4_xs::qs offset mismatch");

// Non-volatile streaming loads (.cs) so expert weights do not evict X[t] / ids from L2/RO cache.
static __device__ __forceinline__ uint2 ld_global_cs_u2(const void * p) {
    uint2 v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %2;\n\tld.global.cs.v2.u32 {%0, %1}, [ga];\n\t}"
        : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t ld_global_cs_u1(const void * p) {
    uint32_t v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %1;\n\tld.global.cs.u32 %0, [ga];\n\t}"
        : "=r"(v) : "l"(p));
    return v;
}

// Warp-resident exact float LUT for kvalues_iq4nl[16] with zero memory reads and zero I2F.
// Lanes 0..15 hold kvalues_iq4nl[0..15]; lanes 16..31 duplicate the same 16 values.
//   kvalues_iq4nl = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
//   + 128         = {   1,  24, 45, 63,  79, 93,106,118, 129,141,153,166, 181,197,217,241}
static __device__ __forceinline__ float iq4xs_lut_val(const int lane) {
    constexpr uint32_t K0 = 0x3F2D1801u;
    constexpr uint32_t K1 = 0x766A5D4Fu;
    constexpr uint32_t K2 = 0xA6998D81u;
    constexpr uint32_t K3 = 0xF1D9C5B5u;
    const uint32_t lut_w = (lane & 8) ? ((lane & 4) ? K3 : K2) : ((lane & 4) ? K1 : K0);
    const uint32_t lut_b = (lut_w >> (8 * (lane & 3))) & 0xFFu;
    return __fsub_rn(__uint_as_float(0x4B000000u | lut_b), 8388608.0f + 128.0f);
}

// Decode sub-block scale d * (ls - 32) from 8-byte header {d | (scales_h << 16), scales_l[0..3]} without I2F.
static __device__ __forceinline__ float iq4xs_scale(const uint2 hdr, const int g) {
    const uint32_t ls  = ((hdr.y >> (4 * g)) & 0xFu) | (((hdr.x >> (16 + 2 * g)) & 0x3u) << 4);
    const float    d_f = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
    return d_f * __fsub_rn(__uint_as_float(0x4B000000u | ls), 8388608.0f + 32.0f);
}

// Process 4 nibbles (byte 0..3 low nibble of q0/q1) against float4 x for 2 rows simultaneously.
// Pass q0 >> 4, q1 >> 4 for the corresponding high nibbles.
// Interleaves SHFL.IDX across both rows before FFMA to hide ~20-cycle SHFL latency on sm_52.
static __device__ __forceinline__ void dot_4nib_2rows_shfl(
        const uint32_t q0, const uint32_t q1, const float4 x, const float lut_val,
        float & ps0, float & ps1) {
    const float w00 = __shfl_sync(0xffffffffu, lut_val, (int) ( q0        & 0xFu));
    const float w10 = __shfl_sync(0xffffffffu, lut_val, (int) ( q1        & 0xFu));
    const float w01 = __shfl_sync(0xffffffffu, lut_val, (int) ((q0 >>  8) & 0xFu));
    const float w11 = __shfl_sync(0xffffffffu, lut_val, (int) ((q1 >>  8) & 0xFu));
    ps0 = fmaf(w00, x.x, ps0);
    ps1 = fmaf(w10, x.x, ps1);
    ps0 = fmaf(w01, x.y, ps0);
    ps1 = fmaf(w11, x.y, ps1);

    const float w02 = __shfl_sync(0xffffffffu, lut_val, (int) ((q0 >> 16) & 0xFu));
    const float w12 = __shfl_sync(0xffffffffu, lut_val, (int) ((q1 >> 16) & 0xFu));
    const float w03 = __shfl_sync(0xffffffffu, lut_val, (int) ((q0 >> 24) & 0xFu));
    const float w13 = __shfl_sync(0xffffffffu, lut_val, (int) ((q1 >> 24) & 0xFu));
    ps0 = fmaf(w02, x.z, ps0);
    ps1 = fmaf(w12, x.z, ps1);
    ps0 = fmaf(w03, x.w, ps0);
    ps1 = fmaf(w13, x.w, ps1);
}

// Mode 1: 8 KB swizzled smem, slot=warp (8 experts share one X[t] load & 1 __syncthreads()),
// 16 lanes/superblock, uint2 streaming loads, 2 passes x R=2 rows/warp = RPB=4 rows/CTA.
// Grid: (ceil(M / 4), T), Block: 256 (8 warps).
static __global__ __launch_bounds__(256, 4) void k_iq4xs_shfl_smem(
        const char * __restrict__ src0,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int M,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const int n_used,
        const int64_t ids_s1) {
    __shared__ __align__(16) float4 s_x[IQ4XS_X_F4];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok  = (int) blockIdx.y;

    // Coalesced float4 staging of X[t] (8 KB) into a bank-conflict-free LDS.128 layout:
    // For each superblock pair sb_even (0..3) and (hi, b) in 0..3, all 32 lanes read
    // consecutive float4s: s_x[sb_even*128 + (hi*2 + b)*32 + dlane].
    const float4 * x_f4 = (const float4 *) (src1 + (int64_t) tok * sty);
#pragma unroll
    for (int i = tid; i < IQ4XS_X_F4; i += 256) {
        const int sb_even = i >> 7;        // 0..3
        const int sb_p_i  = (i >> 6) & 1;  // 0..1
        const int g_i     = (i >> 3) & 7;  // 0..7
        const int hi_i    = (i >> 2) & 1;  // 0..1
        const int hg_i    = (i >> 1) & 1;  // 0..1
        const int b_i     = i & 1;         // 0..1
        const int dlane   = (sb_p_i << 4) | (g_i << 1) | hg_i;
        const int slot_i  = (sb_even << 7) | (((hi_i << 1) | b_i) << 5) | dlane;
        s_x[slot_i] = x_f4[i];
    }
    __syncthreads();

    const int sb_p = lane >> 4; // 0 or 1 (2 superblocks per iteration)
    const int k16  = lane & 15; // 0..15 (8-byte word within qs[128])
    const int g    = k16 >> 1;  // 0..7 (32-weight sub-block)
    const int qs_off = 8 + k16 * 8;
    const float lut_val = iq4xs_lut_val(lane);

    const int block_row0 = (int) blockIdx.x * 4;

    for (int slot = warp; slot < n_used; slot += 8) {
        const int32_t expert = __ldg(&ids[slot + (int64_t) tok * ids_s1]);
        const char * exp_ptr = src0 + (int64_t) expert * nb02;
        float * dp_base      = dst + (int64_t) slot * scd + (int64_t) tok * std_;

#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int rbase = block_row0 + pass * 2;
            if (rbase >= M) {
                break;
            }
            const int r0 = rbase;
            const int r1 = (rbase + 1 < M) ? (rbase + 1) : (M - 1);
            const char * row0_ptr = exp_ptr + (int64_t) r0 * nb01;
            const char * row1_ptr = exp_ptr + (int64_t) r1 * nb01;

            float acc0 = 0.0f;
            float acc1 = 0.0f;

#pragma unroll 2
            for (int sb = 0; sb < IQ4XS_NSB; sb += 2) {
                const int sb_off = (sb + sb_p) * IQ4XS_SB_BYTES;
                const uint2 h0 = ld_global_cs_u2(row0_ptr + sb_off);
                const uint2 h1 = ld_global_cs_u2(row1_ptr + sb_off);
                const uint2 q0 = ld_global_cs_u2(row0_ptr + sb_off + qs_off);
                const uint2 q1 = ld_global_cs_u2(row1_ptr + sb_off + qs_off);

                const float d_s0 = iq4xs_scale(h0, g);
                const float d_s1 = iq4xs_scale(h1, g);

                const float4 * x_base = s_x + (sb >> 1) * 128 + lane;
                float ps0 = 0.0f;
                float ps1 = 0.0f;
                dot_4nib_2rows_shfl(q0.x,      q1.x,      x_base[0],  lut_val, ps0, ps1);
                dot_4nib_2rows_shfl(q0.y,      q1.y,      x_base[32], lut_val, ps0, ps1);
                dot_4nib_2rows_shfl(q0.x >> 4, q1.x >> 4, x_base[64], lut_val, ps0, ps1);
                dot_4nib_2rows_shfl(q0.y >> 4, q1.y >> 4, x_base[96], lut_val, ps0, ps1);

                acc0 = fmaf(d_s0, ps0, acc0);
                acc1 = fmaf(d_s1, ps1, acc1);
            }

#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
            }

            if (lane == 0) {
                dp_base[r0] = acc0;
                if (rbase + 1 < M) {
                    dp_base[r1] = acc1;
                }
            }
        }
    }
}

// Mode 2: 0 smem, 0 barrier, __ldg float4 RO-cache X[t], 32 lanes/superblock,
// uint32_t streaming loads for qs (128 B = 1 exact superblock coalesced across warp),
// R=2 rows/warp reusing X[t] registers across both rows.
// Grid: (ceil(M / 8), n_used, T), Block: 128 (4 warps).
// blockIdx.y=slot and blockIdx.z=tok keep all 8 experts of token t hitting the same 8 KB X[t].
static __global__ __launch_bounds__(128, 8) void k_iq4xs_shfl_ro(
        const char * __restrict__ src0,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int M,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const int64_t ids_s1) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int rbase = (int) blockIdx.x * 8 + warp * 2;
    if (rbase >= M) {
        return;
    }
    const int slot = (int) blockIdx.y;
    const int tok  = (int) blockIdx.z;

    const int g = lane >> 2; // 0..7 (32-weight sub-block)
    const int w = lane & 3;  // 0..3 (4-byte word within sub-block)
    const int qs_off = 8 + lane * 4;
    const float lut_val = iq4xs_lut_val(lane);

    const int32_t expert = __ldg(&ids[slot + (int64_t) tok * ids_s1]);
    const char * exp_ptr = src0 + (int64_t) expert * nb02;
    const int r0 = rbase;
    const int r1 = (rbase + 1 < M) ? (rbase + 1) : (M - 1);
    const char * row0_ptr = exp_ptr + (int64_t) r0 * nb01;
    const char * row1_ptr = exp_ptr + (int64_t) r1 * nb01;
    const float4 * x_f4   = (const float4 *) (src1 + (int64_t) tok * sty);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

#pragma unroll 2
    for (int sb = 0; sb < IQ4XS_NSB; ++sb) {
        const int sb_off = sb * IQ4XS_SB_BYTES;
        const uint2    h0 = ld_global_cs_u2(row0_ptr + sb_off);
        const uint2    h1 = ld_global_cs_u2(row1_ptr + sb_off);
        const uint32_t q0 = ld_global_cs_u1(row0_ptr + sb_off + qs_off);
        const uint32_t q1 = ld_global_cs_u1(row1_ptr + sb_off + qs_off);

        const float d_s0 = iq4xs_scale(h0, g);
        const float d_s1 = iq4xs_scale(h1, g);

        const float4 * xp = x_f4 + (sb * 64 + g * 8 + w);
        float ps0 = 0.0f;
        float ps1 = 0.0f;
        dot_4nib_2rows_shfl(q0,      q1,      __ldg(xp),     lut_val, ps0, ps1);
        dot_4nib_2rows_shfl(q0 >> 4, q1 >> 4, __ldg(xp + 4), lut_val, ps0, ps1);

        acc0 = fmaf(d_s0, ps0, acc0);
        acc1 = fmaf(d_s1, ps1, acc1);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
    }

    if (lane == 0) {
        float * dp_base = dst + (int64_t) slot * scd + (int64_t) tok * std_;
        dp_base[r0] = acc0;
        if (rbase + 1 < M) {
            dp_base[r1] = acc1;
        }
    }
}


// -----------------------------------------------------------------------------
// Wave 10 (mode 3/4): Q4K_DN=1 recipe adapted for IQ4_XS K=2048 on Maxwell (sm_52).
//   - Zero SHFL.IDX and zero I2F in the hot loop: 4-nibble PRMT LUT + bytef_m128 (2^23+128 trick).
//   - No ld.global.cs on weights (allows 3 MB L2 hits for repeated experts across tokens).
//   - No explicit __ldg() RO-cache loads on X (stages X[tok] once in 8 KB swizzled smem, 1 barrier).
//   - 16 lanes/superblock, contiguous 8 B uint2 (LDG.E.CI.64 = 128 B exact coalesced line/half-warp).
//   - 2-stage software pipeline across sb_even=0..3 + lockstep grid(n_pairs, gx, 1).
//   - mode 3 (k_iq4xs_gu_swiglu_m3): fuses gate + up + silu(gate)*up in registers (1x X load & LDS!).
//   - mode 4 (and mode 3 unfused fallback, k_iq4xs_prmt_m3): single-matrix IQ4_XS MUL_MAT_ID.
// -----------------------------------------------------------------------------

static constexpr float IQ4XS_M23_128 = 8388608.0f + 128.0f; // 2^23 + 128

// Exact small-integer byte K (in [1,241]) -> kvalues_iq4nl float [-127,113] without I2F.
// __fsub_rn prevents -use_fast_math from contracting a*(x - (2^23+128)) + s.
template <int K>
static __device__ __forceinline__ float iq4xs_bytef_m128(const uint32_t x) {
    return __fsub_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440u | K)), IQ4XS_M23_128);
}

// Branchless 4-nibble IQ4_NL LUT via 4 PRMTs (matches mx_mmv.cuh dec<IQ4_XS>::lut).
// Input q4 MUST have each nibble in the low 4 bits of its byte (q4 & 0x0F0F0F0Fu).
// Output bytes hold kvalues_iq4nl[nibble] + 128 in [1, 241].
static __device__ __forceinline__ uint32_t iq4xs_lut4_prmt(const uint32_t q4) {
    constexpr uint32_t T0 = 0x3F2D1801u; // {  1,  24,  45,  63}
    constexpr uint32_t T1 = 0x766A5D4Fu; // { 79,  93, 106, 118}
    constexpr uint32_t T2 = 0xA6998D81u; // {129, 141, 153, 166}
    constexpr uint32_t T3 = 0xF1D9C5B5u; // {181, 197, 217, 241}
    const uint32_t sel = __byte_perm(q4 | (q4 >> 4), 0u, 0x0020u);
    return __byte_perm(__byte_perm(T0, T1, sel), __byte_perm(T2, T3, sel),
                       0x3210u | ((sel & 0x8888u) >> 1));
}

// Dual-accumulator 4-weight dot product of 4 pre-masked nibbles (q4 & 0x0F0F0F0Fu) vs float4 x.
static __device__ __forceinline__ void accum_4nib_prmt(
        const uint32_t q4, const float4 x, float & ps0, float & ps1) {
    const uint32_t v = iq4xs_lut4_prmt(q4);
    ps0 = fmaf(x.x, iq4xs_bytef_m128<0>(v), ps0);
    ps1 = fmaf(x.y, iq4xs_bytef_m128<1>(v), ps1);
    ps0 = fmaf(x.z, iq4xs_bytef_m128<2>(v), ps0);
    ps1 = fmaf(x.w, iq4xs_bytef_m128<3>(v), ps1);
}

// Exact same expression as ggml_cuda_op_silu_single (unary.cuh:98-100).
static __device__ __forceinline__ float iq4xs_silu(const float x) {
    return x / (1.0f + expf(-x));
}

// Coalesced float4 staging of X[tok] (8 KB) into bank-conflict-free LDS.128 layout (single barrier, no ysum).
static __device__ __forceinline__ void stage_x_swizzled(float4 * s_x, const float4 * x_f4, const int tid) {
#pragma unroll
    for (int i = tid; i < IQ4XS_X_F4; i += 256) {
        const int sb_even = i >> 7;        // 0..3
        const int sb_p_i  = (i >> 6) & 1;  // 0..1
        const int g_i     = (i >> 3) & 7;  // 0..7
        const int hi_i    = (i >> 2) & 1;  // 0..1
        const int hg_i    = (i >> 1) & 1;  // 0..1
        const int b_i     = i & 1;         // 0..1
        const int dlane   = (sb_p_i << 4) | (g_i << 1) | hg_i;
        const int slot_i  = (sb_even << 7) | (((hi_i << 1) | b_i) << 5) | dlane;
        s_x[slot_i] = x_f4[i];
    }
    __syncthreads();
}

// Mode 3 fused kernel: computes dst[r, slot, tok] = silu(dot(gate[r], X[tok])) * dot(up[r], X[tok]).
// 1 CTA = (pair, row_chunk), block=256 (8 warps, 1 row/warp/iter), 8 KB smem, 1 barrier, 0 STACK.
static __global__ __launch_bounds__(256, 4) void k_iq4xs_gu_swiglu_m3(
        const char * __restrict__ src0_gate,
        const char * __restrict__ src0_up,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int M,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const int n_used,
        const int64_t ids_s1,
        const int gord) {
    __shared__ __align__(16) float4 s_x[IQ4XS_X_F4];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pair = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int gx   = (int) (gord ? gridDim.y : gridDim.x);

    const int slot = pair % n_used;
    const int tok  = pair / n_used;

    stage_x_swizzled(s_x, (const float4 *) (src1 + (int64_t) tok * sty), tid);

    const int sb_p   = lane >> 4; // 0..1 (2 superblocks per sb_even step)
    const int k16    = lane & 15; // 0..15 (8-byte word within qs[128])
    const int g      = k16 >> 1;  // 0..7 (32-weight sub-block)
    const int qs_off = 8 + k16 * 8;
    const int sb_p_off = sb_p * IQ4XS_SB_BYTES;

    const int32_t expert = ids[slot + (int64_t) tok * ids_s1];
    const int64_t e_off  = (int64_t) expert * nb02;
    const char * ge = src0_gate + e_off + sb_p_off;
    const char * ue = src0_up   + e_off + sb_p_off;
    float * dp      = dst + (int64_t) slot * scd + (int64_t) tok * std_;

    const int n_wp  = (M + 7) >> 3;
    const int r_beg = (int) (((int64_t) gx_i * n_wp) / gx) * 8;
    int       r_end = (int) (((int64_t) (gx_i + 1) * n_wp) / gx) * 8;
    if (r_end > M) {
        r_end = M;
    }

    const int64_t step_b = (int64_t) 8 * nb01;
    int r = r_beg + warp;
    const char * gp = ge + (int64_t) r * nb01;
    const char * up = ue + (int64_t) r * nb01;

    constexpr int SB_STEP = 2 * IQ4XS_SB_BYTES; // 272 B

    for (; r < r_end; r += 8, gp += step_b, up += step_b) {
        // Software-pipelined 2-stage load across sb_even = 0..3 (544 B/stage/warp in flight).
        uint2 hg = *(const uint2 *) gp;
        uint2 qg = *(const uint2 *) (gp + qs_off);
        uint2 hu = *(const uint2 *) up;
        uint2 qu = *(const uint2 *) (up + qs_off);

        float acc_g = 0.0f;
        float acc_u = 0.0f;

#pragma unroll
        for (int sb_even = 0; sb_even < 4; ++sb_even) {
            uint2 hg_n, qg_n, hu_n, qu_n;
            if (sb_even < 3) {
                const int n_off = (sb_even + 1) * SB_STEP;
                hg_n = *(const uint2 *) (gp + n_off);
                qg_n = *(const uint2 *) (gp + n_off + qs_off);
                hu_n = *(const uint2 *) (up + n_off);
                qu_n = *(const uint2 *) (up + n_off + qs_off);
            }

            const float4 * xp = s_x + (sb_even << 7) + lane;
            float ps_g0 = 0.0f, ps_g1 = 0.0f;
            float ps_u0 = 0.0f, ps_u1 = 0.0f;

            const float4 v0 = xp[0];
            const float4 v1 = xp[32];
            accum_4nib_prmt(qg.x & 0x0F0F0F0Fu, v0, ps_g0, ps_g1);
            accum_4nib_prmt(qu.x & 0x0F0F0F0Fu, v0, ps_u0, ps_u1);
            accum_4nib_prmt(qg.y & 0x0F0F0F0Fu, v1, ps_g0, ps_g1);
            accum_4nib_prmt(qu.y & 0x0F0F0F0Fu, v1, ps_u0, ps_u1);

            const float4 v2 = xp[64];
            const float4 v3 = xp[96];
            accum_4nib_prmt((qg.x >> 4) & 0x0F0F0F0Fu, v2, ps_g0, ps_g1);
            accum_4nib_prmt((qu.x >> 4) & 0x0F0F0F0Fu, v2, ps_u0, ps_u1);
            accum_4nib_prmt((qg.y >> 4) & 0x0F0F0F0Fu, v3, ps_g0, ps_g1);
            accum_4nib_prmt((qu.y >> 4) & 0x0F0F0F0Fu, v3, ps_u0, ps_u1);

            const float d_sg = iq4xs_scale(hg, g);
            const float d_su = iq4xs_scale(hu, g);
            acc_g = fmaf(d_sg, ps_g0 + ps_g1, acc_g);
            acc_u = fmaf(d_su, ps_u0 + ps_u1, acc_u);

            if (sb_even < 3) {
                hg = hg_n; qg = qg_n; hu = hu_n; qu = qu_n;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
        }
        if (lane == 0) {
            dp[r] = __fmul_rn(iq4xs_silu(acc_g), acc_u);
        }
    }
}

// Mode 4 (and mode 3 unfused fallback): single-matrix IQ4_XS K=2048 MUL_MAT_ID with Q4K_DN=1 recipe.
// Processes 2 rows/warp (r0, r1) so each LDS.128 feeds both rows and 544 B/stage stay in flight.
static __global__ __launch_bounds__(256, 4) void k_iq4xs_prmt_m3(
        const char * __restrict__ src0,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int M,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const int n_used,
        const int64_t ids_s1,
        const int gord) {
    __shared__ __align__(16) float4 s_x[IQ4XS_X_F4];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pair = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int gx   = (int) (gord ? gridDim.y : gridDim.x);

    const int slot = pair % n_used;
    const int tok  = pair / n_used;

    stage_x_swizzled(s_x, (const float4 *) (src1 + (int64_t) tok * sty), tid);

    const int sb_p     = lane >> 4;
    const int k16      = lane & 15;
    const int g        = k16 >> 1;
    const int qs_off   = 8 + k16 * 8;
    const int sb_p_off = sb_p * IQ4XS_SB_BYTES;

    const int32_t expert = ids[slot + (int64_t) tok * ids_s1];
    const char * xe = src0 + (int64_t) expert * nb02 + sb_p_off;
    float * dp      = dst  + (int64_t) slot * scd + (int64_t) tok * std_;

    const int n_rp   = (M + 1) >> 1;
    const int n_wp   = (n_rp + 7) >> 3;
    const int p_beg  = (int) (((int64_t) gx_i * n_wp) / gx) * 8;
    int       p_end  = (int) (((int64_t) (gx_i + 1) * n_wp) / gx) * 8;
    if (p_end > n_rp) {
        p_end = n_rp;
    }
    const int n_full = M >> 1;
    const int p_full = n_full < p_end ? n_full : p_end;

    int rp = p_beg + warp;
    const int64_t step_b = (int64_t) 16 * nb01;
    const char * r0p = xe + (int64_t) (rp * 2) * nb01;
    constexpr int SB_STEP = 2 * IQ4XS_SB_BYTES;

    for (; rp < p_full; rp += 8, r0p += step_b) {
        const char * r1p = r0p + nb01;
        uint2 h0 = *(const uint2 *) r0p;
        uint2 q0 = *(const uint2 *) (r0p + qs_off);
        uint2 h1 = *(const uint2 *) r1p;
        uint2 q1 = *(const uint2 *) (r1p + qs_off);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

#pragma unroll
        for (int sb_even = 0; sb_even < 4; ++sb_even) {
            uint2 h0_n, q0_n, h1_n, q1_n;
            if (sb_even < 3) {
                const int n_off = (sb_even + 1) * SB_STEP;
                h0_n = *(const uint2 *) (r0p + n_off);
                q0_n = *(const uint2 *) (r0p + n_off + qs_off);
                h1_n = *(const uint2 *) (r1p + n_off);
                q1_n = *(const uint2 *) (r1p + n_off + qs_off);
            }

            const float4 * xp = s_x + (sb_even << 7) + lane;
            float ps0a = 0.0f, ps0b = 0.0f;
            float ps1a = 0.0f, ps1b = 0.0f;

            const float4 v0 = xp[0];
            const float4 v1 = xp[32];
            accum_4nib_prmt(q0.x & 0x0F0F0F0Fu, v0, ps0a, ps0b);
            accum_4nib_prmt(q1.x & 0x0F0F0F0Fu, v0, ps1a, ps1b);
            accum_4nib_prmt(q0.y & 0x0F0F0F0Fu, v1, ps0a, ps0b);
            accum_4nib_prmt(q1.y & 0x0F0F0F0Fu, v1, ps1a, ps1b);

            const float4 v2 = xp[64];
            const float4 v3 = xp[96];
            accum_4nib_prmt((q0.x >> 4) & 0x0F0F0F0Fu, v2, ps0a, ps0b);
            accum_4nib_prmt((q1.x >> 4) & 0x0F0F0F0Fu, v2, ps1a, ps1b);
            accum_4nib_prmt((q0.y >> 4) & 0x0F0F0F0Fu, v3, ps0a, ps0b);
            accum_4nib_prmt((q1.y >> 4) & 0x0F0F0F0Fu, v3, ps1a, ps1b);

            acc0 = fmaf(iq4xs_scale(h0, g), ps0a + ps0b, acc0);
            acc1 = fmaf(iq4xs_scale(h1, g), ps1a + ps1b, acc1);

            if (sb_even < 3) {
                h0 = h0_n; q0 = q0_n; h1 = h1_n; q1 = q1_n;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
        }
        if (lane == 0) {
            dp[rp * 2]     = acc0;
            dp[rp * 2 + 1] = acc1;
        }
    }

    if (rp < p_end && (rp * 2) < M) {
        float acc0 = 0.0f;
#pragma unroll
        for (int sb_even = 0; sb_even < 4; ++sb_even) {
            const int s_off = sb_even * SB_STEP;
            const uint2 h0 = *(const uint2 *) (r0p + s_off);
            const uint2 q0 = *(const uint2 *) (r0p + s_off + qs_off);
            const float4 * xp = s_x + (sb_even << 7) + lane;
            float ps0a = 0.0f, ps0b = 0.0f;
            accum_4nib_prmt(q0.x & 0x0F0F0F0Fu,        xp[0],  ps0a, ps0b);
            accum_4nib_prmt(q0.y & 0x0F0F0F0Fu,        xp[32], ps0a, ps0b);
            accum_4nib_prmt((q0.x >> 4) & 0x0F0F0F0Fu, xp[64], ps0a, ps0b);
            accum_4nib_prmt((q0.y >> 4) & 0x0F0F0F0Fu, xp[96], ps0a, ps0b);
            acc0 = fmaf(iq4xs_scale(h0, g), ps0a + ps0b, acc0);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        }
        if (lane == 0) {
            dp[rp * 2] = acc0;
        }
    }
}

// -----------------------------------------------------------------------------
// W10_IQ4XS_Q81_M5 (GGML_CUDA_IQ4XS_FAST=5): Maxwell (sm_52) fused IQ4_XS K=2048
// gate+up+SwiGLU using exact q8_1 integer dot product with in-CTA __shared__ staging.
//
// Why this beats both stock mmvq.cu (has_fusion=false x2 + GLU) and mode 3 (FP32 PRMT):
//   - Quantizes X[tok] once per CTA into pre-sign-extended int16x2 smem (4352 B, 1 barrier,
//     zero global q8_1 buffer, zero quantize_row_q8_1_cuda launch, zero LDS bank conflicts).
//   - Exact quantize_q8_1 + vec_dot_iq4_xs_q8_1 math (bit-exact vs stock mmvq.cu; skips
//     unused block_q8_1::ds.y sum reduction since IQ4_XS only reads ds.x).
//   - Fuses gate + up + silu(gate)*up in registers (1x X staging, no up/GLU launch, no
//     intermediate buffer write/read).
//   - Inline PTX 8-PRMT LUT fuses nibble select + sign-extend into int16x2 directly
//     (1.00 PRMT/wt vs 1.75 in stock mmvq.cu and 2.00 + FADD32I/FFMA in mode 3).
//   - __launch_bounds__ guarantees STACK:0, STL:0, LDL:0, REG <= 48 (or 40 for 75% occ).
// -----------------------------------------------------------------------------
static __device__ __forceinline__ int dot_iq4_4_s16_ptx(
        const uint32_t q4, const uint2 u0, const uint2 u1, int sumi) {
    // kvalues_iq4nl = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
    constexpr uint32_t T0 = 0xBFAD9881u; // { -127, -104,  -83,  -65 }
    constexpr uint32_t T1 = 0xF6EADDCFu; // {  -49,  -35,  -22,  -10 }
    constexpr uint32_t T2 = 0x26190D01u; // {    1,   13,   25,   38 }
    constexpr uint32_t T3 = 0x71594535u; // {   53,   69,   89,  113 }
    asm("{\n\t"
        ".reg .u32 q4m, q4mh, me, mo, me4, mo4, se, so, seh, soh, l0, h0, l1, h1, ve0, vo0, ve1, vo1;\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        // Mask bit 3 of every nibble so prmt default-mode does not sign-extend table lookups.
        "and.b32 q4m, %1, 0x77777777;\n\t"
        "shr.u32 q4mh, q4m, 16;\n\t"
        // Build selector masks that simultaneously select low/high table and sign-extend bytes.
        "and.b32 me, %1, 0x08080808;\n\t"
        "and.b32 mo, %1, 0x80808080;\n\t"
        "shr.u32 me, me, 1;\n\t"
        "shr.u32 mo, mo, 5;\n\t"
        "shl.b32 me4, me, 4;\n\t"
        "shl.b32 mo4, mo, 4;\n\t"
        "lop3.b32 se, me, me4, 0xA280A280, 0xFE;\n\t"
        "lop3.b32 so, mo, mo4, 0xB391B391, 0xFE;\n\t"
        "shr.u32 seh, se, 16;\n\t"
        "shr.u32 soh, so, 16;\n\t"
        "prmt.b32 l0, %2, %3, q4m;\n\t"
        "prmt.b32 h0, %4, %5, q4m;\n\t"
        "prmt.b32 l1, %2, %3, q4mh;\n\t"
        "prmt.b32 h1, %4, %5, q4mh;\n\t"
        "prmt.b32 ve0, l0, h0, se;\n\t"
        "prmt.b32 vo0, l0, h0, so;\n\t"
        "prmt.b32 ve1, l1, h1, seh;\n\t"
        "prmt.b32 vo1, l1, h1, soh;\n\t"
        "mov.b32 {a0, a1}, ve0;\n\tmov.b32 {b0, b1}, %6;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, vo0;\n\tmov.b32 {b0, b1}, %7;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, ve1;\n\tmov.b32 {b0, b1}, %8;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, vo1;\n\tmov.b32 {b0, b1}, %9;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "}"
        : "+r"(sumi)
        : "r"(q4), "r"(T0), "r"(T1), "r"(T2), "r"(T3),
          "r"(u0.x), "r"(u1.x), "r"(u0.y), "r"(u1.y));
    return sumi;
}

// W12_M7_XMAD: mad.wide.u16 selector trick (verified bit-exact for all 65536 lo/hi halves).
// Drops 72 SHL + 72 SHR + 72 LOP3 -> +144 full-rate XMAD, -66 SASS insns, cmem[2] 20->12 B, REG:64 STACK:0.
static __device__ __forceinline__ int dot_iq4_4_s16_xmad_ptx(
        const uint32_t q4, const uint2 u0, const uint2 u1, int sumi) {
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;
    asm("{\n\t"
        ".reg .u32 q4m, q4mh, me, mo, se0, se1, so0, so1, l0, h0, l1, h1, ve0, vo0, ve1, vo1;\n\t"
        ".reg .u16 me0, me1, mo0, mo1;\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        "and.b32 q4m, %1, 0x77777777;\n\t"
        "shr.u32 q4mh, q4m, 16;\n\t"
        "shr.u32 me, %1, 1;\n\t"
        "and.b32 me, me, 0x04040404;\n\t"
        "shr.u32 mo, %1, 5;\n\t"
        "and.b32 mo, mo, 0x04040404;\n\t"
        "mov.b32 {me0, me1}, me;\n\t"
        "mov.b32 {mo0, mo1}, mo;\n\t"
        "mad.wide.u16 se0, me0, 17, 0xA280;\n\t"
        "mad.wide.u16 se1, me1, 17, 0xA280;\n\t"
        "mad.wide.u16 so0, mo0, 17, 0xB391;\n\t"
        "mad.wide.u16 so1, mo1, 17, 0xB391;\n\t"
        "prmt.b32 l0, %2, %3, q4m;\n\t"
        "prmt.b32 h0, %4, %5, q4m;\n\t"
        "prmt.b32 l1, %2, %3, q4mh;\n\t"
        "prmt.b32 h1, %4, %5, q4mh;\n\t"
        "prmt.b32 ve0, l0, h0, se0;\n\t"
        "prmt.b32 vo0, l0, h0, so0;\n\t"
        "prmt.b32 ve1, l1, h1, se1;\n\t"
        "prmt.b32 vo1, l1, h1, so1;\n\t"
        "mov.b32 {a0, a1}, ve0;\n\tmov.b32 {b0, b1}, %6;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, vo0;\n\tmov.b32 {b0, b1}, %7;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, ve1;\n\tmov.b32 {b0, b1}, %8;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, vo1;\n\tmov.b32 {b0, b1}, %9;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "}"
        : "+r"(sumi)
        : "r"(q4), "r"(T0), "r"(T1), "r"(T2), "r"(T3),
          "r"(u0.x), "r"(u1.x), "r"(u0.y), "r"(u1.y));
    return sumi;
}

template <bool USE_XMAD>
static __device__ __forceinline__ int dot_iq4_4_s16_sel(
        const uint32_t q4, const uint2 u0, const uint2 u1, int sumi) {
    if constexpr (USE_XMAD) {
        return dot_iq4_4_s16_xmad_ptx(q4, u0, u1, sumi);
    } else {
        return dot_iq4_4_s16_ptx(q4, u0, u1, sumi);
    }
}

static __device__ __forceinline__ int iq4_ls_hdr_m5(const uint2 hdr, const int kqs) {
    // kqs is a multiple of 4 in [0, 28], so (kqs/8)*8 + (kqs&4) == kqs.
    return (int) (((hdr.y >> kqs) & 0xFu) | (((hdr.x >> (16 + (kqs >> 1))) & 0x3u) << 4)) - 32;
}

// Stage X[tok] (2048 floats -> 64 q8_1 blocks) into 4352 B conflict-free int16x2 smem.
// Uses exact quantize_q8_1 rounding (d = amax/127, q = roundf(xi/d), ds.x rounded to half).
template <int NWARPS>
static __device__ __forceinline__ void stage_q16_smem_m5(
        uint2 s_q16[8][64], float s_d[64], const float * __restrict__ x, const int warp, const int lane) {
    for (int ib = warp; ib < 64; ib += NWARPS) {
        const float xi   = x[ib * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float d    = amax / 127.0f;
        const int   q    = amax == 0.0f ? 0 : (int) (int8_t) roundf(xi / d);
        const int   q_n1 = __shfl_down_sync(0xffffffffu, q, 1);
        const uint32_t q01 = ((uint32_t) (uint16_t) q) | ((uint32_t) (uint16_t) q_n1 << 16);
        const uint32_t q23 = __shfl_down_sync(0xffffffffu, q01, 2);
        if ((lane & 3) == 0) {
            s_q16[lane >> 2][ib] = make_uint2(q01, q23);
        }
        if (lane == 0) {
            s_d[ib] = __half2float(__float2half(d));
        }
    }
    __syncthreads();
}

template <int NWARPS, int MINB, bool PREFETCH>
static __global__ __launch_bounds__(NWARPS * 32, MINB) void k_iq4xs_gu_q81_m5(
        const char * __restrict__ src0_gate,
        const char * __restrict__ src0_up,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t M,
        const uint32_t nb01,
        const uint32_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const uint32_t n_used,
        const uint3 n_used_fd,
        const uint32_t r_per_cta,
        const int64_t ids_s1,
        const int gord) {
    __shared__ __align__(8) uint2 s_q16[8][64];
    __shared__ float s_d[64];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pair = gord ? blockIdx.x : blockIdx.y;
    const uint32_t gx_i = gord ? blockIdx.y : blockIdx.x;

    const uint2 tok_slot = fast_div_modulo(pair, n_used_fd);
    const uint32_t tok   = tok_slot.x;
    const uint32_t slot  = tok_slot.y;
    (void) n_used;

    stage_q16_smem_m5<NWARPS>(s_q16, s_d, src1 + (int64_t) tok * sty, warp, lane);

    const int kbx0   = lane >> 3;       // 0..3 (8 lanes/superblock, 4 superblocks/iter)
    const int kqs    = (lane & 7) << 2; // 0,4,..,28
    const int qs_off = 8 + kqs * 4;
    const int sb_off = kbx0 * IQ4XS_SB_BYTES;

    const int32_t exp_id = __ldg(ids + (int64_t) slot + (int64_t) tok * ids_s1);
    const int64_t e_off  = (int64_t) (uint32_t) exp_id * (int64_t) nb02 + sb_off;
    const char * ge = src0_gate + e_off;
    const char * ue = src0_up   + e_off;
    float * dp      = dst + (int64_t) slot * scd + (int64_t) tok * std_;

    const uint32_t r_beg = gx_i * r_per_cta;
    uint32_t r_end       = r_beg + r_per_cta;
    if (r_end > M) {
        r_end = M;
    }

    const int64_t step_b = (int64_t) NWARPS * (int64_t) nb01;
    uint32_t r = r_beg + (uint32_t) warp;
    const char * gp = ge + (int64_t) r * (int64_t) nb01;
    const char * up = ue + (int64_t) r * (int64_t) nb01;

    constexpr int SB4 = 4 * IQ4XS_SB_BYTES; // 544 B

    for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;

        if constexpr (PREFETCH) {
            const uint2 hg0  = __ldg((const uint2 *) gp);
            const uint2 qg0a = __ldg((const uint2 *) (gp + qs_off));
            const uint2 qg0b = __ldg((const uint2 *) (gp + qs_off + 8));
            const uint2 hu0  = __ldg((const uint2 *) up);
            const uint2 qu0a = __ldg((const uint2 *) (up + qs_off));
            const uint2 qu0b = __ldg((const uint2 *) (up + qs_off + 8));

            const uint2 hg1  = __ldg((const uint2 *) (gp + SB4));
            const uint2 qg1a = __ldg((const uint2 *) (gp + SB4 + qs_off));
            const uint2 qg1b = __ldg((const uint2 *) (gp + SB4 + qs_off + 8));
            const uint2 hu1  = __ldg((const uint2 *) (up + SB4));
            const uint2 qu1a = __ldg((const uint2 *) (up + SB4 + qs_off));
            const uint2 qu1b = __ldg((const uint2 *) (up + SB4 + qs_off + 8));

            {
                int sg = 0, su = 0;
                uint2 u0 = s_q16[0][lane], u1 = s_q16[4][lane];
                sg = dot_iq4_4_s16_ptx(qg0a.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu0a.x, u0, u1, su);
                u0 = s_q16[1][lane]; u1 = s_q16[5][lane];
                sg = dot_iq4_4_s16_ptx(qg0a.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu0a.y, u0, u1, su);
                u0 = s_q16[2][lane]; u1 = s_q16[6][lane];
                sg = dot_iq4_4_s16_ptx(qg0b.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu0b.x, u0, u1, su);
                u0 = s_q16[3][lane]; u1 = s_q16[7][lane];
                sg = dot_iq4_4_s16_ptx(qg0b.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu0b.y, u0, u1, su);
                const float dy = s_d[lane];
                const float dg = __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu))) * dy;
                const float du = __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu))) * dy;
                sg *= iq4_ls_hdr_m5(hg0, kqs);
                su *= iq4_ls_hdr_m5(hu0, kqs);
                acc_g += dg * (float) sg;
                acc_u += du * (float) su;
            }
            {
                const int ib = lane + 32;
                int sg = 0, su = 0;
                uint2 u0 = s_q16[0][ib], u1 = s_q16[4][ib];
                sg = dot_iq4_4_s16_ptx(qg1a.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu1a.x, u0, u1, su);
                u0 = s_q16[1][ib]; u1 = s_q16[5][ib];
                sg = dot_iq4_4_s16_ptx(qg1a.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu1a.y, u0, u1, su);
                u0 = s_q16[2][ib]; u1 = s_q16[6][ib];
                sg = dot_iq4_4_s16_ptx(qg1b.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu1b.x, u0, u1, su);
                u0 = s_q16[3][ib]; u1 = s_q16[7][ib];
                sg = dot_iq4_4_s16_ptx(qg1b.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qu1b.y, u0, u1, su);
                const float dy = s_d[ib];
                const float dg = __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu))) * dy;
                const float du = __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu))) * dy;
                sg *= iq4_ls_hdr_m5(hg1, kqs);
                su *= iq4_ls_hdr_m5(hu1, kqs);
                acc_g += dg * (float) sg;
                acc_u += du * (float) su;
            }
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int off = it * SB4;
                const int ib  = lane + it * 32;
                const uint2 hg  = __ldg((const uint2 *) (gp + off));
                const uint2 qga = __ldg((const uint2 *) (gp + off + qs_off));
                const uint2 qgb = __ldg((const uint2 *) (gp + off + qs_off + 8));
                const uint2 hu  = __ldg((const uint2 *) (up + off));
                const uint2 qua = __ldg((const uint2 *) (up + off + qs_off));
                const uint2 qub = __ldg((const uint2 *) (up + off + qs_off + 8));

                int sg = 0, su = 0;
                uint2 u0 = s_q16[0][ib], u1 = s_q16[4][ib];
                sg = dot_iq4_4_s16_ptx(qga.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qua.x, u0, u1, su);
                u0 = s_q16[1][ib]; u1 = s_q16[5][ib];
                sg = dot_iq4_4_s16_ptx(qga.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qua.y, u0, u1, su);
                u0 = s_q16[2][ib]; u1 = s_q16[6][ib];
                sg = dot_iq4_4_s16_ptx(qgb.x, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qub.x, u0, u1, su);
                u0 = s_q16[3][ib]; u1 = s_q16[7][ib];
                sg = dot_iq4_4_s16_ptx(qgb.y, u0, u1, sg);
                su = dot_iq4_4_s16_ptx(qub.y, u0, u1, su);

                const float dy = s_d[ib];
                const float dg = __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu))) * dy;
                const float du = __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu))) * dy;
                sg *= iq4_ls_hdr_m5(hg, kqs);
                su *= iq4_ls_hdr_m5(hu, kqs);
                acc_g += dg * (float) sg;
                acc_u += du * (float) su;
            }
        }

        acc_g = warp_reduce_sum<32, true>(acc_g);
        acc_u = warp_reduce_sum<32, true>(acc_u);
        if (lane == 0) {
            dp[r] = __fmul_rn(acc_u, iq4xs_silu(acc_g));
        }
    }
}

// -----------------------------------------------------------------------------
// W11_MOE_DEDUP (GGML_CUDA_IQ4XS_FAST=6): Inline smem exp_id dedup on top of M5.
//   - Launch-free (grid stays (n_pairs, gx) / (gx, n_pairs)), zero extra VRAM pool,
//     100% CUDA-graph capture-safe.
//   - Duplicate CTAs (exp_id seen at any pair < my_pair) exit after barrier 1.
//   - Unique CTAs quantize ONLY the n_utok distinct matching tokens (1 <= n_utok <= T),
//     read IQ4_XS gate+up weights ONCE, and write SwiGLU outputs for all matching pairs.
//   - MAX_T=4: 17,628 B smem (17,664 B aligned) -> MINB=5 (88,320 <= 98,304 B on sm_52).
//   - MAX_T=5: 21,984 B smem (22,016 B aligned) -> MINB=4 (88,064 <= 98,304 B on sm_52).
//   - Optional GGML_CUDA_IQ4XS_LOG_EU=1 (or N>1): 32 B device atomic counter for E[U].
// -----------------------------------------------------------------------------
template <int NWARPS>
static __device__ __forceinline__ void stage_q16_smem_m6_nosync(
        uint2 s_q16[8][64], float s_d[64], const float * __restrict__ x, const int warp, const int lane) {
    for (int ib = warp; ib < 64; ib += NWARPS) {
        const float xi   = x[ib * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float d    = amax / 127.0f;
        const int   q    = amax == 0.0f ? 0 : (int) (int8_t) roundf(xi / d);
        const int   q_n1 = __shfl_down_sync(0xffffffffu, q, 1);
        const uint32_t q01 = ((uint32_t) (uint16_t) q) | ((uint32_t) (uint16_t) q_n1 << 16);
        const uint32_t q23 = __shfl_down_sync(0xffffffffu, q01, 2);
        if ((lane & 3) == 0) {
            s_q16[lane >> 2][ib] = make_uint2(q01, q23);
        }
        if (lane == 0) {
            s_d[ib] = __half2float(__float2half(d));
        }
    }
}

static __device__ __forceinline__ void accum_iq4xs_tok_m6(
        const uint2 s_q16_t[8][64], const float s_d_t[64], const int ib,
        const uint2 qga, const uint2 qgb, const uint2 qua, const uint2 qub,
        const float dgf, const float duf, const int lsg, const int lsu,
        float & ag, float & au) {
    int sg = 0, su = 0;
    uint2 u0 = s_q16_t[0][ib], u1 = s_q16_t[4][ib];
    sg = dot_iq4_4_s16_ptx(qga.x, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qua.x, u0, u1, su);
    u0 = s_q16_t[1][ib]; u1 = s_q16_t[5][ib];
    sg = dot_iq4_4_s16_ptx(qga.y, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qua.y, u0, u1, su);
    u0 = s_q16_t[2][ib]; u1 = s_q16_t[6][ib];
    sg = dot_iq4_4_s16_ptx(qgb.x, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qub.x, u0, u1, su);
    u0 = s_q16_t[3][ib]; u1 = s_q16_t[7][ib];
    sg = dot_iq4_4_s16_ptx(qgb.y, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qub.y, u0, u1, su);
    const float dy = s_d_t[ib];
    const float dg = dgf * dy;
    const float du = duf * dy;
    sg *= lsg;
    su *= lsu;
    ag += dg * (float) sg;
    au += du * (float) su;
}

template <int NWARPS, int MINB, int MAX_T, int MAX_PAIRS = 64, bool PREFETCH_1TOK = true>
static __global__ __launch_bounds__(NWARPS * 32, MINB) void k_iq4xs_gu_q81_m6(
        const char * __restrict__ src0_gate,
        const char * __restrict__ src0_up,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t M,
        const uint32_t nb01,
        const uint32_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const uint32_t n_used,
        const uint3 n_used_fd,
        const uint32_t r_per_cta,
        const int64_t ids_s1,
        const int gord,
        unsigned long long * d_eu_stats) {
    static_assert(MAX_T >= 2 && MAX_T <= 5, "k_iq4xs_gu_q81_m6 supports MAX_T in [2, 5]");
    static_assert(MAX_PAIRS <= 64, "k_iq4xs_gu_q81_m6 ballot scan supports MAX_PAIRS <= 64");

    __shared__ __align__(8) uint2 s_q16[MAX_T][8][64];
    __shared__ float s_d[MAX_T][64];
    __shared__ float s_ag[NWARPS][MAX_T]; // lane-0 partial sums across it=0 -> it=1 (no extra barrier)
    __shared__ float s_au[NWARPS][MAX_T];
    __shared__ uint32_t s_hdr[3]; // [0] = n_match, [1] = n_utok, [2] = is_dup
    __shared__ uint32_t s_utok[MAX_T];
    __shared__ uint16_t s_match_pair[MAX_PAIRS];
    __shared__ uint8_t  s_match_ltok[MAX_PAIRS];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pair    = gord ? blockIdx.x : blockIdx.y;
    const uint32_t gx_i    = gord ? blockIdx.y : blockIdx.x;
    const uint32_t n_pairs = gord ? gridDim.x  : gridDim.y;

    const uint2 tok_slot = fast_div_modulo(pair, n_used_fd);
    const uint32_t tok   = tok_slot.x;
    const uint32_t slot  = tok_slot.y;
    (void) n_used;

    const int32_t exp_id = __ldg(ids + (int64_t) slot + (int64_t) tok * ids_s1);

    if (warp == 0) {
        uint32_t m0 = 0u, m1 = 0u;
        {
            const uint32_t p = (uint32_t) lane;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32u) {
            const uint32_t p = (uint32_t) lane + 32u;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint32_t earlier = (pair < 32u)
                ? (m0 & ((1u << pair) - 1u))
                : (m0 | (m1 & ((1u << (pair - 32u)) - 1u)));
            if (earlier != 0u) {
                s_hdr[2] = 1u;
            } else {
                uint32_t n_match = 0u;
                uint32_t n_utok  = 0u;
                uint64_t mm = ((uint64_t) m1 << 32) | (uint64_t) m0;
                while (mm != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) mm) - 1);
                    mm &= (mm - 1ULL);
                    const uint2 ts = fast_div_modulo(p, n_used_fd);
                    // p = tok * n_used + slot is monotonically non-decreasing in tok.
                    if (n_utok == 0u || s_utok[n_utok - 1u] != ts.x) {
                        s_utok[n_utok++] = ts.x;
                    }
                    s_match_pair[n_match] = (uint16_t) p;
                    s_match_ltok[n_match] = (uint8_t) (n_utok - 1u);
                    ++n_match;
                }
                s_hdr[0] = n_match;
                s_hdr[1] = n_utok;
                s_hdr[2] = 0u;
                if (d_eu_stats != nullptr && gx_i == 0u) {
                    atomicAdd(&d_eu_stats[0], 1ULL);
                    atomicAdd(&d_eu_stats[3], (unsigned long long) n_utok);
                }
            }
            if (d_eu_stats != nullptr && gx_i == 0u && pair == 0u) {
                atomicAdd(&d_eu_stats[1], (unsigned long long) n_pairs);
                atomicAdd(&d_eu_stats[2], 1ULL);
            }
        }
    }
    __syncthreads();
    if (s_hdr[2] != 0u) {
        return;
    }

    const uint32_t n_match = s_hdr[0];
    const uint32_t n_utok  = s_hdr[1];
    for (uint32_t t = 0u; t < n_utok; ++t) {
        stage_q16_smem_m6_nosync<NWARPS>(s_q16[t], s_d[t], src1 + (int64_t) s_utok[t] * sty, warp, lane);
    }
    __syncthreads();

    const int kbx0   = lane >> 3;
    const int kqs    = (lane & 7) << 2;
    const int qs_off = 8 + kqs * 4;
    const int sb_off = kbx0 * IQ4XS_SB_BYTES;

    const int64_t e_off = (int64_t) (uint32_t) exp_id * (int64_t) nb02 + sb_off;
    const char * ge = src0_gate + e_off;
    const char * ue = src0_up   + e_off;
    float * dp      = dst + (int64_t) slot * scd + (int64_t) tok * std_;

    const uint32_t r_beg = gx_i * r_per_cta;
    uint32_t r_end       = r_beg + r_per_cta;
    if (r_end > M) {
        r_end = M;
    }

    const int64_t step_b = (int64_t) NWARPS * (int64_t) nb01;
    uint32_t r = r_beg + (uint32_t) warp;
    const char * gp = ge + (int64_t) r * (int64_t) nb01;
    const char * up = ue + (int64_t) r * (int64_t) nb01;

    constexpr int SB4 = 4 * IQ4XS_SB_BYTES; // 544 B

    if (n_utok == 1u) {
        for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
            float acc_g = 0.0f;
            float acc_u = 0.0f;

            if constexpr (PREFETCH_1TOK) {
                const uint2 hg0  = __ldg((const uint2 *) gp);
                const uint2 qg0a = __ldg((const uint2 *) (gp + qs_off));
                const uint2 qg0b = __ldg((const uint2 *) (gp + qs_off + 8));
                const uint2 hu0  = __ldg((const uint2 *) up);
                const uint2 qu0a = __ldg((const uint2 *) (up + qs_off));
                const uint2 qu0b = __ldg((const uint2 *) (up + qs_off + 8));

                const uint2 hg1  = __ldg((const uint2 *) (gp + SB4));
                const uint2 qg1a = __ldg((const uint2 *) (gp + SB4 + qs_off));
                const uint2 qg1b = __ldg((const uint2 *) (gp + SB4 + qs_off + 8));
                const uint2 hu1  = __ldg((const uint2 *) (up + SB4));
                const uint2 qu1a = __ldg((const uint2 *) (up + SB4 + qs_off));
                const uint2 qu1b = __ldg((const uint2 *) (up + SB4 + qs_off + 8));

                accum_iq4xs_tok_m6(
                    s_q16[0], s_d[0], lane, qg0a, qg0b, qu0a, qu0b,
                    __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg0, kqs), iq4_ls_hdr_m5(hu0, kqs), acc_g, acc_u);
                accum_iq4xs_tok_m6(
                    s_q16[0], s_d[0], lane + 32, qg1a, qg1b, qu1a, qu1b,
                    __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg1, kqs), iq4_ls_hdr_m5(hu1, kqs), acc_g, acc_u);
            } else {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int off = it * SB4;
                    const uint2 hg  = __ldg((const uint2 *) (gp + off));
                    const uint2 qga = __ldg((const uint2 *) (gp + off + qs_off));
                    const uint2 qgb = __ldg((const uint2 *) (gp + off + qs_off + 8));
                    const uint2 hu  = __ldg((const uint2 *) (up + off));
                    const uint2 qua = __ldg((const uint2 *) (up + off + qs_off));
                    const uint2 qub = __ldg((const uint2 *) (up + off + qs_off + 8));

                    accum_iq4xs_tok_m6(
                        s_q16[0], s_d[0], lane + it * 32, qga, qgb, qua, qub,
                        __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu))),
                        __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu))),
                        iq4_ls_hdr_m5(hg, kqs), iq4_ls_hdr_m5(hu, kqs), acc_g, acc_u);
                }
            }

            acc_g = warp_reduce_sum<32, true>(acc_g);
            acc_u = warp_reduce_sum<32, true>(acc_u);
            if (lane == 0) {
                const float sv = __fmul_rn(acc_u, iq4xs_silu(acc_g));
                if (n_match == 1u) {
                    dp[r] = sv;
                } else {
                    for (uint32_t k = 0u; k < n_match; ++k) {
                        const uint2 ts = fast_div_modulo((uint32_t) s_match_pair[k], n_used_fd);
                        dst[(int64_t) ts.y * scd + (int64_t) ts.x * std_ + r] = sv;
                    }
                }
            }
        }
        return;
    }

    // n_utok in [2, MAX_T]: load each 4-SB weight half ONCE (12 regs), loop over n_utok
    // with #pragma unroll 1 and store lane-0 partial sums in s_ag/s_au (0 STACK, 0 STL/LDL).
    for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int off = it * SB4;
            const int ib  = lane + it * 32;
            const uint2 hg  = __ldg((const uint2 *) (gp + off));
            const uint2 qga = __ldg((const uint2 *) (gp + off + qs_off));
            const uint2 qgb = __ldg((const uint2 *) (gp + off + qs_off + 8));
            const uint2 hu  = __ldg((const uint2 *) (up + off));
            const uint2 qua = __ldg((const uint2 *) (up + off + qs_off));
            const uint2 qub = __ldg((const uint2 *) (up + off + qs_off + 8));
            const float dgf = __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu)));
            const float duf = __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu)));
            const int lsg   = iq4_ls_hdr_m5(hg, kqs);
            const int lsu   = iq4_ls_hdr_m5(hu, kqs);

#pragma unroll 1
            for (uint32_t t = 0u; t < n_utok; ++t) {
                float ag = 0.0f;
                float au = 0.0f;
                accum_iq4xs_tok_m6(s_q16[t], s_d[t], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag, au);
                ag = warp_reduce_sum<32, true>(ag);
                au = warp_reduce_sum<32, true>(au);
                if (lane == 0) {
                    if (it == 0) {
                        s_ag[warp][t] = ag;
                        s_au[warp][t] = au;
                    } else {
                        const float sv = __fmul_rn(s_au[warp][t] + au, iq4xs_silu(s_ag[warp][t] + ag));
                        for (uint32_t k = 0u; k < n_match; ++k) {
                            if ((uint32_t) s_match_ltok[k] == t) {
                                const uint2 ts = fast_div_modulo((uint32_t) s_match_pair[k], n_used_fd);
                                dst[(int64_t) ts.y * scd + (int64_t) ts.x * std_ + r] = sv;
                            }
                        }
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// W11_COOP_DEDUP (GGML_CUDA_IQ4XS_FAST=7): Row-partitioned cooperative dedup.
//   - Turns the (n_match - 1) duplicate CTAs into row-split helpers instead of
//     killing them -> 96/96 active CTAs (100% wave fill on 24 SMs x 4 blk/SM),
//     zero duplicate DRAM weight reads, and 1.00x load balance across n_match=1..4.
//   - chunk_id = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i) gives
//     contiguous row slabs across concurrent CTAs of the same expert.
//   - s_q16 padded to [65] -> 0 bank conflicts on BOTH STS.64 and LDS.64 (fixes
//     the 8-way STS.64 bank conflict in m5/m6).
//   - s_match_dp[64] + s_tok_off[MAX_T+1] eliminate fast_div_modulo, 64-bit IMAD,
//     and O(n_utok * n_match) scanning from the lane-0 store loop.
//   - Dedicated bit-exact register-resident paths for n_utok==1 (exact m5 PF1),
//     n_utok==2 (zero s_ag/s_au, 2x fewer shfls, optional PF2), and optional
//     n_utok==3 (REG3=true). Fallback uses s_ag/s_au (#pragma unroll 1).
//   - MAX_T=4: 18,472 B smem (18,688 B aligned -> 5 blk/SM fit).
//   - MAX_T=5: 22,956 B smem (23,040 B aligned -> 4 blk/SM fit).
// -----------------------------------------------------------------------------
template <int NWARPS>
static __device__ __forceinline__ void stage_q16_smem_m7_nosync(
        uint2 s_q16[8][65], float s_d[64], const float * __restrict__ x, const int warp, const int lane) {
    for (int ib = warp; ib < 64; ib += NWARPS) {
        const float xi   = x[ib * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float d    = amax / 127.0f;
        const int   q    = amax == 0.0f ? 0 : (int) (int8_t) roundf(xi / d);
        const int   q_n1 = __shfl_down_sync(0xffffffffu, q, 1);
        const uint32_t q01 = ((uint32_t) (uint16_t) q) | ((uint32_t) (uint16_t) q_n1 << 16);
        const uint32_t q23 = __shfl_down_sync(0xffffffffu, q01, 2);
        if ((lane & 3) == 0) {
            s_q16[lane >> 2][ib] = make_uint2(q01, q23);
        }
        if (lane == 0) {
            s_d[ib] = __half2float(__float2half(d));
        }
    }
}

template <bool USE_XMAD = false>
static __device__ __forceinline__ void accum_iq4xs_tok_m7(
        const uint2 s_q16_t[8][65], const float s_d_t[64], const int ib,
        const uint2 qga, const uint2 qgb, const uint2 qua, const uint2 qub,
        const float dgf, const float duf, const int lsg, const int lsu,
        float & ag, float & au) {
    int sg = 0, su = 0;
    uint2 u0 = s_q16_t[0][ib], u1 = s_q16_t[4][ib];
    sg = dot_iq4_4_s16_sel<USE_XMAD>(qga.x, u0, u1, sg);
    su = dot_iq4_4_s16_sel<USE_XMAD>(qua.x, u0, u1, su);
    u0 = s_q16_t[1][ib]; u1 = s_q16_t[5][ib];
    sg = dot_iq4_4_s16_sel<USE_XMAD>(qga.y, u0, u1, sg);
    su = dot_iq4_4_s16_sel<USE_XMAD>(qua.y, u0, u1, su);
    u0 = s_q16_t[2][ib]; u1 = s_q16_t[6][ib];
    sg = dot_iq4_4_s16_sel<USE_XMAD>(qgb.x, u0, u1, sg);
    su = dot_iq4_4_s16_sel<USE_XMAD>(qub.x, u0, u1, su);
    u0 = s_q16_t[3][ib]; u1 = s_q16_t[7][ib];
    sg = dot_iq4_4_s16_sel<USE_XMAD>(qgb.y, u0, u1, sg);
    su = dot_iq4_4_s16_sel<USE_XMAD>(qub.y, u0, u1, su);
    const float dy = s_d_t[ib];
    const float dg = dgf * dy;
    const float du = duf * dy;
    sg *= lsg;
    su *= lsu;
    ag += dg * (float) sg;
    au += du * (float) su;
}

// W11_M7_POLISH:
//   - Keeps s_q16[MAX_T][8][65] + s_d[MAX_T][64] in SMEM (faster than global/RO q16).
//   - `#pragma unroll 1` on EVERY s_match_dp[k][r] store loop (kills 16x unroll bloat).
//   - Streaming weights use ld_w_u2_m7<USE_CS> (.cs -> non-.CI LDG.E.64 on sm_52;
//     controlled by GGML_CUDA_IQ4XS_M7_CS=1 [default] vs 0 [__ldg control]).
//   - Fallback uses 2-pass gu=0,1 with #pragma unroll 1 over it=0,1 and scalar a0..a4 across
//     it=0 -> it=1 BEFORE warp_reduce_sum (s_ag only, drops s_au, 100% bit-exact vs m5).
template <bool USE_CS>
static __device__ __forceinline__ uint2 ld_w_u2_m7(const void * p) {
    if constexpr (USE_CS) {
        return ld_global_cs_u2(p);
    } else {
        return __ldg((const uint2 *) p);
    }
}

template <bool USE_XMAD = false>
static __device__ __forceinline__ void accum_iq4xs_half_gu_m7(
        const uint2 s_q16_t[8][65], const float s_d_t[64], const int ib,
        const uint2 qa, const uint2 qb, const float df, const int ls, float & acc) {
    int s = 0;
    s = dot_iq4_4_s16_sel<USE_XMAD>(qa.x, s_q16_t[0][ib], s_q16_t[4][ib], s);
    s = dot_iq4_4_s16_sel<USE_XMAD>(qa.y, s_q16_t[1][ib], s_q16_t[5][ib], s);
    s = dot_iq4_4_s16_sel<USE_XMAD>(qb.x, s_q16_t[2][ib], s_q16_t[6][ib], s);
    s = dot_iq4_4_s16_sel<USE_XMAD>(qb.y, s_q16_t[3][ib], s_q16_t[7][ib], s);
    acc += (df * s_d_t[ib]) * (float) (s * ls);
}

template <int NWARPS, int MINB, int MAX_T, int MAX_PAIRS = 64,
          bool PREFETCH_1TOK = true, bool PREFETCH_2TOK = true, bool REG_3TOK = false,
          bool USE_CS = true, bool USE_XMAD = false>
static __global__ __launch_bounds__(NWARPS * 32, MINB) void k_iq4xs_gu_q81_m7(
        const char * __restrict__ src0_gate,
        const char * __restrict__ src0_up,
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t M,
        const uint32_t nb01,
        const uint32_t nb02,
        const int64_t sty,
        const int64_t scd,
        const int64_t std_,
        const uint3 n_used_fd,
        const int64_t ids_s1,
        const int gord,
        unsigned long long * d_eu_stats) {
    static_assert(MAX_T >= 2 && MAX_T <= 5, "k_iq4xs_gu_q81_m7 supports MAX_T in [2, 5]");
    static_assert(MAX_PAIRS <= 64, "k_iq4xs_gu_q81_m7 ballot scan supports MAX_PAIRS <= 64");

    __shared__ __align__(8) uint2 s_q16[MAX_T][8][65];
    __shared__ float    s_d[MAX_T][64];
    __shared__ float *  s_match_dp[MAX_PAIRS];
    __shared__ float    s_ag[NWARPS][MAX_T]; // fallback reduced gate sums (same-lane-0 gate -> up)
    __shared__ uint32_t s_hdr[4]; // [0]=p_beg, [1]=p_end, [2]=n_match, [3]=n_utok
    __shared__ uint32_t s_utok[MAX_T];
    __shared__ uint8_t  s_tok_off[MAX_T + 1];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pair    = gord ? blockIdx.x : blockIdx.y;
    const uint32_t gx_i    = gord ? blockIdx.y : blockIdx.x;
    const uint32_t n_pairs = gord ? gridDim.x  : gridDim.y;
    const uint32_t gx      = gord ? gridDim.y  : gridDim.x;

    const uint2 tok_slot = fast_div_modulo(pair, n_used_fd);
    const int32_t exp_id = __ldg(ids + (int64_t) tok_slot.y + (int64_t) tok_slot.x * ids_s1);

    if (warp == 0) {
        uint32_t m0 = 0u, m1 = 0u;
        {
            const uint32_t p = (uint32_t) lane;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32u) {
            const uint32_t p = (uint32_t) lane + 32u;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint64_t mm           = ((uint64_t) m1 << 32) | (uint64_t) m0;
            const uint64_t earlier_mask = (1ULL << pair) - 1ULL; // pair < 64
            const uint32_t r_idx        = (uint32_t) __popcll(mm & earlier_mask);
            const uint32_t n_match      = (uint32_t) __popcll(mm);
            const uint32_t total_chunks = n_match * gx;
            const uint32_t chunk_id     = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i);
            const uint32_t n_wp         = (M + (uint32_t) NWARPS - 1u) / (uint32_t) NWARPS;
            const uint32_t p_beg        = (uint32_t) (((uint64_t) chunk_id * n_wp) / total_chunks);
            const uint32_t p_end        = (uint32_t) (((uint64_t) (chunk_id + 1u) * n_wp) / total_chunks);

            s_hdr[0] = p_beg;
            s_hdr[1] = p_end;
            s_hdr[2] = n_match;

            if (p_beg < p_end) {
                uint32_t nm     = 0u;
                uint32_t n_utok = 0u;
                uint64_t iter   = mm;
                while (iter != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) iter) - 1);
                    iter &= (iter - 1ULL);
                    const uint2 ts = fast_div_modulo(p, n_used_fd);
                    // p = tok * n_used + slot is monotonically non-decreasing in tok.
                    if (n_utok == 0u || s_utok[n_utok - 1u] != ts.x) {
                        s_tok_off[n_utok] = (uint8_t) nm;
                        s_utok[n_utok++]  = ts.x;
                    }
                    s_match_dp[nm++] = dst + (int64_t) ts.y * scd + (int64_t) ts.x * std_;
                }
                s_tok_off[n_utok] = (uint8_t) nm;
                s_hdr[3] = n_utok;
                if (d_eu_stats != nullptr && r_idx == 0u && gx_i == 0u) {
                    atomicAdd(&d_eu_stats[0], 1ULL);
                    atomicAdd(&d_eu_stats[3], (unsigned long long) n_utok);
                }
            } else {
                s_hdr[3] = 0u;
            }
            if (d_eu_stats != nullptr && gx_i == 0u && pair == 0u) {
                atomicAdd(&d_eu_stats[1], (unsigned long long) n_pairs);
                atomicAdd(&d_eu_stats[2], 1ULL);
            }
        }
    }
    __syncthreads();

    const uint32_t p_beg = s_hdr[0];
    const uint32_t p_end = s_hdr[1];
    if (p_beg >= p_end) {
        return;
    }

    const uint32_t n_match = s_hdr[2];
    const uint32_t n_utok  = s_hdr[3];
    for (uint32_t t = 0u; t < n_utok; ++t) {
        stage_q16_smem_m7_nosync<NWARPS>(s_q16[t], s_d[t], src1 + (int64_t) s_utok[t] * sty, warp, lane);
    }
    __syncthreads();

    const int kbx0   = lane >> 3;
    const int kqs    = (lane & 7) << 2;
    const int qs_off = 8 + kqs * 4;
    const int sb_off = kbx0 * IQ4XS_SB_BYTES;

    const int64_t e_off  = (int64_t) (uint32_t) exp_id * (int64_t) nb02 + sb_off;
    const uint32_t r_beg = p_beg * (uint32_t) NWARPS;
    uint32_t r_end       = p_end * (uint32_t) NWARPS;
    if (r_end > M) {
        r_end = M;
    }

    const int64_t step_b = (int64_t) NWARPS * (int64_t) nb01;
    uint32_t r           = r_beg + (uint32_t) warp;
    const char * gp      = (src0_gate + e_off) + (int64_t) r * (int64_t) nb01;
    const char * up      = (src0_up   + e_off) + (int64_t) r * (int64_t) nb01;

    constexpr int SB4 = 4 * IQ4XS_SB_BYTES; // 544 B

    if (n_utok == 1u) {
        float * const dp0 = s_match_dp[0];
        for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
            float acc_g = 0.0f;
            float acc_u = 0.0f;

            if constexpr (PREFETCH_1TOK) {
                const uint2 hg0  = ld_w_u2_m7<USE_CS>(gp);
                const uint2 qg0a = ld_w_u2_m7<USE_CS>(gp + qs_off);
                const uint2 qg0b = ld_w_u2_m7<USE_CS>(gp + qs_off + 8);
                const uint2 hu0  = ld_w_u2_m7<USE_CS>(up);
                const uint2 qu0a = ld_w_u2_m7<USE_CS>(up + qs_off);
                const uint2 qu0b = ld_w_u2_m7<USE_CS>(up + qs_off + 8);

                const uint2 hg1  = ld_w_u2_m7<USE_CS>(gp + SB4);
                const uint2 qg1a = ld_w_u2_m7<USE_CS>(gp + SB4 + qs_off);
                const uint2 qg1b = ld_w_u2_m7<USE_CS>(gp + SB4 + qs_off + 8);
                const uint2 hu1  = ld_w_u2_m7<USE_CS>(up + SB4);
                const uint2 qu1a = ld_w_u2_m7<USE_CS>(up + SB4 + qs_off);
                const uint2 qu1b = ld_w_u2_m7<USE_CS>(up + SB4 + qs_off + 8);

                accum_iq4xs_tok_m7<USE_XMAD>(
                    s_q16[0], s_d[0], lane, qg0a, qg0b, qu0a, qu0b,
                    __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg0, kqs), iq4_ls_hdr_m5(hu0, kqs), acc_g, acc_u);
                accum_iq4xs_tok_m7<USE_XMAD>(
                    s_q16[0], s_d[0], lane + 32, qg1a, qg1b, qu1a, qu1b,
                    __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg1, kqs), iq4_ls_hdr_m5(hu1, kqs), acc_g, acc_u);
            } else {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int off = it * SB4;
                    const uint2 hg  = ld_w_u2_m7<USE_CS>(gp + off);
                    const uint2 qga = ld_w_u2_m7<USE_CS>(gp + off + qs_off);
                    const uint2 qgb = ld_w_u2_m7<USE_CS>(gp + off + qs_off + 8);
                    const uint2 hu  = ld_w_u2_m7<USE_CS>(up + off);
                    const uint2 qua = ld_w_u2_m7<USE_CS>(up + off + qs_off);
                    const uint2 qub = ld_w_u2_m7<USE_CS>(up + off + qs_off + 8);
                    accum_iq4xs_tok_m7<USE_XMAD>(
                        s_q16[0], s_d[0], lane + it * 32, qga, qgb, qua, qub,
                        __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu))),
                        __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu))),
                        iq4_ls_hdr_m5(hg, kqs), iq4_ls_hdr_m5(hu, kqs), acc_g, acc_u);
                }
            }

            acc_g = warp_reduce_sum<32, true>(acc_g);
            acc_u = warp_reduce_sum<32, true>(acc_u);
            if (lane == 0) {
                const float sv = __fmul_rn(acc_u, iq4xs_silu(acc_g));
                if (n_match == 1u) {
                    dp0[r] = sv;
                } else {
#pragma unroll 1
                    for (uint32_t k = 0u; k < n_match; ++k) {
                        s_match_dp[k][r] = sv;
                    }
                }
            }
        }
        return;
    }

    if (n_utok == 2u) {
        const uint32_t k1 = s_tok_off[1];
        const uint32_t k2 = s_tok_off[2];
        for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
            float ag0 = 0.0f, au0 = 0.0f;
            float ag1 = 0.0f, au1 = 0.0f;

            if constexpr (PREFETCH_2TOK) {
                const uint2 hg0  = ld_w_u2_m7<USE_CS>(gp);
                const uint2 qg0a = ld_w_u2_m7<USE_CS>(gp + qs_off);
                const uint2 qg0b = ld_w_u2_m7<USE_CS>(gp + qs_off + 8);
                const uint2 hu0  = ld_w_u2_m7<USE_CS>(up);
                const uint2 qu0a = ld_w_u2_m7<USE_CS>(up + qs_off);
                const uint2 qu0b = ld_w_u2_m7<USE_CS>(up + qs_off + 8);

                const uint2 hg1  = ld_w_u2_m7<USE_CS>(gp + SB4);
                const uint2 qg1a = ld_w_u2_m7<USE_CS>(gp + SB4 + qs_off);
                const uint2 qg1b = ld_w_u2_m7<USE_CS>(gp + SB4 + qs_off + 8);
                const uint2 hu1  = ld_w_u2_m7<USE_CS>(up + SB4);
                const uint2 qu1a = ld_w_u2_m7<USE_CS>(up + SB4 + qs_off);
                const uint2 qu1b = ld_w_u2_m7<USE_CS>(up + SB4 + qs_off + 8);

                {
                    const float dgf = __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu)));
                    const float duf = __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu)));
                    const int lsg   = iq4_ls_hdr_m5(hg0, kqs);
                    const int lsu   = iq4_ls_hdr_m5(hu0, kqs);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[0], s_d[0], lane, qg0a, qg0b, qu0a, qu0b, dgf, duf, lsg, lsu, ag0, au0);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[1], s_d[1], lane, qg0a, qg0b, qu0a, qu0b, dgf, duf, lsg, lsu, ag1, au1);
                }
                {
                    const float dgf = __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu)));
                    const float duf = __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu)));
                    const int lsg   = iq4_ls_hdr_m5(hg1, kqs);
                    const int lsu   = iq4_ls_hdr_m5(hu1, kqs);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[0], s_d[0], lane + 32, qg1a, qg1b, qu1a, qu1b, dgf, duf, lsg, lsu, ag0, au0);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[1], s_d[1], lane + 32, qg1a, qg1b, qu1a, qu1b, dgf, duf, lsg, lsu, ag1, au1);
                }
            } else {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int off = it * SB4;
                    const int ib  = lane + it * 32;
                    const uint2 hg  = ld_w_u2_m7<USE_CS>(gp + off);
                    const uint2 qga = ld_w_u2_m7<USE_CS>(gp + off + qs_off);
                    const uint2 qgb = ld_w_u2_m7<USE_CS>(gp + off + qs_off + 8);
                    const uint2 hu  = ld_w_u2_m7<USE_CS>(up + off);
                    const uint2 qua = ld_w_u2_m7<USE_CS>(up + off + qs_off);
                    const uint2 qub = ld_w_u2_m7<USE_CS>(up + off + qs_off + 8);
                    const float dgf = __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu)));
                    const float duf = __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu)));
                    const int lsg   = iq4_ls_hdr_m5(hg, kqs);
                    const int lsu   = iq4_ls_hdr_m5(hu, kqs);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[0], s_d[0], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag0, au0);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[1], s_d[1], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag1, au1);
                }
            }

            ag0 = warp_reduce_sum<32, true>(ag0);
            au0 = warp_reduce_sum<32, true>(au0);
            ag1 = warp_reduce_sum<32, true>(ag1);
            au1 = warp_reduce_sum<32, true>(au1);
            if (lane == 0) {
                const float sv0 = __fmul_rn(au0, iq4xs_silu(ag0));
                const float sv1 = __fmul_rn(au1, iq4xs_silu(ag1));
#pragma unroll 1
                for (uint32_t k = 0u; k < k1; ++k) s_match_dp[k][r] = sv0;
#pragma unroll 1
                for (uint32_t k = k1; k < k2; ++k) s_match_dp[k][r] = sv1;
            }
        }
        return;
    }

    if constexpr (REG_3TOK) {
        if (n_utok == 3u) {
            const uint32_t k1 = s_tok_off[1];
            const uint32_t k2 = s_tok_off[2];
            const uint32_t k3 = s_tok_off[3];
            for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
                float ag0 = 0.0f, au0 = 0.0f;
                float ag1 = 0.0f, au1 = 0.0f;
                float ag2 = 0.0f, au2 = 0.0f;
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int off = it * SB4;
                    const int ib  = lane + it * 32;
                    const uint2 hg  = ld_w_u2_m7<USE_CS>(gp + off);
                    const uint2 qga = ld_w_u2_m7<USE_CS>(gp + off + qs_off);
                    const uint2 qgb = ld_w_u2_m7<USE_CS>(gp + off + qs_off + 8);
                    const uint2 hu  = ld_w_u2_m7<USE_CS>(up + off);
                    const uint2 qua = ld_w_u2_m7<USE_CS>(up + off + qs_off);
                    const uint2 qub = ld_w_u2_m7<USE_CS>(up + off + qs_off + 8);
                    const float dgf = __half2float(__ushort_as_half((unsigned short) (hg.x & 0xFFFFu)));
                    const float duf = __half2float(__ushort_as_half((unsigned short) (hu.x & 0xFFFFu)));
                    const int lsg   = iq4_ls_hdr_m5(hg, kqs);
                    const int lsu   = iq4_ls_hdr_m5(hu, kqs);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[0], s_d[0], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag0, au0);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[1], s_d[1], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag1, au1);
                    accum_iq4xs_tok_m7<USE_XMAD>(s_q16[2], s_d[2], ib, qga, qgb, qua, qub, dgf, duf, lsg, lsu, ag2, au2);
                }
                ag0 = warp_reduce_sum<32, true>(ag0); au0 = warp_reduce_sum<32, true>(au0);
                ag1 = warp_reduce_sum<32, true>(ag1); au1 = warp_reduce_sum<32, true>(au1);
                ag2 = warp_reduce_sum<32, true>(ag2); au2 = warp_reduce_sum<32, true>(au2);
                if (lane == 0) {
                    const float sv0 = __fmul_rn(au0, iq4xs_silu(ag0));
                    const float sv1 = __fmul_rn(au1, iq4xs_silu(ag1));
                    const float sv2 = __fmul_rn(au2, iq4xs_silu(ag2));
#pragma unroll 1
                    for (uint32_t k = 0u; k < k1; ++k) s_match_dp[k][r] = sv0;
#pragma unroll 1
                    for (uint32_t k = k1; k < k2; ++k) s_match_dp[k][r] = sv1;
#pragma unroll 1
                    for (uint32_t k = k2; k < k3; ++k) s_match_dp[k][r] = sv2;
                }
            }
            return;
        }
    }

    // Fallback (n_utok >= 3 when !REG_3TOK, or >= 4 when REG_3TOK):
    // 2-pass gu=0,1 with #pragma unroll 1 over it=0,1 (3x uint2 live at once) and
    // 5 scalar float regs a0..a4 BEFORE warp_reduce_sum -> 100% bit-exact vs m5,
    // weights loaded ONCE per row, s_ag only (no s_au), STACK:0 across all 16/16!
    for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
#pragma unroll 1
        for (int gu = 0; gu < 2; ++gu) {
            const char * wp = gu ? up : gp;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int off  = it * SB4;
                const int ib   = lane + it * 32;
                const uint2 h  = ld_w_u2_m7<USE_CS>(wp + off);
                const uint2 qa = ld_w_u2_m7<USE_CS>(wp + off + qs_off);
                const uint2 qb = ld_w_u2_m7<USE_CS>(wp + off + qs_off + 8);
                const float df = __half2float(__ushort_as_half((unsigned short) (h.x & 0xFFFFu)));
                const int ls   = iq4_ls_hdr_m5(h, kqs);
                accum_iq4xs_half_gu_m7<USE_XMAD>(s_q16[0], s_d[0], ib, qa, qb, df, ls, a0);
                accum_iq4xs_half_gu_m7<USE_XMAD>(s_q16[1], s_d[1], ib, qa, qb, df, ls, a1);
                accum_iq4xs_half_gu_m7<USE_XMAD>(s_q16[2], s_d[2], ib, qa, qb, df, ls, a2);
                if (n_utok > 3u) {
                    accum_iq4xs_half_gu_m7<USE_XMAD>(s_q16[3], s_d[3], ib, qa, qb, df, ls, a3);
                }
                if constexpr (MAX_T >= 5) {
                    if (n_utok > 4u) {
                        accum_iq4xs_half_gu_m7<USE_XMAD>(s_q16[4], s_d[4], ib, qa, qb, df, ls, a4);
                    }
                }
            }

            auto finish = [&](uint32_t t, float val) {
                val = warp_reduce_sum<32, true>(val);
                if (lane == 0) {
                    if (gu == 0) {
                        s_ag[warp][t] = val;
                    } else {
                        const float sv    = __fmul_rn(val, iq4xs_silu(s_ag[warp][t]));
                        const uint32_t kb = s_tok_off[t];
                        const uint32_t ke = s_tok_off[t + 1u];
#pragma unroll 1
                        for (uint32_t k = kb; k < ke; ++k) {
                            s_match_dp[k][r] = sv;
                        }
                    }
                }
            };
            finish(0u, a0);
            finish(1u, a1);
            finish(2u, a2);
            if (n_utok > 3u) finish(3u, a3);
            if constexpr (MAX_T >= 5) {
                if (n_utok > 4u) finish(4u, a4);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// W11_COOP_V3 (GGML_CUDA_IQ4XS_FAST=8): Pre-quantized src1 + ultra-compact
// row-partitioned cooperative dedup (1 BAR.SYNC, ~700 B smem, 100% bit-exact vs m5).
//   - k_iq4xs_quant_src1 quantizes all T<=5 tokens ONCE into ctx.pool()
//     (4,352 B/tok; 17.4 KB for T=4, 21.7 KB for T=5 — fits 24 KB RO cache & 3 MB L2).
//   - Layout q16[8][64] gives 100% coalesced 256 B reads across ib=lane / lane+32.
//   - k_iq4xs_gu_q81_m8 eliminates 154 redundant stage_q16 quantizations, removes
//     22 KB s_q16 smem, kills 16x s_match_dp unroll via #pragma unroll 1, decodes each
//     weight word ONCE with decode_iq4_4_s16(), and accumulates gate(it=0,1) -> s_ag
//     then up(it=0,1) -> SwiGLU (exact same it0+it1 order as m5 for ALL n_utok!).
// -----------------------------------------------------------------------------
struct __align__(16) q16_tok_m8 {
    uint2 q16[8][64]; // 4,096 B: coalesced across ib=lane / lane+32
    float d[64];      //   256 B: __half2float(__float2half(amax / 127.0f))
};
static_assert(sizeof(q16_tok_m8) == 4352, "q16_tok_m8 must be 4352 bytes");

// grid=(8, T, 1), block=256 (8 warps, 1 ib/warp -> zero loop, zero barrier, zero smem)
static __global__ __launch_bounds__(256, 4) void k_iq4xs_quant_src1(
        const float * __restrict__ src1,
        q16_tok_m8 * __restrict__ dst_q,
        const int64_t sty) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int ib   = (int) blockIdx.x * 8 + warp;
    const int tok  = (int) blockIdx.y;

    const float xi   = src1[(int64_t) tok * sty + ib * QK8_1 + lane];
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float d    = amax / 127.0f;
    const int   q    = amax == 0.0f ? 0 : (int) (int8_t) roundf(xi / d);
    const int   q_n1 = __shfl_down_sync(0xffffffffu, q, 1);
    const uint32_t q01 = ((uint32_t) (uint16_t) q) | ((uint32_t) (uint16_t) q_n1 << 16);
    const uint32_t q23 = __shfl_down_sync(0xffffffffu, q01, 2);
    if ((lane & 3) == 0) {
        dst_q[tok].q16[lane >> 2][ib] = make_uint2(q01, q23);
    }
    if (lane == 0) {
        dst_q[tok].d[ib] = __half2float(__float2half(d));
    }
}

static __device__ __forceinline__ void decode_iq4_4_s16_m8(
        const uint32_t q4, uint32_t & ve0, uint32_t & vo0, uint32_t & ve1, uint32_t & vo1) {
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;
    asm("{\n\t"
        ".reg .u32 q4m, q4mh, me, mo, me4, mo4, se, so, seh, soh, l0, h0, l1, h1;\n\t"
        "and.b32 q4m, %4, 0x77777777;\n\t"
        "shr.u32 q4mh, q4m, 16;\n\t"
        "and.b32 me, %4, 0x08080808;\n\t"
        "and.b32 mo, %4, 0x80808080;\n\t"
        "shr.u32 me, me, 1;\n\t"
        "shr.u32 mo, mo, 5;\n\t"
        "shl.b32 me4, me, 4;\n\t"
        "shl.b32 mo4, mo, 4;\n\t"
        "lop3.b32 se, me, me4, 0xA280A280, 0xFE;\n\t"
        "lop3.b32 so, mo, mo4, 0xB391B391, 0xFE;\n\t"
        "shr.u32 seh, se, 16;\n\t"
        "shr.u32 soh, so, 16;\n\t"
        "prmt.b32 l0, %5, %6, q4m;\n\t"
        "prmt.b32 h0, %7, %8, q4m;\n\t"
        "prmt.b32 l1, %5, %6, q4mh;\n\t"
        "prmt.b32 h1, %7, %8, q4mh;\n\t"
        "prmt.b32 %0, l0, h0, se;\n\t"
        "prmt.b32 %1, l0, h0, so;\n\t"
        "prmt.b32 %2, l1, h1, seh;\n\t"
        "prmt.b32 %3, l1, h1, soh;\n\t"
        "}"
        : "=r"(ve0), "=r"(vo0), "=r"(ve1), "=r"(vo1)
        : "r"(q4), "r"(T0), "r"(T1), "r"(T2), "r"(T3));
}

static __device__ __forceinline__ int dot_decoded_s16_m8(
        const uint32_t ve0, const uint32_t vo0, const uint32_t ve1, const uint32_t vo1,
        const uint2 u0, const uint2 u1, int sumi) {
    asm("{\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        "mov.b32 {a0, a1}, %1;\n\tmov.b32 {b0, b1}, %5;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, %2;\n\tmov.b32 {b0, b1}, %6;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, %3;\n\tmov.b32 {b0, b1}, %7;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mov.b32 {a0, a1}, %4;\n\tmov.b32 {b0, b1}, %8;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "}"
        : "+r"(sumi)
        : "r"(ve0), "r"(vo0), "r"(ve1), "r"(vo1),
          "r"(u0.x), "r"(u1.x), "r"(u0.y), "r"(u1.y));
    return sumi;
}

static __device__ __forceinline__ void accum_iq4xs_1tok_m8(
        const q16_tok_m8 * __restrict__ qt, const int ib,
        const uint2 qga, const uint2 qgb, const uint2 qua, const uint2 qub,
        const float dgf, const float duf, const int lsg, const int lsu,
        float & ag, float & au) {
    int sg = 0, su = 0;
    uint2 u0 = __ldg(&qt->q16[0][ib]), u1 = __ldg(&qt->q16[4][ib]);
    sg = dot_iq4_4_s16_ptx(qga.x, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qua.x, u0, u1, su);
    u0 = __ldg(&qt->q16[1][ib]); u1 = __ldg(&qt->q16[5][ib]);
    sg = dot_iq4_4_s16_ptx(qga.y, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qua.y, u0, u1, su);
    u0 = __ldg(&qt->q16[2][ib]); u1 = __ldg(&qt->q16[6][ib]);
    sg = dot_iq4_4_s16_ptx(qgb.x, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qub.x, u0, u1, su);
    u0 = __ldg(&qt->q16[3][ib]); u1 = __ldg(&qt->q16[7][ib]);
    sg = dot_iq4_4_s16_ptx(qgb.y, u0, u1, sg);
    su = dot_iq4_4_s16_ptx(qub.y, u0, u1, su);
    const float dy = __ldg(&qt->d[ib]);
    ag += (dgf * dy) * (float) (sg * lsg);
    au += (duf * dy) * (float) (su * lsu);
}

// W11_COOP_V31_IQ4XS: streaming weight loads (.cs -> non-.CI LDG.E.64 on sm_52),
// single-pass hoisted n_utok==1 & n_utok==2 (0 s_ag), and 6x-hoisted >=3 fallback.
template <bool CS>
static __device__ __forceinline__ uint2 ld_w_u2_m8(const void * p) {
    if constexpr (CS) {
        return ld_global_cs_u2(p);
    } else {
        return __ldg((const uint2 *) p);
    }
}

// Decodes qgw FIRST (4 regs), dots t=0,1, then decodes quw reusing the same 4 regs
// to keep REG<=64 with STACK:0 at MINB=4 on sm_52. Exact same FP32 order as m5.
static __device__ __forceinline__ void accum_iq4xs_2tok_half_m8(
        const q16_tok_m8 * __restrict__ qt0,
        const q16_tok_m8 * __restrict__ qt1,
        const int ib,
        const uint2 qga, const uint2 qgb, const uint2 qua, const uint2 qub,
        const float dgf, const float duf, const int lsg, const int lsu,
        float & ag0, float & au0, float & ag1, float & au1) {
    int sg0 = 0, su0 = 0, sg1 = 0, su1 = 0;
    auto step = [&](const uint32_t qgw, const uint32_t quw, const int j) {
        const uint2 a0 = __ldg(&qt0->q16[j][ib]), a1 = __ldg(&qt0->q16[j + 4][ib]);
        const uint2 b0 = __ldg(&qt1->q16[j][ib]), b1 = __ldg(&qt1->q16[j + 4][ib]);
        uint32_t v0, v1, v2, v3;
        decode_iq4_4_s16_m8(qgw, v0, v1, v2, v3);
        sg0 = dot_decoded_s16_m8(v0, v1, v2, v3, a0, a1, sg0);
        sg1 = dot_decoded_s16_m8(v0, v1, v2, v3, b0, b1, sg1);
        decode_iq4_4_s16_m8(quw, v0, v1, v2, v3);
        su0 = dot_decoded_s16_m8(v0, v1, v2, v3, a0, a1, su0);
        su1 = dot_decoded_s16_m8(v0, v1, v2, v3, b0, b1, su1);
    };
    step(qga.x, qua.x, 0);
    step(qga.y, qua.y, 1);
    step(qgb.x, qub.x, 2);
    step(qgb.y, qub.y, 3);
    const float dy0 = __ldg(&qt0->d[ib]);
    const float dy1 = __ldg(&qt1->d[ib]);
    ag0 += (dgf * dy0) * (float) (sg0 * lsg);
    au0 += (duf * dy0) * (float) (su0 * lsu);
    ag1 += (dgf * dy1) * (float) (sg1 * lsg);
    au1 += (duf * dy1) * (float) (su1 * lsu);
}

template <int NWARPS, int MINB, int MAX_T, int MAX_PAIRS = 64,
          bool CS = true, bool SINGLE_2 = true, bool UNROLL_J3 = false>
static __global__ __launch_bounds__(NWARPS * 32, MINB) void k_iq4xs_gu_q81_m8(
        const char * __restrict__ src0_gate,
        const char * __restrict__ src0_up,
        const q16_tok_m8 * __restrict__ q_all,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t M,
        const uint32_t nb01,
        const uint32_t nb02,
        const int64_t scd,
        const int64_t std_,
        const uint3 n_used_fd,
        const int64_t ids_s1,
        const int gord,
        unsigned long long * d_eu_stats) {
    static_assert(MAX_T >= 2 && MAX_T <= 5, "k_iq4xs_gu_q81_m8 supports MAX_T in [2, 5]");
    static_assert(MAX_PAIRS <= 64, "k_iq4xs_gu_q81_m8 ballot scan supports MAX_PAIRS <= 64");

    __shared__ float *            s_match_dp[MAX_PAIRS]; // 512 B
    __shared__ const q16_tok_m8 * s_qt[MAX_T];           // 32-40 B
    __shared__ float              s_ag[NWARPS][MAX_T];   // 128-160 B (same-lane-0 gate -> up)
    __shared__ uint32_t           s_hdr[4];              // 16 B: [0]=p_beg,[1]=p_end,[2]=n_match,[3]=n_utok
    __shared__ uint8_t            s_utok[MAX_T];         // 4-5 B
    __shared__ uint8_t            s_tok_off[MAX_T + 1];  // 5-6 B

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pair    = gord ? blockIdx.x : blockIdx.y;
    const uint32_t gx_i    = gord ? blockIdx.y : blockIdx.x;
    const uint32_t n_pairs = gord ? gridDim.x  : gridDim.y;
    const uint32_t gx      = gord ? gridDim.y  : gridDim.x;

    const uint2 tok_slot = fast_div_modulo(pair, n_used_fd);
    const int32_t exp_id = __ldg(ids + (int64_t) tok_slot.y + (int64_t) tok_slot.x * ids_s1);

    if (warp == 0) {
        uint32_t m0 = 0u, m1 = 0u;
        {
            const uint32_t p = (uint32_t) lane;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32u) {
            const uint32_t p = (uint32_t) lane + 32u;
            bool eq = false;
            if (p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + (int64_t) ts.x * ids_s1) == exp_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint64_t mm           = ((uint64_t) m1 << 32) | (uint64_t) m0;
            const uint64_t earlier_mask = (1ULL << pair) - 1ULL; // pair < 64
            const uint32_t r_idx        = (uint32_t) __popcll(mm & earlier_mask);
            const uint32_t n_match      = (uint32_t) __popcll(mm);
            const uint32_t total_chunks = n_match * gx;
            const uint32_t chunk_id     = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i);
            const uint32_t n_wp         = (M + (uint32_t) NWARPS - 1u) / (uint32_t) NWARPS;
            const uint32_t p_beg        = (uint32_t) (((uint64_t) chunk_id * n_wp) / total_chunks);
            const uint32_t p_end        = (uint32_t) (((uint64_t) (chunk_id + 1u) * n_wp) / total_chunks);

            s_hdr[0] = p_beg;
            s_hdr[1] = p_end;
            s_hdr[2] = n_match;

            if (p_beg < p_end) {
                uint32_t nm     = 0u;
                uint32_t n_utok = 0u;
                uint64_t iter   = mm;
                while (iter != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) iter) - 1);
                    iter &= (iter - 1ULL);
                    const uint2 ts = fast_div_modulo(p, n_used_fd);
                    if (n_utok == 0u || s_utok[n_utok - 1u] != (uint8_t) ts.x) {
                        s_tok_off[n_utok] = (uint8_t) nm;
                        s_utok[n_utok]    = (uint8_t) ts.x;
                        s_qt[n_utok]      = q_all + ts.x;
                        ++n_utok;
                    }
                    s_match_dp[nm++] = dst + (int64_t) ts.y * scd + (int64_t) ts.x * std_;
                }
                s_tok_off[n_utok] = (uint8_t) nm;
                s_hdr[3] = n_utok;
                if (d_eu_stats != nullptr && r_idx == 0u && gx_i == 0u) {
                    atomicAdd(&d_eu_stats[0], 1ULL);
                    atomicAdd(&d_eu_stats[3], (unsigned long long) n_utok);
                }
            } else {
                s_hdr[3] = 0u;
            }
            if (d_eu_stats != nullptr && gx_i == 0u && pair == 0u) {
                atomicAdd(&d_eu_stats[1], (unsigned long long) n_pairs);
                atomicAdd(&d_eu_stats[2], 1ULL);
            }
        }
    }
    __syncthreads(); // SINGLE BAR.SYNC in entire kernel!

    if (s_hdr[0] >= s_hdr[1]) {
        return;
    }

    const int kbx0       = lane >> 3;
    const int kqs        = (lane & 7) << 2;
    const int qs_off     = 8 + kqs * 4;
    const int sb_off     = kbx0 * IQ4XS_SB_BYTES;
    const int64_t e_off  = (int64_t) (uint32_t) exp_id * (int64_t) nb02 + sb_off;
    const uint32_t r_beg = s_hdr[0] * (uint32_t) NWARPS;
    uint32_t r_end       = s_hdr[1] * (uint32_t) NWARPS;
    if (r_end > M) {
        r_end = M;
    }
    const int64_t step_b = (int64_t) NWARPS * (int64_t) nb01;
    uint32_t r           = r_beg + (uint32_t) warp;
    const char * gp      = (src0_gate + e_off) + (int64_t) r * (int64_t) nb01;
    const char * up      = (src0_up   + e_off) + (int64_t) r * (int64_t) nb01;
    constexpr int SB4    = 4 * IQ4XS_SB_BYTES;
    const uint32_t n_utok = s_hdr[3];

    if (n_utok == 1u) {
        const q16_tok_m8 * qt0 = s_qt[0];
        for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
            const uint2 hg0  = ld_w_u2_m8<CS>(gp);
            const uint2 qg0a = ld_w_u2_m8<CS>(gp + qs_off);
            const uint2 qg0b = ld_w_u2_m8<CS>(gp + qs_off + 8);
            const uint2 hu0  = ld_w_u2_m8<CS>(up);
            const uint2 qu0a = ld_w_u2_m8<CS>(up + qs_off);
            const uint2 qu0b = ld_w_u2_m8<CS>(up + qs_off + 8);

            const uint2 hg1  = ld_w_u2_m8<CS>(gp + SB4);
            const uint2 qg1a = ld_w_u2_m8<CS>(gp + SB4 + qs_off);
            const uint2 qg1b = ld_w_u2_m8<CS>(gp + SB4 + qs_off + 8);
            const uint2 hu1  = ld_w_u2_m8<CS>(up + SB4);
            const uint2 qu1a = ld_w_u2_m8<CS>(up + SB4 + qs_off);
            const uint2 qu1b = ld_w_u2_m8<CS>(up + SB4 + qs_off + 8);

            float ag = 0.0f, au = 0.0f;
            accum_iq4xs_1tok_m8(
                qt0, lane, qg0a, qg0b, qu0a, qu0b,
                __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu))),
                iq4_ls_hdr_m5(hg0, kqs), iq4_ls_hdr_m5(hu0, kqs), ag, au);
            accum_iq4xs_1tok_m8(
                qt0, lane + 32, qg1a, qg1b, qu1a, qu1b,
                __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu))),
                iq4_ls_hdr_m5(hg1, kqs), iq4_ls_hdr_m5(hu1, kqs), ag, au);
            ag = warp_reduce_sum<32, true>(ag);
            au = warp_reduce_sum<32, true>(au);
            if (lane == 0) {
                const float sv = __fmul_rn(au, iq4xs_silu(ag));
                const uint32_t nm = s_hdr[2];
                if (nm == 1u) {
                    s_match_dp[0][r] = sv;
                } else {
#pragma unroll 1
                    for (uint32_t k = 0u; k < nm; ++k) {
                        s_match_dp[k][r] = sv;
                    }
                }
            }
        }
        return;
    }

    if constexpr (SINGLE_2) {
        if (n_utok == 2u) {
            const q16_tok_m8 * qt0 = s_qt[0];
            const q16_tok_m8 * qt1 = s_qt[1];
            for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
                const uint2 hg0  = ld_w_u2_m8<CS>(gp);
                const uint2 qg0a = ld_w_u2_m8<CS>(gp + qs_off);
                const uint2 qg0b = ld_w_u2_m8<CS>(gp + qs_off + 8);
                const uint2 hu0  = ld_w_u2_m8<CS>(up);
                const uint2 qu0a = ld_w_u2_m8<CS>(up + qs_off);
                const uint2 qu0b = ld_w_u2_m8<CS>(up + qs_off + 8);

                const uint2 hg1  = ld_w_u2_m8<CS>(gp + SB4);
                const uint2 qg1a = ld_w_u2_m8<CS>(gp + SB4 + qs_off);
                const uint2 qg1b = ld_w_u2_m8<CS>(gp + SB4 + qs_off + 8);
                const uint2 hu1  = ld_w_u2_m8<CS>(up + SB4);
                const uint2 qu1a = ld_w_u2_m8<CS>(up + SB4 + qs_off);
                const uint2 qu1b = ld_w_u2_m8<CS>(up + SB4 + qs_off + 8);

                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                accum_iq4xs_2tok_half_m8(
                    qt0, qt1, lane, qg0a, qg0b, qu0a, qu0b,
                    __half2float(__ushort_as_half((unsigned short) (hg0.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu0.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg0, kqs), iq4_ls_hdr_m5(hu0, kqs),
                    ag0, au0, ag1, au1);
                accum_iq4xs_2tok_half_m8(
                    qt0, qt1, lane + 32, qg1a, qg1b, qu1a, qu1b,
                    __half2float(__ushort_as_half((unsigned short) (hg1.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short) (hu1.x & 0xFFFFu))),
                    iq4_ls_hdr_m5(hg1, kqs), iq4_ls_hdr_m5(hu1, kqs),
                    ag0, au0, ag1, au1);
                ag0 = warp_reduce_sum<32, true>(ag0);
                au0 = warp_reduce_sum<32, true>(au0);
                ag1 = warp_reduce_sum<32, true>(ag1);
                au1 = warp_reduce_sum<32, true>(au1);
                if (lane == 0) {
                    const float sv0 = __fmul_rn(au0, iq4xs_silu(ag0));
                    const float sv1 = __fmul_rn(au1, iq4xs_silu(ag1));
                    const uint32_t k1 = s_tok_off[1];
                    const uint32_t k2 = s_tok_off[2];
#pragma unroll 1
                    for (uint32_t k = 0u; k < k1; ++k) {
                        s_match_dp[k][r] = sv0;
                    }
#pragma unroll 1
                    for (uint32_t k = k1; k < k2; ++k) {
                        s_match_dp[k][r] = sv1;
                    }
                }
            }
            return;
        }
    }

    for (; r < r_end; r += NWARPS, gp += step_b, up += step_b) {
#pragma unroll 1
        for (int gu = 0; gu < 2; ++gu) {
            const char * wp = gu ? up : gp;
            // Hoist all 6x 8B weight loads (it=0 + it=1) up front per gu pass!
            const uint2 h0  = ld_w_u2_m8<CS>(wp);
            const uint2 q0a = ld_w_u2_m8<CS>(wp + qs_off);
            const uint2 q0b = ld_w_u2_m8<CS>(wp + qs_off + 8);
            const uint2 h1  = ld_w_u2_m8<CS>(wp + SB4);
            const uint2 q1a = ld_w_u2_m8<CS>(wp + SB4 + qs_off);
            const uint2 q1b = ld_w_u2_m8<CS>(wp + SB4 + qs_off + 8);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
            auto eval_half = [&](const uint2 h, const uint2 qa, const uint2 qb, const int ib) {
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
                if constexpr (UNROLL_J3) {
                    auto step = [&](const uint32_t qw, const int j) {
                        uint32_t v0, v1, v2, v3;
                        decode_iq4_4_s16_m8(qw, v0, v1, v2, v3);
                        s0 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[0]->q16[j][ib]), __ldg(&s_qt[0]->q16[j + 4][ib]), s0);
                        s1 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[1]->q16[j][ib]), __ldg(&s_qt[1]->q16[j + 4][ib]), s1);
                        if (n_utok > 2u) s2 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[2]->q16[j][ib]), __ldg(&s_qt[2]->q16[j + 4][ib]), s2);
                        if (n_utok > 3u) s3 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[3]->q16[j][ib]), __ldg(&s_qt[3]->q16[j + 4][ib]), s3);
                        if constexpr (MAX_T >= 5) {
                            if (n_utok > 4u) s4 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[4]->q16[j][ib]), __ldg(&s_qt[4]->q16[j + 4][ib]), s4);
                        }
                    };
                    step(qa.x, 0); step(qa.y, 1); step(qb.x, 2); step(qb.y, 3);
                } else {
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t qw = (j == 0) ? qa.x : ((j == 1) ? qa.y : ((j == 2) ? qb.x : qb.y));
                        uint32_t v0, v1, v2, v3;
                        decode_iq4_4_s16_m8(qw, v0, v1, v2, v3);
                        s0 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[0]->q16[j][ib]), __ldg(&s_qt[0]->q16[j + 4][ib]), s0);
                        s1 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[1]->q16[j][ib]), __ldg(&s_qt[1]->q16[j + 4][ib]), s1);
                        if (n_utok > 2u) s2 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[2]->q16[j][ib]), __ldg(&s_qt[2]->q16[j + 4][ib]), s2);
                        if (n_utok > 3u) s3 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[3]->q16[j][ib]), __ldg(&s_qt[3]->q16[j + 4][ib]), s3);
                        if constexpr (MAX_T >= 5) {
                            if (n_utok > 4u) s4 = dot_decoded_s16_m8(v0, v1, v2, v3, __ldg(&s_qt[4]->q16[j][ib]), __ldg(&s_qt[4]->q16[j + 4][ib]), s4);
                        }
                    }
                }
                const float df = __half2float(__ushort_as_half((unsigned short) (h.x & 0xFFFFu)));
                const int ls   = iq4_ls_hdr_m5(h, kqs);
                a0 += (df * __ldg(&s_qt[0]->d[ib])) * (float) (s0 * ls);
                a1 += (df * __ldg(&s_qt[1]->d[ib])) * (float) (s1 * ls);
                if (n_utok > 2u) a2 += (df * __ldg(&s_qt[2]->d[ib])) * (float) (s2 * ls);
                if (n_utok > 3u) a3 += (df * __ldg(&s_qt[3]->d[ib])) * (float) (s3 * ls);
                if constexpr (MAX_T >= 5) {
                    if (n_utok > 4u) a4 += (df * __ldg(&s_qt[4]->d[ib])) * (float) (s4 * ls);
                }
            };
            eval_half(h0, q0a, q0b, lane);
            eval_half(h1, q1a, q1b, lane + 32);

            auto finish = [&](uint32_t t, float val) {
                val = warp_reduce_sum<32, true>(val);
                if (lane == 0) {
                    if (gu == 0) {
                        s_ag[warp][t] = val;
                    } else {
                        const float sv    = __fmul_rn(val, iq4xs_silu(s_ag[warp][t]));
                        const uint32_t kb = s_tok_off[t];
                        const uint32_t ke = s_tok_off[t + 1u];
#pragma unroll 1
                        for (uint32_t k = kb; k < ke; ++k) {
                            s_match_dp[k][r] = sv;
                        }
                    }
                }
            };
            finish(0u, a0);
            finish(1u, a1);
            if (n_utok > 2u) finish(2u, a2);
            if (n_utok > 3u) finish(3u, a3);
            if constexpr (MAX_T >= 5) {
                if (n_utok > 4u) finish(4u, a4);
            }
        }
    }
}

struct Iq4xsEuLogger {
    unsigned long long * d_stats = nullptr;
    int mode = 0;
    uint64_t uncap_calls = 0;

    static void dump(unsigned long long * d_ptr, const char * tag) {
        if (!d_ptr) {
            return;
        }
        unsigned long long h[4] = {0, 0, 0, 0};
        if (cudaMemcpy(h, d_ptr, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h[2] > 0) {
            const double calls  = (double) h[2];
            const double mean_u = (double) h[0] / calls;
            const double mean_p = (double) h[1] / calls;
            const double mean_t = (double) h[3] / calls;
            const double saved  = mean_p > 0.0 ? 100.0 * (1.0 - mean_u / mean_p) : 0.0;
            fprintf(stderr,
                "[IQ4XS_EU:%s] calls=%llu mean_U=%.3f / %.2f (dedup_saved=%.2f%%) mean_utok_sum=%.3f\n",
                tag, h[2], mean_u, mean_p, saved, mean_t);
            fflush(stderr);
        }
    }

    unsigned long long * ensure_alloc(const int log_eu) {
        if (log_eu <= 0) {
            return nullptr;
        }
        mode = log_eu;
        if (!d_stats) {
            unsigned long long * p = nullptr;
            if (cudaMalloc(&p, 4 * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemset(p, 0, 4 * sizeof(unsigned long long));
                d_stats = p;
            }
        }
        return d_stats;
    }

    ~Iq4xsEuLogger() {
        if (d_stats) {
            dump(d_stats, "exit");
            cudaFree(d_stats);
            d_stats = nullptr;
        }
    }
};

} // namespace mx_iq4xs

static inline bool ggml_cuda_mx_iq4xs_fast(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    return false;
#else
    static const int mode = getenv("GGML_CUDA_IQ4XS_FAST") ? atoi(getenv("GGML_CUDA_IQ4XS_FAST")) : 0;
    if ((mode < 1 || mode > 4) || ids == nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_IQ4_XS || src1->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A || warp_size != 32) {
        return false;
    }

    const int64_t K      = src0->ne[0];
    const int64_t M      = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t T      = ids->ne[1];
    if (K != mx_iq4xs::IQ4XS_K || M < 1 || n_used < 1 || T < 1 || n_used > 65535 || T > 65535) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[0] != K || src1->ne[1] != 1 || src1->ne[2] != T || src1->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_iq4_xs) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if ((src0->nb[1] & 7) != 0 || (src0->nb[2] & 7) != 0 || ((uintptr_t) src0->data & 7) != 0) {
        return false;
    }
    if ((src1->nb[2] & 15) != 0 || ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    if ((dst->nb[1] % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0 ||
        (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }

    const int64_t sty    = src1->nb[2] / sizeof(float);
    const int64_t scd    = dst->nb[1]  / sizeof(float);
    const int64_t std_   = dst->nb[2]  / sizeof(float);
    const int64_t ids_s1 = ids->nb[1]  / sizeof(int32_t);
    cudaStream_t stream  = ctx.stream();

    if (mode == 1) {
        const int64_t gx = (M + 3) / 4;
        if (gx > 65535) {
            return false;
        }
        const dim3 grid((unsigned) gx, (unsigned) T, 1u);
        mx_iq4xs::k_iq4xs_shfl_smem<<<grid, 256, 0, stream>>>(
            (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
            sty, scd, std_, (int) n_used, ids_s1);
        return true;
    }

    if (mode == 2) {
        const int64_t gx = (M + 7) / 8;
        if (gx > 65535) {
            return false;
        }
        const dim3 grid((unsigned) gx, (unsigned) n_used, (unsigned) T);
        mx_iq4xs::k_iq4xs_shfl_ro<<<grid, 128, 0, stream>>>(
            (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
            sty, scd, std_, ids_s1);
        return true;
    }

    // mode == 3 (unfused fallback) or mode == 4 (isolated single-matrix PRMT lockstep kernel).
    static const int gx_env   = getenv("GGML_CUDA_IQ4XS_GX")   ? atoi(getenv("GGML_CUDA_IQ4XS_GX"))   : 0;
    static const int gord_env = getenv("GGML_CUDA_IQ4XS_GORD") ? atoi(getenv("GGML_CUDA_IQ4XS_GORD")) : 1;
    const int gord = gord_env != 0 ? 1 : 0;
    const int64_t n_pairs = n_used * T;
    if (n_pairs > 65535) {
        return false;
    }
    static int m3s_bps = 0;
    if (m3s_bps == 0) {
        int bps = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, mx_iq4xs::k_iq4xs_prmt_m3, 256, 0) == cudaSuccess && bps > 0) {
            m3s_bps = bps;
        } else {
            m3s_bps = 4;
        }
    }
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    const int n_rp = (int) ((M + 1) >> 1);
    const int n_wp = (n_rp + 7) >> 3;
    int gx = gx_env > 0 ? gx_env : (nsm * m3s_bps) / (int) n_pairs;
    if (gx < 1)    gx = 1;
    if (gx > n_wp) gx = n_wp;
    if (gx > 65535) {
        return false;
    }
    const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                           : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
    mx_iq4xs::k_iq4xs_prmt_m3<<<grid, 256, 0, stream>>>(
        (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
        (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
        sty, scd, std_, (int) n_used, ids_s1, gord);
    return true;
#endif
}

bool ggml_cuda_mx_iq4xs_gu_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src0_up,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

bool ggml_cuda_mx_iq4xs_gu_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src0_up,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0_gate, src0_up, src1, ids, dst);
    return false;
#else
    static const int mode = getenv("GGML_CUDA_IQ4XS_FAST") ? atoi(getenv("GGML_CUDA_IQ4XS_FAST")) : 0;
    if ((mode != 3 && mode != 5 && mode != 6 && mode != 7 && mode != 8) || !src0_gate || !src0_up || !src1 || !ids || !dst) {
        return false;
    }
    if (src0_gate->type != GGML_TYPE_IQ4_XS || src0_up->type != GGML_TYPE_IQ4_XS ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_are_same_shape(src0_gate, src0_up) || !ggml_are_same_stride(src0_gate, src0_up)) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A || warp_size != 32) {
        return false;
    }

    const int64_t K       = src0_up->ne[0];
    const int64_t M       = src0_up->ne[1];
    const int64_t n_used  = ids->ne[0];
    const int64_t T       = ids->ne[1];
    const int64_t n_pairs = n_used * T;
    if (K != mx_iq4xs::IQ4XS_K || M < 1 || n_used < 1 || T < 1 || n_pairs > 65535) {
        return false;
    }
    if (src0_up->ne[3] != 1 || src1->ne[0] != K || src1->ne[1] != 1 || src1->ne[2] != T || src1->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) {
        return false;
    }
    if (src0_up->nb[0] != sizeof(block_iq4_xs) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if ((src0_up->nb[1] & 7) != 0 || (src0_up->nb[2] & 7) != 0 ||
        ((uintptr_t) src0_up->data & 7) != 0 || ((uintptr_t) src0_gate->data & 7) != 0) {
        return false;
    }
    if ((src1->nb[2] & 15) != 0 || ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    if ((dst->nb[1] % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0 ||
        (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }

    static const int gx_env   = getenv("GGML_CUDA_IQ4XS_GX")   ? atoi(getenv("GGML_CUDA_IQ4XS_GX"))   : 0;
    static const int gord_env = getenv("GGML_CUDA_IQ4XS_GORD") ? atoi(getenv("GGML_CUDA_IQ4XS_GORD")) : 1;
    const int gord = gord_env != 0 ? 1 : 0;

    if (mode == 5 || mode == 6 || mode == 7 || mode == 8) {
        static const int m5_max_t = getenv("GGML_CUDA_IQ4XS_M5_MAX_T") ? atoi(getenv("GGML_CUDA_IQ4XS_M5_MAX_T")) : 5;
        if (T > m5_max_t) {
            return false;
        }
        if ((uint64_t) M > UINT32_MAX || (uint64_t) src0_up->nb[1] > UINT32_MAX ||
            (uint64_t) src0_up->nb[2] > UINT32_MAX || (uint64_t) n_used > UINT32_MAX) {
            return false;
        }
        static const int m5v = getenv("GGML_CUDA_IQ4XS_M5V") ? atoi(getenv("GGML_CUDA_IQ4XS_M5V")) : 0;
        const int nsm = ggml_cuda_info().devices[dev].nsm;
        const int64_t sty    = src1->nb[2] / sizeof(float);
        const int64_t scd    = dst->nb[1]  / sizeof(float);
        const int64_t std_   = dst->nb[2]  / sizeof(float);
        const int64_t ids_s1 = ids->nb[1]  / sizeof(int32_t);
        const uint3 n_used_fd = init_fastdiv_values((uint64_t) n_used);
        cudaStream_t stream = ctx.stream();

        auto launch_m5 = [&](auto nwarps_tag, auto minb_tag, auto pf_tag, int & cached_bps) {
            constexpr int NWARPS   = decltype(nwarps_tag)::value;
            constexpr int MINB     = decltype(minb_tag)::value;
            constexpr bool PREFETCH = decltype(pf_tag)::value;
            if (cached_bps == 0) {
                int bps = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &bps, mx_iq4xs::k_iq4xs_gu_q81_m5<NWARPS, MINB, PREFETCH>, NWARPS * 32, 0) == cudaSuccess && bps > 0) {
                    cached_bps = bps;
                } else {
                    cached_bps = MINB;
                }
            }
            const uint32_t n_wp = (uint32_t) ((M + NWARPS - 1) / NWARPS);
            int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / (int) n_pairs;
            if (gx < 1) gx = 1;
            if ((uint32_t) gx > n_wp) gx = (int) n_wp;
            const uint32_t r_per_cta = ((n_wp + (uint32_t) gx - 1u) / (uint32_t) gx) * (uint32_t) NWARPS;
            gx = (int) (((uint32_t) M + r_per_cta - 1u) / r_per_cta);
            if (gx > 65535) {
                return false;
            }
            const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                                   : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
            mx_iq4xs::k_iq4xs_gu_q81_m5<NWARPS, MINB, PREFETCH><<<grid, NWARPS * 32, 0, stream>>>(
                (const char *) src0_gate->data, (const char *) src0_up->data,
                (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (uint32_t) M,
                (uint32_t) src0_up->nb[1], (uint32_t) src0_up->nb[2],
                sty, scd, std_, (uint32_t) n_used, n_used_fd, r_per_cta, ids_s1, gord);
            return true;
        };

        if (mode == 6 && T >= 2 && n_pairs <= 64) {
            static const int m6v    = getenv("GGML_CUDA_IQ4XS_M6V")    ? atoi(getenv("GGML_CUDA_IQ4XS_M6V"))    : 0;
            static const int log_eu = getenv("GGML_CUDA_IQ4XS_LOG_EU") ? atoi(getenv("GGML_CUDA_IQ4XS_LOG_EU")) : 0;
            static mx_iq4xs::Iq4xsEuLogger eu_logger;
            unsigned long long * d_eu_stats = eu_logger.ensure_alloc(log_eu);

            auto launch_m6 = [&](auto nwarps_tag, auto minb_tag, auto max_t_tag, auto pf_tag, int & cached_bps) {
                constexpr int NWARPS       = decltype(nwarps_tag)::value;
                constexpr int MINB         = decltype(minb_tag)::value;
                constexpr int MAX_T        = decltype(max_t_tag)::value;
                constexpr bool PREFETCH_1T = decltype(pf_tag)::value;
                if (cached_bps == 0) {
                    int bps = 0;
                    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps, mx_iq4xs::k_iq4xs_gu_q81_m6<NWARPS, MINB, MAX_T, 64, PREFETCH_1T>, NWARPS * 32, 0) == cudaSuccess && bps > 0) {
                        cached_bps = bps;
                    } else {
                        cached_bps = MINB;
                    }
                }
                const uint32_t n_wp = (uint32_t) ((M + NWARPS - 1) / NWARPS);
                int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / (int) n_pairs;
                if (gx < 1) gx = 1;
                if ((uint32_t) gx > n_wp) gx = (int) n_wp;
                const uint32_t r_per_cta = ((n_wp + (uint32_t) gx - 1u) / (uint32_t) gx) * (uint32_t) NWARPS;
                gx = (int) (((uint32_t) M + r_per_cta - 1u) / r_per_cta);
                if (gx > 65535) {
                    return false;
                }
                const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                                       : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
                mx_iq4xs::k_iq4xs_gu_q81_m6<NWARPS, MINB, MAX_T, 64, PREFETCH_1T><<<grid, NWARPS * 32, 0, stream>>>(
                    (const char *) src0_gate->data, (const char *) src0_up->data,
                    (const float *) src1->data, (const int32_t *) ids->data,
                    (float *) dst->data, (uint32_t) M,
                    (uint32_t) src0_up->nb[1], (uint32_t) src0_up->nb[2],
                    sty, scd, std_, (uint32_t) n_used, n_used_fd, r_per_cta, ids_s1, gord,
                    d_eu_stats);
                if (d_eu_stats && log_eu > 1) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                        if ((++eu_logger.uncap_calls % (uint64_t) log_eu) == 0ULL) {
                            mx_iq4xs::Iq4xsEuLogger::dump(d_eu_stats, "periodic");
                        }
                    }
                }
                return true;
            };

            static int bps_v0_t4 = 0, bps_v0_t5 = 0;
            static int bps_v1_t4 = 0, bps_v1_t5 = 0;
            static int bps_v2_t4 = 0, bps_v2_t5 = 0;
            static int bps_v3_t4 = 0, bps_v3_t5 = 0;
            if (T <= 4) {
                if (m6v == 1) return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{}, bps_v1_t4);
                if (m6v == 2) return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::true_type{},  bps_v2_t4);
                if (m6v == 3) return launch_m6(std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, std::true_type{},  bps_v3_t4);
                return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{}, bps_v0_t4);
            }
            if (T == 5) {
                if (m6v == 1) return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::false_type{}, bps_v1_t5);
                if (m6v == 2) return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 5>{}, std::true_type{},  bps_v2_t5);
                if (m6v == 3) return launch_m6(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{},  bps_v3_t5);
                return launch_m6(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{}, bps_v0_t5);
            }
        }

        if (mode == 7 && T >= 2 && n_pairs <= 64) {
            static const int m7v     = getenv("GGML_CUDA_IQ4XS_M7V")     ? atoi(getenv("GGML_CUDA_IQ4XS_M7V"))     : 0;
            static const int m7_cs   = getenv("GGML_CUDA_IQ4XS_M7_CS")   ? atoi(getenv("GGML_CUDA_IQ4XS_M7_CS"))   : 1;
            static const int m7_xmad = getenv("GGML_CUDA_IQ4XS_M7_XMAD") ? atoi(getenv("GGML_CUDA_IQ4XS_M7_XMAD")) : 0;
            static const int log_eu  = getenv("GGML_CUDA_IQ4XS_LOG_EU")  ? atoi(getenv("GGML_CUDA_IQ4XS_LOG_EU"))  : 0;
            static mx_iq4xs::Iq4xsEuLogger eu_logger;
            unsigned long long * d_eu_stats = eu_logger.ensure_alloc(log_eu);

            auto launch_m7 = [&](auto nwarps_tag, auto minb_tag, auto max_t_tag,
                                 auto pf1_tag, auto pf2_tag, auto reg3_tag, auto cs_tag, auto xmad_tag, int & cached_bps) {
                constexpr int NWARPS = decltype(nwarps_tag)::value;
                constexpr int MINB   = decltype(minb_tag)::value;
                constexpr int MAX_T  = decltype(max_t_tag)::value;
                constexpr bool PF1   = decltype(pf1_tag)::value;
                constexpr bool PF2   = decltype(pf2_tag)::value;
                constexpr bool REG3  = decltype(reg3_tag)::value;
                constexpr bool CS    = decltype(cs_tag)::value;
                constexpr bool XMAD  = decltype(xmad_tag)::value;
                if (cached_bps == 0) {
                    int bps = 0;
                    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps, mx_iq4xs::k_iq4xs_gu_q81_m7<NWARPS, MINB, MAX_T, 64, PF1, PF2, REG3, CS, XMAD>,
                            NWARPS * 32, 0) == cudaSuccess && bps > 0) {
                        cached_bps = bps;
                    } else {
                        cached_bps = MINB;
                    }
                }
                const uint32_t n_wp = (uint32_t) ((M + NWARPS - 1) / NWARPS);
                int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / (int) n_pairs;
                if (gx < 1) gx = 1;
                if ((uint32_t) gx > n_wp) gx = (int) n_wp;
                if (gx > 65535) {
                    return false;
                }
                const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                                       : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
                mx_iq4xs::k_iq4xs_gu_q81_m7<NWARPS, MINB, MAX_T, 64, PF1, PF2, REG3, CS, XMAD><<<grid, NWARPS * 32, 0, stream>>>(
                    (const char *) src0_gate->data, (const char *) src0_up->data,
                    (const float *) src1->data, (const int32_t *) ids->data,
                    (float *) dst->data, (uint32_t) M,
                    (uint32_t) src0_up->nb[1], (uint32_t) src0_up->nb[2],
                    sty, scd, std_, n_used_fd, ids_s1, gord, d_eu_stats);
                if (d_eu_stats && log_eu > 1) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                        if ((++eu_logger.uncap_calls % (uint64_t) log_eu) == 0ULL) {
                            mx_iq4xs::Iq4xsEuLogger::dump(d_eu_stats, "periodic");
                        }
                    }
                }
                return true;
            };

            static int bps7_v0_t4[2][2] = {}, bps7_v0_t5[2][2] = {};
            static int bps7_v1_t4[2][2] = {}, bps7_v1_t5[2][2] = {};
            static int bps7_v2_t4[2][2] = {}, bps7_v2_t5[2][2] = {};
            static int bps7_v3_t4[2][2] = {}, bps7_v3_t5[2][2] = {};
            const int cs_idx = m7_cs != 0 ? 1 : 0;
            const int xm_idx = m7_xmad != 0 ? 1 : 0;
            auto dispatch_cs = [&](auto minb_tag, auto max_t_tag, auto pf1_tag, auto pf2_tag, auto reg3_tag, int (&bps_arr)[2][2]) {
                if (xm_idx) {
                    if (cs_idx) {
                        return launch_m7(std::integral_constant<int, 8>{}, minb_tag, max_t_tag, pf1_tag, pf2_tag, reg3_tag, std::true_type{},  std::true_type{},  bps_arr[1][1]);
                    }
                    return launch_m7(std::integral_constant<int, 8>{}, minb_tag, max_t_tag, pf1_tag, pf2_tag, reg3_tag, std::false_type{}, std::true_type{},  bps_arr[0][1]);
                }
                if (cs_idx) {
                    return launch_m7(std::integral_constant<int, 8>{}, minb_tag, max_t_tag, pf1_tag, pf2_tag, reg3_tag, std::true_type{},  std::false_type{}, bps_arr[1][0]);
                }
                return launch_m7(std::integral_constant<int, 8>{}, minb_tag, max_t_tag, pf1_tag, pf2_tag, reg3_tag, std::false_type{}, std::false_type{}, bps_arr[0][0]);
            };
            if (T <= 4) {
                if (m7v == 1) return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{}, std::false_type{}, bps7_v1_t4);
                if (m7v == 2) return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{},  std::false_type{}, std::true_type{},  bps7_v2_t4);
                if (m7v == 3) return dispatch_cs(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::true_type{},  std::true_type{},  std::true_type{},  bps7_v3_t4);
                return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{}, std::false_type{}, bps7_v0_t4);
            }
            if (T == 5) {
                if (m7v == 1) return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::false_type{}, std::false_type{}, std::false_type{}, bps7_v1_t5);
                if (m7v == 2) return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{},  std::false_type{}, std::true_type{},  bps7_v2_t5);
                if (m7v == 3) return dispatch_cs(std::integral_constant<int, 3>{}, std::integral_constant<int, 5>{}, std::true_type{},  std::true_type{},  std::true_type{},  bps7_v3_t5);
                return dispatch_cs(std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{}, std::true_type{}, std::false_type{}, bps7_v0_t5);
            }
        }

        if (mode == 8 && T >= 2 && n_pairs <= 64) {
            static const int m8v    = getenv("GGML_CUDA_IQ4XS_M8V")    ? atoi(getenv("GGML_CUDA_IQ4XS_M8V"))    : 0;
            static const int log_eu = getenv("GGML_CUDA_IQ4XS_LOG_EU") ? atoi(getenv("GGML_CUDA_IQ4XS_LOG_EU")) : 0;
            static mx_iq4xs::Iq4xsEuLogger eu_logger;
            unsigned long long * d_eu_stats = eu_logger.ensure_alloc(log_eu);

            auto launch_m8 = [&](auto nwarps_tag, auto minb_tag, auto max_t_tag,
                                 auto cs_tag, auto single2_tag, int & cached_bps) {
                constexpr int NWARPS    = decltype(nwarps_tag)::value;
                constexpr int MINB      = decltype(minb_tag)::value;
                constexpr int MAX_T     = decltype(max_t_tag)::value;
                constexpr bool CS       = decltype(cs_tag)::value;
                constexpr bool SINGLE_2 = decltype(single2_tag)::value;
                if (cached_bps == 0) {
                    int bps = 0;
                    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps, mx_iq4xs::k_iq4xs_gu_q81_m8<NWARPS, MINB, MAX_T, 64, CS, SINGLE_2, false>,
                            NWARPS * 32, 0) == cudaSuccess && bps > 0) {
                        cached_bps = bps;
                    } else {
                        cached_bps = MINB;
                    }
                }
                const uint32_t n_wp = (uint32_t) ((M + NWARPS - 1) / NWARPS);
                int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / (int) n_pairs;
                if (gx < 1) gx = 1;
                if ((uint32_t) gx > n_wp) gx = (int) n_wp;
                if (gx > 65535) {
                    return false;
                }
                ggml_cuda_pool_alloc<char> q16_buf(ctx.pool(), (size_t) T * sizeof(mx_iq4xs::q16_tok_m8));
                auto * q16_ptr = (mx_iq4xs::q16_tok_m8 *) q16_buf.get();
                mx_iq4xs::k_iq4xs_quant_src1<<<dim3(8u, (unsigned) T, 1u), 256, 0, stream>>>(
                    (const float *) src1->data, q16_ptr, sty);
                const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                                       : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
                mx_iq4xs::k_iq4xs_gu_q81_m8<NWARPS, MINB, MAX_T, 64, CS, SINGLE_2, false><<<grid, NWARPS * 32, 0, stream>>>(
                    (const char *) src0_gate->data, (const char *) src0_up->data,
                    q16_ptr, (const int32_t *) ids->data,
                    (float *) dst->data, (uint32_t) M,
                    (uint32_t) src0_up->nb[1], (uint32_t) src0_up->nb[2],
                    scd, std_, n_used_fd, ids_s1, gord, d_eu_stats);
                if (d_eu_stats && log_eu > 1) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                        if ((++eu_logger.uncap_calls % (uint64_t) log_eu) == 0ULL) {
                            mx_iq4xs::Iq4xsEuLogger::dump(d_eu_stats, "periodic");
                        }
                    }
                }
                return true;
            };

            static int bps8_v0_t4 = 0, bps8_v0_t5 = 0;
            static int bps8_v1_t4 = 0, bps8_v1_t5 = 0;
            static int bps8_v2_t4 = 0, bps8_v2_t5 = 0;
            static int bps8_v3_t4 = 0, bps8_v3_t5 = 0;
            if (T <= 4) {
                if (m8v == 1) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{},  bps8_v1_t4);
                if (m8v == 2) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{},  std::false_type{}, bps8_v2_t4);
                if (m8v == 3) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::true_type{},  std::true_type{},  bps8_v3_t4);
                return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{},  std::true_type{},  bps8_v0_t4);
            }
            if (T == 5) {
                if (m8v == 1) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::false_type{}, std::true_type{},  bps8_v1_t5);
                if (m8v == 2) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{},  std::false_type{}, bps8_v2_t5);
                if (m8v == 3) return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 5>{}, std::true_type{},  std::true_type{},  bps8_v3_t5);
                return launch_m8(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, std::true_type{},  std::true_type{},  bps8_v0_t5);
            }
        }

        static int bps_v0 = 0, bps_v1 = 0, bps_v2 = 0;
        if (m5v == 1) {
            return launch_m5(std::integral_constant<int, 8>{}, std::integral_constant<int, 5>{}, std::true_type{}, bps_v1);
        }
        if (m5v == 2) {
            return launch_m5(std::integral_constant<int, 4>{}, std::integral_constant<int, 12>{}, std::false_type{}, bps_v2);
        }
        return launch_m5(std::integral_constant<int, 8>{}, std::integral_constant<int, 6>{}, std::false_type{}, bps_v0);
    }

    static int gu_bps = 0;
    if (gu_bps == 0) {
        int bps = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, mx_iq4xs::k_iq4xs_gu_swiglu_m3, 256, 0) == cudaSuccess && bps > 0) {
            gu_bps = bps;
        } else {
            gu_bps = 4;
        }
    }
    const int nsm  = ggml_cuda_info().devices[dev].nsm;
    const int n_wp = (int) ((M + 7) >> 3);
    int gx = gx_env > 0 ? gx_env : (nsm * gu_bps) / (int) n_pairs;
    if (gx < 1)    gx = 1;
    if (gx > n_wp) gx = n_wp;
    if (gx > 65535) {
        return false;
    }

    const int64_t sty    = src1->nb[2] / sizeof(float);
    const int64_t scd    = dst->nb[1]  / sizeof(float);
    const int64_t std_   = dst->nb[2]  / sizeof(float);
    const int64_t ids_s1 = ids->nb[1]  / sizeof(int32_t);
    cudaStream_t stream  = ctx.stream();
    const dim3 grid = gord ? dim3((unsigned) n_pairs, (unsigned) gx, 1u)
                           : dim3((unsigned) gx, (unsigned) n_pairs, 1u);
    mx_iq4xs::k_iq4xs_gu_swiglu_m3<<<grid, 256, 0, stream>>>(
        (const char *) src0_gate->data, (const char *) src0_up->data,
        (const float *) src1->data, (const int32_t *) ids->data,
        (float *) dst->data, (int) M, (int64_t) src0_up->nb[1], (int64_t) src0_up->nb[2],
        sty, scd, std_, (int) n_used, ids_s1, gord);
    return true;
#endif
}
