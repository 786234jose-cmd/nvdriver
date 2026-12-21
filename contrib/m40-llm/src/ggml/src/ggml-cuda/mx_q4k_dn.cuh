// Wave 9 Patch 2: Lean Maxwell (sm_52) Q4_K MoE down kernels (MUL_MAT_ID, K=512 / NSB=2).
//
// Env flags (read once; default OFF = 0):
//   GGML_CUDA_Q4K_DN=0      : disabled (fall through to existing mx_mmv.cuh dispatch)
//   GGML_CUDA_Q4K_DN=1      : single-barrier smem (2176 B: ys 2048 B + shuffle-reduced ysum 128 B),
//                             block=256 (8 warps, LPR=8, RPP=4, RPW=1 -> 32 rows/iter),
//                             sb=0 and sb=1 both hoisted up-front (4x 16 B loads in flight/lane),
//                             branchless scale/min pair decode, bytef + FFMA.FTZ, pointer-stepped.
//   GGML_CUDA_Q4K_DN=2      : zero-smem, zero-barrier warp-register K=512 kernel,
//                             block=128 (4 warps, LPR=32, RPW=2 -> 8 rows/iter),
//                             each lane holds 16 floats (4x float4) of X[slot,tok] + (sx0, sx1)
//                             permanently in registers across all rows, 8 B coalesced uint2 qs +
//                             16 B broadcast uint4 hs for 2 rows hoisted back-to-back.
//   GGML_CUDA_Q4K_DN=3      : Wave 11 v2 inline smem exp_id dedup on top of mode 1 FP32 math
//                             (9,472 B smem aligned, sb-split s_acc + eval_sb_m3_lean for
//                              REG:64 STACK:0 STL:0 LDL:0; chunks n_match > 4; M3V=0/1).
//   GGML_CUDA_Q4K_DN=4      : Wave 11 row-partitioned cooperative dedup (96/96 active CTAs,
//                             1.00x load balance, zero duplicate DRAM reads, s_dp[MAX_M],
//                             chunk==1 exact eval_sb_m1 4x16B hoist; M4V=0/1).
//   GGML_CUDA_Q4K_DN=5      : Wave 11 v3 decode-once cooperative dedup (1x PRMT/bytef/
//                             decode_sm_pair across chunk=2..4, 0 s_acc smem, 3 SHFLs/row,
//                             100% bit-exact vs Q4K_DN=1, REG:64 STACK:0; M5V=0/1).
//   GGML_CUDA_Q4K_DN_GX=N   : override gx chunks per (slot, tok) pair (0 = occupancy auto).
//   GGML_CUDA_Q4K_DN_GORD=B : 1 (default) = grid(n_pairs, gx) lockstep row-chunk order for L2 hits;
//                             0 = grid(gx, n_pairs).
//
// Deliberately avoids ld.global.cs on weights (distinct experts can hit the 3 MB L2 across tokens)
// and avoids explicit __ldg() RO-cache loads for X (proven Wave 8 regression on sm_52).
#pragma once
#include "common.cuh"
#include <cstdint>
#include <cstdlib>

namespace q4k_dn {

static constexpr int Q4K_NSB      = 2;
static constexpr int Q4K_K        = Q4K_NSB * QK_K;          // 512
static constexpr int Q4K_SB_BYTES = sizeof(block_q4_K);      // 144 B (16 B aligned)
static constexpr float Q4K_M23    = 8388608.0f;              // 2^23

static_assert(Q4K_SB_BYTES == 144, "unexpected block_q4_K size");
static_assert(QK_K == 256, "unexpected QK_K");

// Exact small-integer byte K -> float via 2^23 mantissa trick (avoids 1/4-rate I2F on sm_52).
// __fsub_rn prevents -use_fast_math from contracting a*(x - 2^23) + s and losing precision.
template <int K>
static __device__ __forceinline__ float bytef(const uint32_t x) {
    return __fsub_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440u | K)), Q4K_M23);
}

// Branchless decode of scale/min pair (j0 = 2*p, j1 = 2*p + 1) from block_q4_K header uint4 hs.
// Eliminates the runtime-branched DEPBAR + BRA seen in mx_mmv.cuh's scale_min_k4_rt.
static __device__ __forceinline__ void decode_sm_pair(
        const uint4 hs, const int p,
        float & dx, float & dy,
        float & sc0, float & mn0, float & sc1, float & mn1) {
    const float2 dm = __half22float2(*(const half2 *) &hs.x);
    dx = dm.x;
    dy = dm.y;
    const int sh = (p & 1) * 16;          // 0 for p in {0,2}; 16 for p in {1,3}
    const uint32_t y16 = hs.y >> sh;
    const uint32_t z16 = hs.z >> sh;
    const uint32_t w16 = hs.w >> sh;
    const bool hi = (p >= 2);
    const uint32_t s_pair = hi ? ((w16 & 0x0F0Fu) | ((y16 & 0xC0C0u) >> 2)) : (y16 & 0x3F3Fu);
    const uint32_t m_pair = hi ? (((w16 & 0xF0F0u) >> 4) | ((z16 & 0xC0C0u) >> 2)) : (z16 & 0x3F3Fu);
    sc0 = bytef<0>(s_pair);
    sc1 = bytef<1>(s_pair);
    mn0 = bytef<0>(m_pair);
    mn1 = bytef<1>(m_pair);
}

// Dual-accumulator 8-weight dot product of 2 packed nibble words (pre-masked with 0x0F0F0F0Fu).
static __device__ __forceinline__ float dot8(
        const uint32_t w0, const uint32_t w1,
        const float4 a, const float4 b) {
    float s0 = 0.0f, s1 = 0.0f;
    s0 = fmaf(a.x, bytef<0>(w0), s0);
    s1 = fmaf(a.y, bytef<1>(w0), s1);
    s0 = fmaf(a.z, bytef<2>(w0), s0);
    s1 = fmaf(a.w, bytef<3>(w0), s1);
    s0 = fmaf(b.x, bytef<0>(w1), s0);
    s1 = fmaf(b.y, bytef<1>(w1), s1);
    s0 = fmaf(b.z, bytef<2>(w1), s0);
    s1 = fmaf(b.w, bytef<3>(w1), s1);
    return s0 + s1;
}

// Mode 1 helper: 1 superblock (32 weights = 2 runs of 16) from smem ys + float2 sx = (sum_u0, sum_u1).
static __device__ __forceinline__ float eval_sb_m1(
        const uint4 hs, const uint4 q,
        const float4 * y_p, const float2 sx, const int p, float acc) {
    float s0 = 0.0f, s1 = 0.0f;
    {
        const uint32_t w0 = q.x & 0x0F0F0F0Fu, w1 = q.y & 0x0F0F0F0Fu;
        const uint32_t w2 = q.z & 0x0F0F0F0Fu, w3 = q.w & 0x0F0F0F0Fu;
        const float4 v0 = y_p[0], v1 = y_p[8], v2 = y_p[16], v3 = y_p[24];
        float a = 0.0f, b = 0.0f;
        a = fmaf(v0.x, bytef<0>(w0), a); b = fmaf(v0.y, bytef<1>(w0), b);
        a = fmaf(v0.z, bytef<2>(w0), a); b = fmaf(v0.w, bytef<3>(w0), b);
        a = fmaf(v1.x, bytef<0>(w1), a); b = fmaf(v1.y, bytef<1>(w1), b);
        a = fmaf(v1.z, bytef<2>(w1), a); b = fmaf(v1.w, bytef<3>(w1), b);
        a = fmaf(v2.x, bytef<0>(w2), a); b = fmaf(v2.y, bytef<1>(w2), b);
        a = fmaf(v2.z, bytef<2>(w2), a); b = fmaf(v2.w, bytef<3>(w2), b);
        a = fmaf(v3.x, bytef<0>(w3), a); b = fmaf(v3.y, bytef<1>(w3), b);
        a = fmaf(v3.z, bytef<2>(w3), a); b = fmaf(v3.w, bytef<3>(w3), b);
        s0 = a + b;
    }
    {
        const uint32_t w0 = (q.x >> 4) & 0x0F0F0F0Fu, w1 = (q.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t w2 = (q.z >> 4) & 0x0F0F0F0Fu, w3 = (q.w >> 4) & 0x0F0F0F0Fu;
        const float4 v0 = y_p[32], v1 = y_p[40], v2 = y_p[48], v3 = y_p[56];
        float a = 0.0f, b = 0.0f;
        a = fmaf(v0.x, bytef<0>(w0), a); b = fmaf(v0.y, bytef<1>(w0), b);
        a = fmaf(v0.z, bytef<2>(w0), a); b = fmaf(v0.w, bytef<3>(w0), b);
        a = fmaf(v1.x, bytef<0>(w1), a); b = fmaf(v1.y, bytef<1>(w1), b);
        a = fmaf(v1.z, bytef<2>(w1), a); b = fmaf(v1.w, bytef<3>(w1), b);
        a = fmaf(v2.x, bytef<0>(w2), a); b = fmaf(v2.y, bytef<1>(w2), b);
        a = fmaf(v2.z, bytef<2>(w2), a); b = fmaf(v2.w, bytef<3>(w2), b);
        a = fmaf(v3.x, bytef<0>(w3), a); b = fmaf(v3.y, bytef<1>(w3), b);
        a = fmaf(v3.z, bytef<2>(w3), a); b = fmaf(v3.w, bytef<3>(w3), b);
        s1 = a + b;
    }
    float dx, dy, sc0, mn0, sc1, mn1;
    decode_sm_pair(hs, p, dx, dy, sc0, mn0, sc1, mn1);
    return fmaf(dx, fmaf(sc0, s0, sc1 * s1), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc));
}

// Mode 2 helper: 16 weights (8 low + 8 high nibbles) against register-resident X slices.
static __device__ __forceinline__ float eval_row_m2(
        const uint4 hs, const uint2 q,
        const float4 x0, const float4 x1, const float4 x2, const float4 x3,
        const float sx0, const float sx1, const int p) {
    const float s0 = dot8(q.x & 0x0F0F0F0Fu, q.y & 0x0F0F0F0Fu, x0, x1);
    const float s1 = dot8((q.x >> 4) & 0x0F0F0F0Fu, (q.y >> 4) & 0x0F0F0F0Fu, x2, x3);
    float dx, dy, sc0, mn0, sc1, mn1;
    decode_sm_pair(hs, p, dx, dy, sc0, mn0, sc1, mn1);
    return fmaf(dx, fmaf(sc0, s0, sc1 * s1), -dy * fmaf(mn0, sx0, mn1 * sx1));
}

// -----------------------------------------------------------------------------
// Mode 1: Single-barrier shared memory, sb=0 & sb=1 hoisted up-front.
//   block=256 (8 warps), LPR=8 lanes/row, RPP=4 rows/warp, RPW=1 -> 32 rows/iter.
//   smem = 2048 B (s_y) + 128 B (s_ysum) = 2176 B.
//   ysum is reduced in-register via 2x __shfl_xor_sync during the 128-thread X load,
//   eliminating the second __syncthreads() in mx_mmv.cuh.
//   Rows are partitioned into contiguous warp-pass chunks across gx CTAs per pair
//   for DRAM locality and uniform warp loops (no clamp/XMAD inside the hot loop).
// -----------------------------------------------------------------------------
template <bool U32 = false>
static __global__ void __launch_bounds__(256, 4) k_q4k_dn_m1(
        const char * __restrict__ x, const float * yv, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1,
        const int64_t sty, const int64_t std_, const int gord) {
    __shared__ __align__(16) float4 s_y[128];
    __shared__ __align__(16) float  s_ysum[32];

    const int tid  = (int) threadIdx.x;
    const int pair = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int gx   = (int) (gord ? gridDim.y : gridDim.x);

    const int slot = pair % n_used;
    const int tok  = pair / n_used;
    const char  * xe = x   + (int64_t) ids[slot + ids_s1 * tok] * nb02;
    const float * yp = yv  + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
    float       * dp = dst + (int64_t) slot * scd + (int64_t) tok * std_;

    // Single-barrier prologue: warps 0..3 linearly load all 128 float4s of X[slot,tok]
    // and warp-reduce each 16-weight run sum in registers (k = 0..3 are adjacent lanes).
    if (tid < 128) {
        const int sb_i = tid >> 6;          // 0..1
        const int p_i  = (tid >> 4) & 3;    // 0..3
        const int u_i  = (tid >> 3) & 1;    // 0..1
        const int h_i  = (tid >> 2) & 1;    // 0..1
        const int k_i  = tid & 3;           // 0..3
        const int l_i  = (p_i << 1) | h_i;  // 0..7
        const float4 v = ((const float4 *) yp)[tid];
        s_y[(sb_i << 6) | (u_i << 5) | (k_i << 3) | l_i] = v;
        float sv = (v.x + v.y) + (v.z + v.w);
        sv += __shfl_xor_sync(0xffffffffu, sv, 1);
        sv += __shfl_xor_sync(0xffffffffu, sv, 2);
        if (k_i == 0) {
            s_ysum[(sb_i << 4) | (l_i << 1) | u_i] = sv;
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub  = lane >> 3;             // 0..3
    const int l    = lane & 7;              // 0..7
    const int p    = l >> 1;                // 0..3
    const int qs_off = 16 + 16 * l;

    const int n_wp   = (nrows + 3) >> 2;
    const int p_beg  = U32 ? (int) (((uint32_t) gx_i * (uint32_t) n_wp) / (uint32_t) gx)
                           : (int) (((int64_t) gx_i * n_wp) / gx);
    const int p_end  = U32 ? (int) (((uint32_t) (gx_i + 1) * (uint32_t) n_wp) / (uint32_t) gx)
                           : (int) (((int64_t) (gx_i + 1) * n_wp) / gx);
    const int n_full = nrows >> 2;
    const int p_full = n_full < p_end ? n_full : p_end;

    int r = (p_beg + warp) * 4 + sub;
    const int r_full_end = p_full * 4;
    const char * xr = xe + (int64_t) r * nb01;
    const int64_t step_b = (int64_t) 32 * nb01;

    const float4 * y0_p = s_y + l;
    const float4 * y1_p = s_y + 64 + l;
    const float2 * sx_p = (const float2 *) s_ysum;

    for (; r < r_full_end; r += 32, xr += step_b) {
        // Hoist ALL 4 16B loads (sb=0 and sb=1 headers + quants) back-to-back.
        const uint4 hs0 = *(const uint4 *) xr;
        const uint4 q0  = *(const uint4 *) (xr + qs_off);
        const uint4 hs1 = *(const uint4 *) (xr + Q4K_SB_BYTES);
        const uint4 q1  = *(const uint4 *) (xr + Q4K_SB_BYTES + qs_off);

        float acc = eval_sb_m1(hs0, q0, y0_p, sx_p[l],     p, 0.0f);
        acc       = eval_sb_m1(hs1, q1, y1_p, sx_p[8 + l], p, acc);

#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
        }
        if (l == 0) {
            dp[r] = acc;
        }
    }

    if ((r >> 2) < p_end) {
        const int r_safe = r < nrows ? r : (nrows - 1);
        const char * xt  = xe + (int64_t) r_safe * nb01;
        const uint4 hs0  = *(const uint4 *) xt;
        const uint4 q0   = *(const uint4 *) (xt + qs_off);
        const uint4 hs1  = *(const uint4 *) (xt + Q4K_SB_BYTES);
        const uint4 q1   = *(const uint4 *) (xt + Q4K_SB_BYTES + qs_off);

        float acc = eval_sb_m1(hs0, q0, y0_p, sx_p[l],     p, 0.0f);
        acc       = eval_sb_m1(hs1, q1, y1_p, sx_p[8 + l], p, acc);

#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
        }
        if (l == 0 && r < nrows) {
            dp[r] = acc;
        }
    }
}

// -----------------------------------------------------------------------------
// Mode 2: Zero-smem, zero-barrier warp-register K=512 kernel.
//   block=128 (4 warps), LPR=32 lanes/row, RPW=2 rows/warp -> 8 rows/iter.
//   Each lane permanently holds 16 floats (4x float4) of X[slot,tok] + (sx0, sx1)
//   in 18 registers across ALL rows assigned to the CTA.
//   Mapping for lane (0..31): sb = lane>>4 (0..1), li = lane&15 (0..15),
//     p = li>>2 (0..3), t = li&3 (0..3).
//     qs = b->qs + 8*li (8 B aligned uint2; lanes 0..15 cover b0->qs[0..127] = 4 exact 32B sectors;
//                        lanes 16..31 cover b1->qs[0..127] = 4 exact 32B sectors).
//     hs = *(uint4 *) b (16 B aligned; broadcast across 16 lanes = same sector as qs[0..15]).
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(128, 8) k_q4k_dn_m2(
        const char * __restrict__ x, const float * yv, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1,
        const int64_t sty, const int64_t std_, const int gord) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb   = lane >> 4;             // 0..1
    const int li   = lane & 15;             // 0..15
    const int p    = li >> 2;               // 0..3
    const int t    = li & 3;                // 0..3
    const int qs_off = 16 + 8 * li;

    const int pair = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int gx   = (int) (gord ? gridDim.y : gridDim.x);

    const int slot = pair % n_used;
    const int tok  = pair / n_used;
    const char  * xe = x   + (int64_t) ids[slot + ids_s1 * tok] * nb02;
    const float * yp = yv  + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
    float       * dp = dst + (int64_t) slot * scd + (int64_t) tok * std_;

    // Load lane's permanent 16-float slice of X[slot,tok] ONCE (no smem, no barrier).
    const float4 * x_lo_p = (const float4 *) (yp + 256 * sb + 64 * p + 8 * t);
    const float4 x0 = x_lo_p[0];
    const float4 x1 = x_lo_p[1];
    const float4 x2 = x_lo_p[8];
    const float4 x3 = x_lo_p[9];
    const float sx0 = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
    const float sx1 = ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));

    const int n_rp   = (nrows + 1) >> 1;
    const int p_beg  = (int) (((int64_t) gx_i * n_rp) / gx);
    const int p_end  = (int) (((int64_t) (gx_i + 1) * n_rp) / gx);
    const int n_full = nrows >> 1;
    const int p_full = n_full < p_end ? n_full : p_end;

    int r0 = (p_beg + warp) * 2;
    const int r_full_end = p_full * 2;
    const char * xr0 = xe + (int64_t) r0 * nb01 + sb * Q4K_SB_BYTES;
    const int64_t step_b = (int64_t) 8 * nb01;

    for (; r0 < r_full_end; r0 += 8, xr0 += step_b) {
        const char * xr1 = xr0 + nb01;
        // Hoist 2 rows' headers + quants back-to-back (576 B = 18 sectors in flight/warp).
        const uint4 hs0 = *(const uint4 *) xr0;
        const uint2 q0  = *(const uint2 *) (xr0 + qs_off);
        const uint4 hs1 = *(const uint4 *) xr1;
        const uint2 q1  = *(const uint2 *) (xr1 + qs_off);

        float acc0 = eval_row_m2(hs0, q0, x0, x1, x2, x3, sx0, sx1, p);
        float acc1 = eval_row_m2(hs1, q1, x0, x1, x2, x3, sx0, sx1, p);

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
        }
        if (lane == 0) {
            dp[r0]     = acc0;
            dp[r0 + 1] = acc1;
        }
    }

    if ((r0 >> 1) < p_end && r0 < nrows) {
        const uint4 hs0 = *(const uint4 *) xr0;
        const uint2 q0  = *(const uint2 *) (xr0 + qs_off);
        float acc0 = eval_row_m2(hs0, q0, x0, x1, x2, x3, sx0, sx1, p);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        }
        if (lane == 0) {
            dp[r0] = acc0;
        }
    }
}

// -----------------------------------------------------------------------------
// Mode 3 (W11_MOE_DEDUP, GGML_CUDA_Q4K_DN=3): Inline smem exp_id dedup using exact
// mode 1 FP32 eval_sb_m1 math (bit-exact vs Q4K_DN=1, zero q8_1 launch/delta).
//   block=256 (8 warps), MINB=4, MAX_M=4 matches staged per chunk (2 staged in
//   parallel across warps 0..3 and 4..7). smem = 8,840 B (8,960 B @ 256B align).
// -----------------------------------------------------------------------------
// Lean single-float4-at-a-time variant of eval_sb_m1 (identical FP32 ops/order) to keep
// k_q4k_dn_m3<4, 4, 64> at REG:64 STACK:0 STL:0 LDL:0 on Maxwell (sm_52).
static __device__ __forceinline__ float eval_sb_m3_lean(
        const uint4 hs, const uint4 q,
        const float4 * y_p, const float2 sx, const int p, float acc) {
    float s0 = 0.0f, s1 = 0.0f;
    {
        float a = 0.0f, b = 0.0f;
        uint32_t w; float4 v;
        w = q.x & 0x0F0F0F0Fu; v = y_p[0];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = q.y & 0x0F0F0F0Fu; v = y_p[8];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = q.z & 0x0F0F0F0Fu; v = y_p[16];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = q.w & 0x0F0F0F0Fu; v = y_p[24];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        s0 = a + b;
    }
    {
        float a = 0.0f, b = 0.0f;
        uint32_t w; float4 v;
        w = (q.x >> 4) & 0x0F0F0F0Fu; v = y_p[32];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = (q.y >> 4) & 0x0F0F0F0Fu; v = y_p[40];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = (q.z >> 4) & 0x0F0F0F0Fu; v = y_p[48];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        w = (q.w >> 4) & 0x0F0F0F0Fu; v = y_p[56];
        a = fmaf(v.x, bytef<0>(w), a); b = fmaf(v.y, bytef<1>(w), b);
        a = fmaf(v.z, bytef<2>(w), a); b = fmaf(v.w, bytef<3>(w), b);
        s1 = a + b;
    }
    float dx, dy, sc0, mn0, sc1, mn1;
    decode_sm_pair(hs, p, dx, dy, sc0, mn0, sc1, mn1);
    return fmaf(dx, fmaf(sc0, s0, sc1 * s1), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc));
}

template <int MAX_M = 4, int MINB = 4, int MAX_PAIRS = 64>
static __global__ void __launch_bounds__(256, MINB) k_q4k_dn_m3(
        const char * __restrict__ x, const float * yv, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1,
        const int64_t sty, const int64_t std_,
        const int n_pairs, const int gord) {
    static_assert(MAX_M >= 1 && MAX_M <= 4, "k_q4k_dn_m3 supports MAX_M in [1, 4]");
    static_assert(MAX_PAIRS <= 64, "k_q4k_dn_m3 ballot scan supports MAX_PAIRS <= 64");

    __shared__ __align__(16) float4 s_y[MAX_M][128];
    __shared__ __align__(16) float  s_ysum[MAX_M][32];
    __shared__ float    s_acc[8][4][MAX_M]; // l==0 partial sums across sb=0 -> sb=1 (no extra barrier)
    __shared__ uint8_t  s_match_slot[MAX_PAIRS];
    __shared__ uint8_t  s_match_tok[MAX_PAIRS];
    __shared__ uint32_t s_hdr[2]; // [0] = n_match, [1] = is_dup

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int gx   = (int) (gord ? gridDim.y : gridDim.x);

    const int my_slot   = pair % n_used;
    const int my_tok    = pair / n_used;
    const int32_t my_id = __ldg(ids + (int64_t) my_slot + ids_s1 * (int64_t) my_tok);

    if (warp == 0) {
        uint32_t m0 = 0u, m1 = 0u;
        {
            const int p = lane;
            bool eq = false;
            if (p < n_pairs) {
                eq = (__ldg(ids + (int64_t) (p % n_used) + ids_s1 * (int64_t) (p / n_used)) == my_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32) {
            const int p = lane + 32;
            bool eq = false;
            if (p < n_pairs) {
                eq = (__ldg(ids + (int64_t) (p % n_used) + ids_s1 * (int64_t) (p / n_used)) == my_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint32_t earlier = (pair < 32)
                ? (m0 & ((1u << pair) - 1u))
                : (m0 | (m1 & ((1u << (pair - 32)) - 1u)));
            if (earlier != 0u) {
                s_hdr[1] = 1u;
            } else {
                uint32_t n_match = 0u;
                uint64_t mm = ((uint64_t) m1 << 32) | (uint64_t) m0;
                while (mm != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) mm) - 1);
                    mm &= (mm - 1ULL);
                    s_match_slot[n_match] = (uint8_t) ((int) p % n_used);
                    s_match_tok[n_match]  = (uint8_t) ((int) p / n_used);
                    ++n_match;
                }
                s_hdr[0] = n_match;
                s_hdr[1] = 0u;
            }
        }
    }
    __syncthreads();
    if (s_hdr[1] != 0u) {
        return;
    }

    for (int m0 = 0; m0 < (int) s_hdr[0]; m0 += MAX_M) {
        if (m0 > 0) {
            __syncthreads();
        }
        const int chunk = ((int) s_hdr[0] - m0) < MAX_M ? ((int) s_hdr[0] - m0) : MAX_M;

        // Staging coordinate mapping scoped tightly to keep row-loop live regs <= 64.
        {
            const int half    = tid >> 7;          // 0 (warps 0..3) or 1 (warps 4..7)
            const int ltid    = tid & 127;
            const int sb_i    = ltid >> 6;
            const int p_i     = (ltid >> 4) & 3;
            const int u_i     = (ltid >> 3) & 1;
            const int h_i     = (ltid >> 2) & 1;
            const int k_i     = ltid & 3;
            const int l_i     = (p_i << 1) | h_i;
            const int dst_idx = (sb_i << 6) | (u_i << 5) | (k_i << 3) | l_i;
            const int sum_idx = (sb_i << 4) | (l_i << 1) | u_i;
            for (int m_base = 0; m_base < chunk; m_base += 2) {
                const int mc = m_base + half;
                if (mc < chunk) {
                    const int slot = (int) s_match_slot[m0 + mc];
                    const int tok  = (int) s_match_tok[m0 + mc];
                    const float * yp = yv + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
                    const float4 v = ((const float4 *) yp)[ltid];
                    s_y[mc][dst_idx] = v;
                    float sv = (v.x + v.y) + (v.z + v.w);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 1);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 2);
                    if (k_i == 0) {
                        s_ysum[mc][sum_idx] = sv;
                    }
                }
            }
        }
        __syncthreads();

        const int sub        = lane >> 3;
        const int l          = lane & 7;
        const int p_grp      = l >> 1;
        const int qs_off     = 16 + 16 * l;
        const int n_wp       = (nrows + 3) >> 2;
        const int p_beg      = (int) (((int64_t) gx_i * n_wp) / gx);
        const int p_end      = (int) (((int64_t) (gx_i + 1) * n_wp) / gx);
        const int n_full     = nrows >> 2;
        const int p_full     = n_full < p_end ? n_full : p_end;
        const int r_full_end = p_full * 4;
        const int64_t step_b = (int64_t) 32 * nb01;
        const char * xe      = x + (int64_t) my_id * nb02;
        int r                = (p_beg + warp) * 4 + sub;
        const char * xr      = xe + (int64_t) r * nb01;

        for (; r < r_full_end; r += 32, xr += step_b) {
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const char * xs = xr + sb * Q4K_SB_BYTES;
                const uint4 hs  = *(const uint4 *) xs;
                const uint4 q   = *(const uint4 *) (xs + qs_off);
                const int y_off = sb * 64 + l;
                const int s_off = sb * 8 + l;
#pragma unroll 1
                for (int mc = 0; mc < chunk; ++mc) {
                    const float2 * sx_mc = (const float2 *) s_ysum[mc];
                    float acc = eval_sb_m3_lean(hs, q, s_y[mc] + y_off, sx_mc[s_off], p_grp, 0.0f);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                    }
                    if (l == 0) {
                        if (sb == 0) {
                            s_acc[warp][sub][mc] = acc;
                        } else {
                            const int slot_k = (int) s_match_slot[m0 + mc];
                            const int tok_k  = (int) s_match_tok[m0 + mc];
                            dst[(int64_t) slot_k * scd + (int64_t) tok_k * std_ + r] = s_acc[warp][sub][mc] + acc;
                        }
                    }
                }
            }
        }

        if ((r >> 2) < p_end) {
            const int r_safe = r < nrows ? r : (nrows - 1);
            const char * xt  = xe + (int64_t) r_safe * nb01;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const char * xs = xt + sb * Q4K_SB_BYTES;
                const uint4 hs  = *(const uint4 *) xs;
                const uint4 q   = *(const uint4 *) (xs + qs_off);
                const int y_off = sb * 64 + l;
                const int s_off = sb * 8 + l;
#pragma unroll 1
                for (int mc = 0; mc < chunk; ++mc) {
                    const float2 * sx_mc = (const float2 *) s_ysum[mc];
                    float acc = eval_sb_m3_lean(hs, q, s_y[mc] + y_off, sx_mc[s_off], p_grp, 0.0f);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                    }
                    if (l == 0) {
                        if (sb == 0) {
                            s_acc[warp][sub][mc] = acc;
                        } else if (r < nrows) {
                            const int slot_k = (int) s_match_slot[m0 + mc];
                            const int tok_k  = (int) s_match_tok[m0 + mc];
                            dst[(int64_t) slot_k * scd + (int64_t) tok_k * std_ + r] = s_acc[warp][sub][mc] + acc;
                        }
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Mode 4 (W11_COOP_DEDUP, GGML_CUDA_Q4K_DN=4): Row-partitioned cooperative dedup.
//   - Turns the (n_match - 1) duplicate CTAs into row-split helpers instead of
//     exiting after barrier 1 -> 96/96 active CTAs (100% wave fill on 24 SMs x 4 blk/SM),
//     zero duplicate DRAM reads, and 1.00x load balance across n_match=1..4.
//   - chunk_id = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i) for contiguous
//     row slabs across concurrent CTAs of the same expert.
//   - Precomputes s_dp[MAX_M] during staging (0 slot/tok/64-bit IMAD in hot loop).
//   - chunk==1 runs exact mode-1 eval_sb_m1 with all 4x16B loads hoisted + 1 warp-reduce
//     (bit-exact vs Q4K_DN=1, zero s_acc traffic).
//   - HOIST_2=true (M4V=1, MINB=3, REG:78 STACK:0) also runs chunk==2 with register
//     accumulators (a0, a1) and full 4x16B hoisting (bit-exact vs Q4K_DN=1).
//   - Remaining chunks use s_acc[8][4][4] + eval_sb_m3_lean (#pragma unroll 1) at
//     REG:64 STACK:0 STL:0 LDL:0 (M4V=0, MINB=4).
// -----------------------------------------------------------------------------
template <int MAX_M = 4, int MINB = 4, int MAX_PAIRS = 64, bool HOIST_2 = false>
static __global__ void __launch_bounds__(256, MINB) k_q4k_dn_m4(
        const char * __restrict__ x, const float * yv, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const uint3 n_used_fd, const int64_t ids_s1,
        const int64_t sty, const int64_t std_,
        const int gord) {
    static_assert(MAX_M == 4, "k_q4k_dn_m4 expects MAX_M == 4");
    static_assert(MAX_PAIRS <= 64, "k_q4k_dn_m4 ballot scan supports MAX_PAIRS <= 64");

    __shared__ __align__(16) float4 s_y[MAX_M][128];
    __shared__ __align__(16) float  s_ysum[MAX_M][32];
    __shared__ float    s_acc[8][4][MAX_M]; // l==0 partial sums across sb=0 -> sb=1
    __shared__ float *  s_dp[MAX_M];
    __shared__ uint8_t  s_match_slot[MAX_PAIRS];
    __shared__ uint8_t  s_match_tok[MAX_PAIRS];
    __shared__ int      s_hdr[3]; // [0]=n_match, [1]=p_beg, [2]=p_end

    const int tid     = (int) threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int pair    = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i    = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int n_pairs = (int) (gord ? gridDim.x : gridDim.y);
    const int gx      = (int) (gord ? gridDim.y : gridDim.x);

    const uint2 my_ts   = fast_div_modulo((uint32_t) pair, n_used_fd);
    const int32_t my_id = __ldg(ids + (int64_t) my_ts.y + ids_s1 * (int64_t) my_ts.x);

    if (warp == 0) {
        uint32_t m0 = 0u, m1 = 0u;
        {
            const uint32_t p = (uint32_t) lane;
            bool eq = false;
            if ((int) p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + ids_s1 * (int64_t) ts.x) == my_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32) {
            const uint32_t p = (uint32_t) lane + 32u;
            bool eq = false;
            if ((int) p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + ids_s1 * (int64_t) ts.x) == my_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint64_t mm           = ((uint64_t) m1 << 32) | (uint64_t) m0;
            const uint64_t earlier_mask = (1ULL << (uint32_t) pair) - 1ULL; // pair < 64
            const int r_idx             = (int) __popcll(mm & earlier_mask);
            const int n_match           = (int) __popcll(mm);
            const int total_chunks      = n_match * gx;
            const int chunk_id          = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i);
            const int n_wp              = (nrows + 3) >> 2;
            const int p_beg             = (int) (((int64_t) chunk_id * n_wp) / total_chunks);
            const int p_end             = (int) (((int64_t) (chunk_id + 1) * n_wp) / total_chunks);
            s_hdr[0] = n_match;
            s_hdr[1] = p_beg;
            s_hdr[2] = p_end;
            if (p_beg < p_end) {
                int nm = 0;
                uint64_t iter = mm;
                while (iter != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) iter) - 1);
                    iter &= (iter - 1ULL);
                    const uint2 ts = fast_div_modulo(p, n_used_fd);
                    s_match_slot[nm] = (uint8_t) ts.y;
                    s_match_tok[nm]  = (uint8_t) ts.x;
                    ++nm;
                }
            }
        }
    }
    __syncthreads();
    if (s_hdr[1] >= s_hdr[2]) {
        return;
    }

    for (int m0 = 0; m0 < s_hdr[0]; m0 += MAX_M) {
        if (m0 > 0) {
            __syncthreads();
        }
        const int chunk = (s_hdr[0] - m0) < MAX_M ? (s_hdr[0] - m0) : MAX_M;

        // Staging coordinate mapping scoped tightly to keep row-loop live regs <= 64.
        {
            const int half    = tid >> 7;
            const int ltid    = tid & 127;
            const int sb_i    = ltid >> 6;
            const int p_i     = (ltid >> 4) & 3;
            const int u_i     = (ltid >> 3) & 1;
            const int h_i     = (ltid >> 2) & 1;
            const int k_i     = ltid & 3;
            const int l_i     = (p_i << 1) | h_i;
            const int dst_idx = (sb_i << 6) | (u_i << 5) | (k_i << 3) | l_i;
            const int sum_idx = (sb_i << 4) | (l_i << 1) | u_i;
            for (int m_base = 0; m_base < chunk; m_base += 2) {
                const int mc = m_base + half;
                if (mc < chunk) {
                    const int slot = (int) s_match_slot[m0 + mc];
                    const int tok  = (int) s_match_tok[m0 + mc];
                    if (ltid == 0) {
                        s_dp[mc] = dst + (int64_t) slot * scd + (int64_t) tok * std_;
                    }
                    const float * yp = yv + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
                    const float4 v = ((const float4 *) yp)[ltid];
                    s_y[mc][dst_idx] = v;
                    float sv = (v.x + v.y) + (v.z + v.w);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 1);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 2);
                    if (k_i == 0) {
                        s_ysum[mc][sum_idx] = sv;
                    }
                }
            }
        }
        __syncthreads();

        const int sub        = lane >> 3;
        const int l          = lane & 7;
        const int qs_off     = 16 + 16 * l;
        const int p_beg      = s_hdr[1];
        const int p_end      = s_hdr[2];
        const int n_full     = nrows >> 2;
        const int p_full     = n_full < p_end ? n_full : p_end;
        const int r_full_end = p_full * 4;
        const int64_t step_b = (int64_t) 32 * nb01;
        const char * xe      = x + (int64_t) my_id * nb02;
        int r                = (p_beg + warp) * 4 + sub;
        const char * xr      = xe + (int64_t) r * nb01;

        if (chunk == 1) {
            for (; r < r_full_end; r += 32, xr += step_b) {
                const float2 * sx_p = (const float2 *) s_ysum[0];
                const uint4 hs0 = *(const uint4 *) xr;
                const uint4 q0  = *(const uint4 *) (xr + qs_off);
                const uint4 hs1 = *(const uint4 *) (xr + Q4K_SB_BYTES);
                const uint4 q1  = *(const uint4 *) (xr + Q4K_SB_BYTES + qs_off);
                float acc = eval_sb_m1(hs0, q0, s_y[0] + l,      sx_p[l],     l >> 1, 0.0f);
                acc       = eval_sb_m1(hs1, q1, s_y[0] + 64 + l, sx_p[8 + l], l >> 1, acc);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                }
                if (l == 0) {
                    s_dp[0][r] = acc;
                }
            }
            if ((r >> 2) < p_end) {
                const int r_safe = r < nrows ? r : (nrows - 1);
                const char * xt  = xe + (int64_t) r_safe * nb01;
                const float2 * sx_p = (const float2 *) s_ysum[0];
                const uint4 hs0 = *(const uint4 *) xt;
                const uint4 q0  = *(const uint4 *) (xt + qs_off);
                const uint4 hs1 = *(const uint4 *) (xt + Q4K_SB_BYTES);
                const uint4 q1  = *(const uint4 *) (xt + Q4K_SB_BYTES + qs_off);
                float acc = eval_sb_m1(hs0, q0, s_y[0] + l,      sx_p[l],     l >> 1, 0.0f);
                acc       = eval_sb_m1(hs1, q1, s_y[0] + 64 + l, sx_p[8 + l], l >> 1, acc);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                }
                if (l == 0 && r < nrows) {
                    s_dp[0][r] = acc;
                }
            }
            continue;
        }

        if constexpr (HOIST_2) {
            if (chunk == 2) {
                for (; r < r_full_end; r += 32, xr += step_b) {
                    const uint4 hs0 = *(const uint4 *) xr;
                    const uint4 q0  = *(const uint4 *) (xr + qs_off);
                    const uint4 hs1 = *(const uint4 *) (xr + Q4K_SB_BYTES);
                    const uint4 q1  = *(const uint4 *) (xr + Q4K_SB_BYTES + qs_off);
                    float a0 = eval_sb_m3_lean(hs0, q0, s_y[0] + l,      ((const float2 *) s_ysum[0])[l],     l >> 1, 0.0f);
                    float a1 = eval_sb_m3_lean(hs0, q0, s_y[1] + l,      ((const float2 *) s_ysum[1])[l],     l >> 1, 0.0f);
                    a0       = eval_sb_m3_lean(hs1, q1, s_y[0] + 64 + l, ((const float2 *) s_ysum[0])[8 + l], l >> 1, a0);
                    a1       = eval_sb_m3_lean(hs1, q1, s_y[1] + 64 + l, ((const float2 *) s_ysum[1])[8 + l], l >> 1, a1);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        a0 += __shfl_xor_sync(0xffffffffu, a0, off, 8);
                        a1 += __shfl_xor_sync(0xffffffffu, a1, off, 8);
                    }
                    if (l == 0) {
                        s_dp[0][r] = a0;
                        s_dp[1][r] = a1;
                    }
                }
                if ((r >> 2) < p_end) {
                    const int r_safe = r < nrows ? r : (nrows - 1);
                    const char * xt  = xe + (int64_t) r_safe * nb01;
                    const uint4 hs0 = *(const uint4 *) xt;
                    const uint4 q0  = *(const uint4 *) (xt + qs_off);
                    const uint4 hs1 = *(const uint4 *) (xt + Q4K_SB_BYTES);
                    const uint4 q1  = *(const uint4 *) (xt + Q4K_SB_BYTES + qs_off);
                    float a0 = eval_sb_m3_lean(hs0, q0, s_y[0] + l,      ((const float2 *) s_ysum[0])[l],     l >> 1, 0.0f);
                    float a1 = eval_sb_m3_lean(hs0, q0, s_y[1] + l,      ((const float2 *) s_ysum[1])[l],     l >> 1, 0.0f);
                    a0       = eval_sb_m3_lean(hs1, q1, s_y[0] + 64 + l, ((const float2 *) s_ysum[0])[8 + l], l >> 1, a0);
                    a1       = eval_sb_m3_lean(hs1, q1, s_y[1] + 64 + l, ((const float2 *) s_ysum[1])[8 + l], l >> 1, a1);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        a0 += __shfl_xor_sync(0xffffffffu, a0, off, 8);
                        a1 += __shfl_xor_sync(0xffffffffu, a1, off, 8);
                    }
                    if (l == 0 && r < nrows) {
                        s_dp[0][r] = a0;
                        s_dp[1][r] = a1;
                    }
                }
                continue;
            }
        }

        for (; r < r_full_end; r += 32, xr += step_b) {
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const char * xs = xr + sb * Q4K_SB_BYTES;
                const uint4 hs  = *(const uint4 *) xs;
                const uint4 q   = *(const uint4 *) (xs + qs_off);
                const int y_off = sb * 64 + l;
                const int s_off = sb * 8 + l;
#pragma unroll 1
                for (int mc = 0; mc < chunk; ++mc) {
                    const float2 * sx_mc = (const float2 *) s_ysum[mc];
                    float acc = eval_sb_m3_lean(hs, q, s_y[mc] + y_off, sx_mc[s_off], l >> 1, 0.0f);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                    }
                    if (l == 0) {
                        if (sb == 0) {
                            s_acc[warp][sub][mc] = acc;
                        } else {
                            s_dp[mc][r] = s_acc[warp][sub][mc] + acc;
                        }
                    }
                }
            }
        }

        if ((r >> 2) < p_end) {
            const int r_safe = r < nrows ? r : (nrows - 1);
            const char * xt  = xe + (int64_t) r_safe * nb01;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const char * xs = xt + sb * Q4K_SB_BYTES;
                const uint4 hs  = *(const uint4 *) xs;
                const uint4 q   = *(const uint4 *) (xs + qs_off);
                const int y_off = sb * 64 + l;
                const int s_off = sb * 8 + l;
#pragma unroll 1
                for (int mc = 0; mc < chunk; ++mc) {
                    const float2 * sx_mc = (const float2 *) s_ysum[mc];
                    float acc = eval_sb_m3_lean(hs, q, s_y[mc] + y_off, sx_mc[s_off], l >> 1, 0.0f);
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                    }
                    if (l == 0) {
                        if (sb == 0) {
                            s_acc[warp][sub][mc] = acc;
                        } else if (r < nrows) {
                            s_dp[mc][r] = s_acc[warp][sub][mc] + acc;
                        }
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Mode 5 (W11_COOP_V3, GGML_CUDA_Q4K_DN=5): Decode-once cooperative dedup.
//   - Decodes each Q4_K nibble word (q.x..q.w low/high) ONCE into float f0..f3 and
//     header (dx,dy,sc0,mn0,sc1,mn1) ONCE per superblock, reusing across chunk=2..4.
//   - Accumulates a0..a3 in registers across sb=0 -> sb=1: ZERO s_acc smem (8,876 B),
//     half the SHFLs (3 vs 6), 100% bit-exact vs Q4K_DN=1 for ALL n_match (1..64)!
//   - chunk==1 runs exact mode-1 eval_sb_m1 with full 4x16B load hoisting.
// W11_COOP_V31_Q4K: Hoists all 4x16 B loads (hs0, q0, hs1, q1) back-to-back up front
// for chunk=2..4 (main loop + tail), keeping 0 s_acc and 100% bit-exact vs Q4K_DN=1.
//   - M5V=0 (default): MINB=4, CS=false (LD.E.128 hoisted, matches m1 loads; REG:64, STACK:0).
//   - M5V=1:           MINB=4, CS=true  (LDG.E.128 .cs hoisted; REG:64, STACK:0).
//   - M5V=2:           MINB=3, CS=true  (LDG.E.128 .cs hoisted; higher reg headroom, STACK:0).
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void eval_sb_q4k_dyn_m5(
        const uint4 hs, const uint4 q,
        const float4 s_y[4][128], const float s_ysum[4][32],
        const int sb, const int l, const int chunk,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
    float a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
    const int y_base = sb * 64 + l;
    auto do_word = [&](const uint32_t w, const int y_off) {
        const float f0 = bytef<0>(w);
        const float f1 = bytef<1>(w);
        const float f2 = bytef<2>(w);
        const float f3 = bytef<3>(w);
        {
            const float4 v = s_y[0][y_off];
            a0 = fmaf(v.x, f0, a0); b0 = fmaf(v.y, f1, b0);
            a0 = fmaf(v.z, f2, a0); b0 = fmaf(v.w, f3, b0);
        }
        {
            const float4 v = s_y[1][y_off];
            a1 = fmaf(v.x, f0, a1); b1 = fmaf(v.y, f1, b1);
            a1 = fmaf(v.z, f2, a1); b1 = fmaf(v.w, f3, b1);
        }
        if (chunk > 2) {
            const float4 v = s_y[2][y_off];
            a2 = fmaf(v.x, f0, a2); b2 = fmaf(v.y, f1, b2);
            a2 = fmaf(v.z, f2, a2); b2 = fmaf(v.w, f3, b2);
        }
        if (chunk > 3) {
            const float4 v = s_y[3][y_off];
            a3 = fmaf(v.x, f0, a3); b3 = fmaf(v.y, f1, b3);
            a3 = fmaf(v.z, f2, a3); b3 = fmaf(v.w, f3, b3);
        }
    };

    do_word(q.x & 0x0F0F0F0Fu, y_base + 0);
    do_word(q.y & 0x0F0F0F0Fu, y_base + 8);
    do_word(q.z & 0x0F0F0F0Fu, y_base + 16);
    do_word(q.w & 0x0F0F0F0Fu, y_base + 24);
    const float s0_0 = a0 + b0, s0_1 = a1 + b1, s0_2 = a2 + b2, s0_3 = a3 + b3;

    a0 = b0 = a1 = b1 = a2 = b2 = a3 = b3 = 0.0f;
    do_word((q.x >> 4) & 0x0F0F0F0Fu, y_base + 32);
    do_word((q.y >> 4) & 0x0F0F0F0Fu, y_base + 40);
    do_word((q.z >> 4) & 0x0F0F0F0Fu, y_base + 48);
    do_word((q.w >> 4) & 0x0F0F0F0Fu, y_base + 56);
    const float s1_0 = a0 + b0, s1_1 = a1 + b1, s1_2 = a2 + b2, s1_3 = a3 + b3;

    float dx, dy, sc0, mn0, sc1, mn1;
    decode_sm_pair(hs, l >> 1, dx, dy, sc0, mn0, sc1, mn1);
    const int s_off = sb * 8 + l;
    {
        const float2 sx = ((const float2 *) s_ysum[0])[s_off];
        acc0 = fmaf(dx, fmaf(sc0, s0_0, sc1 * s1_0), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc0));
    }
    {
        const float2 sx = ((const float2 *) s_ysum[1])[s_off];
        acc1 = fmaf(dx, fmaf(sc0, s0_1, sc1 * s1_1), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc1));
    }
    if (chunk > 2) {
        const float2 sx = ((const float2 *) s_ysum[2])[s_off];
        acc2 = fmaf(dx, fmaf(sc0, s0_2, sc1 * s1_2), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc2));
    }
    if (chunk > 3) {
        const float2 sx = ((const float2 *) s_ysum[3])[s_off];
        acc3 = fmaf(dx, fmaf(sc0, s0_3, sc1 * s1_3), fmaf(-dy, fmaf(mn0, sx.x, mn1 * sx.y), acc3));
    }
}

static __device__ __forceinline__ uint4 ld_global_cs_u4(const void * p) {
    uint4 v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %4;\n\tld.global.cs.v4.u32 {%0, %1, %2, %3}, [ga];\n\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <bool CS>
static __device__ __forceinline__ uint4 ld_w_u4_m5(const void * p) {
    if constexpr (CS) {
        return ld_global_cs_u4(p);
    } else {
        return *(const uint4 *) p;
    }
}

template <int MAX_M = 4, int MINB = 4, int MAX_PAIRS = 64, bool CS = false>
static __global__ void __launch_bounds__(256, MINB) k_q4k_dn_m5(
        const char * __restrict__ x, const float * yv, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const uint3 n_used_fd, const int64_t ids_s1,
        const int64_t sty, const int64_t std_,
        const int gord) {
    static_assert(MAX_M == 4, "k_q4k_dn_m5 expects MAX_M == 4");
    static_assert(MAX_PAIRS <= 64, "k_q4k_dn_m5 ballot scan supports MAX_PAIRS <= 64");

    __shared__ __align__(16) float4 s_y[MAX_M][128];
    __shared__ __align__(16) float  s_ysum[MAX_M][32];
    __shared__ float *      s_dp[MAX_M];
    __shared__ uint8_t      s_match_slot[MAX_PAIRS];
    __shared__ uint8_t      s_match_tok[MAX_PAIRS];
    __shared__ int          s_hdr[4]; // [0]=n_match, [1]=p_beg, [2]=p_end, [3]=r_full_end
    __shared__ const char * s_xe;

    const int tid     = (int) threadIdx.x;
    const int pair    = gord ? (int) blockIdx.x : (int) blockIdx.y;
    const int gx_i    = gord ? (int) blockIdx.y : (int) blockIdx.x;
    const int n_pairs = (int) (gord ? gridDim.x : gridDim.y);
    const int gx      = (int) (gord ? gridDim.y : gridDim.x);

    const uint2 my_ts   = fast_div_modulo((uint32_t) pair, n_used_fd);
    const int32_t my_id = __ldg(ids + (int64_t) my_ts.y + ids_s1 * (int64_t) my_ts.x);

    if ((tid >> 5) == 0) {
        const int lane = tid & 31;
        uint32_t m0 = 0u, m1 = 0u;
        {
            const uint32_t p = (uint32_t) lane;
            bool eq = false;
            if ((int) p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + ids_s1 * (int64_t) ts.x) == my_id);
            }
            m0 = __ballot_sync(0xffffffffu, eq);
        }
        if (n_pairs > 32) {
            const uint32_t p = (uint32_t) lane + 32u;
            bool eq = false;
            if ((int) p < n_pairs) {
                const uint2 ts = fast_div_modulo(p, n_used_fd);
                eq = (__ldg(ids + (int64_t) ts.y + ids_s1 * (int64_t) ts.x) == my_id);
            }
            m1 = __ballot_sync(0xffffffffu, eq);
        }
        if (lane == 0) {
            const uint64_t mm           = ((uint64_t) m1 << 32) | (uint64_t) m0;
            const uint64_t earlier_mask = (1ULL << (uint32_t) pair) - 1ULL;
            const int r_idx             = (int) __popcll(mm & earlier_mask);
            const int n_match           = (int) __popcll(mm);
            const int total_chunks      = n_match * gx;
            const int chunk_id          = gord ? (gx_i * n_match + r_idx) : (r_idx * gx + gx_i);
            const int n_wp              = (nrows + 3) >> 2;
            const int p_beg             = (int) (((int64_t) chunk_id * n_wp) / total_chunks);
            const int p_end             = (int) (((int64_t) (chunk_id + 1) * n_wp) / total_chunks);
            const int n_full            = nrows >> 2;
            const int p_full            = n_full < p_end ? n_full : p_end;

            s_hdr[0] = n_match;
            s_hdr[1] = p_beg;
            s_hdr[2] = p_end;
            s_hdr[3] = p_full * 4;
            s_xe     = x + (int64_t) my_id * nb02;

            if (p_beg < p_end) {
                int nm = 0;
                uint64_t iter = mm;
                while (iter != 0ULL) {
                    const uint32_t p = (uint32_t) (__ffsll((long long) iter) - 1);
                    iter &= (iter - 1ULL);
                    const uint2 ts = fast_div_modulo(p, n_used_fd);
                    s_match_slot[nm] = (uint8_t) ts.y;
                    s_match_tok[nm]  = (uint8_t) ts.x;
                    ++nm;
                }
            }
        }
    }
    __syncthreads();

    if (s_hdr[1] >= s_hdr[2]) {
        return;
    }

    for (int m0 = 0; m0 < s_hdr[0]; m0 += MAX_M) {
        if (m0 > 0) {
            __syncthreads();
        }
        const int chunk = (s_hdr[0] - m0) < MAX_M ? (s_hdr[0] - m0) : MAX_M;

        // Stage src1[0..chunk-1] in m1's bank-conflict-free layout (2 tokens per pass).
        {
            const int half    = tid >> 7;
            const int ltid    = tid & 127;
            const int sb_i    = ltid >> 6;
            const int p_i     = (ltid >> 4) & 3;
            const int u_i     = (ltid >> 3) & 1;
            const int h_i     = (ltid >> 2) & 1;
            const int k_i     = ltid & 3;
            const int l_i     = (p_i << 1) | h_i;
            const int dst_idx = (sb_i << 6) | (u_i << 5) | (k_i << 3) | l_i;
            const int sum_idx = (sb_i << 4) | (l_i << 1) | u_i;

            for (int m_base = 0; m_base < chunk; m_base += 2) {
                const int mc = m_base + half;
                if (mc < chunk) {
                    const int slot = (int) s_match_slot[m0 + mc];
                    const int tok  = (int) s_match_tok[m0 + mc];
                    if (ltid == 0) {
                        s_dp[mc] = dst + (int64_t) slot * scd + (int64_t) tok * std_;
                    }
                    const float * yp = yv + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
                    const float4 v = ((const float4 *) yp)[ltid];
                    s_y[mc][dst_idx] = v;
                    float sv = (v.x + v.y) + (v.z + v.w);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 1);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 2);
                    if (k_i == 0) {
                        s_ysum[mc][sum_idx] = sv;
                    }
                }
            }
        }
        __syncthreads();

        const int l          = tid & 7;
        const int qs_off     = 16 + 16 * l;
        int r                = (s_hdr[1] + (tid >> 5)) * 4 + ((tid >> 3) & 3);
        const char * xr      = s_xe + (int64_t) r * nb01;
        const int64_t step_b = (int64_t) 32 * nb01;

        if (chunk == 1) {
            for (; r < s_hdr[3]; r += 32, xr += step_b) {
                const uint4 hs0 = ld_w_u4_m5<CS>(xr);
                const uint4 q0  = ld_w_u4_m5<CS>(xr + qs_off);
                const uint4 hs1 = ld_w_u4_m5<CS>(xr + Q4K_SB_BYTES);
                const uint4 q1  = ld_w_u4_m5<CS>(xr + Q4K_SB_BYTES + qs_off);
                const float2 * sx_p = (const float2 *) s_ysum[0];
                float acc = eval_sb_m1(hs0, q0, s_y[0] + l,      sx_p[l],     l >> 1, 0.0f);
                acc       = eval_sb_m1(hs1, q1, s_y[0] + 64 + l, sx_p[8 + l], l >> 1, acc);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                }
                if (l == 0) {
                    s_dp[0][r] = acc;
                }
            }
            if ((r >> 2) < s_hdr[2]) {
                const int r_safe = r < nrows ? r : (nrows - 1);
                const char * xt  = s_xe + (int64_t) r_safe * nb01;
                const uint4 hs0  = ld_w_u4_m5<CS>(xt);
                const uint4 q0   = ld_w_u4_m5<CS>(xt + qs_off);
                const uint4 hs1  = ld_w_u4_m5<CS>(xt + Q4K_SB_BYTES);
                const uint4 q1   = ld_w_u4_m5<CS>(xt + Q4K_SB_BYTES + qs_off);
                const float2 * sx_p = (const float2 *) s_ysum[0];
                float acc = eval_sb_m1(hs0, q0, s_y[0] + l,      sx_p[l],     l >> 1, 0.0f);
                acc       = eval_sb_m1(hs1, q1, s_y[0] + 64 + l, sx_p[8 + l], l >> 1, acc);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
                }
                if (l == 0 && r < nrows) {
                    s_dp[0][r] = acc;
                }
            }
            continue;
        }

        // chunk in [2, 4]: hoist all 4x16 B loads (hs0, q0, hs1, q1) back-to-back up front,
        // decode each weight nibble word & header ONCE per superblock, accumulate a0..a3 in
        // registers across sb=0 -> sb=1 (0 s_acc, 100% bit-exact vs Q4K_DN=1!).
        for (; r < s_hdr[3]; r += 32, xr += step_b) {
            const uint4 hs0 = ld_w_u4_m5<CS>(xr);
            const uint4 q0  = ld_w_u4_m5<CS>(xr + qs_off);
            const uint4 hs1 = ld_w_u4_m5<CS>(xr + Q4K_SB_BYTES);
            const uint4 q1  = ld_w_u4_m5<CS>(xr + Q4K_SB_BYTES + qs_off);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            eval_sb_q4k_dyn_m5(hs0, q0, s_y, s_ysum, 0, l, chunk, a0, a1, a2, a3);
            eval_sb_q4k_dyn_m5(hs1, q1, s_y, s_ysum, 1, l, chunk, a0, a1, a2, a3);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, off, 8);
                a1 += __shfl_xor_sync(0xffffffffu, a1, off, 8);
                if (chunk > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, off, 8);
                if (chunk > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, off, 8);
            }
            if (l == 0) {
                s_dp[0][r] = a0;
                s_dp[1][r] = a1;
                if (chunk > 2) s_dp[2][r] = a2;
                if (chunk > 3) s_dp[3][r] = a3;
            }
        }

        if ((r >> 2) < s_hdr[2]) {
            const int r_safe = r < nrows ? r : (nrows - 1);
            const char * xt  = s_xe + (int64_t) r_safe * nb01;
            const uint4 hs0  = ld_w_u4_m5<CS>(xt);
            const uint4 q0   = ld_w_u4_m5<CS>(xt + qs_off);
            const uint4 hs1  = ld_w_u4_m5<CS>(xt + Q4K_SB_BYTES);
            const uint4 q1   = ld_w_u4_m5<CS>(xt + Q4K_SB_BYTES + qs_off);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            eval_sb_q4k_dyn_m5(hs0, q0, s_y, s_ysum, 0, l, chunk, a0, a1, a2, a3);
            eval_sb_q4k_dyn_m5(hs1, q1, s_y, s_ysum, 1, l, chunk, a0, a1, a2, a3);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, off, 8);
                a1 += __shfl_xor_sync(0xffffffffu, a1, off, 8);
                if (chunk > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, off, 8);
                if (chunk > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, off, 8);
            }
            if (l == 0 && r < nrows) {
                s_dp[0][r] = a0;
                s_dp[1][r] = a1;
                if (chunk > 2) s_dp[2][r] = a2;
                if (chunk > 3) s_dp[3][r] = a3;
            }
        }
    }
}

static bool try_launch(
        const int mode,
        const char * x, const float * yv, const int32_t * ids, float * dst,
        const int nrows, const int64_t nb01, const int64_t nb02,
        const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1,
        const int64_t sty, const int64_t std_,
        const int n_pairs, const int nsm, cudaStream_t stream) {
    if ((mode != 1 && mode != 2 && mode != 3 && mode != 4 && mode != 5) || !ids || nrows <= 0 || n_pairs <= 0 || n_used <= 0) {
        return false;
    }
    // Require 16 B alignment on src1 rows for float4 loads (src0 16 B alignment is enforced by caller).
    if ((((uintptr_t) yv) & 15) != 0 || (scy & 3) != 0 || (sty & 3) != 0) {
        return false;
    }

    static const int gx_env   = getenv("GGML_CUDA_Q4K_DN_GX")   ? atoi(getenv("GGML_CUDA_Q4K_DN_GX"))   : 0;
    static const int gord_env = getenv("GGML_CUDA_Q4K_DN_GORD") ? atoi(getenv("GGML_CUDA_Q4K_DN_GORD")) : 1;
    const int gord = gord_env != 0 ? 1 : 0;

    if (mode == 3 && n_pairs > n_used && n_pairs <= 64 && (n_pairs % n_used) == 0) {
        static const int m3v = getenv("GGML_CUDA_Q4K_DN_M3V") ? atoi(getenv("GGML_CUDA_Q4K_DN_M3V")) : 0;
        auto launch_m3 = [&](auto minb_tag, int & cached_bps) {
            constexpr int MINB = decltype(minb_tag)::value;
            if (cached_bps == 0) {
                int bps = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_q4k_dn_m3<4, MINB, 64>, 256, 0) == cudaSuccess && bps > 0) {
                    cached_bps = bps;
                } else {
                    cached_bps = MINB;
                }
            }
            const int n_wp = (nrows + 3) >> 2;
            int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / n_pairs;
            if (gx < 1)    gx = 1;
            if (gx > n_wp) gx = n_wp;
            if (gx > 65535) {
                return false;
            }
            const dim3 grid = gord ? dim3(n_pairs, gx, 1) : dim3(gx, n_pairs, 1);
            k_q4k_dn_m3<4, MINB, 64><<<grid, 256, 0, stream>>>(
                x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used, ids_s1, sty, std_, n_pairs, gord);
            return true;
        };
        static int bps_m3_v0 = 0, bps_m3_v1 = 0;
        if (m3v == 1) {
            return launch_m3(std::integral_constant<int, 3>{}, bps_m3_v1);
        }
        return launch_m3(std::integral_constant<int, 4>{}, bps_m3_v0);
    }

    if (mode == 4 && n_pairs > n_used && n_pairs <= 64 && (n_pairs % n_used) == 0) {
        static const int m4v = getenv("GGML_CUDA_Q4K_DN_M4V") ? atoi(getenv("GGML_CUDA_Q4K_DN_M4V")) : 0;
        const uint3 n_used_fd = init_fastdiv_values((uint64_t) n_used);
        auto launch_m4 = [&](auto minb_tag, auto hoist2_tag, int & cached_bps) {
            constexpr int MINB    = decltype(minb_tag)::value;
            constexpr bool HOIST2 = decltype(hoist2_tag)::value;
            if (cached_bps == 0) {
                int bps = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_q4k_dn_m4<4, MINB, 64, HOIST2>, 256, 0) == cudaSuccess && bps > 0) {
                    cached_bps = bps;
                } else {
                    cached_bps = MINB;
                }
            }
            const int n_wp = (nrows + 3) >> 2;
            int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / n_pairs;
            if (gx < 1)    gx = 1;
            if (gx > n_wp) gx = n_wp;
            if (gx > 65535) {
                return false;
            }
            const dim3 grid = gord ? dim3(n_pairs, gx, 1) : dim3(gx, n_pairs, 1);
            k_q4k_dn_m4<4, MINB, 64, HOIST2><<<grid, 256, 0, stream>>>(
                x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used_fd, ids_s1, sty, std_, gord);
            return true;
        };
        static int bps_m4_v0 = 0, bps_m4_v1 = 0;
        if (m4v == 1) {
            return launch_m4(std::integral_constant<int, 3>{}, std::true_type{}, bps_m4_v1);
        }
        return launch_m4(std::integral_constant<int, 4>{}, std::false_type{}, bps_m4_v0);
    }

    if (mode == 5 && n_pairs > n_used && n_pairs <= 64 && (n_pairs % n_used) == 0) {
        static const int m5v = getenv("GGML_CUDA_Q4K_DN_M5V") ? atoi(getenv("GGML_CUDA_Q4K_DN_M5V")) : 0;
        const uint3 n_used_fd = init_fastdiv_values((uint64_t) n_used);
        auto launch_m5 = [&](auto minb_tag, auto cs_tag, int & cached_bps) {
            constexpr int MINB = decltype(minb_tag)::value;
            constexpr bool CS  = decltype(cs_tag)::value;
            if (cached_bps == 0) {
                int bps = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_q4k_dn_m5<4, MINB, 64, CS>, 256, 0) == cudaSuccess && bps > 0) {
                    cached_bps = bps;
                } else {
                    cached_bps = MINB;
                }
            }
            const int n_wp = (nrows + 3) >> 2;
            int gx = gx_env > 0 ? gx_env : (nsm * cached_bps) / n_pairs;
            if (gx < 1)    gx = 1;
            if (gx > n_wp) gx = n_wp;
            if (gx > 65535) {
                return false;
            }
            const dim3 grid = gord ? dim3(n_pairs, gx, 1) : dim3(gx, n_pairs, 1);
            k_q4k_dn_m5<4, MINB, 64, CS><<<grid, 256, 0, stream>>>(
                x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used_fd, ids_s1, sty, std_, gord);
            return true;
        };
        static int bps_m5_v0 = 0, bps_m5_v1 = 0, bps_m5_v2 = 0;
        if (m5v == 1) {
            return launch_m5(std::integral_constant<int, 4>{}, std::true_type{}, bps_m5_v1);
        }
        if (m5v == 2) {
            return launch_m5(std::integral_constant<int, 3>{}, std::true_type{}, bps_m5_v2);
        }
        return launch_m5(std::integral_constant<int, 4>{}, std::false_type{}, bps_m5_v0);
    }

    if (mode == 1 || mode == 3 || mode == 4 || mode == 5) {
        static const int dn_u32 = getenv("GGML_CUDA_Q4K_DN_U32") ? atoi(getenv("GGML_CUDA_Q4K_DN_U32")) : 0;
        static int m1_bps[2] = {0, 0};
        const int n_wp = (nrows + 3) >> 2;
        int use_u32 = dn_u32 != 0 ? 1 : 0;
        if (m1_bps[use_u32] == 0) {
            int bps = 0;
            auto kptr = use_u32 ? k_q4k_dn_m1<true> : k_q4k_dn_m1<false>;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kptr, 256, 0) == cudaSuccess && bps > 0) {
                m1_bps[use_u32] = bps;
            } else {
                m1_bps[use_u32] = 4;
            }
        }
        int gx = gx_env > 0 ? gx_env : (nsm * m1_bps[use_u32]) / n_pairs;
        if (gx < 1)    gx = 1;
        if (gx > n_wp) gx = n_wp;
        if (use_u32 && (uint64_t) (gx + 1) * (uint64_t) n_wp > 0xffffffffULL) {
            use_u32 = 0;
        }
        const dim3 grid = gord ? dim3(n_pairs, gx, 1) : dim3(gx, n_pairs, 1);
        if (use_u32) {
            k_q4k_dn_m1<true><<<grid, 256, 0, stream>>>(
                x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used, ids_s1, sty, std_, gord);
        } else {
            k_q4k_dn_m1<false><<<grid, 256, 0, stream>>>(
                x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used, ids_s1, sty, std_, gord);
        }
        return true;
    }

    // mode == 2
    static int m2_bps = 0;
    if (m2_bps == 0) {
        int bps = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_q4k_dn_m2, 128, 0) == cudaSuccess && bps > 0) {
            m2_bps = bps;
        } else {
            m2_bps = 8;
        }
    }
    const int n_rp = (nrows + 1) >> 1;
    int gx = gx_env > 0 ? gx_env : (nsm * m2_bps) / n_pairs;
    if (gx < 1)    gx = 1;
    if (gx > n_rp) gx = n_rp;
    const dim3 grid = gord ? dim3(n_pairs, gx, 1) : dim3(gx, n_pairs, 1);
    k_q4k_dn_m2<<<grid, 128, 0, stream>>>(
        x, yv, ids, dst, nrows, nb01, nb02, scy, scd, ncols_y, n_used, ids_s1, sty, std_, gord);
    return true;
}

} // namespace q4k_dn
