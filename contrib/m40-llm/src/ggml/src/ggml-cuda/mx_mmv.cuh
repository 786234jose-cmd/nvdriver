// Maxwell (sm_5x, no dp4a) float-decode matrix-vector kernels for small-batch decode (1..4 tokens).
// Weights are decoded exactly (scales and mins folded in, in f32) and multiplied with f32 activations held
// in shared memory; no q8_1 requantization of the activations. Each weight is decoded once into registers
// and applied to all NC activation columns, so single-token drafting and multi-token verification use
// identical arithmetic.
// Lane mapping: 8 lanes per 256-weight superblock; each lane owns 2 runs of 16 weights that share a scale (see
// "Run layout" below), so scales and mins are applied once per run instead of once per weight.
// A row is handled by LPR = min(32, 8*nsb) lanes; a warp handles 32/LPR rows per pass and RPW passes;
// blocks grid-stride over rows. MUL_MAT_ID: blockIdx.y enumerates (expert slot, token) pairs; pairs sharing an
// expert are processed together as NC columns.
#pragma once
#include "common.cuh"
#include "xlist_kernels.cuh"
#include "mx_q4k_dn.cuh"

namespace mx {

constexpr int MAX_NC = 8;               // columns per op; wider ones than fit in shared memory are split into launches
constexpr int MAX_SMEM_FLOATS = 12288;  // NC*K activations kept in shared memory (48 KB, the static limit)
#ifndef MX_RPW1
#define MX_RPW1 2
#endif
#ifndef MX_RPWN
#define MX_RPWN 2
#endif

static __device__ __forceinline__ uint32_t ld4_b2(const uint8_t * p) {
    const uint16_t * q = (const uint16_t *) p;
    return q[0] | ((uint32_t) q[1] << 16);
}

static __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Exact small-integer -> float without I2F (I2F issues at 1/4 rate on sm_5x): byte K of x placed in the mantissa
// of 2^23 (0x4B0000xx), then 2^23 + bias subtracted. Both operands are exact and the difference is a small
// integer, so the result equals (float) (byte - bias) bit for bit.
template <int K> static __device__ __forceinline__ float bytef(const uint32_t x, const float base /* 2^23 + bias */) {
    return __fsub_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440 | K)), base);
}
constexpr float M23 = 8388608.0f;

// get_scale_min_k4 on the 12 scale bytes held in 3 words, j a runtime value
static __device__ __forceinline__ uint32_t byte_rt(const uint32_t * w, const int k) {
    const uint32_t x = k < 4 ? w[0] : k < 8 ? w[1] : w[2];
    return (x >> (8 * (k % 4))) & 0xFF;
}
static __device__ __forceinline__ void scale_min_k4_rt(const int j, const uint32_t * q, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = byte_rt(q, j) & 63; m = byte_rt(q, j + 4) & 63;
    } else {
        d = (byte_rt(q, j + 4) & 0xF) | ((byte_rt(q, j - 4) >> 6) << 4);
        m = (byte_rt(q, j + 4) >>  4) | ((byte_rt(q, j - 0) >> 6) << 4);
    }
}
static __device__ __forceinline__ float small_int_f(const uint32_t v) {                 // exact (float) v for v < 2^23
    return __fsub_rn(__uint_as_float(0x4B000000u | v), M23);
}


// Run layout: lane l (0..7) of a superblock owns 32 weights in 2 runs of 16, each with one scale (and min). Per run and activation column the kernel forms s = sum(y_i * q_i) over the
// run's exact small integers q_i, then acc += d * s - m * sum(y_i). Activations are staged in shared memory in a
// lane-swizzled order: float4 j (0..7) of lane l of superblock sb is at float4 index 64*sb + 8*j + l (conflict
// free), and D::src4(l, j) gives its float4 index within the superblock of the original vector. Run u covers
// float4 j = 4u..4u+3.
//   h = D::load(sbp, l)              all raw words lane l needs from one superblock
//   D::run(h, u, l, q)               q[i] (16 floats) = exact integer of weight i of run u
//   D::scale(h, u, l, d, m)          run u's scale and min (m = 0 when the type has none)

template <ggml_type type> struct dec;

template <> struct dec<GGML_TYPE_Q4_K> {
    static constexpr int SB_BYTES = sizeof(block_q4_K);   // 144 B: 16 B aligned
    static constexpr int RUNS = 2; static constexpr bool HAS_MIN = true;
    // lane l: p = l/2, h = l%2 -> bytes qs[32p + 16h .. +15]; run 0 = low nibbles (group 2p), run 1 = high (2p+1)
    static __device__ __forceinline__ int src4(const int l, const int j) {
        return (64 * (l / 2) + 32 * (j / 4) + 16 * (l % 2) + 4 * (j % 4)) / 4;
    }
    struct hdr { uint4 hs; uint4 q; };
    static __device__ __forceinline__ hdr load(const char * sbp, const int l) {
        const block_q4_K * b = (const block_q4_K *) sbp;
        return { *(const uint4 *) b, *(const uint4 *) (b->qs + 32 * (l / 2) + 16 * (l % 2)) };
    }
    static __device__ __forceinline__ void run(const hdr & h, const int u, const int l, float * q) {
        const uint32_t w[4] = {h.q.x, h.q.y, h.q.z, h.q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = (u ? w[k] >> 4 : w[k]) & 0x0F0F0F0F;
            q[4 * k + 0] = bytef<0>(v, M23); q[4 * k + 1] = bytef<1>(v, M23);
            q[4 * k + 2] = bytef<2>(v, M23); q[4 * k + 3] = bytef<3>(v, M23);
        }
    }
    static __device__ __forceinline__ void scale(const hdr & h, const int u, const int l, float & d, float & m) {
        const float2 dm = __half22float2(*(const half2 *) &h.hs.x);
        const uint32_t sc[3] = {h.hs.y, h.hs.z, h.hs.w};
        const int j = 2 * (l / 2) + u;
        uint32_t s, mn;
        scale_min_k4_rt(j, sc, s, mn);
        d = dm.x * small_int_f(s); m = dm.y * small_int_f(mn);
    }
};

template <> struct dec<GGML_TYPE_Q5_K> {
    static constexpr int SB_BYTES = sizeof(block_q5_K);   // 176 B: 16 B aligned
    static constexpr int RUNS = 2; static constexpr bool HAS_MIN = true;
    static __device__ __forceinline__ int src4(const int l, const int j) { return dec<GGML_TYPE_Q4_K>::src4(l, j); }
    struct hdr { uint4 hs; uint4 q; uint4 qh; };
    static __device__ __forceinline__ hdr load(const char * sbp, const int l) {
        const block_q5_K * b = (const block_q5_K *) sbp;
        return { *(const uint4 *) b, *(const uint4 *) (b->qs + 32 * (l / 2) + 16 * (l % 2)),
                 *(const uint4 *) (b->qh + 16 * (l % 2)) };
    }
    static __device__ __forceinline__ void run(const hdr & h, const int u, const int l, float * q) {
        const uint32_t w[4]  = {h.q.x, h.q.y, h.q.z, h.q.w};
        const uint32_t hw[4] = {h.qh.x, h.qh.y, h.qh.z, h.qh.w};
        const int g = 2 * (l / 2) + u;                     // bit g of qh byte i is bit 4 of weight i of group g
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = ((u ? w[k] >> 4 : w[k]) & 0x0F0F0F0F) | (((hw[k] >> g) & 0x01010101) << 4);
            q[4 * k + 0] = bytef<0>(v, M23); q[4 * k + 1] = bytef<1>(v, M23);
            q[4 * k + 2] = bytef<2>(v, M23); q[4 * k + 3] = bytef<3>(v, M23);
        }
    }
    static __device__ __forceinline__ void scale(const hdr & h, const int u, const int l, float & d, float & m) {
        const float2 dm = __half22float2(*(const half2 *) &h.hs.x);
        const uint32_t sc[3] = {h.hs.y, h.hs.z, h.hs.w};
        uint32_t s, mn;
        scale_min_k4_rt(2 * (l / 2) + u, sc, s, mn);
        d = dm.x * small_int_f(s); m = dm.y * small_int_f(mn);
    }
};

template <> struct dec<GGML_TYPE_Q6_K> {
    static constexpr int SB_BYTES = sizeof(block_q6_K);   // 210 B: 2 B aligned
    static constexpr int RUNS = 2; static constexpr bool HAS_MIN = false;
    // lane l: half k = l/4, ul = l%2 (16-run within 32), jj = (l/2)%2 (ql low or high 32 bytes of the half)
    //   bytes A = ql[64k + 32jj + 16ul ..+15], H = qh[32k + 16ul ..+15]
    //   run 0 = low nibbles: sub-group j = jj, run 1 = high nibbles: sub-group j = jj + 2
    //   weight 128k + 32j + 16ul + i, scale sc[8k + 2j + ul]
    static __device__ __forceinline__ int src4(const int l, const int j) {
        const int k = l / 4, ul = l % 2, jj = (l / 2) % 2, sj = jj + 2 * (j / 4);
        return (128 * k + 32 * sj + 16 * ul + 4 * (j % 4)) / 4;
    }
    struct hdr { uint32_t A[4], H[4]; int8_t s0, s1; half d; };
    static __device__ __forceinline__ hdr load(const char * sbp, const int l) {
        const block_q6_K * b = (const block_q6_K *) sbp;
        const int k = l / 4, ul = l % 2, jj = (l / 2) % 2;
        hdr h;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h.A[i] = ld4_b2(b->ql + 64 * k + 32 * jj + 16 * ul + 4 * i);
            h.H[i] = ld4_b2(b->qh + 32 * k + 16 * ul + 4 * i);
        }
        h.s0 = b->scales[8 * k + 2 * jj + ul]; h.s1 = b->scales[8 * k + 2 * (jj + 2) + ul];
        h.d = b->d;
        return h;
    }
    static __device__ __forceinline__ void run(const hdr & h, const int u, const int l, float * q) {
        const int jj = (l / 2) % 2, sh = 2 * jj + 4 * u;   // qh bits of sub-group jj + 2u
        constexpr float B32 = M23 + 32.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = ((u ? h.A[k] >> 4 : h.A[k]) & 0x0F0F0F0F) | (((h.H[k] >> sh) & 0x03030303) << 4);
            q[4 * k + 0] = bytef<0>(v, B32); q[4 * k + 1] = bytef<1>(v, B32);
            q[4 * k + 2] = bytef<2>(v, B32); q[4 * k + 3] = bytef<3>(v, B32);
        }
    }
    static __device__ __forceinline__ void scale(const hdr & h, const int u, const int l, float & d, float & m) {
        d = __half2float(h.d) * (float) (u ? h.s1 : h.s0); m = 0.0f;
    }
};

template <> struct dec<GGML_TYPE_IQ4_XS> {
    static constexpr int SB_BYTES = sizeof(block_iq4_xs); // 136 B: qs 8 B aligned
    static constexpr int RUNS = 2; static constexpr bool HAS_MIN = false;
    // lane l = group g: bytes qs[16g ..+15]; low nibbles weights 32g + 0..15, high nibbles 32g + 16..31
    static __device__ __forceinline__ int src4(const int l, const int j) { return 8 * l + j; }
    struct hdr { uint2 a, b; uint32_t sl; uint16_t sh; half d; };
    static __device__ __forceinline__ hdr load(const char * sbp, const int l) {
        const block_iq4_xs * b = (const block_iq4_xs *) sbp;
        hdr h;
        h.a = *(const uint2 *) (b->qs + 16 * l); h.b = *(const uint2 *) (b->qs + 16 * l + 8);
        h.sl = *(const uint32_t *) b->scales_l; h.sh = b->scales_h; h.d = b->d;
        return h;
    }
    static __device__ __forceinline__ uint32_t lut(const uint32_t q) {   // 4 indices (one per byte) -> kvalues + 128
        constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;
        const uint32_t sel = __byte_perm(q | (q >> 4), 0, 0x0020);
        return __byte_perm(__byte_perm(T0, T1, sel), __byte_perm(T2, T3, sel), 0x3210 | ((sel & 0x8888) >> 1));
    }
    static __device__ __forceinline__ void run(const hdr & h, const int u, const int l, float * q) {
        const uint32_t w[4] = {h.a.x, h.a.y, h.b.x, h.b.y};   // run 0: low nibbles, run 1: high nibbles
        constexpr float B128 = M23 + 128.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = lut((u ? w[k] >> 4 : w[k]) & 0x0F0F0F0F);
            q[4 * k + 0] = bytef<0>(v, B128); q[4 * k + 1] = bytef<1>(v, B128);
            q[4 * k + 2] = bytef<2>(v, B128); q[4 * k + 3] = bytef<3>(v, B128);
        }
    }
    static __device__ __forceinline__ void scale(const hdr & h, const int u, const int l, float & d, float & m) {
        const int ls = ((h.sl >> (4 * l)) & 0xF) | (((h.sh >> (2 * l)) & 3) << 4);
        d = __half2float(h.d) * (float) (ls - 32); m = 0.0f;
    }
};

template <> struct dec<GGML_TYPE_Q8_0> {
    static constexpr int SB_BYTES = 8 * sizeof(block_q8_0);   // 8 blocks of 34 B: 2 B aligned
    static constexpr int RUNS = 2; static constexpr bool HAS_MIN = false;
    static __device__ __forceinline__ int src4(const int l, const int j) { return 8 * l + j; }
    struct hdr { uint32_t v[8]; half d; };
    static __device__ __forceinline__ hdr load(const char * sbp, const int l) {
        const block_q8_0 * b = (const block_q8_0 *) sbp + l;
        hdr h;
#pragma unroll
        for (int i = 0; i < 8; ++i) { h.v[i] = ld4_b2((const uint8_t *) b->qs + 4 * i); }
        h.d = b->d;
        return h;
    }
    static __device__ __forceinline__ void run(const hdr & h, const int u, const int l, float * q) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {                         // run u: bytes 16u .. 16u+15
            const uint32_t v = h.v[4 * u + k];                // I2F.S8 with byte select: one instruction per weight
            q[4 * k + 0] = (float) (int8_t) (v);       q[4 * k + 1] = (float) (int8_t) (v >> 8);
            q[4 * k + 2] = (float) (int8_t) (v >> 16); q[4 * k + 3] = (float) (int8_t) (v >> 24);
        }
    }
    static __device__ __forceinline__ void scale(const hdr & h, const int u, const int l, float & d, float & m) {
        d = __half2float(h.d); m = 0.0f;
    }
};

template <ggml_type type> __host__ __device__ constexpr int smem_floats(int nc, int K) { return nc * K + (dec<type>::HAS_MIN ? nc * K / 16 : 0); }

// most columns whose activations fit into the static shared memory limit
template <ggml_type type> constexpr int max_nc(int K) {
    int n = 0;
    while (n < MAX_NC && smem_floats<type>(n + 1, K) <= MAX_SMEM_FLOATS) { ++n; }
    return n;
}

// Wide tier (widthq5): activations only; ysum run-sum table recomputed in-loop (bit-identical).
template <ggml_type type> __host__ __device__ constexpr int smem_floats_ys(int nc, int K) { return nc * K; }
template <ggml_type type> constexpr int max_nc_wide(int K) {
    int n = 0;
    while (n < MAX_NC && smem_floats_ys<type>(n + 1, K) <= MAX_SMEM_FLOATS) { ++n; }
    return n;
}
#ifndef MX_WIDE_FIRST
#define MX_WIDE_FIRST 0
#endif
#ifndef MX_BALANCED
#define MX_BALANCED 0
#endif
#ifndef MX_WIDE_MINB2
#define MX_WIDE_MINB2 0
#endif

// Launch geometry:
//   plain (IDS = false): blockIdx.y = 0, NC columns of src1/dst (stride scy/scd floats).
//   ids   (IDS = true, NC = 1): blockIdx.y = pair p = slot + n_used * token; expert = ids[slot + ids_s1 * token];
//           src1 column = (ncols_y == 1 ? 0 : slot) * scy + token * sty; dst = slot * scd + token * std_.
template <ggml_type type, int NSB, int RPW, int NC, bool IDS, bool YSR, int SB_LO, int SBN, bool ADD>
static __device__ __forceinline__ void mul_mat_vec_impl(float * sm,
        const char * __restrict__ x, const float * __restrict__ yv, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1, const int64_t sty, const int64_t std_) {
    using D = dec<type>;
    constexpr int K   = NSB * QK_K;
    constexpr int LPR = 8 * NSB < 32 ? 8 * NSB : 32;    // lanes per row
    constexpr int RPP = 32 / LPR;                       // rows per warp pass
    constexpr int SBI = LPR / 8;                        // superblocks per row per lane-iteration
    constexpr int ROWS_PER_BLOCK = 8 * RPP * RPW;
    constexpr int RL = 32 / D::RUNS;                    // run length
    constexpr int CWF = SBN * (QK_K / 4);
    constexpr int RWN = SBN * (QK_K / 16);
    constexpr int LO  = SB_LO * (QK_K / 4);
    constexpr bool STAGE_YSUM = D::HAS_MIN && !YSR;

    float4 * ys = (float4 *) sm;                        // [NC][CWF], swizzled, window-local
    float * ysum = sm + NC * CWF * 4;                   // [NC][RWN] (STAGE_YSUM)

    const char * xe = x;
    const float * yp = yv;
    float * dp = dst;
    if (IDS) {
        const int slot = blockIdx.y % n_used, tok = blockIdx.y / n_used;
        xe += (int64_t) ids[slot + ids_s1 * tok] * nb02;
        yp += (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
        dp += (int64_t) slot * scd + (int64_t) tok * std_;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int f = LO + (int) threadIdx.x; f < LO + CWF; f += 256) {
            const int sb = f / 64, j = (f % 64) / 8, l = f % 8;
            const float * s = yp + c * scy + sb * QK_K + 4 * D::src4(l, j);
            ys[c * CWF + (f - LO)] = make_float4(s[0], s[1], s[2], s[3]);
        }
    }
    if (STAGE_YSUM) {
        __syncthreads();
        for (int e = threadIdx.x; e < NC * RWN; e += 256) {
            const int c = e / RWN, r = e % RWN, sb = SB_LO + r / 16, l = (r % 16) / 2, u = r % 2;
            float s = 0.0f;
#pragma unroll
            for (int j = 4 * u; j < 4 * u + 4; ++j) {
                const float4 v = ys[c * CWF + 64 * (sb - SB_LO) + 8 * j + l];
                s += v.x; s += v.y; s += v.z; s += v.w;
            }
            ysum[c * RWN + r] = s;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sub = lane / LPR, li = lane % LPR, l = li % 8, sb0 = li / 8;

    for (int rb = blockIdx.x; rb * ROWS_PER_BLOCK < nrows; rb += gridDim.x) {
        int row[RPW];
        const char * xr[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            row[r] = rb * ROWS_PER_BLOCK + (warp * RPW + r) * RPP + sub;
            xr[r]  = xe + (int64_t) (row[r] < nrows ? row[r] : nrows - 1) * nb01;
        }
        float acc[RPW][NC];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
#pragma unroll
        for (int sb = sb0 + SB_LO; sb < SB_LO + SBN; sb += SBI) {
            typename D::hdr h[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                h[r] = D::load(xr[r] + sb * D::SB_BYTES, l);
            }
#pragma unroll
            for (int u = 0; u < D::RUNS; ++u) {
                float q[RPW][RL], d[RPW], m[RPW];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    D::run(h[r], u, l, q[r]);
                    D::scale(h[r], u, l, d[r], m[r]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float s[RPW][2];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) { s[r][0] = 0.0f; s[r][1] = 0.0f; }
                    float ysr = 0.0f;
#pragma unroll
                    for (int j = 0; j < RL / 4; ++j) {
                        const float4 v = ys[c * CWF + 64 * (sb - SB_LO) + 8 * (u * (RL / 4) + j) + l];
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            float & sp = s[r][j % 2];
                            sp = fmaf(v.x, q[r][4 * j + 0], sp); sp = fmaf(v.y, q[r][4 * j + 1], sp);
                            sp = fmaf(v.z, q[r][4 * j + 2], sp); sp = fmaf(v.w, q[r][4 * j + 3], sp);
                        }
                        // FIXED: widthq5_kernels.cuh:182 had inverted `!YSR`; recompute iff YSR && HAS_MIN!
                        if constexpr (YSR && D::HAS_MIN) { ysr += v.x; ysr += v.y; ysr += v.z; ysr += v.w; }
                    }
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float st = s[r][0] + s[r][1];
                        const float yv_r = STAGE_YSUM ? ysum[c * RWN + 16 * (sb - SB_LO) + 2 * l + u] : ysr;
                        if (D::HAS_MIN) {
                            acc[r][c] = fmaf(d[r], st, fmaf(-m[r], yv_r, acc[r][c]));
                        } else {
                            acc[r][c] = fmaf(d[r], st, acc[r][c]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int off = LPR / 2; off > 0; off >>= 1) {
                    acc[r][c] += __shfl_xor_sync(0xffffffff, acc[r][c], off, LPR);
                }
            }
            if (li == 0 && row[r] < nrows) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float v = acc[r][c];
                    dp[c * scd + row[r]] = ADD ? dp[c * scd + row[r]] + v : v;
                }
            }
        }
    }
}

template <ggml_type type, int NSB, int RPW, int NC, bool IDS, bool YSR = false, int SB_LO = 0, int SB_N = -1, bool ADD = false>
static __global__ void __launch_bounds__(256) mul_mat_vec(
        const char * __restrict__ x, const float * __restrict__ yv, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1, const int64_t sty, const int64_t std_) {
    constexpr int SBN = SB_N < 0 ? NSB : SB_N;
    constexpr int CWF = SBN * (QK_K / 4);
    constexpr int RWN = SBN * (QK_K / 16);
    constexpr bool STAGE_YSUM = dec<type>::HAS_MIN && !YSR;
    __shared__ __align__(16) float sm[NC * CWF * 4 + (STAGE_YSUM ? NC * RWN : 0)];
    mul_mat_vec_impl<type, NSB, RPW, NC, IDS, YSR, SB_LO, SBN, ADD>(sm, x, yv, ids, dst, nrows, nb01, nb02,
        scy, scd, ncols_y, n_used, ids_s1, sty, std_);
}

#if MX_WIDE_MINB2
template <ggml_type type, int NSB, int RPW, int NC, bool IDS>
static __global__ void __launch_bounds__(256, 2) mul_mat_vec_pin(
        const char * __restrict__ x, const float * __restrict__ yv, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1, const int64_t sty, const int64_t std_) {
    __shared__ __align__(16) float sm[NC * NSB * QK_K];
    mul_mat_vec_impl<type, NSB, RPW, NC, IDS, true, 0, NSB, false>(sm, x, yv, ids, dst, nrows, nb01, nb02,
        scy, scd, ncols_y, n_used, ids_s1, sty, std_);
}
#endif

struct args {
    const char * x; const float * y; const int32_t * ids; float * dst;
    int nrows, nblocks_y, nblocks_x_max; int64_t nb01, nb02, scy, scd;
    int ncols_y, n_used; int64_t ids_s1, sty, std_;
};

template <ggml_type type, int NSB, int NC, bool YSR>
static void launch_t(const args & a, cudaStream_t stream) {
    constexpr int LPR = 8 * NSB < 32 ? 8 * NSB : 32;
    constexpr int RPP = 32 / LPR;
    constexpr int RPW = NC == 1 ? MX_RPW1 : MX_RPWN;
    constexpr int ROWS_PER_BLOCK = 8 * RPP * RPW;
    const int need = (a.nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    const dim3 grid(need < a.nblocks_x_max ? need : a.nblocks_x_max, a.nblocks_y, 1);
#if MX_WIDE_MINB2
    if constexpr (YSR) {
        if (a.ids) { mul_mat_vec_pin<type, NSB, RPW, NC, true><<<grid, 256, 0, stream>>>(a.x, a.y, a.ids, a.dst, a.nrows, a.nb01, a.nb02, a.scy, a.scd, a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_); }
        else       { mul_mat_vec_pin<type, NSB, RPW, NC, false><<<grid, 256, 0, stream>>>(a.x, a.y, a.ids, a.dst, a.nrows, a.nb01, a.nb02, a.scy, a.scd, a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_); }
        return;
    }
#endif
    if (a.ids) {
        mul_mat_vec<type, NSB, RPW, NC, true, YSR><<<grid, 256, 0, stream>>>(a.x, a.y, a.ids, a.dst, a.nrows, a.nb01, a.nb02,
            a.scy, a.scd, a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_);
    } else {
        mul_mat_vec<type, NSB, RPW, NC, false, YSR><<<grid, 256, 0, stream>>>(a.x, a.y, a.ids, a.dst, a.nrows, a.nb01, a.nb02,
            a.scy, a.scd, a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_);
    }
}
template <ggml_type type, int NSB, int NC>
static void launch(const args & a, cudaStream_t stream) { launch_t<type, NSB, NC, false>(a, stream); }
template <ggml_type type, int NSB, int NC>
static void launch_wide(const args & a, cudaStream_t stream) { launch_t<type, NSB, NC, true>(a, stream); }

template <ggml_type type, int NSB>
static bool dispatch_nc(int nc, const args & a, cudaStream_t s) {
    constexpr int K = NSB * QK_K;
    constexpr int maxnc  = max_nc<type>(K);
    constexpr int maxncw = max_nc_wide<type>(K);
    if (maxnc == 0) { return false; }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    static const int bps0 = getenv("GGML_CUDA_MX_BPS") ? atoi(getenv("GGML_CUDA_MX_BPS")) : 4;
    static const int cap2 = getenv("GGML_CUDA_MX_CAP2") ? atoi(getenv("GGML_CUDA_MX_CAP2")) : 1;
    for (int c0 = 0; c0 < nc; ) {
        const int rem = nc - c0;
#if MX_WIDE_FIRST
        const int step = rem <= maxncw ? rem : maxncw;
#elif MX_BALANCED
        const int step = (rem <= maxncw) ? rem
                       : ((rem + 1) / 2 < maxnc ? (rem + 1) / 2 : maxnc);
#else
        const int step = (rem <= maxncw && rem > maxnc) ? rem
                       : (rem < maxnc ? rem : maxnc);
#endif
        const bool ysr = step > maxnc;
        args b = a;
        b.y   += (int64_t) c0 * a.scy;
        b.dst += (int64_t) c0 * a.scd;
        int bps_eff = bps0;
        if (cap2 && !a.ids && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            const int smem_b = (int)((step * K + (ysr ? 0 : step * K / 16)) * sizeof(float));
            if (step >= 3 && smem_b > 16384)      bps_eff = 2;
            else if (step == 1 && smem_b <= 16384) bps_eff = 8;
        }
        const int tgt = nsm * bps_eff / a.nblocks_y;
        b.nblocks_x_max = tgt > 1 ? tgt : 1;
        if (ysr) {
            switch (step) {
                case 1: if constexpr (maxncw >= 1) { launch_wide<type, NSB, 1>(b, s); } else { return false; } break;
                case 2: if constexpr (maxncw >= 2) { launch_wide<type, NSB, 2>(b, s); } else { return false; } break;
                case 3: if constexpr (maxncw >= 3) { launch_wide<type, NSB, 3>(b, s); } else { return false; } break;
                case 4: if constexpr (maxncw >= 4) { launch_wide<type, NSB, 4>(b, s); } else { return false; } break;
                case 5: if constexpr (maxncw >= 5) { launch_wide<type, NSB, 5>(b, s); } else { return false; } break;
                case 6: if constexpr (maxncw >= 6) { launch_wide<type, NSB, 6>(b, s); } else { return false; } break;
                case 7: if constexpr (maxncw >= 7) { launch_wide<type, NSB, 7>(b, s); } else { return false; } break;
                case 8: if constexpr (maxncw >= 8) { launch_wide<type, NSB, 8>(b, s); } else { return false; } break;
                default: return false;
            }
        } else {
            switch (step) {
                case 1: if constexpr (maxnc >= 1) { launch<type, NSB, 1>(b, s); } else { return false; } break;
                case 2: if constexpr (maxnc >= 2) { launch<type, NSB, 2>(b, s); } else { return false; } break;
                case 3: if constexpr (maxnc >= 3) { launch<type, NSB, 3>(b, s); } else { return false; } break;
                case 4: if constexpr (maxnc >= 4) { launch<type, NSB, 4>(b, s); } else { return false; } break;
                case 5: if constexpr (maxnc >= 5) { launch<type, NSB, 5>(b, s); } else { return false; } break;
                case 6: if constexpr (maxnc >= 6) { launch<type, NSB, 6>(b, s); } else { return false; } break;
                case 7: if constexpr (maxnc >= 7) { launch<type, NSB, 7>(b, s); } else { return false; } break;
                case 8: if constexpr (maxnc >= 8) { launch<type, NSB, 8>(b, s); } else { return false; } break;
                default: return false;
            }
        }
        c0 += step;
    }
    return true;
}

template <ggml_type type>
static bool dispatch_nsb(int nsb, int nc, const args & a, cudaStream_t s) {
    switch (nsb) {
        case 1:  return dispatch_nc<type, 1 >(nc, a, s);
        case 2:  return dispatch_nc<type, 2 >(nc, a, s);
        case 8:  return dispatch_nc<type, 8 >(nc, a, s);
        case 16: return dispatch_nc<type, 16>(nc, a, s);
        case 32: return dispatch_nc<type, 32>(nc, a, s);
        default: return false;
    }
}

// v7 kernels (per-4-weight decode, exact v6/v7 arithmetic): still faster for Q8_0 and for K = 256.
namespace v7 {
constexpr int MAX_SMEM_FLOATS_V7 = 8192;
static __device__ __forceinline__ uint32_t ld4_b2(const uint8_t * p) {
    const uint16_t * q = (const uint16_t *) p;
    return q[0] | ((uint32_t) q[1] << 16);
}

static __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// decode(sbp, t, w): w[4*g + i] = exact value of weight 32*g + 4*t + i of the superblock at sbp.
template <ggml_type type> struct dec;

template <> struct dec<GGML_TYPE_Q4_K> {
    static constexpr int SB_BYTES = sizeof(block_q4_K);   // 144 B: 16 B aligned
    static __device__ __forceinline__ void decode(const char * sbp, const int t, float * w, const float * kv) {
        const block_q4_K * b = (const block_q4_K *) sbp;
        const float2 dm = __half22float2(b->dm);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t v = *(const uint32_t *) (b->qs + 32 * p + 4 * t);
            int sc1, m1, sc2, m2;
            get_scale_min_k4(2 * p + 0, b->scales, sc1, m1);
            get_scale_min_k4(2 * p + 1, b->scales, sc2, m2);
            const float d1 = dm.x * sc1, o1 = dm.y * m1, d2 = dm.x * sc2, o2 = dm.y * m2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[4 * (2 * p + 0) + i] = d1 * (float) ((v >> (8 * i))     & 0xF) - o1;
                w[4 * (2 * p + 1) + i] = d2 * (float) ((v >> (8 * i + 4)) & 0xF) - o2;
            }
        }
    }
};

template <> struct dec<GGML_TYPE_Q5_K> {
    static constexpr int SB_BYTES = sizeof(block_q5_K);   // 176 B: 16 B aligned
    static __device__ __forceinline__ void decode(const char * sbp, const int t, float * w, const float * kv) {
        const block_q5_K * b = (const block_q5_K *) sbp;
        const float2 dm = __half22float2(b->dm);
        const uint32_t hv = *(const uint32_t *) (b->qh + 4 * t);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t v = *(const uint32_t *) (b->qs + 32 * p + 4 * t);
            int sc1, m1, sc2, m2;
            get_scale_min_k4(2 * p + 0, b->scales, sc1, m1);
            get_scale_min_k4(2 * p + 1, b->scales, sc2, m2);
            const float d1 = dm.x * sc1, o1 = dm.y * m1, d2 = dm.x * sc2, o2 = dm.y * m2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t h = hv >> (8 * i);
                w[4 * (2 * p + 0) + i] = d1 * (float) (((v >> (8 * i))     & 0xF) | (((h >> (2 * p + 0)) & 1) << 4)) - o1;
                w[4 * (2 * p + 1) + i] = d2 * (float) (((v >> (8 * i + 4)) & 0xF) | (((h >> (2 * p + 1)) & 1) << 4)) - o2;
            }
        }
    }
};

template <> struct dec<GGML_TYPE_Q6_K> {
    static constexpr int SB_BYTES = sizeof(block_q6_K);   // 210 B: 2 B aligned
    static __device__ __forceinline__ void decode(const char * sbp, const int t, float * w, const float * kv) {
        const block_q6_K * b = (const block_q6_K *) sbp;
        const float d = __half2float(b->d);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t A = ld4_b2(b->ql + 64 * h + 4 * t), B = ld4_b2(b->ql + 64 * h + 32 + 4 * t);
            const uint32_t H = ld4_b2(b->qh + 32 * h + 4 * t);
            const int8_t * sc = b->scales + 8 * h + t / 4;
            const float s0 = d * sc[0], s1 = d * sc[2], s2 = d * sc[4], s3 = d * sc[6];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a = A >> (8 * i), bb = B >> (8 * i), hh = H >> (8 * i);
                w[4 * (4 * h + 0) + i] = s0 * (float) ((int) (( a        & 0xF) | (((hh >> 0) & 3) << 4)) - 32);
                w[4 * (4 * h + 1) + i] = s1 * (float) ((int) (( bb       & 0xF) | (((hh >> 2) & 3) << 4)) - 32);
                w[4 * (4 * h + 2) + i] = s2 * (float) ((int) (((a  >> 4) & 0xF) | (((hh >> 4) & 3) << 4)) - 32);
                w[4 * (4 * h + 3) + i] = s3 * (float) ((int) (((bb >> 4) & 0xF) | (((hh >> 6) & 3) << 4)) - 32);
            }
        }
    }
};

template <> struct dec<GGML_TYPE_IQ4_XS> {
    static constexpr int SB_BYTES = sizeof(block_iq4_xs); // 136 B: qs 8 B aligned
    static __device__ __forceinline__ void decode(const char * sbp, const int t, float * w, const float * kv) {
        const block_iq4_xs * b = (const block_iq4_xs *) sbp;
        const float d = __half2float(b->d);
        const int sh = t < 4 ? 0 : 4;                     // lanes 0-3: low nibbles (weights 0..15), 4-7: high (16..31)
        const int bo = 4 * (t % 4);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t v = *(const uint32_t *) (b->qs + 16 * g + bo);
            const int ls = ((b->scales_l[g / 2] >> (4 * (g % 2))) & 0xF) | (((b->scales_h >> (2 * g)) & 3) << 4);
            const float s = d * (float) (ls - 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[4 * g + i] = s * kv[(v >> (8 * i + sh)) & 0xF];
            }
        }
    }
};

template <> struct dec<GGML_TYPE_Q8_0> {
    static constexpr int SB_BYTES = 8 * sizeof(block_q8_0);   // 8 blocks of 34 B: 2 B aligned
    static __device__ __forceinline__ void decode(const char * sbp, const int t, float * w, const float * kv) {
        const block_q8_0 * b = (const block_q8_0 *) sbp;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t v = ld4_b2((const uint8_t *) b[g].qs + 4 * t);
            const float d = __half2float(b[g].d);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[4 * g + i] = d * (float) (int8_t) (v >> (8 * i));
            }
        }
    }
};

// Launch geometry:
//   plain:  blockIdx.y = 0, NC columns of src1/dst (stride scy/scd floats).
//   ids:    NC = 1, blockIdx.y = slot + n_used * token; expert = ids[slot + ids_s1 * token];
//           src1 column = (ncols_y == 1 ? 0 : slot) * scy + token * sty; dst = slot * scd + token * std_.
template <ggml_type type, int NSB, int RPW, int NC>
static __global__ void __launch_bounds__(256) mul_mat_vec(
        const char * __restrict__ x, const float * __restrict__ yv, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t ids_s1, const int64_t sty, const int64_t std_) {
    using D = dec<type>;
    constexpr int K   = NSB * QK_K;
    constexpr int LPR = 8 * NSB < 32 ? 8 * NSB : 32;    // lanes per row
    constexpr int RPP = 32 / LPR;                       // rows per warp pass
    constexpr int SBI = LPR / 8;                        // superblocks per row per lane-iteration
    constexpr int ROWS_PER_BLOCK = 8 * RPP * RPW;

    __shared__ __align__(16) float ys[NC * K];
    __shared__ float kv[16];

    const char * xe = x;
    const float * yp = yv;
    float * d = dst;
    if (ids) {
        const int slot = blockIdx.y % n_used, tok = blockIdx.y / n_used;
        xe += (int64_t) ids[slot + ids_s1 * tok] * nb02;
        yp += (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
        d  += (int64_t) slot * scd + (int64_t) tok * std_;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int i = threadIdx.x; i < K; i += 256) {
            ys[c * K + i] = yp[c * scy + i];
        }
    }
    if (type == GGML_TYPE_IQ4_XS && threadIdx.x < 16) {
        kv[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sub = lane / LPR, li = lane % LPR, t = li % 8, sb0 = li / 8;

    // grid-stride over row blocks: few blocks per SM, so the activation staging above is amortized.
    // The RPW rows of a warp are processed jointly: each float4 activation read from shared memory feeds
    // all RPW rows (halving shared-memory traffic per FMA for RPW = 2).
    for (int rb = blockIdx.x; rb * ROWS_PER_BLOCK < nrows; rb += gridDim.x) {
        int row[RPW];
        const char * xr[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            row[r] = rb * ROWS_PER_BLOCK + (warp * RPW + r) * RPP + sub;
            xr[r]  = xe + (int64_t) (row[r] < nrows ? row[r] : nrows - 1) * nb01;   // clamp: loads stay in bounds
        }
        float acc[RPW][NC];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
#pragma unroll
        for (int sb = sb0; sb < NSB; sb += SBI) {
            float w[RPW][32];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                D::decode(xr[r] + sb * D::SB_BYTES, t, w[r], kv);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 * yy = (const float4 *) (ys + c * K + sb * QK_K + 4 * t);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float4 v = yy[8 * g];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        acc[r][c] += v.x * w[r][4*g] + v.y * w[r][4*g+1] + v.z * w[r][4*g+2] + v.w * w[r][4*g+3];
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int off = LPR / 2; off > 0; off >>= 1) {
                    acc[r][c] += __shfl_xor_sync(0xffffffff, acc[r][c], off, LPR);
                }
            }
            if (li == 0 && row[r] < nrows) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    d[c * scd + row[r]] = acc[r][c];
                }
            }
        }
    }
}

struct args {
    const char * x; const float * y; const int32_t * ids; float * dst;
    int nrows, nblocks_y, nblocks_x_max; int64_t nb01, nb02, scy, scd;
    int ncols_y, n_used; int64_t ids_s1, sty, std_;
};

template <ggml_type type, int NSB, int NC>
static void launch(const args & a, cudaStream_t stream) {
    constexpr int LPR = 8 * NSB < 32 ? 8 * NSB : 32;
    constexpr int RPP = 32 / LPR;
    constexpr int RPW = NC == 1 ? 1 : 2;   // joint rows pay off when each activation read feeds >1 column
    constexpr int ROWS_PER_BLOCK = 8 * RPP * RPW;
    const int need = (a.nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    const dim3 grid(need < a.nblocks_x_max ? need : a.nblocks_x_max, a.nblocks_y, 1);
    mul_mat_vec<type, NSB, RPW, NC><<<grid, 256, 0, stream>>>(a.x, a.y, a.ids, a.dst, a.nrows, a.nb01, a.nb02, a.scy, a.scd,
                                                               a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_);
}

template <ggml_type type, int NSB>
static bool dispatch_nc(int nc, const args & a, cudaStream_t s) {
    if constexpr (NSB * QK_K * 4 <= MAX_SMEM_FLOATS_V7) {
        switch (nc) {
            case 1: launch<type, NSB, 1>(a, s); return true;
            case 2: launch<type, NSB, 2>(a, s); return true;
            case 3: launch<type, NSB, 3>(a, s); return true;
            case 4: launch<type, NSB, 4>(a, s); return true;
            default: return false;
        }
    } else if constexpr (NSB * QK_K * 2 <= MAX_SMEM_FLOATS_V7) {
        switch (nc) {
            case 1: launch<type, NSB, 1>(a, s); return true;
            case 2: launch<type, NSB, 2>(a, s); return true;
            default: return false;
        }
    } else {
        if (nc == 1) { launch<type, NSB, 1>(a, s); return true; }
        return false;
    }
}

template <ggml_type type>
static bool dispatch_nsb(int nsb, int nc, const args & a, cudaStream_t s) {
    switch (nsb) {
        case 1:  return dispatch_nc<type, 1 >(nc, a, s);
        case 2:  return dispatch_nc<type, 2 >(nc, a, s);
        case 8:  return dispatch_nc<type, 8 >(nc, a, s);
        case 16: return dispatch_nc<type, 16>(nc, a, s);
        case 32: return dispatch_nc<type, 32>(nc, a, s);
        default: return false;
    }
}

} // namespace v7

// Grouped Q4_K (K=512, NSB=2) MoE down kernel consuming xlist::scratch.
// Reads each distinct expert's weights ONCE and evaluates all assigned (slot, tok) pairs
// using the exact decode arithmetic and warp-reduction order of mul_mat_vec<Q4_K, 2, RPW, 1, true, false>.
template <int RPW>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4k_xlist(
        const xlist::scratch * __restrict__ scr,
        const char * __restrict__ x, const float * __restrict__ yv, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t scd,
        const int ncols_y, const int n_used, const int64_t sty, const int64_t std_) {
    using D = dec<GGML_TYPE_Q4_K>;
    constexpr int NSB = 2;
    constexpr int LPR = 16;                               // 8 * NSB
    constexpr int RPP = 2;                                // 32 / LPR
    constexpr int ROWS_PER_BLOCK = 8 * RPP * RPW;
    constexpr int CWF = NSB * (QK_K / 4);                 // 128 float4s per pair
    constexpr int RWN = NSB * (QK_K / 16);                // 32 run-sums per pair

    const int u = (int) blockIdx.y;
    if (u >= scr->count) { return; }
    const int cnt    = (int) scr->pcnt[u];
    const int expert = (int) scr->ids[u];
    if (cnt <= 0 || expert < 0) { return; }

    __shared__ __align__(16) float4 ys[xlist::XL_TMAX * CWF];
    __shared__ float ysum[xlist::XL_TMAX * RWN];
    __shared__ uint8_t s_slot[xlist::XL_TMAX];
    __shared__ uint8_t s_tok[xlist::XL_TMAX];

    const uint8_t * pairs_u = scr->pairs + u * xlist::XL_TMAX;
    if ((int) threadIdx.x < cnt) {
        const int p = (int) pairs_u[threadIdx.x];
        s_slot[threadIdx.x] = (uint8_t) (p % n_used);
        s_tok[threadIdx.x]  = (uint8_t) (p / n_used);
    }
    for (int e = (int) threadIdx.x; e < cnt * CWF; e += 256) {
        const int i    = e >> 7;                          // / CWF (128)
        const int f    = e & 127;                         // % CWF (128)
        const int p    = (int) pairs_u[i];
        const int slot = p % n_used;
        const int tok  = p / n_used;
        const float * yp = yv + (int64_t) (ncols_y == 1 ? 0 : slot) * scy + (int64_t) tok * sty;
        const int sb = f >> 6, j = (f & 63) >> 3, l = f & 7;
        const float * s = yp + sb * QK_K + 4 * D::src4(l, j);
        ys[e] = make_float4(s[0], s[1], s[2], s[3]);
    }
    __syncthreads();
    for (int e = (int) threadIdx.x; e < cnt * RWN; e += 256) {
        const int i = e >> 5, r = e & 31, sb = r >> 4, l = (r & 15) >> 1, u_run = r & 1;
        float s = 0.0f;
#pragma unroll
        for (int j = 4 * u_run; j < 4 * u_run + 4; ++j) {
            const float4 v = ys[i * CWF + 64 * sb + 8 * j + l];
            s += v.x; s += v.y; s += v.z; s += v.w;
        }
        ysum[e] = s;
    }
    __syncthreads();

    const char * xe = x + (int64_t) expert * nb02;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane >> 4, li = lane & 15, l = li & 7, sb0 = li >> 3;

    for (int rb = (int) blockIdx.x; rb * ROWS_PER_BLOCK < nrows; rb += (int) gridDim.x) {
        int row[RPW];
        typename D::hdr h[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            row[r] = rb * ROWS_PER_BLOCK + (warp * RPW + r) * RPP + sub;
            const char * xr = xe + (int64_t) (row[r] < nrows ? row[r] : nrows - 1) * nb01;
            h[r] = D::load(xr + sb0 * D::SB_BYTES, l);
        }
        for (int i = 0; i < cnt; ++i) {
            float acc[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) { acc[r] = 0.0f; }
#pragma unroll
            for (int u_run = 0; u_run < D::RUNS; ++u_run) {
                float q[RPW][16], d[RPW], m[RPW];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    D::run(h[r], u_run, l, q[r]);
                    D::scale(h[r], u_run, l, d[r], m[r]);
                }
                float s[RPW][2];
#pragma unroll
                for (int r = 0; r < RPW; ++r) { s[r][0] = 0.0f; s[r][1] = 0.0f; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = ys[i * CWF + 64 * sb0 + 8 * (u_run * 4 + j) + l];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        float & sp = s[r][j & 1];
                        sp = fmaf(v.x, q[r][4 * j + 0], sp);
                        sp = fmaf(v.y, q[r][4 * j + 1], sp);
                        sp = fmaf(v.z, q[r][4 * j + 2], sp);
                        sp = fmaf(v.w, q[r][4 * j + 3], sp);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const float st   = s[r][0] + s[r][1];
                    const float yv_r = ysum[i * RWN + 16 * sb0 + 2 * l + u_run];
                    acc[r] = fmaf(d[r], st, fmaf(-m[r], yv_r, acc[r]));
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
#pragma unroll
                for (int off = LPR / 2; off > 0; off >>= 1) {
                    acc[r] += __shfl_xor_sync(0xffffffff, acc[r], off, LPR);
                }
                if (li == 0 && row[r] < nrows) {
                    dst[(int64_t) s_slot[i] * scd + (int64_t) s_tok[i] * std_ + row[r]] = acc[r];
                }
            }
        }
    }
}

// Wave 10: K-chunked single-weight-pass Q5_K plain matvec for K=4096/8192 (GGML_CUDA_MTP_Q5_FAST=1).
// Each K-chunk stages SBN=4 superblocks (1024 floats + 64 ysum floats = 4352 B/col):
//   NC=1: 4352 B, NC=4: 17408 B, NC=8: 34816 B (all < 48 KiB sm_52 static limit).
// Reads Q5_K weights once per up to 8 columns (vs 2x/4x in dispatch_nc or 12.6x FP32 dequant).
// NW=4 (128 threads, 4 rows/CTA) handles nrows <= 512 (e.g. [8192,260] -> 65 CTAs on 24 SMs).
template <int NW, int RPW, int NC>
static __global__ void __launch_bounds__(32 * NW) mul_mat_vec_q5k_kc(
        const char * __restrict__ x, const float * __restrict__ yv, float * __restrict__ dst,
        const int nrows, const int nsb, const int64_t nb01, const int64_t scy, const int64_t scd) {
    using D = dec<GGML_TYPE_Q5_K>;
    constexpr int NT  = 32 * NW;
    constexpr int SBN = 4;
    constexpr int CWF = SBN * (QK_K / 4);   // 256 float4s / col
    constexpr int RWN = SBN * (QK_K / 16);  // 64 run sums / col
    constexpr int ROWS_PER_BLOCK = NW * RPW;
    constexpr int RL  = 32 / D::RUNS;       // 16 weights / run
    static_assert((NC * (CWF * 4 + RWN)) <= MAX_SMEM_FLOATS, "q5k_kc smem exceeds 48 KiB");

    __shared__ __align__(16) float sm[NC * (CWF * 4 + RWN)];
    float4 * ys   = (float4 *) sm;          // [NC][CWF], swizzled
    float  * ysum = sm + NC * CWF * 4;      // [NC][RWN]

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int sb0  = lane / 8;              // 0..3 within chunk
    const int l    = lane % 8;              // 0..7 within superblock

    int row[RPW];
    const char * xr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row[r] = (int) blockIdx.x * ROWS_PER_BLOCK + warp * RPW + r;
        xr[r]  = x + (int64_t) (row[r] < nrows ? row[r] : nrows - 1) * nb01;
    }

    float acc[RPW][NC];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    for (int sb_lo = 0; sb_lo < nsb; sb_lo += SBN) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            for (int f = (int) threadIdx.x; f < CWF; f += NT) {
                const int sb_l = f / 64, j = (f % 64) / 8, ll = f % 8;
                const float * s = yv + (int64_t) c * scy + (int64_t) (sb_lo + sb_l) * QK_K + 4 * D::src4(ll, j);
                ys[c * CWF + f] = make_float4(s[0], s[1], s[2], s[3]);
            }
        }
        __syncthreads();
        for (int e = (int) threadIdx.x; e < NC * RWN; e += NT) {
            const int c = e / RWN, rr = e % RWN, sb_l = rr / 16, ll = (rr % 16) / 2, u = rr % 2;
            float s = 0.0f;
#pragma unroll
            for (int j = 4 * u; j < 4 * u + 4; ++j) {
                const float4 v = ys[c * CWF + 64 * sb_l + 8 * j + ll];
                s += v.x; s += v.y; s += v.z; s += v.w;
            }
            ysum[e] = s;
        }
        __syncthreads();

        const int sb = sb_lo + sb0;
        typename D::hdr h[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            h[r] = D::load(xr[r] + (int64_t) sb * D::SB_BYTES, l);
        }
#pragma unroll
        for (int u = 0; u < D::RUNS; ++u) {
            float q[RPW][RL], d[RPW], m[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                D::run(h[r], u, l, q[r]);
                D::scale(h[r], u, l, d[r], m[r]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s[RPW][2];
#pragma unroll
                for (int r = 0; r < RPW; ++r) { s[r][0] = 0.0f; s[r][1] = 0.0f; }
#pragma unroll
                for (int j = 0; j < RL / 4; ++j) {
                    const float4 v = ys[c * CWF + 64 * sb0 + 8 * (u * (RL / 4) + j) + l];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        float & sp = s[r][j % 2];
                        sp = fmaf(v.x, q[r][4 * j + 0], sp); sp = fmaf(v.y, q[r][4 * j + 1], sp);
                        sp = fmaf(v.z, q[r][4 * j + 2], sp); sp = fmaf(v.w, q[r][4 * j + 3], sp);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const float st   = s[r][0] + s[r][1];
                    const float yv_r = ysum[c * RWN + 16 * sb0 + 2 * l + u];
                    acc[r][c] = fmaf(d[r], st, fmaf(-m[r], yv_r, acc[r][c]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r][c] += __shfl_xor_sync(0xffffffff, acc[r][c], off, 32);
            }
        }
        if (lane == 0 && row[r] < nrows) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                dst[(int64_t) c * scd + row[r]] = acc[r][c];
            }
        }
    }
}

template <int NC>
static void launch_q5k_kc(const args & a, int nsb, cudaStream_t s) {
    if (a.nrows <= 512) {
        constexpr int NW = 4, RPW = 1, RPB = NW * RPW;
        const int gx = (a.nrows + RPB - 1) / RPB;
        mul_mat_vec_q5k_kc<NW, RPW, NC><<<gx, 32 * NW, 0, s>>>(a.x, a.y, a.dst, a.nrows, nsb, a.nb01, a.scy, a.scd);
    } else if constexpr (NC <= 4) {
        constexpr int NW = 8, RPW = 2, RPB = NW * RPW;
        const int gx = (a.nrows + RPB - 1) / RPB;
        mul_mat_vec_q5k_kc<NW, RPW, NC><<<gx, 32 * NW, 0, s>>>(a.x, a.y, a.dst, a.nrows, nsb, a.nb01, a.scy, a.scd);
    } else {
        constexpr int NW = 8, RPW = 1, RPB = NW * RPW;
        const int gx = (a.nrows + RPB - 1) / RPB;
        mul_mat_vec_q5k_kc<NW, RPW, NC><<<gx, 32 * NW, 0, s>>>(a.x, a.y, a.dst, a.nrows, nsb, a.nb01, a.scy, a.scd);
    }
}

static bool dispatch_q5k_kc(int nc, int nsb, const args & a, cudaStream_t s) {
    if (a.nrows <= 0 || nsb <= 0 || (nsb % 4) != 0) { return false; }
    switch (nc) {
        case 1: launch_q5k_kc<1>(a, nsb, s); return true;
        case 2: launch_q5k_kc<2>(a, nsb, s); return true;
        case 3: launch_q5k_kc<3>(a, nsb, s); return true;
        case 4: launch_q5k_kc<4>(a, nsb, s); return true;
        case 5: launch_q5k_kc<5>(a, nsb, s); return true;
        case 6: launch_q5k_kc<6>(a, nsb, s); return true;
        case 7: launch_q5k_kc<7>(a, nsb, s); return true;
        case 8: launch_q5k_kc<8>(a, nsb, s); return true;
        default: return false;
    }
}

// Returns true if it handled the product. Plain MUL_MAT with 1..4 columns, or MUL_MAT_ID with up to
// MMVQ_MAX_BATCH_SIZE tokens; no fusion. GGML_CUDA_MX_MAXK caps K (default 512 until measured).
static bool try_mul_mat_vec(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    static const bool disabled = getenv("GGML_CUDA_MX_DISABLE") != nullptr;
    static const int  mask     = getenv("GGML_CUDA_MX_MASK") ? atoi(getenv("GGML_CUDA_MX_MASK")) : 3; // 1: plain, 2: MUL_MAT_ID
    static const int  maxk     = getenv("GGML_CUDA_MX_MAXK") ? atoi(getenv("GGML_CUDA_MX_MAXK")) : 2048;
    static const int  tmask    = getenv("GGML_CUDA_MX_TYPES") ? atoi(getenv("GGML_CUDA_MX_TYPES")) : 23; // 1 q4K 2 q5K 4 q6K 8 iq4xs 16 q8_0
    static const bool logging  = getenv("GGML_CUDA_MX_LOG") != nullptr;
    static const int  bps      = getenv("GGML_CUDA_MX_BPS") ? atoi(getenv("GGML_CUDA_MX_BPS")) : 4;   // target blocks per SM
    static const int  cap2     = getenv("GGML_CUDA_MX_CAP2") ? atoi(getenv("GGML_CUDA_MX_CAP2")) : 1; // q5k sweep: residency rule for Q4_K/Q5_K plain calls
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (disabled || fusion || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if ((ids && !(mask & 2)) || (!ids && !(mask & 1))) {
        return false;
    }
    const ggml_type t = src0->type;
    const int tbit = t == GGML_TYPE_Q4_K ? 1 : t == GGML_TYPE_Q5_K ? 2 : t == GGML_TYPE_Q6_K ? 4 :
                     t == GGML_TYPE_IQ4_XS ? 8 : t == GGML_TYPE_Q8_0 ? 16 : 0;
    if (!(tbit & tmask)) {
        return false;
    }
    static const bool mtp_q5_fast = getenv("GGML_CUDA_MTP_Q5_FAST") && atoi(getenv("GGML_CUDA_MTP_Q5_FAST")) != 0;
    const int64_t K = src0->ne[0];
    const bool mtp_q5_ok = mtp_q5_fast && !ids && t == GGML_TYPE_Q5_K && (K == 4096 || K == 8192);
    const int eff_maxk = mtp_q5_ok ? 8192 : maxk;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || K % QK_K != 0 || K > eff_maxk || src1->ne[0] != K ||
        src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || dst->ne[0] != src0->ne[1] ||
        src0->nb[0] != ggml_type_size(t) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        src1->nb[1] % sizeof(float) || src1->nb[2] % sizeof(float) || dst->nb[1] % sizeof(float) || dst->nb[2] % sizeof(float)) {
        return false;
    }
    // Q4_K/Q5_K superblock headers are loaded as 16 B words, IQ4_XS as 4 B words, Q6_K/Q8_0 as u16 pairs
    const int align = (t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0) ? 2 : t == GGML_TYPE_IQ4_XS ? 4 : 16;
    if (((uintptr_t) src0->data % align) || (src0->nb[1] % align) || (src0->nb[2] % align)) {
        return false;
    }
    const int nsb = (int) (K / QK_K);

    args a{};
    a.x = (const char *) src0->data; a.y = (const float *) src1->data; a.dst = (float *) dst->data;
    a.nrows = (int) src0->ne[1]; a.nb01 = src0->nb[1]; a.nb02 = src0->nb[2];
    int nc = 1;
    if (ids) {
        // src0 [K, M, n_expert], src1 [K, ncols_y, n_tokens], ids [n_used, n_tokens], dst [M, n_used, n_tokens]
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
        if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) ||
            n_tok > MMVQ_MAX_BATCH_SIZE || dst->ne[1] != n_used || dst->ne[2] != n_tok || src1->ne[2] != n_tok ||
            (src1->ne[1] != 1 && src1->ne[1] != n_used)) {
            return false;
        }
        a.ids = (const int32_t *) ids->data;
        a.n_used = (int) n_used; a.ncols_y = (int) src1->ne[1];
        a.ids_s1 = ids->nb[1] / sizeof(int32_t);
        a.scy = src1->nb[1] / sizeof(float); a.sty = src1->nb[2] / sizeof(float);
        a.scd = dst->nb[1]  / sizeof(float); a.std_ = dst->nb[2] / sizeof(float);
        a.nblocks_y = (int) (n_used * n_tok);
    } else {
        if (src0->ne[2] != 1 || src1->ne[2] != 1 || dst->ne[2] != 1 || src1->ne[1] < 1 || src1->ne[1] > MAX_NC ||
            dst->ne[1] != src1->ne[1]) {
            return false;
        }
        nc = (int) src1->ne[1];
        a.scy = src1->nb[1] / sizeof(float); a.scd = dst->nb[1] / sizeof(float);
        a.ncols_y = nc; a.n_used = 1; a.nblocks_y = 1;
    }
    {
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        int bps_eff = bps;
        if (cap2 && !ids && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K)) {
            // work/q5k sweep (4 tower runs, bit-identical outputs): at NC>=3 with >16 KB of staged activations the
            // kernel is residency-bound - queued waves re-pay per-block activation staging and non-divisor caps add
            // imbalance; 2 blocks/SM (register-limited at ~120 regs) wins. At NC=1 the tiny staging is latency-bound
            // and more blocks win. Production M=12288 -> need=768 divides both caps. GGML_CUDA_MX_CAP2=0 reverts.
            const int smem_b = (int) ((nc * K + nc * K / 16) * sizeof(float));   // Q4_K/Q5_K stage run sums too
            if (nc >= 3 && smem_b > 16384)       bps_eff = 2;
            else if (nc == 1 && smem_b <= 16384) bps_eff = 8;
        }
        const int tgt = nsm * bps_eff / a.nblocks_y;
        a.nblocks_x_max = tgt > 1 ? tgt : 1;
    }
    cudaStream_t s = ctx.stream();
    bool ok = false;
    static const int q4k_dn_mode = getenv("GGML_CUDA_Q4K_DN") ? atoi(getenv("GGML_CUDA_Q4K_DN")) : 0;
    if (q4k_dn_mode && ids && t == GGML_TYPE_Q4_K && nsb == 2) {
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        ok = q4k_dn::try_launch(
            q4k_dn_mode, a.x, a.y, a.ids, a.dst,
            a.nrows, a.nb01, a.nb02, a.scy, a.scd,
            a.ncols_y, a.n_used, a.ids_s1, a.sty, a.std_,
            a.nblocks_y, nsm, s);
    }
    static const int xlist_on = getenv("GGML_CUDA_XLIST") ? atoi(getenv("GGML_CUDA_XLIST")) : 0;
    static const int xlist_dn = getenv("GGML_CUDA_XLIST_DN") ? atoi(getenv("GGML_CUDA_XLIST_DN")) : 1;
    if (!ok && xlist_on && xlist_dn && ids && t == GGML_TYPE_Q4_K && nsb == 2) {
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
        if (n_tok >= 2 && n_used >= 1 && n_used <= xlist::XL_NUSED_MAX &&
            n_used * n_tok <= xlist::XL_UMAX && a.ids_s1 >= n_used &&
            src0->ne[2] <= xlist::XL_NEXP) {
            ggml_cuda_pool_alloc<xlist::scratch> xlist_scr(ctx.pool(), 1);
            if (xlist::xlist_group_launch(a.ids, (int) (n_used * n_tok), (int) n_used, a.ids_s1, xlist_scr.get(), s)) {
                constexpr int RPW = MX_RPW1;
                constexpr int ROWS_PER_BLOCK = 8 * 2 * RPW;
                const int need = (a.nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
                const int gx = need < a.nblocks_x_max ? need : a.nblocks_x_max;
                const dim3 grid(gx, a.nblocks_y, 1);
                mul_mat_vec_q4k_xlist<RPW><<<grid, 256, 0, s>>>(
                    xlist_scr.get(), a.x, a.y, a.dst, a.nrows, a.nb01, a.nb02,
                    a.scy, a.scd, a.ncols_y, a.n_used, a.sty, a.std_);
                ok = true;
            }
        }
    }
    if (!ok && mtp_q5_ok) {
        ok = dispatch_q5k_kc(nc, nsb, a, s);
        if (!ok) { return false; }
    }
    static const bool use_v7_all = getenv("GGML_CUDA_MX_V7") != nullptr;
    if (!ok)
    // v7 covers up to 4 columns of K <= 2048; wider Q8_0 and K = 256 batches use the kernel above
    if ((use_v7_all || t == GGML_TYPE_Q8_0 || nsb == 1) && (ids || nc <= 4)) {
        v7::args b;
        static_assert(sizeof(b) == sizeof(a), "args layout");
        memcpy(&b, &a, sizeof(b));
        if (ids) { nc = 1; }
        if (nc * K > v7::MAX_SMEM_FLOATS_V7) { return false; }
        switch (t) {
            case GGML_TYPE_Q4_K:   ok = v7::dispatch_nsb<GGML_TYPE_Q4_K  >(nsb, nc, b, s); break;
            case GGML_TYPE_Q5_K:   ok = v7::dispatch_nsb<GGML_TYPE_Q5_K  >(nsb, nc, b, s); break;
            case GGML_TYPE_Q6_K:   ok = v7::dispatch_nsb<GGML_TYPE_Q6_K  >(nsb, nc, b, s); break;
            case GGML_TYPE_IQ4_XS: ok = v7::dispatch_nsb<GGML_TYPE_IQ4_XS>(nsb, nc, b, s); break;
            case GGML_TYPE_Q8_0:   ok = v7::dispatch_nsb<GGML_TYPE_Q8_0  >(nsb, nc, b, s); break;
            default: break;
        }
    } else
    switch (t) {
        case GGML_TYPE_Q4_K:   ok = dispatch_nsb<GGML_TYPE_Q4_K  >(nsb, nc, a, s); break;
        case GGML_TYPE_Q5_K:   ok = dispatch_nsb<GGML_TYPE_Q5_K  >(nsb, nc, a, s); break;
        case GGML_TYPE_Q6_K:   ok = dispatch_nsb<GGML_TYPE_Q6_K  >(nsb, nc, a, s); break;
        case GGML_TYPE_IQ4_XS: ok = dispatch_nsb<GGML_TYPE_IQ4_XS>(nsb, nc, a, s); break;
        case GGML_TYPE_Q8_0:   ok = dispatch_nsb<GGML_TYPE_Q8_0  >(nsb, nc, a, s); break;
        default: break;
    }
    if (logging && ok) {
        fprintf(stderr, "MXLOG %s src0=%s type=%s ne=[%lld,%lld,%lld] ncols=%lld ntok=%lld ids=%d\n",
            ggml_op_name(dst->op), src0->name, ggml_type_name(t), (long long) src0->ne[0], (long long) src0->ne[1],
            (long long) src0->ne[2], (long long) src1->ne[1], (long long) (ids ? ids->ne[1] : 1), ids ? 1 : 0);
    }
    return ok;
}

} // namespace mx
