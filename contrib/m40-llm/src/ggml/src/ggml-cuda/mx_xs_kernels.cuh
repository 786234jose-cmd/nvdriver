// Routed experts with shared reads (Maxwell sm_5x): MUL_MAT_ID for 1..8 tokens where an expert chosen by several tokens
// is read and unpacked once and multiplied with every token that chose it. No ggml dependency, so the standalone test
// compiles exactly this file.
//
// Grouping: every block builds the same small plan in its shared memory from ids[n_used, T] (which experts, which
// (slot, token) pairs per expert) and takes its share of the rows from it; no extra launch, no CPU round trip, nothing
// depends on the choices at launch time, so a captured CUDA graph can be replayed. Building the plan inside the product's
// own launch follows basalt (MIT, github.com/jesdga95/basalt, dec_moe.hpp dec_moe_glue); the code here is our own.
//
// Arithmetic: weights are unpacked exactly to int16 pairs in registers. Activations are scaled to int16 (one scale per 32
// values for IQ4_XS, per 16 for Q4_K; the stock IQ4_XS path uses int8) and held in shared memory, two per 32-bit word.
// A product is one 16x16 multiply-add; sums of 32 (IQ4_XS) or 16 (Q4_K) products are exact integers.
// WIDE: 20 bit (IQ4_XS) or 23 bit (Q4_K) activations, split into a high and a low part, two multiply-adds per product.
// Plain int16 misses the 1e-5 error limit (work/xs/run4.log).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace mx_xs {

constexpr int MAXP = 64;                    // (slot, token) pairs: n_used * T
constexpr float MAGIC  = 12582912.0f;       // 1.5 * 2^23: float bits 0x4B400000 + i for small signed i
constexpr float M23    = 8388608.0f;        // 2^23: float bits 0x4B000000 + u for small unsigned u

template <unsigned SEL> static __device__ __forceinline__ uint32_t prmt(const uint32_t a, const uint32_t b) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(SEL));
    return r;
}

static __device__ __forceinline__ float h2f(const uint32_t bits) {
    __half h;
    *reinterpret_cast<unsigned short *>(&h) = (unsigned short) bits;
    return __half2float(h);
}

// c + a.lo * b.lo + a.hi * b.hi, signed 16 bit halves
static __device__ __forceinline__ int mad2(const uint32_t a, const uint32_t b, int c) {
    asm("{\n\t.reg .s16 a0, a1, b0, b1;\n\t"
        "mov.b32 {a0, a1}, %1;\n\tmov.b32 {b0, b1}, %2;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t}"
        : "+r"(c) : "r"(a), "r"(b));
    return c;
}

// ---- plan ----
struct plan {
    int32_t  id[MAXP];          // scratch: the routed experts
    uint32_t lead[2];           // pairs that are the first of their expert
    int32_t  expert[MAXP];      // [group]
    uint32_t lo[MAXP], hi[MAXP];// [group] bit p: pair p = slot + n_used * token chose this expert
};

// all 256 threads call this; returns the number of groups
static __device__ __forceinline__ int make_plan(plan & s, const int32_t * __restrict__ ids, const int n_used, const int T, const int64_t ids_s1) {
    const int tid = threadIdx.x, np = n_used * T;
    if (tid < MAXP) {
        s.id[tid] = tid < np ? ids[tid % n_used + ids_s1 * (tid / n_used)] : -1 - tid;
    }
    __syncthreads();
    uint32_t lo = 0, hi = 0;
    bool first = false;
    if (tid < MAXP) {
        const int me = s.id[tid];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            lo |= (uint32_t) (s.id[j] == me) << j;
            hi |= (uint32_t) (s.id[32 + j] == me) << j;
        }
        first = tid < np && (tid < 32 ? (lo & ((1u << tid) - 1u)) == 0 : lo == 0 && (hi & ((1u << (tid - 32)) - 1u)) == 0);
        const uint32_t b = __ballot_sync(0xffffffffu, first);
        if (tid % 32 == 0) { s.lead[tid / 32] = b; }
    }
    __syncthreads();
    if (first) {
        const int g = tid < 32 ? __popc(s.lead[0] & ((1u << tid) - 1u)) : __popc(s.lead[0]) + __popc(s.lead[1] & ((1u << (tid - 32)) - 1u));
        s.expert[g] = s.id[tid]; s.lo[g] = lo; s.hi[g] = hi;
    }
    const int n = __popc(s.lead[0]) + __popc(s.lead[1]);
    __syncthreads();
    return n;
}

static __device__ __forceinline__ int n_pairs(const plan & s, const int g) { return __popc(s.lo[g]) + __popc(s.hi[g]); }

static __device__ __forceinline__ int next_pair(uint32_t & lo, uint32_t & hi) {
    if (lo) { const int p = __ffs(lo) - 1; lo &= lo - 1; return p; }
    const int p = 32 + __ffs(hi) - 1; hi &= hi - 1; return p;
}

// Split of n groups with `units` work units each over `parts` workers: a unit costs base + (tokens of the group).
// Unit number where worker k starts; worker k runs [split(k), split(k + 1)).
static __device__ __forceinline__ int split(const plan & s, const int n, const int units, const int base, const int total, const int parts, const int k) {
    int64_t left = (int64_t) total * units * k / parts;
    for (int g = 0; g < n; ++g) {
        const int c = base + n_pairs(s, g);
        if (left < (int64_t) c * units) { return g * units + ((int) left + c - 1) / c; }
        left -= (int64_t) c * units;
    }
    return n * units;
}

// ---- gate / up: IQ4_XS, K = NSB * 256 (NSB a multiple of 4), one activation column per token ----

// 8 packed weights -> 4 int16 pairs: (lo0, lo1) (hi0, hi1) (lo2, lo3) (hi2, hi3)
static __device__ __forceinline__ void iq4_pairs(const uint32_t q, uint32_t * w) {
    constexpr uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u; // kvalues_iq4nl as bytes
    const uint32_t i = q & 0x77777777u, s = 0x32103210u | ((q & 0x88888888u) >> 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t a, b, v;
        const uint32_t ih = h ? i >> 16 : i, sh = h ? s >> 16 : s;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(T0), "r"(T1), "r"(ih));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b) : "r"(T2), "r"(T3), "r"(ih));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(sh));
        w[2*h + 0] = prmt<0xA280>(v, 0);
        w[2*h + 1] = prmt<0xB391>(v, 0);
    }
}

extern __shared__ __align__(16) char mx_xs_dyn_smem[];

template <int NSB, bool WIDE = true> constexpr int gu_smem(const int T) { return (int) ((sizeof(plan) + 15) / 16 * 16) + T * ((WIDE ? 2 : 1) * NSB * 512 + NSB * 8 * 4 + 16); }

// EACH: measurement only, unpacks again for every token (z is a zero read from shared memory per token, so the
// compiler can not merge the repeats)
template <int NSB, int RW, bool EACH = false, bool WIDE = true>
static __global__ void __launch_bounds__(256) k_gate_up(
        const char * __restrict__ x, const float * __restrict__ y, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t sty, const int64_t scd, const int64_t std_,
        const int n_used, const int T, const int64_t ids_s1, const int base) {
    constexpr float AMAX = WIDE ? 524287.0f : 32767.0f;             // 127 * 32 * 524287 < 2^31
    constexpr int IT = NSB / 4;                                     // passes of 4 superblocks per row
    plan & s = *(plan *) mx_xs_dyn_smem;
    uint4 * ya = (uint4 *) (mx_xs_dyn_smem + (sizeof(plan) + 15) / 16 * 16);  // [T][IT][word 0..3][lane]
    const uint4 * yl = ya + T * IT * 128;                           // the low parts (WIDE), same order
    float * yd = (float *) (ya + (WIDE ? 2 : 1) * T * IT * 128);                     // [T][IT * 32] scale of each 32 values
    uint32_t * yz = (uint32_t *) (yd + T * IT * 32);                // [T] zeros (EACH)
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (EACH && tid < T) { yz[tid] = 0; }

    // activations: block b = it * 32 + lane of a column belongs to that lane; float4 m of it goes to word m % 4
    for (int f = tid; f < T * NSB * 64; f += 256) {
        const int t = f / (NSB * 64), k = f % (NSB * 64), b = k / 8, m = k % 8;
        const float4 v = *(const float4 *) (y + t * sty + 4 * k);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) { a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o)); }
        const float inv = a > 1e-30f ? AMAX / a : 0.0f;
        uint32_t * w = (uint32_t *) &ya[(t * IT + b / 32) * 128 + (m % 4) * 32 + b % 32] + m / 4;
        const int q0 = __float_as_int(fmaf(v.x, inv, MAGIC)) - 0x4B400000, q1 = __float_as_int(fmaf(v.y, inv, MAGIC)) - 0x4B400000,
                  q2 = __float_as_int(fmaf(v.z, inv, MAGIC)) - 0x4B400000, q3 = __float_as_int(fmaf(v.w, inv, MAGIC)) - 0x4B400000;
        constexpr int SH = WIDE ? 10 : 0;
        w[0] = prmt<0x5410>(q0 >> SH, q1 >> SH);
        w[2] = prmt<0x5410>(q2 >> SH, q3 >> SH);
        if (WIDE) {
            uint32_t * wl = w + 4 * T * IT * 128;
            wl[0] = prmt<0x5410>(q0 & 1023, q1 & 1023);
            wl[2] = prmt<0x5410>(q2 & 1023, q3 & 1023);
        }
        if (m == 0) { yd[t * IT * 32 + b] = a > 1e-30f ? a * (1.0f / AMAX) : 0.0f; }
    }
    const int n = make_plan(s, ids, n_used, T, ids_s1);             // ends with a barrier

    const int units = nrows / RW, total = n * base + n_used * T;
    const int parts = gridDim.x * 8, me = blockIdx.x * 8 + warp;
    int       i  = split(s, n, units, base, total, parts, me);
    const int i1 = split(s, n, units, base, total, parts, me + 1);

    struct raw { uint2 h, a, b; };
    raw nx[RW][IT];
    const int g8 = lane % 8;
    auto fetch = [&](const int u) {
        const char * p = x + (int64_t) s.expert[u / units] * nb02 + (int64_t) (u % units) * RW * nb01 + (lane / 8) * 136;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                const char * q = p + r * nb01 + it * 544;
                nx[r][it].h = *(const uint2 *) q;
                nx[r][it].a = *(const uint2 *) (q + 8 + 16 * g8);
                nx[r][it].b = *(const uint2 *) (q + 16 + 16 * g8);
            }
        }
    };
    if (i < i1) { fetch(i); }
    for (; i < i1; ++i) {
        uint32_t w[RW][IT][16];
        float    ws[RW][IT];
        raw      cu[RW][IT];
        auto unpack = [&](const uint32_t z) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                raw c = cu[r][it];
                if (EACH) { c.h.x ^= z; c.h.y ^= z; c.a.x ^= z; c.a.y ^= z; c.b.x ^= z; c.b.y ^= z; }
                const uint32_t ls = ((c.h.y >> (4 * g8)) & 0xF) | (((c.h.x >> (16 + 2 * g8)) & 3) << 4);
                ws[r][it] = h2f(c.h.x & 0xFFFF) * (__uint_as_float(0x4B000000u | ls) - (M23 + 32.0f));
                iq4_pairs(c.a.x, w[r][it]); iq4_pairs(c.a.y, w[r][it] + 4); iq4_pairs(c.b.x, w[r][it] + 8); iq4_pairs(c.b.y, w[r][it] + 12);
            }
        }
        };
#pragma unroll
        for (int r = 0; r < RW; ++r) {
#pragma unroll
            for (int it = 0; it < IT; ++it) { cu[r][it] = nx[r][it]; }
        }
        if (!EACH) { unpack(0); }
        const int g = i / units, row0 = (i % units) * RW;
        if (i + 1 < i1) { fetch(i + 1); }                           // the next rows travel while these are multiplied
        uint32_t lo = s.lo[g], hi = s.hi[g];
        do {
            const int p = next_pair(lo, hi), slot = p % n_used, t = p / n_used;
            if (EACH) { unpack(yz[t]); }
            float acc[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) { acc[r] = 0.0f; }
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                int sum[RW], low[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) { sum[r] = 0; low[r] = 0; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 v = ya[(t * IT + it) * 128 + j * 32 + lane];
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        sum[r] = mad2(w[r][it][4*j + 0], v.x, sum[r]); sum[r] = mad2(w[r][it][4*j + 1], v.y, sum[r]);
                        sum[r] = mad2(w[r][it][4*j + 2], v.z, sum[r]); sum[r] = mad2(w[r][it][4*j + 3], v.w, sum[r]);
                    }
                    if (WIDE) {
                        const uint4 l = yl[(t * IT + it) * 128 + j * 32 + lane];
#pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            low[r] = mad2(w[r][it][4*j + 0], l.x, low[r]); low[r] = mad2(w[r][it][4*j + 1], l.y, low[r]);
                            low[r] = mad2(w[r][it][4*j + 2], l.z, low[r]); low[r] = mad2(w[r][it][4*j + 3], l.w, low[r]);
                        }
                    }
                }
                const float d = yd[(t * IT + it) * 32 + lane];
#pragma unroll
                for (int r = 0; r < RW; ++r) { acc[r] = fmaf(ws[r][it] * d, (float) (WIDE ? sum[r] * 1024 + low[r] : sum[r]), acc[r]); }
            }
            float o;
            if (RW == 1) {
                o = acc[0]; o += __shfl_xor_sync(0xffffffffu, o, 1);
            } else {                                                // even lanes keep row 0, odd lanes row 1
                const bool odd = lane & 1;
                o = (odd ? acc[RW - 1] : acc[0]) + __shfl_xor_sync(0xffffffffu, odd ? acc[0] : acc[RW - 1], 1);
            }
#pragma unroll
            for (int k = 2; k < 32; k <<= 1) { o += __shfl_xor_sync(0xffffffffu, o, k); }
            if (lane < RW) { dst[slot * scd + t * std_ + row0 + lane] = o; }
        } while (lo | hi);
    }
}

// Static + dynamic shared memory of a block is limited to 48 KB: the WIDE activations of 5 tokens fit, so 6 to 8 tokens
// take two launches (an expert chosen in both halves is read once per half).
template <int NSB, int RW, bool EACH = false, bool WIDE = true>
static void launch_gate_up(const int blocks, const char * x, const float * y, const int32_t * ids, float * dst, const int nrows,
        const int64_t nb01, const int64_t nb02, const int64_t sty, const int64_t scd, const int64_t std_, const int n_used, const int T,
        const int64_t ids_s1, const int base, cudaStream_t stream) {
    constexpr int SMEM_MAX = 48 * 1024;
    int parts = 1;
    while (gu_smem<NSB, WIDE>((T + parts - 1) / parts) > SMEM_MAX) { ++parts; }
    for (int k = 0; k < parts; ++k) {
        const int t0 = T * k / parts, n = T * (k + 1) / parts - t0;
        k_gate_up<NSB, RW, EACH, WIDE><<<dim3(blocks), 256, gu_smem<NSB, WIDE>(n), stream>>>(
            x, y + t0 * sty, ids + t0 * ids_s1, dst + t0 * std_, nrows, nb01, nb02, sty, scd, std_, n_used, n, ids_s1, base);
    }
}

// ---- down: Q4_K, K = 512, one activation column per (slot, token) pair ----
constexpr int DN_MAXT = 8;

template <int RPW, bool EACH = false, bool WIDE = true>                               // rows per lane group: 8 warps * 2 groups * RPW rows per unit
static __global__ void __launch_bounds__(256) k_down(
        const char * __restrict__ x, const float * __restrict__ y, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int64_t nb01, const int64_t nb02, const int64_t scy, const int64_t sty, const int64_t scd, const int64_t std_,
        const int n_used, const int T, const int64_t ids_s1, const int base) {
    constexpr int UR = 16 * RPW;
    constexpr float AMAX = WIDE ? 4194000.0f : 32767.0f;            // below 2^22: MAGIC stays exact
    constexpr int SH = WIDE ? 11 : 0;
    __shared__ plan s;
    __shared__ __align__(16) uint4 ya[DN_MAXT * 64];                // [column][word k 0..3][lane 0..15]: run 0 in xy, run 1 in zw
    __shared__ __align__(16) uint4 yr[DN_MAXT * 32];                // [column][run][lane]: start of the integer sum, scale, scaled run sum
    __shared__ __align__(16) uint4 yl[WIDE ? DN_MAXT * 64 : 1];     // the low parts (WIDE), same order as ya
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int sub = lane / 16, li = lane % 16, l = li % 8, sb = li / 8;

    const int n = make_plan(s, ids, n_used, T, ids_s1);
    const int units = nrows / UR, total = n * base + n_used * T;
    int       i  = split(s, n, units, base, total, gridDim.x, blockIdx.x);
    const int i1 = split(s, n, units, base, total, gridDim.x, blockIdx.x + 1);

    uint4 nh[RPW], nq[RPW];
    const int qoff = 16 + 16 * l;
    auto fetch = [&](const int u) {
        const char * p = x + (int64_t) s.expert[u / units] * nb02 + (int64_t) ((u % units) * UR + warp * 2 * RPW + sub) * nb01 + sb * 144;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            nh[r] = *(const uint4 *) (p + 2 * r * nb01);
            nq[r] = *(const uint4 *) (p + 2 * r * nb01 + qoff);
        }
    };
    const int      c64 = l / 2;                                     // group of 64 weights: scales 2 * c64 (run 0) and 2 * c64 + 1 (run 1)
    const uint32_t mA = c64 < 2 ? 0u : 0x0F0Fu, mB = c64 < 2 ? 0x3F3Fu : 0x3030u, sA = c64 < 2 ? 0 : 2, hs = 16 * (c64 & 1);

    if (i < i1) { fetch(i); }
    int cur = -1;
    for (; i < i1; ++i) {
        const int g = i / units;
        if (g != cur) {                                             // stage the columns of this expert's pairs
            if (cur >= 0) { __syncthreads(); }
            cur = g;
            const int np = n_pairs(s, g);
            for (int f = tid; f < np * 128; f += 256) {
                const int c = f / 128, run = (f % 128) / 4, k = f % 4;      // run = sb : c64 : u : h
                const int u = (run / 2) % 2, rl = (run / 16) * 8 + ((run / 4) % 4) * 2 + run % 2;
                uint32_t lo = s.lo[g], hi = s.hi[g];
                int p = next_pair(lo, hi);
                for (int q = 0; q < c; ++q) { p = next_pair(lo, hi); }
                const float4 v = *(const float4 *) (y + (p % n_used) * scy + (p / n_used) * sty + 16 * run + 4 * k);
                float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1)); a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
                const bool ok = a > 1e-30f;
                const float inv = ok ? AMAX / a : 0.0f;
                const int q0 = __float_as_int(fmaf(v.x, inv, MAGIC)) - 0x4B400000, q1 = __float_as_int(fmaf(v.y, inv, MAGIC)) - 0x4B400000,
                          q2 = __float_as_int(fmaf(v.z, inv, MAGIC)) - 0x4B400000, q3 = __float_as_int(fmaf(v.w, inv, MAGIC)) - 0x4B400000;
                uint32_t * w = (uint32_t *) &ya[c * 64 + k * 16 + rl] + 2 * u;
                w[0] = prmt<0x5410>(q0 >> SH, q2 >> SH); w[1] = prmt<0x5410>(q1 >> SH, q3 >> SH);
                if (WIDE) {
                    uint32_t * wl = (uint32_t *) &yl[c * 64 + k * 16 + rl] + 2 * u;
                    wl[0] = prmt<0x5410>(q0 & 2047, q2 & 2047); wl[1] = prmt<0x5410>(q1 & 2047, q3 & 2047);
                }
                int sum = q0 + q1 + q2 + q3;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (k == 0) {
                    const float d = ok ? a * (1.0f / AMAX) : 0.0f;
                    yr[c * 32 + u * 16 + rl] = make_uint4((WIDE ? 0u : 0x4B400000u) - 8u * (uint32_t) sum, __float_as_uint(d), __float_as_uint(d * (float) sum), 0u);
                }
            }
            __syncthreads();
        }
        uint32_t w[RPW][4][4];
        float d[RPW][2], m[RPW][2];                                 // weight = d * (q - 8) + m
        uint4 ch[RPW], cq[RPW];
        auto unpack = [&](const uint32_t z) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            uint4 h = ch[r], b = cq[r];
            if (EACH) { h.x ^= z; h.y ^= z; h.z ^= z; h.w ^= z; b.x ^= z; b.y ^= z; b.z ^= z; b.w ^= z; }
            const uint32_t Y = h.y >> hs, Z = h.z >> hs, W = h.w >> hs;
            const uint32_t S = (W & mA) | ((Y >> sA) & mB), M = ((W >> 4) & mA) | ((Z >> sA) & mB);
            const float dall = h2f(h.x & 0xFFFF), dmin = h2f(h.x >> 16);
            d[r][0] = dall * (__uint_as_float(prmt<0x7440>(S, 0x4B000000u)) - M23);
            d[r][1] = dall * (__uint_as_float(prmt<0x7441>(S, 0x4B000000u)) - M23);
            m[r][0] = fmaf(8.0f, d[r][0], -dmin * (__uint_as_float(prmt<0x7440>(M, 0x4B000000u)) - M23));
            m[r][1] = fmaf(8.0f, d[r][1], -dmin * (__uint_as_float(prmt<0x7441>(M, 0x4B000000u)) - M23));
            const uint32_t q[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {                           // bytes 0, 2 and 1, 3: low nibbles run 0, high nibbles run 1
                w[r][k][0] = q[k] & 0x000F000Fu;         w[r][k][1] = (q[k] >> 8) & 0x000F000Fu;
                w[r][k][2] = (q[k] >> 4) & 0x000F000Fu;  w[r][k][3] = (q[k] >> 12) & 0x000F000Fu;
            }
        }
        };
#pragma unroll
        for (int r = 0; r < RPW; ++r) { ch[r] = nh[r]; cq[r] = nq[r]; }
        if (!EACH) { unpack(0); }
        const int row0 = (i % units) * UR + warp * 2 * RPW;
        if (i + 1 < i1) { fetch(i + 1); }
        uint32_t lo = s.lo[g], hi = s.hi[g];
        int c = 0;
        do {
            const int p = next_pair(lo, hi);
            const uint4 r0 = yr[c * 32 + li], r1 = yr[c * 32 + 16 + li];
            if (EACH) { unpack(r0.w); }
            int a0[RPW], a1[RPW], h0[RPW], h1[RPW];             // WIDE: a = low parts, h = high parts
#pragma unroll
            for (int r = 0; r < RPW; ++r) { a0[r] = (int) r0.x; a1[r] = (int) r1.x; h0[r] = 0; h1[r] = 0; }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 v = WIDE ? yl[(WIDE ? c * 64 + k * 16 + li : 0)] : ya[c * 64 + k * 16 + li];
                if (WIDE) {
                    const uint4 t = ya[c * 64 + k * 16 + li];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        h0[r] = mad2(w[r][k][0], t.x, h0[r]); h0[r] = mad2(w[r][k][1], t.y, h0[r]);
                        h1[r] = mad2(w[r][k][2], t.z, h1[r]); h1[r] = mad2(w[r][k][3], t.w, h1[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    a0[r] = mad2(w[r][k][0], v.x, a0[r]); a0[r] = mad2(w[r][k][1], v.y, a0[r]);
                    a1[r] = mad2(w[r][k][2], v.z, a1[r]); a1[r] = mad2(w[r][k][3], v.w, a1[r]);
                }
            }
            float acc[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const float s0 = WIDE ? (float) (h0[r] * 2048 + a0[r]) : __int_as_float(a0[r]) - MAGIC;
                const float s1 = WIDE ? (float) (h1[r] * 2048 + a1[r]) : __int_as_float(a1[r]) - MAGIC;
                acc[r] = fmaf(d[r][0], s0 * __uint_as_float(r0.y), m[r][0] * __uint_as_float(r0.z));
                acc[r] = fmaf(d[r][1], s1 * __uint_as_float(r1.y), fmaf(m[r][1], __uint_as_float(r1.z), acc[r]));
            }
            float o;
            const bool b0 = li & 1, b1 = li & 2;
            if (RPW == 4) {                                         // lane li ends up with row group li % 4
                const float e0 = (b0 ? acc[1 % RPW] : acc[0]) + __shfl_xor_sync(0xffffffffu, b0 ? acc[0] : acc[1 % RPW], 1);
                const float e1 = (b0 ? acc[3 % RPW] : acc[2 % RPW]) + __shfl_xor_sync(0xffffffffu, b0 ? acc[2 % RPW] : acc[3 % RPW], 1);
                o = (b1 ? e1 : e0) + __shfl_xor_sync(0xffffffffu, b1 ? e0 : e1, 2);
            } else {
                o = (b0 ? acc[1 % RPW] : acc[0]) + __shfl_xor_sync(0xffffffffu, b0 ? acc[0] : acc[1 % RPW], 1);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
            }
            o += __shfl_xor_sync(0xffffffffu, o, 4); o += __shfl_xor_sync(0xffffffffu, o, 8);
            if (li < RPW) { dst[(p % n_used) * scd + (p / n_used) * std_ + row0 + 2 * li + sub] = o; }
            ++c;
        } while (lo | hi);
    }
}

} // namespace mx_xs
