#pragma once
// Device side of mx_q8reg.cu. Needs only the CUDA headers, so work/q8reg tests this very file.
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace q8reg {

// the N values v[i] are summed over the 32 lanes; lane brev5(i) ends with value i
template <int N, int O>
static __device__ __forceinline__ void tree(float * v, const int lane) {
    if constexpr (O > 0) {
        const bool hi = lane & O;
#pragma unroll
        for (int i = 0; i < N/2; ++i) {
            const float a = v[2*i], b = v[2*i + 1];
            v[i] = (hi ? b : a) + __shfl_xor_sync(0xffffffff, hi ? a : b, O);
        }
        if constexpr (N & 1) { v[N/2] = v[N - 1] + __shfl_xor_sync(0xffffffff, v[N - 1], O); }
        tree<(N + 1)/2, O/2>(v, lane);
    }
}

// The 16 weights of a half block start at byte st = 34*(hb/2) + 2 + 16*(hb%2) of a row, so they are only 2-byte aligned.
// They are covered by five aligned u32 (W64 = false) or three aligned u64; the last load never passes the end of the row.
template <int B> struct rows { uint32_t u[B][6]; half d[B]; };

template <bool W64, int B>
static __device__ __forceinline__ void load(rows<B> & q, const char * __restrict__ W, const int r, const int last, const int nb1, const int st, const int b) {
#pragma unroll
    for (int i = 0; i < B; ++i) {
        const char * row = W + (size_t) min(r + i, last)*nb1; // a short last group repeats its last row, the results are unused
        if constexpr (W64) {
            const uint2 * p = (const uint2 *) (row + (st & ~7));
            const uint2 a0 = p[0], a1 = p[1], a2 = p[(st & 7) ? 2 : 1];
            q.u[i][0] = a0.x; q.u[i][1] = a0.y; q.u[i][2] = a1.x; q.u[i][3] = a1.y; q.u[i][4] = a2.x; q.u[i][5] = a2.y;
        } else {
            const uint32_t * p = (const uint32_t *) (row + (st & ~3));
            q.u[i][0] = p[0]; q.u[i][1] = p[1]; q.u[i][2] = p[2]; q.u[i][3] = p[3]; q.u[i][4] = p[(st & 2) ? 4 : 3];
        }
        q.d[i] = *(const half *) (row + 34*b);
    }
}

// One block = K/512 warps = one whole row; thread hb owns the 16 weights of half block hb in every row of the block and
// keeps the activations for them (NC columns) in registers. B rows are loaded at once; AHEAD loads the next B before the
// current ones are computed. FUSED: Y = scale*product, Z = silu(Y) for the first nz rows.
template <bool W64, int K, int NC, int B, bool AHEAD, bool FUSED>
__launch_bounds__(K/16, 1)
static __global__ void k_q8reg(const char * __restrict__ W, const float * __restrict__ X, const int sx, float * __restrict__ Y, const int sy,
        float * __restrict__ Z, const int sz, const int nz, const float scale, const int M) {
    constexpr int NW = K/512, nb1 = K/32*34;
    static_assert(B*NC <= 32, "at most one value per lane");
    extern __shared__ float ps[]; // [NW][nr][NC]
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, hb = threadIdx.x;
    const int r0 = blockIdx.x*M/gridDim.x, r1 = (blockIdx.x + 1)*M/gridDim.x;
    const int nr = (r1 - r0 + B - 1)/B*B;
    const int b = hb >> 1, st = 34*b + 2 + 16*(hb & 1);
    const int iv = __brev(lane) >> 27; // the value this lane ends up with
    rows<B> q, n;
    if (AHEAD) { load<W64, B>(q, W, r0, r1 - 1, nb1, st, b); }
    float x[NC][16];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 t = ((const float4 *) (X + c*sx))[hb*4 + f];
            x[c][4*f] = t.x; x[c][4*f + 1] = t.y; x[c][4*f + 2] = t.z; x[c][4*f + 3] = t.w;
        }
    }
    for (int r = 0; r < nr; r += B) {
        if (!AHEAD) { load<W64, B>(q, W, r0 + r, r1 - 1, nb1, st, b); }
        else if (r + B < nr) { load<W64, B>(n, W, r0 + r + B, r1 - 1, nb1, st, b); }
        float v[B*NC];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
            if constexpr (W64) {
#pragma unroll
                for (int f = 0; f < 5; ++f) { q.u[i][f] = (st & 4) ? q.u[i][f + 1] : q.u[i][f]; }
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t w = __funnelshift_r(q.u[i][f], q.u[i][f + 1], (st & 2)*8);
                const float a0 = (float) (int8_t) w, a1 = (float) (int8_t) (w >> 8), a2 = (float) (int8_t) (w >> 16), a3 = (float) (int8_t) (w >> 24);
#pragma unroll
                for (int c = 0; c < NC; ++c) { t[c] += a0*x[c][4*f]; t[c] += a1*x[c][4*f + 1]; t[c] += a2*x[c][4*f + 2]; t[c] += a3*x[c][4*f + 3]; }
            }
            const float df = __half2float(q.d[i]);
#pragma unroll
            for (int c = 0; c < NC; ++c) { v[i*NC + c] = df*t[c]; }
        }
        tree<B*NC, 16>(v, lane);
        if (iv < B*NC) { ps[(s*nr + r)*NC + iv] = v[0]; }
        if (AHEAD) { q = n; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < (r1 - r0)*NC; i += K/16) {
        float z = ps[i];
#pragma unroll
        for (int j = 1; j < NW; ++j) { z += ps[j*nr*NC + i]; }
        const int m = r0 + i/NC, c = i % NC;
        if constexpr (FUSED) {
            z = __fmul_rn(z, scale);
            if (m < nz) { Z[c*sz + m] = z/(1.0f + expf(-z)); } // = ggml_cuda_op_silu_single
        }
        Y[c*sy + m] = z;
    }
}

// fastest measured choice per column count (work/q8reg, Tesla M40): rows per load, load ahead, blocks
template <int K, int NC> struct cfg;
template <int NC> struct cfg<4096, NC> { static constexpr int B = NC <= 5 ? 4 : 2, G = NC <= 4 ? 48 : 24; static constexpr bool AHEAD = NC >= 5; };
template <int NC> struct cfg<8192, NC> { static constexpr int B = NC == 1 ? 4 : NC <= 5 ? 2 : 1, G = 24; static constexpr bool AHEAD = NC == 2 || NC == 3; };

// 16 registers per column and thread: 512 threads hold at most 6 columns, and two launches lose to the stock kernel
static constexpr int max_cols(const int64_t K) { return K == 4096 ? 8 : K == 8192 ? 6 : 0; }

template <int K, bool FUSED>
static void run(cudaStream_t stream, const char * W, const float * X, const int sx, float * Y, const int sy,
        float * Z, const int sz, const int nz, const float scale, const int M, const int nc) {
    auto go = [&](auto n) {
        constexpr int NC = decltype(n)::value;
        if constexpr (NC <= max_cols(K)) {
            using C = cfg<K, NC>;
            const int    rows = (M + C::G - 1)/C::G;
            const size_t smem = (size_t) (K/512)*((rows + C::B - 1)/C::B*C::B)*NC*sizeof(float);
            k_q8reg<K == 4096, K, NC, C::B, C::AHEAD, FUSED><<<C::G, K/16, smem, stream>>>(W, X, sx, Y, sy, Z, sz, nz, scale, M);
        }
    };
    switch (nc) {
        case 1: go(std::integral_constant<int, 1>()); break;
        case 2: go(std::integral_constant<int, 2>()); break;
        case 3: go(std::integral_constant<int, 3>()); break;
        case 4: go(std::integral_constant<int, 4>()); break;
        case 5: go(std::integral_constant<int, 5>()); break;
        case 6: go(std::integral_constant<int, 6>()); break;
        case 7: go(std::integral_constant<int, 7>()); break;
        case 8: go(std::integral_constant<int, 8>()); break;
    }
}

} // namespace q8reg
