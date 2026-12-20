#include "mx_rp.cuh"
#include <unordered_map>
#include <cstddef>
#include <type_traits>

// layout of a copy, G = M/(32*R) row groups:
//   W: [G][K/16*R][32 lanes] uint4, word (j*R + r) of a lane holds the int8 weights 16j..16j+15 of its row r
//   Q8_0 scales: [G][K/32][32 lanes][R] half
//   Q6_K scales: [G][K/256][32 lanes][R] uint4 (16 int8), then [G][K/256][32 lanes][R] half
template <bool q6, int R>
static __global__ void k_rp_pack(const char * __restrict__ src, const int64_t nb1, const int K, const int M, uint4 * __restrict__ W, uint4 * __restrict__ S, half * __restrict__ D) {
    const int n_word = K/16;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) M*n_word; i += (int64_t) gridDim.x*blockDim.x) {
        const int m = int(i / n_word), j = int(i - (int64_t) m*n_word);
        const int g = m/(32*R), lane = (m % (32*R))/R, r = m % R;
        uint32_t w[4] = {0, 0, 0, 0};
        if constexpr (q6) {
            const block_q6_K * b = (const block_q6_K *) (src + m*nb1) + j/16;
            for (int t = 0; t < 16; ++t) {
                const int k = (j % 16)*16 + t, h = k/128, p = (k % 128)/32, c = k % 32;
                const int lo = (b->ql[64*h + 32*(p & 1) + c] >> (p < 2 ? 0 : 4)) & 0xF;
                const int hi = (b->qh[32*h + c] >> (2*p)) & 3;
                w[t/4] |= (uint32_t) (uint8_t) (int8_t) ((lo | (hi << 4)) - 32) << (8*(t % 4));
            }
            if (j % 16 == 0) {
                uint32_t s[4] = {0, 0, 0, 0};
                for (int t = 0; t < 16; ++t) { s[t/4] |= (uint32_t) (uint8_t) b->scales[t] << (8*(t % 4)); }
                const int64_t at = (((int64_t) g*(K/256) + j/16)*32 + lane)*R + r;
                S[at] = make_uint4(s[0], s[1], s[2], s[3]);
                D[at] = b->d;
            }
        } else {
            const block_q8_0 * b = (const block_q8_0 *) (src + m*nb1) + j/2;
            for (int t = 0; t < 16; ++t) { w[t/4] |= (uint32_t) (uint8_t) b->qs[16*(j & 1) + t] << (8*(t % 4)); }
            if (j % 2 == 0) { D[(((int64_t) g*(K/32) + j/2)*32 + lane)*R + r] = b->d; }
        }
        W[((int64_t) g*n_word*R + j*R + r)*32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

template <int R, int NC>
static __device__ __forceinline__ void rp_word(float (&t)[R][NC], const uint4 (&v)[R], const float * __restrict__ xb, const int stride, const int k16) {
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        float4 x[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { x[c] = ((const float4 *) (xb + c*stride))[k16*4 + f]; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t u = f == 0 ? v[r].x : f == 1 ? v[r].y : f == 2 ? v[r].z : v[r].w;
            const float a0 = (float) (int8_t) u, a1 = (float) (int8_t) (u >> 8), a2 = (float) (int8_t) (u >> 16), a3 = (float) (int8_t) (u >> 24);
#pragma unroll
            for (int c = 0; c < NC; ++c) { t[r][c] += a0*x[c].x; t[r][c] += a1*x[c].y; t[r][c] += a2*x[c].z; t[r][c] += a3*x[c].w; }
        }
    }
}

template <bool q6, int R, int S, int K, int NC>
__launch_bounds__(32*S)
static __global__ void k_rp_mul(const uint4 * __restrict__ W, const uint4 * __restrict__ SC, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    __shared__ __align__(16) float xs[NC*K];
    __shared__ float ps[S][32*R][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    for (int i = threadIdx.x; i < K/4; i += 32*S) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { ((float4 *) (xs + c*K))[i] = ((const float4 *) (X + c*sx))[i]; }
    }
    __syncthreads();

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }
    const uint4 * w0 = W + (int64_t) g*(K/16)*R*32 + lane;
    constexpr int per = K/32/S; // runs of 32 weights per warp
    for (int q = s*per; q < (s + 1)*per; ++q) {
        uint4 v[2][R];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int r = 0; r < R; ++r) { v[h][r] = w0[((int64_t) (q*2 + h)*R + r)*32]; }
        }
        float t[R][NC];
        if constexpr (q6) {
            const int64_t at = (((int64_t) g*(K/256) + q/8)*32 + lane)*R;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) { t[r][c] = 0.0f; }
                }
                rp_word<R, NC>(t, v[h], xs, K, q*2 + h);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int n = (q % 8)*2 + h;
                    const float d = __half2float(D[at + r])*(float) ((const int8_t *) (SC + at + r))[n];
#pragma unroll
                    for (int c = 0; c < NC; ++c) { acc[r][c] += d*t[r][c]; }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < NC; ++c) { t[r][c] = 0.0f; }
            }
            rp_word<R, NC>(t, v[0], xs, K, q*2);
            rp_word<R, NC>(t, v[1], xs, K, q*2 + 1);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = __half2float(D[(((int64_t) g*(K/32) + q)*32 + lane)*R + r]);
#pragma unroll
                for (int c = 0; c < NC; ++c) { acc[r][c] += d*t[r][c]; }
            }
        }
    }
    if constexpr (S > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) { ps[s][lane*R + r][c] = acc[r][c]; }
        }
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                for (int j = 1; j < S; ++j) { acc[r][c] += ps[j][lane*R + r][c]; }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { Y[c*sy + g*32*R + lane*R + r] = acc[r][c]; }
    }
}

// ---------------------------------------------------------------------------
// In-place route (ssm_out/attn_output Q8_0 K=4096 M=2048, mode bit 32). Reader = chunked-staging
// variant of k_rp_mul (work/ipq8 verbatim transcription; measured 38.90 us @ R=2/S=16/KC=2048 vs
// stock 44.07 same-run; u4split T1: 64 regs / occ 2 / smem NC*12288 B, NC=4 -> 49152 accepted).
// __launch_bounds__(32*S, 2) pins the occ-2 register cap: 64 regs is exactly it - 65 doubles the
// NC=4 launch cost (32 blocks / 24 SMs -> two waves).
template <int R, int S, int KC, int NC>
__launch_bounds__(32*S, 2)
static __global__ void k_rp_mul_c(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy, const int K) {
    __shared__ __align__(16) float xs[NC][KC];
    __shared__ float ps[S][32*R][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    const uint4 * w0 = W + (int64_t) g*(K/16)*R*32 + lane;
    const half  * d0 = D + ((int64_t) g*(K/32)*32 + lane)*R;
    constexpr int per = KC/32/S;             // 32-weight runs per warp per stage (KC=2048,S=16 -> 4)
    for (int k0 = 0; k0 < K; k0 += KC) {
        for (int i = threadIdx.x; i < KC/4; i += 32*S) {
#pragma unroll
            for (int c = 0; c < NC; ++c) ((float4 *) xs[c])[i] = ((const float4 *) (X + c*sx + k0))[i];
        }
        __syncthreads();
        for (int q = s*per; q < (s + 1)*per; ++q) {
            float t[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) t[r][c] = 0.0f;
            const int run = k0/32 + q;       // global 32-weight run index
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 v[R];
#pragma unroll
                for (int r = 0; r < R; ++r) v[r] = w0[(int64_t) ((run*2 + h)*R + r)*32];
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float4 x[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) x[c] = ((const float4 *) xs[c])[q*8 + h*4 + f];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const unsigned u = f == 0 ? v[r].x : f == 1 ? v[r].y : f == 2 ? v[r].z : v[r].w;
                        const float a0 = (float) (signed char) u,       a1 = (float) (signed char) (u >> 8),
                                    a2 = (float) (signed char) (u >> 16), a3 = (float) (signed char) (u >> 24);
#pragma unroll
                        for (int c = 0; c < NC; ++c) { t[r][c] += a0*x[c].x; t[r][c] += a1*x[c].y; t[r][c] += a2*x[c].z; t[r][c] += a3*x[c].w; }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = __half2float(d0[(int64_t) run*32*R + r]);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] += d*t[r][c];
            }
        }
        __syncthreads();
    }
    if constexpr (S > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) ps[s][lane*R + r][c] = acc[r][c];
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                for (int j = 1; j < S; ++j) acc[r][c] += ps[j][lane*R + r][c];
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) Y[c*sy + g*32*R + lane*R + r] = acc[r][c];
}

// Two-launch in-place permutation (Q8_0). WHY TWO LAUNCHES: group g's W-dest slice [g*NW*R*32*16, ...)
// overlaps the SOURCE rows of group g-1 for every g (overlap exists iff 540672 > 16384*g - always at
// G=32), and CUDA gives no block-execution-order guarantee -> a single stage+scatter kernel races
// across blocks. Launch 1 stages the WHOLE buffer into scratch (grid-stride, no group structure needed);
// same-stream ordering between the two launches is the global barrier; launch 2 scatters from scratch.
// Scratch = full buffer size (8.9 MB for ssm_out), one cudaMalloc at first eager encounter.
// Map == k_rp_pack's (mx_rp.cu:15/35/37 inverted); byte-verified three ways host-side
// (ipq8 cycle-walk over all 8,912,896 B; pdq8 T2 M=64+M=2048 inverse; u4 in-run).
template <int R>
static __global__ void k_rp_stage_q8_0(const char * __restrict__ buf, const int64_t n16, char * __restrict__ scratch) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n16; i += (int64_t) gridDim.x*blockDim.x) {
        ((uint4 *) scratch)[i] = ((const uint4 *) buf)[i];
    }
}

template <int R>
static __global__ void k_rp_scatter_q8_0(const char * __restrict__ buf, const int64_t nb1, const int K, const int M, const char * __restrict__ scratch) {
    constexpr int KB = 128;                  // K/32 for K=4096 (shape-gated at dispatch)
    constexpr int NW = 256;                  // K/16 words per row
    const int g = blockIdx.x;                // grid = M/(32R) = 32
    const char * sc = scratch + (int64_t) g*(32*R)*nb1;   // group g's staged rows
    // W words: dest index ((g*NW + j)*R + rr)*32 + ll == g*NW*R*32 + u with u = j*(R*32) + (rr*32 + ll)
    for (int u = threadIdx.x; u < NW*R*32; u += 512) {
        const int j = u / (R*32), rem = u % (R*32), rr = rem / 32, ll = rem % 32;
        const int mloc = ll*R + rr;   // reader takes slot (j, r=rr, lane=ll) as row g*32R + ll*R + rr
        const char * sp = sc + (int64_t) mloc*nb1 + (size_t)(j/2)*34 + 2 + 16*(j & 1);   // qs of block j/2
        // u16-ASSEMBLED loads: sp is only guaranteed 2-BYTE aligned (sp%4 == 2 for half the j values:
        // 34*(j/2)+2+16*(j&1) mod 4 alternates 0/2). Direct u32 reads from a 2-aligned address are
        // misaligned-access FAULTS on sm_52 (permq6 KEY FINDING 3: run1/run2 crash evidence; this was
        // the production rp32 context-death root cause). All offsets even -> ushort loads always legal.
        const uint16_t * h = (const uint16_t *) sp;
        uint4 v;
        v.x = (uint32_t) h[0] | ((uint32_t) h[1] << 16);
        v.y = (uint32_t) h[2] | ((uint32_t) h[3] << 16);
        v.z = (uint32_t) h[4] | ((uint32_t) h[5] << 16);
        v.w = (uint32_t) h[6] | ((uint32_t) h[7] << 16);
        ((uint4 *) buf)[(int64_t) g*NW*R*32 + u] = v;
    }
    // D halves: dest ((g*KB + j32)*32 + ll)*R + rr from staged row mloc at + j32*34; D base = buf + K*M
    half * const Db = (half *) (buf + (int64_t) K*M);
    for (int i = threadIdx.x; i < 32*R*KB; i += 512) {
        const int mloc = i / KB, j32 = i % KB;
        const int ll = (mloc % (32*R))/R, rr = mloc % R;
        half dv = *(const half *) (sc + (int64_t) mloc*nb1 + (size_t) j32*34);
        Db[(((int64_t) g*KB + j32)*32 + ll)*R + rr] = dv;
    }
}

static size_t rp_budget = (size_t) (getenv("GGML_CUDA_RP_MIB") ? atoi(getenv("GGML_CUDA_RP_MIB")) : 520) << 20;
struct rp_copy { char * p; size_t off_s, off_d; };

template <bool q6, int R, int S, int K>
static bool rp_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static std::unordered_map<const void *, rp_copy> copies;
    if (src1->ne[1] > 4) { return false; }   // copy-route shapes keep v12 batch range; nc5-8 only via the in-place split below
    const int M = src0->ne[1];
    cudaStream_t stream = ctx.stream();
    auto it = copies.find(src0->data);
    if (it == copies.end()) {
        rp_copy c;
        c.off_s = (size_t) K*M;
        c.off_d = c.off_s + (q6 ? (size_t) K*M/16 : 0);
        const size_t bytes = c.off_d + (q6 ? (size_t) K*M/128 : (size_t) K*M/16);
        c.p = nullptr;
        if (bytes <= rp_budget && cudaMalloc(&c.p, bytes) == cudaSuccess) {
            rp_budget -= bytes;
            k_rp_pack<q6, R><<<256, 256, 0, stream>>>((const char *) src0->data, src0->nb[1], K, M, (uint4 *) c.p, (uint4 *) (c.p + c.off_s), (half *) (c.p + c.off_d));
            CUDA_CHECK(cudaGetLastError());
        } else {
            (void) cudaGetLastError();
            c.p = nullptr;
        }
        it = copies.emplace(src0->data, c).first;
    }
    const rp_copy & c = it->second;
    if (c.p == nullptr) { return false; }
    const int64_t sx = src1->nb[1]/sizeof(float), sy = dst->nb[1]/sizeof(float);
    const dim3 grid(M/(32*R), 1, 1);
    auto go = [&](auto nc, const int first) {
        k_rp_mul<q6, R, S, K, decltype(nc)::value><<<grid, 32*S, 0, stream>>>((const uint4 *) c.p, (const uint4 *) (c.p + c.off_s), (const half *) (c.p + c.off_d),
            (const float *) src1->data + first*sx, sx, (float *) dst->data + first*sy, sy);
    };
    auto run = [&](const int n, const int first) {
        switch (n) {
            case 1: go(std::integral_constant<int, 1>(), first); break;
            case 2: go(std::integral_constant<int, 2>(), first); break;
            case 3: go(std::integral_constant<int, 3>(), first); break;
            case 4: go(std::integral_constant<int, 4>(), first); break;
            default:
                if constexpr (K <= 512) {
                    switch (n) {
                        case 5: go(std::integral_constant<int, 5>(), first); break;
                        case 6: go(std::integral_constant<int, 6>(), first); break;
                        case 7: go(std::integral_constant<int, 7>(), first); break;
                        default: go(std::integral_constant<int, 8>(), first); break;
                    }
                } else {
                    GGML_ABORT("mx_rp: %d columns of a K=%d matrix in one launch", n, K);
                }
        }
    };
    const int nc = src1->ne[1];
    if (K <= 512 || nc <= 4) {
        run(nc, 0);
    } else {
        run((nc + 1)/2, 0);
        run(nc/2, (nc + 1)/2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// In-place registry + runner (mode bit 32: ssm_out/attn_output Q8_0 K=4096 M=2048).
// The permuted tensor IS src0->data (W region [0, K*M), D halves at byte offset K*M - identical
// offsets to rp_run's copy layout, so k_rp_mul_c takes the same pointer math). ggml_cuda_rp_is_permuted
// is consulted by the prefill converter selection hook (ggml-cuda.cu) to pick the permuted dequantize
// instantiation - without it, batch>8 consumers would read permuted bytes as original order.
static std::unordered_map<const void *, bool> rp_permuted;
bool ggml_cuda_rp_is_permuted(const void * data) { return rp_permuted.find(data) != rp_permuted.end(); }

// one-shot-ish diagnostics for the stale-graph investigation (server log = /tmp/qwen4-try.log):
// first 40 events verbatim, then every 256th, so a rep run yields the full ordering without flooding.
#include <cstdio>
static int rp32_events = 0;
// v defaults to 0 so single-specifier (%p-only) call sites stay arity-legal; fprintf ignores the extra arg.
static void rp32_log(const char * fmt, const void * p, long long v = 0) {
    if (++rp32_events <= 40 || (rp32_events % 256) == 0) {
        fprintf(stderr, "[rp32#%d] ", rp32_events);
        fprintf(stderr, fmt, p, v);
        fflush(stderr);
    }
}

// One-shot eager permute of a shape-gated tensor. CALLER GUARANTEES: not under capture, Q8_0 4096x2048,
// nb1%16==0, WEIGHTS usage, not already registered. Two launches, same stream: stage-all then scatter
// (stream order = global barrier; single-launch staging races cross-block - see permq6 T6).
template <int R>
static void rp_permute_one(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    static char * scratch = nullptr;   // FULL buffer copy (ssm_out: 8,912,896 B); one cudaMalloc at first eager encounter, kept
    if (!scratch) {
        CUDA_CHECK(cudaMalloc(&scratch, (size_t) src0->nb[1]*M));
    }
    const int64_t n16 = (int64_t) src0->nb[1]*M/16;
    k_rp_stage_q8_0<R><<<256, 256, 0, stream>>>((char *) src0->data, n16, scratch);   // launch 1: stage all
    CUDA_CHECK(cudaGetLastError());
    k_rp_scatter_q8_0<R><<<(unsigned)(M/(32*R)), 512, 0, stream>>>((char *) src0->data, src0->nb[1], (int) K, M, scratch);   // launch 2: scatter
    CUDA_CHECK(cudaGetLastError());
    rp_permuted.emplace(src0->data, true);
    rp32_log("permuted data=%p K=%lld\n", src0->data, (long long) K);
}

// ---------------------------------------------------------------------------
// H2.1 Q6_K constants + decode helper (patch_designB H2; NBLK/PERM_MAGIC from permq6 p1_head.cu).
constexpr int NBLK = 8;                            // Q6_K superblocks/row at K=2048; row stride 8*210 = 1680 B
constexpr unsigned PERM_MAGIC = 0x5150364Bu;       // "QP6K"; host zeroes flag slots before the launches
// MTP draft head (item 2): Q6_K [2048, MTP_M] subset-vocab logits head; mode bit 128.
// FILL-IN: 49152 corroborated three ways in the E checkout (MXLOG fact, prof.sh mtp_head_48k ids file,
// 356.07us = 74% of the 265us floor arithmetic); census line "[rp32] shape: type=14 K=2048 M=..." is arbiter.
constexpr int64_t MTP_M = 49152;

constexpr float M23 = 8388608.0f;
template <int K> static __device__ __forceinline__ float bytef(const uint32_t x, const float base) {
    return __fsub_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440 | K)), base);
}
struct decQ6 {
    static __device__ __forceinline__ void run(const uint32_t A[4], const uint32_t H[4], const int u, const int jj, float * q) {
        const int sh = 2 * jj + 4 * u;
        constexpr float B32 = M23 + 32.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = ((u ? A[k] >> 4 : A[k]) & 0x0F0F0F0F) | (((H[k] >> sh) & 0x03030303) << 4);
            q[4*k+0] = bytef<0>(v, B32); q[4*k+1] = bytef<1>(v, B32);
            q[4*k+2] = bytef<2>(v, B32); q[4*k+3] = bytef<3>(v, B32);
        }
    }
};

// ---------------------------------------------------------------------------
// H2.2 Decode reader - oq6 plane_kernel<R=2,NS=8,SP=1> port (winner PLANE-R2-NS8-SCblk: 1480.5 us vs
// stock 2160-2183 same-run, production 2267.8; ndiff=0 gates). smem: xs[NC*K] + sacc[NS][32R][NC] =
// NC*10240 B -> NC=4: 40960 < 49152 OK. Full-K staging (K=2048), deterministic fixed-order NS reduce.
template <int R, int NS, int NBLK_, int K, int NC>
__launch_bounds__(32*NS)
static __global__ void k_rp_q6_plane(const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NT = 32*NS;
    __shared__ __align__(16) float xs[NC*K];
    __shared__ float sacc[NS][32*R][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    for (int i = threadIdx.x; i < K/4; i += NT) {
        for (int c = 0; c < NC; ++c) ((float4 *) (xs + c*K))[i] = ((const float4 *) (X + c*sx))[i];
    }
    for (int i = threadIdx.x; i < NS*32*R*NC; i += NT) ((float *) sacc)[i] = 0.0f;
    __syncthreads();
    const uint4 * LOg = LO + (int64_t) g*(NBLK_*8*R*32);
    const uint4 * HIg = HI + (int64_t) g*(NBLK_*4*R*32);
    const int blk0 = s*(NBLK_/NS), blk1 = (s+1)*(NBLK_/NS);          // NS must divide NBLK (8 | 8 OK)
    for (int blk = blk0; blk < blk1; ++blk) {
        for (int r = 0; r < R; ++r) {
            const int64_t m  = (int64_t) g*(32*R) + lane*R + r;
            const int64_t at = m*NBLK_ + blk;                        // SP=1: row-major scales/d
            const uint4 scw = SCA[at];
            const float d_f = __half2float(*(const __half *) &DA[at]);
            float tacc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) tacc[c] = 0.0f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int ul = 0; ul < 2; ++ul) {
                    const uint4 H4 = HIg[(((blk*4 + 2*k + ul)*R + r)*32 + lane)];
                    const uint32_t H[4] = {H4.x, H4.y, H4.z, H4.w};
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) {
                        const uint4 A4 = LOg[(((blk*8 + 4*k + 2*jj + ul)*R + r)*32 + lane)];
                        const uint32_t A[4] = {A4.x, A4.y, A4.z, A4.w};
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int tau = 8*k + 2*jj + 4*u + ul;   // run id; weights 16tau..+15
                            float q[16];
                            decQ6::run(A, H, u, jj, q);
                            const float ds = d_f * (float) ((const int8_t *) &scw)[tau];
                            const int xoff = 256*blk + 16*tau;
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float4 v = *(const float4 *) (xs + c*K + xoff + 4*j);
                                    float & sp = (j & 1) ? s1 : s0;
                                    sp = fmaf(v.x, q[4*j+0], sp); sp = fmaf(v.y, q[4*j+1], sp);
                                    sp = fmaf(v.z, q[4*j+2], sp); sp = fmaf(v.w, q[4*j+3], sp);
                                }
                                tacc[c] = fmaf(ds, s0 + s1, tacc[c]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) sacc[s][lane*R + r][c] += tacc[c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = 0.0f;
#pragma unroll
            for (int j = 0; j < NS; ++j) z += sacc[j][lane*R + r][c];
            Y[c*sy + (int64_t) g*(32*R) + lane*R + r] = z;
        }
}

// ---------------------------------------------------------------------------
// H2.3 Load-time in-place permutation - PERMQ6 TWO-LAUNCH SHIPPING FORM, bodies verbatim from
// kernel_block.txt (flag prologue/epilogue kept per C4: inert under the registry one-shot). Single-launch
// forms are UNSAFE at full M: dependency graph = 1 SCC / 5,611 cycles (2-cycle LO_2904<->HI_1770),
// run-observed bad=144 MB. u16-ASSEMBLED loads carry the sm_52 alignment lesson (source bytes are
// only 2-B aligned; direct wider reads fault). Two launches, same stream: stream order IS the barrier.
template <int NT>
__global__ void __launch_bounds__(NT) k_rp_stage_q6(const char * __restrict__ buf, const int64_t n16,
                                                    char * __restrict__ scratch, unsigned * __restrict__ fl) {
    __shared__ unsigned s_go;
    if (threadIdx.x == 0) s_go = (*(volatile unsigned *) fl != PERM_MAGIC);
    __syncthreads();
    if (!s_go) return;                       // replay: skip staging too (scratch content unused then)
    for (int64_t i = (int64_t) blockIdx.x * NT + threadIdx.x; i < n16; i += (int64_t) gridDim.x * NT) {
        ((uint4 *) scratch)[i] = ((const uint4 *) buf)[i];
    }
}

// grid = G blocks x 512, one group per block (reads scratch only; no co-residency requirement).
template <int R, int NT>
__global__ void __launch_bounds__(NT) k_rp_scatter_q6(char * __restrict__ buf, unsigned * __restrict__ fl,
                                                      const char * __restrict__ scratch, const int M, const int G) {
    __shared__ unsigned s_go;
    if (threadIdx.x == 0) s_go = (*(volatile unsigned *) fl != PERM_MAGIC);
    __syncthreads();
    if (!s_go) return;                       // replay: zero writes, zero counter touches
    constexpr int GRP = 32 * R;
    const int g = blockIdx.x;                // grid == G
    const char * sc = scratch + (int64_t) g * (GRP * 1680);
    for (int w = threadIdx.x; w < GRP * NBLK * 14; w += NT) {
        const int mloc = w / (NBLK * 14);
        const int rem  = w - mloc * (NBLK * 14);
        const int blk  = rem / 14;
        const int t    = rem - blk * 14;
        const int lane = mloc / R, r = mloc - lane * R;
        const int64_t m = (int64_t) g * GRP + mloc;
        const char * sp = sc + (int64_t) mloc * 1680 + blk * 210;
        if (t < 12) {
            uint4 v; uint16_t * pv = (uint16_t *) &v;
            int64_t doff;
            const char * sq;
            if (t < 8) {
                sq = sp + 16 * t;
                doff = ((((int64_t) g * 64 + blk * 8 + t) * R + r) * 32 + lane) * 16;
            } else {
                const int c = t - 8;
                sq = sp + 128 + 16 * c;
                doff = (int64_t) M * 1024 + ((((int64_t) g * 32 + blk * 4 + c) * R + r) * 32 + lane) * 16;
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) pv[q] = *(const uint16_t *) (sq + 2 * q);
            *(uint4 *) (buf + doff) = v;
        } else if (t == 12) {
            uint4 v; uint16_t * pv = (uint16_t *) &v;
            const char * sq = sp + 192;
            #pragma unroll
            for (int q = 0; q < 8; ++q) pv[q] = *(const uint16_t *) (sq + 2 * q);
            *(uint4 *) (buf + (int64_t) M * 1536 + (m * NBLK + blk) * 16) = v;
        } else {
            const uint16_t dv = *(const uint16_t *) (sp + 208);
            *(uint16_t *) (buf + (int64_t) M * 1664 + (m * NBLK + blk) * 2) = dv;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned old = atomicAdd(&fl[2], 1u);          // done counter: target G
        if (old == (unsigned) G - 1u) { *(volatile unsigned *) fl = PERM_MAGIC; }
    }
}

// ---------------------------------------------------------------------------
// H2.4 Host permute helper: TRANSIENT full-buffer scratch (417,177,600 B, cudaFree'd before return -
// keeping it resident would exceed VRAM at the observed ~24,100 MiB peak); graceful OOM -> false with
// the buffer left ORIGINAL (stock everywhere = correct-but-slow, never abort). Flags: transient zeroed
// 4-u32 block {MAGIC, rsv, done_scatter, rsv}; registry one-shot makes flag logic inert in production.
template <int R>
static bool rp_permute_one_q6(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    const size_t bytes = (size_t) src0->nb[1] * M;               // kernels hardcode row stride 1680 (= nb[1], enforced by callers)
    unsigned * fl = nullptr;
    char * scratch = nullptr;
    if (cudaMalloc((void **) &fl, 4 * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        rp32_log("q6-flag-fail data=%p\n", src0->data);
        return false;
    }
    if (cudaMemsetAsync(fl, 0, 4 * sizeof(unsigned), stream) != cudaSuccess ||
        cudaMalloc((void **) &scratch, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaFree(fl));                                 // fl valid here; cudaFree syncs the pending memset
        rp32_log("q6-scratch-fail data=%p bytes=%lld\n", src0->data, (long long) bytes);
        return false;                                             // buffer stays ORIGINAL -> stock everywhere
    }
    const int G = M/(32*R);                                       // runtime-derived: 3880 @ M=248320, 768 @ MTP_M=49152; M%(32R)==0 shape-gated
    const int64_t n16 = bytes/16;                                 // 1680*M % 16 == 0
    k_rp_stage_q6<256><<<256, 256, 0, stream>>>((char *) src0->data, n16, scratch, fl);   // launch 1: stage all
    CUDA_CHECK(cudaGetLastError());
    k_rp_scatter_q6<R, 512><<<(unsigned) G, 512, 0, stream>>>((char *) src0->data, fl, (const char *) scratch, M, G);   // launch 2: scatter
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(scratch));                                // device sync: 398 MiB returned before inference
    CUDA_CHECK(cudaFree(fl));
    rp_permuted.emplace(src0->data, true);
    rp32_log("q6perm data=%p M=%lld\n", src0->data, (long long) M);   // M disambiguates the two Q6_K shapes (248320 head vs 49152 MTP)
    return true;
}

// ---------------------------------------------------------------------------
// H2.5 Design B host route (mode bit 64): registry + capture guard (rp_run_inplace pattern), region
// pointers at affine offsets (LO [0,M*1024) | HI [+M*512) | SCA [+M*128) | DA [+M*16)), reader launch
// <<<M/(32R), 32*NS>>> = 3880 blocks; NC switch 1-4 + nc5-8 u4split column-split (C3: draft's single
// switch would drop cols 5-8 post-permute). False exits happen only while the buffer is unregistered
// (stock readers then see original bytes = correct).
template <int R, int NS>
static bool rp_run_q6_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    if (rp_permuted.find(src0->data) == rp_permuted.end()) {
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            rp32_log("q6-capture-skip data=%p cap=%lld\n", src0->data, (long long) cap);
            return false;
        }
        if (src0->nb[1] != 1680) { rp32_log("q6-nb1-reject data=%p nb1=%lld\n", src0->data, (long long) src0->nb[1]); return false; }   // kernels hardcode 1680
        if (!rp_permute_one_q6<R>(ctx, src0)) { return false; }   // scratch OOM: stock fallback on ORIGINAL bytes
    }
    const char * p = (const char *) src0->data;
    const uint4 * LO  = (const uint4 *) p;
    const uint4 * HI  = (const uint4 *) (p + (size_t) K*M/2);          // M*1024 == K*M/2 for K=2048
    const uint4 * SCA = (const uint4 *) (p + (size_t) M*1536);
    const unsigned short * DA = (const unsigned short *) (p + (size_t) M*1664);
    const int64_t sx = src1->nb[1]/sizeof(float), sy = dst->nb[1]/sizeof(float);
    const dim3 grid((unsigned)(M/(32*R)), 1, 1);
    const float * X = (const float *) src1->data;
    float * Y = (float *) dst->data;
    auto go = [&](auto nc, int64_t xoff, int64_t yoff) {
        k_rp_q6_plane<R, NS, 8, 2048, decltype(nc)::value><<<grid, 32*NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
    };
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        switch (nc) {
            case 1: go(std::integral_constant<int, 1>(), 0, 0); break;
            case 2: go(std::integral_constant<int, 2>(), 0, 0); break;
            case 3: go(std::integral_constant<int, 3>(), 0, 0); break;
            default: go(std::integral_constant<int, 4>(), 0, 0); break;
        }
    } else {
        go(std::integral_constant<int, 4>(), 0, 0);
        const int64_t x4 = 4*sx, y4 = 4*sy;
        switch (nc - 4) {            // nc=5->NC1, 6->NC2, 7->NC3, 8->NC4 (u4split-verified shapes)
            case 1: go(std::integral_constant<int, 1>(), x4, y4); break;
            case 2: go(std::integral_constant<int, 2>(), x4, y4); break;
            case 3: go(std::integral_constant<int, 3>(), x4, y4); break;
            default: go(std::integral_constant<int, 4>(), x4, y4); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Design A' (rp32b failure fix): called at ggml_cuda_graph_evaluate_and_capture ENTRY - before any
// cudaStreamBeginCapture of this eval - so every capture records rp readers and no stale stock-reader
// graph can ever replay against permuted bytes. Walks the cgraph for in-place-target MUL_MAT weights;
// registry makes it one-shot per tensor; mode bit 32 gates it; entry point is never under capture
// (defensive check kept anyway).
void ggml_cuda_rp_permute_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    static const int mode = getenv("GGML_CUDA_RP") ? atoi(getenv("GGML_CUDA_RP")) : 79;   // BOTH sites must flip together (walker + dispatch) or the pre-capture guarantee is silently lost
    if (!(mode & (32 | 64 | 128))) { return; }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) { continue; }
        const ggml_tensor * w = n->src[0];
        // per-bit gating keeps A/B isolation: mode 79 = 15|64 exercises ONLY the Q6_K arm;
        // mode 143 = 15|128 exercises ONLY the MTP draft-head arm.
        const bool q8 = (mode & 32) && w->type == GGML_TYPE_Q8_0 && w->ne[0] == 4096 && w->ne[1] == 2048 && w->ne[2] == 1 && w->ne[3] == 1;
        const bool q6 = (mode & 64) && w->type == GGML_TYPE_Q6_K && w->ne[0] == 2048 && w->ne[1] == 248320 && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[1] == 1680;
        const bool q6mtp = (mode & 128) && w->type == GGML_TYPE_Q6_K && w->ne[0] == 2048 && w->ne[1] == MTP_M && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[1] == 1680;
        if (!q8 && !q6 && !q6mtp) { continue; }
        if (w->view_src != nullptr || w->buffer == nullptr) { continue; }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        if (rp_permuted.count(w->data)) { continue; }
        if (w->nb[1] % 16 != 0) { rp32_log("pending-nb1 data=%p nb1=%lld\n", w->data, (long long) w->nb[1]); continue; }
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            rp32_log("pending-capture-skip data=%p cap=%lld\n", w->data, (long long) cap); continue;   // defensive: entry is pre-capture by construction
        }
        if (q6 || q6mtp) {   // same R=2 helper for both Q6_K shapes - derives M/G/n16/bytes at runtime
            if (!rp_permute_one_q6<2>(ctx, w)) { rp32_log("pending-q6-fail data=%p\n", w->data); }   // scratch OOM: stays original -> stock
        } else {
            rp_permute_one<2>(ctx, w);
        }
    }
}

template <int R, int S, int KC>
static bool rp_run_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    if (rp_permuted.find(src0->data) == rp_permuted.end()) {
        // Capture guard: an in-permute baked into a captured graph would re-permute on EVERY replay.
        // With the eval-entry pending-walk this should never fire for production shapes; kept as defense.
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            rp32_log("capture-skip data=%p nb1=%lld\n", src0->data, (long long) src0->nb[1]);
            return false;
        }
        if (src0->nb[1] % 16 != 0) { rp32_log("nb1-reject data=%p nb1=%lld\n", src0->data, (long long) src0->nb[1]); return false; }   // uint4 staging needs 16-B rows (4352 for this shape)
        rp_permute_one<R>(ctx, src0);
    }
    const char * p = (const char *) src0->data;
    const uint4 * W = (const uint4 *) p;
    const half  * D = (const half *) (p + (size_t) K*M);
    const int64_t sx = src1->nb[1]/sizeof(float), sy = dst->nb[1]/sizeof(float);
    const dim3 grid((unsigned)(M/(32*R)), 1, 1);
    const float * X = (const float *) src1->data;
    float * Y = (float *) dst->data;
    auto go = [&](auto nc, int64_t xoff, int64_t yoff) {
        k_rp_mul_c<R, S, KC, decltype(nc)::value><<<grid, 32*S, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
    };
    const int nc = (int) src1->ne[1];
    static int seen_nc[9] = {0};
    if (nc >= 1 && nc <= 8 && !seen_nc[nc]) { seen_nc[nc] = 1; rp32_log("first-nc data=%p nc=%lld\n", src0->data, (long long) nc); }
    if (nc <= 4) {
        switch (nc) {
            case 1: go(std::integral_constant<int, 1>(), 0, 0); break;
            case 2: go(std::integral_constant<int, 2>(), 0, 0); break;
            case 3: go(std::integral_constant<int, 3>(), 0, 0); break;
            default: go(std::integral_constant<int, 4>(), 0, 0); break;
        }
    } else {
        // u4split verdict: column-split stays flat ~81-84 us (2x DRAM traffic) where stock grows
        // ~12 us/column; ndiff=0 vs single-launch paths. Post-permute the only alternatives are
        // adapted mmvq gathers at ~3.2x, so nc5-8 always split here.
        go(std::integral_constant<int, 4>(), 0, 0);
        const int64_t x4 = 4*sx, y4 = 4*sy;
        switch (nc - 4) {            // nc=5->NC1, 6->NC2, 7->NC3, 8->NC4 (u4split-verified shapes)
            case 1: go(std::integral_constant<int, 1>(), x4, y4); break;
            case 2: go(std::integral_constant<int, 2>(), x4, y4); break;
            case 3: go(std::integral_constant<int, 3>(), x4, y4); break;
            default: go(std::integral_constant<int, 4>(), x4, y4); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_rp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int mode = getenv("GGML_CUDA_RP") ? atoi(getenv("GGML_CUDA_RP")) : 79; // 1 hc up, 2 q proj, 4 K=2048 M=512, 8 K=512 M=2048, 16 M=64, 32 ssm_out in-place, 64 output Q6_K in-place (LIVE: rep A/B -0.58/-0.92 ms)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!mode || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING || (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q6_K) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[1] < 1 || src1->ne[1] > 8 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || src0->buffer == nullptr || src0->view_src != nullptr ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1];
    // one-shot shape census: every (type,K,M,nc) reaching the rp hook (sits ahead of mx::try_mul_mat_vec,
    // so it also captures the reduced MTP draft head - item 2 identification; ~356 us median x ~2.3/step,
    // grid-96-capped, est. M~39k rows from duration ratio vs the full [2048,248320] head).
    {
        static std::unordered_map<uint64_t, bool> rp_shapes_seen;
        const uint64_t skey = ((uint64_t) (uint32_t) src0->type << 52) | ((uint64_t) (K & 0xFFFFF) << 32)
                            | ((uint64_t) (M & 0xFFFFFF) << 4) | (uint64_t) (src1->ne[1] & 0xF);
        if (rp_shapes_seen.emplace(skey, true).second) {
            fprintf(stderr, "[rp32] shape: type=%d K=%lld M=%lld nc=%lld\n", (int) src0->type, (long long) K, (long long) M, (long long) src1->ne[1]);
        }
    }
    if (src0->type == GGML_TYPE_Q6_K) {
        // output.weight Design B (mode bit 64): shape check FIRST - this block returns, so a later arm
        // would be dead code for the tensor. 248320%(32*2)==0; NS=8 | NBLK=8; smem NC*10240 B (NC=4:
        // 40960 < 49152). Outer gate already admits Q6_K + nc 1-8 + pre-Turing + WEIGHTS usage.
        if (K == 2048 && M == 248320) { return (mode & 64) && rp_run_q6_inplace<2, 8>(ctx, src0, src1, dst); }
        // MTP draft head (item 2, mode bit 128): Q6_K [2048, MTP_M] subset-vocab logits head; decode NC=1
        // (+ NC=2 sighting; no batch>8 consumer per model-code scan - qwen4exp.cpp:682 only). Same in-place
        // route (rp_run_q6_inplace is shape-generic for K=2048); bit off => pre-patch behavior. MTP_M%(32*2)==0
        // is correctness-load-bearing (truncated grid = silently dropped rows).
        if (K == 2048 && M == MTP_M) { return (mode & 128) && rp_run_q6_inplace<2, 8>(ctx, src0, src1, dst); }
        return (mode & 1) && K == 256 && M == 8192 && rp_run<true, 1, 2, 256>(ctx, src0, src1, dst);
    }
    if (K == 2048 && M == 8192) { return (mode & 2)  && rp_run<false, 2, 8, 2048>(ctx, src0, src1, dst); }
    if (K == 2048 && M == 512)  { return (mode & 4)  && rp_run<false, 1, 16, 2048>(ctx, src0, src1, dst); }
    if (K == 512 && M == 2048)  { return (mode & 8)  && rp_run<false, 1, 8, 512>(ctx, src0, src1, dst); }
    if (K == 2048 && M == 64)   { return (mode & 16) && rp_run<false, 1, 16, 2048>(ctx, src0, src1, dst); }
    // ssm_out/attn_output: in-place route, DEFAULT OFF until the prefill converter hook + quick A/B land together.
    if (K == 4096 && M == 2048) { return (mode & 32) && rp_run_inplace<2, 16, 2048>(ctx, src0, src1, dst); }
    return false;
}
