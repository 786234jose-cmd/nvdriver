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

// ---------------- Wave 3: Q8_0 [2048x512] 16-row x 2-sub-lane layout (GGML_CUDA_Q8_512_SPLIT, default 0) ----------------
// k_rp_mul<false,1,S,2048> always launches grid = M/(32*R) = 16 blocks on 24 SMs regardless of S.
// Packing 16 rows/group with sub-lane 0/1 owning the low/high 16 int8 weights of each block_q8_0 keeps
// identical VRAM footprint, 100% coalesced 512 B warp loads, grid = 512/16 = 32 blocks (all 24 SMs busy),
// deterministic fixed-order FP32 reduction, zero atomics, and zero extra reduce kernel launch.
static __global__ void k_rp_pack_q8_16(const char * __restrict__ src, const int64_t nb1, const int K, const int M,
        uint4 * __restrict__ W, half * __restrict__ D) {
    const int n_word = K / 16;
    const int n_blk  = K / 32;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) M * n_word; i += (int64_t) gridDim.x * blockDim.x) {
        const int m = int(i / n_word), j = int(i - (int64_t) m * n_word);
        const int g = m >> 4, ml = m & 15;
        const int q = j >> 1, sub = j & 1;
        const block_q8_0 * b = (const block_q8_0 *) (src + (int64_t) m * nb1) + q;
        uint32_t w[4] = {0, 0, 0, 0};
        for (int t = 0; t < 16; ++t) {
            w[t / 4] |= (uint32_t) (uint8_t) b->qs[16 * sub + t] << (8 * (t % 4));
        }
        if (sub == 0) {
            D[((int64_t) g * n_blk + q) * 16 + ml] = b->d;
        }
        W[((int64_t) g * n_blk + q) * 32 + sub * 16 + ml] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

template <int S, int K, int NC>
__launch_bounds__(32 * S)
static __global__ void k_rp_mul_q8_16(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int n_blk = K / 32;
    constexpr int per   = n_blk / S;
    static_assert(n_blk % S == 0, "Q8_0 blocks per row must divide S evenly");
    __shared__ __align__(16) float xs[NC * K];
    __shared__ float ps[2 * S][16][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    const int ml = lane & 15, sub = lane >> 4;
    for (int i = threadIdx.x; i < K / 4; i += 32 * S) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            ((float4 *) (xs + c * K))[i] = ((const float4 *) (X + c * sx))[i];
        }
    }
    __syncthreads();

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    const uint4 * Wg = W + (int64_t) g * n_blk * 32 + lane;
    const half  * Dg = D + (int64_t) g * n_blk * 16 + ml;
    for (int q = s * per; q < (s + 1) * per; ++q) {
        const uint4 v = Wg[q * 32];
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = f == 0 ? v.x : f == 1 ? v.y : f == 2 ? v.z : v.w;
            const float a0 = (float) (int8_t) u;
            const float a1 = (float) (int8_t) (u >> 8);
            const float a2 = (float) (int8_t) (u >> 16);
            const float a3 = (float) (int8_t) (u >> 24);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xc = ((const float4 *) (xs + c * K))[q * 8 + sub * 4 + f];
                t[c] += a0 * xc.x; t[c] += a1 * xc.y;
                t[c] += a2 * xc.z; t[c] += a3 * xc.w;
            }
        }
        const float d = __half2float(Dg[q * 16]);
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[c] += d * t[c]; }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) { ps[s * 2 + sub][ml][c] = acc[c]; }
    __syncthreads();
    if (s != 0 || sub != 0) { return; }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float sum = acc[c];
#pragma unroll
        for (int j = 1; j < 2 * S; ++j) { sum += ps[j][ml][c]; }
        Y[c * sy + g * 16 + ml] = sum;
    }
}

static std::unordered_map<const void *, rp_copy> q8_512_copies;

static void ggml_cuda_q8_512_pack_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    static const int q8_512_split = getenv("GGML_CUDA_Q8_512_SPLIT") ? atoi(getenv("GGML_CUDA_Q8_512_SPLIT")) : 0;
    static const int q8_512_ro = getenv("GGML_CUDA_Q8_512_RO") ? atoi(getenv("GGML_CUDA_Q8_512_RO")) : 0;
    if ((q8_512_split < 1 || q8_512_split > 4) && q8_512_ro != 1 && q8_512_ro != 2) { return; }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING) { return; }
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) { continue; }
        const ggml_tensor * w = n->src[0];
        if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != 2048 || w->ne[1] != 512 || w->ne[2] != 1 || w->ne[3] != 1) { continue; }
        if (w->view_src != nullptr || w->buffer == nullptr) { continue; }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        if (q8_512_copies.find(w->data) != q8_512_copies.end()) { continue; }
        if (w->nb[1] % 16 != 0 || uintptr_t(w->data) % 2 != 0) { continue; }
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) { continue; }
        rp_copy c;
        c.off_s = (size_t) w->ne[0] * w->ne[1];
        c.off_d = c.off_s;
        const size_t bytes = c.off_d + (size_t) w->ne[0] * w->ne[1] / 16;
        c.p = nullptr;
        if (bytes <= rp_budget && cudaMalloc(&c.p, bytes) == cudaSuccess) {
            rp_budget -= bytes;
            k_rp_pack_q8_16<<<256, 256, 0, stream>>>((const char *) w->data, w->nb[1], (int) w->ne[0], (int) w->ne[1],
                (uint4 *) c.p, (half *) (c.p + c.off_d));
            CUDA_CHECK(cudaGetLastError());
        } else {
            (void) cudaGetLastError();
            c.p = nullptr;
        }
        q8_512_copies.emplace(w->data, c);
    }
}

template <int S, int K>
static bool rp_run_q8_16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    if ((M % 16) != 0 || src0->nb[1] % 16 != 0 || uintptr_t(src0->data) % 2 != 0) { return false; }
    auto it = q8_512_copies.find(src0->data);
    if (it == q8_512_copies.end() || it->second.p == nullptr) { return false; }
    const rp_copy & c = it->second;
    cudaStream_t stream = ctx.stream();
    const int64_t sx = src1->nb[1] / sizeof(float), sy = dst->nb[1] / sizeof(float);
    const dim3 grid((unsigned) (M / 16), 1, 1);
    auto go = [&](auto nc, const int first) {
        k_rp_mul_q8_16<S, K, decltype(nc)::value><<<grid, 32 * S, 0, stream>>>(
            (const uint4 *) c.p, (const half *) (c.p + c.off_d),
            (const float *) src1->data + first * sx, sx, (float *) dst->data + first * sy, sy);
    };
    auto run = [&](const int n, const int first) {
        switch (n) {
            case 1: go(std::integral_constant<int, 1>(), first); break;
            case 2: go(std::integral_constant<int, 2>(), first); break;
            case 3: go(std::integral_constant<int, 3>(), first); break;
            default: go(std::integral_constant<int, 4>(), first); break;
        }
    };
    static_assert(4 * 2048 * 4 + 2 * 16 * 16 * 4 * 4 <= 49152, "q8_16 NC4 smem");
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        run(nc, 0);
    } else {
        run((nc + 1) / 2, 0);
        run(nc / 2, (nc + 1) / 2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <bool q6, int R, int S, int K>
static bool rp_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static std::unordered_map<const void *, rp_copy> copies;
    const int M = src0->ne[1];
    cudaStream_t stream = ctx.stream();
    auto it = copies.find(src0->data);
    if (it == copies.end()) {
        // Capture guard: avoid cudaMalloc and baking k_rp_pack into a captured graph;
        // return false before inserting so a later non-capturing call can still pack.
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return false;
        }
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
    // smem arithmetic compile-time guards (design.md section 2): NC*(4*KC + 128*S*R) <= 49152.
    static_assert(8*(4*1024 + 128*8*2)  == 49152, "mode2  R2 S8 KC1024 NC8 smem");
    static_assert(8*(4*1024 + 128*16*1) == 49152, "mode4  R1 S16 KC1024 NC8 smem");

    const int nc = src1->ne[1];
    if (K <= 512 || nc <= 4) {
        run(nc, 0);
    } else if constexpr (!q6 && K > 512) {
        // widthq8: single-launch KC-chunked reader for nc 5-8 (one weight pass vs two).
        constexpr int KC = 1024;
        static_assert(K % KC == 0, "KC must divide K");
        auto goc = [&](auto ncx) {
            k_rp_mul_c<R, S, KC, decltype(ncx)::value><<<grid, 32*S, 0, stream>>>(
                (const uint4 *) c.p, (const half *) (c.p + c.off_d),
                (const float *) src1->data, sx, (float *) dst->data, sy, (int) K);
        };
        switch (nc) {
            case 5: goc(std::integral_constant<int, 5>()); break;
            case 6: goc(std::integral_constant<int, 6>()); break;
            case 7: goc(std::integral_constant<int, 7>()); break;
            default: goc(std::integral_constant<int, 8>()); break;
        }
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
// kind: 1 = Q8_0 (4096x2048), 2 = Q6_K (2048xM), 3 = Q5_K (2048xM)
static std::unordered_map<const void *, int> rp_kind;
bool ggml_cuda_rp_is_permuted(const void * data) { return rp_kind.find(data) != rp_kind.end(); }
bool ggml_cuda_rp_is_permuted_kind(const void * data, int kind) {
    auto it = rp_kind.find(data);
    return it != rp_kind.end() && it->second == kind;
}
int ggml_cuda_rp_kind(const void * data) {
    auto it = rp_kind.find(data);
    return it == rp_kind.end() ? GGML_CUDA_RP_KIND_NONE : it->second;
}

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
    rp_kind.emplace(src0->data, 1);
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
// widthq6: single-launch nc5-8 KC-chunked plane reader (exact body from widthq6_kernels.cuh:41-125).
template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32*NS)
static __global__ void k_rp_q6_chunk(const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NT   = 32*NS;
    constexpr int RUPW = (KC/16)/NS;               // 16-weight runs per warp per chunk
    static_assert(KC % 256 == 0, "chunks must align to Q6_K 256-elem superblocks");
    static_assert(RUPW >= 8 && RUPW % 8 == 0, "warp run-window must cover whole k-halves (tau0 in {0,8})");
    __shared__ __align__(16) float xs[NC][KC];
    __shared__ float sacc[NS][NC][32*R];   // transposed vs production: lane stride = R floats -> uniform 2-way flush at ANY NC (run-2 finding: [NS][32R][NC] gives lane-stride 2*NC floats -> NC=8 flush is 16-way bank-conflicted)
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    for (int i = threadIdx.x; i < NS*32*R*NC; i += NT) ((float *) sacc)[i] = 0.0f;
    const uint4 * LOg = LO + (int64_t) g*(NBLK_*8*R*32);
    const uint4 * HIg = HI + (int64_t) g*(NBLK_*4*R*32);
    for (int k0 = 0; k0 < K; k0 += KC) {
        for (int i = threadIdx.x; i < KC/4; i += NT) {
            for (int c = 0; c < NC; ++c) ((float4 *) xs[c])[i] = ((const float4 *) (X + c*sx + k0))[i];
        }
        __syncthreads();
        const int run0 = k0/16 + s*RUPW;           // global 16-weight run id (blk*16 + tau)
        const int blk  = run0 >> 4;
        const int klo  = (run0 & 15) >> 3;         // first k-half owned (RUPW%8==0 -> whole halves)
        const int khi  = ((run0 & 15) + RUPW - 1) >> 3;
        const int xb0  = (k0 >> 8) * 256;          // chunk base within K (floats)
        for (int r = 0; r < R; ++r) {              // RUNTIME r loop: run-2 restructure, no ptxas hoisting
            const int64_t m  = (int64_t) g*(32*R) + lane*R + r;
            const int64_t at = m*NBLK_ + blk;      // SP=1 row-major scales/d (production placement)
            const uint4 scw = SCA[at];
            const float d_f = __half2float(*(const __half *) &DA[at]);
            float tacc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) tacc[c] = 0.0f;
            for (int k = klo; k <= khi; ++k) {     // 1 iteration at KC=1024/NS=8, 2 (=production) at KC=2048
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
                            // runtime-k tau -> select-tree byte extract (mx_mmv byte_rt pattern). The direct
                            // ((const int8_t*)&scw)[tau] dynamic index made ptxas spill scw to a 16 B LOCAL frame
                            // (run-2 ATTRS: localSizeBytes=16 on every chunk variant incl. the KC2048 control,
                            // +4.6% vs plane-fullK at NC3 with bit-identical output). Selects stay in registers.
                            const uint32_t swv = tau < 4 ? scw.x : tau < 8 ? scw.y : tau < 12 ? scw.z : scw.w;
                            const float ds = d_f * (float) (int8_t) ((swv >> (8 * (tau & 3))) & 0xFF);
                            const int xoff = 256*blk + 16*tau - xb0; // local to xs[c]; %16==0 -> aligned
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float4 v = *(const float4 *) (xs[c] + xoff + 4*j);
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
            for (int c = 0; c < NC; ++c) sacc[s][c][lane*R + r] += tacc[c];
        }
        __syncthreads();                           // guards next chunk's xs overwrite; last iteration's
    }                                              // copy also orders all sacc writes before the reduce
    if (s != 0) { return; }
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = 0.0f;
#pragma unroll
            for (int j = 0; j < NS; ++j) z += sacc[j][c][lane*R + r];   // deterministic fixed order (values identical to production layout, addresses transposed)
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
    rp_kind.emplace(src0->data, 2);
    rp32_log("q6perm data=%p M=%lld\n", src0->data, (long long) M);   // M disambiguates the two Q6_K shapes (248320 head vs 49152 MTP)
    return true;
}

// ---------------------------------------------------------------------------
// H2.5 Design B host route (mode bit 64): registry + capture guard (rp_run_inplace pattern), region
// pointers at affine offsets (LO [0,M*1024) | HI [+M*512) | SCA [+M*128) | DA [+M*16)), reader launch
// <<<M/(32R), 32*NS>>> = 3880 blocks; NC switch 1-4 + nc5-8 u4split column-split (C3: draft's single
// switch would drop cols 5-8 post-permute). False exits happen only while the buffer is unregistered
// (stock readers then see original bytes = correct).
template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32 * NS, 4)
static __global__ void k_rp_q6_plane_fast_r64(
        const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy);

template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32 * NS, KC == 1024 ? (NC <= 4 ? 4 : 2) : 3)
static __global__ void k_rp_q6_plane_fast(
        const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy);

template <int R, int NS>
static bool rp_run_q6_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    if (rp_kind.find(src0->data) == rp_kind.end()) {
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
    static const int q6_fast = getenv("GGML_CUDA_Q6_FAST") ? atoi(getenv("GGML_CUDA_Q6_FAST")) : 0;
    static const int q6_fast_nc1 = getenv("GGML_CUDA_Q6_FAST_NC1") ? atoi(getenv("GGML_CUDA_Q6_FAST_NC1")) : 0;
    auto go = [&](auto nc, int64_t xoff, int64_t yoff) {
        constexpr int NC = decltype(nc)::value;
        if constexpr (R == 2 && NS == 8 && (NC >= 1 && NC <= 4)) {
            if (q6_fast == 3) {
                k_rp_q6_plane_fast_r64<2, 8, 8, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
                return;
            }
        }
        if constexpr (R == 2 && NS == 8 && (NC == 3 || NC == 4)) {
            if (q6_fast == 1) {
                k_rp_q6_plane_fast<2, 8, 8, 2048, NC, 2048><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
                return;
            }
            if (q6_fast == 2) {
                k_rp_q6_plane_fast<2, 8, 8, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
                return;
            }
        }
        if constexpr (R == 2 && NS == 8 && NC == 1) {
            if (q6_fast_nc1 == 1) {
                k_rp_q6_plane_fast<2, 8, 8, 2048, 1, 2048><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
                return;
            }
            if (q6_fast_nc1 == 2) {
                k_rp_q6_plane_fast<2, 8, 8, 2048, 1, 1024><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
                return;
            }
        }
        k_rp_q6_plane<R, NS, 8, 2048, NC><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X + xoff, sx, Y + yoff, sy);
    };
    static const int rp_wide = getenv("GGML_CUDA_RP_WIDE") ? atoi(getenv("GGML_CUDA_RP_WIDE")) : 0;
    static_assert(8*(4*1024 + 128*8*2) == 49152, "q6_chunk R2 NS8 KC1024 NC8 smem");
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        switch (nc) {
            case 1: go(std::integral_constant<int, 1>(), 0, 0); break;
            case 2: go(std::integral_constant<int, 2>(), 0, 0); break;
            case 3: go(std::integral_constant<int, 3>(), 0, 0); break;
            default: go(std::integral_constant<int, 4>(), 0, 0); break;
        }
    } else if (nc == 5 && q6_fast && R == 2 && NS == 8 && (getenv("GGML_CUDA_Q6_FAST_NC5") && atoi(getenv("GGML_CUDA_Q6_FAST_NC5")) != 0)) {
        /* TAG_W12_D4_T5 */
        k_rp_q6_plane_fast<2, 8, 8, 2048, 5, 1024><<<grid, 32 * NS, 0, stream>>>(LO, HI, SCA, DA, X, sx, Y, sy);
    } else if (rp_wide) {
        // GGML_CUDA_RP_WIDE=1: single-launch KC-chunked Q6_K reader for nc=5..8 (modes 64/128).
        auto goc = [&](auto ncc) {
            k_rp_q6_chunk<R, NS, 8, 2048, decltype(ncc)::value, 1024><<<grid, 32*NS, 0, stream>>>(LO, HI, SCA, DA, X, sx, Y, sy);
        };
        switch (nc) {
            case 5: goc(std::integral_constant<int, 5>()); break;
            case 6: goc(std::integral_constant<int, 6>()); break;
            case 7: goc(std::integral_constant<int, 7>()); break;
            default: goc(std::integral_constant<int, 8>()); break;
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

// ---------------- Wave 9: Q6_K [2048, M] smem-aliased, r=0/1-fused bytef reader (GGML_CUDA_Q6_FAST=1|2) ----------------
// Same in-place R=2 LO/HI/SCA/DA layout (zero extra VRAM, zero RO-cache X or ld.global.cs).
// mode=1: KC=2048, sacc aliased onto xs (40960->32768 B @ NC=4), __launch_bounds__(256,3) -> 3 CTAs/SM.
// mode=2: KC=1024, sacc aliased onto xs (40960->16384 B @ NC=4), __launch_bounds__(256,4) -> 4 CTAs/SM.
// Fusing r=0/1 inside (k,ul,jj,u,j) with 4-weight bytef decode halves dynamic LDS.U.128 (512->256).
template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32 * NS, KC == 1024 ? (NC <= 4 ? 4 : 2) : 3)
static __global__ void k_rp_q6_plane_fast(
        const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048, "fixed R=2 NS=8 K=2048 layout");
    static_assert(KC == 2048 || KC == 1024, "KC must be 1024 or 2048");
    static_assert(NS * NC * 32 * R <= NC * KC, "sacc alias must fit in xs");
    constexpr int NT = 32 * NS;
    constexpr int X_ITERS = (KC / 4) / NT;
    static_assert((KC / 4) % NT == 0, "KC/4 must divide NT evenly");
    constexpr float B32 = M23 + 32.0f;

    __shared__ __align__(16) float xs[NC * KC];
    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int g    = blockIdx.x;

    float acc[2][NC];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * LOg = LO + (int64_t) g * (NBLK_ * 8 * R * 32);
    const uint4 * HIg = HI + (int64_t) g * (NBLK_ * 4 * R * 32);
    const int64_t m0  = (int64_t) g * (32 * R) + lane * R;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            const int i = it * NT + threadIdx.x;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                ((float4 *) (xs + c * KC))[i] = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
            }
        }
        __syncthreads();

        const int blk = (KC == 2048) ? s : ((k0 >> 8) + (s >> 1));
        const int64_t at0 = m0 * NBLK_ + blk;
        const int64_t at1 = at0 + NBLK_;
        const uint4 scw0 = SCA[at0];
        const uint4 scw1 = SCA[at1];
        const float d0_f = __half2float(*(const __half *) &DA[at0]);
        const float d1_f = __half2float(*(const __half *) &DA[at1]);

        const int k_begin = (KC == 2048) ? 0 : (s & 1);
        const int k_end   = (KC == 2048) ? 2 : (k_begin + 1);
        for (int k = k_begin; k < k_end; ++k) {
#pragma unroll 1
            for (int ul = 0; ul < 2; ++ul) {
                const uint4 H0_4 = HIg[((blk * 4 + 2 * k + ul) * 2 + 0) * 32 + lane];
                const uint4 H1_4 = HIg[((blk * 4 + 2 * k + ul) * 2 + 1) * 32 + lane];
                const uint32_t H0[4] = { H0_4.x, H0_4.y, H0_4.z, H0_4.w };
                const uint32_t H1[4] = { H1_4.x, H1_4.y, H1_4.z, H1_4.w };
#pragma unroll 1
                for (int jj = 0; jj < 2; ++jj) {
                    const uint4 A0_4 = LOg[((blk * 8 + 4 * k + 2 * jj + ul) * 2 + 0) * 32 + lane];
                    const uint4 A1_4 = LOg[((blk * 8 + 4 * k + 2 * jj + ul) * 2 + 1) * 32 + lane];
                    const uint32_t A0[4] = { A0_4.x, A0_4.y, A0_4.z, A0_4.w };
                    const uint32_t A1[4] = { A1_4.x, A1_4.y, A1_4.z, A1_4.w };
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int tau = 8 * k + 2 * jj + 4 * u + ul;
                        const int sh  = 2 * jj + 4 * u;
                        const int wsel = tau >> 2;
                        const int bsh  = 8 * (tau & 3);
                        const uint32_t sw0 = (wsel == 0) ? scw0.x : (wsel == 1) ? scw0.y : (wsel == 2) ? scw0.z : scw0.w;
                        const uint32_t sw1 = (wsel == 0) ? scw1.x : (wsel == 1) ? scw1.y : (wsel == 2) ? scw1.z : scw1.w;
                        const float ds0 = d0_f * (float) (int8_t) ((sw0 >> bsh) & 0xFFu);
                        const float ds1 = d1_f * (float) (int8_t) ((sw1 >> bsh) & 0xFFu);
                        const int xoff = 256 * blk + 16 * tau - k0;
                        float ts0[NC], ts1[NC];
#pragma unroll
                        for (int c = 0; c < NC; ++c) { ts0[c] = 0.0f; ts1[c] = 0.0f; }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t v0 = ((u ? (A0[j] >> 4) : A0[j]) & 0x0F0F0F0Fu) | (((H0[j] >> sh) & 0x03030303u) << 4);
                            const uint32_t v1 = ((u ? (A1[j] >> 4) : A1[j]) & 0x0F0F0F0Fu) | (((H1[j] >> sh) & 0x03030303u) << 4);
                            const float q00 = bytef<0>(v0, B32), q01 = bytef<1>(v0, B32);
                            const float q02 = bytef<2>(v0, B32), q03 = bytef<3>(v0, B32);
                            const float q10 = bytef<0>(v1, B32), q11 = bytef<1>(v1, B32);
                            const float q12 = bytef<2>(v1, B32), q13 = bytef<3>(v1, B32);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                const float4 xv = *(const float4 *) (xs + c * KC + xoff + 4 * j);
                                ts0[c] = fmaf(xv.x, q00, ts0[c]); ts0[c] = fmaf(xv.y, q01, ts0[c]);
                                ts0[c] = fmaf(xv.z, q02, ts0[c]); ts0[c] = fmaf(xv.w, q03, ts0[c]);
                                ts1[c] = fmaf(xv.x, q10, ts1[c]); ts1[c] = fmaf(xv.y, q11, ts1[c]);
                                ts1[c] = fmaf(xv.z, q12, ts1[c]); ts1[c] = fmaf(xv.w, q13, ts1[c]);
                            }
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            acc[0][c] = fmaf(ds0, ts0[c], acc[0][c]);
                            acc[1][c] = fmaf(ds1, ts1[c], acc[1][c]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    float * sacc = xs; // [NS][NC][32*R]
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sacc[(s * NC + c) * (32 * R) + lane * R + r] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = sacc[c * (32 * R) + lane * R + r];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sacc[(j * NC + c) * (32 * R) + lane * R + r];
            }
            Y[(int64_t) c * sy + m0 + r] = z;
        }
    }
}

// W12_Q6_R64 (GGML_CUDA_Q6_FAST=3): r-outer loop at KC=1024 eliminates STACK:32 spill at 4 CTAs/SM
// (NC=1: REG:53, NC=2: REG:59, NC=3: REG:62, NC=4: REG:64, all STACK:0) + conflict-free sacc[r*32+lane].
template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32 * NS, 4)
static __global__ void k_rp_q6_plane_fast_r64(
        const uint4 * __restrict__ LO, const uint4 * __restrict__ HI,
        const uint4 * __restrict__ SCA, const unsigned short * __restrict__ DA,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048 && KC == 1024, "fixed R=2 NS=8 K=2048 KC=1024 layout");
    static_assert(NS * NC * 32 * R <= NC * KC, "sacc alias must fit in xs");
    constexpr int NT = 32 * NS;
    constexpr int X_ITERS = (KC / 4) / NT;
    constexpr float B32 = M23 + 32.0f;

    __shared__ __align__(16) float xs[NC * KC];
    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int g    = blockIdx.x;

    float acc[2][NC];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * LOg = LO + (int64_t) g * (NBLK_ * 8 * R * 32);
    const uint4 * HIg = HI + (int64_t) g * (NBLK_ * 4 * R * 32);
    const int64_t m0  = (int64_t) g * (32 * R) + lane * R;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            const int i = it * NT + threadIdx.x;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                ((float4 *) (xs + c * KC))[i] = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
            }
        }
        __syncthreads();

        const int blk     = (k0 >> 8) + (s >> 1);
        const int k_begin = s & 1;
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int64_t atr = (m0 + r) * NBLK_ + blk;
            const uint4 scw   = SCA[atr];
            const float df    = __half2float(*(const __half *) &DA[atr]);
#pragma unroll 1
            for (int ul = 0; ul < 2; ++ul) {
                const uint4 H4 = HIg[((blk * 4 + 2 * k_begin + ul) * 2 + r) * 32 + lane];
                const uint32_t H[4] = { H4.x, H4.y, H4.z, H4.w };
#pragma unroll 1
                for (int jj = 0; jj < 2; ++jj) {
                    const uint4 A4 = LOg[((blk * 8 + 4 * k_begin + 2 * jj + ul) * 2 + r) * 32 + lane];
                    const uint32_t A[4] = { A4.x, A4.y, A4.z, A4.w };
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int tau  = 8 * k_begin + 2 * jj + 4 * u + ul;
                        const int sh   = 2 * jj + 4 * u;
                        const int wsel = tau >> 2;
                        const int bsh  = 8 * (tau & 3);
                        const uint32_t sw = (wsel == 0) ? scw.x : (wsel == 1) ? scw.y : (wsel == 2) ? scw.z : scw.w;
                        const float ds = df * (float) (int8_t) ((sw >> bsh) & 0xFFu);
                        const int xoff = 256 * blk + 16 * tau - k0;
                        float ts[NC];
#pragma unroll
                        for (int c = 0; c < NC; ++c) { ts[c] = 0.0f; }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t v = ((u ? (A[j] >> 4) : A[j]) & 0x0F0F0F0Fu) | (((H[j] >> sh) & 0x03030303u) << 4);
                            const float q0 = bytef<0>(v, B32), q1 = bytef<1>(v, B32);
                            const float q2 = bytef<2>(v, B32), q3 = bytef<3>(v, B32);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                const float4 xv = *(const float4 *) (xs + c * KC + xoff + 4 * j);
                                ts[c] = fmaf(xv.x, q0, ts[c]);
                                ts[c] = fmaf(xv.y, q1, ts[c]);
                                ts[c] = fmaf(xv.z, q2, ts[c]);
                                ts[c] = fmaf(xv.w, q3, ts[c]);
                            }
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            acc[r][c] = fmaf(ds, ts[c], acc[r][c]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    float * sacc = xs; // [NS][NC][R][32] conflict-free
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sacc[(s * NC + c) * (32 * R) + r * 32 + lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = sacc[c * (32 * R) + r * 32 + lane];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sacc[(j * NC + c) * (32 * R) + r * 32 + lane];
            }
            Y[(int64_t) c * sy + m0 + r] = z;
        }
    }
}

// ---------------- Wave 9: Q8_0 [2048x512] single-wave bytef reader (GGML_CUDA_Q8_512_SPLIT=3|4) ----------------
// Reuses existing q8_512_copies layout (zero extra VRAM, zero RO-cache X or ld.global.cs).
// PARTS=1,S=8 -> grid=32, block=256, smem=16384 B @ NC=4 (1 wave on 24 SMs).
// PARTS=2,S=4 -> grid=64, block=128, smem=16384 B @ NC=4 (2-3 CTAs/SM, 1 balanced wave, 12 LDS.U.32 reduce).
template <int PARTS, int S, int KC, int K, int NC>
__launch_bounds__(32 * S, 4)
static __global__ void k_rp_mul_q8_16_fast(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int ROWS       = 16 / PARTS;
    constexpr int n_blk      = K / 32;
    constexpr int NQ_C       = KC / 32;
    constexpr int Q_PER_WARP = PARTS;
    constexpr int Q_STEP     = S * Q_PER_WARP;
    constexpr int ITERS      = NQ_C / Q_STEP;
    constexpr int NT         = 32 * S;
    constexpr int X_ITERS    = (KC / 4) / NT;
    constexpr float B128     = M23 + 128.0f;
    static_assert(PARTS == 1 || PARTS == 2, "PARTS must be 1 or 2");
    static_assert(K % KC == 0 && NQ_C % Q_STEP == 0 && (KC / 4) % NT == 0, "tiling divisibility");
    static_assert(S * NC * ROWS <= NC * KC, "ps alias must fit in xs");

    __shared__ __align__(16) float xs[NC * KC];
    const int lane   = threadIdx.x & 31;
    const int s      = threadIdx.x >> 5;
    const int g      = blockIdx.x / PARTS;
    const int part   = blockIdx.x - g * PARTS;
    const int ml0    = part * ROWS;
    const int ml_loc = lane & (ROWS - 1);
    const int sub    = (lane / ROWS) & 1;
    const int q_off  = lane / (2 * ROWS);
    const int ml     = ml0 + ml_loc;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    const uint4 * Wg = W + (int64_t) g * n_blk * 32 + sub * 16 + ml;
    const half  * Dg = D + (int64_t) g * n_blk * 16 + ml;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            const int i = it * NT + threadIdx.x;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                ((float4 *) (xs + c * KC))[i] = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
            }
        }
        __syncthreads();

        const int qb = k0 >> 5;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int q_loc = it * Q_STEP + s * Q_PER_WARP + q_off;
            const int q     = qb + q_loc;
            const uint4 v   = Wg[q * 32];
            const float d   = __half2float(Dg[q * 16]);
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t u = ((f == 0) ? v.x : (f == 1) ? v.y : (f == 2) ? v.z : v.w) ^ 0x80808080u;
                const float a0 = bytef<0>(u, B128);
                const float a1 = bytef<1>(u, B128);
                const float a2 = bytef<2>(u, B128);
                const float a3 = bytef<3>(u, B128);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = ((const float4 *) (xs + c * KC))[q_loc * 8 + sub * 4 + f];
                    t[c] = fmaf(a0, xv.x, t[c]);
                    t[c] = fmaf(a1, xv.y, t[c]);
                    t[c] = fmaf(a2, xv.z, t[c]);
                    t[c] = fmaf(a3, xv.w, t[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc[c] = fmaf(d, t[c], acc[c]); }
        }
        __syncthreads();
    }

    float * ps = xs; // [S][NC][ROWS]
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off >= ROWS; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane < ROWS) {
            ps[(s * NC + c) * ROWS + lane] = v;
        }
    }
    __syncthreads();
    if (s == 0 && lane < ROWS) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sum = ps[c * ROWS + lane];
#pragma unroll
            for (int j = 1; j < S; ++j) {
                sum += ps[(j * NC + c) * ROWS + lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * 16 + ml0 + lane] = sum;
        }
    }
}

template <int PARTS, int S, int KC, int K>
static bool rp_run_q8_16_fast(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    if ((M % 16) != 0 || src0->nb[1] % 16 != 0 || uintptr_t(src0->data) % 2 != 0) { return false; }
    auto it = q8_512_copies.find(src0->data);
    if (it == q8_512_copies.end() || it->second.p == nullptr) { return false; }
    const rp_copy & c = it->second;
    cudaStream_t stream = ctx.stream();
    const int64_t sx = src1->nb[1] / sizeof(float), sy = dst->nb[1] / sizeof(float);
    const dim3 grid((unsigned) ((M / 16) * PARTS), 1, 1);
    auto go = [&](auto nc, const int first) {
        k_rp_mul_q8_16_fast<PARTS, S, KC, K, decltype(nc)::value><<<grid, 32 * S, 0, stream>>>(
            (const uint4 *) c.p, (const half *) (c.p + c.off_d),
            (const float *) src1->data + first * sx, sx, (float *) dst->data + first * sy, sy);
    };
    auto run = [&](const int n, const int first) {
        switch (n) {
            case 1: go(std::integral_constant<int, 1>(), first); break;
            case 2: go(std::integral_constant<int, 2>(), first); break;
            case 3: go(std::integral_constant<int, 3>(), first); break;
            default: go(std::integral_constant<int, 4>(), first); break;
        }
    };
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        run(nc, 0);
    } else {
        run((nc + 1) / 2, 0);
        run(nc / 2, (nc + 1) / 2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------- Wave 9: raw-size Q6_K [256x8192] hc_up (+ fused DSV4_HC_PRE) (GGML_CUDA_HC_UP_FAST=1) ----------------
// Exact 1,720,320 B layout (vs 2,244,608 B unpacked INT8 copy: -23.4% DRAM bytes, -42 MB across 80 layers):
//   LO  [g=128][s=4][jj=2][ul=2][k=2][ml=16] uint4  @ 0         (1,048,576 B)
//   HI  [g=128][s=4][ul=2][k=2][ml=16]       uint4  @ 1,048,576 (  524,288 B)
//   SCA [g=128][s=4][k=2][ml=16]             uint2  @ 1,572,864 (  131,072 B)
//   DA  [g=128][s=4][ml=16]                  uint16 @ 1,703,936 (   16,384 B)
static constexpr int    HC_UP_K       = 256;
static constexpr int    HC_UP_EMBD    = 2048;
static constexpr int    HC_UP_HC      = 4;
static constexpr int    HC_UP_M       = HC_UP_EMBD * HC_UP_HC; // 8192
static constexpr int    HC_UP_NB1     = 210;                   // 1 block_q6_K
static constexpr int    HC_UP_GROUPS  = HC_UP_EMBD / 16;       // 128
static constexpr size_t HC_UP_HI_OFF  = (size_t) HC_UP_M * 128;
static constexpr size_t HC_UP_SCA_OFF = (size_t) HC_UP_M * 192;
static constexpr size_t HC_UP_DA_OFF  = (size_t) HC_UP_M * 208;
static constexpr size_t HC_UP_BYTES   = (size_t) HC_UP_M * HC_UP_NB1; // 1,720,320 B

static int ggml_cuda_hc_up_fast_mode() {
    static const int m = getenv("GGML_CUDA_HC_UP_FAST") ? atoi(getenv("GGML_CUDA_HC_UP_FAST")) : 0;
    return m;
}

static __global__ void k_rp_pack_hc_up_q6(const char * __restrict__ src, char * __restrict__ dst) {
    const int g  = blockIdx.x;       // 0..127
    const int s  = threadIdx.y;      // 0..3
    const int ml = threadIdx.x;      // 0..15 (block = 16x4 = 64 threads; 1 row/thread)
    const int64_t m = (int64_t) s * HC_UP_EMBD + g * 16 + ml;
    const char * sp = src + m * HC_UP_NB1;
    uint4 * LO  = (uint4 *) dst;
    uint4 * HI  = (uint4 *) (dst + HC_UP_HI_OFF);
    uint2 * SCA = (uint2 *) (dst + HC_UP_SCA_OFF);
    uint16_t * DA = (uint16_t *) (dst + HC_UP_DA_OFF);

    auto load_u4_b2 = [](const char * p) -> uint4 {
        const uint16_t * h = (const uint16_t *) p;
        return make_uint4(
            (uint32_t) h[0] | ((uint32_t) h[1] << 16),
            (uint32_t) h[2] | ((uint32_t) h[3] << 16),
            (uint32_t) h[4] | ((uint32_t) h[5] << 16),
            (uint32_t) h[6] | ((uint32_t) h[7] << 16));
    };
    auto load_u2_b2 = [](const char * p) -> uint2 {
        const uint16_t * h = (const uint16_t *) p;
        return make_uint2(
            (uint32_t) h[0] | ((uint32_t) h[1] << 16),
            (uint32_t) h[2] | ((uint32_t) h[3] << 16));
    };

    const int64_t gs = (int64_t) g * HC_UP_HC + s;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int ul = 0; ul < 2; ++ul) {
            HI[(gs * 2 + ul) * 32 + k * 16 + ml] = load_u4_b2(sp + 128 + 16 * (2 * k + ul));
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                LO[((gs * 2 + jj) * 2 + ul) * 32 + k * 16 + ml] = load_u4_b2(sp + 16 * (4 * k + 2 * jj + ul));
            }
        }
        SCA[gs * 32 + k * 16 + ml] = load_u2_b2(sp + 192 + 8 * k);
    }
    DA[gs * 16 + ml] = *(const uint16_t *) (sp + 208);
}

template <int NC, bool FUSED_PRE>
__launch_bounds__(128, 8)
static __global__ void k_hc_up_pre_q6(
        const char * __restrict__ P,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ gate, const int64_t sg1,
        const float * __restrict__ xn, const int64_t xn_s1, const int64_t xn_s2,
        float * __restrict__ mixed, const int64_t mixed_s1, const float pre_scale) {
    __shared__ __align__(16) float xs[NC * HC_UP_K];
    __shared__ float s_g[FUSED_PRE ? (NC * HC_UP_HC * 16) : 1];

    const int lane = threadIdx.x;    // 0..31
    const int s    = threadIdx.y;    // 0..3 (stream)
    const int tid  = s * 32 + lane;  // 0..127
    const int g    = blockIdx.x;     // 0..127
    const int ml   = lane & 15;      // 0..15
    const int k    = lane >> 4;      // 0..1 (k-half of the 256-elem Q6_K superblock)
    const int col  = g * 16 + ml;

    if (tid < HC_UP_K / 4) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            ((float4 *) (xs + c * HC_UP_K))[tid] = ((const float4 *) (X + (int64_t) c * sx))[tid];
        }
    }
    __syncthreads();

    const uint4 * LO  = (const uint4 *) P;
    const uint4 * HI  = (const uint4 *) (P + HC_UP_HI_OFF);
    const uint2 * SCA = (const uint2 *) (P + HC_UP_SCA_OFF);
    const uint16_t * DA = (const uint16_t *) (P + HC_UP_DA_OFF);

    const int64_t gs = (int64_t) g * HC_UP_HC + s;
    const uint2 scw = SCA[gs * 32 + lane];
    const float d_f = __half2float(*(const __half *) &DA[gs * 16 + ml]);

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

#pragma unroll
    for (int ul = 0; ul < 2; ++ul) {
        const uint4 H4 = HI[(gs * 2 + ul) * 32 + lane];
        const uint32_t H[4] = { H4.x, H4.y, H4.z, H4.w };
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const uint4 A4 = LO[((gs * 2 + jj) * 2 + ul) * 32 + lane];
            const uint32_t A[4] = { A4.x, A4.y, A4.z, A4.w };
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int tau = 8 * k + 2 * jj + 4 * u + ul;
                const int sc_idx = 2 * jj + 4 * u + ul;
                const uint32_t sc_w = (sc_idx < 4) ? scw.x : scw.y;
                const float ds = d_f * (float) (int8_t) ((sc_w >> (8 * (sc_idx & 3))) & 0xFFu);
                const int xoff = 16 * tau;
                float q[16];
                decQ6::run(A, H, u, jj, q);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 v = *(const float4 *) (xs + c * HC_UP_K + xoff + 4 * j);
                        float & sp = (j & 1) ? s1 : s0;
                        sp = fmaf(v.x, q[4 * j + 0], sp);
                        sp = fmaf(v.y, q[4 * j + 1], sp);
                        sp = fmaf(v.z, q[4 * j + 2], sp);
                        sp = fmaf(v.w, q[4 * j + 3], sp);
                    }
                    acc[c] = fmaf(ds, s0 + s1, acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = acc[c] + __shfl_xor_sync(0xffffffffu, acc[c], 16);
        if (k == 0) {
            if (gate != nullptr) {
                gate[(int64_t) c * sg1 + (int64_t) s * HC_UP_EMBD + col] = v;
            }
            if constexpr (FUSED_PRE) {
                s_g[(c * HC_UP_HC + s) * 16 + ml] = v;
            }
        }
    }
    if constexpr (FUSED_PRE) {
        __syncthreads();
        if (k == 0) {
            for (int c = s; c < NC; c += HC_UP_HC) {
                float sum = 0.0f;
#pragma unroll
                for (int ih = 0; ih < HC_UP_HC; ++ih) {
                    const float gv = s_g[(c * HC_UP_HC + ih) * 16 + ml];
                    const float xv = xn[(int64_t) c * xn_s2 + (int64_t) ih * xn_s1 + col];
                    sum += xv * (1.0f / (1.0f + expf(-gv)));
                }
                mixed[(int64_t) c * mixed_s1 + col] = pre_scale * sum;
            }
        }
    }
}

static std::unordered_map<const void *, char *> hc_up_q6_copies;

static void ggml_cuda_hc_up_q6_pack_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_hc_up_fast_mode()) { return; }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING) { return; }
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) { continue; }
        const ggml_tensor * w = n->src[0];
        if (w->type != GGML_TYPE_Q6_K || w->ne[0] != HC_UP_K || w->ne[1] != HC_UP_M || w->ne[2] != 1 || w->ne[3] != 1) { continue; }
        if (w->view_src != nullptr || w->buffer == nullptr || w->nb[1] != HC_UP_NB1 || uintptr_t(w->data) % 2 != 0) { continue; }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        if (hc_up_q6_copies.find(w->data) != hc_up_q6_copies.end()) { continue; }
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) { continue; }
        char * p = nullptr;
        if (HC_UP_BYTES <= rp_budget && cudaMalloc((void **) &p, HC_UP_BYTES) == cudaSuccess) {
            rp_budget -= HC_UP_BYTES;
            k_rp_pack_hc_up_q6<<<HC_UP_GROUPS, dim3(16, HC_UP_HC, 1), 0, stream>>>((const char *) w->data, p);
            CUDA_CHECK(cudaGetLastError());
        } else {
            (void) cudaGetLastError();
            p = nullptr;
        }
        hc_up_q6_copies.emplace(w->data, p);
    }
}

template <bool FUSED_PRE>
static bool rp_launch_hc_up_q6(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        float * gate, const int64_t sg1,
        const float * xn, const int64_t xn_s1, const int64_t xn_s2,
        float * mixed, const int64_t mixed_s1, const float pre_scale) {
    auto it = hc_up_q6_copies.find(w->data);
    if (it == hc_up_q6_copies.end() || it->second == nullptr) { return false; }
    const char * p = it->second;
    const int64_t sx = x->nb[1] / sizeof(float);
    const int nc = (int) x->ne[1];
    cudaStream_t stream = ctx.stream();
    const dim3 grid(HC_UP_GROUPS, 1, 1);
    const dim3 block(32, HC_UP_HC, 1);
    auto go = [&](auto ncc, const int first) {
        constexpr int NC = decltype(ncc)::value;
        k_hc_up_pre_q6<NC, FUSED_PRE><<<grid, block, 0, stream>>>(
            p, (const float *) x->data + first * sx, sx,
            gate ? (gate + first * sg1) : nullptr, sg1,
            xn ? (xn + first * xn_s2) : nullptr, xn_s1, xn_s2,
            mixed ? (mixed + first * mixed_s1) : nullptr, mixed_s1, pre_scale);
    };
    auto run = [&](const int n, const int first) {
        switch (n) {
            case 1: go(std::integral_constant<int, 1>(), first); break;
            case 2: go(std::integral_constant<int, 2>(), first); break;
            case 3: go(std::integral_constant<int, 3>(), first); break;
            default: go(std::integral_constant<int, 4>(), first); break;
        }
    };
    if (nc <= 4) {
        run(nc, 0);
    } else {
        run((nc + 1) / 2, 0);
        run(nc / 2, (nc + 1) / 2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool rp_run_hc_up_q6(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    return rp_launch_hc_up_q6<false>(ctx, src0, src1, (float *) dst->data, dst->nb[1] / sizeof(float), nullptr, 0, 0, nullptr, 0, 1.0f);
}

bool ggml_cuda_hc_up_q6_mul_mat_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, bool write_gate) {
    if (!ggml_cuda_hc_up_fast_mode() || mm == nullptr || pre == nullptr) { return false; }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * x  = mm->src[1];
    const ggml_tensor * xn = pre->src[0];
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING ||
            w->type != GGML_TYPE_Q6_K || w->ne[0] != HC_UP_K || w->ne[1] != HC_UP_M || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[1] != HC_UP_NB1 || uintptr_t(w->data) % 2 != 0 || w->view_src != nullptr || w->buffer == nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            x->type != GGML_TYPE_F32 || x->ne[0] != HC_UP_K || x->ne[1] < 1 || x->ne[1] > ((getenv("GGML_CUDA_D4_T5") && atoi(getenv("GGML_CUDA_D4_T5")) != 0) ? 5 : 4) || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || uintptr_t(x->data) % 16 != 0 ||
            mm->type != GGML_TYPE_F32 || mm->ne[0] != HC_UP_M || mm->ne[1] != x->ne[1] ||
            mm->nb[0] != sizeof(float) || mm->nb[1] % sizeof(float) != 0 ||
            xn->type != GGML_TYPE_F32 || xn->ne[0] != HC_UP_EMBD || xn->ne[1] != HC_UP_HC || xn->ne[2] != x->ne[1] || xn->ne[3] != 1 ||
            xn->nb[0] != sizeof(float) || xn->nb[1] % sizeof(float) != 0 || xn->nb[2] % sizeof(float) != 0 ||
            pre->type != GGML_TYPE_F32 || pre->ne[0] != HC_UP_EMBD || pre->ne[1] != x->ne[1] || pre->ne[2] != 1 || pre->ne[3] != 1 ||
            pre->nb[0] != sizeof(float) || pre->nb[1] % sizeof(float) != 0 ||
            ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }
    return rp_launch_hc_up_q6<true>(
        ctx, w, x,
        write_gate ? (float *) mm->data : nullptr, mm->nb[1] / sizeof(float),
        (const float *) xn->data, xn->nb[1] / sizeof(float), xn->nb[2] / sizeof(float),
        (float *) pre->data, pre->nb[1] / sizeof(float), ggml_get_op_params_f32(pre, 0));
}

// Design A' (rp32b failure fix): called at ggml_cuda_graph_evaluate_and_capture ENTRY - before any
// cudaStreamBeginCapture of this eval - so every capture records rp readers and no stale stock-reader
// graph can ever replay against permuted bytes. Walks the cgraph for in-place-target MUL_MAT weights;
// registry makes it one-shot per tensor; mode bit 32 gates it; entry point is never under capture
// (defensive check kept anyway).
static void ggml_cuda_router_pack_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);
static void ggml_cuda_q8_512_pack_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);

// ---------------------------------------------------------------------------
// Wave 4: Q5_K [2048, M] in-place plane-split + q8_1 PRMT/XMAD matvec (GGML_CUDA_Q5_RP, default 0).
// block_q5_K = 176 B = 11 x uint4 (dm 4 B + scales[12] 12 B = 1 uint4 DS, qh[32] = 2 uint4, qs[128] = 8 uint4).
// At K=2048 (NBLK=8), row stride = 1408 B (88 x uint4, 128 B aligned).
// In-place layout for R=2 (GRP=64 rows/group, G=M/64), EXACT byte count = M * 1408 B (zero VRAM bloat):
//   QS: [0,      M*1024)  [g][blk][t=0..7][r][lane] uint4  (t = 2*il + hl; qs[32*il + 16*hl + 0..15])
//   QH: [M*1024, M*1280)  [g][blk][hl=0..1][r][lane] uint4 (qh[16*hl + 0..15])
//   DS: [M*1280, M*1408)  [g][blk][r][lane] uint4          (.x=dm half2, .y/.z/.w=scales[0..11])
// Every global load (QS, QH, DS) is a 100% coalesced 512 B warp LDG.E.128.
constexpr int Q5_NBLK = 8;
constexpr int Q5_ROW_BYTES = Q5_NBLK * 176;   // 1408 B
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 B");
static_assert(offsetof(block_q5_K, dm) == 0, "block_q5_K.dm offset");
static_assert(offsetof(block_q5_K, scales) == 4, "block_q5_K.scales offset");
static_assert(offsetof(block_q5_K, qh) == 16, "block_q5_K.qh offset");
static_assert(offsetof(block_q5_K, qs) == 48, "block_q5_K.qs offset");

static int ggml_cuda_q5_rp_mode() {
    static const int q5_rp = getenv("GGML_CUDA_Q5_RP") ? atoi(getenv("GGML_CUDA_Q5_RP")) : 0;
    return q5_rp;
}

static bool ggml_cuda_q5_rp_shape_ok(const ggml_tensor * w, int q5_rp) {
    if (q5_rp <= 0 || w->type != GGML_TYPE_Q5_K || w->ne[0] != 2048 ||
            w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(block_q5_K) ||
            w->nb[1] != Q5_ROW_BYTES || (uintptr_t(w->data) % 16) != 0) {
        return false;
    }
    if (q5_rp == 1 || q5_rp == 3 || q5_rp == 5 || q5_rp == 6 || q5_rp == 7 || q5_rp == 8 || q5_rp == 9 || q5_rp == 10 || q5_rp == 11 || q5_rp == 12 || q5_rp == 13 || q5_rp == 14 || q5_rp == 15 || q5_rp == 16 || q5_rp == 17) { return w->ne[1] == 12288; }
    if (q5_rp == 2 || q5_rp == 4) { return w->ne[1] > 0 && w->ne[1] <= 16384 && (w->ne[1] % 64) == 0; }
    return false;
}

static __device__ __forceinline__ uint32_t q5_pick_u4(const uint4 & v, int j) {
    return j == 0 ? v.x : (j == 1 ? v.y : (j == 2 ? v.z : v.w));
}

template <int IL, int PART>
static __device__ __forceinline__ uint32_t q5_extract4(uint32_t q_u, uint32_t h_u) {
    constexpr int sh = 2 * IL + PART;
    const uint32_t lo = (PART == 0 ? q_u : (q_u >> 4)) & 0x0F0F0F0Fu;
    const uint32_t hi = (sh < 4 ? (h_u << (4 - sh)) : (sh > 4 ? (h_u >> (sh - 4)) : h_u)) & 0x10101010u;
    return lo | hi;
}

template <int IL>
static __device__ __forceinline__ void q5_decode_sc_m(const uint4 & ds, float & d_lo, float & m_lo, float & d_hi, float & m_hi) {
    const half2  dm_h = *(const half2 *) &ds.x;
    const float2 dm_f = __half22float2(dm_h);
    const uint32_t s0 = ds.y, s1 = ds.z, s2 = ds.w;
    uint32_t sc_w, m_w;
    if constexpr (IL < 2) {
        sc_w = (s0 >> (16 * IL)) & 0x3F3Fu;
        m_w  = (s1 >> (16 * IL)) & 0x3F3Fu;
    } else {
        constexpr int K2 = IL - 2;
        sc_w = ((s2 >> (16 * K2))     & 0x0F0Fu) | (((s0 >> (16 * K2)) & 0xC0C0u) >> 2);
        m_w  = ((s2 >> (16 * K2 + 4)) & 0x0F0Fu) | (((s1 >> (16 * K2)) & 0xC0C0u) >> 2);
    }
    d_lo = dm_f.x * (float) (sc_w & 0xFFu);
    m_lo = dm_f.y * (float) (m_w  & 0xFFu);
    d_hi = dm_f.x * (float) ((sc_w >> 8) & 0xFFu);
    m_hi = dm_f.y * (float) ((m_w  >> 8) & 0xFFu);
}

#if !(__CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)) && defined(__CUDA_ARCH__)
static __device__ __forceinline__ void q5_unpack_s8x4(uint32_t x, int & lo, int & hi) {
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(lo) : "r"(x));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(hi) : "r"(x));
}

static __device__ __forceinline__ int q5_dp4a_unpacked(int alo, int ahi, int blo, int bhi, int c) {
    asm("{\n\t.reg .s16 a0, a1, a2, a3, b0, b1, b2, b3;\n\t"
        "mov.b32 {a0, a1}, %1;\n\tmov.b32 {a2, a3}, %2;\n\t"
        "mov.b32 {b0, b1}, %3;\n\tmov.b32 {b2, b3}, %4;\n\t"
        "mad.wide.s16 %0, a0, b0, %0;\n\tmad.wide.s16 %0, a1, b1, %0;\n\t"
        "mad.wide.s16 %0, a2, b2, %0;\n\tmad.wide.s16 %0, a3, b3, %0;\n\t}"
        : "+r"(c) : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
    return c;
}
#endif

template <int R, int NC, int IL, int PART>
static __device__ __forceinline__ void q5_part_step(
        float (&acc)[R][NC],
        const uint4 (&qs_v)[R],
        const uint4 (&qh_v)[R],
        const float (&d_s)[R],
        const float (&m_s)[R],
        const uint32_t (&qs8)[NC][64][8],
        const float (&d8)[NC][64],
        const float (&ds8y)[NC][64],
        const int blk,
        const int hl) {
    const int qb = blk * 8 + 2 * IL + PART;
    int sumi[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { sumi[r][c] = 0; }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t vw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            vw[r] = q5_extract4<IL, PART>(q5_pick_u4(qs_v[r], j), q5_pick_u4(qh_v[r], j));
        }
#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int u = (int) qs8[c][qb][hl * 4 + j];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sumi[r][c] = __dp4a((int) vw[r], u, sumi[r][c]);
            }
        }
#elif defined(__CUDA_ARCH__)
        int alo[R], ahi[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q5_unpack_s8x4(vw[r], alo[r], ahi[r]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint32_t u = qs8[c][qb][hl * 4 + j];
            int blo, bhi;
            q5_unpack_s8x4(u, blo, bhi);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sumi[r][c] = q5_dp4a_unpacked(alo[r], ahi[r], blo, bhi, sumi[r][c]);
            }
        }
#endif
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float d8c = d8[c][qb];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r][c] = fmaf(d_s[r] * d8c, (float) sumi[r][c], acc[r][c]);
        }
        if (hl == 0) {
            const float syc = ds8y[c][qb];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][c] = fmaf(-m_s[r], syc, acc[r][c]);
            }
        }
    }
}

template <int R, int NBLK_, int NC, int IL>
static __device__ __forceinline__ void q5_il_step(
        float (&acc)[R][NC],
        const uint4 * __restrict__ QSg,
        const uint4 (&qh_v)[R],
        const uint4 (&ds_r)[R],
        const uint32_t (&qs8)[NC][64][8],
        const float (&d8)[NC][64],
        const float (&ds8y)[NC][64],
        const int blk,
        const int hl) {
    uint4 qs_v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        qs_v[r] = QSg[((int64_t) (blk * 8 + 2 * IL + hl) * R + r) * 32];
    }
    float d_lo[R], m_lo[R], d_hi[R], m_hi[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        q5_decode_sc_m<IL>(ds_r[r], d_lo[r], m_lo[r], d_hi[r], m_hi[r]);
    }
    q5_part_step<R, NC, IL, 0>(acc, qs_v, qh_v, d_lo, m_lo, qs8, d8, ds8y, blk, hl);
    q5_part_step<R, NC, IL, 1>(acc, qs_v, qh_v, d_hi, m_hi, qs8, d8, ds8y, blk, hl);
}

// Coalesced Q5_K plane reader using on-the-fly __shared__ q8_1 quantization and PRMT+XMAD dp4a on sm_52.
// Activation q8_1 is quantized in FP32 d8 + ds8y (= d8 * sum(q)) to eliminate FP16 overflow and skip dot2.
// sacc reuses qs8 storage after a __syncthreads(), capping shared memory at 10,240 B @ NC=4.
template <int R, int NS, int NBLK_, int K, int NC>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB = K / 32;
    static_assert(K == NBLK_ * 256 && NQB == 64, "k_rp_q5_plane assumes K=2048 (NBLK=8, NQB=64)");
    static_assert(NBLK_ % NS == 0, "NS must divide NBLK_");
    static_assert(sizeof(float) * NS * NC * 32 * R <= sizeof(uint32_t) * NC * (K / 4), "sacc must fit in qs8");
    __shared__ __align__(16) union {
        uint32_t qs8[NC][NQB][8];
        float    sacc[NS][NC][32 * R];
    } sh;
    __shared__ float d8[NC][NQB];
    __shared__ float ds8y[NC][NQB];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;

    // 1. Quantize X[0..NC-1, 0..K-1] to q8_1 in __shared__ (warp-per-32-elem block, coalesced 128 B X loads).
    for (int idx = s; idx < NC * NQB; idx += NS) {
        const int c  = idx / NQB;
        const int qb = idx - c * NQB;
        const float v = X[(int64_t) c * sx + qb * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const int   q = (amax == 0.0f) ? 0 : __float2int_rn(v / d);
        int sum_q = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
        }
        const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
        if ((lane & 3) == 0) {
            sh.qs8[c][qb][lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            d8[c][qb]   = d;
            ds8y[c][qb] = d * (float) sum_q;
        }
    }
    __syncthreads();

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    const int blk0 = s * (NBLK_ / NS);
    const int blk1 = (s + 1) * (NBLK_ / NS);
    for (int blk = blk0; blk < blk1; ++blk) {
        uint4 ds_r[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            ds_r[r] = DSg[((int64_t) blk * R + r) * 32];
        }
        // Keep hl runtime so il/part stay compile-time constants without doubling I-cache footprint.
        for (int hl = 0; hl < 2; ++hl) {
            uint4 qh_v[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                qh_v[r] = QHg[((int64_t) (blk * 2 + hl) * R + r) * 32];
            }
            q5_il_step<R, NBLK_, NC, 0>(acc, QSg, qh_v, ds_r, sh.qs8, d8, ds8y, blk, hl);
            q5_il_step<R, NBLK_, NC, 1>(acc, QSg, qh_v, ds_r, sh.qs8, d8, ds8y, blk, hl);
            q5_il_step<R, NBLK_, NC, 2>(acc, QSg, qh_v, ds_r, sh.qs8, d8, ds8y, blk, hl);
            q5_il_step<R, NBLK_, NC, 3>(acc, QSg, qh_v, ds_r, sh.qs8, d8, ds8y, blk, hl);
        }
    }

    // 2. Guard qs8 -> sacc union alias before cross-warp reduction.
    __syncthreads();
    if constexpr (NS > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sh.sacc[s][c][lane * R + r] = acc[r][c];
            }
        }
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float z = acc[r][c];
#pragma unroll
                for (int j = 1; j < NS; ++j) {
                    z += sh.sacc[j][c][lane * R + r];
                }
                Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = acc[r][c];
            }
        }
    }
}

// Wave 5: Q5_K [2048, M] FP32-smem + bytef/FFMA.FTZ plane reader (GGML_CUDA_Q5_RP=3|4).
// Reuses the exact Wave 4 in-place QS/QH/DS planes (rp_kind==3) and prefill converter.
// Eliminates q8_1 quantization and PRMT+XMAD dp4a (2,550 insns / 1,024 XMAD.S16.S16 on sm_52),
// using k_rp_q6_plane's magic-float bytef() + FFMA.FTZ path with zero XMAD and zero I2F.
// Centered identity per 32-elem sub-block:
//   y = d_s * q5 - m_s = d_s * (q5 - 16) - (m_s - 16 * d_s)
//   sum(y * x) = d_s * sum((q5 - 16) * x) - (m_s - 16 * d_s) * sum(x)
// Chunked KC=1024 stages xs[NC][1024] + xsum[NC][32] = 16,896 B @ NC=4 (sacc aliases xs post-loop),
// enabling 3-5 CTAs/SM on GM200 while hoisting QS/QH/DS loads across all NC columns.
static __device__ __forceinline__ void q5_decode_sc_m_part_rt(
        const uint4 & ds, const int il, const int part, const bool need_m, float & d_s, float & m_s) {
    const float2 dm_f = __half22float2(*(const half2 *) &ds.x);
    const uint32_t sh = (uint32_t) (16 * (il & 1) + 8 * part);
    const uint32_t s0 = ds.y >> sh;
    uint32_t sc_b;
    if (il < 2) {
        sc_b = s0 & 0x3Fu;
    } else {
        const uint32_t s2 = ds.w >> sh;
        sc_b = (s2 & 0x0Fu) | ((s0 & 0xC0u) >> 2);
    }
    d_s = dm_f.x * __fsub_rn(__uint_as_float(0x4B000000u | sc_b), M23);
    if (need_m) {
        const uint32_t s1 = ds.z >> sh;
        uint32_t m_b;
        if (il < 2) {
            m_b = s1 & 0x3Fu;
        } else {
            const uint32_t s2 = ds.w >> sh;
            m_b = ((s2 >> 4) & 0x0Fu) | ((s1 & 0xC0u) >> 2);
        }
        const float m_raw = dm_f.y * __fsub_rn(__uint_as_float(0x4B000000u | m_b), M23);
        m_s = fmaf(-16.0f, d_s, m_raw);
    }
}

template <int R, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane_f32(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C    = KC / 32;
    constexpr int SB_C     = KC / 256;
    constexpr int HL_ITERS = (NS > SB_C) ? 1 : 2;
    constexpr float B16    = M23 + 16.0f;
    static_assert(K == NBLK_ * 256 && K == 2048 && NBLK_ == 8, "k_rp_q5_plane_f32 assumes K=2048 (NBLK=8)");
    static_assert(KC == 1024 || KC == 2048, "KC must be 1024 or 2048");
    static_assert(K % KC == 0 && KC % 128 == 0, "KC must divide K and be a multiple of 128");
    static_assert((KC == 1024 && (NS == 4 || NS == 8)) || (KC == 2048 && NS == 8), "unsupported (KC, NS)");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    const int sub  = lane & 7, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    for (int k0 = 0; k0 < K; k0 += KC) {
        // 1. Coalesced float4 staging of X[0..NC-1, k0..k0+KC-1] + 8-lane sub-block xsum reduction.
        // One warp covers 4 consecutive 32-elem sub-blocks per step (3 SHFLs instead of 5).
        for (int idx = s; idx < NC * (KC / 128); idx += NS) {
            const int c       = idx / (KC / 128);
            const int q       = idx - c * (KC / 128);
            const int qb_base = q * 32;
            const float4 xv   = ((const float4 *) (X + (int64_t) c * sx + k0))[qb_base + lane];
            ((float4 *) sh.xs[c])[qb_base + lane] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0) {
                xsum[c][q * 4 + grp] = sum_x;
            }
        }
        __syncthreads();

        const int blk_base = k0 >> 8;
        const int blk_loc  = (HL_ITERS == 1) ? (s >> 1) : s;
        const int blk      = blk_base + blk_loc;

        // Hoist DS loads for both rows ahead of inner loops.
        uint4 ds_r[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            ds_r[r] = DSg[((int64_t) blk * R + r) * 32];
        }

        for (int hli = 0; hli < HL_ITERS; ++hli) {
            const int hl = (HL_ITERS == 1) ? (s & 1) : hli;
            uint4 h_cur[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                h_cur[r] = QHg[((int64_t) (blk * 2 + hl) * R + r) * 32];
            }
            // Runtime il (0..3) and part (0..1) keep code compact (~500 insns, 0 XMAD, I-cache friendly).
#pragma unroll 1
            for (int il = 0; il < 4; ++il) {
                uint4 qs_v[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    qs_v[r] = QSg[((int64_t) (blk * 8 + 2 * il + hl) * R + r) * 32];
                }
#pragma unroll 1
                for (int part = 0; part < 2; ++part) {
                    const int qb_loc = blk_loc * 8 + 2 * il + part;
                    float s0[R][NC];
                    float s1[NC == 1 ? R : 1];
                    (void) s1;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) { s0[r][c] = 0.0f; }
                        if constexpr (NC == 1) { s1[r] = 0.0f; }
                    }
                    const int x_base = blk_loc * 256 + il * 64 + part * 32 + hl * 16;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float qf[R][4];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t qw = q5_pick_u4(qs_v[r], j);
                            const uint32_t hw = q5_pick_u4(h_cur[r], j);
                            const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                            qf[r][0] = bytef<0>(q4, B16);
                            qf[r][1] = bytef<1>(q4, B16);
                            qf[r][2] = bytef<2>(q4, B16);
                            qf[r][3] = bytef<3>(q4, B16);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float4 xv = *(const float4 *) (sh.xs[c] + x_base + 4 * j);
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                if constexpr (NC == 1) {
                                    float & sp = (j & 1) ? s1[r] : s0[r][0];
                                    sp = fmaf(xv.x, qf[r][0], sp);
                                    sp = fmaf(xv.y, qf[r][1], sp);
                                    sp = fmaf(xv.z, qf[r][2], sp);
                                    sp = fmaf(xv.w, qf[r][3], sp);
                                } else {
                                    float & sp = s0[r][c];
                                    sp = fmaf(xv.x, qf[r][0], sp);
                                    sp = fmaf(xv.y, qf[r][1], sp);
                                    sp = fmaf(xv.z, qf[r][2], sp);
                                    sp = fmaf(xv.w, qf[r][3], sp);
                                }
                            }
                        }
                    }
                    const bool need_m = (hl == 0);
                    float d_s[R], m_s[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        q5_decode_sc_m_part_rt(ds_r[r], il, part, need_m, d_s[r], m_s[r]);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            float dot;
                            if constexpr (NC == 1) {
                                dot = s0[r][0] + s1[r];
                            } else {
                                dot = s0[r][c];
                            }
                            acc[r][c] = fmaf(d_s[r], dot, acc[r][c]);
                        }
                        if (need_m) {
                            const float xs_c = xsum[c][qb_loc];
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                acc[r][c] = fmaf(-m_s[r], xs_c, acc[r][c]);
                            }
                        }
                    }
                    // Shift nibbles right by 4 for part=1, and high-bit plane right by 1 for next part/il.
                    if (part == 0) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            qs_v[r].x >>= 4; qs_v[r].y >>= 4; qs_v[r].z >>= 4; qs_v[r].w >>= 4;
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        h_cur[r].x >>= 1; h_cur[r].y >>= 1; h_cur[r].z >>= 1; h_cur[r].w >>= 1;
                    }
                }
            }
        }
        // Guards next chunk's xs/xsum overwrite and final sh.xs -> sh.sacc union alias.
        __syncthreads();
    }

    // 2. Cross-warp reduction with conflict-free [NS][NC][R][32] layout.
    if constexpr (NS > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sh.sacc[s][c][r][lane] = acc[r][c];
            }
        }
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float z = acc[r][c];
#pragma unroll
                for (int j = 1; j < NS; ++j) {
                    z += sh.sacc[j][c][r][lane];
                }
                Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = acc[r][c];
            }
        }
    }
}

// Wave 8: Q5_K [2048, M] compact R-loop readers (GGML_CUDA_Q5_RP=8|9).
// Reuses exact Wave 4/5 in-place QS/QH/DS planes (rp_kind==3) and prefill converter.
// Key changes vs Wave 5 (Q5_RP=3, tot=1020, REG=79/91) and Wave 7 (Q5_RP=5..7, tot=3672-6168):
//   1. Runtime r loop (#pragma unroll 1) keeps tot compact (~350-550 insns) and lowers REG
//      toward <=64-80 regs (0 local spills via scalar acc_r[NC] + uniform r==0/1 select).
//   2. Pre-multiplies dequantized weight w = fmaf(d_s, bytef<k>(q4, M23), -m_raw) ONCE per
//      4 weights across all NC columns, matching exact dequantize_q5_K with zero xsum array,
//      zero staging SHFL reductions, and zero post-loop scaling/cancellation.
//   3. Double-buffers qs_cur/qs_nxt across il=0..3 (#pragma unroll 1 on il/part) for DRAM MLP.
// Mode 8: single-pass KC=2048, NS=8, __shared__ xs[NC][2048] (EXACT 32,768 B @ NC=4 -> 3 CTAs/SM
//         on sm_52 96 KB smem when REG<=80; 0 xsum smem; 0 k0 loop; __ldg QS/QH/DS).
// Mode 9: zero xs/xsum smem (8,192 B sacc @ NC=4), RO-cache X (__ldg, 16 KB per blk_half=0..1
//         fits sm_52 24 KB RO/Tex cache), streaming ld.global.cs.v4.u32 QS/QH/DS (bypasses L1/Tex,
//         evict-first in L2 so X stays resident; targets 4 CTAs/SM = 32 warps/SM if REG<=64).
static __device__ __forceinline__ uint4 q5_ldcs_u4(const uint4 * p) {
#ifdef __CUDA_ARCH__
    uint4 v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %4;\n\tld.global.cs.v4.u32 {%0, %1, %2, %3}, [ga];\n\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return *p;
#endif
}

static __device__ __forceinline__ void q5_decode_dm_raw_rt(
        const float2 dm_f, const uint4 & ds, const int il, const int part, float & d_s, float & m_raw) {
    const uint32_t sh = (uint32_t) (16 * (il & 1) + 8 * part);
    const uint32_t s0 = ds.y >> sh;
    const uint32_t s1 = ds.z >> sh;
    uint32_t sc_b, m_b;
    if (il < 2) {
        sc_b = s0 & 0x3Fu;
        m_b  = s1 & 0x3Fu;
    } else {
        const uint32_t s2 = ds.w >> sh;
        sc_b = (s2 & 0x0Fu) | ((s0 & 0xC0u) >> 2);
        m_b  = ((s2 >> 4) & 0x0Fu) | ((s1 & 0xC0u) >> 2);
    }
    d_s   = dm_f.x * __fsub_rn(__uint_as_float(0x4B000000u | sc_b), M23);
    m_raw = dm_f.y * __fsub_rn(__uint_as_float(0x4B000000u | m_b), M23);
}

template <int R, int NS, int NBLK_, int K, int NC>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane_f32_kc2k(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NT = 32 * NS;
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048, "k_rp_q5_plane_f32_kc2k assumes R=2 NS=8 K=2048");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * K, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][K];
        float sacc[NS][NC][R][32];
    } sh;

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    for (int i = threadIdx.x; i < K / 4; i += NT) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            ((float4 *) sh.xs[c])[i] = ((const float4 *) (X + (int64_t) c * sx))[i];
        }
    }
    __syncthreads();

    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    const int blk = s;
    float acc0[NC], acc1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }

#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float acc_r[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc_r[c] = 0.0f; }

        const uint4 ds = __ldg(&DSg[((int64_t) blk * R + r) * 32]);
        const float2 dm_f = __half22float2(*(const half2 *) &ds.x);

#pragma unroll 1
        for (int hl = 0; hl < 2; ++hl) {
            uint4 h_cur  = __ldg(&QHg[((int64_t) (blk * 2 + hl) * R + r) * 32]);
            uint4 qs_cur = __ldg(&QSg[((int64_t) (blk * 8 + hl) * R + r) * 32]);
#pragma unroll 1
            for (int il = 0; il < 4; ++il) {
                uint4 qs_nxt = qs_cur;
                if (il < 3) {
                    qs_nxt = __ldg(&QSg[((int64_t) (blk * 8 + 2 * (il + 1) + hl) * R + r) * 32]);
                }
#pragma unroll 1
                for (int part = 0; part < 2; ++part) {
                    float d_s, m_raw;
                    q5_decode_dm_raw_rt(dm_f, ds, il, part, d_s, m_raw);
                    const int x_base = blk * 256 + il * 64 + part * 32 + hl * 16;
                    float s_odd = 0.0f;
                    (void) s_odd;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t qw = q5_pick_u4(qs_cur, j);
                        const uint32_t hw = q5_pick_u4(h_cur, j);
                        const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                        const float w0 = fmaf(d_s, bytef<0>(q4, M23), -m_raw);
                        const float w1 = fmaf(d_s, bytef<1>(q4, M23), -m_raw);
                        const float w2 = fmaf(d_s, bytef<2>(q4, M23), -m_raw);
                        const float w3 = fmaf(d_s, bytef<3>(q4, M23), -m_raw);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float4 xv = ((const float4 *) (sh.xs[c] + x_base))[j];
                            if constexpr (NC == 1) {
                                float & sp = (j & 1) ? s_odd : acc_r[0];
                                sp = fmaf(xv.x, w0, sp);
                                sp = fmaf(xv.y, w1, sp);
                                sp = fmaf(xv.z, w2, sp);
                                sp = fmaf(xv.w, w3, sp);
                            } else {
                                acc_r[c] = fmaf(xv.x, w0, acc_r[c]);
                                acc_r[c] = fmaf(xv.y, w1, acc_r[c]);
                                acc_r[c] = fmaf(xv.z, w2, acc_r[c]);
                                acc_r[c] = fmaf(xv.w, w3, acc_r[c]);
                            }
                        }
                    }
                    if constexpr (NC == 1) { acc_r[0] += s_odd; }
                    if (part == 0) {
                        qs_cur.x >>= 4; qs_cur.y >>= 4; qs_cur.z >>= 4; qs_cur.w >>= 4;
                    }
                    h_cur.x >>= 1; h_cur.y >>= 1; h_cur.z >>= 1; h_cur.w >>= 1;
                }
                qs_cur = qs_nxt;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (r == 0) { acc0[c] = acc_r[c]; }
            else        { acc1[c] = acc_r[c]; }
        }
    }

    // Guard sh.xs -> sh.sacc union alias before writing warp partials.
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        sh.sacc[s][c][0][lane] = acc0[c];
        sh.sacc[s][c][1][lane] = acc1[c];
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = sh.sacc[0][c][r][lane];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
        }
    }
}

template <int R, int NS, int NBLK_, int K, int NC>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane_f32_ro(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048, "k_rp_q5_plane_f32_ro assumes R=2 NS=8 K=2048");

    __shared__ float sacc[NS][NC][R][32];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

#pragma unroll 1
    for (int blk_half = 0; blk_half < 2; ++blk_half) {
        const int blk = blk_half * 4 + (s >> 1);
        const int hl  = s & 1;

#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            float acc_r[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc_r[c] = 0.0f; }

            const uint4 ds = q5_ldcs_u4(&DSg[((int64_t) blk * R + r) * 32]);
            const float2 dm_f = __half22float2(*(const half2 *) &ds.x);
            uint4 h_cur  = q5_ldcs_u4(&QHg[((int64_t) (blk * 2 + hl) * R + r) * 32]);
            uint4 qs_cur = q5_ldcs_u4(&QSg[((int64_t) (blk * 8 + hl) * R + r) * 32]);

#pragma unroll 1
            for (int il = 0; il < 4; ++il) {
                uint4 qs_nxt = qs_cur;
                if (il < 3) {
                    qs_nxt = q5_ldcs_u4(&QSg[((int64_t) (blk * 8 + 2 * (il + 1) + hl) * R + r) * 32]);
                }
#pragma unroll 1
                for (int part = 0; part < 2; ++part) {
                    float d_s, m_raw;
                    q5_decode_dm_raw_rt(dm_f, ds, il, part, d_s, m_raw);
                    const int x_base = blk * 256 + il * 64 + part * 32 + hl * 16;
                    const float * xp = X + x_base;
                    float s_odd = 0.0f;
                    (void) s_odd;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t qw = q5_pick_u4(qs_cur, j);
                        const uint32_t hw = q5_pick_u4(h_cur, j);
                        const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                        const float w0 = fmaf(d_s, bytef<0>(q4, M23), -m_raw);
                        const float w1 = fmaf(d_s, bytef<1>(q4, M23), -m_raw);
                        const float w2 = fmaf(d_s, bytef<2>(q4, M23), -m_raw);
                        const float w3 = fmaf(d_s, bytef<3>(q4, M23), -m_raw);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float4 xv = __ldg((const float4 *) (xp + (int64_t) c * sx) + j);
                            if constexpr (NC == 1) {
                                float & sp = (j & 1) ? s_odd : acc_r[0];
                                sp = fmaf(xv.x, w0, sp);
                                sp = fmaf(xv.y, w1, sp);
                                sp = fmaf(xv.z, w2, sp);
                                sp = fmaf(xv.w, w3, sp);
                            } else {
                                acc_r[c] = fmaf(xv.x, w0, acc_r[c]);
                                acc_r[c] = fmaf(xv.y, w1, acc_r[c]);
                                acc_r[c] = fmaf(xv.z, w2, acc_r[c]);
                                acc_r[c] = fmaf(xv.w, w3, acc_r[c]);
                            }
                        }
                    }
                    if constexpr (NC == 1) { acc_r[0] += s_odd; }
                    if (part == 0) {
                        qs_cur.x >>= 4; qs_cur.y >>= 4; qs_cur.z >>= 4; qs_cur.w >>= 4;
                    }
                    h_cur.x >>= 1; h_cur.y >>= 1; h_cur.z >>= 1; h_cur.w >>= 1;
                }
                qs_cur = qs_nxt;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (blk_half == 0) { sacc[s][c][r][lane]  = acc_r[c]; }
                else               { sacc[s][c][r][lane] += acc_r[c]; }
            }
        }
        // Keeps warps aligned on the same 16 KB X half in RO cache, and guards final warp-0 reduce.
        __syncthreads();
    }

    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = sacc[0][c][r][lane];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
        }
    }
}

// Two-launch in-place Q5_K permutation (all block_q5_K fields are 16 B aligned when src%16==0 && nb1==1408).
template <int NT>
static __global__ __launch_bounds__(NT) void k_rp_stage_q5(
        const char * __restrict__ buf, const int64_t n16, char * __restrict__ scratch) {
    for (int64_t i = (int64_t) blockIdx.x * NT + threadIdx.x; i < n16; i += (int64_t) gridDim.x * NT) {
        ((uint4 *) scratch)[i] = ((const uint4 *) buf)[i];
    }
}

template <int R, int NT>
static __global__ __launch_bounds__(NT) void k_rp_scatter_q5(
        char * __restrict__ buf, const char * __restrict__ scratch, const int M) {
    constexpr int GRP = 32 * R;
    const int g = blockIdx.x;
    const char * sc = scratch + (int64_t) g * (GRP * Q5_ROW_BYTES);
    for (int idx = threadIdx.x; idx < GRP * Q5_NBLK * 11; idx += NT) {
        const int lane = idx & 31;
        const int q    = idx >> 5;           // warp-uniform within each 32-thread lane group
        const int r    = q & (R - 1);
        const int q2   = q / R;
        const int blk  = q2 / 11;
        const int t    = q2 - blk * 11;
        const int mloc = lane * R + r;
        const char * sp = sc + (int64_t) mloc * Q5_ROW_BYTES + blk * 176;
        uint4 v;
        int64_t doff;
        if (t < 8) {
            v    = *(const uint4 *) (sp + 48 + 16 * t);
            doff = ((((int64_t) g * (Q5_NBLK * 8) + blk * 8 + t) * R + r) * 32 + lane) * 16;
        } else if (t < 10) {
            const int hl = t - 8;
            v    = *(const uint4 *) (sp + 16 + 16 * hl);
            doff = (int64_t) M * 1024 + ((((int64_t) g * (Q5_NBLK * 2) + blk * 2 + hl) * R + r) * 32 + lane) * 16;
        } else {
            v    = *(const uint4 *) sp;
            doff = (int64_t) M * 1280 + ((((int64_t) g * Q5_NBLK + blk) * R + r) * 32 + lane) * 16;
        }
        *(uint4 *) (buf + doff) = v;
    }
}

template <int R>
static bool rp_permute_one_q5(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    const int M = (int) src0->ne[1];
    const size_t bytes = (size_t) src0->nb[1] * M;
    cudaStream_t stream = ctx.stream();
    char * scratch = nullptr;
    if (cudaMalloc((void **) &scratch, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        rp32_log("q5-scratch-fail data=%p bytes=%lld\n", src0->data, (long long) bytes);
        return false;
    }
    const int G = M / (32 * R);
    const int64_t n16 = (int64_t) (bytes / 16);
    k_rp_stage_q5<256><<<256, 256, 0, stream>>>((const char *) src0->data, n16, scratch);
    CUDA_CHECK(cudaGetLastError());
    k_rp_scatter_q5<R, 256><<<(unsigned) G, 256, 0, stream>>>((char *) src0->data, (const char *) scratch, M);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(scratch));   // device sync: transient scratch returned before inference
    rp_kind.emplace(src0->data, 3);
    rp32_log("q5perm data=%p M=%lld\n", src0->data, (long long) M);
    return true;
}

// Wave 7: compile-time unrolled, hoisted-LDG Q5_K FP32 plane reader (reuses QS/QH/DS rp_kind==3).
template <int IL, int PART, bool NEED_M>
static __device__ __forceinline__ void q5_decode_sc_m_ct(const uint4 & ds, float & d_s, float & m_s) {
    const float2 dm_f = __half22float2(*(const half2 *) &ds.x);
    constexpr uint32_t sh = (uint32_t) (16 * (IL & 1) + 8 * PART);
    const uint32_t s0 = ds.y >> sh;
    uint32_t sc_b;
    if constexpr (IL < 2) {
        sc_b = s0 & 0x3Fu;
    } else {
        sc_b = ((ds.w >> sh) & 0x0Fu) | ((s0 & 0xC0u) >> 2);
    }
    d_s = dm_f.x * __fsub_rn(__uint_as_float(0x4B000000u | sc_b), M23);
    if constexpr (NEED_M) {
        const uint32_t s1 = ds.z >> sh;
        uint32_t m_b;
        if constexpr (IL < 2) {
            m_b = s1 & 0x3Fu;
        } else {
            m_b = (((ds.w >> sh) >> 4) & 0x0Fu) | ((s1 & 0xC0u) >> 2);
        }
        const float m_raw = dm_f.y * __fsub_rn(__uint_as_float(0x4B000000u | m_b), M23);
        m_s = fmaf(-16.0f, d_s, m_raw);
    }
}

template <int R, int NS, int NBLK_, int K, int NC, int KC, bool HOIST_ALL>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane_f32_u(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C    = KC / 32;
    constexpr int SB_C     = KC / 256;
    constexpr int HL_ITERS = (NS > SB_C) ? 1 : 2;
    constexpr float B16    = M23 + 16.0f;
    static_assert(K == NBLK_ * 256 && K == 2048 && NBLK_ == 8, "assumes K=2048");
    static_assert(KC == 1024 || KC == 2048, "KC=1024 or 2048");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    const int sub  = lane & 7, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    for (int k0 = 0; k0 < K; k0 += KC) {
        for (int idx = s; idx < NC * (KC / 128); idx += NS) {
            const int c       = idx / (KC / 128);
            const int q       = idx - c * (KC / 128);
            const int qb_base = q * 32;
            const float4 xv   = ((const float4 *) (X + (int64_t) c * sx + k0))[qb_base + lane];
            ((float4 *) sh.xs[c])[qb_base + lane] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            if (sub == 0) xsum[c][q * 4 + grp] = sum_x;
        }
        __syncthreads();

        const int blk_base = k0 >> 8;
        const int blk_loc  = (HL_ITERS == 1) ? (s >> 1) : s;
        const int blk      = blk_base + blk_loc;

        uint4 ds_r[R];
#pragma unroll
        for (int r = 0; r < R; ++r) ds_r[r] = __ldg(&DSg[((int64_t) blk * R + r) * 32]);

#pragma unroll
        for (int hli = 0; hli < HL_ITERS; ++hli) {
            const int hl = (HL_ITERS == 1) ? (s & 1) : hli;
            uint4 h_all[R];
#pragma unroll
            for (int r = 0; r < R; ++r) h_all[r] = __ldg(&QHg[((int64_t) (blk * 2 + hl) * R + r) * 32]);

            uint4 qs_all[HOIST_ALL ? 4 : 2][R];
            if constexpr (HOIST_ALL) {
#pragma unroll
                for (int il = 0; il < 4; ++il)
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        qs_all[il][r] = __ldg(&QSg[((int64_t) (blk * 8 + 2 * il + hl) * R + r) * 32]);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r)
                    qs_all[0][r] = __ldg(&QSg[((int64_t) (blk * 8 + hl) * R + r) * 32]);
            }

            auto do_il = [&](auto il_c) {
                constexpr int IL = decltype(il_c)::value;
                uint4 qs_cur[R];
                if constexpr (HOIST_ALL) {
#pragma unroll
                    for (int r = 0; r < R; ++r) qs_cur[r] = qs_all[IL][r];
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) qs_cur[r] = qs_all[IL & 1][r];
                    if constexpr (IL < 3) {
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            qs_all[(IL + 1) & 1][r] = __ldg(&QSg[((int64_t) (blk * 8 + 2 * (IL + 1) + hl) * R + r) * 32]);
                    }
                }
                auto do_part = [&](auto pt_c) {
                    constexpr int PART = decltype(pt_c)::value;
                    constexpr int HBIT = 2 * IL + PART;
                    const int qb_loc = blk_loc * 8 + 2 * IL + PART;
                    const int x_base = blk_loc * 256 + IL * 64 + PART * 32 + hl * 16;
                    float s0[R][NC];
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int c = 0; c < NC; ++c) s0[r][c] = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float qf[R][4];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t qraw = (j == 0) ? qs_cur[r].x : (j == 1) ? qs_cur[r].y : (j == 2) ? qs_cur[r].z : qs_cur[r].w;
                            const uint32_t hraw = (j == 0) ? h_all[r].x  : (j == 1) ? h_all[r].y  : (j == 2) ? h_all[r].z  : h_all[r].w;
                            const uint32_t qw   = PART ? (qraw >> 4) : qraw;
                            const uint32_t hw   = (hraw >> HBIT);
                            const uint32_t q4   = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                            qf[r][0] = bytef<0>(q4, B16);
                            qf[r][1] = bytef<1>(q4, B16);
                            qf[r][2] = bytef<2>(q4, B16);
                            qf[r][3] = bytef<3>(q4, B16);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float4 xv = *(const float4 *) (sh.xs[c] + x_base + 4 * j);
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                s0[r][c] = fmaf(xv.x, qf[r][0], s0[r][c]);
                                s0[r][c] = fmaf(xv.y, qf[r][1], s0[r][c]);
                                s0[r][c] = fmaf(xv.z, qf[r][2], s0[r][c]);
                                s0[r][c] = fmaf(xv.w, qf[r][3], s0[r][c]);
                            }
                        }
                    }
                    const bool need_m = (hl == 0);
                    float d_s[R], m_s[R];
                    if (need_m) {
#pragma unroll
                        for (int r = 0; r < R; ++r) q5_decode_sc_m_ct<IL, PART, true>(ds_r[r], d_s[r], m_s[r]);
                    } else {
#pragma unroll
                        for (int r = 0; r < R; ++r) q5_decode_sc_m_ct<IL, PART, false>(ds_r[r], d_s[r], m_s[r]);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][c] = fmaf(d_s[r], s0[r][c], acc[r][c]);
                        if (need_m) {
                            const float xs_c = xsum[c][qb_loc];
#pragma unroll
                            for (int r = 0; r < R; ++r) acc[r][c] = fmaf(-m_s[r], xs_c, acc[r][c]);
                        }
                    }
                };
                do_part(std::integral_constant<int, 0>());
                do_part(std::integral_constant<int, 1>());
            };
            do_il(std::integral_constant<int, 0>());
            do_il(std::integral_constant<int, 1>());
            do_il(std::integral_constant<int, 2>());
            do_il(std::integral_constant<int, 3>());
        }
        __syncthreads();
    }

    if constexpr (NS > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) sh.sacc[s][c][r][lane] = acc[r][c];
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float z = acc[r][c];
#pragma unroll
                for (int j = 1; j < NS; ++j) z += sh.sacc[j][c][r][lane];
                Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
            }
        }
    }
}

// Wave 9: Q5_K [2048, 12288] high-MLP FP32-smem readers (GGML_CUDA_Q5_RP=10|11).
// Reuses exact Wave 4/5 in-place QS/QH/DS planes (rp_kind==3) and prefill converter.
// Both keep xs + xsum in __shared__ (16,896 B @ NC=4, KC=1024), bytef + FFMA.FTZ,
// 0 XMAD16, 0 I2F, 0 STACK, and #pragma unroll 1 on k0/part to keep I-cache compact.
template <int R, int NC, int KC>
static __device__ __forceinline__ void q5_f32_pf_il(
        const uint4 (&ds_r)[R],
        uint4 (&h_cur)[R],
        uint4 (&qs_v)[R],
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk_loc,
        const int hl,
        const int il,
        const bool need_m,
        float (&acc)[R][NC]) {
    constexpr float B16 = M23 + 16.0f;
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const int qb_loc = blk_loc * 8 + 2 * il + part;
        float s0[R][NC];
        float s1[NC == 1 ? R : 1];
        (void) s1;
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) { s0[r][c] = 0.0f; }
            if constexpr (NC == 1) { s1[r] = 0.0f; }
        }
        const int x_base = blk_loc * 256 + il * 64 + part * 32 + hl * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qf[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t qw = q5_pick_u4(qs_v[r], j);
                const uint32_t hw = q5_pick_u4(h_cur[r], j);
                const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                qf[r][0] = bytef<0>(q4, B16);
                qf[r][1] = bytef<1>(q4, B16);
                qf[r][2] = bytef<2>(q4, B16);
                qf[r][3] = bytef<3>(q4, B16);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if constexpr (NC == 1) {
                        float & sp = (j & 1) ? s1[r] : s0[r][0];
                        sp = fmaf(xv.x, qf[r][0], sp);
                        sp = fmaf(xv.y, qf[r][1], sp);
                        sp = fmaf(xv.z, qf[r][2], sp);
                        sp = fmaf(xv.w, qf[r][3], sp);
                    } else {
                        float & sp = s0[r][c];
                        sp = fmaf(xv.x, qf[r][0], sp);
                        sp = fmaf(xv.y, qf[r][1], sp);
                        sp = fmaf(xv.z, qf[r][2], sp);
                        sp = fmaf(xv.w, qf[r][3], sp);
                    }
                }
            }
        }
        float d_s[R] = {}, m_s[R] = {};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q5_decode_sc_m_part_rt(ds_r[r], il, part, need_m, d_s[r], m_s[r]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float dot;
                if constexpr (NC == 1) {
                    dot = s0[r][0] + s1[r];
                } else {
                    dot = s0[r][c];
                }
                acc[r][c] = fmaf(d_s[r], dot, acc[r][c]);
            }
            if (need_m) {
                const float xs_c = xsum[c][qb_loc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][c] = fmaf(-m_s[r], xs_c, acc[r][c]);
                }
            }
        }
        if (part == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                qs_v[r].x >>= 4; qs_v[r].y >>= 4; qs_v[r].z >>= 4; qs_v[r].w >>= 4;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            h_cur[r].x >>= 1; h_cur[r].y >>= 1; h_cur[r].z >>= 1; h_cur[r].w >>= 1;
        }
    }
}

// Mode 10: R=2, KC=1024, pre-barrier DS+QH+QS[0] preload (6 x LDG.E.128) + 2-deep ping-pong
// ring (qs_a/qs_b, il += 2) keeping 4 QS uint4s overlapping (8 uint4s in flight at il=0)
// without MOV/SEL stalls, without runtime array indexing, and without blowing I-cache.
template <int R, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS, (NS == 8 ? 3 : 5))
static __global__ void k_rp_q5_plane_f32_pf(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C    = KC / 32;
    constexpr int SB_C     = KC / 256;
    constexpr int HL_ITERS = (NS > SB_C) ? 1 : 2;
    static_assert(R == 2 && K == NBLK_ * 256 && K == 2048 && NBLK_ == 8,
        "k_rp_q5_plane_f32_pf assumes R=2 K=2048 (NBLK=8)");
    static_assert(KC == 1024 && (NS == 4 || NS == 8), "k_rp_q5_plane_f32_pf assumes KC=1024, NS=4|8");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x;
    const int sub  = lane & 7, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    const int blk_loc = (HL_ITERS == 1) ? (s >> 1) : s;
    const int hl0     = (HL_ITERS == 1) ? (s & 1) : 0;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int blk = (k0 >> 8) + blk_loc;
        const uint4 * QSb0 = QSg + (int64_t) (blk * 8 + hl0) * R * 32;

        // Issue DS + QH + QS[il=0] for both rows (6 x LDG.E.128 = 3 KB/warp) ahead of
        // L2-resident X staging and barrier to hide DRAM latency behind staging + SHFL.
        uint4 ds_r[R], h_cur[R], qs_a[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            ds_r[r]  = __ldg(&DSg[((int64_t) blk * R + r) * 32]);
            h_cur[r] = __ldg(&QHg[((int64_t) (blk * 2 + hl0) * R + r) * 32]);
            qs_a[r]  = __ldg(&QSb0[r * 32]);
        }

        // Coalesced float4 staging of X[0..NC-1, k0..k0+KC-1] + 8-lane sub-block xsum reduction.
        for (int idx = s; idx < NC * (KC / 128); idx += NS) {
            const int c       = idx / (KC / 128);
            const int q       = idx - c * (KC / 128);
            const int qb_base = q * 32;
            const float4 xv   = ((const float4 *) (X + (int64_t) c * sx + k0))[qb_base + lane];
            ((float4 *) sh.xs[c])[qb_base + lane] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0) {
                xsum[c][q * 4 + grp] = sum_x;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int hli = 0; hli < HL_ITERS; ++hli) {
            const int hl = (HL_ITERS == 1) ? hl0 : hli;
            const bool need_m = (hl == 0);
            const uint4 * QSb = QSg + (int64_t) (blk * 8 + hl) * R * 32;
            if (hli > 0) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    h_cur[r] = __ldg(&QHg[((int64_t) (blk * 2 + hl) * R + r) * 32]);
                    qs_a[r]  = __ldg(&QSb[r * 32]);
                }
            }
            uint4 qs_b[R];
#pragma unroll 1
            for (int il = 0; il < 4; il += 2) {
                const uint4 * QSp1 = QSb + (il + 1) * (2 * R * 32);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    qs_b[r] = __ldg(&QSp1[r * 32]);
                }
                q5_f32_pf_il<R, NC, KC>(ds_r, h_cur, qs_a, sh.xs, xsum, blk_loc, hl, il, need_m, acc);
                if (il + 2 < 4) {
                    const uint4 * QSp2 = QSb + (il + 2) * (2 * R * 32);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        qs_a[r] = __ldg(&QSp2[r * 32]);
                    }
                }
                q5_f32_pf_il<R, NC, KC>(ds_r, h_cur, qs_b, sh.xs, xsum, blk_loc, hl, il + 1, need_m, acc);
            }
        }
        // Guards next chunk's xs/xsum overwrite and final sh.xs -> sh.sacc union alias.
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
        }
    }
}

template <int IL, int NC, int KC>
static __device__ __forceinline__ void q5_f32_r1_il(
        const uint4 & ds,
        uint4 & h_cur,
        uint4 & qs_v,
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk_loc,
        const int hl,
        const bool need_m,
        float (&acc)[NC]) {
    constexpr float B16 = M23 + 16.0f;
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const int qb_loc = blk_loc * 8 + 2 * IL + part;
        float s0[NC];
        float s1 = 0.0f;
        (void) s1;
#pragma unroll
        for (int c = 0; c < NC; ++c) { s0[c] = 0.0f; }
        const int x_base = blk_loc * 256 + IL * 64 + part * 32 + hl * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw = q5_pick_u4(qs_v, j);
            const uint32_t hw = q5_pick_u4(h_cur, j);
            const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
            const float q0 = bytef<0>(q4, B16);
            const float q1 = bytef<1>(q4, B16);
            const float q2 = bytef<2>(q4, B16);
            const float q3 = bytef<3>(q4, B16);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
                if constexpr (NC == 1) {
                    float & sp = (j & 1) ? s1 : s0[0];
                    sp = fmaf(xv.x, q0, sp);
                    sp = fmaf(xv.y, q1, sp);
                    sp = fmaf(xv.z, q2, sp);
                    sp = fmaf(xv.w, q3, sp);
                } else {
                    float & sp = s0[c];
                    sp = fmaf(xv.x, q0, sp);
                    sp = fmaf(xv.y, q1, sp);
                    sp = fmaf(xv.z, q2, sp);
                    sp = fmaf(xv.w, q3, sp);
                }
            }
        }
        float d_s = 0.0f, m_s = 0.0f;
        q5_decode_sc_m_part_rt(ds, IL, part, need_m, d_s, m_s);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float dot;
            if constexpr (NC == 1) {
                dot = s0[0] + s1;
            } else {
                dot = s0[c];
            }
            acc[c] = fmaf(d_s, dot, acc[c]);
            if (need_m) {
                acc[c] = fmaf(-m_s, xsum[c][qb_loc], acc[c]);
            }
        }
        if (part == 0) {
            qs_v.x >>= 4; qs_v.y >>= 4; qs_v.z >>= 4; qs_v.w >>= 4;
        }
        h_cur.x >>= 1; h_cur.y >>= 1; h_cur.z >>= 1; h_cur.w >>= 1;
    }
}

// Mode 11: R=1 CTA view over existing R=2 on-disk QS/QH/DS planes (zero layout/converter change).
// Launched with grid = (R_STR, M/(32*R_STR), 1) = (2, 192, 1) where r=blockIdx.x, g=blockIdx.y so
// (g, r=0) and (g, r=1) execute concurrently for GDDR5 row-buffer + L2/Y cache-line locality.
// Hoists DS + QH + all 4 il QS loads (6 x LDG.E.128 = 3 KB/warp) ahead of X staging + barrier;
// __launch_bounds__(256, 4) targets REG<=64 -> 4 CTAs/SM = 32 warps/SM, 4.0 exact full waves.
template <int R_STR, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS, 4)
static __global__ void k_rp_q5_plane_f32_r1(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C = KC / 32;
    constexpr int SB_C  = KC / 256;
    static_assert(R_STR == 2 && NS == 8 && NBLK_ == 8 && K == 2048 && KC == 1024,
        "k_rp_q5_plane_f32_r1 assumes R_STR=2 NS=8 K=2048 KC=1024");
    static_assert(NS == 2 * SB_C, "NS=8 maps each warp to one (blk_loc, hl) pair per chunk");
    static_assert(sizeof(float) * NS * NC * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5;
    const int r    = blockIdx.x, g = blockIdx.y;
    const int sub  = lane & 7, grp = lane >> 3;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    const uint4 * QSg = QS + ((int64_t) g * (NBLK_ * 8 * R_STR) + r) * 32 + lane;
    const uint4 * QHg = QH + ((int64_t) g * (NBLK_ * 2 * R_STR) + r) * 32 + lane;
    const uint4 * DSg = DS + ((int64_t) g * (NBLK_ * R_STR) + r) * 32 + lane;

    const int blk_loc = s >> 1;
    const int hl      = s & 1;
    const bool need_m = (hl == 0);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int blk = (k0 >> 8) + blk_loc;
        const uint4 * QSp = QSg + (int64_t) (blk * 8 + hl) * R_STR * 32;

        // Hoist ALL 6 uint4 loads for this chunk (DS + QH + all 4 il QS = 3 KB/warp) ahead of
        // L2-resident X staging and barrier so DRAM latency overlaps staging + SHFL + compute.
        const uint4 ds = __ldg(&DSg[(int64_t) blk * R_STR * 32]);
        uint4 h_cur    = __ldg(&QHg[(int64_t) (blk * 2 + hl) * R_STR * 32]);
        uint4 qs0      = __ldg(&QSp[0 * (2 * R_STR * 32)]);
        uint4 qs1      = __ldg(&QSp[1 * (2 * R_STR * 32)]);
        uint4 qs2      = __ldg(&QSp[2 * (2 * R_STR * 32)]);
        uint4 qs3      = __ldg(&QSp[3 * (2 * R_STR * 32)]);

        // Coalesced float4 staging of X[0..NC-1, k0..k0+KC-1] + 8-lane sub-block xsum reduction.
        for (int idx = s; idx < NC * (KC / 128); idx += NS) {
            const int c       = idx / (KC / 128);
            const int q       = idx - c * (KC / 128);
            const int qb_base = q * 32;
            const float4 xv   = ((const float4 *) (X + (int64_t) c * sx + k0))[qb_base + lane];
            ((float4 *) sh.xs[c])[qb_base + lane] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0) {
                xsum[c][q * 4 + grp] = sum_x;
            }
        }
        __syncthreads();

        q5_f32_r1_il<0, NC, KC>(ds, h_cur, qs0, sh.xs, xsum, blk_loc, hl, need_m, acc);
        q5_f32_r1_il<1, NC, KC>(ds, h_cur, qs1, sh.xs, xsum, blk_loc, hl, need_m, acc);
        q5_f32_r1_il<2, NC, KC>(ds, h_cur, qs2, sh.xs, xsum, blk_loc, hl, need_m, acc);
        q5_f32_r1_il<3, NC, KC>(ds, h_cur, qs3, sh.xs, xsum, blk_loc, hl, need_m, acc);

        // Guards next chunk's xs/xsum overwrite and final sh.xs -> sh.sacc union alias.
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        sh.sacc[s][c][lane] = acc[c];
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float z = acc[c];
#pragma unroll
        for (int j = 1; j < NS; ++j) {
            z += sh.sacc[j][c][lane];
        }
        Y[(int64_t) c * sy + (int64_t) g * (32 * R_STR) + lane * R_STR + r] = z;
    }
}

// Wave 10: Q5_K [2048, 12288] exact-wave, 0-XMAD, REG<=64 FP32-smem readers (GGML_CUDA_Q5_RP=12|13).
// Reuses exact Wave 4/5 in-place QS/QH/DS planes (rp_kind==3, zero converter change, zero extra VRAM).
// Common fixes vs Q5_RP=3 (REG=79, 2.67 waves, XMAD=79, no prefetch) and Q5_RP=10/11 (tot=1206-1290,
// XMAD=80, 6 pre-barrier loads thrashing 24 KiB/SMM RO/Tex cache, and 2x X L2 traffic in =11):
//   - Fixed unrolled 1x float4/thread/col X staging with precomputed sx4 -> drops XMAD 79 -> 2.
//   - Sequential r=0..1 inside the R=2 CTA shares staged xs/xsum across both rows (6 MB/matrix X,
//     grid=192 CTAs) while hitting REG<=64, STACK:0, 0 spills @ NC=4.
//   - No RO-cache X inner-loop reads and no ld.global.cs; pure bytef() + fmaf (exact Q5_RP=3 math).
template <int NC, int KC>
static __device__ __forceinline__ void q5_f32_row_il_step(
        const uint4 & ds,
        uint4 & h_cur,
        uint4 qs_v,
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk_loc,
        const int hl,
        const int il,
        const bool need_m,
        float (&acc)[NC]) {
    constexpr float B16 = M23 + 16.0f;
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const int qb_loc = blk_loc * 8 + 2 * il + part;
        float s0[NC];
        float s1 = 0.0f;
        (void) s1;
#pragma unroll
        for (int c = 0; c < NC; ++c) { s0[c] = 0.0f; }
        const int x_base = blk_loc * 256 + il * 64 + part * 32 + hl * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw = q5_pick_u4(qs_v, j);
            const uint32_t hw = q5_pick_u4(h_cur, j);
            const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
            const float q0 = bytef<0>(q4, B16);
            const float q1 = bytef<1>(q4, B16);
            const float q2 = bytef<2>(q4, B16);
            const float q3 = bytef<3>(q4, B16);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
                if constexpr (NC == 1) {
                    float & sp = (j & 1) ? s1 : s0[0];
                    sp = fmaf(xv.x, q0, sp);
                    sp = fmaf(xv.y, q1, sp);
                    sp = fmaf(xv.z, q2, sp);
                    sp = fmaf(xv.w, q3, sp);
                } else {
                    float & sp = s0[c];
                    sp = fmaf(xv.x, q0, sp);
                    sp = fmaf(xv.y, q1, sp);
                    sp = fmaf(xv.z, q2, sp);
                    sp = fmaf(xv.w, q3, sp);
                }
            }
        }
        float d_s = 0.0f, m_s = 0.0f;
        q5_decode_sc_m_part_rt(ds, il, part, need_m, d_s, m_s);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float dot = (NC == 1) ? (s0[0] + s1) : s0[c];
            acc[c] = fmaf(d_s, dot, acc[c]);
            if (need_m) {
                acc[c] = fmaf(-m_s, xsum[c][qb_loc], acc[c]);
            }
        }
        if (part == 0) {
            qs_v.x >>= 4; qs_v.y >>= 4; qs_v.z >>= 4; qs_v.w >>= 4;
        }
        h_cur.x >>= 1; h_cur.y >>= 1; h_cur.z >>= 1; h_cur.w >>= 1;
    }
}

// Mode 12: R=2, NS=8, KC=1024, grid=192, 2-deep QS ping-pong + cross-row DS/QH/QS[0] prefetch.
// SHARED=16,896 B @ NC=4 (<= 33,792 B @ NC=8), REG=64, STACK=0 -> 4 CTAs/SM = 2.00 exact waves.
template <int R, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS, (NC <= 4 ? 4 : 2))
static __global__ void k_rp_q5_plane_f32_pp(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C = KC / 32;
    constexpr int SB_C  = KC / 256;
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048 && KC == 1024,
        "k_rp_q5_plane_f32_pp assumes R=2 NS=8 K=2048 KC=1024");
    static_assert(KC / 4 == 32 * NS && NS == 2 * SB_C, "1 float4/thread/col and 1 (blk,hl)/warp");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");
    static_assert(sizeof(float) * NC * (KC + NQB_C) <= 49152, "smem must fit 48 KiB limit");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5, g = blockIdx.x;
    const int sub = lane & 7, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * QSg = QS + (uint32_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (uint32_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (uint32_t) g * (NBLK_ * R * 32) + lane;
    const float4 * Xp0 = (const float4 *) X + tid;
    const int64_t sx4 = sx >> 2;

    const int blk_loc = s >> 1;
    const int hl      = s & 1;
    const bool need_m = (hl == 0);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const float4 * Xp = Xp0 + (k0 >> 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 xv = *Xp;
            ((float4 *) sh.xs[c])[tid] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0) { xsum[c][s * 4 + grp] = sum_x; }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk = (k0 >> 8) + blk_loc;
        const uint4 * DSb = DSg + (blk * R) * 32;
        const uint4 * QHb = QHg + ((blk * 2 + hl) * R) * 32;
        const uint4 * QSb = QSg + ((blk * 8 + hl) * R) * 32;

        uint4 ds_c = DSb[0];
        uint4 h_c  = QHb[0];
        uint4 qs_c = QSb[0];
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            uint4 ds_n = {0, 0, 0, 0}, h_n = {0, 0, 0, 0}, qs_n = {0, 0, 0, 0};
            const uint4 * QSr = QSb + r * 32;
#pragma unroll 1
            for (int il = 0; il < 4; ++il) {
                if (il + 1 < 4) {
                    qs_n = QSr[(il + 1) * (2 * R * 32)];
                } else if (r + 1 < R) {
                    ds_n = DSb[(r + 1) * 32];
                    h_n  = QHb[(r + 1) * 32];
                    qs_n = QSb[(r + 1) * 32];
                }
                q5_f32_row_il_step<NC, KC>(ds_c, h_c, qs_c, sh.xs, xsum, blk_loc, hl, il, need_m, acc[r]);
                qs_c = qs_n;
            }
            if (r + 1 < R) {
                ds_c = ds_n;
                h_c  = h_n;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
        }
    }
}

// Mode 13: R=2, NS=4, KC=512, grid=192, DS+QH+all-4-il QS hoisted per row (post-barrier).
// SHARED=8,448 B @ NC=4 (<= 16,896 B @ NC=8), REG=64, STACK=0 -> 8 CTAs/SM = 1.00 exact wave.
template <int R, int NS, int NBLK_, int K, int NC, int KC = 512>
__launch_bounds__(32 * NS, (NC <= 4 ? 8 : (NC <= 6 ? 5 : 4)))
static __global__ void k_rp_q5_plane_f32_all4(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C = KC / 32;
    constexpr int SB_C  = KC / 256;
    static_assert(R == 2 && NS == 4 && NBLK_ == 8 && K == 2048 && KC == 512,
        "k_rp_q5_plane_f32_all4 assumes R=2 NS=4 K=2048 KC=512");
    static_assert(KC / 4 == 32 * NS && NS == 2 * SB_C, "1 float4/thread/col and 1 (blk,hl)/warp");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");
    static_assert(sizeof(float) * NC * (KC + NQB_C) <= 49152, "smem must fit 48 KiB limit");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5, g = blockIdx.x;
    const int sub = lane & 7, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const uint4 * QSg = QS + (uint32_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (uint32_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (uint32_t) g * (NBLK_ * R * 32) + lane;
    const float4 * Xp0 = (const float4 *) X + tid;
    const int64_t sx4 = sx >> 2;

    const int blk_loc = s >> 1;
    const int hl      = s & 1;
    const bool need_m = (hl == 0);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const float4 * Xp = Xp0 + (k0 >> 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 xv = *Xp;
            ((float4 *) sh.xs[c])[tid] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0) { xsum[c][s * 4 + grp] = sum_x; }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk = (k0 >> 8) + blk_loc;
        const uint4 * DSb = DSg + (blk * R) * 32;
        const uint4 * QHb = QHg + ((blk * 2 + hl) * R) * 32;
        const uint4 * QSb = QSg + ((blk * 8 + hl) * R) * 32;

#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const uint4 * QSr = QSb + r * 32;
            const uint4 ds_c = DSb[r * 32];
            uint4 h_c        = QHb[r * 32];
            const uint4 q0   = QSr[0 * (2 * R * 32)];
            const uint4 q1   = QSr[1 * (2 * R * 32)];
            const uint4 q2   = QSr[2 * (2 * R * 32)];
            const uint4 q3   = QSr[3 * (2 * R * 32)];
            q5_f32_row_il_step<NC, KC>(ds_c, h_c, q0, sh.xs, xsum, blk_loc, hl, 0, need_m, acc[r]);
            q5_f32_row_il_step<NC, KC>(ds_c, h_c, q1, sh.xs, xsum, blk_loc, hl, 1, need_m, acc[r]);
            q5_f32_row_il_step<NC, KC>(ds_c, h_c, q2, sh.xs, xsum, blk_loc, hl, 2, need_m, acc[r]);
            q5_f32_row_il_step<NC, KC>(ds_c, h_c, q3, sh.xs, xsum, blk_loc, hl, 3, need_m, acc[r]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + lane * R + r] = z;
        }
    }
}

// Wave 10b: Q5_K [2048, 12288] strictly-parallel R=2/R_EFF=4 FP32-smem readers (GGML_CUDA_Q5_RP=14|15).
// Reuses exact Wave 4/5 in-place QS/QH/DS planes (rp_kind==3, zero converter change, zero extra VRAM).
// Unlike rejected Q5_RP=12/13 (which serialized r=0,1 and doubled LDS.U.128 to 786k), both 14 and 15
// keep all owned rows strictly parallel inside j=0..3 so every LDS.U.128 and xsum LDS.U.32 is shared.
// Exact bit-for-bit Q5_RP=3 arithmetic (bytef<k>(q4, B16) + fmaf + identical reduction order).
template <bool NEED_M>
static __device__ __forceinline__ void q5_decode_sc_m_part_t(
        const uint4 & ds, const int il, const int part, float & d_s, float & m_s) {
    const uint32_t sh = (uint32_t) (16 * (il & 1) + 8 * part);
    const uint32_t s0 = ds.y >> sh;
    uint32_t sc_b;
    if (il < 2) {
        sc_b = s0 & 0x3Fu;
    } else {
        const uint32_t s2 = ds.w >> sh;
        sc_b = (s2 & 0x0Fu) | ((s0 & 0xC0u) >> 2);
    }
    const half2 dm_h = *(const half2 *) &ds.x;
    if constexpr (NEED_M) {
        const float2 dm_f = __half22float2(dm_h);
        d_s = dm_f.x * __fsub_rn(__uint_as_float(0x4B000000u | sc_b), M23);
        const uint32_t s1 = ds.z >> sh;
        uint32_t m_b;
        if (il < 2) {
            m_b = s1 & 0x3Fu;
        } else {
            const uint32_t s2 = ds.w >> sh;
            m_b = ((s2 >> 4) & 0x0Fu) | ((s1 & 0xC0u) >> 2);
        }
        const float m_raw = dm_f.y * __fsub_rn(__uint_as_float(0x4B000000u | m_b), M23);
        m_s = fmaf(-16.0f, d_s, m_raw);
    } else {
        const float d_f = __low2float(dm_h);
        d_s = d_f * __fsub_rn(__uint_as_float(0x4B000000u | sc_b), M23);
        m_s = 0.0f;
    }
}

template <int R_EFF, int NC, int KC, bool NEED_M>
static __device__ __forceinline__ void q5_f32_par_il_step(
        const uint4 * __restrict__ DSg,
        const uint32_t ds_off_base,
        uint4 (&h_c)[R_EFF],
        uint4 (&qs_c)[R_EFF],
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk_loc,
        const int hl,
        const int il,
        float (&acc)[R_EFF][NC]) {
    constexpr float B16 = M23 + 16.0f;
    static_assert(R_EFF == 2 || R_EFF == 4, "q5_f32_par_il_step assumes R_EFF=2 or 4");
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const int qb_loc = blk_loc * 8 + 2 * il + part;
        float s0[R_EFF][NC];
        float s1[NC == 1 ? R_EFF : 1];
        (void) s1;
#pragma unroll
        for (int r = 0; r < R_EFF; ++r) {
#pragma unroll
            for (int c = 0; c < NC; ++c) { s0[r][c] = 0.0f; }
            if constexpr (NC == 1) { s1[r] = 0.0f; }
        }
        const int x_base = blk_loc * 256 + il * 64 + part * 32 + hl * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qf[R_EFF][4];
#pragma unroll
            for (int r = 0; r < R_EFF; ++r) {
                const uint32_t qw = q5_pick_u4(qs_c[r], j);
                const uint32_t hw = q5_pick_u4(h_c[r], j);
                const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                qf[r][0] = bytef<0>(q4, B16);
                qf[r][1] = bytef<1>(q4, B16);
                qf[r][2] = bytef<2>(q4, B16);
                qf[r][3] = bytef<3>(q4, B16);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
#pragma unroll
                for (int r = 0; r < R_EFF; ++r) {
                    if constexpr (NC == 1) {
                        float & sp = (j & 1) ? s1[r] : s0[r][0];
                        sp = fmaf(xv.x, qf[r][0], sp);
                        sp = fmaf(xv.y, qf[r][1], sp);
                        sp = fmaf(xv.z, qf[r][2], sp);
                        sp = fmaf(xv.w, qf[r][3], sp);
                    } else {
                        float & sp = s0[r][c];
                        sp = fmaf(xv.x, qf[r][0], sp);
                        sp = fmaf(xv.y, qf[r][1], sp);
                        sp = fmaf(xv.z, qf[r][2], sp);
                        sp = fmaf(xv.w, qf[r][3], sp);
                    }
                }
            }
        }
        // Load DS via RO cache after j=0..3 so DS occupies 0 live regs across FFMA/LDS
        // (lets 2-deep QS ping-pong fit REG<=64 for R_EFF=2 and REG<=128 with headroom for R_EFF=4).
        float d_s[R_EFF], m_s[R_EFF];
#pragma unroll
        for (int r = 0; r < R_EFF; ++r) {
            const uint32_t ds_off = ds_off_base + (uint32_t) (r >> 1) * 512u + (uint32_t) (r & 1) * 32u;
            const uint4 ds = __ldg(DSg + ds_off);
            q5_decode_sc_m_part_t<NEED_M>(ds, il, part, d_s[r], m_s[r]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < R_EFF; ++r) {
                float dot;
                if constexpr (NC == 1) {
                    dot = s0[r][0] + s1[r];
                } else {
                    dot = s0[r][c];
                }
                acc[r][c] = fmaf(d_s[r], dot, acc[r][c]);
            }
            if constexpr (NEED_M) {
                const float xs_c = xsum[c][qb_loc];
#pragma unroll
                for (int r = 0; r < R_EFF; ++r) {
                    acc[r][c] = fmaf(-m_s[r], xs_c, acc[r][c]);
                }
            }
        }
        if (part == 0) {
#pragma unroll
            for (int r = 0; r < R_EFF; ++r) {
                qs_c[r].x >>= 4; qs_c[r].y >>= 4; qs_c[r].z >>= 4; qs_c[r].w >>= 4;
            }
        }
#pragma unroll
        for (int r = 0; r < R_EFF; ++r) {
            h_c[r].x >>= 1; h_c[r].y >>= 1; h_c[r].z >>= 1; h_c[r].w >>= 1;
        }
    }
}

template <int R_EFF, int NS, int NBLK_, int K, int NC, int KC, bool NEED_M>
static __device__ __forceinline__ void q5_f32_par_blk(
        const uint4 * __restrict__ QS,
        const uint4 * __restrict__ QH,
        const uint4 * __restrict__ DS,
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const uint32_t g0,
        const uint32_t lane,
        const int blk,
        const int blk_loc,
        const int hl,
        float (&acc)[R_EFF][NC]) {
    constexpr uint32_t R_STR = 2u;
    const uint32_t ds_off_base = g0 * (NBLK_ * R_STR * 32u) + (uint32_t) blk * (R_STR * 32u) + lane;
    const uint4 * QHb0 = QH + g0 * (NBLK_ * 2u * R_STR * 32u) + (uint32_t) (blk * 2 + hl) * (R_STR * 32u) + lane;
    const uint4 * QSb0 = QS + g0 * (NBLK_ * 8u * R_STR * 32u) + (uint32_t) (blk * 8 + hl) * (R_STR * 32u) + lane;

    uint4 h_c[R_EFF], qs_c[R_EFF];
#pragma unroll
    for (int r = 0; r < R_EFF; ++r) {
        h_c[r]  = __ldg(QHb0 + (uint32_t) (r >> 1) * 1024u + (uint32_t) (r & 1) * 32u);
        qs_c[r] = QSb0[(uint32_t) (r >> 1) * 4096u + (uint32_t) (r & 1) * 32u];
    }
#pragma unroll 1
    for (int il = 0; il < 4; ++il) {
        uint4 qs_n[R_EFF];
        if (il + 1 < 4) {
            QSb0 += 128u; // 2 * R_STR * 32 uint4 = +0x800 B constant stride
#pragma unroll
            for (int r = 0; r < R_EFF; ++r) {
                qs_n[r] = QSb0[(uint32_t) (r >> 1) * 4096u + (uint32_t) (r & 1) * 32u];
            }
        }
        q5_f32_par_il_step<R_EFF, NC, KC, NEED_M>(DS, ds_off_base, h_c, qs_c, xs, xsum, blk_loc, hl, il, acc);
        if (il + 1 < 4) {
#pragma unroll
            for (int r = 0; r < R_EFF; ++r) {
                qs_c[r] = qs_n[r];
            }
        }
    }
}

// Mode 14: R_EFF=2 (strictly parallel r=0,1), NS=8, KC=1024, grid=192, SHARED=16,896 B @ NC=4.
// Targets REG<=64, STACK:0 -> 4 CTAs/SM = 32 warps/SM = 2.00 exact full waves on 24-SM GM200.
template <int R, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS, (NC <= 4 ? 4 : 2))
static __global__ void k_rp_q5_plane_f32_par(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C = KC / 32;
    constexpr int SB_C  = KC / 256;
    static_assert(R == 2 && NS == 8 && NBLK_ == 8 && K == 2048 && KC == 1024,
        "k_rp_q5_plane_f32_par assumes R=2 NS=8 K=2048 KC=1024");
    static_assert(KC / 4 == 32 * NS && NS == 2 * SB_C, "1 float4/thread/col and 1 (blk,hl)/warp");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");
    static_assert(sizeof(float) * NC * (KC + NQB_C) <= 49152, "smem must fit 48 KiB limit");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, s = tid >> 5, g = blockIdx.x;
    const uint32_t sub = lane & 7u, grp = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const int64_t sx4 = sx >> 2;
    const int blk_loc = (int) (s >> 1);
    const int hl      = (int) (s & 1u);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const float4 * Xp = (const float4 *) X + (uint32_t) (k0 >> 2) + tid;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 xv = *Xp;
            ((float4 *) sh.xs[c])[tid] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0u) { xsum[c][s * 4u + grp] = sum_x; }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk = (k0 >> 8) + blk_loc;
        if (hl == 0) {
            q5_f32_par_blk<R, NS, NBLK_, K, NC, KC, true>(QS, QH, DS, sh.xs, xsum, g, lane, blk, blk_loc, 0, acc);
        } else {
            q5_f32_par_blk<R, NS, NBLK_, K, NC, KC, false>(QS, QH, DS, sh.xs, xsum, g, lane, blk, blk_loc, 1, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0u) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + (int64_t) lane * R + r] = z;
        }
    }
}

// Mode 15: R_EFF=4 (2 consecutive R=2 groups strictly parallel in one CTA), NS=8, KC=1024, grid=96.
// SHARED=16,896 B @ NC=4; halves GPU-wide LDS.U.128 (393k -> 196.6k), xsum LDS.U.32, X staging,
// SHFL, and BAR.SYNC. Targets REG<=128, STACK:0 -> 2 CTAs/SM = 16 warps/SM = 2.00 exact waves.
template <int R_STR, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS, 2)
static __global__ void k_rp_q5_plane_f32_par4(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int R_EFF = 4;
    constexpr int NQB_C = KC / 32;
    constexpr int SB_C  = KC / 256;
    static_assert(R_STR == 2 && NS == 8 && NBLK_ == 8 && K == 2048 && KC == 1024 && NC <= 4,
        "k_rp_q5_plane_f32_par4 assumes R_STR=2 NS=8 K=2048 KC=1024 NC<=4");
    static_assert(KC / 4 == 32 * NS && NS == 2 * SB_C, "1 float4/thread/col and 1 (blk,hl)/warp");
    static_assert(sizeof(float) * NS * NC * R_EFF * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R_EFF][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, s = tid >> 5, g0 = blockIdx.x * 2u;
    const uint32_t sub = lane & 7u, grp = lane >> 3;

    float acc[R_EFF][NC];
#pragma unroll
    for (int r = 0; r < R_EFF; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const int64_t sx4 = sx >> 2;
    const int blk_loc = (int) (s >> 1);
    const int hl      = (int) (s & 1u);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const float4 * Xp = (const float4 *) X + (uint32_t) (k0 >> 2) + tid;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 xv = *Xp;
            ((float4 *) sh.xs[c])[tid] = xv;
            float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
            }
            if (sub == 0u) { xsum[c][s * 4u + grp] = sum_x; }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk = (k0 >> 8) + blk_loc;
        if (hl == 0) {
            q5_f32_par_blk<R_EFF, NS, NBLK_, K, NC, KC, true>(QS, QH, DS, sh.xs, xsum, g0, lane, blk, blk_loc, 0, acc);
        } else {
            q5_f32_par_blk<R_EFF, NS, NBLK_, K, NC, KC, false>(QS, QH, DS, sh.xs, xsum, g0, lane, blk, blk_loc, 1, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R_EFF; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0u) { return; }
#pragma unroll
    for (int r = 0; r < R_EFF; ++r) {
        const int64_t row_off = (int64_t) (g0 + (uint32_t) (r >> 1)) * (32 * R_STR) + (int64_t) lane * R_STR + (r & 1);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + row_off] = z;
        }
    }
}

// Wave 10c: Minimal-change Q5_RP=3 derivative (GGML_CUDA_Q5_RP=16).
// Keeps Q5_RP=3's exact __launch_bounds__(32 * NS), R=2 grid=192, once-per-chunk ds_r[R],
// and il-local qs_v[R] loads (NO QS ping-pong, NO par4, NO __ldg(DSg) reload in part).
// Only changes vs Q5_RP=3:
//   1. Compile-time NEED_M split hoisting hl==0 vs hl==1 above il/part (0 inner SYNC/SSY).
//   2. Fixed unrolled 0-XMAD float4 X-staging with precomputed sx4 (XMAD 79 -> ~2).
//   3. uint32_t plane offsets inside the block helper (0 inner-loop XMAD).
// Exact bit-for-bit Q5_RP=3 arithmetic and reduction order for NC=1..8 and NS=4|8.
template <int R, int NBLK_, int K, int NC, int KC, bool NEED_M>
static __device__ __forceinline__ void q5_f32_needm_blk(
        const uint4 * __restrict__ QSg,
        const uint4 * __restrict__ QHg,
        const uint4 * __restrict__ DSg,
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk,
        const int blk_loc,
        float (&acc)[R][NC]) {
    constexpr int HL    = NEED_M ? 0 : 1;
    constexpr float B16 = M23 + 16.0f;
    static_assert(R == 2 && NBLK_ == 8 && K == 2048, "q5_f32_needm_blk assumes R=2 NBLK=8 K=2048");

    // Hoist DS and QH loads once per (blk, hl), identical schedule to Q5_RP=3.
    uint4 ds_r[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        ds_r[r] = DSg[(uint32_t) (blk * R + r) * 32u];
    }
    uint4 h_cur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        h_cur[r] = QHg[(uint32_t) ((blk * 2 + HL) * R + r) * 32u];
    }

#pragma unroll 1
    for (int il = 0; il < 4; ++il) {
        uint4 qs_v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qs_v[r] = QSg[(uint32_t) ((blk * 8 + 2 * il + HL) * R + r) * 32u];
        }
#pragma unroll 1
        for (int part = 0; part < 2; ++part) {
            const int qb_loc = blk_loc * 8 + 2 * il + part;
            float s0[R][NC];
            float s1[NC == 1 ? R : 1];
            (void) s1;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < NC; ++c) { s0[r][c] = 0.0f; }
                if constexpr (NC == 1) { s1[r] = 0.0f; }
            }
            const int x_base = blk_loc * 256 + il * 64 + part * 32 + HL * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float qf[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qw = q5_pick_u4(qs_v[r], j);
                    const uint32_t hw = q5_pick_u4(h_cur[r], j);
                    const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                    qf[r][0] = bytef<0>(q4, B16);
                    qf[r][1] = bytef<1>(q4, B16);
                    qf[r][2] = bytef<2>(q4, B16);
                    qf[r][3] = bytef<3>(q4, B16);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if constexpr (NC == 1) {
                            float & sp = (j & 1) ? s1[r] : s0[r][0];
                            sp = fmaf(xv.x, qf[r][0], sp);
                            sp = fmaf(xv.y, qf[r][1], sp);
                            sp = fmaf(xv.z, qf[r][2], sp);
                            sp = fmaf(xv.w, qf[r][3], sp);
                        } else {
                            float & sp = s0[r][c];
                            sp = fmaf(xv.x, qf[r][0], sp);
                            sp = fmaf(xv.y, qf[r][1], sp);
                            sp = fmaf(xv.z, qf[r][2], sp);
                            sp = fmaf(xv.w, qf[r][3], sp);
                        }
                    }
                }
            }
            float d_s[R], m_s[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q5_decode_sc_m_part_t<NEED_M>(ds_r[r], il, part, d_s[r], m_s[r]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float dot;
                    if constexpr (NC == 1) {
                        dot = s0[r][0] + s1[r];
                    } else {
                        dot = s0[r][c];
                    }
                    acc[r][c] = fmaf(d_s[r], dot, acc[r][c]);
                }
                if constexpr (NEED_M) {
                    const float xs_c = xsum[c][qb_loc];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][c] = fmaf(-m_s[r], xs_c, acc[r][c]);
                    }
                }
            }
            if (part == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    qs_v[r].x >>= 4; qs_v[r].y >>= 4; qs_v[r].z >>= 4; qs_v[r].w >>= 4;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                h_cur[r].x >>= 1; h_cur[r].y >>= 1; h_cur[r].z >>= 1; h_cur[r].w >>= 1;
            }
        }
    }
}

template <int R, int NS, int NBLK_, int K, int NC, int KC = 1024>
__launch_bounds__(32 * NS)
static __global__ void k_rp_q5_plane_f32_needm(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C    = KC / 32;
    constexpr int SB_C     = KC / 256;
    constexpr int HL_ITERS = (NS > SB_C) ? 1 : 2;
    constexpr int Q_STEPS  = (KC / 4) / (32 * NS);
    static_assert(K == NBLK_ * 256 && K == 2048 && NBLK_ == 8, "k_rp_q5_plane_f32_needm assumes K=2048 (NBLK=8)");
    static_assert(KC == 1024 && (NS == 4 || NS == 8), "k_rp_q5_plane_f32_needm assumes KC=1024, NS=4|8");
    static_assert((KC / 4) % (32 * NS) == 0, "KC/4 must be divisible by block size");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");
    static_assert(sizeof(float) * NC * (KC + NQB_C) <= 49152, "smem must fit 48 KiB limit");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, s = tid >> 5;
    const uint32_t sub = lane & 7u, grp = lane >> 3;
    const int g = (int) blockIdx.x;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const int64_t sx4 = sx >> 2;
    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    for (int k0 = 0; k0 < K; k0 += KC) {
        // 1. Fixed unrolled 0-XMAD float4 X staging + 8-lane sub-block xsum reduction.
        const float4 * Xp = (const float4 *) X + (uint32_t) (k0 >> 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int q = 0; q < Q_STEPS; ++q) {
                const uint32_t f4_idx = (uint32_t) q * (32u * NS) + tid;
                const float4 xv = Xp[f4_idx];
                ((float4 *) sh.xs[c])[f4_idx] = xv;
                float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
                }
                if (sub == 0u) {
                    xsum[c][(uint32_t) q * (4u * NS) + s * 4u + grp] = sum_x;
                }
            }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk_base = k0 >> 8;
        if constexpr (HL_ITERS == 1) {
            const int blk_loc = (int) (s >> 1);
            const int blk     = blk_base + blk_loc;
            if ((s & 1u) == 0u) {
                q5_f32_needm_blk<R, NBLK_, K, NC, KC, true>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            } else {
                q5_f32_needm_blk<R, NBLK_, K, NC, KC, false>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            }
        } else {
            const int blk_loc = (int) s;
            const int blk     = blk_base + blk_loc;
            q5_f32_needm_blk<R, NBLK_, K, NC, KC, true>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            q5_f32_needm_blk<R, NBLK_, K, NC, KC, false>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
        }
        __syncthreads();
    }

    // 2. Cross-warp reduction with conflict-free [NS][NC][R][32] layout.
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0u) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + (int64_t) lane * R + r] = z;
        }
    }
}

// W12_Q5_R64 (GGML_CUDA_Q5_RP=17): r-outer loop drops REG:75 -> <=64 (STACK:0, SMEM:16896 @ NC=4)
// so grid=192 hits 4 CTAs/SM = exact 2.00 waves on 24 SMs (vs 2.67 waves at Q5_RP=16).
template <int R, int NBLK_, int K, int NC, int KC, bool NEED_M>
static __device__ __forceinline__ void q5_f32_needm_r64_blk(
        const uint4 * __restrict__ QSg,
        const uint4 * __restrict__ QHg,
        const uint4 * __restrict__ DSg,
        const float (&xs)[NC][KC],
        const float (&xsum)[NC][KC / 32],
        const int blk,
        const int blk_loc,
        float (&acc)[R][NC]) {
    constexpr int HL    = NEED_M ? 0 : 1;
    constexpr float B16 = M23 + 16.0f;
    static_assert(R == 2 && NBLK_ == 8 && K == 2048, "q5_f32_needm_r64_blk assumes R=2 NBLK=8 K=2048");

#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const uint4 ds_r = DSg[(uint32_t) (blk * R + r) * 32u];
        uint4 h_cur      = QHg[(uint32_t) ((blk * 2 + HL) * R + r) * 32u];
#pragma unroll 1
        for (int il = 0; il < 4; ++il) {
            uint4 qs_v = QSg[(uint32_t) ((blk * 8 + 2 * il + HL) * R + r) * 32u];
#pragma unroll 1
            for (int part = 0; part < 2; ++part) {
                const int qb_loc = blk_loc * 8 + 2 * il + part;
                float s0[NC];
                float s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) { s0[c] = 0.0f; }
                const int x_base = blk_loc * 256 + il * 64 + part * 32 + HL * 16;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t qw = q5_pick_u4(qs_v, j);
                    const uint32_t hw = q5_pick_u4(h_cur, j);
                    const uint32_t q4 = (qw & 0x0F0F0F0Fu) | ((hw << 4) & 0x10101010u);
                    const float q0 = bytef<0>(q4, B16), q1 = bytef<1>(q4, B16);
                    const float q2 = bytef<2>(q4, B16), q3 = bytef<3>(q4, B16);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float4 xv = *(const float4 *) (xs[c] + x_base + 4 * j);
                        if constexpr (NC == 1) {
                            float & sp = (j & 1) ? s1 : s0[0];
                            sp = fmaf(xv.x, q0, sp);
                            sp = fmaf(xv.y, q1, sp);
                            sp = fmaf(xv.z, q2, sp);
                            sp = fmaf(xv.w, q3, sp);
                        } else {
                            s0[c] = fmaf(xv.x, q0, s0[c]);
                            s0[c] = fmaf(xv.y, q1, s0[c]);
                            s0[c] = fmaf(xv.z, q2, s0[c]);
                            s0[c] = fmaf(xv.w, q3, s0[c]);
                        }
                    }
                }
                float d_s, m_s;
                q5_decode_sc_m_part_t<NEED_M>(ds_r, il, part, d_s, m_s);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float dot = (NC == 1) ? (s0[0] + s1) : s0[c];
                    acc[r][c] = fmaf(d_s, dot, acc[r][c]);
                    if constexpr (NEED_M) {
                        acc[r][c] = fmaf(-m_s, xsum[c][qb_loc], acc[r][c]);
                    }
                }
                if (part == 0) {
                    qs_v.x >>= 4; qs_v.y >>= 4; qs_v.z >>= 4; qs_v.w >>= 4;
                }
                h_cur.x >>= 1; h_cur.y >>= 1; h_cur.z >>= 1; h_cur.w >>= 1;
            }
        }
    }
}

template <int R, int NS, int NBLK_, int K, int NC, int KC>
__launch_bounds__(32 * NS, (NS == 8 && NC <= 4) ? 4 : 2)
static __global__ void k_rp_q5_plane_f32_needm_r64(
        const uint4 * __restrict__ QS, const uint4 * __restrict__ QH, const uint4 * __restrict__ DS,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int NQB_C    = KC / 32;
    constexpr int SB_C     = KC / 256;
    constexpr int HL_ITERS = (NS > SB_C) ? 1 : 2;
    constexpr int Q_STEPS  = (KC / 4) / (32 * NS);
    static_assert(K == NBLK_ * 256 && K == 2048 && NBLK_ == 8, "k_rp_q5_plane_f32_needm_r64 assumes K=2048");
    static_assert(KC == 1024 && (NS == 4 || NS == 8), "k_rp_q5_plane_f32_needm_r64 assumes KC=1024, NS=4|8");
    static_assert(sizeof(float) * NS * NC * R * 32 <= sizeof(float) * NC * KC, "sacc must fit in xs");

    __shared__ __align__(16) union {
        float xs[NC][KC];
        float sacc[NS][NC][R][32];
    } sh;
    __shared__ float xsum[NC][NQB_C];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, s = tid >> 5;
    const uint32_t sub = lane & 7u, grp = lane >> 3;
    const int g = (int) blockIdx.x;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    const int64_t sx4 = sx >> 2;
    const uint4 * QSg = QS + (int64_t) g * (NBLK_ * 8 * R * 32) + lane;
    const uint4 * QHg = QH + (int64_t) g * (NBLK_ * 2 * R * 32) + lane;
    const uint4 * DSg = DS + (int64_t) g * (NBLK_ * R * 32) + lane;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const float4 * Xp = (const float4 *) X + (uint32_t) (k0 >> 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int q = 0; q < Q_STEPS; ++q) {
                const uint32_t f4_idx = (uint32_t) q * (32u * NS) + tid;
                const float4 xv = Xp[f4_idx];
                ((float4 *) sh.xs[c])[f4_idx] = xv;
                float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
                }
                if (sub == 0u) {
                    xsum[c][(uint32_t) q * (4u * NS) + s * 4u + grp] = sum_x;
                }
            }
            if (c + 1 < NC) { Xp += sx4; }
        }
        __syncthreads();

        const int blk_base = k0 >> 8;
        if constexpr (HL_ITERS == 1) {
            const int blk_loc = (int) (s >> 1);
            const int blk     = blk_base + blk_loc;
            if ((s & 1u) == 0u) {
                q5_f32_needm_r64_blk<R, NBLK_, K, NC, KC, true>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            } else {
                q5_f32_needm_r64_blk<R, NBLK_, K, NC, KC, false>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            }
        } else {
            const int blk_loc = (int) s;
            const int blk     = blk_base + blk_loc;
            q5_f32_needm_r64_blk<R, NBLK_, K, NC, KC, true>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
            q5_f32_needm_r64_blk<R, NBLK_, K, NC, KC, false>(QSg, QHg, DSg, sh.xs, xsum, blk, blk_loc, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sh.sacc[s][c][r][lane] = acc[r][c];
        }
    }
    __syncthreads();
    if (s != 0u) { return; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[r][c];
#pragma unroll
            for (int j = 1; j < NS; ++j) {
                z += sh.sacc[j][c][r][lane];
            }
            Y[(int64_t) c * sy + (int64_t) g * (32 * R) + (int64_t) lane * R + r] = z;
        }
    }
}

template <int R, int NS>
static bool rp_run_q5_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool use_f32) {
    const int M = (int) src0->ne[1];
    cudaStream_t stream = ctx.stream();
    auto kit = rp_kind.find(src0->data);
    if (kit == rp_kind.end()) {
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            rp32_log("q5-capture-skip data=%p cap=%lld\n", src0->data, (long long) cap);
            return false;
        }
        if (!rp_permute_one_q5<R>(ctx, src0)) { return false; }
    } else if (kit->second != 3) {
        GGML_ABORT("mx_rp: rp_kind collision on %p (expected 3, got %d)", src0->data, kit->second);
    }
    const char * p = (const char *) src0->data;
    const uint4 * QS = (const uint4 *) p;
    const uint4 * QH = (const uint4 *) (p + (size_t) M * 1024);
    const uint4 * DS = (const uint4 *) (p + (size_t) M * 1280);
    const int64_t sx = src1->nb[1] / sizeof(float), sy = dst->nb[1] / sizeof(float);
    const dim3 grid((unsigned) (M / (32 * R)), 1, 1);
    const float * X = (const float *) src1->data;
    float * Y = (float *) dst->data;
    static const int q5_mode = getenv("GGML_CUDA_Q5_RP") ? atoi(getenv("GGML_CUDA_Q5_RP")) : 0;
    auto go = [&](auto nc, int64_t xoff, int64_t yoff) {
        constexpr int NC = decltype(nc)::value;
        if (q5_mode == 5) {
            k_rp_q5_plane_f32_u<R, 8, Q5_NBLK, 2048, NC, 2048, true><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 6) {
            k_rp_q5_plane_f32_u<R, 8, Q5_NBLK, 2048, NC, 1024, true><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 7) {
            k_rp_q5_plane_f32_u<R, 4, Q5_NBLK, 2048, NC, 1024, false><<<grid, 32 * 4, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 8) {
            k_rp_q5_plane_f32_kc2k<R, 8, Q5_NBLK, 2048, NC><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 9) {
            k_rp_q5_plane_f32_ro<R, 8, Q5_NBLK, 2048, NC><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 10) {
            k_rp_q5_plane_f32_pf<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 11) {
            const dim3 grid1((unsigned) R, (unsigned) (M / (32 * R)), 1);
            k_rp_q5_plane_f32_r1<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid1, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 12) {
            k_rp_q5_plane_f32_pp<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 13) {
            k_rp_q5_plane_f32_all4<R, 4, Q5_NBLK, 2048, NC, 512><<<grid, 32 * 4, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 14) {
            k_rp_q5_plane_f32_par<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 15) {
            const dim3 grid_r4((unsigned) (M / (32 * 4)), 1, 1);
            k_rp_q5_plane_f32_par4<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid_r4, 32 * 8, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 16) {
            k_rp_q5_plane_f32_needm<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (q5_mode == 17) {
            k_rp_q5_plane_f32_needm_r64<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else if (use_f32) {
            k_rp_q5_plane_f32<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        } else {
            k_rp_q5_plane<R, NS, Q5_NBLK, 2048, NC><<<grid, 32 * NS, 0, stream>>>(
                QS, QH, DS, X + xoff, sx, Y + yoff, sy);
        }
    };
    static const int rp_wide_q5 = getenv("GGML_CUDA_RP_WIDE") ? atoi(getenv("GGML_CUDA_RP_WIDE")) : 0;
    auto go_q5_wide = [&](auto ncc) {
        constexpr int NC = decltype(ncc)::value;
        if (q5_mode == 10) {
            k_rp_q5_plane_f32_pf<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 11) {
            dim3 g1((unsigned) R, (unsigned) (M / (32 * R)), 1);
            k_rp_q5_plane_f32_r1<R, 8, Q5_NBLK, 2048, NC, 1024><<<g1, 32 * 8, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 12) {
            k_rp_q5_plane_f32_pp<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * 8, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 13) {
            k_rp_q5_plane_f32_all4<R, 4, Q5_NBLK, 2048, NC, 512><<<grid, 32 * 4, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 14 || q5_mode == 15) {
            // Wide NC=5..8 uses R_EFF=2 parallel reader (keeps par4 NC<=4 register budget tight).
            k_rp_q5_plane_f32_par<R, 8, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * 8, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 16) {
            k_rp_q5_plane_f32_needm<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else if (q5_mode == 17) {
            k_rp_q5_plane_f32_needm_r64<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        } else {
            k_rp_q5_plane_f32<R, NS, Q5_NBLK, 2048, NC, 1024><<<grid, 32 * NS, 0, stream>>>(QS, QH, DS, X, sx, Y, sy);
        }
    };
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        switch (nc) {
            case 1: go(std::integral_constant<int, 1>(), 0, 0); break;
            case 2: go(std::integral_constant<int, 2>(), 0, 0); break;
            case 3: go(std::integral_constant<int, 3>(), 0, 0); break;
            default: go(std::integral_constant<int, 4>(), 0, 0); break;
        }
    } else if (rp_wide_q5 && nc <= 8 && (q5_mode == 3 || q5_mode == 4 || q5_mode == 10 || q5_mode == 11 || q5_mode == 12 || q5_mode == 13 || q5_mode == 14 || q5_mode == 15 || q5_mode == 16 || q5_mode == 17)) {
        switch (nc) {
            case 5: go_q5_wide(std::integral_constant<int, 5>()); break;
            case 6: go_q5_wide(std::integral_constant<int, 6>()); break;
            case 7: go_q5_wide(std::integral_constant<int, 7>()); break;
            default: go_q5_wide(std::integral_constant<int, 8>()); break;
        }
    } else {
        go(std::integral_constant<int, 4>(), 0, 0);
        const int64_t x4 = 4 * sx, y4 = 4 * sy;
        switch (nc - 4) {
            case 1: go(std::integral_constant<int, 1>(), x4, y4); break;
            case 2: go(std::integral_constant<int, 2>(), x4, y4); break;
            case 3: go(std::integral_constant<int, 3>(), x4, y4); break;
            default: go(std::integral_constant<int, 4>(), x4, y4); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------- Wave 4: in-place SoA Q8_0 [8192x260] hc_lo (GGML_CUDA_HC_LO_RP, default 0) ----------------
// Exact byte-preserving SoA layout (2,263,040 B total, zero padding, zero extra persistent VRAM):
//   W: [M=260][K/16=512] uint4 at byte offset 0       (2,129,920 B = 133,120 * 16)
//   D: [M=260][K/32=256] half  at byte offset 2129920 (  133,120 B =   8,320 * 16)
// Both k_hc_lo_soa_g24 (mode=1) and k_hc_lo_soa_g65 (mode=2) read this exact same layout.
// Every warp maps sub = lane & 7 (8 consecutive uint4s = 128 B cache line, 100% coalesced on sm_52)
// and r = lane >> 3 (4 rows). Shared xs[NC][S][4][8] float4 uses swizzle (sub + (f << 1)) & 7 for
// zero write bank conflict, zero read bank conflict, and 4-way hardware broadcast across r = 0..3.
static constexpr int     HC_LO_K       = 8192;
static constexpr int     HC_LO_M       = 260;
static constexpr int     HC_LO_NB1     = (HC_LO_K / 32) * 34; // 8704 B
static constexpr int     HC_LO_W_STR   = HC_LO_K / 16;        // 512 uint4 / row
static constexpr int     HC_LO_D_STR   = HC_LO_K / 32;        // 256 half / row
static constexpr int64_t HC_LO_W_BYTES = (int64_t) HC_LO_K * HC_LO_M;      // 2,129,920 B
static constexpr size_t  HC_LO_BYTES   = (size_t) HC_LO_NB1 * HC_LO_M;     // 2,263,040 B

static_assert(HC_LO_M % 4 == 0, "hc_lo M must be divisible by 4");
static_assert(HC_LO_W_BYTES % 16 == 0 && HC_LO_BYTES % 16 == 0, "hc_lo 16-B alignment");
static_assert(sizeof(block_q8_0) == 34 && sizeof(half) == sizeof(unsigned short), "q8_0/half layout");
static_assert(offsetof(block_q8_0, d) == 0 && offsetof(block_q8_0, qs) == 2, "q8_0 field offsets");

static int ggml_cuda_hc_lo_rp_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_HC_LO_RP");
        return s ? atoi(s) : 0;
    }();
    return m;
}

static __global__ void k_rp_scatter_hc_lo(char * __restrict__ buf, const char * __restrict__ scratch) {
    const int m = blockIdx.x;   // 0..259 (grid = 260)
    const int q = threadIdx.x;  // 0..255 (block = 256, one block_q8_0 per thread)
    const char * sp = scratch + (int64_t) m * HC_LO_NB1 + (size_t) q * 34;
    // Source blocks start at 2-B-aligned offsets (34*q + 2 is 2 mod 4 for odd q): u16 loads avoid sm_52 fault.
    ((uint16_t *) (buf + HC_LO_W_BYTES))[(int64_t) m * HC_LO_D_STR + q] = *(const uint16_t *) sp;
    const uint16_t * h = (const uint16_t *) (sp + 2);
    uint4 v0, v1;
    v0.x = (uint32_t) h[0]  | ((uint32_t) h[1]  << 16);
    v0.y = (uint32_t) h[2]  | ((uint32_t) h[3]  << 16);
    v0.z = (uint32_t) h[4]  | ((uint32_t) h[5]  << 16);
    v0.w = (uint32_t) h[6]  | ((uint32_t) h[7]  << 16);
    v1.x = (uint32_t) h[8]  | ((uint32_t) h[9]  << 16);
    v1.y = (uint32_t) h[10] | ((uint32_t) h[11] << 16);
    v1.z = (uint32_t) h[12] | ((uint32_t) h[13] << 16);
    v1.w = (uint32_t) h[14] | ((uint32_t) h[15] << 16);
    uint4 * W = (uint4 *) buf;
    W[(int64_t) m * HC_LO_W_STR + q * 2 + 0] = v0;
    W[(int64_t) m * HC_LO_W_STR + q * 2 + 1] = v1;
}

static bool rp_permute_one_hc_lo(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, char * & scratch) {
    cudaStream_t stream = ctx.stream();
    if (!scratch) {
        if (cudaMalloc((void **) &scratch, HC_LO_BYTES) != cudaSuccess) {
            (void) cudaGetLastError();
            rp32_log("hc-lo-scratch-fail data=%p bytes=%lld\n", src0->data, (long long) HC_LO_BYTES);
            return false;
        }
    }
    constexpr int64_t n16 = (int64_t) (HC_LO_BYTES / 16); // 141,440
    k_rp_stage_q8_0<2><<<256, 256, 0, stream>>>((const char *) src0->data, n16, scratch);
    CUDA_CHECK(cudaGetLastError());
    k_rp_scatter_hc_lo<<<HC_LO_M, HC_LO_D_STR, 0, stream>>>((char *) src0->data, scratch);
    CUDA_CHECK(cudaGetLastError());
    rp_kind.emplace(src0->data, GGML_CUDA_RP_KIND_Q8_0_HC_LO);
    rp32_log("hc-lo-perm data=%p M=%lld\n", src0->data, (long long) HC_LO_M);
    return true;
}

// Bit-exact prefill (batch>8 cuBLAS F32) dequantizer for in-place SoA Q8_0 [8192x260].
// K=8192=2^13 -> zero integer division, zero local stack.
static __global__ void k_dequant_q8_0_hc_lo_to_fp32(const char * __restrict__ vx, float * __restrict__ y, const int64_t n) {
    const int64_t e0 = 2 * ((int64_t) blockIdx.x * blockDim.x + threadIdx.x);
    if (e0 >= n) { return; }
    const uint4 wv = ((const uint4 *) vx)[e0 >> 4];
    const int wsel = (int) ((e0 >> 2) & 3);
    const uint32_t u = (wsel == 0) ? wv.x : (wsel == 1) ? wv.y : (wsel == 2) ? wv.z : wv.w;
    const int sh = (int) ((e0 & 3) * 8);
    const float d0 = __half2float(((const half *) (vx + HC_LO_W_BYTES))[e0 >> 5]);
    y[e0]     = (float) (int8_t) ((u >> sh) & 0xFFu) * d0;
    y[e0 + 1] = (float) (int8_t) ((u >> (sh + 8)) & 0xFFu) * d0;
}

void ggml_cuda_dequantize_q8_0_hc_lo_to_fp32(const void * vx, float * y, const int64_t kr, const int64_t n, cudaStream_t stream) {
    GGML_ASSERT(kr == HC_LO_K && n == HC_LO_W_BYTES);
    const int num_blocks = (int) ((n + 2 * 256 - 1) / (2 * 256));
    k_dequant_q8_0_hc_lo_to_fp32<<<num_blocks, 256, 0, stream>>>((const char *) vx, y, n);
}

// mode=1 (default ON): grid=24 CTAs (1 CTA/SM, 10-11 rows/CTA, k0 outer -> 3.07 MB L2 X reads at nc=4).
// S=16/KC=2048 for NC<=4 (32 KB smem, 16 warps/SM, 4 chunks), S=8/KC=1024 for NC=5..8 (<=32 KB smem, 8 chunks).
// Issues all 3 row-batch LDG.E.CI.128 loads before X staging so DRAM latency overlaps staging + barrier.
template <int S, int NC, bool FUSED>
__launch_bounds__(32 * S, 1)
static __global__ void k_hc_lo_soa_g24(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int G  = 24;
    constexpr int KC = S * 128; // S=16 -> 2048, S=8 -> 1024
    constexpr int NT = S * 32;  // S=16 -> 512,  S=8 -> 256
    static_assert(HC_LO_K % KC == 0, "KC must divide 8192");
    static_assert(NC * KC * (int) sizeof(float) <= 49152, "hc_lo_g24 smem cap");
    static_assert(S * 11 * NC <= NC * KC, "ps alias must fit inside xs");

    __shared__ __align__(16) float4 xs[NC][S][4][8]; // NC * KC * 4 B

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int sub  = lane & 7;
    const int r    = lane >> 3;
    const int r0   = (blockIdx.x * HC_LO_M) / G;
    const int r1   = ((blockIdx.x + 1) * HC_LO_M) / G;
    const int nr   = r1 - r0; // 10 or 11 (<= 12)

    int row_b[3];
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        row_b[b] = min(r0 + b * 4 + r, r1 - 1);
    }

    const uint4 * W_base = W + s * 8 + sub;
    const half  * D_base = D + s * 4 + (sub >> 1);

    const int stage_s   = threadIdx.x >> 5;
    const int stage_sub = (threadIdx.x >> 2) & 7;
    const int stage_f   = threadIdx.x & 3;
    const int stage_swz = (stage_sub + (stage_f << 1)) & 7;

    float acc[3][NC];
#pragma unroll
    for (int b = 0; b < 3; ++b) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[b][c] = 0.0f; }
    }

    for (int k0 = 0; k0 < HC_LO_K; k0 += KC) {
        uint4 w[3];
        half  d[3];
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            w[b] = __ldg(W_base + (int64_t) row_b[b] * HC_LO_W_STR + (k0 >> 4));
            d[b] = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(
                D_base + (int64_t) row_b[b] * HC_LO_D_STR + (k0 >> 5))));
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xs[c][stage_s][stage_f][stage_swz] = ((const float4 *) (X + (int64_t) c * sx + k0))[threadIdx.x];
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 3; ++b) {
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t u = (f == 0) ? w[b].x : (f == 1) ? w[b].y : (f == 2) ? w[b].z : w[b].w;
                const float a0 = (float) (int8_t) u;
                const float a1 = (float) (int8_t) (u >> 8);
                const float a2 = (float) (int8_t) (u >> 16);
                const float a3 = (float) (int8_t) (u >> 24);
                const int rd_swz = (sub + (f << 1)) & 7;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = xs[c][s][f][rd_swz];
                    t[c] += a0 * xv.x;
                    t[c] += a1 * xv.y;
                    t[c] += a2 * xv.z;
                    t[c] += a3 * xv.w;
                }
            }
            const float df = __half2float(d[b]);
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc[b][c] += df * t[c]; }
        }
        __syncthreads(); // guards next xs overwrite and orders final ps alias reuse
    }

    float * ps = (float *) xs; // [S][nr][NC]
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int rl = b * 4 + r;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[b][c];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (sub == 0 && rl < nr) {
                ps[(s * nr + rl) * NC + c] = v;
            }
        }
    }
    __syncthreads();
    for (int i = (int) threadIdx.x; i < nr * NC; i += NT) {
        const int rl = i / NC;
        const int c  = i % NC;
        float z = ps[rl * NC + c];
#pragma unroll
        for (int j = 1; j < S; ++j) { z += ps[(j * nr + rl) * NC + c]; }
        const int m = r0 + rl;
        if constexpr (FUSED) {
            z = __fmul_rn(z, scale);
            if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); } // = ggml_cuda_op_silu_single
        }
        Y[(int64_t) c * sy + m] = z;
    }
}

// mode=2 (A/B knob): grid=65 exact CTAs (4 rows/CTA, zero tail/clamp), S=8/KC=1024 (256 thr/blk).
// smem = NC * 4096 B (NC=4 -> 16 KB, 4 CTAs/SM; NC=8 -> 32 KB, 3 CTAs/SM == 96 KB exact on sm_52).
// All 65 CTAs fit in 1 wave across 24 SMs (2-3 CTAs/SM).
template <int NC, bool FUSED>
__launch_bounds__(256, NC <= 4 ? 4 : 3)
static __global__ void k_hc_lo_soa_g65(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int S  = 8;
    constexpr int KC = 1024;
    static_assert(HC_LO_K % KC == 0, "KC must divide 8192");
    static_assert(NC * KC * (int) sizeof(float) <= 32768, "hc_lo_g65 smem cap for 3 CTAs/SM on sm_52");
    static_assert(S * 4 * NC <= NC * KC, "ps alias must fit inside xs");

    __shared__ __align__(16) float4 xs[NC][S][4][8]; // NC * 4096 B

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int sub  = lane & 7;
    const int r    = lane >> 3;
    const int row  = blockIdx.x * 4 + r; // 0..259 exact

    const uint4 * w_ptr = W + (int64_t) row * HC_LO_W_STR + s * 8 + sub;
    const half  * d_ptr = D + (int64_t) row * HC_LO_D_STR + s * 4 + (sub >> 1);

    const int stage_s   = threadIdx.x >> 5;
    const int stage_sub = (threadIdx.x >> 2) & 7;
    const int stage_f   = threadIdx.x & 3;
    const int stage_swz = (stage_sub + (stage_f << 1)) & 7;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    uint4 w_cur = __ldg(w_ptr);
    half  d_cur = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(d_ptr)));

    for (int k0 = 0; k0 < HC_LO_K; k0 += KC) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xs[c][stage_s][stage_f][stage_swz] = ((const float4 *) (X + (int64_t) c * sx + k0))[threadIdx.x];
        }
        __syncthreads();

        const bool has_next = (k0 + KC < HC_LO_K);
        uint4 w_next = w_cur;
        half  d_next = d_cur;
        if (has_next) {
            w_next = __ldg(w_ptr + ((k0 + KC) >> 4));
            d_next = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(d_ptr + ((k0 + KC) >> 5))));
        }

        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = (f == 0) ? w_cur.x : (f == 1) ? w_cur.y : (f == 2) ? w_cur.z : w_cur.w;
            const float a0 = (float) (int8_t) u;
            const float a1 = (float) (int8_t) (u >> 8);
            const float a2 = (float) (int8_t) (u >> 16);
            const float a3 = (float) (int8_t) (u >> 24);
            const int rd_swz = (sub + (f << 1)) & 7;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = xs[c][s][f][rd_swz];
                t[c] += a0 * xv.x;
                t[c] += a1 * xv.y;
                t[c] += a2 * xv.z;
                t[c] += a3 * xv.w;
            }
        }
        const float df = __half2float(d_cur);
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[c] += df * t[c]; }

        if (has_next) {
            w_cur = w_next;
            d_cur = d_next;
        }
        __syncthreads(); // guards next xs overwrite and orders final ps alias reuse
    }

    float * ps = (float *) xs; // [S][4][NC]
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub == 0) {
            ps[(s * 4 + r) * NC + c] = v;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < 4 * NC) {
        const int rl = (int) threadIdx.x / NC;
        const int c  = (int) threadIdx.x % NC;
        float z = ps[rl * NC + c];
#pragma unroll
        for (int j = 1; j < S; ++j) { z += ps[(j * 4 + rl) * NC + c]; }
        const int m = blockIdx.x * 4 + rl;
        if constexpr (FUSED) {
            z = __fmul_rn(z, scale);
            if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); } // = ggml_cuda_op_silu_single
        }
        Y[(int64_t) c * sy + m] = z;
    }
}

// mode=3/4 (Wave 5): register-resident X on byte-exact SoA W[M=260][K/16=512] uint4 + D[M=260][K/32=256] half.
// Matches q8reg's exact K-partitioning (hb=0..511, 16 weights/lane), tree reduction, and zero-barrier row loop
// (bit-exact dot order vs q8reg!), replacing 5 unaligned u32 loads + 5 funnelshifts with 1 coalesced uint4 __ldg!
template <int N, int O>
static __device__ __forceinline__ void hc_lo_tree(float * v, const int lane) {
    if constexpr (O > 0) {
        const bool hi = lane & O;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float a = v[2 * i], b = v[2 * i + 1];
            v[i] = (hi ? b : a) + __shfl_xor_sync(0xffffffffu, hi ? a : b, O);
        }
        if constexpr (N & 1) {
            v[N / 2] = v[N - 1] + __shfl_xor_sync(0xffffffffu, v[N - 1], O);
        }
        hc_lo_tree<(N + 1) / 2, O / 2>(v, lane);
    }
}

template <int NC, int B, bool AHEAD, bool FUSED>
__launch_bounds__(512, 1)
static __global__ void k_hc_lo_reg_soa(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int G  = 24;
    constexpr int NW = 16; // 512 / 32
    static_assert(B * NC <= 32, "at most one value per lane");
    // Max rows per CTA = ceil(260/24) = 11 -> rounded up to B: 12. 16 * 12 * 6 * 4 = 4608 B max.
    __shared__ float ps[NW * 12 * NC];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int hb   = threadIdx.x; // 0..511
    const int bidx = hb >> 1;     // 0..255
    const int r0   = (blockIdx.x * HC_LO_M) / G;
    const int r1   = ((blockIdx.x + 1) * HC_LO_M) / G;
    const int nr   = ((r1 - r0 + B - 1) / B) * B;
    const int iv   = __brev(lane) >> 27;

    auto load_b = [&](uint4 (&wq)[B], half (&dq)[B], const int rbase) {
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const int rm = min(rbase + i, r1 - 1);
            wq[i] = __ldg(W + (int64_t) rm * HC_LO_W_STR + hb);
            dq[i] = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(
                D + (int64_t) rm * HC_LO_D_STR + bidx)));
        }
    };

    uint4 wq[B], wn[B];
    half  dq[B], dn[B];
    if constexpr (AHEAD) {
        load_b(wq, dq, r0);
    }

    float x[NC][16];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 tv = ((const float4 *) (X + (int64_t) c * sx))[hb * 4 + f];
            x[c][4 * f + 0] = tv.x;
            x[c][4 * f + 1] = tv.y;
            x[c][4 * f + 2] = tv.z;
            x[c][4 * f + 3] = tv.w;
        }
    }

    for (int r = 0; r < nr; r += B) {
        if constexpr (!AHEAD) {
            load_b(wq, dq, r0 + r);
        } else if (r + B < nr) {
            load_b(wn, dn, r0 + r + B);
        }
        float v[B * NC];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t u = (f == 0) ? wq[i].x : (f == 1) ? wq[i].y : (f == 2) ? wq[i].z : wq[i].w;
                const float a0 = (float) (int8_t) u;
                const float a1 = (float) (int8_t) (u >> 8);
                const float a2 = (float) (int8_t) (u >> 16);
                const float a3 = (float) (int8_t) (u >> 24);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    t[c] += a0 * x[c][4 * f + 0];
                    t[c] += a1 * x[c][4 * f + 1];
                    t[c] += a2 * x[c][4 * f + 2];
                    t[c] += a3 * x[c][4 * f + 3];
                }
            }
            const float df = __half2float(dq[i]);
#pragma unroll
            for (int c = 0; c < NC; ++c) { v[i * NC + c] = df * t[c]; }
        }
        hc_lo_tree<B * NC, 16>(v, lane);
        if (iv < B * NC) {
            ps[(s * nr + r) * NC + iv] = v[0];
        }
        if constexpr (AHEAD) {
#pragma unroll
            for (int i = 0; i < B; ++i) { wq[i] = wn[i]; dq[i] = dn[i]; }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < (r1 - r0) * NC; i += 512) {
        float z = ps[i];
#pragma unroll
        for (int j = 1; j < NW; ++j) { z += ps[j * nr * NC + i]; }
        const int m = r0 + i / NC;
        const int c = i % NC;
        if constexpr (FUSED) {
            z = __fmul_rn(z, scale);
            if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); }
        }
        Y[(int64_t) c * sy + m] = z;
    }
}

// mode=5 (Wave 9): bytef() (0 I2F), plain non-__ldg W/D loads, 32-bit int addressing on g65 SoA layout.
template <int NC, bool FUSED>
__launch_bounds__(256, NC <= 4 ? 4 : 3)
static __global__ void k_hc_lo_soa_g65_bytef(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int S    = 8;
    constexpr int KC   = 1024;
    constexpr float B128 = M23 + 128.0f;
    static_assert(HC_LO_K % KC == 0, "KC must divide 8192");
    static_assert(NC * KC * (int) sizeof(float) <= 32768, "hc_lo_g65_bytef smem cap");
    static_assert(S * 4 * NC <= NC * KC, "ps alias must fit inside xs");

    __shared__ __align__(16) float4 xs[NC][S][4][8];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int sub  = lane & 7;
    const int r    = lane >> 3;
    const int row  = blockIdx.x * 4 + r;

    const uint4 * w_ptr = W + row * HC_LO_W_STR + s * 8 + sub;
    const half  * d_ptr = D + row * HC_LO_D_STR + s * 4 + (sub >> 1);

    const int stage_s   = s;
    const int stage_sub = (threadIdx.x >> 2) & 7;
    const int stage_f   = threadIdx.x & 3;
    const int stage_swz = (stage_sub + (stage_f << 1)) & 7;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    uint4 w_cur = *w_ptr;
    half  d_cur = *d_ptr;

#pragma unroll 1
    for (int k0 = 0; k0 < HC_LO_K; k0 += KC) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xs[c][stage_s][stage_f][stage_swz] = ((const float4 *) (X + (int64_t) c * sx + k0))[threadIdx.x];
        }
        __syncthreads();

        const bool has_next = (k0 + KC < HC_LO_K);
        uint4 w_next = w_cur;
        half  d_next = d_cur;
        if (has_next) {
            w_next = w_ptr[(k0 + KC) >> 4];
            d_next = d_ptr[(k0 + KC) >> 5];
        }

        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = ((f == 0) ? w_cur.x : (f == 1) ? w_cur.y : (f == 2) ? w_cur.z : w_cur.w) ^ 0x80808080u;
            const float a0 = bytef<0>(u, B128);
            const float a1 = bytef<1>(u, B128);
            const float a2 = bytef<2>(u, B128);
            const float a3 = bytef<3>(u, B128);
            const int rd_swz = (sub + (f << 1)) & 7;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = xs[c][s][f][rd_swz];
                t[c] = fmaf(a0, xv.x, t[c]);
                t[c] = fmaf(a1, xv.y, t[c]);
                t[c] = fmaf(a2, xv.z, t[c]);
                t[c] = fmaf(a3, xv.w, t[c]);
            }
        }
        const float df = __half2float(d_cur);
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[c] = fmaf(df, t[c], acc[c]); }

        if (has_next) {
            w_cur = w_next;
            d_cur = d_next;
        }
        __syncthreads();
    }

    float * ps = (float *) xs;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub == 0) {
            ps[(s * 4 + r) * NC + c] = v;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < 4 * NC) {
        const int rl = (int) threadIdx.x / NC;
        const int c  = (int) threadIdx.x % NC;
        float z = ps[rl * NC + c];
#pragma unroll
        for (int j = 1; j < S; ++j) { z += ps[(j * 4 + rl) * NC + c]; }
        const int m = blockIdx.x * 4 + rl;
        if constexpr (FUSED) {
            z = __fmul_rn(z, scale);
            if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); }
        }
        Y[(int64_t) c * sy + m] = z;
    }
}

// mode=6 (Wave 10): 1024-thread register-resident X on existing in-place SoA Q8_0 [8192x260].
// 8 weights/thread (coalesced uint2 = 256 B/warp) halves X register footprint (64 -> 32 regs @ NC=4)
// so 32 warps/SM (50% occ, 2x mode 4) fit at <=64 regs/thread. Uses bytef() (0 I2F), exact nr=r1-r0
// (eliminates +10.8% clamped duplicate rows), 1-row-ahead prefetch, and 1-LDS warp-reduce epilogue.
template <int NC, bool FUSED>
__launch_bounds__(1024, 1)
static __global__ void k_hc_lo_reg_soa_1024(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int G    = 24;
    constexpr int NW   = 32; // 1024 / 32
    constexpr int W2_S = HC_LO_W_STR * 2; // 1024 uint2 / row
    constexpr float B128 = M23 + 128.0f;
    static_assert(NC >= 1 && NC <= 4, "k_hc_lo_reg_soa_1024 targets NC=1..4");
    static_assert(HC_LO_K == 8192 && HC_LO_M == 260 && (HC_LO_M / G) + 1 <= 11, "hc_lo geometry");

    __shared__ float ps[11 * NC * NW];

    const int tid  = threadIdx.x; // 0..1023
    const int lane = tid & 31;
    const int s    = tid >> 5;    // 0..31
    const int bidx = tid >> 2;    // 0..255 (Q8_0 block index; 4 lanes share each half scale)
    const int r0   = (blockIdx.x * HC_LO_M) / G;
    const int r1   = ((blockIdx.x + 1) * HC_LO_M) / G;
    const int nr   = r1 - r0;     // exact: 10 or 11

    float x[NC][8];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 * xp = (const float4 *) (X + (int64_t) c * sx);
        const float4 tv0 = xp[tid * 2 + 0];
        const float4 tv1 = xp[tid * 2 + 1];
        x[c][0] = tv0.x; x[c][1] = tv0.y; x[c][2] = tv0.z; x[c][3] = tv0.w;
        x[c][4] = tv1.x; x[c][5] = tv1.y; x[c][6] = tv1.z; x[c][7] = tv1.w;
    }

    const uint2 * w_ptr = reinterpret_cast<const uint2 *>(W) + (int64_t) r0 * W2_S + tid;
    const unsigned short * d_ptr = reinterpret_cast<const unsigned short *>(D + (int64_t) r0 * HC_LO_D_STR + bidx);
    uint2 wq = __ldg(w_ptr);
    unsigned short dq = __ldg(d_ptr);

#pragma unroll 1
    for (int r = 0; r < nr; ++r) {
        uint2 wn;
        unsigned short dn;
        if (r + 1 < nr) {
            w_ptr += W2_S;
            d_ptr += HC_LO_D_STR;
            wn = __ldg(w_ptr);
            dn = __ldg(d_ptr);
        }

        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }

        {
            const uint32_t u0 = wq.x ^ 0x80808080u;
            const float a0 = bytef<0>(u0, B128);
            const float a1 = bytef<1>(u0, B128);
            const float a2 = bytef<2>(u0, B128);
            const float a3 = bytef<3>(u0, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                t[c] = fmaf(a0, x[c][0], t[c]);
                t[c] = fmaf(a1, x[c][1], t[c]);
                t[c] = fmaf(a2, x[c][2], t[c]);
                t[c] = fmaf(a3, x[c][3], t[c]);
            }
        }
        {
            const uint32_t u1 = wq.y ^ 0x80808080u;
            const float a0 = bytef<0>(u1, B128);
            const float a1 = bytef<1>(u1, B128);
            const float a2 = bytef<2>(u1, B128);
            const float a3 = bytef<3>(u1, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                t[c] = fmaf(a0, x[c][4], t[c]);
                t[c] = fmaf(a1, x[c][5], t[c]);
                t[c] = fmaf(a2, x[c][6], t[c]);
                t[c] = fmaf(a3, x[c][7], t[c]);
            }
        }

        const float df = __half2float(__ushort_as_half(dq));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = df * t[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                ps[(r * NC + c) * NW + s] = v;
            }
        }

        if (r + 1 < nr) {
            wq = wn;
            dq = dn;
        }
    }

    __syncthreads();
    const int nout = nr * NC;
    for (int idx = s; idx < nout; idx += NW) {
        float z = ps[idx * NW + lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            z += __shfl_xor_sync(0xffffffffu, z, off);
        }
        if (lane == 0) {
            const int m = r0 + idx / NC;
            const int c = idx % NC;
            if constexpr (FUSED) {
                z = __fmul_rn(z, scale);
                if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); }
            }
            Y[(int64_t) c * sy + m] = z;
        }
    }
}

// mode=7 (Wave 10 control): 512-thread uint4 register-resident X with bytef() (0 I2F),
// exact nr=r1-r0 (0 clamped duplicate rows), 1-row-ahead prefetch, and 1-LDS warp-reduce epilogue.
template <int NC, bool FUSED>
__launch_bounds__(512, 1)
static __global__ void k_hc_lo_reg_soa_512_bytef(
        const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        float * __restrict__ Z, const int64_t sz, const int nz, const float scale) {
    constexpr int G    = 24;
    constexpr int NW   = 16; // 512 / 32
    constexpr float B128 = M23 + 128.0f;
    static_assert(NC >= 1 && NC <= 6, "k_hc_lo_reg_soa_512_bytef targets NC=1..6");
    static_assert(HC_LO_K == 8192 && HC_LO_M == 260 && (HC_LO_M / G) + 1 <= 11, "hc_lo geometry");

    __shared__ float ps[11 * NC * NW];

    const int hb   = threadIdx.x; // 0..511
    const int lane = hb & 31;
    const int s    = hb >> 5;     // 0..15
    const int bidx = hb >> 1;     // 0..255
    const int r0   = (blockIdx.x * HC_LO_M) / G;
    const int r1   = ((blockIdx.x + 1) * HC_LO_M) / G;
    const int nr   = r1 - r0;     // exact: 10 or 11

    float x[NC][16];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 tv = ((const float4 *) (X + (int64_t) c * sx))[hb * 4 + f];
            x[c][4 * f + 0] = tv.x;
            x[c][4 * f + 1] = tv.y;
            x[c][4 * f + 2] = tv.z;
            x[c][4 * f + 3] = tv.w;
        }
    }

    const uint4 * w_ptr = W + (int64_t) r0 * HC_LO_W_STR + hb;
    const unsigned short * d_ptr = reinterpret_cast<const unsigned short *>(D + (int64_t) r0 * HC_LO_D_STR + bidx);
    uint4 wq = __ldg(w_ptr);
    unsigned short dq = __ldg(d_ptr);

#pragma unroll 1
    for (int r = 0; r < nr; ++r) {
        uint4 wn;
        unsigned short dn;
        if (r + 1 < nr) {
            w_ptr += HC_LO_W_STR;
            d_ptr += HC_LO_D_STR;
            wn = __ldg(w_ptr);
            dn = __ldg(d_ptr);
        }

        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { t[c] = 0.0f; }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = ((f == 0) ? wq.x : (f == 1) ? wq.y : (f == 2) ? wq.z : wq.w) ^ 0x80808080u;
            const float a0 = bytef<0>(u, B128);
            const float a1 = bytef<1>(u, B128);
            const float a2 = bytef<2>(u, B128);
            const float a3 = bytef<3>(u, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                t[c] = fmaf(a0, x[c][4 * f + 0], t[c]);
                t[c] = fmaf(a1, x[c][4 * f + 1], t[c]);
                t[c] = fmaf(a2, x[c][4 * f + 2], t[c]);
                t[c] = fmaf(a3, x[c][4 * f + 3], t[c]);
            }
        }

        const float df = __half2float(__ushort_as_half(dq));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = df * t[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                ps[(r * NC + c) * NW + s] = v;
            }
        }

        if (r + 1 < nr) {
            wq = wn;
            dq = dn;
        }
    }

    __syncthreads();
    const int nout = nr * NC;
    for (int idx = s; idx < nout; idx += NW) {
        float z = (lane < NW) ? ps[idx * NW + lane] : 0.0f;
#pragma unroll
        for (int off = NW / 2; off > 0; off >>= 1) {
            z += __shfl_xor_sync(0xffffffffu, z, off);
        }
        if (lane == 0) {
            const int m = r0 + idx / NC;
            const int c = idx % NC;
            if constexpr (FUSED) {
                z = __fmul_rn(z, scale);
                if (m < nz) { Z[(int64_t) c * sz + m] = z / (1.0f + expf(-z)); }
            }
            Y[(int64_t) c * sy + m] = z;
        }
    }
}

template <bool FUSED>
static void rp_launch_hc_lo(cudaStream_t stream, const int hc_lo_mode, const char * p,
        const float * X, const int64_t sx, float * Y, const int64_t sy,
        float * Z, const int64_t sz, const int nz, const float scale, const int nc) {
    const uint4 * W = (const uint4 *) p;
    const half  * D = (const half *) (p + HC_LO_W_BYTES);
    auto go = [&](auto ncc) {
        constexpr int NC = decltype(ncc)::value;
        if constexpr (NC <= 4) {
            if (hc_lo_mode == 6) {
                k_hc_lo_reg_soa_1024<NC, FUSED><<<24, 1024, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
                return;
            }
        }
        if constexpr (NC <= 6) {
            if (hc_lo_mode == 7) {
                k_hc_lo_reg_soa_512_bytef<NC, FUSED><<<24, 512, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
                return;
            }
        }
        if ((hc_lo_mode == 3 || hc_lo_mode == 4 || hc_lo_mode == 6 || hc_lo_mode == 7) && NC <= 6) {
            constexpr int B = (NC == 1) ? 4 : (NC <= 5) ? 2 : 1;
            if (hc_lo_mode == 3) {
                k_hc_lo_reg_soa<NC, B, false, FUSED><<<24, 512, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
            } else {
                k_hc_lo_reg_soa<NC, B, true,  FUSED><<<24, 512, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
            }
        } else if (hc_lo_mode == 5) {
            k_hc_lo_soa_g65_bytef<NC, FUSED><<<65, 256, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
        } else if (hc_lo_mode == 2) {
            k_hc_lo_soa_g65<NC, FUSED><<<65, 256, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
        } else if constexpr (NC <= 4) {
            k_hc_lo_soa_g24<16, NC, FUSED><<<24, 512, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
        } else {
            k_hc_lo_soa_g24<8, NC, FUSED><<<24, 256, 0, stream>>>(W, D, X, sx, Y, sy, Z, sz, nz, scale);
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
        default: go(std::integral_constant<int, 8>()); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool rp_run_hc_lo(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const int hc_lo_mode) {
    if (!hc_lo_mode || src0->type != GGML_TYPE_Q8_0 || src0->ne[0] != HC_LO_K || src0->ne[1] != HC_LO_M ||
            src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] != HC_LO_NB1 || uintptr_t(src0->data) % 16 != 0 ||
            dst->ne[0] != HC_LO_M || dst->ne[1] != src1->ne[1] ||
            ggml_cuda_rp_kind(src0->data) != GGML_CUDA_RP_KIND_Q8_0_HC_LO) {
        return false;
    }
    rp_launch_hc_lo<false>(ctx.stream(), hc_lo_mode, (const char *) src0->data,
        (const float *) src1->data, src1->nb[1] / sizeof(float),
        (float *) dst->data, dst->nb[1] / sizeof(float),
        nullptr, 0, 0, 1.0f, (int) src1->ne[1]);
    return true;
}

bool ggml_cuda_hc_lo_rp_mul_mat_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scaled, ggml_tensor * silu) {
    const int hc_lo_mode = ggml_cuda_hc_lo_rp_mode();
    if (!hc_lo_mode || mm == nullptr || scaled == nullptr || silu == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * src0 = mm->src[0], * src1 = mm->src[1];
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING ||
            src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || scaled->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            src0->ne[0] != HC_LO_K || src0->ne[1] != HC_LO_M || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] != HC_LO_NB1 || uintptr_t(src0->data) % 16 != 0 ||
            src0->view_src != nullptr || src0->buffer == nullptr ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_cuda_rp_kind(src0->data) != GGML_CUDA_RP_KIND_Q8_0_HC_LO ||
            src1->ne[0] != HC_LO_K || src1->ne[1] < 1 || src1->ne[1] > 8 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
            scaled->ne[0] != HC_LO_M || scaled->ne[1] != src1->ne[1] ||
            scaled->nb[0] != sizeof(float) || scaled->nb[1] % sizeof(float) != 0 ||
            silu->ne[0] < 0 || silu->ne[0] > HC_LO_M || silu->ne[1] != src1->ne[1] ||
            silu->nb[0] != sizeof(float) || silu->nb[1] % sizeof(float) != 0) {
        return false;
    }
    rp_launch_hc_lo<true>(ctx.stream(), hc_lo_mode, (const char *) src0->data,
        (const float *) src1->data, src1->nb[1] / sizeof(float),
        (float *) scaled->data, scaled->nb[1] / sizeof(float),
        (float *) silu->data, silu->nb[1] / sizeof(float),
        (int) silu->ne[0], ggml_get_op_params_f32(scaled, 0), (int) src1->ne[1]);
    return true;
}


static int ggml_cuda_rp_mode() {
    static const int mode = getenv("GGML_CUDA_RP") ? atoi(getenv("GGML_CUDA_RP")) : 79;
    return mode;
}

bool ggml_cuda_rp_will_handle_q8_4k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int mode = ggml_cuda_rp_mode();
    if (!(mode & 32) || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING) {
        return false;
    }
    return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[0] == 4096 && src0->ne[1] == 2048 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
           src1->ne[0] == 4096 && src1->ne[1] >= 1 && src1->ne[1] <= 8 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           dst->ne[0] == 2048 && dst->ne[1] == src1->ne[1] &&
           src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && uintptr_t(src1->data) % 16 == 0 &&
           dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
           src0->nb[0] == sizeof(block_q8_0) && src0->nb[1] % 16 == 0 &&
           src0->buffer != nullptr && src0->view_src == nullptr &&
           ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           ggml_cuda_rp_is_permuted_kind(src0->data, GGML_CUDA_RP_KIND_Q8_0_R2);
}

void ggml_cuda_rp_permute_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    const int mode = ggml_cuda_rp_mode();
    const int q5_rp = ggml_cuda_q5_rp_mode();
    const int hc_lo_mode = ggml_cuda_hc_lo_rp_mode();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool pre_turing = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_TURING;
    const bool hc_lo_cc_ok = hc_lo_mode && pre_turing;
    ggml_cuda_router_pack_pending(ctx, cgraph);
    if (mode & 4) { ggml_cuda_q8_512_pack_pending(ctx, cgraph); }
    if (mode & 1) { ggml_cuda_hc_up_q6_pack_pending(ctx, cgraph); }
    if (!(mode & (32 | 64 | 128)) && !(q5_rp && pre_turing) && !hc_lo_cc_ok) { return; }
    char * hc_lo_scratch = nullptr;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) { continue; }
        const ggml_tensor * w = n->src[0];
        const bool q8 = (mode & 32) && w->type == GGML_TYPE_Q8_0 && w->ne[0] == 4096 && w->ne[1] == 2048 && w->ne[2] == 1 && w->ne[3] == 1;
        const bool q6 = (mode & 64) && w->type == GGML_TYPE_Q6_K && w->ne[0] == 2048 && w->ne[1] == 248320 && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[1] == 1680;
        const bool q6mtp = (mode & 128) && w->type == GGML_TYPE_Q6_K && w->ne[0] == 2048 && w->ne[1] > 0 && w->ne[1] <= MTP_M && (w->ne[1] % 64) == 0 && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[1] == 1680;
        const bool q5 = pre_turing && ggml_cuda_q5_rp_shape_ok(w, q5_rp);
        const bool q8_hc = hc_lo_cc_ok && w->type == GGML_TYPE_Q8_0 && w->ne[0] == HC_LO_K && w->ne[1] == HC_LO_M && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[0] == sizeof(block_q8_0) && w->nb[1] == HC_LO_NB1 && uintptr_t(w->data) % 16 == 0;
        if (!q8 && !q6 && !q6mtp && !q5 && !q8_hc) { continue; }
        if (w->view_src != nullptr || w->buffer == nullptr) { continue; }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        if (rp_kind.count(w->data)) { continue; }
        if (w->nb[1] % 16 != 0) { rp32_log("pending-nb1 data=%p nb1=%lld\n", w->data, (long long) w->nb[1]); continue; }
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            rp32_log("pending-capture-skip data=%p cap=%lld\n", w->data, (long long) cap); continue;
        }
        if (q5) {
            if (!rp_permute_one_q5<2>(ctx, w)) { rp32_log("pending-q5-fail data=%p\n", w->data); }
        } else if (q6 || q6mtp) {
            if (!rp_permute_one_q6<2>(ctx, w)) { rp32_log("pending-q6-fail data=%p\n", w->data); }
        } else if (q8_hc) {
            if (!rp_permute_one_hc_lo(ctx, w, hc_lo_scratch)) { rp32_log("pending-hc-lo-fail data=%p\n", w->data); }
        } else {
            rp_permute_one<2>(ctx, w);
        }
    }
    if (hc_lo_scratch) { CUDA_CHECK(cudaFree(hc_lo_scratch)); }
}

// Wave 8: streaming global loads (bypass L1/Tex, evict-first in L2) so Q8_0 weight/scale
// streaming never evicts __ldg-cached activations from sm_52's 24 KB RO/Tex cache.
static __device__ __forceinline__ uint4 q8_ro_ldcs_u4(const uint4 * p) {
#ifdef __CUDA_ARCH__
    uint4 v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %4;\n\tld.global.cs.v4.u32 {%0, %1, %2, %3}, [ga];\n\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return *p;
#endif
}

static __device__ __forceinline__ unsigned short q8_ro_ldcs_u16(const half * p) {
#ifdef __CUDA_ARCH__
    unsigned int v;
    asm("{\n\t.reg .u64 ga;\n\t.reg .u16 hv;\n\tcvta.to.global.u64 ga, %1;\n\tld.global.cs.u16 hv, [ga];\n\tcvt.u32.u16 %0, hv;\n\t}"
        : "=r"(v)
        : "l"(p));
    return (unsigned short) v;
#else
    unsigned short v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#endif
}

// Wave 8: zero-xs-smem RO-cache Q8_0 [2048x512] reader on existing q8_512_copies (k_rp_pack_q8_16).
// NR=4, SW=2 -> grid=128, block=64 (64-B W bursts, 4x RO broadcast, <=128 B ps smem, 1 wave).
// NR=2, SW=2 -> grid=256, block=64 (32-B exact W sectors, 2x RO broadcast, <=64 B ps smem, 1 wave).
// KC=1024 keeps active X at 16 KB @ NC=4 (fits 24 KB RO/Tex cache); U=2 pipelines two W/D loads.
template <int NR, int SW, int K, int NC>
__launch_bounds__(32 * SW, 16)
static __global__ void k_rp_mul_q8_16_ro(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy) {
    constexpr int n_blk  = K / 32;
    constexpr int PARTS  = 16 / NR;
    constexpr int Q_STEP = 32 / (2 * NR);
    constexpr int KC     = 1024;
    constexpr int NQ_C   = KC / 32;
    constexpr int Q_CTA  = SW * Q_STEP;
    constexpr int ITERS  = NQ_C / Q_CTA;
    constexpr float B128 = M23 + 128.0f;
    static_assert(NR == 2 || NR == 4, "NR must be 2 or 4");
    static_assert(16 % NR == 0 && K % KC == 0, "layout divisibility");
    static_assert(NQ_C % Q_CTA == 0 && ITERS % 2 == 0, "U=2 chunk tiling");
    static_assert(32 * SW == 64, "minBlocks=16 assumes block=64");
    __shared__ float ps[SW][NC][NR];

    const int lane  = threadIdx.x & 31;
    const int s     = threadIdx.x >> 5;
    const int g     = blockIdx.x / PARTS;
    const int part  = blockIdx.x - g * PARTS;
    const int ml0   = part * NR;
    const int r_loc = lane & (NR - 1);
    const int sub   = (lane / NR) & 1;
    const int q_off = lane / (2 * NR);
    const int ml    = ml0 + r_loc;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const uint4 * Wg = W + (int64_t) g * n_blk * 32 + sub * 16 + ml;
    const half  * Dg = D + (int64_t) g * n_blk * 16 + ml;

    auto accum_v = [&](const uint4 & v, const int q_idx, const float d) {
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = 0.0f;
        const int x_base = q_idx * 8 + sub * 4;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = ((f == 0) ? v.x : (f == 1) ? v.y : (f == 2) ? v.z : v.w) ^ 0x80808080u;
            const float a0 = bytef<0>(u, B128);
            const float a1 = bytef<1>(u, B128);
            const float a2 = bytef<2>(u, B128);
            const float a3 = bytef<3>(u, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = __ldg(&((const float4 *) (X + (int64_t) c * sx))[x_base + f]);
                t[c] = fmaf(a0, xv.x, t[c]);
                t[c] = fmaf(a1, xv.y, t[c]);
                t[c] = fmaf(a2, xv.z, t[c]);
                t[c] = fmaf(a3, xv.w, t[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, t[c], acc[c]);
    };

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int qb = k0 >> 5;
        for (int it = 0; it < ITERS; it += 2) {
            const int q0 = qb + it * Q_CTA + s * Q_STEP + q_off;
            const int q1 = q0 + Q_CTA;
            const uint4 v0 = q8_ro_ldcs_u4(&Wg[q0 * 32]);
            const uint4 v1 = q8_ro_ldcs_u4(&Wg[q1 * 32]);
            const float d0 = __half2float(__ushort_as_half(q8_ro_ldcs_u16(&Dg[q0 * 16])));
            const float d1 = __half2float(__ushort_as_half(q8_ro_ldcs_u16(&Dg[q1 * 16])));
            accum_v(v0, q0, d0);
            accum_v(v1, q1, d1);
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off >= NR; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane < NR) { ps[s][c][lane] = v; }
    }
    __syncthreads();
    if (s == 0 && lane < NR * NC) {
        const int c  = lane / NR;
        const int rl = lane - c * NR;
        float sum = ps[0][c][rl];
#pragma unroll
        for (int j = 1; j < SW; ++j) { sum += ps[j][c][rl]; }
        Y[(int64_t) c * sy + (int64_t) g * 16 + ml0 + rl] = sum;
    }
}

template <int NR, int SW, int K>
static bool rp_run_q8_512_ro(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    if ((M % 16) != 0 || src0->nb[1] % 16 != 0 || uintptr_t(src0->data) % 2 != 0) { return false; }
    auto it = q8_512_copies.find(src0->data);
    if (it == q8_512_copies.end() || it->second.p == nullptr) { return false; }
    const rp_copy & c = it->second;
    cudaStream_t stream = ctx.stream();
    const int64_t sx = src1->nb[1] / sizeof(float), sy = dst->nb[1] / sizeof(float);
    const dim3 grid((unsigned) (M / NR), 1, 1);
    auto go = [&](auto nc, const int first) {
        k_rp_mul_q8_16_ro<NR, SW, K, decltype(nc)::value><<<grid, 32 * SW, 0, stream>>>(
            (const uint4 *) c.p, (const half *) (c.p + c.off_d),
            (const float *) src1->data + first * sx, sx, (float *) dst->data + first * sy, sy);
    };
    auto run = [&](const int n, const int first) {
        switch (n) {
            case 1: go(std::integral_constant<int, 1>(), first); break;
            case 2: go(std::integral_constant<int, 2>(), first); break;
            case 3: go(std::integral_constant<int, 3>(), first); break;
            default: go(std::integral_constant<int, 4>(), first); break;
        }
    };
    const int nc = (int) src1->ne[1];
    if (nc <= 4) {
        run(nc, 0);
    } else {
        run((nc + 1) / 2, 0);
        run(nc / 2, (nc + 1) / 2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Wave 8: zero-xs-smem RO-cache split-row Q8_0 [4096x2048] reader on existing R=2 layout (GGML_CUDA_Q8_4K_FAST=3|4).
// X via uniform 32-lane __ldg broadcast (KC=1024 -> 16 KB @ NC=4 in 24 KB RO/Tex cache);
// W/D via ld.global.cs (no RO/Tex eviction); pure bytef() (0 I2F); REG<=64; 1 barrier total.
template <int S, int KC, int NC>
__launch_bounds__(32 * S, 32 / S)
static __global__ void k_rp_mul_c_split_ro(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy, const int K) {
    constexpr float B128 = M23 + 128.0f;
    constexpr int per = KC / 32 / S;
    static_assert(KC % (32 * S) == 0, "KC must tile 32-weight runs across S warps");
    __shared__ float ps[S][NC][32];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x, r = blockIdx.y; // r in {0,1}
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint4 * w0 = W + (int64_t) g * (K / 16) * 2 * 32 + r * 32 + lane;
    const half  * d0 = D + ((int64_t) g * (K / 32) * 32 + lane) * 2 + r;
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int run_base = k0 >> 5;
        for (int q = s * per; q < (s + 1) * per; ++q) {
            const int run = run_base + q;
            const uint4 v0 = q8_ro_ldcs_u4(&w0[(int64_t) run * 128]);
            const uint4 v1 = q8_ro_ldcs_u4(&w0[(int64_t) run * 128 + 64]);
            const float d  = __half2float(__ushort_as_half(q8_ro_ldcs_u16(&d0[(int64_t) run * 64])));
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) t[c] = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 & v = (h == 0) ? v0 : v1;
                const int x_base = run * 8 + h * 4;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const uint32_t u = ((f == 0) ? v.x : (f == 1) ? v.y : (f == 2) ? v.z : v.w) ^ 0x80808080u;
                    const float a0 = bytef<0>(u, B128);
                    const float a1 = bytef<1>(u, B128);
                    const float a2 = bytef<2>(u, B128);
                    const float a3 = bytef<3>(u, B128);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float4 xv = __ldg(&((const float4 *) (X + (int64_t) c * sx))[x_base + f]);
                        t[c] = fmaf(a0, xv.x, t[c]);
                        t[c] = fmaf(a1, xv.y, t[c]);
                        t[c] = fmaf(a2, xv.z, t[c]);
                        t[c] = fmaf(a3, xv.w, t[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, t[c], acc[c]);
        }
    }
    if constexpr (S > 1) {
#pragma unroll
        for (int c = 0; c < NC; ++c) ps[s][c][lane] = acc[c];
        __syncthreads();
        if (s != 0) { return; }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float z = acc[c];
#pragma unroll
            for (int j = 1; j < S; ++j) z += ps[j][c][lane];
            Y[(int64_t) c * sy + g * 64 + lane * 2 + r] = z;
        }
    } else {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            Y[(int64_t) c * sy + g * 64 + lane * 2 + r] = acc[c];
        }
    }
}

// Wave 9 Patch 3: Q8_0 [4096x2048] R=2 smem-backed kernels (GGML_CUDA_Q8_4K_FAST=5|6, default OFF).
// =5: KC=2048, S=8, grid=(2,32)=64 (r=blockIdx.x, g=blockIdx.y for L2 D+X reuse),
//     SHARED=NC*8192 B (32,768 B @ NC=4 == 96 KiB / 3 -> 3 CTAs/SM, 1 wave), ps aliases xs post-loop,
//     fixed unrolled X loads (no loop/branch), ping-pong v0/v1 prefetch, 5 barriers total (vs 9 in =2).
template <int S, int KC, int NC>
__launch_bounds__(32 * S, 3)
static __global__ void k_rp_mul_c_split_kc2k(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy, const int K) {
    constexpr float B128 = M23 + 128.0f;
    constexpr int per = KC / 32 / S;
    static_assert(KC == 2048 && S == 8, "k_rp_mul_c_split_kc2k expects KC=2048, S=8");
    static_assert(KC / 4 == 2 * 32 * S, "fixed 2x float4 X load per thread");
    static_assert(S * 32 * NC <= KC * NC, "ps must fit inside xs");
    __shared__ __align__(16) float xs[NC][KC];
    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5;
    const int r = blockIdx.x, g = blockIdx.y; // r in {0,1} fastest for L2 D+X sharing
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint4 * w0 = W + (int64_t) g * (K / 16) * 2 * 32 + r * 32 + lane;
    const half  * d0 = D + ((int64_t) g * (K / 32) * 32 + lane) * 2 + r;
    for (int k0 = 0; k0 < K; k0 += KC) {
        {
            float4 x0[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                x0[c] = __ldg(&reinterpret_cast<const float4 *>(X + (int64_t) c * sx + k0)[tid]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                reinterpret_cast<float4 *>(xs[c])[tid] = x0[c];
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                x0[c] = __ldg(&reinterpret_cast<const float4 *>(X + (int64_t) c * sx + k0)[tid + 32 * S]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                reinterpret_cast<float4 *>(xs[c])[tid + 32 * S] = x0[c];
            }
        }
        const int run0 = (k0 >> 5) + s * per;
        const uint4 * wr = w0 + (int64_t) run0 * 128;
        const half  * dr = d0 + (int64_t) run0 * 64;
        uint4 v0 = __ldg(wr);
        __syncthreads();
#pragma unroll 1
        for (int q = 0; q < per; ++q) {
            const uint4 v1 = __ldg(wr + 64);
            const unsigned short dh = __ldg(reinterpret_cast<const unsigned short *>(dr));
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) t[c] = 0.0f;
            const int xq = (s * per + q) * 8;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t u = ((f == 0) ? v0.x : (f == 1) ? v0.y : (f == 2) ? v0.z : v0.w) ^ 0x80808080u;
                const float a0 = bytef<0>(u, B128);
                const float a1 = bytef<1>(u, B128);
                const float a2 = bytef<2>(u, B128);
                const float a3 = bytef<3>(u, B128);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = reinterpret_cast<const float4 *>(xs[c])[xq + f];
                    t[c] = fmaf(a0, xv.x, t[c]);
                    t[c] = fmaf(a1, xv.y, t[c]);
                    t[c] = fmaf(a2, xv.z, t[c]);
                    t[c] = fmaf(a3, xv.w, t[c]);
                }
            }
            if (q + 1 < per) {
                v0 = __ldg(wr + 128);
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t u = ((f == 0) ? v1.x : (f == 1) ? v1.y : (f == 2) ? v1.z : v1.w) ^ 0x80808080u;
                const float a0 = bytef<0>(u, B128);
                const float a1 = bytef<1>(u, B128);
                const float a2 = bytef<2>(u, B128);
                const float a3 = bytef<3>(u, B128);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = reinterpret_cast<const float4 *>(xs[c])[xq + 4 + f];
                    t[c] = fmaf(a0, xv.x, t[c]);
                    t[c] = fmaf(a1, xv.y, t[c]);
                    t[c] = fmaf(a2, xv.z, t[c]);
                    t[c] = fmaf(a3, xv.w, t[c]);
                }
            }
            const float d = __half2float(__ushort_as_half(dh));
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, t[c], acc[c]);
            wr += 128;
            dr += 64;
        }
        __syncthreads();
    }
    float (*ps)[NC][32] = reinterpret_cast<float (*)[NC][32]>(xs);
#pragma unroll
    for (int c = 0; c < NC; ++c) ps[s][c][lane] = acc[c];
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float z = acc[c];
#pragma unroll
        for (int j = 1; j < S; ++j) z += ps[j][c][lane];
        Y[(int64_t) c * sy + g * 64 + lane * 2 + r] = z;
    }
}

// =6: 4-way K-split on K=4096, M=2048 -> grid=(4,2,32)=256 CTAs (ks=blockIdx.x, r=blockIdx.y, g=blockIdx.z),
//     block=256 (S=8), KC=1024, SHARED=NC*5120 B (20,480 B @ NC=4 -> 4 CTAs/SM, 96/wave -> 32 warps/SM),
//     separate bank-conflict-free ps[S][NC][32], ZERO k0 loop, 2 barriers total, ping-pong v0/v1 prefetch,
//     deterministic lock-free last-CTA reduction in L2 tmp + self-resetting flags (no extra kernel launch).
template <int S, int KC, int K_SPLIT, int NC>
__launch_bounds__(32 * S, 32 / S)
static __global__ void k_rp_mul_c_split_k4(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy,
        float * tmp, unsigned int * flags) {
    constexpr float B128 = M23 + 128.0f;
    constexpr int K = KC * K_SPLIT;
    constexpr int per = KC / 32 / S;
    static_assert(KC == 1024 && S == 8 && K_SPLIT == 4, "k_rp_mul_c_split_k4 expects KC=1024, S=8, K_SPLIT=4");
    static_assert(KC / 4 == 32 * S, "fixed 1x float4 X load per thread");
    __shared__ __align__(16) float xs[NC][KC];
    __shared__ float ps[S][NC][32];
    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5;
    const int ks = blockIdx.x, r = blockIdx.y, g = blockIdx.z; // (ks,r) fastest for L2 D+X+tmp reuse
    const int k0 = ks * KC;
    {
        float4 x0[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            x0[c] = __ldg(&reinterpret_cast<const float4 *>(X + (int64_t) c * sx + k0)[tid]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            reinterpret_cast<float4 *>(xs[c])[tid] = x0[c];
        }
    }
    const uint4 * w0 = W + (int64_t) g * (K / 16) * 2 * 32 + r * 32 + lane;
    const half  * d0 = D + ((int64_t) g * (K / 32) * 32 + lane) * 2 + r;
    const int run0 = (k0 >> 5) + s * per;
    const uint4 * wr = w0 + (int64_t) run0 * 128;
    const half  * dr = d0 + (int64_t) run0 * 64;
    uint4 v0 = __ldg(wr);
    __syncthreads();

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < per; ++q) {
        const uint4 v1 = __ldg(wr + 64);
        const unsigned short dh = __ldg(reinterpret_cast<const unsigned short *>(dr));
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = 0.0f;
        const int xq = (s * per + q) * 8;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = ((f == 0) ? v0.x : (f == 1) ? v0.y : (f == 2) ? v0.z : v0.w) ^ 0x80808080u;
            const float a0 = bytef<0>(u, B128);
            const float a1 = bytef<1>(u, B128);
            const float a2 = bytef<2>(u, B128);
            const float a3 = bytef<3>(u, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = reinterpret_cast<const float4 *>(xs[c])[xq + f];
                t[c] = fmaf(a0, xv.x, t[c]);
                t[c] = fmaf(a1, xv.y, t[c]);
                t[c] = fmaf(a2, xv.z, t[c]);
                t[c] = fmaf(a3, xv.w, t[c]);
            }
        }
        if (q + 1 < per) {
            v0 = __ldg(wr + 128);
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint32_t u = ((f == 0) ? v1.x : (f == 1) ? v1.y : (f == 2) ? v1.z : v1.w) ^ 0x80808080u;
            const float a0 = bytef<0>(u, B128);
            const float a1 = bytef<1>(u, B128);
            const float a2 = bytef<2>(u, B128);
            const float a3 = bytef<3>(u, B128);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = reinterpret_cast<const float4 *>(xs[c])[xq + 4 + f];
                t[c] = fmaf(a0, xv.x, t[c]);
                t[c] = fmaf(a1, xv.y, t[c]);
                t[c] = fmaf(a2, xv.z, t[c]);
                t[c] = fmaf(a3, xv.w, t[c]);
            }
        }
        const float d = __half2float(__ushort_as_half(dh));
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, t[c], acc[c]);
        wr += 128;
        dr += 64;
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) ps[s][c][lane] = acc[c];
    __syncthreads();
    if (s != 0) { return; }

    float z[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float sum = acc[c];
#pragma unroll
        for (int j = 1; j < S; ++j) sum += ps[j][c][lane];
        z[c] = sum;
    }

    const int gr = g * 2 + r;
    float * my_tmp = tmp + ((int64_t) gr * K_SPLIT + ks) * (NC * 32);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        my_tmp[c * 32 + lane] = z[c];
    }
    __threadfence();
    __syncwarp();
    int is_last = 0;
    if (lane == 0) {
        is_last = (atomicAdd(&flags[gr], 1u) == (unsigned int) (K_SPLIT - 1)) ? 1 : 0;
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (is_last) {
        const volatile float * base_tmp = tmp + (int64_t) gr * K_SPLIT * (NC * 32);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sum = (ks == 0) ? z[c] : base_tmp[c * 32 + lane];
#pragma unroll
            for (int k_i = 1; k_i < K_SPLIT; ++k_i) {
                sum += (ks == k_i) ? z[c] : base_tmp[k_i * (NC * 32) + c * 32 + lane];
            }
            Y[(int64_t) c * sy + g * 64 + lane * 2 + r] = sum;
        }
        __syncwarp();
        if (lane == 0) {
            flags[gr] = 0u;
        }
    }
}

// Wave 7: split-row bytef Q8_0 [4096x2048] reader on existing R=2 layout (GGML_CUDA_Q8_4K_FAST=1|2).
template <int S, int KC, int NC>
__launch_bounds__(32 * S)
static __global__ void k_rp_mul_c_split(const uint4 * __restrict__ W, const half * __restrict__ D,
        const float * __restrict__ X, const int64_t sx, float * __restrict__ Y, const int64_t sy, const int K) {
    constexpr float B128 = 8388608.0f + 128.0f;
    __shared__ __align__(16) float xs[NC][KC];
    __shared__ float ps[S][32][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x, r = blockIdx.y; // r in {0,1}
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint4 * w0 = W + (int64_t) g * (K / 16) * 2 * 32 + r * 32 + lane;
    const half  * d0 = D + ((int64_t) g * (K / 32) * 32 + lane) * 2 + r;
    constexpr int per = KC / 32 / S;
    for (int k0 = 0; k0 < K; k0 += KC) {
        for (int i = threadIdx.x; i < KC / 4; i += 32 * S) {
#pragma unroll
            for (int c = 0; c < NC; ++c) ((float4 *) xs[c])[i] = ((const float4 *) (X + c * sx + k0))[i];
        }
        __syncthreads();
        for (int q = s * per; q < (s + 1) * per; ++q) {
            const int run = k0 / 32 + q;
            const uint4 v0 = __ldg(&w0[(int64_t) ((run * 2 + 0) * 2) * 32]);
            const uint4 v1 = __ldg(&w0[(int64_t) ((run * 2 + 1) * 2) * 32]);
            const float d  = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(&d0[(int64_t) run * 64]))));
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) t[c] = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 & v = (h == 0) ? v0 : v1;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const uint32_t u = ((f == 0) ? v.x : (f == 1) ? v.y : (f == 2) ? v.z : v.w) ^ 0x80808080u;
                    const float a0 = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)), B128);
                    const float a1 = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)), B128);
                    const float a2 = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)), B128);
                    const float a3 = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)), B128);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float4 xv = ((const float4 *) xs[c])[q * 8 + h * 4 + f];
                        t[c] = fmaf(a0, xv.x, t[c]);
                        t[c] = fmaf(a1, xv.y, t[c]);
                        t[c] = fmaf(a2, xv.z, t[c]);
                        t[c] = fmaf(a3, xv.w, t[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, t[c], acc[c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) ps[s][lane][c] = acc[c];
    __syncthreads();
    if (s != 0) { return; }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float z = acc[c];
#pragma unroll
        for (int j = 1; j < S; ++j) z += ps[j][lane][c];
        Y[c * sy + g * 64 + lane * 2 + r] = z;
    }
}

template <int R, int S, int KC>
static bool rp_run_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int64_t K = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    if (rp_kind.find(src0->data) == rp_kind.end()) {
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
    static const int q8_4k_fast = getenv("GGML_CUDA_Q8_4K_FAST") ? atoi(getenv("GGML_CUDA_Q8_4K_FAST")) : 0;
    static float *        k4_tmp   = nullptr;
    static unsigned int * k4_flags = nullptr;
    static bool           k4_init  = false;
    if (q8_4k_fast == 6 && R == 2 && K == 4096 && M == 2048 && !k4_init) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusActive;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            k4_init = true;
            float *        t_ptr = nullptr;
            unsigned int * f_ptr = nullptr;
            const size_t t_bytes = (size_t) 64 * 4 * 4 * 32 * sizeof(float);
            const size_t f_bytes = (size_t) 64 * sizeof(unsigned int);
            if (cudaMalloc(&t_ptr, t_bytes) == cudaSuccess &&
                cudaMalloc(&f_ptr, f_bytes) == cudaSuccess &&
                cudaMemsetAsync(f_ptr, 0, f_bytes, stream) == cudaSuccess) {
                k4_tmp   = t_ptr;
                k4_flags = f_ptr;
            } else {
                if (t_ptr) { cudaFree(t_ptr); }
                if (f_ptr) { cudaFree(f_ptr); }
            }
        }
    }
    auto go = [&](auto nc, int64_t xoff, int64_t yoff) {
        constexpr int NC = decltype(nc)::value;
        if (q8_4k_fast && R == 2) {
            // Split the R=2 row pair across blockIdx.y=0..1 -> grid=(32,2)=64 CTAs on 24 SMs (eliminates 1.33-wave tail!),
            // zero layout change, pure PRMT+FADD bytef (0 I2F).
            // =1/=2: KC=1024 smem-X; =3/=4: 0 xs smem, RO-X (__ldg) + ld.global.cs W/D, 1 barrier total.
            // =5: KC=2048, S=8, 32 KB smem (ps aliases xs), 1 wave, ping-pong v0/v1, L2 D+X pairing.
            // =6: 4-way K-split, grid=(4,2,32)=256, KC=1024, S=8, 2 barriers, L2 lock-free deterministic reduce.
            dim3 g2(grid.x, 2, 1);
            if (q8_4k_fast == 6 && K == 4096 && M == 2048) {
                if (k4_tmp != nullptr && k4_flags != nullptr) {
                    dim3 g6(4, 2, grid.x);
                    k_rp_mul_c_split_k4<8, 1024, 4, NC><<<g6, 32 * 8, 0, stream>>>(
                        W, D, X + xoff, sx, Y + yoff, sy, k4_tmp, k4_flags);
                } else {
                    dim3 g5(2, grid.x, 1);
                    k_rp_mul_c_split_kc2k<8, 2048, NC><<<g5, 32 * 8, 0, stream>>>(
                        W, D, X + xoff, sx, Y + yoff, sy, (int) K);
                }
            } else if (q8_4k_fast == 5 && (K % 2048) == 0) {
                dim3 g5(2, grid.x, 1);
                k_rp_mul_c_split_kc2k<8, 2048, NC><<<g5, 32 * 8, 0, stream>>>(
                    W, D, X + xoff, sx, Y + yoff, sy, (int) K);
            } else if (q8_4k_fast == 4 && (K % 1024) == 0) {
                k_rp_mul_c_split_ro<4, 1024, NC><<<g2, 32 * 4, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
            } else if (q8_4k_fast == 3 && (K % 1024) == 0) {
                k_rp_mul_c_split_ro<8, 1024, NC><<<g2, 32 * 8, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
            } else if (q8_4k_fast == 2) {
                k_rp_mul_c_split<8, 1024, NC><<<g2, 32 * 8, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
            } else {
                k_rp_mul_c_split<4, 1024, NC><<<g2, 32 * 4, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
            }
        } else {
            k_rp_mul_c<R, S, KC, NC><<<grid, 32*S, 0, stream>>>(W, D, X + xoff, sx, Y + yoff, sy, (int) K);
        }
    };
    static const int rp_wide_q8 = getenv("GGML_CUDA_RP_WIDE") ? atoi(getenv("GGML_CUDA_RP_WIDE")) : 0;
    auto go_q8_wide = [&](auto ncc) {
        constexpr int NC = decltype(ncc)::value;
        if (q8_4k_fast && R == 2) {
            dim3 g2(grid.x, 2, 1);
            if constexpr (NC <= 6) {
                if (q8_4k_fast == 5 && (K % 2048) == 0) {
                    dim3 g5(2, grid.x, 1);
                    k_rp_mul_c_split_kc2k<8, 2048, NC><<<g5, 32 * 8, 0, stream>>>(W, D, X, sx, Y, sy, (int) K);
                    return;
                }
            }
            if (q8_4k_fast == 1) {
                k_rp_mul_c_split<4, 1024, NC><<<g2, 32 * 4, 0, stream>>>(W, D, X, sx, Y, sy, (int) K);
            } else {
                k_rp_mul_c_split<8, 1024, NC><<<g2, 32 * 8, 0, stream>>>(W, D, X, sx, Y, sy, (int) K);
            }
        } else {
            k_rp_mul_c<R, S, KC, NC><<<grid, 32 * S, 0, stream>>>(W, D, X, sx, Y, sy, (int) K);
        }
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
    } else if (rp_wide_q8 && nc <= 8 && (q8_4k_fast == 1 || q8_4k_fast == 2 || q8_4k_fast == 5)) {
        switch (nc) {
            case 5: go_q8_wide(std::integral_constant<int, 5>()); break;
            case 6: go_q8_wide(std::integral_constant<int, 6>()); break;
            case 7: go_q8_wide(std::integral_constant<int, 7>()); break;
            default: go_q8_wide(std::integral_constant<int, 8>()); break;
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
    const int mode = ggml_cuda_rp_mode(); // 1 hc up, 2 q proj, 4 K=2048 M=512, 8 K=512 M=2048, 16 M=64, 32 ssm_out in-place, 64 output Q6_K in-place (LIVE: rep A/B -0.58/-0.92 ms)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (src0->type == GGML_TYPE_Q5_K) {
        const int q5_rp = ggml_cuda_q5_rp_mode();
        const bool is_q5_perm = ggml_cuda_rp_is_permuted_kind(src0->data, 3);
        if (!q5_rp && !is_q5_perm) { return false; }
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING ||
                src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                src1->ne[1] < 1 || src1->ne[1] > 8 ||
                src0->ne[2] != 1 || src0->ne[3] != 1 ||
                src1->ne[2] != 1 || src1->ne[3] != 1 ||
                src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] ||
                src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
                dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
                src0->buffer == nullptr || src0->view_src != nullptr ||
                ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !ggml_cuda_q5_rp_shape_ok(src0, q5_rp)) {
            if (is_q5_perm) {
                GGML_ABORT("mx_rp: permuted Q5_K tensor %p hit unsupported mul_mat (K=%lld M=%lld nc=%lld)",
                    src0->data, (long long) src0->ne[0], (long long) src0->ne[1], (long long) src1->ne[1]);
            }
            return false;
        }
        static const int q5_ns = getenv("GGML_CUDA_Q5_RP_NS") ? atoi(getenv("GGML_CUDA_Q5_RP_NS")) : 8;
        const bool use_f32 = (q5_rp >= 3);
        if (q5_ns == 4) { return rp_run_q5_inplace<2, 4>(ctx, src0, src1, dst, use_f32); }
        return rp_run_q5_inplace<2, 8>(ctx, src0, src1, dst, use_f32);
    }
    const int hc_lo_mode = ggml_cuda_hc_lo_rp_mode();
    if ((!mode && !hc_lo_mode) || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING || (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q6_K) ||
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
        if (K == 2048 && M > 0 && M <= MTP_M && (M % 64) == 0) { return (mode & 128) && rp_run_q6_inplace<2, 8>(ctx, src0, src1, dst); }
        if ((mode & 1) && K == 256 && M == 8192) {
            if (ggml_cuda_hc_up_fast_mode()) { return rp_run_hc_up_q6(ctx, src0, src1, dst); }
            return rp_run<true, 1, 2, 256>(ctx, src0, src1, dst);
        }
        return false;
    }
    if (K == 2048 && M == 8192) { return (mode & 2)  && rp_run<false, 2, 8, 2048>(ctx, src0, src1, dst); }
    static const int q8_512_split = getenv("GGML_CUDA_Q8_512_SPLIT") ? atoi(getenv("GGML_CUDA_Q8_512_SPLIT")) : 0;
    static const int q8_512_ro = getenv("GGML_CUDA_Q8_512_RO") ? atoi(getenv("GGML_CUDA_Q8_512_RO")) : 0;
    if (K == 2048 && M == 512)  {
        if (!(mode & 4)) { return false; }
        if (q8_512_ro == 1) { return rp_run_q8_512_ro<4, 2, 2048>(ctx, src0, src1, dst); }
        if (q8_512_ro == 2) { return rp_run_q8_512_ro<2, 2, 2048>(ctx, src0, src1, dst); }
        if (q8_512_split == 1) { return rp_run_q8_16<8, 2048>(ctx, src0, src1, dst); }
        if (q8_512_split == 2) { return rp_run_q8_16<16, 2048>(ctx, src0, src1, dst); }
        if (q8_512_split == 3) { return rp_run_q8_16_fast<1, 8, 1024, 2048>(ctx, src0, src1, dst); }
        if (q8_512_split == 4) { return rp_run_q8_16_fast<2, 4, 1024, 2048>(ctx, src0, src1, dst); }
        return rp_run<false, 1, 16, 2048>(ctx, src0, src1, dst);
    }
    if (K == 512 && M == 2048)  { return (mode & 8)  && rp_run<false, 1, 8, 512>(ctx, src0, src1, dst); }
    if (K == 2048 && M == 64)   { return (mode & 16) && rp_run<false, 1, 16, 2048>(ctx, src0, src1, dst); }
    // ssm_out/attn_output: in-place route, DEFAULT OFF until the prefill converter hook + quick A/B land together.
    if (K == 4096 && M == 2048) { return (mode & 32) && rp_run_inplace<2, 16, 2048>(ctx, src0, src1, dst); }
    if (K == HC_LO_K && M == HC_LO_M) { return hc_lo_mode && rp_run_hc_lo(ctx, src0, src1, dst, hc_lo_mode); }
    return false;
}

// ---------------- Wave 1: beta_alpha gate matvec (GGML_CUDA_BETA, default 0) ----------------
static constexpr int BETA_JOBS = 64;
static_assert(sizeof(block_q8_0) == 34, "q8_0 block size");

template <int T>
static __device__ __forceinline__ void beta_row_dot(
        const block_q8_0 * wrow, const float * __restrict__ x, const int64_t sx_t,
        const int job, float * acc) {
    const block_q8_0 * b = wrow + (job >> 3) * 8 + (job & 7);
    const float d = __half2float(b->d);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int k = (job >> 3) * QK_K + (job & 7) * 32 + i;
            s += (float) b->qs[i] * x[k + t * sx_t];
        }
        acc[t] += d * s;
    }
}

template <int T, int RPB>
static __global__ void k_beta(
        const block_q8_0 * __restrict__ W, const int64_t row_stride_blocks,
        const float * __restrict__ x, const int64_t sx_t,
        float * __restrict__ dst, const int64_t sd_t, const int M) {
    __shared__ float part[RPB][T][BETA_JOBS];
    const int tid = threadIdx.x;
    const int rloc = tid / BETA_JOBS;
    const int job  = tid % BETA_JOBS;
    const int row  = blockIdx.x * RPB + rloc;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    if (row < M) {
        beta_row_dot<T>(W + row * row_stride_blocks, x, sx_t, job, acc);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) part[rloc][t][job] = acc[t];
    __syncthreads();
    if (job < 32) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = part[rloc][t][job] + part[rloc][t][job + 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (job == 0 && row < M) dst[row + t * sd_t] = v;
        }
    }
}

// Wave 10: coalesced vectorized Q8_0 [2048, 64] beta_alpha gate matvec (GGML_CUDA_BETA=2, default OFF).
// Leaves GGML_CUDA_BETA=0/1 and GGML_CUDA_BETA_RPB=1|4 untouched; supports NC=1..8 (matches gdn_pre_match T=1..8).
// Always launches grid=64 (RPB=1, optimal ceil(64/24)=3 rows/SM on GM200) regardless of GGML_CUDA_BETA_RPB default.
// Stages the 2,176-B Q8_0 row coalesced into sm_w, reads via 9 LDS.U32 + __funnelshift_r + bytef() (0 I2F),
// loads X via batched __ldg float4, and preserves exact k_beta<T,1> fmaf + reduction order (bit-exact).
template <int T, int ALIGN>
__launch_bounds__(64 * (T <= 4 ? T : 4), 3)
static __global__ void k_beta_vec(
        const block_q8_0 * __restrict__ W, const int64_t row_stride_blocks,
        const float * __restrict__ x, const int64_t sx_t,
        float * __restrict__ dst, const int64_t sd_t, const int M) {
    constexpr int TC      = (T <= 4) ? T : 4;
    constexpr int NT      = 64 * TC;
    constexpr int PASSES  = (T + TC - 1) / TC; // 1 for T<=4, 2 for T=5..8
    constexpr int BATCH   = (PASSES == 1) ? 4 : 2;
    constexpr int ROW_B   = 64 * 34;           // 2176 B
    constexpr int ROW_U32 = ROW_B / 4;         // 544 uint32_t
    constexpr int ROW_U4  = ROW_B / 16;        // 136 uint4
    constexpr float B128  = M23 + 128.0f;
    static_assert(T >= 1 && T <= 8, "k_beta_vec supports T=1..8");
    static_assert(ALIGN == 16 || ALIGN == 4 || ALIGN == 2, "ALIGN must be 16, 4, or 2");
    static_assert(sizeof(block_q8_0) == 34, "q8_0 block size");

    __shared__ __align__(16) uint32_t sm_w[ROW_U32];
    __shared__ float part[T][BETA_JOBS];

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (row >= M) { return; }

    const block_q8_0 * wrow = W + (int64_t) row * row_stride_blocks;
    if constexpr (ALIGN == 16) {
        constexpr int ITERS = (ROW_U4 + NT - 1) / NT;
        const uint4 * w4 = reinterpret_cast<const uint4 *>(wrow);
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const int i = k * NT + tid;
            if (k + 1 < ITERS || i < ROW_U4) {
                const uint4 v = w4[i];
                sm_w[4 * i + 0] = v.x;
                sm_w[4 * i + 1] = v.y;
                sm_w[4 * i + 2] = v.z;
                sm_w[4 * i + 3] = v.w;
            }
        }
    } else if constexpr (ALIGN == 4) {
        constexpr int ITERS = (ROW_U32 + NT - 1) / NT;
        const uint32_t * w32 = reinterpret_cast<const uint32_t *>(wrow);
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const int i = k * NT + tid;
            if (k + 1 < ITERS || i < ROW_U32) {
                sm_w[i] = w32[i];
            }
        }
    } else {
        constexpr int ITERS = (ROW_U32 + NT - 1) / NT;
        const uint16_t * w16 = reinterpret_cast<const uint16_t *>(wrow);
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const int i = k * NT + tid;
            if (k + 1 < ITERS || i < ROW_U32) {
                sm_w[i] = uint32_t(w16[2 * i + 0]) | (uint32_t(w16[2 * i + 1]) << 16);
            }
        }
    }
    __syncthreads();

    const int job    = tid & 63;
    const int t0     = tid >> 6; // 0..TC-1 (warp-uniform)
    const int is_odd = job & 1;
    const uint32_t * wp = sm_w + ((job * 17) >> 1);
    uint32_t raw[9];
#pragma unroll
    for (int f = 0; f < 9; ++f) {
        raw[f] = wp[f];
    }
    const unsigned short d_bits = (unsigned short) (is_odd ? (raw[0] >> 16) : (raw[0] & 0xFFFFu));
    union { unsigned short u; half h; } d_pun;
    d_pun.u = d_bits;
    const float d = __half2float(d_pun.h);

    float s[PASSES];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) { s[p] = 0.0f; }

#pragma unroll
    for (int f0 = 0; f0 < 8; f0 += BATCH) {
        float4 xv[PASSES][BATCH];
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int t = t0 + p * TC;
            if (p == 0 || t < T) {
                const float4 * xp4 = reinterpret_cast<const float4 *>(x + (int64_t) t * sx_t) + job * 8 + f0;
#pragma unroll
                for (int j = 0; j < BATCH; ++j) {
                    xv[p][j] = __ldg(xp4 + j);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < BATCH; ++j) {
            const int f = f0 + j;
            const uint32_t q4 = is_odd ? raw[f + 1] : __funnelshift_r(raw[f], raw[f + 1], 16);
            const uint32_t u  = q4 ^ 0x80808080u;
            const float w0 = bytef<0>(u, B128);
            const float w1 = bytef<1>(u, B128);
            const float w2 = bytef<2>(u, B128);
            const float w3 = bytef<3>(u, B128);
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int t = t0 + p * TC;
                if (p == 0 || t < T) {
                    s[p] = fmaf(w0, xv[p][j].x, s[p]);
                    s[p] = fmaf(w1, xv[p][j].y, s[p]);
                    s[p] = fmaf(w2, xv[p][j].z, s[p]);
                    s[p] = fmaf(w3, xv[p][j].w, s[p]);
                }
            }
        }
    }

#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int t = t0 + p * TC;
        if (p == 0 || t < T) {
            part[t][job] = 0.0f + d * s[p];
        }
    }
    __syncthreads();

    if (job < 32) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int t = t0 + p * TC;
            if (p == 0 || t < T) {
                float v = part[t][job] + part[t][job + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (job == 0) {
                    dst[row + (int64_t) t * sd_t] = v;
                }
            }
        }
    }
}

bool ggml_cuda_beta_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int mode = getenv("GGML_CUDA_BETA") ? atoi(getenv("GGML_CUDA_BETA")) : 0;
    static const int rpb  = getenv("GGML_CUDA_BETA_RPB") ? atoi(getenv("GGML_CUDA_BETA_RPB")) : 4;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int max_nc = (mode == 2) ? 8 : 4;
    if (!mode || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING || src0->type != GGML_TYPE_Q8_0 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[0] != 2048 || src0->ne[1] != 64 ||
            src1->ne[1] < 1 || src1->ne[1] > max_nc || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
            src0->nb[1] % sizeof(block_q8_0) != 0 || uintptr_t(src0->data) % 2 != 0 ||
            src0->buffer == nullptr || src0->view_src != nullptr ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int M = (int) src0->ne[1];
    const int64_t row_stride_blocks = (int64_t) (src0->nb[1] / sizeof(block_q8_0));
    const float * xp = (const float *) src1->data;    const int64_t sx_t = src1->nb[1] / sizeof(float);
    float *       op = (float *) dst->data;           const int64_t sd_t = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    if (mode == 2) {
        const bool al16 = (uintptr_t(src0->data) % 16 == 0) && ((row_stride_blocks & 7) == 0);
        const bool al4  = (uintptr_t(src0->data) % 4  == 0) && ((row_stride_blocks & 1) == 0);
        auto go_vec = [&](auto nc) {
            constexpr int T  = decltype(nc)::value;
            constexpr int TC = (T <= 4) ? T : 4;
            if (al16) {
                k_beta_vec<T, 16><<<M, 64 * TC, 0, stream>>>((const block_q8_0 *) src0->data, row_stride_blocks, xp, sx_t, op, sd_t, M);
            } else if (al4) {
                k_beta_vec<T, 4><<<M, 64 * TC, 0, stream>>>((const block_q8_0 *) src0->data, row_stride_blocks, xp, sx_t, op, sd_t, M);
            } else {
                k_beta_vec<T, 2><<<M, 64 * TC, 0, stream>>>((const block_q8_0 *) src0->data, row_stride_blocks, xp, sx_t, op, sd_t, M);
            }
        };
        switch (src1->ne[1]) {
            case 1: go_vec(std::integral_constant<int, 1>()); break;
            case 2: go_vec(std::integral_constant<int, 2>()); break;
            case 3: go_vec(std::integral_constant<int, 3>()); break;
            case 4: go_vec(std::integral_constant<int, 4>()); break;
            case 5: go_vec(std::integral_constant<int, 5>()); break;
            case 6: go_vec(std::integral_constant<int, 6>()); break;
            case 7: go_vec(std::integral_constant<int, 7>()); break;
            default: go_vec(std::integral_constant<int, 8>()); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    auto go = [&](auto nc) {
        constexpr int T = decltype(nc)::value;
        if (rpb == 4) {
            k_beta<T, 4><<<(M + 3)/4, 4*BETA_JOBS, 0, stream>>>((const block_q8_0 *) src0->data, row_stride_blocks, xp, sx_t, op, sd_t, M);
        } else {
            k_beta<T, 1><<<M, BETA_JOBS, 0, stream>>>((const block_q8_0 *) src0->data, row_stride_blocks, xp, sx_t, op, sd_t, M);
        }
    };
    switch (src1->ne[1]) {
        case 1: go(std::integral_constant<int, 1>()); break;
        case 2: go(std::integral_constant<int, 2>()); break;
        case 3: go(std::integral_constant<int, 3>()); break;
        default: go(std::integral_constant<int, 4>()); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------- Wave 1: MoE router rp-F32 (GGML_CUDA_ROUTER, default 0; stride fixed!) ----------------
template <int R>
static __global__ void k_rp_pack_f32(const float * __restrict__ src, const int64_t nb1_f32, const int K, const int M, uint4 * __restrict__ W) {
    const int n_word = K/4;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) M*n_word; i += (int64_t) gridDim.x*blockDim.x) {
        const int m = int(i / n_word), j = int(i - (int64_t) m*n_word);
        const int g = m/(32*R), lane = (m % (32*R))/R, r = m % R;
        const float4 v = ((const float4 *) (src + (int64_t) m*nb1_f32))[j];
        W[((int64_t) g*n_word*R + j*R + r)*32 + lane] =
            make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w));
    }
}

template <int R, int NC>
static __device__ __forceinline__ void rp_fma2(float (&acc)[R][NC], const uint4 (&v)[2][R], const float * __restrict__ xs, const int KB, const int q) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 x0 = ((const float4 *) (xs + c*KB))[q*2];
        const float4 x1 = ((const float4 *) (xs + c*KB))[q*2 + 1];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r][c] += __uint_as_float(v[0][r].x)*x0.x; acc[r][c] += __uint_as_float(v[0][r].y)*x0.y;
            acc[r][c] += __uint_as_float(v[0][r].z)*x0.z; acc[r][c] += __uint_as_float(v[0][r].w)*x0.w;
            acc[r][c] += __uint_as_float(v[1][r].x)*x1.x; acc[r][c] += __uint_as_float(v[1][r].y)*x1.y;
            acc[r][c] += __uint_as_float(v[1][r].z)*x1.z; acc[r][c] += __uint_as_float(v[1][r].w)*x1.w;
        }
    }
}

template <int R, int S, int K, int KS, int NC>
__launch_bounds__(32*S)
static __global__ void k_rp_mul_f32(const uint4 * __restrict__ W, const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy) {
    constexpr int NW  = K/4;
    constexpr int KB  = K/KS;
    constexpr int NWB = KB/4;
    __shared__ __align__(16) float xs[NC*KB];
    __shared__ float ps[S][32*R][NC];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = blockIdx.x, ks = blockIdx.y;
    for (int i = threadIdx.x; i < KB/4; i += 32*S) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { ((float4 *) (xs + c*KB))[i] = ((const float4 *) (X + c*sx + ks*KB))[i]; }
    }
    __syncthreads();
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }
    const uint4 * w0 = W + (int64_t) g*NW*R*32 + lane;
    constexpr int per = NWB/2/S;
    static_assert(NWB/2 % S == 0, "warp K-ranges must tile the block's word range exactly");
    for (int q = s*per; q < (s + 1)*per; ++q) {
        uint4 v[2][R];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int r = 0; r < R; ++r) { v[h][r] = w0[((int64_t) (ks*NWB + q*2 + h)*R + r)*32]; }
        }
        rp_fma2<R, NC>(acc, v, xs, KB, q);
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
        for (int c = 0; c < NC; ++c) {
            if constexpr (KS > 1) { atomicAdd(&Y[c*sy + g*32*R + lane*R + r], acc[r][c]); }
            else                  {          Y[c*sy + g*32*R + lane*R + r]      =  acc[r][c]; }
        }
    }
}

static size_t router_budget = (size_t) (getenv("GGML_CUDA_ROUTER_MIB") ? atoi(getenv("GGML_CUDA_ROUTER_MIB")) : 84) << 20;
static std::unordered_map<const void *, char *> router_copies;

static void ggml_cuda_router_pack_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    static const int on = getenv("GGML_CUDA_ROUTER") ? atoi(getenv("GGML_CUDA_ROUTER")) : 0;
    // Modes >= 2 read the original row-major F32 tensor in place (0 extra VRAM, no pack).
    if (on != 1) { return; }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING) { return; }
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) { continue; }
        const ggml_tensor * w = n->src[0];
        if (w->type != GGML_TYPE_F32 || w->ne[0] != 2048 || w->ne[1] != 256 || w->ne[2] != 1 || w->ne[3] != 1) { continue; }
        if (w->view_src != nullptr || w->buffer == nullptr) { continue; }
        if (w->nb[0] != sizeof(float) || w->nb[1] % 16 != 0 || uintptr_t(w->data) % 16 != 0) { continue; }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) { continue; }
        if (router_copies.find(w->data) != router_copies.end()) { continue; }
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) { continue; }
        char * p = nullptr;
        const size_t bytes = (size_t) w->ne[0] * w->ne[1] * sizeof(float);
        if (bytes <= router_budget && cudaMalloc(&p, bytes) == cudaSuccess) {
            router_budget -= bytes;
            k_rp_pack_f32<1><<<256, 256, 0, stream>>>((const float *) w->data, (int64_t) (w->nb[1] / sizeof(float)),
                (int) w->ne[0], (int) w->ne[1], (uint4 *) p);
            CUDA_CHECK(cudaGetLastError());
        } else {
            (void) cudaGetLastError();
            p = nullptr;
        }
        router_copies.emplace(w->data, p);
    }
}

// Streaming global load (bypass L1/Tex, evict-first in L2) so weight streaming in
// k_router_f32_sw_ro never evicts __ldg-cached activations from sm_52's 24 KB RO/Tex cache.
static __device__ __forceinline__ float4 router_ldcs_f4(const float4 * p) {
    float4 v;
    asm("{\n\t.reg .u64 ga;\n\tcvta.to.global.u64 ga, %4;\n\tld.global.cs.v4.f32 {%0, %1, %2, %3}, [ga];\n\t}"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p));
    return v;
}

// Wave 5 in-place coalesced F32 matvec (GGML_CUDA_ROUTER=2/3):
// Reads row-major F32 weights directly as coalesced float4 (512 B/warp LDG.E.128).
// Zero 84 MiB copy, zero cudaMemsetAsync, zero atomicAdd, zero reduction __syncthreads().
// Because 1 float4 weight maps 1:1 to 1 float4 activation (unlike BF16's 1:2),
// linear float4 xs[NC][KB/4] is already bank-conflict-free on STS.128 and LDS.128 on sm_52.
// Issues U=2 float4 loads per warp iteration for higher DRAM MLP.
template <int WPB, int R, int KB, int NC>
__launch_bounds__(32 * WPB)
static __global__ void k_router_f32_inplace(
        const float4 * __restrict__ W, const int64_t row_stride_f4,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        const int K, const int M) {
    constexpr int NT  = 32 * WPB;
    constexpr int NWB = KB / 4;
    static_assert(KB % 256 == 0, "KB must be a multiple of 256 (2 float4s per lane per iter)");
    __shared__ __align__(16) float4 xs[NC][NWB];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int row  = (blockIdx.x * WPB + s) * R;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    for (int k0 = 0; k0 < K; k0 += KB) {
        for (int i = threadIdx.x; i < NWB; i += NT) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                xs[c][i] = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
            }
        }
        __syncthreads();

        const int wu0 = k0 >> 2;
        for (int it = 0; it < NWB / 64; ++it) {
            const int p0 = it * 64 + lane;
            const int p1 = p0 + 32;
            float4 w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r < M) {
                    const float4 * Wr = W + (int64_t) (row + r) * row_stride_f4 + wu0;
                    w0[r] = Wr[p0];
                    w1[r] = Wr[p1];
                } else {
                    w0[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    w1[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 x0 = xs[c][p0];
                const float4 x1 = xs[c][p1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][c] = fmaf(w0[r].x, x0.x, acc[r][c]);
                    acc[r][c] = fmaf(w0[r].y, x0.y, acc[r][c]);
                    acc[r][c] = fmaf(w0[r].z, x0.z, acc[r][c]);
                    acc[r][c] = fmaf(w0[r].w, x0.w, acc[r][c]);
                    acc[r][c] = fmaf(w1[r].x, x1.x, acc[r][c]);
                    acc[r][c] = fmaf(w1[r].y, x1.y, acc[r][c]);
                    acc[r][c] = fmaf(w1[r].z, x1.z, acc[r][c]);
                    acc[r][c] = fmaf(w1[r].w, x1.w, acc[r][c]);
                }
            }
        }
        if (k0 + KB < K) { __syncthreads(); }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row + r < M) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[r][c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
                if (lane == 0) { Y[(int64_t) c * sy + row + r] = v; }
            }
        }
    }
}

// Wave 5 split-warp RO-cache F32 matvec (GGML_CUDA_ROUTER=4):
// SW warps cooperate on 1 row (grid=M=256, 1 wave on 24 SMs at 10-11 CTAs/SM -> 20-22 warps/SM).
// Reads X via __ldg (KB=1024 -> 16 KB @ NC=4 fits sm_52 24 KB RO/Tex cache shared by all CTAs on an SM)
// and streams W via ld.global.cs.v4.f32 (zero X smem staging, 32 B smem, 1 barrier total).
template <int SW, int KB, int NC, bool USE_CS = true>
__launch_bounds__(32 * SW)
static __global__ void k_router_f32_sw_ro(
        const float4 * __restrict__ W, const int64_t row_stride_f4,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        const int K, const int M) {
    constexpr int NWB  = KB / 4;
    constexpr int STEP = 32 * SW * 2;
    static_assert(KB % (128 * SW * 2) == 0, "KB must tile 2 float4s per lane per K-tile");
    static_assert(NWB % STEP == 0, "NWB must be a multiple of STEP");
    __shared__ float ps[SW][NC];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int row  = blockIdx.x;
    if (row >= M) { return; }

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    const float4 * W_row = W + (int64_t) row * row_stride_f4;
    for (int k0 = 0; k0 < K; k0 += KB) {
        const int k0_f4 = k0 >> 2;
        for (int base = 0; base < NWB; base += STEP) {
            const int p0 = k0_f4 + base + s * 32 + lane;
            const int p1 = p0 + 32 * SW;
            const float4 w0 = USE_CS ? router_ldcs_f4(&W_row[p0]) : __ldg(&W_row[p0]);
            const float4 w1 = USE_CS ? router_ldcs_f4(&W_row[p1]) : __ldg(&W_row[p1]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 * Xc = (const float4 *) (X + (int64_t) c * sx);
                const float4 x0 = __ldg(&Xc[p0]);
                const float4 x1 = __ldg(&Xc[p1]);
                acc[c] = fmaf(w0.x, x0.x, acc[c]);
                acc[c] = fmaf(w0.y, x0.y, acc[c]);
                acc[c] = fmaf(w0.z, x0.z, acc[c]);
                acc[c] = fmaf(w0.w, x0.w, acc[c]);
                acc[c] = fmaf(w1.x, x1.x, acc[c]);
                acc[c] = fmaf(w1.y, x1.y, acc[c]);
                acc[c] = fmaf(w1.z, x1.z, acc[c]);
                acc[c] = fmaf(w1.w, x1.w, acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
        if (lane == 0) { ps[s][c] = v; }
    }
    __syncthreads();
    if (s == 0 && lane < NC) {
        float v = ps[0][lane];
#pragma unroll
        for (int j = 1; j < SW; ++j) { v += ps[j][lane]; }
        Y[(int64_t) lane * sy + row] = v;
    }
}

bool ggml_cuda_router_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int on = getenv("GGML_CUDA_ROUTER") ? atoi(getenv("GGML_CUDA_ROUTER")) : 0;
    static const int ks_env = getenv("GGML_CUDA_ROUTER_KS") ? atoi(getenv("GGML_CUDA_ROUTER_KS")) : 1;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!on || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING || src0->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[1] < 1 || src1->ne[1] > ((on >= 2 && getenv("GGML_CUDA_D4_T5") && atoi(getenv("GGML_CUDA_D4_T5")) != 0) ? 5 : 4) || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || src0->buffer == nullptr || src0->view_src != nullptr ||
            src0->nb[0] != sizeof(float) || src0->nb[1] % 16 != 0 || uintptr_t(src0->data) % 16 != 0 ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1];
    if (K != 2048 || M != 256 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != src1->ne[1]) { return false; }
    cudaStream_t stream = ctx.stream();
    const int64_t sx = src1->nb[1]/sizeof(float), sy = dst->nb[1]/sizeof(float);
    if (on >= 2) {
        if (on > 4) { return false; }
        const float4 * W = (const float4 *) src0->data;
        const int64_t row_stride_f4 = (int64_t) (src0->nb[1] / 16);
        const float * X = (const float *) src1->data;
        float * Y = (float *) dst->data;
        auto go_ip = [&](auto nc) {
            constexpr int NC = decltype(nc)::value;
            if (on == 2) {
                k_router_f32_inplace<4, 1, 1024, NC><<<(unsigned) ((M + 3) / 4), 128, 0, stream>>>(
                    W, row_stride_f4, X, sx, Y, sy, (int) K, (int) M);
            } else if (on == 3) {
                k_router_f32_inplace<2, 1, 1024, NC><<<(unsigned) ((M + 1) / 2), 64, 0, stream>>>(
                    W, row_stride_f4, X, sx, Y, sy, (int) K, (int) M);
            } else {
                static const int router_cs = getenv("GGML_CUDA_ROUTER_CS") ? atoi(getenv("GGML_CUDA_ROUTER_CS")) : 1;
                if (router_cs) {
                    k_router_f32_sw_ro<2, 1024, NC, true><<<(unsigned) M, 64, 0, stream>>>(
                        W, row_stride_f4, X, sx, Y, sy, (int) K, (int) M);
                } else {
                    k_router_f32_sw_ro<2, 1024, NC, false><<<(unsigned) M, 64, 0, stream>>>(
                        W, row_stride_f4, X, sx, Y, sy, (int) K, (int) M);
                }
            }
        };
        switch (src1->ne[1]) {
            case 1: go_ip(std::integral_constant<int, 1>()); break;
            case 2: go_ip(std::integral_constant<int, 2>()); break;
            case 3: go_ip(std::integral_constant<int, 3>()); break;
            case 4: go_ip(std::integral_constant<int, 4>()); break;
            default: go_ip(std::integral_constant<int, 5>()); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    auto it = router_copies.find(src0->data);
    // Pre-capture packer owns all cudaMalloc + k_rp_pack_f32 work. If missing, fall back safely
    // (never allocate or pack inside mul_mat / capture); if already packed, reading inside capture is safe.
    if (it == router_copies.end() || it->second == nullptr) { return false; }
    constexpr int R = 1, S = 16;
    auto go = [&](auto nc) {
        auto ks_go = [&](auto ks) {
            constexpr int KSv = decltype(ks)::value;
            if (KSv > 1) {
                for (int64_t i = 0; i < src1->ne[1]; ++i) { CUDA_CHECK(cudaMemsetAsync((float *) dst->data + i*sy, 0, (size_t) M*sizeof(float), stream)); }
            }
            const dim3 grid((unsigned) (M/(32*R)), KSv, 1);
            k_rp_mul_f32<R, S, 2048, KSv, decltype(nc)::value><<<grid, 32*S, 0, stream>>>(
                (const uint4 *) it->second, (const float *) src1->data, sx, (float *) dst->data, sy);
        };
        switch (ks_env) {
            case 2: ks_go(std::integral_constant<int, 2>()); break;
            case 4: ks_go(std::integral_constant<int, 4>()); break;
            default: ks_go(std::integral_constant<int, 1>());
        }
    };
    switch (src1->ne[1]) {
        case 1: go(std::integral_constant<int, 1>()); break;
        case 2: go(std::integral_constant<int, 2>()); break;
        case 3: go(std::integral_constant<int, 3>()); break;
        default: go(std::integral_constant<int, 4>()); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------- Wave 3: vectorized exact sm_52 BF16 matvec (GGML_CUDA_BF16_RP, default 0) ----------------
// Reads original row-major BF16 weights in place (zero duplication, zero extra VRAM) as coalesced uint4
// (8 BF16/word, 512 B/warp). Exact BF16->FP32 conversion via bit shift (u << 16) and mask (u & 0xFFFF0000u).
// Even/odd float4 split staging xs0/xs1 eliminates stride-8 shared-memory bank conflicts on LDS.128.
template <int WPB, int R, int KB, int NC>
__launch_bounds__(32 * WPB)
static __global__ void k_bf16_mv(
        const uint4 * __restrict__ W, const int64_t row_stride_u4,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        const int K, const int M) {
    constexpr int NT = 32 * WPB;
    static_assert(KB % 512 == 0, "KB must be a multiple of 512");
    __shared__ __align__(16) float4 xs0[NC][KB / 8];
    __shared__ __align__(16) float4 xs1[NC][KB / 8];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int row  = (blockIdx.x * WPB + s) * R;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[r][c] = 0.0f; }
    }

    for (int k0 = 0; k0 < K; k0 += KB) {
        for (int i = threadIdx.x; i < KB / 4; i += NT) {
            const int  half_i = i >> 1;
            const bool odd    = (i & 1) != 0;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
                if (odd) { xs1[c][half_i] = xv; }
                else     { xs0[c][half_i] = xv; }
            }
        }
        __syncthreads();

        const int wu0 = k0 >> 3;
        for (int it = 0; it < KB / 256; ++it) {
            const int p = it * 32 + lane;
            uint4 w[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[r] = (row + r < M) ? W[(int64_t) (row + r) * row_stride_u4 + wu0 + p] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 x0 = xs0[c][p];
                const float4 x1 = xs1[c][p];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][c] = fmaf(__uint_as_float(w[r].x << 16),         x0.x, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].x & 0xFFFF0000u), x0.y, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].y << 16),         x0.z, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].y & 0xFFFF0000u), x0.w, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].z << 16),         x1.x, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].z & 0xFFFF0000u), x1.y, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].w << 16),         x1.z, acc[r][c]);
                    acc[r][c] = fmaf(__uint_as_float(w[r].w & 0xFFFF0000u), x1.w, acc[r][c]);
                }
            }
        }
        if (k0 + KB < K) { __syncthreads(); }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row + r < M) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[r][c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
                if (lane == 0) { Y[(int64_t) c * sy + row + r] = v; }
            }
        }
    }
}

// Split-warp BF16 matvec for small M (e.g. indexer.k_proj M=128): SW=4 warps split each row -> grid=M blocks.
// Reuses xs0 storage for the final 4-warp reduction so smem stays exactly 16384 B at NC=4, KB=1024
// (fits 6 blocks/SM on sm_52 96 KB smem -> all 128 blocks resident in 1 wave).
template <int SW, int KB, int NC>
__launch_bounds__(32 * SW)
static __global__ void k_bf16_mv_sw(
        const uint4 * __restrict__ W, const int64_t row_stride_u4,
        const float * __restrict__ X, const int64_t sx,
        float * __restrict__ Y, const int64_t sy,
        const int K, const int M) {
    constexpr int NT = 32 * SW;
    static_assert(KB == 32 * SW * 8, "one uint4 per lane per chunk");
    __shared__ __align__(16) float4 xs0[NC][KB / 8];
    __shared__ __align__(16) float4 xs1[NC][KB / 8];

    const int lane = threadIdx.x & 31;
    const int s    = threadIdx.x >> 5;
    const int row  = blockIdx.x;
    if (row >= M) { return; }

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    const uint4 * W_row = W + (int64_t) row * row_stride_u4;
    const int p = s * 32 + lane;
    for (int k0 = 0; k0 < K; k0 += KB) {
        for (int i = threadIdx.x; i < KB / 4; i += NT) {
            const int  half_i = i >> 1;
            const bool odd    = (i & 1) != 0;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xv = ((const float4 *) (X + (int64_t) c * sx + k0))[i];
                if (odd) { xs1[c][half_i] = xv; }
                else     { xs0[c][half_i] = xv; }
            }
        }
        __syncthreads();

        const uint4 w = W_row[(k0 >> 3) + p];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 x0 = xs0[c][p];
            const float4 x1 = xs1[c][p];
            acc[c] = fmaf(__uint_as_float(w.x << 16),         x0.x, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.x & 0xFFFF0000u), x0.y, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.y << 16),         x0.z, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.y & 0xFFFF0000u), x0.w, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.z << 16),         x1.x, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.z & 0xFFFF0000u), x1.y, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.w << 16),         x1.z, acc[c]);
            acc[c] = fmaf(__uint_as_float(w.w & 0xFFFF0000u), x1.w, acc[c]);
        }
        __syncthreads();
    }

    float * ps = (float *) xs0;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
        if (lane == 0) { ps[s * NC + c] = v; }
    }
    __syncthreads();
    if (s == 0 && lane < NC) {
        float v = ps[lane];
#pragma unroll
        for (int j = 1; j < SW; ++j) { v += ps[j * NC + lane]; }
        Y[(int64_t) lane * sy + row] = v;
    }
}

bool ggml_cuda_bf16_rp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const int on = getenv("GGML_CUDA_BF16_RP") ? atoi(getenv("GGML_CUDA_BF16_RP")) : 0;
    if (!on) { return false; }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING ||
            src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->ne[1] < 1 || src1->ne[1] > ((getenv("GGML_CUDA_D4_T5") && atoi(getenv("GGML_CUDA_D4_T5")) != 0) ? 5 : 4) ||
            src0->ne[0] < 1024 || (src0->ne[0] % 1024) != 0 ||
            dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] || src1->ne[0] != src0->ne[0] ||
            src0->nb[0] != 2 || src0->nb[1] % 16 != 0 || uintptr_t(src0->data) % 16 != 0 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || uintptr_t(src1->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
            src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int nc = (int) src1->ne[1];
    const uint4 * W = (const uint4 *) src0->data;
    const int64_t row_stride_u4 = (int64_t) (src0->nb[1] / 16);
    const float * X = (const float *) src1->data;
    const int64_t sx = (int64_t) (src1->nb[1] / sizeof(float));
    float * Y = (float *) dst->data;
    const int64_t sy = (int64_t) (dst->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();

    auto go = [&](auto ncc) {
        constexpr int NC = decltype(ncc)::value;
        if (M <= 256) {
            k_bf16_mv_sw<4, 1024, NC><<<(unsigned) M, 128, 0, stream>>>(W, row_stride_u4, X, sx, Y, sy, K, M);
        } else if (M <= 512) {
            k_bf16_mv<4, 1, 512, NC><<<(unsigned) ((M + 3) / 4), 128, 0, stream>>>(W, row_stride_u4, X, sx, Y, sy, K, M);
        } else {
            k_bf16_mv<8, 2, 1024, NC><<<(unsigned) ((M + 15) / 16), 256, 0, stream>>>(W, row_stride_u4, X, sx, Y, sy, K, M);
        }
    };
    switch (nc) {
        case 1: go(std::integral_constant<int, 1>()); break;
        case 2: go(std::integral_constant<int, 2>()); break;
        case 3: go(std::integral_constant<int, 3>()); break;
        case 4: go(std::integral_constant<int, 4>()); break;
        default: go(std::integral_constant<int, 5>()); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

