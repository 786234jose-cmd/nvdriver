#include "mx_moe.cuh"
#include <cstddef>
#include <type_traits>

// The generic fallback writes every expert as f32 to VRAM and runs one cuBLAS SGEMM per expert: ~770 pairs of launches per
// op, each with ~16 tokens, at ~10% of the FMA rate. Here one block computes 512 output rows of one expert for up to T
// tokens. A thread owns 4 weight rows and all T tokens: it decodes a weight once and uses it T times straight from
// registers, so weights never go through shared memory. Activations stay f32 (the CPU and stock GPU paths use int8).

static constexpr int MOE_ROWS    = 4;   // weight rows per thread
static constexpr int MOE_THREADS = 128; // 512 output rows per block

static __device__ __forceinline__ float moe_half(const uint32_t bits) {
    half h;
    *reinterpret_cast<unsigned short *>(&h) = (unsigned short) bits;
    return __half2float(h);
}

// 4 bytes of packed weights per row = 8 weight columns: the low nibbles are columns k.., the high nibbles k + hi_off..
// has_hi: qh holds a fifth bit per weight, bit hi_bit for the low and hi_bit + 1 for the high nibbles
template <int T, bool has_min, bool has_hi = false>
static __device__ __forceinline__ void moe_mul_word(
        float (&acc)[MOE_ROWS][T], const uint32_t (&q)[MOE_ROWS], const float (&a)[2][MOE_ROWS], const float (&m)[2][MOE_ROWS],
        const float * __restrict__ xs, const float * __restrict__ lut, const int k, const int hi_off,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const float4 * xp = (const float4 *) (xs + (k + b + hi*hi_off)*T);
            float x[T];
#pragma unroll
            for (int t = 0; t < T; t += 4) {
                const float4 v = xp[t/4];
                x[t] = v.x; x[t + 1] = v.y; x[t + 2] = v.z; x[t + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < MOE_ROWS; ++r) {
                uint32_t idx = (q[r] >> (8*b + 4*hi)) & 0xF;
                if constexpr (has_hi) {
                    idx |= ((qh[r] >> (8*b + hi_bit + hi)) & 1) << 4;
                }
                const float code = lut[idx];
                const float w    = has_min ? a[hi][r]*code - m[hi][r] : a[hi][r]*code;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[r][t] += w*x[t];
                }
            }
        }
    }
}

// tiles: [n_tiles] expert, then [n_tiles][T] source rows of X, then [n_tiles][T] destination rows of Y (-1 = unused)
template <ggml_type type, int T>
__launch_bounds__(MOE_THREADS)
static __global__ void k_moe_gemm(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ tiles, const int n_tiles, const int n_sb,
        const int64_t nb01, const int64_t nb02, const int64_t nx, const int64_t ny) {
    __shared__ float lut[32];
    __shared__ __align__(16) float xs[QK_K*T];

    const int tid  = threadIdx.x;
    const int tile = blockIdx.x;
    const int row0 = blockIdx.y*MOE_ROWS*MOE_THREADS + tid*MOE_ROWS;
    const int32_t * src = tiles + n_tiles + tile*T;
    const int32_t * dst = tiles + n_tiles + n_tiles*T + tile*T;
    const char * We = W + int64_t(tiles[tile])*nb02 + int64_t(row0)*nb01;

    if (tid < 32) {
        lut[tid] = type == GGML_TYPE_IQ4_XS ? (float) kvalues_iq4nl[tid & 15] : (float) tid;
    }

    float acc[MOE_ROWS][T];
#pragma unroll
    for (int r = 0; r < MOE_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        __syncthreads(); // the previous columns of xs are done
        for (int i = tid; i < (QK_K/4)*T; i += MOE_THREADS) {
            // token fastest: neighbouring threads then store to different shared memory banks
            const int t = i%T;
            const int j = i/T;
            const int s = src[t];
            const float4 v = s >= 0 ? ((const float4 *) (X + int64_t(s)*nx))[sb*(QK_K/4) + j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            xs[(4*j + 0)*T + t] = v.x;
            xs[(4*j + 1)*T + t] = v.y;
            xs[(4*j + 2)*T + t] = v.z;
            xs[(4*j + 3)*T + t] = v.w;
        }
        __syncthreads();

        float a[2][MOE_ROWS];
        float m[2][MOE_ROWS];
        uint32_t q[MOE_ROWS];

        if constexpr (type == GGML_TYPE_IQ4_XS) {
            const char * p[MOE_ROWS];
            uint32_t sl[MOE_ROWS], sh[MOE_ROWS];
            float d[MOE_ROWS];
#pragma unroll
            for (int r = 0; r < MOE_ROWS; ++r) {
                p[r] = We + r*nb01 + int64_t(sb)*sizeof(block_iq4_xs);
                const uint2 h = *(const uint2 *) p[r]; // d, scales_h, scales_l
                d[r]  = moe_half(h.x & 0xFFFF);
                sh[r] = h.x >> 16;
                sl[r] = h.y;
                m[0][r] = m[1][r] = 0.0f;
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                uint2 q0[MOE_ROWS], q1[MOE_ROWS];
#pragma unroll
                for (int r = 0; r < MOE_ROWS; ++r) {
                    const int ls = int(((sl[r] >> (4*ib)) & 0xF) | (((sh[r] >> (2*ib)) & 3) << 4)) - 32;
                    a[0][r] = a[1][r] = d[r]*ls;
                    q0[r] = ((const uint2 *) (p[r] + 8 + 16*ib))[0];
                    q1[r] = ((const uint2 *) (p[r] + 8 + 16*ib))[1];
                }
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int r = 0; r < MOE_ROWS; ++r) {
                        q[r] = q0[r].x; q0[r].x = q0[r].y; q0[r].y = q1[r].x; q1[r].x = q1[r].y;
                    }
                    moe_mul_word<T, false>(acc, q, a, m, xs, lut, 32*ib + 4*w, 16);
                }
            }
        } else { // Q4_K, Q5_K
            constexpr bool q5 = type == GGML_TYPE_Q5_K;
            constexpr int block_bytes = q5 ? sizeof(block_q5_K) : sizeof(block_q4_K);
            constexpr int qs_off      = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
            const char * p[MOE_ROWS];
            uint4 h[MOE_ROWS]; // dm, scales
            float dall[MOE_ROWS], dmin[MOE_ROWS];
#pragma unroll
            for (int r = 0; r < MOE_ROWS; ++r) {
                p[r] = We + r*nb01 + int64_t(sb)*block_bytes;
                h[r] = *(const uint4 *) p[r];
                dall[r] = moe_half(h[r].x & 0xFFFF);
                dmin[r] = moe_half(h[r].x >> 16);
            }
            for (int c = 0; c < QK_K/64; ++c) {
#pragma unroll
                for (int r = 0; r < MOE_ROWS; ++r) {
#pragma unroll
                    for (int s = 0; s < 2; ++s) { // get_scale_min_k4
                        const int j  = 2*c + s;
                        const int sh = 8*(j & 3);
                        const uint32_t b0 = (h[r].y >> sh) & 0xFF, b1 = (h[r].z >> sh) & 0xFF, b2 = (h[r].w >> sh) & 0xFF;
                        const uint32_t sc = j < 4 ? b0 & 63 : (b2 & 0xF) | ((b0 >> 6) << 4);
                        const uint32_t mn = j < 4 ? b1 & 63 : (b2 >>  4) | ((b1 >> 6) << 4);
                        a[s][r] = dall[r]*sc;
                        m[s][r] = dmin[r]*mn;
                    }
                }
                for (int half32 = 0; half32 < 2; ++half32) {
                    uint4 qv[MOE_ROWS], hv[MOE_ROWS];
                    uint32_t qh[MOE_ROWS];
#pragma unroll
                    for (int r = 0; r < MOE_ROWS; ++r) {
                        qv[r] = *(const uint4 *) (p[r] + qs_off + 32*c + 16*half32);
                        if constexpr (q5) {
                            hv[r] = *(const uint4 *) (p[r] + offsetof(block_q5_K, qh) + 16*half32);
                        }
                    }
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int r = 0; r < MOE_ROWS; ++r) {
                            q[r] = qv[r].x; qv[r].x = qv[r].y; qv[r].y = qv[r].z; qv[r].z = qv[r].w;
                            if constexpr (q5) {
                                qh[r] = hv[r].x; hv[r].x = hv[r].y; hv[r].y = hv[r].z; hv[r].z = hv[r].w;
                            }
                        }
                        moe_mul_word<T, true, q5>(acc, q, a, m, xs, lut, 64*c + 16*half32 + 4*w, 32, qh, 2*c);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int o = dst[t];
        if (o >= 0) {
            float * y = Y + int64_t(o)*ny + row0;
#pragma unroll
            for (int r = 0; r < MOE_ROWS; ++r) {
                y[r] = acc[r][t];
            }
        }
    }
}

bool ggml_cuda_moe_gemm_supported(const ggml_tensor * dst, const int cc) {
    static const bool enabled = !getenv("GGML_CUDA_MOE_GEMM") || atoi(getenv("GGML_CUDA_MOE_GEMM")) != 0;
    const ggml_tensor * W   = dst->src[0];
    const ggml_tensor * X   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    return enabled && GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_TURING &&
        (W->type == GGML_TYPE_IQ4_XS || W->type == GGML_TYPE_Q4_K || W->type == GGML_TYPE_Q5_K) && X->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        W->ne[0] % QK_K == 0 && W->ne[1] % (MOE_ROWS*MOE_THREADS) == 0 && W->ne[3] == 1 && X->ne[3] == 1 &&
        W->nb[1] % (W->type == GGML_TYPE_IQ4_XS ? 8 : 16) == 0 && W->nb[2] % 16 == 0 && uintptr_t(W->data) % 16 == 0 && uintptr_t(X->data) % 16 == 0 &&
        ggml_is_contiguous(X) && ggml_is_contiguous(dst) && dst->ne[1] == ids->ne[0] && ids->type == GGML_TYPE_I32 &&
        ggml_get_src_scale(dst, 0) == NULL;
}

template <ggml_type type, int T>
static void moe_gemm_launch(const ggml_tensor * dst, const int32_t * tiles, const int n_tiles, cudaStream_t stream) {
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    // at most 65535 blocks per dimension
    GGML_ASSERT(n_tiles <= 65535);
    const dim3 grid(n_tiles, W->ne[1]/(MOE_ROWS*MOE_THREADS), 1);
    k_moe_gemm<type, T><<<grid, MOE_THREADS, 0, stream>>>(
        (const char *) W->data, (const float *) X->data, (float *) dst->data, tiles, n_tiles, int(W->ne[0]/QK_K),
        W->nb[1], W->nb[2], X->ne[0], dst->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const std::vector<int32_t> & ids_host) {
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const int n_experts = W->ne[2];
    const int n_used    = dst->ne[1];
    const int n_refs    = ids_host.size();
    const int nx1       = X->ne[1];

    // counting sort of the (token, slot) pairs by expert
    std::vector<int32_t> start(n_experts + 1, 0);
    for (const int32_t e : ids_host) {
        GGML_ASSERT(e >= 0 && e < n_experts);
        start[e + 1]++;
    }
    for (int e = 0; e < n_experts; ++e) {
        start[e + 1] += start[e];
    }
    std::vector<int32_t> order(n_refs), next(start.begin(), start.end() - 1);
    for (int i = 0; i < n_refs; ++i) {
        order[next[ids_host[i]]++] = i;
    }

    struct tile { int32_t expert, first, count; };
    static constexpr int widths[3] = {16, 8, 4};
    std::vector<tile> lists[3];
    for (int e = 0; e < n_experts; ++e) {
        for (int i = start[e]; i < start[e + 1]; ) {
            const int left = start[e + 1] - i;
            const int w    = left > 8 ? 0 : left > 4 ? 1 : 2;
            const int n    = std::min(left, widths[w]);
            lists[w].push_back({e, i, n});
            i += n;
        }
    }

    std::vector<int32_t> buf;
    size_t offs[3];
    for (int w = 0; w < 3; ++w) {
        const int T = widths[w];
        offs[w] = buf.size();
        for (const tile & t : lists[w]) {
            buf.push_back(t.expert);
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (const tile & t : lists[w]) {
                for (int j = 0; j < T; ++j) {
                    const int i = j < t.count ? order[t.first + j] : -1;
                    buf.push_back(i < 0 ? -1 : pass == 0 ? (i/n_used)*nx1 + (i%n_used)%nx1 : i);
                }
            }
        }
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t> buf_dev(ctx.pool(), GGML_PAD(buf.size(), 16384));
    CUDA_CHECK(cudaMemcpyAsync(buf_dev.ptr, buf.data(), buf.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream)); // buf is released on return

    for (int w = 0; w < 3; ++w) {
        const int n = lists[w].size();
        if (n == 0) {
            continue;
        }
        const int32_t * p = buf_dev.ptr + offs[w];
        auto run = [&](auto type) {
            constexpr ggml_type t = decltype(type)::value;
            w == 0 ? moe_gemm_launch<t, 16>(dst, p, n, stream) : w == 1 ? moe_gemm_launch<t, 8>(dst, p, n, stream) : moe_gemm_launch<t, 4>(dst, p, n, stream);
        };
        switch (W->type) {
            case GGML_TYPE_IQ4_XS: run(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>()); break;
            case GGML_TYPE_Q4_K:   run(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());   break;
            default:               run(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>());   break;
        }
    }
}

// ===========================================================================
// Opt-in zero-sync fast prefill MoE path (GGML_CUDA_MOE_GEMM_FAST=1)
// ===========================================================================

struct moe_fast_config {
    int  mode;    // 0 = legacy v1, 1 = fast (v1.5), 2 = fast2
    bool enabled; // mode != 0
    bool t32;
    int  t32_min;
    int  t32_r;
    bool expert_order;
    bool swap_grid;
    int  decode_mode; // 0 = SHFL (IQ4_XS) / I2F (Q4_K, Q5_K), 1 = PRMT+FADD32I (A/B)
    bool fuse_glu;
    bool allow_graphs;
    bool db;
    bool mf;
    /* PF250_MOE_FAST_FIX */
    bool swz;
    bool wpipe;
    bool wpipe_xdb;
};

struct moe_fast2_config {
    bool t32;
    int  t32_min;
    int  t32_r;        // 0 = default (2), or explicit 1|2
    int  t16_r;        // 0 = auto per type, or explicit 2|4
    int  expert_order; // -1 = auto (n_refs > 32*n_experts), 0 = off, 1 = on
    bool swap_grid;
    int  decode_mode;  // 0 = SHFL / magic-float, 1 = PRMT / magic-float, 2 = SHFL / I2F
    bool fuse_glu;
    bool allow_graphs;
};

static const moe_fast2_config & moe_fast2_get_config() {
    static const moe_fast2_config cfg = [] {
        auto flag_0 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return env != nullptr && atoi(env) != 0;
        };
        auto flag_1 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return !(env != nullptr && atoi(env) == 0);
        };
        moe_fast2_config c{};
        c.t32          = flag_1("GGML_CUDA_MOE_FAST2_T32");
        c.t32_min      = 24;
        if (const char * env = getenv("GGML_CUDA_MOE_FAST2_T32_MIN")) {
            const int v = atoi(env);
            if (v >= 17 && v <= 32) {
                c.t32_min = v;
            }
        }
        c.t32_r        = 0; // default 2
        if (const char * env = getenv("GGML_CUDA_MOE_FAST2_T32_R")) {
            const int v = atoi(env);
            if (v == 1 || v == 2) {
                c.t32_r = v;
            }
        }
        c.t16_r        = 0; // auto per type
        if (const char * env = getenv("GGML_CUDA_MOE_FAST2_T16_R")) {
            const int v = atoi(env);
            if (v == 2 || v == 4) {
                c.t16_r = v;
            }
        }
        c.expert_order = -1; // auto: n_refs > 32 * n_experts
        if (const char * env = getenv("GGML_CUDA_MOE_FAST2_EXPERT_ORDER")) {
            const int v = atoi(env);
            if (v == 0 || v == 1) {
                c.expert_order = v;
            }
        }
        c.swap_grid    = flag_1("GGML_CUDA_MOE_FAST2_SWAP_GRID");
        c.decode_mode  = 0;
        if (const char * env = getenv("GGML_CUDA_MOE_FAST2_DECODE")) {
            const int v = atoi(env);
            if (v >= 0 && v <= 2) {
                c.decode_mode = v;
            }
        }
        c.fuse_glu     = flag_0("GGML_CUDA_MOE_FAST2_GLU");
        c.allow_graphs = flag_0("GGML_CUDA_MOE_FAST2_ALLOW_GRAPHS");
        return c;
    }();
    return cfg;
}

static const moe_fast_config & moe_fast_get_config() {
    static const moe_fast_config cfg = [] {
        auto flag_0 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return env != nullptr && atoi(env) != 0;
        };
        auto flag_1 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return !(env != nullptr && atoi(env) == 0);
        };
        moe_fast_config c{};
        c.mode         = 0;
        if (const char * env = getenv("GGML_CUDA_MOE_GEMM_FAST")) {
            const int v = atoi(env);
            if (v == 2) {
                c.mode = 2;
            } else if (v != 0) {
                c.mode = 1;
            }
        }
        c.enabled      = c.mode != 0;
        c.t32          = flag_1("GGML_CUDA_MOE_FAST_T32");
        c.t32_min      = 24;
        if (const char * env = getenv("GGML_CUDA_MOE_FAST_T32_MIN")) {
            const int v = atoi(env);
            if (v >= 17 && v <= 32) {
                c.t32_min = v;
            }
        }
        c.t32_r        = 0; // auto: 4 when n_refs >= 24*n_experts, else 2
        if (const char * env = getenv("GGML_CUDA_MOE_FAST_T32_R")) {
            const int v = atoi(env);
            if (v == 2 || v == 4) {
                c.t32_r = v;
            }
        }
        c.expert_order = flag_1("GGML_CUDA_MOE_FAST_EXPERT_ORDER");
        c.swap_grid    = flag_1("GGML_CUDA_MOE_FAST_SWAP_GRID");
        c.decode_mode  = 0;
        if (const char * env = getenv("GGML_CUDA_MOE_FAST_DECODE")) {
            c.decode_mode = atoi(env) != 0 ? 1 : 0;
        }
        c.fuse_glu     = flag_0("GGML_CUDA_MOE_FAST_GLU");
        c.allow_graphs = flag_0("GGML_CUDA_MOE_FAST_ALLOW_GRAPHS");
        c.db           = flag_0("GGML_CUDA_MOE_FAST_DB");
        c.mf           = flag_0("GGML_CUDA_MOE_FAST_MF");
        c.swz          = flag_0("GGML_CUDA_MOE_FAST_SWZ");
        c.wpipe        = flag_0("GGML_CUDA_MOE_FAST_WPIPE");
        c.wpipe_xdb    = flag_1("GGML_CUDA_MOE_FAST_WPIPE_XDB");
        return c;
    }();
    return cfg;
}

bool ggml_cuda_moe_gemm_fast_enabled() {
    return moe_fast_get_config().enabled;
}

bool ggml_cuda_moe_gemm_fast_allow_graphs() {
    const moe_fast_config & cfg = moe_fast_get_config();
    if (cfg.mode == 2) {
        return moe_fast2_get_config().allow_graphs;
    }
    return cfg.enabled && cfg.allow_graphs;
}

bool ggml_cuda_moe_gemm_fast_supported(const ggml_tensor * dst, const int cc) {
    if (!moe_fast_get_config().enabled || !ggml_cuda_moe_gemm_supported(dst, cc)) {
        return false;
    }
    const ggml_tensor * W   = dst->src[0];
    const ggml_tensor * X   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    return ids->nb[0] % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0 &&
        ids->ne[1] == X->ne[2] && W->nb[1] <= INT32_MAX &&
        dst->ne[0] % 4 == 0 && uintptr_t(dst->data) % 16 == 0 &&
        X->ne[0] > 0 && X->ne[1] > 0 && X->ne[2] > 0 && W->ne[2] > 0;
}

bool ggml_cuda_moe_gemm_fast_glu_supported(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int cc) {
    const moe_fast_config & cfg = moe_fast_get_config();
    const bool glu_on = (cfg.mode == 2) ? moe_fast2_get_config().fuse_glu : cfg.fuse_glu;
    if (!cfg.enabled || !glu_on || !up || !gate || !glu) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (up->src[1] != gate->src[1] || up->src[2] != gate->src[2]) {
        return false;
    }
    if (!ggml_cuda_moe_gemm_fast_supported(up, cc) || !ggml_cuda_moe_gemm_fast_supported(gate, cc)) {
        return false;
    }
    const ggml_tensor * Wg = gate->src[0];
    const ggml_tensor * Wu = up->src[0];
    return Wg->type == Wu->type &&
        Wg->ne[0] == Wu->ne[0] && Wg->ne[1] == Wu->ne[1] && Wg->ne[2] == Wu->ne[2] &&
        Wg->nb[1] == Wu->nb[1] && Wg->nb[2] == Wu->nb[2] &&
        glu->ne[0] == Wu->ne[1] && glu->ne[1] == up->ne[1] && glu->ne[2] == up->ne[2] && glu->ne[3] == 1 &&
        uintptr_t(glu->data) % 16 == 0;
}

static int moe_fast_pow2_shift(const int x) {
    if (x <= 0 || (x & (x - 1)) != 0) {
        return -1;
    }
    int sh = 0;
    for (int v = x; v > 1; v >>= 1) {
        ++sh;
    }
    return sh;
}

// Warp-shuffle inclusive scan across 256 threads (only 3 barriers per chunk).
// On exit, s_warp[7] holds the total sum of all 256 values until the next barrier.
static __device__ __forceinline__ int moe_fast_block_scan_incl(int v, int32_t * s_warp) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) {
            v += n;
        }
    }
    if (lane == 31) {
        s_warp[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        int wv = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wv, d);
            if (lane >= d) {
                wv += n;
            }
        }
        if (lane < 8) {
            s_warp[lane] = wv;
        }
    }
    __syncthreads();
    return wid > 0 ? v + s_warp[wid - 1] : v;
}

static __device__ __forceinline__ void moe_fast_write_tile_entries(
        const int w, const int e, const int tile_idx, const int first, const int n,
        const int n_used, const int nx1, const int used_shift, const int nx1_shift,
        const int32_t * __restrict__ d_order,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3) {
    int32_t * ew;
    int32_t * sw;
    int32_t * dw;
    int T;
    switch (w) {
        case 0:  ew = d_exp0; sw = d_src0; dw = d_dst0; T = 32; break;
        case 1:  ew = d_exp1; sw = d_src1; dw = d_dst1; T = 16; break;
        case 2:  ew = d_exp2; sw = d_src2; dw = d_dst2; T = 8;  break;
        default: ew = d_exp3; sw = d_src3; dw = d_dst3; T = 4;  break;
    }
    const int used_mask = n_used - 1;
    const int nx1_mask  = nx1 - 1;
    ew[tile_idx] = e;
    int32_t * ds = sw + int64_t(tile_idx) * T;
    int32_t * dd = dw + int64_t(tile_idx) * T;
    for (int j = 0; j < T; ++j) {
        const int ref = j < n ? d_order[first + j] : -1;
        if (ref < 0) {
            ds[j] = -1;
        } else {
            const int t = used_shift >= 0 ? (ref >> used_shift) : (ref / n_used);
            const int s = used_shift >= 0 ? (ref & used_mask)   : (ref - t * n_used);
            int sx = 0;
            if (nx1 != 1) {
                sx = (s < nx1) ? s : (nx1_shift >= 0 ? (s & nx1_mask) : (s % nx1));
            }
            ds[j] = t * nx1 + sx;
        }
        dd[j] = ref;
    }
}

// Single-CTA GPU counting sort + tile builder: zero host syncs, zero D2H/H2D copies.
template <bool EXPERT_ORDER, bool USE_SMEM>
static __global__ void k_moe_build_tiles_fast(
        const int32_t * __restrict__ ids, const int64_t ids_s0, const int64_t ids_s1,
        const int n_experts, const int n_used, const int n_refs, const int nx1,
        const int max_t_width, const int t32_min, const int used_shift, const int nx1_shift,
        int32_t * __restrict__ d_counts, int32_t * __restrict__ d_start, int32_t * __restrict__ d_next,
        int32_t * __restrict__ d_tc, int32_t * __restrict__ d_order, int32_t * __restrict__ d_n_tiles,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3) {
    const int tid       = threadIdx.x;
    const int used_mask = n_used - 1;

    __shared__ int32_t s_warp[8];
    int32_t * counts;
    int32_t * start;
    int32_t * next;
    int32_t * tc;
    if constexpr (USE_SMEM) {
        extern __shared__ int32_t tile_smem[];
        counts = tile_smem;
        start  = counts + n_experts;
        next   = start + n_experts + 1;
        tc     = next + n_experts;
    } else {
        counts = d_counts;
        start  = d_start;
        next   = d_next;
        tc     = d_tc;
    }

    if (tid < 4) {
        d_n_tiles[tid] = 0;
    }
    for (int e = tid; e < n_experts; e += 256) {
        counts[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    int running = 0;
    for (int base = 0; base < n_experts; base += 256) {
        const int e    = base + tid;
        const int v    = e < n_experts ? counts[e] : 0;
        const int incl = moe_fast_block_scan_incl(v, s_warp);
        if (e < n_experts) {
            const int excl = running + incl - v;
            start[e] = excl;
            next[e]  = excl;
        }
        running += s_warp[7];
        __syncthreads();
    }
    if (tid == 0) {
        start[n_experts] = running;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            d_order[atomicAdd(&next[e], 1)] = i;
        }
    }
    __syncthreads();

    if constexpr (EXPERT_ORDER) {
        // Count per-expert tiles for each bucket, prefix scan -> deterministic expert-contiguous tile layout.
        for (int e = tid; e < n_experts; e += 256) {
            int rem = start[e + 1] - start[e];
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            while (rem > 0) {
                if      (max_t_width >= 32 && rem >= t32_min) { ++c0; rem -= (rem < 32 ? rem : 32); }
                else if (max_t_width >= 16 && rem > 8)        { ++c1; rem -= (rem < 16 ? rem : 16); }
                else if (max_t_width >= 8  && rem > 4)        { ++c2; rem -= (rem < 8  ? rem : 8);  }
                else                                          { ++c3; rem -= (rem < 4  ? rem : 4);  }
            }
            tc[0 * n_experts + e] = c0;
            tc[1 * n_experts + e] = c1;
            tc[2 * n_experts + e] = c2;
            tc[3 * n_experts + e] = c3;
        }
        __syncthreads();

        for (int w = 0; w < 4; ++w) {
            if (w == 0 && max_t_width < 32) {
                continue;
            }
            int w_run = 0;
            for (int base = 0; base < n_experts; base += 256) {
                const int e    = base + tid;
                const int v    = e < n_experts ? tc[w * n_experts + e] : 0;
                const int incl = moe_fast_block_scan_incl(v, s_warp);
                if (e < n_experts) {
                    tc[w * n_experts + e] = w_run + incl - v;
                }
                w_run += s_warp[7];
                __syncthreads();
            }
            if (tid == 0) {
                d_n_tiles[w] = w_run;
            }
        }
        __syncthreads();

        for (int e = tid; e < n_experts; e += 256) {
            const int s0 = start[e];
            const int s1 = start[e + 1];
            int idx0 = tc[0 * n_experts + e];
            int idx1 = tc[1 * n_experts + e];
            int idx2 = tc[2 * n_experts + e];
            int idx3 = tc[3 * n_experts + e];
            for (int i = s0; i < s1; ) {
                const int left = s1 - i;
                int w, T, tile_idx;
                if      (max_t_width >= 32 && left >= t32_min) { w = 0; T = 32; tile_idx = idx0++; }
                else if (max_t_width >= 16 && left > 8)        { w = 1; T = 16; tile_idx = idx1++; }
                else if (max_t_width >= 8  && left > 4)        { w = 2; T = 8;  tile_idx = idx2++; }
                else                                           { w = 3; T = 4;  tile_idx = idx3++; }
                const int n = left < T ? left : T;
                moe_fast_write_tile_entries(
                    w, e, tile_idx, i, n, n_used, nx1, used_shift, nx1_shift, d_order,
                    d_exp0, d_src0, d_dst0, d_exp1, d_src1, d_dst1,
                    d_exp2, d_src2, d_dst2, d_exp3, d_src3, d_dst3);
                i += n;
            }
        }
    } else {
        for (int e = tid; e < n_experts; e += 256) {
            const int s0 = start[e];
            const int s1 = start[e + 1];
            for (int i = s0; i < s1; ) {
                const int left = s1 - i;
                int w, T;
                if      (max_t_width >= 32 && left >= t32_min) { w = 0; T = 32; }
                else if (max_t_width >= 16 && left > 8)        { w = 1; T = 16; }
                else if (max_t_width >= 8  && left > 4)        { w = 2; T = 8;  }
                else                                           { w = 3; T = 4;  }
                const int n        = left < T ? left : T;
                const int tile_idx = atomicAdd(&d_n_tiles[w], 1);
                moe_fast_write_tile_entries(
                    w, e, tile_idx, i, n, n_used, nx1, used_shift, nx1_shift, d_order,
                    d_exp0, d_src0, d_dst0, d_exp1, d_src1, d_dst1,
                    d_exp2, d_src2, d_dst2, d_exp3, d_src3, d_dst3);
                i += n;
            }
        }
    }
}

// Optional PRMT+FADD32I decode helpers (GGML_CUDA_MOE_FAST_DECODE=1, for A/B).
static __device__ __forceinline__ void moe_fast_iq4_prmt_u8(const uint32_t q, uint32_t & v0, uint32_t & v1) {
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;
    const uint32_t i = q & 0x77777777u;
    const uint32_t s = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(T0), "r"(T1), "r"(i));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b) : "r"(T2), "r"(T3), "r"(i));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v0) : "r"(a), "r"(b), "r"(s));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(T0), "r"(T1), "r"(i >> 16));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b) : "r"(T2), "r"(T3), "r"(i >> 16));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v1) : "r"(a), "r"(b), "r"(s >> 16));
}

template <int bi>
static __device__ __forceinline__ float moe_fast_iq4_byte_f32(const uint32_t v) {
    uint32_t fbits;
    constexpr uint32_t sel = 0x7650u | (uint32_t) bi;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(fbits) : "r"(v), "r"(0x4B000000u), "r"(sel));
    return __uint_as_float(fbits) - 8388736.0f;
}

// 4 bytes = 4 weight columns for one half (hi=0 low nibbles, hi=1 high nibbles).
// Passing 1D a_cur/m_cur and compile-time HI prevents nvcc from spilling a[2][ROWS]/m[2][ROWS]
// to local stack memory inside `#pragma unroll 1` loops on sm_52.
template <int T, int ROWS, bool IS_IQ4, bool HAS_MIN, bool USE_PRMT, int HI, bool HAS_HI = false>
static __device__ __forceinline__ void moe_fast_mul_half(
        float (&acc)[ROWS][T], const uint32_t (&q)[ROWS],
        const float (&a_cur)[ROWS], const float (&m_cur)[ROWS],
        const float * __restrict__ xs, const float lut_reg,
        const int k, const int hi_off,
        const uint32_t * iv0 = nullptr, const uint32_t * iv1 = nullptr,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float wv[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float code;
            if constexpr (IS_IQ4 && USE_PRMT) {
                const uint32_t v = b < 2 ? iv0[r] : iv1[r];
                if (b == 0 || b == 2) {
                    code = HI == 0 ? moe_fast_iq4_byte_f32<0>(v) : moe_fast_iq4_byte_f32<1>(v);
                } else {
                    code = HI == 0 ? moe_fast_iq4_byte_f32<2>(v) : moe_fast_iq4_byte_f32<3>(v);
                }
            } else if constexpr (IS_IQ4) {
                const uint32_t idx = (q[r] >> (8 * b + 4 * HI)) & 0xFu;
                code = __shfl_sync(0xffffffffu, lut_reg, (int) idx);
            } else {
                uint32_t idx = (q[r] >> (8 * b + 4 * HI)) & 0xFu;
                if constexpr (HAS_HI) {
                    idx |= ((qh[r] >> (8 * b + hi_bit + HI)) & 1u) << 4;
                }
                code = USE_PRMT ? __fsub_rn(__uint_as_float(0x4B000000u | idx), 8388608.0f) : (float) idx;
            }
            wv[r] = HAS_MIN ? fmaf(a_cur[r], code, -m_cur[r]) : a_cur[r] * code;
        }
        const float4 * xp = (const float4 *) (xs + (k + b + HI * hi_off) * T);
        float4 vcur = xp[0];
#pragma unroll
        for (int t = 0; t < T; t += 4) {
            const float4 vnxt = (t + 4 < T) ? xp[t / 4 + 1] : vcur;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][t + 0] += wv[r] * vcur.x;
                acc[r][t + 1] += wv[r] * vcur.y;
                acc[r][t + 2] += wv[r] * vcur.z;
                acc[r][t + 3] += wv[r] * vcur.w;
            }
            vcur = vnxt;
        }
    }
}

// 4 bytes = 8 weight columns per row.
// Default (USE_PRMT=false): SHFL.IDX LUT for IQ4_XS (0 smem, 0 bank conflict, 0 FADD32I),
// direct I2F `(float) idx` for Q4_K / Q5_K. Double-buffered float4 LDS.U.128 hides smem latency.
template <int T, int ROWS, bool IS_IQ4, bool HAS_MIN, bool USE_PRMT, bool HAS_HI = false>
static __device__ __forceinline__ void moe_fast_mul_word(
        float (&acc)[ROWS][T], const uint32_t (&q)[ROWS],
        const float (&a0)[ROWS], const float (&a1)[ROWS],
        const float (&m0)[ROWS], const float (&m1)[ROWS],
        const float * __restrict__ xs, const float lut_reg,
        const int k, const int hi_off,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
    uint32_t iv0[ROWS], iv1[ROWS];
    if constexpr (IS_IQ4 && USE_PRMT) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            moe_fast_iq4_prmt_u8(q[r], iv0[r], iv1[r]);
        }
    }
    moe_fast_mul_half<T, ROWS, IS_IQ4, HAS_MIN, USE_PRMT, 0, HAS_HI>(acc, q, a0, m0, xs, lut_reg, k, hi_off, iv0, iv1, qh, hi_bit);
    moe_fast_mul_half<T, ROWS, IS_IQ4, HAS_MIN, USE_PRMT, 1, HAS_HI>(acc, q, a1, m1, xs, lut_reg, k, hi_off, iv0, iv1, qh, hi_bit);
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT>
static __device__ __forceinline__ void moe_fast_tile_gemm(
        float (&acc)[ROWS][T], float * __restrict__ xs,
        const char * __restrict__ We, const float * __restrict__ X,
        const int32_t * __restrict__ src, const int n_sb,
        const uint32_t nb01_u32, const int64_t nx, const float lut_reg,
        const int ltid, const int load_threads, const bool first_tile) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    const int t_fixed = ltid & (T - 1);
    const int s_reg   = src[t_fixed];
    const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;

    constexpr int block_bytes = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                              : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                         : (int) sizeof(block_q5_K);
    const char * p[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        p[r] = We + uint64_t(r) * uint64_t(nb01_u32);
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        if (!first_tile || sb > 0) {
            __syncthreads();
        }
        const float4 * Xr = X_base ? X_base + sb * (QK_K / 4) : nullptr;
        for (int i = ltid; i < (QK_K / 4) * T; i += load_threads) {
            const int j = i / T;
            const float4 v = Xr ? Xr[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            xs[(4 * j + 0) * T + t_fixed] = v.x;
            xs[(4 * j + 1) * T + t_fixed] = v.y;
            xs[(4 * j + 2) * T + t_fixed] = v.z;
            xs[(4 * j + 3) * T + t_fixed] = v.w;
        }
        __syncthreads();

        float a0[ROWS], a1[ROWS];
        float m0[ROWS], m1[ROWS];
        uint32_t q[ROWS];

        if constexpr (type == GGML_TYPE_IQ4_XS) {
            uint32_t sl[ROWS], sh[ROWS];
            float d[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint2 h = __ldg((const uint2 *) p[r]);
                d[r]  = moe_half(h.x & 0xFFFF);
                sh[r] = h.x >> 16;
                sl[r] = h.y;
                m0[r] = m1[r] = 0.0f;
            }
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                uint2 q0[ROWS], q1[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int ls = int(((sl[r] >> (4 * ib)) & 0xF) | (((sh[r] >> (2 * ib)) & 3) << 4)) - 32;
                    a0[r] = a1[r] = d[r] * ls;
                    q0[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 0);
                    q1[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 1);
                }
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        q[r] = q0[r].x; q0[r].x = q0[r].y; q0[r].y = q1[r].x; q1[r].x = q1[r].y;
                    }
                    moe_fast_mul_word<T, ROWS, true, false, USE_PRMT>(acc, q, a0, a1, m0, m1, xs, lut_reg, 32 * ib + 4 * w, 16);
                }
            }
        } else {
            constexpr bool q5     = type == GGML_TYPE_Q5_K;
            constexpr int  qs_off = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
            uint4 h[ROWS];
            float dall[ROWS], dmin[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                h[r]    = __ldg((const uint4 *) p[r]);
                dall[r] = moe_half(h[r].x & 0xFFFF);
                dmin[r] = moe_half(h[r].x >> 16);
            }
            for (int c = 0; c < QK_K / 64; ++c) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int j0  = 2 * c,     sh0 = 8 * (j0 & 3);
                    const uint32_t b00 = (h[r].y >> sh0) & 0xFF, b10 = (h[r].z >> sh0) & 0xFF, b20 = (h[r].w >> sh0) & 0xFF;
                    const uint32_t sc0 = j0 < 4 ? b00 & 63 : (b20 & 0xF) | ((b00 >> 6) << 4);
                    const uint32_t mn0 = j0 < 4 ? b10 & 63 : (b20 >>  4) | ((b10 >> 6) << 4);
                    a0[r] = dall[r] * sc0;
                    m0[r] = dmin[r] * mn0;
                    const int j1  = 2 * c + 1, sh1 = 8 * (j1 & 3);
                    const uint32_t b01 = (h[r].y >> sh1) & 0xFF, b11 = (h[r].z >> sh1) & 0xFF, b21 = (h[r].w >> sh1) & 0xFF;
                    const uint32_t sc1 = j1 < 4 ? b01 & 63 : (b21 & 0xF) | ((b01 >> 6) << 4);
                    const uint32_t mn1 = j1 < 4 ? b11 & 63 : (b21 >>  4) | ((b11 >> 6) << 4);
                    a1[r] = dall[r] * sc1;
                    m1[r] = dmin[r] * mn1;
                }
                for (int half32 = 0; half32 < 2; ++half32) {
                    uint4 qv[ROWS], hv[ROWS];
                    uint32_t qh[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        qv[r] = __ldg((const uint4 *) (p[r] + qs_off + 32 * c + 16 * half32));
                        if constexpr (q5) {
                            hv[r] = __ldg((const uint4 *) (p[r] + offsetof(block_q5_K, qh) + 16 * half32));
                        }
                    }
#pragma unroll 1
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            q[r] = qv[r].x; qv[r].x = qv[r].y; qv[r].y = qv[r].z; qv[r].z = qv[r].w;
                            if constexpr (q5) {
                                qh[r] = hv[r].x; hv[r].x = hv[r].y; hv[r].y = hv[r].z; hv[r].z = hv[r].w;
                            }
                        }
                        moe_fast_mul_word<T, ROWS, false, true, USE_PRMT, q5>(
                            acc, q, a0, a1, m0, m1, xs, lut_reg, 64 * c + 16 * half32 + 4 * w, 32, qh, 2 * c);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            p[r] += block_bytes;
        }
    }
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT>
__launch_bounds__(MOE_THREADS)
static __global__ void k_moe_gemm_fast(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    const int n_tiles     = *d_n_tiles;
    const int tile_start  = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }
    __shared__ __align__(16) float xs[QK_K * T];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + tid * ROWS;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS && !USE_PRMT) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);

        float acc[ROWS][T];
        moe_fast_tile_gemm<type, T, ROWS, USE_PRMT>(
            acc, xs, We, X, src, n_sb, nb01_u32, nx, lut_reg, tid, MOE_THREADS, tile == tile_start);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int o = dst[t];
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny + row0;
                if constexpr (ROWS == 4) {
                    *(float4 *) y = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                } else if constexpr (ROWS == 2) {
                    *(float2 *) y = make_float2(acc[0][t], acc[1][t]);
                } else {
                    y[0] = acc[0][t];
                }
            }
        }
    }
}

// PF250_MOE_FAST_FIX: bank-conflict-free xs (PAD20 for T=16, XOR for T=8/T=16-W_PAR)
// + split-uint2 weight-pipelined kernel (strictly 8-byte uint2 LDG.64 on IQ4_XS).
template <int T, int TS, int SWZ>
static __device__ __forceinline__ int moe_fast_xs_row(const int row) {
    if constexpr (SWZ == 1 && T == 16) {
        return row ^ ((row >> 2) & 1);
    } else if constexpr (SWZ == 1 && T == 8) {
        return row ^ ((row >> 2) & 3);
    } else {
        return row;
    }
}

template <int T, int ROWS, bool IS_IQ4, bool HAS_MIN, bool USE_PRMT, bool HAS_HI, int SWZ, int W_PAR = -1>
static __device__ __forceinline__ void moe_fast_mul_word_swz(
        float (&acc)[ROWS][T], const uint32_t (&q)[ROWS],
        const float (&a0)[ROWS], const float (&a1)[ROWS],
        const float (&m0)[ROWS], const float (&m1)[ROWS],
        const float * __restrict__ xs, const float lut_reg,
        const int k, const int hi_off,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
    constexpr int TS = (SWZ == 2 && T == 16) ? 20 : T;
    uint32_t iv0[ROWS] = {}, iv1[ROWS] = {};
    if constexpr (IS_IQ4 && USE_PRMT) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            moe_fast_iq4_prmt_u8(q[r], iv0[r], iv1[r]);
        }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int row_lo = (SWZ == 1 && T == 16 && W_PAR >= 0)
            ? (k + (b ^ W_PAR))
            : moe_fast_xs_row<T, TS, SWZ>(k + b);
        const int row_hi = (SWZ == 1 && T == 16 && W_PAR >= 0)
            ? (k + (b ^ W_PAR) + hi_off)
            : moe_fast_xs_row<T, TS, SWZ>(k + b + hi_off);

        float wv[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float c0;
            if constexpr (IS_IQ4 && USE_PRMT) {
                const uint32_t v = b < 2 ? iv0[r] : iv1[r];
                c0 = (b == 0 || b == 2) ? moe_fast_iq4_byte_f32<0>(v) : moe_fast_iq4_byte_f32<2>(v);
            } else if constexpr (IS_IQ4) {
                const uint32_t i0 = (q[r] >> (8 * b + 0)) & 0xFu;
                c0 = __shfl_sync(0xffffffffu, lut_reg, (int) i0);
            } else {
                uint32_t i0 = (q[r] >> (8 * b + 0)) & 0xFu;
                if constexpr (HAS_HI) {
                    i0 |= ((qh[r] >> (8 * b + hi_bit + 0)) & 1u) << 4;
                }
                c0 = USE_PRMT ? __fsub_rn(__uint_as_float(0x4B000000u | i0), 8388608.0f) : (float) i0;
            }
            wv[r] = HAS_MIN ? fmaf(a0[r], c0, -m0[r]) : a0[r] * c0;
        }
        const float4 * xp0 = (const float4 *) (xs + row_lo * TS);
        float4 vcur = xp0[0];
#pragma unroll
        for (int t = 0; t < T; t += 4) {
            const float4 vnxt = (t + 4 < T) ? xp0[t / 4 + 1] : vcur;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][t + 0] += wv[r] * vcur.x;
                acc[r][t + 1] += wv[r] * vcur.y;
                acc[r][t + 2] += wv[r] * vcur.z;
                acc[r][t + 3] += wv[r] * vcur.w;
            }
            vcur = vnxt;
        }

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float c1;
            if constexpr (IS_IQ4 && USE_PRMT) {
                const uint32_t v = b < 2 ? iv0[r] : iv1[r];
                c1 = (b == 0 || b == 2) ? moe_fast_iq4_byte_f32<1>(v) : moe_fast_iq4_byte_f32<3>(v);
            } else if constexpr (IS_IQ4) {
                const uint32_t i1 = (q[r] >> (8 * b + 4)) & 0xFu;
                c1 = __shfl_sync(0xffffffffu, lut_reg, (int) i1);
            } else {
                uint32_t i1 = (q[r] >> (8 * b + 4)) & 0xFu;
                if constexpr (HAS_HI) {
                    i1 |= ((qh[r] >> (8 * b + hi_bit + 1)) & 1u) << 4;
                }
                c1 = USE_PRMT ? __fsub_rn(__uint_as_float(0x4B000000u | i1), 8388608.0f) : (float) i1;
            }
            wv[r] = HAS_MIN ? fmaf(a1[r], c1, -m1[r]) : a1[r] * c1;
        }
        const float4 * xp1 = (const float4 *) (xs + row_hi * TS);
        vcur = xp1[0];
#pragma unroll
        for (int t = 0; t < T; t += 4) {
            const float4 vnxt = (t + 4 < T) ? xp1[t / 4 + 1] : vcur;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][t + 0] += wv[r] * vcur.x;
                acc[r][t + 1] += wv[r] * vcur.y;
                acc[r][t + 2] += wv[r] * vcur.z;
                acc[r][t + 3] += wv[r] * vcur.w;
            }
            vcur = vnxt;
        }
    }
}

template <int T, int TS, int SWZ>
static __device__ __forceinline__ void moe_fast_store_xs_f4(
        float * __restrict__ xs, const int j, const int t_fixed, const float4 v) {
    if constexpr (SWZ == 1 && T == 16) {
        const int p = j & 1;
        xs[((4 * j + 0) ^ p) * TS + t_fixed] = v.x;
        xs[((4 * j + 1) ^ p) * TS + t_fixed] = v.y;
        xs[((4 * j + 2) ^ p) * TS + t_fixed] = v.z;
        xs[((4 * j + 3) ^ p) * TS + t_fixed] = v.w;
    } else if constexpr (SWZ == 1 && T == 8) {
        const int p = j & 3;
        xs[((4 * j + 0) ^ p) * TS + t_fixed] = v.x;
        xs[((4 * j + 1) ^ p) * TS + t_fixed] = v.y;
        xs[((4 * j + 2) ^ p) * TS + t_fixed] = v.z;
        xs[((4 * j + 3) ^ p) * TS + t_fixed] = v.w;
    } else {
        xs[(4 * j + 0) * TS + t_fixed] = v.x;
        xs[(4 * j + 1) * TS + t_fixed] = v.y;
        xs[(4 * j + 2) * TS + t_fixed] = v.z;
        xs[(4 * j + 3) * TS + t_fixed] = v.w;
    }
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT, int SWZ>
__launch_bounds__(MOE_THREADS)
static __global__ void k_moe_gemm_fast_swz(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    static_assert(T == 8 || T == 16 || T == 32, "k_moe_gemm_fast_swz supports T in {8,16,32}");
    constexpr int TS      = (SWZ == 2 && T == 16) ? 20 : T;
    constexpr int T_SHIFT = (T == 32) ? 5 : (T == 16 ? 4 : 3);
    const int n_tiles     = __ldg(d_n_tiles);
    const int tile_start  = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }
    __shared__ __align__(16) float xs[QK_K * TS];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + tid * ROWS;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS && !USE_PRMT) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;
    const int t_fixed     = tid & (T - 1);

    constexpr int block_bytes = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                              : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                         : (int) sizeof(block_q5_K);

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);
        const int s_reg     = __ldg(src + t_fixed);
        const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;

        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = 0.0f;
            }
        }
        const char * p[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            p[r] = We + uint64_t(r) * uint64_t(nb01_u32);
        }

        for (int sb = 0; sb < n_sb; ++sb) {
            if (tile != tile_start || sb > 0) {
                __syncthreads();
            }
            const float4 * Xr = X_base ? X_base + sb * (QK_K / 4) : nullptr;
            for (int i = tid; i < (QK_K / 4) * T; i += MOE_THREADS) {
                const int j = i >> T_SHIFT;
                const float4 v = Xr ? __ldg(Xr + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                moe_fast_store_xs_f4<T, TS, SWZ>(xs, j, t_fixed, v);
            }
            __syncthreads();

            float a0[ROWS], a1[ROWS], m0[ROWS], m1[ROWS];
            uint32_t q[ROWS];

            if constexpr (type == GGML_TYPE_IQ4_XS) {
                uint32_t sl[ROWS], sh[ROWS];
                float d[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint2 h = __ldg((const uint2 *) p[r]);
                    d[r]  = moe_half(h.x & 0xFFFFu);
                    sh[r] = h.x >> 16;
                    sl[r] = h.y;
                    m0[r] = m1[r] = 0.0f;
                }
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    uint2 q0[ROWS], q1[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const int ls = int(((sl[r] >> (4 * ib)) & 0xFu) | (((sh[r] >> (2 * ib)) & 3u) << 4)) - 32;
                        a0[r] = a1[r] = d[r] * ls;
                        q0[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 0);
                        q1[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 1);
                    }
#pragma unroll 1
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            q[r] = q0[r].x; q0[r].x = q0[r].y; q0[r].y = q1[r].x; q1[r].x = q1[r].y;
                        }
                        moe_fast_mul_word_swz<T, ROWS, true, false, USE_PRMT, false, SWZ>(
                            acc, q, a0, a1, m0, m1, xs, lut_reg, 32 * ib + 4 * w, 16);
                    }
                }
            } else {
                constexpr bool q5     = type == GGML_TYPE_Q5_K;
                constexpr int  qs_off = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
                uint4 h[ROWS];
                float dall[ROWS], dmin[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    h[r]    = __ldg((const uint4 *) p[r]);
                    dall[r] = moe_half(h[r].x & 0xFFFFu);
                    dmin[r] = moe_half(h[r].x >> 16);
                }
                for (int c = 0; c < QK_K / 64; ++c) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const int j0 = 2 * c, sh0 = 8 * (j0 & 3);
                        const uint32_t b00 = (h[r].y >> sh0) & 0xFFu, b10 = (h[r].z >> sh0) & 0xFFu, b20 = (h[r].w >> sh0) & 0xFFu;
                        const uint32_t sc0 = j0 < 4 ? b00 & 63u : (b20 & 0xFu) | ((b00 >> 6) << 4);
                        const uint32_t mn0 = j0 < 4 ? b10 & 63u : (b20 >>  4) | ((b10 >> 6) << 4);
                        a0[r] = dall[r] * sc0;
                        m0[r] = dmin[r] * mn0;
                        const int j1 = 2 * c + 1, sh1 = 8 * (j1 & 3);
                        const uint32_t b01 = (h[r].y >> sh1) & 0xFFu, b11 = (h[r].z >> sh1) & 0xFFu, b21 = (h[r].w >> sh1) & 0xFFu;
                        const uint32_t sc1 = j1 < 4 ? b01 & 63u : (b21 & 0xFu) | ((b01 >> 6) << 4);
                        const uint32_t mn1 = j1 < 4 ? b11 & 63u : (b21 >>  4) | ((b11 >> 6) << 4);
                        a1[r] = dall[r] * sc1;
                        m1[r] = dmin[r] * mn1;
                    }
                    for (int half32 = 0; half32 < 2; ++half32) {
                        uint4 qv[ROWS], hv[ROWS];
                        uint32_t qh[ROWS];
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            qv[r] = __ldg((const uint4 *) (p[r] + qs_off + 32 * c + 16 * half32));
                            if constexpr (q5) {
                                hv[r] = __ldg((const uint4 *) (p[r] + offsetof(block_q5_K, qh) + 16 * half32));
                            }
                        }
#pragma unroll 1
                        for (int w = 0; w < 4; ++w) {
#pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                q[r] = qv[r].x; qv[r].x = qv[r].y; qv[r].y = qv[r].z; qv[r].z = qv[r].w;
                                if constexpr (q5) {
                                    qh[r] = hv[r].x; hv[r].x = hv[r].y; hv[r].y = hv[r].z; hv[r].z = hv[r].w;
                                }
                            }
                            moe_fast_mul_word_swz<T, ROWS, false, true, USE_PRMT, q5, SWZ>(
                                acc, q, a0, a1, m0, m1, xs, lut_reg, 64 * c + 16 * half32 + 4 * w, 32, qh, 2 * c);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                p[r] += block_bytes;
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int o = __ldg(dst + t);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny + row0;
                if constexpr (ROWS == 4) {
                    *(float4 *) y = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                } else if constexpr (ROWS == 2) {
                    *(float2 *) y = make_float2(acc[0][t], acc[1][t]);
                } else {
                    y[0] = acc[0][t];
                }
            }
        }
    }
}

template <ggml_type type, int T, int ROWS, int SWZ, bool USE_XDB, bool PREFETCH_HDR, int MIN_BLOCKS>
__launch_bounds__(MOE_THREADS, MIN_BLOCKS)
static __global__ void k_moe_gemm_fast_wpipe(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    static_assert(type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K, "k_moe_gemm_fast_wpipe supports IQ4_XS and Q4_K");
    static_assert(T == 16 || T == 32, "k_moe_gemm_fast_wpipe supports T in {16, 32}");
    static_assert(!(type == GGML_TYPE_Q4_K && USE_XDB), "Q4_K USE_XDB spills on sm_52");

    constexpr int TS      = (SWZ == 2 && T == 16) ? 20 : T;
    constexpr int T_SHIFT = (T == 32) ? 5 : 4;
    constexpr int X_ITERS = ((QK_K / 4) * T) / MOE_THREADS;
    constexpr int block_bytes = (type == GGML_TYPE_IQ4_XS) ? (int) sizeof(block_iq4_xs)
                                                           : (int) sizeof(block_q4_K);
    constexpr int BUFS    = USE_XDB ? 2 : 1;

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float xs_buf[BUFS][QK_K * TS];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + tid * ROWS;
    const int t_fixed     = tid & (T - 1);
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src   = d_src + int64_t(tile) * T;
        const int32_t * dst   = d_dst + int64_t(tile) * T;
        const int s_reg       = __ldg(src + t_fixed);
        const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;
        const char * p0       = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);

        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = 0.0f;
            }
        }
        if (n_sb <= 0) {
            continue;
        }

        if (tile != tile_start) {
            __syncthreads();
        }

        if constexpr (type == GGML_TYPE_IQ4_XS) {
            // Strictly 8-byte uint2 loads (LDG.E.CI.64): sizeof(block_iq4_xs)==136 (8 mod 16), qs at +8.
            uint2 h[ROWS];
            uint2 q_cur[ROWS];
            float d[ROWS];
            float a0[ROWS], a1[ROWS], m0[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                m0[r] = 0.0f;
            }

            const float4 * Xr0 = X_base;
#pragma unroll
            for (int c = 0; c < X_ITERS; ++c) {
                const int j = (tid + c * MOE_THREADS) >> T_SHIFT;
                const float4 v = Xr0 ? __ldg(Xr0 + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                moe_fast_store_xs_f4<T, TS, SWZ>(xs_buf[0], j, t_fixed, v);
            }
            if constexpr (PREFETCH_HDR) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                    h[r]     = __ldg((const uint2 *) pr);
                    q_cur[r] = __ldg((const uint2 *) (pr + 8));
                }
            }
            __syncthreads();
            if constexpr (!PREFETCH_HDR) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                    h[r]     = __ldg((const uint2 *) pr);
                    q_cur[r] = __ldg((const uint2 *) (pr + 8));
                }
            }

            int buf = 0;
            for (int sb = 0; sb < n_sb; ++sb) {
                const bool has_nxt_sb = (sb + 1 < n_sb);
                if constexpr (!USE_XDB) {
                    if (sb > 0) {
                        __syncthreads();
                        const float4 * Xr = X_base ? X_base + sb * (QK_K / 4) : nullptr;
#pragma unroll
                        for (int c = 0; c < X_ITERS; ++c) {
                            const int j = (tid + c * MOE_THREADS) >> T_SHIFT;
                            const float4 v = Xr ? __ldg(Xr + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            moe_fast_store_xs_f4<T, TS, SWZ>(xs_buf[0], j, t_fixed, v);
                        }
                        __syncthreads();
                    }
                }
                const float4 * Xr_nxt = (USE_XDB && has_nxt_sb && X_base)
                    ? (X_base + (sb + 1) * (QK_K / 4)) : nullptr;
                const float * xs = xs_buf[USE_XDB ? buf : 0];
                float * xs_nxt   = USE_XDB ? xs_buf[buf ^ 1] : nullptr;

#pragma unroll 1
                for (int step = 0; step < 16; ++step) {
                    const int ib      = step >> 1;
                    const int half_ib = step & 1;

                    if (half_ib == 0) {
                        if (ib == 0) {
#pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                d[r] = moe_half(h[r].x & 0xFFFFu);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const uint32_t sh = h[r].x >> 16;
                            const int ls = int(((h[r].y >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                            a0[r] = a1[r] = d[r] * (float) ls;
                        }
                    }

                    uint2 q_nxt[ROWS];
                    const bool has_nxt_st = (step + 1 < 16);
                    if (has_nxt_st) {
                        const int nst = step + 1;
                        const int nib = nst >> 1;
                        const int nhf = nst & 1;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                            q_nxt[r] = __ldg((const uint2 *) (pr + 8 + 16 * nib + 8 * nhf));
                        }
                    } else if (has_nxt_sb) {
                        p0 += block_bytes;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                            h[r]     = __ldg((const uint2 *) pr);
                            q_nxt[r] = __ldg((const uint2 *) (pr + 8));
                        }
                    }

                    float4 xv_nxt;
                    const bool do_x = USE_XDB && has_nxt_sb && (step < X_ITERS);
                    if (do_x) {
                        const int j = (tid + step * MOE_THREADS) >> T_SHIFT;
                        xv_nxt = Xr_nxt ? __ldg(Xr_nxt + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }

                    const int k_base = 32 * ib + 8 * half_ib;
                    uint32_t qw0[ROWS], qw1[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        qw0[r] = q_cur[r].x;
                        qw1[r] = q_cur[r].y;
                    }
                    moe_fast_mul_word_swz<T, ROWS, true, false, false, false, SWZ, 0>(
                        acc, qw0, a0, a1, m0, m0, xs, lut_reg, k_base + 0, 16);
                    moe_fast_mul_word_swz<T, ROWS, true, false, false, false, SWZ, 1>(
                        acc, qw1, a0, a1, m0, m0, xs, lut_reg, k_base + 4, 16);

                    if (do_x) {
                        const int j = (tid + step * MOE_THREADS) >> T_SHIFT;
                        moe_fast_store_xs_f4<T, TS, SWZ>(xs_nxt, j, t_fixed, xv_nxt);
                    }
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        q_cur[r] = q_nxt[r];
                    }
                }
                if constexpr (USE_XDB) {
                    if (has_nxt_sb) {
                        __syncthreads();
                        buf ^= 1;
                    }
                }
            }
        } else {
            // Q4_K: uint4 header (16 B aligned), split uint2 qs pipeline (8 B aligned, DEP_in=0, STACK:0).
            constexpr int qs_off = (int) offsetof(block_q4_K, qs);
            uint4 h[ROWS];
            uint2 q_cur[ROWS];
            float a0[ROWS], a1[ROWS], m0[ROWS], m1[ROWS];

            const float4 * Xr0 = X_base;
#pragma unroll
            for (int c = 0; c < X_ITERS; ++c) {
                const int j = (tid + c * MOE_THREADS) >> T_SHIFT;
                const float4 v = Xr0 ? __ldg(Xr0 + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                moe_fast_store_xs_f4<T, TS, SWZ>(xs_buf[0], j, t_fixed, v);
            }
            if constexpr (PREFETCH_HDR) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                    h[r]     = __ldg((const uint4 *) pr);
                    q_cur[r] = __ldg((const uint2 *) (pr + qs_off));
                }
            }
            __syncthreads();
            if constexpr (!PREFETCH_HDR) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                    h[r]     = __ldg((const uint4 *) pr);
                    q_cur[r] = __ldg((const uint2 *) (pr + qs_off));
                }
            }

            const float * xs = xs_buf[0];
            for (int sb = 0; sb < n_sb; ++sb) {
                const bool has_nxt_sb = (sb + 1 < n_sb);
                if (sb > 0) {
                    __syncthreads();
                    const float4 * Xr = X_base ? X_base + sb * (QK_K / 4) : nullptr;
#pragma unroll
                    for (int c = 0; c < X_ITERS; ++c) {
                        const int j = (tid + c * MOE_THREADS) >> T_SHIFT;
                        const float4 v = Xr ? __ldg(Xr + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        moe_fast_store_xs_f4<T, TS, SWZ>(xs_buf[0], j, t_fixed, v);
                    }
                    __syncthreads();
                }

#pragma unroll 1
                for (int step = 0; step < 16; ++step) {
                    const int c      = step >> 2;
                    const int half32 = (step >> 1) & 1;
                    const int u      = step & 1;

                    if ((step & 3) == 0) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const float dall = moe_half(h[r].x & 0xFFFFu);
                            const float dmin = moe_half(h[r].x >> 16);
                            const int j0 = 2 * c, sh0 = 8 * (j0 & 3);
                            const uint32_t b00 = (h[r].y >> sh0) & 0xFFu, b10 = (h[r].z >> sh0) & 0xFFu, b20 = (h[r].w >> sh0) & 0xFFu;
                            const uint32_t sc0 = j0 < 4 ? b00 & 63u : (b20 & 0xFu) | ((b00 >> 6) << 4);
                            const uint32_t mn0 = j0 < 4 ? b10 & 63u : (b20 >>  4) | ((b10 >> 6) << 4);
                            a0[r] = dall * (float) sc0;
                            m0[r] = dmin * (float) mn0;
                            const int j1 = 2 * c + 1, sh1 = 8 * (j1 & 3);
                            const uint32_t b01 = (h[r].y >> sh1) & 0xFFu, b11 = (h[r].z >> sh1) & 0xFFu, b21 = (h[r].w >> sh1) & 0xFFu;
                            const uint32_t sc1 = j1 < 4 ? b01 & 63u : (b21 & 0xFu) | ((b01 >> 6) << 4);
                            const uint32_t mn1 = j1 < 4 ? b11 & 63u : (b21 >>  4) | ((b11 >> 6) << 4);
                            a1[r] = dall * (float) sc1;
                            m1[r] = dmin * (float) mn1;
                        }
                    }

                    uint2 q_nxt[ROWS];
                    if (step + 1 < 16) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                            q_nxt[r] = __ldg((const uint2 *) (pr + qs_off + 8 * (step + 1)));
                        }
                    } else if (has_nxt_sb) {
                        p0 += block_bytes;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const char * pr = p0 + uint64_t(r) * uint64_t(nb01_u32);
                            h[r]     = __ldg((const uint4 *) pr);
                            q_nxt[r] = __ldg((const uint2 *) (pr + qs_off));
                        }
                    }

                    const int k_base = 64 * c + 16 * half32 + 8 * u;
                    uint32_t qw0[ROWS], qw1[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        qw0[r] = q_cur[r].x;
                        qw1[r] = q_cur[r].y;
                    }
                    moe_fast_mul_word_swz<T, ROWS, false, true, false, false, SWZ, 0>(
                        acc, qw0, a0, a1, m0, m1, xs, 0.0f, k_base + 0, 32);
                    moe_fast_mul_word_swz<T, ROWS, false, true, false, false, SWZ, 1>(
                        acc, qw1, a0, a1, m0, m1, xs, 0.0f, k_base + 4, 32);
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        q_cur[r] = q_nxt[r];
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int o = __ldg(dst + t);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny + row0;
                if constexpr (ROWS == 4) {
                    *(float4 *) y = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                } else if constexpr (ROWS == 2) {
                    *(float2 *) y = make_float2(acc[0][t], acc[1][t]);
                } else {
                    y[0] = acc[0][t];
                }
            }
        }
    }
}

// Fused gate + up + SwiGLU kernel: 256 threads (tid 0..127 = gate, tid 128..255 = up).
// Both halves share the exact same xs buffer (2x faster load, 2x fewer X DRAM reads, 0 extra smem).
// After the sb loop finishes, xs is reused for chunked gate->up handoff.
template <ggml_type type, int T, int ROWS, bool USE_PRMT>
__launch_bounds__(2 * MOE_THREADS)
static __global__ void k_moe_gemm_fast_glu(
        const char * __restrict__ W_gate, const char * __restrict__ W_up,
        const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    static constexpr int T_CHUNK = (T >= 8) ? 4 : 2;
    static_assert(T_CHUNK * ROWS * MOE_THREADS <= QK_K * T, "xs reuse overflow in k_moe_gemm_fast_glu");

    const int n_tiles    = *d_n_tiles;
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }
    __shared__ __align__(16) float xs[QK_K * T];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int is_up       = tid >> 7;
    const int ltid        = tid & 127;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + ltid * ROWS;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS && !USE_PRMT) ? (float) kvalues_iq4nl[ltid & 15] : 0.0f;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = (is_up ? W_up : W_gate) + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);

        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = 0.0f;
            }
        }
        // Cooperative xs load uses all 256 threads (2x faster).
        const int t_fixed     = tid & (T - 1);
        const int s_reg       = src[t_fixed];
        const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;
        constexpr int block_bytes = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                                  : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                             : (int) sizeof(block_q5_K);
        const char * p[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            p[r] = We + uint64_t(r) * uint64_t(nb01_u32);
        }

        for (int sb = 0; sb < n_sb; ++sb) {
            if (tile != tile_start || sb > 0) {
                __syncthreads();
            }
            const float4 * Xr = X_base ? X_base + sb * (QK_K / 4) : nullptr;
            for (int i = tid; i < (QK_K / 4) * T; i += 2 * MOE_THREADS) {
                const int j = i / T;
                const float4 v = Xr ? Xr[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xs[(4 * j + 0) * T + t_fixed] = v.x;
                xs[(4 * j + 1) * T + t_fixed] = v.y;
                xs[(4 * j + 2) * T + t_fixed] = v.z;
                xs[(4 * j + 3) * T + t_fixed] = v.w;
            }
            __syncthreads();

            float a0[ROWS], a1[ROWS];
            float m0[ROWS], m1[ROWS];
            uint32_t q[ROWS];

            if constexpr (type == GGML_TYPE_IQ4_XS) {
                uint32_t sl[ROWS], sh[ROWS];
                float d[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint2 h = __ldg((const uint2 *) p[r]);
                    d[r]  = moe_half(h.x & 0xFFFF);
                    sh[r] = h.x >> 16;
                    sl[r] = h.y;
                    m0[r] = m1[r] = 0.0f;
                }
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    uint2 q0[ROWS], q1[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const int ls = int(((sl[r] >> (4 * ib)) & 0xF) | (((sh[r] >> (2 * ib)) & 3) << 4)) - 32;
                        a0[r] = a1[r] = d[r] * ls;
                        q0[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 0);
                        q1[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 1);
                    }
#pragma unroll 1
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            q[r] = q0[r].x; q0[r].x = q0[r].y; q0[r].y = q1[r].x; q1[r].x = q1[r].y;
                        }
                        moe_fast_mul_word<T, ROWS, true, false, USE_PRMT>(acc, q, a0, a1, m0, m1, xs, lut_reg, 32 * ib + 4 * w, 16);
                    }
                }
            } else {
                constexpr bool q5     = type == GGML_TYPE_Q5_K;
                constexpr int  qs_off = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
                uint4 h[ROWS];
                float dall[ROWS], dmin[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    h[r]    = __ldg((const uint4 *) p[r]);
                    dall[r] = moe_half(h[r].x & 0xFFFF);
                    dmin[r] = moe_half(h[r].x >> 16);
                }
                for (int c = 0; c < QK_K / 64; ++c) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const int j0  = 2 * c,     sh0 = 8 * (j0 & 3);
                        const uint32_t b00 = (h[r].y >> sh0) & 0xFF, b10 = (h[r].z >> sh0) & 0xFF, b20 = (h[r].w >> sh0) & 0xFF;
                        const uint32_t sc0 = j0 < 4 ? b00 & 63 : (b20 & 0xF) | ((b00 >> 6) << 4);
                        const uint32_t mn0 = j0 < 4 ? b10 & 63 : (b20 >>  4) | ((b10 >> 6) << 4);
                        a0[r] = dall[r] * sc0;
                        m0[r] = dmin[r] * mn0;
                        const int j1  = 2 * c + 1, sh1 = 8 * (j1 & 3);
                        const uint32_t b01 = (h[r].y >> sh1) & 0xFF, b11 = (h[r].z >> sh1) & 0xFF, b21 = (h[r].w >> sh1) & 0xFF;
                        const uint32_t sc1 = j1 < 4 ? b01 & 63 : (b21 & 0xF) | ((b01 >> 6) << 4);
                        const uint32_t mn1 = j1 < 4 ? b11 & 63 : (b21 >>  4) | ((b11 >> 6) << 4);
                        a1[r] = dall[r] * sc1;
                        m1[r] = dmin[r] * mn1;
                    }
                    for (int half32 = 0; half32 < 2; ++half32) {
                        uint4 qv[ROWS], hv[ROWS];
                        uint32_t qh[ROWS];
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            qv[r] = __ldg((const uint4 *) (p[r] + qs_off + 32 * c + 16 * half32));
                            if constexpr (q5) {
                                hv[r] = __ldg((const uint4 *) (p[r] + offsetof(block_q5_K, qh) + 16 * half32));
                            }
                        }
#pragma unroll 1
                        for (int w = 0; w < 4; ++w) {
#pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                q[r] = qv[r].x; qv[r].x = qv[r].y; qv[r].y = qv[r].z; qv[r].z = qv[r].w;
                                if constexpr (q5) {
                                    qh[r] = hv[r].x; hv[r].x = hv[r].y; hv[r].y = hv[r].z; hv[r].z = hv[r].w;
                                }
                            }
                            moe_fast_mul_word<T, ROWS, false, true, USE_PRMT, q5>(
                                acc, q, a0, a1, m0, m1, xs, lut_reg, 64 * c + 16 * half32 + 4 * w, 32, qh, 2 * c);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                p[r] += block_bytes;
            }
        }

        // Reuse dead xs buffer for chunked gate -> up SwiGLU handoff.
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += T_CHUNK) {
            __syncthreads();
            if (!is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    if (dst[t0 + dt] >= 0) {
                        float * gbuf = xs + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            gbuf[r] = acc[r][t0 + dt];
                        }
                    }
                }
            }
            __syncthreads();
            if (is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    const int o = dst[t0 + dt];
                    if (o >= 0) {
                        const float * gbuf = xs + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
                        float * y = Y + int64_t(o) * ny + row0;
                        if constexpr (ROWS == 4) {
                            const float g0 = gbuf[0], g1 = gbuf[1], g2 = gbuf[2], g3 = gbuf[3];
                            *(float4 *) y = make_float4(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt],
                                (g2 / (1.0f + expf(-g2))) * acc[2][t0 + dt],
                                (g3 / (1.0f + expf(-g3))) * acc[3][t0 + dt]);
                        } else if constexpr (ROWS == 2) {
                            const float g0 = gbuf[0], g1 = gbuf[1];
                            *(float2 *) y = make_float2(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt]);
                        } else {
                            const float g0 = gbuf[0];
                            y[0] = (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt];
                        }
                    }
                }
            }
        }
    }
}

/* PF250_MOE_FAST_DB_MF */
template <int T>
static __host__ __device__ constexpr int moe_fast_db_k_chunk() {
    return (T >= 32) ? 128 : QK_K;
}

template <int T, int K_CHUNK, int LOAD_THREADS>
static __device__ __forceinline__ void moe_fast_db_load_chunk(
        float * __restrict__ xs_dst, const float4 * __restrict__ X_base,
        const int ci, const int t_fixed, const int ltid) {
    constexpr int T_SHIFT = T == 32 ? 5 : (T == 16 ? 4 : (T == 8 ? 3 : 2));
    const float4 * Xr = X_base ? X_base + ci * (K_CHUNK / 4) : nullptr;
#pragma unroll
    for (int i = ltid; i < (K_CHUNK / 4) * T; i += LOAD_THREADS) {
        const int j = i >> T_SHIFT;
        const float4 v = Xr ? Xr[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xs_dst[(4 * j + 0) * T + t_fixed] = v.x;
        xs_dst[(4 * j + 1) * T + t_fixed] = v.y;
        xs_dst[(4 * j + 2) * T + t_fixed] = v.z;
        xs_dst[(4 * j + 3) * T + t_fixed] = v.w;
    }
}

// Double-buffered fast=1 inner GEMM: keeps p[ROWS], h[ROWS], qv[ROWS], hv[ROWS] hoisted
// while overlapping X load of chunk ci+1 with compute on chunk ci.
// For Q4_K/Q5_K, USE_MF enables exact magic-float decode; IQ4_XS always uses SHFL.IDX LUT.
template <ggml_type type, int T, int ROWS, bool USE_MF, int LOAD_THREADS>
static __device__ __forceinline__ void moe_fast_tile_gemm_db(
        float (&acc)[ROWS][T], float (&xs)[2][moe_fast_db_k_chunk<T>() * T],
        const char * __restrict__ We, const float * __restrict__ X,
        const int32_t * __restrict__ src, const int n_sb,
        const uint32_t nb01_u32, const int64_t nx, const float lut_reg,
        const int ltid, const bool first_tile) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    const int t_fixed     = ltid & (T - 1);
    const int s_reg       = src[t_fixed];
    const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;

    constexpr int K_CHUNK       = moe_fast_db_k_chunk<T>();
    constexpr int CHUNKS_PER_SB = QK_K / K_CHUNK;
    constexpr int block_bytes   = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                                : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                           : (int) sizeof(block_q5_K);
    const char * p[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        p[r] = We + uint64_t(r) * uint64_t(nb01_u32);
    }

    const int total_chunks = n_sb * CHUNKS_PER_SB;
    if (total_chunks <= 0) {
        return;
    }
    if (!first_tile) {
        __syncthreads();
    }
    moe_fast_db_load_chunk<T, K_CHUNK, LOAD_THREADS>(xs[0], X_base, 0, t_fixed, ltid);
    __syncthreads();

    for (int ci = 0; ci < total_chunks; ++ci) {
        const int buf = ci & 1;
        if (ci + 1 < total_chunks) {
            moe_fast_db_load_chunk<T, K_CHUNK, LOAD_THREADS>(xs[buf ^ 1], X_base, ci + 1, t_fixed, ltid);
        }
        const int ch = ci & (CHUNKS_PER_SB - 1);
        float a0[ROWS], a1[ROWS];
        float m0[ROWS], m1[ROWS];
        uint32_t q[ROWS];

        if constexpr (type == GGML_TYPE_IQ4_XS) {
            constexpr int ib_per_chunk = K_CHUNK / 32;
            uint32_t sl[ROWS], sh[ROWS];
            float d[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint2 h = __ldg((const uint2 *) p[r]);
                d[r]  = moe_half(h.x & 0xFFFF);
                sh[r] = h.x >> 16;
                sl[r] = h.y;
                m0[r] = m1[r] = 0.0f;
            }
            for (int lib = 0; lib < ib_per_chunk; ++lib) {
                const int ib = ch * ib_per_chunk + lib;
                uint2 q0[ROWS], q1[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int ls = int(((sl[r] >> (4 * ib)) & 0xF) | (((sh[r] >> (2 * ib)) & 3) << 4)) - 32;
                    a0[r] = a1[r] = d[r] * ls;
                    q0[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 0);
                    q1[r] = __ldg(((const uint2 *) (p[r] + 8 + 16 * ib)) + 1);
                }
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        q[r] = q0[r].x; q0[r].x = q0[r].y; q0[r].y = q1[r].x; q1[r].x = q1[r].y;
                    }
                    moe_fast_mul_word<T, ROWS, true, false, false>(
                        acc, q, a0, a1, m0, m1, xs[buf], lut_reg, 32 * lib + 4 * w, 16);
                }
            }
        } else {
            constexpr bool q5          = type == GGML_TYPE_Q5_K;
            constexpr int  qs_off      = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
            constexpr int  c_per_chunk = K_CHUNK / 64;
            uint4 h[ROWS];
            float dall[ROWS], dmin[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                h[r]    = __ldg((const uint4 *) p[r]);
                dall[r] = moe_half(h[r].x & 0xFFFF);
                dmin[r] = moe_half(h[r].x >> 16);
            }
            for (int lc = 0; lc < c_per_chunk; ++lc) {
                const int c = ch * c_per_chunk + lc;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int j0  = 2 * c,     sh0 = 8 * (j0 & 3);
                    const uint32_t b00 = (h[r].y >> sh0) & 0xFF, b10 = (h[r].z >> sh0) & 0xFF, b20 = (h[r].w >> sh0) & 0xFF;
                    const uint32_t sc0 = j0 < 4 ? b00 & 63 : (b20 & 0xF) | ((b00 >> 6) << 4);
                    const uint32_t mn0 = j0 < 4 ? b10 & 63 : (b20 >>  4) | ((b10 >> 6) << 4);
                    a0[r] = dall[r] * sc0;
                    m0[r] = dmin[r] * mn0;
                    const int j1  = 2 * c + 1, sh1 = 8 * (j1 & 3);
                    const uint32_t b01 = (h[r].y >> sh1) & 0xFF, b11 = (h[r].z >> sh1) & 0xFF, b21 = (h[r].w >> sh1) & 0xFF;
                    const uint32_t sc1 = j1 < 4 ? b01 & 63 : (b21 & 0xF) | ((b01 >> 6) << 4);
                    const uint32_t mn1 = j1 < 4 ? b11 & 63 : (b21 >>  4) | ((b11 >> 6) << 4);
                    a1[r] = dall[r] * sc1;
                    m1[r] = dmin[r] * mn1;
                }
                for (int half32 = 0; half32 < 2; ++half32) {
                    uint4 qv[ROWS], hv[ROWS];
                    uint32_t qh[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        qv[r] = __ldg((const uint4 *) (p[r] + qs_off + 32 * c + 16 * half32));
                        if constexpr (q5) {
                            hv[r] = __ldg((const uint4 *) (p[r] + offsetof(block_q5_K, qh) + 16 * half32));
                        }
                    }
#pragma unroll 1
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            q[r] = qv[r].x; qv[r].x = qv[r].y; qv[r].y = qv[r].z; qv[r].z = qv[r].w;
                            if constexpr (q5) {
                                qh[r] = hv[r].x; hv[r].x = hv[r].y; hv[r].y = hv[r].z; hv[r].z = hv[r].w;
                            }
                        }
                        moe_fast_mul_word<T, ROWS, false, true, USE_MF, q5>(
                            acc, q, a0, a1, m0, m1, xs[buf], lut_reg, 64 * lc + 16 * half32 + 4 * w, 32, qh, 2 * c);
                    }
                }
            }
        }
        if (ch == CHUNKS_PER_SB - 1) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                p[r] += block_bytes;
            }
        }
        if (ci + 1 < total_chunks) {
            __syncthreads();
        }
    }
}

template <ggml_type type, int T, int ROWS, bool USE_MF, int MIN_BLOCKS>
__launch_bounds__(MOE_THREADS, MIN_BLOCKS)
static __global__ void k_moe_gemm_fast_db(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }
    constexpr int K_CHUNK = moe_fast_db_k_chunk<T>();
    __shared__ __align__(16) float xs[2][K_CHUNK * T];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + tid * ROWS;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);

        float acc[ROWS][T];
        moe_fast_tile_gemm_db<type, T, ROWS, USE_MF, 128>(
            acc, xs, We, X, src, n_sb, nb01_u32, nx, lut_reg, tid, tile == tile_start);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int o = dst[t];
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny + row0;
                if constexpr (ROWS == 4) {
                    *(float4 *) y = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                } else if constexpr (ROWS == 2) {
                    *(float2 *) y = make_float2(acc[0][t], acc[1][t]);
                } else {
                    y[0] = acc[0][t];
                }
            }
        }
    }
}

template <ggml_type type, int T, int ROWS, bool USE_MF, int MIN_BLOCKS>
__launch_bounds__(2 * MOE_THREADS, MIN_BLOCKS)
static __global__ void k_moe_gemm_fast_db_glu(
        const char * __restrict__ W_gate, const char * __restrict__ W_up,
        const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int K_CHUNK = moe_fast_db_k_chunk<T>();
    constexpr int T_CHUNK = (T >= 8) ? 4 : 2;
    static_assert(T_CHUNK * ROWS * MOE_THREADS <= 2 * K_CHUNK * T, "xs reuse overflow in k_moe_gemm_fast_db_glu");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }
    __shared__ __align__(16) float xs[2][K_CHUNK * T];
    float * const xs_flat = &xs[0][0];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int is_up       = tid >> 7;
    const int ltid        = tid & 127;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + ltid * ROWS;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[ltid & 15] : 0.0f;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = (is_up ? W_up : W_gate) + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);

        float acc[ROWS][T];
        moe_fast_tile_gemm_db<type, T, ROWS, USE_MF, 256>(
            acc, xs, We, X, src, n_sb, nb01_u32, nx, lut_reg, tid, tile == tile_start);

#pragma unroll
        for (int t0 = 0; t0 < T; t0 += T_CHUNK) {
            __syncthreads();
            if (!is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    if (dst[t0 + dt] >= 0) {
                        float * gbuf = xs_flat + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            gbuf[r] = acc[r][t0 + dt];
                        }
                    }
                }
            }
            __syncthreads();
            if (is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    const int o = dst[t0 + dt];
                    if (o >= 0) {
                        const float * gbuf = xs_flat + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
                        float * y = Y + int64_t(o) * ny + row0;
                        if constexpr (ROWS == 4) {
                            const float g0 = gbuf[0], g1 = gbuf[1], g2 = gbuf[2], g3 = gbuf[3];
                            *(float4 *) y = make_float4(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt],
                                (g2 / (1.0f + expf(-g2))) * acc[2][t0 + dt],
                                (g3 / (1.0f + expf(-g3))) * acc[3][t0 + dt]);
                        } else if constexpr (ROWS == 2) {
                            const float g0 = gbuf[0], g1 = gbuf[1];
                            *(float2 *) y = make_float2(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt]);
                        } else {
                            const float g0 = gbuf[0];
                            y[0] = (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt];
                        }
                    }
                }
            }
        }
    }
}

struct moe_fast_tile_bufs {
    ggml_cuda_pool_alloc<int32_t> pool;
    int32_t * d_ntiles = nullptr;
    int32_t * d_exp[4] = {};
    int32_t * d_src[4] = {};
    int32_t * d_dst[4] = {};
    int64_t   max_t[4] = {};
    int       maxt_w   = 32;
    explicit moe_fast_tile_bufs(ggml_cuda_pool & p) : pool(p) {}
};

/* PF600_FINISH_MOE_FAST_CACHE_TB */
static bool moe_fast_cache_tb_enabled() {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_MOE_FAST_CACHE_TB");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

struct moe_fast_tb_cache_entry {
    int32_t *           d_buf        = nullptr;
    size_t              cap_ints     = 0;
    cudaStream_t        last_stream  = nullptr;
    bool                valid        = false;
    const ggml_tensor * ids_ptr      = nullptr;
    const void *        ids_data     = nullptr;
    int64_t             ids_s0       = 0;
    int64_t             ids_s1       = 0;
    int                 n_experts    = 0;
    int                 n_used       = 0;
    int                 n_refs       = 0;
    int                 maxt_w       = 32;
    int                 t32_min      = 24;
    bool                expert_order = true;
    int                 n_seen_w     = 0;
    const void *        seen_w[2]    = {};
    int32_t *           d_ntiles     = nullptr;
    int32_t *           d_exp[4]     = {};
    int32_t *           d_src[4]     = {};
    int32_t *           d_dst[4]     = {};
    int64_t             max_t[4]     = {};
};

static moe_fast_tb_cache_entry & moe_fast_tb_cache_for(const int dev) {
    static moe_fast_tb_cache_entry caches[GGML_CUDA_MAX_DEVICES];
    return caches[dev];
}

static void moe_fast_build_tiles(
        moe_fast_tile_bufs & tb, const moe_fast_config & cfg,
        const ggml_tensor * W, const ggml_tensor * X, const ggml_tensor * ids,
        const int n_used, cudaStream_t stream,
        moe_fast_tb_cache_entry * cache = nullptr) {
    const int n_experts = (int) W->ne[2];
    const int n_refs    = (int) (ids->ne[0] * X->ne[2]);
    const int nx1       = (int) X->ne[1];
    tb.maxt_w           = cfg.t32 ? 32 : 16;

    static constexpr int widths[4] = { 32, 16, 8, 4 };
    const int max_t1_per_exp = (cfg.t32_min > 25) ? 2 : 1;
    tb.max_t[0] = tb.maxt_w >= 32 ? n_refs / cfg.t32_min : 0;
    tb.max_t[1] = tb.maxt_w >= 32 ? std::min<int64_t>(int64_t(n_experts) * max_t1_per_exp, n_refs / 9) : (n_refs / 9);
    tb.max_t[2] = std::min<int64_t>(n_experts, n_refs / 5);
    tb.max_t[3] = std::min<int64_t>(n_experts, n_refs);

    constexpr size_t k_max_smem = 48u * 1024u;
    const size_t smem_ints = (size_t) (cfg.expert_order ? 7 : 3) * (size_t) n_experts + 1;
    const bool use_smem = smem_ints * sizeof(int32_t) <= k_max_smem;

    size_t off = 0;
    const size_t off_ntiles = off; off += 4;
    size_t off_counts = 0, off_start = 0, off_next = 0, off_tc = 0;
    if (!use_smem) {
        off_counts = off; off += (size_t) n_experts;
        off_start  = off; off += (size_t) n_experts + 1;
        off_next   = off; off += (size_t) n_experts;
        if (cfg.expert_order) {
            off_tc = off; off += (size_t) 4 * (size_t) n_experts;
        }
    }
    const size_t off_order = off; off += (size_t) n_refs;
    size_t off_exp[4], off_src[4], off_dst[4];
    for (int w = 0; w < 4; ++w) {
        off_exp[w] = off; off += (size_t) tb.max_t[w];
        off_src[w] = off; off += (size_t) tb.max_t[w] * widths[w];
        off_dst[w] = off; off += (size_t) tb.max_t[w] * widths[w];
    }

    const size_t need_ints = GGML_PAD(off, 16384);
    int32_t * p = nullptr;
    if (cache != nullptr) {
        if (need_ints > cache->cap_ints) {
            if (cache->d_buf != nullptr) {
                CUDA_CHECK(cudaFree(cache->d_buf));
                cache->d_buf    = nullptr;
                cache->cap_ints = 0;
            }
            int32_t * nb = nullptr;
            if (cudaMalloc(&nb, need_ints * sizeof(int32_t)) == cudaSuccess) {
                cache->d_buf    = nb;
                cache->cap_ints = need_ints;
                p = nb;
            } else {
                (void) cudaGetLastError();
                cache->valid = false;
                cache = nullptr;
                tb.pool.alloc(need_ints);
                p = tb.pool.ptr;
            }
        } else {
            p = cache->d_buf;
        }
    } else {
        tb.pool.alloc(need_ints);
        p = tb.pool.ptr;
    }
    tb.d_ntiles = p + off_ntiles;
    for (int w = 0; w < 4; ++w) {
        tb.d_exp[w] = tb.max_t[w] > 0 ? p + off_exp[w] : nullptr;
        tb.d_src[w] = tb.max_t[w] > 0 ? p + off_src[w] : nullptr;
        tb.d_dst[w] = tb.max_t[w] > 0 ? p + off_dst[w] : nullptr;
    }

    const int64_t ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
    if (cache != nullptr) {
        cache->last_stream  = stream;
        cache->valid        = true;
        cache->ids_ptr      = ids;
        cache->ids_data     = ids->data;
        cache->ids_s0       = ids_s0;
        cache->ids_s1       = ids_s1;
        cache->n_experts    = n_experts;
        cache->n_used       = n_used;
        cache->n_refs       = n_refs;
        cache->maxt_w       = tb.maxt_w;
        cache->t32_min      = cfg.t32_min;
        cache->expert_order = cfg.expert_order;
        cache->n_seen_w     = 1;
        cache->seen_w[0]    = W->data;
        cache->seen_w[1]    = nullptr;
        cache->d_ntiles     = tb.d_ntiles;
        for (int w = 0; w < 4; ++w) {
            cache->d_exp[w] = tb.d_exp[w];
            cache->d_src[w] = tb.d_src[w];
            cache->d_dst[w] = tb.d_dst[w];
            cache->max_t[w] = tb.max_t[w];
        }
    }
    const int used_shift = moe_fast_pow2_shift(n_used);
    const int nx1_shift  = moe_fast_pow2_shift(nx1);
    const size_t smem_bytes = use_smem ? smem_ints * sizeof(int32_t) : 0;

    if (cfg.expert_order && use_smem) {
        k_moe_build_tiles_fast<true, true><<<1, 256, smem_bytes, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, tb.maxt_w, cfg.t32_min, used_shift, nx1_shift,
            nullptr, nullptr, nullptr, nullptr, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3]);
    } else if (cfg.expert_order) {
        k_moe_build_tiles_fast<true, false><<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, tb.maxt_w, cfg.t32_min, used_shift, nx1_shift,
            p + off_counts, p + off_start, p + off_next, p + off_tc, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3]);
    } else if (use_smem) {
        k_moe_build_tiles_fast<false, true><<<1, 256, smem_bytes, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, tb.maxt_w, cfg.t32_min, used_shift, nx1_shift,
            nullptr, nullptr, nullptr, nullptr, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3]);
    } else {
        k_moe_build_tiles_fast<false, false><<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, tb.maxt_w, cfg.t32_min, used_shift, nx1_shift,
            p + off_counts, p + off_start, p + off_next, nullptr, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT>
static void moe_fast_launch_kernel_raw(
        const char * W_data, const float * X_data, float * Y_data,
        const int32_t * d_ntiles, const int32_t * d_exp, const int32_t * d_src, const int32_t * d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const dim3 grid, const int swap_grid, cudaStream_t stream) {
    const moe_fast_config & cfg = moe_fast_get_config();
    if constexpr (!USE_PRMT && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K)) {
        if (cfg.wpipe) {
            if constexpr (T == 16 && ROWS == 4) {
                if constexpr (type == GGML_TYPE_IQ4_XS) {
                    if (cfg.wpipe_xdb) {
                        k_moe_gemm_fast_wpipe<type, 16, 4, 1, true, true, 3><<<grid, MOE_THREADS, 0, stream>>>(
                            W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
                    } else {
                        k_moe_gemm_fast_wpipe<type, 16, 4, 2, false, false, 3><<<grid, MOE_THREADS, 0, stream>>>(
                            W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
                    }
                } else {
                    k_moe_gemm_fast_wpipe<type, 16, 4, 2, false, true, 3><<<grid, MOE_THREADS, 0, stream>>>(
                        W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            } else if constexpr (T == 32 && ROWS == 4) {
                k_moe_gemm_fast_wpipe<type, 32, 4, 0, false, true, 2><<<grid, MOE_THREADS, 0, stream>>>(
                    W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
                CUDA_CHECK(cudaGetLastError());
                return;
            } else if constexpr (T == 32 && ROWS == 2) {
                k_moe_gemm_fast_wpipe<type, 32, 2, 0, false, false, 3><<<grid, MOE_THREADS, 0, stream>>>(
                    W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
    }
    if constexpr (T == 16 || T == 8) {
        if (cfg.swz) {
            constexpr int SWZ = (T == 16) ? 2 : 1;
            k_moe_gemm_fast_swz<type, T, ROWS, USE_PRMT, SWZ><<<grid, MOE_THREADS, 0, stream>>>(
                W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    k_moe_gemm_fast<type, T, ROWS, USE_PRMT><<<grid, MOE_THREADS, 0, stream>>>(
        W_data, X_data, Y_data, d_ntiles, d_exp, d_src, d_dst, n_sb, nb01_u32, nb02, nx, ny, swap_grid);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT>
static void moe_fast_launch_single(
        const ggml_tensor * dst, const moe_fast_tile_bufs & tb, const int w,
        const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (W->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    moe_fast_launch_kernel_raw<type, T, ROWS, USE_PRMT>(
        (const char *) W->data, (const float *) X->data, (float *) dst->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(W->ne[0] / QK_K), uint32_t(W->nb[1]), W->nb[2], X->ne[0], dst->ne[0],
        grid, swap_grid ? 1 : 0, stream);
}

template <ggml_type type, int T, int ROWS, bool USE_PRMT>
static void moe_fast_launch_glu(
        const ggml_tensor * Wg, const ggml_tensor * Wu, const ggml_tensor * X, ggml_tensor * glu,
        const moe_fast_tile_bufs & tb, const int w, const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (Wu->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    k_moe_gemm_fast_glu<type, T, ROWS, USE_PRMT><<<grid, 2 * MOE_THREADS, 0, stream>>>(
        (const char *) Wg->data, (const char *) Wu->data, (const float *) X->data, (float *) glu->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(Wu->ne[0] / QK_K), uint32_t(Wu->nb[1]), Wu->nb[2], X->ne[0], glu->ne[0], swap_grid ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, bool USE_MF, int MIN_BLOCKS>
static void moe_fast_launch_single_db(
        const ggml_tensor * dst, const moe_fast_tile_bufs & tb, const int w,
        const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (W->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    k_moe_gemm_fast_db<type, T, ROWS, USE_MF, MIN_BLOCKS><<<grid, MOE_THREADS, 0, stream>>>(
        (const char *) W->data, (const float *) X->data, (float *) dst->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(W->ne[0] / QK_K), uint32_t(W->nb[1]), W->nb[2], X->ne[0], dst->ne[0], swap_grid ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, bool USE_MF, int MIN_BLOCKS>
static void moe_fast_launch_glu_db(
        const ggml_tensor * Wg, const ggml_tensor * Wu, const ggml_tensor * X, ggml_tensor * glu,
        const moe_fast_tile_bufs & tb, const int w, const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (Wu->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    k_moe_gemm_fast_db_glu<type, T, ROWS, USE_MF, MIN_BLOCKS><<<grid, 2 * MOE_THREADS, 0, stream>>>(
        (const char *) Wg->data, (const char *) Wu->data, (const float *) X->data, (float *) glu->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(Wu->ne[0] / QK_K), uint32_t(Wu->nb[1]), Wu->nb[2], X->ne[0], glu->ne[0], swap_grid ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Opt-in occupancy-tuned prefill MoE v2 path (GGML_CUDA_MOE_GEMM_FAST=2)
// ===========================================================================

static __device__ __forceinline__ void moe_fast2_write_tile_entries_warp(
        const int lane, const int w, const int e, const int tile_idx, const int first, const int n,
        const int n_used, const int nx1, const int used_shift, const int nx1_shift,
        const int32_t * __restrict__ order,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3) {
    int32_t * ew;
    int32_t * sw;
    int32_t * dw;
    int T;
    switch (w) {
        case 0:  ew = d_exp0; sw = d_src0; dw = d_dst0; T = 32; break;
        case 1:  ew = d_exp1; sw = d_src1; dw = d_dst1; T = 16; break;
        case 2:  ew = d_exp2; sw = d_src2; dw = d_dst2; T = 8;  break;
        default: ew = d_exp3; sw = d_src3; dw = d_dst3; T = 4;  break;
    }
    if (lane == 0) {
        ew[tile_idx] = e;
    }
    if (lane < T) {
        const int ref = lane < n ? order[first + lane] : -1;
        int src_val = -1;
        if (ref >= 0) {
            const int used_mask = n_used - 1;
            const int nx1_mask  = nx1 - 1;
            const int t = used_shift >= 0 ? (ref >> used_shift) : (ref / n_used);
            const int s = used_shift >= 0 ? (ref & used_mask)   : (ref - t * n_used);
            int sx = 0;
            if (nx1 != 1) {
                sx = (s < nx1) ? s : (nx1_shift >= 0 ? (s & nx1_mask) : (s % nx1));
            }
            src_val = t * nx1 + sx;
        }
        sw[int64_t(tile_idx) * T + lane] = src_val;
        dw[int64_t(tile_idx) * T + lane] = ref;
    }
}

// Single-CTA GPU counting sort + warp-coalesced tile builder (1 warp per expert).
// When STAGE_ORDER=true, order[] lives in dynamic smem alongside counts/start/next (fits ub=1024).
template <bool EXPERT_ORDER, bool USE_SMEM, bool STAGE_ORDER>
static __global__ void k_moe_build_tiles_fast2(
        const int32_t * __restrict__ ids, const int64_t ids_s0, const int64_t ids_s1,
        const int n_experts, const int n_used, const int n_refs, const int nx1,
        const int max_t_width, const int t32_min, const int used_shift, const int nx1_shift,
        int32_t * __restrict__ d_counts, int32_t * __restrict__ d_start, int32_t * __restrict__ d_next,
        int32_t * __restrict__ d_tc, int32_t * __restrict__ d_order, int32_t * __restrict__ d_n_tiles,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3) {
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int wid       = tid >> 5;
    const int used_mask = n_used - 1;

    __shared__ int32_t s_warp[8];
    int32_t * counts;
    int32_t * start;
    int32_t * next;
    int32_t * tc;
    int32_t * order;
    if constexpr (USE_SMEM) {
        extern __shared__ int32_t tile_smem2[];
        counts = tile_smem2;
        start  = counts + n_experts;
        next   = start + n_experts + 1;
        if constexpr (EXPERT_ORDER) {
            tc    = next + n_experts;
            order = STAGE_ORDER ? (tc + 4 * n_experts) : d_order;
        } else {
            tc    = nullptr;
            order = STAGE_ORDER ? (next + n_experts) : d_order;
        }
    } else {
        counts = d_counts;
        start  = d_start;
        next   = d_next;
        tc     = d_tc;
        order  = d_order;
    }

    if (tid < 4) {
        d_n_tiles[tid] = 0;
    }
    for (int e = tid; e < n_experts; e += 256) {
        counts[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    int running = 0;
    for (int base = 0; base < n_experts; base += 256) {
        const int e    = base + tid;
        const int v    = e < n_experts ? counts[e] : 0;
        const int incl = moe_fast_block_scan_incl(v, s_warp);
        if (e < n_experts) {
            const int excl = running + incl - v;
            start[e] = excl;
            next[e]  = excl;
        }
        running += s_warp[7];
        __syncthreads();
    }
    if (tid == 0) {
        start[n_experts] = running;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            order[atomicAdd(&next[e], 1)] = i;
        }
    }
    __syncthreads();

    if constexpr (EXPERT_ORDER) {
        for (int e = tid; e < n_experts; e += 256) {
            int rem = start[e + 1] - start[e];
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            while (rem > 0) {
                if      (max_t_width >= 32 && rem >= t32_min) { ++c0; rem -= (rem < 32 ? rem : 32); }
                else if (max_t_width >= 16 && rem > 8)        { ++c1; rem -= (rem < 16 ? rem : 16); }
                else if (max_t_width >= 8  && rem > 4)        { ++c2; rem -= (rem < 8  ? rem : 8);  }
                else                                          { ++c3; rem -= (rem < 4  ? rem : 4);  }
            }
            tc[0 * n_experts + e] = c0;
            tc[1 * n_experts + e] = c1;
            tc[2 * n_experts + e] = c2;
            tc[3 * n_experts + e] = c3;
        }
        __syncthreads();

        for (int w = 0; w < 4; ++w) {
            if (w == 0 && max_t_width < 32) {
                continue;
            }
            int w_run = 0;
            for (int base = 0; base < n_experts; base += 256) {
                const int e    = base + tid;
                const int v    = e < n_experts ? tc[w * n_experts + e] : 0;
                const int incl = moe_fast_block_scan_incl(v, s_warp);
                if (e < n_experts) {
                    tc[w * n_experts + e] = w_run + incl - v;
                }
                w_run += s_warp[7];
                __syncthreads();
            }
            if (tid == 0) {
                d_n_tiles[w] = w_run;
            }
        }
        __syncthreads();

        // 1 warp per expert -> fully coalesced order[] reads and ds[]/dd[] writes.
        for (int e = wid; e < n_experts; e += 8) {
            const int s0 = start[e];
            const int s1 = start[e + 1];
            int idx0 = tc[0 * n_experts + e];
            int idx1 = tc[1 * n_experts + e];
            int idx2 = tc[2 * n_experts + e];
            int idx3 = tc[3 * n_experts + e];
            for (int i = s0; i < s1; ) {
                const int left = s1 - i;
                int w, T, tile_idx;
                if      (max_t_width >= 32 && left >= t32_min) { w = 0; T = 32; tile_idx = idx0++; }
                else if (max_t_width >= 16 && left > 8)        { w = 1; T = 16; tile_idx = idx1++; }
                else if (max_t_width >= 8  && left > 4)        { w = 2; T = 8;  tile_idx = idx2++; }
                else                                           { w = 3; T = 4;  tile_idx = idx3++; }
                const int n = left < T ? left : T;
                moe_fast2_write_tile_entries_warp(
                    lane, w, e, tile_idx, i, n, n_used, nx1, used_shift, nx1_shift, order,
                    d_exp0, d_src0, d_dst0, d_exp1, d_src1, d_dst1,
                    d_exp2, d_src2, d_dst2, d_exp3, d_src3, d_dst3);
                i += n;
            }
        }
    } else {
        // 1 warp per expert: lane 0 reserves tile_idx once, all lanes emit coalesced ds[]/dd[].
        for (int e = wid; e < n_experts; e += 8) {
            const int s0 = start[e];
            const int s1 = start[e + 1];
            for (int i = s0; i < s1; ) {
                const int left = s1 - i;
                int w, T;
                if      (max_t_width >= 32 && left >= t32_min) { w = 0; T = 32; }
                else if (max_t_width >= 16 && left > 8)        { w = 1; T = 16; }
                else if (max_t_width >= 8  && left > 4)        { w = 2; T = 8;  }
                else                                           { w = 3; T = 4;  }
                const int n = left < T ? left : T;
                int tile_idx = 0;
                if (lane == 0) {
                    tile_idx = atomicAdd(&d_n_tiles[w], 1);
                }
                tile_idx = __shfl_sync(0xffffffffu, tile_idx, 0);
                moe_fast2_write_tile_entries_warp(
                    lane, w, e, tile_idx, i, n, n_used, nx1, used_shift, nx1_shift, order,
                    d_exp0, d_src0, d_dst0, d_exp1, d_src1, d_dst1,
                    d_exp2, d_src2, d_dst2, d_exp3, d_src3, d_dst3);
                i += n;
            }
        }
    }
}

template <int T>
static __host__ __device__ constexpr int moe_fast2_k_chunk() {
    // Double-buffered xs[2][K_CHUNK * T] stays <= 16 KB at T=32/16 and 8 KB at T=8/4.
    return T == 32 ? 64 : (T >= 8 ? 128 : 256);
}

template <int T, int ROWS>
static __host__ __device__ constexpr int moe_fast2_glu_t_chunk() {
    constexpr int smem_floats = 2 * moe_fast2_k_chunk<T>() * T;
    constexpr int fit = smem_floats / (ROWS * MOE_THREADS);
    return fit < T ? fit : T;
}

template <int T, int K_CHUNK, int LOAD_THREADS>
static __device__ __forceinline__ void moe_fast2_load_chunk(
        float * __restrict__ xs_dst, const float4 * __restrict__ X_base,
        const int ci, const int k_base_shift, const int t_fixed, const int ltid) {
    constexpr int chunks_per_sb = QK_K / K_CHUNK;
    const int sb = ci / chunks_per_sb;
    const int ch = ci & (chunks_per_sb - 1);
    const float4 * Xr = X_base ? (X_base + sb * (QK_K / 4) + ch * (K_CHUNK / 4)) : nullptr;
#pragma unroll
    for (int i = ltid; i < (K_CHUNK / 4) * T; i += LOAD_THREADS) {
        const int j = i >> k_base_shift;
        const float4 v = Xr ? Xr[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xs_dst[(4 * j + 0) * T + t_fixed] = v.x;
        xs_dst[(4 * j + 1) * T + t_fixed] = v.y;
        xs_dst[(4 * j + 2) * T + t_fixed] = v.z;
        xs_dst[(4 * j + 3) * T + t_fixed] = v.w;
    }
}

// 4 bytes = 4 weight columns for one half (hi=0 low nibbles, hi=1 high nibbles).
// Hoists LDS.U.128 (vcur = xp[0]) BEFORE decode + FMUL to hide smem latency.
// DECODE_MODE:
//   0 = SHFL.IDX (IQ4_XS) / magic-float 0x4B000000u|idx - 8388608.0f (Q4_K, Q5_K; 0 I2F on XU pipe)
//   1 = PRMT+FADD32I (IQ4_XS) / magic-float (Q4_K, Q5_K)
//   2 = SHFL.IDX (IQ4_XS) / direct I2F (Q4_K, Q5_K)
template <int T, int ROWS, bool IS_IQ4, bool HAS_MIN, int DECODE_MODE, int HI, bool HAS_HI = false>
static __device__ __forceinline__ void moe_fast2_mul_half(
        float (&acc)[ROWS][T], const uint32_t (&q)[ROWS],
        const float (&a_cur)[ROWS], const float (&m_cur)[ROWS],
        const float * __restrict__ xs_cur, const float lut_reg,
        const int k_local, const int hi_off,
        const uint32_t * iv0 = nullptr, const uint32_t * iv1 = nullptr,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float4 * xp = (const float4 *) (xs_cur + (k_local + b + HI * hi_off) * T);
        float4 vcur = xp[0];
        float wv[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float code;
            if constexpr (IS_IQ4 && DECODE_MODE == 1) {
                const uint32_t v = b < 2 ? iv0[r] : iv1[r];
                if (b == 0 || b == 2) {
                    code = HI == 0 ? moe_fast_iq4_byte_f32<0>(v) : moe_fast_iq4_byte_f32<1>(v);
                } else {
                    code = HI == 0 ? moe_fast_iq4_byte_f32<2>(v) : moe_fast_iq4_byte_f32<3>(v);
                }
            } else if constexpr (IS_IQ4) {
                const uint32_t idx = (q[r] >> (8 * b + 4 * HI)) & 0xFu;
                code = __shfl_sync(0xffffffffu, lut_reg, (int) idx);
            } else {
                uint32_t idx = (q[r] >> (8 * b + 4 * HI)) & 0xFu;
                if constexpr (HAS_HI) {
                    idx |= ((qh[r] >> (8 * b + hi_bit + HI)) & 1u) << 4;
                }
                if constexpr (DECODE_MODE != 2) {
                    code = __fsub_rn(__uint_as_float(0x4B000000u | idx), 8388608.0f);
                } else {
                    code = (float) idx;
                }
            }
            wv[r] = HAS_MIN ? fmaf(a_cur[r], code, -m_cur[r]) : a_cur[r] * code;
        }
#pragma unroll
        for (int t = 0; t < T; t += 4) {
            const float4 vnxt = (t + 4 < T) ? xp[t / 4 + 1] : vcur;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][t + 0] += wv[r] * vcur.x;
                acc[r][t + 1] += wv[r] * vcur.y;
                acc[r][t + 2] += wv[r] * vcur.z;
                acc[r][t + 3] += wv[r] * vcur.w;
            }
            vcur = vnxt;
        }
    }
}

template <int T, int ROWS, bool IS_IQ4, bool HAS_MIN, int DECODE_MODE, bool HAS_HI = false>
static __device__ __forceinline__ void moe_fast2_mul_word(
        float (&acc)[ROWS][T], const uint32_t (&q)[ROWS],
        const float (&a0)[ROWS], const float (&a1)[ROWS],
        const float (&m0)[ROWS], const float (&m1)[ROWS],
        const float * __restrict__ xs_cur, const float lut_reg,
        const int k_local, const int hi_off,
        const uint32_t * qh = nullptr, const int hi_bit = 0) {
    uint32_t iv0[ROWS], iv1[ROWS];
    if constexpr (IS_IQ4 && DECODE_MODE == 1) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            moe_fast_iq4_prmt_u8(q[r], iv0[r], iv1[r]);
        }
    }
    moe_fast2_mul_half<T, ROWS, IS_IQ4, HAS_MIN, DECODE_MODE, 0, HAS_HI>(acc, q, a0, m0, xs_cur, lut_reg, k_local, hi_off, iv0, iv1, qh, hi_bit);
    moe_fast2_mul_half<T, ROWS, IS_IQ4, HAS_MIN, DECODE_MODE, 1, HAS_HI>(acc, q, a1, m1, xs_cur, lut_reg, k_local, hi_off, iv0, iv1, qh, hi_bit);
}

// Compute one K_CHUNK of quantized weights against xs_cur.
// Recomputes row pointers from p_sb + r*nb01_u32 and reloads headers/words via __ldg
// instead of keeping p[ROWS], h[ROWS], and qv[ROWS] live across loops -> REG <= 128, STACK:0.
template <ggml_type type, int T, int ROWS, int K_CHUNK, int DECODE_MODE>
static __device__ __forceinline__ void moe_fast2_compute_chunk(
        float (&acc)[ROWS][T], const float * __restrict__ xs_cur,
        const char * __restrict__ p_sb, const int ch,
        const uint32_t nb01_u32, const float lut_reg) {
    float a0[ROWS], a1[ROWS];
    float m0[ROWS], m1[ROWS];
    uint32_t q[ROWS];

    if constexpr (type == GGML_TYPE_IQ4_XS) {
        constexpr int ib_per_chunk = K_CHUNK / 32;
#pragma unroll 1
        for (int lib = 0; lib < ib_per_chunk; ++lib) {
            const int ib = ch * ib_per_chunk + lib;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const char * pr = p_sb + uint64_t(r) * uint64_t(nb01_u32);
                const uint2 h = __ldg((const uint2 *) pr);
                const float d  = moe_half(h.x & 0xFFFF);
                const uint32_t sh = h.x >> 16;
                const uint32_t sl = h.y;
                const int ls = int(((sl >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                a0[r] = d * ls;
            }
#pragma unroll 1
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const char * pr = p_sb + uint64_t(r) * uint64_t(nb01_u32);
                    q[r] = __ldg((const uint32_t *) (pr + 8 + 16 * ib + 4 * w));
                }
                moe_fast2_mul_word<T, ROWS, true, false, DECODE_MODE>(
                    acc, q, a0, a0, m0, m0, xs_cur, lut_reg, 32 * lib + 4 * w, 16);
            }
        }
    } else {
        constexpr bool q5          = type == GGML_TYPE_Q5_K;
        constexpr int  qs_off      = q5 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
        constexpr int  c_per_chunk = K_CHUNK / 64;
#pragma unroll 1
        for (int lc = 0; lc < c_per_chunk; ++lc) {
            const int c = ch * c_per_chunk + lc;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const char * pr = p_sb + uint64_t(r) * uint64_t(nb01_u32);
                const uint4 hr  = __ldg((const uint4 *) pr);
                const float dall = moe_half(hr.x & 0xFFFF);
                const float dmin = moe_half(hr.x >> 16);
                const int j0  = 2 * c,     sh0 = 8 * (j0 & 3);
                const uint32_t b00 = (hr.y >> sh0) & 0xFF, b10 = (hr.z >> sh0) & 0xFF, b20 = (hr.w >> sh0) & 0xFF;
                const uint32_t sc0 = j0 < 4 ? b00 & 63 : (b20 & 0xF) | ((b00 >> 6) << 4);
                const uint32_t mn0 = j0 < 4 ? b10 & 63 : (b20 >>  4) | ((b10 >> 6) << 4);
                a0[r] = dall * sc0;
                m0[r] = dmin * mn0;
                const int j1  = 2 * c + 1, sh1 = 8 * (j1 & 3);
                const uint32_t b01 = (hr.y >> sh1) & 0xFF, b11 = (hr.z >> sh1) & 0xFF, b21 = (hr.w >> sh1) & 0xFF;
                const uint32_t sc1 = j1 < 4 ? b01 & 63 : (b21 & 0xF) | ((b01 >> 6) << 4);
                const uint32_t mn1 = j1 < 4 ? b11 & 63 : (b21 >>  4) | ((b11 >> 6) << 4);
                a1[r] = dall * sc1;
                m1[r] = dmin * mn1;
            }
#pragma unroll 1
            for (int half32 = 0; half32 < 2; ++half32) {
                uint32_t qh[ROWS];
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const char * pr = p_sb + uint64_t(r) * uint64_t(nb01_u32);
                        q[r] = __ldg((const uint32_t *) (pr + qs_off + 32 * c + 16 * half32 + 4 * w));
                        if constexpr (q5) {
                            qh[r] = __ldg((const uint32_t *) (pr + offsetof(block_q5_K, qh) + 16 * half32 + 4 * w));
                        }
                    }
                    moe_fast2_mul_word<T, ROWS, false, true, DECODE_MODE, q5>(
                        acc, q, a0, a1, m0, m1, xs_cur, lut_reg, 64 * lc + 16 * half32 + 4 * w, 32, qh, 2 * c);
                }
            }
        }
    }
}

template <ggml_type type, int T, int ROWS, int DECODE_MODE, int MIN_BLOCKS>
__launch_bounds__(MOE_THREADS, MIN_BLOCKS)
static __global__ void k_moe_gemm_fast2(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    constexpr int K_CHUNK       = moe_fast2_k_chunk<T>();
    constexpr int CHUNKS_PER_SB = QK_K / K_CHUNK;
    constexpr int T_SHIFT       = T == 32 ? 5 : (T == 16 ? 4 : (T == 8 ? 3 : 2));
    constexpr int block_bytes   = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                                : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                           : (int) sizeof(block_q5_K);

    __shared__ __align__(16) float xs[2][K_CHUNK * T];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row0        = row_blk * (ROWS * MOE_THREADS) + tid * ROWS;
    const int t_fixed     = tid & (T - 1);
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS && DECODE_MODE != 1) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;
    const int total_chunks = n_sb * CHUNKS_PER_SB;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);
        const int s_reg     = src[t_fixed];
        const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;

        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = 0.0f;
            }
        }

        if (total_chunks > 0) {
            if (tile != tile_start) {
                __syncthreads();
            }
            moe_fast2_load_chunk<T, K_CHUNK, MOE_THREADS>(xs[0], X_base, 0, T_SHIFT, t_fixed, tid);
            __syncthreads();

            const char * p_sb = We;
            for (int ci = 0; ci < total_chunks; ++ci) {
                const int buf = ci & 1;
                if (ci + 1 < total_chunks) {
                    moe_fast2_load_chunk<T, K_CHUNK, MOE_THREADS>(xs[buf ^ 1], X_base, ci + 1, T_SHIFT, t_fixed, tid);
                }
                const int ch = ci & (CHUNKS_PER_SB - 1);
                moe_fast2_compute_chunk<type, T, ROWS, K_CHUNK, DECODE_MODE>(
                    acc, xs[buf], p_sb, ch, nb01_u32, lut_reg);
                if (ch == CHUNKS_PER_SB - 1) {
                    p_sb += block_bytes;
                }
                if (ci + 1 < total_chunks) {
                    __syncthreads();
                }
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int o = dst[t];
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny + row0;
                if constexpr (ROWS == 4) {
                    *(float4 *) y = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                } else if constexpr (ROWS == 2) {
                    *(float2 *) y = make_float2(acc[0][t], acc[1][t]);
                } else {
                    y[0] = acc[0][t];
                }
            }
        }
    }
}

// Fused gate + up + SwiGLU v2: 256 threads (128 gate + 128 up), double-buffered xs[2][K_CHUNK * T].
// Larger T_CHUNK reuses the full 2*K_CHUNK*T smem buffer -> 2-4 epilogue barriers instead of 16.
template <ggml_type type, int T, int ROWS, int DECODE_MODE, int MIN_BLOCKS>
__launch_bounds__(2 * MOE_THREADS, MIN_BLOCKS)
static __global__ void k_moe_gemm_fast2_glu(
        const char * __restrict__ W_gate, const char * __restrict__ W_up,
        const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    constexpr int K_CHUNK       = moe_fast2_k_chunk<T>();
    constexpr int T_CHUNK       = moe_fast2_glu_t_chunk<T, ROWS>();
    constexpr int CHUNKS_PER_SB = QK_K / K_CHUNK;
    constexpr int T_SHIFT       = T == 32 ? 5 : (T == 16 ? 4 : (T == 8 ? 3 : 2));
    constexpr int block_bytes   = type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs)
                                : type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)
                                                           : (int) sizeof(block_q5_K);
    static_assert(T_CHUNK * ROWS * MOE_THREADS <= 2 * K_CHUNK * T, "xs reuse overflow in k_moe_gemm_fast2_glu");
    static_assert(T % T_CHUNK == 0, "T_CHUNK must divide T");

    __shared__ __align__(16) float xs[2][K_CHUNK * T];
    float * const xs_flat = &xs[0][0];

    const int tile_stride  = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk      = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid          = threadIdx.x;
    const int is_up        = tid >> 7;
    const int ltid         = tid & 127;
    const int row0         = row_blk * (ROWS * MOE_THREADS) + ltid * ROWS;
    const int t_fixed      = tid & (T - 1);
    const float lut_reg    = (type == GGML_TYPE_IQ4_XS && DECODE_MODE != 1) ? (float) kvalues_iq4nl[ltid & 15] : 0.0f;
    const int total_chunks = n_sb * CHUNKS_PER_SB;

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * T;
        const int32_t * dst = d_dst + int64_t(tile) * T;
        const char * We     = (is_up ? W_up : W_gate) + int64_t(d_exp[tile]) * nb02 + uint64_t(row0) * uint64_t(nb01_u32);
        const int s_reg     = src[t_fixed];
        const float4 * X_base = s_reg >= 0 ? (const float4 *) (X + int64_t(s_reg) * nx) : nullptr;

        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = 0.0f;
            }
        }

        if (total_chunks > 0) {
            if (tile != tile_start) {
                __syncthreads();
            }
            moe_fast2_load_chunk<T, K_CHUNK, 2 * MOE_THREADS>(xs[0], X_base, 0, T_SHIFT, t_fixed, tid);
            __syncthreads();

            const char * p_sb = We;
            for (int ci = 0; ci < total_chunks; ++ci) {
                const int buf = ci & 1;
                if (ci + 1 < total_chunks) {
                    moe_fast2_load_chunk<T, K_CHUNK, 2 * MOE_THREADS>(xs[buf ^ 1], X_base, ci + 1, T_SHIFT, t_fixed, tid);
                }
                const int ch = ci & (CHUNKS_PER_SB - 1);
                moe_fast2_compute_chunk<type, T, ROWS, K_CHUNK, DECODE_MODE>(
                    acc, xs[buf], p_sb, ch, nb01_u32, lut_reg);
                if (ch == CHUNKS_PER_SB - 1) {
                    p_sb += block_bytes;
                }
                if (ci + 1 < total_chunks) {
                    __syncthreads();
                }
            }
        }

        // Reuse full xs[2][K_CHUNK * T] buffer for chunked gate -> up SwiGLU handoff.
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += T_CHUNK) {
            __syncthreads();
            if (!is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    if (dst[t0 + dt] >= 0) {
                        float * gbuf = xs_flat + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            gbuf[r] = acc[r][t0 + dt];
                        }
                    }
                }
            }
            __syncthreads();
            if (is_up) {
#pragma unroll
                for (int dt = 0; dt < T_CHUNK; ++dt) {
                    const int o = dst[t0 + dt];
                    if (o >= 0) {
                        const float * gbuf = xs_flat + dt * (ROWS * MOE_THREADS) + ltid * ROWS;
                        float * y = Y + int64_t(o) * ny + row0;
                        if constexpr (ROWS == 4) {
                            const float g0 = gbuf[0], g1 = gbuf[1], g2 = gbuf[2], g3 = gbuf[3];
                            *(float4 *) y = make_float4(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt],
                                (g2 / (1.0f + expf(-g2))) * acc[2][t0 + dt],
                                (g3 / (1.0f + expf(-g3))) * acc[3][t0 + dt]);
                        } else if constexpr (ROWS == 2) {
                            const float g0 = gbuf[0], g1 = gbuf[1];
                            *(float2 *) y = make_float2(
                                (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt],
                                (g1 / (1.0f + expf(-g1))) * acc[1][t0 + dt]);
                        } else {
                            const float g0 = gbuf[0];
                            y[0] = (g0 / (1.0f + expf(-g0))) * acc[0][t0 + dt];
                        }
                    }
                }
            }
        }
    }
}

static void moe_fast2_build_tiles(
        moe_fast_tile_bufs & tb, const moe_fast2_config & cfg,
        const ggml_tensor * W, const ggml_tensor * X, const ggml_tensor * ids,
        const int n_used, cudaStream_t stream) {
    const int n_experts = (int) W->ne[2];
    const int n_refs    = (int) (ids->ne[0] * X->ne[2]);
    const int nx1       = (int) X->ne[1];
    tb.maxt_w           = cfg.t32 ? 32 : 16;

    const bool expert_order = cfg.expert_order >= 0 ? (cfg.expert_order != 0) : (n_refs > 32 * n_experts);

    static constexpr int widths[4] = { 32, 16, 8, 4 };
    const int max_t1_per_exp = (cfg.t32_min > 25) ? 2 : 1;
    tb.max_t[0] = (tb.maxt_w >= 32 && n_refs >= cfg.t32_min) ? n_refs / cfg.t32_min : 0;
    tb.max_t[1] = (tb.maxt_w >= 16 && n_refs >= 9)
        ? (tb.maxt_w >= 32 ? std::min<int64_t>(int64_t(n_experts) * max_t1_per_exp, n_refs / 9) : (n_refs / 9))
        : 0;
    tb.max_t[2] = (n_refs >= 5) ? std::min<int64_t>(n_experts, n_refs / 5) : 0;
    tb.max_t[3] = std::min<int64_t>(n_experts, n_refs);

    constexpr size_t k_max_smem = 48u * 1024u - 256u; // reserve headroom for static s_warp[8] + alignment
    const size_t smem_base_ints = (size_t) (expert_order ? 7 : 3) * (size_t) n_experts + 1;
    const bool use_smem    = smem_base_ints * sizeof(int32_t) <= k_max_smem;
    const bool stage_order = use_smem && (smem_base_ints + (size_t) n_refs) * sizeof(int32_t) <= k_max_smem;

    size_t off = 0;
    const size_t off_ntiles = off; off = GGML_PAD(off + 4, 32);
    size_t off_counts = 0, off_start = 0, off_next = 0, off_tc = 0;
    if (!use_smem) {
        off_counts = off; off = GGML_PAD(off + (size_t) n_experts, 32);
        off_start  = off; off = GGML_PAD(off + (size_t) n_experts + 1, 32);
        off_next   = off; off = GGML_PAD(off + (size_t) n_experts, 32);
        if (expert_order) {
            off_tc = off; off = GGML_PAD(off + (size_t) 4 * (size_t) n_experts, 32);
        }
    }
    size_t off_order = 0;
    if (!stage_order) {
        off_order = off; off = GGML_PAD(off + (size_t) n_refs, 32);
    }
    size_t off_exp[4], off_src[4], off_dst[4];
    for (int w = 0; w < 4; ++w) {
        off_exp[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w], 32);
        off_src[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w] * widths[w], 32);
        off_dst[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w] * widths[w], 32);
    }

    tb.pool.alloc(GGML_PAD(off, 16384));
    int32_t * p = tb.pool.ptr;
    tb.d_ntiles = p + off_ntiles;
    for (int w = 0; w < 4; ++w) {
        tb.d_exp[w] = tb.max_t[w] > 0 ? p + off_exp[w] : nullptr;
        tb.d_src[w] = tb.max_t[w] > 0 ? p + off_src[w] : nullptr;
        tb.d_dst[w] = tb.max_t[w] > 0 ? p + off_dst[w] : nullptr;
    }

    const int64_t ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const int used_shift = moe_fast_pow2_shift(n_used);
    const int nx1_shift  = moe_fast_pow2_shift(nx1);
    const size_t smem_bytes = use_smem
        ? (smem_base_ints + (stage_order ? (size_t) n_refs : 0)) * sizeof(int32_t)
        : 0;
    int32_t * d_order_ptr = stage_order ? nullptr : (p + off_order);

    auto launch = [&](auto eo_tag, auto sm_tag, auto so_tag) {
        constexpr bool EO = decltype(eo_tag)::value;
        constexpr bool SM = decltype(sm_tag)::value;
        constexpr bool SO = decltype(so_tag)::value;
        k_moe_build_tiles_fast2<EO, SM, SO><<<1, 256, smem_bytes, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, tb.maxt_w, cfg.t32_min, used_shift, nx1_shift,
            SM ? nullptr : (p + off_counts),
            SM ? nullptr : (p + off_start),
            SM ? nullptr : (p + off_next),
            (SM || !EO) ? nullptr : (p + off_tc),
            d_order_ptr, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3]);
    };

    if (expert_order && stage_order) {
        launch(std::true_type(),  std::true_type(),  std::true_type());
    } else if (expert_order && use_smem) {
        launch(std::true_type(),  std::true_type(),  std::false_type());
    } else if (expert_order) {
        launch(std::true_type(),  std::false_type(), std::false_type());
    } else if (stage_order) {
        launch(std::false_type(), std::true_type(),  std::true_type());
    } else if (use_smem) {
        launch(std::false_type(), std::true_type(),  std::false_type());
    } else {
        launch(std::false_type(), std::false_type(), std::false_type());
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, int DECODE_MODE, int MIN_BLOCKS>
static void moe_fast2_launch_single(
        const ggml_tensor * dst, const moe_fast_tile_bufs & tb, const int w,
        const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (W->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    k_moe_gemm_fast2<type, T, ROWS, DECODE_MODE, MIN_BLOCKS><<<grid, MOE_THREADS, 0, stream>>>(
        (const char *) W->data, (const float *) X->data, (float *) dst->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(W->ne[0] / QK_K), uint32_t(W->nb[1]), W->nb[2], X->ne[0], dst->ne[0], swap_grid ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int T, int ROWS, int DECODE_MODE, int MIN_BLOCKS>
static void moe_fast2_launch_glu(
        const ggml_tensor * Wg, const ggml_tensor * Wu, const ggml_tensor * X, ggml_tensor * glu,
        const moe_fast_tile_bufs & tb, const int w, const bool swap_grid_cfg, cudaStream_t stream) {
    if (tb.max_t[w] <= 0) {
        return;
    }
    const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
    const int gridY = (int) (Wu->ne[1] / (ROWS * MOE_THREADS));
    const bool swap_grid = swap_grid_cfg && gridY > 1 && gridY <= 65535;
    const dim3 grid = swap_grid ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                : dim3((unsigned) gx, (unsigned) gridY, 1);
    k_moe_gemm_fast2_glu<type, T, ROWS, DECODE_MODE, MIN_BLOCKS><<<grid, 2 * MOE_THREADS, 0, stream>>>(
        (const char *) Wg->data, (const char *) Wu->data, (const float *) X->data, (float *) glu->data,
        tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
        int(Wu->ne[0] / QK_K), uint32_t(Wu->nb[1]), Wu->nb[2], X->ne[0], glu->ne[0], swap_grid ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_moe_gemm_fast2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const moe_fast2_config & cfg = moe_fast2_get_config();
    const ggml_tensor * W   = dst->src[0];
    const ggml_tensor * X   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int n_experts     = (int) W->ne[2];
    const int n_used        = (int) dst->ne[1];
    const int n_refs        = (int) (ids->ne[0] * X->ne[2]);
    if (n_refs <= 0 || n_experts <= 0 || n_used <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    moe_fast_tile_bufs tb(ctx.pool());
    moe_fast2_build_tiles(tb, cfg, W, X, ids, n_used, stream);

    const int t32_rows = cfg.t32_r != 0 ? cfg.t32_r : 2;
    const int dec      = cfg.decode_mode;

    auto dispatch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        auto run = [&](auto t_tag, auto r_tag, auto mb_tag, const int w) {
            constexpr int T  = decltype(t_tag)::value;
            constexpr int R  = decltype(r_tag)::value;
            constexpr int MB = decltype(mb_tag)::value;
            if constexpr (t == GGML_TYPE_IQ4_XS) {
                if (dec == 1) {
                    moe_fast2_launch_single<t, T, R, 1, MB>(dst, tb, w, cfg.swap_grid, stream);
                } else {
                    moe_fast2_launch_single<t, T, R, 0, MB>(dst, tb, w, cfg.swap_grid, stream);
                }
            } else {
                if (dec == 2) {
                    moe_fast2_launch_single<t, T, R, 2, MB>(dst, tb, w, cfg.swap_grid, stream);
                } else {
                    moe_fast2_launch_single<t, T, R, 0, MB>(dst, tb, w, cfg.swap_grid, stream);
                }
            }
        };
        const int t16_rows = cfg.t16_r != 0 ? cfg.t16_r : 4;
        if (tb.max_t[0] > 0) {
            if (t32_rows == 1) {
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 1>(), std::integral_constant<int, 6>(), 0);
            } else {
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), std::integral_constant<int, 4>(), 0);
            }
        }
        if (tb.max_t[1] > 0) {
            if (t16_rows == 2) {
                run(std::integral_constant<int, 16>(), std::integral_constant<int, 2>(), std::integral_constant<int, 5>(), 1);
            } else {
                run(std::integral_constant<int, 16>(), std::integral_constant<int, 4>(), std::integral_constant<int, 4>(), 1);
            }
        }
        if (tb.max_t[2] > 0) {
            run(std::integral_constant<int, 8>(), std::integral_constant<int, 4>(), std::integral_constant<int, 4>(), 2);
        }
        if (tb.max_t[3] > 0) {
            run(std::integral_constant<int, 4>(), std::integral_constant<int, 4>(), std::integral_constant<int, 4>(), 3);
        }
    };
    switch (W->type) {
        case GGML_TYPE_IQ4_XS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>()); break;
        case GGML_TYPE_Q4_K:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());   break;
        default:               dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>());   break;
    }
}

static void ggml_cuda_moe_gemm_fast2_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    const moe_fast2_config & cfg = moe_fast2_get_config();
    const ggml_tensor * Wg  = gate->src[0];
    const ggml_tensor * Wu  = up->src[0];
    const ggml_tensor * X   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const int n_experts     = (int) Wu->ne[2];
    const int n_used        = (int) up->ne[1];
    const int n_refs        = (int) (ids->ne[0] * X->ne[2]);
    if (n_refs <= 0 || n_experts <= 0 || n_used <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    moe_fast_tile_bufs tb(ctx.pool());
    moe_fast2_build_tiles(tb, cfg, Wu, X, ids, n_used, stream);

    const int t32_rows = cfg.t32_r != 0 ? cfg.t32_r : 2;
    const int dec      = cfg.decode_mode;

    auto dispatch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        auto run = [&](auto t_tag, auto r_tag, auto mb_tag, const int w) {
            constexpr int T  = decltype(t_tag)::value;
            constexpr int R  = decltype(r_tag)::value;
            constexpr int MB = decltype(mb_tag)::value;
            if constexpr (t == GGML_TYPE_IQ4_XS) {
                if (dec == 1) {
                    moe_fast2_launch_glu<t, T, R, 1, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                } else {
                    moe_fast2_launch_glu<t, T, R, 0, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                }
            } else {
                if (dec == 2) {
                    moe_fast2_launch_glu<t, T, R, 2, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                } else {
                    moe_fast2_launch_glu<t, T, R, 0, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                }
            }
        };
        const int t16_rows = cfg.t16_r != 0 ? cfg.t16_r : 4;
        if (tb.max_t[0] > 0) {
            if (t32_rows == 1) {
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 1>(), std::integral_constant<int, 3>(), 0);
            } else {
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), std::integral_constant<int, 2>(), 0);
            }
        }
        if (tb.max_t[1] > 0) {
            if (t16_rows == 2) {
                if constexpr (t == GGML_TYPE_Q4_K) {
                    run(std::integral_constant<int, 16>(), std::integral_constant<int, 2>(), std::integral_constant<int, 3>(), 1);
                } else {
                    run(std::integral_constant<int, 16>(), std::integral_constant<int, 2>(), std::integral_constant<int, 2>(), 1);
                }
            } else {
                run(std::integral_constant<int, 16>(), std::integral_constant<int, 4>(), std::integral_constant<int, 2>(), 1);
            }
        }
        if (tb.max_t[2] > 0) {
            run(std::integral_constant<int, 8>(), std::integral_constant<int, 4>(), std::integral_constant<int, 2>(), 2);
        }
        if (tb.max_t[3] > 0) {
            run(std::integral_constant<int, 4>(), std::integral_constant<int, 4>(), std::integral_constant<int, 2>(), 3);
        }
    };
    switch (Wu->type) {
        case GGML_TYPE_IQ4_XS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>()); break;
        case GGML_TYPE_Q4_K:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());   break;
        default:               dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>());   break;
    }
}


// ===========================================================================
/* PF250_MOE_V3 */
// Opt-in in-kernel dequant-to-SMEM MoE SGEMM (GGML_CUDA_MOE_GEMM_FAST=1 GGML_CUDA_MOE_V3=1)
// ===========================================================================

/* PF250_MOE_V31_PIPE */
/* PF250_MOE_V32_OPT */
struct moe_v3_config {
    bool enabled;
    bool use_iq4;
    bool use_q4k;
    int  t64_min;
    int  t32_min;
    bool cache_tb;
    bool swap_grid;
    int  bk;
    bool xcoal;
    int  bm64;
    int  bm64_max_m;
    bool q4k_noreload;
};

static const moe_v3_config & moe_v3_get_config() {
    static const moe_v3_config cfg = [] {
        auto flag_0 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return env != nullptr && atoi(env) != 0;
        };
        auto flag_1 = [](const char * name) -> bool {
            const char * env = getenv(name);
            return !(env != nullptr && atoi(env) == 0);
        };
        moe_v3_config c{};
        c.enabled   = flag_0("GGML_CUDA_MOE_V3");
        c.use_iq4   = flag_1("GGML_CUDA_MOE_V3_IQ4");
        c.use_q4k   = flag_1("GGML_CUDA_MOE_V3_Q4K");
        c.t64_min   = 52;
        if (const char * env = getenv("GGML_CUDA_MOE_V3_T64_MIN")) {
            const int v = atoi(env);
            if (v >= 33 && v <= 64) c.t64_min = v;
        }
        c.t32_min   = 24;
        if (const char * env = getenv("GGML_CUDA_MOE_V3_T32_MIN")) {
            const int v = atoi(env);
            if (v >= 17 && v <= 32) c.t32_min = v;
        }
        c.cache_tb     = flag_1("GGML_CUDA_MOE_V3_CACHE_TB");
        c.swap_grid    = flag_1("GGML_CUDA_MOE_V3_SWAP_GRID");
        c.bk           = 16;
        if (const char * env = getenv("GGML_CUDA_MOE_V3_BK")) {
            if (atoi(env) == 32) c.bk = 32;
        }
        c.xcoal        = flag_0("GGML_CUDA_MOE_V3_XCOAL");
        c.bm64         = 0;
        if (const char * env = getenv("GGML_CUDA_MOE_V3_BM64")) {
            const int v = atoi(env);
            if (v == 1 || v == 2) c.bm64 = v;
        }
        c.bm64_max_m   = 512;
        if (const char * env = getenv("GGML_CUDA_MOE_V3_BM64_MAX_M")) {
            const int v = atoi(env);
            if (v >= 64) c.bm64_max_m = v;
        }
        c.q4k_noreload = flag_0("GGML_CUDA_MOE_V3_Q4K_NORELOAD");
        return c;
    }();
    return cfg;
}

struct moe_v3_tile_bufs {
    ggml_cuda_pool_alloc<int32_t> pool;
    int32_t * d_ntiles = nullptr;
    int32_t * d_exp[5] = {};
    int32_t * d_src[5] = {};
    int32_t * d_dst[5] = {};
    int64_t   max_t[5] = {};
    explicit moe_v3_tile_bufs(ggml_cuda_pool & p) : pool(p) {}
};

struct moe_v3_tb_cache_entry {
    int32_t *           d_buf       = nullptr;
    size_t              cap_ints    = 0;
    cudaStream_t        last_stream = nullptr;
    bool                valid       = false;
    const ggml_tensor * ids_ptr     = nullptr;
    const void *        ids_data    = nullptr;
    int64_t             ids_s0      = 0;
    int64_t             ids_s1      = 0;
    int                 n_experts   = 0;
    int                 n_used      = 0;
    int                 n_refs      = 0;
    int                 t64_min     = 52;
    int                 t32_min     = 24;
    int                 n_seen_w    = 0;
    const void *        seen_w[2]   = {};
    int32_t *           d_ntiles    = nullptr;
    int32_t *           d_exp[5]    = {};
    int32_t *           d_src[5]    = {};
    int32_t *           d_dst[5]    = {};
    int64_t             max_t[5]    = {};
};

static moe_v3_tb_cache_entry & moe_v3_tb_cache_for(const int dev) {
    static moe_v3_tb_cache_entry caches[GGML_CUDA_MAX_DEVICES];
    return caches[dev];
}

static __device__ __forceinline__ void moe_v3_write_tile_entries_warp(
        const int lane, const int w, const int e, const int tile_idx, const int first, const int n,
        const int n_used, const int nx1, const int used_shift, const int nx1_shift,
        const int32_t * __restrict__ order,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3,
        int32_t * d_exp4, int32_t * d_src4, int32_t * d_dst4) {
    int32_t * ew;
    int32_t * sw;
    int32_t * dw;
    int T;
    switch (w) {
        case 0:  ew = d_exp0; sw = d_src0; dw = d_dst0; T = 64; break;
        case 1:  ew = d_exp1; sw = d_src1; dw = d_dst1; T = 32; break;
        case 2:  ew = d_exp2; sw = d_src2; dw = d_dst2; T = 16; break;
        case 3:  ew = d_exp3; sw = d_src3; dw = d_dst3; T = 8;  break;
        default: ew = d_exp4; sw = d_src4; dw = d_dst4; T = 4;  break;
    }
    if (lane == 0) {
        ew[tile_idx] = e;
    }
    const int used_mask = n_used - 1;
    const int nx1_mask  = nx1 - 1;
    for (int j = lane; j < T; j += 32) {
        const int ref = (j < n) ? order[first + j] : -1;
        int src_val = -1;
        if (ref >= 0) {
            const int t = used_shift >= 0 ? (ref >> used_shift) : (ref / n_used);
            const int s = used_shift >= 0 ? (ref & used_mask)   : (ref - t * n_used);
            int sx = 0;
            if (nx1 != 1) {
                sx = (s < nx1) ? s : (nx1_shift >= 0 ? (s & nx1_mask) : (s % nx1));
            }
            src_val = t * nx1 + sx;
        }
        sw[int64_t(tile_idx) * T + j] = src_val;
        dw[int64_t(tile_idx) * T + j] = ref;
    }
}

template <bool USE_SMEM>
static __global__ void k_moe_build_tiles_v3(
        const int32_t * __restrict__ ids, const int64_t ids_s0, const int64_t ids_s1,
        const int n_experts, const int n_used, const int n_refs, const int nx1,
        const int t64_min, const int t32_min, const int used_shift, const int nx1_shift,
        int32_t * __restrict__ d_counts, int32_t * __restrict__ d_start, int32_t * __restrict__ d_next,
        int32_t * __restrict__ d_tc, int32_t * __restrict__ d_order, int32_t * __restrict__ d_n_tiles,
        int32_t * d_exp0, int32_t * d_src0, int32_t * d_dst0,
        int32_t * d_exp1, int32_t * d_src1, int32_t * d_dst1,
        int32_t * d_exp2, int32_t * d_src2, int32_t * d_dst2,
        int32_t * d_exp3, int32_t * d_src3, int32_t * d_dst3,
        int32_t * d_exp4, int32_t * d_src4, int32_t * d_dst4) {
    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int used_mask = n_used - 1;

    __shared__ int32_t s_warp[8];
    int32_t * counts;
    int32_t * start;
    int32_t * next;
    int32_t * tc;
    if constexpr (USE_SMEM) {
        extern __shared__ int32_t v3_smem[];
        counts = v3_smem;
        start  = counts + n_experts;
        next   = start  + n_experts + 1;
        tc     = next   + n_experts;
    } else {
        counts = d_counts;
        start  = d_start;
        next   = d_next;
        tc     = d_tc;
    }

    if (tid < 5) {
        d_n_tiles[tid] = 0;
    }
    for (int e = tid; e < n_experts; e += 256) {
        counts[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    int running = 0;
    for (int base = 0; base < n_experts; base += 256) {
        const int e    = base + tid;
        const int v    = e < n_experts ? counts[e] : 0;
        const int incl = moe_fast_block_scan_incl(v, s_warp);
        if (e < n_experts) {
            const int excl = running + incl - v;
            start[e] = excl;
            next[e]  = excl;
        }
        running += s_warp[7];
        __syncthreads();
    }
    if (tid == 0) {
        start[n_experts] = running;
    }
    __syncthreads();

    for (int i = tid; i < n_refs; i += 256) {
        const int t = used_shift >= 0 ? (i >> used_shift) : (i / n_used);
        const int s = used_shift >= 0 ? (i & used_mask)   : (i - t * n_used);
        const int32_t e = ids[int64_t(t) * ids_s1 + int64_t(s) * ids_s0];
        if (e >= 0 && e < n_experts) {
            d_order[atomicAdd(&next[e], 1)] = i;
        }
    }
    __syncthreads();

    for (int e = tid; e < n_experts; e += 256) {
        int rem = start[e + 1] - start[e];
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        while (rem > 0) {
            if      (rem >= t64_min) { ++c0; rem -= (rem < 64 ? rem : 64); }
            else if (rem >= t32_min) { ++c1; rem -= (rem < 32 ? rem : 32); }
            else if (rem > 8)        { ++c2; rem -= (rem < 16 ? rem : 16); }
            else if (rem > 4)        { ++c3; rem -= (rem < 8  ? rem : 8);  }
            else                     { ++c4; rem -= (rem < 4  ? rem : 4);  }
        }
        tc[0 * n_experts + e] = c0;
        tc[1 * n_experts + e] = c1;
        tc[2 * n_experts + e] = c2;
        tc[3 * n_experts + e] = c3;
        tc[4 * n_experts + e] = c4;
    }
    __syncthreads();

    for (int w = 0; w < 5; ++w) {
        int w_run = 0;
        for (int base = 0; base < n_experts; base += 256) {
            const int e    = base + tid;
            const int v    = e < n_experts ? tc[w * n_experts + e] : 0;
            const int incl = moe_fast_block_scan_incl(v, s_warp);
            if (e < n_experts) {
                tc[w * n_experts + e] = w_run + incl - v;
            }
            w_run += s_warp[7];
            __syncthreads();
        }
        if (tid == 0) {
            d_n_tiles[w] = w_run;
        }
    }
    __syncthreads();

    // 1 warp per expert (8 experts/iter) -> warp-coalesced order[] reads and sw[]/dw[] writes.
    for (int e = wid; e < n_experts; e += 8) {
        const int s0 = start[e];
        const int s1 = start[e + 1];
        int idx0 = tc[0 * n_experts + e];
        int idx1 = tc[1 * n_experts + e];
        int idx2 = tc[2 * n_experts + e];
        int idx3 = tc[3 * n_experts + e];
        int idx4 = tc[4 * n_experts + e];
        for (int i = s0; i < s1; ) {
            const int left = s1 - i;
            int w, T, tile_idx;
            if      (left >= t64_min) { w = 0; T = 64; tile_idx = idx0++; }
            else if (left >= t32_min) { w = 1; T = 32; tile_idx = idx1++; }
            else if (left > 8)        { w = 2; T = 16; tile_idx = idx2++; }
            else if (left > 4)        { w = 3; T = 8;  tile_idx = idx3++; }
            else                      { w = 4; T = 4;  tile_idx = idx4++; }
            const int n = left < T ? left : T;
            moe_v3_write_tile_entries_warp(
                lane, w, e, tile_idx, i, n, n_used, nx1, used_shift, nx1_shift, d_order,
                d_exp0, d_src0, d_dst0, d_exp1, d_src1, d_dst1,
                d_exp2, d_src2, d_dst2, d_exp3, d_src3, d_dst3,
                d_exp4, d_src4, d_dst4);
            i += n;
        }
    }
}

// In-kernel dequant-to-SMEM MoE SGEMM for sm_52 (Tesla M40).
//   BM=128, BK=16, THREADS=128 -> 1 thread owns 1 weight row (tid) during dequant.
//   BN=64: 8x8/thr (64 FFMA per 4 LDS.128 = 94.1%), REG<=128, STACK:0, 24 KB SMEM -> 4 CTA/SM.
//   BN=32: 8x4/thr (32 FFMA per 3 LDS.128 = 91.4%), REG<=106, STACK:0, 20 KB SMEM -> 4 CTA/SM.
// PF250_MOE_V32_OPT: Q4_K BK=16 no-reload variant (fixes 2x redundant qs LDG.128 on sub=2,3).
template <int BN, int MIN_BLOCKS>
__launch_bounds__(128, MIN_BLOCKS)
static __global__ void k_moe_sgemm_v3_q4k_nr(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int BM = 128;
    constexpr int BK = 16;
    constexpr int TN = (BN == 64) ? 8 : 4;
    static_assert(BN == 64 || BN == 32, "k_moe_sgemm_v3_q4k_nr supports BN in {32, 64}");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float as[2][BK][BM];
    __shared__ __align__(16) float bs[2][BK][BN];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int tx          = tid & 7;
    const int ty          = tid >> 3;
    const int t_col       = tid & (BN - 1);
    const int k_off       = (tid / BN) * (BN == 64 ? 8 : 4);
    const int row_w       = row_blk * BM + tid;

    auto load_x_regs = [&](float4 & xv0, float4 & xv1, const float * __restrict__ x_row, const int k_base) {
        if (x_row != nullptr) {
            xv0 = __ldg((const float4 *) (x_row + k_base + k_off));
            if constexpr (BN == 64) {
                xv1 = __ldg((const float4 *) (x_row + k_base + k_off + 4));
            }
        } else {
            xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (BN == 64) {
                xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };
    auto store_bs = [&](const int buf, const float4 xv0, const float4 xv1) {
        bs[buf][k_off + 0][t_col] = xv0.x;
        bs[buf][k_off + 1][t_col] = xv0.y;
        bs[buf][k_off + 2][t_col] = xv0.z;
        bs[buf][k_off + 3][t_col] = xv0.w;
        if constexpr (BN == 64) {
            bs[buf][k_off + 4][t_col] = xv1.x;
            bs[buf][k_off + 5][t_col] = xv1.y;
            bs[buf][k_off + 6][t_col] = xv1.z;
            bs[buf][k_off + 7][t_col] = xv1.w;
        }
    };
    auto deq_q4k_16 = [&](const int buf, const uint4 q, const int shift_hi, const float sc, const float mn) {
        const uint32_t ws[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t idx = (ws[wi] >> (8 * b + shift_hi)) & 0xFu;
                as[buf][4 * wi + b][tid] = fmaf(sc, (float) idx, -mn);
            }
        }
    };
    auto decode_q4k_sm = [](const uint4 h, const float dall, const float dmin,
                            const int j, float & sc, float & mn) {
        const int sh = 8 * (j & 3);
        const uint32_t b0   = (h.y >> sh) & 0xFFu;
        const uint32_t b1   = (h.z >> sh) & 0xFFu;
        const uint32_t b2   = (h.w >> sh) & 0xFFu;
        const uint32_t sc_q = j < 4 ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
        const uint32_t mn_q = j < 4 ? (b1 & 63u) : ((b2 >>  4) | ((b1 >> 6) << 4));
        sc = dall * (float) sc_q;
        mn = dmin * (float) mn_q;
    };
    auto compute_k16 = [&](const int buf, float (&acc)[8][TN]) {
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *) &as[buf][kk][ty * 4];
            const float4 a1 = *(const float4 *) &as[buf][kk][ty * 4 + 64];
            const float4 b0 = *(const float4 *) &bs[buf][kk][tx * 4];
            float4 b1;
            if constexpr (BN == 64) {
                b1 = *(const float4 *) &bs[buf][kk][tx * 4 + 32];
            }
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r][0] = fmaf(av[r], b0.x, acc[r][0]);
                acc[r][1] = fmaf(av[r], b0.y, acc[r][1]);
                acc[r][2] = fmaf(av[r], b0.z, acc[r][2]);
                acc[r][3] = fmaf(av[r], b0.w, acc[r][3]);
                if constexpr (BN == 64) {
                    acc[r][4] = fmaf(av[r], b1.x, acc[r][4]);
                    acc[r][5] = fmaf(av[r], b1.y, acc[r][5]);
                    acc[r][6] = fmaf(av[r], b1.z, acc[r][6]);
                    acc[r][7] = fmaf(av[r], b1.w, acc[r][7]);
                }
            }
        }
    };

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * BN;
        const int32_t * dst = d_dst + int64_t(tile) * BN;
        const int s_reg     = __ldg(src + t_col);
        const float * x_row = (s_reg >= 0) ? (X + int64_t(s_reg) * nx) : nullptr;
        const char * p      = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row_w) * uint64_t(nb01_u32);
        float acc[8][TN]    = {};
        const int total_steps = n_sb * 16;
        if (total_steps <= 0) {
            continue;
        }
        if (tile != tile_start) {
            __syncthreads();
        }
        int buf    = 0;
        uint4 h    = __ldg((const uint4 *) p);
        float dall = moe_half(h.x & 0xFFFFu);
        float dmin = moe_half(h.x >> 16);
        float a0, m0;
        decode_q4k_sm(h, dall, dmin, 0, a0, m0);
        uint4 q0 = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs)));
        uint4 q1 = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 16));
        float4 xv0, xv1;
        load_x_regs(xv0, xv1, x_row, 0);
        deq_q4k_16(0, q0, 0, a0, m0);
        store_bs(0, xv0, xv1);
        __syncthreads();

        for (int st = 0; st < total_steps; ++st) {
            const int nxt     = buf ^ 1;
            const int nst     = st + 1;
            const bool has    = (nst < total_steps);
            const int c       = (nst >> 2) & 3;
            const int sub     = nst & 3;
            const bool need_h = has && (sub == 0 && c == 0);
            const bool need_q = has && (sub == 0);

            if (has) {
                load_x_regs(xv0, xv1, x_row, nst * 16);
                if (need_h) {
                    p += (int) sizeof(block_q4_K);
                    h = __ldg((const uint4 *) p);
                }
                if (need_q) {
                    q0 = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c));
                    q1 = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16));
                }
            }
            __syncthreads();
            compute_k16(buf, acc);
            if (has) {
                store_bs(nxt, xv0, xv1);
                if (need_h) {
                    dall = moe_half(h.x & 0xFFFFu);
                    dmin = moe_half(h.x >> 16);
                }
                if ((sub & 1) == 0) {
                    decode_q4k_sm(h, dall, dmin, 2 * c + (sub >> 1), a0, m0);
                }
                deq_q4k_16(nxt, (sub & 1) ? q1 : q0, (sub >= 2) ? 4 : 0, a0, m0);
            }
            __syncthreads();
            buf = nxt;
        }

        const int m0_out = row_blk * BM + ty * 4;
        const int m1_out = m0_out + 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int o = __ldg(dst + tx * 4 + dt);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny;
                *(float4 *) (y + m0_out) = make_float4(acc[0][dt], acc[1][dt], acc[2][dt], acc[3][dt]);
                *(float4 *) (y + m1_out) = make_float4(acc[4][dt], acc[5][dt], acc[6][dt], acc[7][dt]);
            }
        }
        if constexpr (BN == 64) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int o = __ldg(dst + 32 + tx * 4 + dt);
                if (o >= 0) {
                    float * y = Y + int64_t(o) * ny;
                    *(float4 *) (y + m0_out) = make_float4(acc[0][4 + dt], acc[1][4 + dt], acc[2][4 + dt], acc[3][4 + dt]);
                    *(float4 *) (y + m1_out) = make_float4(acc[4][4 + dt], acc[5][4 + dt], acc[6][4 + dt], acc[7][4 + dt]);
                }
            }
        }
    }
}

// PF250_MOE_V32_OPT: BM=64, BK=16 pipelined SGEMM (2x wave count on t=23 M=512).
// Mode 1 (Design B/E): THREADS=64, TM=8, TN=(BN==64?8:4), MB=(BN==64?6:8), TIGHT=false.
// Mode 2 (Design A-tr/C): THREADS=128, TM=(BN==64?8:4), TN=4, MB=(BN==64?5:6), TIGHT=true.
template <ggml_type type, int BN, int THREADS, int MIN_BLOCKS, bool TIGHT>
__launch_bounds__(THREADS, MIN_BLOCKS)
static __global__ void k_moe_sgemm_v3_bm64(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int BM = 64;
    constexpr int BK = 16;
    constexpr bool TWO_THR_ROW = (THREADS == 128);
    constexpr int TM = (!TWO_THR_ROW || BN == 64) ? 8 : 4;
    constexpr int TN = (!TWO_THR_ROW && BN == 64) ? 8 : 4;
    constexpr int block_bytes = (type == GGML_TYPE_IQ4_XS) ? (int) sizeof(block_iq4_xs)
                                                           : (int) sizeof(block_q4_K);
    static_assert(type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K, "k_moe_sgemm_v3_bm64 supports IQ4_XS and Q4_K");
    static_assert(BN == 64 || BN == 32, "k_moe_sgemm_v3_bm64 supports BN in {32, 64}");
    static_assert(THREADS == 64 || THREADS == 128, "k_moe_sgemm_v3_bm64 supports THREADS in {64, 128}");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float as[2][BK][BM];
    __shared__ __align__(16) float bs[2][BK][BN];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int row_sub     = tid & 63;
    const int k_part      = TWO_THR_ROW ? (tid >> 6) : 0; // 0 or 1 (8 K cols each when THREADS=128)
    const int tx          = (TN == 4 && BN == 64) ? (tid & 15) : (tid & 7);
    const int ty          = (TN == 4 && BN == 64) ? (tid >> 4) : (tid >> 3);
    const int t_col       = tid & (BN - 1);
    constexpr int X_F4    = (BK * BN) / (THREADS * 4);
    const int k_off       = (tid / BN) * (X_F4 * 4);
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;
    const int row_w       = row_blk * BM + row_sub;

    auto load_x_regs = [&](float4 (&xv)[X_F4], const float * __restrict__ x_row, const int k_base) {
        if (x_row != nullptr) {
#pragma unroll
            for (int i = 0; i < X_F4; ++i) {
                xv[i] = __ldg((const float4 *) (x_row + k_base + k_off + 4 * i));
            }
        } else {
#pragma unroll
            for (int i = 0; i < X_F4; ++i) {
                xv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };
    auto store_bs = [&](const int buf, const float4 (&xv)[X_F4]) {
#pragma unroll
        for (int i = 0; i < X_F4; ++i) {
            bs[buf][k_off + 4 * i + 0][t_col] = xv[i].x;
            bs[buf][k_off + 4 * i + 1][t_col] = xv[i].y;
            bs[buf][k_off + 4 * i + 2][t_col] = xv[i].z;
            bs[buf][k_off + 4 * i + 3][t_col] = xv[i].w;
        }
    };
    auto deq_iq4_part = [&](const int buf, const uint2 q_p, const int shift_hi, const float sc) {
        const uint32_t ws[2] = { q_p.x, q_p.y };
        const int kb = TWO_THR_ROW ? (8 * k_part) : 0;
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t idx = (ws[wi] >> (8 * b + shift_hi)) & 0xFu;
                as[buf][kb + 4 * wi + b][row_sub] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) idx);
            }
        }
    };
    auto deq_q4k_part = [&](const int buf, const uint2 q_p, const int shift_hi, const float sc, const float mn) {
        const uint32_t ws[2] = { q_p.x, q_p.y };
        const int kb = TWO_THR_ROW ? (8 * k_part) : 0;
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t idx = (ws[wi] >> (8 * b + shift_hi)) & 0xFu;
                as[buf][kb + 4 * wi + b][row_sub] = fmaf(sc, (float) idx, -mn);
            }
        }
    };
    auto decode_q4k_sm = [](const uint4 h, const float dall, const float dmin,
                            const int j, float & sc, float & mn) {
        const int sh = 8 * (j & 3);
        const uint32_t b0   = (h.y >> sh) & 0xFFu;
        const uint32_t b1   = (h.z >> sh) & 0xFFu;
        const uint32_t b2   = (h.w >> sh) & 0xFFu;
        const uint32_t sc_q = j < 4 ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
        const uint32_t mn_q = j < 4 ? (b1 & 63u) : ((b2 >>  4) | ((b1 >> 6) << 4));
        sc = dall * (float) sc_q;
        mn = dmin * (float) mn_q;
    };
    auto compute_k16 = [&](const int buf, float (&acc)[TM][TN]) {
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *) &as[buf][kk][ty * 4];
            float4 a1;
            if constexpr (TM == 8) {
                a1 = *(const float4 *) &as[buf][kk][ty * 4 + 32];
            }
            const float4 b0 = *(const float4 *) &bs[buf][kk][tx * 4];
            float4 b1;
            if constexpr (TN == 8) {
                b1 = *(const float4 *) &bs[buf][kk][tx * 4 + 32];
            }
            const float av0[4] = { a0.x, a0.y, a0.z, a0.w };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r][0] = fmaf(av0[r], b0.x, acc[r][0]);
                acc[r][1] = fmaf(av0[r], b0.y, acc[r][1]);
                acc[r][2] = fmaf(av0[r], b0.z, acc[r][2]);
                acc[r][3] = fmaf(av0[r], b0.w, acc[r][3]);
                if constexpr (TN == 8) {
                    acc[r][4] = fmaf(av0[r], b1.x, acc[r][4]);
                    acc[r][5] = fmaf(av0[r], b1.y, acc[r][5]);
                    acc[r][6] = fmaf(av0[r], b1.z, acc[r][6]);
                    acc[r][7] = fmaf(av0[r], b1.w, acc[r][7]);
                }
            }
            if constexpr (TM == 8) {
                const float av1[4] = { a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[4 + r][0] = fmaf(av1[r], b0.x, acc[4 + r][0]);
                    acc[4 + r][1] = fmaf(av1[r], b0.y, acc[4 + r][1]);
                    acc[4 + r][2] = fmaf(av1[r], b0.z, acc[4 + r][2]);
                    acc[4 + r][3] = fmaf(av1[r], b0.w, acc[4 + r][3]);
                    if constexpr (TN == 8) {
                        acc[4 + r][4] = fmaf(av1[r], b1.x, acc[4 + r][4]);
                        acc[4 + r][5] = fmaf(av1[r], b1.y, acc[4 + r][5]);
                        acc[4 + r][6] = fmaf(av1[r], b1.z, acc[4 + r][6]);
                        acc[4 + r][7] = fmaf(av1[r], b1.w, acc[4 + r][7]);
                    }
                }
            }
        }
    };

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * BN;
        const int s_reg     = __ldg(src + t_col);
        const float * x_row = (s_reg >= 0) ? (X + int64_t(s_reg) * nx) : nullptr;
        const char * p      = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row_w) * uint64_t(nb01_u32);

        float acc[TM][TN] = {};
        const int total_steps = n_sb * 16;
        if (total_steps <= 0) {
            continue;
        }
        if (tile != tile_start) {
            __syncthreads();
        }

        int buf = 0;
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            // Strictly 8-byte uint2 loads (LDG.E.CI.64) on IQ4_XS.
            uint2 h = __ldg((const uint2 *) p);
            uint2 q_lo = __ldg((const uint2 *) (p + 8 + 8 * k_part));
            uint2 q_hi = {};
            if constexpr (!TWO_THR_ROW) {
                q_hi = __ldg((const uint2 *) (p + 16));
            }
            float sc_cur = moe_half(h.x & 0xFFFFu) * (float) (int((h.y & 0xFu) | (((h.x >> 16) & 3u) << 4)) - 32);
            float4 xv[X_F4];
            load_x_regs(xv, x_row, 0);
            deq_iq4_part(0, q_lo, 0, sc_cur);
            if constexpr (!TWO_THR_ROW) {
                const uint32_t ws[2] = { q_hi.x, q_hi.y };
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t idx = (ws[wi] >> (8 * b)) & 0xFu;
                        as[0][8 + 4 * wi + b][row_sub] = sc_cur * __shfl_sync(0xffffffffu, lut_reg, (int) idx);
                    }
                }
            }
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int ib      = (nst >> 1) & 7;
                const bool need_q = has && ((nst & 1) == 0);
                const bool need_h = need_q && (ib == 0);

                if (has) {
                    load_x_regs(xv, x_row, nst * 16);
                    if (need_q) {
                        if (need_h) {
                            p += block_bytes;
                            h = __ldg((const uint2 *) p);
                        }
                        q_lo = __ldg((const uint2 *) (p + 8 + 16 * ib + 8 * k_part));
                        if constexpr (!TWO_THR_ROW) {
                            q_hi = __ldg((const uint2 *) (p + 16 + 16 * ib));
                        }
                    }
                }
                __syncthreads();
                compute_k16(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if (need_q) {
                        const uint32_t sh = h.x >> 16;
                        sc_cur = moe_half(h.x & 0xFFFFu) *
                                 (float) (int(((h.y >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                    }
                    const int shift_hi = (nst & 1) ? 4 : 0;
                    deq_iq4_part(nxt, q_lo, shift_hi, sc_cur);
                    if constexpr (!TWO_THR_ROW) {
                        const uint32_t ws[2] = { q_hi.x, q_hi.y };
#pragma unroll
                        for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t idx = (ws[wi] >> (8 * b + shift_hi)) & 0xFu;
                                as[nxt][8 + 4 * wi + b][row_sub] = sc_cur * __shfl_sync(0xffffffffu, lut_reg, (int) idx);
                            }
                        }
                    }
                }
                __syncthreads();
                buf = nxt;
            }
        } else {
            uint4 h = __ldg((const uint4 *) p);
            float dall = moe_half(h.x & 0xFFFFu);
            float dmin = moe_half(h.x >> 16);
            float a0, m0;
            decode_q4k_sm(h, dall, dmin, 0, a0, m0);
            uint2 q_lo = __ldg((const uint2 *) (p + offsetof(block_q4_K, qs) + 8 * k_part));
            uint2 q_hi = {};
            if constexpr (!TWO_THR_ROW) {
                q_hi = __ldg((const uint2 *) (p + offsetof(block_q4_K, qs) + 8));
            }
            float4 xv[X_F4];
            load_x_regs(xv, x_row, 0);
            deq_q4k_part(0, q_lo, 0, a0, m0);
            if constexpr (!TWO_THR_ROW) {
                const uint32_t ws[2] = { q_hi.x, q_hi.y };
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t idx = (ws[wi] >> (8 * b)) & 0xFu;
                        as[0][8 + 4 * wi + b][row_sub] = fmaf(a0, (float) idx, -m0);
                    }
                }
            }
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int c       = (nst >> 2) & 3;
                const int sub     = nst & 3;
                const bool need_h = has && (sub == 0 && c == 0);

                if (has) {
                    load_x_regs(xv, x_row, nst * 16);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint4 *) p);
                    }
                    q_lo = __ldg((const uint2 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16 * (sub & 1) + 8 * k_part));
                    if constexpr (!TWO_THR_ROW) {
                        q_hi = __ldg((const uint2 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16 * (sub & 1) + 8));
                    }
                }
                __syncthreads();
                compute_k16(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if constexpr (TIGHT) {
                        if ((sub & 1) == 0) {
                            decode_q4k_sm(h, moe_half(h.x & 0xFFFFu), moe_half(h.x >> 16), 2 * c + (sub >> 1), a0, m0);
                        }
                    } else {
                        if (need_h) {
                            dall = moe_half(h.x & 0xFFFFu);
                            dmin = moe_half(h.x >> 16);
                        }
                        if ((sub & 1) == 0) {
                            decode_q4k_sm(h, dall, dmin, 2 * c + (sub >> 1), a0, m0);
                        }
                    }
                    const int shift_hi = (sub >= 2) ? 4 : 0;
                    deq_q4k_part(nxt, q_lo, shift_hi, a0, m0);
                    if constexpr (!TWO_THR_ROW) {
                        const uint32_t ws[2] = { q_hi.x, q_hi.y };
#pragma unroll
                        for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t idx = (ws[wi] >> (8 * b + shift_hi)) & 0xFu;
                                as[nxt][8 + 4 * wi + b][row_sub] = fmaf(a0, (float) idx, -m0);
                            }
                        }
                    }
                }
                __syncthreads();
                buf = nxt;
            }
        }

        const int32_t * dst = d_dst + int64_t(tile) * BN;
        const int m0_out = row_blk * BM + ty * 4;
        const int m1_out = m0_out + 32;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int o = __ldg(dst + tx * 4 + dt);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny;
                *(float4 *) (y + m0_out) = make_float4(acc[0][dt], acc[1][dt], acc[2][dt], acc[3][dt]);
                if constexpr (TM == 8) {
                    *(float4 *) (y + m1_out) = make_float4(acc[4][dt], acc[5][dt], acc[6][dt], acc[7][dt]);
                }
            }
        }
        if constexpr (TN == 8) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int o = __ldg(dst + 32 + tx * 4 + dt);
                if (o >= 0) {
                    float * y = Y + int64_t(o) * ny;
                    *(float4 *) (y + m0_out) = make_float4(acc[0][4 + dt], acc[1][4 + dt], acc[2][4 + dt], acc[3][4 + dt]);
                    if constexpr (TM == 8) {
                        *(float4 *) (y + m1_out) = make_float4(acc[4][4 + dt], acc[5][4 + dt], acc[6][4 + dt], acc[7][4 + dt]);
                    }
                }
            }
        }
    }
}

// PF250_MOE_V32_OPT: BM=128, BK=32 double-buffered SGEMM (exact 49,152 B SMEM for BN=64, 2 CTAs/SM).
// XCOAL=false => optA; XCOAL=true => optB2 (8 thr/tok = 512 B = 16 L2 sectors = 4 exact 128-B lines, 0-B XOR bs).
// IQ4_XS uses strictly 8-byte uint2 loads (LDG.E.CI.64); Q4_K loads q_lo/q_hi once per 2 steps (zero reload).
template <ggml_type type, int BN, bool XCOAL>
__launch_bounds__(128, 2)
static __global__ void k_moe_sgemm_v32_bk32(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int BM  = 128;
    constexpr int BK  = 32;
    constexpr int TN  = (BN == 64) ? 8 : 4;
    constexpr int NXP = BN / 16; // tokens per thread in optB2
    constexpr int block_bytes = (type == GGML_TYPE_IQ4_XS) ? (int) sizeof(block_iq4_xs)
                                                           : (int) sizeof(block_q4_K);
    static_assert(type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K, "k_moe_sgemm_v32_bk32 supports IQ4_XS and Q4_K");
    static_assert(BN == 64 || BN == 32, "k_moe_sgemm_v32_bk32 supports BN in {32, 64}");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float as[2][BK][BM];
    __shared__ __align__(16) float bs[2][BK][BN];
    static_assert(sizeof(as) + sizeof(bs) <= 49152, "sm_52 static SMEM limit exceeded");

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int tx          = tid & 7;
    const int ty          = tid >> 3;
    const int t_col       = tid & (BN - 1);
    const int k_off       = (tid / BN) * (BN == 64 ? 16 : 8);
    const int xk_off      = (tid & 7) * 4;
    const int xt_base     = tid >> 3;
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;
    const int row_w       = row_blk * BM + tid;

    auto deq_iq4_32 = [&](const int buf, const uint2 q_lo, const uint2 q_hi, const float sc) {
        const uint32_t ws[4] = { q_lo.x, q_lo.y, q_hi.x, q_hi.y };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ws[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t i0 = (qw >> (8 * b)) & 0xFu;
                const uint32_t i1 = (qw >> (8 * b + 4)) & 0xFu;
                as[buf][     4 * wi + b][tid] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) i0);
                as[buf][16 + 4 * wi + b][tid] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) i1);
            }
        }
    };
    auto deq_q4k_32 = [&](const int buf, const uint4 q0, const uint4 q1, const int shift_hi, const float sc, const float mn) {
        const uint32_t ws0[4] = { q0.x, q0.y, q0.z, q0.w };
        const uint32_t ws1[4] = { q1.x, q1.y, q1.z, q1.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w0 = ws0[wi];
            const uint32_t w1 = ws1[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                as[buf][     4 * wi + b][tid] = fmaf(sc, (float) ((w0 >> (8 * b + shift_hi)) & 0xFu), -mn);
                as[buf][16 + 4 * wi + b][tid] = fmaf(sc, (float) ((w1 >> (8 * b + shift_hi)) & 0xFu), -mn);
            }
        }
    };
    auto decode_q4k_sm = [](const uint4 h, const float dall, const float dmin,
                            const int j, float & sc, float & mn) {
        const int sh = 8 * (j & 3);
        const uint32_t b0   = (h.y >> sh) & 0xFFu;
        const uint32_t b1   = (h.z >> sh) & 0xFFu;
        const uint32_t b2   = (h.w >> sh) & 0xFFu;
        const uint32_t sc_q = j < 4 ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
        const uint32_t mn_q = j < 4 ? (b1 & 63u) : ((b2 >>  4) | ((b1 >> 6) << 4));
        sc = dall * (float) sc_q;
        mn = dmin * (float) mn_q;
    };
    auto compute_k32 = [&](const int buf, float (&acc)[8][TN]) {
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *) &as[buf][kk][ty * 4];
            const float4 a1 = *(const float4 *) &as[buf][kk][ty * 4 + 64];
            const int b_col = XCOAL ? ((tx * 4) ^ (kk & 28)) : (tx * 4);
            const float4 b0 = *(const float4 *) &bs[buf][kk][b_col];
            float4 b1;
            if constexpr (BN == 64) {
                b1 = *(const float4 *) &bs[buf][kk][b_col + 32];
            }
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r][0] = fmaf(av[r], b0.x, acc[r][0]);
                acc[r][1] = fmaf(av[r], b0.y, acc[r][1]);
                acc[r][2] = fmaf(av[r], b0.z, acc[r][2]);
                acc[r][3] = fmaf(av[r], b0.w, acc[r][3]);
                if constexpr (BN == 64) {
                    acc[r][4] = fmaf(av[r], b1.x, acc[r][4]);
                    acc[r][5] = fmaf(av[r], b1.y, acc[r][5]);
                    acc[r][6] = fmaf(av[r], b1.z, acc[r][6]);
                    acc[r][7] = fmaf(av[r], b1.w, acc[r][7]);
                }
            }
        }
    };

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * BN;
        const int32_t * dst = d_dst + int64_t(tile) * BN;
        const char * p      = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row_w) * uint64_t(nb01_u32);

        const float * x_row = nullptr;
        const float * x_rows[NXP];
        if constexpr (XCOAL) {
#pragma unroll
            for (int i = 0; i < NXP; ++i) {
                const int sr = __ldg(src + xt_base + 16 * i);
                x_rows[i] = (sr >= 0) ? (X + int64_t(sr) * nx) : nullptr;
            }
        } else {
            const int sr = __ldg(src + t_col);
            x_row = (sr >= 0) ? (X + int64_t(sr) * nx) : nullptr;
        }

        auto load_x_regs = [&](float4 (&xv)[NXP], const int k_base) {
#pragma unroll
            for (int i = 0; i < NXP; ++i) {
                if constexpr (XCOAL) {
                    xv[i] = x_rows[i] ? __ldg((const float4 *) (x_rows[i] + k_base + xk_off))
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    xv[i] = x_row ? __ldg((const float4 *) (x_row + k_base + k_off + 4 * i))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        };
        auto store_bs = [&](const int buf, const float4 (&xv)[NXP]) {
#pragma unroll
            for (int i = 0; i < NXP; ++i) {
                if constexpr (XCOAL) {
                    const int col = (xt_base + 16 * i) ^ xk_off;
                    bs[buf][xk_off + 0][col] = xv[i].x;
                    bs[buf][xk_off + 1][col] = xv[i].y;
                    bs[buf][xk_off + 2][col] = xv[i].z;
                    bs[buf][xk_off + 3][col] = xv[i].w;
                } else {
                    bs[buf][k_off + 4 * i + 0][t_col] = xv[i].x;
                    bs[buf][k_off + 4 * i + 1][t_col] = xv[i].y;
                    bs[buf][k_off + 4 * i + 2][t_col] = xv[i].z;
                    bs[buf][k_off + 4 * i + 3][t_col] = xv[i].w;
                }
            }
        };

        float acc[8][TN] = {};
        const int total_steps = n_sb * 8;
        if (total_steps <= 0) {
            continue;
        }
        if (tile != tile_start) {
            __syncthreads();
        }

        int buf = 0;
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            // Strictly 8-byte uint2 loads (LDG.E.CI.64) on IQ4_XS.
            uint2 h     = __ldg((const uint2 *) p);
            uint2 q_lo  = __ldg((const uint2 *) (p + 8));
            uint2 q_hi  = __ldg((const uint2 *) (p + 16));
            float d_cur = moe_half(h.x & 0xFFFFu);
            float sc    = d_cur * (float) (int((h.y & 0xFu) | (((h.x >> 16) & 3u) << 4)) - 32);
            float4 xv[NXP];
            load_x_regs(xv, 0);
            deq_iq4_32(0, q_lo, q_hi, sc);
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int ib      = nst & 7;
                const bool need_h = has && (ib == 0);

                if (has) {
                    load_x_regs(xv, nst * 32);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint2 *) p);
                    }
                    q_lo = __ldg((const uint2 *) (p + 8 + 16 * ib));
                    q_hi = __ldg((const uint2 *) (p + 16 + 16 * ib));
                }
                __syncthreads();
                compute_k32(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if (need_h) {
                        d_cur = moe_half(h.x & 0xFFFFu);
                    }
                    const uint32_t sh = h.x >> 16;
                    sc = d_cur * (float) (int(((h.y >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                    deq_iq4_32(nxt, q_lo, q_hi, sc);
                }
                __syncthreads();
                buf = nxt;
            }
        } else {
            uint4 h    = __ldg((const uint4 *) p);
            float dall = moe_half(h.x & 0xFFFFu);
            float dmin = moe_half(h.x >> 16);
            float a0, m0;
            decode_q4k_sm(h, dall, dmin, 0, a0, m0);
            uint4 q_lo = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs)));
            uint4 q_hi = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 16));
            float4 xv[NXP];
            load_x_regs(xv, 0);
            deq_q4k_32(0, q_lo, q_hi, 0, a0, m0);
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int c       = (nst >> 1) & 3;
                const int hi      = nst & 1;
                const bool need_q = has && (hi == 0);
                const bool need_h = need_q && (c == 0);

                if (has) {
                    load_x_regs(xv, nst * 32);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint4 *) p);
                    }
                    if (need_q) {
                        q_lo = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c));
                        q_hi = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16));
                    }
                }
                __syncthreads();
                compute_k32(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if (need_h) {
                        dall = moe_half(h.x & 0xFFFFu);
                        dmin = moe_half(h.x >> 16);
                    }
                    decode_q4k_sm(h, dall, dmin, 2 * c + hi, a0, m0);
                    deq_q4k_32(nxt, q_lo, q_hi, hi ? 4 : 0, a0, m0);
                }
                __syncthreads();
                buf = nxt;
            }
        }

        const int m0_out = row_blk * BM + ty * 4;
        const int m1_out = m0_out + 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int o = __ldg(dst + tx * 4 + dt);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny;
                *(float4 *) (y + m0_out) = make_float4(acc[0][dt], acc[1][dt], acc[2][dt], acc[3][dt]);
                *(float4 *) (y + m1_out) = make_float4(acc[4][dt], acc[5][dt], acc[6][dt], acc[7][dt]);
            }
        }
        if constexpr (BN == 64) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int o = __ldg(dst + 32 + tx * 4 + dt);
                if (o >= 0) {
                    float * y = Y + int64_t(o) * ny;
                    *(float4 *) (y + m0_out) = make_float4(acc[0][4 + dt], acc[1][4 + dt], acc[2][4 + dt], acc[3][4 + dt]);
                    *(float4 *) (y + m1_out) = make_float4(acc[4][4 + dt], acc[5][4 + dt], acc[6][4 + dt], acc[7][4 + dt]);
                }
            }
        }
    }
}

// PF250_MOE_V32_OPT: BM=64, BK=32 double-buffered SGEMM (32 KB / 24 KB SMEM => 3 / 4 CTAs/SM).
// Uses 2 threads/row + 0-byte XOR swizzle on `as` (0 bank conflicts, STACK:0).
template <ggml_type type, int BN, int MIN_BLOCKS>
__launch_bounds__(128, MIN_BLOCKS)
static __global__ void k_moe_sgemm_v32_bm64_bk32(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int BM   = 64;
    constexpr int BK   = 32;
    constexpr int TM   = (BN == 64) ? 8 : 4;
    constexpr int TN   = 4;
    constexpr int X_F4 = (BK * BN) / (128 * 4); // 4 for BN=64, 2 for BN=32
    constexpr int block_bytes = (type == GGML_TYPE_IQ4_XS) ? (int) sizeof(block_iq4_xs)
                                                           : (int) sizeof(block_q4_K);
    static_assert(type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K, "k_moe_sgemm_v32_bm64_bk32 supports IQ4_XS and Q4_K");
    static_assert(BN == 64 || BN == 32, "k_moe_sgemm_v32_bm64_bk32 supports BN in {32, 64}");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float as[2][BK][BM];
    __shared__ __align__(16) float bs[2][BK][BN];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int r_w         = tid >> 1;      // 0..63
    const int half_k      = tid & 1;       // 0 or 1
    const int r_sw        = r_w ^ (half_k * 16);
    const int tx          = (BN == 64) ? (tid & 15) : (tid & 7);
    const int ty          = (BN == 64) ? (tid >> 4) : (tid >> 3);
    const int t_col       = tid & (BN - 1);
    const int k_off       = (tid / BN) * (X_F4 * 4);
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;
    const int row_w       = row_blk * BM + r_w;

    auto load_x_regs = [&](float4 (&xv)[X_F4], const float * __restrict__ x_row, const int k_base) {
        if (x_row != nullptr) {
#pragma unroll
            for (int i = 0; i < X_F4; ++i) {
                xv[i] = __ldg((const float4 *) (x_row + k_base + k_off + 4 * i));
            }
        } else {
#pragma unroll
            for (int i = 0; i < X_F4; ++i) {
                xv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };
    auto store_bs = [&](const int buf, const float4 (&xv)[X_F4]) {
#pragma unroll
        for (int i = 0; i < X_F4; ++i) {
            bs[buf][k_off + 4 * i + 0][t_col] = xv[i].x;
            bs[buf][k_off + 4 * i + 1][t_col] = xv[i].y;
            bs[buf][k_off + 4 * i + 2][t_col] = xv[i].z;
            bs[buf][k_off + 4 * i + 3][t_col] = xv[i].w;
        }
    };
    auto deq_iq4_half = [&](const int buf, const uint2 q_p, const float sc) {
        const uint32_t ws[2] = { q_p.x, q_p.y };
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            const uint32_t qw = ws[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t i0 = (qw >> (8 * b)) & 0xFu;
                const uint32_t i1 = (qw >> (8 * b + 4)) & 0xFu;
                as[buf][     8 * half_k + 4 * wi + b][r_sw] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) i0);
                as[buf][16 + 8 * half_k + 4 * wi + b][r_sw] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) i1);
            }
        }
    };
    auto deq_q4k_half = [&](const int buf, const uint4 q_p, const int shift_hi, const float sc, const float mn) {
        const uint32_t ws[4] = { q_p.x, q_p.y, q_p.z, q_p.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ws[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                as[buf][16 * half_k + 4 * wi + b][r_sw] = fmaf(sc, (float) ((qw >> (8 * b + shift_hi)) & 0xFu), -mn);
            }
        }
    };
    auto decode_q4k_sm = [](const uint4 h, const float dall, const float dmin,
                            const int j, float & sc, float & mn) {
        const int sh = 8 * (j & 3);
        const uint32_t b0   = (h.y >> sh) & 0xFFu;
        const uint32_t b1   = (h.z >> sh) & 0xFFu;
        const uint32_t b2   = (h.w >> sh) & 0xFFu;
        const uint32_t sc_q = j < 4 ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
        const uint32_t mn_q = j < 4 ? (b1 & 63u) : ((b2 >>  4) | ((b1 >> 6) << 4));
        sc = dall * (float) sc_q;
        mn = dmin * (float) mn_q;
    };
    auto compute_k32 = [&](const int buf, float (&acc)[TM][TN]) {
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const int xor_m = (type == GGML_TYPE_IQ4_XS) ? ((kk & 8) << 1) : (kk & 16);
            const int a_col = (ty * 4) ^ xor_m;
            const float4 a0 = *(const float4 *) &as[buf][kk][a_col];
            float4 a1;
            if constexpr (TM == 8) {
                a1 = *(const float4 *) &as[buf][kk][a_col + 32];
            }
            const float4 b0 = *(const float4 *) &bs[buf][kk][tx * 4];
            const float av0[4] = { a0.x, a0.y, a0.z, a0.w };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r][0] = fmaf(av0[r], b0.x, acc[r][0]);
                acc[r][1] = fmaf(av0[r], b0.y, acc[r][1]);
                acc[r][2] = fmaf(av0[r], b0.z, acc[r][2]);
                acc[r][3] = fmaf(av0[r], b0.w, acc[r][3]);
            }
            if constexpr (TM == 8) {
                const float av1[4] = { a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[4 + r][0] = fmaf(av1[r], b0.x, acc[4 + r][0]);
                    acc[4 + r][1] = fmaf(av1[r], b0.y, acc[4 + r][1]);
                    acc[4 + r][2] = fmaf(av1[r], b0.z, acc[4 + r][2]);
                    acc[4 + r][3] = fmaf(av1[r], b0.w, acc[4 + r][3]);
                }
            }
        }
    };

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * BN;
        const int s_reg     = __ldg(src + t_col);
        const float * x_row = (s_reg >= 0) ? (X + int64_t(s_reg) * nx) : nullptr;
        const char * p      = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row_w) * uint64_t(nb01_u32);

        float acc[TM][TN] = {};
        const int total_steps = n_sb * 8;
        if (total_steps <= 0) {
            continue;
        }
        if (tile != tile_start) {
            __syncthreads();
        }

        int buf = 0;
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            // Strictly 8-byte uint2 loads (LDG.E.CI.64) on IQ4_XS.
            uint2 h     = __ldg((const uint2 *) p);
            uint2 q_cur = __ldg((const uint2 *) (p + 8 + 8 * half_k));
            float d_cur = moe_half(h.x & 0xFFFFu);
            float sc    = d_cur * (float) (int((h.y & 0xFu) | (((h.x >> 16) & 3u) << 4)) - 32);
            float4 xv[X_F4];
            load_x_regs(xv, x_row, 0);
            deq_iq4_half(0, q_cur, sc);
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int ib      = nst & 7;
                const bool need_h = has && (ib == 0);

                if (has) {
                    load_x_regs(xv, x_row, nst * 32);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint2 *) p);
                    }
                    q_cur = __ldg((const uint2 *) (p + 8 + 16 * ib + 8 * half_k));
                }
                __syncthreads();
                compute_k32(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if (need_h) {
                        d_cur = moe_half(h.x & 0xFFFFu);
                    }
                    const uint32_t sh = h.x >> 16;
                    sc = d_cur * (float) (int(((h.y >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                    deq_iq4_half(nxt, q_cur, sc);
                }
                __syncthreads();
                buf = nxt;
            }
        } else {
            uint4 h    = __ldg((const uint4 *) p);
            float dall = moe_half(h.x & 0xFFFFu);
            float dmin = moe_half(h.x >> 16);
            float a0, m0;
            decode_q4k_sm(h, dall, dmin, 0, a0, m0);
            uint4 q_cur = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 16 * half_k));
            float4 xv[X_F4];
            load_x_regs(xv, x_row, 0);
            deq_q4k_half(0, q_cur, 0, a0, m0);
            store_bs(0, xv);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int c       = (nst >> 1) & 3;
                const int hi      = nst & 1;
                const bool need_q = has && (hi == 0);
                const bool need_h = need_q && (c == 0);

                if (has) {
                    load_x_regs(xv, x_row, nst * 32);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint4 *) p);
                    }
                    if (need_q) {
                        q_cur = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16 * half_k));
                    }
                }
                __syncthreads();
                compute_k32(buf, acc);
                if (has) {
                    store_bs(nxt, xv);
                    if (need_h) {
                        dall = moe_half(h.x & 0xFFFFu);
                        dmin = moe_half(h.x >> 16);
                    }
                    decode_q4k_sm(h, dall, dmin, 2 * c + hi, a0, m0);
                    deq_q4k_half(nxt, q_cur, hi ? 4 : 0, a0, m0);
                }
                __syncthreads();
                buf = nxt;
            }
        }

        const int32_t * dst = d_dst + int64_t(tile) * BN;
        const int m0_out = row_blk * BM + ty * 4;
        const int m1_out = m0_out + 32;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int o = __ldg(dst + tx * 4 + dt);
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny;
                *(float4 *) (y + m0_out) = make_float4(acc[0][dt], acc[1][dt], acc[2][dt], acc[3][dt]);
                if constexpr (TM == 8) {
                    *(float4 *) (y + m1_out) = make_float4(acc[4][dt], acc[5][dt], acc[6][dt], acc[7][dt]);
                }
            }
        }
    }
}

template <ggml_type type, int BN, int MIN_BLOCKS>
__launch_bounds__(128, MIN_BLOCKS)
static __global__ void k_moe_sgemm_v3(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ d_exp, const int32_t * __restrict__ d_src, const int32_t * __restrict__ d_dst,
        const int n_sb, const uint32_t nb01_u32, const int64_t nb02, const int64_t nx, const int64_t ny,
        const int swap_grid) {
    constexpr int BM = 128;
    constexpr int BK = 16;
    constexpr int TN = (BN == 64) ? 8 : 4;
    static_assert(type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K, "k_moe_sgemm_v3 supports IQ4_XS and Q4_K");
    static_assert(BN == 64 || BN == 32, "k_moe_sgemm_v3 supports BN in {32, 64}");

    const int n_tiles    = __ldg(d_n_tiles);
    const int tile_start = swap_grid ? blockIdx.y : blockIdx.x;
    if (tile_start >= n_tiles) {
        return;
    }

    __shared__ __align__(16) float as[2][BK][BM];
    __shared__ __align__(16) float bs[2][BK][BN];

    const int tile_stride = swap_grid ? gridDim.y  : gridDim.x;
    const int row_blk     = swap_grid ? blockIdx.x : blockIdx.y;
    const int tid         = threadIdx.x;
    const int tx          = tid & 7;
    const int ty          = tid >> 3;
    const int t_col       = tid & (BN - 1);
    const int k_off       = (tid / BN) * (BN == 64 ? 8 : 4);
    const float lut_reg   = (type == GGML_TYPE_IQ4_XS) ? (float) kvalues_iq4nl[tid & 15] : 0.0f;

    constexpr int block_bytes = (type == GGML_TYPE_IQ4_XS) ? (int) sizeof(block_iq4_xs)
                                                           : (int) sizeof(block_q4_K);
    const int row_w = row_blk * BM + tid;

    auto load_x_regs = [&](float4 & xv0, float4 & xv1, const float * __restrict__ x_row, const int k_base) {
        if (x_row != nullptr) {
            xv0 = __ldg((const float4 *) (x_row + k_base + k_off));
            if constexpr (BN == 64) {
                xv1 = __ldg((const float4 *) (x_row + k_base + k_off + 4));
            }
        } else {
            xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (BN == 64) {
                xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    auto store_bs = [&](const int buf, const float4 xv0, const float4 xv1) {
        bs[buf][k_off + 0][t_col] = xv0.x;
        bs[buf][k_off + 1][t_col] = xv0.y;
        bs[buf][k_off + 2][t_col] = xv0.z;
        bs[buf][k_off + 3][t_col] = xv0.w;
        if constexpr (BN == 64) {
            bs[buf][k_off + 4][t_col] = xv1.x;
            bs[buf][k_off + 5][t_col] = xv1.y;
            bs[buf][k_off + 6][t_col] = xv1.z;
            bs[buf][k_off + 7][t_col] = xv1.w;
        }
    };

    auto deq_iq4_16 = [&](const int buf, const uint4 q, const int shift_hi, const float sc) {
        const uint32_t ws[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ws[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t idx = (qw >> (8 * b + shift_hi)) & 0xFu;
                as[buf][4 * wi + b][tid] = sc * __shfl_sync(0xffffffffu, lut_reg, (int) idx);
            }
        }
    };

    auto deq_q4k_16 = [&](const int buf, const uint4 q, const int shift_hi, const float sc, const float mn) {
        const uint32_t ws[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ws[wi];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t idx = (qw >> (8 * b + shift_hi)) & 0xFu;
                as[buf][4 * wi + b][tid] = fmaf(sc, (float) idx, -mn);
            }
        }
    };

    auto decode_q4k_sm = [](const uint4 h, const float dall, const float dmin,
                            const int j, float & sc, float & mn) {
        const int sh = 8 * (j & 3);
        const uint32_t b0   = (h.y >> sh) & 0xFFu;
        const uint32_t b1   = (h.z >> sh) & 0xFFu;
        const uint32_t b2   = (h.w >> sh) & 0xFFu;
        const uint32_t sc_q = j < 4 ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
        const uint32_t mn_q = j < 4 ? (b1 & 63u) : ((b2 >>  4) | ((b1 >> 6) << 4));
        sc = dall * (float) sc_q;
        mn = dmin * (float) mn_q;
    };

    auto compute_k16 = [&](const int buf, float (&acc)[8][TN]) {
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *) &as[buf][kk][ty * 4];
            const float4 a1 = *(const float4 *) &as[buf][kk][ty * 4 + 64];
            const float4 b0 = *(const float4 *) &bs[buf][kk][tx * 4];
            float4 b1;
            if constexpr (BN == 64) {
                b1 = *(const float4 *) &bs[buf][kk][tx * 4 + 32];
            }
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r][0] = fmaf(av[r], b0.x, acc[r][0]);
                acc[r][1] = fmaf(av[r], b0.y, acc[r][1]);
                acc[r][2] = fmaf(av[r], b0.z, acc[r][2]);
                acc[r][3] = fmaf(av[r], b0.w, acc[r][3]);
                if constexpr (BN == 64) {
                    acc[r][4] = fmaf(av[r], b1.x, acc[r][4]);
                    acc[r][5] = fmaf(av[r], b1.y, acc[r][5]);
                    acc[r][6] = fmaf(av[r], b1.z, acc[r][6]);
                    acc[r][7] = fmaf(av[r], b1.w, acc[r][7]);
                }
            }
        }
    };

    for (int tile = tile_start; tile < n_tiles; tile += tile_stride) {
        const int32_t * src = d_src + int64_t(tile) * BN;
        const int32_t * dst = d_dst + int64_t(tile) * BN;
        const int s_reg     = src[t_col];
        const float * x_row = (s_reg >= 0) ? (X + int64_t(s_reg) * nx) : nullptr;
        const char * p      = W + int64_t(d_exp[tile]) * nb02 + uint64_t(row_w) * uint64_t(nb01_u32);

        float acc[8][TN];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                acc[r][t] = 0.0f;
            }
        }

        const int total_steps = n_sb * 16;
        if (total_steps <= 0) {
            continue;
        }
        if (tile != tile_start) {
            __syncthreads();
        }

        int buf = 0;
        if constexpr (type == GGML_TYPE_IQ4_XS) {
            uint2 h = __ldg((const uint2 *) p);
            /* PF250_MOE_V3_ALIGN_FIX */
            // block_iq4_xs is 136 B (8 mod 16) with qs at +8: MUST use 8-byte uint2 loads!
            uint2 q_lo = __ldg((const uint2 *) (p + 8));
            uint2 q_hi = __ldg((const uint2 *) (p + 16));
            float sc_cur = moe_half(h.x & 0xFFFFu) * (float) (int((h.y & 0xFu) | (((h.x >> 16) & 3u) << 4)) - 32);
            float4 xv0, xv1;
            load_x_regs(xv0, xv1, x_row, 0);
            deq_iq4_16(0, make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y), 0, sc_cur);
            store_bs(0, xv0, xv1);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int ib      = (nst >> 1) & 7;
                const bool need_q = has && ((nst & 1) == 0);
                const bool need_h = need_q && (ib == 0);

                // Stage 1: issue ONLY async LDGs into regs (ZERO STS, ZERO deq before FFMA!).
                if (has) {
                    load_x_regs(xv0, xv1, x_row, nst * 16);
                    if (need_q) {
                        if (need_h) {
                            p += block_bytes;
                            h = __ldg((const uint2 *) p);
                        }
                        q_lo = __ldg((const uint2 *) (p + 8 + 16 * ib));
                        q_hi = __ldg((const uint2 *) (p + 16 + 16 * ib));
                    }
                }

                // CTA-uniform barrier keeps ptxas from sinking Stage 1 LDGs past FFMA.
                // Hardware wait_mask=0 on BAR.SYNC: warps do NOT stall waiting for LDGs.
                __syncthreads();
                // Stage 2: 1,024 FFMAs on buf hide 100% of X+W load latency!
                compute_k16(buf, acc);

                // Stage 3: consume already-landed xv0/xv1 + h/q_lo/q_hi into nxt (race-free before BAR!).
                if (has) {
                    store_bs(nxt, xv0, xv1);
                    if (need_q) {
                        const uint32_t sh = h.x >> 16;
                        sc_cur = moe_half(h.x & 0xFFFFu) *
                                 (float) (int(((h.y >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                    }
                    deq_iq4_16(nxt, make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y), (nst & 1) ? 4 : 0, sc_cur);
                }
                __syncthreads();
                buf = nxt;
            }
        } else {
            uint4 h    = __ldg((const uint4 *) p);
            float dall = moe_half(h.x & 0xFFFFu);
            float dmin = moe_half(h.x >> 16);
            float a0, m0;
            decode_q4k_sm(h, dall, dmin, 0, a0, m0);
            uint4 q_cur = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs)));
            float4 xv0, xv1;
            load_x_regs(xv0, xv1, x_row, 0);
            deq_q4k_16(0, q_cur, 0, a0, m0);
            store_bs(0, xv0, xv1);
            __syncthreads();

            for (int st = 0; st < total_steps; ++st) {
                const int nxt     = buf ^ 1;
                const int nst     = st + 1;
                const bool has    = (nst < total_steps);
                const int c       = (nst >> 2) & 3;
                const int sub     = nst & 3;
                const bool need_h = has && (sub == 0 && c == 0);

                // Stage 1: issue ONLY async LDGs into regs (ZERO STS, ZERO deq before FFMA!).
                if (has) {
                    load_x_regs(xv0, xv1, x_row, nst * 16);
                    if (need_h) {
                        p += block_bytes;
                        h = __ldg((const uint4 *) p);
                    }
                    q_cur = __ldg((const uint4 *) (p + offsetof(block_q4_K, qs) + 32 * c + 16 * (sub & 1)));
                }

                // CTA-uniform barrier keeps ptxas from sinking Stage 1 LDGs past FFMA.
                // Hardware wait_mask=0 on BAR.SYNC: warps do NOT stall waiting for LDGs.
                __syncthreads();
                // Stage 2: 1,024 FFMAs on buf hide 100% of X+W load latency!
                compute_k16(buf, acc);

                // Stage 3: consume already-landed xv0/xv1 + h/q_cur into nxt (race-free before BAR!).
                if (has) {
                    store_bs(nxt, xv0, xv1);
                    if (need_h) {
                        dall = moe_half(h.x & 0xFFFFu);
                        dmin = moe_half(h.x >> 16);
                    }
                    if ((sub & 1) == 0) {
                        decode_q4k_sm(h, dall, dmin, 2 * c + (sub >> 1), a0, m0);
                    }
                    deq_q4k_16(nxt, q_cur, (sub >= 2) ? 4 : 0, a0, m0);
                }
                __syncthreads();
                buf = nxt;
            }
        }

        const int m0_out = row_blk * BM + ty * 4;
        const int m1_out = m0_out + 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int o = dst[tx * 4 + dt];
            if (o >= 0) {
                float * y = Y + int64_t(o) * ny;
                *(float4 *) (y + m0_out) = make_float4(acc[0][dt], acc[1][dt], acc[2][dt], acc[3][dt]);
                *(float4 *) (y + m1_out) = make_float4(acc[4][dt], acc[5][dt], acc[6][dt], acc[7][dt]);
            }
        }
        if constexpr (BN == 64) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int o = dst[32 + tx * 4 + dt];
                if (o >= 0) {
                    float * y = Y + int64_t(o) * ny;
                    *(float4 *) (y + m0_out) = make_float4(acc[0][4 + dt], acc[1][4 + dt], acc[2][4 + dt], acc[3][4 + dt]);
                    *(float4 *) (y + m1_out) = make_float4(acc[4][4 + dt], acc[5][4 + dt], acc[6][4 + dt], acc[7][4 + dt]);
                }
            }
        }
    }
}

static void moe_v3_build_tiles(
        moe_v3_tile_bufs & tb, const moe_v3_config & cfg,
        const ggml_tensor * W, const ggml_tensor * X, const ggml_tensor * ids,
        const int n_used, cudaStream_t stream,
        moe_v3_tb_cache_entry * cache = nullptr) {
    const int n_experts = (int) W->ne[2];
    const int n_refs    = (int) (ids->ne[0] * X->ne[2]);
    const int nx1       = (int) X->ne[1];

    static constexpr int widths[5] = { 64, 32, 16, 8, 4 };
    tb.max_t[0] = (n_refs >= cfg.t64_min) ? (n_refs / cfg.t64_min) : 0;
    tb.max_t[1] = (n_refs >= cfg.t32_min) ? (n_refs / cfg.t32_min) : 0;
    tb.max_t[2] = (n_refs >= 9) ? (n_refs / 9) : 0;
    tb.max_t[3] = (n_refs >= 5) ? std::min<int64_t>(n_experts, n_refs / 5) : 0;
    tb.max_t[4] = std::min<int64_t>(n_experts, n_refs);

    constexpr size_t k_max_smem = 48u * 1024u - 256u;
    const size_t smem_ints = (size_t) 8 * (size_t) n_experts + 1;
    const bool use_smem    = smem_ints * sizeof(int32_t) <= k_max_smem;

    size_t off = 0;
    const size_t off_ntiles = off; off = GGML_PAD(off + 5, 32);
    size_t off_counts = 0, off_start = 0, off_next = 0, off_tc = 0;
    if (!use_smem) {
        off_counts = off; off = GGML_PAD(off + (size_t) n_experts, 32);
        off_start  = off; off = GGML_PAD(off + (size_t) n_experts + 1, 32);
        off_next   = off; off = GGML_PAD(off + (size_t) n_experts, 32);
        off_tc     = off; off = GGML_PAD(off + (size_t) 5 * (size_t) n_experts, 32);
    }
    const size_t off_order = off; off = GGML_PAD(off + (size_t) n_refs, 32);
    size_t off_exp[5], off_src[5], off_dst[5];
    for (int w = 0; w < 5; ++w) {
        off_exp[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w], 32);
        off_src[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w] * widths[w], 32);
        off_dst[w] = off; off = GGML_PAD(off + (size_t) tb.max_t[w] * widths[w], 32);
    }

    const size_t need_ints = GGML_PAD(off, 16384);
    int32_t * p = nullptr;
    if (cache != nullptr) {
        if (need_ints > cache->cap_ints) {
            if (cache->d_buf != nullptr) {
                CUDA_CHECK(cudaFree(cache->d_buf));
                cache->d_buf    = nullptr;
                cache->cap_ints = 0;
            }
            int32_t * nb = nullptr;
            if (cudaMalloc(&nb, need_ints * sizeof(int32_t)) == cudaSuccess) {
                cache->d_buf    = nb;
                cache->cap_ints = need_ints;
                p = nb;
            } else {
                (void) cudaGetLastError();
                cache->valid = false;
                cache = nullptr;
                tb.pool.alloc(need_ints);
                p = tb.pool.ptr;
            }
        } else {
            p = cache->d_buf;
        }
    } else {
        tb.pool.alloc(need_ints);
        p = tb.pool.ptr;
    }

    tb.d_ntiles = p + off_ntiles;
    for (int w = 0; w < 5; ++w) {
        tb.d_exp[w] = p + off_exp[w];
        tb.d_src[w] = p + off_src[w];
        tb.d_dst[w] = p + off_dst[w];
    }

    const int64_t ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
    const int64_t ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
    if (cache != nullptr && nx1 == 1) {
        cache->last_stream = stream;
        cache->valid       = true;
        cache->ids_ptr     = ids;
        cache->ids_data    = ids->data;
        cache->ids_s0      = ids_s0;
        cache->ids_s1      = ids_s1;
        cache->n_experts   = n_experts;
        cache->n_used      = n_used;
        cache->n_refs      = n_refs;
        cache->t64_min     = cfg.t64_min;
        cache->t32_min     = cfg.t32_min;
        cache->n_seen_w    = 1;
        cache->seen_w[0]   = W->data;
        cache->seen_w[1]   = nullptr;
        cache->d_ntiles    = tb.d_ntiles;
        for (int w = 0; w < 5; ++w) {
            cache->d_exp[w] = tb.d_exp[w];
            cache->d_src[w] = tb.d_src[w];
            cache->d_dst[w] = tb.d_dst[w];
            cache->max_t[w] = tb.max_t[w];
        }
    } else if (cache != nullptr) {
        cache->valid = false;
    }

    const int used_shift = moe_fast_pow2_shift(n_used);
    const int nx1_shift  = moe_fast_pow2_shift(nx1);
    const size_t smem_bytes = smem_ints * sizeof(int32_t);
    if (use_smem) {
        k_moe_build_tiles_v3<true><<<1, 256, smem_bytes, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, cfg.t64_min, cfg.t32_min, used_shift, nx1_shift,
            nullptr, nullptr, nullptr, nullptr, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3],
            tb.d_exp[4], tb.d_src[4], tb.d_dst[4]);
    } else {
        k_moe_build_tiles_v3<false><<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data, ids_s0, ids_s1,
            n_experts, n_used, n_refs, nx1, cfg.t64_min, cfg.t32_min, used_shift, nx1_shift,
            p + off_counts, p + off_start, p + off_next, p + off_tc, p + off_order, tb.d_ntiles,
            tb.d_exp[0], tb.d_src[0], tb.d_dst[0], tb.d_exp[1], tb.d_src[1], tb.d_dst[1],
            tb.d_exp[2], tb.d_src[2], tb.d_dst[2], tb.d_exp[3], tb.d_src[3], tb.d_dst[3],
            tb.d_exp[4], tb.d_src[4], tb.d_dst[4]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool moe_v3_try_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const moe_v3_config & cfg = moe_v3_get_config();
    if (!cfg.enabled) {
        return false;
    }
    const ggml_tensor * W   = dst->src[0];
    const ggml_tensor * X   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (W->type != GGML_TYPE_IQ4_XS && W->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if ((W->type == GGML_TYPE_IQ4_XS && !cfg.use_iq4) ||
        (W->type == GGML_TYPE_Q4_K   && !cfg.use_q4k)) {
        return false;
    }
    const bool use_bm64 = (cfg.bm64 != 0 && W->ne[1] <= cfg.bm64_max_m);
    const int  m_align  = use_bm64 ? 64 : 128;
    const int  k_align  = (cfg.bk == 32) ? 32 : 16;
    if ((W->ne[1] % m_align) != 0 || (W->ne[0] % QK_K) != 0 || (X->ne[0] % k_align) != 0 ||
        (cfg.bk == 32 && X->ne[0] != W->ne[0]) ||
        (uintptr_t(X->data) & 15) != 0 || (uintptr_t(W->data) & 15) != 0 ||
        (W->nb[2] & 15) != 0 || (W->nb[1] % (W->type == GGML_TYPE_IQ4_XS ? 8 : 16)) != 0) {
        return false;
    }
    const int n_experts = (int) W->ne[2];
    const int n_used    = (int) dst->ne[1];
    const int n_refs    = (int) (ids->ne[0] * X->ne[2]);
    if (n_refs <= 0 || n_experts <= 0 || n_used <= 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    moe_v3_tile_bufs tb(ctx.pool());
    if (cfg.cache_tb && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        moe_v3_tb_cache_entry & c = moe_v3_tb_cache_for(ctx.device);
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
        const bool stream_ok = (c.last_stream == nullptr || c.last_stream == stream);
        if (capturing || !stream_ok) {
            if (stream_ok) c.valid = false;
            moe_v3_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
        } else {
            const int     nx1    = (int) X->ne[1];
            const int64_t ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
            const int64_t ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
            const bool meta_match = c.valid &&
                c.last_stream == stream &&
                c.ids_ptr == ids && c.ids_data == ids->data &&
                c.ids_s0 == ids_s0 && c.ids_s1 == ids_s1 &&
                c.n_experts == n_experts && c.n_used == n_used && c.n_refs == n_refs &&
                c.t64_min == cfg.t64_min && c.t32_min == cfg.t32_min;
            const bool w_fresh = W->data != c.seen_w[0] && W->data != c.seen_w[1];
            if (nx1 == 1) {
                if (meta_match && c.n_seen_w < 2 && w_fresh) {
                    tb.d_ntiles = c.d_ntiles;
                    for (int w = 0; w < 5; ++w) {
                        tb.max_t[w] = c.max_t[w];
                        tb.d_exp[w] = c.d_exp[w];
                        tb.d_src[w] = c.d_src[w];
                        tb.d_dst[w] = c.d_dst[w];
                    }
                    c.seen_w[c.n_seen_w++] = W->data;
                } else {
                    c.valid = false;
                    moe_v3_build_tiles(tb, cfg, W, X, ids, n_used, stream, &c);
                }
            } else if (nx1 == n_used && meta_match && w_fresh) {
                tb.d_ntiles = c.d_ntiles;
                for (int w = 0; w < 5; ++w) {
                    tb.max_t[w] = c.max_t[w];
                    tb.d_exp[w] = c.d_exp[w];
                    tb.d_src[w] = c.d_dst[w];
                    tb.d_dst[w] = c.d_dst[w];
                }
                c.valid = false;
            } else {
                c.valid = false;
                moe_v3_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
            }
        }
    } else {
        moe_v3_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
    }

    auto dispatch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        const int gridY_v3 = (int) (W->ne[1] / (use_bm64 ? 64 : 128));
        const bool swap_v3 = cfg.swap_grid && gridY_v3 > 1 && gridY_v3 <= 65535;
        auto run_v3 = [&](auto bn_tag, const int w) {
            constexpr int BN = decltype(bn_tag)::value;
            if (tb.max_t[w] <= 0) return;
            const int gx = (int) std::min<int64_t>(tb.max_t[w], 65535);
            const dim3 grid = swap_v3 ? dim3((unsigned) gridY_v3, (unsigned) gx, 1)
                                      : dim3((unsigned) gx, (unsigned) gridY_v3, 1);
            const char * Wp   = (const char *) W->data;
            const float * Xp  = (const float *) X->data;
            float * Yp        = (float *) dst->data;
            const int n_sb    = int(W->ne[0] / QK_K);
            const uint32_t nb = uint32_t(W->nb[1]);
            const int sw      = swap_v3 ? 1 : 0;
            if (cfg.bk == 32) {
                if (use_bm64) {
                    k_moe_sgemm_v32_bm64_bk32<t, BN, (BN == 64 ? 3 : 4)><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                } else if (cfg.xcoal) {
                    k_moe_sgemm_v32_bk32<t, BN, true><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                } else {
                    k_moe_sgemm_v32_bk32<t, BN, false><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                }
            } else if (use_bm64) {
                if (cfg.bm64 == 1) {
                    k_moe_sgemm_v3_bm64<t, BN, 64, (BN == 64 ? 6 : 8), false><<<grid, 64, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                } else {
                    k_moe_sgemm_v3_bm64<t, BN, 128, (BN == 64 ? 5 : 6), true><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                }
            } else if constexpr (t == GGML_TYPE_Q4_K) {
                if (cfg.q4k_noreload) {
                    k_moe_sgemm_v3_q4k_nr<BN, 4><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                } else {
                    k_moe_sgemm_v3<t, BN, 4><<<grid, 128, 0, stream>>>(
                        Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                        n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
                }
            } else {
                k_moe_sgemm_v3<t, BN, 4><<<grid, 128, 0, stream>>>(
                    Wp, Xp, Yp, tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                    n_sb, nb, W->nb[2], X->ne[0], dst->ne[0], sw);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        auto run_tail = [&](auto t_tag, const int w) {
            constexpr int T = decltype(t_tag)::value;
            if (tb.max_t[w] <= 0) return;
            const int gx    = (int) std::min<int64_t>(tb.max_t[w], 65535);
            const int gridY = (int) (W->ne[1] / (4 * MOE_THREADS));
            const bool sw   = cfg.swap_grid && gridY > 1 && gridY <= 65535;
            const dim3 grid = sw ? dim3((unsigned) gridY, (unsigned) gx, 1)
                                 : dim3((unsigned) gx, (unsigned) gridY, 1);
            moe_fast_launch_kernel_raw<t, T, 4, false>(
                (const char *) W->data, (const float *) X->data, (float *) dst->data,
                tb.d_ntiles + w, tb.d_exp[w], tb.d_src[w], tb.d_dst[w],
                int(W->ne[0] / QK_K), uint32_t(W->nb[1]), W->nb[2], X->ne[0], dst->ne[0],
                grid, sw ? 1 : 0, stream);
        };
        run_v3(std::integral_constant<int, 64>(), 0);
        run_v3(std::integral_constant<int, 32>(), 1);
        run_tail(std::integral_constant<int, 16>(), 2);
        run_tail(std::integral_constant<int,  8>(), 3);
        run_tail(std::integral_constant<int,  4>(), 4);
    };
    if (W->type == GGML_TYPE_IQ4_XS) {
        dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>());
    } else {
        dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());
    }
    return true;
}

void ggml_cuda_moe_gemm_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const moe_fast_config & cfg = moe_fast_get_config();
    if (cfg.mode == 2) {
        ggml_cuda_moe_gemm_fast2(ctx, dst);
        return;
    }
    if (moe_v3_try_launch(ctx, dst)) {
        return;
    }
    const ggml_tensor * W   = dst->src[0];
    const ggml_tensor * X   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int n_experts     = (int) W->ne[2];
    const int n_used        = (int) dst->ne[1];
    const int n_refs        = (int) (ids->ne[0] * X->ne[2]);
    if (n_refs <= 0 || n_experts <= 0 || n_used <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    moe_fast_tile_bufs tb(ctx.pool());
    if (moe_fast_cache_tb_enabled() && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        moe_fast_tb_cache_entry & c = moe_fast_tb_cache_for(ctx.device);
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
        const bool stream_ok = (c.last_stream == nullptr || c.last_stream == stream);
        if (capturing || !stream_ok) {
            if (stream_ok) {
                c.valid = false;
            }
            moe_fast_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
        } else {
            const int     nx1    = (int) X->ne[1];
            const int64_t ids_s0 = (int64_t) (ids->nb[0] / sizeof(int32_t));
            const int64_t ids_s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
            const int     maxt_w = cfg.t32 ? 32 : 16;
            const bool meta_match = c.valid &&
                c.last_stream == stream &&
                c.ids_ptr == ids &&
                c.ids_data == ids->data &&
                c.ids_s0 == ids_s0 &&
                c.ids_s1 == ids_s1 &&
                c.n_experts == n_experts &&
                c.n_used == n_used &&
                c.n_refs == n_refs &&
                c.maxt_w == maxt_w &&
                c.t32_min == cfg.t32_min &&
                c.expert_order == cfg.expert_order;
            const bool w_fresh = W->data != c.seen_w[0] && W->data != c.seen_w[1];
            if (nx1 == 1) {
                if (meta_match && c.n_seen_w < 2 && w_fresh) {
                    tb.maxt_w   = c.maxt_w;
                    tb.d_ntiles = c.d_ntiles;
                    for (int w = 0; w < 4; ++w) {
                        tb.max_t[w] = c.max_t[w];
                        tb.d_exp[w] = c.d_exp[w];
                        tb.d_src[w] = c.d_src[w];
                        tb.d_dst[w] = c.d_dst[w];
                    }
                    c.seen_w[c.n_seen_w++] = W->data;
                } else {
                    c.valid = false;
                    moe_fast_build_tiles(tb, cfg, W, X, ids, n_used, stream, &c);
                }
            } else if (nx1 == n_used && meta_match && w_fresh) {
                // For nx1 == n_used, moe_fast_write_tile_entries produces d_src == d_dst bit-for-bit
                // (0 <= s < n_used == nx1 => t * nx1 + s == ref). Both are const __restrict__ read-only.
                tb.maxt_w   = c.maxt_w;
                tb.d_ntiles = c.d_ntiles;
                for (int w = 0; w < 4; ++w) {
                    tb.max_t[w] = c.max_t[w];
                    tb.d_exp[w] = c.d_exp[w];
                    tb.d_src[w] = c.d_dst[w];
                    tb.d_dst[w] = c.d_dst[w];
                }
                c.valid = false;
            } else {
                c.valid = false;
                moe_fast_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
            }
        }
    } else {
        moe_fast_build_tiles(tb, cfg, W, X, ids, n_used, stream, nullptr);
    }

    const bool use_prmt = cfg.decode_mode != 0;
    const int  t32_rows = cfg.t32_r != 0 ? cfg.t32_r : (n_refs >= 24 * n_experts ? 4 : 2);

    auto dispatch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        auto run = [&](auto t_tag, auto r_tag, const int w) {
            constexpr int T = decltype(t_tag)::value;
            constexpr int R = decltype(r_tag)::value;
            if (cfg.db) {
                constexpr int MB = (T == 32 && R == 4) || (t == GGML_TYPE_Q5_K && T == 16 && R == 4) ? 2 : (T >= 16 ? 3 : 4);
                if constexpr (t == GGML_TYPE_IQ4_XS) {
                    moe_fast_launch_single_db<t, T, R, false, MB>(dst, tb, w, cfg.swap_grid, stream);
                } else {
                    if (cfg.mf || use_prmt) {
                        moe_fast_launch_single_db<t, T, R, true, MB>(dst, tb, w, cfg.swap_grid, stream);
                    } else {
                        moe_fast_launch_single_db<t, T, R, false, MB>(dst, tb, w, cfg.swap_grid, stream);
                    }
                }
            } else if (use_prmt || (cfg.mf && t != GGML_TYPE_IQ4_XS)) {
                moe_fast_launch_single<t, T, R, true>(dst, tb, w, cfg.swap_grid, stream);
            } else {
                moe_fast_launch_single<t, T, R, false>(dst, tb, w, cfg.swap_grid, stream);
            }
        };
        if (tb.max_t[0] > 0) {
            if constexpr (t != GGML_TYPE_Q5_K) {
                if (t32_rows == 4) {
                    run(std::integral_constant<int, 32>(), std::integral_constant<int, 4>(), 0);
                } else {
                    run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), 0);
                }
            } else {
                // Q5_K T=32 R=4 overflows 255 regs on sm_52; always use R=2 (STACK:0, 3 blk/SM).
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), 0);
            }
        }
        run(std::integral_constant<int, 16>(), std::integral_constant<int, 4>(), 1);
        run(std::integral_constant<int,  8>(), std::integral_constant<int, 4>(), 2);
        run(std::integral_constant<int,  4>(), std::integral_constant<int, 4>(), 3);
    };
    switch (W->type) {
        case GGML_TYPE_IQ4_XS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>()); break;
        case GGML_TYPE_Q4_K:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());   break;
        default:               dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>());   break;
    }
}

void ggml_cuda_moe_gemm_fast_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    const moe_fast_config & cfg = moe_fast_get_config();
    if (cfg.mode == 2) {
        ggml_cuda_moe_gemm_fast2_glu(ctx, up, gate, glu);
        return;
    }
    const ggml_tensor * Wg  = gate->src[0];
    const ggml_tensor * Wu  = up->src[0];
    const ggml_tensor * X   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const int n_experts     = (int) Wu->ne[2];
    const int n_used        = (int) up->ne[1];
    const int n_refs        = (int) (ids->ne[0] * X->ne[2]);
    if (n_refs <= 0 || n_experts <= 0 || n_used <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    if (moe_fast_cache_tb_enabled() && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        moe_fast_tb_cache_entry & c = moe_fast_tb_cache_for(ctx.device);
        if (c.last_stream == nullptr || c.last_stream == stream) {
            c.valid = false;
        }
    }
    moe_fast_tile_bufs tb(ctx.pool());
    moe_fast_build_tiles(tb, cfg, Wu, X, ids, n_used, stream, nullptr);

    const bool use_prmt = cfg.decode_mode != 0;
    const int  t32_rows = cfg.t32_r != 0 ? cfg.t32_r : (n_refs >= 24 * n_experts ? 4 : 2);

    auto dispatch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        auto run = [&](auto t_tag, auto r_tag, const int w) {
            constexpr int T = decltype(t_tag)::value;
            constexpr int R = decltype(r_tag)::value;
            if (cfg.db) {
                constexpr int MB = (T >= 16) ? 1 : 2;
                if constexpr (t == GGML_TYPE_IQ4_XS) {
                    moe_fast_launch_glu_db<t, T, R, false, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                } else {
                    if (cfg.mf || use_prmt) {
                        moe_fast_launch_glu_db<t, T, R, true, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                    } else {
                        moe_fast_launch_glu_db<t, T, R, false, MB>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
                    }
                }
            } else if (use_prmt || (cfg.mf && t != GGML_TYPE_IQ4_XS)) {
                moe_fast_launch_glu<t, T, R, true>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
            } else {
                moe_fast_launch_glu<t, T, R, false>(Wg, Wu, X, glu, tb, w, cfg.swap_grid, stream);
            }
        };
        if (tb.max_t[0] > 0) {
            if constexpr (t != GGML_TYPE_Q5_K) {
                if (t32_rows == 4) {
                    run(std::integral_constant<int, 32>(), std::integral_constant<int, 4>(), 0);
                } else {
                    run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), 0);
                }
            } else {
                // Q5_K T=32 R=4 overflows 255 regs on sm_52; always use R=2 (STACK:0, 3 blk/SM).
                run(std::integral_constant<int, 32>(), std::integral_constant<int, 2>(), 0);
            }
        }
        run(std::integral_constant<int, 16>(), std::integral_constant<int, 4>(), 1);
        run(std::integral_constant<int,  8>(), std::integral_constant<int, 4>(), 2);
        run(std::integral_constant<int,  4>(), std::integral_constant<int, 4>(), 3);
    };
    switch (Wu->type) {
        case GGML_TYPE_IQ4_XS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>()); break;
        case GGML_TYPE_Q4_K:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>());   break;
        default:               dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>());   break;
    }
}
