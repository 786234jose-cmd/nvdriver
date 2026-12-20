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
