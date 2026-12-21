#pragma once
// Exact scan of the packed pooled keys (q4_0, 128 dims) without unpacking them into a temporary first.
// Every key is read once for up to 8 tokens x 4 heads. The additions happen in the order of lightning_indexer_kernel_vec
// (4 products per lane, then pairs of lanes 16, 8, 4, 2, 1 apart), so the scores are the same bits. The reduction halves the
// number of values a lane carries in every step, which needs V exchanges for V sums instead of 5 V.
template <int V>
static __device__ __forceinline__ void idx_reduce(float (&x)[V], const int lane) {
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int o = 16 >> s, h = V >> (s + 1);
        if (h >= 1) {
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < h; ++i) {
                const float keep = up ? x[i + h] : x[i], send = up ? x[i] : x[i + h];
                x[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
            }
        } else {
            x[0] += __shfl_xor_sync(0xFFFFFFFFu, x[0], o);
        }
    }
}

template <int V> __launch_bounds__(128)
static __global__ void k_idx_scan(
        const char * __restrict__ Q, const int64_t nbq1, const int64_t nbq2, const char * __restrict__ T, const int64_t nbt, const int32_t * __restrict__ slot,
        const char * __restrict__ W, const int64_t nbw1, const char * __restrict__ M, const int64_t nbm1, char * __restrict__ dst, const int64_t nb1, const int n_kv, const int n_tok) {
    constexpr int KB = 64, R = V == 32 ? 1 : 2, shift = V == 4 ? 3 : V == 8 ? 2 : V == 16 ? 1 : 0;
    __shared__ float4 qs[V][32];
    __shared__ float  ws[V];
    __shared__ float  sums[KB][V];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = blockIdx.y*8, ng = min(8, n_tok - c0);
    for (int i = tid; i < V*32; i += 128) {
        const int v = i >> 5, c = v >> 2, h = v & 3;
        qs[v][i & 31] = c < ng ? ((const float4 *) (Q + (int64_t) (c0 + c)*nbq2 + h*nbq1))[i & 31] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < V) { ws[tid] = (tid >> 2) < ng ? ((const float *) (W + (int64_t) (c0 + (tid >> 2))*nbw1))[tid & 3] : 0.0f; }
    __syncthreads();

    for (int tile = blockIdx.x; tile*KB < n_kv; tile += gridDim.x) {
        for (int p = 0; p < KB/4; p += R) {
            float4 k[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int kv = tile*KB + warp*(KB/4) + p + r;
                k[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kv < n_kv) {
                    const char * b = T + (int64_t) slot[kv]*nbt + (lane >> 3)*18; // block_q4_0: half d, 16 bytes; elements 16-31 are the high nibbles
                    const float d = __half2float(*(const half *) b);
                    const int off = (lane & 7)*4;
                    const unsigned short * z = (const unsigned short *) (b + 2 + (off & 15));
                    uint32_t u = z[0] | ((uint32_t) z[1] << 16);
                    if (off >= 16) { u >>= 4; }
                    k[r] = make_float4(((float) (u & 15) - 8.0f)*d, ((float) ((u >> 8) & 15) - 8.0f)*d, ((float) ((u >> 16) & 15) - 8.0f)*d, ((float) ((u >> 24) & 15) - 8.0f)*d);
                }
            }
            float x[R][V];
#pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 q = qs[v][lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float t = 0.0f;
                    ggml_cuda_mad(t, q.x, k[r].x); ggml_cuda_mad(t, q.y, k[r].y); ggml_cuda_mad(t, q.z, k[r].z); ggml_cuda_mad(t, q.w, k[r].w);
                    x[r][v] = t;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                idx_reduce<V>(x[r], lane);
                if ((lane & ((1 << shift) - 1)) == 0) { sums[warp*(KB/4) + p + r][lane >> shift] = x[r][0]; }
            }
        }
        __syncthreads();
        for (int i = tid; i < KB*ng; i += 128) {
            const int key = i % KB, c = i / KB, kv = tile*KB + key;
            if (kv < n_kv) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float sum = sums[key][c*4 + h];
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score += sum*ws[c*4 + h];
                }
                ((float *) (dst + (int64_t) (c0 + c)*nb1))[kv] = score + __half2float(((const half *) (M + (int64_t) (c0 + c)*nbm1))[kv]);
            }
        }
        __syncthreads();
    }
}

// the GET_ROWS node that unpacks the keys for this scan, or null if the direct scan does not apply
const ggml_tensor * ggml_cuda_idx_direct_gather(const ggml_tensor * dst) {
    static const bool on = !getenv("GGML_CUDA_IDX_DIRECT") || atoi(getenv("GGML_CUDA_IDX_DIRECT")) != 0;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * w = dst->src[2], * m = dst->src[3], * table = dst->src[4], * slot = dst->src[5];
    if (!on || dst->op != GGML_OP_LIGHTNING_INDEXER || table == nullptr || slot == nullptr) { return nullptr; }
    const ggml_tensor * g = k;
    while (g != nullptr && (g->op == GGML_OP_RESHAPE || g->op == GGML_OP_VIEW)) { g = g->src[0]; }
    if (g == nullptr || g->op != GGML_OP_GET_ROWS || g->src[0] != table || g->src[1] != slot || table->type != GGML_TYPE_Q4_0 || table->ne[0] != 128 || table->ne[2]*table->ne[3] != 1 ||
            slot->type != GGML_TYPE_I32 || slot->nb[0] != sizeof(int32_t) || ggml_nelements(slot) != k->ne[2] || !ggml_is_contiguous(slot) || q->ne[0] != 128 || q->ne[1] != 4 || q->ne[3] != 1 ||
            q->ne[2] > 4 || // larger batches use the tile kernel, which is faster there and rounds differently
            q->nb[0] != sizeof(float) || uintptr_t(q->data) % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || m->type != GGML_TYPE_F16 || m->ne[3] != 1 || w->ne[3] != 1) { return nullptr; }
    return g;
}

// Wave 6: zero-spill (R=1 for V>=16 -> STACK:0) and smaller KB (16 or 8) for decode wave occupancy.
// Preserves exact k_idx_scan math & lane reduction order (bit-exact output).
template <int V, int KB, int R> __launch_bounds__(128)
static __global__ void k_idx_scan_v2(
        const char * __restrict__ Q, const int64_t nbq1, const int64_t nbq2, const char * __restrict__ T, const int64_t nbt, const int32_t * __restrict__ slot,
        const char * __restrict__ W, const int64_t nbw1, const char * __restrict__ M, const int64_t nbm1, char * __restrict__ dst, const int64_t nb1, const int n_kv, const int n_tok) {
    static_assert(KB % 4 == 0 && (KB / 4) % R == 0, "KB/4 must be divisible by R");
    constexpr int shift = V == 4 ? 3 : V == 8 ? 2 : V == 16 ? 1 : 0;
    __shared__ float4 qs[V][32];
    __shared__ float  ws[V];
    __shared__ float  sums[KB][V];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = blockIdx.y*8, ng = min(8, n_tok - c0);
    for (int i = tid; i < V*32; i += 128) {
        const int v = i >> 5, c = v >> 2, h = v & 3;
        qs[v][i & 31] = c < ng ? ((const float4 *) (Q + (int64_t) (c0 + c)*nbq2 + h*nbq1))[i & 31] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < V) { ws[tid] = (tid >> 2) < ng ? ((const float *) (W + (int64_t) (c0 + (tid >> 2))*nbw1))[tid & 3] : 0.0f; }
    __syncthreads();

    for (int tile = blockIdx.x; tile*KB < n_kv; tile += gridDim.x) {
        for (int p = 0; p < KB/4; p += R) {
            float4 k[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int kv = tile*KB + warp*(KB/4) + p + r;
                k[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kv < n_kv) {
                    const char * b = T + (int64_t) slot[kv]*nbt + (lane >> 3)*18;
                    const float d = __half2float(*(const half *) b);
                    const int off = (lane & 7)*4;
                    const unsigned short * z = (const unsigned short *) (b + 2 + (off & 15));
                    uint32_t u = z[0] | ((uint32_t) z[1] << 16);
                    if (off >= 16) { u >>= 4; }
                    k[r] = make_float4(((float) (u & 15) - 8.0f)*d, ((float) ((u >> 8) & 15) - 8.0f)*d, ((float) ((u >> 16) & 15) - 8.0f)*d, ((float) ((u >> 24) & 15) - 8.0f)*d);
                }
            }
            float x[R][V];
#pragma unroll
            for (int v = 0; v < V; ++v) {
                const float4 q = qs[v][lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float t = 0.0f;
                    ggml_cuda_mad(t, q.x, k[r].x); ggml_cuda_mad(t, q.y, k[r].y); ggml_cuda_mad(t, q.z, k[r].z); ggml_cuda_mad(t, q.w, k[r].w);
                    x[r][v] = t;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                idx_reduce<V>(x[r], lane);
                if ((lane & ((1 << shift) - 1)) == 0) { sums[warp*(KB/4) + p + r][lane >> shift] = x[r][0]; }
            }
        }
        __syncthreads();
        for (int i = tid; i < KB*ng; i += 128) {
            const int key = i % KB, c = i / KB, kv = tile*KB + key;
            if (kv < n_kv) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float sum = sums[key][c*4 + h];
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score += sum*ws[c*4 + h];
                }
                ((float *) (dst + (int64_t) (c0 + c)*nb1))[kv] = score + __half2float(((const half *) (M + (int64_t) (c0 + c)*nbm1))[kv]);
            }
        }
        __syncthreads();
    }
}

static void ggml_cuda_idx_scan(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int v2 = [] {
        const char * s = getenv("GGML_CUDA_IDX_SCAN_V2");
        return s ? atoi(s) : 0;
    }();
    const ggml_tensor * q = dst->src[0], * w = dst->src[2], * m = dst->src[3], * table = dst->src[4], * slot = dst->src[5];
    const int n_kv = dst->src[1]->ne[2], n_tok = q->ne[2], nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int groups = (n_tok + 7)/8, per_sm = n_tok <= 4 ? 4 : 2;
    auto launch = [&](auto v) {
        constexpr int V = decltype(v)::value;
        if (v2 == 1 || v2 == 2) {
            constexpr int KB = 16;
            constexpr int KB8 = 8;
            constexpr int R1 = (V >= 16) ? 1 : 2;
            if (v2 == 2) {
                const int tiles = (n_kv + KB8 - 1)/KB8;
                const dim3 grid(std::min(tiles, std::max(1, (nsm*per_sm + groups - 1)/groups)), groups, 1);
                k_idx_scan_v2<V, KB8, R1><<<grid, 128, 0, ctx.stream()>>>((const char *) q->data, q->nb[1], q->nb[2], (const char *) table->data, table->nb[1], (const int32_t *) slot->data,
                    (const char *) w->data, w->nb[1], (const char *) m->data, m->nb[1], (char *) dst->data, dst->nb[1], n_kv, n_tok);
            } else {
                const int tiles = (n_kv + KB - 1)/KB;
                const dim3 grid(std::min(tiles, std::max(1, (nsm*per_sm + groups - 1)/groups)), groups, 1);
                k_idx_scan_v2<V, KB, R1><<<grid, 128, 0, ctx.stream()>>>((const char *) q->data, q->nb[1], q->nb[2], (const char *) table->data, table->nb[1], (const int32_t *) slot->data,
                    (const char *) w->data, w->nb[1], (const char *) m->data, m->nb[1], (char *) dst->data, dst->nb[1], n_kv, n_tok);
            }
        } else {
            const int tiles = (n_kv + 63)/64;
            const dim3 grid(std::min(tiles, std::max(1, (nsm*per_sm + groups - 1)/groups)), groups, 1);
            k_idx_scan<V><<<grid, 128, 0, ctx.stream()>>>((const char *) q->data, q->nb[1], q->nb[2], (const char *) table->data, table->nb[1], (const int32_t *) slot->data,
                (const char *) w->data, w->nb[1], (const char *) m->data, m->nb[1], (char *) dst->data, dst->nb[1], n_kv, n_tok);
        }
    };
    if      (n_tok == 1) { launch(std::integral_constant<int, 4>()); }
    else if (n_tok == 2) { launch(std::integral_constant<int, 8>()); }
    else if (n_tok <= 4) { launch(std::integral_constant<int, 16>()); }
    else                 { launch(std::integral_constant<int, 32>()); }
    CUDA_CHECK(cudaGetLastError());
}
