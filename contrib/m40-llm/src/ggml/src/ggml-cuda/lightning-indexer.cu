#include "common.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// [TAG_PF250_CAUSAL_COMPACT] I32 [n_batch, 1, 1, 1] causal pool count: pool p visible to token t iff p < nv[t].
static inline bool ggml_cuda_idx_mask_is_compact(const ggml_tensor * m, const int64_t n_batch) {
    return m != nullptr && m->type == GGML_TYPE_I32 &&
           m->ne[0] == n_batch && m->ne[1] == 1 && m->ne[2] == 1 && m->ne[3] == 1 &&
           m->nb[0] == sizeof(int32_t) && ggml_is_contiguous(m);
}

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * __restrict__ M_nv = nullptr
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            const float mv = M_nv ? ((i_kv < __ldg(M_nv + i_batch)) ? 0.0f : -INFINITY)
                                  : __half2float(((const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3))[i_kv]);
            dst_base[i_kv] = dst_shared[tid] + mv;
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * __restrict__ M_nv = nullptr
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = M_nv ? nullptr : (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    const int nv_t = M_nv ? __ldg(M_nv + i_batch) : 0;
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            const float mv = M_nv ? ((i_kv < nv_t) ? 0.0f : -INFINITY) : __half2float(m_base[i_kv]);
            dst_base[i_kv] = score[j] + mv;
        }
    }
}

// pf250: GGML_CUDA_IDX_TILE_OPT
// Opt-in FP32 chunked tile kernel for (n_embd=128, n_head=4) on pre-MMA GPUs (sm_52).
// Eliminates per-token half2->float2 F2F conversions, stages K once per TOKENS (16 or 32)
// in C_CHUNK=32 (one block_q4_0 per chunk), uses float4 LDS.128 outer products, L2-swizzles
// G_T token tiles per kv_block so both Q (~1.05 MB) and K stay L2-resident, and streams M/dst.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int G_T, int MIN_BLOCKS,
          int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
__launch_bounds__(WARPS_PER_BLOCK * 32, MIN_BLOCKS)
static __global__ void lightning_indexer_kernel_tile_opt(
        const float * __restrict__ Q, const char * __restrict__ K,
        const float * __restrict__ W, const half * __restrict__ M,
        float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool f16k,
        const int32_t * __restrict__ M_nv = nullptr
    ) {
    GGML_UNUSED(nb2);
    GGML_UNUSED(nbk1);
    GGML_UNUSED(nbw2);
    GGML_UNUSED(nbm2);

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    constexpr int KEY_LANES         = 32;
    constexpr int TOKEN_WARPS       = THREADS_PER_BLOCK / KEY_LANES;
    constexpr int KJ                = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int TK                = TOKENS_PER_BLOCK / TOKEN_WARPS;
    constexpr int C_CHUNK           = 32;
    constexpr int C4                = C_CHUNK / 4;

    static_assert(N_EMBD % C_CHUNK == 0, "N_EMBD must be divisible by C_CHUNK");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "K_VECS_PER_BLOCK must be divisible by KEY_LANES");
    static_assert(TOKENS_PER_BLOCK % TOKEN_WARPS == 0, "TOKENS_PER_BLOCK must be divisible by TOKEN_WARPS");

    const int num_tb       = (int) ((n_batch + TOKENS_PER_BLOCK - 1) / TOKENS_PER_BLOCK);
    const int num_t_groups = (num_tb + G_T - 1) / G_T;
    const int i_stream     = blockIdx.z / num_t_groups;
    const int t_group      = blockIdx.z % num_t_groups;
    const int i_tb         = t_group * G_T + blockIdx.x;
    if (i_tb >= num_tb || i_stream >= n_stream) {
        return;
    }

    const int tid         = threadIdx.y * 32 + threadIdx.x;
    const int kl          = tid & 31;
    const int tl          = tid >> 5;
    const int start_batch = i_tb * TOKENS_PER_BLOCK;
    const int start_kv    = blockIdx.y * K_VECS_PER_BLOCK;
    const int n_batch_i   = (int) n_batch;
    const int n_kv_i      = (int) n_kv;
    const int valid_k     = max(0, min(K_VECS_PER_BLOCK, n_kv_i - start_kv));
    const int valid_t     = max(0, min(TOKENS_PER_BLOCK, n_batch_i - start_batch));

    const char * Q_s = (const char *) Q + (int64_t) i_stream * nbq3 + (int64_t) start_batch * nbq2;
    const char * K_s = K + (int64_t) i_stream * nbk3 + (int64_t) start_kv * nbk2;

    // +1 float4 column padding avoids write bank conflicts across c4 lanes
    __shared__ float4 k_shared[C4][K_VECS_PER_BLOCK + 1];
    __shared__ float4 q_shared[C4][N_HEAD][TOKENS_PER_BLOCK];
    __shared__ float  w_shared[N_HEAD][TOKENS_PER_BLOCK];

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int t = tid % TOKENS_PER_BLOCK;
        w_shared[h][t] = (t < valid_t) ?
            ((const float *) ((const char *) W + (int64_t) (start_batch + t)*nbw1 + (int64_t) i_stream*nbw3))[h] : 0.0f;
    }

    float qk[N_HEAD][TK][KJ] = { { { 0.0f } } };

    for (int c0 = 0; c0 < N_EMBD; c0 += C_CHUNK) {
        if (c0 > 0) {
            __syncthreads();
        }

#pragma unroll
        for (int i = tid; i < K_VECS_PER_BLOCK * C4; i += THREADS_PER_BLOCK) {
            const int r  = i / C4;
            const int c4 = i % C4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < valid_k) {
                const char * k_row = K_s + (int64_t) r * nbk2;
                if constexpr (TYPE_K == GGML_TYPE_F16) {
                    const half2 lo = ((const half2 *) k_row)[c0/2 + 2*c4 + 0];
                    const half2 hi = ((const half2 *) k_row)[c0/2 + 2*c4 + 1];
                    const float2 flo = __half22float2(lo);
                    const float2 fhi = __half22float2(hi);
                    v = make_float4(flo.x, flo.y, fhi.x, fhi.y);
                } else if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c0/4 + c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c0 + c4*4);
                }
            }
            // pf250: GGML_CUDA_IDX_TILE_OPT_F16K
            if (f16k && TYPE_K != GGML_TYPE_F16) {
                const half2 hlo = make_half2(v.x, v.y);
                const half2 hhi = make_half2(v.z, v.w);
                const float2 flo = __half22float2(hlo);
                const float2 fhi = __half22float2(hhi);
                v = make_float4(flo.x, flo.y, fhi.x, fhi.y);
            }
            k_shared[c4][r] = v;
        }

#pragma unroll
        for (int i = tid; i < N_HEAD * TOKENS_PER_BLOCK * C4; i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * C4);
            const int t  = (i / C4) % TOKENS_PER_BLOCK;
            const int c4 = i % C4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < valid_t) {
                v = *(const float4 *) (Q_s + (int64_t) h*nbq1 + (int64_t) t*nbq2 +
                                       (size_t) (c0 + c4*4)*sizeof(float));
            }
            q_shared[c4][h][t] = v;
        }

        __syncthreads();

#pragma unroll 1
        for (int c4 = 0; c4 < C4; ++c4) {
            float4 kv[KJ];
#pragma unroll
            for (int j = 0; j < KJ; ++j) {
                kv[j] = k_shared[c4][kl + j*KEY_LANES];
            }
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                for (int t = 0; t < TK; ++t) {
                    const float4 qv = q_shared[c4][h][tl*TK + t];
#pragma unroll
                    for (int j = 0; j < KJ; ++j) {
                        qk[h][t][j] = fmaf(kv[j].x, qv.x, qk[h][t][j]);
                        qk[h][t][j] = fmaf(kv[j].y, qv.y, qk[h][t][j]);
                        qk[h][t][j] = fmaf(kv[j].z, qv.z, qk[h][t][j]);
                        qk[h][t][j] = fmaf(kv[j].w, qv.w, qk[h][t][j]);
                    }
                }
            }
        }
    }

    float score[TK][KJ] = { { 0.0f } };
#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int t = 0; t < TK; ++t) {
#pragma unroll
            for (int j = 0; j < KJ; ++j) {
                score[t][j] += fmaxf(qk[h][t][j], 0.0f) * w_shared[h][tl*TK + t];
            }
        }
    }

    const int i_stream_m = (int) (i_stream % nem3);
#pragma unroll
    for (int t = 0; t < TK; ++t) {
        const int tl_t = tl*TK + t;
        if (tl_t < valid_t) {
            const int i_batch = start_batch + tl_t;
            const uint16_t * m_base = M_nv ? nullptr : (const uint16_t *) ((const char *) M + (int64_t) i_batch*nbm1 + (int64_t) i_stream_m*nbm3);
            const int nv_t = M_nv ? __ldg(M_nv + i_batch) : 0;
            float * dst_base = (float *) ((char *) dst + (int64_t) i_batch*nb1 + (int64_t) i_stream*nb3);
#pragma unroll
            for (int j = 0; j < KJ; ++j) {
                const int k_off = kl + j*KEY_LANES;
                if (k_off < valid_k) {
                    const int i_kv = start_kv + k_off;
                    const float mv = M_nv ? ((i_kv < nv_t) ? 0.0f : -INFINITY)
                                          : __half2float(__ushort_as_half(__ldcs(m_base + i_kv)));
                    __stcs(dst_base + i_kv, score[t][j] + mv);
                }
            }
        }
    }
}

static int ggml_cuda_idx_tile_opt_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_IDX_TILE_OPT");
        return s ? atoi(s) : 0;
    }();
    return m;
}

static bool ggml_cuda_idx_tile_opt_f16k() {
    static const bool m = [] {
        const char * s = getenv("GGML_CUDA_IDX_TILE_OPT_F16K");
        return s && atoi(s) != 0;
    }();
    return m;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#define LIGHTNING_INDEXER_CASE_OPT(tok, kvb, gt, minblk, K, type_K)                                  \
    if (K->type == (type_K)) {                                                                       \
        lightning_indexer_kernel_tile_opt<8, kvb, tok, gt, minblk, 128, 4, type_K>                   \
            <<<grid, block, 0, ctx.stream()>>>(                                                      \
            q_d, k_d, w_d, m_d, dst_d,                                                               \
            n_stream, n_batch, n_kv,                                                                 \
            nb1, nb2, nb3,                                                                           \
            nbq1, nbq2, nbq3,                                                                        \
            nbk1, nbk2, nbk3,                                                                        \
            nbw1, nbw2, nbw3,                                                                        \
            nbm1, nbm2, nbm3,                                                                        \
            nem3,                                                                                    \
            idx_tile_opt_f16k,                                                                       \
            m_nv_d                                                                                   \
        );                                                                                           \
    } else

#define LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel, n_embd, n_head, K, type_K)       \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3,                                                                           \
            m_nv_d                                                                          \
        );                                                                                  \
    } else

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

#include "idx_scan.cuh"

static void ggml_cuda_lightning_indexer_copy(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_idx_direct_gather(dst) == nullptr) {
        ggml_cuda_lightning_indexer_copy(ctx, dst);
        return;
    }
    static const int check = getenv("GGML_CUDA_IDX_CHECK") ? atoi(getenv("GGML_CUDA_IDX_CHECK")) : 0; // test only, needs CUDA graphs off: old and new scan on the same inputs
    static int checked = 0;
    if (checked < check) {
        auto fetch = [&](std::vector<char> & v) {
            v.resize(ggml_nbytes(dst));
            CUDA_CHECK(cudaMemcpyAsync(v.data(), dst->data, v.size(), cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        };
        std::vector<char> a, b;
        ggml_cuda_lightning_indexer_copy(ctx, dst); fetch(a);
        ggml_cuda_idx_scan(ctx, dst);               fetch(b);
        size_t diff = 0; double worst = 0; const size_t n = a.size()/4;
        for (size_t i = 0; i < n; ++i) {
            float x, y; memcpy(&x, &a[4*i], 4); memcpy(&y, &b[4*i], 4);
            if (memcmp(&x, &y, 4) != 0) { ++diff; if (std::isfinite(x) && std::isfinite(y)) { worst = std::max(worst, (double) fabsf(x - y)); } else { worst = 1e30; } }
        }
        fprintf(stderr, "IDXCHECK %d %s tokens %d keys %d scores %zu different %zu worst %.3e\n", checked++, dst->name, (int) dst->ne[1], (int) dst->ne[0], n, diff, worst);
        return;
    }
    ggml_cuda_idx_scan(ctx, dst);
}

static void ggml_cuda_lightning_indexer_copy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    const bool m_compact = ggml_cuda_idx_mask_is_compact(m, q->ne[2]);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || (q->ne[0] == 128 && q->ne[1] == 4 && m_compact));

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half    *   m_d  = m_compact ? nullptr : (const half *) m->data;
    const int32_t * m_nv_d = m_compact ? (const int32_t *) m->data : nullptr;
    float         *  dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int idx_tile_opt = ggml_cuda_idx_tile_opt_mode();
        const bool idx_tile_opt_f16k = ggml_cuda_idx_tile_opt_f16k();
        if (idx_tile_opt > 0 && n_batch >= 16) {
            constexpr int K_VECS_PER_BLOCK = 64;
            const int num_kv_blocks = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;
            const bool use_t32 = (idx_tile_opt == 2 && n_batch >= 32);
            const int tok = use_t32 ? 32 : 16;
            const int gt  = use_t32 ? 16 : 32; // gt * tok = 512 tokens -> ~1.05 MB Q in L2
            const int num_tb = (n_batch + tok - 1) / tok;
            const int num_tg = (num_tb + gt - 1) / gt;
            if (num_kv_blocks <= 65535 && (int64_t) num_tg * n_stream <= 65535) {
                dim3 block(32, 8);
                dim3 grid(gt, num_kv_blocks, num_tg * n_stream);
                if (use_t32) {
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_F16)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_Q4_0)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_Q4_1)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_Q5_0)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_Q5_1)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_Q8_0)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_BF16)
                    LIGHTNING_INDEXER_CASE_OPT(32, 64, 16, 3, k, GGML_TYPE_F32)
                    GGML_ABORT("fatal error");
                } else {
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_F16)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_Q4_0)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_Q4_1)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_Q5_0)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_Q5_1)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_Q8_0)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_BF16)
                    LIGHTNING_INDEXER_CASE_OPT(16, 64, 32, 4, k, GGML_TYPE_F32)
                    GGML_ABORT("fatal error");
                }
                return;
            }
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE_M(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

// pf250: GGML_CUDA_IDX_FUSED_TOPK
// Fused lightning_indexer (Q4_0, dim=128, heads=4) + online exact top-512 + qsa_list output.
// Eliminates all DRAM reads and writes to the [n_pool, n_tokens] score tensor (~15.7 GB/ub vs Phase-1).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ uint32_t idx_f2ord(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

template <int NT>
static __device__ __forceinline__ void idx_sel_desc256(
        const uint32_t * hist, uint32_t target, uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need, uint32_t & s_c) {
    constexpr int NWARPS = NT / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t tsum = hist[tid];
    uint32_t ab = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_down_sync(0xFFFFFFFFu, ab, o);
        if (lane + o < 32) { ab += x; }
    }
    if (lane == 0) { s_warp[warp] = ab; }
    ab -= tsum;
    __syncthreads();
    for (int w = warp + 1; w < NWARPS; ++w) { ab += s_warp[w]; }
    if (ab < target && ab + tsum >= target) {
        s_b = (uint32_t) tid;
        s_need = target - ab;
        s_c = tsum;
    }
    __syncthreads();
}

template <int NT>
static __device__ __forceinline__ void idx_sel_asc256(
        const uint32_t * hist, uint32_t target, uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t tsum = hist[tid];
    uint32_t pref = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, pref, o);
        if (lane >= o) { pref += x; }
    }
    if (lane == 31) { s_warp[warp] = pref; }
    uint32_t below = pref - tsum;
    __syncthreads();
    for (int w = 0; w < warp; ++w) { below += s_warp[w]; }
    if (below < target && below + tsum >= target) {
        s_b = (uint32_t) tid;
        s_need = target - below;
    }
    __syncthreads();
}

// Reduce buf[0..cnt-1] to exact top-512 (lowest column wins ties) using all 256 threads.
// Reuses caller's scratch smem (tmp_key[512], tmp_col[512], s_small[256], s_warp[8]).
// Returns new threshold ordered key (everything strictly > thresh beats incumbent on later tiles).
// pf250: FUSED_TOPK_V2
static __device__ __forceinline__ uint32_t idx_flush_top512(
        uint32_t * buf_key, int32_t * buf_col, uint32_t cnt, int n_kv,
        uint32_t * tmp_key, int32_t * tmp_col, uint32_t * s_small, uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need, uint32_t & s_c, uint32_t & s_opos,
        bool is_final = false) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0u, mask = 0u, rem_need = 512u, last_c = cnt;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_small[tid] = 0u;
        __syncthreads();
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            const uint32_t key = buf_key[i];
            if ((key & mask) == prefix) {
                atomicAdd(&s_small[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        idx_sel_desc256<256>(s_small, rem_need, s_warp, s_b, s_need, s_c);
        prefix  |= s_b << shift;
        mask    |= 0xFFu << shift;
        rem_need = s_need;
        last_c   = s_c;
        __syncthreads();
        if (is_final && rem_need == last_c) {
            break;
        }
    }
    const uint32_t thresh = prefix;
    if (tid == 0) { s_opos = 0u; }
    __syncthreads();

    if (last_c == rem_need) {
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            const uint32_t k = buf_key[i];
            if (k >= thresh) {
                const uint32_t p = atomicAdd(&s_opos, 1u);
                tmp_key[p] = k;
                tmp_col[p] = buf_col[i];
            }
        }
    } else {
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            const uint32_t k = buf_key[i];
            if (k > thresh) {
                const uint32_t p = atomicAdd(&s_opos, 1u);
                tmp_key[p] = k;
                tmp_col[p] = buf_col[i];
            }
        }
        __syncthreads();
        uint32_t col_prefix = 0u, col_mask = 0u, col_need = rem_need;
        const int start_cs = (n_kv <= 65536) ? 8 : 24;
        for (int cs = start_cs; cs >= 0; cs -= 8) {
            s_small[tid] = 0u;
            __syncthreads();
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                if (buf_key[i] == thresh) {
                    const uint32_t c = (uint32_t) buf_col[i];
                    if ((c & col_mask) == col_prefix) {
                        atomicAdd(&s_small[(c >> cs) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            idx_sel_asc256<256>(s_small, col_need, s_warp, s_b, s_need);
            col_prefix |= s_b << cs;
            col_mask   |= 0xFFu << cs;
            col_need    = s_need;
            __syncthreads();
        }
        const uint32_t col_thresh = col_prefix;
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            if (buf_key[i] == thresh && (uint32_t) buf_col[i] <= col_thresh) {
                const uint32_t p = atomicAdd(&s_opos, 1u);
                tmp_key[p] = thresh;
                tmp_col[p] = buf_col[i];
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < 512; i += 256) {
        buf_key[i] = tmp_key[i];
        buf_col[i] = tmp_col[i];
    }
    __syncthreads();
    return thresh;
}

// pf250: FUSED_TOPK_ELIG_FIX
template <int TOK, int K_VECS, int BUF_CAP, ggml_type TYPE_K, bool DIRECT_SLOT>
__launch_bounds__(256, 3)
static __global__ void lightning_indexer_fused_topk_q4_0_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, bool f16k, bool m_compact = false) {
    constexpr int THREADS   = 256;
    constexpr int KEY_LANES = 32;
    constexpr int N_HEAD    = 4;
    constexpr int N_EMBD    = 128;
    constexpr int C_CHUNK   = 32;
    constexpr int C4        = C_CHUNK / 4;
    constexpr int KJ        = K_VECS / KEY_LANES; // 2
    constexpr int TK        = TOK / 8;            // 2
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - K_VECS);

    const int tid  = threadIdx.x;
    const int kl   = tid & 31;
    const int tl   = tid >> 5;
    const int start_batch = blockIdx.x * TOK;
    const int valid_t     = max(0, min(TOK, n_batch - start_batch));

    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        float4 k_shared[C4][K_VECS + 1]; // 8320 B
        struct {
            uint32_t tmp_key[512];       // 2048 B
            int32_t  tmp_col[512];       // 2048 B
            uint32_t s_small[256];       // 1024 B
        } fl;
    } sm;
    __shared__ float4   q_shared[C4][N_HEAD][TOK]; // 8192 B
    __shared__ float    w_shared[N_HEAD][TOK];     //  256 B
    __shared__ uint32_t s_thresh[TOK];
    __shared__ uint32_t s_cnt[TOK];
    __shared__ uint8_t  s_full[TOK];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * TOK) {
        const int h = tid / TOK;
        const int t = tid % TOK;
        w_shared[h][t] = (t < valid_t) ?
            ((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1))[h] : 0.0f;
    }
    if (tid < TOK) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
    }
    __syncthreads();

    const char * Q_s = (const char *) Q + (int64_t) start_batch * nbq2;
    const uint32_t lane_lt = (1u << kl) - 1u;

    for (int start_kv = 0; start_kv < n_kv; start_kv += K_VECS) {
        const int valid_k = min(K_VECS, n_kv - start_kv);
        const char * K_s  = K + (int64_t) start_kv * nbk2;

        float qk[N_HEAD][TK][KJ] = { { { 0.0f } } };
        for (int c0 = 0; c0 < N_EMBD; c0 += C_CHUNK) {
            if (c0 > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int i = tid; i < K_VECS * C4; i += THREADS) {
                const int r  = i / C4;
                const int c4 = i % C4;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < valid_k) {
                    const char * k_row = DIRECT_SLOT
                        ? (K + (int64_t) slot[start_kv + r] * nbk2)
                        : (K_s + (int64_t) r * nbk2);
                    if constexpr (TYPE_K == GGML_TYPE_F32) {
                        v = ((const float4 *) k_row)[c0 / 4 + c4];
                    } else {
                        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                        dequantize_k(k_row, &v, c0 + c4 * 4);
                    }
                    if (f16k) {
                        const half2 hlo = make_half2(v.x, v.y);
                        const half2 hhi = make_half2(v.z, v.w);
                        const float2 flo = __half22float2(hlo);
                        const float2 fhi = __half22float2(hhi);
                        v = make_float4(flo.x, flo.y, fhi.x, fhi.y);
                    }
                }
                sm.k_shared[c4][r] = v;
            }
#pragma unroll
            for (int i = tid; i < N_HEAD * TOK * C4; i += THREADS) {
                const int h  = i / (TOK * C4);
                const int t  = (i / C4) % TOK;
                const int c4 = i % C4;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < valid_t) {
                    v = *(const float4 *) (Q_s + (int64_t) h * nbq1 + (int64_t) t * nbq2 +
                                           (size_t) (c0 + c4 * 4) * sizeof(float));
                }
                q_shared[c4][h][t] = v;
            }
            __syncthreads();

#pragma unroll 1
            for (int c4 = 0; c4 < C4; ++c4) {
                float4 kv[KJ];
#pragma unroll
                for (int j = 0; j < KJ; ++j) {
                    kv[j] = sm.k_shared[c4][kl + j * KEY_LANES];
                }
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                    for (int t = 0; t < TK; ++t) {
                        const float4 qv = q_shared[c4][h][tl * TK + t];
#pragma unroll
                        for (int j = 0; j < KJ; ++j) {
                            qk[h][t][j] = fmaf(kv[j].x, qv.x, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].y, qv.y, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].z, qv.z, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].w, qv.w, qk[h][t][j]);
                        }
                    }
                }
            }
        }

        // Compute score and filter online via warp-aggregated ballot into per-token buffer
#pragma unroll
        for (int t = 0; t < TK; ++t) {
            const int tl_t = tl * TK + t;
            const bool t_ok = tl_t < valid_t;
            const int i_batch = start_batch + tl_t;
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!m_compact && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_batch * nbm1) : nullptr;
            const int nv_t = (m_compact && t_ok) ? __ldg((const int32_t *) M + i_batch) : 0;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_batch * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_batch * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < KJ; ++j) {
                const int k_off = kl + j * KEY_LANES;
                bool accept = false;
                uint32_t key = 0u;
                int col = start_kv + k_off;
                if (t_ok && k_off < valid_k) {
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < N_HEAD; ++h) {
                        sc += fmaxf(qk[h][t][j], 0.0f) * w_shared[h][tl_t];
                    }
                    const float mv = m_compact ? ((col < nv_t) ? 0.0f : -INFINITY)
                                               : __half2float(__ushort_as_half(__ldcs(m_base + col)));
                    key = idx_f2ord(sc + mv);
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (kl == 0) {
                        base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma));
                    }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = col;
                    }
                }
            }
        }
        __syncthreads();

        // Flush any token whose buffer could overflow on the next K_VECS tile (reuses sm.fl)
        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                    s_b, s_need, s_c, s_opos);
                if (tid == 0) {
                    s_thresh[t] = new_th;
                    s_cnt[t]    = 512u;
                    s_full[t]   = 1u;
                }
                __syncthreads();
            }
        }
    }

    // Finalize top-512 + write top_k, rows, and mask directly (exact qsa_list.cuh:11 semantics)
    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        const uint32_t cnt = s_cnt[t];
        if (cnt > 512u) {
            idx_flush_top512(bk, bc, cnt, n_kv,
                             sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                             s_b, s_need, s_c, s_opos);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += THREADS) {
            tk[i] = bc[i];
        }
        for (int e = tid; e < n_rows; e += THREADS) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                const int p = bc[idx_top];
                if (bk[idx_top] > live_thresh) {
                    cell = pool_idxs[(int64_t) p * kpool + (e % kpool)];
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = ti[e - 512 * kpool];
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            ro[e] = live ? cell : -1;
            mo[e] = live ? 0u : 0xFC00u;
        }
        __syncthreads();
    }
}

// Wave-2 direct_q4_0 fused lightning_indexer + online top-512 + qsa_list kernel:
// - Single-load Q4_0 unpack (4 threads/row for K_VECS=64: 1 half d + 1 uint32 qs -> lo & hi float4;
//   8 threads/row for K_VECS=32: 1 half d via __shfl_sync + 1 uint32 qs -> 1 float4).
// - Cached slot pointer per thread across all 4 Q4_0 blocks (c0 = 0,32,64,96).
// - __ldg on Q / table / slot / pool_idxs / tail_idxs; __ldcs on M; __stcs on outputs.
// - Final-flush early exit when rem_need == last_c (discards thresh, exact 512 set).
// - Optional Q_FULL=true keeps all 128 dims of Q in smem across the entire KV loop.
template <int TOK, int K_VECS, int BUF_CAP, bool Q_FULL, bool M_COMPACT = false>
__launch_bounds__(256, Q_FULL ? 2 : 3)
static __global__ void lightning_indexer_fused_topk_q4_0_v2_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, bool f16k) {
    static_assert(K_VECS == 32 || K_VECS == 64, "K_VECS must be 32 or 64");
    static_assert(TOK == 16 || TOK == 32, "TOK must be 16 or 32");
    constexpr int THREADS   = 256;
    constexpr int KEY_LANES = 32;
    constexpr int N_HEAD    = 4;
    constexpr int N_EMBD    = 128;
    constexpr int C_CHUNK   = 32;
    constexpr int C4        = C_CHUNK / 4; // 8
    constexpr int Q_C4      = Q_FULL ? (N_EMBD / 4) : C4;
    constexpr int KJ        = K_VECS / KEY_LANES; // 1 or 2
    constexpr int TK        = TOK / 8;            // 2 or 4
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - K_VECS);

    const int tid  = threadIdx.x;
    const int kl   = tid & 31;
    const int tl   = tid >> 5;
    const int start_batch = blockIdx.x * TOK;
    const int valid_t     = max(0, min(TOK, n_batch - start_batch));

    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        float4 k_shared[C4][K_VECS + 1];
        struct {
            uint32_t tmp_key[512];
            int32_t  tmp_col[512];
            uint32_t s_small[256];
        } fl;
    } sm;
    __shared__ float4   q_shared[Q_C4][N_HEAD][TOK];
    __shared__ float    w_shared[N_HEAD][TOK];
    __shared__ uint32_t s_thresh[TOK];
    __shared__ uint32_t s_cnt[TOK];
    __shared__ uint8_t  s_full[TOK];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * TOK) {
        const int h = tid / TOK;
        const int t = tid % TOK;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < TOK) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
    }

    const char * Q_s = (const char *) Q + (int64_t) start_batch * nbq2;
    if constexpr (Q_FULL) {
#pragma unroll
        for (int i = tid; i < N_HEAD * TOK * Q_C4; i += THREADS) {
            const int h  = i / (TOK * Q_C4);
            const int t  = (i / Q_C4) % TOK;
            const int cq = i % Q_C4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < valid_t) {
                v = __ldg((const float4 *) (Q_s + (int64_t) h * nbq1 + (int64_t) t * nbq2 +
                                            (size_t) cq * 16));
            }
            q_shared[cq][h][t] = v;
        }
    }
    __syncthreads();

    const uint32_t lane_lt = (1u << kl) - 1u;
    constexpr int R_SHIFT = (K_VECS == 64) ? 2 : 3;
    constexpr int G_MASK  = (K_VECS == 64) ? 3 : 7;
    const int r_k = tid >> R_SHIFT;
    const int g_k = tid & G_MASK;

    for (int start_kv = 0; start_kv < n_kv; start_kv += K_VECS) {
        const int valid_k = min(K_VECS, n_kv - start_kv);
        const char * my_k_row = (r_k < valid_k) ?
            (K + (int64_t) __ldg(slot + start_kv + r_k) * nbk2) : nullptr;

        float qk[N_HEAD][TK][KJ] = { { { 0.0f } } };
        for (int c0 = 0; c0 < N_EMBD; c0 += C_CHUNK) {
            if (c0 > 0) {
                __syncthreads();
            }
            const int ib = c0 >> 5;
            if constexpr (K_VECS == 64) {
                float d = 0.0f;
                if (my_k_row != nullptr && g_k == 0) {
                    const uint16_t dh = __ldg((const uint16_t *) (my_k_row + ib * 18));
                    d = __half2float(__ushort_as_half(dh));
                }
                d = __shfl_sync(0xFFFFFFFFu, d, tid & ~3);
                if (my_k_row != nullptr) {
                    const uint16_t * z = (const uint16_t *) (my_k_row + ib * 18 + 2 + g_k * 4);
                    const uint32_t u = (uint32_t) __ldg(z) | ((uint32_t) __ldg(z + 1) << 16);
                    const int ql = __vsub4(u & 0x0F0F0F0Fu, 0x08080808u);
                    const int qh = __vsub4((u >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                    const int8_t * q8l = (const int8_t *) &ql;
                    const int8_t * q8h = (const int8_t *) &qh;
                    float4 vlo = make_float4(d * q8l[0], d * q8l[1], d * q8l[2], d * q8l[3]);
                    float4 vhi = make_float4(d * q8h[0], d * q8h[1], d * q8h[2], d * q8h[3]);
                    if (f16k) {
                        const float2 fl0 = __half22float2(make_half2(vlo.x, vlo.y));
                        const float2 fl1 = __half22float2(make_half2(vlo.z, vlo.w));
                        const float2 fh0 = __half22float2(make_half2(vhi.x, vhi.y));
                        const float2 fh1 = __half22float2(make_half2(vhi.z, vhi.w));
                        vlo = make_float4(fl0.x, fl0.y, fl1.x, fl1.y);
                        vhi = make_float4(fh0.x, fh0.y, fh1.x, fh1.y);
                    }
                    sm.k_shared[g_k][r_k]     = vlo;
                    sm.k_shared[g_k + 4][r_k] = vhi;
                } else {
                    sm.k_shared[g_k][r_k]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    sm.k_shared[g_k + 4][r_k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                float d = 0.0f;
                if (my_k_row != nullptr && g_k == 0) {
                    const uint16_t dh = __ldg((const uint16_t *) (my_k_row + ib * 18));
                    d = __half2float(__ushort_as_half(dh));
                }
                d = __shfl_sync(0xFFFFFFFFu, d, tid & ~7);
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (my_k_row != nullptr) {
                    const int iqs = (g_k & 3) * 4;
                    const int sh  = (g_k >> 2) * 4;
                    const uint16_t * z = (const uint16_t *) (my_k_row + ib * 18 + 2 + iqs);
                    const uint32_t u = (uint32_t) __ldg(z) | ((uint32_t) __ldg(z + 1) << 16);
                    const int q = __vsub4((u >> sh) & 0x0F0F0F0Fu, 0x08080808u);
                    const int8_t * q8 = (const int8_t *) &q;
                    v = make_float4(d * q8[0], d * q8[1], d * q8[2], d * q8[3]);
                    if (f16k) {
                        const float2 f0 = __half22float2(make_half2(v.x, v.y));
                        const float2 f1 = __half22float2(make_half2(v.z, v.w));
                        v = make_float4(f0.x, f0.y, f1.x, f1.y);
                    }
                }
                sm.k_shared[g_k][r_k] = v;
            }
            if constexpr (!Q_FULL) {
#pragma unroll 1
                for (int i = tid; i < N_HEAD * TOK * C4; i += THREADS) {
                    const int h  = i / (TOK * C4);
                    const int t  = (i / C4) % TOK;
                    const int c4 = i % C4;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (t < valid_t) {
                        v = __ldg((const float4 *) (Q_s + (int64_t) h * nbq1 + (int64_t) t * nbq2 +
                                                    (size_t) (c0 + c4 * 4) * sizeof(float)));
                    }
                    q_shared[c4][h][t] = v;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int c4 = 0; c4 < C4; ++c4) {
                float4 kv[KJ];
#pragma unroll
                for (int j = 0; j < KJ; ++j) {
                    kv[j] = sm.k_shared[c4][kl + j * KEY_LANES];
                }
                const int qc4 = Q_FULL ? ((c0 >> 2) + c4) : c4;
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                    for (int t = 0; t < TK; ++t) {
                        const float4 qv = q_shared[qc4][h][tl * TK + t];
#pragma unroll
                        for (int j = 0; j < KJ; ++j) {
                            qk[h][t][j] = fmaf(kv[j].x, qv.x, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].y, qv.y, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].z, qv.z, qk[h][t][j]);
                            qk[h][t][j] = fmaf(kv[j].w, qv.w, qk[h][t][j]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < TK; ++t) {
            const int tl_t = tl * TK + t;
            const bool t_ok = tl_t < valid_t;
            const int i_batch = start_batch + tl_t;
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_batch * nbm1) : nullptr;
            const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_batch) : 0;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_batch * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_batch * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < KJ; ++j) {
                const int k_off = kl + j * KEY_LANES;
                bool accept = false;
                uint32_t key = 0u;
                const int col = start_kv + k_off;
                if (t_ok && k_off < valid_k) {
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < N_HEAD; ++h) {
                        sc += fmaxf(qk[h][t][j], 0.0f) * w_shared[h][tl_t];
                    }
                    if constexpr (M_COMPACT) {
                        key = idx_f2ord((col < nv_t) ? sc : -INFINITY);
                    } else {
                        const uint16_t mh = __ldcs(m_base + col);
                        key = idx_f2ord(sc + __half2float(__ushort_as_half(mh)));
                    }
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (kl == 0) {
                        base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma));
                    }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = col;
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) {
                    s_thresh[t] = new_th;
                    s_cnt[t]    = 512u;
                    s_full[t]   = 1u;
                }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        const uint32_t cnt = s_cnt[t];
        if (cnt > 512u) {
            idx_flush_top512(bk, bc, cnt, n_kv,
                             sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                             s_b, s_need, s_c, s_opos, true);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += THREADS) {
            __stcs(tk + i, bc[i]);
        }
        for (int e = tid; e < n_rows; e += THREADS) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                const int p = bc[idx_top];
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) p * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
        __syncthreads();
    }
}

// pf250: FTK_V3_QREG
// MODE=5: TOK=16 (2 tok/warp), lane = dim_chunk (0..31), Q strictly in 32 regs, K_VECS=32 full 128 dims in smem
// (1 barrier / 32 keys), butterfly __shfl_xor_sync reduction, batched s_sc for coalesced M/__ballot_sync.
template <int K_SUB, int MIN_BLK, int BUF_CAP, bool M_COMPACT = false>
__launch_bounds__(256, MIN_BLK)
static __global__ void lightning_indexer_fused_topk_v3_dimlane_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, bool f16k) {
    static_assert(K_SUB == 2 || K_SUB == 4, "K_SUB must be 2 or 4");
    constexpr int TOK = 16, TK = 2, N_HEAD = 4, K_VECS = 32;
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - K_VECS);

    const int tid = threadIdx.x, kl = tid & 31, tl = tid >> 5;
    const int start_batch = blockIdx.x * TOK;
    const int valid_t = max(0, min(TOK, n_batch - start_batch));
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        struct {
            float4 k_shared[K_VECS][32]; // 16384 B: full 128 dims of 32 keys
            float  s_sc[TOK][K_VECS];    //  2048 B: batched scores for coalesced M/ballot
        } d;
        struct {
            uint32_t tmp_key[512];
            int32_t  tmp_col[512];
            uint32_t s_small[256];
        } fl;
    } sm;
    __shared__ float    w_shared[N_HEAD][TOK];
    __shared__ uint32_t s_thresh[TOK];
    __shared__ uint32_t s_cnt[TOK];
    __shared__ uint8_t  s_full[TOK];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * TOK) {
        const int h = tid / TOK, t = tid % TOK;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < TOK) { s_thresh[tid] = 0u; s_cnt[tid] = 0u; s_full[tid] = 0u; }

    // Q strictly register-resident across entire KV loop (32 regs/thread)
    const char * Q_s = (const char *) Q + (int64_t) start_batch * nbq2;
    float4 q_reg[TK][N_HEAD];
#pragma unroll
    for (int t = 0; t < TK; ++t) {
        const int tl_t = tl * TK + t;
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
            q_reg[t][h] = (tl_t < valid_t) ?
                __ldg((const float4 *) (Q_s + (int64_t) h * nbq1 + (int64_t) tl_t * nbq2 + (size_t) kl * 16)) :
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    const int r_k = tid >> 3, ib_pair = (tid >> 2) & 1, g_k = tid & 3;
    const uint32_t lane_lt = (1u << kl) - 1u;

    for (int start_kv = 0; start_kv < n_kv; start_kv += K_VECS) {
        const int valid_k = min(K_VECS, n_kv - start_kv);
        const char * kr = (r_k < valid_k) ? (K + (int64_t) __ldg(slot + start_kv + r_k) * nbk2) : nullptr;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int ib = ib_pair * 2 + bi;
            float d = 0.0f;
            if (kr != nullptr && g_k == 0) {
                d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (kr + ib * 18))));
            }
            d = __shfl_sync(0xFFFFFFFFu, d, tid & ~3);
            if (kr != nullptr) {
                const uint16_t * z = (const uint16_t *) (kr + ib * 18 + 2 + g_k * 4);
                const uint32_t u = (uint32_t) __ldg(z) | ((uint32_t) __ldg(z + 1) << 16);
                const int ql = __vsub4(u & 0x0F0F0F0Fu, 0x08080808u);
                const int qh = __vsub4((u >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                const int8_t * q8l = (const int8_t *) &ql;
                const int8_t * q8h = (const int8_t *) &qh;
                float4 vlo = make_float4(d * q8l[0], d * q8l[1], d * q8l[2], d * q8l[3]);
                float4 vhi = make_float4(d * q8h[0], d * q8h[1], d * q8h[2], d * q8h[3]);
                if (f16k) {
                    const float2 fl0 = __half22float2(make_half2(vlo.x, vlo.y));
                    const float2 fl1 = __half22float2(make_half2(vlo.z, vlo.w));
                    const float2 fh0 = __half22float2(make_half2(vhi.x, vhi.y));
                    const float2 fh1 = __half22float2(make_half2(vhi.z, vhi.w));
                    vlo = make_float4(fl0.x, fl0.y, fl1.x, fl1.y);
                    vhi = make_float4(fh0.x, fh0.y, fh1.x, fh1.y);
                }
                sm.d.k_shared[r_k][ib * 8 + g_k]     = vlo;
                sm.d.k_shared[r_k][ib * 8 + g_k + 4] = vhi;
            } else {
                sm.d.k_shared[r_k][ib * 8 + g_k]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sm.d.k_shared[r_k][ib * 8 + g_k + 4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int ks = 0; ks < K_VECS; ks += K_SUB) {
            constexpr int NF = TK * K_SUB * N_HEAD;
            float acc[NF];
#pragma unroll
            for (int j = 0; j < K_SUB; ++j) {
                const float4 kv = sm.d.k_shared[ks + j][kl];
#pragma unroll
                for (int t = 0; t < TK; ++t) {
#pragma unroll
                    for (int h = 0; h < N_HEAD; ++h) {
                        const int idx = (t * K_SUB + j) * N_HEAD + h;
                        float s = kv.x * q_reg[t][h].x;
                        s = fmaf(kv.y, q_reg[t][h].y, s);
                        s = fmaf(kv.z, q_reg[t][h].z, s);
                        s = fmaf(kv.w, q_reg[t][h].w, s);
                        acc[idx] = s;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const int half = NF / (32 / off);
                if (half >= 1) {
                    const bool up = (kl & off) != 0;
#pragma unroll
                    for (int i = 0; i < half; ++i) {
                        const float keep = up ? acc[i + half] : acc[i];
                        const float send = up ? acc[i] : acc[i + half];
                        acc[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, off);
                    }
                } else {
                    acc[0] += __shfl_xor_sync(0xFFFFFFFFu, acc[0], off);
                }
            }
            if constexpr (K_SUB == 4) {
                const int h = kl & 3, tj = kl >> 2, t = tj >> 2, j = tj & 3, tl_t = tl * TK + t;
                float sc = (tl_t < valid_t) ? fmaxf(acc[0], 0.0f) * w_shared[h][tl_t] : 0.0f;
                sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 1);
                sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
                if (h == 0 && tl_t < valid_t) { sm.d.s_sc[tl_t][ks + j] = sc; }
            } else {
                const int idx = kl >> 1, h = idx & 3, tj = idx >> 2, t = tj >> 1, j = tj & 1, tl_t = tl * TK + t;
                float sc = (tl_t < valid_t) ? fmaxf(acc[0], 0.0f) * w_shared[h][tl_t] : 0.0f;
                sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
                sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 4);
                if ((kl & 7) == 0 && tl_t < valid_t) { sm.d.s_sc[tl_t][ks + j] = sc; }
            }
        }
        __syncwarp();

#pragma unroll
        for (int t = 0; t < TK; ++t) {
            const int tl_t = tl * TK + t;
            const bool t_ok = tl_t < valid_t;
            const int i_b = start_batch + tl_t;
            const int col = start_kv + kl;
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
            const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_b) : 0;
            bool accept = false;
            uint32_t key = 0u;
            if (t_ok && kl < valid_k) {
                const float mv = M_COMPACT ? ((col < nv_t) ? 0.0f : -INFINITY)
                                           : __half2float(__ushort_as_half(__ldcs(m_base + col)));
                key = idx_f2ord(sm.d.s_sc[tl_t][kl] + mv);
                accept = s_full[tl_t] ? (key > s_thresh[tl_t]) : true;
            }
            const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
            if (ma != 0u) {
                uint32_t base = 0u;
                if (kl == 0) { base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma)); }
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (accept) {
                    const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                    cand_keys[(size_t) i_b * BUF_CAP + p] = key;
                    cand_cols[(size_t) i_b * BUF_CAP + p] = col;
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = 512u; s_full[t] = 1u; }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        if (s_cnt[t] > 512u) {
            idx_flush_top512(bk, bc, s_cnt[t], n_kv,
                             sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                             s_b, s_need, s_c, s_opos, true);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += 256) { __stcs(tk + i, bc[i]); }
        for (int e = tid; e < n_rows; e += 256) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) bc[idx_top] * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
        __syncthreads();
    }
}

// MODE=6: TOK=8 (1 tok/warp), lane = key (0..31), K_SUB=4 (K_VECS=128), Q strictly in 16 regs,
// broadcast via __shfl_sync (0 FADD, 0 butterfly reduction, 1 SHFL per 4 FFMA, native key-per-lane M/ballot).
template <int K_SUB, int MIN_BLK, int BUF_CAP, bool M_COMPACT = false>
__launch_bounds__(256, MIN_BLK)
static __global__ void lightning_indexer_fused_topk_v3_keylane_tok8_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, bool f16k) {
    static_assert(K_SUB == 2 || K_SUB == 4, "K_SUB must be 2 or 4");
    constexpr int TOK = 8, N_HEAD = 4, C4 = 8, K_VECS = 32 * K_SUB, R_ITERS = K_VECS / 64;
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - K_VECS);

    const int tid = threadIdx.x, kl = tid & 31, tl = tid >> 5;
    const int start_batch = blockIdx.x * TOK;
    const int valid_t = max(0, min(TOK, n_batch - start_batch));
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        float4 k_shared[C4][K_VECS + 1];
        struct {
            uint32_t tmp_key[512];
            int32_t  tmp_col[512];
            uint32_t s_small[256];
        } fl;
    } sm;
    __shared__ float    w_shared[N_HEAD][TOK];
    __shared__ uint32_t s_thresh[TOK];
    __shared__ uint32_t s_cnt[TOK];
    __shared__ uint8_t  s_full[TOK];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * TOK) {
        const int h = tid / TOK, t = tid % TOK;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < TOK) { s_thresh[tid] = 0u; s_cnt[tid] = 0u; s_full[tid] = 0u; }

    // Q strictly register-resident across entire KV loop (16 regs/thread)
    const char * Q_s = (const char *) Q + (int64_t) start_batch * nbq2;
    float4 q_reg[N_HEAD];
#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
        q_reg[h] = (tl < valid_t) ?
            __ldg((const float4 *) (Q_s + (int64_t) h * nbq1 + (int64_t) tl * nbq2 + (size_t) kl * 16)) :
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int r_base = tid >> 2, g_k = tid & 3;
    const uint32_t lane_lt = (1u << kl) - 1u;

    for (int start_kv = 0; start_kv < n_kv; start_kv += K_VECS) {
        const int valid_k = min(K_VECS, n_kv - start_kv);
        const char * my_k_row[R_ITERS];
#pragma unroll
        for (int ri = 0; ri < R_ITERS; ++ri) {
            const int r = r_base + ri * 64;
            my_k_row[ri] = (r < valid_k) ? (K + (int64_t) __ldg(slot + start_kv + r) * nbk2) : nullptr;
        }
        float qk[N_HEAD][K_SUB] = { { 0.0f } };
        for (int ib = 0; ib < 4; ++ib) {
            if (ib > 0) { __syncthreads(); }
#pragma unroll
            for (int ri = 0; ri < R_ITERS; ++ri) {
                const int r = r_base + ri * 64;
                const char * kr = my_k_row[ri];
                float d = 0.0f;
                if (kr != nullptr && g_k == 0) {
                    d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (kr + ib * 18))));
                }
                d = __shfl_sync(0xFFFFFFFFu, d, tid & ~3);
                if (kr != nullptr) {
                    const uint16_t * z = (const uint16_t *) (kr + ib * 18 + 2 + g_k * 4);
                    const uint32_t u = (uint32_t) __ldg(z) | ((uint32_t) __ldg(z + 1) << 16);
                    const int ql = __vsub4(u & 0x0F0F0F0Fu, 0x08080808u);
                    const int qh = __vsub4((u >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                    const int8_t * q8l = (const int8_t *) &ql;
                    const int8_t * q8h = (const int8_t *) &qh;
                    float4 vlo = make_float4(d * q8l[0], d * q8l[1], d * q8l[2], d * q8l[3]);
                    float4 vhi = make_float4(d * q8h[0], d * q8h[1], d * q8h[2], d * q8h[3]);
                    if (f16k) {
                        const float2 fl0 = __half22float2(make_half2(vlo.x, vlo.y));
                        const float2 fl1 = __half22float2(make_half2(vlo.z, vlo.w));
                        const float2 fh0 = __half22float2(make_half2(vhi.x, vhi.y));
                        const float2 fh1 = __half22float2(make_half2(vhi.z, vhi.w));
                        vlo = make_float4(fl0.x, fl0.y, fl1.x, fl1.y);
                        vhi = make_float4(fh0.x, fh0.y, fh1.x, fh1.y);
                    }
                    sm.k_shared[g_k][r]     = vlo;
                    sm.k_shared[g_k + 4][r] = vhi;
                } else {
                    sm.k_shared[g_k][r]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    sm.k_shared[g_k + 4][r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int c4 = 0; c4 < C4; ++c4) {
                const int src_lane = ib * 8 + c4;
                float4 kv[K_SUB];
#pragma unroll
                for (int j = 0; j < K_SUB; ++j) {
                    kv[j] = sm.k_shared[c4][kl + j * 32];
                }
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    const float qx = __shfl_sync(0xFFFFFFFFu, q_reg[h].x, src_lane);
                    const float qy = __shfl_sync(0xFFFFFFFFu, q_reg[h].y, src_lane);
                    const float qz = __shfl_sync(0xFFFFFFFFu, q_reg[h].z, src_lane);
                    const float qw = __shfl_sync(0xFFFFFFFFu, q_reg[h].w, src_lane);
#pragma unroll
                    for (int j = 0; j < K_SUB; ++j) {
                        qk[h][j] = fmaf(kv[j].x, qx, qk[h][j]);
                        qk[h][j] = fmaf(kv[j].y, qy, qk[h][j]);
                        qk[h][j] = fmaf(kv[j].z, qz, qk[h][j]);
                        qk[h][j] = fmaf(kv[j].w, qw, qk[h][j]);
                    }
                }
            }
        }

        const bool t_ok = tl < valid_t;
        const int i_b = start_batch + tl;
        const uint16_t * m_base = (!M_COMPACT && t_ok) ?
            (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
        const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_b) : 0;
#pragma unroll
        for (int j = 0; j < K_SUB; ++j) {
            const int k_off = kl + j * 32, col = start_kv + k_off;
            bool accept = false;
            uint32_t key = 0u;
            if (t_ok && k_off < valid_k) {
                float sc = 0.0f;
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    sc += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
                }
                const float mv = M_COMPACT ? ((col < nv_t) ? 0.0f : -INFINITY)
                                           : __half2float(__ushort_as_half(__ldcs(m_base + col)));
                key = idx_f2ord(sc + mv);
                accept = s_full[tl] ? (key > s_thresh[tl]) : true;
            }
            const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
            if (ma != 0u) {
                uint32_t base = 0u;
                if (kl == 0) { base = atomicAdd(&s_cnt[tl], (uint32_t) __popc(ma)); }
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (accept) {
                    const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                    cand_keys[(size_t) i_b * BUF_CAP + p] = key;
                    cand_cols[(size_t) i_b * BUF_CAP + p] = col;
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = 512u; s_full[t] = 1u; }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        if (s_cnt[t] > 512u) {
            idx_flush_top512(bk, bc, s_cnt[t], n_kv,
                             sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                             s_b, s_need, s_c, s_opos, true);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += 256) { __stcs(tk + i, bc[i]); }
        for (int e = tid; e < n_rows; e += 256) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) bc[idx_top] * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
        __syncthreads();
    }
}

// pf250: FTK_V4_GEMM
// MODE=7: BM=32 x BN=128 2D register-blocked outer-product SGEMM (TM=4 x TN=4 = 16/thread).
// Double-buffered BK=16 across 4 heads x 8 steps = 32 steps; zero SHFL, zero butterfly FADD.
template <int BUF_CAP, bool M_COMPACT = false>
__launch_bounds__(256, 3)
static __global__ void lightning_indexer_fused_topk_v4_gemm_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, bool f16k) {
    constexpr int BM = 32, BN = 128, BK = 16, N_HEAD = 4;
    constexpr int QS_STR = 36;   // 16-B aligned >= 32, reduces STS.32 conflicts
    constexpr int KS_STR = 132;  // 16-B aligned >= 128, reduces bank conflicts
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - BN);

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wm   = wid >> 2;   // 0..1
    const int wn   = wid & 3;    // 0..3
    const int lm   = lane >> 3;  // 0..3
    const int ln   = lane & 7;   // 0..7
    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    const int start_batch = blockIdx.x * BM;
    const int valid_t     = max(0, min(BM, n_batch - start_batch));
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        float Ks[2][BK][KS_STR];  // 16896 B (16-B aligned rows)
        float s_sc[BM][BN];       // 16384 B (overlays Ks after h=0..3 finishes)
        struct {
            uint32_t tmp_key[512];
            int32_t  tmp_col[512];
            uint32_t s_small[256];
        } fl;
    } sm;
    __shared__ float    Qs[2][BK][QS_STR]; // 4608 B
    __shared__ float    w_shared[N_HEAD][BM];
    __shared__ uint32_t s_thresh[BM];
    __shared__ uint32_t s_cnt[BM];
    __shared__ uint8_t  s_full[BM];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * BM) {
        const int h = tid / BM;
        const int t = tid % BM;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < BM) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
    }
    __syncthreads();

    // K loader mapping: consecutive r_k across warp -> zero STS.32 bank conflicts
    const int r_k  = tid & 127;          // 0..127
    const int ak_k = (tid >> 7) * 8;     // 0 or 8 (uniform per 4 warps)

    // Q loader mapping: 32 tokens x 16 dims = 512 floats = 1 float2 per thread
    const int q_row  = tid >> 3;         // 0..31
    const int qk_off = (tid & 7) * 2;    // 0, 2, ..., 14
    const bool q_ok  = q_row < valid_t;
    const char * Q_base = (const char *) Q + (int64_t) (start_batch + q_row) * nbq2;
    const uint32_t lane_lt = (1u << lane) - 1u;

    for (int start_kv = 0; start_kv < n_kv; start_kv += BN) {
        const int valid_k = min(BN, n_kv - start_kv);
        const char * my_k_row = (r_k < valid_k) ?
            (K + (int64_t) __ldg(slot + start_kv + r_k) * nbk2) : nullptr;

        auto prefetch = [&](int st, uint32_t & w0, uint32_t & w1, uint16_t & dh, float2 & qv) {
            const int h    = st >> 3;
            const int step = st & 7;
            if (my_k_row != nullptr) {
                const int blk_off = (step >> 1) * 18;
                const char * bp = my_k_row + blk_off;
                dh = __ldg((const uint16_t *) bp);
                const uint16_t * qp = (const uint16_t *) (bp + 2 + ak_k);
                w0 = (uint32_t) __ldg(qp + 0) | ((uint32_t) __ldg(qp + 1) << 16);
                w1 = (uint32_t) __ldg(qp + 2) | ((uint32_t) __ldg(qp + 3) << 16);
            } else {
                dh = 0u; w0 = 0u; w1 = 0u;
            }
            if (q_ok) {
                qv = __ldg((const float2 *) (Q_base + (int64_t) h * nbq1 + (size_t) (step * BK + qk_off) * 4));
            } else {
                qv = make_float2(0.0f, 0.0f);
            }
        };

        auto store = [&](int buf, int st, uint32_t w0, uint32_t w1, uint16_t dh, float2 qv) {
            const int step = st & 7;
            if (my_k_row != nullptr) {
                const float d = __half2float(__ushort_as_half(dh));
                const int sh = (step & 1) * 4;
                const int q0 = __vsub4((w0 >> sh) & 0x0F0F0F0Fu, 0x08080808u);
                const int q1 = __vsub4((w1 >> sh) & 0x0F0F0F0Fu, 0x08080808u);
                const int8_t * b0 = (const int8_t *) &q0;
                const int8_t * b1 = (const int8_t *) &q1;
                float v[8] = {
                    d * b0[0], d * b0[1], d * b0[2], d * b0[3],
                    d * b1[0], d * b1[1], d * b1[2], d * b1[3]
                };
                if (f16k) {
#pragma unroll
                    for (int l = 0; l < 8; l += 2) {
                        const float2 fv = __half22float2(make_half2(v[l], v[l + 1]));
                        v[l]     = fv.x;
                        v[l + 1] = fv.y;
                    }
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sm.Ks[buf][ak_k + l][r_k] = v[l];
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sm.Ks[buf][ak_k + l][r_k] = 0.0f;
                }
            }
            Qs[buf][qk_off + 0][q_row] = qv.x;
            Qs[buf][qk_off + 1][q_row] = qv.y;
        };

        float acc_sum[4][4] = { { 0.0f } };
        float acc_h[4][4]   = { { 0.0f } };

        uint32_t pw0, pw1;
        uint16_t pdh;
        float2   pqv;
        prefetch(0, pw0, pw1, pdh, pqv);
        store(0, 0, pw0, pw1, pdh, pqv);
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < 32; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            if (st + 1 < 32) {
                prefetch(st + 1, pw0, pw1, pdh, pqv);
            }
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const float4 qr = *(const float4 *) &Qs[cur][kk][m_lo];
                const float4 kr = *(const float4 *) &sm.Ks[cur][kk][n_lo];
                acc_h[0][0] = fmaf(qr.x, kr.x, acc_h[0][0]);
                acc_h[0][1] = fmaf(qr.x, kr.y, acc_h[0][1]);
                acc_h[0][2] = fmaf(qr.x, kr.z, acc_h[0][2]);
                acc_h[0][3] = fmaf(qr.x, kr.w, acc_h[0][3]);
                acc_h[1][0] = fmaf(qr.y, kr.x, acc_h[1][0]);
                acc_h[1][1] = fmaf(qr.y, kr.y, acc_h[1][1]);
                acc_h[1][2] = fmaf(qr.y, kr.z, acc_h[1][2]);
                acc_h[1][3] = fmaf(qr.y, kr.w, acc_h[1][3]);
                acc_h[2][0] = fmaf(qr.z, kr.x, acc_h[2][0]);
                acc_h[2][1] = fmaf(qr.z, kr.y, acc_h[2][1]);
                acc_h[2][2] = fmaf(qr.z, kr.z, acc_h[2][2]);
                acc_h[2][3] = fmaf(qr.z, kr.w, acc_h[2][3]);
                acc_h[3][0] = fmaf(qr.w, kr.x, acc_h[3][0]);
                acc_h[3][1] = fmaf(qr.w, kr.y, acc_h[3][1]);
                acc_h[3][2] = fmaf(qr.w, kr.z, acc_h[3][2]);
                acc_h[3][3] = fmaf(qr.w, kr.w, acc_h[3][3]);
            }
            if ((st & 7) == 7) {
                const int h = st >> 3;
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const float wh = w_shared[h][m_lo + tm];
#pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        acc_sum[tm][tn] += fmaxf(acc_h[tm][tn], 0.0f) * wh;
                        acc_h[tm][tn] = 0.0f;
                    }
                }
            }
            if (st + 1 < 32) {
                store(nxt, st + 1, pw0, pw1, pdh, pqv);
                __syncthreads();
            }
        }
        __syncthreads();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            *(float4 *) &sm.s_sc[m_lo + tm][n_lo] =
                make_float4(acc_sum[tm][0], acc_sum[tm][1], acc_sum[tm][2], acc_sum[tm][3]);
        }
        __syncthreads();

#pragma unroll 1
        for (int t0 = 0; t0 < BM; t0 += 8) {
            const int tl_t = t0 + wid;
            const bool t_ok = tl_t < valid_t;
            const int i_b = start_batch + tl_t;
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
            const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_b) : 0;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_b * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_b * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_off = lane + j * 32;
                const int col   = start_kv + k_off;
                bool accept = false;
                uint32_t key = 0u;
                if (t_ok && k_off < valid_k) {
                    const float mv = M_COMPACT ? ((col < nv_t) ? 0.0f : -INFINITY)
                                               : __half2float(__ushort_as_half(__ldcs(m_base + col)));
                    key = idx_f2ord(sm.s_sc[tl_t][k_off] + mv);
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (lane == 0) { base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma)); }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = col;
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = 512u; s_full[t] = 1u; }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        if (s_cnt[t] > 512u) {
            idx_flush_top512(bk, bc, s_cnt[t], n_kv,
                             sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_small, s_warp,
                             s_b, s_need, s_c, s_opos, true);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += 256) { __stcs(tk + i, bc[i]); }
        for (int e = tid; e < n_rows; e += 256) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) bc[idx_top] * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
        __syncthreads();
    }
}

// pf250: FTK_V41_GEMM
// Low-contention top-512 flush for BUF_CAP up to 4096:
// - 8-warp private histograms s_hist[8][256] (8192 B, overlaid in caller's sm.fl union)
// - Warp-aggregated s_opos compaction (__ballot_sync + __popc, 32x fewer atomics)
// - Final-flush early exit when rem_need == last_c
static __device__ __forceinline__ uint32_t idx_flush_top512_v2(
        uint32_t * buf_key, int32_t * buf_col, uint32_t cnt, int n_kv,
        uint32_t * tmp_key, int32_t * tmp_col, uint32_t s_hist[8][256], uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need, uint32_t & s_c, uint32_t & s_opos,
        bool is_final) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = (1u << lane) - 1u;
    uint32_t prefix = 0u, mask = 0u, rem_need = 512u, last_c = cnt;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_hist[w][tid] = 0u;
        }
        __syncthreads();
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            const uint32_t key = buf_key[i];
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[wid][(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t sum = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += s_hist[w][tid];
        }
        s_hist[0][tid] = sum;
        __syncthreads();
        idx_sel_desc256<256>(s_hist[0], rem_need, s_warp, s_b, s_need, s_c);
        prefix  |= s_b << shift;
        mask    |= 0xFFu << shift;
        rem_need = s_need;
        last_c   = s_c;
        __syncthreads();
        if (is_final && rem_need == last_c) {
            break;
        }
    }
    const uint32_t thresh = prefix;
    if (tid == 0) { s_opos = 0u; }
    __syncthreads();

    auto warp_emit = [&](bool take, uint32_t k, int32_t c) {
        const uint32_t ma = __ballot_sync(0xFFFFFFFFu, take);
        if (ma != 0u) {
            uint32_t base = 0u;
            if (lane == 0) {
                base = atomicAdd(&s_opos, (uint32_t) __popc(ma));
            }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                tmp_key[p] = k;
                tmp_col[p] = c;
            }
        }
    };

    if (last_c == rem_need) {
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? buf_key[i] : 0u;
            const int32_t  c = (in_b && k >= thresh) ? buf_col[i] : 0;
            warp_emit(in_b && k >= thresh, k, c);
        }
    } else {
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? buf_key[i] : 0u;
            const int32_t  c = (in_b && k > thresh) ? buf_col[i] : 0;
            warp_emit(in_b && k > thresh, k, c);
        }
        __syncthreads();
        uint32_t col_prefix = 0u, col_mask = 0u, col_need = rem_need;
        const int start_cs = (n_kv <= 65536) ? 8 : 24;
        for (int cs = start_cs; cs >= 0; cs -= 8) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_hist[w][tid] = 0u;
            }
            __syncthreads();
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                if (buf_key[i] == thresh) {
                    const uint32_t c = (uint32_t) buf_col[i];
                    if ((c & col_mask) == col_prefix) {
                        atomicAdd(&s_hist[wid][(c >> cs) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t sum = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_hist[w][tid];
            }
            s_hist[0][tid] = sum;
            __syncthreads();
            idx_sel_asc256<256>(s_hist[0], col_need, s_warp, s_b, s_need);
            col_prefix |= s_b << cs;
            col_mask   |= 0xFFu << cs;
            col_need    = s_need;
            __syncthreads();
        }
        const uint32_t col_thresh = col_prefix;
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const bool take = in_b && buf_key[i] == thresh && (uint32_t) buf_col[i] <= col_thresh;
            const int32_t c = take ? buf_col[i] : 0;
            warp_emit(take, thresh, c);
        }
    }
    __syncthreads();
    for (int i = tid; i < 512; i += 256) {
        buf_key[i] = tmp_key[i];
        buf_col[i] = tmp_col[i];
    }
    __syncthreads();
    return thresh;
}

static __device__ __forceinline__ float idx_q4_nib_to_f32(uint32_t nib, float d) {
    // 0x4B000000u == float(2^23); exact integer subtraction in [-8, 7] via Sterbenz's lemma
    return (__uint_as_float(0x4B000000u | (nib & 0xFu)) - 8388616.0f) * d;
}

template <int BUF_CAP, bool M_COMPACT, bool F16K>
__launch_bounds__(256, 3)
static __global__ void lightning_indexer_fused_topk_v41_gemm_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells) {
    constexpr int BM = 32, BN = 128, BK = 16, N_HEAD = 4;
    constexpr int QS_STR = 36;
    constexpr int KS_STR = 132;
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - BN);

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 2;
    const int wn   = wid & 3;
    const int lm   = lane >> 3;
    const int ln   = lane & 7;
    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    const int start_batch = blockIdx.x * BM;
    const int valid_t     = max(0, min(BM, n_batch - start_batch));
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union {
        float Ks[2][BK][KS_STR];       // 16896 B
        float s_sc[BM][BN];            // 16384 B
        struct {
            uint32_t tmp_key[512];     //  2048 B
            int32_t  tmp_col[512];     //  2048 B
            uint32_t s_hist[8][256];   //  8192 B (total 12288 B <= 16896 B, 0 extra smem)
        } fl;
    } sm;
    __shared__ float    Qs[2][BK][QS_STR]; // 4608 B
    __shared__ float    w_shared[N_HEAD][BM];
    __shared__ uint32_t s_thresh[BM];
    __shared__ uint32_t s_cnt[BM];
    __shared__ uint8_t  s_full[BM];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * BM) {
        const int h = tid / BM;
        const int t = tid % BM;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < BM) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
    }
    __syncthreads();

    const int r_k    = tid & 127;
    const int ak_k   = (tid >> 7) * 8;
    const int q_row  = tid >> 3;
    const int qk_off = (tid & 7) * 2;
    const bool q_ok  = q_row < valid_t;
    const char * Q_base = (const char *) Q + (int64_t) (start_batch + q_row) * nbq2;
    const uint32_t lane_lt = (1u << lane) - 1u;

    for (int start_kv = 0; start_kv < n_kv; start_kv += BN) {
        const int valid_k = min(BN, n_kv - start_kv);
        const char * my_k_row = (r_k < valid_k) ?
            (K + (int64_t) __ldg(slot + start_kv + r_k) * nbk2) : nullptr;

        auto prefetch = [&](int st, uint32_t & w0, uint32_t & w1, uint16_t & dh, float2 & qv) {
            const int h    = st >> 3;
            const int step = st & 7;
            if (my_k_row != nullptr) {
                const char * bp = my_k_row + (step >> 1) * 18;
                dh = __ldg((const uint16_t *) bp);
                const uint16_t * qp = (const uint16_t *) (bp + 2 + ak_k);
                w0 = (uint32_t) __ldg(qp + 0) | ((uint32_t) __ldg(qp + 1) << 16);
                w1 = (uint32_t) __ldg(qp + 2) | ((uint32_t) __ldg(qp + 3) << 16);
            } else {
                dh = 0u; w0 = 0u; w1 = 0u;
            }
            if (q_ok) {
                qv = __ldg((const float2 *) (Q_base + (int64_t) h * nbq1 + (size_t) (step * BK + qk_off) * 4));
            } else {
                qv = make_float2(0.0f, 0.0f);
            }
        };

        auto store = [&](int buf, int st, uint32_t w0, uint32_t w1, uint16_t dh, float2 qv) {
            const int step = st & 7;
            if (my_k_row != nullptr) {
                const float d = __half2float(__ushort_as_half(dh));
                const int sh = (step & 1) * 4;
                const uint32_t u0 = w0 >> sh;
                const uint32_t u1 = w1 >> sh;
                float v[8] = {
                    idx_q4_nib_to_f32(u0,       d),
                    idx_q4_nib_to_f32(u0 >> 8,  d),
                    idx_q4_nib_to_f32(u0 >> 16, d),
                    idx_q4_nib_to_f32(u0 >> 24, d),
                    idx_q4_nib_to_f32(u1,       d),
                    idx_q4_nib_to_f32(u1 >> 8,  d),
                    idx_q4_nib_to_f32(u1 >> 16, d),
                    idx_q4_nib_to_f32(u1 >> 24, d)
                };
                if constexpr (F16K) {
#pragma unroll
                    for (int l = 0; l < 8; l += 2) {
                        const float2 fv = __half22float2(make_half2(v[l], v[l + 1]));
                        v[l]     = fv.x;
                        v[l + 1] = fv.y;
                    }
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sm.Ks[buf][ak_k + l][r_k] = v[l];
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sm.Ks[buf][ak_k + l][r_k] = 0.0f;
                }
            }
            Qs[buf][qk_off + 0][q_row] = qv.x;
            Qs[buf][qk_off + 1][q_row] = qv.y;
        };

        auto gemm_step = [&](int cur, float (&acc_h)[4][4]) {
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const float4 qr = *(const float4 *) &Qs[cur][kk][m_lo];
                const float4 kr = *(const float4 *) &sm.Ks[cur][kk][n_lo];
                acc_h[0][0] = fmaf(qr.x, kr.x, acc_h[0][0]);
                acc_h[0][1] = fmaf(qr.x, kr.y, acc_h[0][1]);
                acc_h[0][2] = fmaf(qr.x, kr.z, acc_h[0][2]);
                acc_h[0][3] = fmaf(qr.x, kr.w, acc_h[0][3]);
                acc_h[1][0] = fmaf(qr.y, kr.x, acc_h[1][0]);
                acc_h[1][1] = fmaf(qr.y, kr.y, acc_h[1][1]);
                acc_h[1][2] = fmaf(qr.y, kr.z, acc_h[1][2]);
                acc_h[1][3] = fmaf(qr.y, kr.w, acc_h[1][3]);
                acc_h[2][0] = fmaf(qr.z, kr.x, acc_h[2][0]);
                acc_h[2][1] = fmaf(qr.z, kr.y, acc_h[2][1]);
                acc_h[2][2] = fmaf(qr.z, kr.z, acc_h[2][2]);
                acc_h[2][3] = fmaf(qr.z, kr.w, acc_h[2][3]);
                acc_h[3][0] = fmaf(qr.w, kr.x, acc_h[3][0]);
                acc_h[3][1] = fmaf(qr.w, kr.y, acc_h[3][1]);
                acc_h[3][2] = fmaf(qr.w, kr.z, acc_h[3][2]);
                acc_h[3][3] = fmaf(qr.w, kr.w, acc_h[3][3]);
            }
        };

        float acc_sum[4][4] = { { 0.0f } };
        float acc_h[4][4]   = { { 0.0f } };

        uint32_t pw0, pw1;
        uint16_t pdh;
        float2   pqv;
        prefetch(0, pw0, pw1, pdh, pqv);
        store(0, 0, pw0, pw1, pdh, pqv);
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < 31; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            // Issue prefetch(st+1) strictly ahead of the 256 FFMA.FTZs (0 branch divergence)
            prefetch(st + 1, pw0, pw1, pdh, pqv);
            asm volatile("" : "+r"(pw0), "+r"(pw1), "+h"(pdh), "+f"(pqv.x), "+f"(pqv.y));
            gemm_step(cur, acc_h);
            if ((st & 7) == 7) {
                const int h = st >> 3;
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const float wh = w_shared[h][m_lo + tm];
#pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        acc_sum[tm][tn] += fmaxf(acc_h[tm][tn], 0.0f) * wh;
                        acc_h[tm][tn] = 0.0f;
                    }
                }
            }
            store(nxt, st + 1, pw0, pw1, pdh, pqv);
            __syncthreads();
        }
        // Peeled final step st=31 (h=3, buf=1)
        gemm_step(1, acc_h);
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const float wh = w_shared[3][m_lo + tm];
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                acc_sum[tm][tn] += fmaxf(acc_h[tm][tn], 0.0f) * wh;
            }
        }
        __syncthreads();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            *(float4 *) &sm.s_sc[m_lo + tm][n_lo] =
                make_float4(acc_sum[tm][0], acc_sum[tm][1], acc_sum[tm][2], acc_sum[tm][3]);
        }
        __syncthreads();

#pragma unroll 1
        for (int t0 = 0; t0 < BM; t0 += 8) {
            const int tl_t = t0 + wid;
            const bool t_ok = tl_t < valid_t;
            const int i_b = start_batch + tl_t;
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
            const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_b) : 0;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_b * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_b * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_off = lane + j * 32;
                const int col   = start_kv + k_off;
                bool accept = false;
                uint32_t key = 0u;
                if (t_ok && k_off < valid_k) {
                    const float mv = M_COMPACT ? ((col < nv_t) ? 0.0f : -INFINITY)
                                               : __half2float(__ushort_as_half(__ldcs(m_base + col)));
                    key = idx_f2ord(sm.s_sc[tl_t][k_off] + mv);
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (lane == 0) { base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma)); }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = col;
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = idx_flush_top512_v2(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_kv,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_hist, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = 512u; s_full[t] = 1u; }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        if (s_cnt[t] > 512u) {
            idx_flush_top512_v2(bk, bc, s_cnt[t], n_kv,
                                sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_hist, s_warp,
                                s_b, s_need, s_c, s_opos, true);
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        for (int i = tid; i < 512; i += 256) { __stcs(tk + i, bc[i]); }
        for (int e = tid; e < n_rows; e += 256) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) bc[idx_top] * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
        __syncthreads();
    }
}

// pf250: FTK_V42_GEMM
// Exact Q4_0 nibble unpack using bits 12..15 + exponent 0x45000000 (2048.0f):
//   fmaf(__uint_as_float((x_at_12 & 0x0000F000u) | 0x45000000u), d, -2056.0f * d)
// Single LOP3.LUT + single FFMA.FTZ per nibble; 0-ULP exact for all finite FP16 scales d.
static __device__ __forceinline__ float idx_q4_nib12_to_f32(uint32_t x_at_12, float d, float neg2056d) {
    uint32_t bits;
    asm("lop3.b32 %0, %1, 0x0000F000, 0x45000000, 0xEA;" : "=r"(bits) : "r"(x_at_12));
    return fmaf(__uint_as_float(bits), d, neg2056d);
}

// Low-barrier exact top-512 flush (lowest column wins ties):
// - 11+11+10-bit radix (2048 bins, 8192 B, 2x LDS.U.128, in-place zeroing -> 3 BAR.SYNC/pass)
// - Optional SMEM key cache s_keys[BUF_CAP] (uint4 LDG.E.128+STS.128 pass-0 fused load+hist)
// - Warp-uniform atomic aggregation, early exit on both final & intermediate flushes
// - Tie-break-first single-pass emit with exact high-bit early exit
// - Optional write_back=false on final flush (caller reads tmp_key/tmp_col directly)
template <bool CACHE_KEYS>
static __device__ __forceinline__ uint32_t idx_flush_top512_v3(
        uint32_t * buf_key, int32_t * buf_col, uint32_t cnt, int n_kv,
        uint32_t * tmp_key, int32_t * tmp_col, uint32_t * s_hist, uint32_t * s_keys, uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need, uint32_t & s_c, uint32_t & s_opos,
        bool is_final, bool write_back) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = (1u << lane) - 1u;

    if (cnt <= 512u) {
        if (!write_back) {
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                tmp_key[i] = buf_key[i];
                tmp_col[i] = buf_col[i];
            }
            __syncthreads();
        }
        return 0u;
    }

    auto warp_hist_add = [&](uint32_t bin) {
        const uint32_t active = __activemask();
        const int leader = __ffs(active) - 1;
        const uint32_t b0 = __shfl_sync(active, bin, leader);
        if (__all_sync(active, bin == b0)) {
            if (lane == leader) {
                atomicAdd(&s_hist[b0], (uint32_t) __popc(active));
            }
        } else {
            atomicAdd(&s_hist[bin], 1u);
        }
    };

    const uint32_t b0 = (uint32_t) tid * 8u;
    // Zero s_hist (2048 u32 = 8 u32/thread) and s_opos before pass-0 BAR.
    *(uint4 *) &s_hist[b0]      = make_uint4(0u, 0u, 0u, 0u);
    *(uint4 *) &s_hist[b0 + 4u] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0) { s_opos = 0u; }
    __syncthreads();

    uint32_t prefix = 0u, mask = 0u, rem_need = 512u, last_c = cnt;
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const uint32_t bmask = (pass == 2) ? 0x3FFu : 0x7FFu;

        if (pass == 0) {
            if constexpr (CACHE_KEYS) {
                const uint32_t cnt4 = cnt & ~3u;
                for (uint32_t i = (uint32_t) tid * 4u; i < cnt4; i += 256u * 4u) {
                    const uint4 kv = *(const uint4 *) (buf_key + i);
                    *(uint4 *) (s_keys + i) = kv;
                    warp_hist_add((kv.x >> 21) & 0x7FFu);
                    warp_hist_add((kv.y >> 21) & 0x7FFu);
                    warp_hist_add((kv.z >> 21) & 0x7FFu);
                    warp_hist_add((kv.w >> 21) & 0x7FFu);
                }
                for (uint32_t i = cnt4 + (uint32_t) tid; i < cnt; i += 256u) {
                    const uint32_t k = buf_key[i];
                    s_keys[i] = k;
                    warp_hist_add((k >> 21) & 0x7FFu);
                }
            } else {
                for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                    warp_hist_add((buf_key[i] >> 21) & 0x7FFu);
                }
            }
        } else {
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                const uint32_t k = CACHE_KEYS ? s_keys[i] : buf_key[i];
                if ((k & mask) == prefix) {
                    warp_hist_add((k >> shift) & bmask);
                }
            }
        }
        __syncthreads(); // BAR #1: histogram complete

        const uint4 h0 = *(const uint4 *) &s_hist[b0];
        const uint4 h1 = *(const uint4 *) &s_hist[b0 + 4u];
        *(uint4 *) &s_hist[b0]      = make_uint4(0u, 0u, 0u, 0u);
        *(uint4 *) &s_hist[b0 + 4u] = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t tsum = h0.x + h0.y + h0.z + h0.w + h1.x + h1.y + h1.z + h1.w;
        uint32_t ab = tsum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t x = __shfl_down_sync(0xFFFFFFFFu, ab, o);
            if (lane + o < 32) { ab += x; }
        }
        if (lane == 0) { s_warp[wid] = ab; }
        ab -= tsum;
        __syncthreads(); // BAR #2: s_warp ready & s_hist zeroed for next pass

        for (int w = wid + 1; w < 8; ++w) { ab += s_warp[w]; }
        if (ab < rem_need && ab + tsum >= rem_need) {
            uint32_t found = 0u;
            auto chk = [&](uint32_t j, uint32_t c) {
                if (!found) {
                    if (ab < rem_need && ab + c >= rem_need) {
                        s_b = b0 + j;
                        s_need = rem_need - ab;
                        s_c = c;
                        found = 1u;
                    }
                    ab += c;
                }
            };
            chk(7u, h1.w); chk(6u, h1.z); chk(5u, h1.y); chk(4u, h1.x);
            chk(3u, h0.w); chk(2u, h0.z); chk(1u, h0.y); chk(0u, h0.x);
        }
        __syncthreads(); // BAR #3: s_b/s_need/s_c ready

        prefix  |= s_b << shift;
        mask    |= bmask << shift;
        rem_need = s_need;
        last_c   = s_c;
        if (rem_need == last_c) {
            break;
        }
    }

    const uint32_t thresh = prefix;
    auto warp_emit = [&](bool take, uint32_t k, int32_t c) {
        const uint32_t ma = __ballot_sync(0xFFFFFFFFu, take);
        if (ma != 0u) {
            uint32_t base = 0u;
            if (lane == 0) {
                base = atomicAdd(&s_opos, (uint32_t) __popc(ma));
            }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                tmp_key[p] = k;
                tmp_col[p] = c;
            }
        }
    };

    if (last_c == rem_need) {
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? (CACHE_KEYS ? s_keys[i] : buf_key[i]) : 0u;
            const bool take = in_b && (k >= thresh);
            const int32_t c = take ? buf_col[i] : 0;
            warp_emit(take, k, c);
        }
    } else {
        // Tie-break FIRST (lowest col wins), then single-pass emit!
        // s_hist is already zeroed from the last key-radix pass's BAR #2.
        uint32_t col_prefix = 0u, col_mask = 0u, col_need = rem_need, col_last_c = last_c;
        const int start_cs = (n_kv <= 2048) ? 0 : ((n_kv <= 4194304) ? 11 : 22);
        int cs_last = 0;
#pragma unroll 1
        for (int cs = start_cs; cs >= 0; cs -= 11) {
            cs_last = cs;
            const uint32_t cbmask = (cs == 22) ? 0x3FFu : 0x7FFu;
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                const uint32_t k = CACHE_KEYS ? s_keys[i] : buf_key[i];
                if (k == thresh) {
                    const uint32_t c = (uint32_t) buf_col[i];
                    if ((c & col_mask) == col_prefix) {
                        warp_hist_add((c >> cs) & cbmask);
                    }
                }
            }
            __syncthreads(); // BAR #1: col histogram complete

            const uint4 h0 = *(const uint4 *) &s_hist[b0];
            const uint4 h1 = *(const uint4 *) &s_hist[b0 + 4u];
            *(uint4 *) &s_hist[b0]      = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *) &s_hist[b0 + 4u] = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t tsum = h0.x + h0.y + h0.z + h0.w + h1.x + h1.y + h1.z + h1.w;
            uint32_t pref = tsum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, pref, o);
                if (lane >= o) { pref += x; }
            }
            if (lane == 31) { s_warp[wid] = pref; }
            uint32_t below = pref - tsum;
            __syncthreads(); // BAR #2: s_warp ready & s_hist zeroed

            for (int w = 0; w < wid; ++w) { below += s_warp[w]; }
            if (below < col_need && below + tsum >= col_need) {
                uint32_t found = 0u;
                auto chk = [&](uint32_t j, uint32_t c) {
                    if (!found) {
                        if (below < col_need && below + c >= col_need) {
                            s_b = b0 + j;
                            s_need = col_need - below;
                            s_c = c;
                            found = 1u;
                        }
                        below += c;
                    }
                };
                chk(0u, h0.x); chk(1u, h0.y); chk(2u, h0.z); chk(3u, h0.w);
                chk(4u, h1.x); chk(5u, h1.y); chk(6u, h1.z); chk(7u, h1.w);
            }
            __syncthreads(); // BAR #3: s_b/s_need/s_c ready

            col_prefix |= s_b << cs;
            col_mask   |= cbmask << cs;
            col_need    = s_need;
            col_last_c  = s_c;
            if (col_need == col_last_c) {
                break;
            }
        }
        const uint32_t col_thresh = col_prefix | ((cs_last > 0) ? ((1u << cs_last) - 1u) : 0u);
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? (CACHE_KEYS ? s_keys[i] : buf_key[i]) : 0u;
            bool take = false;
            int32_t c = 0;
            if (in_b) {
                if (k > thresh) {
                    take = true;
                    c = buf_col[i];
                } else if (k == thresh) {
                    c = buf_col[i];
                    take = ((uint32_t) c <= col_thresh);
                }
            }
            warp_emit(take, k, c);
        }
    }
    __syncthreads();

    if (!write_back) {
        return thresh;
    }

    uint32_t my_min = 0xFFFFFFFFu;
    for (int i = tid; i < 512; i += 256) {
        const uint32_t tk = tmp_key[i];
        buf_key[i] = tk;
        buf_col[i] = tmp_col[i];
        my_min = (tk < my_min) ? tk : my_min;
    }
    uint32_t ret_th = thresh;
    if (!is_final && last_c == rem_need) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t x = __shfl_xor_sync(0xFFFFFFFFu, my_min, o);
            my_min = (x < my_min) ? x : my_min;
        }
        if (lane == 0) { s_warp[wid] = my_min; }
        __syncthreads();
        if (tid == 0) {
            uint32_t m = s_warp[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) { m = (s_warp[w] < m) ? s_warp[w] : m; }
            s_c = m;
        }
        __syncthreads();
        ret_th = s_c;
    } else {
        __syncthreads();
    }
    return ret_th;
}

template <int BUF_CAP, bool M_COMPACT, bool F16K, bool CACHE_KEYS>
__launch_bounds__(256, 3)
static __global__ void lightning_indexer_fused_topk_v42_gemm_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells, int flush_init) {
    constexpr int BM = 32, BN = 128, BK = 16, N_HEAD = 4;
    constexpr int QS_STR = 36;
    constexpr int KS_STR = 132;
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - BN);

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 2;
    const int wn   = wid & 3;
    const int lm   = lane >> 3;
    const int ln   = lane & 7;
    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    const int start_batch = blockIdx.x * BM;
    const int valid_t     = max(0, min(BM, n_batch - start_batch));
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ union __align__(16) {
        float Ks[2][BK][KS_STR];       // 16896 B
        float s_sc[BM][BN];            // 16384 B
        struct __align__(16) {
            uint32_t s_hist[2048];     //  8192 B
            uint32_t s_keys[CACHE_KEYS ? BUF_CAP : 1]; // 16384 B @4096, 8192 B @2048
        } fl;
    } sm;
    // tmp_key/tmp_col (4096 B) overlay Qs (4608 B), which is dead outside gemm_step.
    __shared__ union __align__(16) {
        float Qs[2][BK][QS_STR];       //  4608 B
        struct __align__(16) {
            uint32_t tmp_key[512];     //  2048 B
            int32_t  tmp_col[512];     //  2048 B
        } t;
    } qm;
    __shared__ float    w_shared[N_HEAD][BM];
    __shared__ uint32_t s_thresh[BM];
    __shared__ uint32_t s_cnt[BM];
    __shared__ uint8_t  s_full[BM];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;
    __shared__ int      s_nv_max;

    if (tid < N_HEAD * BM) {
        const int h = tid / BM;
        const int t = tid % BM;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < BM) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
        if constexpr (M_COMPACT) {
            int mx = (tid < valid_t) ? __ldg((const int32_t *) M + start_batch + tid) : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            }
            if (tid == 0) {
                s_nv_max = max(512, min(n_kv, mx));
            }
        }
    }
    __syncthreads();

    const int r_k    = tid & 127;
    const int ak_k   = (tid >> 7) * 8;
    const int q_row  = tid >> 3;
    const int qk_off = (tid & 7) * 2;
    const bool q_ok  = q_row < valid_t;
    const int qp_byte_off = 2 + ak_k;
    const uint32_t lane_lt = (1u << lane) - 1u;

    for (int start_kv = 0; start_kv < (M_COMPACT ? s_nv_max : n_kv); start_kv += BN) {
        const int valid_k = min(BN, n_kv - start_kv);
        const char * my_k_row = (r_k < valid_k) ?
            (K + (int64_t) __ldg(slot + start_kv + r_k) * nbk2) : nullptr;

        auto prefetch_k = [&](int blk_i, uint32_t & k0, uint32_t & k1, uint32_t & k2, uint32_t & k3, uint32_t & dh) {
            if (my_k_row != nullptr) {
                const char * bp = my_k_row + blk_i * 18;
                dh = (uint32_t) __ldg((const uint16_t *) bp);
                const uint16_t * qp = (const uint16_t *) (bp + qp_byte_off);
                k0 = (uint32_t) __ldg(qp + 0);
                k1 = (uint32_t) __ldg(qp + 1);
                k2 = (uint32_t) __ldg(qp + 2);
                k3 = (uint32_t) __ldg(qp + 3);
            } else {
                dh = 0u; k0 = 0u; k1 = 0u; k2 = 0u; k3 = 0u;
            }
        };
        auto prefetch_q = [&](const char * qptr, float2 & qv) {
            qv = q_ok ? __ldg((const float2 *) qptr) : make_float2(0.0f, 0.0f);
        };
        auto store_q = [&](int buf, float2 qv) {
            qm.Qs[buf][qk_off + 0][q_row] = qv.x;
            qm.Qs[buf][qk_off + 1][q_row] = qv.y;
        };
        auto store_k_lo = [&](int buf, uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint32_t dh) {
            if (my_k_row != nullptr) {
                const float d = __half2float(__ushort_as_half((uint16_t) dh));
                const float neg = -2056.0f * d;
                float v[8] = {
                    idx_q4_nib12_to_f32(k0 << 12, d, neg), idx_q4_nib12_to_f32(k0 << 4, d, neg),
                    idx_q4_nib12_to_f32(k1 << 12, d, neg), idx_q4_nib12_to_f32(k1 << 4, d, neg),
                    idx_q4_nib12_to_f32(k2 << 12, d, neg), idx_q4_nib12_to_f32(k2 << 4, d, neg),
                    idx_q4_nib12_to_f32(k3 << 12, d, neg), idx_q4_nib12_to_f32(k3 << 4, d, neg)
                };
                if constexpr (F16K) {
#pragma unroll
                    for (int l = 0; l < 8; l += 2) {
                        const float2 fv = __half22float2(__floats2half2_rn(v[l], v[l + 1]));
                        v[l] = fv.x; v[l + 1] = fv.y;
                    }
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = v[l]; }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = 0.0f; }
            }
        };
        auto store_k_hi = [&](int buf, uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint32_t dh) {
            if (my_k_row != nullptr) {
                const float d = __half2float(__ushort_as_half((uint16_t) dh));
                const float neg = -2056.0f * d;
                float v[8] = {
                    idx_q4_nib12_to_f32(k0 << 8, d, neg), idx_q4_nib12_to_f32(k0, d, neg),
                    idx_q4_nib12_to_f32(k1 << 8, d, neg), idx_q4_nib12_to_f32(k1, d, neg),
                    idx_q4_nib12_to_f32(k2 << 8, d, neg), idx_q4_nib12_to_f32(k2, d, neg),
                    idx_q4_nib12_to_f32(k3 << 8, d, neg), idx_q4_nib12_to_f32(k3, d, neg)
                };
                if constexpr (F16K) {
#pragma unroll
                    for (int l = 0; l < 8; l += 2) {
                        const float2 fv = __half22float2(__floats2half2_rn(v[l], v[l + 1]));
                        v[l] = fv.x; v[l + 1] = fv.y;
                    }
                }
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = v[l]; }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = 0.0f; }
            }
        };

        auto gemm_step = [&](int cur, float (&acc_h)[4][4]) {
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const float4 qr = *(const float4 *) &qm.Qs[cur][kk][m_lo];
                const float4 kr = *(const float4 *) &sm.Ks[cur][kk][n_lo];
                acc_h[0][0] = fmaf(qr.x, kr.x, acc_h[0][0]);
                acc_h[0][1] = fmaf(qr.x, kr.y, acc_h[0][1]);
                acc_h[0][2] = fmaf(qr.x, kr.z, acc_h[0][2]);
                acc_h[0][3] = fmaf(qr.x, kr.w, acc_h[0][3]);
                acc_h[1][0] = fmaf(qr.y, kr.x, acc_h[1][0]);
                acc_h[1][1] = fmaf(qr.y, kr.y, acc_h[1][1]);
                acc_h[1][2] = fmaf(qr.y, kr.z, acc_h[1][2]);
                acc_h[1][3] = fmaf(qr.y, kr.w, acc_h[1][3]);
                acc_h[2][0] = fmaf(qr.z, kr.x, acc_h[2][0]);
                acc_h[2][1] = fmaf(qr.z, kr.y, acc_h[2][1]);
                acc_h[2][2] = fmaf(qr.z, kr.z, acc_h[2][2]);
                acc_h[2][3] = fmaf(qr.z, kr.w, acc_h[2][3]);
                acc_h[3][0] = fmaf(qr.w, kr.x, acc_h[3][0]);
                acc_h[3][1] = fmaf(qr.w, kr.y, acc_h[3][1]);
                acc_h[3][2] = fmaf(qr.w, kr.z, acc_h[3][2]);
                acc_h[3][3] = fmaf(qr.w, kr.w, acc_h[3][3]);
            }
        };

        float acc_sum[4][4] = { { 0.0f } };
        float acc_h[4][4]   = { { 0.0f } };
        uint32_t pk0, pk1, pk2, pk3, pdh;
        float2 pqv;
        const char * q_h_base = (const char *) Q + (int64_t) (start_batch + q_row) * nbq2 + (size_t) qk_off * 4;

        prefetch_k(0, pk0, pk1, pk2, pk3, pdh);
        prefetch_q(q_h_base, pqv);
        store_k_lo(0, pk0, pk1, pk2, pk3, pdh);
        store_q(0, pqv);
        __syncthreads();

#pragma unroll 1
        for (int sp = 0; sp < 15; ++sp) {
            const int blk = sp & 3;
            prefetch_q(q_h_base + blk * 128 + 64, pqv);
            asm volatile("" : "+f"(pqv.x), "+f"(pqv.y));
            gemm_step(0, acc_h);
            store_k_hi(1, pk0, pk1, pk2, pk3, pdh);
            store_q(1, pqv);
            __syncthreads();

            const int nblk = (sp + 1) & 3;
            if (nblk == 0) { q_h_base += nbq1; }
            prefetch_k(nblk, pk0, pk1, pk2, pk3, pdh);
            prefetch_q(q_h_base + nblk * 128, pqv);
            asm volatile("" : "+r"(pdh), "+r"(pk0), "+r"(pk1), "+r"(pk2), "+r"(pk3), "+f"(pqv.x), "+f"(pqv.y));
            gemm_step(1, acc_h);
            if (blk == 3) {
                const int h = sp >> 2;
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const float wh = w_shared[h][m_lo + tm];
#pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        acc_sum[tm][tn] += fmaxf(acc_h[tm][tn], 0.0f) * wh;
                        acc_h[tm][tn] = 0.0f;
                    }
                }
            }
            store_k_lo(0, pk0, pk1, pk2, pk3, pdh);
            store_q(0, pqv);
            __syncthreads();
        }
        prefetch_q(q_h_base + 3 * 128 + 64, pqv);
        asm volatile("" : "+f"(pqv.x), "+f"(pqv.y));
        gemm_step(0, acc_h);
        store_k_hi(1, pk0, pk1, pk2, pk3, pdh);
        store_q(1, pqv);
        __syncthreads();

        gemm_step(1, acc_h);
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const float wh = w_shared[3][m_lo + tm];
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                acc_sum[tm][tn] += fmaxf(acc_h[tm][tn], 0.0f) * wh;
            }
        }
        __syncthreads();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            *(float4 *) &sm.s_sc[m_lo + tm][n_lo] =
                make_float4(acc_sum[tm][0], acc_sum[tm][1], acc_sum[tm][2], acc_sum[tm][3]);
        }
        __syncthreads();

#pragma unroll 1
        for (int t0 = 0; t0 < BM; t0 += 8) {
            const int tl_t = t0 + wid;
            const bool t_ok = tl_t < valid_t;
            const int i_b = start_batch + tl_t;
            const int nv_t = (M_COMPACT && t_ok) ? __ldg((const int32_t *) M + i_b) : 0;
            if (M_COMPACT && (!t_ok || (start_kv >= nv_t && start_kv >= 512))) {
                continue;
            }
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_b * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_b * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_off = lane + j * 32;
                const int col   = start_kv + k_off;
                bool accept = false;
                uint32_t key = 0u;
                if (t_ok && k_off < valid_k && (!M_COMPACT || col < nv_t || col < 512)) {
                    if constexpr (M_COMPACT) {
                        key = (col < nv_t) ? idx_f2ord(sm.s_sc[tl_t][k_off]) : idx_f2ord(-INFINITY);
                    } else {
                        const float mv = __half2float(__ushort_as_half(__ldcs(m_base + col)));
                        key = idx_f2ord(sm.s_sc[tl_t][k_off] + mv);
                    }
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (lane == 0) { base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma)); }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = col;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t c_lane = (lane < valid_t) ? s_cnt[lane] : 0u;
        const uint32_t lim_lane = (lane < valid_t && s_full[lane] != 0u) ? FLUSH_AT : (uint32_t) flush_init;
        uint32_t need_fl = __ballot_sync(0xFFFFFFFFu, (lane < valid_t) && (c_lane >= lim_lane));
        while (need_fl != 0u) {
            const int t = __ffs(need_fl) - 1;
            need_fl &= need_fl - 1u;
            const int i_batch = start_batch + t;
            const uint32_t new_th = idx_flush_top512_v3<CACHE_KEYS>(
                cand_keys + (size_t) i_batch * BUF_CAP,
                cand_cols + (size_t) i_batch * BUF_CAP,
                s_cnt[t], n_kv,
                qm.t.tmp_key, qm.t.tmp_col, sm.fl.s_hist, sm.fl.s_keys, s_warp,
                s_b, s_need, s_c, s_opos, false, true);
            if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = 512u; s_full[t] = 1u; }
            __syncthreads();
        }
    }

    const bool kpool4_ok = (kpool == 4) &&
        ((uintptr_t(top_k_out) & 15u) == 0u) &&
        ((uintptr_t(rows_out)  & 15u) == 0u) &&
        ((uintptr_t(mask_out)  & 7u)  == 0u) &&
        ((uintptr_t(pool_idxs) & 15u) == 0u) &&
        ((n_rows & 3) == 0);

    for (int t = 0; t < valid_t; ++t) {
        const int i_batch = start_batch + t;
        uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
        int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;
        const uint32_t cnt_t = s_cnt[t];
        if (cnt_t > 512u) {
            idx_flush_top512_v3<CACHE_KEYS>(bk, bc, cnt_t, n_kv,
                qm.t.tmp_key, qm.t.tmp_col, sm.fl.s_hist, sm.fl.s_keys, s_warp,
                s_b, s_need, s_c, s_opos, true, false);
        } else {
            for (int i = tid; i < 512; i += 256) {
                const bool ok = (uint32_t) i < cnt_t;
                qm.t.tmp_key[i] = ok ? bk[i] : 0u;
                qm.t.tmp_col[i] = ok ? bc[i] : 0;
            }
            __syncthreads();
        }
        int32_t  * tk = top_k_out + (size_t) i_batch * 512;
        int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
        uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
        const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
        if (kpool4_ok) {
            if (tid < 128) {
                __stcs((int4 *) tk + tid, *(const int4 *) &qm.t.tmp_col[tid * 4]);
            }
            for (int p = tid; p < 512; p += 256) {
                int4 rv = make_int4(-1, -1, -1, -1);
                uint2 mv = make_uint2(0xFC00FC00u, 0xFC00FC00u);
                if (qm.t.tmp_key[p] > live_thresh) {
                    const int4 pv = __ldg((const int4 *) (pool_idxs + (int64_t) qm.t.tmp_col[p] * 4));
                    const uint32_t l0 = (pv.x >= 0 && pv.x < n_kv_cells) ? 1u : 0u;
                    const uint32_t l1 = (pv.y >= 0 && pv.y < n_kv_cells) ? 1u : 0u;
                    const uint32_t l2 = (pv.z >= 0 && pv.z < n_kv_cells) ? 1u : 0u;
                    const uint32_t l3 = (pv.w >= 0 && pv.w < n_kv_cells) ? 1u : 0u;
                    rv.x = l0 ? pv.x : -1;
                    rv.y = l1 ? pv.y : -1;
                    rv.z = l2 ? pv.z : -1;
                    rv.w = l3 ? pv.w : -1;
                    mv.x = (l0 ? 0u : 0x0000FC00u) | (l1 ? 0u : 0xFC000000u);
                    mv.y = (l2 ? 0u : 0x0000FC00u) | (l3 ? 0u : 0xFC000000u);
                }
                __stcs((int4 *) (ro + p * 4), rv);
                __stcs((uint2 *) (mo + p * 4), mv);
            }
            for (int e = 2048 + tid; e < n_rows; e += 256) {
                int cell = -1;
                if (e < 2048 + n_tail) {
                    cell = __ldg(ti + (e - 2048));
                }
                const bool live = cell >= 0 && cell < n_kv_cells;
                __stcs(ro + e, live ? cell : -1);
                __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
            }
        } else {
            for (int i = tid; i < 512; i += 256) { __stcs(tk + i, qm.t.tmp_col[i]); }
            for (int e = tid; e < n_rows; e += 256) {
                int cell = -1;
                if (e < 512 * kpool) {
                    const int idx_top = e / kpool;
                    if (qm.t.tmp_key[idx_top] > live_thresh) {
                        cell = __ldg(pool_idxs + (int64_t) qm.t.tmp_col[idx_top] * kpool + (e % kpool));
                    }
                } else if (e < 512 * kpool + n_tail) {
                    cell = __ldg(ti + (e - 512 * kpool));
                }
                const bool live = cell >= 0 && cell < n_kv_cells;
                __stcs(ro + e, live ? cell : -1);
                __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
            }
        }
        __syncthreads();
    }
}

static bool ggml_cuda_idx_fused_topk_on() {
    static const bool on = getenv("GGML_CUDA_IDX_FUSED_TOPK") && atoi(getenv("GGML_CUDA_IDX_FUSED_TOPK")) != 0;
    return on;
}

// pf250: FTK_C2F
// Exact Q4_0 nibble unpack using bits 12..15 + exponent 0x45000000 (2048.0f).
static __device__ __forceinline__ float c2f_q4_nib12_to_f32(uint32_t x_at_12, float d, float neg2056d) {
    uint32_t bits;
    asm("lop3.b32 %0, %1, 0x0000F000, 0x45000000, 0xEA;" : "=r"(bits) : "r"(x_at_12));
    return fmaf(__uint_as_float(bits), d, neg2056d);
}

static __device__ __forceinline__ float c2f_load_q4_elem(const char * k_row, int b, int lane) {
    const char * bp = k_row + b * 18;
    const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
    const uint32_t byte = (uint32_t) __ldg((const uint8_t *) (bp + 2 + (lane & 15)));
    const uint32_t nib = (lane < 16) ? (byte & 0xFu) : (byte >> 4);
    return (float) ((int) nib - 8) * d;
}

static __device__ __forceinline__ void c2f_store_q4_block(char * dst_row, int b, int lane, float val) {
    float maxv = val;
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, maxv, o);
        const float oa = fabsf(om);
        if (oa > amax) { amax = oa; maxv = om; }
    }
    const half dh = __float2half_rn(maxv / -8.0f);
    const float d = __half2float(dh);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int xi = (int) (val * id + 8.5f);
    xi = (xi < 0) ? 0 : ((xi > 15) ? 15 : xi);
    const int xi_hi = __shfl_down_sync(0xFFFFFFFFu, xi, 16);
    char * bp = dst_row + b * 18;
    if (lane == 0) {
        *(uint16_t *) bp = __half_as_ushort(dh);
    }
    if (lane < 16) {
        *(uint8_t *) (bp + 2 + lane) = (uint8_t) ((xi & 0xF) | ((xi_hi & 0xF) << 4));
    }
}

// 1 warp per coarse group g (8 groups / 256-thread CTA); 2-pass keeps REG low (no kv[G][32] array).
template <int G, bool SVD>
static __global__ void ftk_c2f_build_coarse_q4_0_kernel(
        const char * __restrict__ K, const int32_t * __restrict__ slot,
        char * __restrict__ K_coarse, float * __restrict__ r_coarse,
        int n_kv, int n_grp, size_t nbk2) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wid;
    if (g >= n_grp) { return; }

    const int base_p = g * G;
    const int valid_g = min(G, n_kv - base_p);
    char * dst = K_coarse + (int64_t) g * 72;

    if constexpr (SVD) {
        // G == 2 Rank-1 SVD: sign bit of r_coarse encodes anti-correlation (dot(k0,k1) < 0).
        const char * k0_row = K + (int64_t) __ldg(slot + base_p) * nbk2;
        const char * k1_row = (valid_g > 1) ? (K + (int64_t) __ldg(slot + base_p + 1) * nbk2) : nullptr;
        float dot01 = 0.0f;
        if (k1_row != nullptr) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                dot01 = fmaf(c2f_load_q4_elem(k0_row, b, lane), c2f_load_q4_elem(k1_row, b, lane), dot01);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot01 += __shfl_xor_sync(0xFFFFFFFFu, dot01, o);
            }
        }
        const bool anti = (k1_row != nullptr) && (dot01 < 0.0f);
        float rp2 = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float v0 = c2f_load_q4_elem(k0_row, b, lane);
            const float v1 = (k1_row != nullptr) ? c2f_load_q4_elem(k1_row, b, lane) : v0;
            const float u  = anti ? (0.5f * (v0 - v1)) : (0.5f * (v0 + v1));
            const float df = anti ? (0.5f * (v0 + v1)) : (0.5f * (v0 - v1));
            c2f_store_q4_block(dst, b, lane, u);
            rp2 = fmaf(df, df, rp2);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            rp2 += __shfl_xor_sync(0xFFFFFFFFu, rp2, o);
        }
        if (lane == 0) {
            // -0.0f guard under -use_fast_math: ensure anti-corr exact cancellation stays < 0.0f.
            r_coarse[g] = anti ? -fmaxf(sqrtf(rp2), 1e-12f) : sqrtf(rp2);
        }
    } else {
        const float inv_vg = 1.0f / (float) valid_g;
        float mv[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < G; ++s) {
                if (s < valid_g) {
                    const char * k_row = K + (int64_t) __ldg(slot + base_p + s) * nbk2;
                    sum += c2f_load_q4_elem(k_row, b, lane);
                }
            }
            mv[b] = sum * inv_vg;
            c2f_store_q4_block(dst, b, lane, mv[b]);
        }
        float rp2[G];
#pragma unroll
        for (int s = 0; s < G; ++s) { rp2[s] = 0.0f; }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int s = 0; s < G; ++s) {
                if (s < valid_g) {
                    const char * k_row = K + (int64_t) __ldg(slot + base_p + s) * nbk2;
                    const float df = c2f_load_q4_elem(k_row, b, lane) - mv[b];
                    rp2[s] = fmaf(df, df, rp2[s]);
                }
            }
        }
        float rmax = 0.0f;
#pragma unroll
        for (int s = 0; s < G; ++s) {
            float v = rp2[s];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
            }
            rmax = fmaxf(rmax, v);
        }
        if (lane == 0) {
            r_coarse[g] = sqrtf(rmax);
        }
    }
}

// Exact top-M (M in {512, 1024}, lowest column wins ties) reusing caller's sm.fl (8192 + 8*M B).
template <int M_CAP>
static __device__ __forceinline__ uint32_t ftk_c2f_flush_topM(
        uint32_t * buf_key, int32_t * buf_col, uint32_t cnt, int n_grp,
        uint32_t * tmp_key, int32_t * tmp_col, uint32_t s_hist[8][256], uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_need, uint32_t & s_c, uint32_t & s_opos,
        bool is_final) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = (1u << lane) - 1u;
    uint32_t prefix = 0u, mask = 0u, rem_need = (uint32_t) M_CAP, last_c = cnt;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) { s_hist[w][tid] = 0u; }
        __syncthreads();
        for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
            const uint32_t key = buf_key[i];
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[wid][(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t sum = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) { sum += s_hist[w][tid]; }
        s_hist[0][tid] = sum;
        __syncthreads();
        idx_sel_desc256<256>(s_hist[0], rem_need, s_warp, s_b, s_need, s_c);
        prefix  |= s_b << shift;
        mask    |= 0xFFu << shift;
        rem_need = s_need;
        last_c   = s_c;
        __syncthreads();
        if (is_final && rem_need == last_c) { break; }
    }
    const uint32_t thresh = prefix;
    if (tid == 0) { s_opos = 0u; }
    __syncthreads();
    auto warp_emit = [&](bool take, uint32_t k, int32_t c) {
        const uint32_t ma = __ballot_sync(0xFFFFFFFFu, take);
        if (ma != 0u) {
            uint32_t base = 0u;
            if (lane == 0) { base = atomicAdd(&s_opos, (uint32_t) __popc(ma)); }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                tmp_key[p] = k;
                tmp_col[p] = c;
            }
        }
    };
    if (last_c == rem_need) {
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? buf_key[i] : 0u;
            const bool take = in_b && k >= thresh;
            warp_emit(take, k, take ? buf_col[i] : 0);
        }
    } else {
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const uint32_t k = in_b ? buf_key[i] : 0u;
            const bool take = in_b && k > thresh;
            warp_emit(take, k, take ? buf_col[i] : 0);
        }
        __syncthreads();
        uint32_t col_prefix = 0u, col_mask = 0u, col_need = rem_need;
        const int start_cs = (n_grp <= 65536) ? 8 : 24;
        for (int cs = start_cs; cs >= 0; cs -= 8) {
#pragma unroll
            for (int w = 0; w < 8; ++w) { s_hist[w][tid] = 0u; }
            __syncthreads();
            for (uint32_t i = (uint32_t) tid; i < cnt; i += 256u) {
                if (buf_key[i] == thresh) {
                    const uint32_t c = (uint32_t) buf_col[i];
                    if ((c & col_mask) == col_prefix) {
                        atomicAdd(&s_hist[wid][(c >> cs) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t sum = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) { sum += s_hist[w][tid]; }
            s_hist[0][tid] = sum;
            __syncthreads();
            idx_sel_asc256<256>(s_hist[0], col_need, s_warp, s_b, s_need);
            col_prefix |= s_b << cs;
            col_mask   |= 0xFFu << cs;
            col_need    = s_need;
            __syncthreads();
        }
        const uint32_t col_thresh = col_prefix;
        for (uint32_t base_i = 0u; base_i < cnt; base_i += 256u) {
            const uint32_t i = base_i + (uint32_t) tid;
            const bool in_b = i < cnt;
            const bool take = in_b && buf_key[i] == thresh && (uint32_t) buf_col[i] <= col_thresh;
            warp_emit(take, thresh, take ? buf_col[i] : 0);
        }
    }
    __syncthreads();
    for (int i = tid; i < M_CAP; i += 256) {
        buf_key[i] = tmp_key[i];
        buf_col[i] = tmp_col[i];
    }
    __syncthreads();
    return thresh;
}

// Stage-1 coarse GEMM scoring contiguous Q4_0 K_coarse[n_grp, 72 B] using v4.2 2-step pipeline.
template <int G, int M_CAP, int BUF_CAP, bool M_COMPACT, bool USE_CS, bool SVD>
__launch_bounds__(256, 3)
static __global__ void ftk_c2f_stage1_gemm_kernel(
        const float * __restrict__ Q, const char * __restrict__ K_coarse,
        const float * __restrict__ r_coarse,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int n_batch, int n_kv, int n_grp,
        size_t nbq1, size_t nbq2, size_t nbw1, size_t nbm1,
        float alpha) {
    constexpr int BM = 32, BN = 128, BK = 16, N_HEAD = 4;
    constexpr int QS_STR = 36;
    constexpr int KS_STR = 132;
    constexpr uint32_t FLUSH_AT = (uint32_t) (BUF_CAP - BN);

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 2;
    const int wn   = wid & 3;
    const int lm   = lane >> 3;
    const int ln   = lane & 7;
    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    const int start_batch = blockIdx.x * BM;
    const int valid_t     = max(0, min(BM, n_batch - start_batch));

    __shared__ union __align__(16) {
        float Ks[2][BK][KS_STR];       // 16896 B
        float s_sc[BM][BN];            // 16384 B
        struct {
            uint32_t tmp_key[M_CAP];   //  4096 B @M=1024
            int32_t  tmp_col[M_CAP];   //  4096 B @M=1024
            uint32_t s_hist[8][256];   //  8192 B (total 16384 B <= 16896 B)
        } fl;
    } sm;
    __shared__ float    Qs[2][BK][QS_STR]; // 4608 B
    __shared__ float    w_shared[N_HEAD][BM];
    __shared__ float    rg_shared[BN];     //  512 B
    __shared__ float    qn_shared[USE_CS ? N_HEAD : 1][USE_CS ? BM : 1]; // 512 B when USE_CS
    __shared__ uint32_t s_thresh[BM];
    __shared__ uint32_t s_cnt[BM];
    __shared__ uint8_t  s_full[BM];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    if (tid < N_HEAD * BM) {
        const int h = tid / BM;
        const int t = tid % BM;
        w_shared[h][t] = (t < valid_t) ?
            __ldg((const float *) ((const char *) W + (int64_t) (start_batch + t) * nbw1) + h) : 0.0f;
    }
    if (tid < BM) {
        s_thresh[tid] = 0u;
        s_cnt[tid]    = 0u;
        s_full[tid]   = 0u;
    }
    if constexpr (USE_CS) {
        // 128 (h, t) pairs across 256 threads (2 threads per pair, 64 floats each).
        const int pair = tid >> 1;
        const int half_id = tid & 1;
        const int h = pair >> 5;
        const int t = pair & 31;
        float ss = 0.0f;
        if (t < valid_t) {
            const float2 * qp = (const float2 *) ((const char *) Q + (int64_t) (start_batch + t) * nbq2 + (int64_t) h * nbq1) + half_id * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float2 qv = __ldg(qp + i);
                ss = fmaf(qv.x, qv.x, ss);
                ss = fmaf(qv.y, qv.y, ss);
            }
        }
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        if (half_id == 0) {
            qn_shared[h][t] = (t < valid_t) ? (alpha * sqrtf(ss)) : 0.0f;
        }
    }
    __syncthreads();

    const int r_k    = tid & 127;
    const int ak_k   = (tid >> 7) * 8;
    const int q_row  = tid >> 3;
    const int qk_off = (tid & 7) * 2;
    const bool q_ok  = q_row < valid_t;
    const char * Q_row_base = (const char *) Q + (int64_t) (start_batch + q_row) * nbq2 + (size_t) qk_off * 4;
    const int qp_byte_off = 2 + ak_k;
    const uint32_t lane_lt = (1u << lane) - 1u;

    for (int start_g = 0; start_g < n_grp; start_g += BN) {
        const int valid_g = min(BN, n_grp - start_g);
        const char * my_k_row = (r_k < valid_g) ? (K_coarse + (int64_t) (start_g + r_k) * 72) : nullptr;
        if (tid < BN) {
            rg_shared[tid] = (tid < valid_g) ? __ldg(r_coarse + start_g + tid) : 0.0f;
        }

        auto prefetch_k = [&](int blk_i, uint32_t & k0, uint32_t & k1, uint32_t & k2, uint32_t & k3, uint32_t & dh) {
            if (my_k_row != nullptr) {
                const char * bp = my_k_row + blk_i * 18;
                dh = (uint32_t) __ldg((const uint16_t *) bp);
                const uint16_t * qp = (const uint16_t *) (bp + qp_byte_off);
                k0 = (uint32_t) __ldg(qp + 0);
                k1 = (uint32_t) __ldg(qp + 1);
                k2 = (uint32_t) __ldg(qp + 2);
                k3 = (uint32_t) __ldg(qp + 3);
            } else {
                dh = 0u; k0 = 0u; k1 = 0u; k2 = 0u; k3 = 0u;
            }
        };
        auto prefetch_q = [&](const char * qptr, float2 & qv) {
            qv = q_ok ? __ldg((const float2 *) qptr) : make_float2(0.0f, 0.0f);
        };
        auto store_q = [&](int buf, float2 qv) {
            Qs[buf][qk_off + 0][q_row] = qv.x;
            Qs[buf][qk_off + 1][q_row] = qv.y;
        };
        auto store_k_lo = [&](int buf, uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint32_t dh, float & d_out, float & neg_out) {
            if (my_k_row != nullptr) {
                const float d = __half2float(__ushort_as_half((uint16_t) dh));
                const float neg = -2056.0f * d;
                d_out = d; neg_out = neg;
                sm.Ks[buf][ak_k + 0][r_k] = c2f_q4_nib12_to_f32(k0 << 12, d, neg);
                sm.Ks[buf][ak_k + 1][r_k] = c2f_q4_nib12_to_f32(k0 << 4,  d, neg);
                sm.Ks[buf][ak_k + 2][r_k] = c2f_q4_nib12_to_f32(k1 << 12, d, neg);
                sm.Ks[buf][ak_k + 3][r_k] = c2f_q4_nib12_to_f32(k1 << 4,  d, neg);
                sm.Ks[buf][ak_k + 4][r_k] = c2f_q4_nib12_to_f32(k2 << 12, d, neg);
                sm.Ks[buf][ak_k + 5][r_k] = c2f_q4_nib12_to_f32(k2 << 4,  d, neg);
                sm.Ks[buf][ak_k + 6][r_k] = c2f_q4_nib12_to_f32(k3 << 12, d, neg);
                sm.Ks[buf][ak_k + 7][r_k] = c2f_q4_nib12_to_f32(k3 << 4,  d, neg);
            } else {
                d_out = 0.0f; neg_out = 0.0f;
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = 0.0f; }
            }
        };
        auto store_k_hi = [&](int buf, uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, float d, float neg) {
            if (my_k_row != nullptr) {
                sm.Ks[buf][ak_k + 0][r_k] = c2f_q4_nib12_to_f32(k0 << 8, d, neg);
                sm.Ks[buf][ak_k + 1][r_k] = c2f_q4_nib12_to_f32(k0,      d, neg);
                sm.Ks[buf][ak_k + 2][r_k] = c2f_q4_nib12_to_f32(k1 << 8, d, neg);
                sm.Ks[buf][ak_k + 3][r_k] = c2f_q4_nib12_to_f32(k1,      d, neg);
                sm.Ks[buf][ak_k + 4][r_k] = c2f_q4_nib12_to_f32(k2 << 8, d, neg);
                sm.Ks[buf][ak_k + 5][r_k] = c2f_q4_nib12_to_f32(k2,      d, neg);
                sm.Ks[buf][ak_k + 6][r_k] = c2f_q4_nib12_to_f32(k3 << 8, d, neg);
                sm.Ks[buf][ak_k + 7][r_k] = c2f_q4_nib12_to_f32(k3,      d, neg);
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) { sm.Ks[buf][ak_k + l][r_k] = 0.0f; }
            }
        };
        auto gemm_step = [&](int cur, float (&acc_h)[4][4]) {
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const float4 qr = *(const float4 *) &Qs[cur][kk][m_lo];
                const float4 kr = *(const float4 *) &sm.Ks[cur][kk][n_lo];
                acc_h[0][0] = fmaf(qr.x, kr.x, acc_h[0][0]); acc_h[0][1] = fmaf(qr.x, kr.y, acc_h[0][1]);
                acc_h[0][2] = fmaf(qr.x, kr.z, acc_h[0][2]); acc_h[0][3] = fmaf(qr.x, kr.w, acc_h[0][3]);
                acc_h[1][0] = fmaf(qr.y, kr.x, acc_h[1][0]); acc_h[1][1] = fmaf(qr.y, kr.y, acc_h[1][1]);
                acc_h[1][2] = fmaf(qr.y, kr.z, acc_h[1][2]); acc_h[1][3] = fmaf(qr.y, kr.w, acc_h[1][3]);
                acc_h[2][0] = fmaf(qr.z, kr.x, acc_h[2][0]); acc_h[2][1] = fmaf(qr.z, kr.y, acc_h[2][1]);
                acc_h[2][2] = fmaf(qr.z, kr.z, acc_h[2][2]); acc_h[2][3] = fmaf(qr.z, kr.w, acc_h[2][3]);
                acc_h[3][0] = fmaf(qr.w, kr.x, acc_h[3][0]); acc_h[3][1] = fmaf(qr.w, kr.y, acc_h[3][1]);
                acc_h[3][2] = fmaf(qr.w, kr.z, acc_h[3][2]); acc_h[3][3] = fmaf(qr.w, kr.w, acc_h[3][3]);
            }
        };
        auto head_accum = [&](int h, float (&acc_h)[4][4], float (&acc_sum)[4][4], bool reset) {
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const float wh = w_shared[h][m_lo + tm];
                const float qnh = USE_CS ? qn_shared[h][m_lo + tm] : 0.0f;
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    const float rv = rg_shared[n_lo + tn];
                    float s;
                    if constexpr (SVD) {
                        const float a = acc_h[tm][tn];
                        s = (rv < 0.0f) ? fabsf(a) : fmaxf(a, 0.0f);
                        if constexpr (USE_CS) { s = fmaf(qnh, fabsf(rv), s); }
                    } else if constexpr (USE_CS) {
                        s = fmaxf(fmaf(qnh, rv, acc_h[tm][tn]), 0.0f);
                    } else {
                        s = fmaxf(acc_h[tm][tn], 0.0f);
                    }
                    acc_sum[tm][tn] = fmaf(s, wh, acc_sum[tm][tn]);
                    if (reset) { acc_h[tm][tn] = 0.0f; }
                }
            }
        };

        float acc_sum[4][4] = { { 0.0f } };
        float acc_h[4][4]   = { { 0.0f } };
        uint32_t pk0, pk1, pk2, pk3, pdh;
        float cur_d, cur_neg;
        float2 pqv;
        const char * q_h_base = Q_row_base;

        prefetch_k(0, pk0, pk1, pk2, pk3, pdh);
        prefetch_q(q_h_base, pqv);
        store_k_lo(0, pk0, pk1, pk2, pk3, pdh, cur_d, cur_neg);
        store_q(0, pqv);
        __syncthreads();

#pragma unroll 1
        for (int sp = 0; sp < 15; ++sp) {
            const int blk = sp & 3;
            prefetch_q(q_h_base + blk * 128 + 64, pqv);
            asm volatile("" : "+f"(pqv.x), "+f"(pqv.y));
            gemm_step(0, acc_h);
            store_k_hi(1, pk0, pk1, pk2, pk3, cur_d, cur_neg);
            store_q(1, pqv);
            __syncthreads();

            const int nblk = (sp + 1) & 3;
            if (nblk == 0) { q_h_base += nbq1; }
            prefetch_k(nblk, pk0, pk1, pk2, pk3, pdh);
            prefetch_q(q_h_base + nblk * 128, pqv);
            asm volatile("" : "+r"(pdh), "+r"(pk0), "+r"(pk1), "+r"(pk2), "+r"(pk3), "+f"(pqv.x), "+f"(pqv.y));
            gemm_step(1, acc_h);
            if (blk == 3) { head_accum(sp >> 2, acc_h, acc_sum, true); }
            store_k_lo(0, pk0, pk1, pk2, pk3, pdh, cur_d, cur_neg);
            store_q(0, pqv);
            __syncthreads();
        }
        prefetch_q(q_h_base + 3 * 128 + 64, pqv);
        asm volatile("" : "+f"(pqv.x), "+f"(pqv.y));
        gemm_step(0, acc_h);
        store_k_hi(1, pk0, pk1, pk2, pk3, cur_d, cur_neg);
        store_q(1, pqv);
        __syncthreads();

        gemm_step(1, acc_h);
        head_accum(3, acc_h, acc_sum, false);
        __syncthreads();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            *(float4 *) &sm.s_sc[m_lo + tm][n_lo] =
                make_float4(acc_sum[tm][0], acc_sum[tm][1], acc_sum[tm][2], acc_sum[tm][3]);
        }
        __syncthreads();

#pragma unroll 1
        for (int t0 = 0; t0 < BM; t0 += 8) {
            const int tl_t = t0 + wid;
            const bool t_ok = tl_t < valid_t;
            const int i_b = start_batch + tl_t;
            const uint32_t th = t_ok ? s_thresh[tl_t] : 0xFFFFFFFFu;
            const bool full   = t_ok && (s_full[tl_t] != 0u);
            const uint16_t * m_base = (!M_COMPACT && t_ok) ?
                (const uint16_t *) ((const char *) M + (int64_t) i_b * nbm1) : nullptr;
            const int g_nv = (M_COMPACT && t_ok) ? ((__ldg((const int32_t *) M + i_b) + G - 1) / G) : 0;
            uint32_t * bk = t_ok ? cand_keys + (size_t) i_b * BUF_CAP : nullptr;
            int32_t  * bc = t_ok ? cand_cols + (size_t) i_b * BUF_CAP : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g_off = lane + j * 32;
                const int gcol  = start_g + g_off;
                bool accept = false;
                uint32_t key = 0u;
                if (t_ok && g_off < valid_g) {
                    if constexpr (M_COMPACT) {
                        key = (gcol < g_nv) ? idx_f2ord(sm.s_sc[tl_t][g_off]) : idx_f2ord(-INFINITY);
                    } else {
                        float mv = -INFINITY;
                        const int p0 = gcol * G;
#pragma unroll
                        for (int s = 0; s < G; ++s) {
                            if (p0 + s < n_kv) {
                                mv = fmaxf(mv, __half2float(__ushort_as_half(__ldcs(m_base + p0 + s))));
                            }
                        }
                        key = idx_f2ord(sm.s_sc[tl_t][g_off] + mv);
                    }
                    accept = full ? (key > th) : true;
                }
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu, accept);
                if (ma != 0u) {
                    uint32_t base = 0u;
                    if (lane == 0) { base = atomicAdd(&s_cnt[tl_t], (uint32_t) __popc(ma)); }
                    base = __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (accept) {
                        const uint32_t p = base + (uint32_t) __popc(ma & lane_lt);
                        bk[p] = key;
                        bc[p] = gcol;
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid_t; ++t) {
            if (s_cnt[t] >= FLUSH_AT) {
                const int i_batch = start_batch + t;
                const uint32_t new_th = ftk_c2f_flush_topM<M_CAP>(
                    cand_keys + (size_t) i_batch * BUF_CAP,
                    cand_cols + (size_t) i_batch * BUF_CAP,
                    s_cnt[t], n_grp,
                    sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_hist, s_warp,
                    s_b, s_need, s_c, s_opos, false);
                if (tid == 0) { s_thresh[t] = new_th; s_cnt[t] = (uint32_t) M_CAP; s_full[t] = 1u; }
                __syncthreads();
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        if (s_cnt[t] > (uint32_t) M_CAP) {
            const int i_batch = start_batch + t;
            ftk_c2f_flush_topM<M_CAP>(
                cand_keys + (size_t) i_batch * BUF_CAP,
                cand_cols + (size_t) i_batch * BUF_CAP,
                s_cnt[t], n_grp,
                sm.fl.tmp_key, sm.fl.tmp_col, sm.fl.s_hist, s_warp,
                s_b, s_need, s_c, s_opos, true);
        }
    }
}

// Stage-2 exact fine scoring over M_CAP * G candidate pools + exact top-512 + qsa_list output.
// Reads s_grp[M_CAP] from cand_cols into SMEM first, then reuses cand_keys/cand_cols in-place.
template <int G, int M_CAP, int BUF_CAP, bool M_COMPACT>
__launch_bounds__(256, 4)
static __global__ void ftk_c2f_stage2_refine_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ slot,
        const float * __restrict__ W, const half * __restrict__ M,
        uint32_t * __restrict__ cand_keys, int32_t * __restrict__ cand_cols,
        int32_t * __restrict__ top_k_out,
        const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail_idxs,
        int32_t * __restrict__ rows_out, uint16_t * __restrict__ mask_out,
        int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1,
        int kpool, int n_tail, int n_rows, int n_kv_cells) {
    constexpr int N_FINE = M_CAP * G; // <= BUF_CAP (4096)
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int i_batch = blockIdx.x;
    const uint32_t live_thresh = idx_f2ord(-1e30f);

    __shared__ int32_t  s_grp[M_CAP];      // 4096 B @M=1024
    __shared__ float    s_q[4][128];       // 2048 B
    __shared__ float    s_w[4];
    __shared__ uint32_t s_tmp_key[512];    // 2048 B
    __shared__ int32_t  s_tmp_col[512];    // 2048 B
    __shared__ uint32_t s_hist[8][256];    // 8192 B (total ~18496 B -> 4 CTAs/SM)
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_b, s_need, s_c, s_opos;

    uint32_t * bk = cand_keys + (size_t) i_batch * BUF_CAP;
    int32_t  * bc = cand_cols + (size_t) i_batch * BUF_CAP;

    for (int i = tid; i < M_CAP; i += 256) { s_grp[i] = bc[i]; }
    for (int i = tid; i < 512; i += 256) {
        const int h = i >> 7;
        const int d = i & 127;
        s_q[h][d] = __ldg((const float *) ((const char *) Q + (int64_t) i_batch * nbq2 + (int64_t) h * nbq1) + d);
    }
    if (tid < 4) {
        s_w[tid] = __ldg((const float *) ((const char *) W + (int64_t) i_batch * nbw1) + tid);
    }
    __syncthreads();

    const int nv_t = M_COMPACT ? __ldg((const int32_t *) M + i_batch) : n_kv;
    const uint16_t * m_base = M_COMPACT ? nullptr : (const uint16_t *) ((const char *) M + (int64_t) i_batch * nbm1);

    for (int fp = wid; fp < N_FINE; fp += 8) {
        const int g   = s_grp[fp / G];
        const int col = g * G + (fp % G);
        const bool valid_col = (col >= 0 && col < n_kv) && (!M_COMPACT || col < nv_t);
        if (valid_col) {
            const char * k_row = K + (int64_t) __ldg(slot + col) * nbk2;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float kv = c2f_load_q4_elem(k_row, b, lane);
                const int d = b * 32 + lane;
                dot0 = fmaf(s_q[0][d], kv, dot0);
                dot1 = fmaf(s_q[1][d], kv, dot1);
                dot2 = fmaf(s_q[2][d], kv, dot2);
                dot3 = fmaf(s_q[3][d], kv, dot3);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot0 += __shfl_xor_sync(0xFFFFFFFFu, dot0, o);
                dot1 += __shfl_xor_sync(0xFFFFFFFFu, dot1, o);
                dot2 += __shfl_xor_sync(0xFFFFFFFFu, dot2, o);
                dot3 += __shfl_xor_sync(0xFFFFFFFFu, dot3, o);
            }
            if (lane == 0) {
                float sc = fmaxf(dot0, 0.0f) * s_w[0]
                         + fmaxf(dot1, 0.0f) * s_w[1]
                         + fmaxf(dot2, 0.0f) * s_w[2]
                         + fmaxf(dot3, 0.0f) * s_w[3];
                if constexpr (!M_COMPACT) {
                    sc += __half2float(__ushort_as_half(__ldcs(m_base + col)));
                }
                bk[fp] = idx_f2ord(sc);
                bc[fp] = col;
            }
        } else if (lane == 0) {
            bk[fp] = idx_f2ord(-INFINITY);
            bc[fp] = (col >= 0 && col < n_kv) ? col : (n_kv - 1);
        }
    }
    __syncthreads();

    if constexpr (N_FINE > 512) {
        idx_flush_top512_v2(bk, bc, (uint32_t) N_FINE, n_kv,
                            s_tmp_key, s_tmp_col, s_hist, s_warp,
                            s_b, s_need, s_c, s_opos, true);
    }

    int32_t  * tk = top_k_out + (size_t) i_batch * 512;
    int32_t  * ro = rows_out  + (size_t) i_batch * n_rows;
    uint16_t * mo = mask_out  + (size_t) i_batch * n_rows;
    const int32_t * ti = tail_idxs + (size_t) i_batch * n_tail;
    const bool kpool4_ok = (kpool == 4) &&
        ((uintptr_t(top_k_out) & 15u) == 0u) &&
        ((uintptr_t(rows_out)  & 15u) == 0u) &&
        ((uintptr_t(mask_out)  & 7u)  == 0u) &&
        ((uintptr_t(pool_idxs) & 15u) == 0u) &&
        ((n_rows & 3) == 0);
    if (kpool4_ok) {
        if (tid < 128) {
            __stcs((int4 *) tk + tid, *(const int4 *) &bc[tid * 4]);
        }
        for (int p = tid; p < 512; p += 256) {
            int4 rv = make_int4(-1, -1, -1, -1);
            uint2 mv = make_uint2(0xFC00FC00u, 0xFC00FC00u);
            if (bk[p] > live_thresh) {
                const int4 pv = __ldg((const int4 *) (pool_idxs + (int64_t) bc[p] * 4));
                const uint32_t l0 = (pv.x >= 0 && pv.x < n_kv_cells) ? 1u : 0u;
                const uint32_t l1 = (pv.y >= 0 && pv.y < n_kv_cells) ? 1u : 0u;
                const uint32_t l2 = (pv.z >= 0 && pv.z < n_kv_cells) ? 1u : 0u;
                const uint32_t l3 = (pv.w >= 0 && pv.w < n_kv_cells) ? 1u : 0u;
                rv.x = l0 ? pv.x : -1; rv.y = l1 ? pv.y : -1;
                rv.z = l2 ? pv.z : -1; rv.w = l3 ? pv.w : -1;
                mv.x = (l0 ? 0u : 0x0000FC00u) | (l1 ? 0u : 0xFC000000u);
                mv.y = (l2 ? 0u : 0x0000FC00u) | (l3 ? 0u : 0xFC000000u);
            }
            __stcs((int4 *) (ro + p * 4), rv);
            __stcs((uint2 *) (mo + p * 4), mv);
        }
        for (int e = 2048 + tid; e < n_rows; e += 256) {
            int cell = (e < 2048 + n_tail) ? __ldg(ti + (e - 2048)) : -1;
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
    } else {
        for (int i = tid; i < 512; i += 256) { __stcs(tk + i, bc[i]); }
        for (int e = tid; e < n_rows; e += 256) {
            int cell = -1;
            if (e < 512 * kpool) {
                const int idx_top = e / kpool;
                if (bk[idx_top] > live_thresh) {
                    cell = __ldg(pool_idxs + (int64_t) bc[idx_top] * kpool + (e % kpool));
                }
            } else if (e < 512 * kpool + n_tail) {
                cell = __ldg(ti + (e - 512 * kpool));
            }
            const bool live = cell >= 0 && cell < n_kv_cells;
            __stcs(ro + e, live ? cell : -1);
            __stcs(mo + e, live ? (uint16_t) 0u : (uint16_t) 0xFC00u);
        }
    }
}

static bool ggml_cuda_idx_fused_topk_direct_want() {
    static const bool on = !getenv("GGML_CUDA_IDX_FUSED_TOPK_DIRECT") || atoi(getenv("GGML_CUDA_IDX_FUSED_TOPK_DIRECT")) != 0;
    return on;
}

static bool ggml_cuda_idx_fused_topk_skip_gather_want() {
    static const bool on = !getenv("GGML_CUDA_IDX_FUSED_TOPK_SKIP_GATHER") || atoi(getenv("GGML_CUDA_IDX_FUSED_TOPK_SKIP_GATHER")) != 0;
    return on;
}

static bool ggml_cuda_idx_fused_topk_table_ok(const ggml_tensor * k, const ggml_tensor * table, const ggml_tensor * slot, int n_kv) {
    if (table == nullptr || slot == nullptr) { return false; }
    const ggml_tensor * g = k;
    while (g != nullptr && (g->op == GGML_OP_RESHAPE || g->op == GGML_OP_VIEW)) { g = g->src[0]; }
    if (g == nullptr || g->op != GGML_OP_GET_ROWS || g->src[0] != table || g->src[1] != slot) { return false; }
    return table->type == GGML_TYPE_Q4_0 && table->ne[0] == 128 && table->ne[2] * table->ne[3] == 1 &&
           table->nb[0] == ggml_type_size(GGML_TYPE_Q4_0) && (table->nb[1] % 2) == 0 &&
           slot->type == GGML_TYPE_I32 && slot->nb[0] == sizeof(int32_t) &&
           ggml_is_contiguous(slot) && ggml_nelements(slot) == n_kv;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_idx_fused_topk_direct_ok(
        const ggml_tensor * idx_node,
        const ggml_tensor * top_k_node,
        const ggml_tensor * pool_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rows_node,
        const ggml_tensor * mask_node) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_idx_fused_topk_on() || !ggml_cuda_idx_fused_topk_direct_want() || !ggml_cuda_idx_fused_topk_skip_gather_want()) {
        return false;
    }
    const ggml_tensor * q = idx_node->src[0];
    const ggml_tensor * k = idx_node->src[1];
    const ggml_tensor * w = idx_node->src[2];
    const ggml_tensor * m = idx_node->src[3];
    const ggml_tensor * table = idx_node->src[4];
    const ggml_tensor * slot  = idx_node->src[5];
    if (!q || !k || !w || !m || !table || !slot || !top_k_node || !pool_node || !tail_node || !rows_node || !mask_node) {
        return false;
    }
    if (!q->data || !w->data || !m->data || !table->data || !slot->data ||
            !top_k_node->data || !pool_node->data || !tail_node->data || !rows_node->data || !mask_node->data) {
        return false;
    }
    const int n_embd   = (int) q->ne[0];
    const int n_head   = (int) q->ne[1];
    const int n_batch  = (int) q->ne[2];
    const int n_stream = (int) q->ne[3];
    const int n_kv     = (int) k->ne[2];
    const bool m_compact = ggml_cuda_idx_mask_is_compact(m, n_batch);
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !(m->type == GGML_TYPE_F16 || m_compact) ||
            (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_Q4_0)) {
        return false;
    }
    if (n_embd != 128 || n_head != 4 || n_stream != 1 || n_batch < 16 || n_kv < 512) {
        return false;
    }
    if (top_k_node->ne[0] != 512 || top_k_node->ne[1] != n_batch || !ggml_is_contiguous(top_k_node)) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || uintptr_t(q->data) % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 ||
            w->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) || m->ne[3] != 1 || w->ne[3] != 1 ||
            k->nb[0] != ggml_type_size(k->type)) {
        return false;
    }
    const int kpool  = (int) pool_node->ne[0];
    const int n_tail = (int) tail_node->ne[0];
    const int n_rows = (int) rows_node->ne[0];
    if (pool_node->ne[1] != n_kv || ggml_nelements(tail_node) != (int64_t) n_tail * n_batch ||
            rows_node->ne[1] != n_batch || ggml_nelements(rows_node) != (int64_t) n_rows * n_batch ||
            ggml_nelements(mask_node) != (int64_t) n_rows * n_batch || n_rows < 512 * kpool + n_tail) {
        return false;
    }
    return ggml_cuda_idx_fused_topk_table_ok(k, table, slot, n_kv);
#else
    GGML_UNUSED(idx_node); GGML_UNUSED(top_k_node); GGML_UNUSED(pool_node);
    GGML_UNUSED(tail_node); GGML_UNUSED(rows_node); GGML_UNUSED(mask_node);
    return false;
#endif
}

bool ggml_cuda_idx_fused_topk(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * idx_node,
        const ggml_tensor * top_k_node,
        const ggml_tensor * pool_node,
        const ggml_tensor * tail_node,
        ggml_tensor * rows_node,
        ggml_tensor * mask_node,
        int n_kv_cells) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_idx_fused_topk_on()) { return false; }
    const ggml_tensor * q = idx_node->src[0];
    const ggml_tensor * k = idx_node->src[1];
    const ggml_tensor * w = idx_node->src[2];
    const ggml_tensor * m = idx_node->src[3];
    static const bool flog = getenv("GGML_CUDA_IDX_FUSED_TOPK_LOG") && atoi(getenv("GGML_CUDA_IDX_FUSED_TOPK_LOG")) != 0;
    static int frej = 0, fhit = 0;
    auto freject = [&](const char * why, int a = 0, int b = 0) {
        if (flog && frej < 5) {
            ++frej;
            fprintf(stderr, "IDX_FUSED_TOPK_KERN reject#%d reason=%s a=%d b=%d\n", frej, why, a, b);
            fflush(stderr);
        }
        return false;
    };
    const int n_embd   = (int) q->ne[0];
    const int n_head   = (int) q->ne[1];
    const int n_batch  = (int) q->ne[2];
    const int n_stream = (int) q->ne[3];
    const int n_kv     = (int) k->ne[2];
    const bool m_compact = ggml_cuda_idx_mask_is_compact(m, n_batch);
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !(m->type == GGML_TYPE_F16 || m_compact) ||
            (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_Q4_0)) {
        return freject("dtype", (int) k->type, (int) q->type);
    }
    if (n_embd != 128 || n_head != 4 || n_stream != 1 || n_batch < 16 || n_kv < 512) {
        return freject("shape", n_batch, n_kv);
    }
    if (top_k_node->ne[0] != 512 || top_k_node->ne[1] != n_batch || !ggml_is_contiguous(top_k_node)) {
        return freject("topk_shape", (int) top_k_node->ne[0], (int) top_k_node->ne[1]);
    }
    if (q->nb[0] != sizeof(float) || uintptr_t(q->data) % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 ||
            w->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) || m->ne[3] != 1 || w->ne[3] != 1 ||
            k->nb[0] != ggml_type_size(k->type)) {
        return freject("stride_or_align", (int) k->nb[0], (int) ggml_type_size(k->type));
    }
    const int kpool  = (int) pool_node->ne[0];
    const int n_tail = (int) tail_node->ne[0];
    const int n_rows = (int) rows_node->ne[0];
    if (pool_node->ne[1] != n_kv || ggml_nelements(tail_node) != (int64_t) n_tail * n_batch ||
            rows_node->ne[1] != n_batch || ggml_nelements(rows_node) != (int64_t) n_rows * n_batch ||
            ggml_nelements(mask_node) != (int64_t) n_rows * n_batch || n_rows < 512 * kpool + n_tail) {
        return freject("pool_or_rows_shape", (int) pool_node->ne[1], n_rows);
    }

    const bool want_direct = ggml_cuda_idx_fused_topk_direct_want();
    const ggml_tensor * table = idx_node->src[4];
    const ggml_tensor * slot  = idx_node->src[5];
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * x = (const char *) a->data, * y = (const char *) b->data;
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    const bool direct_q4 = want_direct && ggml_cuda_idx_fused_topk_table_ok(k, table, slot, n_kv) &&
        !ov(top_k_node, table) && !ov(rows_node, table) && !ov(mask_node, table) &&
        !ov(top_k_node, slot)  && !ov(rows_node, slot)  && !ov(mask_node, slot);
    if (!direct_q4 && k->type == GGML_TYPE_F32 &&
            (uintptr_t(k->data) % 16 != 0 || k->nb[1] % 16 != 0 || k->nb[2] % 16 != 0)) {
        return freject("f32_k_align", (int) (uintptr_t(k->data) % 16), (int) (k->nb[2] % 16));
    }

    static const bool f16k = getenv("GGML_CUDA_IDX_TILE_OPT_F16K") && atoi(getenv("GGML_CUDA_IDX_TILE_OPT_F16K")) != 0;
    static const int v2_mode = getenv("GGML_CUDA_IDX_FUSED_TOPK_MODE") ? atoi(getenv("GGML_CUDA_IDX_FUSED_TOPK_MODE")) : 4;
    int eff_mode = v2_mode;
    if ((eff_mode == 3 || eff_mode == 4 || eff_mode == 7 || eff_mode == 8 || eff_mode == 9) && n_batch < 32) {
        eff_mode = 1;
    }
    constexpr int TOK = 16;
    constexpr int KV  = 64;
    constexpr int BUF_CAP = 1024;
    constexpr int BUF_CAP_V41 = 4096;
    static const int ftk_buf_cap = []() {
        const char * s = getenv("GGML_CUDA_IDX_FTK_BUF_CAP");
        const int v = s ? atoi(s) : 4096;
        return (v == 2048 || v == 4096 || v == 8192) ? v : 4096;
    }();
    static const int ftk_flush_init = []() {
        const char * s = getenv("GGML_CUDA_IDX_FTK_FLUSH_INIT");
        int v = s ? atoi(s) : 1024;
        if (v < 640) { v = 640; }
        if (v > ftk_buf_cap - 128) { v = ftk_buf_cap - 128; }
        return v;
    }();
    const size_t n_buf = (size_t) n_batch * ((direct_q4 && eff_mode == 9) ? ftk_buf_cap : ((direct_q4 && eff_mode == 8) ? BUF_CAP_V41 : BUF_CAP));
    ggml_cuda_pool_alloc<uint32_t> ck(ctx.pool(), n_buf);
    ggml_cuda_pool_alloc<int32_t>  cc(ctx.pool(), n_buf);
    const dim3 grid((n_batch + TOK - 1) / TOK, 1, 1);
    const dim3 grid32((n_batch + 31) / 32, 1, 1);
    const dim3 grid8((n_batch + 7) / 8, 1, 1);
    const size_t nbm1_eff = m_compact ? 0 : m->nb[1];
    static const int c2f_mode = getenv("GGML_CUDA_IDX_C2F") ? atoi(getenv("GGML_CUDA_IDX_C2F")) : 0;
    static const int c2f_m = []() {
        const char * s = getenv("GGML_CUDA_IDX_C2F_M");
        return (s && atoi(s) == 512) ? 512 : 1024;
    }();
    static const int c2f_min_kv = getenv("GGML_CUDA_IDX_C2F_MIN_KV") ? atoi(getenv("GGML_CUDA_IDX_C2F_MIN_KV")) : 8192;
    static const float c2f_alpha = []() {
        const char * s = getenv("GGML_CUDA_IDX_C2F_ALPHA");
        if (s) { return (float) atof(s); }
        return (c2f_mode == 3) ? 0.20f : ((c2f_mode == 2) ? 0.00f : 0.15f);
    }();
    const int c2f_g = (c2f_mode == 3) ? 4 : 2;
    const int c2f_n_grp = (n_kv + c2f_g - 1) / c2f_g;
    if (direct_q4 && (c2f_mode == 1 || c2f_mode == 2 || c2f_mode == 3) &&
            (eff_mode == 8 || eff_mode == 9) && n_batch >= 32 &&
            n_kv >= c2f_min_kv && c2f_n_grp >= c2f_m && !f16k) {
        const size_t n_c2f_buf = (size_t) n_batch * 4096;
        uint32_t * c2f_ck_p = ck.ptr;
        int32_t  * c2f_cc_p = cc.ptr;
        ggml_cuda_pool_alloc<uint32_t> c2f_ck_tmp(ctx.pool());
        ggml_cuda_pool_alloc<int32_t>  c2f_cc_tmp(ctx.pool());
        if (n_buf < n_c2f_buf) {
            c2f_ck_p = c2f_ck_tmp.alloc(n_c2f_buf);
            c2f_cc_p = c2f_cc_tmp.alloc(n_c2f_buf);
        }
        ggml_cuda_pool_alloc<char>     c2f_kc(ctx.pool(), (size_t) c2f_n_grp * 72);
        ggml_cuda_pool_alloc<float>    c2f_rc(ctx.pool(), (size_t) c2f_n_grp);
        const dim3 g_build((c2f_n_grp + 7) / 8, 1, 1);
        const dim3 g_s1((n_batch + 31) / 32, 1, 1);
        const dim3 g_s2(n_batch, 1, 1);
        auto run_c2f = [&](auto g_c, auto m_c, auto mc, auto cs_c, auto svd_c) {
            constexpr int GG = decltype(g_c)::value;
            constexpr int MM = decltype(m_c)::value;
            constexpr bool MC = decltype(mc)::value;
            constexpr bool CS = decltype(cs_c)::value;
            constexpr bool SV = decltype(svd_c)::value;
            ftk_c2f_build_coarse_q4_0_kernel<GG, SV><<<g_build, 256, 0, ctx.stream()>>>(
                (const char *) table->data, (const int32_t *) slot->data,
                c2f_kc.ptr, c2f_rc.ptr, n_kv, c2f_n_grp, table->nb[1]);
            ftk_c2f_stage1_gemm_kernel<GG, MM, 4096, MC, CS, SV><<<g_s1, 256, 0, ctx.stream()>>>(
                (const float *) q->data, c2f_kc.ptr, c2f_rc.ptr,
                (const float *) w->data, (const half *) m->data,
                c2f_ck_p, c2f_cc_p, n_batch, n_kv, c2f_n_grp,
                q->nb[1], q->nb[2], w->nb[1], nbm1_eff, c2f_alpha);
            ftk_c2f_stage2_refine_kernel<GG, MM, 4096, MC><<<g_s2, 256, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                (const float *) w->data, (const half *) m->data,
                c2f_ck_p, c2f_cc_p,
                (int32_t *) top_k_node->data,
                (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                n_kv, q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                kpool, n_tail, n_rows, n_kv_cells);
        };
        auto disp_m = [&](auto g_c, auto cs_c, auto svd_c) {
            if (c2f_m == 512) {
                if (m_compact) { run_c2f(g_c, std::integral_constant<int, 512>{}, std::true_type{}, cs_c, svd_c); }
                else           { run_c2f(g_c, std::integral_constant<int, 512>{}, std::false_type{}, cs_c, svd_c); }
            } else {
                if (m_compact) { run_c2f(g_c, std::integral_constant<int, 1024>{}, std::true_type{}, cs_c, svd_c); }
                else           { run_c2f(g_c, std::integral_constant<int, 1024>{}, std::false_type{}, cs_c, svd_c); }
            }
        };
        if (c2f_mode == 1)      { disp_m(std::integral_constant<int, 2>{}, std::true_type{},  std::false_type{}); }
        else if (c2f_mode == 2) { disp_m(std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});  }
        else                    { disp_m(std::integral_constant<int, 4>{}, std::true_type{},  std::false_type{}); }
        if (flog && fhit < 2) {
            ++fhit;
            fprintf(stderr, "IDX_FUSED_TOPK_KERN launch#%d mode=c2f_%d G=%d M=%d alpha=%.3f n_kv=%d n_grp=%d n_batch=%d m_compact=%d\n",
                    fhit, c2f_mode, c2f_g, c2f_m, c2f_alpha, n_kv, c2f_n_grp, n_batch, (int) m_compact);
            fflush(stderr);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (direct_q4) {
        if (eff_mode == 0) {
            lightning_indexer_fused_topk_q4_0_kernel<TOK, KV, BUF_CAP, GGML_TYPE_Q4_0, true><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                (const float *) w->data, (const half *) m->data,
                ck.ptr, cc.ptr,
                (int32_t *) top_k_node->data,
                (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                n_batch, n_kv,
                q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                kpool, n_tail, n_rows, n_kv_cells, f16k, m_compact);
        } else if (eff_mode == 2) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_q4_0_v2_kernel<16, 64, BUF_CAP, true, decltype(mc)::value><<<grid, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 3) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_q4_0_v2_kernel<32, 32, BUF_CAP, false, decltype(mc)::value><<<grid32, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 4) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_q4_0_v2_kernel<32, 64, BUF_CAP, false, decltype(mc)::value><<<grid32, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 5) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_v3_dimlane_kernel<2, 4, BUF_CAP, decltype(mc)::value><<<grid, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 6) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_v3_keylane_tok8_kernel<4, 4, BUF_CAP, decltype(mc)::value><<<grid8, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 7) {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_v4_gemm_kernel<BUF_CAP, decltype(mc)::value><<<grid32, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        } else if (eff_mode == 8) {
            auto go = [&](auto mc, auto fk) {
                lightning_indexer_fused_topk_v41_gemm_kernel<BUF_CAP_V41, decltype(mc)::value, decltype(fk)::value><<<grid32, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells);
            };
            if (m_compact) {
                if (f16k) { go(std::true_type{}, std::true_type{}); } else { go(std::true_type{}, std::false_type{}); }
            } else {
                if (f16k) { go(std::false_type{}, std::true_type{}); } else { go(std::false_type{}, std::false_type{}); }
            }
        } else if (eff_mode == 9) {
            auto launch_v42 = [&](auto cap_c, auto mc, auto fk, auto ck_c) {
                lightning_indexer_fused_topk_v42_gemm_kernel<decltype(cap_c)::value, decltype(mc)::value, decltype(fk)::value, decltype(ck_c)::value><<<grid32, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, ftk_flush_init);
            };
            auto go = [&](auto mc, auto fk) {
                if (ftk_buf_cap == 2048) {
                    launch_v42(std::integral_constant<int, 2048>{}, mc, fk, std::true_type{});
                } else if (ftk_buf_cap == 8192) {
                    launch_v42(std::integral_constant<int, 8192>{}, mc, fk, std::false_type{});
                } else {
                    launch_v42(std::integral_constant<int, 4096>{}, mc, fk, std::true_type{});
                }
            };
            if (m_compact) {
                if (f16k) { go(std::true_type{}, std::true_type{}); } else { go(std::true_type{}, std::false_type{}); }
            } else {
                if (f16k) { go(std::false_type{}, std::true_type{}); } else { go(std::false_type{}, std::false_type{}); }
            }
        } else {
            auto go = [&](auto mc) {
                lightning_indexer_fused_topk_q4_0_v2_kernel<16, 64, BUF_CAP, false, decltype(mc)::value><<<grid, 256, 0, ctx.stream()>>>(
                    (const float *) q->data, (const char *) table->data, (const int32_t *) slot->data,
                    (const float *) w->data, (const half *) m->data,
                    ck.ptr, cc.ptr,
                    (int32_t *) top_k_node->data,
                    (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
                    (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
                    n_batch, n_kv,
                    q->nb[1], q->nb[2], table->nb[1], w->nb[1], nbm1_eff,
                    kpool, n_tail, n_rows, n_kv_cells, f16k);
            };
            if (m_compact) { go(std::true_type{}); } else { go(std::false_type{}); }
        }
    } else if (k->type == GGML_TYPE_F32) {
        lightning_indexer_fused_topk_q4_0_kernel<TOK, KV, BUF_CAP, GGML_TYPE_F32, false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) q->data, (const char *) k->data, nullptr,
            (const float *) w->data, (const half *) m->data,
            ck.ptr, cc.ptr,
            (int32_t *) top_k_node->data,
            (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
            (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
            n_batch, n_kv,
            q->nb[1], q->nb[2], k->nb[2], w->nb[1], nbm1_eff,
            kpool, n_tail, n_rows, n_kv_cells, f16k, m_compact);
    } else {
        lightning_indexer_fused_topk_q4_0_kernel<TOK, KV, BUF_CAP, GGML_TYPE_Q4_0, false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) q->data, (const char *) k->data, nullptr,
            (const float *) w->data, (const half *) m->data,
            ck.ptr, cc.ptr,
            (int32_t *) top_k_node->data,
            (const int32_t *) pool_node->data, (const int32_t *) tail_node->data,
            (int32_t *) rows_node->data, (uint16_t *) mask_node->data,
            n_batch, n_kv,
            q->nb[1], q->nb[2], k->nb[2], w->nb[1], nbm1_eff,
            kpool, n_tail, n_rows, n_kv_cells, f16k, m_compact);
    }
    if (flog && fhit < 2) {
        ++fhit;
        fprintf(stderr, "IDX_FUSED_TOPK_KERN launch#%d mode=%s v2=%d grid=%d n_kv=%d n_batch=%d f16k=%d m_compact=%d\n",
                fhit, direct_q4 ? "direct_q4_0" : (k->type == GGML_TYPE_F32 ? "f32" : "q4_0"),
                direct_q4 ? eff_mode : -1,
                direct_q4 && eff_mode == 6 ? (int) grid8.x : (direct_q4 && (eff_mode == 3 || eff_mode == 4 || eff_mode == 7 || eff_mode == 8 || eff_mode == 9) ? (int) grid32.x : (int) grid.x),
                n_kv, n_batch, (int) f16k, (int) m_compact);
        fflush(stderr);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(idx_node); GGML_UNUSED(top_k_node); GGML_UNUSED(pool_node);
    GGML_UNUSED(tail_node); GGML_UNUSED(rows_node); GGML_UNUSED(mask_node); GGML_UNUSED(n_kv_cells);
    return false;
#endif
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }
    if (!(m->type == GGML_TYPE_F16 || (neq1 == 4 && ggml_cuda_idx_mask_is_compact(m, neq2)))) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
