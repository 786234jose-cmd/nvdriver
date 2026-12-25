/*
 * Real nvcc-compiled 4-Layer Causal Llama-Style Transformer LLM Engine Parity
 * (Prefill + FP16/FP32 KV-Cache Autoregressive Decode + Multi-GPU Tensor-Parallel P2P AllReduce)
 *
 * Build:
 *   nvcc -O3 -arch=sm_70 -lcublas -lcurand \
 *     -o target/hardware-hello/cuda-llm-engine-parity tools/cuda_llm_engine_parity.cu
 * Use the architecture of your GPU, for example -arch=sm_60 for a Tesla P100.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <curand.h>

#include "cuda_llm_greedy.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int N_LAYERS    = 4;
static constexpr int VOCAB       = 2048;
static constexpr int D_MODEL     = 512;
static constexpr int N_HEADS     = 8;
static constexpr int HEAD_DIM    = 64;
static constexpr int D_FF        = 1376;
static constexpr int MAX_SEQ     = 128;
static constexpr int PREFILL_LEN = 32;
static constexpr int DECODE_LEN  = 32;
static constexpr int MP_BATCH    = 2;
static constexpr int MAX_GPUS    = 8;

#define CHECK_CUDA(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", \
                (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d: %s\n", \
                (int)_st, __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

#define CHECK_CURAND(expr) do { \
    curandStatus_t _st = (expr); \
    if (_st != CURAND_STATUS_SUCCESS) { \
        fprintf(stderr, "cuRAND error %d at %s:%d: %s\n", \
                (int)_st, __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t nbytes) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_init() {
    return 14695981039346656037ULL;
}

/* ============================================================================
 * CUDA Kernels (SM70)
 * ============================================================================ */

__global__ void scale_f32_to_f16_kernel(const float *src, __half *dst, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i] * scale);
    }
}

__global__ void init_rmsnorm_weight_kernel(float *w, int n, float base, float delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        w[i] = base + delta * (float)(i % 17) / 17.0f;
    }
}

__global__ void embed_lookup_kernel(
    const __half *embed_table,
    const int *tokens,
    float *out,
    int n_tokens,
    int d_model
) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (t < n_tokens) {
        int tok = tokens[t];
        const __half *row = embed_table + (size_t)tok * d_model;
        for (int i = d; i < d_model; i += blockDim.x) {
            out[(size_t)t * d_model + i] = __half2float(row[i]);
        }
    }
}

/* RMSNorm using __shfl_down_sync warp reduction. One block per token row. */
__global__ void rmsnorm_f32_to_f16_kernel(
    const float *x,
    const float *weight,
    __half *out_f16,
    int n_rows,
    int d_model,
    float eps
) {
    int row = blockIdx.x;
    if (row >= n_rows) return;

    const float *xr = x + (size_t)row * d_model;
    __half *yr = out_f16 + (size_t)row * d_model;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }

    /* Warp reduction via __shfl_down_sync */
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(mask, sum_sq, offset);
    }

    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        int n_warps = (blockDim.x + 31) >> 5;
        total = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(mask, total, offset);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / (float)d_model + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        yr[i] = __float2half(xr[i] * inv_rms * weight[i]);
    }
}

/* Apply RoPE (sin/cos FP32) to Q and K, and write K/V into FP16 KV-cache.
 * Layout of q_in, k_in, v_in: [B * S, local_heads * HEAD_DIM] (FP32)
 * Layout of k_cache, v_cache: [B, MAX_SEQ, local_heads, HEAD_DIM] (FP16)
 * pos_offset: starting sequence position for the S tokens.
 */
__global__ void rope_and_kv_cache_kernel(
    float *q_buf,
    const float *k_buf,
    const float *v_buf,
    __half *k_cache,
    __half *v_cache,
    int batch,
    int seq_len,
    int pos_offset,
    int local_heads,
    int head_dim
) {
    int bs = blockIdx.x;
    int h  = blockIdx.y;
    int pair = threadIdx.x; /* 0 .. head_dim/2 - 1 */
    int half_dim = head_dim >> 1;
    if (bs >= batch * seq_len || h >= local_heads || pair >= half_dim) return;

    int b = bs / seq_len;
    int s = bs % seq_len;
    int pos = pos_offset + s;

    float freq = 1.0f / powf(10000.0f, (2.0f * (float)pair) / (float)head_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float sn = sinf(angle);

    size_t qkv_base = ((size_t)bs * local_heads + h) * head_dim;
    int i0 = 2 * pair;
    int i1 = i0 + 1;

    float q0 = q_buf[qkv_base + i0];
    float q1 = q_buf[qkv_base + i1];
    q_buf[qkv_base + i0] = q0 * c - q1 * sn;
    q_buf[qkv_base + i1] = q0 * sn + q1 * c;

    float k0 = k_buf[qkv_base + i0];
    float k1 = k_buf[qkv_base + i1];
    float rk0 = k0 * c - k1 * sn;
    float rk1 = k0 * sn + k1 * c;

    size_t kv_base = ((((size_t)b * MAX_SEQ + pos) * local_heads) + h) * head_dim;
    k_cache[kv_base + i0] = __float2half(rk0);
    k_cache[kv_base + i1] = __float2half(rk1);
    v_cache[kv_base + i0] = __float2half(v_buf[qkv_base + i0]);
    v_cache[kv_base + i1] = __float2half(v_buf[qkv_base + i1]);
}

/* Causal Multi-Head Self-Attention with FP16 KV-cache and FP32 accumulation.
 * One block per (b, s, h). blockDim.x == HEAD_DIM (64).
 */
__global__ void causal_attention_kernel(
    const float *q_buf,
    const __half *k_cache,
    const __half *v_cache,
    __half *attn_out_f16,
    int batch,
    int seq_len,
    int pos_offset,
    int local_heads,
    int head_dim
) {
    int bs = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x;
    if (bs >= batch * seq_len || h >= local_heads || d >= head_dim) return;

    int b = bs / seq_len;
    int s = bs % seq_len;
    int cur_pos = pos_offset + s;
    int kv_len = cur_pos + 1;

    __shared__ float scores[MAX_SEQ];
    __shared__ float s_q[HEAD_DIM];

    size_t q_base = ((size_t)bs * local_heads + h) * head_dim;
    s_q[d] = q_buf[q_base + d];
    __syncthreads();

    float inv_sqrt_d = rsqrtf((float)head_dim);
    /* Each thread computes scores for positions t = d, d + head_dim, ... */
    for (int t = d; t < kv_len; t += blockDim.x) {
        size_t k_base = ((((size_t)b * MAX_SEQ + t) * local_heads) + h) * head_dim;
        float dot = 0.0f;
        for (int k = 0; k < head_dim; ++k) {
            dot += s_q[k] * __half2float(k_cache[k_base + k]);
        }
        scores[t] = dot * inv_sqrt_d;
    }
    __syncthreads();

    /* Deterministic softmax in thread 0 (kv_len <= 128) */
    if (d == 0) {
        float max_v = scores[0];
        for (int t = 1; t < kv_len; ++t) {
            if (scores[t] > max_v) max_v = scores[t];
        }
        float sum_exp = 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            float e = expf(scores[t] - max_v);
            scores[t] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int t = 0; t < kv_len; ++t) {
            scores[t] *= inv_sum;
        }
    }
    __syncthreads();

    /* Weighted sum over V cache for dimension d */
    float acc = 0.0f;
    for (int t = 0; t < kv_len; ++t) {
        size_t v_base = ((((size_t)b * MAX_SEQ + t) * local_heads) + h) * head_dim;
        acc += scores[t] * __half2float(v_cache[v_base + d]);
    }
    attn_out_f16[q_base + d] = __float2half(acc);
}

/* SwiGLU: out_f16[i] = half(silu(gate[i]) * up[i]) */
__global__ void swiglu_f32_to_f16_kernel(
    const float *gate,
    const float *up,
    __half *out_f16,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out_f16[i] = __float2half(silu * up[i]);
    }
}

__global__ void residual_add_kernel(float *x, const float *delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += delta[i];
    }
}

/* Direct P2P AllReduce + Residual Add across N GPUs in deterministic rank order 0..N-1 */
struct PeerPtrs {
    const float *p[MAX_GPUS];
};

__global__ void p2p_allreduce_residual_kernel(
    float *x,
    PeerPtrs peers,
    int n_gpus,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sum = 0.0f;
        for (int g = 0; g < n_gpus; ++g) {
            sum += peers.p[g][i];
        }
        x[i] += sum;
    }
}

/* Deterministic argmax over VOCAB logits per row */
__global__ void argmax_kernel(const float *logits, int *out_tok, int n_rows, int vocab) {
    int row = blockIdx.x;
    if (row >= n_rows || threadIdx.x != 0) return;
    const float *r = logits + (size_t)row * vocab;
    int best_i = 0;
    float best_v = r[0];
    for (int i = 1; i < vocab; ++i) {
        float v = r[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    out_tok[row] = best_i;
}

/* ============================================================================
 * Row-Major GEMM Helper using cublasGemmEx (FP16 x FP16 -> FP32 Tensor Cores)
 * Computes C[M, N] = A[M, K] * B[K, N] in row-major.
 * In col-major: C^T[N, M] = B^T[N, K] * A^T[K, M].
 * ============================================================================ */
static void gemm_rm_f16_to_f32(
    cublasHandle_t handle,
    const __half *A,
    const __half *B,
    float *C,
    int M, int N, int K
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16F, N,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

/* ============================================================================
 * Model Weights & Workspace Structures
 * ============================================================================ */

struct LayerWeights {
    float  *rms_attn;  /* [D_MODEL] */
    float  *rms_ffn;   /* [D_MODEL] */
    __half *wq;        /* [D_MODEL, local_qkv] */
    __half *wk;        /* [D_MODEL, local_qkv] */
    __half *wv;        /* [D_MODEL, local_qkv] */
    __half *wo;        /* [local_qkv, D_MODEL] */
    __half *w_gate;    /* [D_MODEL, local_ff] */
    __half *w_up;      /* [D_MODEL, local_ff] */
    __half *w_down;    /* [local_ff, D_MODEL] */
};

struct ModelShard {
    int dev_id;
    int local_heads;
    int local_qkv;
    int local_ff;
    int max_batch;

    cublasHandle_t cublas;
    __half *embed;        /* [VOCAB, D_MODEL] */
    float  *rms_final;    /* [D_MODEL] */
    __half *lm_head;      /* [D_MODEL, VOCAB] */
    LayerWeights layers[N_LAYERS];

    /* Activations & KV-cache */
    int    *d_tokens;     /* [max_batch * PREFILL_LEN] */
    int    *d_next_tok;   /* [max_batch] */
    float  *x;            /* [max_batch * PREFILL_LEN, D_MODEL] */
    __half *x_norm;       /* [max_batch * PREFILL_LEN, D_MODEL] */
    float  *q_buf;        /* [max_batch * PREFILL_LEN, local_qkv] */
    float  *k_buf;        /* [max_batch * PREFILL_LEN, local_qkv] */
    float  *v_buf;        /* [max_batch * PREFILL_LEN, local_qkv] */
    __half *attn_out;     /* [max_batch * PREFILL_LEN, local_qkv] */
    float  *proj_out;     /* [max_batch * PREFILL_LEN, D_MODEL] (partial in TP) */
    float  *gate_buf;     /* [max_batch * PREFILL_LEN, local_ff] */
    float  *up_buf;       /* [max_batch * PREFILL_LEN, local_ff] */
    __half *swiglu_buf;   /* [max_batch * PREFILL_LEN, local_ff] */
    float  *logits;       /* [max_batch * PREFILL_LEN, VOCAB] */

    __half *k_cache[N_LAYERS]; /* [max_batch, MAX_SEQ, local_heads, HEAD_DIM] */
    __half *v_cache[N_LAYERS]; /* [max_batch, MAX_SEQ, local_heads, HEAD_DIM] */
};

static void alloc_shard(ModelShard &m, int dev_id, int local_heads, int local_ff, int max_batch) {
    CHECK_CUDA(cudaSetDevice(dev_id));
    memset(&m, 0, sizeof(m));
    m.dev_id = dev_id;
    m.local_heads = local_heads;
    m.local_qkv = local_heads * HEAD_DIM;
    m.local_ff = local_ff;
    m.max_batch = max_batch;

    CHECK_CUBLAS(cublasCreate(&m.cublas));
    CHECK_CUBLAS(cublasSetMathMode(m.cublas, CUBLAS_TENSOR_OP_MATH));

    CHECK_CUDA(cudaMalloc(&m.embed, (size_t)VOCAB * D_MODEL * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&m.rms_final, (size_t)D_MODEL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.lm_head, (size_t)D_MODEL * VOCAB * sizeof(__half)));

    for (int l = 0; l < N_LAYERS; ++l) {
        auto &lw = m.layers[l];
        CHECK_CUDA(cudaMalloc(&lw.rms_attn, (size_t)D_MODEL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&lw.rms_ffn,  (size_t)D_MODEL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&lw.wq,     (size_t)D_MODEL * m.local_qkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.wk,     (size_t)D_MODEL * m.local_qkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.wv,     (size_t)D_MODEL * m.local_qkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.wo,     (size_t)m.local_qkv * D_MODEL * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.w_gate, (size_t)D_MODEL * local_ff * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.w_up,   (size_t)D_MODEL * local_ff * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&lw.w_down, (size_t)local_ff * D_MODEL * sizeof(__half)));

        size_t kv_bytes = (size_t)max_batch * MAX_SEQ * local_heads * HEAD_DIM * sizeof(__half);
        CHECK_CUDA(cudaMalloc(&m.k_cache[l], kv_bytes));
        CHECK_CUDA(cudaMalloc(&m.v_cache[l], kv_bytes));
        CHECK_CUDA(cudaMemset(m.k_cache[l], 0, kv_bytes));
        CHECK_CUDA(cudaMemset(m.v_cache[l], 0, kv_bytes));
    }

    int max_toks = max_batch * PREFILL_LEN;
    CHECK_CUDA(cudaMalloc(&m.d_tokens,   (size_t)max_toks * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&m.d_next_tok, (size_t)max_batch * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&m.x,          (size_t)max_toks * D_MODEL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.x_norm,     (size_t)max_toks * D_MODEL * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&m.q_buf,      (size_t)max_toks * m.local_qkv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.k_buf,      (size_t)max_toks * m.local_qkv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.v_buf,      (size_t)max_toks * m.local_qkv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.attn_out,   (size_t)max_toks * m.local_qkv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&m.proj_out,   (size_t)max_toks * D_MODEL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.gate_buf,   (size_t)max_toks * local_ff * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.up_buf,     (size_t)max_toks * local_ff * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&m.swiglu_buf, (size_t)max_toks * local_ff * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&m.logits,     (size_t)max_toks * VOCAB * sizeof(float)));
}

static void free_shard(ModelShard &m) {
    CHECK_CUDA(cudaSetDevice(m.dev_id));
    cudaFree(m.embed);
    cudaFree(m.rms_final);
    cudaFree(m.lm_head);
    for (int l = 0; l < N_LAYERS; ++l) {
        auto &lw = m.layers[l];
        cudaFree(lw.rms_attn);
        cudaFree(lw.rms_ffn);
        cudaFree(lw.wq);
        cudaFree(lw.wk);
        cudaFree(lw.wv);
        cudaFree(lw.wo);
        cudaFree(lw.w_gate);
        cudaFree(lw.w_up);
        cudaFree(lw.w_down);
        cudaFree(m.k_cache[l]);
        cudaFree(m.v_cache[l]);
    }
    cudaFree(m.d_tokens);
    cudaFree(m.d_next_tok);
    cudaFree(m.x);
    cudaFree(m.x_norm);
    cudaFree(m.q_buf);
    cudaFree(m.k_buf);
    cudaFree(m.v_buf);
    cudaFree(m.attn_out);
    cudaFree(m.proj_out);
    cudaFree(m.gate_buf);
    cudaFree(m.up_buf);
    cudaFree(m.swiglu_buf);
    cudaFree(m.logits);
    cublasDestroy(m.cublas);
}

static void gen_f16_normal(curandGenerator_t rng, float *scratch, __half *dst, int n, float std_dev) {
    int gen_n = (n & 1) ? (n + 1) : n;
    CHECK_CURAND(curandGenerateNormal(rng, scratch, (size_t)gen_n, 0.0f, 1.0f));
    int blk = 256;
    int grd = (n + blk - 1) / blk;
    scale_f32_to_f16_kernel<<<grd, blk>>>(scratch, dst, n, std_dev);
    CHECK_CUDA(cudaGetLastError());
}

static void init_master_weights_gpu0(ModelShard &m) {
    CHECK_CUDA(cudaSetDevice(0));
    curandGenerator_t rng;
    CHECK_CURAND(curandCreateGenerator(&rng, CURAND_RNG_PSEUDO_DEFAULT));
    CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(rng, 20261127ULL));

    int max_elems = VOCAB * D_MODEL;
    if (D_MODEL * D_FF > max_elems) max_elems = D_MODEL * D_FF;
    float *scratch = nullptr;
    CHECK_CUDA(cudaMalloc(&scratch, (size_t)(max_elems + 2) * sizeof(float)));

    float s_emb = 1.0f / sqrtf((float)D_MODEL);
    float s_ff  = 1.0f / sqrtf((float)D_FF);

    gen_f16_normal(rng, scratch, m.embed, VOCAB * D_MODEL, 0.25f);
    init_rmsnorm_weight_kernel<<<(D_MODEL + 255) / 256, 256>>>(m.rms_final, D_MODEL, 0.95f, 0.10f);
    gen_f16_normal(rng, scratch, m.lm_head, D_MODEL * VOCAB, s_emb);

    for (int l = 0; l < N_LAYERS; ++l) {
        auto &lw = m.layers[l];
        init_rmsnorm_weight_kernel<<<(D_MODEL + 255) / 256, 256>>>(lw.rms_attn, D_MODEL, 0.90f + 0.03f * l, 0.12f);
        init_rmsnorm_weight_kernel<<<(D_MODEL + 255) / 256, 256>>>(lw.rms_ffn,  D_MODEL, 0.92f + 0.02f * l, 0.10f);
        gen_f16_normal(rng, scratch, lw.wq,     D_MODEL * D_MODEL, s_emb);
        gen_f16_normal(rng, scratch, lw.wk,     D_MODEL * D_MODEL, s_emb);
        gen_f16_normal(rng, scratch, lw.wv,     D_MODEL * D_MODEL, s_emb);
        gen_f16_normal(rng, scratch, lw.wo,     D_MODEL * D_MODEL, s_emb * 0.5f);
        gen_f16_normal(rng, scratch, lw.w_gate, D_MODEL * D_FF,    s_emb);
        gen_f16_normal(rng, scratch, lw.w_up,   D_MODEL * D_FF,    s_emb);
        gen_f16_normal(rng, scratch, lw.w_down, D_FF * D_MODEL,    s_ff * 0.5f);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(scratch));
    CHECK_CURAND(curandDestroyGenerator(rng));
}

/* Shard GPU 0's master weights into tp_gpus tensor-parallel shards */
static void shard_weights_from_master(const ModelShard &master, ModelShard *shards, int tp_gpus) {
    std::vector<__half> h_full;
    std::vector<__half> h_part;

    auto copy_col_shard = [&](const __half *src_gpu0, int rows, int full_cols,
                              int local_cols, int g, __half *dst_gpug) {
        h_full.resize((size_t)rows * full_cols);
        h_part.resize((size_t)rows * local_cols);
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(h_full.data(), src_gpu0, h_full.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        int col_off = g * local_cols;
        for (int r = 0; r < rows; ++r) {
            memcpy(&h_part[(size_t)r * local_cols],
                   &h_full[(size_t)r * full_cols + col_off],
                   (size_t)local_cols * sizeof(__half));
        }
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpy(dst_gpug, h_part.data(), h_part.size() * sizeof(__half), cudaMemcpyHostToDevice));
    };

    auto copy_row_shard = [&](const __half *src_gpu0, int full_rows, int cols,
                              int local_rows, int g, __half *dst_gpug) {
        size_t off = (size_t)g * local_rows * cols;
        size_t bytes = (size_t)local_rows * cols * sizeof(__half);
        h_part.resize((size_t)local_rows * cols);
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(h_part.data(), src_gpu0 + off, bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpy(dst_gpug, h_part.data(), bytes, cudaMemcpyHostToDevice));
    };

    /* Broadcast replicated weights (embed, rms_final, lm_head, rms_attn, rms_ffn) */
    std::vector<__half> h_embed((size_t)VOCAB * D_MODEL);
    std::vector<float>  h_rms((size_t)D_MODEL);
    std::vector<__half> h_lm((size_t)D_MODEL * VOCAB);
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(h_embed.data(), master.embed, h_embed.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rms.data(), master.rms_final, h_rms.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_lm.data(), master.lm_head, h_lm.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int g = 0; g < tp_gpus; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpy(shards[g].embed, h_embed.data(), h_embed.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(shards[g].rms_final, h_rms.data(), h_rms.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(shards[g].lm_head, h_lm.data(), h_lm.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        CHECK_CUDA(cudaSetDevice(0));
        std::vector<float> h_ra(D_MODEL), h_rf(D_MODEL);
        CHECK_CUDA(cudaMemcpy(h_ra.data(), master.layers[l].rms_attn, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rf.data(), master.layers[l].rms_ffn,  D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));

        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaMemcpy(shards[g].layers[l].rms_attn, h_ra.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(shards[g].layers[l].rms_ffn,  h_rf.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));

            copy_col_shard(master.layers[l].wq, D_MODEL, D_MODEL, shards[g].local_qkv, g, shards[g].layers[l].wq);
            copy_col_shard(master.layers[l].wk, D_MODEL, D_MODEL, shards[g].local_qkv, g, shards[g].layers[l].wk);
            copy_col_shard(master.layers[l].wv, D_MODEL, D_MODEL, shards[g].local_qkv, g, shards[g].layers[l].wv);
            copy_row_shard(master.layers[l].wo, D_MODEL, D_MODEL, shards[g].local_qkv, g, shards[g].layers[l].wo);

            copy_col_shard(master.layers[l].w_gate, D_MODEL, D_FF, shards[g].local_ff, g, shards[g].layers[l].w_gate);
            copy_col_shard(master.layers[l].w_up,   D_MODEL, D_FF, shards[g].local_ff, g, shards[g].layers[l].w_up);
            copy_row_shard(master.layers[l].w_down, D_FF, D_MODEL, shards[g].local_ff, g, shards[g].layers[l].w_down);
        }
    }
    for (int g = 0; g < tp_gpus; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaDeviceSynchronize());
    }
}

/* ============================================================================
 * Forward Pass (1-GPU)
 * ============================================================================ */
static void forward_1gpu(ModelShard &m, const int *h_tokens, int batch, int seq_len, int pos_offset) {
    CHECK_CUDA(cudaSetDevice(m.dev_id));
    int n_tok = batch * seq_len;
    CHECK_CUDA(cudaMemcpy(m.d_tokens, h_tokens, (size_t)n_tok * sizeof(int), cudaMemcpyHostToDevice));

    embed_lookup_kernel<<<n_tok, 256>>>(m.embed, m.d_tokens, m.x, n_tok, D_MODEL);
    CHECK_CUDA(cudaGetLastError());

    for (int l = 0; l < N_LAYERS; ++l) {
        auto &lw = m.layers[l];

        /* 1. Pre-Attention RMSNorm */
        rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, lw.rms_attn, m.x_norm, n_tok, D_MODEL, 1e-5f);

        /* 2. Q, K, V projections */
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wq, m.q_buf, n_tok, m.local_qkv, D_MODEL);
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wk, m.k_buf, n_tok, m.local_qkv, D_MODEL);
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wv, m.v_buf, n_tok, m.local_qkv, D_MODEL);

        /* 3. RoPE + FP16 KV-cache update */
        dim3 rope_grid(n_tok, m.local_heads);
        rope_and_kv_cache_kernel<<<rope_grid, HEAD_DIM / 2>>>(
            m.q_buf, m.k_buf, m.v_buf, m.k_cache[l], m.v_cache[l],
            batch, seq_len, pos_offset, m.local_heads, HEAD_DIM
        );

        /* 4. Causal Multi-Head Self-Attention (FP16 KV-cache, FP32 accumulation) */
        causal_attention_kernel<<<rope_grid, HEAD_DIM>>>(
            m.q_buf, m.k_cache[l], m.v_cache[l], m.attn_out,
            batch, seq_len, pos_offset, m.local_heads, HEAD_DIM
        );

        /* 5. O projection + residual */
        gemm_rm_f16_to_f32(m.cublas, m.attn_out, lw.wo, m.proj_out, n_tok, D_MODEL, m.local_qkv);
        int x_elems = n_tok * D_MODEL;
        residual_add_kernel<<<(x_elems + 255) / 256, 256>>>(m.x, m.proj_out, x_elems);

        /* 6. Pre-FFN RMSNorm */
        rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, lw.rms_ffn, m.x_norm, n_tok, D_MODEL, 1e-5f);

        /* 7. SwiGLU FFN: Gate + Up GEMMs, SiLU*Up, Down GEMM + residual */
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.w_gate, m.gate_buf, n_tok, m.local_ff, D_MODEL);
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.w_up,   m.up_buf,   n_tok, m.local_ff, D_MODEL);
        int ff_elems = n_tok * m.local_ff;
        swiglu_f32_to_f16_kernel<<<(ff_elems + 255) / 256, 256>>>(m.gate_buf, m.up_buf, m.swiglu_buf, ff_elems);
        gemm_rm_f16_to_f32(m.cublas, m.swiglu_buf, lw.w_down, m.proj_out, n_tok, D_MODEL, m.local_ff);
        residual_add_kernel<<<(x_elems + 255) / 256, 256>>>(m.x, m.proj_out, x_elems);
    }

    /* Final RMSNorm + LM Head */
    rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, m.rms_final, m.x_norm, n_tok, D_MODEL, 1e-5f);
    gemm_rm_f16_to_f32(m.cublas, m.x_norm, m.lm_head, m.logits, n_tok, VOCAB, D_MODEL);
    CHECK_CUDA(cudaGetLastError());
}

/* ============================================================================
 * Forward Pass (Multi-GPU Tensor-Parallel with Direct P2P AllReduce)
 * ============================================================================ */
static void forward_tp_multigpu(
    ModelShard *shards,
    int tp_gpus,
    const int *h_tokens,
    int batch,
    int seq_len,
    int pos_offset
) {
    int n_tok = batch * seq_len;
    int x_elems = n_tok * D_MODEL;

    PeerPtrs peers;
    for (int g = 0; g < MAX_GPUS; ++g) {
        peers.p[g] = (g < tp_gpus) ? shards[g].proj_out : nullptr;
    }

    for (int g = 0; g < tp_gpus; ++g) {
        auto &m = shards[g];
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpy(m.d_tokens, h_tokens, (size_t)n_tok * sizeof(int), cudaMemcpyHostToDevice));
        embed_lookup_kernel<<<n_tok, 256>>>(m.embed, m.d_tokens, m.x, n_tok, D_MODEL);
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        /* Attention partial output on each GPU */
        for (int g = 0; g < tp_gpus; ++g) {
            auto &m = shards[g];
            auto &lw = m.layers[l];
            CHECK_CUDA(cudaSetDevice(g));

            rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, lw.rms_attn, m.x_norm, n_tok, D_MODEL, 1e-5f);
            gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wq, m.q_buf, n_tok, m.local_qkv, D_MODEL);
            gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wk, m.k_buf, n_tok, m.local_qkv, D_MODEL);
            gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.wv, m.v_buf, n_tok, m.local_qkv, D_MODEL);

            dim3 rope_grid(n_tok, m.local_heads);
            rope_and_kv_cache_kernel<<<rope_grid, HEAD_DIM / 2>>>(
                m.q_buf, m.k_buf, m.v_buf, m.k_cache[l], m.v_cache[l],
                batch, seq_len, pos_offset, m.local_heads, HEAD_DIM
            );
            causal_attention_kernel<<<rope_grid, HEAD_DIM>>>(
                m.q_buf, m.k_cache[l], m.v_cache[l], m.attn_out,
                batch, seq_len, pos_offset, m.local_heads, HEAD_DIM
            );
            gemm_rm_f16_to_f32(m.cublas, m.attn_out, lw.wo, m.proj_out, n_tok, D_MODEL, m.local_qkv);
        }
        /* Barrier before cross-GPU P2P read */
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        /* Direct P2P AllReduce + Residual Add on every GPU */
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            p2p_allreduce_residual_kernel<<<(x_elems + 255) / 256, 256>>>(
                shards[g].x, peers, tp_gpus, x_elems
            );
        }
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        /* SwiGLU FFN partial output on each GPU */
        for (int g = 0; g < tp_gpus; ++g) {
            auto &m = shards[g];
            auto &lw = m.layers[l];
            CHECK_CUDA(cudaSetDevice(g));

            rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, lw.rms_ffn, m.x_norm, n_tok, D_MODEL, 1e-5f);
            gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.w_gate, m.gate_buf, n_tok, m.local_ff, D_MODEL);
            gemm_rm_f16_to_f32(m.cublas, m.x_norm, lw.w_up,   m.up_buf,   n_tok, m.local_ff, D_MODEL);
            int ff_elems = n_tok * m.local_ff;
            swiglu_f32_to_f16_kernel<<<(ff_elems + 255) / 256, 256>>>(m.gate_buf, m.up_buf, m.swiglu_buf, ff_elems);
            gemm_rm_f16_to_f32(m.cublas, m.swiglu_buf, lw.w_down, m.proj_out, n_tok, D_MODEL, m.local_ff);
        }
        /* Barrier before cross-GPU P2P read */
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        /* Direct P2P AllReduce + Residual Add on every GPU */
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            p2p_allreduce_residual_kernel<<<(x_elems + 255) / 256, 256>>>(
                shards[g].x, peers, tp_gpus, x_elems
            );
        }
        for (int g = 0; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaDeviceSynchronize());
        }
    }

    /* Final RMSNorm + LM Head on every GPU */
    for (int g = 0; g < tp_gpus; ++g) {
        auto &m = shards[g];
        CHECK_CUDA(cudaSetDevice(g));
        rmsnorm_f32_to_f16_kernel<<<n_tok, 256>>>(m.x, m.rms_final, m.x_norm, n_tok, D_MODEL, 1e-5f);
        gemm_rm_f16_to_f32(m.cublas, m.x_norm, m.lm_head, m.logits, n_tok, VOCAB, D_MODEL);
    }
    for (int g = 0; g < tp_gpus; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaDeviceSynchronize());
    }
}

int main() {
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < 1) {
        fprintf(stderr, "No CUDA devices found\n");
        return 1;
    }

    /* ========================================================================
     * Phase 1: Single-GPU (GPU 0) 4-Layer Llama Prefill (32) + Decode (32)
     * ======================================================================== */
    ModelShard m0;
    alloc_shard(m0, 0, N_HEADS, D_FF, 1);
    init_master_weights_gpu0(m0);

    std::vector<int> prompt(PREFILL_LEN);
    for (int t = 0; t < PREFILL_LEN; ++t) {
        prompt[t] = (t * 73 + 17) % VOCAB;
    }

    /* Prefill 32 prompt tokens */
    forward_1gpu(m0, prompt.data(), 1, PREFILL_LEN, 0);
    argmax_kernel<<<1, 1>>>(m0.logits + (size_t)(PREFILL_LEN - 1) * VOCAB, m0.d_next_tok, 1, VOCAB);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_prefill_logits((size_t)PREFILL_LEN * VOCAB);
    CHECK_CUDA(cudaMemcpy(h_prefill_logits.data(), m0.logits,
                          h_prefill_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t prefill_logits_digest = fnv1a_update(
        fnv1a_init(), h_prefill_logits.data(), h_prefill_logits.size() * sizeof(float));

    bool greedy_tokens_ok = true;
    int cur_tok = 0;
    CHECK_CUDA(cudaMemcpy(&cur_tok, m0.d_next_tok, sizeof(int), cudaMemcpyDeviceToHost));
    cur_tok = checked_greedy_token(h_prefill_logits.data() + (PREFILL_LEN - 1) * VOCAB,
                                   VOCAB, greedy_tokens_ok, &cur_tok);

    /* Autoregressive greedy decode of 32 new tokens */
    std::vector<int> generated_tokens(DECODE_LEN);
    std::vector<float> h_step_logits(VOCAB);
    uint64_t decode_logits_digest = fnv1a_init();

    for (int s = 0; s < DECODE_LEN; ++s) {
        generated_tokens[s] = cur_tok;
        forward_1gpu(m0, &cur_tok, 1, 1, PREFILL_LEN + s);
        argmax_kernel<<<1, 1>>>(m0.logits, m0.d_next_tok, 1, VOCAB);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(h_step_logits.data(), m0.logits,
                              VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        decode_logits_digest = fnv1a_update(
            decode_logits_digest, h_step_logits.data(), VOCAB * sizeof(float));
        CHECK_CUDA(cudaMemcpy(&cur_tok, m0.d_next_tok, sizeof(int), cudaMemcpyDeviceToHost));
        cur_tok = checked_greedy_token(h_step_logits.data(), VOCAB, greedy_tokens_ok, &cur_tok);
    }

    /* Digest populated KV-cache (all 4 layers, positions 0..63, K and V) */
    uint64_t kv_cache_digest = fnv1a_init();
    size_t populated_kv_elems = (size_t)(PREFILL_LEN + DECODE_LEN) * N_HEADS * HEAD_DIM;
    std::vector<__half> h_kv(populated_kv_elems);
    for (int l = 0; l < N_LAYERS; ++l) {
        CHECK_CUDA(cudaMemcpy(h_kv.data(), m0.k_cache[l],
                              populated_kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        kv_cache_digest = fnv1a_update(kv_cache_digest, h_kv.data(), populated_kv_elems * sizeof(__half));
        CHECK_CUDA(cudaMemcpy(h_kv.data(), m0.v_cache[l],
                              populated_kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        kv_cache_digest = fnv1a_update(kv_cache_digest, h_kv.data(), populated_kv_elems * sizeof(__half));
    }

    /* ========================================================================
     * Phase 2: Multi-GPU Tensor-Parallel Batched Prefill + Decode with P2P AllReduce
     * ======================================================================== */
    int tp_gpus = 1;
    int mp_p2p_links_enabled = 0;
    bool mp_all_gpus_synced = true;
    uint64_t mp_allreduce_digest = 0;
    std::vector<int> mp_generated_tokens;

    if (device_count >= 2) {
        if (device_count >= 4 && (N_HEADS % 4 == 0) && (D_FF % 4 == 0)) {
            tp_gpus = 4;
        } else {
            tp_gpus = 2;
        }

        /* Enable full-mesh cross-GPU P2P access */
        for (int i = 0; i < tp_gpus; ++i) {
            CHECK_CUDA(cudaSetDevice(i));
            for (int j = 0; j < tp_gpus; ++j) {
                if (i == j) continue;
                int can_access = 0;
                CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, i, j));
                if (!can_access) {
                    fprintf(stderr, "Peer access not supported between GPU %d and GPU %d\n", i, j);
                    return 1;
                }
                cudaError_t pe = cudaDeviceEnablePeerAccess(j, 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                } else {
                    CHECK_CUDA(pe);
                }
                mp_p2p_links_enabled++;
            }
        }

        ModelShard shards[MAX_GPUS];
        for (int g = 0; g < tp_gpus; ++g) {
            alloc_shard(shards[g], g, N_HEADS / tp_gpus, D_FF / tp_gpus, MP_BATCH);
        }
        shard_weights_from_master(m0, shards, tp_gpus);

        /* Batched prompt: batch 0 = same prompt, batch 1 = shifted prompt */
        std::vector<int> mp_prompt((size_t)MP_BATCH * PREFILL_LEN);
        for (int t = 0; t < PREFILL_LEN; ++t) {
            mp_prompt[t] = prompt[t];
            mp_prompt[PREFILL_LEN + t] = (t * 131 + 41) % VOCAB;
        }

        /* Batched TP Prefill */
        forward_tp_multigpu(shards, tp_gpus, mp_prompt.data(), MP_BATCH, PREFILL_LEN, 0);

        mp_allreduce_digest = fnv1a_init();
        std::vector<float> ref_logits((size_t)MP_BATCH * PREFILL_LEN * VOCAB);
        std::vector<float> cmp_logits((size_t)MP_BATCH * PREFILL_LEN * VOCAB);

        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(ref_logits.data(), shards[0].logits,
                              ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        mp_allreduce_digest = fnv1a_update(
            mp_allreduce_digest, ref_logits.data(), ref_logits.size() * sizeof(float));

        for (int g = 1; g < tp_gpus; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaMemcpy(cmp_logits.data(), shards[g].logits,
                                  cmp_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (memcmp(ref_logits.data(), cmp_logits.data(), ref_logits.size() * sizeof(float)) != 0) {
                mp_all_gpus_synced = false;
            }
        }

        /* Pick next token per batch item from GPU 0 */
        int cur_batch_tok[MP_BATCH];
        for (int b = 0; b < MP_BATCH; ++b) {
            const float *row = &ref_logits[((size_t)b * PREFILL_LEN + (PREFILL_LEN - 1)) * VOCAB];
            cur_batch_tok[b] = checked_greedy_token(row, VOCAB, greedy_tokens_ok);
        }

        /* Batched TP Autoregressive Decode (32 steps) */
        mp_generated_tokens.resize(DECODE_LEN);
        std::vector<float> ref_dec((size_t)MP_BATCH * VOCAB);
        std::vector<float> cmp_dec((size_t)MP_BATCH * VOCAB);

        for (int s = 0; s < DECODE_LEN; ++s) {
            mp_generated_tokens[s] = cur_batch_tok[0];
            forward_tp_multigpu(shards, tp_gpus, cur_batch_tok, MP_BATCH, 1, PREFILL_LEN + s);

            CHECK_CUDA(cudaSetDevice(0));
            CHECK_CUDA(cudaMemcpy(ref_dec.data(), shards[0].logits,
                                  ref_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            mp_allreduce_digest = fnv1a_update(
                mp_allreduce_digest, ref_dec.data(), ref_dec.size() * sizeof(float));

            for (int g = 1; g < tp_gpus; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaMemcpy(cmp_dec.data(), shards[g].logits,
                                      cmp_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (memcmp(ref_dec.data(), cmp_dec.data(), ref_dec.size() * sizeof(float)) != 0) {
                    mp_all_gpus_synced = false;
                }
            }

            for (int b = 0; b < MP_BATCH; ++b) {
                const float *row = &ref_dec[(size_t)b * VOCAB];
                cur_batch_tok[b] = checked_greedy_token(row, VOCAB, greedy_tokens_ok);
            }
        }

        for (int g = 0; g < tp_gpus; ++g) {
            free_shard(shards[g]);
        }
    }

    free_shard(m0);

    bool passed = greedy_tokens_ok && mp_all_gpus_synced && (prefill_logits_digest != 0) &&
                  (decode_logits_digest != 0) && (kv_cache_digest != 0) &&
                  (device_count < 2 || (mp_allreduce_digest != 0 && mp_p2p_links_enabled == tp_gpus * (tp_gpus - 1)));

    /* Emit clean single-line JSON */
    printf("{\"passed\": %s, \"workload\": \"nvcc_llama_4layer_llm_engine_parity\", "
           "\"device_count\": %d, \"tp_gpus\": %d, \"mp_p2p_links_enabled\": %d, "
           "\"mp_all_gpus_synced\": %s, \"greedy_tokens_ok\": %s, \"generated_tokens\": [",
           passed ? "true" : "false",
           device_count, tp_gpus, mp_p2p_links_enabled,
           mp_all_gpus_synced ? "true" : "false", greedy_tokens_ok ? "true" : "false");
    for (int s = 0; s < DECODE_LEN; ++s) {
        printf("%s%d", s ? ", " : "", generated_tokens[s]);
    }
    printf("], \"prefill_logits_digest\": \"0x%016llx\", "
           "\"decode_logits_digest\": \"0x%016llx\", "
           "\"kv_cache_digest\": \"0x%016llx\", "
           "\"mp_allreduce_digest\": \"0x%016llx\"}\n",
           (unsigned long long)prefill_logits_digest,
           (unsigned long long)decode_logits_digest,
           (unsigned long long)kv_cache_digest,
           (unsigned long long)mp_allreduce_digest);
    fflush(stdout);

    return passed ? 0 : 1;
}
