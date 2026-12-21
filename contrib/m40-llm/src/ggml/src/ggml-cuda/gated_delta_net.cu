#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>
#include <cstdlib>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

static int gdn_v4_mode() {
    static const int mode = [] {
        const char * s = getenv("GGML_CUDA_GDN_V4");
        return s ? atoi(s) : 0;
    }();
    return mode;
}

static __device__ __forceinline__ float gdn_v4_ldg(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(GGML_CUDA_USE_PDL) || __CUDA_ARCH__ < GGML_CUDA_CC_HOPPER)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float4 gdn_v4_ldg4(const float4 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(GGML_CUDA_USE_PDL) || __CUDA_ARCH__ < GGML_CUDA_CC_HOPPER)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void gdn_v4_warp_reduce_sum2(float & a, float & b) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += ggml_cuda_shfl_xor(a, offset, 32);
        b += ggml_cuda_shfl_xor(b, offset, 32);
    }
}

template <bool replay>
static __device__ __forceinline__ void gdn_v4_store_rep_head(
        const gdn_replay_args & rep,
        uint32_t sequence,
        uint32_t h_idx,
        const uint3 neqk1_magic,
        int lane,
        const float4 k_f4,
        float raw_g,
        float beta_val) {
    if constexpr (replay) {
        if (rep.st[0] != nullptr) {
            if (h_idx < neqk1_magic.z) {
                float * dk = rep.st[0] + (int64_t) sequence * rep.st3[0] + (int64_t) h_idx * 128;
                reinterpret_cast<float4 *>(dk)[lane] = k_f4;
            }
            if (lane == 0) {
                rep.st[2][(int64_t) sequence * rep.st3[2] + h_idx] = raw_g;
                rep.st[3][(int64_t) sequence * rep.st3[3] + h_idx] = beta_val;
            }
        }
    }
}

template <bool replay>
static __device__ __forceinline__ void gdn_v4_col_hot_step(
        float4 s,
        const float4 k_f4,
        const float4 q_f4,
        float v_col,
        float g_val,
        float beta_val,
        float4 * s_out4,
        float * attn_data,
        int col,
        int lane,
        float scale,
        const gdn_replay_args & rep,
        uint32_t sequence,
        uint32_t h_idx) {
    float kv_shard = 0.0f;
    kv_shard += s.x * k_f4.x;
    kv_shard += s.y * k_f4.y;
    kv_shard += s.z * k_f4.z;
    kv_shard += s.w * k_f4.w;
    const float kv_col    = warp_reduce_sum<32>(kv_shard);
    const float delta_col = (v_col - g_val * kv_col) * beta_val;

    s.x = g_val * s.x + k_f4.x * delta_col;
    s.y = g_val * s.y + k_f4.y * delta_col;
    s.z = g_val * s.z + k_f4.z * delta_col;
    s.w = g_val * s.w + k_f4.w * delta_col;

    float attn_partial = 0.0f;
    attn_partial += s.x * q_f4.x;
    attn_partial += s.y * q_f4.y;
    attn_partial += s.z * q_f4.z;
    attn_partial += s.w * q_f4.w;
    const float attn_col = warp_reduce_sum<32, true>(attn_partial);

    s_out4[lane] = s;
    if (lane == 0) {
        attn_data[col] = attn_col * scale;
        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                rep.st[1][(int64_t) sequence * rep.st3[1] + (int64_t) h_idx * 128 + col] = v_col;
            }
        }
    }
}

template <bool replay>
static __device__ __forceinline__ void gdn_v4_col_cold(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        float         scale,
        const gdn_replay_args & rep,
        uint32_t      sequence,
        uint32_t      h_idx,
        uint32_t      iq1,
        uint32_t      iq3,
        int           col,
        int           lane,
        int           n_r) {
    constexpr int S_v = 128;
    const int64_t state_in_offset  = (int64_t) sequence * H * S_v * S_v + (int64_t) h_idx * S_v * S_v;
    const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
    const float4 * s_in4  = reinterpret_cast<const float4 *>(curr_state + state_in_offset + col * S_v);
    float4 *       s_out4 = reinterpret_cast<float4 *>(state + state_out_offset + col * S_v);
    float * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v;

    float4 s = s_in4[lane];

    if constexpr (replay) {
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            // Plain loads on rep.pk/pv/pgb avoid tex-cache aliasing if rep.st shares the buffer across slots.
            const float4 k_f4     = reinterpret_cast<const float4 *>(pk + t * rep.sk2)[lane];
            const float  v_col    = pv[t * rep.sv2 + col];
            const float  g_val    = expf(pgb[t * rep.sg2]);
            const float  beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float kv_shard = 0.0f;
            kv_shard += s.x * k_f4.x;
            kv_shard += s.y * k_f4.y;
            kv_shard += s.z * k_f4.z;
            kv_shard += s.w * k_f4.w;
            const float kv_col    = warp_reduce_sum<32>(kv_shard);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;

            s.x = g_val * s.x + k_f4.x * delta_col;
            s.y = g_val * s.y + k_f4.y * delta_col;
            s.z = g_val * s.z + k_f4.z * delta_col;
            s.w = g_val * s.w + k_f4.w * delta_col;
        }

        if (rep.keep) {
            s_out4[lane] = s;
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float   raw_g     = gdn_v4_ldg(g + gb_offset);
        const float   beta_val  = gdn_v4_ldg(beta + gb_offset);
        const float   v_col     = gdn_v4_ldg(v_t + col);

        const float4 k_f4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k_t) + lane);
        const float4 q_f4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q_t) + lane);

        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                const bool first = (col == 0);
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                    reinterpret_cast<float4 *>(dk)[lane] = k_f4;
                }
                if (lane == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_col;
                }
                if (first && lane == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = raw_g;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        const float g_val = expf(raw_g);
        float kv_shard = 0.0f;
        kv_shard += s.x * k_f4.x;
        kv_shard += s.y * k_f4.y;
        kv_shard += s.z * k_f4.z;
        kv_shard += s.w * k_f4.w;
        const float kv_col    = warp_reduce_sum<32>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        s.x = g_val * s.x + k_f4.x * delta_col;
        s.y = g_val * s.y + k_f4.y * delta_col;
        s.z = g_val * s.z + k_f4.z * delta_col;
        s.w = g_val * s.w + k_f4.w * delta_col;

        float attn_partial = 0.0f;
        attn_partial += s.x * q_f4.x;
        attn_partial += s.y * q_f4.y;
        attn_partial += s.z * q_f4.z;
        attn_partial += s.w * q_f4.w;
        const float attn_col = warp_reduce_sum<32, true>(attn_partial);

        if (lane == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += S_v * H;
    }

    if constexpr (replay) {
        if (rep.keep) {
            return;
        }
    }
    s_out4[lane] = s;
}

// V4=1 (CPW=1, grid=(H, n_seqs, 32)) and V4=3 (CPW=4, grid=(H, n_seqs, 8)), block=(32, 4, 1).
// Each warp owns CPW contiguous columns (1 warp = 1 column = 512 B coalesced float4 LDG.E.128/STG.E.128).
template <bool replay, int CPW>
__global__ void __launch_bounds__(128, 8)
gated_delta_net_cuda_v4_seq(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    constexpr int S_v = 128;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * CPW;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    int n_r = 0;
    if constexpr (replay) {
        n_r = rep.n_rep[sequence];
    }

    ggml_cuda_pdl_sync();
    if (n_tokens == 1 && (!replay || (n_r == 0 && !rep.keep))) {
        const int64_t state_in_offset  = (int64_t) sequence * H * S_v * S_v + (int64_t) h_idx * S_v * S_v;
        const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
        const float4 * s_in4  = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col0 * 32;
        float4 *       s_out4 = reinterpret_cast<float4 *>(state + state_out_offset) + col0 * 32;
        float * attn_data     = dst + ((int64_t) sequence * H + h_idx) * S_v;

        const float * q_t    = q + iq3 * sq3 + iq1 * sq1;
        const float * k_t    = k + iq3 * sq3 + iq1 * sq1;
        const float * v_t    = v + sequence * sv3 + h_idx * sv1;
        const int64_t gb_off = sequence * sb3 + h_idx * sb1;

        if constexpr (CPW == 1) {
            // Issue state DRAM load before q/k/g/beta and expf to maximize latency overlap.
            const float4 s        = s_in4[lane];
            const float  v_col    = gdn_v4_ldg(v_t + col0);
            const float  raw_g    = gdn_v4_ldg(g + gb_off);
            const float  beta_val = gdn_v4_ldg(beta + gb_off);
            const float4 k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k_t) + lane);
            const float4 q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q_t) + lane);
            const float  g_val    = expf(raw_g);

            if (col0 == 0) {
                gdn_v4_store_rep_head<replay>(rep, sequence, h_idx, neqk1_magic, lane, k_f4, raw_g, beta_val);
            }
            gdn_v4_col_hot_step<replay>(s, k_f4, q_f4, v_col, g_val, beta_val,
                s_out4, attn_data, col0, lane, scale, rep, sequence, h_idx);
        } else {
            const float  raw_g    = gdn_v4_ldg(g + gb_off);
            const float  beta_val = gdn_v4_ldg(beta + gb_off);
            const float4 k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k_t) + lane);
            const float4 q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q_t) + lane);
            const float  g_val    = expf(raw_g);

            if (col0 == 0) {
                gdn_v4_store_rep_head<replay>(rep, sequence, h_idx, neqk1_magic, lane, k_f4, raw_g, beta_val);
            }
            for (int c = 0; c < CPW; ++c, s_in4 += 32, s_out4 += 32) {
                const float4 s     = s_in4[lane];
                const float  v_col = gdn_v4_ldg(v_t + col0 + c);
                gdn_v4_col_hot_step<replay>(s, k_f4, q_f4, v_col, g_val, beta_val,
                    s_out4, attn_data, col0 + c, lane, scale, rep, sequence, h_idx);
            }
        }
        return;
    }

    for (int c = 0; c < CPW; ++c) {
        gdn_v4_col_cold<replay>(q, k, v, g, beta, curr_state, dst, state,
            H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            neqk1_magic, scale, rep, sequence, h_idx, iq1, iq3, col0 + c, lane, n_r);
    }
}

// V4=2: 2 contiguous columns/warp processed simultaneously (ILP=2 LDG.E.128, SHFL.BFLY, STG.E.128),
// grid=(H, n_seqs, 16), block=(32, 4, 1).
template <bool replay>
__global__ void __launch_bounds__(128, 8)
gated_delta_net_cuda_v4_pair(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    constexpr int S_v = 128;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * 2;
    const int      col1     = col0 + 1;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    int n_r = 0;
    if constexpr (replay) {
        n_r = rep.n_rep[sequence];
    }

    ggml_cuda_pdl_sync();
    if (n_tokens == 1 && (!replay || (n_r == 0 && !rep.keep))) {
        const int64_t state_in_offset  = (int64_t) sequence * H * S_v * S_v + (int64_t) h_idx * S_v * S_v;
        const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
        const float4 * s_in4  = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col0 * 32;
        float4 *       s_out4 = reinterpret_cast<float4 *>(state + state_out_offset) + col0 * 32;
        float * attn_data     = dst + ((int64_t) sequence * H + h_idx) * S_v;

        const float * q_t    = q + iq3 * sq3 + iq1 * sq1;
        const float * k_t    = k + iq3 * sq3 + iq1 * sq1;
        const float * v_t    = v + sequence * sv3 + h_idx * sv1;
        const int64_t gb_off = sequence * sb3 + h_idx * sb1;

        // Issue both column LDG.E.128 loads back-to-back before q/k/g/beta and expf.
        float4 s0 = s_in4[lane];
        float4 s1 = s_in4[32 + lane];
        const float  v0       = gdn_v4_ldg(v_t + col0);
        const float  v1       = gdn_v4_ldg(v_t + col1);
        const float  raw_g    = gdn_v4_ldg(g + gb_off);
        const float  beta_val = gdn_v4_ldg(beta + gb_off);
        const float4 k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k_t) + lane);
        const float4 q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q_t) + lane);
        const float  g_val    = expf(raw_g);

        if (col0 == 0) {
            gdn_v4_store_rep_head<replay>(rep, sequence, h_idx, neqk1_magic, lane, k_f4, raw_g, beta_val);
        }

        float kv0 = 0.0f;
        float kv1 = 0.0f;
        kv0 += s0.x * k_f4.x;
        kv1 += s1.x * k_f4.x;
        kv0 += s0.y * k_f4.y;
        kv1 += s1.y * k_f4.y;
        kv0 += s0.z * k_f4.z;
        kv1 += s1.z * k_f4.z;
        kv0 += s0.w * k_f4.w;
        kv1 += s1.w * k_f4.w;
        gdn_v4_warp_reduce_sum2(kv0, kv1);

        const float d0 = (v0 - g_val * kv0) * beta_val;
        const float d1 = (v1 - g_val * kv1) * beta_val;

        s0.x = g_val * s0.x + k_f4.x * d0;
        s1.x = g_val * s1.x + k_f4.x * d1;
        s0.y = g_val * s0.y + k_f4.y * d0;
        s1.y = g_val * s1.y + k_f4.y * d1;
        s0.z = g_val * s0.z + k_f4.z * d0;
        s1.z = g_val * s1.z + k_f4.z * d1;
        s0.w = g_val * s0.w + k_f4.w * d0;
        s1.w = g_val * s1.w + k_f4.w * d1;

        float a0 = 0.0f;
        float a1 = 0.0f;
        a0 += s0.x * q_f4.x;
        a1 += s1.x * q_f4.x;
        a0 += s0.y * q_f4.y;
        a1 += s1.y * q_f4.y;
        a0 += s0.z * q_f4.z;
        a1 += s1.z * q_f4.z;
        a0 += s0.w * q_f4.w;
        a1 += s1.w * q_f4.w;
        gdn_v4_warp_reduce_sum2(a0, a1);

        s_out4[lane]      = s0;
        s_out4[32 + lane] = s1;
        if (lane == 0) {
            attn_data[col0] = a0 * scale;
            attn_data[col1] = a1 * scale;
            if constexpr (replay) {
                if (rep.st[0] != nullptr) {
                    const int64_t base = (int64_t) sequence * rep.st3[1] + (int64_t) h_idx * S_v;
                    rep.st[1][base + col0] = v0;
                    rep.st[1][base + col1] = v1;
                }
            }
        }
        return;
    }

    gdn_v4_col_cold<replay>(q, k, v, g, beta, curr_state, dst, state,
        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, scale, rep, sequence, h_idx, iq1, iq3, col0, lane, n_r);
    gdn_v4_col_cold<replay>(q, k, v, g, beta, curr_state, dst, state,
        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, scale, rep, sequence, h_idx, iq1, iq3, col1, lane, n_r);
}

// V4=4: persistent grid=min(nsm*8, ceil(H*n_seqs*128/4)), block=(32, 4, 1).
// Eliminates wave quantization on 24 SMs (192 CTAs = exact 1 wave @ <=64 regs/thr)
// and keeps q/k/g/beta register-cached across each contiguous head chunk.
template <bool replay>
__global__ void __launch_bounds__(128, 8)
gated_delta_net_cuda_v4_persist(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       n_seqs,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    constexpr int S_v = 128;
    const int     lane       = threadIdx.x;
    const int64_t total_cols = H * n_seqs * S_v;
    const int64_t warp_id    = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int64_t num_warps  = (int64_t) gridDim.x * blockDim.y;
    const int64_t base       = total_cols / num_warps;
    const int64_t rem        = total_cols - base * num_warps;
    int64_t       task       = warp_id * base + (warp_id < rem ? warp_id : rem);
    const int64_t t_end      = task + base + (warp_id < rem ? 1 : 0);
    if (task >= t_end) {
        return;
    }

    int64_t  sh_key   = task >> 7;
    int      col      = (int) (task & 127);
    uint32_t sequence = (uint32_t) (sh_key / H);
    uint32_t h_idx    = (uint32_t) (sh_key - (int64_t) sequence * H);

    ggml_cuda_pdl_sync();
    while (task < t_end) {
        const int64_t rem_cols = t_end - task;
        const int     col_end  = (rem_cols < (int64_t) (S_v - col)) ? (col + (int) rem_cols) : S_v;
        const uint32_t iq1     = fastmodulo(h_idx, neqk1_magic);
        const uint32_t iq3     = fastdiv(sequence, rq3_magic);

        int n_r = 0;
        if constexpr (replay) {
            n_r = rep.n_rep[sequence];
        }

        if (n_tokens == 1 && (!replay || (n_r == 0 && !rep.keep))) {
            const float * q_t    = q + iq3 * sq3 + iq1 * sq1;
            const float * k_t    = k + iq3 * sq3 + iq1 * sq1;
            const float * v_t    = v + sequence * sv3 + h_idx * sv1;
            const int64_t gb_off = sequence * sb3 + h_idx * sb1;

            const float  raw_g    = gdn_v4_ldg(g + gb_off);
            const float  beta_val = gdn_v4_ldg(beta + gb_off);
            const float4 k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k_t) + lane);
            const float4 q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q_t) + lane);
            const float  g_val    = expf(raw_g);

            if (col == 0) {
                gdn_v4_store_rep_head<replay>(rep, sequence, h_idx, neqk1_magic, lane, k_f4, raw_g, beta_val);
            }

            const int64_t state_in_offset  = (int64_t) sequence * H * S_v * S_v + (int64_t) h_idx * S_v * S_v;
            const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * S_v * S_v;
            const float4 * s_in4  = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col * 32;
            float4 *       s_out4 = reinterpret_cast<float4 *>(state + state_out_offset) + col * 32;
            float * attn_data     = dst + ((int64_t) sequence * H + h_idx) * S_v;

            for (int c = col; c < col_end; ++c, s_in4 += 32, s_out4 += 32) {
                const float4 s     = s_in4[lane];
                const float  v_col = gdn_v4_ldg(v_t + c);
                gdn_v4_col_hot_step<replay>(s, k_f4, q_f4, v_col, g_val, beta_val,
                    s_out4, attn_data, c, lane, scale, rep, sequence, h_idx);
            }
        } else {
            for (int c = col; c < col_end; ++c) {
                gdn_v4_col_cold<replay>(q, k, v, g, beta, curr_state, dst, state,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, scale, rep, sequence, h_idx, iq1, iq3, c, lane, n_r);
            }
        }

        task += (col_end - col);
        col = 0;
        if (++h_idx == (uint32_t) H) {
            h_idx = 0;
            ++sequence;
        }
    }
}

template <int N>
static __device__ __forceinline__ void gdn_v4_warp_reduce_sum_n(float (&x)[N]) {
    if constexpr (N == 2) {
        gdn_v4_warp_reduce_sum2(x[0], x[1]);
    } else {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int c = 0; c < N; ++c) {
                x[c] += ggml_cuda_shfl_xor(x[c], offset, 32);
            }
        }
    }
}

static __device__ __forceinline__ float4 gdn_v4_ldcs4(const float4 * p) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldcs(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void gdn_v4_stcs4(float4 * p, const float4 v) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __stcs(p, v);
#else
    *p = v;
#endif
}

template <int CPW, bool CS = false>
static __device__ __forceinline__ void gdn_v4_store_state(
        float *        state,
        int64_t        H,
        uint32_t       sequence,
        uint32_t       h_idx,
        int            col0,
        int            lane,
        const float4 (&s)[CPW]) {
    constexpr int S_v = 128;
    const int64_t state_out_offset = ((int64_t) sequence * H + h_idx) * (S_v * S_v);
    float4 * s_out4 = reinterpret_cast<float4 *>(state + state_out_offset) + col0 * 32;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        if constexpr (CS) {
            gdn_v4_stcs4(s_out4 + c * 32 + lane, s[c]);
        } else {
            s_out4[c * 32 + lane] = s[c];
        }
    }
}

// V4=5 (CPW=2, MIN_CTAS=8, grid=(H, n_seqs, 16) = 512 CTAs @ H=32)
// V4=6 (CPW=4, MIN_CTAS=6, grid=(H, n_seqs, 8)  = 256 CTAs @ H=32)
// Single loop over total_steps = n_r + n_tokens with float4 s[CPW] kept in registers
// across all replay and new-token steps (one LDG.E.128 load before, one STG.E.128 store after,
// shared k_f4/q_f4/g/beta/expf per step, interleaved warp reductions, no gdn_v4_col_cold fallback).
// Note: inspect -Xptxas=-v REG/STACK/SHARED for both instantiations on SM_52.
template <bool replay, int CPW, int MIN_CTAS, bool CS = false>
__global__ void __launch_bounds__(128, MIN_CTAS)
gated_delta_net_cuda_v4_multi(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    static_assert(CPW == 2 || CPW == 4, "CPW must be 2 or 4");
    constexpr int S_v = 128;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * CPW;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    int n_r = 0;
    if constexpr (replay) {
        const int raw_n_r = rep.n_rep[sequence];
        n_r = raw_n_r > 0 ? raw_n_r : 0;
    }
    const int n_tok       = n_tokens > 0 ? (int) n_tokens : 0;
    const int total_steps = n_r + n_tok;

    const int64_t state_in_offset = ((int64_t) sequence * H + h_idx) * (S_v * S_v);
    const float4 * s_in4 = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col0 * 32;

    ggml_cuda_pdl_sync();
    // Issue all CPW coalesced 512 B/warp state loads once before entering the step loop.
    float4 s[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        s[c] = CS ? gdn_v4_ldcs4(s_in4 + c * 32 + lane) : s_in4[c * 32 + lane];
    }

    if constexpr (replay) {
        if (rep.keep && n_r == 0) {
            gdn_v4_store_state<CPW, CS>(state, H, sequence, h_idx, col0, lane, s);
        }
    }

    const float * pk_t = nullptr;
    const float * pv_t = nullptr;
    const float * pg_t = nullptr;
    const float * pb_t = nullptr;
    if constexpr (replay) {
        if (n_r > 0) {
            pk_t = rep.pk  + (int64_t) sequence * rep.sk3 + (int64_t) iq1   * rep.sk1;
            pv_t = rep.pv  + (int64_t) sequence * rep.sv3 + (int64_t) h_idx * rep.sv1 + col0;
            pg_t = rep.pgb + (int64_t) sequence * rep.sg3 + (int64_t) h_idx * rep.sg1;
            pb_t = pg_t + (int64_t) rep.n_pend * rep.sg2;
        }
    }

    int64_t qk_off    = 0;
    int64_t gb_off    = 0;
    const float * v_t = nullptr;
    float * attn_data = nullptr;
    if (n_tok > 0) {
        qk_off    = (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        gb_off    = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        v_t       = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
        attn_data = dst + ((int64_t) sequence * n_tok * H + h_idx) * S_v + col0;
    }

    for (int t = 0; t < total_steps; ++t) {
        const bool is_rep = replay && (t < n_r);

        float4 k_f4;
        float4 q_f4;
        float  v_col[CPW];
        float  raw_g;
        float  beta_val;

        if constexpr (replay) {
            if (is_rep) {
                // Plain loads on rep.pk/pv/pgb avoid tex-cache aliasing if rep.st shares the buffer across slots.
                k_f4     = reinterpret_cast<const float4 *>(pk_t)[lane];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    v_col[c] = pv_t[c];
                }
                raw_g    = pg_t[0];
                beta_val = pb_t[0];
                pk_t += rep.sk2;
                pv_t += rep.sv2;
                pg_t += rep.sg2;
                pb_t += rep.sg2;
            } else {
                k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
                q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q + qk_off) + lane);
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    v_col[c] = gdn_v4_ldg(v_t + c);
                }
                raw_g    = gdn_v4_ldg(g + gb_off);
                beta_val = gdn_v4_ldg(beta + gb_off);
                qk_off += sq2;
                gb_off += sb2;
                v_t    += sv2;

                if (rep.st[0] != nullptr) {
                    const int64_t tn = (int64_t) (t - n_r);
                    const bool first = (col0 == 0);
                    if (first && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + (CS ? (int64_t) ((uint32_t) sequence * (uint32_t) rep.st3[0] + (uint32_t) tn * (uint32_t) rep.st2[0] + h_idx * S_v)
                                                       : ((int64_t) sequence * rep.st3[0] + tn * rep.st2[0] + (int64_t) h_idx * S_v));
                        reinterpret_cast<float4 *>(dk)[lane] = k_f4;
                    }
                    if (lane == 0) {
                        float * dv = rep.st[1] + (CS ? (int64_t) ((uint32_t) sequence * (uint32_t) rep.st3[1] + (uint32_t) tn * (uint32_t) rep.st2[1] + h_idx * S_v + col0)
                                                       : ((int64_t) sequence * rep.st3[1] + tn * rep.st2[1] + (int64_t) h_idx * S_v + col0));
#pragma unroll
                        for (int c = 0; c < CPW; ++c) {
                            dv[c] = v_col[c];
                        }
                    }
                    if (first && lane == 0) {
                        if constexpr (CS) {
                            rep.st[2][(uint32_t) sequence * (uint32_t) rep.st3[2] + (uint32_t) tn * (uint32_t) rep.st2[2] + h_idx] = raw_g;
                            rep.st[3][(uint32_t) sequence * (uint32_t) rep.st3[3] + (uint32_t) tn * (uint32_t) rep.st2[3] + h_idx] = beta_val;
                        } else {
                            rep.st[2][(int64_t) sequence * rep.st3[2] + tn * rep.st2[2] + h_idx] = raw_g;
                            rep.st[3][(int64_t) sequence * rep.st3[3] + tn * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }
            }
        } else {
            k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
            q_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q + qk_off) + lane);
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                v_col[c] = gdn_v4_ldg(v_t + c);
            }
            raw_g    = gdn_v4_ldg(g + gb_off);
            beta_val = gdn_v4_ldg(beta + gb_off);
            qk_off += sq2;
            gb_off += sb2;
            v_t    += sv2;
        }

        const float g_val = expf(raw_g);

        float kv[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            kv[c] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            kv[c] += s[c].x * k_f4.x;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            kv[c] += s[c].y * k_f4.y;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            kv[c] += s[c].z * k_f4.z;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            kv[c] += s[c].w * k_f4.w;
        }
        gdn_v4_warp_reduce_sum_n(kv);

        float delta[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            delta[c] = (v_col[c] - g_val * kv[c]) * beta_val;
        }

#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c].x = g_val * s[c].x + k_f4.x * delta[c];
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c].y = g_val * s[c].y + k_f4.y * delta[c];
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c].z = g_val * s[c].z + k_f4.z * delta[c];
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c].w = g_val * s[c].w + k_f4.w * delta[c];
        }

        if constexpr (replay) {
            if (is_rep) {
                if (rep.keep && (t + 1 == n_r)) {
                    gdn_v4_store_state<CPW, CS>(state, H, sequence, h_idx, col0, lane, s);
                }
                continue;
            }
        }

        float attn[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            attn[c] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            attn[c] += s[c].x * q_f4.x;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            attn[c] += s[c].y * q_f4.y;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            attn[c] += s[c].z * q_f4.z;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            attn[c] += s[c].w * q_f4.w;
        }
        gdn_v4_warp_reduce_sum_n(attn);

        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                attn_data[c] = attn[c] * scale;
            }
        }
        attn_data += S_v * H;
    }

    if constexpr (replay) {
        if (rep.keep) {
            return;
        }
    }
    gdn_v4_store_state<CPW, CS>(state, H, sequence, h_idx, col0, lane, s);
}

// W12_GDN_OPT (GGML_CUDA_GDN_V4=10|11):
//   Decouples uint32 rep.st indexing from CS, sinks q_f4 load past is_rep/delta/s update
//   (REG:72 -> 64, STACK:0 -> 8 CTAs/SM = 50% occ), vectorizes aligned rep.st[1] to float4
//   (STG.E 6->2), and uses __ldg on s_in4 when curr_state != state.
//   V4=10: CS_ST=true  (STG.E.CS.128)
//   V4=11: CS_ST=false (STG.E.128)
template <bool replay, int CPW, int MIN_CTAS, bool USE_U32, bool CS_ST>
__global__ void __launch_bounds__(128, MIN_CTAS)
gated_delta_net_cuda_v4_multi_opt(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep,
        const bool    rep_st1_vec) {
    static_assert(CPW == 4, "gated_delta_net_cuda_v4_multi_opt expects CPW == 4");
    constexpr int S_v = 128;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * CPW;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    int n_r = 0;
    if constexpr (replay) {
        const int raw_n_r = rep.n_rep[sequence];
        n_r = raw_n_r > 0 ? raw_n_r : 0;
    }
    const int n_tok       = n_tokens > 0 ? (int) n_tokens : 0;
    const int total_steps = n_r + n_tok;

    const int64_t state_in_offset = ((int64_t) sequence * H + h_idx) * (S_v * S_v);
    const float4 * s_in4 = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col0 * 32;

    ggml_cuda_pdl_sync();
    float4 s[CPW];
    if (curr_state != state) {
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c] = gdn_v4_ldg4(s_in4 + c * 32 + lane);
        }
    } else {
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            s[c] = s_in4[c * 32 + lane];
        }
    }

    if constexpr (replay) {
        if (rep.keep && n_r == 0) {
            gdn_v4_store_state<CPW, CS_ST>(state, H, sequence, h_idx, col0, lane, s);
        }
    }

    const float * pk_t = nullptr;
    const float * pv_t = nullptr;
    const float * pg_t = nullptr;
    const float * pb_t = nullptr;
    if constexpr (replay) {
        if (n_r > 0) {
            pk_t = rep.pk  + (int64_t) sequence * rep.sk3 + (int64_t) iq1   * rep.sk1;
            pv_t = rep.pv  + (int64_t) sequence * rep.sv3 + (int64_t) h_idx * rep.sv1 + col0;
            pg_t = rep.pgb + (int64_t) sequence * rep.sg3 + (int64_t) h_idx * rep.sg1;
            pb_t = pg_t + (int64_t) rep.n_pend * rep.sg2;
        }
    }

    int64_t qk_off    = 0;
    int64_t gb_off    = 0;
    const float * v_t = nullptr;
    float * attn_data = nullptr;
    if (n_tok > 0) {
        qk_off    = (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        gb_off    = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        v_t       = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
        attn_data = dst + ((int64_t) sequence * n_tok * H + h_idx) * S_v + col0;
    }

    for (int t = 0; t < total_steps; ++t) {
        const bool is_rep = replay && (t < n_r);

        float4 k_f4;
        float  v_col[CPW];
        float  raw_g;
        float  beta_val;
        const int64_t qk_cur = qk_off;

        if constexpr (replay) {
            if (is_rep) {
                k_f4     = reinterpret_cast<const float4 *>(pk_t)[lane];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    v_col[c] = pv_t[c];
                }
                raw_g    = pg_t[0];
                beta_val = pb_t[0];
                pk_t += rep.sk2;
                pv_t += rep.sv2;
                pg_t += rep.sg2;
                pb_t += rep.sg2;
            } else {
                k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    v_col[c] = gdn_v4_ldg(v_t + c);
                }
                raw_g    = gdn_v4_ldg(g + gb_off);
                beta_val = gdn_v4_ldg(beta + gb_off);
                qk_off += sq2;
                gb_off += sb2;
                v_t    += sv2;

                if (rep.st[0] != nullptr) {
                    const int64_t tn = (int64_t) (t - n_r);
                    const bool first = (col0 == 0);
                    if (first && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + (USE_U32 ? (int64_t) ((uint32_t) sequence * (uint32_t) rep.st3[0] + (uint32_t) tn * (uint32_t) rep.st2[0] + h_idx * S_v)
                                                            : ((int64_t) sequence * rep.st3[0] + tn * rep.st2[0] + (int64_t) h_idx * S_v));
                        reinterpret_cast<float4 *>(dk)[lane] = k_f4;
                    }
                    if (lane == 0) {
                        float * dv = rep.st[1] + (USE_U32 ? (int64_t) ((uint32_t) sequence * (uint32_t) rep.st3[1] + (uint32_t) tn * (uint32_t) rep.st2[1] + h_idx * S_v + col0)
                                                            : ((int64_t) sequence * rep.st3[1] + tn * rep.st2[1] + (int64_t) h_idx * S_v + col0));
                        if (rep_st1_vec) {
                            *reinterpret_cast<float4 *>(dv) = make_float4(v_col[0], v_col[1], v_col[2], v_col[3]);
                        } else {
#pragma unroll
                            for (int c = 0; c < CPW; ++c) {
                                dv[c] = v_col[c];
                            }
                        }
                    }
                    if (first && lane == 0) {
                        if constexpr (USE_U32) {
                            rep.st[2][(uint32_t) sequence * (uint32_t) rep.st3[2] + (uint32_t) tn * (uint32_t) rep.st2[2] + h_idx] = raw_g;
                            rep.st[3][(uint32_t) sequence * (uint32_t) rep.st3[3] + (uint32_t) tn * (uint32_t) rep.st2[3] + h_idx] = beta_val;
                        } else {
                            rep.st[2][(int64_t) sequence * rep.st3[2] + tn * rep.st2[2] + h_idx] = raw_g;
                            rep.st[3][(int64_t) sequence * rep.st3[3] + tn * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }
            }
        } else {
            k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                v_col[c] = gdn_v4_ldg(v_t + c);
            }
            raw_g    = gdn_v4_ldg(g + gb_off);
            beta_val = gdn_v4_ldg(beta + gb_off);
            qk_off += sq2;
            gb_off += sb2;
            v_t    += sv2;
        }

        const float g_val = expf(raw_g);

        float kv[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) { kv[c] = 0.0f; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { kv[c] += s[c].x * k_f4.x; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { kv[c] += s[c].y * k_f4.y; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { kv[c] += s[c].z * k_f4.z; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { kv[c] += s[c].w * k_f4.w; }
        gdn_v4_warp_reduce_sum_n(kv);

        float delta[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            delta[c] = (v_col[c] - g_val * kv[c]) * beta_val;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { s[c].x = g_val * s[c].x + k_f4.x * delta[c]; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { s[c].y = g_val * s[c].y + k_f4.y * delta[c]; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { s[c].z = g_val * s[c].z + k_f4.z * delta[c]; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { s[c].w = g_val * s[c].w + k_f4.w * delta[c]; }

        if constexpr (replay) {
            if (is_rep) {
                if (rep.keep && (t + 1 == n_r)) {
                    gdn_v4_store_state<CPW, CS_ST>(state, H, sequence, h_idx, col0, lane, s);
                }
                continue;
            }
        }

        const float4 q_f4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q + qk_cur) + lane);
        float attn[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) { attn[c] = 0.0f; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { attn[c] += s[c].x * q_f4.x; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { attn[c] += s[c].y * q_f4.y; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { attn[c] += s[c].z * q_f4.z; }
#pragma unroll
        for (int c = 0; c < CPW; ++c) { attn[c] += s[c].w * q_f4.w; }
        gdn_v4_warp_reduce_sum_n(attn);

        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                attn_data[c] = attn[c] * scale;
            }
        }
        attn_data += S_v * H;
    }

    if constexpr (replay) {
        if (rep.keep) {
            return;
        }
    }
    gdn_v4_store_state<CPW, CS_ST>(state, H, sequence, h_idx, col0, lane, s);
}

// Wave 9 Patch 3:
// V4=7 (CPW=8, MIN_CTAS=6,  block=(32,4)=128, grid=(H, n_seqs, 4)=128 CTAs @ H=32 -> 1 wave @ REG<=80)
// V4=8 (CPW=8, MIN_CTAS=11, block=(32,2)=64,  grid=(H, n_seqs, 8)=256 CTAs @ H=32 -> 1 wave @ REG<=88)
// Halves q/k/g/beta loads and expf vs V4=6 (CPW=4), removes the wave-2 tail, vectorizes v/rep.st[1]/dst
// as float4 (gated by v4_vec_aligned in launch_gated_delta_net), and processes 8 cols in two 4-col halves
// with deferred q_f4 load plus recomputed pb_t and s_out4 to minimize peak register pressure.
// Note: inspect -Xptxas=-v REG/STACK/SHARED for both replay=false and replay=true on SM_52.
template <bool replay, int MIN_CTAS>
__global__ void __launch_bounds__((MIN_CTAS == 11 ? 64 : 128), MIN_CTAS)
gated_delta_net_cuda_v4_cpw8(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    constexpr int CPW = 8;
    constexpr int S_v = 128;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * CPW;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    int n_r = 0;
    if constexpr (replay) {
        const int raw_n_r = rep.n_rep[sequence];
        n_r = raw_n_r > 0 ? raw_n_r : 0;
    }
    const int n_tok       = n_tokens > 0 ? (int) n_tokens : 0;
    const int total_steps = n_r + n_tok;

    const int64_t state_in_offset = ((int64_t) sequence * H + h_idx) * (S_v * S_v);
    const float4 * s_in4 = reinterpret_cast<const float4 *>(curr_state + state_in_offset) + col0 * 32;

    ggml_cuda_pdl_sync();
    // Issue all 8 coalesced 512 B/warp state loads once before entering the step loop.
    float4 s[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        s[c] = s_in4[c * 32 + lane];
    }

    if constexpr (replay) {
        if (rep.keep && n_r == 0) {
            gdn_v4_store_state<CPW>(state, H, sequence, h_idx, col0, lane, s);
            if (n_tok == 0) {
                return;
            }
        }
    }

    const float * pk_t = nullptr;
    const float * pv_t = nullptr;
    const float * pg_t = nullptr;
    if constexpr (replay) {
        if (n_r > 0) {
            pk_t = rep.pk  + (int64_t) sequence * rep.sk3 + (int64_t) iq1   * rep.sk1;
            pv_t = rep.pv  + (int64_t) sequence * rep.sv3 + (int64_t) h_idx * rep.sv1 + col0;
            pg_t = rep.pgb + (int64_t) sequence * rep.sg3 + (int64_t) h_idx * rep.sg1;
        }
    }

    int64_t qk_off    = 0;
    int64_t gb_off    = 0;
    const float * v_t = nullptr;
    float * attn_data = nullptr;
    if (n_tok > 0) {
        qk_off    = (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        gb_off    = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        v_t       = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
        attn_data = dst + ((int64_t) sequence * n_tok * H + h_idx) * S_v + col0;
    }

    for (int t = 0; t < total_steps; ++t) {
        const bool is_rep = replay && (t < n_r);

        float4 k_f4;
        float  raw_g;
        float  beta_val;
        if constexpr (replay) {
            if (is_rep) {
                // Plain loads on rep.pk/pv/pgb avoid tex-cache aliasing if rep.st shares the buffer across slots.
                k_f4     = reinterpret_cast<const float4 *>(pk_t)[lane];
                raw_g    = pg_t[0];
                beta_val = pg_t[(int64_t) rep.n_pend * rep.sg2];
            } else {
                k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
                raw_g    = gdn_v4_ldg(g + gb_off);
                beta_val = gdn_v4_ldg(beta + gb_off);
                if (rep.st[0] != nullptr) {
                    const int64_t tn = (int64_t) (t - n_r);
                    const bool first = (col0 == 0);
                    if (first && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + (int64_t) sequence * rep.st3[0] + tn * rep.st2[0] + (int64_t) h_idx * S_v;
                        reinterpret_cast<float4 *>(dk)[lane] = k_f4;
                    }
                    if (first && lane == 0) {
                        rep.st[2][(int64_t) sequence * rep.st3[2] + tn * rep.st2[2] + h_idx] = raw_g;
                        rep.st[3][(int64_t) sequence * rep.st3[3] + tn * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }
        } else {
            k_f4     = gdn_v4_ldg4(reinterpret_cast<const float4 *>(k + qk_off) + lane);
            raw_g    = gdn_v4_ldg(g + gb_off);
            beta_val = gdn_v4_ldg(beta + gb_off);
        }

        const float g_val = expf(raw_g);

#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float4 v4;
            if constexpr (replay) {
                if (is_rep) {
                    v4 = reinterpret_cast<const float4 *>(pv_t)[hh];
                } else {
                    v4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(v_t) + hh);
                    if (rep.st[0] != nullptr && lane == 0) {
                        const int64_t tn = (int64_t) (t - n_r);
                        float * dv = rep.st[1] + (int64_t) sequence * rep.st3[1] + tn * rep.st2[1] + (int64_t) h_idx * S_v + col0;
                        reinterpret_cast<float4 *>(dv)[hh] = v4;
                    }
                }
            } else {
                v4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(v_t) + hh);
            }

            const int c0 = hh * 4;
            float kv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv[c] += s[c0 + c].x * k_f4.x;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv[c] += s[c0 + c].y * k_f4.y;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv[c] += s[c0 + c].z * k_f4.z;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv[c] += s[c0 + c].w * k_f4.w;
            }
            gdn_v4_warp_reduce_sum_n(kv);

            const float dl[4] = {
                (v4.x - g_val * kv[0]) * beta_val,
                (v4.y - g_val * kv[1]) * beta_val,
                (v4.z - g_val * kv[2]) * beta_val,
                (v4.w - g_val * kv[3]) * beta_val,
            };

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s[c0 + c].x = g_val * s[c0 + c].x + k_f4.x * dl[c];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s[c0 + c].y = g_val * s[c0 + c].y + k_f4.y * dl[c];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s[c0 + c].z = g_val * s[c0 + c].z + k_f4.z * dl[c];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s[c0 + c].w = g_val * s[c0 + c].w + k_f4.w * dl[c];
            }
        }

        if constexpr (replay) {
            if (is_rep) {
                pk_t += rep.sk2;
                pv_t += rep.sv2;
                pg_t += rep.sg2;
                if (rep.keep && (t + 1 == n_r)) {
                    gdn_v4_store_state<CPW>(state, H, sequence, h_idx, col0, lane, s);
                }
                continue;
            }
        }

        // Deferred q_f4 load: k_f4, g_val, beta_val are dead across the attn phase.
        const float4 q_f4 = gdn_v4_ldg4(reinterpret_cast<const float4 *>(q + qk_off) + lane);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c0 = hh * 4;
            float attn[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                attn[c] += s[c0 + c].x * q_f4.x;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                attn[c] += s[c0 + c].y * q_f4.y;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                attn[c] += s[c0 + c].z * q_f4.z;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                attn[c] += s[c0 + c].w * q_f4.w;
            }
            gdn_v4_warp_reduce_sum_n(attn);

            if (lane == 0) {
                reinterpret_cast<float4 *>(attn_data)[hh] = make_float4(
                    attn[0] * scale, attn[1] * scale, attn[2] * scale, attn[3] * scale);
            }
        }

        qk_off    += sq2;
        gb_off    += sb2;
        v_t       += sv2;
        attn_data += S_v * H;
    }

    if constexpr (replay) {
        if (rep.keep) {
            return;
        }
    }
    gdn_v4_store_state<CPW>(state, H, sequence, h_idx, col0, lane, s);
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if constexpr (!KDA && !keep_rs_t) {
        const int v4_mode = gdn_v4_mode();
        if (v4_mode >= 1 && v4_mode <= 9 && S_v == 128 && H > 0 && n_seqs > 0 && warp_size == 32) {
            const bool v4_aligned =
                (((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) s_d | (uintptr_t) state_d) & 15) == 0 &&
                ((sq1 & 3) == 0) && ((sq2 & 3) == 0) && ((sq3 & 3) == 0) &&
                (!replay || (
                    (rep.pk    == nullptr || ((((uintptr_t) rep.pk    & 15) == 0) && ((rep.sk1 & 3) == 0) && ((rep.sk2 & 3) == 0) && ((rep.sk3 & 3) == 0))) &&
                    (rep.st[0] == nullptr || ((((uintptr_t) rep.st[0] & 15) == 0) && ((rep.st2[0] & 3) == 0) && ((rep.st3[0] & 3) == 0)))
                ));
            if (v4_aligned) {
                const uint3 neqk1_magic = init_fastdiv_values(neqk1);
                const uint3 rq3_magic   = init_fastdiv_values(rq3);
                const dim3  block_v4(32, 4, 1);
                if (v4_mode == 1) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 32), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_seq<replay, 1>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                } else if (v4_mode == 2) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 16), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_pair<replay>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                } else if (v4_mode == 3) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_seq<replay, 4>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                } else if (v4_mode == 4) {
                    const int64_t total_cols = H * n_seqs * 128;
                    const int64_t max_ctas   = (total_cols + 3) / 4;
                    const int64_t cap_ctas   = (int64_t) nsm * 8;
                    const int     num_ctas   = (int) (max_ctas < cap_ctas ? max_ctas : cap_ctas);
                    const ggml_cuda_kernel_launch_params lp(dim3(num_ctas, 1, 1), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_persist<replay>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                } else if (v4_mode == 5) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 16), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi<replay, 2, 8>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                } else if (v4_mode == 7 || v4_mode == 8) {
                    const bool v4_vec_aligned =
                        (((uintptr_t) v_d | (uintptr_t) dst_d) & 15) == 0 &&
                        ((sv1 & 3) == 0) && ((sv2 & 3) == 0) && ((sv3 & 3) == 0) &&
                        (!replay || (
                            (rep.pv    == nullptr || ((((uintptr_t) rep.pv    & 15) == 0) && ((rep.sv1 & 3) == 0) && ((rep.sv2 & 3) == 0) && ((rep.sv3 & 3) == 0))) &&
                            (rep.st[1] == nullptr || ((((uintptr_t) rep.st[1] & 15) == 0) && ((rep.st2[1] & 3) == 0) && ((rep.st3[1] & 3) == 0)))
                        ));
                    if (!v4_vec_aligned) {
                        const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4, 0, stream);
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi<replay, 4, 6>, lp,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                        return;
                    }
                    if (v4_mode == 7) {
                        const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 4), block_v4, 0, stream);
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_cpw8<replay, 6>, lp,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    } else {
                        const dim3 block_v4_2w(32, 2, 1);
                        const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4_2w, 0, stream);
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_cpw8<replay, 11>, lp,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    }
                    return;
                } else if (v4_mode == 10 || v4_mode == 11) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4, 0, stream);
                    bool u32_ok = true;
                    bool rep_st1_vec = false;
                    if constexpr (replay) {
                        if (rep.st[0] != nullptr && n_tokens > 0) {
                            const uint64_t max_u32 = 0xffffffffULL;
                            const uint64_t t_hs    = (uint64_t) H * 128ULL;
                            const uint64_t ns      = (uint64_t) (n_seqs - 1);
                            const uint64_t nt      = (uint64_t) (n_tokens - 1);
                            for (int ri = 0; ri < 4; ++ri) {
                                if (rep.st2[ri] < 0 || rep.st3[ri] < 0 || t_hs > max_u32) {
                                    u32_ok = false;
                                    break;
                                }
                                const uint64_t s3 = (uint64_t) rep.st3[ri];
                                const uint64_t s2 = (uint64_t) rep.st2[ri];
                                if ((ns > 0 && s3 > (max_u32 - t_hs) / ns) ||
                                    (nt > 0 && s2 > (max_u32 - t_hs - ns * s3) / nt)) {
                                    u32_ok = false;
                                    break;
                                }
                            }
                            rep_st1_vec = rep.st[1] != nullptr && (uintptr_t(rep.st[1]) & 15) == 0 &&
                                          (rep.st2[1] & 3) == 0 && (rep.st3[1] & 3) == 0;
                        }
                    }
                    if (v4_mode == 10) {
                        if (u32_ok) {
                            ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi_opt<replay, 4, 8, true, true>, lp,
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, rep_st1_vec);
                        } else {
                            ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi_opt<replay, 4, 8, false, true>, lp,
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, rep_st1_vec);
                        }
                    } else {
                        if (u32_ok) {
                            ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi_opt<replay, 4, 8, true, false>, lp,
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, rep_st1_vec);
                        } else {
                            ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi_opt<replay, 4, 8, false, false>, lp,
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, rep_st1_vec);
                        }
                    }
                    return;
                } else if (v4_mode == 9) {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4, 0, stream);
                    bool cs_u32_ok = true;
                    if constexpr (replay) {
                        if (rep.st[0] != nullptr && n_tokens > 0) {
                            const uint64_t max_u32 = 0xffffffffULL;
                            const uint64_t t_hs    = (uint64_t) H * 128ULL;
                            const uint64_t ns      = (uint64_t) (n_seqs - 1);
                            const uint64_t nt      = (uint64_t) (n_tokens - 1);
                            for (int ri = 0; ri < 4; ++ri) {
                                if (rep.st2[ri] < 0 || rep.st3[ri] < 0 || t_hs > max_u32) {
                                    cs_u32_ok = false;
                                    break;
                                }
                                const uint64_t s3 = (uint64_t) rep.st3[ri];
                                const uint64_t s2 = (uint64_t) rep.st2[ri];
                                if ((ns > 0 && s3 > (max_u32 - t_hs) / ns) ||
                                    (nt > 0 && s2 > (max_u32 - t_hs - ns * s3) / nt)) {
                                    cs_u32_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (cs_u32_ok) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi<replay, 4, 6, true>, lp,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi<replay, 4, 6, false>, lp,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    }
                    return;
                } else {
                    const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, 8), block_v4, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_v4_multi<replay, 4, 6, false>, lp,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                    return;
                }
            }
        }
    }
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

// ===========================================================================
// PF_GDN_WY_OPT_V1: Opt-in Chunkwise WY FP32 kernels for prefill on sm_52
// Controlled by GGML_CUDA_GDN_WY:
//   0 (default): disabled (uses existing serial / V4 kernels)
//   1: C=32, S_sh[128][32] + W_sh[32][32] + D_sh[32][32] = 24576 B exact (4 CTAs/SM)
//   2: C=16, S_sh[128][32] + W_sh[16][32] + D_sh[16][32] = 20480 B (4 CTAs/SM, 1/2 ws)
//   3: C=32, register-resident S[16] per thread, 14336 B smem (0 S_sh reads, 4 CTAs/SM)
// Math (exact FP32, zero cancellation in Gamma_{t,j}, safe tail padding):
//   L_{t,j} = beta_t * Gamma_{t,j} * (k_t^T k_j)  (j < t)
//   T       = (I + L)^{-1}                        (warp-parallel row fwd-sub, 0 barriers)
//   W_wy    = T * (diag(beta * Gamma) * K)
//   U_wy    = T * (diag(beta) * V)
//   P_{t,j} = scale * Gamma_{t,j} * (q_t^T k_j)   (j <= t)
//   Q_hat   = scale * diag(Gamma) * Q - P * W_wy
//   O_0     = P * U_wy
//   delta   = U_wy - W_wy * S_{-1}
//   O       = O_0  + Q_hat * S_{-1}
//   S_last  = Gamma_{c_len-1} * S_{-1} + K_tilde^T * delta
// ===========================================================================
static int gdn_wy_mode() {
    static const int mode = [] {
        const char * s = getenv("GGML_CUDA_GDN_WY");
        return s ? atoi(s) : 0;
    }();
    return mode;
}

static constexpr int gdn_wy_D = 128;

// Generic Chunkwise WY prep kernel for C = 16 or C = 32 (D = 128).
// Uses warp-parallel register forward substitution for T = (I + L)^{-1} (0 barriers in inversion)
// and float4 coalesced loads of q/k/v when aligned.
template <int C>
static __global__ void __launch_bounds__(256, 4)
gdn_wy_prep_opt_f32(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__       ws_W,
        float * __restrict__       ws_U,
        float * __restrict__       ws_Qh,
        float * __restrict__       ws_O0,
        float * __restrict__       ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale) {
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    constexpr int ROWS_PER_WARP = C / 8; // C=32 -> 4, C=16 -> 2
    // C=32: 4096*3 + 4224*2 + 384 = 21120 B <= 24576 B -> 4 CTAs/SM on sm_52.
    // C=16: 1024*3 + 2112*2 + 192 =  7488 B -> 4+ CTAs/SM on sm_52.
    __shared__ float L_sh[C][C];
    __shared__ float T_sh[C][C];
    __shared__ float P_sh[C][C];
    __shared__ float X_sh[C][33];
    __shared__ float Y_sh[C][33];
    __shared__ float g_sh[C];
    __shared__ float b_sh[C];
    __shared__ float G_sh[C];

    const int      cb       = blockIdx.x;
    const uint32_t h_idx    = blockIdx.y;
    const uint32_t sequence = blockIdx.z;
    const uint32_t iq1      = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    const int64_t t0    = chunk_start + (int64_t) cb * C;
    const int     c_len = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);

    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;

    const bool qk_vec = (((uintptr_t) q_base | (uintptr_t) k_base) & 15u) == 0 && ((sq2 & 3) == 0);
    const bool v_vec  = (((uintptr_t) v_base) & 15u) == 0 && ((sv2 & 3) == 0);

    const int tid = threadIdx.x;
    const int tr  = tid >> 5;  // 0..7
    const int tc  = tid & 31;  // 0..31

    // 1. Load gates & betas; zero-pad tail tokens.
    if (tid < C) {
        const float * g_base = g + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        g_sh[tid] = tid < c_len ? __ldg(&g_base[(t0 + tid) * sb2]) : 0.0f;
        b_sh[tid] = tid < c_len ? __ldg(&b_base[(t0 + tid) * sb2]) : 0.0f;
    }
    __syncthreads();

    if (tid < C) {
        const int64_t wsg_off = (((int64_t) sequence * H + h_idx) * batch_chunks + cb) * (C + 1);
        float gp = 0.0f;
        for (int m = 0; m <= tid; ++m) {
            gp += g_sh[m];
        }
        G_sh[tid] = tid < c_len ? expf(gp) : 0.0f;

        float gr = 0.0f;
        for (int m = tid + 1; m < c_len; ++m) {
            gr += g_sh[m];
        }
        ws_g[wsg_off + tid] = tid < c_len ? expf(gr) : 0.0f;
        if (tid == 0) {
            float gt = 0.0f;
            for (int m = 0; m < c_len; ++m) {
                gt += g_sh[m];
            }
            ws_g[wsg_off + C] = expf(gt);
        }
    }

    // 2. Accumulate raw K*K^T and Q*K^T across D=128 in strips of 32.
    float l_acc[ROWS_PER_WARP];
    float p_acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        l_acc[r] = 0.0f;
        p_acc[r] = 0.0f;
    }

    const int ld_t = tid >> 3;        // 0..31 (8 threads per row * float4 = 32 floats)
    const int ld_c = (tid & 7) << 2;  // 0, 4, ..., 28

    for (int d0 = 0; d0 < gdn_wy_D; d0 += 32) {
        if (qk_vec) {
            if (ld_t < C) {
                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (ld_t < c_len) {
                    kv = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + ld_t) * sq2 + d0 + ld_c));
                    qv = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + ld_t) * sq2 + d0 + ld_c));
                }
                X_sh[ld_t][ld_c + 0] = kv.x; X_sh[ld_t][ld_c + 1] = kv.y;
                X_sh[ld_t][ld_c + 2] = kv.z; X_sh[ld_t][ld_c + 3] = kv.w;
                Y_sh[ld_t][ld_c + 0] = qv.x; Y_sh[ld_t][ld_c + 1] = qv.y;
                Y_sh[ld_t][ld_c + 2] = qv.z; Y_sh[ld_t][ld_c + 3] = qv.w;
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int t = tr + r * 8;
                if (t < c_len) {
                    X_sh[t][tc] = __ldg(&k_base[(t0 + t) * sq2 + d0 + tc]);
                    Y_sh[t][tc] = __ldg(&q_base[(t0 + t) * sq2 + d0 + tc]);
                } else {
                    X_sh[t][tc] = 0.0f;
                    Y_sh[t][tc] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (tc < C) {
#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                const float kj = X_sh[tc][s];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    const int t = tr * ROWS_PER_WARP + r;
                    l_acc[r] = fmaf(X_sh[t][s], kj, l_acc[r]);
                    p_acc[r] = fmaf(Y_sh[t][s], kj, p_acc[r]);
                }
            }
        }
        __syncthreads();
    }

    // 3. Apply exact non-cancelling decay Gamma_{t,j}, beta, and scale.
    if (tc < C) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            float lv = 0.0f;
            float pv = 0.0f;
            if (t < c_len && tc <= t) {
                float gs = 0.0f;
                for (int m = tc + 1; m <= t; ++m) {
                    gs += g_sh[m];
                }
                const float gam = expf(gs);
                pv = scale * gam * p_acc[r];
                if (tc < t) {
                    lv = b_sh[t] * gam * l_acc[r];
                }
            }
            L_sh[t][tc] = lv;
            P_sh[t][tc] = pv;
        }
    }
    __syncthreads();

    // 4. Exact unit lower-triangular inversion T = (I + L)^{-1} via warp-parallel
    //    row-wise forward substitution (0 __syncthreads during inversion!).
    //    Each warp owns ROWS_PER_WARP rows; lane tc holds column tc.
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = tr * ROWS_PER_WARP + r;
        float x = (tc == row) ? 1.0f : (tc < row ? -L_sh[row][tc] : 0.0f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = __shfl_sync(0xffffffffu, x, pivot);
            if (tc < pivot) {
                x = fmaf(-xp, L_sh[pivot][tc], x);
            }
        }
        if (tc < C) {
            T_sh[row][tc] = x;
        }
    }
    __syncthreads();

    // 5. Compute W_wy = T*(beta*Gamma*K), U_wy = T*(beta*V),
    //    Q_hat = scale*Gamma*Q - P*W_wy, O_0 = P*U_wy in D strips of 32.
    const int64_t ws_off = (((int64_t) sequence * H + h_idx) * batch_chunks + cb) * (C * gdn_wy_D);
    for (int d0 = 0; d0 < gdn_wy_D; d0 += 32) {
        if (qk_vec && v_vec) {
            if (ld_t < C) {
                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (ld_t < c_len) {
                    const float bt  = b_sh[ld_t];
                    const float bgt = bt * G_sh[ld_t];
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + ld_t) * sq2 + d0 + ld_c));
                    const float4 vr = __ldg(reinterpret_cast<const float4 *>(v_base + (t0 + ld_t) * sv2 + d0 + ld_c));
                    kv = make_float4(bgt * kr.x, bgt * kr.y, bgt * kr.z, bgt * kr.w);
                    vv = make_float4(bt  * vr.x, bt  * vr.y, bt  * vr.z, bt  * vr.w);
                }
                X_sh[ld_t][ld_c + 0] = kv.x; X_sh[ld_t][ld_c + 1] = kv.y;
                X_sh[ld_t][ld_c + 2] = kv.z; X_sh[ld_t][ld_c + 3] = kv.w;
                Y_sh[ld_t][ld_c + 0] = vv.x; Y_sh[ld_t][ld_c + 1] = vv.y;
                Y_sh[ld_t][ld_c + 2] = vv.z; Y_sh[ld_t][ld_c + 3] = vv.w;
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int t = tr + r * 8;
                if (t < c_len) {
                    const float bt = b_sh[t];
                    X_sh[t][tc] = (bt * G_sh[t]) * __ldg(&k_base[(t0 + t) * sq2 + d0 + tc]);
                    Y_sh[t][tc] = bt * __ldg(&v_base[(t0 + t) * sv2 + d0 + tc]);
                } else {
                    X_sh[t][tc] = 0.0f;
                    Y_sh[t][tc] = 0.0f;
                }
            }
        }
        __syncthreads();

        float w_acc[ROWS_PER_WARP];
        float u_acc[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            float wa = 0.0f;
            float ua = 0.0f;
            for (int m = 0; m <= t; ++m) {
                const float tm = T_sh[t][m];
                wa = fmaf(tm, X_sh[m][tc], wa);
                ua = fmaf(tm, Y_sh[m][tc], ua);
            }
            w_acc[r] = wa;
            u_acc[r] = ua;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            const int64_t dst_i = ws_off + t * gdn_wy_D + d0 + tc;
            ws_W[dst_i] = w_acc[r];
            ws_U[dst_i] = u_acc[r];
            X_sh[t][tc] = w_acc[r];
            Y_sh[t][tc] = u_acc[r];
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            float qh = t < c_len ? (scale * G_sh[t]) * __ldg(&q_base[(t0 + t) * sq2 + d0 + tc]) : 0.0f;
            float o0 = 0.0f;
            for (int m = 0; m <= t; ++m) {
                const float pm = P_sh[t][m];
                qh = fmaf(-pm, X_sh[m][tc], qh);
                o0 = fmaf( pm, Y_sh[m][tc], o0);
            }
            const int64_t dst_i = ws_off + t * gdn_wy_D + d0 + tc;
            ws_Qh[dst_i] = qh;
            ws_O0[dst_i] = o0;
        }
        __syncthreads();
    }
}

// Scan kernel (WY=1 for C=32, WY=2 for C=16):
// C=32: S_sh[128][32] (16384) + W_sh[32][32] (4096) + D_sh[32][32] (4096) = 24576 B EXACT -> 4 CTAs/SM on sm_52!
// Zero bank conflicts throughout the chunk loop (W_sh broadcasts across warp; S_sh/D_sh indexed by tc=0..31).
template <int C>
static __global__ void __launch_bounds__(256, 4)
gdn_wy_scan_opt_f32(
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_Qh,
        const float * __restrict__ ws_O0,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    constexpr int ROWS_PER_WARP = C / 8;
    __shared__ float S_sh[gdn_wy_D][32];
    __shared__ float W_sh[C][32];
    __shared__ float D_sh[C][32];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col0     = blockIdx.z * 32;
    const uint32_t iq1      = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    const int tid = threadIdx.x;
    const int tr  = tid >> 5;  // 0..7
    const int tc  = tid & 31;  // 0..31

    const int64_t st_off = ((int64_t) sequence * H + h_idx) * (gdn_wy_D * gdn_wy_D);
    const float * s_in   = curr_state + st_off;
    float *       s_out  = state_out + st_off;

    // Load initial state slice [128, 32] (transposed layout s[col * 128 + i]).
    for (int idx = tid; idx < gdn_wy_D * 32; idx += 256) {
        const int c = idx >> 7;
        const int i = idx & 127;
        S_sh[i][c] = s_in[(col0 + c) * gdn_wy_D + i];
    }
    __syncthreads();

    const float * k_base   = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    float *       dst_base = dst + ((int64_t) sequence * n_tokens * H + h_idx) * gdn_wy_D + col0 + tc;
    const int64_t ws_base  = ((int64_t) sequence * H + h_idx) * batch_chunks * (C * gdn_wy_D);
    const int64_t wsg_base = ((int64_t) sequence * H + h_idx) * batch_chunks * (C + 1);

    for (int cb = 0; cb < batch_chunks; ++cb) {
        const int64_t t0      = chunk_start + (int64_t) cb * C;
        const int     c_len   = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);
        const int64_t ws_off  = ws_base + (int64_t) cb * (C * gdn_wy_D) + col0 + tc;
        const int64_t wsg_off = wsg_base + (int64_t) cb * (C + 1);

        float d_acc[ROWS_PER_WARP];
        float o_acc[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            d_acc[r] = __ldg(&ws_U[ws_off + t * gdn_wy_D]);
            o_acc[r] = __ldg(&ws_O0[ws_off + t * gdn_wy_D]);
        }

        const int64_t ws_d_off = ws_base + (int64_t) cb * (C * gdn_wy_D) + tc;

        // delta = U_wy - W_wy * S_sh
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 32) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int t = tr + r * 8;
                W_sh[t][tc] = __ldg(&ws_W[ws_d_off + t * gdn_wy_D + d0]);
            }
            __syncthreads();

#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                const float sv = S_sh[d0 + s][tc];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    d_acc[r] = fmaf(-W_sh[tr * ROWS_PER_WARP + r][s], sv, d_acc[r]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            D_sh[tr * ROWS_PER_WARP + r][tc] = d_acc[r];
        }

        // O = O_0 + Q_hat * S_sh
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 32) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int t = tr + r * 8;
                W_sh[t][tc] = __ldg(&ws_Qh[ws_d_off + t * gdn_wy_D + d0]);
            }
            __syncthreads();

#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                const float sv = S_sh[d0 + s][tc];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    o_acc[r] = fmaf(W_sh[tr * ROWS_PER_WARP + r][s], sv, o_acc[r]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int t = tr * ROWS_PER_WARP + r;
            if (t < c_len) {
                dst_base[(t0 + t) * H * gdn_wy_D] = o_acc[r];
            }
        }

        // S_sh = g_last * S_sh + K_tilde^T * D_sh
        const float g_last = __ldg(&ws_g[wsg_off + C]);
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 32) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int t = tr + r * 8;
                W_sh[t][tc] = t < c_len ? __ldg(&ws_g[wsg_off + t]) * __ldg(&k_base[(t0 + t) * sq2 + d0 + tc]) : 0.0f;
            }
            __syncthreads();

            float s0 = g_last * S_sh[d0 + tr * 4 + 0][tc];
            float s1 = g_last * S_sh[d0 + tr * 4 + 1][tc];
            float s2 = g_last * S_sh[d0 + tr * 4 + 2][tc];
            float s3 = g_last * S_sh[d0 + tr * 4 + 3][tc];
#pragma unroll 4
            for (int t = 0; t < C; ++t) {
                const float dv = D_sh[t][tc];
                s0 = fmaf(W_sh[t][tr * 4 + 0], dv, s0);
                s1 = fmaf(W_sh[t][tr * 4 + 1], dv, s1);
                s2 = fmaf(W_sh[t][tr * 4 + 2], dv, s2);
                s3 = fmaf(W_sh[t][tr * 4 + 3], dv, s3);
            }
            S_sh[d0 + tr * 4 + 0][tc] = s0;
            S_sh[d0 + tr * 4 + 1][tc] = s1;
            S_sh[d0 + tr * 4 + 2][tc] = s2;
            S_sh[d0 + tr * 4 + 3][tc] = s3;
            __syncthreads();
        }
    }

    // Store final state slice back.
    for (int idx = tid; idx < gdn_wy_D * 32; idx += 256) {
        const int c = idx >> 7;
        const int i = idx & 127;
        s_out[(col0 + c) * gdn_wy_D + i] = S_sh[i][c];
    }
}

// Register-resident S scan kernel (WY=3, C=32, V_tile=32, 256 threads):
// Each warp tr owns 16 rows of S (d0 = tr*16) across 32 columns (tc = 0..31) in s[16].
// Eliminates S_sh completely (14336 B smem total) and reduces D/O in parallel across warps 0..3 / 4..7.
static __global__ void __launch_bounds__(256, 4)
gdn_wy_scan_reg_c32_f32(
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_Qh,
        const float * __restrict__ ws_O0,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    constexpr int C = 32;
    constexpr int TB = 4; // sub-chunk of 4 tokens (low reg pressure -> STACK:0, 4 CTAs/SM)
    // 8*4*16*4 (2048) + 8*4*32*4*2 (8192) + 32*32*4 (4096) = 14336 B smem.
    // All W_sh accesses are bank-conflict-free: store uses (tl*16+ld_dm)%32 = tc, read broadcasts m.
    __shared__ float W_sh[8][TB][16];
    __shared__ float Rd_sh[8][TB][32];
    __shared__ float Ro_sh[8][TB][32];
    __shared__ float D_sh[C][32];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col0     = blockIdx.z * 32;
    const uint32_t iq1      = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    const int tid = threadIdx.x;
    const int tr  = tid >> 5;  // 0..7 -> owns d rows [tr*16 .. tr*16+15]
    const int tc  = tid & 31;  // 0..31 -> owns col col0 + tc
    const int d0  = tr * 16;

    const int64_t st_off = ((int64_t) sequence * H + h_idx) * (gdn_wy_D * gdn_wy_D);
    const float * s_in   = curr_state + st_off + (int64_t) (col0 + tc) * gdn_wy_D + d0;
    float *       s_out  = state_out  + st_off + (int64_t) (col0 + tc) * gdn_wy_D + d0;

    float s[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        s[m] = s_in[m];
    }

    const float * k_base   = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    float *       dst_base = dst + ((int64_t) sequence * n_tokens * H + h_idx) * gdn_wy_D + col0 + tc;
    const int64_t ws_base  = ((int64_t) sequence * H + h_idx) * batch_chunks * (C * gdn_wy_D);
    const int64_t wsg_base = ((int64_t) sequence * H + h_idx) * batch_chunks * (C + 1);

    const int ld_tl = tc >> 4;  // 0..1 (2 tokens * 16 d = 32 floats/warp)
    const int ld_dm = tc & 15;  // 0..15

    for (int cb = 0; cb < batch_chunks; ++cb) {
        const int64_t t0       = chunk_start + (int64_t) cb * C;
        const int     c_len    = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);
        const int64_t ws_d_off = ws_base + (int64_t) cb * (C * gdn_wy_D) + d0;
        const int64_t ws_v_off = ws_base + (int64_t) cb * (C * gdn_wy_D) + col0 + tc;
        const int64_t wsg_off  = wsg_base + (int64_t) cb * (C + 1);

        for (int tb0 = 0; tb0 < C; tb0 += TB) {
            // Load W[tb0..tb0+3][d0..d0+15] into W_sh[tr], warp-local.
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + ld_tl;
                W_sh[tr][tl][ld_dm] = __ldg(&ws_W[ws_d_off + (tb0 + tl) * gdn_wy_D + ld_dm]);
            }
            __syncwarp();

            {
                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const float sm = s[m];
                    d0a = fmaf(-W_sh[tr][0][m], sm, d0a);
                    d1a = fmaf(-W_sh[tr][1][m], sm, d1a);
                    d2a = fmaf(-W_sh[tr][2][m], sm, d2a);
                    d3a = fmaf(-W_sh[tr][3][m], sm, d3a);
                }
                Rd_sh[tr][0][tc] = d0a;
                Rd_sh[tr][1][tc] = d1a;
                Rd_sh[tr][2][tc] = d2a;
                Rd_sh[tr][3][tc] = d3a;
            }
            __syncwarp();

            // Load Qh[tb0..tb0+3][d0..d0+15] into W_sh[tr].
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + ld_tl;
                W_sh[tr][tl][ld_dm] = __ldg(&ws_Qh[ws_d_off + (tb0 + tl) * gdn_wy_D + ld_dm]);
            }
            __syncwarp();

            {
                float o0a = 0.0f, o1a = 0.0f, o2a = 0.0f, o3a = 0.0f;
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const float sm = s[m];
                    o0a = fmaf(W_sh[tr][0][m], sm, o0a);
                    o1a = fmaf(W_sh[tr][1][m], sm, o1a);
                    o2a = fmaf(W_sh[tr][2][m], sm, o2a);
                    o3a = fmaf(W_sh[tr][3][m], sm, o3a);
                }
                Ro_sh[tr][0][tc] = o0a;
                Ro_sh[tr][1][tc] = o1a;
                Ro_sh[tr][2][tc] = o2a;
                Ro_sh[tr][3][tc] = o3a;
            }
            __syncthreads();

            // Parallel reduction: warps 0..3 reduce D, warps 4..7 reduce O.
            if (tr < 4) {
                const int t = tb0 + tr;
                float dv = __ldg(&ws_U[ws_v_off + t * gdn_wy_D]);
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    dv += Rd_sh[w][tr][tc];
                }
                D_sh[t][tc] = dv;
            } else {
                const int tl = tr - 4;
                const int t  = tb0 + tl;
                if (t < c_len) {
                    float ov = __ldg(&ws_O0[ws_v_off + t * gdn_wy_D]);
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        ov += Ro_sh[w][tl][tc];
                    }
                    dst_base[(t0 + t) * H * gdn_wy_D] = ov;
                }
            }
            __syncthreads();
        }

        // S = g_last * S + K_tilde^T * D_sh (all in registers, 0 barriers inside!).
        const float g_last = __ldg(&ws_g[wsg_off + C]);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            s[m] *= g_last;
        }
        for (int tb0 = 0; tb0 < C; tb0 += TB) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + ld_tl;
                const int t  = tb0 + tl;
                W_sh[tr][tl][ld_dm] = t < c_len
                    ? __ldg(&ws_g[wsg_off + t]) * __ldg(&k_base[(t0 + t) * sq2 + d0 + ld_dm])
                    : 0.0f;
            }
            __syncwarp();
            const float dv0 = D_sh[tb0 + 0][tc];
            const float dv1 = D_sh[tb0 + 1][tc];
            const float dv2 = D_sh[tb0 + 2][tc];
            const float dv3 = D_sh[tb0 + 3][tc];
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                s[m] = fmaf(W_sh[tr][0][m], dv0, s[m]);
                s[m] = fmaf(W_sh[tr][1][m], dv1, s[m]);
                s[m] = fmaf(W_sh[tr][2][m], dv2, s[m]);
                s[m] = fmaf(W_sh[tr][3][m], dv3, s[m]);
            }
            __syncwarp();
        }
        if (cb + 1 < batch_chunks) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < 16; ++m) {
        s_out[m] = s[m];
    }
}

/* PF250_GDN_WY_VT16 */
static int gdn_wy_vt16_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_GDN_WY_VT16");
        return s ? atoi(s) : 0;
    }();
    return m;
}

// V_tile=16 register-resident S scan kernel (WY=3, C=32, 256 threads, grid.z=8 -> 256 CTAs @ H=32).
// Each warp tr owns d rows [tr*16..tr*16+15]; sub=0 owns m=0..7 and sub=1 owns m=8..15 in s[8].
// Half-warps reduce with __shfl_down_sync(..., 16) before writing Rd_sh/Ro_sh -> 8192 B smem total.
static __global__ void __launch_bounds__(256, 6)
gdn_wy_scan_reg_c32_vt16_f32(
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_Qh,
        const float * __restrict__ ws_O0,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    constexpr int C  = 32;
    constexpr int TB = 4;
    // 8*4*16*4 (2048) + 8*4*16*4*2 (4096) + 32*16*4 (2048) = 8192 B smem.
    __shared__ float W_sh[8][TB][16];
    __shared__ float Rd_sh[8][TB][16];
    __shared__ float Ro_sh[8][TB][16];
    __shared__ float D_sh[C][16];

    const int tr   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub  = lane >> 4; // 0: m=0..7, 1: m=8..15
    const int tc   = lane & 15; // 0..15 -> col blockIdx.z*16 + tc

    const int64_t head_lin = (int64_t) blockIdx.y * H + blockIdx.x;
    const int64_t s_elem   = head_lin * (gdn_wy_D * gdn_wy_D) + (int64_t) (blockIdx.z * 16 + tc) * gdn_wy_D + (tr * 16 + sub * 8);
    float s[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        s[m] = curr_state[s_elem + m];
    }

    for (int cb = 0; cb < batch_chunks; ++cb) {
        const int     d0       = tr * 16;
        const int     m0       = sub * 8;
        const int64_t t0       = chunk_start + (int64_t) cb * C;
        const int     c_len    = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);
        const int64_t ws_cb    = (head_lin * batch_chunks + cb) * (C * gdn_wy_D);
        const int64_t ws_d_off = ws_cb + d0;
        const int64_t wsg_off  = (head_lin * batch_chunks + cb) * (C + 1);

        for (int tb0 = 0; tb0 < C; tb0 += TB) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + sub;
                W_sh[tr][tl][tc] = __ldg(&ws_W[ws_d_off + (tb0 + tl) * gdn_wy_D + tc]);
            }
            __syncwarp();

            {
                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float sm = s[m];
                    d0a = fmaf(-W_sh[tr][0][m0 + m], sm, d0a);
                    d1a = fmaf(-W_sh[tr][1][m0 + m], sm, d1a);
                    d2a = fmaf(-W_sh[tr][2][m0 + m], sm, d2a);
                    d3a = fmaf(-W_sh[tr][3][m0 + m], sm, d3a);
                }
                d0a += __shfl_down_sync(0xFFFFFFFFu, d0a, 16);
                d1a += __shfl_down_sync(0xFFFFFFFFu, d1a, 16);
                d2a += __shfl_down_sync(0xFFFFFFFFu, d2a, 16);
                d3a += __shfl_down_sync(0xFFFFFFFFu, d3a, 16);
                if (sub == 0) {
                    Rd_sh[tr][0][tc] = d0a;
                    Rd_sh[tr][1][tc] = d1a;
                    Rd_sh[tr][2][tc] = d2a;
                    Rd_sh[tr][3][tc] = d3a;
                }
            }
            __syncwarp();

#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + sub;
                W_sh[tr][tl][tc] = __ldg(&ws_Qh[ws_d_off + (tb0 + tl) * gdn_wy_D + tc]);
            }
            __syncwarp();

            {
                float o0a = 0.0f, o1a = 0.0f, o2a = 0.0f, o3a = 0.0f;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float sm = s[m];
                    o0a = fmaf(W_sh[tr][0][m0 + m], sm, o0a);
                    o1a = fmaf(W_sh[tr][1][m0 + m], sm, o1a);
                    o2a = fmaf(W_sh[tr][2][m0 + m], sm, o2a);
                    o3a = fmaf(W_sh[tr][3][m0 + m], sm, o3a);
                }
                o0a += __shfl_down_sync(0xFFFFFFFFu, o0a, 16);
                o1a += __shfl_down_sync(0xFFFFFFFFu, o1a, 16);
                o2a += __shfl_down_sync(0xFFFFFFFFu, o2a, 16);
                o3a += __shfl_down_sync(0xFFFFFFFFu, o3a, 16);
                if (sub == 0) {
                    Ro_sh[tr][0][tc] = o0a;
                    Ro_sh[tr][1][tc] = o1a;
                    Ro_sh[tr][2][tc] = o2a;
                    Ro_sh[tr][3][tc] = o3a;
                }
            }
            __syncthreads();

            if (sub == 0) {
                const int64_t ws_v_off = ws_cb + blockIdx.z * 16 + tc;
                if (tr < 4) {
                    const int t = tb0 + tr;
                    float dv = __ldg(&ws_U[ws_v_off + t * gdn_wy_D]);
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        dv += Rd_sh[w][tr][tc];
                    }
                    D_sh[t][tc] = dv;
                } else {
                    const int tl = tr - 4;
                    const int t  = tb0 + tl;
                    if (t < c_len) {
                        float ov = __ldg(&ws_O0[ws_v_off + t * gdn_wy_D]);
#pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            ov += Ro_sh[w][tl][tc];
                        }
                        const int64_t dst_off = (((int64_t) blockIdx.y * n_tokens + t0 + t) * H + blockIdx.x) * gdn_wy_D + blockIdx.z * 16 + tc;
                        dst[dst_off] = ov;
                    }
                }
            }
            __syncthreads();
        }

        const float g_last = __ldg(&ws_g[wsg_off + C]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            s[m] *= g_last;
        }
        for (int tb0 = 0; tb0 < C; tb0 += TB) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 2 + sub;
                const int t  = tb0 + tl;
                W_sh[tr][tl][tc] = t < c_len
                    ? __ldg(&ws_g[wsg_off + t]) * __ldg(&k[(int64_t) fastdiv(blockIdx.y, rq3_magic) * sq3 + (int64_t) fastmodulo(blockIdx.x, neqk1_magic) * sq1 + (t0 + t) * sq2 + d0 + tc])
                    : 0.0f;
            }
            __syncwarp();
            const float dv0 = D_sh[tb0 + 0][tc];
            const float dv1 = D_sh[tb0 + 1][tc];
            const float dv2 = D_sh[tb0 + 2][tc];
            const float dv3 = D_sh[tb0 + 3][tc];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                s[m] = fmaf(W_sh[tr][0][m0 + m], dv0, s[m]);
                s[m] = fmaf(W_sh[tr][1][m0 + m], dv1, s[m]);
                s[m] = fmaf(W_sh[tr][2][m0 + m], dv2, s[m]);
                s[m] = fmaf(W_sh[tr][3][m0 + m], dv3, s[m]);
            }
            __syncwarp();
        }
        if (cb + 1 < batch_chunks) {
            __syncthreads();
        }
    }

    const int64_t s_out_off = ((int64_t) blockIdx.y * H + blockIdx.x) * (gdn_wy_D * gdn_wy_D) + (int64_t) (blockIdx.z * 16 + tc) * gdn_wy_D + (tr * 16 + sub * 8);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        state_out[s_out_off + m] = s[m];
    }
}

/* PF250_GDN_WY_V4 */
// Opt-in GDN_WY=4 (C=32): register-tiled float4 prep + single-wave V_tile=64 TB=8 scan.
// Leaves WY=1/2/3 completely untouched; falls back to WY=3 kernels if pointers/strides are unaligned.
static __global__ void __launch_bounds__(256, 3)
gdn_wy_prep_v4_c32_f32(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__       ws_W,
        float * __restrict__       ws_U,
        float * __restrict__       ws_Qh,
        float * __restrict__       ws_O0,
        float * __restrict__       ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale) {
    constexpr int C = 32;
    // 32*68*4*2 (17408) + 32*32*4*2 (8192) + 32*4*3 (384) = 25984 B <= 32768 B -> 3 CTAs/SM on sm_52.
    // L_sh is reused as T_sh after warp-parallel inversion; stride 68 stays 16B-aligned for LDS.128/STS.128.
    __shared__ __align__(16) float X_sh[C][68];
    __shared__ __align__(16) float Y_sh[C][68];
    __shared__ __align__(16) float LT_sh[C][C];
    __shared__ __align__(16) float P_sh[C][C];
    __shared__ float g_sh[C];
    __shared__ float b_sh[C];
    __shared__ float G_sh[C];

    const int      cb       = blockIdx.x;
    const uint32_t h_idx    = blockIdx.y;
    const uint32_t sequence = blockIdx.z;
    const uint32_t iq1      = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    const int64_t t0    = chunk_start + (int64_t) cb * C;
    const int     c_len = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);

    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;

    const int tid = threadIdx.x;
    const int tr  = tid >> 5;   // 0..7
    const int tc  = tid & 31;   // 0..31
    const int rg  = tid >> 4;   // 0..15 (owns rows rg*2, rg*2+1)
    const int cg  = tid & 15;   // 0..15 (owns cols cg*2, cg*2+1 in step 2; float4 d=d0+cg*4 in step 5)

    // 1. Load gates & betas; compute exact non-cancelling prefix/suffix/total exp sums.
    if (tid < C) {
        const float * g_base = g + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        g_sh[tid] = tid < c_len ? __ldg(&g_base[(t0 + tid) * sb2]) : 0.0f;
        b_sh[tid] = tid < c_len ? __ldg(&b_base[(t0 + tid) * sb2]) : 0.0f;
    }
    __syncthreads();

    if (tid < C) {
        const int64_t wsg_off = (((int64_t) sequence * H + h_idx) * batch_chunks + cb) * (C + 1);
        float gp = 0.0f;
        for (int m = 0; m <= tid; ++m) {
            gp += g_sh[m];
        }
        G_sh[tid] = tid < c_len ? expf(gp) : 0.0f;

        float gr = 0.0f;
        for (int m = tid + 1; m < c_len; ++m) {
            gr += g_sh[m];
        }
        ws_g[wsg_off + tid] = tid < c_len ? expf(gr) : 0.0f;
        if (tid == 0) {
            float gt = 0.0f;
            for (int m = 0; m < c_len; ++m) {
                gt += g_sh[m];
            }
            ws_g[wsg_off + C] = expf(gt);
        }
    }

    // 2. Accumulate raw K*K^T and Q*K^T in 2 strips of 64 (2x2 register tile per thread, float4 LDS.128).
    float l00 = 0.0f, l01 = 0.0f, l10 = 0.0f, l11 = 0.0f;
    float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;

    const int ld_t  = tid >> 4;        // 0..15 (16 threads * float4 = 64 floats per row)
    const int ld_c4 = (tid & 15) << 2; // 0, 4, ..., 60
    const int row0  = rg * 2;
    const int row1  = row0 + 1;
    const int col0  = cg * 2;
    const int col1  = col0 + 1;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll 1
    for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = ld_t + r * 16;
            float4 kv = z4;
            float4 qv = z4;
            if (t < c_len) {
                kv = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + t) * sq2 + d0 + ld_c4));
                qv = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + t) * sq2 + d0 + ld_c4));
            }
            *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = kv;
            *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = qv;
        }
        __syncthreads();

        #pragma unroll 4
        for (int s = 0; s < 64; s += 4) {
            const float4 kr0 = *reinterpret_cast<const float4 *>(&X_sh[row0][s]);
            const float4 kr1 = *reinterpret_cast<const float4 *>(&X_sh[row1][s]);
            const float4 qr0 = *reinterpret_cast<const float4 *>(&Y_sh[row0][s]);
            const float4 qr1 = *reinterpret_cast<const float4 *>(&Y_sh[row1][s]);
            const float4 kc0 = *reinterpret_cast<const float4 *>(&X_sh[col0][s]);
            const float4 kc1 = *reinterpret_cast<const float4 *>(&X_sh[col1][s]);

            l00 = fmaf(kr0.x, kc0.x, l00); l01 = fmaf(kr0.x, kc1.x, l01);
            l10 = fmaf(kr1.x, kc0.x, l10); l11 = fmaf(kr1.x, kc1.x, l11);
            p00 = fmaf(qr0.x, kc0.x, p00); p01 = fmaf(qr0.x, kc1.x, p01);
            p10 = fmaf(qr1.x, kc0.x, p10); p11 = fmaf(qr1.x, kc1.x, p11);

            l00 = fmaf(kr0.y, kc0.y, l00); l01 = fmaf(kr0.y, kc1.y, l01);
            l10 = fmaf(kr1.y, kc0.y, l10); l11 = fmaf(kr1.y, kc1.y, l11);
            p00 = fmaf(qr0.y, kc0.y, p00); p01 = fmaf(qr0.y, kc1.y, p01);
            p10 = fmaf(qr1.y, kc0.y, p10); p11 = fmaf(qr1.y, kc1.y, p11);

            l00 = fmaf(kr0.z, kc0.z, l00); l01 = fmaf(kr0.z, kc1.z, l01);
            l10 = fmaf(kr1.z, kc0.z, l10); l11 = fmaf(kr1.z, kc1.z, l11);
            p00 = fmaf(qr0.z, kc0.z, p00); p01 = fmaf(qr0.z, kc1.z, p01);
            p10 = fmaf(qr1.z, kc0.z, p10); p11 = fmaf(qr1.z, kc1.z, p11);

            l00 = fmaf(kr0.w, kc0.w, l00); l01 = fmaf(kr0.w, kc1.w, l01);
            l10 = fmaf(kr1.w, kc0.w, l10); l11 = fmaf(kr1.w, kc1.w, l11);
            p00 = fmaf(qr0.w, kc0.w, p00); p01 = fmaf(qr0.w, kc1.w, p01);
            p10 = fmaf(qr1.w, kc0.w, p10); p11 = fmaf(qr1.w, kc1.w, p11);
        }
        __syncthreads();
    }

    // 3. Apply exact non-cancelling decay Gamma_{t,j}, beta, and scale across the 2x2 tile.
    {
        const float b0 = b_sh[row0];
        const float b1 = b_sh[row1];
        float lv00 = 0.0f, lv01 = 0.0f, lv10 = 0.0f, lv11 = 0.0f;
        float pv00 = 0.0f, pv01 = 0.0f, pv10 = 0.0f, pv11 = 0.0f;

        if (col0 <= row1 && row0 < c_len) {
            float gs_base = 0.0f;
            if (col1 < row0) {
                for (int m = col1 + 1; m <= row0; ++m) {
                    gs_base += g_sh[m];
                }
            }
            if (col0 <= row0) {
                const float g00 = expf(col1 < row0 ? gs_base + g_sh[col1] : (col0 < row0 ? g_sh[row0] : 0.0f));
                pv00 = scale * g00 * p00;
                if (col0 < row0) lv00 = b0 * g00 * l00;
            }
            if (col1 <= row0) {
                const float g01 = expf(gs_base);
                pv01 = scale * g01 * p01;
                if (col1 < row0) lv01 = b0 * g01 * l01;
            }
            if (row1 < c_len) {
                const float gr1 = g_sh[row1];
                if (col0 <= row1) {
                    const float g10 = expf(col1 < row0 ? gs_base + g_sh[col1] + gr1 : (col0 < row0 ? g_sh[row0] + gr1 : (col0 < row1 ? gr1 : 0.0f)));
                    pv10 = scale * g10 * p10;
                    if (col0 < row1) lv10 = b1 * g10 * l10;
                }
                if (col1 <= row1) {
                    const float g11 = expf(col1 < row0 ? gs_base + gr1 : (col1 < row1 ? gr1 : 0.0f));
                    pv11 = scale * g11 * p11;
                    if (col1 < row1) lv11 = b1 * g11 * l11;
                }
            }
        }
        LT_sh[row0][col0] = lv00; LT_sh[row0][col1] = lv01;
        LT_sh[row1][col0] = lv10; LT_sh[row1][col1] = lv11;
        P_sh[row0][col0]  = pv00; P_sh[row0][col1]  = pv01;
        P_sh[row1][col0]  = pv10; P_sh[row1][col1]  = pv11;
    }
    __syncthreads();

    // 4. Balanced warp-parallel unit lower-triangular inversion T = (I + L)^{-1}.
    //    Rows {tr, 15-tr, 16+tr, 31-tr} give EXACTLY 62 pivots on every warp (vs 118 max in WY=3).
    const int inv_rows[4] = { tr, 15 - tr, 16 + tr, 31 - tr };
    float tx[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = inv_rows[r];
        float x = (tc == row) ? 1.0f : (tc < row ? -LT_sh[row][tc] : 0.0f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = __shfl_sync(0xffffffffu, x, pivot);
            if (tc < pivot) {
                x = fmaf(-xp, LT_sh[pivot][tc], x);
            }
        }
        tx[r] = x;
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        LT_sh[inv_rows[r]][tc] = tx[r];
    }
    __syncthreads();

    // 5. Compute W_wy, U_wy, Q_hat, O_0 in 2 strips of 64 (2x4 float4 tile per thread, STG.128).
    const int64_t ws_off = (((int64_t) sequence * H + h_idx) * batch_chunks + cb) * (C * gdn_wy_D);
    const int d_c4 = cg << 2; // 0, 4, ..., 60

    #pragma unroll 1
    for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = ld_t + r * 16;
            float4 kv = z4;
            float4 vv = z4;
            if (t < c_len) {
                const float bt  = b_sh[t];
                const float bgt = bt * G_sh[t];
                const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + t) * sq2 + d0 + ld_c4));
                const float4 vr = __ldg(reinterpret_cast<const float4 *>(v_base + (t0 + t) * sv2 + d0 + ld_c4));
                kv = make_float4(bgt * kr.x, bgt * kr.y, bgt * kr.z, bgt * kr.w);
                vv = make_float4(bt  * vr.x, bt  * vr.y, bt  * vr.z, bt  * vr.w);
            }
            *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = kv;
            *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = vv;
        }
        __syncthreads();

        float4 w0 = z4, w1 = z4, u0 = z4, u1 = z4;
        for (int m = 0; m <= row0; ++m) {
            const float tm0 = LT_sh[row0][m];
            const float tm1 = LT_sh[row1][m];
            const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[m][d_c4]);
            const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[m][d_c4]);
            w0.x = fmaf(tm0, xv.x, w0.x); w0.y = fmaf(tm0, xv.y, w0.y);
            w0.z = fmaf(tm0, xv.z, w0.z); w0.w = fmaf(tm0, xv.w, w0.w);
            u0.x = fmaf(tm0, yv.x, u0.x); u0.y = fmaf(tm0, yv.y, u0.y);
            u0.z = fmaf(tm0, yv.z, u0.z); u0.w = fmaf(tm0, yv.w, u0.w);
            w1.x = fmaf(tm1, xv.x, w1.x); w1.y = fmaf(tm1, xv.y, w1.y);
            w1.z = fmaf(tm1, xv.z, w1.z); w1.w = fmaf(tm1, xv.w, w1.w);
            u1.x = fmaf(tm1, yv.x, u1.x); u1.y = fmaf(tm1, yv.y, u1.y);
            u1.z = fmaf(tm1, yv.z, u1.z); u1.w = fmaf(tm1, yv.w, u1.w);
        }
        {
            const float tm1 = LT_sh[row1][row1];
            const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[row1][d_c4]);
            const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[row1][d_c4]);
            w1.x = fmaf(tm1, xv.x, w1.x); w1.y = fmaf(tm1, xv.y, w1.y);
            w1.z = fmaf(tm1, xv.z, w1.z); w1.w = fmaf(tm1, xv.w, w1.w);
            u1.x = fmaf(tm1, yv.x, u1.x); u1.y = fmaf(tm1, yv.y, u1.y);
            u1.z = fmaf(tm1, yv.z, u1.z); u1.w = fmaf(tm1, yv.w, u1.w);
        }
        __syncthreads();

        {
            const int64_t di0 = ws_off + row0 * gdn_wy_D + d0 + d_c4;
            const int64_t di1 = ws_off + row1 * gdn_wy_D + d0 + d_c4;
            *reinterpret_cast<float4 *>(&ws_W[di0]) = w0;
            *reinterpret_cast<float4 *>(&ws_W[di1]) = w1;
            *reinterpret_cast<float4 *>(&ws_U[di0]) = u0;
            *reinterpret_cast<float4 *>(&ws_U[di1]) = u1;
            *reinterpret_cast<float4 *>(&X_sh[row0][d_c4]) = w0;
            *reinterpret_cast<float4 *>(&X_sh[row1][d_c4]) = w1;
            *reinterpret_cast<float4 *>(&Y_sh[row0][d_c4]) = u0;
            *reinterpret_cast<float4 *>(&Y_sh[row1][d_c4]) = u1;
        }
        __syncthreads();

        float4 qh0 = z4, qh1 = z4;
        if (row0 < c_len) {
            const float sg0 = scale * G_sh[row0];
            const float4 q0 = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + row0) * sq2 + d0 + d_c4));
            qh0 = make_float4(sg0 * q0.x, sg0 * q0.y, sg0 * q0.z, sg0 * q0.w);
        }
        if (row1 < c_len) {
            const float sg1 = scale * G_sh[row1];
            const float4 q1 = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + row1) * sq2 + d0 + d_c4));
            qh1 = make_float4(sg1 * q1.x, sg1 * q1.y, sg1 * q1.z, sg1 * q1.w);
        }
        float4 o0 = z4, o1 = z4;
        for (int m = 0; m <= row0; ++m) {
            const float pm0 = P_sh[row0][m];
            const float pm1 = P_sh[row1][m];
            const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[m][d_c4]);
            const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[m][d_c4]);
            qh0.x = fmaf(-pm0, xv.x, qh0.x); qh0.y = fmaf(-pm0, xv.y, qh0.y);
            qh0.z = fmaf(-pm0, xv.z, qh0.z); qh0.w = fmaf(-pm0, xv.w, qh0.w);
            o0.x  = fmaf( pm0, yv.x, o0.x);  o0.y  = fmaf( pm0, yv.y, o0.y);
            o0.z  = fmaf( pm0, yv.z, o0.z);  o0.w  = fmaf( pm0, yv.w, o0.w);
            qh1.x = fmaf(-pm1, xv.x, qh1.x); qh1.y = fmaf(-pm1, xv.y, qh1.y);
            qh1.z = fmaf(-pm1, xv.z, qh1.z); qh1.w = fmaf(-pm1, xv.w, qh1.w);
            o1.x  = fmaf( pm1, yv.x, o1.x);  o1.y  = fmaf( pm1, yv.y, o1.y);
            o1.z  = fmaf( pm1, yv.z, o1.z);  o1.w  = fmaf( pm1, yv.w, o1.w);
        }
        {
            const float pm1 = P_sh[row1][row1];
            const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[row1][d_c4]);
            const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[row1][d_c4]);
            qh1.x = fmaf(-pm1, xv.x, qh1.x); qh1.y = fmaf(-pm1, xv.y, qh1.y);
            qh1.z = fmaf(-pm1, xv.z, qh1.z); qh1.w = fmaf(-pm1, xv.w, qh1.w);
            o1.x  = fmaf( pm1, yv.x, o1.x);  o1.y  = fmaf( pm1, yv.y, o1.y);
            o1.z  = fmaf( pm1, yv.z, o1.z);  o1.w  = fmaf( pm1, yv.w, o1.w);
        }
        {
            const int64_t di0 = ws_off + row0 * gdn_wy_D + d0 + d_c4;
            const int64_t di1 = ws_off + row1 * gdn_wy_D + d0 + d_c4;
            *reinterpret_cast<float4 *>(&ws_Qh[di0]) = qh0;
            *reinterpret_cast<float4 *>(&ws_Qh[di1]) = qh1;
            *reinterpret_cast<float4 *>(&ws_O0[di0]) = o0;
            *reinterpret_cast<float4 *>(&ws_O0[di1]) = o1;
        }
        if (d0 == 0) {
            __syncthreads();
        }
    }
}

// Single-wave V_tile=64 register-tiled scan kernel (GDN_WY=4, C=32, TB=8, 256 threads).
// grid = (H, n_seqs, 2) -> 64 CTAs @ H=32 (1.00 wave at 3 CTAs/SM on 24 SMs, 1.125x max tail).
// Thread layout: tr=warp/2 (d0=tr*32), tv=warp&1 (v0=col0+tv*32), md=lane/16 (16 d-rows), mc=lane&15 (2 v-cols).
// Only 32 SHFLs per TB=8 iter (4x fewer than md=0..3/c=4).
// Exact smem: W/Qh/K union (8192) + Rd_sh (8192) + Ro_sh (8192) + D_sh (8192) = 32768 B (3 CTAs/SM).
static __global__ void __launch_bounds__(256, 3)
gdn_wy_scan_vt64_c32_f32(
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_Qh,
        const float * __restrict__ ws_O0,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    constexpr int C  = 32;
    constexpr int TB = 8;
    __shared__ __align__(16) union {
        struct {
            float W[4][TB][32];
            float Qh[4][TB][32];
        } wq;
        float K[4][16][32];
    } u_sh;
    __shared__ __align__(16) float Rd_sh[4][TB][64];
    __shared__ __align__(16) float Ro_sh[4][TB][64];
    __shared__ __align__(16) float D_sh[C][64];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col0     = (int) blockIdx.z * 64;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31
    const int tr    = warp >> 1;  // 0..3 -> d0 = tr * 32
    const int tv    = warp & 1;   // 0..1 -> v_sub = tv * 32
    const int md    = lane >> 4;  // 0..1 -> 16 d-rows [md*16 .. md*16+15]
    const int mc    = lane & 15;  // 0..15 -> 2 v-cols [mc*2 .. mc*2+1]
    const int d0    = tr * 32;
    const int v_loc = tv * 32 + (mc << 1);
    const int d_loc = md << 4;

    float s[16][2];
    {
        const int64_t head_lin = (int64_t) sequence * H + h_idx;
        const int64_t st_off   = head_lin * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = col0 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const float * si = curr_state + st_off + (col_base + c) * gdn_wy_D + sd_off;
            #pragma unroll
            for (int r0 = 0; r0 < 16; r0 += 4) {
                const float4 a = *reinterpret_cast<const float4 *>(si + r0);
                s[r0 + 0][c] = a.x; s[r0 + 1][c] = a.y;
                s[r0 + 2][c] = a.z; s[r0 + 3][c] = a.w;
            }
        }
    }

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Keep pointer/offset live-set minimal across the chunk loop for 0 stack / 0 spill at 80 regs.

    for (int cb = 0; cb < (int) batch_chunks; ++cb) {
        const int t0    = (int) (chunk_start + (int64_t) cb * C);
        const int c_len = ((int) n_tokens - t0) < C ? ((int) n_tokens - t0) : C;
        const uint32_t hl_cb   = ((uint32_t) blockIdx.y * (uint32_t) H + (uint32_t) blockIdx.x) * (uint32_t) batch_chunks + (uint32_t) cb;
        const uint32_t ws_cb   = hl_cb * (C * gdn_wy_D);
        const uint32_t wsg_off = hl_cb * (C + 1);
        const int     ld_tl    = (tv << 2) | (lane >> 3); // 0..7
        const int     ld_d4    = (lane & 7) << 2;         // 0, 4, ..., 28

        #pragma unroll 1
        for (int tb0 = 0; tb0 < C; tb0 += TB) {
            // Coalesced float4 load of W and Qh for 8 tokens x 128 d across 256 threads.
            {
                const uint32_t idx = ws_cb + (uint32_t) d0 + (uint32_t) (tb0 + ld_tl) * gdn_wy_D + (uint32_t) ld_d4;
                const float4 wv = __ldg(reinterpret_cast<const float4 *>(ws_W  + idx));
                const float4 qv = __ldg(reinterpret_cast<const float4 *>(ws_Qh + idx));
                *reinterpret_cast<float4 *>(&u_sh.wq.W[tr][ld_tl][ld_d4])  = wv;
                *reinterpret_cast<float4 *>(&u_sh.wq.Qh[tr][ld_tl][ld_d4]) = qv;
            }
            __syncthreads();

            // D partial (-W*S) then O partial (+Qh*S) in 4-token passes: 0 extra FMULs, 32+8=40 live regs.
            #pragma unroll 1
            for (int ph = 0; ph < 2; ++ph) {
                const int tl0 = ph * 4;
                {
                    float acc[4][2];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
                    #pragma unroll
                    for (int r0 = 0; r0 < 16; r0 += 4) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float4 w = *reinterpret_cast<const float4 *>(&u_sh.wq.W[tr][tl0 + t][d_loc + r0]);
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                acc[t][c] = fmaf(-w.x, s[r0 + 0][c], acc[t][c]);
                                acc[t][c] = fmaf(-w.y, s[r0 + 1][c], acc[t][c]);
                                acc[t][c] = fmaf(-w.z, s[r0 + 2][c], acc[t][c]);
                                acc[t][c] = fmaf(-w.w, s[r0 + 3][c], acc[t][c]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float v0 = acc[t][0], v1 = acc[t][1];
                        v0 += __shfl_down_sync(0xffffffffu, v0, 16);
                        v1 += __shfl_down_sync(0xffffffffu, v1, 16);
                        if (md == 0) {
                            *reinterpret_cast<float2 *>(&Rd_sh[tr][tl0 + t][v_loc]) = make_float2(v0, v1);
                        }
                    }
                }
                {
                    float acc[4][2];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
                    #pragma unroll
                    for (int r0 = 0; r0 < 16; r0 += 4) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float4 q = *reinterpret_cast<const float4 *>(&u_sh.wq.Qh[tr][tl0 + t][d_loc + r0]);
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                acc[t][c] = fmaf(q.x, s[r0 + 0][c], acc[t][c]);
                                acc[t][c] = fmaf(q.y, s[r0 + 1][c], acc[t][c]);
                                acc[t][c] = fmaf(q.z, s[r0 + 2][c], acc[t][c]);
                                acc[t][c] = fmaf(q.w, s[r0 + 3][c], acc[t][c]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float v0 = acc[t][0], v1 = acc[t][1];
                        v0 += __shfl_down_sync(0xffffffffu, v0, 16);
                        v1 += __shfl_down_sync(0xffffffffu, v1, 16);
                        if (md == 0) {
                            *reinterpret_cast<float2 *>(&Ro_sh[tr][tl0 + t][v_loc]) = make_float2(v0, v1);
                        }
                    }
                }
            }
            __syncthreads();

            // Parallel 4-warp reduction: warps 0..3 reduce D_sh, warps 4..7 reduce & STG.128 dst.
            {
                const int red_tl_h = lane >> 4;
                const int red_col4 = (lane & 15) << 2;
                const int c0_b     = (int) blockIdx.z * 64;
                if (warp < 4) {
                    const int tl = warp * 2 + red_tl_h;
                    float4 dv = __ldg(reinterpret_cast<const float4 *>(ws_U + ws_cb + (tb0 + tl) * gdn_wy_D + c0_b + red_col4));
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float4 rv = *reinterpret_cast<const float4 *>(&Rd_sh[w][tl][red_col4]);
                        dv.x += rv.x; dv.y += rv.y; dv.z += rv.z; dv.w += rv.w;
                    }
                    *reinterpret_cast<float4 *>(&D_sh[tb0 + tl][red_col4]) = dv;
                } else {
                    const int tl = (warp - 4) * 2 + red_tl_h;
                    const int t  = tb0 + tl;
                    if (t < c_len) {
                        float4 ov = __ldg(reinterpret_cast<const float4 *>(ws_O0 + ws_cb + t * gdn_wy_D + c0_b + red_col4));
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const float4 rv = *reinterpret_cast<const float4 *>(&Ro_sh[w][tl][red_col4]);
                            ov.x += rv.x; ov.y += rv.y; ov.z += rv.z; ov.w += rv.w;
                        }
                        float * dp = dst + (((int64_t) blockIdx.y * n_tokens + (int64_t) (t0 + t)) * H + blockIdx.x) * gdn_wy_D + c0_b + red_col4;
                        *reinterpret_cast<float4 *>(dp) = ov;
                    }
                }
            }
            __syncthreads();
        }

        // S = g_last * S + K_tilde^T * D_sh (reuse W/Qh union as K[4][16][32], 2 strips of 16 tokens).
        const float g_last = __ldg(&ws_g[wsg_off + C]);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r][0] *= g_last;
            s[r][1] *= g_last;
        }
        const float * k_cb = k + (int64_t) fastdiv(blockIdx.y, rq3_magic) * sq3 + (int64_t) fastmodulo(blockIdx.x, neqk1_magic) * sq1 + (int64_t) t0 * sq2 + d0 + ld_d4;
        #pragma unroll 1
        for (int kb0 = 0; kb0 < C; kb0 += 16) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 8 + ld_tl;
                const int t  = kb0 + tl;
                float4 kv = z4;
                if (t < c_len) {
                    const float gt  = __ldg(&ws_g[wsg_off + t]);
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_cb + t * sq2));
                    kv = make_float4(gt * kr.x, gt * kr.y, gt * kr.z, gt * kr.w);
                }
                *reinterpret_cast<float4 *>(&u_sh.K[tr][tl][ld_d4]) = kv;
            }
            __syncthreads();

            #pragma unroll 2
            for (int t = 0; t < 16; ++t) {
                const float2 dv = *reinterpret_cast<const float2 *>(&D_sh[kb0 + t][v_loc]);
                #pragma unroll
                for (int r0 = 0; r0 < 16; r0 += 4) {
                    const float4 kv = *reinterpret_cast<const float4 *>(&u_sh.K[tr][t][d_loc + r0]);
                    s[r0 + 0][0] = fmaf(kv.x, dv.x, s[r0 + 0][0]);
                    s[r0 + 1][0] = fmaf(kv.y, dv.x, s[r0 + 1][0]);
                    s[r0 + 2][0] = fmaf(kv.z, dv.x, s[r0 + 2][0]);
                    s[r0 + 3][0] = fmaf(kv.w, dv.x, s[r0 + 3][0]);
                    s[r0 + 0][1] = fmaf(kv.x, dv.y, s[r0 + 0][1]);
                    s[r0 + 1][1] = fmaf(kv.y, dv.y, s[r0 + 1][1]);
                    s[r0 + 2][1] = fmaf(kv.z, dv.y, s[r0 + 2][1]);
                    s[r0 + 3][1] = fmaf(kv.w, dv.y, s[r0 + 3][1]);
                }
            }
            if (kb0 == 0 || cb + 1 < batch_chunks) {
                __syncthreads();
            }
        }
    }

    {
        const int64_t st_off   = ((int64_t) blockIdx.y * H + blockIdx.x) * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = (int64_t) blockIdx.z * 64 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float * so = state_out + st_off + (col_base + c) * gdn_wy_D + sd_off;
            #pragma unroll
            for (int r0 = 0; r0 < 16; r0 += 4) {
                *reinterpret_cast<float4 *>(so + r0) = make_float4(s[r0 + 0][c], s[r0 + 1][c], s[r0 + 2][c], s[r0 + 3][c]);
            }
        }
    }
}

/* PF250_GDN_WY_V5_C64 */
// Opt-in GDN_WY=5 (C=64 2-stage hierarchical fused 3-mat [W,U,P,g] + s[8][4] scan)
// and GDN_WY=6 (C=32 4-mat prep_v4 + s[8][4] scan).
// Mathematical identity for splitting [0..63] into half 0=[0..31], half 1=[32..63]:
//   M_10 = W_1 @ (diag(R_0) * K_0)^T
//   W_64 = [W_0 ; gamma_0 * W_1 - M_10 @ W_0]
//   U_64 = [U_0 ; U_1 - M_10 @ U_0]
//   P_10 = (scale * G_1 * Q_1) @ (diag(R_0) * K_0)^T
//   O    = (scale * G_64 * Q) @ S_{-1} + P @ (U_64 - W_64 @ S_{-1})
//   ws_g layout (2*C+1 = 129 floats): R_64[0..63], scale*G_64[64..127], gamma_64[128].
static __global__ void __launch_bounds__(256, 3)
gdn_wy_prep_v5_c64_3mat_f32(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__       ws_W,
        float * __restrict__       ws_U,
        float * __restrict__       ws_P,
        float * __restrict__       ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale) {
    constexpr int C = 64;
    constexpr int H32 = 32;
    // SMEM: 2*(32*68*4) + 32*32*4 + 4*(64*4) + 2*4 = 22536 B <= 32768 B (3 CTAs/SM on sm_52).
    __shared__ __align__(16) float X_sh[H32][68];
    __shared__ __align__(16) float Y_sh[H32][68];
    __shared__ __align__(16) float LT_sh[H32][H32];
    __shared__ float g_sh[C];
    __shared__ float b_sh[C];
    __shared__ float G_sh[C];
    __shared__ float R_sh[C];
    __shared__ float gamma_sh[2];

    const int      cb       = blockIdx.x;
    const uint32_t h_idx    = blockIdx.y;
    const uint32_t sequence = blockIdx.z;
    const uint32_t iq1      = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    const int64_t t0    = chunk_start + (int64_t) cb * C;
    const int     c_len = (int) ((n_tokens - t0) < (int64_t) C ? (n_tokens - t0) : (int64_t) C);
    const int     len0  = c_len < H32 ? c_len : H32;
    const int     len1  = c_len > H32 ? (c_len - H32) : 0;

    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;

    const int tid  = threadIdx.x;
    const int tr   = tid >> 5;          // 0..7
    const int tc   = tid & 31;          // 0..31
    const int rg   = tid >> 4;          // 0..15
    const int cg   = tid & 15;          // 0..15
    const int ld_t = tid >> 4;          // 0..15
    const int ld_c4 = (tid & 15) << 2;  // 0, 4, ..., 60
    const int row0 = rg * 2;
    const int row1 = row0 + 1;
    const int col0 = cg * 2;
    const int col1 = col0 + 1;
    const int d_c4 = cg << 2;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int64_t hl_cb   = ((int64_t) sequence * H + h_idx) * batch_chunks + cb;
    const int64_t ws_off  = hl_cb * (C * gdn_wy_D);
    const int64_t wsp_off = hl_cb * (C * C);
    const int64_t wsg_off = hl_cb * (2 * C + 1);

    // 1. Load gates & betas for all 64 tokens; compute exact non-cancelling local/global exp sums.
    if (tid < C) {
        const float * g_base = g + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        g_sh[tid] = tid < c_len ? __ldg(&g_base[(t0 + tid) * sb2]) : 0.0f;
        b_sh[tid] = tid < c_len ? __ldg(&b_base[(t0 + tid) * sb2]) : 0.0f;
    }
    __syncthreads();

    if (tid < C) {
        const int h_id  = tid >> 5;
        const int loc_t = tid & 31;
        const int h_beg = h_id * H32;
        const int h_len = h_id == 0 ? len0 : len1;

        float gp_loc = 0.0f;
        for (int m = h_beg; m <= tid; ++m) { gp_loc += g_sh[m]; }
        G_sh[tid] = loc_t < h_len ? expf(gp_loc) : 0.0f;

        float gr_loc = 0.0f;
        for (int m = tid + 1; m < h_beg + h_len; ++m) { gr_loc += g_sh[m]; }
        R_sh[tid] = loc_t < h_len ? expf(gr_loc) : 0.0f;

        float gp_all = 0.0f;
        for (int m = 0; m <= tid; ++m) { gp_all += g_sh[m]; }
        ws_g[wsg_off + C + tid] = tid < c_len ? (scale * expf(gp_all)) : 0.0f;

        float gr_all = 0.0f;
        for (int m = tid + 1; m < c_len; ++m) { gr_all += g_sh[m]; }
        ws_g[wsg_off + tid] = tid < c_len ? expf(gr_all) : 0.0f;

        if (tid == 0) {
            float gt0 = 0.0f;
            for (int m = 0; m < len0; ++m) { gt0 += g_sh[m]; }
            gamma_sh[0] = expf(gt0);
            float gt = gt0;
            for (int m = H32; m < c_len; ++m) { gt += g_sh[m]; }
            gamma_sh[1] = expf(gt);
            ws_g[wsg_off + 2 * C] = gamma_sh[1];
        }
    }
    __syncthreads();

    // 2. Stage 1: build local (W_h, U_h, P_hh) for half 0 (and half 1 if len1 > 0).
    for (int hh = 0; hh < 2; ++hh) {
        const int h_beg = hh * H32;
        const int h_len = hh == 0 ? len0 : len1;
        if (hh == 1 && len1 == 0) {
            // Zero tail rows 32..63 in ws_W and ws_U so scan never reads uninitialized memory.
            #pragma unroll 1
            for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
                const int64_t di0 = ws_off + (H32 + row0) * gdn_wy_D + d0 + d_c4;
                const int64_t di1 = ws_off + (H32 + row1) * gdn_wy_D + d0 + d_c4;
                *reinterpret_cast<float4 *>(&ws_W[di0]) = z4;
                *reinterpret_cast<float4 *>(&ws_W[di1]) = z4;
                *reinterpret_cast<float4 *>(&ws_U[di0]) = z4;
                *reinterpret_cast<float4 *>(&ws_U[di1]) = z4;
            }
            break;
        }

        float l00 = 0.0f, l01 = 0.0f, l10 = 0.0f, l11 = 0.0f;
        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;

        #pragma unroll 1
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int t = ld_t + r * 16;
                float4 kv = z4, qv = z4;
                if (t < h_len) {
                    kv = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + h_beg + t) * sq2 + d0 + ld_c4));
                    qv = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + h_beg + t) * sq2 + d0 + ld_c4));
                }
                *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = kv;
                *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = qv;
            }
            __syncthreads();

            #pragma unroll 4
            for (int s = 0; s < 64; s += 4) {
                const float4 kr0 = *reinterpret_cast<const float4 *>(&X_sh[row0][s]);
                const float4 kr1 = *reinterpret_cast<const float4 *>(&X_sh[row1][s]);
                const float4 qr0 = *reinterpret_cast<const float4 *>(&Y_sh[row0][s]);
                const float4 qr1 = *reinterpret_cast<const float4 *>(&Y_sh[row1][s]);
                const float4 kc0 = *reinterpret_cast<const float4 *>(&X_sh[col0][s]);
                const float4 kc1 = *reinterpret_cast<const float4 *>(&X_sh[col1][s]);

                l00 = fmaf(kr0.x, kc0.x, l00); l01 = fmaf(kr0.x, kc1.x, l01);
                l10 = fmaf(kr1.x, kc0.x, l10); l11 = fmaf(kr1.x, kc1.x, l11);
                p00 = fmaf(qr0.x, kc0.x, p00); p01 = fmaf(qr0.x, kc1.x, p01);
                p10 = fmaf(qr1.x, kc0.x, p10); p11 = fmaf(qr1.x, kc1.x, p11);

                l00 = fmaf(kr0.y, kc0.y, l00); l01 = fmaf(kr0.y, kc1.y, l01);
                l10 = fmaf(kr1.y, kc0.y, l10); l11 = fmaf(kr1.y, kc1.y, l11);
                p00 = fmaf(qr0.y, kc0.y, p00); p01 = fmaf(qr0.y, kc1.y, p01);
                p10 = fmaf(qr1.y, kc0.y, p10); p11 = fmaf(qr1.y, kc1.y, p11);

                l00 = fmaf(kr0.z, kc0.z, l00); l01 = fmaf(kr0.z, kc1.z, l01);
                l10 = fmaf(kr1.z, kc0.z, l10); l11 = fmaf(kr1.z, kc1.z, l11);
                p00 = fmaf(qr0.z, kc0.z, p00); p01 = fmaf(qr0.z, kc1.z, p01);
                p10 = fmaf(qr1.z, kc0.z, p10); p11 = fmaf(qr1.z, kc1.z, p11);

                l00 = fmaf(kr0.w, kc0.w, l00); l01 = fmaf(kr0.w, kc1.w, l01);
                l10 = fmaf(kr1.w, kc0.w, l10); l11 = fmaf(kr1.w, kc1.w, l11);
                p00 = fmaf(qr0.w, kc0.w, p00); p01 = fmaf(qr0.w, kc1.w, p01);
                p10 = fmaf(qr1.w, kc0.w, p10); p11 = fmaf(qr1.w, kc1.w, p11);
            }
            __syncthreads();
        }

        // Apply exact non-cancelling decay Gamma, beta, scale; write P_hh directly to ws_P (STG.64).
        {
            const float b0 = b_sh[h_beg + row0];
            const float b1 = b_sh[h_beg + row1];
            float lv00 = 0.0f, lv01 = 0.0f, lv10 = 0.0f, lv11 = 0.0f;
            float pv00 = 0.0f, pv01 = 0.0f, pv10 = 0.0f, pv11 = 0.0f;

            if (col0 <= row1 && row0 < h_len) {
                float gs_base = 0.0f;
                if (col1 < row0) {
                    for (int m = col1 + 1; m <= row0; ++m) { gs_base += g_sh[h_beg + m]; }
                }
                if (col0 <= row0) {
                    const float g00 = expf(col1 < row0 ? gs_base + g_sh[h_beg + col1] : (col0 < row0 ? g_sh[h_beg + row0] : 0.0f));
                    pv00 = scale * g00 * p00;
                    if (col0 < row0) lv00 = b0 * g00 * l00;
                }
                if (col1 <= row0) {
                    const float g01 = expf(gs_base);
                    pv01 = scale * g01 * p01;
                    if (col1 < row0) lv01 = b0 * g01 * l01;
                }
                if (row1 < h_len) {
                    const float gr1 = g_sh[h_beg + row1];
                    if (col0 <= row1) {
                        const float g10 = expf(col1 < row0 ? gs_base + g_sh[h_beg + col1] + gr1 : (col0 < row0 ? g_sh[h_beg + row0] + gr1 : (col0 < row1 ? gr1 : 0.0f)));
                        pv10 = scale * g10 * p10;
                        if (col0 < row1) lv10 = b1 * g10 * l10;
                    }
                    if (col1 <= row1) {
                        const float g11 = expf(col1 < row0 ? gs_base + gr1 : (col1 < row1 ? gr1 : 0.0f));
                        pv11 = scale * g11 * p11;
                        if (col1 < row1) lv11 = b1 * g11 * l11;
                    }
                }
            }
            LT_sh[row0][col0] = lv00; LT_sh[row0][col1] = lv01;
            LT_sh[row1][col0] = lv10; LT_sh[row1][col1] = lv11;
            *reinterpret_cast<float2 *>(&ws_P[wsp_off + (h_beg + row0) * C + h_beg + col0]) = make_float2(pv00, pv01);
            *reinterpret_cast<float2 *>(&ws_P[wsp_off + (h_beg + row1) * C + h_beg + col0]) = make_float2(pv10, pv11);
        }
        __syncthreads();

        // Balanced warp-parallel unit lower-triangular inversion T = (I + L)^{-1} (62 pivots/warp).
        const int inv_rows[4] = { tr, 15 - tr, 16 + tr, 31 - tr };
        float tx[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = inv_rows[r];
            float x = (tc == row) ? 1.0f : (tc < row ? -LT_sh[row][tc] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffffu, x, pivot);
                if (tc < pivot) { x = fmaf(-xp, LT_sh[pivot][tc], x); }
            }
            tx[r] = x;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) { LT_sh[inv_rows[r]][tc] = tx[r]; }
        __syncthreads();

        // Compute local W_h = T_hh @ (beta * G_h * K_h), U_h = T_hh @ (beta * V_h), write to ws_W/ws_U.
        #pragma unroll 1
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int t = ld_t + r * 16;
                float4 kv = z4, vv = z4;
                if (t < h_len) {
                    const float bt  = b_sh[h_beg + t];
                    const float bgt = bt * G_sh[h_beg + t];
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + h_beg + t) * sq2 + d0 + ld_c4));
                    const float4 vr = __ldg(reinterpret_cast<const float4 *>(v_base + (t0 + h_beg + t) * sv2 + d0 + ld_c4));
                    kv = make_float4(bgt * kr.x, bgt * kr.y, bgt * kr.z, bgt * kr.w);
                    vv = make_float4(bt  * vr.x, bt  * vr.y, bt  * vr.z, bt  * vr.w);
                }
                *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = kv;
                *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = vv;
            }
            __syncthreads();

            float4 w0 = z4, w1 = z4, u0 = z4, u1 = z4;
            for (int m = 0; m <= row0; ++m) {
                const float tm0 = LT_sh[row0][m];
                const float tm1 = LT_sh[row1][m];
                const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[m][d_c4]);
                const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[m][d_c4]);
                w0.x = fmaf(tm0, xv.x, w0.x); w0.y = fmaf(tm0, xv.y, w0.y);
                w0.z = fmaf(tm0, xv.z, w0.z); w0.w = fmaf(tm0, xv.w, w0.w);
                u0.x = fmaf(tm0, yv.x, u0.x); u0.y = fmaf(tm0, yv.y, u0.y);
                u0.z = fmaf(tm0, yv.z, u0.z); u0.w = fmaf(tm0, yv.w, u0.w);
                w1.x = fmaf(tm1, xv.x, w1.x); w1.y = fmaf(tm1, xv.y, w1.y);
                w1.z = fmaf(tm1, xv.z, w1.z); w1.w = fmaf(tm1, xv.w, w1.w);
                u1.x = fmaf(tm1, yv.x, u1.x); u1.y = fmaf(tm1, yv.y, u1.y);
                u1.z = fmaf(tm1, yv.z, u1.z); u1.w = fmaf(tm1, yv.w, u1.w);
            }
            {
                const float tm1 = LT_sh[row1][row1];
                const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[row1][d_c4]);
                const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[row1][d_c4]);
                w1.x = fmaf(tm1, xv.x, w1.x); w1.y = fmaf(tm1, xv.y, w1.y);
                w1.z = fmaf(tm1, xv.z, w1.z); w1.w = fmaf(tm1, xv.w, w1.w);
                u1.x = fmaf(tm1, yv.x, u1.x); u1.y = fmaf(tm1, yv.y, u1.y);
                u1.z = fmaf(tm1, yv.z, u1.z); u1.w = fmaf(tm1, yv.w, u1.w);
            }
            const int64_t di0 = ws_off + (h_beg + row0) * gdn_wy_D + d0 + d_c4;
            const int64_t di1 = ws_off + (h_beg + row1) * gdn_wy_D + d0 + d_c4;
            *reinterpret_cast<float4 *>(&ws_W[di0]) = w0;
            *reinterpret_cast<float4 *>(&ws_W[di1]) = w1;
            *reinterpret_cast<float4 *>(&ws_U[di0]) = u0;
            *reinterpret_cast<float4 *>(&ws_U[di1]) = u1;
            __syncthreads();
        }
    }

    // 3. Stage 2 (when len1 > 0): compute M_10 = W_1 @ (R_0*K_0)^T and P_10 = (scale*G_1*Q_1) @ (R_0*K_0)^T,
    //    then overwrite half 1 of ws_W, ws_U with merged W_64, U_64.
    //    CRITICAL (sm_52): ws_W/ws_U written by Stage 1 MUST be read via plain float4* (LDG.E.128), NOT __ldg!
    if (len1 > 0) {
        float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
        float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f;

        #pragma unroll 1
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int t = ld_t + r * 16;
                float4 kv = z4, wv = z4;
                if (t < len0) {
                    const float rt = R_sh[t];
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + t) * sq2 + d0 + ld_c4));
                    kv = make_float4(rt * kr.x, rt * kr.y, rt * kr.z, rt * kr.w);
                }
                if (t < len1) {
                    wv = *reinterpret_cast<const float4 *>(&ws_W[ws_off + (H32 + t) * gdn_wy_D + d0 + ld_c4]);
                }
                *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = kv;
                *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = wv;
            }
            __syncthreads();

            #pragma unroll 4
            for (int s = 0; s < 64; s += 4) {
                const float4 wr0 = *reinterpret_cast<const float4 *>(&Y_sh[row0][s]);
                const float4 wr1 = *reinterpret_cast<const float4 *>(&Y_sh[row1][s]);
                const float4 kc0 = *reinterpret_cast<const float4 *>(&X_sh[col0][s]);
                const float4 kc1 = *reinterpret_cast<const float4 *>(&X_sh[col1][s]);
                m00 = fmaf(wr0.x, kc0.x, m00); m01 = fmaf(wr0.x, kc1.x, m01);
                m10 = fmaf(wr1.x, kc0.x, m10); m11 = fmaf(wr1.x, kc1.x, m11);
                m00 = fmaf(wr0.y, kc0.y, m00); m01 = fmaf(wr0.y, kc1.y, m01);
                m10 = fmaf(wr1.y, kc0.y, m10); m11 = fmaf(wr1.y, kc1.y, m11);
                m00 = fmaf(wr0.z, kc0.z, m00); m01 = fmaf(wr0.z, kc1.z, m01);
                m10 = fmaf(wr1.z, kc0.z, m10); m11 = fmaf(wr1.z, kc1.z, m11);
                m00 = fmaf(wr0.w, kc0.w, m00); m01 = fmaf(wr0.w, kc1.w, m01);
                m10 = fmaf(wr1.w, kc0.w, m10); m11 = fmaf(wr1.w, kc1.w, m11);
            }
            __syncthreads();

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int t = ld_t + r * 16;
                float4 qv = z4;
                if (t < len1) {
                    const float sgt = scale * G_sh[H32 + t];
                    const float4 qr = __ldg(reinterpret_cast<const float4 *>(q_base + (t0 + H32 + t) * sq2 + d0 + ld_c4));
                    qv = make_float4(sgt * qr.x, sgt * qr.y, sgt * qr.z, sgt * qr.w);
                }
                *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = qv;
            }
            __syncthreads();

            #pragma unroll 4
            for (int s = 0; s < 64; s += 4) {
                const float4 qr0 = *reinterpret_cast<const float4 *>(&Y_sh[row0][s]);
                const float4 qr1 = *reinterpret_cast<const float4 *>(&Y_sh[row1][s]);
                const float4 kc0 = *reinterpret_cast<const float4 *>(&X_sh[col0][s]);
                const float4 kc1 = *reinterpret_cast<const float4 *>(&X_sh[col1][s]);
                q00 = fmaf(qr0.x, kc0.x, q00); q01 = fmaf(qr0.x, kc1.x, q01);
                q10 = fmaf(qr1.x, kc0.x, q10); q11 = fmaf(qr1.x, kc1.x, q11);
                q00 = fmaf(qr0.y, kc0.y, q00); q01 = fmaf(qr0.y, kc1.y, q01);
                q10 = fmaf(qr1.y, kc0.y, q10); q11 = fmaf(qr1.y, kc1.y, q11);
                q00 = fmaf(qr0.z, kc0.z, q00); q01 = fmaf(qr0.z, kc1.z, q01);
                q10 = fmaf(qr1.z, kc0.z, q10); q11 = fmaf(qr1.z, kc1.z, q11);
                q00 = fmaf(qr0.w, kc0.w, q00); q01 = fmaf(qr0.w, kc1.w, q01);
                q10 = fmaf(qr1.w, kc0.w, q10); q11 = fmaf(qr1.w, kc1.w, q11);
            }
            __syncthreads();
        }

        LT_sh[row0][col0] = m00; LT_sh[row0][col1] = m01;
        LT_sh[row1][col0] = m10; LT_sh[row1][col1] = m11;
        *reinterpret_cast<float2 *>(&ws_P[wsp_off + (H32 + row0) * C + col0]) = make_float2(q00, q01);
        *reinterpret_cast<float2 *>(&ws_P[wsp_off + (H32 + row1) * C + col0]) = make_float2(q10, q11);
        __syncthreads();

        const float gam0 = gamma_sh[0];
        #pragma unroll 1
        for (int d0 = 0; d0 < gdn_wy_D; d0 += 64) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int t = ld_t + r * 16;
                const float4 w0v = *reinterpret_cast<const float4 *>(&ws_W[ws_off + t * gdn_wy_D + d0 + ld_c4]);
                const float4 u0v = *reinterpret_cast<const float4 *>(&ws_U[ws_off + t * gdn_wy_D + d0 + ld_c4]);
                *reinterpret_cast<float4 *>(&X_sh[t][ld_c4]) = w0v;
                *reinterpret_cast<float4 *>(&Y_sh[t][ld_c4]) = u0v;
            }
            __syncthreads();

            const int64_t di0 = ws_off + (H32 + row0) * gdn_wy_D + d0 + d_c4;
            const int64_t di1 = ws_off + (H32 + row1) * gdn_wy_D + d0 + d_c4;
            float4 w0 = z4, w1 = z4, u0 = z4, u1 = z4;
            if (row0 < len1) {
                const float4 ow0 = *reinterpret_cast<const float4 *>(&ws_W[di0]);
                w0 = make_float4(gam0 * ow0.x, gam0 * ow0.y, gam0 * ow0.z, gam0 * ow0.w);
                u0 = *reinterpret_cast<const float4 *>(&ws_U[di0]);
            }
            if (row1 < len1) {
                const float4 ow1 = *reinterpret_cast<const float4 *>(&ws_W[di1]);
                w1 = make_float4(gam0 * ow1.x, gam0 * ow1.y, gam0 * ow1.z, gam0 * ow1.w);
                u1 = *reinterpret_cast<const float4 *>(&ws_U[di1]);
            }
            for (int m = 0; m < len0; ++m) {
                const float mm0 = LT_sh[row0][m];
                const float mm1 = LT_sh[row1][m];
                const float4 xv = *reinterpret_cast<const float4 *>(&X_sh[m][d_c4]);
                const float4 yv = *reinterpret_cast<const float4 *>(&Y_sh[m][d_c4]);
                w0.x = fmaf(-mm0, xv.x, w0.x); w0.y = fmaf(-mm0, xv.y, w0.y);
                w0.z = fmaf(-mm0, xv.z, w0.z); w0.w = fmaf(-mm0, xv.w, w0.w);
                u0.x = fmaf(-mm0, yv.x, u0.x); u0.y = fmaf(-mm0, yv.y, u0.y);
                u0.z = fmaf(-mm0, yv.z, u0.z); u0.w = fmaf(-mm0, yv.w, u0.w);
                w1.x = fmaf(-mm1, xv.x, w1.x); w1.y = fmaf(-mm1, xv.y, w1.y);
                w1.z = fmaf(-mm1, xv.z, w1.z); w1.w = fmaf(-mm1, xv.w, w1.w);
                u1.x = fmaf(-mm1, yv.x, u1.x); u1.y = fmaf(-mm1, yv.y, u1.y);
                u1.z = fmaf(-mm1, yv.z, u1.z); u1.w = fmaf(-mm1, yv.w, u1.w);
            }
            *reinterpret_cast<float4 *>(&ws_W[di0]) = (row0 < len1) ? w0 : z4;
            *reinterpret_cast<float4 *>(&ws_W[di1]) = (row1 < len1) ? w1 : z4;
            *reinterpret_cast<float4 *>(&ws_U[di0]) = (row0 < len1) ? u0 : z4;
            *reinterpret_cast<float4 *>(&ws_U[di1]) = (row1 < len1) ? u1 : z4;
            if (d0 == 0) { __syncthreads(); }
        }
    }
}

// Single-wave V_tile=64 scan kernel for GDN_WY=5 (C=64 3-mat [W,U,P,g], s[8][4] = 4.0 FMAs/float).
// SMEM: u_sh (8192 B: {W[4][8][32]/Q[4][8][32]+P_t[8][68]=6272} | K[4][16][32]=8192)
//     + Rd_sh[4][8][64] (8192 B) + D_sh[64][64] (16384 B) = 32768 B (3 CTAs/SM on sm_52).
static __global__ void __launch_bounds__(256, 3)
gdn_wy_scan_vt64_c64_3mat_f32(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_P,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    constexpr int C  = 64;
    constexpr int TB = 8;
    __shared__ __align__(16) union {
        struct {
            float X[4][TB][32];  // 4096 B: W in Phase A, scale*G*Q in Phase B
            float P_t[TB][68];   // 2176 B: contiguous rows of P for uniform LDS.U.128 broadcast
        } wp;
        float K[4][16][32];      // 8192 B: K_tilde in state-update phase
    } u_sh;
    __shared__ __align__(16) float Rd_sh[4][TB][64]; // 8192 B: reused for D partial and O partial
    __shared__ __align__(16) float D_sh[C][64];      // 16384 B

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col0     = (int) blockIdx.z * 64;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31
    const int tr    = warp >> 1;  // 0..3 -> d0 = tr * 32
    const int tv    = warp & 1;   // 0..1 -> v_sub = tv * 32
    const int md    = lane >> 3;  // 0..3 -> 8 d-rows [md*8 .. md*8+7]
    const int mc    = lane & 7;   // 0..7 -> 4 v-cols [mc*4 .. mc*4+3]
    const int d0    = tr * 32;
    const int v_loc = tv * 32 + (mc << 2);
    const int d_loc = md << 3;

    float s[8][4];
    {
        const int64_t head_lin = (int64_t) sequence * H + h_idx;
        const int64_t st_off   = head_lin * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = col0 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float * si = curr_state + st_off + (col_base + c) * gdn_wy_D + sd_off;
            const float4 a0 = *reinterpret_cast<const float4 *>(si + 0);
            const float4 a1 = *reinterpret_cast<const float4 *>(si + 4);
            s[0][c] = a0.x; s[1][c] = a0.y; s[2][c] = a0.z; s[3][c] = a0.w;
            s[4][c] = a1.x; s[5][c] = a1.y; s[6][c] = a1.z; s[7][c] = a1.w;
        }
    }

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int ld_tl = (tv << 2) | (lane >> 3); // 0..7
    const int ld_d4 = (lane & 7) << 2;         // 0, 4, ..., 28

    for (int cb = 0; cb < (int) batch_chunks; ++cb) {
        const int t0    = (int) (chunk_start + (int64_t) cb * C);
        const int c_len = ((int) n_tokens - t0) < C ? ((int) n_tokens - t0) : C;
        const uint32_t hl_cb   = ((uint32_t) blockIdx.y * (uint32_t) H + (uint32_t) blockIdx.x) * (uint32_t) batch_chunks + (uint32_t) cb;
        const uint32_t ws_cb   = hl_cb * (C * gdn_wy_D);
        const uint32_t wsp_cb  = hl_cb * (C * C);
        const uint32_t wsg_off = hl_cb * (2 * C + 1);
        #pragma unroll 1
        for (int tb0 = 0; tb0 < C; tb0 += TB) {
            if (tb0 >= c_len) { break; }
            // Phase A: load W[tb0..tb0+7] -> compute Rd_sh = -W @ S -> reduce D_sh[tb0..tb0+7] = U + sum_tr Rd_sh.
            {
                const uint32_t idx = ws_cb + (uint32_t) d0 + (uint32_t) (tb0 + ld_tl) * gdn_wy_D + (uint32_t) ld_d4;
                *reinterpret_cast<float4 *>(&u_sh.wp.X[tr][ld_tl][ld_d4]) = __ldg(reinterpret_cast<const float4 *>(ws_W + idx));
            }
            __syncthreads();

            #pragma unroll 1
            for (int ph = 0; ph < 2; ++ph) {
                const int tl0 = ph * 4;
                float acc[4][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
                }
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float4 w = *reinterpret_cast<const float4 *>(&u_sh.wp.X[tr][tl0 + t][d_loc + r0]);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[t][c] = fmaf(-w.x, s[r0 + 0][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.y, s[r0 + 1][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.z, s[r0 + 2][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.w, s[r0 + 3][c], acc[t][c]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 16);
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 8);
                    }
                    if (md == 0) {
                        *reinterpret_cast<float4 *>(&Rd_sh[tr][tl0 + t][v_loc]) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                    }
                }
            }
            __syncthreads();

            // Reduce Rd_sh across tr=0..3 + ws_U -> D_sh[tb0..tb0+7].
            if (tid < 128) {
                const int tl   = tid >> 4;         // 0..7
                const int col4 = (tid & 15) << 2;  // 0, 4, ..., 60
                float4 dv = z4;
                if (tb0 + tl < c_len) {
                    dv = __ldg(reinterpret_cast<const float4 *>(ws_U + ws_cb + (tb0 + tl) * gdn_wy_D + col0 + col4));
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float4 rv = *reinterpret_cast<const float4 *>(&Rd_sh[w][tl][col4]);
                        dv.x += rv.x; dv.y += rv.y; dv.z += rv.z; dv.w += rv.w;
                    }
                }
                *reinterpret_cast<float4 *>(&D_sh[tb0 + tl][col4]) = dv;
            }
            __syncthreads();

            // Phase B: load Q (scaled by scale*G_64) into u_sh.wp.X and causal P_t[0..7][0..j_lim-1].
            {
                const int t = tb0 + ld_tl;
                float4 qv = z4;
                if (t < c_len) {
                    const float sg = __ldg(&ws_g[wsg_off + C + t]);
                    const float * qp = q + (int64_t) fastdiv(blockIdx.y, rq3_magic) * sq3 + (int64_t) fastmodulo(blockIdx.x, neqk1_magic) * sq1 + (int64_t) (t0 + t) * sq2 + d0 + ld_d4;
                    const float4 qr = __ldg(reinterpret_cast<const float4 *>(qp));
                    qv = make_float4(sg * qr.x, sg * qr.y, sg * qr.z, sg * qr.w);
                }
                *reinterpret_cast<float4 *>(&u_sh.wp.X[tr][ld_tl][ld_d4]) = qv;
            }
            {
                // 8 warps x 32 lanes -> 1 row (tl = warp) x 64 floats (j0 = lane*2, coalesced LDG.64).
                const int j_lim = ((tb0 + TB) < c_len) ? (tb0 + TB) : c_len;
                const int g_t   = tb0 + warp;
                const int j0    = lane << 1;
                float2 pv = make_float2(0.0f, 0.0f);
                if (g_t < c_len && j0 < j_lim) {
                    const float2 pr = __ldg(reinterpret_cast<const float2 *>(&ws_P[wsp_cb + g_t * C + j0]));
                    pv.x = (j0 <= g_t) ? pr.x : 0.0f;
                    pv.y = (j0 + 1 <= g_t && j0 + 1 < j_lim) ? pr.y : 0.0f;
                }
                *reinterpret_cast<float2 *>(&u_sh.wp.P_t[warp][j0]) = pv;
            }
            __syncthreads();

            // Rd_sh = +(scale*G_64*Q) @ S (s[8][4] = 4.0 FMAs/float).
            #pragma unroll 1
            for (int ph = 0; ph < 2; ++ph) {
                const int tl0 = ph * 4;
                float acc[4][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
                }
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float4 qv = *reinterpret_cast<const float4 *>(&u_sh.wp.X[tr][tl0 + t][d_loc + r0]);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[t][c] = fmaf(qv.x, s[r0 + 0][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.y, s[r0 + 1][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.z, s[r0 + 2][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.w, s[r0 + 3][c], acc[t][c]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 16);
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 8);
                    }
                    if (md == 0) {
                        *reinterpret_cast<float4 *>(&Rd_sh[tr][tl0 + t][v_loc]) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                    }
                }
            }
            __syncthreads();

            // Fused O = sum_tr Rd_sh + P_t @ D_sh -> dst (1 token/warp, 0-conflict LDS.U.128 uniform P_t broadcast).
            {
                const int t = tb0 + warp;
                if (t < c_len) {
                    float oa0 = 0.0f, oa1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        oa0 += Rd_sh[w][warp][lane];
                        oa1 += Rd_sh[w][warp][lane + 32];
                    }
                    const int j_lim  = ((tb0 + TB) < c_len) ? (tb0 + TB) : c_len;
                    const int j_end4 = (j_lim + 3) & ~3;
                    #pragma unroll 1
                    for (int j0 = 0; j0 < j_end4; j0 += 4) {
                        const float4 pv = *reinterpret_cast<const float4 *>(&u_sh.wp.P_t[warp][j0]);
                        const float d0a = D_sh[j0 + 0][lane], d0b = D_sh[j0 + 0][lane + 32];
                        const float d1a = D_sh[j0 + 1][lane], d1b = D_sh[j0 + 1][lane + 32];
                        const float d2a = D_sh[j0 + 2][lane], d2b = D_sh[j0 + 2][lane + 32];
                        const float d3a = D_sh[j0 + 3][lane], d3b = D_sh[j0 + 3][lane + 32];
                        oa0 = fmaf(pv.x, d0a, oa0); oa1 = fmaf(pv.x, d0b, oa1);
                        oa0 = fmaf(pv.y, d1a, oa0); oa1 = fmaf(pv.y, d1b, oa1);
                        oa0 = fmaf(pv.z, d2a, oa0); oa1 = fmaf(pv.z, d2b, oa1);
                        oa0 = fmaf(pv.w, d3a, oa0); oa1 = fmaf(pv.w, d3b, oa1);
                    }
                    float * dp = dst + (((int64_t) blockIdx.y * n_tokens + (int64_t) (t0 + t)) * H + blockIdx.x) * gdn_wy_D + col0;
                    dp[lane]      = oa0;
                    dp[lane + 32] = oa1;
                }
            }
            __syncthreads();
        }

        // State update: S = gamma_64 * S + K_tilde^T @ D_sh (4 strips of 16 tokens, s[8][4]).
        const float g_last = __ldg(&ws_g[wsg_off + 2 * C]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) { s[r][c] *= g_last; }
        }
        #pragma unroll 1
        for (int kb0 = 0; kb0 < C; kb0 += 16) {
            if (kb0 >= c_len) { break; }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 8 + ld_tl;
                const int t  = kb0 + tl;
                float4 kv = z4;
                if (t < c_len) {
                    const float gt  = __ldg(&ws_g[wsg_off + t]);
                    const float * kp = k + (int64_t) fastdiv(blockIdx.y, rq3_magic) * sq3 + (int64_t) fastmodulo(blockIdx.x, neqk1_magic) * sq1 + (int64_t) (t0 + t) * sq2 + d0 + ld_d4;
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(kp));
                    kv = make_float4(gt * kr.x, gt * kr.y, gt * kr.z, gt * kr.w);
                }
                *reinterpret_cast<float4 *>(&u_sh.K[tr][tl][ld_d4]) = kv;
            }
            __syncthreads();

            #pragma unroll 2
            for (int t = 0; t < 16; ++t) {
                const float4 dv = *reinterpret_cast<const float4 *>(&D_sh[kb0 + t][v_loc]);
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    const float4 kv = *reinterpret_cast<const float4 *>(&u_sh.K[tr][t][d_loc + r0]);
                    s[r0 + 0][0] = fmaf(kv.x, dv.x, s[r0 + 0][0]);
                    s[r0 + 1][0] = fmaf(kv.y, dv.x, s[r0 + 1][0]);
                    s[r0 + 2][0] = fmaf(kv.z, dv.x, s[r0 + 2][0]);
                    s[r0 + 3][0] = fmaf(kv.w, dv.x, s[r0 + 3][0]);
                    s[r0 + 0][1] = fmaf(kv.x, dv.y, s[r0 + 0][1]);
                    s[r0 + 1][1] = fmaf(kv.y, dv.y, s[r0 + 1][1]);
                    s[r0 + 2][1] = fmaf(kv.z, dv.y, s[r0 + 2][1]);
                    s[r0 + 3][1] = fmaf(kv.w, dv.y, s[r0 + 3][1]);
                    s[r0 + 0][2] = fmaf(kv.x, dv.z, s[r0 + 0][2]);
                    s[r0 + 1][2] = fmaf(kv.y, dv.z, s[r0 + 1][2]);
                    s[r0 + 2][2] = fmaf(kv.z, dv.z, s[r0 + 2][2]);
                    s[r0 + 3][2] = fmaf(kv.w, dv.z, s[r0 + 3][2]);
                    s[r0 + 0][3] = fmaf(kv.x, dv.w, s[r0 + 0][3]);
                    s[r0 + 1][3] = fmaf(kv.y, dv.w, s[r0 + 1][3]);
                    s[r0 + 2][3] = fmaf(kv.z, dv.w, s[r0 + 2][3]);
                    s[r0 + 3][3] = fmaf(kv.w, dv.w, s[r0 + 3][3]);
                }
            }
            if (kb0 + 16 < c_len || cb + 1 < batch_chunks) { __syncthreads(); }
        }
    }

    {
        const int64_t st_off   = ((int64_t) blockIdx.y * H + blockIdx.x) * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = (int64_t) blockIdx.z * 64 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float * so = state_out + st_off + (col_base + c) * gdn_wy_D + sd_off;
            *reinterpret_cast<float4 *>(so + 0) = make_float4(s[0][c], s[1][c], s[2][c], s[3][c]);
            *reinterpret_cast<float4 *>(so + 4) = make_float4(s[4][c], s[5][c], s[6][c], s[7][c]);
        }
    }
}

// Opt-in GDN_WY=6 (WY=4s): C=32 4-mat prep_v4 + s[8][4] scan (24576 B SMEM, 3 CTAs/SM).
// Isolates s[8][4] (4.0 FMAs/float) scan gain from C=64 3-mat DRAM/prep gain.
static __global__ void __launch_bounds__(256, 3)
gdn_wy_scan_vt64_c32_s84_4mat_f32(
        const float * __restrict__ k,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state_out,
        const float * __restrict__ ws_W,
        const float * __restrict__ ws_U,
        const float * __restrict__ ws_Qh,
        const float * __restrict__ ws_O0,
        const float * __restrict__ ws_g,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    chunk_start,
        int64_t                    batch_chunks,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic) {
    constexpr int C  = 32;
    constexpr int TB = 8;
    // SMEM: 8192 (W/Qh|K) + 8192 (Rd/Ro union!) + 8192 (D_sh) = 24576 B (3 CTAs/SM).
    __shared__ __align__(16) union {
        struct {
            float W[4][TB][32];
            float Qh[4][TB][32];
        } wq;
        float K[4][16][32];
    } u_sh;
    __shared__ __align__(16) float Rd_sh[4][TB][64];
    __shared__ __align__(16) float D_sh[C][64];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col0     = (int) blockIdx.z * 64;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int tr    = warp >> 1;
    const int tv    = warp & 1;
    const int md    = lane >> 3;
    const int mc    = lane & 7;
    const int d0    = tr * 32;
    const int v_loc = tv * 32 + (mc << 2);
    const int d_loc = md << 3;

    float s[8][4];
    {
        const int64_t head_lin = (int64_t) sequence * H + h_idx;
        const int64_t st_off   = head_lin * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = col0 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float * si = curr_state + st_off + (col_base + c) * gdn_wy_D + sd_off;
            const float4 a0 = *reinterpret_cast<const float4 *>(si + 0);
            const float4 a1 = *reinterpret_cast<const float4 *>(si + 4);
            s[0][c] = a0.x; s[1][c] = a0.y; s[2][c] = a0.z; s[3][c] = a0.w;
            s[4][c] = a1.x; s[5][c] = a1.y; s[6][c] = a1.z; s[7][c] = a1.w;
        }
    }

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int ld_tl = (tv << 2) | (lane >> 3);
    const int ld_d4 = (lane & 7) << 2;

    for (int cb = 0; cb < (int) batch_chunks; ++cb) {
        const int t0    = (int) (chunk_start + (int64_t) cb * C);
        const int c_len = ((int) n_tokens - t0) < C ? ((int) n_tokens - t0) : C;
        const uint32_t hl_cb   = ((uint32_t) blockIdx.y * (uint32_t) H + (uint32_t) blockIdx.x) * (uint32_t) batch_chunks + (uint32_t) cb;
        const uint32_t ws_cb   = hl_cb * (C * gdn_wy_D);
        const uint32_t wsg_off = hl_cb * (C + 1);

        #pragma unroll 1
        for (int tb0 = 0; tb0 < C; tb0 += TB) {
            {
                const uint32_t idx = ws_cb + (uint32_t) d0 + (uint32_t) (tb0 + ld_tl) * gdn_wy_D + (uint32_t) ld_d4;
                *reinterpret_cast<float4 *>(&u_sh.wq.W[tr][ld_tl][ld_d4])  = __ldg(reinterpret_cast<const float4 *>(ws_W  + idx));
                *reinterpret_cast<float4 *>(&u_sh.wq.Qh[tr][ld_tl][ld_d4]) = __ldg(reinterpret_cast<const float4 *>(ws_Qh + idx));
            }
            __syncthreads();

            #pragma unroll 1
            for (int ph = 0; ph < 2; ++ph) {
                const int tl0 = ph * 4;
                float acc[4][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f; }
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float4 w = *reinterpret_cast<const float4 *>(&u_sh.wq.W[tr][tl0 + t][d_loc + r0]);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[t][c] = fmaf(-w.x, s[r0 + 0][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.y, s[r0 + 1][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.z, s[r0 + 2][c], acc[t][c]);
                            acc[t][c] = fmaf(-w.w, s[r0 + 3][c], acc[t][c]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 16);
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 8);
                    }
                    if (md == 0) {
                        *reinterpret_cast<float4 *>(&Rd_sh[tr][tl0 + t][v_loc]) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                    }
                }
            }
            __syncthreads();

            if (tid < 128) {
                const int tl   = tid >> 4;
                const int col4 = (tid & 15) << 2;
                float4 dv = __ldg(reinterpret_cast<const float4 *>(ws_U + ws_cb + (tb0 + tl) * gdn_wy_D + col0 + col4));
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 rv = *reinterpret_cast<const float4 *>(&Rd_sh[w][tl][col4]);
                    dv.x += rv.x; dv.y += rv.y; dv.z += rv.z; dv.w += rv.w;
                }
                *reinterpret_cast<float4 *>(&D_sh[tb0 + tl][col4]) = dv;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ph = 0; ph < 2; ++ph) {
                const int tl0 = ph * 4;
                float acc[4][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f; }
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float4 qv = *reinterpret_cast<const float4 *>(&u_sh.wq.Qh[tr][tl0 + t][d_loc + r0]);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[t][c] = fmaf(qv.x, s[r0 + 0][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.y, s[r0 + 1][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.z, s[r0 + 2][c], acc[t][c]);
                            acc[t][c] = fmaf(qv.w, s[r0 + 3][c], acc[t][c]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 16);
                        acc[t][c] += __shfl_down_sync(0xffffffffu, acc[t][c], 8);
                    }
                    if (md == 0) {
                        *reinterpret_cast<float4 *>(&Rd_sh[tr][tl0 + t][v_loc]) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                    }
                }
            }
            __syncthreads();

            if (tid < 128) {
                const int tl   = tid >> 4;
                const int t    = tb0 + tl;
                if (t < c_len) {
                    const int col4 = (tid & 15) << 2;
                    float4 ov = __ldg(reinterpret_cast<const float4 *>(ws_O0 + ws_cb + t * gdn_wy_D + col0 + col4));
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float4 rv = *reinterpret_cast<const float4 *>(&Rd_sh[w][tl][col4]);
                        ov.x += rv.x; ov.y += rv.y; ov.z += rv.z; ov.w += rv.w;
                    }
                    float * dp = dst + (((int64_t) blockIdx.y * n_tokens + (int64_t) (t0 + t)) * H + blockIdx.x) * gdn_wy_D + col0 + col4;
                    *reinterpret_cast<float4 *>(dp) = ov;
                }
            }
            __syncthreads();
        }

        const float g_last = __ldg(&ws_g[wsg_off + C]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) { s[r][c] *= g_last; }
        }
        const float * k_cb = k + (int64_t) fastdiv(blockIdx.y, rq3_magic) * sq3 + (int64_t) fastmodulo(blockIdx.x, neqk1_magic) * sq1 + (int64_t) t0 * sq2 + d0 + ld_d4;
        #pragma unroll 1
        for (int kb0 = 0; kb0 < C; kb0 += 16) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int tl = r * 8 + ld_tl;
                const int t  = kb0 + tl;
                float4 kv = z4;
                if (t < c_len) {
                    const float gt  = __ldg(&ws_g[wsg_off + t]);
                    const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_cb + t * sq2));
                    kv = make_float4(gt * kr.x, gt * kr.y, gt * kr.z, gt * kr.w);
                }
                *reinterpret_cast<float4 *>(&u_sh.K[tr][tl][ld_d4]) = kv;
            }
            __syncthreads();

            #pragma unroll 2
            for (int t = 0; t < 16; ++t) {
                const float4 dv = *reinterpret_cast<const float4 *>(&D_sh[kb0 + t][v_loc]);
                #pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 4) {
                    const float4 kv = *reinterpret_cast<const float4 *>(&u_sh.K[tr][t][d_loc + r0]);
                    s[r0 + 0][0] = fmaf(kv.x, dv.x, s[r0 + 0][0]);
                    s[r0 + 1][0] = fmaf(kv.y, dv.x, s[r0 + 1][0]);
                    s[r0 + 2][0] = fmaf(kv.z, dv.x, s[r0 + 2][0]);
                    s[r0 + 3][0] = fmaf(kv.w, dv.x, s[r0 + 3][0]);
                    s[r0 + 0][1] = fmaf(kv.x, dv.y, s[r0 + 0][1]);
                    s[r0 + 1][1] = fmaf(kv.y, dv.y, s[r0 + 1][1]);
                    s[r0 + 2][1] = fmaf(kv.z, dv.y, s[r0 + 2][1]);
                    s[r0 + 3][1] = fmaf(kv.w, dv.y, s[r0 + 3][1]);
                    s[r0 + 0][2] = fmaf(kv.x, dv.z, s[r0 + 0][2]);
                    s[r0 + 1][2] = fmaf(kv.y, dv.z, s[r0 + 1][2]);
                    s[r0 + 2][2] = fmaf(kv.z, dv.z, s[r0 + 2][2]);
                    s[r0 + 3][2] = fmaf(kv.w, dv.z, s[r0 + 3][2]);
                    s[r0 + 0][3] = fmaf(kv.x, dv.w, s[r0 + 0][3]);
                    s[r0 + 1][3] = fmaf(kv.y, dv.w, s[r0 + 1][3]);
                    s[r0 + 2][3] = fmaf(kv.z, dv.w, s[r0 + 2][3]);
                    s[r0 + 3][3] = fmaf(kv.w, dv.w, s[r0 + 3][3]);
                }
            }
            if (kb0 == 0 || cb + 1 < batch_chunks) { __syncthreads(); }
        }
    }

    {
        const int64_t st_off   = ((int64_t) blockIdx.y * H + blockIdx.x) * (gdn_wy_D * gdn_wy_D);
        const int64_t col_base = (int64_t) blockIdx.z * 64 + v_loc;
        const int     sd_off   = d0 + d_loc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float * so = state_out + st_off + (col_base + c) * gdn_wy_D + sd_off;
            *reinterpret_cast<float4 *>(so + 0) = make_float4(s[0][c], s[1][c], s[2][c], s[3][c]);
            *reinterpret_cast<float4 *>(so + 4) = make_float4(s[4][c], s[5][c], s[6][c], s[7][c]);
        }
    }
}

static bool launch_gated_delta_net_chunk_wy(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3, float scale, cudaStream_t stream) {
    int wy_mode = gdn_wy_mode();
    if (wy_mode < 1 || wy_mode > 6 || n_tokens < 64 ||
        H <= 0 || H > 65535 || n_seqs <= 0 || n_seqs > 65535 || neqk1 <= 0 || rq3 <= 0) {
        return false;
    }
    // Check WY=5 alignment BEFORE 3-mat WS sizing so unaligned fallback uses C=32 4-mat WS safely.
    if (wy_mode == 5) {
        const bool v5_align_ok =
            (n_tokens <= 2000000000LL) &&
            ((((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) v_d |
               (uintptr_t) s_d | (uintptr_t) dst_d | (uintptr_t) state_d) & 15u) == 0) &&
            (((sq1 | sq2 | sq3 | sv1 | sv2 | sv3) & 3) == 0);
        if (!v5_align_ok) {
            wy_mode = 3;
        }
    }

    const bool is_v5_3mat         = (wy_mode == 5);
    const int C                   = is_v5_3mat ? 64 : ((wy_mode == 2) ? 16 : 32);
    const int64_t n_chunks        = (n_tokens + C - 1) / C;
    const int64_t per_chunk_bytes = is_v5_3mat
        ? H * n_seqs * (2LL * C * gdn_wy_D + (int64_t) C * C + (2 * C + 1)) * (int64_t) sizeof(float)
        : H * n_seqs * (4LL * C * gdn_wy_D + (C + 1)) * (int64_t) sizeof(float);
    /* PF600_FINISH_GDN_WY_MAX_WS_MB */
    // Default 72 MiB fits ub=1024 at C=32 (64.13 MiB) in 1 launch;
    // set GGML_CUDA_GDN_WY_MAX_WS_MB=144 to fit ub=2048 (128.26 MiB at H=32) in 1 launch.
    static const int64_t max_ws_bytes = [] {
        const char * s = getenv("GGML_CUDA_GDN_WY_MAX_WS_MB");
        const int64_t mb = s ? (int64_t) atoi(s) : 72;
        return ((mb >= 1 && mb <= 4096) ? mb : 72) << 20;
    }();
    const int64_t max_batch_chunks = (max_ws_bytes / per_chunk_bytes) > 1 ? (max_ws_bytes / per_chunk_bytes) : 1;
    const int64_t batch_cap        = n_chunks < max_batch_chunks ? n_chunks : max_batch_chunks;

    const int64_t n_mat = H * n_seqs * batch_cap * C * gdn_wy_D;
    const int64_t n_p   = is_v5_3mat ? (H * n_seqs * batch_cap * C * C) : 0;
    const int64_t n_g   = H * n_seqs * batch_cap * (is_v5_3mat ? (2 * C + 1) : (C + 1));
    const size_t  n_ws  = (size_t) ((is_v5_3mat ? 2 : 4) * n_mat + n_p + n_g);
    ggml_cuda_pool_alloc<float> ws(ctx.pool(), n_ws);
    float * ws_W  = ws.ptr;
    float * ws_U  = ws_W + n_mat;
    float * ws_P  = is_v5_3mat ? (ws_U + n_mat) : nullptr;
    float * ws_Qh = is_v5_3mat ? nullptr : (ws_U + n_mat);
    float * ws_O0 = is_v5_3mat ? nullptr : (ws_Qh + n_mat);
    float * ws_g  = is_v5_3mat ? (ws_P + n_p) : (ws_O0 + n_mat);

    const uint3 neqk1_magic = init_fastdiv_values((uint32_t) neqk1);
    const uint3 rq3_magic   = init_fastdiv_values((uint32_t) rq3);

    for (int64_t c0 = 0; c0 < n_chunks; c0 += batch_cap) {
        const int64_t bc          = (batch_cap < (n_chunks - c0)) ? batch_cap : (n_chunks - c0);
        const int64_t chunk_start = c0 * C;
        const float * s_in        = (c0 == 0) ? s_d : state_d;

        dim3 prep_grid((unsigned) bc, (unsigned) H, (unsigned) n_seqs);
        dim3 scan_grid((unsigned) H, (unsigned) n_seqs, 4);
        if (wy_mode == 2) {
            gdn_wy_prep_opt_f32<16><<<prep_grid, 256, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
            gdn_wy_scan_opt_f32<16><<<scan_grid, 256, 0, stream>>>(
                k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
        } else if (wy_mode == 5) {
            GGML_ASSERT(n_ws < (size_t) 0x80000000u);
            GGML_ASSERT((((uintptr_t) ws_W | (uintptr_t) ws_U | (uintptr_t) ws_P) & 15u) == 0);
            dim3 scan_grid_v5((unsigned) H, (unsigned) n_seqs, 2);
            gdn_wy_prep_v5_c64_3mat_f32<<<prep_grid, 256, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_P, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
            gdn_wy_scan_vt64_c64_3mat_f32<<<scan_grid_v5, 256, 0, stream>>>(
                q_d, k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_P, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
        } else if (wy_mode == 6) {
            const bool v6_vec =
                (n_tokens <= 2000000000LL) && (n_ws < (size_t) 0x80000000u) &&
                ((((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) v_d |
                   (uintptr_t) s_in | (uintptr_t) dst_d | (uintptr_t) state_d |
                   (uintptr_t) ws_W | (uintptr_t) ws_U | (uintptr_t) ws_Qh | (uintptr_t) ws_O0) & 15u) == 0) &&
                (((sq1 | sq2 | sq3 | sv1 | sv2 | sv3) & 3) == 0);
            if (v6_vec) {
                dim3 scan_grid_v6((unsigned) H, (unsigned) n_seqs, 2);
                gdn_wy_prep_v4_c32_f32<<<prep_grid, 256, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
                gdn_wy_scan_vt64_c32_s84_4mat_f32<<<scan_grid_v6, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            } else {
                gdn_wy_prep_opt_f32<32><<<prep_grid, 256, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
                gdn_wy_scan_reg_c32_f32<<<scan_grid, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            }
        } else if (wy_mode == 4) {
            const bool v4_vec =
                (n_tokens <= 2000000000LL) && ((size_t) (4 * n_mat + n_g) < (size_t) 0x80000000u) &&
                ((((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) v_d |
                   (uintptr_t) s_in | (uintptr_t) dst_d | (uintptr_t) state_d |
                   (uintptr_t) ws_W | (uintptr_t) ws_U | (uintptr_t) ws_Qh | (uintptr_t) ws_O0) & 15u) == 0) &&
                (((sq1 | sq2 | sq3 | sv1 | sv2 | sv3) & 3) == 0);
            if (v4_vec) {
                dim3 scan_grid_v4((unsigned) H, (unsigned) n_seqs, 2);
                gdn_wy_prep_v4_c32_f32<<<prep_grid, 256, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
                gdn_wy_scan_vt64_c32_f32<<<scan_grid_v4, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            } else {
                gdn_wy_prep_opt_f32<32><<<prep_grid, 256, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
                gdn_wy_scan_reg_c32_f32<<<scan_grid, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            }
        } else if (wy_mode == 3) {
            gdn_wy_prep_opt_f32<32><<<prep_grid, 256, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
            if (gdn_wy_vt16_mode() != 0) {
                dim3 scan_grid_vt16((unsigned) H, (unsigned) n_seqs, 8);
                gdn_wy_scan_reg_c32_vt16_f32<<<scan_grid_vt16, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            } else {
                gdn_wy_scan_reg_c32_f32<<<scan_grid, 256, 0, stream>>>(
                    k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                    H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
            }
        } else {
            gdn_wy_prep_opt_f32<32><<<prep_grid, 256, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
            gdn_wy_scan_opt_f32<32><<<scan_grid, 256, 0, stream>>>(
                k_d, s_in, dst_d, state_d, ws_W, ws_U, ws_Qh, ws_O0, ws_g,
                H, n_tokens, chunk_start, bc, sq1, sq2, sq3, neqk1_magic, rq3_magic);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
        if (S_v == 128 && !kda && !keep_rs &&
                launch_gated_delta_net_chunk_wy(ctx, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1, rq3, scale, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
        if (gdn_wy_mode() >= 1 && gdn_wy_mode() <= 6 && S_v == 128 && !kda && !keep_rs && n_tokens >= 64 &&
                H > 0 && H <= 65535 && n_seqs > 0 && n_seqs <= 65535 && neqk1 > 0 && rq3 > 0) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            GGML_ASSERT(launch_gated_delta_net_chunk_wy(ctx, q_d, k_d, v_d, g_d, b_d, state_d, dst_d, state_d,
                H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, stream));
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
