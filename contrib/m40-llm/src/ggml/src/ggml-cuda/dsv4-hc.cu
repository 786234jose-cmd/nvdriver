#include "common.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

// PF_HC_POST_VEC_OPT_V1: Opt-in vectorized float4 dsv4_hc_post (GGML_CUDA_HC_POST_VEC=1, default 0).
// Dedicated hc==4, has_comb==false kernel loads x once and computes post[0..3] once per (block, token),
// cutting x loads and CTAs by 4x and expf calls by 512x vs scalar dsv4_hc_post_f32.
template <bool gated>
static __global__ void dsv4_hc_post_f32_vec4_hc4_nocomb(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__ dst,
        int64_t n4,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    if (i4 >= n4) {
        return;
    }
    ggml_cuda_pdl_sync();

    float p[DSV4_HC];
#pragma unroll
    for (int is = 0; is < DSV4_HC; ++is) {
        float pv = __ldg(&post[is * sp0 + it * sp1]);
        if constexpr (gated) {
            pv = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * pv))));
        }
        p[is] = pv;
    }

    const float4 xv = __ldg(reinterpret_cast<const float4 *>(x) + it * sx1_4 + i4);
    const float4 * r4 = reinterpret_cast<const float4 *>(residual) + it * sr2_4 + i4;
    float4       * d4 = reinterpret_cast<float4 *>(dst) + it * sd2_4 + i4;

#pragma unroll
    for (int is = 0; is < DSV4_HC; ++is) {
        const float4 rv = r4[is * sr1_4];
        const float pv  = p[is];
        d4[is * sd1_4] = make_float4(
            xv.x * pv + rv.x,
            xv.y * pv + rv.y,
            xv.z * pv + rv.z,
            xv.w * pv + rv.w);
    }
}

template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        float * __restrict__ dst,
        int64_t n4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t idst = blockIdx.y;
    const int64_t it   = blockIdx.z;
    if (i4 >= n4) {
        return;
    }
    ggml_cuda_pdl_sync();

    float p = __ldg(&post[idst * sp0 + it * sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    const float4 * x4 = reinterpret_cast<const float4 *>(x) + it * sx1_4;
    const float4 * r4 = reinterpret_cast<const float4 *>(residual) + it * sr2_4;
    float4       * d4 = reinterpret_cast<float4 *>(dst) + idst * sd1_4 + it * sd2_4;

    const float4 xv = __ldg(&x4[i4]);
    float4 s = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
    if constexpr (has_comb) {
        if (hc == DSV4_HC) {
            float cv[DSV4_HC];
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                cv[isrc] = __ldg(&comb[idst * sc0 + isrc * sc1 + it * sc2]);
            }
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                const float4 rv = r4[isrc * sr1_4 + i4];
                const float c = cv[isrc];
                s.x += rv.x * c;
                s.y += rv.y * c;
                s.z += rv.z * c;
                s.w += rv.w * c;
            }
        } else {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float4 rv = r4[isrc * sr1_4 + i4];
                const float c = __ldg(&comb[idst * sc0 + isrc * sc1 + it * sc2]);
                s.x += rv.x * c;
                s.y += rv.y * c;
                s.z += rv.z * c;
                s.w += rv.w * c;
            }
        }
    } else {
        const float4 rv = r4[idst * sr1_4 + i4];
        s.x += rv.x;
        s.y += rv.y;
        s.z += rv.z;
        s.w += rv.w;
    }
    d4[i4] = s;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    // gate_scale_in may also be the SIGMOID node itself (SIGMOID -> SCALE chain, no input scale)
    const float gate_in  = gated && gate_scale_in->op == GGML_OP_SCALE ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    static const bool vec_on = [] {
        const char * env = getenv("GGML_CUDA_HC_POST_VEC");
        return env != nullptr && atoi(env) != 0;
    }();
    const bool can_vec4 = vec_on && n_embd > 0 && (n_embd % 4) == 0 &&
        hc > 0 && hc <= 65535 && n_tokens > 0 && n_tokens <= 65535 &&
        nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
        (nbx1 % 16) == 0 && (nbr1 % 16) == 0 && (nbr2 % 16) == 0 && (nbd1 % 16) == 0 && (nbd2 % 16) == 0 &&
        (uintptr_t(x->data) % 16) == 0 && (uintptr_t(residual->data) % 16) == 0 && (uintptr_t(dst->data) % 16) == 0;
    if (can_vec4) {
        const int64_t n4 = n_embd / 4;
        const int block_size_v = 128;
        if (!comb && hc == DSV4_HC) {
            const dim3 block_dims_v(block_size_v, 1, 1);
            const dim3 grid_dims_v((unsigned) ((n4 + block_size_v - 1) / block_size_v), (unsigned) n_tokens, 1);
            const ggml_cuda_kernel_launch_params lp_v(grid_dims_v, block_dims_v, 0, ctx.stream());
            auto k_hc4 = gated ? dsv4_hc_post_f32_vec4_hc4_nocomb<true> : dsv4_hc_post_f32_vec4_hc4_nocomb<false>;
            ggml_cuda_kernel_launch(k_hc4, lp_v,
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, (float *) dst->data,
                n4, nbx1 / sizeof(float4),
                nbr1 / sizeof(float4), nbr2 / sizeof(float4),
                nbp0 / sizeof(float),  nbp1 / sizeof(float),
                nbd1 / sizeof(float4), nbd2 / sizeof(float4),
                gate_in, gate_out);
            return;
        }
        const dim3 block_dims_v(block_size_v, 1, 1);
        const dim3 grid_dims_v((unsigned) ((n4 + block_size_v - 1) / block_size_v), (unsigned) hc, (unsigned) n_tokens);
        const ggml_cuda_kernel_launch_params lp_v(grid_dims_v, block_dims_v, 0, ctx.stream());
        auto kernel_vec = comb ? (gated ? dsv4_hc_post_f32_vec4<true,  true> : dsv4_hc_post_f32_vec4<true,  false>)
                               : (gated ? dsv4_hc_post_f32_vec4<false, true> : dsv4_hc_post_f32_vec4<false, false>);
        ggml_cuda_kernel_launch(kernel_vec, lp_v,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n4, hc, nbx1 / sizeof(float4),
            nbr1 / sizeof(float4), nbr2 / sizeof(float4),
            nbp0 / sizeof(float),  nbp1 / sizeof(float),
            nbc0 / sizeof(float),  nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd1 / sizeof(float4), nbd2 / sizeof(float4),
            gate_in, gate_out);
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}
// dsv4_hc_post with the gated post weights and no comb, then the grouped rms_norm * w of the next hc_mix: block
// (seg, stream, token) recomputes the whole stream row for its sum of squares (an L2-resident re-read, as
// add_rms_norm_mul_seg_f32) and writes its segment of the hc_post output, of y and of the flat q8_1 of y.
// Requires that no output overlaps an input.
// n_abl > 0 (ggml_dsv4_hc_post_abl): x' = x - abl (abl^T x) in place of x, the n_abl dot products computed by every
// block from the whole x of its token in the pass that gives the sum of squares.
template <int block_size, int seg_cols, bool do_q8, int n_abl = 0>
static __global__ void __launch_bounds__(block_size, 1) dsv4_hc_post_norm_f32(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        const float * __restrict__ w, float * __restrict__ dst, float * __restrict__ y, void * __restrict__ q8,
        const int n_embd, const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sd1, const int64_t sd2, const int64_t sy1, const int64_t sy2, const int64_t q8_row_blocks,
        const float gate_scale_in, const float gate_scale_out, const float eps, const float * __restrict__ abl) {
    constexpr int npt = seg_cols / block_size;
    const int seg0 = blockIdx.x * seg_cols;
    const int is   = blockIdx.y;
    const int it   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    ggml_cuda_pdl_lc();
    float wv[npt];
#pragma unroll
    for (int k = 0; k < npt; ++k) {
        wv[k] = w[is * n_embd + seg0 + k * block_size + tid];
    }

    ggml_cuda_pdl_sync();

    x        += it * sx1;
    residual += is * sr1 + it * sr2;
    dst      += is * sd1 + it * sd2;
    y        += is * sy1 + it * sy2;

    const float p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * post[is * sp0 + it * sp1]))));

    float ad[n_abl > 0 ? n_abl : 1]; // abl^T x
    // x of column col, with the projection removed
    const auto xa = [&](const int col) {
        float v = x[col];
        if constexpr (n_abl > 0) {
            float o = 0.0f;
#pragma unroll
            for (int k = 0; k < n_abl; ++k) {
                o += abl[k * n_embd + col] * ad[k];
            }
            v -= o;
        }
        return v;
    };

    float ss = 0.0f;
    if constexpr (n_abl > 0) {
        // one pass over the row for the dot products d = abl^T x and the sum of squares: with y = x p + residual the
        // output is v = y - p abl d, so sum v^2 = sum y^2 - 2 p sum_k d_k (a_k . y) + p^2 sum_kl d_k d_l (a_k . a_l)
        constexpr int n_g   = n_abl * (n_abl + 1) / 2;
        constexpr int n_acc = 1 + 2 * n_abl + n_g; // y.y, a_k.x, a_k.y, a_k.a_l (l <= k)
        float acc[n_acc];
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = 0.0f;
        }
        for (int col = tid; col < n_embd; col += block_size) {
            const float xv = x[col];
            float yv = xv * p;
            yv += residual[col];
            acc[0] += yv * yv;
            float a[n_abl];
            int   g = 1 + 2 * n_abl;
#pragma unroll
            for (int k = 0; k < n_abl; ++k) {
                a[k] = abl[k * n_embd + col];
                acc[1 + k]         += a[k] * xv;
                acc[1 + n_abl + k] += a[k] * yv;
#pragma unroll
                for (int l = 0; l <= k; ++l) {
                    acc[g++] += a[k] * a[l];
                }
            }
        }

        __shared__ float s_acc[n_acc][block_size / WARP_SIZE];
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = warp_reduce_sum(acc[i]);
            if (lane == 0) {
                s_acc[i][warp] = acc[i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = warp_reduce_sum(lane < block_size / WARP_SIZE ? s_acc[i][lane] : 0.0f);
        }

        float cross = 0.0f;
        float quad  = 0.0f;
        int   g     = 1 + 2 * n_abl;
#pragma unroll
        for (int k = 0; k < n_abl; ++k) {
            ad[k]  = acc[1 + k];
            cross += ad[k] * acc[1 + n_abl + k];
#pragma unroll
            for (int l = 0; l <= k; ++l) {
                quad += (l == k ? 1.0f : 2.0f) * acc[1 + k] * acc[1 + l] * acc[g++];
            }
        }
        ss = fmaxf(acc[0] - 2.0f * p * cross + p * p * quad, 0.0f);
    } else {
        for (int col = tid; col < n_embd; col += block_size) {
            float v = xa(col) * p;
            v += residual[col];
            ss += v * v;
        }

        __shared__ float s_red[block_size / WARP_SIZE];
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            s_red[warp] = ss;
        }
        __syncthreads();
        ss = lane < block_size / WARP_SIZE ? s_red[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
    }

    const float scale = rsqrtf(ss / n_embd + eps);

#pragma unroll
    for (int k = 0; k < npt; ++k) {
        const int col = seg0 + k * block_size + tid;
        float v = xa(col) * p;
        v += residual[col];
        dst[col] = v;
        const float yv = scale * v * wv[k];
        y[col] = yv;
        if constexpr (do_q8) {
            ggml_cuda_q8_1_store_warp(yv, (block_q8_1 *) q8 + it * q8_row_blocks + (is * n_embd + col) / QK8_1, lane);
        }
    }
}

// dsv4_hc_post_norm_f32 for n_embd = nct * block_size with every load of the row in registers: each thread loads its nct
// columns of x, of the residual row and of the ablation directions at once (one memory round trip; the column loop of
// dsv4_hc_post_norm_f32 waited for its loads 2 to 4 times over and read the segment again for the writes). Each thread
// sums its columns in the order of that loop with the same expressions, and the block reduction is the same, so every
// output is bit for bit that of dsv4_hc_post_norm_f32. GGML_CUDA_HC_POST_REG=0 turns it off.
template <int block_size, int seg_cols, bool do_q8, int nct, int n_abl>
static __global__ void __launch_bounds__(block_size, 1) dsv4_hc_post_norm_reg_f32(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        const float * __restrict__ w, float * __restrict__ dst, float * __restrict__ y, void * __restrict__ q8,
        const int n_embd, const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sd1, const int64_t sd2, const int64_t sy1, const int64_t sy2, const int64_t q8_row_blocks,
        const float gate_scale_in, const float gate_scale_out, const float eps, const float * __restrict__ abl) {
    constexpr int npt = seg_cols / block_size;
    constexpr int na  = n_abl > 0 ? n_abl : 1;
    static_assert(nct % npt == 0, "whole segments");
    const int seg  = blockIdx.x;
    const int is   = blockIdx.y;
    const int it   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    ggml_cuda_pdl_lc();
    float wv[npt];
#pragma unroll
    for (int k = 0; k < npt; ++k) {
        wv[k] = w[is * n_embd + seg * seg_cols + k * block_size + tid];
    }
    float ar[na][nct]; // the ablation directions are weights too
    if constexpr (n_abl > 0) {
#pragma unroll
        for (int k = 0; k < nct; ++k) {
#pragma unroll
            for (int j = 0; j < n_abl; ++j) {
                ar[j][k] = abl[j * n_embd + k * block_size + tid];
            }
        }
    }

    ggml_cuda_pdl_sync();

    x        += it * sx1;
    residual += is * sr1 + it * sr2;
    dst      += is * sd1 + it * sd2;
    y        += is * sy1 + it * sy2;

    float xr[nct];
    float rr[nct];
#pragma unroll
    for (int k = 0; k < nct; ++k) {
        xr[k] = x[k * block_size + tid];
        rr[k] = residual[k * block_size + tid];
    }
    const float p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * post[is * sp0 + it * sp1]))));

    float ss = 0.0f;
    float ad[na];
    if constexpr (n_abl > 0) {
        // as dsv4_hc_post_norm_f32: y.y, a_k.x, a_k.y, a_k.a_l (l <= k) in one pass
        constexpr int n_g   = n_abl * (n_abl + 1) / 2;
        constexpr int n_acc = 1 + 2 * n_abl + n_g;
        float acc[n_acc];
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < nct; ++c) {
            const float xv = xr[c];
            float yv = xv * p;
            yv += rr[c];
            acc[0] += yv * yv;
            int g = 1 + 2 * n_abl;
#pragma unroll
            for (int k = 0; k < n_abl; ++k) {
                acc[1 + k]         += ar[k][c] * xv;
                acc[1 + n_abl + k] += ar[k][c] * yv;
#pragma unroll
                for (int l = 0; l <= k; ++l) {
                    acc[g++] += ar[k][c] * ar[l][c];
                }
            }
        }

        __shared__ float s_acc[n_acc][block_size / WARP_SIZE];
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = warp_reduce_sum(acc[i]);
            if (lane == 0) {
                s_acc[i][warp] = acc[i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < n_acc; ++i) {
            acc[i] = warp_reduce_sum(lane < block_size / WARP_SIZE ? s_acc[i][lane] : 0.0f);
        }

        float cross = 0.0f;
        float quad  = 0.0f;
        int   g     = 1 + 2 * n_abl;
#pragma unroll
        for (int k = 0; k < n_abl; ++k) {
            ad[k]  = acc[1 + k];
            cross += ad[k] * acc[1 + n_abl + k];
#pragma unroll
            for (int l = 0; l <= k; ++l) {
                quad += (l == k ? 1.0f : 2.0f) * acc[1 + k] * acc[1 + l] * acc[g++];
            }
        }
        ss = fmaxf(acc[0] - 2.0f * p * cross + p * p * quad, 0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < nct; ++c) {
            float v = xr[c] * p;
            v += rr[c];
            ss += v * v;
        }

        __shared__ float s_red[block_size / WARP_SIZE];
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            s_red[warp] = ss;
        }
        __syncthreads();
        ss = lane < block_size / WARP_SIZE ? s_red[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
    }

    const float scale = rsqrtf(ss / n_embd + eps);

    // the columns of segment seg: k / npt == seg (uniform over the block, compile-time register indices)
#pragma unroll
    for (int k = 0; k < nct; ++k) {
        if (k / npt != seg) {
            continue;
        }
        const int col = k * block_size + tid;
        float xa = xr[k];
        if constexpr (n_abl > 0) {
            float o = 0.0f;
#pragma unroll
            for (int j = 0; j < n_abl; ++j) {
                o += ar[j][k] * ad[j];
            }
            xa -= o;
        }
        float v = xa * p;
        v += rr[k];
        dst[col] = v;
        const float yv = scale * v * wv[k % npt];
        y[col] = yv;
        if constexpr (do_q8) {
            ggml_cuda_q8_1_store_warp(yv, (block_q8_1 *) q8 + it * q8_row_blocks + (is * n_embd + col) / QK8_1, lane);
        }
    }
}

/* PF250_HC_POST_NORM_FUSE */
static bool ggml_cuda_hc_post_norm_pf_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_HC_POST_NORM_FUSE");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

// 1-CTA-per-(stream,token) float4 fused DSV4_HC_POST + RMS_NORM * w for prefill (n_embd == 2048).
// Loads x, residual, w once each in registers (8 floats/thread), reduces sum-of-squares once,
// and writes both dst and y in one pass (cuts DRAM traffic 4.25 -> 3.25 x 67.1 MB/call @ ub=2048).
template <int BLOCK_SIZE, int N_EMB>
__launch_bounds__(BLOCK_SIZE, 4)
static __global__ void dsv4_hc_post_norm_pf_f32(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
        const float * __restrict__ w, float * __restrict__ dst, float * __restrict__ y,
        const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sd1, const int64_t sd2, const int64_t sy1, const int64_t sy2,
        const float gate_scale_in, const float gate_scale_out, const float eps) {
    constexpr int VEC_N  = N_EMB / 4;
    constexpr int V_ITR  = VEC_N / BLOCK_SIZE; // 512 / 256 = 2 float4s/thread
    static_assert(N_EMB % (4 * BLOCK_SIZE) == 0, "N_EMB must divide 4*BLOCK_SIZE");

    const int is   = blockIdx.x;
    const int it   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;

    const float4 * x4 = (const float4 *) (x        + it * sx1);
    const float4 * r4 = (const float4 *) (residual + is * sr1 + it * sr2);
    const float4 * w4 = (const float4 *) (w        + is * N_EMB);
    float4       * d4 = (float4       *) (dst      + is * sd1 + it * sd2);
    float4       * y4 = (float4       *) (y        + is * sy1 + it * sy2);

    const float p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * post[is * sp0 + it * sp1]))));

    float4 vr[V_ITR];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < V_ITR; ++k) {
        const int idx = k * BLOCK_SIZE + tid;
        const float4 xv = __ldg(x4 + idx);
        const float4 rv = __ldg(r4 + idx);
        float4 v;
        v.x = xv.x * p; v.x += rv.x;
        v.y = xv.y * p; v.y += rv.y;
        v.z = xv.z * p; v.z += rv.z;
        v.w = xv.w * p; v.w += rv.w;
        vr[k] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_red[BLOCK_SIZE / WARP_SIZE];
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        s_red[warp] = ss;
    }
    __syncthreads();
    ss = lane < (BLOCK_SIZE / WARP_SIZE) ? s_red[lane] : 0.0f;
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / (float) N_EMB + eps);

#pragma unroll
    for (int k = 0; k < V_ITR; ++k) {
        const int idx = k * BLOCK_SIZE + tid;
        const float4 wv = __ldg(w4 + idx);
        const float4 v  = vr[k];
        d4[idx] = v;
        y4[idx] = make_float4(scale * v.x * wv.x, scale * v.y * wv.y, scale * v.z * wv.z, scale * v.w * wv.w);
    }
}

bool ggml_cuda_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, const float * x, const float * residual,
        const float * post, const float * w, float * dst, float * y, void * q8, const int64_t n_embd, const int64_t hc,
        const int64_t n_tokens, const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0,
        const int64_t sp1, const int64_t sd1, const int64_t sd2, const int64_t sy1, const int64_t sy2,
        const int64_t q8_row_blocks, const float gate_in, const float gate_out, const float eps,
        const float * abl, const int64_t n_abl) {
    constexpr int block_size = 256;
    constexpr int seg_cols   = 512;
    if (n_tokens > 8) {
        if (ggml_cuda_hc_post_norm_pf_enabled() &&
                n_embd == 2048 && hc >= 1 && hc <= 65535 && n_tokens <= 65535 &&
                q8 == nullptr && abl == nullptr && n_abl == 0 &&
                ((uintptr_t(x) | uintptr_t(residual) | uintptr_t(w) | uintptr_t(dst) | uintptr_t(y)) % 16) == 0 &&
                ((sx1 | sr1 | sr2 | sd1 | sd2 | sy1 | sy2) % 4) == 0) {
            const dim3 grid_pf((unsigned) hc, (unsigned) n_tokens, 1);
            dsv4_hc_post_norm_pf_f32<256, 2048><<<grid_pf, 256, 0, ctx.stream()>>>(
                x, residual, post, w, dst, y,
                sx1, sr1, sr2, sp0, sp1, sd1, sd2, sy1, sy2, gate_in, gate_out, eps);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        return false;
    }
    if (n_embd % seg_cols != 0 || n_embd > 8192 || hc < 1 || hc > 65535 || n_tokens < 1 ||
        (q8 && (hc * n_embd) % QK8_1 != 0) || (abl ? n_abl < 1 || n_abl > 2 : n_abl != 0)) {
        return false;
    }
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(n_embd / seg_cols, hc, n_tokens), dim3(block_size), 0, ctx.stream());
    static const bool reg_on = [] {
        const char * env = getenv("GGML_CUDA_HC_POST_REG");
        return !(env && atoi(env) == 0);
    }();
    if (reg_on && (n_embd == 4 * block_size || n_embd == 8 * block_size || n_embd == 16 * block_size)) {
        const auto launch_reg = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, lp, x, residual, post, w, dst, y, q8, (int) n_embd, sx1, sr1, sr2, sp0, sp1,
                sd1, sd2, sy1, sy2, q8_row_blocks, gate_in, gate_out, eps, abl);
        };
        const auto by_abl = [&](auto nct) {
            constexpr int c = decltype(nct)::value;
            switch (n_abl) {
                case 0: q8 ? launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, true,  c, 0>)
                           : launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, false, c, 0>); break;
                case 1: q8 ? launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, true,  c, 1>)
                           : launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, false, c, 1>); break;
                case 2: q8 ? launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, true,  c, 2>)
                           : launch_reg(dsv4_hc_post_norm_reg_f32<block_size, seg_cols, false, c, 2>); break;
            }
        };
        switch (n_embd / block_size) {
            case 4:  by_abl(std::integral_constant<int, 4>{});  break;
            case 8:  by_abl(std::integral_constant<int, 8>{});  break;
            case 16: by_abl(std::integral_constant<int, 16>{}); break;
        }
        return true;
    }
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, lp, x, residual, post, w, dst, y, q8, (int) n_embd, sx1, sr1, sr2, sp0, sp1,
            sd1, sd2, sy1, sy2, q8_row_blocks, gate_in, gate_out, eps, abl);
    };
    switch (n_abl) {
        case 0: q8 ? launch(dsv4_hc_post_norm_f32<block_size, seg_cols, true>)    : launch(dsv4_hc_post_norm_f32<block_size, seg_cols, false>);    break;
        case 1: q8 ? launch(dsv4_hc_post_norm_f32<block_size, seg_cols, true, 1>) : launch(dsv4_hc_post_norm_f32<block_size, seg_cols, false, 1>); break;
        case 2: q8 ? launch(dsv4_hc_post_norm_f32<block_size, seg_cols, true, 2>) : launch(dsv4_hc_post_norm_f32<block_size, seg_cols, false, 2>); break;
    }
    return true;
}
