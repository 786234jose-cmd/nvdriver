#pragma once
// Delta-net layer after the state update: norm, gate and the q8_1 rows for ssm_out in one launch instead of 3.
// GGML_CUDA_GDN_POST=0 turns it off, GGML_CUDA_GDN_POST_LOG=1 prints the first matches and refusals (line in gdn_post_match.cuh).
// The matmul finds its rows through ggml_cuda_ready_q8 (mmvq.cu). The float result is written as well, so a matmul kernel that
// reads floats (another GGML_CUDA_RP mode) stays correct.
#include "gdn_post_kernel.cuh"
#include "gdn_post_match.cuh"

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);

// returns the number of nodes to skip after node i, 0 if the pattern does not match exactly
static int ggml_cuda_try_gdn_post(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    static const bool on   = !getenv("GGML_CUDA_GDN_POST") || atoi(getenv("GGML_CUDA_GDN_POST")) != 0;
    static const bool noq8 = getenv("GGML_CUDA_GDN_NOQ8") && atoi(getenv("GGML_CUDA_GDN_NOQ8")) != 0;
    static const bool log  = getenv("GGML_CUDA_GDN_POST_LOG") != nullptr;
    if (!on || cg->nodes[i]->op != GGML_OP_RMS_NORM || !ctx->stream_context().concurrent_events.empty()) { return 0; }
    gdn_post_match m;
    if (!gdn_post_match_at(cg, i, m)) {
        static int told = 0;
        if (log && m.refused && told++ < 40) { fprintf(stderr, "GDNPOST refused, line %d, node %d %s\n", m.refused, i, cg->nodes[i]->name); }
        return 0;
    }
    const ggml_tensor * mm = cg->nodes[m.end];
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    // Only skip q8_1 when ggml_cuda_mul_mat -> ggml_cuda_mul_mat_vec_q -> ggml_cuda_rp_mul_mat
    // is guaranteed to consume FP32 m.src1 directly and return before reading ggml_cuda_ready_q8.
    const bool skip_q8 = noq8 &&
        ctx->device == ggml_cuda_get_device() &&
        !ggml_cuda_should_use_mmq_few(mm->src[0], m.src1, nullptr, mm, cc) &&
        ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, m.src1->ne[1]) &&
        ggml_cuda_rp_will_handle_q8_4k(mm->src[0], m.src1, mm);
    const int rows = m.H*m.T, per_block = 4;
    ggml_cuda_pool_alloc<block_q8_1> q8;
    if (skip_q8) {
        k_gdn_post<false><<<(rows + per_block - 1)/per_block, dim3(32, per_block), 0, ctx->stream()>>>((const float *) m.x->data, (const float *) m.w->data,
            (const float *) m.z->data, m.z->nb[1]/4, m.z->nb[2]/4, (float *) m.out->data, nullptr, m.H, rows, 128, ggml_get_op_params_f32(m.rms, 0));
    } else {
        q8.alloc(ctx->pool(), (size_t) rows*128/QK8_1);
        k_gdn_post<true><<<(rows + per_block - 1)/per_block, dim3(32, per_block), 0, ctx->stream()>>>((const float *) m.x->data, (const float *) m.w->data,
            (const float *) m.z->data, m.z->nb[1]/4, m.z->nb[2]/4, (float *) m.out->data, q8.get(), m.H, rows, 128, ggml_get_op_params_f32(m.rms, 0));
    }
    CUDA_CHECK(cudaGetLastError());

    if (!skip_q8) { ggml_cuda_ready_q8 = { m.src1, q8.get() }; }
    const bool ok = ggml_cuda_compute_forward(*ctx, cg->nodes[m.end]);
    if (!skip_q8) { ggml_cuda_ready_q8 = { nullptr, nullptr }; }
    GGML_ASSERT(ok);
    static int told = 0;
    if (log && told++ < 4) { fprintf(stderr, "GDNPOST fused %d nodes at %d, tokens %d, noq8 %d\n", m.end - i + 1, i, m.T, (int) skip_q8); }
    return m.end - i;
}
