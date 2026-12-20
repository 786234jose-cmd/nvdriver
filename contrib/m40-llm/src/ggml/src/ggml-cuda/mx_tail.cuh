#pragma once
// End of a qwen4 expert layer (gate product, gated sum, hc_post, norm) in one launch instead of 3.
// GGML_CUDA_MOE_TAIL=0 turns it off, GGML_CUDA_MOE_TAIL_LOG=1 prints the first matches and refusals (line in mx_tail_match.cuh).
#include "mx_small.cuh"
#include "mx_tail_match.cuh"

static bool mx_tail_on() {
    static const bool on = !getenv("GGML_CUDA_MOE_TAIL") || atoi(getenv("GGML_CUDA_MOE_TAIL")) != 0;
    return on;
}

// returns the number of nodes to skip after node i, 0 if the pattern does not match exactly
static int ggml_cuda_try_moe_tail(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    static const bool log = getenv("GGML_CUDA_MOE_TAIL_LOG") != nullptr;
    if (!mx_tail_on() || cg->nodes[i]->op != GGML_OP_MUL_MAT || !ctx->stream_context().concurrent_events.empty()) { return 0; }
    mx_tail_match m;
    if (!mx_tail_match_at(cg, i, m)) {
        static int told = 0;
        if (log && m.refused && told++ < 40) { fprintf(stderr, "MOETAIL refused, line %d, node %d %s\n", m.refused, i, cg->nodes[i]->name); }
        return 0;
    }
    constexpr int seg = 2048;
    mxs::k_moe_tail<seg><<<dim3(2048/seg, 4, m.T), 256, 0, ctx->stream()>>>((const float *) m.gw->data, (const float *) m.in->data, m.in->nb[1]/4,
        (const float *) m.moe->data, (const float *) m.shared->data, (const float *) m.residual->data, m.residual->nb[1]/4, m.residual->nb[2]/4,
        (const float *) m.inject->data, m.inject->nb[0]/4, m.inject->nb[1]/4, (const float *) m.w->data,
        (float *) m.post->data, m.post->nb[1]/4, m.post->nb[2]/4, (float *) m.out->data, m.out->nb[1]/4, m.out->nb[2]/4,
        ggml_get_op_params_f32(m.scale, 0), ggml_get_op_params_f32(m.rms, 0), 2048);
    CUDA_CHECK(cudaGetLastError());
    static int told = 0;
    if (log && told++ < 4) { fprintf(stderr, "MOETAIL fused %d nodes at %d, tokens %d\n", m.end - i + 1, i, m.T); }
    return m.end - i;
}

// graph_optimize: the allocator must not give the memory of an input to one of the two results (up to 8 tokens, so this costs
// little memory and changes nothing for prompt batches)
static void mx_tail_deps(ggml_cgraph * cg, ggml_backend_graph_optimize_params * params) {
    if (!mx_tail_on()) { return; }
    for (int i = 0; i < cg->n_nodes; ++i) {
        mx_tail_match m;
        if (!mx_tail_match_shape(cg, i, m)) { continue; }
        for (const ggml_tensor * a : {m.in, m.moe, m.shared, m.residual, m.inject}) { params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(a), m.out); }
        i = m.end;
    }
}
