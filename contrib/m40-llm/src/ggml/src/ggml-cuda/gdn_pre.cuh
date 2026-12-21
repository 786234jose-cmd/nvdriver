#pragma once
// Delta-net layer: one launch instead of 12 between the qkv matmul and the state update. GGML_CUDA_GDN_PRE=0 turns it off,
// GGML_CUDA_GDN_PRE_LOG=1 prints the first matches and the first refusals (with the line of the failed test in gdn_pre_match.cuh).
#include "gdn_pre_kernel.cuh"
#include "gdn_pre_match.cuh"

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);

// returns the number of nodes to skip after node i, 0 if the pattern does not match exactly
static int ggml_cuda_try_gdn_pre(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    static const bool on   = !getenv("GGML_CUDA_GDN_PRE") || atoi(getenv("GGML_CUDA_GDN_PRE")) != 0;
    static const bool fast = getenv("GGML_CUDA_GDN_PRE_FAST") && atoi(getenv("GGML_CUDA_GDN_PRE_FAST")) != 0;
    static const bool log  = getenv("GGML_CUDA_GDN_PRE_LOG") != nullptr;
    if (!on || cg->nodes[i]->op != GGML_OP_GET_ROWS || !ctx->stream_context().concurrent_events.empty()) { return 0; }
    gdn_pre_match m;
    if (!gdn_pre_match_at(cg, i, m)) {
        static int told = 0;
        if (log && m.refused && told++ < 40) { fprintf(stderr, "GDNPRE refused, line %d, node %d %s\n", m.refused, i, cg->nodes[i]->name); }
        return 0;
    }
    for (int j = 0; j < m.n_mm; ++j) { GGML_ASSERT(ggml_cuda_compute_forward(*ctx, cg->nodes[m.mm[j]])); }

    gdn_pre_args p = {};
    p.hist = (const float *) m.win->src[0]->data; p.rep = (const int32_t *) m.win->src[1]->data;
    p.x    = (const float *) m.x->data; p.w = (const float *) m.w->data; p.hd = (float *) m.hd->data;
    p.ck   = (const float *) m.gk->src[0]->data;  p.idk  = (const int32_t *) m.gk->src[1]->data;  p.ck1  = m.gk->src[0]->nb[1]/4;
    p.cv   = (const float *) m.gv->src[0]->data;  p.idv  = (const int32_t *) m.gv->src[1]->data;  p.cv1  = m.gv->src[0]->nb[1]/4;
    p.cgb  = (const float *) m.ggb->src[0]->data; p.idgb = (const int32_t *) m.ggb->src[1]->data; p.cgb1 = m.ggb->src[0]->nb[1]/4;
    p.pk   = (float *) m.gk->data; p.pv = (float *) m.gv->data; p.pgb = (float *) m.ggb->data;
    p.q    = (float *) m.q->data;  p.k  = (float *) m.k->data;  p.v   = (float *) m.v->data;
    p.alpha = (const float *) m.alpha->data; p.beta = (const float *) m.beta->data; p.dt = (const float *) m.dt->data; p.a = (const float *) m.a->data;
    p.g    = (float *) m.g->data;  p.b  = (float *) m.b->data;
    p.x_t  = m.x->nb[1]/4; p.al_t = m.alpha->nb[1]/4; p.be_h = m.beta->nb[1]/4; p.be_t = m.beta->nb[2]/4;
    p.C = m.C; p.Hk = m.Hk; p.Hv = m.Hv; p.n_pend = m.n_pend; p.n_dst = m.n_dst; p.ncols = 128;
    p.eps = ggml_get_op_params_f32(m.rq, 0); p.scale = ggml_get_op_params_f32(m.q, 0);
    gdn_pre_launch(p, m.T, ctx->stream(), fast);
    CUDA_CHECK(cudaGetLastError());
    static int told = 0;
    if (log && told++ < 4) { fprintf(stderr, "GDNPRE fused %d nodes at %d, tokens %d, pending %d, stored columns %d, matmuls %d\n", m.end - i + 1, i, m.T, m.n_pend, m.n_dst, m.n_mm); }
    return m.end - i;
}
