#pragma once
// Matcher for the end of a qwen4 expert layer, host code only (no CUDA), see mx_tail.cuh. The span is
//   MUL_MAT(gate weight [2048, 1], in)  SIGMOID  MUL(shared, .)  ADD(moe, .)  SIGMOID(inject)  SCALE  DSV4_HC_POST  RMS_NORM  MUL(weight)
// with only views and reshapes in between. Anything else refuses and the nodes run as before.
struct mx_tail_match {
    int end = 0; // last node of the span
    int T = 0;
    const ggml_tensor * gw = nullptr, * in = nullptr, * moe = nullptr, * shared = nullptr, * residual = nullptr, * inject = nullptr, * w = nullptr;
    const ggml_tensor * scale = nullptr, * rms = nullptr;
    ggml_tensor * post = nullptr, * out = nullptr;
    int refused = 0; // source line of the test that refused
};

#define MXT_REQ(cond) do { if (!(cond)) { m.refused = __LINE__; return false; } } while (0)

// topology and shapes, without addresses: also used in graph_optimize, before the memory is planned
static bool mx_tail_match_shape(ggml_cgraph * cg, const int i, mx_tail_match & m) {
    const ggml_tensor * mm = cg->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_F32 || mm->src[0]->ne[0] != 2048 || mm->src[0]->ne[1] != 1) { return false; }
    int idx[8], n = 0;
    for (int j = i + 1; j < cg->n_nodes && j < i + 24 && n < 8; ++j) { if (!ggml_cuda_is_view_or_noop(cg->nodes[j])) { idx[n++] = j; } }
    MXT_REQ(n == 8);
    ggml_tensor * t[8];
    for (int j = 0; j < 8; ++j) { t[j] = cg->nodes[idx[j]]; }
    const ggml_tensor * sig = t[0], * mul = t[1], * add = t[2], * isig = t[3], * scale = t[4], * post = t[5], * rms = t[6], * out = t[7];
    const auto sigmoid = [](const ggml_tensor * a) { return a->op == GGML_OP_UNARY && ggml_get_unary_op(a) == GGML_UNARY_OP_SIGMOID; };

    MXT_REQ(sigmoid(sig) && sig->src[0] == mm);
    MXT_REQ(mul->op == GGML_OP_MUL && mul->src[1] == sig);
    MXT_REQ(add->op == GGML_OP_ADD && add->src[1] == mul && add->src[0] != mul);
    MXT_REQ(sigmoid(isig) && scale->op == GGML_OP_SCALE && scale->src[0] == isig && ggml_get_op_params_f32(scale, 1) == 0.0f);
    MXT_REQ(post->op == GGML_OP_DSV4_HC_POST && post->src[0] == add && post->src[2] == scale && post->src[3] == nullptr);
    MXT_REQ(rms->op == GGML_OP_RMS_NORM && rms->src[0] == post && out->op == GGML_OP_MUL && out->src[0] == rms);

    // every skipped result has one reader, the next node of the chain
    MXT_REQ(ggml_node_get_use_count(cg, i) == 1 && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT));
    for (int j = 0; j < 7; ++j) { // all but the stream result (5) and the normed result (7)
        if (j != 5) { MXT_REQ(ggml_node_get_use_count(cg, idx[j]) == 1 && !(t[j]->flags & GGML_TENSOR_FLAG_OUTPUT)); }
    }
    MXT_REQ(mm->flags & GGML_TENSOR_FLAG_COMPUTE);
    for (int j = 0; j < 8; ++j) { MXT_REQ(t[j]->flags & GGML_TENSOR_FLAG_COMPUTE); }

    const ggml_tensor * gw = mm->src[0], * in = mm->src[1], * moe = add->src[0], * shared = mul->src[0], * residual = post->src[1], * inject = isig->src[0], * w = out->src[1];
    const int64_t N = 2048, T = post->ne[2];
    const auto f32 = [](const ggml_tensor * a, const int64_t n0, const int64_t n1, const int64_t n2) {
        return a->type == GGML_TYPE_F32 && a->nb[0] == 4 && a->ne[0] == n0 && a->ne[1] == n1 && a->ne[2] == n2 && a->ne[3] == 1 && a->nb[1] % 4 == 0 && a->nb[2] % 4 == 0;
    };
    MXT_REQ(T >= 1 && T <= 8);
    MXT_REQ(f32(gw, N, 1, 1) && f32(in, N, T, 1) && in->nb[1] % 8 == 0 && f32(mm, 1, T, 1) && f32(sig, 1, T, 1));
    MXT_REQ(f32(moe, N, T, 1) && f32(shared, N, T, 1) && f32(mul, N, T, 1) && f32(add, N, T, 1) && ggml_is_contiguous(moe) && ggml_is_contiguous(shared));
    MXT_REQ(f32(residual, N, 4, T) && f32(post, N, 4, T) && f32(rms, N, 4, T) && f32(out, N, 4, T) && f32(inject, 4, T, 1) && f32(scale, 4, T, 1));
    MXT_REQ(f32(w, N, 4, 1) && ggml_is_contiguous(w));

    m.end = idx[7]; m.T = (int) T; m.gw = gw; m.in = in; m.moe = moe; m.shared = shared; m.residual = residual; m.inject = inject; m.w = w;
    m.scale = scale; m.rms = rms; m.post = t[5]; m.out = t[7];
    return true;
}

static bool mx_tail_match_at(ggml_cgraph * cg, const int i, mx_tail_match & m) {
    if (!mx_tail_match_shape(cg, i, m)) { return false; }
    const auto hit = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * p0 = (const char *) a->data, * p1 = (const char *) b->data;
        return p0 < p1 + ggml_nbytes(b) && p1 < p0 + ggml_nbytes(a);
    };
    // blocks read whole rows while others write: no output may touch an input (mx_tail_deps keeps the inputs alive)
    MXT_REQ(((uintptr_t) m.gw->data) % 8 == 0 && ((uintptr_t) m.in->data) % 8 == 0 && !hit(m.post, m.out));
    for (const ggml_tensor * a : {m.gw, m.in, m.moe, m.shared, m.residual, m.inject, m.w}) { MXT_REQ(a->data && !hit(m.post, a) && !hit(m.out, a)); }
    return true;
}
#undef MXT_REQ
