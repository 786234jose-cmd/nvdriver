#pragma once
// Matcher of the delta-net output fusion, host code only (no CUDA), see gdn_post.cuh. The span is
//   RMS_NORM  MUL(weight)  SIGMOID(z)  MUL  MUL_MAT(ssm_out, Q8_0)      (views and reshapes in between)
// with the norm reading the output of a GATED_DELTA_NET. Anything else refuses and the nodes run one by one as before.
struct gdn_post_match {
    int end = 0; // node of the matmul, the last of the span
    int T = 0, H = 0;
    const ggml_tensor * rms = nullptr, * x = nullptr, * w = nullptr, * z = nullptr, * out = nullptr, * src1 = nullptr;
    int refused = 0; // source line of the test that refused
};

#define GDN_REQ(cond) do { if (!(cond)) { m.refused = __LINE__; return false; } } while (0)

static bool gdn_post_match_at(const ggml_cgraph * cg, const int i, gdn_post_match & m) {
    const ggml_tensor * rms = cg->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM) { return false; }
    const ggml_tensor * x = rms->src[0];
    if (x->op != GGML_OP_VIEW || x->view_src == nullptr || x->view_src->op != GGML_OP_GATED_DELTA_NET) { return false; }

    // the next four nodes that compute something
    int idx[4], n = 0;
    for (int j = i + 1; j < cg->n_nodes && j < i + 24 && n < 4; ++j) { if (!ggml_cuda_is_view_or_noop(cg->nodes[j])) { idx[n++] = j; } }
    GDN_REQ(n == 4);
    const ggml_tensor * mul = cg->nodes[idx[0]], * sig = cg->nodes[idx[1]], * out = cg->nodes[idx[2]], * mm = cg->nodes[idx[3]];
    GDN_REQ(mul->op == GGML_OP_MUL && mul->src[0] == rms);
    GDN_REQ(sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID);
    GDN_REQ(out->op == GGML_OP_MUL && out->src[0] == mul && out->src[1] == sig);
    GDN_REQ(mm->op == GGML_OP_MUL_MAT && mm->src[1]->op == GGML_OP_RESHAPE && mm->src[1]->src[0] == out);
    const ggml_tensor * w = mul->src[1], * z = sig->src[0], * src1 = mm->src[1], * src0 = mm->src[0];

    for (const ggml_tensor * t : {rms, mul, sig, out, mm}) { GDN_REQ(t->flags & GGML_TENSOR_FLAG_COMPUTE); }
    for (const ggml_tensor * t : {rms, mul, sig}) { GDN_REQ(!(t->flags & GGML_TENSOR_FLAG_OUTPUT)); }
    // the two intermediates and the sigmoid have one reader; the gated result itself is still written
    GDN_REQ(ggml_node_get_use_count(cg, i) == 1 && ggml_node_get_use_count(cg, idx[0]) == 1 && ggml_node_get_use_count(cg, idx[1]) == 1);

    const int64_t H = x->ne[1], T = x->ne[2];
    const auto f32  = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == 4 && t->data != nullptr; };
    const auto al16 = [](const ggml_tensor * t) { return ((uintptr_t) t->data) % 16 == 0; };
    GDN_REQ(T >= 1 && T <= 8 && H >= 1 && x->ne[0] == 128 && x->ne[3] == 1 && H*128 % 256 == 0);
    GDN_REQ(f32(x) && al16(x) && ggml_is_contiguous(x) && f32(rms) && f32(mul) && f32(sig) && f32(out) && al16(out) && ggml_is_contiguous(out));
    GDN_REQ(ggml_are_same_shape(rms, x) && ggml_are_same_shape(mul, x) && ggml_are_same_shape(sig, x) && ggml_are_same_shape(out, x));
    GDN_REQ(f32(w) && al16(w) && w->ne[0] == 128 && ggml_nelements(w) == 128);
    GDN_REQ(f32(z) && al16(z) && ggml_are_same_shape(z, x) && z->nb[1] % 16 == 0 && z->nb[2] % 16 == 0);
    GDN_REQ(f32(src1) && src1->data == out->data && src1->ne[0] == 128*H && src1->ne[1] == T && src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1));
    GDN_REQ(src0->type == GGML_TYPE_Q8_0 && src0->ne[2] == 1 && src0->ne[3] == 1);

    // the result may take the memory of x (same element, every lane of a row reads before one writes), of nothing else
    const auto hit = [](const ggml_tensor * s, const ggml_tensor * t) {
        const char * p0 = (const char *) s->data, * p1 = (const char *) t->data;
        return p0 < p1 + ggml_nbytes(t) && p1 < p0 + ggml_nbytes(s);
    };
    GDN_REQ(!hit(out, x) || out->data == x->data);
    GDN_REQ(!hit(out, w) && !hit(out, z) && !hit(out, src0));

    m.end = idx[3]; m.T = (int) T; m.H = (int) H; m.rms = rms; m.x = x; m.w = w; m.z = z; m.out = out; m.src1 = src1;
    return true;
}
#undef GDN_REQ
