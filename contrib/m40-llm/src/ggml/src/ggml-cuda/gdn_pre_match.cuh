#pragma once
// Matcher of the delta-net input fusion. Host code only (no CUDA), so that it can be tested on real ggml graphs without a GPU.
// The span starts at the GET_ROWS of the conv window and ends at the last node the state update (GATED_DELTA_NET) waits for:
//   GET_ROWS(window) [MUL_MAT qkvz] CONCAT CPY(history) GET_ROWS x3 (pending k, v, gates/betas) CONT SSM_CONV SILU
//   RMS_NORM SCALE (q) RMS_NORM SCALE (k) [MUL_MAT beta_alpha] ADD SOFTPLUS MUL (gate) SIGMOID (beta)
// The two matmuls run first, unchanged, then one kernel does the rest. Any other node in the span, any other shape, stride or
// reader of an intermediate and any unexpected memory overlap refuses, and the nodes then run one by one as before.
struct gdn_pre_match {
    int end = 0;                 // last node of the span
    int n_mm = 0, mm[2] = {0, 0}; // matmuls inside the span, in order
    int T = 0, C = 0, Hk = 0, Hv = 0, n_pend = 0, n_dst = 0;
    const ggml_tensor * win = nullptr, * x = nullptr, * w = nullptr, * hd = nullptr;
    const ggml_tensor * gk = nullptr, * gv = nullptr, * ggb = nullptr;       // pending GET_ROWS
    const ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * rq = nullptr;
    const ggml_tensor * alpha = nullptr, * beta = nullptr, * dt = nullptr, * a = nullptr, * g = nullptr, * b = nullptr;
    int refused = 0;             // source line of the test that refused
};

#define GDN_REQ(cond) do { if (!(cond)) { m.refused = __LINE__; return false; } } while (0)

static bool gdn_pre_match_at(const ggml_cgraph * cg, const int i, gdn_pre_match & m) {
    const ggml_tensor * win = cg->nodes[i];
    if (win->op != GGML_OP_GET_ROWS || win->type != GGML_TYPE_F32) { return false; }
    int gi = -1;
    for (int j = i + 1; j < std::min(cg->n_nodes, i + 128); ++j) { if (cg->nodes[j]->op == GGML_OP_GATED_DELTA_NET) { gi = j; break; } }
    if (gi < 0) { return false; }

    const auto unary = [](const ggml_tensor * t, const ggml_unary_op u) { return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u; };
    const auto is    = [](const ggml_tensor * t, const ggml_op op) { return t && t->op == op; };
    const auto f32   = [](const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32 && t->nb[0] == 4 && t->data != nullptr; };
    const auto al16  = [](const ggml_tensor * t) { return ((uintptr_t) t->data) % 16 == 0 && t->nb[1] % 16 == 0; };

    // walk back from the state update
    const ggml_tensor * gdn = cg->nodes[gi];
    const ggml_tensor * q = gdn->src[0], * k = gdn->src[1], * v = gdn->src[2], * g = gdn->src[3], * b = gdn->src[4];
    GDN_REQ(gdn->src[6] && gdn->src[7] && gdn->src[8] && gdn->src[9]);
    GDN_REQ(is(q, GGML_OP_SCALE) && is(k, GGML_OP_SCALE) && is(v, GGML_OP_VIEW) && is(g, GGML_OP_RESHAPE) && unary(b, GGML_UNARY_OP_SIGMOID));
    const ggml_tensor * rq = q->src[0], * rk = k->src[0];
    GDN_REQ(is(rq, GGML_OP_RMS_NORM) && is(rk, GGML_OP_RMS_NORM));
    const ggml_tensor * qv = rq->src[0], * kv = rk->src[0], * silu = v->src[0];
    GDN_REQ(is(qv, GGML_OP_VIEW) && is(kv, GGML_OP_VIEW) && qv->src[0] == silu && kv->src[0] == silu && unary(silu, GGML_UNARY_OP_SILU));
    const ggml_tensor * conv = silu->src[0];
    GDN_REQ(is(conv, GGML_OP_SSM_CONV));
    const ggml_tensor * cont = conv->src[0], * w = conv->src[1];
    GDN_REQ(is(cont, GGML_OP_CONT) && is(cont->src[0], GGML_OP_TRANSPOSE));
    const ggml_tensor * tr = cont->src[0], * cols = tr->src[0];
    if (cols->src[0] != win) { return false; } // another row copy in front of the same state update
    GDN_REQ(is(cols, GGML_OP_CONCAT) && ggml_get_op_params_i32(cols, 0) == 1);
    const ggml_tensor * x = cols->src[1], * hist = win->src[0], * rep = win->src[1];
    GDN_REQ(is(x, GGML_OP_VIEW) && is(x->src[0], GGML_OP_MUL_MAT) && x->view_offs == 0);
    const ggml_tensor * gate = g->src[0];
    GDN_REQ(is(gate, GGML_OP_MUL) && unary(gate->src[0], GGML_UNARY_OP_SOFTPLUS));
    const ggml_tensor * sp = gate->src[0], * a = gate->src[1], * add = sp->src[0];
    GDN_REQ(is(add, GGML_OP_ADD));
    const ggml_tensor * alpha = add->src[0], * dt = add->src[1], * beta = b->src[0];
    GDN_REQ(is(alpha, GGML_OP_VIEW) && is(beta, GGML_OP_VIEW) && is(alpha->src[0], GGML_OP_MUL_MAT) && beta->src[0] == alpha->src[0]);
    const ggml_tensor * mm_x = x->src[0], * mm_ba = alpha->src[0];
    const ggml_tensor * pend[3];
    for (int j = 0; j < 3; ++j) {
        const ggml_tensor * p = gdn->src[6 + j];
        GDN_REQ(is(p, GGML_OP_RESHAPE) && p->view_src && p->view_offs == 0 && is(p->view_src, GGML_OP_GET_ROWS));
        pend[j] = p->view_src;
    }

    // the store of the history: the one CPY that reads a view of cols
    const ggml_tensor * tail = nullptr, * store = nullptr;
    for (int j = i + 1; j < gi; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if (n->op == GGML_OP_CPY && n->src[0] && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == cols) {
            GDN_REQ(store == nullptr);
            store = n; tail = n->src[0];
        }
    }
    GDN_REQ(store != nullptr && ggml_get_op_params_i32(store, 0) == 0);
    const ggml_tensor * hd = store->src[1];

    // shapes
    const int64_t C = cols->ne[0], T = x->ne[1], Hk = q->ne[1], Hv = v->ne[1], n_pend = gdn->src[6]->ne[2], n_dst = tail->ne[1];
    GDN_REQ(T >= 1 && T <= 8 && n_pend >= 1 && n_pend <= 9 && Hk >= 1 && Hv >= 1 && Hv <= 32 && C == 128*(2*Hk + Hv) && C <= 128*1024);
    GDN_REQ(gdn->type == GGML_TYPE_F32 && v->ne[3] == 1 && q->ne[3] == 1 && q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128);
    GDN_REQ(q->ne[2] == T && k->ne[1] == Hk && k->ne[2] == T && k->ne[3] == 1 && v->ne[2] == T);
    GDN_REQ(f32(win) && win->ne[0] == C && win->ne[1] == 3 && win->ne[2] == 1 && win->ne[3] == 1);
    GDN_REQ(f32(hist) && al16(hist) && hist->ne[0] == C && hist->ne[2] == 1 && hist->ne[3] == 1 && hist->nb[1] == (size_t) C*4);
    GDN_REQ(rep->type == GGML_TYPE_I32 && rep->ne[0] == 3 && rep->nb[0] == 4 && ggml_nelements(rep) == 3 && rep->data);
    GDN_REQ(f32(x) && al16(x) && x->ne[0] == C && x->ne[2] == 1 && x->ne[3] == 1 && mm_x->type == GGML_TYPE_F32);
    GDN_REQ(f32(cols) && cols->ne[1] == 3 + T && cols->ne[2] == 1 && cols->ne[3] == 1 && ggml_is_contiguous(cols));
    GDN_REQ(f32(tail) && tail->ne[0] == C && tail->ne[2] == 1 && tail->ne[3] == 1 && n_dst >= 1 && n_dst <= 3 + T && tail->nb[1] == cols->nb[1] &&
            tail->view_src == cols && tail->view_offs == (size_t) (3 + T - n_dst)*cols->nb[1]);
    GDN_REQ(f32(hd) && al16(hd) && ggml_are_same_shape(hd, tail) && hd->nb[1] == (size_t) C*4);
    GDN_REQ(cont->type == GGML_TYPE_F32 && cont->ne[0] == 3 + T && cont->ne[1] == C && cont->ne[2] == 1 && cont->ne[3] == 1);
    GDN_REQ(f32(w) && al16(w) && w->ne[0] == 4 && w->ne[1] == C && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w));
    GDN_REQ(f32(silu) && silu->ne[0] == C && silu->ne[1] == T && silu->ne[2] == 1 && silu->ne[3] == 1 && ggml_is_contiguous(silu));
    const auto part = [&](const ggml_tensor * t, const int64_t H, const int64_t first) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == 128 && t->ne[1] == H && t->ne[2] == T && t->ne[3] == 1 && t->nb[0] == 4 && t->nb[1] == 512 &&
               t->nb[2] == (size_t) C*4 && t->view_src == silu && t->view_offs == (size_t) first*512;
    };
    GDN_REQ(part(qv, Hk, 0) && part(kv, Hk, Hk) && part(v, Hv, 2*Hk) && al16(v));
    GDN_REQ(f32(q) && f32(k) && ggml_is_contiguous(q) && ggml_is_contiguous(k) && al16(q) && al16(k) && rq->type == GGML_TYPE_F32 && rk->type == GGML_TYPE_F32);
    GDN_REQ(ggml_get_op_params_f32(rq, 0) == ggml_get_op_params_f32(rk, 0) && ggml_get_op_params_f32(q, 0) == ggml_get_op_params_f32(k, 0) &&
            ggml_get_op_params_f32(q, 1) == 0.0f && ggml_get_op_params_f32(k, 1) == 0.0f);
    GDN_REQ(f32(alpha) && alpha->ne[0] == Hv && alpha->ne[1] == T && alpha->ne[2] == 1 && alpha->ne[3] == 1 && alpha->nb[1] % 4 == 0);
    GDN_REQ(f32(beta) && beta->ne[0] == 1 && beta->ne[1] == Hv && beta->ne[2] == T && beta->ne[3] == 1 && beta->nb[1] % 4 == 0 && beta->nb[2] % 4 == 0);
    GDN_REQ(f32(dt) && f32(a) && ggml_nelements(dt) == Hv && ggml_nelements(a) == Hv && ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GDN_REQ(f32(gate) && f32(b) && ggml_is_contiguous(gate) && ggml_is_contiguous(b) && ggml_nelements(gate) == Hv*T && ggml_nelements(b) == Hv*T &&
            g->data == gate->data && g->ne[0] == 1 && g->ne[1] == Hv && g->ne[2] == T);
    const int64_t pend_n[3] = { 128*Hk*n_pend, 128*Hv*n_pend, 2*Hv*n_pend };
    for (int j = 0; j < 3; ++j) {
        const ggml_tensor * n = pend[j], * s = n->src[0], * id = n->src[1], * p = gdn->src[6 + j];
        GDN_REQ(f32(n) && al16(n) && n->ne[0] == pend_n[j] && ggml_nelements(n) == pend_n[j] && ggml_nelements(p) == pend_n[j] && p->data == n->data);
        GDN_REQ(f32(s) && al16(s) && s->ne[0] == pend_n[j] && s->ne[2] == 1 && s->ne[3] == 1);
        GDN_REQ(id->type == GGML_TYPE_I32 && ggml_nelements(id) == 1 && id->data);
    }
    GDN_REQ(gdn->src[6]->ne[1] == Hk && gdn->src[7]->ne[1] == Hv && gdn->src[7]->ne[2] == n_pend && gdn->src[8]->ne[0] == 1 && gdn->src[8]->ne[1] == Hv);

    // the span holds exactly these nodes, each once, and the intermediates have no reader but the next step of the chain
    const struct { const ggml_tensor * t; int uses; } set[] = { // uses < 0: a result, may be read by others
        {win, 1}, {cols, 2}, {cont, 1}, {conv, 1}, {silu, 3}, {rq, 1}, {rk, 1}, {add, 1}, {sp, 1}, {store, 0},
        {q, -1}, {k, -1}, {gate, -1}, {b, -1}, {pend[0], -1}, {pend[1], -1}, {pend[2], -1},
    };
    const ggml_tensor * views[] = { x, tail, tr, qv, kv, alpha, beta }; // one reader each
    const int n_set = sizeof(set)/sizeof(set[0]), n_views = sizeof(views)/sizeof(views[0]);
    int n_found = 0, n_vfound = 0, end = i;
    for (int j = i; j < gi; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        for (const ggml_tensor * t : views) {
            if (n == t) { ++n_vfound; GDN_REQ(ggml_node_get_use_count(cg, j) == 1 && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)); }
        }
        if (ggml_cuda_is_view_or_noop(n)) { continue; }
        GDN_REQ(n->flags & GGML_TENSOR_FLAG_COMPUTE);
        end = j;
        if (n == mm_x || n == mm_ba) { GDN_REQ(m.n_mm < 2); m.mm[m.n_mm++] = j; continue; }
        bool ok = false;
        for (int s = 0; s < n_set; ++s) {
            if (set[s].t != n) { continue; }
            ok = true; ++n_found;
            GDN_REQ(set[s].uses < 0 || (ggml_node_get_use_count(cg, j) == set[s].uses && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)));
        }
        GDN_REQ(ok);
    }
    GDN_REQ(n_found == n_set);
    // a view of an intermediate may sit in front of the span only if nothing else reads it: it must be inside
    GDN_REQ(n_vfound == n_views);

    // memory: the kernel runs after both matmuls, and its threads are not ordered among each other
    const auto hit = [](const ggml_tensor * s, const ggml_tensor * t) {
        const char * p0 = (const char *) s->data, * p1 = (const char *) t->data;
        return p0 < p1 + ggml_nbytes(t) && p1 < p0 + ggml_nbytes(s);
    };
    const ggml_tensor * outs[] = { hd, q, k, v, pend[0], pend[1], pend[2], gate, b };
    const ggml_tensor * ins[]  = { hist, x, w, rep, dt, a, pend[0]->src[0], pend[1]->src[0], pend[2]->src[0], pend[0]->src[1], pend[1]->src[1], pend[2]->src[1] };
    const int n_outs = sizeof(outs)/sizeof(outs[0]);
    for (int o = 0; o < n_outs; ++o) {
        for (int o2 = o + 1; o2 < n_outs; ++o2) { GDN_REQ(!hit(outs[o], outs[o2])); }
        for (const ggml_tensor * t : ins) {
            if (t == hist && outs[o] == hd && hd->data == hist->data) { continue; } // same columns, same thread, reads first
            GDN_REQ(!hit(outs[o], t));
        }
        if (outs[o] != gate && outs[o] != b) { GDN_REQ(!hit(outs[o], mm_ba)); } // gate and beta are done by one block, reads first
    }
    // the matmuls now run before the nodes that were between them: nothing they write may be an input that is still needed,
    // and what they read may not come from the span
    for (int j = 0; j < m.n_mm; ++j) {
        const ggml_tensor * mm = cg->nodes[m.mm[j]];
        for (const ggml_tensor * t : ins) { GDN_REQ(t == x ? (mm == mm_x || !hit(mm, t)) : !hit(mm, t)); }
        for (int s = 0; s < 2; ++s) {
            const ggml_tensor * src = mm->src[s], * root = src->view_src ? src->view_src : src;
            for (const auto & e : set) { GDN_REQ(root != e.t); }
            GDN_REQ(root != mm_x && root != mm_ba);
            for (const ggml_tensor * o : outs) { GDN_REQ(mm == mm_ba || !hit(mm, o)); }
        }
    }
    if (m.n_mm == 2) { for (int s = 0; s < 2; ++s) { GDN_REQ(!hit(cg->nodes[m.mm[0]], cg->nodes[m.mm[1]]->src[s])); } }

    m.end = end; m.T = (int) T; m.C = (int) C; m.Hk = (int) Hk; m.Hv = (int) Hv; m.n_pend = (int) n_pend; m.n_dst = (int) n_dst;
    m.win = win; m.x = x; m.w = w; m.hd = hd; m.gk = pend[0]; m.gv = pend[1]; m.ggb = pend[2]; m.q = q; m.k = k; m.v = v; m.rq = rq;
    m.alpha = alpha; m.beta = beta; m.dt = dt; m.a = a; m.g = gate; m.b = b;
    return true;
}
#undef GDN_REQ
