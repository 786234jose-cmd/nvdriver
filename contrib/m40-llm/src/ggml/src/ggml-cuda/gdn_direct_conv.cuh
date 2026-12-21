#pragma once
// PF250_MISC_FUSE_V1: Opt-in GDN direct-read K=4 channel-major SSM_CONV+SILU(+L2)+HD
// and GDN gated RMSNorm [128] fusion. Zero src/ or CMakeLists.txt changes.
// Env vars (all default OFF):
//   GGML_CUDA_GDN_DIRECT_CONV=1
//   GGML_CUDA_GDN_DIRECT_CONV_L2=1
//   GGML_CUDA_GDN_DIRECT_CONV_LOG=1
//   GGML_CUDA_GDN_NORM_GATED=1

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace gdn_dc {

static inline bool enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GDN_DIRECT_CONV");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

static inline bool l2_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GDN_DIRECT_CONV_L2");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

static inline bool log_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GDN_DIRECT_CONV_LOG");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

static inline bool norm_gated_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GDN_NORM_GATED");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

static inline bool is_view_or_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE;
}

static inline bool is_unary(const ggml_tensor * t, ggml_unary_op u) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u;
}

static inline bool f32_cont(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static inline bool aligned16(const void * p) {
    return ((uintptr_t) p & 15u) == 0u;
}

// Conservative byte-span [lo, hi) accounting for non-contiguous view strides.
static inline void byte_span(const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
    const uintptr_t base = (uintptr_t) t->data;
    lo = base;
    if (ggml_is_contiguous(t)) {
        hi = base + ggml_nbytes(t);
        return;
    }
    size_t span = ggml_type_size(t->type);
    const size_t bs = ggml_blck_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            const size_t steps = (d == 0 && bs > 1) ? ((size_t) t->ne[d] - 1) / bs : ((size_t) t->ne[d] - 1);
            span += steps * (size_t) t->nb[d];
        }
    }
    hi = base + span;
}

static inline bool spans_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    uintptr_t a0, a1, b0, b1;
    byte_span(a, a0, a1);
    byte_span(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

static inline bool same_span_exact(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_nbytes(a) == ggml_nbytes(b);
}

struct match_entry {
    int conv_idx  = -1;
    int silu_idx  = -1;
    int cols_idx  = -1;
    int tr_idx    = -1;
    int cont_idx  = -1;
    int tail_idx  = -1;
    int store_idx = -1;
    bool has_l2   = false;
    int q_rms_idx = -1;
    int q_sc_idx  = -1;
    int k_rms_idx = -1;
    int k_sc_idx  = -1;
    int q_heads   = 0;
    int k_heads   = 0;
    float eps_l2  = 0.0f;
    float sc_l2   = 0.0f;
    const ggml_tensor * win  = nullptr;
    const ggml_tensor * x    = nullptr;
    const ggml_tensor * w    = nullptr;
    ggml_tensor * silu       = nullptr;
    ggml_tensor * hd         = nullptr;
    ggml_tensor * q_out      = nullptr;
    ggml_tensor * k_out      = nullptr;
};

struct plan {
    bool active = false;
    std::vector<uint8_t> skip;
    std::vector<int> exec_at;
    std::vector<match_entry> entries;
};

static inline void find_matches(const ggml_cgraph * cg, bool check_ptrs, std::vector<match_entry> & out) {
    out.clear();
    const int n = cg->n_nodes;
    if (n < 8) {
        return;
    }

    std::unordered_map<const ggml_tensor *, int> node_idx;
    std::unordered_map<const ggml_tensor *, int> use_cnt;
    node_idx.reserve((size_t) n * 2);
    use_cnt.reserve((size_t) n * 2);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = cg->nodes[i];
        node_idx[t] = i;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (t->src[j]) {
                use_cnt[t->src[j]] += 1;
            }
        }
    }

    auto uses = [&](const ggml_tensor * t) -> int {
        auto it = use_cnt.find(t);
        return it == use_cnt.end() ? 0 : it->second;
    };
    auto idx_of = [&](const ggml_tensor * t) -> int {
        auto it = node_idx.find(t);
        return it == node_idx.end() ? -1 : it->second;
    };
    auto no_out = [](const ggml_tensor * t) -> bool {
        return (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };

    // Map cols -> tail VIEW and tail -> store CPY in one pass.
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> view_by_src;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> cpy_by_src;
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> views_of;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> rms_by_src;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> scale_by_src;

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = cg->nodes[i];
        if (t->op == GGML_OP_VIEW && t->view_src) {
            views_of[t->view_src].push_back(t);
            if (t->ne[1] == 3) {
                view_by_src[t->view_src] = t;
            }
        } else if (t->op == GGML_OP_CPY && t->src[0] && t->src[1]) {
            cpy_by_src[t->src[0]] = t;
        } else if (t->op == GGML_OP_RMS_NORM && t->src[0]) {
            rms_by_src[t->src[0]] = t;
        } else if (t->op == GGML_OP_SCALE && t->src[0]) {
            scale_by_src[t->src[0]] = t;
        }
    }

    static int logged = 0;
    const bool do_log = log_enabled();
    const bool try_l2 = l2_enabled();

    for (int ci = 0; ci + 1 < n; ++ci) {
        ggml_tensor * conv = cg->nodes[ci];
        if (conv->op != GGML_OP_SSM_CONV) {
            continue;
        }
        ggml_tensor * silu = cg->nodes[ci + 1];
        if (!is_unary(silu, GGML_UNARY_OP_SILU) || silu->src[0] != conv) {
            continue;
        }
        const ggml_tensor * cont = conv->src[0];
        const ggml_tensor * w    = conv->src[1];
        if (!cont || cont->op != GGML_OP_CONT || !w) {
            continue;
        }
        const ggml_tensor * tr = cont->src[0];
        if (!tr || tr->op != GGML_OP_TRANSPOSE) {
            continue;
        }
        const ggml_tensor * cols = tr->src[0];
        if (!cols || cols->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cols, 0) != 1) {
            continue;
        }
        const ggml_tensor * win = cols->src[0];
        const ggml_tensor * x   = cols->src[1];
        if (!win || !x) {
            continue;
        }

        const int64_t C = x->ne[0];
        const int64_t T = x->ne[1];
        const int64_t S = x->ne[2];
        // T >= 9 guarantees no overlap with decode gdn_pre (T <= 8) or rs_replay_keep.
        if (T < 9 || S < 1 || x->ne[3] != 1 || win->ne[0] != C || win->ne[1] != 3 || win->ne[2] != S || win->ne[3] != 1) {
            continue;
        }
        if (w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1) {
            continue;
        }
        if (C <= 0 || (C % 128) != 0) {
            continue;
        }
        if (x->type != GGML_TYPE_F32 || x->nb[0] != 4 || !f32_cont(win) || !f32_cont(w) ||
            !f32_cont(silu) || !f32_cont(conv) || !f32_cont(cont) || !f32_cont(cols)) {
            continue;
        }
        if (silu->ne[0] != C || silu->ne[1] != T || silu->ne[2] != S || silu->ne[3] != 1) {
            continue;
        }
        if ((x->nb[1] % 4) != 0 || (x->nb[2] % 4) != 0) {
            continue;
        }

        auto vit = view_by_src.find(cols);
        if (vit == view_by_src.end()) {
            continue;
        }
        const ggml_tensor * tail = vit->second;
        if (tail->type != GGML_TYPE_F32 || tail->ne[0] != C || tail->ne[1] != 3 || tail->ne[2] != S || tail->ne[3] != 1 ||
            tail->nb[0] != 4 || tail->nb[1] != cols->nb[1] || tail->nb[2] != cols->nb[2] ||
            tail->view_offs != (size_t) T * cols->nb[1]) {
            continue;
        }
        auto cit = cpy_by_src.find(tail);
        if (cit == cpy_by_src.end()) {
            continue;
        }
        ggml_tensor * store = const_cast<ggml_tensor *>(cit->second);
        ggml_tensor * hd = store->src[1];
        if (!hd || hd->type != GGML_TYPE_F32 || hd->ne[0] != C || hd->ne[1] != 3 || hd->ne[2] != S || hd->ne[3] != 1 ||
            hd->nb[0] != 4 || (hd->nb[1] % 4) != 0 || (hd->nb[2] % 4) != 0) {
            continue;
        }

        const int cols_i  = idx_of(cols);
        const int tr_i    = idx_of(tr);
        const int cont_i  = idx_of(cont);
        const int tail_i  = idx_of(tail);
        const int store_i = idx_of(store);
        if (cols_i < 0 || tr_i < 0 || cont_i < 0 || tail_i < 0 || store_i < 0) {
            continue;
        }
        if (uses(cols) != 2 || uses(tr) != 1 || uses(cont) != 1 || uses(tail) != 1 || uses(conv) != 1 || uses(store) != 0) {
            if (do_log && logged < 8) {
                ++logged;
                fprintf(stderr, "GDN_DC refused use_count at conv=%d (cols=%d tr=%d cont=%d tail=%d conv=%d store=%d)\n",
                        ci, uses(cols), uses(tr), uses(cont), uses(tail), uses(conv), uses(store));
            }
            continue;
        }
        if (!no_out(cols) || !no_out(tr) || !no_out(cont) || !no_out(tail) || !no_out(conv) || !no_out(store)) {
            continue;
        }

        // Check aliasing and intervening touches of hd when deferring store -> conv_idx.
        if (check_ptrs) {
            if (spans_overlap(silu, win) || spans_overlap(silu, x) || spans_overlap(silu, w) || spans_overlap(silu, hd) ||
                spans_overlap(hd, win) || spans_overlap(hd, x) || spans_overlap(hd, w)) {
                if (do_log && logged < 8) {
                    ++logged;
                    fprintf(stderr, "GDN_DC refused ptr overlap at conv=%d\n", ci);
                }
                continue;
            }
            const int lo = store_i < ci ? store_i : ci;
            const int hi = store_i < ci ? ci : store_i;
            bool bad_hd = false;
            for (int j = lo + 1; j < hi; ++j) {
                const ggml_tensor * mid = cg->nodes[j];
                if (is_view_or_noop(mid)) {
                    continue;
                }
                if (spans_overlap(mid, hd)) {
                    bad_hd = true;
                    break;
                }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    if (mid->src[k] && spans_overlap(mid->src[k], hd)) {
                        bad_hd = true;
                        break;
                    }
                }
                if (bad_hd) {
                    break;
                }
            }
            if (bad_hd) {
                if (do_log && logged < 8) {
                    ++logged;
                    fprintf(stderr, "GDN_DC refused intervening hd touch at conv=%d store=%d\n", ci, store_i);
                }
                continue;
            }
        }

        match_entry e;
        e.conv_idx  = ci;
        e.silu_idx  = ci + 1;
        e.cols_idx  = cols_i;
        e.tr_idx    = tr_i;
        e.cont_idx  = cont_i;
        e.tail_idx  = tail_i;
        e.store_idx = store_i;
        e.win       = win;
        e.x         = x;
        e.w         = w;
        e.silu      = silu;
        e.hd        = hd;

        // Optional L2-norm fusion for q_conv / k_conv (RMS_NORM->SCALE [128, nh, T, S]).
        if (try_l2 && no_out(silu) && uses(silu) == 3) {
            auto vlist_it = views_of.find(silu);
            if (vlist_it != views_of.end() && vlist_it->second.size() == 3) {
                const ggml_tensor * qv = nullptr;
                const ggml_tensor * kv = nullptr;
                const ggml_tensor * vv = nullptr;
                std::vector<const ggml_tensor *> vs = vlist_it->second;
                std::sort(vs.begin(), vs.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
                    return a->view_offs < b->view_offs;
                });
                qv = vs[0]; kv = vs[1]; vv = vs[2];
                const int64_t qh = qv->ne[1], kh = kv->ne[1], vh = vv->ne[1];
                const size_t row_b = (size_t) C * 4;
                const bool views_ok =
                    qv->type == GGML_TYPE_F32 && kv->type == GGML_TYPE_F32 && vv->type == GGML_TYPE_F32 &&
                    qv->ne[0] == 128 && kv->ne[0] == 128 && vv->ne[0] == 128 &&
                    qh > 0 && kh > 0 && vh > 0 && (qh + kh + vh) * 128 == C &&
                    qv->ne[2] == T && kv->ne[2] == T && vv->ne[2] == T &&
                    qv->ne[3] == S && kv->ne[3] == S && vv->ne[3] == S &&
                    qv->nb[0] == 4 && kv->nb[0] == 4 && vv->nb[0] == 4 &&
                    qv->nb[1] == 512 && kv->nb[1] == 512 && vv->nb[1] == 512 &&
                    qv->nb[2] == row_b && kv->nb[2] == row_b && vv->nb[2] == row_b &&
                    qv->view_offs == 0 &&
                    kv->view_offs == (size_t) qh * 512 &&
                    vv->view_offs == (size_t) (qh + kh) * 512 &&
                    uses(qv) == 1 && uses(kv) == 1;
                if (views_ok) {
                    auto qrit = rms_by_src.find(qv);
                    auto krit = rms_by_src.find(kv);
                    if (qrit != rms_by_src.end() && krit != rms_by_src.end()) {
                        const ggml_tensor * qr = qrit->second;
                        const ggml_tensor * kr = krit->second;
                        auto qsit = scale_by_src.find(qr);
                        auto ksit = scale_by_src.find(kr);
                        if (qsit != scale_by_src.end() && ksit != scale_by_src.end()) {
                            ggml_tensor * qs = const_cast<ggml_tensor *>(qsit->second);
                            ggml_tensor * ks = const_cast<ggml_tensor *>(ksit->second);
                            const int qri = idx_of(qr), qsi = idx_of(qs), kri = idx_of(kr), ksi = idx_of(ks);
                            const float eq = ggml_get_op_params_f32(qr, 0);
                            const float ek = ggml_get_op_params_f32(kr, 0);
                            const float sq = ggml_get_op_params_f32(qs, 0);
                            const float sk = ggml_get_op_params_f32(ks, 0);
                            const float bq = ggml_get_op_params_f32(qs, 1);
                            const float bk = ggml_get_op_params_f32(ks, 1);
                            const bool l2_ok =
                                qri > ci + 1 && qsi > qri && kri > ci + 1 && ksi > kri &&
                                uses(qr) == 1 && uses(kr) == 1 &&
                                no_out(qr) && no_out(qs) && no_out(kr) && no_out(ks) &&
                                f32_cont(qr) && f32_cont(qs) && f32_cont(kr) && f32_cont(ks) &&
                                eq == ek && sq == sk && bq == 0.0f && bk == 0.0f;
                            if (l2_ok) {
                                bool ptr_ok = true;
                                if (check_ptrs) {
                                    if (!aligned16(qs->data) || !aligned16(ks->data) ||
                                        spans_overlap(qs, ks) ||
                                        spans_overlap(qs, win) || spans_overlap(qs, x) || spans_overlap(qs, w) ||
                                        spans_overlap(qs, silu) || spans_overlap(qs, hd) ||
                                        spans_overlap(ks, win) || spans_overlap(ks, x) || spans_overlap(ks, w) ||
                                        spans_overlap(ks, silu) || spans_overlap(ks, hd)) {
                                        ptr_ok = false;
                                    }
                                    auto check_clean = [&](int end_i, const ggml_tensor * tgt) {
                                        for (int j = ci + 2; j < end_i && ptr_ok; ++j) {
                                            const ggml_tensor * mid = cg->nodes[j];
                                            if (is_view_or_noop(mid)) continue;
                                            if (spans_overlap(mid, tgt)) { ptr_ok = false; break; }
                                            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                                                if (mid->src[k] && spans_overlap(mid->src[k], tgt)) { ptr_ok = false; break; }
                                            }
                                        }
                                    };
                                    check_clean(qsi, qs);
                                    check_clean(ksi, ks);
                                }
                                if (ptr_ok) {
                                    e.has_l2    = true;
                                    e.q_rms_idx = qri;
                                    e.q_sc_idx  = qsi;
                                    e.k_rms_idx = kri;
                                    e.k_sc_idx  = ksi;
                                    e.q_heads   = (int) qh;
                                    e.k_heads   = (int) kh;
                                    e.eps_l2    = eq;
                                    e.sc_l2     = sq;
                                    e.q_out     = qs;
                                    e.k_out     = ks;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (do_log && logged < 8) {
            ++logged;
            fprintf(stderr, "GDN_DC matched conv=%d C=%lld T=%lld S=%lld x_nb1=%zu l2=%d\n",
                    ci, (long long) C, (long long) T, (long long) S, x->nb[1], (int) e.has_l2);
        }
        out.push_back(e);
    }
}

static inline void add_alloc_deps(ggml_cgraph * cg, ggml_backend_graph_optimize_params * params) {
    if (!enabled()) {
        return;
    }
    std::vector<match_entry> matches;
    find_matches(cg, /*check_ptrs=*/ false, matches);
    for (const match_entry & e : matches) {
        int last = e.silu_idx;
        if (e.has_l2) {
            if (e.q_sc_idx > last) last = e.q_sc_idx;
            if (e.k_sc_idx > last) last = e.k_sc_idx;
        }
        ggml_tensor * anchor = cg->nodes[last];
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(e.win), anchor);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(e.x),   anchor);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(e.w),   anchor);
    }
}

#ifdef GDN_DC_WITH_NORM_GATED
// ---------- GDN Gated RMSNorm [128]: RMS_NORM -> MUL(w) -> [VIEW(z)] -> SIGMOID(z) -> MUL ----------
struct ng_match {
    int n_skip = 0;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * w = nullptr;
    const ggml_tensor * z = nullptr;
    ggml_tensor * out     = nullptr;
    float eps             = 0.0f;
};

static inline bool match_norm_gated(const ggml_cgraph * cg, int i, ng_match & m) {
    if (i + 3 >= cg->n_nodes) {
        return false;
    }
    const ggml_tensor * rms = cg->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    if (!f32_cont(x) || x->ne[0] != 128) {
        return false;
    }
    const ggml_tensor * m1 = cg->nodes[i + 1];
    if (m1->op != GGML_OP_MUL || (m1->src[0] != rms && m1->src[1] != rms)) {
        return false;
    }
    const ggml_tensor * w = (m1->src[0] == rms) ? m1->src[1] : m1->src[0];
    if (!f32_cont(w) || ggml_nelements(w) != 128) {
        return false;
    }

    int sig_i = i + 2;
    if (cg->nodes[sig_i]->op == GGML_OP_VIEW) {
        if (i + 4 >= cg->n_nodes) {
            return false;
        }
        sig_i = i + 3;
    }
    const ggml_tensor * sig = cg->nodes[sig_i];
    ggml_tensor * m2 = cg->nodes[sig_i + 1];
    if (!is_unary(sig, GGML_UNARY_OP_SIGMOID) || m2->op != GGML_OP_MUL ||
        !((m2->src[0] == m1 && m2->src[1] == sig) || (m2->src[1] == m1 && m2->src[0] == sig))) {
        return false;
    }
    const ggml_tensor * z = sig->src[0];
    if (!z || z->type != GGML_TYPE_F32 || z->nb[0] != 4 ||
        (z->nb[1] % 16) != 0 || (z->nb[2] % 16) != 0 || (z->nb[3] % 16) != 0 ||
        !ggml_are_same_shape(x, z) || !f32_cont(m2) || !ggml_are_same_shape(x, m2)) {
        return false;
    }
    if (sig_i == i + 3) {
        const ggml_op ops5[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
        const int outs[] = { i + 4 };
        if (z != cg->nodes[i + 2] || !ggml_can_fuse_subgraph(cg, i, 5, ops5, outs, 1)) {
            return false;
        }
        m.n_skip = 4;
    } else {
        const ggml_op ops4[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
        const int outs[] = { i + 3 };
        if (!ggml_can_fuse_subgraph(cg, i, 4, ops4, outs, 1)) {
            return false;
        }
        m.n_skip = 3;
    }
    m.x = x; m.w = w; m.z = z; m.out = m2;
    m.eps = ggml_get_op_params_f32(rms, 0);
    return true;
}

static inline void add_norm_gated_deps(ggml_cgraph * cg, ggml_backend_graph_optimize_params * params) {
    if (!norm_gated_enabled()) {
        return;
    }
    for (int i = 0; i + 3 < cg->n_nodes; ++i) {
        ng_match m;
        if (cg->nodes[i]->op == GGML_OP_RMS_NORM && match_norm_gated(cg, i, m)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.x), m.out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.w), m.out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.z), m.out);
            i += m.n_skip;
        }
    }
}

static __device__ __forceinline__ float ng_sig_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __global__ void k_gdn_norm_gated_128_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ z,
        float * __restrict__ dst,
        const uint32_t nrows,
        const uint3 fd_ne1,
        const uint3 fd_ne2,
        const int64_t z_s1_4,
        const int64_t z_s2_4,
        const int64_t z_s3_4,
        const float eps) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x;
    const uint2 d1 = fast_div_modulo(row, fd_ne1);
    const uint2 d2 = fast_div_modulo(d1.x, fd_ne2);
    const int64_t r1 = d1.y, r2 = d2.y, r3 = d2.x;

    const float4 vx = __ldg(reinterpret_cast<const float4 *>(x) + (int64_t) row * 32 + lane);
    const float4 vw = __ldg(reinterpret_cast<const float4 *>(w) + lane);
    const float4 vz = __ldg(reinterpret_cast<const float4 *>(z) + r3 * z_s3_4 + r2 * z_s2_4 + r1 * z_s1_4 + lane);

    const float ss = warp_reduce_sum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
    const float scale = rsqrtf(ss * (1.0f / 128.0f) + eps);

    reinterpret_cast<float4 *>(dst)[(int64_t) row * 32 + lane] = make_float4(
        (vx.x * scale * vw.x) * ng_sig_f32(vz.x),
        (vx.y * scale * vw.y) * ng_sig_f32(vz.y),
        (vx.z * scale * vw.z) * ng_sig_f32(vz.z),
        (vx.w * scale * vw.w) * ng_sig_f32(vz.w));
}

static inline int try_fuse_norm_gated(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    if (!norm_gated_enabled() || cg->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    ng_match m;
    if (!match_norm_gated(cg, i, m)) {
        return 0;
    }
    const int64_t nrows = ggml_nrows(m.x);
    if (nrows <= 0 || nrows > (int64_t) UINT32_MAX ||
        m.x->ne[1] > (int64_t) UINT32_MAX || m.x->ne[2] > (int64_t) UINT32_MAX) {
        return 0;
    }
    if (!aligned16(m.x->data) || !aligned16(m.w->data) || !aligned16(m.z->data) || !aligned16(m.out->data)) {
        return 0;
    }
    if ((spans_overlap(m.out, m.x) && !same_span_exact(m.out, m.x)) ||
        spans_overlap(m.out, m.w) || spans_overlap(m.out, m.z)) {
        return 0;
    }
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned int) ((nrows + 7) / 8), 1, 1);
    k_gdn_norm_gated_128_f32<<<grid, block, 0, ctx->stream()>>>(
        (const float *) m.x->data, (const float *) m.w->data, (const float *) m.z->data, (float *) m.out->data,
        (uint32_t) nrows,
        init_fastdiv_values((uint32_t) m.x->ne[1]),
        init_fastdiv_values((uint32_t) m.x->ne[2]),
        (int64_t) (m.z->nb[1] / 16), (int64_t) (m.z->nb[2] / 16), (int64_t) (m.z->nb[3] / 16),
        m.eps);
    return m.n_skip;
}
#endif // GDN_DC_WITH_NORM_GATED

#ifdef GDN_DC_WITH_KERNELS
#include "unary.cuh"

template <bool HAS_L2, int BLOCK, int CHUNK>
static __global__ void ssm_conv_direct_k4_f4_ptr(
        const float * __restrict__ win,
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ out_silu,
        float * __restrict__ hd,
        float * __restrict__ q_out,
        float * __restrict__ k_out,
        const int C, const int T,
        const int64_t x_s1, const int64_t x_s2,
        const int64_t w_s1, const int64_t win_s2,
        const int64_t out_s2, const int64_t hd_s1, const int64_t hd_s2,
        const int q_heads, const int k_heads,
        const float eps_l2, const float scale_l2) {
    const int c4 = blockIdx.x * BLOCK + threadIdx.x;
    const int c  = c4 * 4;
    if (c >= C) {
        return;
    }

    const int s  = blockIdx.z;
    const int t0 = blockIdx.y * CHUNK;
    const int t1 = (t0 + CHUNK < T) ? (t0 + CHUNK) : T;
    const int c4_stride = C >> 2;
    const int64_t x_s1_4 = x_s1 >> 2;

    const float4 * w4p = reinterpret_cast<const float4 *>(w + (int64_t) c * w_s1);
    const float4 wc0 = __ldg(&w4p[0]);
    const float4 wc1 = __ldg(&w4p[1]);
    const float4 wc2 = __ldg(&w4p[2]);
    const float4 wc3 = __ldg(&w4p[3]);
    const float4 w0 = make_float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 w1 = make_float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 w2 = make_float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 w3 = make_float4(wc0.w, wc1.w, wc2.w, wc3.w);

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (int64_t) s * x_s2) + c4;
    float4 r0, r1, r2;
    if (t0 == 0) {
        const float4 * win4 = reinterpret_cast<const float4 *>(win + (int64_t) s * win_s2) + c4;
        r0 = __ldg(&win4[0]);
        r1 = __ldg(&win4[c4_stride]);
        r2 = __ldg(&win4[2 * c4_stride]);
    } else {
        r0 = __ldg(&x4[(int64_t) (t0 - 3) * x_s1_4]);
        r1 = __ldg(&x4[(int64_t) (t0 - 2) * x_s1_4]);
        r2 = __ldg(&x4[(int64_t) (t0 - 1) * x_s1_4]);
    }
    x4 += (int64_t) t0 * x_s1_4;

    const int head = c >> 7;
    const bool is_q = HAS_L2 && (head < q_heads);
    const bool is_k = HAS_L2 && (head >= q_heads && head < q_heads + k_heads);
    const int64_t q_s1_4 = (int64_t) q_heads * 32;
    const int64_t k_s1_4 = (int64_t) k_heads * 32;

    float4 * out4 = reinterpret_cast<float4 *>(out_silu + (int64_t) s * out_s2) + (int64_t) t0 * c4_stride + c4;
    float4 * q4   = is_q ? (reinterpret_cast<float4 *>(q_out + (int64_t) s * T * q_heads * 128) + (int64_t) t0 * q_s1_4 + c4) : nullptr;
    float4 * k4   = is_k ? (reinterpret_cast<float4 *>(k_out + (int64_t) s * T * k_heads * 128) + (int64_t) t0 * k_s1_4 + (c4 - q_s1_4)) : nullptr;

    for (int t = t0; t < t1; ++t) {
        const float4 r3 = __ldg(x4);
        x4 += x_s1_4;

        float4 y;
        y.x = ggml_cuda_op_silu_single(fmaf(w3.x, r3.x, fmaf(w2.x, r2.x, fmaf(w1.x, r1.x, w0.x * r0.x))));
        y.y = ggml_cuda_op_silu_single(fmaf(w3.y, r3.y, fmaf(w2.y, r2.y, fmaf(w1.y, r1.y, w0.y * r0.y))));
        y.z = ggml_cuda_op_silu_single(fmaf(w3.z, r3.z, fmaf(w2.z, r2.z, fmaf(w1.z, r1.z, w0.z * r0.z))));
        y.w = ggml_cuda_op_silu_single(fmaf(w3.w, r3.w, fmaf(w2.w, r2.w, fmaf(w1.w, r1.w, w0.w * r0.w))));

        if constexpr (HAS_L2) {
            // head is warp-uniform (32 threads * 4 ch = 128 ch = 1 exact head; C % 128 == 0).
            if (is_q || is_k) {
                const float ss = warp_reduce_sum(y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w);
                const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps_l2) * scale_l2;
                const float4 yn = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
                if (is_q) { *q4 = yn; q4 += q_s1_4; }
                else      { *k4 = yn; k4 += k_s1_4; }
            } else {
                *out4 = y;
                out4 += c4_stride;
            }
        } else {
            *out4 = y;
            out4 += c4_stride;
        }
        r0 = r1; r1 = r2; r2 = r3;
    }

    if (t1 == T) {
        float4 * hd4 = reinterpret_cast<float4 *>(hd + (int64_t) s * hd_s2) + c4;
        const int64_t hd_s1_4 = hd_s1 >> 2;
        hd4[0]           = r0;
        hd4[hd_s1_4]     = r1;
        hd4[2 * hd_s1_4] = r2;
    }
}

template <int BLOCK, int CHUNK>
static __global__ void ssm_conv_direct_k4_f1_f32(
        const float * __restrict__ win,
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ out_silu,
        float * __restrict__ hd,
        const int C, const int T,
        const int64_t x_s1, const int64_t x_s2,
        const int64_t w_s1, const int64_t win_s2,
        const int64_t out_s2, const int64_t hd_s1, const int64_t hd_s2) {
    const int c = blockIdx.x * BLOCK + threadIdx.x;
    if (c >= C) {
        return;
    }
    const int s  = blockIdx.z;
    const int t0 = blockIdx.y * CHUNK;
    const int t1 = (t0 + CHUNK < T) ? (t0 + CHUNK) : T;

    const float w0 = __ldg(&w[(int64_t) c * w_s1 + 0]);
    const float w1 = __ldg(&w[(int64_t) c * w_s1 + 1]);
    const float w2 = __ldg(&w[(int64_t) c * w_s1 + 2]);
    const float w3 = __ldg(&w[(int64_t) c * w_s1 + 3]);

    const float * xp = x + (int64_t) s * x_s2 + c;
    float r0, r1, r2;
    if (t0 == 0) {
        const float * wp = win + (int64_t) s * win_s2 + c;
        r0 = __ldg(&wp[0]); r1 = __ldg(&wp[C]); r2 = __ldg(&wp[2 * C]);
    } else {
        r0 = __ldg(&xp[(int64_t) (t0 - 3) * x_s1]);
        r1 = __ldg(&xp[(int64_t) (t0 - 2) * x_s1]);
        r2 = __ldg(&xp[(int64_t) (t0 - 1) * x_s1]);
    }
    xp += (int64_t) t0 * x_s1;
    float * op = out_silu + (int64_t) s * out_s2 + (int64_t) t0 * C + c;
    for (int t = t0; t < t1; ++t) {
        const float r3 = __ldg(xp);
        xp += x_s1;
        *op = ggml_cuda_op_silu_single(fmaf(w3, r3, fmaf(w2, r2, fmaf(w1, r1, w0 * r0))));
        op += C;
        r0 = r1; r1 = r2; r2 = r3;
    }
    if (t1 == T) {
        float * hp = hd + (int64_t) s * hd_s2 + c;
        hp[0] = r0; hp[hd_s1] = r1; hp[2 * hd_s1] = r2;
    }
}

static inline void build_plan(const ggml_cgraph * cg, plan & p) {
    p.active = false;
    p.entries.clear();
    if (!enabled() || cg->n_nodes < 8) {
        return;
    }
    find_matches(cg, /*check_ptrs=*/ true, p.entries);
    if (p.entries.empty()) {
        return;
    }
    p.active = true;
    p.skip.assign((size_t) cg->n_nodes, 0);
    p.exec_at.assign((size_t) cg->n_nodes, -1);
    for (size_t k = 0; k < p.entries.size(); ++k) {
        const match_entry & e = p.entries[k];
        p.skip[e.cols_idx]  = 1;
        p.skip[e.cont_idx]  = 1;
        p.skip[e.store_idx] = 1;
        p.skip[e.silu_idx]  = 1;
        if (e.has_l2) {
            p.skip[e.q_rms_idx] = 1;
            p.skip[e.q_sc_idx]  = 1;
            p.skip[e.k_rms_idx] = 1;
            p.skip[e.k_sc_idx]  = 1;
        }
        p.exec_at[e.conv_idx] = (int) k;
    }
}

static inline void launch(cudaStream_t stream, const match_entry & e) {
    const int C = (int) e.x->ne[0];
    const int T = (int) e.x->ne[1];
    const int S = (int) e.x->ne[2];
    const int64_t x_s1   = (int64_t) (e.x->nb[1] / 4);
    const int64_t x_s2   = (int64_t) (e.x->nb[2] / 4);
    const int64_t w_s1   = (int64_t) (e.w->nb[1] / 4);
    const int64_t win_s2 = (int64_t) (e.win->nb[2] / 4);
    const int64_t out_s2 = (int64_t) (e.silu->nb[2] / 4);
    const int64_t hd_s1  = (int64_t) (e.hd->nb[1] / 4);
    const int64_t hd_s2  = (int64_t) (e.hd->nb[2] / 4);

    constexpr int BLOCK = 128;
    constexpr int CHUNK = 128;
    const int gy = (T + CHUNK - 1) / CHUNK;

    const bool vec4_ok =
        (e.x->nb[1] % 16) == 0 && (e.x->nb[2] % 16) == 0 &&
        (e.w->nb[1] == 16) &&
        (e.hd->nb[1] % 16) == 0 && (e.hd->nb[2] % 16) == 0 &&
        aligned16(e.win->data) && aligned16(e.x->data) && aligned16(e.w->data) &&
        aligned16(e.silu->data) && aligned16(e.hd->data);

    if (vec4_ok) {
        const dim3 grid((unsigned int) (((C / 4) + BLOCK - 1) / BLOCK), (unsigned int) gy, (unsigned int) S);
        if (e.has_l2) {
            ssm_conv_direct_k4_f4_ptr<true, BLOCK, CHUNK><<<grid, BLOCK, 0, stream>>>(
                (const float *) e.win->data, (const float *) e.x->data, (const float *) e.w->data,
                (float *) e.silu->data, (float *) e.hd->data,
                (float *) e.q_out->data, (float *) e.k_out->data,
                C, T, x_s1, x_s2, w_s1, win_s2, out_s2, hd_s1, hd_s2,
                e.q_heads, e.k_heads, e.eps_l2, e.sc_l2);
        } else {
            ssm_conv_direct_k4_f4_ptr<false, BLOCK, CHUNK><<<grid, BLOCK, 0, stream>>>(
                (const float *) e.win->data, (const float *) e.x->data, (const float *) e.w->data,
                (float *) e.silu->data, (float *) e.hd->data, nullptr, nullptr,
                C, T, x_s1, x_s2, w_s1, win_s2, out_s2, hd_s1, hd_s2, 0, 0, 0.0f, 0.0f);
        }
    } else {
        const dim3 grid((unsigned int) ((C + BLOCK - 1) / BLOCK), (unsigned int) gy, (unsigned int) S);
        ssm_conv_direct_k4_f1_f32<BLOCK, CHUNK><<<grid, BLOCK, 0, stream>>>(
            (const float *) e.win->data, (const float *) e.x->data, (const float *) e.w->data,
            (float *) e.silu->data, (float *) e.hd->data,
            C, T, x_s1, x_s2, w_s1, win_s2, out_s2, hd_s1, hd_s2);
    }
}
#endif // GDN_DC_WITH_KERNELS

} // namespace gdn_dc
