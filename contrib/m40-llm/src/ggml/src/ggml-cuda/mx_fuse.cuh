// Exact fusions of the small elementwise chains in the qwen4 decode graph (Maxwell work).
// Each fused kernel evaluates the same float expressions as the unfused kernels, in the same order,
// with __fmul_rn/__fadd_rn so no FMA contraction changes rounding. Included from fusion.cu.
// Disable with GGML_CUDA_MXF_DISABLE=1, or single patterns with GGML_CUDA_MXF_MASK (bit per pattern).
#pragma once
#include "mx_q8reg.cuh"

namespace mxf {

static __device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }      // = unary.cu op_sigmoid
static __device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); } // = op_softplus

static int mask() {
    static int m = [] {
        if (getenv("GGML_CUDA_MXF_DISABLE")) return 0;
        const char * s = getenv("GGML_CUDA_MXF_MASK");
        return s ? atoi(s) : 0xff;
    }();
    return m;
}

static bool f32c(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }

// Aliasing rule for these elementwise kernels: an output may share memory with an input only when both
// start at the same address and the input is read at the same flat index the output is written
// (same_index inputs). Every other input (broadcast / strided / gathered) must not overlap any output.
static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}
static bool alias_ok(std::initializer_list<const ggml_tensor *> outs, std::initializer_list<const ggml_tensor *> same_index,
                     std::initializer_list<const ggml_tensor *> other) {
    for (const ggml_tensor * o : outs) {
        for (const ggml_tensor * t : same_index) {
            if (overlap(o, t) && !(o->data == t->data && ggml_is_contiguous(t) && ggml_nbytes(t) == ggml_nbytes(o))) return false;
        }
        for (const ggml_tensor * t : other) if (overlap(o, t)) return false;
    }
    for (const ggml_tensor * o : outs) for (const ggml_tensor * o2 : outs) if (o != o2 && overlap(o, o2)) return false;
    return true;
}

// P2: y = x*s (SCALE, no bias), plus silu() of a column window of y (VIEW -> SILU). Both outputs are written.
static __global__ void k_scale_silu(const float * x, float * y, float * z, float s, int ne0, int nrows,
                                    int64_t sx1, int off, int nz0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0 * nrows) return;
    const int j = i % ne0, r = i / ne0;
    const float v = __fmul_rn(x[r * sx1 + j], s);
    y[(int64_t) r * ne0 + j] = v;
    const int jz = j - off;
    if (jz >= 0 && jz < nz0) z[(int64_t) r * nz0 + jz] = ggml_cuda_op_silu_single(v);
}

// P3: out = a + b*sigmoid(g[row])   (SIGMOID -> MUL (row broadcast) -> ADD)
static __global__ void k_sig_mul_add(const float * g, const float * b, const float * a, float * out, int ne0, int nrows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0 * nrows) return;
    const float sg = sigmoid(g[i / ne0]);
    out[i] = __fadd_rn(a[i], __fmul_rn(b[i], sg));
}

// P4: out = softplus(x + bias) * w   (ADD -> SOFTPLUS -> MUL), x strided rows, bias/w broadcast vectors
static __global__ void k_add_softplus_mul(const float * x, const float * bias, const float * w, float * out,
                                          int ne0, int nrows, int64_t sx1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0 * nrows) return;
    const int j = i % ne0, r = i / ne0;
    out[i] = __fmul_rn(softplus(__fadd_rn(x[r * sx1 + j], bias[j])), w[j]);
}

// P5: out = a * sigmoid(z)   (SIGMOID -> MUL), z strided 3D view, same shape as a
static __global__ void k_sig_mul(const float * z, const float * a, float * out, int ne0, int ne1, int n,
                                 int64_t sz1, int64_t sz2, bool z_first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int j = i % ne0, r1 = (i / ne0) % ne1, r2 = i / (ne0 * ne1);
    const float sg = sigmoid(z[r2 * sz2 + r1 * sz1 + j]);
    out[i] = z_first ? __fmul_rn(sg, a[i]) : __fmul_rn(a[i], sg);
}

static inline int blocks(int64_t n) { return (int) ((n + 255) / 256); }

static int try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    const int m = mask();
    if (!m) return 0;
    ggml_tensor * n0 = cg->nodes[i];
    cudaStream_t st = ctx->stream();
    auto unary_is = [](const ggml_tensor * t, ggml_unary_op u) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u; };

    // P1: SIGMOID -> SCALE -> DSV4_HC_POST(src2): the gated hc_post path with gate_scale_in = 1
    if ((m & 1) && unary_is(n0, GGML_UNARY_OP_SIGMOID) && i + 2 < cg->n_nodes) {
        const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
        ggml_tensor * sc = cg->nodes[i + 1], * hp = cg->nodes[i + 2];
        const int outs[] = { i + 2 };
        if (sc->op == GGML_OP_SCALE && hp->op == GGML_OP_DSV4_HC_POST &&
            sc->src[0] == n0 && hp->src[2] == sc && ggml_get_op_params_f32(sc, 1) == 0.0f &&
            n0->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(n0->src[0], sc) &&
            ggml_can_fuse_subgraph(cg, i, 3, ops, outs, 1) && ggml_cuda_check_fusion_memory_ranges(cg, i, 3, outs, 1)) {
            ggml_cuda_op_dsv4_hc_post(*ctx, hp, n0, sc);
            return 2;
        }
    }

    // P6: MUL_MAT (Q8_0 8192 x 260) -> SCALE -> VIEW -> SILU in one launch; SCALE and SILU outputs kept, the product is not.
    // Blocks of the launch start at different times, so no output may overlap the activations.
    if ((m & 32) && n0->op == GGML_OP_MUL_MAT && n0->src[0]->type == GGML_TYPE_Q8_0 && i + 3 < cg->n_nodes && !ggml_get_src_scale(n0, 0)) {
        const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
        ggml_tensor * sc = cg->nodes[i + 1], * vw = cg->nodes[i + 2], * si = cg->nodes[i + 3];
        const int outs[] = { i + 1, i + 3 };
        if (sc->op == GGML_OP_SCALE && sc->src[0] == n0 && vw->op == GGML_OP_VIEW && vw->src[0] == sc &&
            unary_is(si, GGML_UNARY_OP_SILU) && si->src[0] == vw && ggml_get_op_params_f32(sc, 1) == 0.0f &&
            f32c(n0) && f32c(sc) && f32c(si) && ggml_are_same_shape(n0, sc) && ggml_nrows(n0) == n0->ne[1] &&
            vw->data == sc->data && vw->nb[0] == 4 && vw->nb[1] == sc->nb[1] && vw->ne[0] <= sc->ne[0] &&
            vw->ne[1] == sc->ne[1] && ggml_nrows(vw) == vw->ne[1] && ggml_are_same_shape(vw, si) &&
            ggml_can_fuse_subgraph(cg, i, 4, ops, outs, 2) && alias_ok({ sc, si }, {}, { n0->src[0], n0->src[1] }) &&
            ggml_cuda_q8reg_mul_mat_scale_silu(*ctx, n0, sc, si)) {
            return 3;
        }
    }

    // P2: SCALE -> VIEW -> SILU, both SCALE and SILU outputs kept
    if ((m & 2) && n0->op == GGML_OP_SCALE && i + 2 < cg->n_nodes) {
        const ggml_op ops[] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
        ggml_tensor * vw = cg->nodes[i + 1], * si = cg->nodes[i + 2];
        const int outs[] = { i, i + 2 };
        if (vw->op == GGML_OP_VIEW && vw->src[0] == n0 && unary_is(si, GGML_UNARY_OP_SILU) && si->src[0] == vw &&
            ggml_get_op_params_f32(n0, 1) == 0.0f && f32c(n0) && f32c(si) && n0->src[0]->type == GGML_TYPE_F32 &&
            n0->src[0]->nb[0] == 4 && ggml_nrows(n0) == n0->ne[1] && vw->nb[0] == 4 && vw->nb[1] == n0->nb[1] &&
            vw->ne[1] == n0->ne[1] && ggml_nrows(vw) == vw->ne[1] && vw->view_offs % 4 == 0 &&
            (int64_t) vw->view_offs / 4 + vw->ne[0] <= n0->ne[0] &&
            ggml_can_fuse_subgraph(cg, i, 3, ops, outs, 2) &&
            (ggml_is_contiguous(n0->src[0]) ? alias_ok({ n0, si }, { n0->src[0] }, {}) : alias_ok({ n0, si }, {}, { n0->src[0] }))) {
            const int ne0 = n0->ne[0], nr = n0->ne[1];
            k_scale_silu<<<blocks((int64_t) ne0 * nr), 256, 0, st>>>((const float *) n0->src[0]->data, (float *) n0->data,
                (float *) si->data, ggml_get_op_params_f32(n0, 0), ne0, nr, n0->src[0]->nb[1] / 4, (int) (vw->view_offs / 4), (int) vw->ne[0]);
            return 2;
        }
    }

    // P3: SIGMOID(g[1,n]) -> MUL(b, sig) -> ADD(a, mul)
    if ((m & 4) && unary_is(n0, GGML_UNARY_OP_SIGMOID) && i + 2 < cg->n_nodes) {
        const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        ggml_tensor * mu = cg->nodes[i + 1], * ad = cg->nodes[i + 2];
        const int outs[] = { i + 2 };
        if (mu->op == GGML_OP_MUL && ad->op == GGML_OP_ADD && mu->src[1] == n0 && (ad->src[0] == mu || ad->src[1] == mu)) {
            const ggml_tensor * g = n0->src[0], * b = mu->src[0], * a = ad->src[0] == mu ? ad->src[1] : ad->src[0];
            if (f32c(g) && f32c(n0) && f32c(b) && f32c(a) && f32c(mu) && f32c(ad) && n0->ne[0] == 1 &&
                ggml_nrows(n0) == ggml_nrows(b) && ggml_are_same_shape(b, mu) && ggml_are_same_shape(a, ad) &&
                ggml_are_same_shape(mu, ad) &&
                ggml_can_fuse_subgraph(cg, i, 3, ops, outs, 1) && alias_ok({ ad }, { a, b }, { g })) {
                const int ne0 = b->ne[0], nr = ggml_nrows(b);
                k_sig_mul_add<<<blocks((int64_t) ne0 * nr), 256, 0, st>>>((const float *) g->data, (const float *) b->data,
                    (const float *) a->data, (float *) ad->data, ne0, nr);
                return 2;
            }
        }
    }

    // P4: ADD(x, bias) -> SOFTPLUS -> MUL(sp, w)
    if ((m & 8) && n0->op == GGML_OP_ADD && i + 2 < cg->n_nodes) {
        const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        ggml_tensor * sp = cg->nodes[i + 1], * mu = cg->nodes[i + 2];
        const int outs[] = { i + 2 };
        const ggml_tensor * x = n0->src[0], * bias = n0->src[1];
        if (unary_is(sp, GGML_UNARY_OP_SOFTPLUS) && sp->src[0] == n0 && mu->op == GGML_OP_MUL && mu->src[0] == sp) {
            const ggml_tensor * w = mu->src[1];
            if (x->type == GGML_TYPE_F32 && x->nb[0] == 4 && ggml_nrows(x) == x->ne[1] && f32c(bias) && f32c(w) &&
                f32c(n0) && f32c(sp) && f32c(mu) && ggml_nelements(bias) == x->ne[0] && ggml_nelements(w) == x->ne[0] &&
                ggml_are_same_shape(x, mu) &&
                ggml_can_fuse_subgraph(cg, i, 3, ops, outs, 1) &&
                (ggml_is_contiguous(x) ? alias_ok({ mu }, { x }, { bias, w }) : alias_ok({ mu }, {}, { x, bias, w }))) {
                const int ne0 = x->ne[0], nr = x->ne[1];
                k_add_softplus_mul<<<blocks((int64_t) ne0 * nr), 256, 0, st>>>((const float *) x->data, (const float *) bias->data,
                    (const float *) w->data, (float *) mu->data, ne0, nr, x->nb[1] / 4);
                return 2;
            }
        }
    }

    // P5: SIGMOID(z) -> MUL(a, sig), same shapes, z may be a strided view
    if ((m & 16) && unary_is(n0, GGML_UNARY_OP_SIGMOID) && i + 1 < cg->n_nodes) {
        const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_MUL };
        ggml_tensor * mu = cg->nodes[i + 1];
        const int outs[] = { i + 1 };
        if (mu->op == GGML_OP_MUL && (mu->src[0] == n0 || mu->src[1] == n0)) {
            const bool zf = mu->src[0] == n0;
            const ggml_tensor * z = n0->src[0], * a = zf ? mu->src[1] : mu->src[0];
            if (z->type == GGML_TYPE_F32 && z->nb[0] == 4 && z->ne[3] == 1 && f32c(a) && f32c(mu) &&
                ggml_are_same_shape(z, mu) && ggml_are_same_shape(a, mu) &&
                ggml_can_fuse_subgraph(cg, i, 2, ops, outs, 1) &&
                (ggml_is_contiguous(z) ? alias_ok({ mu }, { a, z }, {}) : alias_ok({ mu }, { a }, { z }))) {
                const int64_t n = ggml_nelements(mu);
                k_sig_mul<<<blocks(n), 256, 0, st>>>((const float *) z->data, (const float *) a->data, (float *) mu->data,
                    z->ne[0], z->ne[1], (int) n, z->nb[1] / 4, z->nb[2] / 4, zf);
                return 1;
            }
        }
    }
    return 0;
}

} // namespace mxf
