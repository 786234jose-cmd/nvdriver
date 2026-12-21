// Exact fusions of the small elementwise chains in the qwen4 decode graph (Maxwell work).
// Each fused kernel evaluates the same float expressions as the unfused kernels, in the same order,
// with __fmul_rn/__fadd_rn so no FMA contraction changes rounding. Included from fusion.cu.
// Disable with GGML_CUDA_MXF_DISABLE=1, or single patterns with GGML_CUDA_MXF_MASK (bit per pattern).
#pragma once
#include "mx_q8reg.cuh"
#include "mx_rp.cuh"

bool ggml_cuda_mx_iq4xs_gu_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src0_up,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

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

// PF250_MISC_FUSE_V1: GGML_CUDA_MXF_VEC4=1 float4 fast paths for k_sig_mul & k_sig_mul_add
static inline bool mxf_vec4_on() {
    static const bool on = getenv("GGML_CUDA_MXF_VEC4") && atoi(getenv("GGML_CUDA_MXF_VEC4")) != 0;
    return on;
}
static inline bool mxf_al16(const void * p) { return ((uintptr_t) p & 15u) == 0u; }
static __global__ void k_sig_mul_add_vec4(
        const float * __restrict__ g, const float4 * __restrict__ b4, const float4 * __restrict__ a4,
        float4 * __restrict__ o4, const int ne0_4, const int nrows) {
    const int r = blockIdx.y;
    if (r >= nrows) return;
    const float sg = sigmoid(__ldg(&g[r]));
    const int64_t base = (int64_t) r * ne0_4;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ne0_4; c += gridDim.x * blockDim.x) {
        const float4 va = __ldg(&a4[base + c]);
        const float4 vb = __ldg(&b4[base + c]);
        o4[base + c] = make_float4(
            __fadd_rn(va.x, __fmul_rn(vb.x, sg)),
            __fadd_rn(va.y, __fmul_rn(vb.y, sg)),
            __fadd_rn(va.z, __fmul_rn(vb.z, sg)),
            __fadd_rn(va.w, __fmul_rn(vb.w, sg)));
    }
}
static __global__ void k_sig_mul_vec4_cont(
        const float4 * __restrict__ z4, const float4 * __restrict__ a4, float4 * __restrict__ o4,
        const int64_t n4, const bool z_first) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 vz = __ldg(&z4[i]);
    const float4 va = __ldg(&a4[i]);
    o4[i] = make_float4(
        z_first ? __fmul_rn(sigmoid(vz.x), va.x) : __fmul_rn(va.x, sigmoid(vz.x)),
        z_first ? __fmul_rn(sigmoid(vz.y), va.y) : __fmul_rn(va.y, sigmoid(vz.y)),
        z_first ? __fmul_rn(sigmoid(vz.z), va.z) : __fmul_rn(va.z, sigmoid(vz.z)),
        z_first ? __fmul_rn(sigmoid(vz.w), va.w) : __fmul_rn(va.w, sigmoid(vz.w)));
}
static __global__ void k_sig_mul_vec4_strided(
        const float * __restrict__ z, const float * __restrict__ a, float * __restrict__ out,
        const int ne0_4, const int ne1, const int ne2, const uint3 fd_ne0_4,
        const int64_t sz1_4, const int64_t sz2_4, const bool z_first) {
    const uint32_t n1 = (uint32_t) (ne0_4 * ne1);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;
    const uint2 dm = fast_div_modulo(idx, fd_ne0_4);
    const int64_t r1 = dm.x, j4 = dm.y;
    const float4 * a4 = reinterpret_cast<const float4 *>(a);
    float4 * o4 = reinterpret_cast<float4 *>(out);
    for (int r2 = blockIdx.y; r2 < ne2; r2 += gridDim.y) {
        const int64_t off = (int64_t) r2 * n1 + idx;
        const float4 vz = __ldg(reinterpret_cast<const float4 *>(z) + (int64_t) r2 * sz2_4 + r1 * sz1_4 + j4);
        const float4 va = __ldg(&a4[off]);
        o4[off] = make_float4(
            z_first ? __fmul_rn(sigmoid(vz.x), va.x) : __fmul_rn(va.x, sigmoid(vz.x)),
            z_first ? __fmul_rn(sigmoid(vz.y), va.y) : __fmul_rn(va.y, sigmoid(vz.y)),
            z_first ? __fmul_rn(sigmoid(vz.z), va.z) : __fmul_rn(va.z, sigmoid(vz.z)),
            z_first ? __fmul_rn(sigmoid(vz.w), va.w) : __fmul_rn(va.w, sigmoid(vz.w)));
    }
}
static inline int blocks(int64_t n) { return (int) ((n + 255) / 256); }

// PF_PLE_FUSE_OPT_V1: Opt-in fused PLE depthwise causal dilated conv1d + silu + add + add
// Controlled by GGML_CUDA_PLE_FUSE=1 (default 0 / OFF).
static bool ple_fuse_on() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_PLE_FUSE");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

// [PF_PLE_FUSE_F16_FIX_V1] Support both GGML_TYPE_F32 and GGML_TYPE_F16 ple_conv1d weights.
template <int KERN, bool W_F16>
static __device__ __forceinline__ float ple_conv_dot(
        const float * __restrict__ p_row, const void * __restrict__ w,
        const int64_t c, const int kern, const int dil) {
    if constexpr (KERN == 4) {
        if constexpr (W_F16) {
            const uint2 wv = __ldg(reinterpret_cast<const uint2 *>(static_cast<const half *>(w) + c * 4));
            const float2 w01 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
            const float2 w23 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
            return w01.x * __ldg(&p_row[0])
                 + w01.y * __ldg(&p_row[dil])
                 + w23.x * __ldg(&p_row[2 * dil])
                 + w23.y * __ldg(&p_row[3 * dil]);
        } else {
            const float4 wv = __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(w) + c * 4));
            return wv.x * __ldg(&p_row[0])
                 + wv.y * __ldg(&p_row[dil])
                 + wv.z * __ldg(&p_row[2 * dil])
                 + wv.w * __ldg(&p_row[3 * dil]);
        }
    } else {
        float acc = 0.0f;
        if constexpr (W_F16) {
            const unsigned short * w_row = static_cast<const unsigned short *>(w) + c * kern;
            for (int k = 0; k < kern; ++k) {
                const unsigned short wh = __ldg(&w_row[k]);
                acc += __half2float(*reinterpret_cast<const half *>(&wh)) * __ldg(&p_row[k * dil]);
            }
        } else {
            const float * w_row = static_cast<const float *>(w) + c * kern;
            for (int k = 0; k < kern; ++k) {
                acc += __ldg(&w_row[k]) * __ldg(&p_row[k * dil]);
            }
        }
        return acc;
    }
}

template <int KERN, bool W_F16>
static __global__ void k_ple_conv_silu_add_1d(
        const float * __restrict__ padded, const void * __restrict__ w,
        const float * __restrict__ gated, const float * __restrict__ hidden, float * __restrict__ out,
        const int64_t hc_dim, const int64_t n_seq_tokens, const int64_t L,
        const int kern, const int dil, const int64_t n_total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }
    const int64_t c  = idx % hc_dim;
    const int64_t ts = idx / hc_dim;
    const int64_t t  = ts % n_seq_tokens;
    const int64_t s  = ts / n_seq_tokens;
    const float * p_row = padded + (s * hc_dim + c) * L + t;
    const float acc = ple_conv_dot<KERN, W_F16>(p_row, w, c, kern, dil);
    const float cv = ggml_cuda_op_silu_single(acc);
    out[idx] = hidden[idx] + (gated[idx] + cv);
}

// Tiled prefill kernel: coalesced reads along t from padded [L, hc_dim, n_seqs],
// bank-conflict-free smem[32][33] transpose, coalesced read/write along c for gated/hidden/out.
template <int KERN, bool W_F16>
static __global__ void k_ple_conv_silu_add_tiled(
        const float * __restrict__ padded, const void * __restrict__ w,
        const float * __restrict__ gated, const float * __restrict__ hidden, float * __restrict__ out,
        const int64_t hc_dim, const int64_t n_seq_tokens, const int64_t L,
        const int kern, const int dil) {
    __shared__ float smem[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t t0 = (int64_t) blockIdx.x * 32;
    const int64_t c0 = (int64_t) blockIdx.y * 32;
    const int64_t s  = (int64_t) blockIdx.z;

    const int64_t t_in = t0 + tx;
    if (t_in < n_seq_tokens) {
#pragma unroll
        for (int ci = ty; ci < 32; ci += 8) {
            const int64_t c_in = c0 + ci;
            if (c_in < hc_dim) {
                const float * p_row = padded + (s * hc_dim + c_in) * L + t_in;
                const float acc = ple_conv_dot<KERN, W_F16>(p_row, w, c_in, kern, dil);
                smem[tx][ci] = ggml_cuda_op_silu_single(acc);
            }
        }
    }
    __syncthreads();

    const int64_t c_out = c0 + tx;
    if (c_out < hc_dim) {
#pragma unroll
        for (int ti = ty; ti < 32; ti += 8) {
            const int64_t t_out = t0 + ti;
            if (t_out < n_seq_tokens) {
                const int64_t idx = (s * n_seq_tokens + t_out) * hc_dim + c_out;
                out[idx] = hidden[idx] + (gated[idx] + smem[ti][tx]);
            }
        }
    }
}

struct ple_conv_match {
    int end;
    const ggml_tensor * padded;
    const ggml_tensor * w;
    const ggml_tensor * gated;
    const ggml_tensor * hidden;
    ggml_tensor * out;
    int kern;
    int dil;
    int64_t hc_dim;
    int64_t n_seq_tokens;
    int64_t n_seqs;
    bool w_f16;
};

static bool match_ple_conv_silu_add(const ggml_cgraph * cg, const int i, ple_conv_match & m) {
    const ggml_tensor * im = cg->nodes[i];
    if (im->op != GGML_OP_IM2COL || im->type != GGML_TYPE_F32) {
        return false;
    }
    int32_t params[7];
    memcpy(params, im->op_params, sizeof(params));
    const int s0 = params[0], p0 = params[2], d0 = params[4], is_2d = params[6];
    if (s0 != 1 || p0 != 0 || d0 < 1 || is_2d != 0) {
        return false;
    }
    const ggml_tensor * kshape  = im->src[0];
    const ggml_tensor * padded2 = im->src[1];
    if (!kshape || !padded2 || padded2->op != GGML_OP_RESHAPE || !padded2->src[0] ||
        kshape->ne[1] != 1 || kshape->ne[2] != 1 || kshape->ne[3] != 1 ||
        padded2->type != GGML_TYPE_F32 || padded2->ne[1] != 1 || padded2->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * padded = padded2->src[0];
    const int64_t kern         = kshape->ne[0];
    const int64_t dil          = d0;
    const int64_t hc_dim       = padded->ne[1];
    const int64_t n_seqs       = padded->ne[2];
    const int64_t n_seq_tokens = im->ne[1];
    if (kern < 1 || kern > 16 || hc_dim < 1 || n_seqs < 1 || n_seq_tokens < 1 ||
        padded->type != GGML_TYPE_F32 || padded->ne[3] != 1 || !ggml_is_contiguous(padded) ||
        padded->ne[0] != (kern - 1) * dil + n_seq_tokens || padded2->ne[2] != hc_dim * n_seqs ||
        im->ne[0] != kern || im->ne[2] != hc_dim * n_seqs || im->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * y = nullptr, * cont = nullptr, * silu = nullptr, * add1 = nullptr;
    ggml_tensor * add2 = nullptr;
    const ggml_tensor * w = nullptr, * gated = nullptr, * hidden = nullptr;
    int stage = 0;
    int end = -1;
    const int limit = std::min(cg->n_nodes, i + 20);
    for (int j = i + 1; j < limit; ++j) {
        ggml_tensor * n = cg->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return false;
            }
            continue;
        }
        if (stage < 4 && (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        if (stage == 0) {
            if (n->op != GGML_OP_MUL_MAT || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) ||
                ggml_get_src_scale(n, 0) != nullptr) {
                return false;
            }
            const ggml_tensor * nw = n->src[0];
            const ggml_tensor * nx = n->src[1];
            if (!nw || !nx || (nw->type != GGML_TYPE_F32 && nw->type != GGML_TYPE_F16) || !ggml_is_contiguous(nw) ||
                nw->ne[0] != kern || nw->ne[1] != 1 || nw->ne[2] != hc_dim || nw->ne[3] != 1 ||
                nx->op != GGML_OP_RESHAPE || nx->src[0] != im ||
                nx->ne[0] != kern || nx->ne[1] != n_seq_tokens || nx->ne[2] != hc_dim || nx->ne[3] != n_seqs ||
                n->ne[0] != 1 || n->ne[1] != n_seq_tokens || n->ne[2] != hc_dim || n->ne[3] != n_seqs) {
                return false;
            }
            w = nw;
            y = n;
            stage = 1;
        } else if (stage == 1) {
            if (n->op != GGML_OP_CONT || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            const ggml_tensor * perm = n->src[0];
            if (!perm || perm->op != GGML_OP_PERMUTE || perm->src[0] != y ||
                perm->ne[0] != hc_dim || perm->ne[1] != n_seq_tokens || perm->ne[2] != 1 || perm->ne[3] != n_seqs ||
                perm->nb[0] != y->nb[2] || perm->nb[1] != y->nb[1] || perm->nb[2] != y->nb[0] || perm->nb[3] != y->nb[3]) {
                return false;
            }
            cont = n;
            stage = 2;
        } else if (stage == 2) {
            if (n->op != GGML_OP_UNARY || ggml_get_unary_op(n) != GGML_UNARY_OP_SILU ||
                n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            const ggml_tensor * rc = n->src[0];
            if (rc != cont && !(rc && rc->op == GGML_OP_RESHAPE && rc->src[0] == cont)) {
                return false;
            }
            if (n->ne[0] != hc_dim || n->ne[1] != n_seq_tokens || n->ne[2] != n_seqs || n->ne[3] != 1) {
                return false;
            }
            silu = n;
            stage = 3;
        } else if (stage == 3) {
            if (n->op != GGML_OP_ADD || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            const ggml_tensor * s0_t = n->src[0];
            const ggml_tensor * s1_t = n->src[1];
            auto is_silu_out = [&](const ggml_tensor * t) {
                return t == silu || (t && t->op == GGML_OP_RESHAPE && t->src[0] == silu);
            };
            const ggml_tensor * g = is_silu_out(s0_t) ? s1_t : is_silu_out(s1_t) ? s0_t : nullptr;
            if (!g || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) ||
                !ggml_are_same_shape(g, n) || ggml_nelements(n) != hc_dim * n_seq_tokens * n_seqs) {
                return false;
            }
            gated = g;
            add1  = n;
            stage = 4;
        } else {
            if (n->op != GGML_OP_ADD || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            const ggml_tensor * h = n->src[0] == add1 ? n->src[1] : n->src[1] == add1 ? n->src[0] : nullptr;
            if (!h || h->type != GGML_TYPE_F32 || !ggml_is_contiguous(h) ||
                !ggml_are_same_shape(h, n) || !ggml_are_same_shape(add1, n)) {
                return false;
            }
            hidden = h;
            add2   = n;
            end    = j;
            break;
        }
    }
    if (end < 0) {
        return false;
    }

    for (int j = i; j < end; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        int uses = 0;
        for (int k = j + 1; k <= end; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cg->nodes[k]->src[s] == n;
            }
        }
        if (uses != ggml_node_get_use_count(cg, j)) {
            return false;
        }
    }

    m = { end, padded, w, gated, hidden, add2, (int) kern, (int) dil, hc_dim, n_seq_tokens, n_seqs, w->type == GGML_TYPE_F16 };
    return true;
}

static void add_ple_conv_deps(ggml_cgraph * cg, ggml_backend_graph_optimize_params * params) {
    if (!ple_fuse_on()) {
        return;
    }
    for (int i = 0; i < cg->n_nodes; ++i) {
        ple_conv_match m;
        if (cg->nodes[i]->op == GGML_OP_IM2COL && match_ple_conv_silu_add(cg, i, m)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.padded), m.out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.w),      m.out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.gated),  m.out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.hidden), m.out);
            i = m.end;
        }
    }
}

static int try_fuse_ple_conv(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    if (!ple_fuse_on() || cg->nodes[i]->op != GGML_OP_IM2COL) {
        return 0;
    }
    ple_conv_match m;
    if (!match_ple_conv_silu_add(cg, i, m)) {
        return 0;
    }
    if (!alias_ok({ m.out }, { m.hidden, m.gated }, { m.padded, m.w })) {
        return 0;
    }
    const int64_t L       = (int64_t) (m.kern - 1) * m.dil + m.n_seq_tokens;
    const int64_t n_total = m.hc_dim * m.n_seq_tokens * m.n_seqs;
    const uintptr_t w_align = m.w_f16 ? 7u : 15u;
    const bool w_k4_vec     = (m.kern == 4) && (((uintptr_t) m.w->data & w_align) == 0);
    cudaStream_t st = ctx->stream();
    const int64_t gx = (m.n_seq_tokens + 31) / 32;
    const int64_t gy = (m.hc_dim + 31) / 32;
    auto launch_1d = [&](auto kern_tag, auto f16_tag) {
        k_ple_conv_silu_add_1d<decltype(kern_tag)::value, decltype(f16_tag)::value><<<blocks(n_total), 256, 0, st>>>(
            (const float *) m.padded->data, m.w->data,
            (const float *) m.gated->data, (const float *) m.hidden->data,
            (float *) m.out->data, m.hc_dim, m.n_seq_tokens, L, m.kern, m.dil, n_total);
    };
    auto launch_tiled = [&](auto kern_tag, auto f16_tag) {
        dim3 grid((unsigned) gx, (unsigned) gy, (unsigned) m.n_seqs);
        dim3 blk(32, 8);
        k_ple_conv_silu_add_tiled<decltype(kern_tag)::value, decltype(f16_tag)::value><<<grid, blk, 0, st>>>(
            (const float *) m.padded->data, m.w->data,
            (const float *) m.gated->data, (const float *) m.hidden->data,
            (float *) m.out->data, m.hc_dim, m.n_seq_tokens, L, m.kern, m.dil);
    };
    if (m.n_seq_tokens <= 4 || gx > 65535 || gy > 65535 || m.n_seqs > 65535) {
        if (m.w_f16) { if (w_k4_vec) launch_1d(std::integral_constant<int, 4>{}, std::true_type{});  else launch_1d(std::integral_constant<int, 0>{}, std::true_type{});  }
        else         { if (w_k4_vec) launch_1d(std::integral_constant<int, 4>{}, std::false_type{}); else launch_1d(std::integral_constant<int, 0>{}, std::false_type{}); }
    } else {
        if (m.w_f16) { if (w_k4_vec) launch_tiled(std::integral_constant<int, 4>{}, std::true_type{});  else launch_tiled(std::integral_constant<int, 0>{}, std::true_type{});  }
        else         { if (w_k4_vec) launch_tiled(std::integral_constant<int, 4>{}, std::false_type{}); else launch_tiled(std::integral_constant<int, 0>{}, std::false_type{}); }
    }
    return m.end - i;
}

static int try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    if (int n = try_fuse_ple_conv(ctx, cg, i)) {
        return n;
    }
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
            (ggml_cuda_hc_lo_rp_mul_mat_scale_silu(*ctx, n0, sc, si) || ggml_cuda_q8reg_mul_mat_scale_silu(*ctx, n0, sc, si))) {
            return 3;
        }
    }

    // P7 (Wave 9, GGML_CUDA_HC_UP_FAST=1): MUL_MAT(hc_up Q6_K [256x8192]) -> [VIEW/RESHAPE]* -> DSV4_HC_PRE.
    // Anchors on MUL_MAT(hc_up) so it never collides with P6 (which ends at SILU right before hc_up).
    if ((m & 64) && n0->op == GGML_OP_MUL_MAT && n0->src[0]->type == GGML_TYPE_Q6_K &&
        n0->src[0]->ne[0] == 256 && n0->src[0]->ne[1] == 8192 && !ggml_get_src_scale(n0, 0)) {
        int p = i + 1;
        while (p < cg->n_nodes && p <= i + 3 &&
               (cg->nodes[p]->op == GGML_OP_RESHAPE || cg->nodes[p]->op == GGML_OP_VIEW ||
                cg->nodes[p]->op == GGML_OP_TRANSPOSE || cg->nodes[p]->op == GGML_OP_PERMUTE)) {
            ++p;
        }
        if (p < cg->n_nodes && cg->nodes[p]->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(cg->nodes[p], 1) != 0) {
            ggml_tensor * pre = cg->nodes[p];
            const ggml_tensor * g = pre->src[1];
            while (g != n0 && g->op == GGML_OP_RESHAPE) {
                g = g->src[0];
            }
            if (g == n0 && pre->src[1]->ne[0] == 2048 && pre->src[1]->ne[1] == 4 &&
                pre->src[1]->ne[2] == n0->src[1]->ne[1] && pre->src[1]->ne[3] == 1 && ggml_is_contiguous(pre->src[1]) &&
                ggml_is_contiguous(n0) && f32c(pre->src[1]) && f32c(pre)) {
                ggml_op ops[5];
                const int n_nodes = p - i + 1;
                for (int k = 0; k < n_nodes; ++k) { ops[k] = cg->nodes[i + k]->op; }
                const int outs1[] = { p };
                const int outs2[] = { i, p };
                const bool dead_gate = ggml_can_fuse_subgraph(cg, i, n_nodes, ops, outs1, 1) &&
                                       alias_ok({ pre }, {}, { n0->src[0], n0->src[1], pre->src[0] });
                const bool live_gate = !dead_gate &&
                                       ggml_can_fuse_subgraph(cg, i, n_nodes, ops, outs2, 2) &&
                                       alias_ok({ n0, pre }, {}, { n0->src[0], n0->src[1], pre->src[0] });
                if ((dead_gate || live_gate) && ggml_cuda_hc_up_q6_mul_mat_pre(*ctx, n0, pre, !dead_gate)) {
                    return p - i;
                }
            }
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
                if (mxf_vec4_on() && (ne0 % 4) == 0 && nr <= 65535 &&
                        mxf_al16(b->data) && mxf_al16(a->data) && mxf_al16(ad->data)) {
                    const int ne0_4 = ne0 / 4;
                    const unsigned int gx = (unsigned int) ((ne0_4 + 127) / 128);
                    k_sig_mul_add_vec4<<<dim3(gx, (unsigned int) nr, 1), 128, 0, st>>>(
                        (const float *) g->data, (const float4 *) b->data,
                        (const float4 *) a->data, (float4 *) ad->data, ne0_4, nr);
                } else {
                    k_sig_mul_add<<<blocks((int64_t) ne0 * nr), 256, 0, st>>>((const float *) g->data, (const float *) b->data,
                        (const float *) a->data, (float *) ad->data, ne0, nr);
                }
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
                if (mxf_vec4_on() && (z->ne[0] % 4) == 0 &&
                        mxf_al16(z->data) && mxf_al16(a->data) && mxf_al16(mu->data)) {
                    if (ggml_is_contiguous(z)) {
                        const int64_t n4 = n / 4;
                        k_sig_mul_vec4_cont<<<blocks(n4), 256, 0, st>>>(
                            (const float4 *) z->data, (const float4 *) a->data, (float4 *) mu->data, n4, zf);
                    } else if ((z->nb[1] % 16) == 0 && (z->nb[2] % 16) == 0 && (z->ne[0] / 4) * z->ne[1] <= (int64_t) UINT32_MAX) {
                        const int ne0_4 = (int) (z->ne[0] / 4);
                        const int n1 = ne0_4 * (int) z->ne[1];
                        const unsigned int gy = (unsigned int) (z->ne[2] < 65535 ? z->ne[2] : 65535);
                        k_sig_mul_vec4_strided<<<dim3((unsigned int) blocks(n1), gy, 1), 256, 0, st>>>(
                            (const float *) z->data, (const float *) a->data, (float *) mu->data,
                            ne0_4, (int) z->ne[1], (int) z->ne[2], init_fastdiv_values((uint32_t) ne0_4),
                            (int64_t) (z->nb[1] / 16), (int64_t) (z->nb[2] / 16), zf);
                    } else {
                        k_sig_mul<<<blocks(n), 256, 0, st>>>((const float *) z->data, (const float *) a->data, (float *) mu->data,
                            z->ne[0], z->ne[1], (int) n, z->nb[1] / 4, z->nb[2] / 4, zf);
                    }
                } else {
                    k_sig_mul<<<blocks(n), 256, 0, st>>>((const float *) z->data, (const float *) a->data, (float *) mu->data,
                        z->ne[0], z->ne[1], (int) n, z->nb[1] / 4, z->nb[2] / 4, zf);
                }
                return 1;
            }
        }
    }

    // P8 (Wave 10/11, W10_IQ4XS_Q81_M5 / W11 dedup, GGML_CUDA_IQ4XS_FAST=3|5|6|7|8): {MUL_MAT_ID(up), MUL_MAT_ID(gate)} -> GLU(SWIGLU)
    // in either gate/up order. Bypasses fusion.cu:165 (cc < VOLTA) strictly for IQ4_XS K=2048.
    if ((m & 128) && n0->op == GGML_OP_MUL_MAT_ID && i + 2 < cg->n_nodes &&
        ctx->stream_context().concurrent_events.empty()) {
        static const int iq4xs_mode = getenv("GGML_CUDA_IQ4XS_FAST") ? atoi(getenv("GGML_CUDA_IQ4XS_FAST")) : 0;
        if (iq4xs_mode == 3 || iq4xs_mode == 5 || iq4xs_mode == 6 || iq4xs_mode == 7 || iq4xs_mode == 8) {
            ggml_tensor * n1  = cg->nodes[i + 1];
            ggml_tensor * glu = cg->nodes[i + 2];
            if (n1->op == GGML_OP_MUL_MAT_ID && glu->op == GGML_OP_GLU &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                ggml_get_op_params_i32(glu, 1) == 0) {
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool order_ok = (gate == n0 && up == n1) || (gate == n1 && up == n0);
                if (order_ok &&
                    !ggml_get_src_scale(gate, 0) && !ggml_get_src_scale(up, 0) &&
                    up->src[1] == gate->src[1] && up->src[2] == gate->src[2] &&
                    gate->src[0]->type == GGML_TYPE_IQ4_XS && up->src[0]->type == GGML_TYPE_IQ4_XS) {
                    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
                    const int outs[]    = { i + 2 };
                    if (ggml_can_fuse_subgraph(cg, i, 3, ops, outs, 1) &&
                        alias_ok({ glu }, {}, { gate->src[0], up->src[0], up->src[1], up->src[2] }) &&
                        ggml_cuda_mx_iq4xs_gu_swiglu(*ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu)) {
                        return 2;
                    }
                }
            }
        }
    }
    return 0;
}

} // namespace mxf
