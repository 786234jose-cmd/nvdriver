#pragma once
// Everything between the qkv matmul and the recurrent state update of one delta-net layer, in one launch (see gdn_pre.cuh).
// One warp per head row of 128 channels: rows [0, Hk) are q, [Hk, 2*Hk) are k, the next Hv are v. A lane owns 4 neighbouring
// channels, the same split as rms_norm_f32<float, 32, 1, true>, so sums and roundings are those of the separate kernels.
// The last block does the gates, the betas and the copy of the pending gates/betas.
// needs ggml_cuda_op_silu_single (unary.cuh) and warp_reduce_sum (common.cuh)
#define GDN_PRE_MAX_T    8
#define GDN_PRE_MAX_PEND 9

struct gdn_pre_args {
    const float *   hist;  // conv history row [C, n_hist]
    const int32_t * rep;   // the 3 history columns in front of the new tokens
    const float *   x;     // new tokens [C, T], x_t floats per token
    const float *   w;     // conv weight [4, C]
    float *         hd;    // history store [C, n_dst]: the last n_dst of the 3 + T columns (may be hist itself)
    const float *   ck, * cv, * cgb;       // pending inputs of all cells
    const int32_t * idk, * idv, * idgb;    // cell to read
    int64_t         ck1, cv1, cgb1;        // floats per cell
    float *         pk, * pv, * pgb;       // copies read by the state update
    float *         q, * k, * v;           // q, k packed [128, Hk, T]; v has C floats per token
    const float *   alpha, * beta, * dt, * a;
    float *         g, * b;                // packed [Hv, T]
    int64_t         x_t, al_t, be_h, be_t;
    int             C, Hk, Hv, n_pend, n_dst, ncols;
    float           eps, scale;
};

template <int T>
static __global__ void k_gdn_pre(const gdn_pre_args p) {
    const int lane = threadIdx.x, row = blockIdx.x;

    if (row == 2*p.Hk + p.Hv) {
        // g and b may reuse the memory of alpha/beta: every lane reads all its inputs before any lane writes
        float al[T], be[T], gb[2*GDN_PRE_MAX_PEND];
        const bool   on  = lane < p.Hv;
        const int    n   = 2*p.n_pend;
        const float * src = p.cgb + p.idgb[0]*p.cgb1 + lane;
        if (on) {
#pragma unroll
            for (int t = 0; t < T; ++t) { al[t] = p.alpha[t*p.al_t + lane]; be[t] = p.beta[t*p.be_t + lane*p.be_h]; }
#pragma unroll
            for (int j = 0; j < 2*GDN_PRE_MAX_PEND; ++j) { if (j < n) { gb[j] = src[j*p.Hv]; } }
        }
        __syncthreads();
        if (on) {
            const float bias = p.dt[lane], mul = p.a[lane];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float s = __fadd_rn(al[t], bias);
                p.g[t*p.Hv + lane] = __fmul_rn((s > 20.0f) ? s : log1pf(expf(s)), mul); // = mxf::k_add_softplus_mul
                p.b[t*p.Hv + lane] = 1.0f / (1.0f + expf(-be[t]));                      // = op_sigmoid
            }
#pragma unroll
            for (int j = 0; j < 2*GDN_PRE_MAX_PEND; ++j) { if (j < n) { p.pgb[j*p.Hv + lane] = gb[j]; } }
        }
        return;
    }

    const int  C4  = p.C/4, c4 = row*32 + lane; // float4 units
    const bool isv = row >= 2*p.Hk;

    float4 x[3 + T];
#pragma unroll
    for (int j = 0; j < 3; ++j) { x[j] = ((const float4 *) p.hist)[int64_t(p.rep[j])*C4 + c4]; }
#pragma unroll
    for (int t = 0; t < T; ++t) { x[3 + t] = ((const float4 *) (p.x + t*p.x_t))[c4]; }

    float4 w[4]; // the 4 taps of each of the 4 channels
#pragma unroll
    for (int c = 0; c < 4; ++c) { w[c] = ((const float4 *) p.w)[4*c4 + c]; }

    // all history reads are done: the store may go to the same cell
#pragma unroll
    for (int j = 0; j < 3 + T; ++j) {
        const int d = j - (3 + T - p.n_dst);
        if (d >= 0) { ((float4 *) p.hd)[d*C4 + c4] = x[j]; }
    }

    // pending k and v of this row
    if (row >= p.Hk) {
        const int      r4  = (isv ? row - 2*p.Hk : row - p.Hk)*32 + lane;
        const int      n4  = (isv ? p.Hv : p.Hk)*32;
        const float4 * src = (const float4 *) (isv ? p.cv + p.idv[0]*p.cv1 : p.ck + p.idk[0]*p.ck1) + r4;
        float4 *       dst = (float4 *) (isv ? p.pv : p.pk) + r4;
#pragma unroll 3
        for (int j = 0; j < p.n_pend; ++j) { dst[j*n4] = src[j*n4]; }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        // = ssm_conv_f32 with silu, oldest column first
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s.x += x[t].x*w[0].x; s.x += x[t + 1].x*w[0].y; s.x += x[t + 2].x*w[0].z; s.x += x[t + 3].x*w[0].w;
        s.y += x[t].y*w[1].x; s.y += x[t + 1].y*w[1].y; s.y += x[t + 2].y*w[1].z; s.y += x[t + 3].y*w[1].w;
        s.z += x[t].z*w[2].x; s.z += x[t + 1].z*w[2].y; s.z += x[t + 2].z*w[2].z; s.z += x[t + 3].z*w[2].w;
        s.w += x[t].w*w[3].x; s.w += x[t + 1].w*w[3].y; s.w += x[t + 2].w*w[3].z; s.w += x[t + 3].w*w[3].w;
        s.x = ggml_cuda_op_silu_single(s.x); s.y = ggml_cuda_op_silu_single(s.y);
        s.z = ggml_cuda_op_silu_single(s.z); s.w = ggml_cuda_op_silu_single(s.w);
        if (isv) {
            ((float4 *) p.v)[t*C4 + (row - 2*p.Hk)*32 + lane] = s;
        } else {
            // = rms_norm_f32 with scale
            float tmp = 0.0f;
            tmp += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
            tmp = warp_reduce_sum(tmp);
            const float sc = rsqrtf(tmp / p.ncols + p.eps);
            float4 r = make_float4(sc*s.x, sc*s.y, sc*s.z, sc*s.w);
            r.x *= p.scale; r.y *= p.scale; r.z *= p.scale; r.w *= p.scale;
            const bool isk = row >= p.Hk;
            ((float4 *) (isk ? p.k : p.q))[(t*p.Hk + (isk ? row - p.Hk : row))*32 + lane] = r;
        }
    }
}

// Fast opt-in variant (GGML_CUDA_GDN_PRE_FAST=1): one warp per token (dim3(32, T)), shared hist/x
// staging (single global load per column, T==2-safe), no dead gb[18] staging (gdn_pre_match.cuh:153-158),
// __ldg only on non-aliased inputs, fast softplus/rcp.approx (max abs ~1e-6 vs f64 ref), REG=48 STACK=0.
static __device__ __forceinline__ float gdn_fast_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float gdn_fast_softplus(float s) {
    if (s > 20.0f) { return s; }
    const float e = __expf(s);
    return (s < -9.0f) ? fmaf(-0.5f * e, e, e) : __logf(1.0f + e);
}

static __device__ __forceinline__ float gdn_fast_sigmoid(float x) {
    return gdn_fast_rcp(1.0f + __expf(-x));
}

static __device__ __forceinline__ float gdn_fast_silu(float x) {
    return x * gdn_fast_rcp(1.0f + __expf(-x));
}

template <int T>
static __global__ void k_gdn_pre_fast(const gdn_pre_args p) {
    const int lane = threadIdx.x, ty = threadIdx.y, row = blockIdx.x;

    if (row == 2*p.Hk + p.Hv) {
        const bool on = lane < p.Hv;
        float al = 0.0f, be = 0.0f;
        if (on) {
            // alpha/beta may alias g/b: keep normal loads before barrier
            al = p.alpha[ty*p.al_t + lane];
            be = p.beta[ty*p.be_t + lane*p.be_h];
        }
        if constexpr (T > 1) { __syncthreads(); } else { __syncwarp(); }
        if (on) {
            const float bias = __ldg(p.dt + lane), mul = __ldg(p.a + lane);
            const float s = __fadd_rn(al, bias);
            p.g[ty*p.Hv + lane] = __fmul_rn(gdn_fast_softplus(s), mul);
            p.b[ty*p.Hv + lane] = gdn_fast_sigmoid(be);
            // pend[2] never aliases alpha/beta/g/b/cgb/idgb (gdn_pre_match.cuh:153-158)
            const int n = 2*p.n_pend;
            const float * src = p.cgb + __ldg(p.idgb)*p.cgb1 + lane;
            for (int j = ty; j < n; j += T) { p.pgb[j*p.Hv + lane] = __ldg(src + j*p.Hv); }
        }
        return;
    }

    const int C4 = p.C/4, c4 = row*32 + lane;
    const bool isv = row >= 2*p.Hk;
    const int base_d = 3 + T - p.n_dst;

    float4 x0, x1, x2, x3;
    if constexpr (T == 1) {
        x0 = ((const float4 *) p.hist)[int64_t(__ldg(p.rep + 0))*C4 + c4];
        x1 = ((const float4 *) p.hist)[int64_t(__ldg(p.rep + 1))*C4 + c4];
        x2 = ((const float4 *) p.hist)[int64_t(__ldg(p.rep + 2))*C4 + c4];
        x3 = ((const float4 *) p.x)[c4];
        if (0 >= base_d) { ((float4 *) p.hd)[(0 - base_d)*C4 + c4] = x0; }
        if (1 >= base_d) { ((float4 *) p.hd)[(1 - base_d)*C4 + c4] = x1; }
        if (2 >= base_d) { ((float4 *) p.hd)[(2 - base_d)*C4 + c4] = x2; }
        if (3 >= base_d) { ((float4 *) p.hd)[(3 - base_d)*C4 + c4] = x3; }
    } else {
        __shared__ float4 sm_x[3 + T][32];
        const float4 xt = ((const float4 *) (p.x + ty*p.x_t))[c4];
        sm_x[3 + ty][lane] = xt;
        // hist may alias hd: normal load + barrier before hd store; strided loop covers j=0..2 for T==2
        for (int j = ty; j < 3; j += T) {
            sm_x[j][lane] = ((const float4 *) p.hist)[int64_t(__ldg(p.rep + j))*C4 + c4];
        }
        __syncthreads();
        for (int j = ty; j < 3; j += T) {
            if (j >= base_d) { ((float4 *) p.hd)[(j - base_d)*C4 + c4] = sm_x[j][lane]; }
        }
        if (ty + 3 >= base_d) { ((float4 *) p.hd)[(ty + 3 - base_d)*C4 + c4] = xt; }
        x0 = sm_x[ty + 0][lane];
        x1 = sm_x[ty + 1][lane];
        x2 = sm_x[ty + 2][lane];
        x3 = xt;
    }

    if (row >= p.Hk) {
        const int r4 = (isv ? row - 2*p.Hk : row - p.Hk)*32 + lane;
        const int n4 = (isv ? p.Hv : p.Hk)*32;
        const float4 * src = (const float4 *) (isv ? p.cv + __ldg(p.idv)*p.cv1 : p.ck + __ldg(p.idk)*p.ck1) + r4;
        float4 * dst = (float4 *) (isv ? p.pv : p.pk) + r4;
        for (int j = ty; j < p.n_pend; j += T) { dst[j*n4] = __ldg(src + j*n4); }
    }

    float4 w[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) { w[c] = __ldg(((const float4 *) p.w) + 4*c4 + c); }

    float4 s;
    s.x = fmaf(x3.x, w[0].w, fmaf(x2.x, w[0].z, fmaf(x1.x, w[0].y, x0.x*w[0].x)));
    s.y = fmaf(x3.y, w[1].w, fmaf(x2.y, w[1].z, fmaf(x1.y, w[1].y, x0.y*w[1].x)));
    s.z = fmaf(x3.z, w[2].w, fmaf(x2.z, w[2].z, fmaf(x1.z, w[2].y, x0.z*w[2].x)));
    s.w = fmaf(x3.w, w[3].w, fmaf(x2.w, w[3].z, fmaf(x1.w, w[3].y, x0.w*w[3].x)));
    s.x = gdn_fast_silu(s.x); s.y = gdn_fast_silu(s.y);
    s.z = gdn_fast_silu(s.z); s.w = gdn_fast_silu(s.w);
    if (isv) {
        ((float4 *) p.v)[ty*C4 + (row - 2*p.Hk)*32 + lane] = s;
    } else {
        float tmp = warp_reduce_sum(s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w);
        const float inv_ncols = (p.ncols == 128) ? (1.0f / 128.0f) : gdn_fast_rcp((float) p.ncols);
        const float sc = rsqrtf(tmp * inv_ncols + p.eps) * p.scale;
        const bool isk = row >= p.Hk;
        ((float4 *) (isk ? p.k : p.q))[(ty*p.Hk + (isk ? row - p.Hk : row))*32 + lane] = make_float4(sc*s.x, sc*s.y, sc*s.z, sc*s.w);
    }
}

static void gdn_pre_launch(const gdn_pre_args & a, const int T, cudaStream_t stream, const bool fast = false) {
    const int blocks = 2*a.Hk + a.Hv + 1;
    if (fast) {
        switch (T) {
            case 1: k_gdn_pre_fast<1><<<blocks, dim3(32, 1), 0, stream>>>(a); break;
            case 2: k_gdn_pre_fast<2><<<blocks, dim3(32, 2), 0, stream>>>(a); break;
            case 3: k_gdn_pre_fast<3><<<blocks, dim3(32, 3), 0, stream>>>(a); break;
            case 4: k_gdn_pre_fast<4><<<blocks, dim3(32, 4), 0, stream>>>(a); break;
            case 5: k_gdn_pre_fast<5><<<blocks, dim3(32, 5), 0, stream>>>(a); break;
            case 6: k_gdn_pre_fast<6><<<blocks, dim3(32, 6), 0, stream>>>(a); break;
            case 7: k_gdn_pre_fast<7><<<blocks, dim3(32, 7), 0, stream>>>(a); break;
            case 8: k_gdn_pre_fast<8><<<blocks, dim3(32, 8), 0, stream>>>(a); break;
            default: break; // the matcher only accepts 1 to 8
        }
        return;
    }
    switch (T) {
        case 1: k_gdn_pre<1><<<blocks, 32, 0, stream>>>(a); break;
        case 2: k_gdn_pre<2><<<blocks, 32, 0, stream>>>(a); break;
        case 3: k_gdn_pre<3><<<blocks, 32, 0, stream>>>(a); break;
        case 4: k_gdn_pre<4><<<blocks, 32, 0, stream>>>(a); break;
        case 5: k_gdn_pre<5><<<blocks, 32, 0, stream>>>(a); break;
        case 6: k_gdn_pre<6><<<blocks, 32, 0, stream>>>(a); break;
        case 7: k_gdn_pre<7><<<blocks, 32, 0, stream>>>(a); break;
        case 8: k_gdn_pre<8><<<blocks, 32, 0, stream>>>(a); break;
        default: break; // the matcher only accepts 1 to 8
    }
}
