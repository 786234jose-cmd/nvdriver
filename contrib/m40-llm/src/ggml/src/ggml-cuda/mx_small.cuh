#pragma once
// Faster versions of small kernels of the qwen4 step, same expressions in the same order. The old ones load one operand, wait, then
// load the next (loops with a runtime count) or index register arrays at run time, which puts them into local memory.
// needs warp_reduce_sum, warp_reduce_max (common.cuh)
namespace mxs {

// = moe_weighted_reduction_f32 for 8 experts without an expert scale
static __global__ void k_moe_sum8(const float * experts, const float * weights, float * dst, const int n_embd) {
    const int cpt = 4*blockDim.x, per = n_embd/cpt, t = blockIdx.x/per, c4 = (blockIdx.x%per)*blockDim.x + threadIdx.x;
    const float4 * e4 = (const float4 *) (experts + (int64_t) t*8*n_embd);
    float4 e[8]; float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { e[j] = e4[j*(n_embd/4) + c4]; w[j] = weights[t*8 + j]; }
    float4 s = make_float4(e[0].x * w[0], e[0].y * w[0], e[0].z * w[0], e[0].w * w[0]);
#pragma unroll
    for (int j = 1; j < 8; ++j) { s.x = fmaf(e[j].x, w[j], s.x); s.y = fmaf(e[j].y, w[j], s.y); s.z = fmaf(e[j].z, w[j], s.z); s.w = fmaf(e[j].w, w[j], s.w); } // explicit: the compiler may fuse the first product instead
    ((float4 *) (dst + (int64_t) t*n_embd))[c4] = s;
}

// = topk_moe_cuda<256, false> with softmax, 8 experts and normalized weights
static __global__ void k_topk_256_8(const float * logits, float * weights, int32_t * ids, const int n_rows, const float clamp_val, const float norm_bias, const float scale_val) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y, lane = threadIdx.x;
    float wt[8];
    if (row < n_rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { wt[i] = logits[256*row + 32*i + lane]; }
    }
    __syncthreads(); // weights and ids may alias the logits
    if (row >= n_rows) { return; }
    weights += 8*row;
    ids     += 256*row;

    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) { m = max(m, wt[i]); }
    m = warp_reduce_max<32>(m);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float v = expf(wt[i] - m); wt[i] = v; sum += v; }
    sum = warp_reduce_sum<32>(sum);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) { wt[i] *= inv; if (__isnanf(wt[i])) { wt[i] = -FLT_MAX; } }

    float wt_sum = 0.f, mine = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best = wt[0];
        int   id   = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) { const bool gt = wt[i] > best; best = gt ? wt[i] : best; id = gt ? lane + 32*i : id; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, best, o, 32);
            const int   e = __shfl_xor_sync(0xffffffffu, id,   o, 32);
            const bool take = v > best || (v == best && e < id);
            best = take ? v : best; id = take ? e : id;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { wt[i] = id == lane + 32*i ? -INFINITY : wt[i]; } // no run-time register index
        if (lane == k) { mine = best; }
        if ((id & 31) == lane) { ids[k] = id; wt_sum += best; }
    }
    wt_sum = warp_reduce_sum<32>(wt_sum);
    wt_sum = max(wt_sum, clamp_val) + norm_bias;
    const float inv_sum = 1.0f / wt_sum;
    mine *= inv_sum;
    if (lane < 8) { weights[lane] = mine * scale_val; }
}

// End of an expert layer: g = dot(gate weight, in), v = moe + shared*sigmoid(g), then dsv4_hc_post_norm_reg_f32 on v.
// 2048 columns, 256 threads with 8 columns each, one block per seg columns of one stream of one token.
template <int seg>
static __global__ void k_moe_tail(const float * gw, const float * in, const int in1, const float * moe, const float * shared, const float * residual, const int sr1, const int sr2,
        const float * post, const int sp0, const int sp1, const float * w, float * dst, const int sd1, const int sd2, float * y, const int sy1, const int sy2,
        const float gate_out, const float eps, const int n_embd) {
    constexpr int npt = seg/256;
    const int sg = blockIdx.x, is = blockIdx.y, it = blockIdx.z, tid = threadIdx.x, lane = tid%32, warp = tid/32;
    float xr[8], sh[8], rr[8], wv[npt]; float2 a[4], b[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { a[k] = ((const float2 *) gw)[k*256 + tid]; b[k] = ((const float2 *) (in + it*in1))[k*256 + tid]; }
#pragma unroll
    for (int k = 0; k < 8; ++k) { const int c = it*2048 + k*256 + tid; xr[k] = moe[c]; sh[k] = shared[c]; rr[k] = residual[is*sr1 + it*sr2 + k*256 + tid]; }
#pragma unroll
    for (int k = 0; k < npt; ++k) { wv[k] = w[is*2048 + sg*seg + k*256 + tid]; }
    const float pw = post[is*sp0 + it*sp1];

    __shared__ float red[2][8];
    // = mul_mat_vec_f<float, float, n, 256>
    float g = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { g += a[k].x*b[k].x; g += a[k].y*b[k].y; }
    g = warp_reduce_sum(g);
    if (lane == 0) { red[0][warp] = g; }
    __syncthreads();
    g = lane < 8 ? red[0][lane] : 0.0f;
    g = warp_reduce_sum(g);
    const float s = 1.0f / (1.0f + expf(-g));
#pragma unroll
    for (int k = 0; k < 8; ++k) { xr[k] = __fadd_rn(xr[k], __fmul_rn(sh[k], s)); } // = mxf::k_sig_mul_add

    // = dsv4_hc_post_norm_reg_f32, gate_scale_in = 1
    const float p = gate_out * (1.0f / (1.0f + expf(-pw)));
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { float v = xr[k] * p; v += rr[k]; ss += v * v; }
    ss = warp_reduce_sum(ss);
    if (lane == 0) { red[1][warp] = ss; }
    __syncthreads();
    ss = lane < 8 ? red[1][lane] : 0.0f;
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k/npt != sg) { continue; }
        const int c = k*256 + tid;
        float v = xr[k] * p;
        v += rr[k];
        dst[is*sd1 + it*sd2 + c] = v;
        y[is*sy1 + it*sy2 + c] = scale * v * wv[k%npt];
    }
}

} // namespace mxs
