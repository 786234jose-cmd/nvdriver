#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// W12_ARGMAX_FAST (GGML_CUDA_ARGMAX_FAST=1): LDG.E.CI.128 float4 + 2-stage split-k across all SMs.
// REG:17 STACK:0 SMEM:64 (s1); canonical lower-index tie-breaking.
template <int BLOCK_SIZE>
static __global__ __launch_bounds__(BLOCK_SIZE)
void argmax_f32_vec4_s1(
        const float * __restrict__ x,
        float * __restrict__ part_val,
        int32_t * __restrict__ part_idx,
        const int32_t ncols,
        const int32_t split_k) {
    const int32_t row = blockIdx.y;
    const int32_t sid = blockIdx.x;
    const float * rowx = x + (int64_t) row * ncols;

    float maxval = -FLT_MAX;
    int32_t argmax = -1;

    const int32_t n4 = ncols >> 2;
    const float4 * row4 = reinterpret_cast<const float4 *>(rowx);
    const int32_t stride = BLOCK_SIZE * split_k;
    for (int32_t i4 = sid * BLOCK_SIZE + threadIdx.x; i4 < n4; i4 += stride) {
        const float4 v = __ldg(row4 + i4);
        const int32_t b = i4 << 2;
        if (v.x > maxval) { maxval = v.x; argmax = b + 0; }
        if (v.y > maxval) { maxval = v.y; argmax = b + 1; }
        if (v.z > maxval) { maxval = v.z; argmax = b + 2; }
        if (v.w > maxval) { maxval = v.w; argmax = b + 3; }
    }
    const int32_t tail = n4 << 2;
    if (sid == 0 && tail + threadIdx.x < ncols) {
        const int32_t col = tail + threadIdx.x;
        const float v = __ldg(rowx + col);
        if (v > maxval) { maxval = v; argmax = col; }
    }

#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float v = ggml_cuda_shfl_xor(maxval, off, WARP_SIZE);
        const int   c = ggml_cuda_shfl_xor(argmax, off, WARP_SIZE);
        if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
            maxval = v;
            argmax = c;
        }
    }

    constexpr int NW = BLOCK_SIZE / WARP_SIZE;
    __shared__ float sm_v[NW];
    __shared__ int32_t sm_i[NW];
    const int lane = threadIdx.x % WARP_SIZE;
    const int wid  = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        sm_v[wid] = maxval;
        sm_i[wid] = argmax;
    }
    __syncthreads();
    if (wid == 0) {
        maxval = (lane < NW) ? sm_v[lane] : -FLT_MAX;
        argmax = (lane < NW) ? sm_i[lane] : -1;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float v = ggml_cuda_shfl_xor(maxval, off, WARP_SIZE);
            const int   c = ggml_cuda_shfl_xor(argmax, off, WARP_SIZE);
            if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
                maxval = v;
                argmax = c;
            }
        }
        if (lane == 0) {
            part_val[row * split_k + sid] = maxval;
            part_idx[row * split_k + sid] = argmax;
        }
    }
}

static __global__ __launch_bounds__(32)
void argmax_f32_vec4_s2(
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t * __restrict__ dst,
        const int32_t split_k) {
    const int32_t row = blockIdx.x;
    const int lane = threadIdx.x;
    float maxval = -FLT_MAX;
    int32_t argmax = -1;
    for (int32_t s = lane; s < split_k; s += WARP_SIZE) {
        const float   v = part_val[row * split_k + s];
        const int32_t c = part_idx[row * split_k + s];
        if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
            maxval = v;
            argmax = c;
        }
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float v = ggml_cuda_shfl_xor(maxval, off, WARP_SIZE);
        const int   c = ggml_cuda_shfl_xor(argmax, off, WARP_SIZE);
        if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
            maxval = v;
            argmax = c;
        }
    }
    if (lane == 0) {
        dst[row] = argmax;
    }
}

template <int BLOCK_SIZE>
static __global__ __launch_bounds__(BLOCK_SIZE)
void argmax_f32_vec4_1s(const float * __restrict__ x, int32_t * __restrict__ dst, const int32_t ncols) {
    const int32_t row = blockIdx.x;
    const float * rowx = x + (int64_t) row * ncols;
    float maxval = -FLT_MAX;
    int32_t argmax = -1;
    const int32_t n4 = ncols >> 2;
    const float4 * row4 = reinterpret_cast<const float4 *>(rowx);
    for (int32_t i4 = threadIdx.x; i4 < n4; i4 += BLOCK_SIZE) {
        const float4 v = __ldg(row4 + i4);
        const int32_t b = i4 << 2;
        if (v.x > maxval) { maxval = v.x; argmax = b + 0; }
        if (v.y > maxval) { maxval = v.y; argmax = b + 1; }
        if (v.z > maxval) { maxval = v.z; argmax = b + 2; }
        if (v.w > maxval) { maxval = v.w; argmax = b + 3; }
    }
    const int32_t tail = n4 << 2;
    if (tail + threadIdx.x < ncols) {
        const int32_t col = tail + threadIdx.x;
        const float v = __ldg(rowx + col);
        if (v > maxval) { maxval = v; argmax = col; }
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float v = ggml_cuda_shfl_xor(maxval, off, WARP_SIZE);
        const int   c = ggml_cuda_shfl_xor(argmax, off, WARP_SIZE);
        if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
            maxval = v;
            argmax = c;
        }
    }
    constexpr int NW = BLOCK_SIZE / WARP_SIZE;
    __shared__ float sm_v[NW];
    __shared__ int32_t sm_i[NW];
    const int lane = threadIdx.x % WARP_SIZE;
    const int wid  = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        sm_v[wid] = maxval;
        sm_i[wid] = argmax;
    }
    __syncthreads();
    if (wid == 0) {
        maxval = (lane < NW) ? sm_v[lane] : -FLT_MAX;
        argmax = (lane < NW) ? sm_i[lane] : -1;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float v = ggml_cuda_shfl_xor(maxval, off, WARP_SIZE);
            const int   c = ggml_cuda_shfl_xor(argmax, off, WARP_SIZE);
            if (v > maxval || (v == maxval && c >= 0 && (argmax < 0 || c < argmax))) {
                maxval = v;
                argmax = c;
            }
        }
        if (lane == 0) {
            dst[row] = argmax;
        }
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    static const int argmax_fast = getenv("GGML_CUDA_ARGMAX_FAST") ? atoi(getenv("GGML_CUDA_ARGMAX_FAST")) : 0;
    if (argmax_fast && (ne00 & 3) == 0 && (uintptr_t(src0_d) & 15) == 0 &&
            ne00 >= 16384 && ne00 <= 0x7fffffff && nrows >= 1 && nrows <= 64) {
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int32_t target_ctas = (nsm > 0 ? nsm : 24) * 2;
        int32_t split_k = (target_ctas + (int32_t) nrows - 1) / (int32_t) nrows;
        if (split_k > 32) { split_k = 32; }
        const int32_t max_k = (int32_t) ((ne00 >> 2) / 256);
        if (split_k > max_k) { split_k = max_k; }
        if (split_k >= 2) {
            const size_t n_part = (size_t) nrows * (size_t) split_k;
            ggml_cuda_pool_alloc<float>   part_v(ctx.pool(), n_part);
            ggml_cuda_pool_alloc<int32_t> part_i(ctx.pool(), n_part);
            argmax_f32_vec4_s1<256><<<dim3((unsigned) split_k, (unsigned) nrows, 1), 256, 0, stream>>>(
                src0_d, part_v.get(), part_i.get(), (int32_t) ne00, split_k);
            argmax_f32_vec4_s2<<<dim3((unsigned) nrows, 1, 1), 32, 0, stream>>>(
                part_v.get(), part_i.get(), dst_d, split_k);
            return;
        }
        argmax_f32_vec4_1s<512><<<dim3((unsigned) nrows, 1, 1), 512, 0, stream>>>(
            src0_d, dst_d, (int32_t) ne00);
        return;
    }

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
