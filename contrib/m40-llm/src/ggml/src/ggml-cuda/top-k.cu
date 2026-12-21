#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    // the bin with the rank-th largest value, from suffix sums over the bins
    static_assert(BLOCK_SIZE == NBINS, "one thread per bin");
    __shared__ int warp_total[NBINS / 32];
    const int lane = tid % 32, warp = tid / 32;
    top_k_radix_state state = states[row];
    int above = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_down_sync(0xFFFFFFFFu, above, o);
        if (lane + o < 32) { above += x; }
    }
    if (lane == 0) { warp_total[warp] = above; }
    above -= count;
    __syncthreads();
    for (int w = warp + 1; w < NBINS / 32; ++w) { above += warp_total[w]; }
    if (above < state.rank && (tid == 0 || above + count >= state.rank)) {
        state.rank        -= above;
        state.prefix      |= (uint32_t) tid << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// number of values above the threshold in the column range of each warp, for a gather in column order
template<int BLOCK_SIZE>
static __global__ void top_k_radix_count(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ warp_greater,
        int ncols,
        int block_cols,
        int blocks_per_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    const uint32_t threshold = states[row].prefix;
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int n = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        n += top_k_float_to_ordered(row_src[col]) > threshold;
    }
    n = warp_reduce_sum<warp_size>(n);
    if (lane == 0) {
        warp_greater[((size_t) row * blocks_per_row + row_block) * nwarps + warp] = n;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        const int * __restrict__ warp_greater, // null: any order
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    if (warp_greater != nullptr) {
        const int * counts = warp_greater + (size_t) row * blocks_per_row * nwarps;
        int gpos = 0;
        for (int w = lane; w < row_block * nwarps + warp; w += warp_size) {
            gpos += counts[w];
        }
        gpos = warp_reduce_sum<warp_size>(gpos);
        for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
            const int64_t  col     = tile + lane;
            const uint32_t key     = col < warp_end ? top_k_float_to_ordered(row_src[col]) : 0;
            const bool     greater = col < warp_end && key > threshold;
            const ggml_cuda_thread_mask_t all = ggml_cuda_ballot(greater);
            if (greater) {
                row_dst[gpos + ggml_cuda_popc(all & (((ggml_cuda_thread_mask_t) 1 << lane) - 1))] = col;
            }
            nties += col < warp_end && key == threshold;
            gpos  += ggml_cuda_popc(all);
        }
    } else
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// pf250: GGML_CUDA_TOPK_PREFILL_FAST
// Exact 1-CTA-per-row adaptive radix top-k for prefill (nrows > 8, ncols >= 4096, k == 512).
// Normal rows finish in 2 float4 LDG.128 DRAM passes with 0 B scratch/block_histograms:
//   Pass 1: 13-bit MSB histogram (8192 bins, 16 bins/octave) with 2-leader warp coalescing.
//   Pass 2: write strictly-greater entries directly + compact critical bin (<= 4096) in smem,
//           then exact in-smem radix select + ascending column radix tie-break.
// Skewed rows (c_crit > 4096) refine 11 more bits (24 bits total) in Pass 2 and finish in
// Pass 3 (or Pass 4 exact ascending-column scan with early exit for >4096 ties).
// Tie-break matches stock top_k_radix_cuda exactly (lowest column wins, bit-exact top-k set).
static int ggml_cuda_top_k_prefill_fast_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_TOPK_PREFILL_FAST");
        return s ? atoi(s) : 0;
    }();
    return m;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void topk_pf_hist_add_wc(uint32_t * hist, uint32_t bin, int lane) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, bin, 0);
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, bin == b0);
    if (lane == 0) {
        atomicAdd(&hist[b0], (uint32_t) __popc(m0));
    }
    const uint32_t rem = ~m0;
    if (rem == 0u) {
        return;
    }
    const int l1 = __ffs((int) rem) - 1;
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, bin, l1);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, bin == b1);
    if (lane == l1) {
        atomicAdd(&hist[b1], (uint32_t) __popc(m1));
    }
    if ((rem & ~m1) != 0u && bin != b0 && bin != b1) {
        atomicAdd(&hist[bin], 1u);
    }
}

template <int NT>
static __device__ __forceinline__ void topk_pf_select_desc(
        const uint32_t * hist, int nbins, uint32_t target,
        uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_above, uint32_t & s_need, uint32_t & s_c) {
    constexpr int NWARPS = NT / 32;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bpt  = nbins / NT;

    uint32_t tsum = 0u;
    int bs = tid;
    if (bpt >= 1) {
        bs = tid * bpt;
        for (int j = 0; j < bpt; ++j) {
            tsum += hist[bs + j];
        }
    } else if (tid < nbins) {
        tsum = hist[tid];
    }

    uint32_t ab = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_down_sync(0xFFFFFFFFu, ab, o);
        if (lane + o < 32) {
            ab += x;
        }
    }
    if (lane == 0) {
        s_warp[warp] = ab;
    }
    ab -= tsum;
    __syncthreads();
    for (int w = warp + 1; w < NWARPS; ++w) {
        ab += s_warp[w];
    }

    if (ab < target && ab + tsum >= target) {
        if (bpt >= 1) {
            uint32_t acc = ab;
            for (int j = bpt - 1; j >= 0; --j) {
                const uint32_t c = hist[bs + j];
                if (acc + c >= target) {
                    s_b     = (uint32_t) (bs + j);
                    s_above = acc;
                    s_need  = target - acc;
                    s_c     = c;
                    break;
                }
                acc += c;
            }
        } else {
            s_b     = (uint32_t) tid;
            s_above = ab;
            s_need  = target - ab;
            s_c     = tsum;
        }
    }
    __syncthreads();
}

template <int NT>
static __device__ __forceinline__ void topk_pf_select_asc(
        const uint32_t * hist, int nbins, uint32_t target,
        uint32_t * s_warp,
        uint32_t & s_b, uint32_t & s_below, uint32_t & s_need) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint32_t tsum = (tid < nbins) ? hist[tid] : 0u;
    uint32_t pref = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, pref, o);
        if (lane >= o) {
            pref += x;
        }
    }
    if (lane == 31) {
        s_warp[warp] = pref;
    }
    uint32_t below = pref - tsum;
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        below += s_warp[w];
    }
    if (tid < nbins && below < target && below + tsum >= target) {
        s_b     = (uint32_t) tid;
        s_below = below;
        s_need  = target - below;
    }
    __syncthreads();
}

template <int NT>
static __device__ __forceinline__ void topk_pf_compact_one(
        uint32_t key, int col,
        uint32_t prev_mask, uint32_t prev_prefix,
        uint32_t cur_mask, uint32_t cur_prefix,
        int lane, uint32_t lane_lt,
        uint32_t & s_gpos, uint32_t & s_cpos,
        int * row_dst, uint32_t * cand_key, int * cand_col) {
    const bool in_prev = (key & prev_mask) == prev_prefix;
    const bool gt = in_prev && ((key & cur_mask) > cur_prefix);
    const bool eq = in_prev && ((key & cur_mask) == cur_prefix);
    const uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
    const uint32_t me = __ballot_sync(0xFFFFFFFFu, eq);
    uint32_t bg = 0u;
    uint32_t be = 0u;
    if (lane == 0 && mg != 0u) {
        bg = atomicAdd(&s_gpos, (uint32_t) __popc(mg));
    }
    if (lane == 0 && me != 0u) {
        be = atomicAdd(&s_cpos, (uint32_t) __popc(me));
    }
    bg = __shfl_sync(0xFFFFFFFFu, bg, 0);
    be = __shfl_sync(0xFFFFFFFFu, be, 0);
    if (gt) {
        row_dst[bg + (uint32_t) __popc(mg & lane_lt)] = col;
    }
    if (eq) {
        const uint32_t p = be + (uint32_t) __popc(me & lane_lt);
        cand_key[p] = key;
        cand_col[p] = col;
    }
}

template <int NT, int MSB_BITS, int MAX_CAND>
static __global__ void top_k_prefill_fast_kernel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int NBINS1 = 1 << MSB_BITS;
    constexpr int SHIFT1 = 32 - MSB_BITS;
    constexpr int SUB_BITS = 11;
    constexpr int NBINS2 = 1 << SUB_BITS;
    constexpr int SHIFT2 = SHIFT1 - SUB_BITS;
    constexpr int NWARPS = NT / 32;

    static_assert(SHIFT2 >= 8, "remaining bits after Pass 2 must be >= 8");
    static_assert(NBINS2 <= NBINS1, "sub_hist must fit in hist1 union");

    __shared__ union {
        uint32_t hist1[NBINS1];
        uint32_t sub_hist[NBINS2];
        struct {
            uint32_t key[MAX_CAND];
            int      col[MAX_CAND];
        } cand;
    } sm;
    __shared__ uint32_t s_small[256];
    __shared__ uint32_t s_warp[NWARPS];
    __shared__ uint32_t s_b, s_above, s_need, s_c, s_gpos, s_cpos, s_col_b, s_col_below, s_col_need;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt = (1u << lane) - 1u;

    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int *         row_dst = dst + (size_t) blockIdx.x * k;
    const bool aligned4 = (((uintptr_t) row_src) & 15u) == 0u;
    const int nv4 = aligned4 ? (ncols >> 2) : 0;
    const int nv4_full = nv4 & ~31;
    const int tail_start = nv4_full << 2;
    const float4 * rs4 = (const float4 *) row_src;

    // Pass 1: 13-bit MSB histogram (8192 bins)
    for (int i = tid; i < NBINS1; i += NT) {
        sm.hist1[i] = 0u;
    }
    if (tid == 0) {
        s_gpos = 0u;
        s_cpos = 0u;
    }
    __syncthreads();

    for (int base = 0; base < nv4_full; base += NT) {
        const int i = base + tid;
        if (i < nv4_full) {
            const float4 v = rs4[i];
            topk_pf_hist_add_wc(sm.hist1, top_k_float_to_ordered(v.x) >> SHIFT1, lane);
            topk_pf_hist_add_wc(sm.hist1, top_k_float_to_ordered(v.y) >> SHIFT1, lane);
            topk_pf_hist_add_wc(sm.hist1, top_k_float_to_ordered(v.z) >> SHIFT1, lane);
            topk_pf_hist_add_wc(sm.hist1, top_k_float_to_ordered(v.w) >> SHIFT1, lane);
        }
    }
    for (int col = tail_start + tid; col < ncols; col += NT) {
        atomicAdd(&sm.hist1[top_k_float_to_ordered(row_src[col]) >> SHIFT1], 1u);
    }
    __syncthreads();

    topk_pf_select_desc<NT>(sm.hist1, NBINS1, (uint32_t) k, s_warp, s_b, s_above, s_need, s_c);

    uint32_t prev_mask   = 0u;
    uint32_t prev_prefix = 0u;
    uint32_t cur_mask    = 0xFFFFFFFFu << SHIFT1;
    uint32_t cur_prefix  = s_b << SHIFT1;
    uint32_t rem_need    = s_need;
    uint32_t c_crit      = s_c;
    int      cur_shift   = SHIFT1;

    // Adaptive refinement pass (only when critical 13-bit bin exceeds MAX_CAND)
    if (c_crit > MAX_CAND) {
        __syncthreads();
        for (int i = tid; i < NBINS2; i += NT) {
            sm.sub_hist[i] = 0u;
        }
        __syncthreads();

        constexpr uint32_t SUB_MASK = (1u << SUB_BITS) - 1u;
        for (int base = 0; base < nv4_full; base += NT) {
            const int i = base + tid;
            if (i < nv4_full) {
                const float4 v = rs4[i];
                const uint32_t ks[4] = {
                    top_k_float_to_ordered(v.x),
                    top_k_float_to_ordered(v.y),
                    top_k_float_to_ordered(v.z),
                    top_k_float_to_ordered(v.w)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t key = ks[j];
                    const bool gt = (key & cur_mask) > cur_prefix;
                    const bool eq = (key & cur_mask) == cur_prefix;
                    const uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
                    uint32_t bg = 0u;
                    if (lane == 0 && mg != 0u) {
                        bg = atomicAdd(&s_gpos, (uint32_t) __popc(mg));
                    }
                    bg = __shfl_sync(0xFFFFFFFFu, bg, 0);
                    if (gt) {
                        row_dst[bg + (uint32_t) __popc(mg & lane_lt)] = (i << 2) + j;
                    }
                    if (eq) {
                        atomicAdd(&sm.sub_hist[(key >> SHIFT2) & SUB_MASK], 1u);
                    }
                }
            }
        }
        for (int col = tail_start + tid; col < ncols; col += NT) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & cur_mask) > cur_prefix) {
                row_dst[atomicAdd(&s_gpos, 1u)] = col;
            } else if ((key & cur_mask) == cur_prefix) {
                atomicAdd(&sm.sub_hist[(key >> SHIFT2) & SUB_MASK], 1u);
            }
        }
        __syncthreads();

        topk_pf_select_desc<NT>(sm.sub_hist, NBINS2, rem_need, s_warp, s_b, s_above, s_need, s_c);
        prev_mask   = cur_mask;
        prev_prefix = cur_prefix;
        cur_mask   |= SUB_MASK << SHIFT2;
        cur_prefix |= s_b << SHIFT2;
        rem_need    = s_need;
        c_crit      = s_c;
        cur_shift   = SHIFT2;
    }

    // Normal fast path (Pass 2) or adaptive Pass 3: compact critical bin into smem
    if (c_crit <= MAX_CAND) {
        __syncthreads();
        if (tid == 0) {
            s_cpos = 0u;
        }
        __syncthreads();

        for (int base = 0; base < nv4_full; base += NT) {
            const int i = base + tid;
            if (i < nv4_full) {
                const float4 v = rs4[i];
                topk_pf_compact_one<NT>(top_k_float_to_ordered(v.x), (i << 2) + 0,
                                        prev_mask, prev_prefix, cur_mask, cur_prefix,
                                        lane, lane_lt, s_gpos, s_cpos, row_dst, sm.cand.key, sm.cand.col);
                topk_pf_compact_one<NT>(top_k_float_to_ordered(v.y), (i << 2) + 1,
                                        prev_mask, prev_prefix, cur_mask, cur_prefix,
                                        lane, lane_lt, s_gpos, s_cpos, row_dst, sm.cand.key, sm.cand.col);
                topk_pf_compact_one<NT>(top_k_float_to_ordered(v.z), (i << 2) + 2,
                                        prev_mask, prev_prefix, cur_mask, cur_prefix,
                                        lane, lane_lt, s_gpos, s_cpos, row_dst, sm.cand.key, sm.cand.col);
                topk_pf_compact_one<NT>(top_k_float_to_ordered(v.w), (i << 2) + 3,
                                        prev_mask, prev_prefix, cur_mask, cur_prefix,
                                        lane, lane_lt, s_gpos, s_cpos, row_dst, sm.cand.key, sm.cand.col);
            }
        }
        for (int col = tail_start + tid; col < ncols; col += NT) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prev_mask) == prev_prefix) {
                if ((key & cur_mask) > cur_prefix) {
                    row_dst[atomicAdd(&s_gpos, 1u)] = col;
                } else if ((key & cur_mask) == cur_prefix) {
                    const uint32_t p = atomicAdd(&s_cpos, 1u);
                    sm.cand.key[p] = key;
                    sm.cand.col[p] = col;
                }
            }
        }
        __syncthreads();

        const uint32_t c_cand = s_cpos;
        uint32_t loc_prefix = cur_prefix;
        uint32_t loc_mask   = cur_mask;
        uint32_t loc_need   = rem_need;
        uint32_t loc_c      = c_cand;
        int      loc_shift  = cur_shift;

        while (loc_shift > 0) {
            const int next_shift = (loc_shift > 8) ? (loc_shift - 8) : 0;
            const int bits       = loc_shift - next_shift;
            const int nbins      = 1 << bits;
            const uint32_t mask  = (uint32_t) (nbins - 1);
            for (int i = tid; i < nbins; i += NT) {
                s_small[i] = 0u;
            }
            __syncthreads();
            for (uint32_t i = (uint32_t) tid; i < c_cand; i += NT) {
                const uint32_t key = sm.cand.key[i];
                if ((key & loc_mask) == loc_prefix) {
                    atomicAdd(&s_small[(key >> next_shift) & mask], 1u);
                }
            }
            __syncthreads();
            topk_pf_select_desc<NT>(s_small, nbins, loc_need, s_warp, s_b, s_above, s_need, s_c);
            loc_prefix |= s_b << next_shift;
            loc_mask   |= mask << next_shift;
            loc_need    = s_need;
            loc_c       = s_c;
            loc_shift   = next_shift;
            __syncthreads();
        }

        const uint32_t thresh = loc_prefix;
        if (loc_c == loc_need) {
            for (uint32_t i = (uint32_t) tid; i < c_cand; i += NT) {
                if (sm.cand.key[i] >= thresh) {
                    row_dst[atomicAdd(&s_gpos, 1u)] = sm.cand.col[i];
                }
            }
            return;
        }

        // Exact lowest-column-wins tie-break completely in smem
        for (uint32_t i = (uint32_t) tid; i < c_cand; i += NT) {
            if (sm.cand.key[i] > thresh) {
                row_dst[atomicAdd(&s_gpos, 1u)] = sm.cand.col[i];
            }
        }
        __syncthreads();

        uint32_t col_prefix = 0u;
        uint32_t col_mask   = 0u;
        uint32_t col_need   = loc_need;
        const int start_col_shift = (ncols <= 65536) ? 8 : 24;
        for (int cs = start_col_shift; cs >= 0; cs -= 8) {
            for (int i = tid; i < 256; i += NT) {
                s_small[i] = 0u;
            }
            __syncthreads();
            for (uint32_t i = (uint32_t) tid; i < c_cand; i += NT) {
                if (sm.cand.key[i] == thresh) {
                    const uint32_t col = (uint32_t) sm.cand.col[i];
                    if ((col & col_mask) == col_prefix) {
                        atomicAdd(&s_small[(col >> cs) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            topk_pf_select_asc<NT>(s_small, 256, col_need, s_warp, s_col_b, s_col_below, s_col_need);
            col_prefix |= s_col_b << cs;
            col_mask   |= 0xFFu << cs;
            col_need    = s_col_need;
            __syncthreads();
        }
        const uint32_t col_thresh = col_prefix;
        for (uint32_t i = (uint32_t) tid; i < c_cand; i += NT) {
            if (sm.cand.key[i] == thresh && (uint32_t) sm.cand.col[i] <= col_thresh) {
                row_dst[atomicAdd(&s_gpos, 1u)] = sm.cand.col[i];
            }
        }
        return;
    }

    // Rare extreme-skew fallback (> MAX_CAND elements share top 24 bits, e.g. >4096 -INF ties).
    // Pass 3: finish last 8 bits (SHIFT2 == 8 -> bits 0..7)
    __syncthreads();
    for (int i = tid; i < 256; i += NT) {
        s_small[i] = 0u;
    }
    __syncthreads();
    for (int base = 0; base < nv4_full; base += NT) {
        const int i = base + tid;
        if (i < nv4_full) {
            const float4 v = rs4[i];
            const uint32_t ks[4] = {
                top_k_float_to_ordered(v.x),
                top_k_float_to_ordered(v.y),
                top_k_float_to_ordered(v.z),
                top_k_float_to_ordered(v.w)
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t key = ks[j];
                const bool in_prev = (key & prev_mask) == prev_prefix;
                const bool gt = in_prev && ((key & cur_mask) > cur_prefix);
                const bool eq = in_prev && ((key & cur_mask) == cur_prefix);
                const uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
                uint32_t bg = 0u;
                if (lane == 0 && mg != 0u) {
                    bg = atomicAdd(&s_gpos, (uint32_t) __popc(mg));
                }
                bg = __shfl_sync(0xFFFFFFFFu, bg, 0);
                if (gt) {
                    row_dst[bg + (uint32_t) __popc(mg & lane_lt)] = (i << 2) + j;
                }
                if (eq) {
                    atomicAdd(&s_small[key & 0xFFu], 1u);
                }
            }
        }
    }
    for (int col = tail_start + tid; col < ncols; col += NT) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & prev_mask) == prev_prefix) {
            if ((key & cur_mask) > cur_prefix) {
                row_dst[atomicAdd(&s_gpos, 1u)] = col;
            } else if ((key & cur_mask) == cur_prefix) {
                atomicAdd(&s_small[key & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();

    topk_pf_select_desc<NT>(s_small, 256, rem_need, s_warp, s_b, s_above, s_need, s_c);
    const uint32_t thresh    = cur_prefix | s_b;
    const uint32_t tie_need  = s_need;
    const uint32_t gt_target = (uint32_t) k - tie_need;
    const uint32_t last_mask = cur_mask;
    const uint32_t last_pref = cur_prefix;
    __syncthreads();

    // Pass 4: ordered ascending-column scan with early exit once all k slots are filled
    uint32_t tie_pos = 0u;
    for (int base = 0; base < ncols; base += NT) {
        const int col = base + tid;
        const bool valid = col < ncols;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
        const bool gt = valid && ((key & last_mask) == last_pref) && (key > thresh);
        const bool is_tie = valid && (key == thresh) && (tie_pos < tie_need);

        const uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        uint32_t bg = 0u;
        if (lane == 0 && mg != 0u) {
            bg = atomicAdd(&s_gpos, (uint32_t) __popc(mg));
        }
        bg = __shfl_sync(0xFFFFFFFFu, bg, 0);
        if (gt) {
            row_dst[bg + (uint32_t) __popc(mg & lane_lt)] = col;
        }

        const uint32_t mt = __ballot_sync(0xFFFFFFFFu, is_tie);
        const uint32_t wc = (uint32_t) __popc(mt);
        if (lane == 0) {
            s_warp[warp] = wc;
        }
        __syncthreads();

        uint32_t w_off = 0u;
        for (int w = 0; w < warp; ++w) {
            w_off += s_warp[w];
        }
        uint32_t blk_ties = 0u;
        for (int w = 0; w < NWARPS; ++w) {
            blk_ties += s_warp[w];
        }
        const uint32_t t_rank = tie_pos + w_off + (uint32_t) __popc(mt & lane_lt);
        if (is_tie && t_rank < tie_need) {
            row_dst[gt_target + t_rank] = col;
        }
        tie_pos += blk_ties;
        const uint32_t cur_gpos = s_gpos;
        if (tie_pos >= tie_need && cur_gpos >= gt_target) {
            break;
        }
        __syncthreads();
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    // small batches get a fixed order: the sparse attention of writing steps sums its rows in this order
    constexpr int NWARPS = BLOCK_SIZE / 32;
    const bool ordered = nrows <= 8;
    ggml_cuda_pool_alloc<int> greater_alloc(pool, ordered ? (size_t) nrows * blocks_per_row * NWARPS : 1);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        if (ordered) {
            top_k_radix_count<BLOCK_SIZE>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, greater_alloc.get(), ncols, block_cols, blocks_per_row);
        }
        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ordered ? greater_alloc.get() : nullptr, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// Wave 6c: exact 2-launch top-k for nrows==1, k<=32, ncols<=262144 (GGML_CUDA_TOP_K_FAST=1, default 0).
// Every thread caches its assigned slice in registers (at most ceil(262144/(48*256)) = 22 floats),
// runs k block-argmax rounds with zero DRAM re-reads, and emits k candidates/CTA. Tie-break: lower index wins.
static int ggml_cuda_top_k_fast_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_TOP_K_FAST");
        return s ? atoi(s) : 0;
    }();
    return m;
}

static __device__ __forceinline__ void topk_better(float & bv, int & bi, const float v, const int i) {
    // NaN handling: treat NaN as worse than everything else; ties go to smaller index.
    const bool v_ok = !isnan(v);
    const bool b_ok = !isnan(bv);
    if ((v_ok && !b_ok) || (v_ok && b_ok && (v > bv || (v == bv && i < bi)))) {
        bv = v;
        bi = i;
    }
}

template <int MAX_E, int NT>
static __global__ void k_topk_stage1(
        const float * __restrict__ src, const int ncols, const int k,
        float * __restrict__ cand_v, int * __restrict__ cand_i) {
    __shared__ float sv[NT / 32];
    __shared__ int   si[NT / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int bid = blockIdx.x, gstride = gridDim.x * NT;

    float reg_v[MAX_E];
    int   reg_i[MAX_E];
    int   cnt = 0;
    for (int idx = bid * NT + tid; idx < ncols && cnt < MAX_E; idx += gstride, ++cnt) {
        reg_v[cnt] = src[idx];
        reg_i[cnt] = idx;
    }

    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int   bi = INT_MAX;
        for (int e = 0; e < cnt; ++e) {
            if (reg_i[e] >= 0) {
                topk_better(bv, bi, reg_v[e], reg_i[e]);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            topk_better(bv, bi, ov, oi);
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < NT / 32) ? sv[lane] : -INFINITY;
            bi = (lane < NT / 32) ? si[lane] : INT_MAX;
#pragma unroll
            for (int off = (NT / 32) / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
                topk_better(bv, bi, ov, oi);
            }
            if (lane == 0) {
                sv[0] = bv;
                si[0] = bi;
                cand_v[bid * k + r] = bv;
                cand_i[bid * k + r] = bi;
            }
        }
        __syncthreads();
        const int win = si[0];
        for (int e = 0; e < cnt; ++e) {
            if (reg_i[e] == win) { reg_i[e] = -1; }
        }
    }
}

template <int NT>
static __global__ void k_topk_stage2(
        const float * __restrict__ cand_v, const int * __restrict__ cand_i,
        const int n_cand, const int k, int * __restrict__ dst) {
    __shared__ float sv[NT / 32];
    __shared__ int   si[NT / 32];
    __shared__ char  used[4096];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < n_cand; i += NT) { used[i] = 0; }
    __syncthreads();
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int   bi = INT_MAX;
        int   bp = -1;
        for (int i = tid; i < n_cand; i += NT) {
            if (!used[i] && cand_i[i] != INT_MAX) {
                const float v = cand_v[i];
                const int   idx = cand_i[i];
                const bool v_ok = !isnan(v);
                const bool b_ok = !isnan(bv);
                if ((v_ok && !b_ok) || (v_ok && b_ok && (v > bv || (v == bv && idx < bi)))) {
                    bv = v; bi = idx; bp = i;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int   op = __shfl_xor_sync(0xffffffffu, bp, off);
            const bool v_ok = !isnan(ov);
            const bool b_ok = !isnan(bv);
            if ((v_ok && !b_ok) || (v_ok && b_ok && (ov > bv || (ov == bv && oi < bi)))) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < NT / 32) ? sv[lane] : -INFINITY;
            int w_bp = (lane < NT / 32) ? si[lane] : -1;
            int w_idx = (w_bp >= 0) ? cand_i[w_bp] : INT_MAX;
#pragma unroll
            for (int off = (NT / 32) / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int   op = __shfl_xor_sync(0xffffffffu, w_bp, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, w_idx, off);
                const bool v_ok = !isnan(ov);
                const bool b_ok = !isnan(bv);
                if ((v_ok && !b_ok) || (v_ok && b_ok && (ov > bv || (ov == bv && oi < w_idx)))) {
                    bv = ov; w_idx = oi; w_bp = op;
                }
            }
            if (lane == 0) {
                dst[r] = w_idx;
                if (w_bp >= 0) { used[w_bp] = 1; }
            }
        }
        __syncthreads();
    }
}

static bool top_k_fast_2stage(ggml_cuda_pool & pool, const float * src, int * dst, int ncols, int k, cudaStream_t stream) {
    if (k <= 0 || k > 32 || ncols < 16384 || ncols > 65536) { return false; }
    constexpr int NT = 256;
    constexpr int G  = 48; // 2 waves on 24 SMs -> max 22 floats/thread @ 262144
    static_assert(G * 32 <= 4096, "used[] size");
    const int n_cand = G * k;
    ggml_cuda_pool_alloc<float> cv(pool, n_cand);
    ggml_cuda_pool_alloc<int>   ci(pool, n_cand);
    if (ncols <= G * NT * 8) {
        k_topk_stage1<8, NT><<<G, NT, 0, stream>>>(src, ncols, k, cv.get(), ci.get());
    } else {
        k_topk_stage1<24, NT><<<G, NT, 0, stream>>>(src, ncols, k, cv.get(), ci.get());
    }
    k_topk_stage2<NT><<<1, NT, 0, stream>>>(cv.get(), ci.get(), n_cand, k, dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    if (!use_cub && k == ncols && ggml_cuda_top_k_fast_mode()) {
        argsort_f32_i32_cuda_bitonic(src, dst, ncols, (int) nrows, GGML_SORT_ORDER_DESC, stream);
        return;
    }
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (ggml_cuda_top_k_fast_mode() && nrows == 1 && top_k_fast_2stage(pool, src0_d, dst_d, (int) ncols, (int) k, stream)) {
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [W12_DECODE_MISC_V1] GGML_CUDA_TOPK_PREFILL_FAST=2 extends 1-CTA adaptive radix top-k to decode nrows=1..4 (1025<=ncols<=32768, k=512).
    if (ggml_cuda_top_k_prefill_fast_mode() >= 2 && nrows >= 1 && ncols >= 1025 && ncols <= 32768 && k == 512) {
        for (int64_t i = 0; i < nrows; i += 65535) {
            const int iter_nrows = (int) std::min<int64_t>(65535, nrows - i);
            top_k_prefill_fast_kernel<512, 13, 4096><<<iter_nrows, 512, 0, stream>>>(
                src0_d + (size_t) i * ncols, dst_d + (size_t) i * k, (int) ncols, (int) k);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (ggml_cuda_top_k_prefill_fast_mode() > 0 && nrows > 8 && ncols >= 4096 && k == 512) {
            for (int64_t i = 0; i < nrows; i += 65535) {
                const int iter_nrows = (int) std::min<int64_t>(65535, nrows - i);
                top_k_prefill_fast_kernel<512, 13, 4096><<<iter_nrows, 512, 0, stream>>>(
                    src0_d + (size_t) i * ncols, dst_d + (size_t) i * k, (int) ncols, (int) k);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
