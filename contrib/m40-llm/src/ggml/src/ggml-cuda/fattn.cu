#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include <climits>
#include <vector>

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// [TAG_PF_QSA_SPARSE_NV_HELPERS] Opt-in (default OFF) sparse QSA prefill predicates for NVIDIA tile FA (e.g. sm_52).
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse_nv(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    static const int mode = getenv("GGML_CUDA_FATTN_TILE_SPARSE") ? atoi(getenv("GGML_CUDA_FATTN_TILE_SPARSE")) : 0;
    if (mode == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    static const int64_t min_kv    = getenv("GGML_CUDA_FATTN_TILE_SPARSE_MIN_KV") ? atoll(getenv("GGML_CUDA_FATTN_TILE_SPARSE_MIN_KV")) : 4096;
    static const int64_t ratio_inv = getenv("GGML_CUDA_FATTN_TILE_SPARSE_RATIO_INV") ? atoll(getenv("GGML_CUDA_FATTN_TILE_SPARSE_RATIO_INV")) : 2;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv     = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || mask->ne[3] != Q->ne[3] || dst->src[5] != nullptr ||
        ggml_flash_attn_ext_bias_is_indexed(dst) || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (DKQ != DV || (DKQ != 128 && DKQ != 256)) {
        return false;
    }
    if (n_kv < min_kv || ratio_inv <= 0 || int64_t(n_kv_max) * ratio_inv > n_kv) {
        return false;
    }
    return true;
}

bool ggml_cuda_flash_attn_ext_tile_shall_use_skip_mask_nv(const ggml_tensor * dst, const int ncols1, const int ncols2) {
    static const int mode = getenv("GGML_CUDA_FATTN_TILE_SKIP_MASK") ? atoi(getenv("GGML_CUDA_FATTN_TILE_SKIP_MASK")) : 0;
    if (mode == 0 || ncols1 != 4 || ncols2 != 8) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return mask != nullptr && mask->type == GGML_TYPE_F16 &&
           mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
           dst->src[5] == nullptr && !ggml_flash_attn_ext_bias_is_indexed(dst) &&
           max_bias == 0.0f && logit_softcap == 0.0f &&
           K->ne[1] % FATTN_KQ_STRIDE == 0 &&
           (mask->nb[1] % sizeof(uint32_t)) == 0 &&
           (uintptr_t(mask->data) % sizeof(uint32_t)) == 0;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!mask) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // pre-Turing NVIDIA: the vec kernel reads quantized K/V rows in place, there is no MMA fallback
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && !turing_mma_available(cc)) {
            float sc = 0.0f;
            memcpy(&sc, (const float *) KQV->op_params + 2, sizeof(float));
            const bool vec_ok = n_kv % FATTN_KQ_STRIDE == 0 && ggml_is_quantized(K->type) && ggml_is_quantized(V->type) &&
                Q->ne[1] == 1 && sc == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
            return vec_ok ? BEST_FATTN_KERNEL_VEC : BEST_FATTN_KERNEL_NONE;
        }
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc))) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// ---- K/V in mapped host memory (LLAMA_KV_HOST_PINNED) ----
// The vec kernel reads a K/V row once per query head and token. Over PCIe that is far too slow, so the rows listed in
// kv_rows are first copied to VRAM, each distinct row once, and the kernel gets the compact copy with remapped indices.
bool ggml_backend_buft_is_cuda_mapped_host(ggml_backend_buffer_type_t buft);

static constexpr int KV_GATHER_CHUNK = 1024; // cells per chunk, and the maximum number of chunks

// exclusive prefix sum of 1024 values in shared memory, one per thread; returns the sum before this thread
static __device__ __forceinline__ int kv_gather_scan(int (*sh)[KV_GATHER_CHUNK], const int value) {
    const int t = threadIdx.x;
    int cur = 0;
    sh[0][t] = value;
    __syncthreads();
    for (int d = 1; d < KV_GATHER_CHUNK; d *= 2) {
        sh[1 - cur][t] = sh[cur][t] + (t >= d ? sh[cur][t - d] : 0);
        cur = 1 - cur;
        __syncthreads();
    }
    return sh[cur][t] - value;
}

static __global__ void k_kv_gather_mark(const int32_t * __restrict__ rows, int32_t * __restrict__ flags, const int n) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        if (rows[i] >= 0) {
            flags[rows[i]] = 1;
        }
    }
}

static __global__ void k_kv_gather_count(const int32_t * __restrict__ flags, int32_t * __restrict__ base, const int n_kv) {
    __shared__ int sh[2][KV_GATHER_CHUNK];
    const int i = blockIdx.x*KV_GATHER_CHUNK + threadIdx.x;
    const int f = i < n_kv ? flags[i] : 0;
    const int before = kv_gather_scan(sh, f);
    if (threadIdx.x == KV_GATHER_CHUNK - 1) {
        base[blockIdx.x] = before + f;
    }
}

// base: in = cells used per chunk, out = used cells before the chunk; base[KV_GATHER_CHUNK] = total
static __global__ void k_kv_gather_base(int32_t * __restrict__ base, const int n_chunks) {
    __shared__ int sh[2][KV_GATHER_CHUNK];
    const int t = threadIdx.x;
    const int c = t < n_chunks ? base[t] : 0;
    const int before = kv_gather_scan(sh, c);
    if (t < n_chunks) {
        base[t] = before;
    }
    if (t == KV_GATHER_CHUNK - 1) {
        base[KV_GATHER_CHUNK] = before + c;
    }
}

// flags: in = used, out = index in the compact copy
static __global__ void k_kv_gather_index(int32_t * __restrict__ flags, const int32_t * __restrict__ base, int32_t * __restrict__ list, const int n_kv) {
    __shared__ int sh[2][KV_GATHER_CHUNK];
    const int i = blockIdx.x*KV_GATHER_CHUNK + threadIdx.x;
    const int f = i < n_kv ? flags[i] : 0;
    const int before = kv_gather_scan(sh, f);
    if (f) {
        const int j = base[blockIdx.x] + before;
        list[j]  = i;
        flags[i] = j;
    }
}

static __global__ void k_kv_gather_copy(
        const char * __restrict__ src, char * __restrict__ dst, const int32_t * __restrict__ list, const int32_t * __restrict__ total,
        const int words, const int64_t stride) {
    const int64_t n = int64_t(*total)*words;
    for (int64_t w = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; w < n; w += int64_t(gridDim.x)*blockDim.x) {
        const int j = int(w / words);
        const int c = int(w - int64_t(j)*words);
        ((int4 *) dst)[w] = *(const int4 *) (src + int64_t(list[j])*stride + int64_t(c)*16);
    }
}

static __global__ void k_kv_gather_remap(const int32_t * __restrict__ rows, const int32_t * __restrict__ map, int32_t * __restrict__ out, const int n) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        out[i] = rows[i] >= 0 ? map[rows[i]] : -1;
    }
}

bool ggml_cuda_fattn_kv_on_host(const ggml_tensor * dst) {
    for (int i = 1; i <= 2; ++i) {
        const ggml_tensor * t = dst->src[i];
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (buf != nullptr && ggml_backend_buft_is_cuda_mapped_host(ggml_backend_buffer_get_type(buf))) {
            return true;
        }
    }
    return false;
}

// batches up to this many row references get a worst-case copy buffer; larger ones read the exact row count back first
bool ggml_cuda_fattn_kv_gather_needs_sync(const ggml_tensor * dst) {
    return dst->src[5] != nullptr && ggml_nelements(dst->src[5]) > 16*4096 && ggml_cuda_fattn_kv_on_host(dst);
}

// rows of the compact copy -> f16 [head_dim, n_rows, n_head_kv]; rows past the end are zero (the mask hides them)
template <typename block>
static __global__ void k_kv_gather_to_f16(
        const char * __restrict__ src, half * __restrict__ dst, const int32_t * __restrict__ total,
        const int n_rows, const int n_head_kv, const int blocks_per_head, const int64_t stride) {
    const int tid = threadIdx.x; // 32 threads, one q8_0 block per step
    const int per_row = n_head_kv*blocks_per_head;
    for (int64_t w = blockIdx.x; w < int64_t(n_rows)*per_row; w += gridDim.x) {
        const int j = int(w / per_row);
        const int c = int(w - int64_t(j)*per_row);
        const int h = c / blocks_per_head;
        const int b = c - h*blocks_per_head;
        half v = __float2half(0.0f);
        if (j < *total) {
            const block * x = (const block *) (src + int64_t(j)*stride) + c;
            if constexpr (std::is_same_v<block, block_q8_0>) {
                v = __float2half(__half2float(x->d)*x->qs[tid]);
            } else { // q4_0
                v = __float2half(__half2float(x->d)*(((x->qs[tid & 15] >> (tid < 16 ? 0 : 4)) & 0xF) - 8));
            }
        }
        dst[(int64_t(h)*n_rows + j)*(blocks_per_head*QK8_0) + b*QK8_0 + tid] = v;
    }
}

// ---- VRAM cache of recently used K/V rows ----
// Consecutive writing steps select mostly the same cells. A direct-mapped cache keeps their raw rows in VRAM, so only new
// cells cross PCIe. Cells that collide in a slot within one step are read from the host. Every write to the host K/V drops
// the affected tags (ggml_cuda_kv_cache_written), so the cache can never return old data.
struct kv_row_cache { char * rows = nullptr; int32_t * tag = nullptr; int32_t * claim = nullptr; const void * K = nullptr, * V = nullptr; size_t nk = 0, nv = 0; };
static constexpr int KV_CACHE_SLOTS = 5120; // 8192 put a 98k-token chat with an image over the memory limit

static std::vector<kv_row_cache> & kv_row_caches() { static std::vector<kv_row_cache> c; return c; }

static kv_row_cache * kv_row_cache_get(const void * K, const void * V, const size_t nk, const size_t nv) {
    static const bool on = !getenv("GGML_CUDA_KV_CACHE") || atoi(getenv("GGML_CUDA_KV_CACHE")) != 0;
    if (!on) { return nullptr; }
    for (kv_row_cache & c : kv_row_caches()) {
        if (c.K == K && c.V == V && c.nk == nk && c.nv == nv) { return c.rows ? &c : nullptr; }
    }
    kv_row_cache c; c.K = K; c.V = V; c.nk = nk; c.nv = nv;
    if (cudaMalloc(&c.rows, KV_CACHE_SLOTS*(nk + nv)) != cudaSuccess || cudaMalloc(&c.tag, KV_CACHE_SLOTS*sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&c.claim, KV_CACHE_SLOTS*sizeof(int32_t)) != cudaSuccess || cudaMemset(c.tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        c.rows = nullptr;
    }
    kv_row_caches().push_back(c);
    return c.rows ? &kv_row_caches().back() : nullptr;
}

// step 2: 64-bit indices, the low word is enough
static __global__ void k_kv_cache_drop(const int32_t * __restrict__ idx, int32_t * __restrict__ tag, const int n, const int step) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const int cell = idx[(int64_t) i*step], slot = int((unsigned) cell % KV_CACHE_SLOTS);
        if (tag[slot] == cell) { tag[slot] = -1; }
    }
}

// data: any address inside the written tensor; idx = nullptr drops everything. stream = nullptr: outside of graph compute
static void qsa_bulk_invalidate_host_ptr(const void * data);

void ggml_cuda_kv_cache_written(const void * data, const int32_t * idx, const int64_t n, const int step, cudaStream_t stream, const bool now) {
    if (now || idx == nullptr || data == nullptr) { qsa_bulk_invalidate_host_ptr(data); }
    for (kv_row_cache & c : kv_row_caches()) {
        if (!c.rows || (data != nullptr && data != c.K && data != c.V)) { continue; }
        if (now) {
            CUDA_CHECK(cudaMemset(c.tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t)));
        } else if (idx != nullptr && data == c.K) {
            // the V rows of the same cells are written in the same graph and drop the shared tag
        } else if (idx == nullptr) {
            CUDA_CHECK(cudaMemsetAsync(c.tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
        } else {
            k_kv_cache_drop<<<std::min<int64_t>(64, (n + 255)/256), 256, 0, stream>>>(idx, c.tag, (int) n, step);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// phase 0: slots that already hold a wanted cell; phase 1: one missing cell per free slot
static __global__ void k_kv_cache_claim(const int32_t * __restrict__ list, const int32_t * __restrict__ total, const int32_t * __restrict__ tag, int32_t * __restrict__ claim, const int phase) {
    const int n = *total;
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < n; j += gridDim.x*blockDim.x) {
        const int cell = list[j], slot = int((unsigned) cell % KV_CACHE_SLOTS);
        const bool hit = tag[slot] == cell;
        if (hit != (phase == 0)) { continue; }
        atomicMax(&claim[slot], hit ? INT_MAX : cell);
    }
}

static __global__ void k_kv_cache_fill(const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ list, const int32_t * __restrict__ total,
        int32_t * __restrict__ tag, const int32_t * __restrict__ claim, char * __restrict__ rows, const int wk, const int wv) {
    const int w = wk + wv;
    const int64_t n = int64_t(*total)*w;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x)*blockDim.x) {
        const int j = int(i / w), c = int(i - int64_t(j)*w);
        const int cell = list[j], slot = int((unsigned) cell % KV_CACHE_SLOTS);
        if (claim[slot] != cell) { continue; }
        ((int4 *) rows)[int64_t(slot)*w + c] = c < wk ? ((const int4 *) K)[int64_t(cell)*wk + c] : ((const int4 *) V)[int64_t(cell)*wv + c - wk];
        if (c == 0) { tag[slot] = cell; }
    }
}

// rows of the list -> f16 [head_dim, n_rows, n_head_kv], from the cache, or from the host for cells that are not cached.
// One lane unpacks 4 values, a warp 4 blocks of 32.
template <typename block>
static __global__ void k_kv_cache_to_f16(const char * __restrict__ host, const char * __restrict__ rows, const int32_t * __restrict__ list, const int32_t * __restrict__ total,
        const int32_t * __restrict__ tag, half * __restrict__ dst, const int n_rows, const int n_head_kv, const int blocks_per_head,
        const int64_t stride, const int64_t cache_stride, const int64_t cache_off) {
    const int lane = threadIdx.x & 31, quads = n_head_kv*blocks_per_head/4, n_live = *total;
    const int b4 = lane >> 3, e = (lane & 7)*4;
    for (int64_t w = int64_t(blockIdx.x)*(blockDim.x >> 5) + (threadIdx.x >> 5); w < int64_t(n_rows)*quads; w += int64_t(gridDim.x)*(blockDim.x >> 5)) {
        const int j = int(w / quads), c = int(w - int64_t(j)*quads)*4 + b4;
        const int h = c / blocks_per_head, b = c - h*blocks_per_head;
        half v[4] = {};
        if (j < n_live) {
            const int cell = list[j], slot = int((unsigned) cell % KV_CACHE_SLOTS);
            const bool cached = tag != nullptr && tag[slot] == cell;
            const block * x = (const block *) (cached ? rows + slot*cache_stride + cache_off : host + cell*stride) + c;
            const float d = __half2float(x->d);
            if constexpr (std::is_same_v<block, block_q8_0>) {
                const ushort2 q = make_ushort2(((const unsigned short *) x->qs)[e/2], ((const unsigned short *) x->qs)[e/2 + 1]);
                v[0] = __float2half(d*(int8_t) (q.x & 0xFF)); v[1] = __float2half(d*(int8_t) (q.x >> 8));
                v[2] = __float2half(d*(int8_t) (q.y & 0xFF)); v[3] = __float2half(d*(int8_t) (q.y >> 8));
            } else { // q4_0: low nibbles are values 0..15, high nibbles 16..31
                const unsigned short * p = (const unsigned short *) x->qs + (e & 15)/2;
                const uint32_t q = (p[0] | ((uint32_t) p[1] << 16)) >> (e < 16 ? 0 : 4);
                for (int i = 0; i < 4; ++i) { v[i] = __float2half(d*(int((q >> (8*i)) & 0xF) - 8)); }
            }
        }
        half * o = dst + (int64_t(h)*n_rows + j)*(blocks_per_head*32) + b*32 + e;
        o[0] = v[0]; o[1] = v[1]; o[2] = v[2]; o[3] = v[3];
    }
}

// dense mask [n_rows, n_tokens] over the compact copy: 0 for the live listed cells, -inf elsewhere
static __global__ void k_kv_gather_mask(
        const int32_t * __restrict__ rows, const half * __restrict__ rmask, const int32_t * __restrict__ map, half * __restrict__ mask,
        const int n_list, const int n_rows) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n_list; i += gridDim.x*blockDim.x) {
        const int r = rows[int64_t(blockIdx.y)*n_list + i];
        if (r >= 0 && __half2float(rmask[int64_t(blockIdx.y)*n_list + i]) == 0.0f) {
            mask[int64_t(blockIdx.y)*n_rows + map[r]] = __float2half(0.0f);
        }
    }
}

static __global__ void k_kv_gather_fill_inf(half * __restrict__ mask, const int64_t n) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x)*blockDim.x) {
        mask[i] = __float2half(-INFINITY);
    }
}

// ---- direct attention over the selected rows for writing steps (1-4 tokens, q8_0, 16 heads on 2 K/V heads of 256) ----
// Cached rows are stored unpacked per head as 8 scales (half) + 256 int8, so a lane can read 16 values at once. One block
// handles one token, one K/V head (8 query heads) and 256 listed cells: scores first (a lane owns two rows), then the
// weighted V sum (a lane owns four output dims). A second launch merges the partial softmax results.
static constexpr int QSA_CH = 256, QSA_T = 128, QSA_HEAD = 272;

static __global__ void k_qsa_fill(const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ miss,
        int32_t * __restrict__ tag, char * __restrict__ cache) {
    // a cell is 4 heads (2 K, 2 V) of 8 blocks of 17 16-bit words
    const int64_t n = int64_t(miss[0])*(32*17);
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x)*blockDim.x) {
        const int j = int(i / (32*17)), w = int(i - int64_t(j)*(32*17));
        const int cell = miss[1 + j], slot = int((unsigned) cell % KV_CACHE_SLOTS);
        const int blk = w / 17, e = w % 17, head = blk / 8, b = blk % 8;
        const unsigned short v = ((const unsigned short *) ((head < 2 ? K : V) + int64_t(cell)*(2*QSA_HEAD) + (head & 1)*QSA_HEAD + b*34))[e];
        char * o = cache + int64_t(slot)*(4*QSA_HEAD) + head*QSA_HEAD;
        if (e == 0) { ((unsigned short *) o)[b] = v; } else { ((unsigned short *) (o + 16 + b*32))[e - 1] = v; }
        if (w == 0) { tag[slot] = cell; }
    }
}

// Wave 6b: coalesced uint4 PCIe Gen3 reader for k_qsa_fill (17 uint4s per 272-B head, 68 uint4s/cell).
// Reads each 272-B head via 17 aligned 16-B loads into smem, then writes unpacked scales+qs in uint4/u16.
static __global__ void k_qsa_fill_vec(const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ miss,
        int32_t * __restrict__ tag, char * __restrict__ cache) {
    // 1 warp (32 lanes) handles 1 head (272 B = 17 uint4s) -> 4 warps/CTA = 1 cell, 8 warps/CTA = 2 cells
    const int n_miss = miss[0];
    const int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_hw  = (gridDim.x * blockDim.x) >> 5;
    __shared__ __align__(16) uint8_t sbuf[8][272];
    const int lw = threadIdx.x >> 5;
    for (int idx = gwarp; idx < n_miss * 4; idx += n_hw) {
        const int j    = idx >> 2;
        const int head = idx & 3;
        const int cell = miss[1 + j];
        const int slot = int((unsigned) cell % KV_CACHE_SLOTS);
        const char * src = (head < 2 ? K : V) + int64_t(cell) * (2 * QSA_HEAD) + (head & 1) * QSA_HEAD;
        if (lane < 17) {
            ((uint4 *) sbuf[lw])[lane] = ((const uint4 *) src)[lane];
        }
        __syncwarp();
        char * dst = cache + int64_t(slot) * (4 * QSA_HEAD) + head * QSA_HEAD;
        // Write 8 blocks of 16 uint16_t qs (as 16 uint4s) + 8 half scales (as 1 uint4)
        if (lane < 16) {
            const int b = lane >> 1;
            const int half_id = lane & 1;
            const uint16_t * hp = (const uint16_t *) (sbuf[lw] + b * 34 + 2 + half_id * 16);
            uint4 qv;
            qv.x = (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
            qv.y = (uint32_t) hp[2] | ((uint32_t) hp[3] << 16);
            qv.z = (uint32_t) hp[4] | ((uint32_t) hp[5] << 16);
            qv.w = (uint32_t) hp[6] | ((uint32_t) hp[7] << 16);
            ((uint4 *) (dst + 16))[lane] = qv;
        } else if (lane == 16) {
            uint4 sv;
            const uint16_t * s0 = (const uint16_t *) sbuf[lw];
            sv.x = (uint32_t) s0[0 * 17] | ((uint32_t) s0[1 * 17] << 16);
            sv.y = (uint32_t) s0[2 * 17] | ((uint32_t) s0[3 * 17] << 16);
            sv.z = (uint32_t) s0[4 * 17] | ((uint32_t) s0[5 * 17] << 16);
            sv.w = (uint32_t) s0[6 * 17] | ((uint32_t) s0[7 * 17] << 16);
            *(uint4 *) dst = sv;
            if (head == 0) { tag[slot] = cell; }
        }
        __syncwarp();
    }
}

// Wave 6d: single-CTA fused claim(0) + claim(1) + uint4 fill + selective claim reset.
// Replaces 2 cudaMemsetAsync + 2 k_qsa_claim + 1 k_qsa_fill(192 CTAs) with 1 launch.
static __global__ void k_qsa_prep_fill(
        const int32_t * __restrict__ refs, const int n_refs,
        const char * __restrict__ K, const char * __restrict__ V,
        int32_t * __restrict__ tag, int32_t * __restrict__ claim, char * __restrict__ cache) {
    __shared__ int32_t miss_cnt;
    __shared__ int32_t miss_cells[2048];
    __shared__ int32_t s_claim[KV_CACHE_SLOTS];
    __shared__ __align__(16) uint8_t sbuf[16][272];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) { miss_cnt = 0; }
    for (int i = tid; i < KV_CACHE_SLOTS; i += 512) { s_claim[i] = -1; }
    __syncthreads();
    // Phase 0: mark hits
    for (int j = tid; j < n_refs; j += 512) {
        const int cell = refs[j];
        if (cell < 0) { continue; }
        const int slot = int((unsigned) cell % KV_CACHE_SLOTS);
        if (tag[slot] == cell) { s_claim[slot] = INT_MAX; }
    }
    __syncthreads();
    // Phase 1: claim misses into smem (miss_cnt <= n_refs <= 2048 guaranteed)
    for (int j = tid; j < n_refs; j += 512) {
        const int cell = refs[j];
        if (cell < 0) { continue; }
        const int slot = int((unsigned) cell % KV_CACHE_SLOTS);
        if (tag[slot] != cell && atomicCAS(&s_claim[slot], -1, cell) == -1) {
            miss_cells[atomicAdd(&miss_cnt, 1)] = cell;
        }
    }
    __syncthreads();
    // Phase 2: coalesced uint4 fill of misses (1 warp per 272-B head, 16 warps in CTA)
    const int nm = miss_cnt;
    for (int idx = warp; idx < nm * 4; idx += 16) {
        const int j    = idx >> 2;
        const int head = idx & 3;
        const int cell = miss_cells[j];
        const int slot = int((unsigned) cell % KV_CACHE_SLOTS);
        const char * src = (head < 2 ? K : V) + int64_t(cell) * (2 * QSA_HEAD) + (head & 1) * QSA_HEAD;
        if (lane < 17) {
            ((uint4 *) sbuf[warp])[lane] = ((const uint4 *) src)[lane];
        }
        __syncwarp();
        char * dst = cache + int64_t(slot) * (4 * QSA_HEAD) + head * QSA_HEAD;
        if (lane < 16) {
            const int b = lane >> 1;
            const int half_id = lane & 1;
            const uint16_t * hp = (const uint16_t *) (sbuf[warp] + b * 34 + 2 + half_id * 16);
            uint4 qv;
            qv.x = (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
            qv.y = (uint32_t) hp[2] | ((uint32_t) hp[3] << 16);
            qv.z = (uint32_t) hp[4] | ((uint32_t) hp[5] << 16);
            qv.w = (uint32_t) hp[6] | ((uint32_t) hp[7] << 16);
            ((uint4 *) (dst + 16))[lane] = qv;
        } else if (lane == 16) {
            uint4 sv;
            const uint16_t * s0 = (const uint16_t *) sbuf[warp];
            sv.x = (uint32_t) s0[0 * 17] | ((uint32_t) s0[1 * 17] << 16);
            sv.y = (uint32_t) s0[2 * 17] | ((uint32_t) s0[3 * 17] << 16);
            sv.z = (uint32_t) s0[4 * 17] | ((uint32_t) s0[5 * 17] << 16);
            sv.w = (uint32_t) s0[6 * 17] | ((uint32_t) s0[7 * 17] << 16);
            *(uint4 *) dst = sv;
            if (head == 0) { tag[slot] = cell; }
        }
        __syncwarp();
    }
    (void) claim;
}

static __global__ void k_qsa_claim(const int32_t * __restrict__ refs, const int n_refs, const int32_t * __restrict__ tag, int32_t * __restrict__ claim,
        int32_t * __restrict__ miss, const int phase) {
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < n_refs; j += gridDim.x*blockDim.x) {
        const int cell = refs[j];
        if (cell < 0) { continue; }
        const int slot = int((unsigned) cell % KV_CACHE_SLOTS);
        const bool hit = tag[slot] == cell;
        if (phase == 0) {
            if (hit) { claim[slot] = INT_MAX; }
        } else if (!hit && atomicCAS(&claim[slot], -1, cell) == -1) { // first one gets the slot, the others read the host
            miss[1 + atomicAdd(&miss[0], 1)] = cell;
        }
    }
}

static __device__ __forceinline__ uint4 qsa_get16(const char * cached, const char * host, const int k) {
    if (cached != nullptr) { return ((const uint4 *) (cached + 16))[k]; }
    const unsigned short * p = (const unsigned short *) (host + (k >> 1)*34 + 2) + (k & 1)*8;
    return make_uint4(p[0] | (p[1] << 16), p[2] | (p[3] << 16), p[4] | (p[5] << 16), p[6] | (p[7] << 16));
}
static __device__ __forceinline__ float qsa_scale(const char * cached, const char * host, const int b) {
    return __half2float(cached != nullptr ? ((const half *) cached)[b] : *(const half *) (host + b*34));
}

__launch_bounds__(QSA_T)
static __global__ void k_qsa_attn(
        const float * __restrict__ Q, const int64_t sq_h, const int64_t sq_t, const char * __restrict__ K, const char * __restrict__ V,
        const int32_t * __restrict__ rows, const half * __restrict__ rmask, const int n_list, const int32_t * __restrict__ tag, const char * __restrict__ cache,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale) {
    __shared__ __align__(16) float q[256*8];     // [dim][head]
    __shared__ __align__(16) float sc[QSA_CH*8]; // [row][head] scores, then weights
    __shared__ int where[QSA_CH];                // slot, or -2 - cell for a host read, or -1 for a dead row
    __shared__ float mx[4][8], su[4][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = blockIdx.x, g = blockIdx.y, t = blockIdx.z;

    for (int i = tid; i < 256*8; i += QSA_T) {
        const int d = i >> 3, h = i & 7;
        q[i] = Q[t*sq_t + (g*8 + h)*sq_h + d];
    }
    const char * rc[2]; const char * rh[2]; bool live[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = tid*2 + r, at = c*QSA_CH + row;
        const int cell = at < n_list ? rows[int64_t(t)*n_list + at] : -1;
        live[r] = cell >= 0 && __half2float(rmask[int64_t(t)*n_list + at]) == 0.0f;
        const int slot = live[r] ? int((unsigned) cell % KV_CACHE_SLOTS) : 0;
        const bool hit = !live[r] || tag[slot] == cell;
        where[row] = !live[r] ? -1 : hit ? slot : -2 - cell;
        rc[r] = hit ? cache + int64_t(slot)*(4*QSA_HEAD) + g*QSA_HEAD : nullptr;
        rh[r] = K + int64_t(live[r] ? cell : 0)*(2*QSA_HEAD) + g*QSA_HEAD;
    }
    __syncthreads();

    float acc[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int h = 0; h < 8; ++h) { acc[r][h] = 0.0f; }
    }
    for (int b2 = 0; b2 < 8; b2 += 2) { // 64 dims
        uint4 v[2][4]; float sd[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { v[r][i] = qsa_get16(rc[r], rh[r], b2*2 + i); }
            sd[r][0] = qsa_scale(rc[r], rh[r], b2); sd[r][1] = qsa_scale(rc[r], rh[r], b2 + 1);
        }
        for (int half32 = 0; half32 < 2; ++half32) {
            float s32[2][8];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int h = 0; h < 8; ++h) { s32[r][h] = 0.0f; }
            }
            for (int w = 0; w < 8; ++w) {
                uint32_t u[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint4 & x = v[r][half32*2 + (w >> 2)];
                    u[r] = (w & 3) == 0 ? x.x : (w & 3) == 1 ? x.y : (w & 3) == 2 ? x.z : x.w;
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float4 * qp = (const float4 *) (q + (b2*32 + half32*32 + w*4 + e)*8);
                    const float4 q0 = qp[0], q1 = qp[1];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float a = (float) (int8_t) (u[r] >> (8*e));
                        s32[r][0] += a*q0.x; s32[r][1] += a*q0.y; s32[r][2] += a*q0.z; s32[r][3] += a*q0.w;
                        s32[r][4] += a*q1.x; s32[r][5] += a*q1.y; s32[r][6] += a*q1.z; s32[r][7] += a*q1.w;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int h = 0; h < 8; ++h) { acc[r][h] += sd[r][half32]*s32[r][h]; }
            }
        }
    }

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        acc[0][h] = live[0] ? acc[0][h]*scale : -INFINITY;
        acc[1][h] = live[1] ? acc[1][h]*scale : -INFINITY;
        float m = fmaxf(acc[0][h], acc[1][h]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o)); }
        if (lane == 0) { mx[warp][h] = m; }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float m = fmaxf(fmaxf(mx[0][h], mx[1][h]), fmaxf(mx[2][h], mx[3][h]));
        float s1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float w = live[r] ? expf(acc[r][h] - m) : 0.0f;
            sc[(tid*2 + r)*8 + h] = w;
            s1 += w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o); }
        if (lane == 0) { su[warp][h] = s1; }
        acc[0][h] = m;
    }
    __syncthreads();

    // rows 0-127 by warps 0 and 1, rows 128-255 by warps 2 and 3; a warp covers 128 dims
    const int part_id = warp >> 1, dim0 = (tid & 63)*4;
    const int64_t pid = ((int64_t(t)*gridDim.y + g)*gridDim.x + c)*2 + part_id;
    if ((tid & 63) < 8) { meta[pid*8 + tid % 8] = make_float2(acc[0][tid % 8], su[part_id*2][tid % 8] + su[part_id*2 + 1][tid % 8]); }
    float o[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { o[h][e] = 0.0f; }
    }
    for (int r0 = part_id*128; r0 < part_id*128 + 128; r0 += 8) {
        uint32_t u[8]; float d[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = where[r0 + i];
            if (at >= 0) {
                const char * p = cache + int64_t(at)*(4*QSA_HEAD) + (2 + g)*QSA_HEAD;
                u[i] = *(const uint32_t *) (p + 16 + dim0);
                d[i] = __half2float(((const half *) p)[dim0 >> 5]);
            } else if (at == -1) {
                u[i] = 0; d[i] = 0.0f;
            } else {
                const char * p = V + int64_t(-2 - at)*(2*QSA_HEAD) + g*QSA_HEAD + (dim0 >> 5)*34;
                const unsigned short * z = (const unsigned short *) (p + 2) + (dim0 & 31)/2;
                u[i] = z[0] | ((uint32_t) z[1] << 16);
                d[i] = __half2float(*(const half *) p);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 w0 = ((const float4 *) (sc + (r0 + i)*8))[0], w1 = ((const float4 *) (sc + (r0 + i)*8))[1];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float a = d[i]*(float) (int8_t) (u[i] >> (8*e));
                o[0][e] += a*w0.x; o[1][e] += a*w0.y; o[2][e] += a*w0.z; o[3][e] += a*w0.w;
                o[4][e] += a*w1.x; o[5][e] += a*w1.y; o[6][e] += a*w1.z; o[7][e] += a*w1.w;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) { *(float4 *) (part + (pid*8 + h)*256 + dim0) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]); }
}

static __global__ void k_qsa_merge(const float * __restrict__ part, const float2 * __restrict__ meta, float * __restrict__ dst, const int64_t sd_h, const int64_t sd_t, const int n_part) {
    const int h16 = blockIdx.x, t = blockIdx.y, g = h16 >> 3, h = h16 & 7, dim = threadIdx.x;
    const int64_t first = (int64_t(t)*2 + g)*n_part;
    float m = -INFINITY;
    for (int i = 0; i < n_part; ++i) { m = fmaxf(m, meta[(first + i)*8 + h].x); }
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < n_part; ++i) {
        const float2 x = meta[(first + i)*8 + h];
        if (x.y > 0.0f) { const float f = expf(x.x - m); den += f*x.y; num += f*part[((first + i)*8 + h)*256 + dim]; }
    }
    dst[t*sd_t + h16*sd_h + dim] = den > 0.0f ? num/den : 0.0f;
}

// 8 neighbouring lanes share a row, 32 bytes (one q8 block) each; q is laid out so the 8 lanes hit different banks
template<int CH, int NW> __launch_bounds__(NW*32)
static __global__ void k_qsa_attn2(
        const float * __restrict__ Q, const int64_t sq_h, const int64_t sq_t, const char * __restrict__ K, const char * __restrict__ V,
        const int32_t * __restrict__ rows, const half * __restrict__ rmask, const int n_list, const int32_t * __restrict__ tag, const char * __restrict__ cache,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale) {
    constexpr int T = NW*32, RW = CH/NW, PARTS = NW/2, PR = CH/PARTS;
    __shared__ __align__(16) float q[256*8];   // [dim in block 32][half 2][block 8][4 heads]
    __shared__ __align__(16) float sc[CH*8];   // [row][head]
    __shared__ int where[CH];
    __shared__ float red[T];                   // [warp*4 + sub][head]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, blk = lane & 7, sub = lane >> 3;
    const int c = blockIdx.x, g = blockIdx.y, t = blockIdx.z;
    for (int i = tid; i < 256*8; i += T) {
        const int d = i >> 3, h = i & 7;
        q[(((d & 31)*2 + (h >> 2))*8 + (d >> 5))*4 + (h & 3)] = Q[t*sq_t + (g*8 + h)*sq_h + d];
    }
    for (int row = tid; row < CH; row += T) {
        const int at = c*CH + row;
        const int cell = at < n_list ? rows[int64_t(t)*n_list + at] : -1;
        const bool live = cell >= 0 && __half2float(rmask[int64_t(t)*n_list + at]) == 0.0f;
        const int slot = live ? int((unsigned) cell % KV_CACHE_SLOTS) : 0;
        where[row] = !live ? -1 : tag[slot] == cell ? slot : -2 - cell;
    }
    __syncthreads();
    const int head = ((lane & 1) << 2) | (lane & 2) | ((lane & 4) >> 2);
    float m = -INFINITY;
    for (int p = 0; p < RW/4; p += 2) {
        uint4 v[2][2]; float s[2][8], d[2]; bool live[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int at = where[warp*RW + (p + r)*4 + sub];
            live[r] = at != -1;
            if (at >= -1) {
                const char * o = cache + int64_t(at < 0 ? 0 : at)*(4*QSA_HEAD) + g*QSA_HEAD;
                v[r][0] = ((const uint4 *) (o + 16))[blk*2]; v[r][1] = ((const uint4 *) (o + 16))[blk*2 + 1];
                d[r] = __half2float(((const half *) o)[blk]);
            } else {
                const char * o = K + int64_t(-2 - at)*(2*QSA_HEAD) + g*QSA_HEAD;
                v[r][0] = qsa_get16(nullptr, o, blk*2); v[r][1] = qsa_get16(nullptr, o, blk*2 + 1);
                d[r] = qsa_scale(nullptr, o, blk);
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) { s[r][h] = 0.0f; }
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t u[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) { const uint4 & x = v[r][w >> 2]; u[r] = (w & 3) == 0 ? x.x : (w & 3) == 1 ? x.y : (w & 3) == 2 ? x.z : x.w; }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 * qp = (const float4 *) q + (w*4 + e)*16 + blk;
                const float4 q0 = qp[0], q1 = qp[8];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float a = (float) (int8_t) (u[r] >> (8*e));
                    s[r][0] += a*q0.x; s[r][1] += a*q0.y; s[r][2] += a*q0.z; s[r][3] += a*q0.w;
                    s[r][4] += a*q1.x; s[r][5] += a*q1.y; s[r][6] += a*q1.z; s[r][7] += a*q1.w;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int h = 0; h < 8; ++h) { s[r][h] *= d[r]; }
            float a4[4], a2[2];
#pragma unroll
            for (int h = 0; h < 4; ++h) { const bool b = lane & 1; a4[h] = (b ? s[r][h + 4] : s[r][h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? s[r][h] : s[r][h + 4], 1); }
#pragma unroll
            for (int h = 0; h < 2; ++h) { const bool b = lane & 2; a2[h] = (b ? a4[h + 2] : a4[h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a4[h] : a4[h + 2], 2); }
            const bool b = lane & 4;
            float x = ((b ? a2[1] : a2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a2[0] : a2[1], 4))*scale;
            x = live[r] ? x : -INFINITY;
            m = fmaxf(m, x);
            sc[(warp*RW + (p + r)*4 + sub)*8 + head] = x;
        }
    }
    red[(warp*4 + sub)*8 + head] = m;
    __syncthreads();
    const int h1 = tid & 7;
    m = -INFINITY;
#pragma unroll
    for (int i = 0; i < NW*4; ++i) { m = fmaxf(m, red[i*8 + h1]); }
    __syncthreads();
    float su = 0.0f;
    for (int i = tid; i < CH*8; i += T) { const float x = sc[i], w = x == -INFINITY || where[i >> 3] == -1 ? 0.0f : expf(x - m); sc[i] = w; su += w; }
    red[tid] = su;
    __syncthreads();

    const int part_id = warp >> 1, dim0 = (tid & 63)*4;
    const int64_t pid = ((int64_t(t)*gridDim.y + g)*gridDim.x + c)*PARTS + part_id;
    if ((tid & 63) < 8) {
        // the parts share one maximum; the whole sum goes to part 0
        su = 0.0f;
        if (part_id == 0) {
#pragma unroll
            for (int i = 0; i < NW*4; ++i) { su += red[i*8 + h1]; }
        }
        meta[pid*8 + h1] = make_float2(m, su);
    }
    float o[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { o[h][e] = 0.0f; }
    }
    for (int r0 = part_id*PR; r0 < part_id*PR + PR; r0 += 8) {
        uint32_t u[8]; float d[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = where[r0 + i];
            if (at >= 0) {
                const char * p = cache + int64_t(at)*(4*QSA_HEAD) + (2 + g)*QSA_HEAD;
                u[i] = *(const uint32_t *) (p + 16 + dim0);
                d[i] = __half2float(((const half *) p)[dim0 >> 5]);
            } else if (at == -1) {
                u[i] = 0; d[i] = 0.0f;
            } else {
                const char * p = V + int64_t(-2 - at)*(2*QSA_HEAD) + g*QSA_HEAD + (dim0 >> 5)*34;
                const unsigned short * z = (const unsigned short *) (p + 2) + (dim0 & 31)/2;
                u[i] = z[0] | ((uint32_t) z[1] << 16);
                d[i] = __half2float(*(const half *) p);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 w0 = ((const float4 *) (sc + (r0 + i)*8))[0], w1 = ((const float4 *) (sc + (r0 + i)*8))[1];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float a = d[i]*(float) (int8_t) (u[i] >> (8*e));
                o[0][e] += a*w0.x; o[1][e] += a*w0.y; o[2][e] += a*w0.z; o[3][e] += a*w0.w;
                o[4][e] += a*w1.x; o[5][e] += a*w1.y; o[6][e] += a*w1.z; o[7][e] += a*w1.w;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) { *(float4 *) (part + (pid*8 + h)*256 + dim0) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]); }
}
// parts without a sum still carry weighted values
static __global__ void k_qsa_merge2(const float * __restrict__ part, const float2 * __restrict__ meta, float * __restrict__ dst, const int64_t sd_h, const int64_t sd_t, const int n_part) {
    const int h16 = blockIdx.x, t = blockIdx.y, g = h16 >> 3, h = h16 & 7, dim = threadIdx.x;
    const int64_t first = (int64_t(t)*2 + g)*n_part;
    float m = -INFINITY;
    for (int i = 0; i < n_part; ++i) { m = fmaxf(m, meta[(first + i)*8 + h].x); }
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < n_part; ++i) {
        const float2 x = meta[(first + i)*8 + h];
        if (x.x > -1e30f) { const float f = expf(x.x - m); den += f*x.y; num += f*part[((first + i)*8 + h)*256 + dim]; }
    }
    dst[t*sd_t + h16*sd_h + dim] = den > 0.0f ? num/den : 0.0f;
}

static bool ggml_cuda_flash_attn_ext_qsa_direct(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool host_only = false) {
    static const bool on = !getenv("GGML_CUDA_QSA_DIRECT") || atoi(getenv("GGML_CUDA_QSA_DIRECT")) != 0;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    const int64_t n_list = rows->ne[0], n_t = Q->ne[3];
    float params[3]; memcpy(params, dst->op_params, sizeof(params));
    if (!on || n_t > 8 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || Q->ne[0] != 256 || V->ne[0] != 256 || Q->ne[1] != 1 || Q->ne[2] != 16 ||
            K->ne[2] != 2 || V->ne[2] != 2 || K->nb[1] != 2*QSA_HEAD || V->nb[1] != 2*QSA_HEAD || rows->ne[1] != n_t || dst->src[4] != nullptr || !mask || mask->type != GGML_TYPE_F16 ||
            mask->ne[0] != n_list || mask->ne[3] != n_t || !ggml_is_contiguous(mask) || !ggml_is_contiguous(dst) || params[1] != 0.0f || params[2] != 0.0f || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    kv_row_cache * cache = kv_row_cache_get(K->data, V->data, K->nb[1], V->nb[1]);
    if (cache == nullptr) { return false; }
    cudaStream_t stream = ctx.stream();
    const int n_refs = n_list*n_t, chunks = (n_list + QSA_CH - 1)/QSA_CH;
    static const bool shared = !getenv("GGML_CUDA_QSA_SHARED") || atoi(getenv("GGML_CUDA_QSA_SHARED")) != 0; // 8 lanes per row
    static const int ch2_env = getenv("GGML_CUDA_QSA_CH2") ? atoi(getenv("GGML_CUDA_QSA_CH2")) : 0;
    static const int fill_vec = getenv("GGML_CUDA_QSA_FILL_VEC") ? atoi(getenv("GGML_CUDA_QSA_FILL_VEC")) : 0;
    const int ch2 = (ch2_env == 32) ? 32 : (ch2_env == 16) ? 16 : 96;
    const int nw2 = (ch2 == 16) ? 2 : 4;
    const int chunks2 = (n_list + ch2 - 1)/ch2, n_part = shared ? chunks2*(nw2/2) : 2*chunks;
    const int32_t * refs = (const int32_t *) rows->data;
    ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) n_t*2*n_part*8*256);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_t*2*n_part*8);
    static const int fuse_prep = getenv("GGML_CUDA_QSA_FUSE_PREP") ? atoi(getenv("GGML_CUDA_QSA_FUSE_PREP")) : 0;
    static const bool flush = getenv("GGML_CUDA_QSA_FLUSH") != nullptr; // test only: never reuse a cached row
    if (flush) { CUDA_CHECK(cudaMemsetAsync(cache->tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream)); }
    ggml_cuda_pool_alloc<int32_t> saved(ctx.pool(), KV_CACHE_SLOTS);
    if (host_only) {
        CUDA_CHECK(cudaMemcpyAsync(saved.ptr, cache->tag, KV_CACHE_SLOTS*sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(cache->tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
    } else if (fuse_prep && n_refs <= 2048 && uintptr_t(K->data) % 16 == 0 && uintptr_t(V->data) % 16 == 0 && uintptr_t(cache->rows) % 16 == 0) {
        k_qsa_prep_fill<<<1, 512, 0, stream>>>(refs, n_refs, (const char *) K->data, (const char *) V->data, cache->tag, cache->claim, cache->rows);
    } else {
        ggml_cuda_pool_alloc<int32_t> miss(ctx.pool(), 1 + KV_CACHE_SLOTS);
        CUDA_CHECK(cudaMemsetAsync(miss.ptr, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(cache->claim, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
        k_qsa_claim<<<(n_refs + 255)/256, 256, 0, stream>>>(refs, n_refs, cache->tag, cache->claim, miss.ptr, 0);
        k_qsa_claim<<<(n_refs + 255)/256, 256, 0, stream>>>(refs, n_refs, cache->tag, cache->claim, miss.ptr, 1);
        if (fill_vec && uintptr_t(K->data) % 16 == 0 && uintptr_t(V->data) % 16 == 0 && uintptr_t(cache->rows) % 16 == 0) {
            k_qsa_fill_vec<<<192, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, miss.ptr, cache->tag, cache->rows);
        } else {
            k_qsa_fill <<<192, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, miss.ptr, cache->tag, cache->rows);
        }
    }
    if (shared) {
        if (ch2 == 32) {
            k_qsa_attn2<32, 4><<<dim3(chunks2, 2, n_t), 4*32, 0, stream>>>((const float *) Q->data, Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float), (const char *) K->data, (const char *) V->data,
                refs, (const half *) mask->data, (int) n_list, cache->tag, cache->rows, part.ptr, meta.ptr, params[0]);
        } else if (ch2 == 16) {
            k_qsa_attn2<16, 2><<<dim3(chunks2, 2, n_t), 2*32, 0, stream>>>((const float *) Q->data, Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float), (const char *) K->data, (const char *) V->data,
                refs, (const half *) mask->data, (int) n_list, cache->tag, cache->rows, part.ptr, meta.ptr, params[0]);
        } else {
            k_qsa_attn2<96, 4><<<dim3(chunks2, 2, n_t), 4*32, 0, stream>>>((const float *) Q->data, Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float), (const char *) K->data, (const char *) V->data,
                refs, (const half *) mask->data, (int) n_list, cache->tag, cache->rows, part.ptr, meta.ptr, params[0]);
        }
        k_qsa_merge2<<<dim3(16, n_t, 1), 256, 0, stream>>>(part.ptr, meta.ptr, (float *) dst->data, dst->nb[1]/sizeof(float), dst->nb[3]/sizeof(float), n_part);
    } else {
        k_qsa_attn <<<dim3(chunks, 2, n_t), QSA_T, 0, stream>>>((const float *) Q->data, Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float), (const char *) K->data, (const char *) V->data,
            refs, (const half *) mask->data, (int) n_list, cache->tag, cache->rows, part.ptr, meta.ptr, params[0]);
        k_qsa_merge<<<dim3(16, n_t, 1), 256, 0, stream>>>(part.ptr, meta.ptr, (float *) dst->data, dst->nb[1]/sizeof(float), dst->nb[3]/sizeof(float), 2*chunks);
    }
    if (host_only) { CUDA_CHECK(cudaMemcpyAsync(cache->tag, saved.ptr, KV_CACHE_SLOTS*sizeof(int32_t), cudaMemcpyDeviceToDevice, stream)); }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Prompt batches with row lists: neighbouring tokens select mostly the same cells. Each group of tokens gets the union of
// its cells as a small dense f16 cache plus a mask, and runs through the tile kernel, which shares K/V rows between query
// heads and tokens (the vec kernel reads them once per head and token). Returns false if the K/V layout is not supported.
static bool ggml_cuda_flash_attn_ext_rows_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int group = getenv("GGML_CUDA_KV_TILE") ? atoi(getenv("GGML_CUDA_KV_TILE")) : 128;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_tokens = Q->ne[3];
    const int64_t n_list   = rows->ne[0];
    static const bool small = !getenv("GGML_CUDA_KV_TILE_SMALL") || atoi(getenv("GGML_CUDA_KV_TILE_SMALL")) != 0;
    const bool sync = ggml_cuda_fattn_kv_gather_needs_sync(dst);
    if (group <= 0 || (!sync && (!small || n_tokens > 8)) || K->type != V->type || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0) || Q->ne[0] != 256 || V->ne[0] != 256 ||
            Q->ne[1] != 1 || K->ne[2] != V->ne[2] || rows->ne[1] != n_tokens || dst->src[4] != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst) || !mask || mask->type != GGML_TYPE_F16 ||
            mask->ne[0] != n_list || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != n_tokens || !ggml_is_contiguous(mask) || !ggml_is_contiguous(dst)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int n_chunks = (n_kv + KV_GATHER_CHUNK - 1) / KV_GATHER_CHUNK;

    for (int64_t t0 = 0; t0 < n_tokens; t0 += group) {
        const int64_t n_t    = std::min<int64_t>(group, n_tokens - t0);
        const int     n_refs = n_t*n_list;
        const int32_t * rows_t = (const int32_t *) rows->data + t0*n_list;

        ggml_cuda_pool_alloc<int32_t> flags(ctx.pool(), n_kv);
        ggml_cuda_pool_alloc<int32_t> base (ctx.pool(), KV_GATHER_CHUNK + 1);
        CUDA_CHECK(cudaMemsetAsync(flags.ptr, 0, n_kv*sizeof(int32_t), stream));
        k_kv_gather_mark <<<std::min(256, (n_refs + 255)/256), 256, 0, stream>>>(rows_t, flags.ptr, n_refs);
        k_kv_gather_count<<<n_chunks, KV_GATHER_CHUNK, 0, stream>>>(flags.ptr, base.ptr, (int) n_kv);
        k_kv_gather_base <<<1,        KV_GATHER_CHUNK, 0, stream>>>(base.ptr, n_chunks);
        int32_t total = std::min<int64_t>(n_kv, n_refs);
        if (sync) {
            CUDA_CHECK(cudaMemcpyAsync(&total, base.ptr + KV_GATHER_CHUNK, sizeof(total), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        const int64_t n_rows  = std::max<int64_t>(GGML_PAD(total, 1024), 1024); // few distinct sizes for the pool
        const int64_t n_mask  = GGML_PAD(n_t, sync ? 64 : 16);
        const int     n_hkv   = K->ne[2];
        const int     bph     = K->ne[0]/QK8_0;

        ggml_cuda_pool_alloc<int32_t> list (ctx.pool(), n_rows);
        ggml_cuda_pool_alloc<char>    raw  (ctx.pool(), n_rows*std::max(K->nb[1], V->nb[1]));
        ggml_cuda_pool_alloc<half>    K_c  (ctx.pool(), n_rows*n_hkv*K->ne[0]);
        ggml_cuda_pool_alloc<half>    V_c  (ctx.pool(), n_rows*n_hkv*V->ne[0]);
        ggml_cuda_pool_alloc<half>    m_c  (ctx.pool(), n_rows*n_mask);

        k_kv_gather_index<<<n_chunks, KV_GATHER_CHUNK, 0, stream>>>(flags.ptr, base.ptr, list.ptr, (int) n_kv);
        const ggml_tensor * kv[2] = {K, V};
        half * out[2] = {K_c.ptr, V_c.ptr};
        const bool fits = K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0 && n_hkv*bph % 4 == 0;
        kv_row_cache * cache = !sync && fits && K->type != GGML_TYPE_Q8_0 ? kv_row_cache_get(K->data, V->data, K->nb[1], V->nb[1]) : nullptr;
        if (cache != nullptr) {
            const int32_t * live = base.ptr + KV_GATHER_CHUNK;
            const int nb_list = std::max<int64_t>(1, std::min<int64_t>(64, n_rows/256));
            CUDA_CHECK(cudaMemsetAsync(cache->claim, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
            k_kv_cache_claim<<<nb_list, 256, 0, stream>>>(list.ptr, live, cache->tag, cache->claim, 0);
            k_kv_cache_claim<<<nb_list, 256, 0, stream>>>(list.ptr, live, cache->tag, cache->claim, 1);
            k_kv_cache_fill <<<192, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, list.ptr, live, cache->tag, cache->claim, cache->rows, int(K->nb[1]/16), int(V->nb[1]/16));
            CUDA_CHECK(cudaGetLastError());
        }
        if (!sync && fits) {
            for (int i = 0; i < 2; ++i) {
                const int64_t cs = K->nb[1] + V->nb[1], co = i == 0 ? 0 : K->nb[1];
                const char * rows_c = cache ? cache->rows : nullptr; const int32_t * tag = cache ? cache->tag : nullptr;
                if (kv[i]->type == GGML_TYPE_Q8_0) {
                    k_kv_cache_to_f16<block_q8_0><<<192, 256, 0, stream>>>((const char *) kv[i]->data, rows_c, list.ptr, base.ptr + KV_GATHER_CHUNK, tag, out[i], (int) n_rows, n_hkv, bph, kv[i]->nb[1], cs, co);
                } else {
                    k_kv_cache_to_f16<block_q4_0><<<192, 256, 0, stream>>>((const char *) kv[i]->data, rows_c, list.ptr, base.ptr + KV_GATHER_CHUNK, tag, out[i], (int) n_rows, n_hkv, bph, kv[i]->nb[1], cs, co);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
        for (int i = 0; i < 2; ++i) {
            k_kv_gather_copy<<<256, 256, 0, stream>>>((const char *) kv[i]->data, raw.ptr, list.ptr, base.ptr + KV_GATHER_CHUNK, int(kv[i]->nb[1]/16), kv[i]->nb[1]);
            if (kv[i]->type == GGML_TYPE_Q8_0) {
                k_kv_gather_to_f16<block_q8_0><<<1024, 32, 0, stream>>>(raw.ptr, out[i], base.ptr + KV_GATHER_CHUNK, (int) n_rows, n_hkv, bph, kv[i]->nb[1]);
            } else {
                k_kv_gather_to_f16<block_q4_0><<<1024, 32, 0, stream>>>(raw.ptr, out[i], base.ptr + KV_GATHER_CHUNK, (int) n_rows, n_hkv, bph, kv[i]->nb[1]);
            }
        }
        }
        k_kv_gather_fill_inf<<<256, 256, 0, stream>>>(m_c.ptr, n_rows*n_mask);
        k_kv_gather_mask<<<dim3(8, n_t, 1), 256, 0, stream>>>(rows_t, (const half *) mask->data + t0*n_list, flags.ptr, m_c.ptr, (int) n_list, (int) n_rows);
        CUDA_CHECK(cudaGetLastError());

        // the same op with the tokens as query columns instead of sequences
        auto dense = [](const ggml_tensor * src, void * data, int64_t ne1, int64_t ne2, size_t nb1, size_t nb2) {
            ggml_tensor t = *src;
            t.data = data; t.view_src = nullptr;
            t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = 1;
            t.nb[1] = nb1; t.nb[2] = nb2; t.nb[3] = nb2*ne2;
            return t;
        };
        ggml_tensor Q2 = dense(Q, (char *) Q->data + t0*Q->nb[3], n_t, Q->ne[2], Q->nb[3], Q->nb[2]);
        ggml_tensor K2 = dense(K, K_c.ptr, n_rows, n_hkv, K->ne[0]*sizeof(half), K->ne[0]*sizeof(half)*n_rows);
        ggml_tensor V2 = dense(V, V_c.ptr, n_rows, n_hkv, V->ne[0]*sizeof(half), V->ne[0]*sizeof(half)*n_rows);
        K2.type = V2.type = GGML_TYPE_F16;
        K2.nb[0] = V2.nb[0] = sizeof(half);
        ggml_tensor m2 = dense(mask, m_c.ptr, n_mask, 1, n_rows*sizeof(half), n_rows*sizeof(half)*n_mask);
        m2.ne[0] = n_rows;
        // dst: [head_dim, n_head, 1, n_tokens] -> [head_dim, n_head, n_t, 1]
        ggml_tensor d2 = dense(dst, (char *) dst->data + t0*dst->nb[3], dst->ne[1], n_t, dst->nb[1], dst->nb[3]);
        d2.src[0] = &Q2; d2.src[1] = &K2; d2.src[2] = &V2; d2.src[3] = &m2; d2.src[5] = nullptr;
        ggml_cuda_flash_attn_ext_tile(ctx, &d2);
    }
    return true;
}

// [TAG_PF250_QSA_BULK_DMA] Opt-in (default OFF) bulk host-KV DMA + direct flash_attn_tile(use_kv_rows=true)
// for QSA prefill batches (n_kv > 32K, Q8_0/Q4_0, DKQ=DV=256, GQA multiple of 8).
// Avoids 160x cudaStreamSynchronize/ub, random 544B PCIe reads, union-row blowup, and 512 MiB F16 expansion.
struct qsa_bulk_kv_slot {
    char *       K_dev           = nullptr;
    char *       V_dev           = nullptr;
    size_t       K_cap           = 0;
    size_t       V_cap           = 0;
    cudaEvent_t  ev_dma_done     = nullptr;
    cudaEvent_t  ev_fa_done      = nullptr;
    bool         fa_recorded     = false;

    const void * pf_K_host       = nullptr;
    const void * pf_V_host       = nullptr;
    size_t       pf_K_bytes      = 0;
    size_t       pf_V_bytes      = 0;
    size_t       pf_K_nb1        = 0;
    size_t       pf_V_nb1        = 0;
    int64_t      pf_n_kv         = 0;
    ggml_type    pf_type         = GGML_TYPE_COUNT;
    bool         pf_dma_inflight = false;
    bool         pf_valid        = false;
    bool         pf_dirty_K      = false;
    bool         pf_dirty_V      = false;
};

// [TAG_PF250_QSA_L0_PREFETCH] Layer-0 prefetch + ev_graph_done + patch_rows flat/dual-write + overlap log.
struct qsa_bulk_mirror_hint {
    const void * host_root = nullptr;
    char       * dev_ptr   = nullptr;
    int64_t      n_kv      = 0;
    size_t       nb1       = 0;
    ggml_type    type      = GGML_TYPE_COUNT;
    bool         active    = false;
    bool         mirrored  = false;
};

struct qsa_bulk_kv_state {
    qsa_bulk_kv_slot     slots[2];
    cudaStream_t         dma_stream          = nullptr;
    cudaEvent_t          ev_graph_done       = nullptr;
    bool                 graph_done_recorded = false;
    int                  cur_slot            = 0;
    bool                 any_prefetch_active = false;
    bool                 oom_logged          = false;
    bool                 first_logged        = false;
    qsa_bulk_mirror_hint mirror;
    /* TAG_PF250_QSA_DBUF_FIX */
    bool                 xub_seen_any        = false;
    bool                 xub_has_first       = false;
    int                  xub_armed_slot      = -1;
    const void *         xub_K_host          = nullptr;
    const void *         xub_V_host          = nullptr;
    size_t               xub_K_nb1           = 0;
    size_t               xub_V_nb1           = 0;
    int64_t              xub_n_kv            = 0;
    ggml_type            xub_type            = GGML_TYPE_COUNT;
    int64_t              stat_fa_calls       = 0;
    int64_t              stat_pf_hits        = 0;
    int64_t              stat_pf_tail_hits   = 0;
};

static qsa_bulk_kv_state & qsa_bulk_state(const int device) {
    static qsa_bulk_kv_state st[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return st[device];
}

static bool ggml_cuda_qsa_bulk_enabled() {
    static const bool on = getenv("GGML_CUDA_QSA_BULK_KV_ROWS") && atoi(getenv("GGML_CUDA_QSA_BULK_KV_ROWS")) != 0;
    return on;
}

static bool ggml_cuda_qsa_bulk_double_buf_enabled() {
    static const bool on = ggml_cuda_qsa_bulk_enabled() &&
        getenv("GGML_CUDA_QSA_BULK_DOUBLE_BUF") && atoi(getenv("GGML_CUDA_QSA_BULK_DOUBLE_BUF")) != 0;
    return on;
}

static bool ggml_cuda_qsa_bulk_dbuf_fix_enabled() {
    static const bool on = ggml_cuda_qsa_bulk_double_buf_enabled() &&
        getenv("GGML_CUDA_QSA_BULK_DBUF_FIX") && atoi(getenv("GGML_CUDA_QSA_BULK_DBUF_FIX")) != 0;
    return on;
}

static bool ggml_cuda_qsa_bulk_xub_prefetch_enabled() {
    static const bool on = ggml_cuda_qsa_bulk_dbuf_fix_enabled() &&
        getenv("GGML_CUDA_QSA_BULK_XUB_PREFETCH") && atoi(getenv("GGML_CUDA_QSA_BULK_XUB_PREFETCH")) != 0;
    return on;
}

static int64_t ggml_cuda_qsa_bulk_min_kv() {
    static const int64_t v = getenv("GGML_CUDA_QSA_BULK_MIN_KV") ? atoll(getenv("GGML_CUDA_QSA_BULK_MIN_KV")) : 32769;
    return v;
}

static int64_t ggml_cuda_qsa_bulk_max_kv() {
    static const int64_t v = getenv("GGML_CUDA_QSA_BULK_MAX_KV") ? atoll(getenv("GGML_CUDA_QSA_BULK_MAX_KV")) : 262144;
    return v;
}

static int64_t ggml_cuda_qsa_bulk_min_tokens() {
    static const int64_t v = getenv("GGML_CUDA_QSA_BULK_MIN_TOKENS") ? atoll(getenv("GGML_CUDA_QSA_BULK_MIN_TOKENS")) : 9;
    return v;
}

static bool ggml_cuda_qsa_bulk_prefetch_l0_enabled() {
    static const bool on = ggml_cuda_qsa_bulk_double_buf_enabled() &&
        getenv("GGML_CUDA_QSA_BULK_PREFETCH_L0") && atoi(getenv("GGML_CUDA_QSA_BULK_PREFETCH_L0")) != 0;
    return on;
}

static int ggml_cuda_qsa_bulk_patch_mode() {
    static const int v = getenv("GGML_CUDA_QSA_BULK_PATCH_MODE") ? atoi(getenv("GGML_CUDA_QSA_BULK_PATCH_MODE")) : 0;
    return v;
}

static void qsa_bulk_refresh_active(qsa_bulk_kv_state & st) {
    st.any_prefetch_active = st.slots[0].pf_valid || st.slots[1].pf_valid;
}

static bool qsa_bulk_ensure_events(qsa_bulk_kv_slot & s) {
    if (!s.ev_dma_done) {
        if (cudaEventCreateWithFlags(&s.ev_dma_done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!s.ev_fa_done) {
        if (cudaEventCreateWithFlags(&s.ev_fa_done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

static bool qsa_bulk_ensure_capacity(qsa_bulk_kv_state & st, qsa_bulk_kv_slot & s, const size_t nk, const size_t nv) {
    if (!qsa_bulk_ensure_events(s)) {
        return false;
    }
    if (s.K_cap >= nk && s.V_cap >= nv) {
        return true;
    }
    if (s.pf_dma_inflight) {
        (void) cudaEventSynchronize(s.ev_dma_done);
        s.pf_dma_inflight = false;
    }
    if (s.fa_recorded) {
        (void) cudaEventSynchronize(s.ev_fa_done);
        s.fa_recorded = false;
    }
    if (s.K_dev) { (void) cudaFree(s.K_dev); s.K_dev = nullptr; s.K_cap = 0; }
    if (s.V_dev) { (void) cudaFree(s.V_dev); s.V_dev = nullptr; s.V_cap = 0; }
    s.pf_valid = false;
    qsa_bulk_refresh_active(st);
    const size_t pad_unit = ggml_cuda_qsa_bulk_xub_prefetch_enabled() ? (size_t(16) << 20) : size_t(16);
    const size_t k_alloc  = GGML_PAD(nk, pad_unit);
    const size_t v_alloc  = GGML_PAD(nv, pad_unit);
    if (cudaMalloc(&s.K_dev, k_alloc) != cudaSuccess || cudaMalloc(&s.V_dev, v_alloc) != cudaSuccess) {
        (void) cudaGetLastError();
        if (s.K_dev) { (void) cudaFree(s.K_dev); s.K_dev = nullptr; }
        if (s.V_dev) { (void) cudaFree(s.V_dev); s.V_dev = nullptr; }
        if (!st.oom_logged) {
            st.oom_logged = true;
            fprintf(stderr, "QSA_BULK: cudaMalloc failed for %.1f MiB (K=%.1f + V=%.1f MiB), falling back to rows_tile\n",
                (k_alloc + v_alloc) / 1048576.0, k_alloc / 1048576.0, v_alloc / 1048576.0);
        }
        return false;
    }
    s.K_cap = k_alloc;
    s.V_cap = v_alloc;
    return true;
}

static bool qsa_bulk_eligible(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) { return false; }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    if (!Q || !K || !V || !mask || !rows || dst->src[4] != nullptr) { return false; }
    if (!ggml_cuda_fattn_kv_on_host(dst)) { return false; }

    const int64_t n_kv     = K->ne[1];
    const int64_t n_tokens = Q->ne[3];
    const int64_t n_list   = rows->ne[0];
    if (n_kv < ggml_cuda_qsa_bulk_min_kv() || n_kv > ggml_cuda_qsa_bulk_max_kv()) { return false; }
    if (n_tokens < ggml_cuda_qsa_bulk_min_tokens() || n_tokens <= 0) { return false; }
    if (K->type != V->type || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0)) { return false; }
    if (Q->ne[0] != 256 || V->ne[0] != 256 || K->ne[0] != 256 || Q->ne[1] != 1) { return false; }
    if (K->ne[2] != V->ne[2] || K->ne[2] <= 0 || K->ne[3] != 1 || V->ne[3] != 1 || V->ne[1] != n_kv) { return false; }
    if (Q->ne[2] % K->ne[2] != 0 || ((Q->ne[2] / K->ne[2]) % 8) != 0) { return false; }
    if (K->data == V->data) { return false; }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) { return false; }
    if (K->nb[1] != K->nb[2] * K->ne[2] || V->nb[1] != V->nb[2] * V->ne[2]) { return false; }
    if (K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[2] % 16 != 0) { return false; }
    if (uintptr_t(K->data) % 16 != 0 || uintptr_t(V->data) % 16 != 0) { return false; }
    if (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || rows->ne[1] != n_tokens || n_list <= 0 || (n_list % FATTN_KQ_STRIDE) != 0) { return false; }
    if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[0] != n_list || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != n_tokens) { return false; }
    if (!ggml_is_contiguous(dst) || ggml_flash_attn_ext_bias_is_indexed(dst)) { return false; }

    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    if (params[1] != 0.0f || params[2] != 0.0f) { return false; }
    return true;
}

static __global__ void k_qsa_bulk_patch_rows(
        const char * __restrict__ host,
        char       * __restrict__ dev,
        const int32_t * __restrict__ idx,
        const int n_idx,
        const int step,
        const int64_t n_kv,
        const int words,
        const int64_t row_bytes) {
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int j = blockIdx.x * warps + warp; j < n_idx; j += gridDim.x * warps) {
        const int64_t row = (step == 2) ? ((const int64_t *) idx)[j] : (int64_t) idx[j];
        if (row < 0 || row >= n_kv) { continue; }
        const int4 * s = (const int4 *) (host + row * row_bytes);
        int4       * d = (int4 *)       (dev  + row * row_bytes);
        for (int c = lane; c < words; c += 32) {
            d[c] = s[c];
        }
    }
}

template <int WORDS>
static __global__ void k_qsa_bulk_patch_rows_flat(
        const char    * __restrict__ host,
        char          * __restrict__ dev,
        const int32_t * __restrict__ idx,
        const int n_idx,
        const int step,
        const int64_t n_kv,
        const int64_t row_bytes) {
    const int64_t total = int64_t(n_idx) * WORDS;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total; g += stride) {
        const int j = (int) (g / WORDS);
        const int c = (int) (g - int64_t(j) * WORDS);
        const int64_t row = (step == 2) ? ((const int64_t *) idx)[j] : (int64_t) idx[j];
        if (row < 0 || row >= n_kv) { continue; }
        const int4 * s = (const int4 *) (host + row * row_bytes);
        int4       * d = (int4 *)       (dev  + row * row_bytes);
        d[c] = s[c];
    }
}

bool ggml_cuda_qsa_bulk_consume_mirror(
        const int device, const ggml_tensor * node, char ** dev_ptr_out, int64_t * n_kv_out) {
    if (__builtin_expect(ggml_cuda_qsa_bulk_patch_mode() != 2, 1)) { return false; }
    if (!ggml_cuda_qsa_bulk_double_buf_enabled() || !node) { return false; }
    qsa_bulk_kv_state & st = qsa_bulk_state(device);
    qsa_bulk_mirror_hint & m = st.mirror;
    if (!m.active || m.mirrored) { return false; }
    const ggml_tensor * root = node->view_src ? node->view_src : node;
    if (root->data != m.host_root || node->data != root->data || node->type != m.type ||
        node->nb[1] != m.nb1 || node->ne[0] != 512 || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    *dev_ptr_out = m.dev_ptr;
    *n_kv_out    = m.n_kv;
    m.mirrored   = true;
    return true;
}

static void qsa_bulk_invalidate_host_ptr(const void * data) {
    if (!ggml_cuda_qsa_bulk_double_buf_enabled()) { return; }
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        qsa_bulk_kv_state & st = qsa_bulk_state(dev);
        if (!st.any_prefetch_active) { continue; }
        for (qsa_bulk_kv_slot & s : st.slots) {
            if (!s.pf_valid) { continue; }
            const bool hit_K = (data == nullptr || data == s.pf_K_host);
            const bool hit_V = (data == nullptr || data == s.pf_V_host);
            if ((hit_K || hit_V) && s.pf_dma_inflight) {
                (void) cudaEventSynchronize(s.ev_dma_done);
                s.pf_dma_inflight = false;
            }
            if (hit_K) { s.pf_dirty_K = true; }
            if (hit_V) { s.pf_dirty_V = true; }
        }
    }
}

static bool qsa_bulk_node_is_patchable_set_rows(const ggml_tensor * node, const qsa_bulk_kv_slot & s, const bool is_K) {
    if (node->op != GGML_OP_SET_ROWS) { return false; }
    const ggml_tensor * root = node->view_src ? node->view_src : node;
    const ggml_tensor * idx  = node->src[1];
    const size_t want_nb1    = is_K ? s.pf_K_nb1 : s.pf_V_nb1;
    return idx != nullptr && node->data == root->data &&
           node->type == s.pf_type && node->nb[1] == want_nb1 && (want_nb1 % 16) == 0 &&
           (ggml_cuda_qsa_bulk_dbuf_fix_enabled()
               ? (node->ne[1] >= 1 && node->ne[2] == 1 && node->ne[3] == 1)
               : (node->ne[1] <= s.pf_n_kv)) &&
           ggml_is_contiguous(idx) && (idx->type == GGML_TYPE_I32 || idx->type == GGML_TYPE_I64) &&
           idx->ne[1] == 1 && idx->ne[2] == 1;
}

static bool qsa_bulk_is_noop_node(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_qsa_bulk_pre_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (!ggml_cuda_qsa_bulk_double_buf_enabled()) { return; }
    qsa_bulk_kv_state & st = qsa_bulk_state(ctx.device);
    st.mirror = {};
    if (__builtin_expect(!st.any_prefetch_active, 1)) { return; }
    if (qsa_bulk_is_noop_node(node)) { return; }
    const int patch_mode = ggml_cuda_qsa_bulk_patch_mode();
    const ggml_tensor * root = node->view_src ? node->view_src : node;
    for (qsa_bulk_kv_slot & s : st.slots) {
        if (!s.pf_valid) { continue; }
        const bool hit_K = (root->data == s.pf_K_host);
        const bool hit_V = (root->data == s.pf_V_host);
        if (!hit_K && !hit_V) { continue; }
        const bool patchable = (hit_K != hit_V) && qsa_bulk_node_is_patchable_set_rows(node, s, hit_K);
        if (patch_mode == 1 && patchable) {
            // Full-duplex PCIe: let SET_ROWS TX to host overlap H2D DMA RX; wait in post_node before patch_rows.
            continue;
        }
        if (s.pf_dma_inflight) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), s.ev_dma_done, 0));
            s.pf_dma_inflight = false;
        }
        if (patch_mode == 2 && patchable &&
            node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            node->ne[0] == 512 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ((uintptr_t(node->data) | node->nb[1] | node->nb[2] | node->nb[3]) % 16 == 0)) {
            st.mirror.host_root = root->data;
            st.mirror.dev_ptr   = hit_K ? s.K_dev : s.V_dev;
            st.mirror.n_kv      = s.pf_n_kv;
            st.mirror.nb1       = hit_K ? s.pf_K_nb1 : s.pf_V_nb1;
            st.mirror.type      = s.pf_type;
            st.mirror.active    = true;
            st.mirror.mirrored  = false;
        }
    }
}

void ggml_cuda_qsa_bulk_post_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int idx_node) {
    if (!ggml_cuda_qsa_bulk_double_buf_enabled()) { return; }
    qsa_bulk_kv_state & st = qsa_bulk_state(ctx.device);
    const ggml_tensor * node = cgraph->nodes[idx_node];

    // 1. Keep any active prefetch coherent if node wrote its host K or V buffer.
    if (st.any_prefetch_active && !qsa_bulk_is_noop_node(node)) {
        const ggml_tensor * root = node->view_src ? node->view_src : node;
        for (qsa_bulk_kv_slot & s : st.slots) {
            if (!s.pf_valid) { continue; }
            const bool hit_K = (root->data == s.pf_K_host);
            const bool hit_V = (root->data == s.pf_V_host);
            if (!hit_K && !hit_V) { continue; }
            if (s.pf_dma_inflight) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), s.ev_dma_done, 0));
                s.pf_dma_inflight = false;
            }
            if (qsa_bulk_node_is_patchable_set_rows(node, s, hit_K)) {
                const bool did_mirror = st.mirror.active && st.mirror.mirrored &&
                    st.mirror.dev_ptr == (hit_K ? s.K_dev : s.V_dev);
                if (!did_mirror) {
                    const ggml_tensor * ridx = node->src[1];
                    const int n_idx = (int) ggml_nelements(ridx);
                    if (n_idx > 0) {
                        const int step = ridx->type == GGML_TYPE_I64 ? 2 : 1;
                        const int64_t rb = (int64_t) (hit_K ? s.pf_K_nb1 : s.pf_V_nb1);
                        const int words = (int) (rb / 16);
                        const int pmode = ggml_cuda_qsa_bulk_patch_mode();
                        if (pmode >= 1 && words == 34) {
                            const int blocks = std::max(1, std::min(192, (n_idx * 34 + 127) / 128));
                            k_qsa_bulk_patch_rows_flat<34><<<blocks, 128, 0, ctx.stream()>>>(
                                (const char *) root->data, hit_K ? s.K_dev : s.V_dev,
                                (const int32_t *) ridx->data, n_idx, step, s.pf_n_kv, rb);
                        } else if (pmode >= 1 && words == 18) {
                            const int blocks = std::max(1, std::min(192, (n_idx * 18 + 127) / 128));
                            k_qsa_bulk_patch_rows_flat<18><<<blocks, 128, 0, ctx.stream()>>>(
                                (const char *) root->data, hit_K ? s.K_dev : s.V_dev,
                                (const int32_t *) ridx->data, n_idx, step, s.pf_n_kv, rb);
                        } else {
                            const int blocks = std::max(1, std::min(128, (n_idx + 3) / 4));
                            k_qsa_bulk_patch_rows<<<blocks, 128, 0, ctx.stream()>>>(
                                (const char *) root->data, hit_K ? s.K_dev : s.V_dev,
                                (const int32_t *) ridx->data, n_idx, step, s.pf_n_kv, words, rb);
                        }
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
                st.mirror = {};
            } else {
                if (hit_K) { s.pf_dirty_K = true; }
                if (hit_V) { s.pf_dirty_V = true; }
            }
        }
    }

    // 2. After an eligible FA node, kick off background DMA for the next eligible FA layer on the spare slot.
    if (st.oom_logged || !qsa_bulk_eligible(node)) { return; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }

    if (ggml_cuda_qsa_bulk_xub_prefetch_enabled() && !st.xub_seen_any) {
        st.xub_seen_any  = true;
        st.xub_has_first = true;
        st.xub_K_host    = node->src[1]->data;
        st.xub_V_host    = node->src[2]->data;
        st.xub_K_nb1     = node->src[1]->nb[1];
        st.xub_V_nb1     = node->src[2]->nb[1];
        st.xub_n_kv      = node->src[1]->ne[1];
        st.xub_type      = node->src[1]->type;
    }

    const ggml_tensor * nxt = nullptr;
    int nxt_i = -1;
    for (int j = idx_node + 1; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_FLASH_ATTN_EXT) {
            if (qsa_bulk_eligible(cgraph->nodes[j])) {
                nxt = cgraph->nodes[j];
                nxt_i = j;
            }
            break;
        }
    }

    bool is_xub = false;
    const void * pf_K_ptr = nullptr;
    const void * pf_V_ptr = nullptr;
    size_t pf_K_nb1 = 0, pf_V_nb1 = 0;
    int64_t pf_n_kv = 0;
    ggml_type pf_type = GGML_TYPE_COUNT;
    int scan_end = nxt_i;

    if (nxt) {
        pf_K_ptr = nxt->src[1]->data;
        pf_V_ptr = nxt->src[2]->data;
        pf_K_nb1 = nxt->src[1]->nb[1];
        pf_V_nb1 = nxt->src[2]->nb[1];
        pf_n_kv  = nxt->src[1]->ne[1];
        pf_type  = nxt->src[1]->type;
    } else if (ggml_cuda_qsa_bulk_xub_prefetch_enabled() && st.xub_has_first) {
        is_xub   = true;
        pf_K_ptr = st.xub_K_host;
        pf_V_ptr = st.xub_V_host;
        pf_K_nb1 = st.xub_K_nb1;
        pf_V_nb1 = st.xub_V_nb1;
        pf_n_kv  = st.xub_n_kv;
        pf_type  = st.xub_type;
        scan_end = cgraph->n_nodes;
    } else {
        return;
    }

    if (pf_K_ptr == node->src[1]->data || pf_K_ptr == node->src[2]->data ||
        pf_V_ptr == node->src[1]->data || pf_V_ptr == node->src[2]->data) { return; }

    for (int j = idx_node + 1; j < scan_end; ++j) {
        const ggml_tensor * w = cgraph->nodes[j];
        if (qsa_bulk_is_noop_node(w)) { continue; }
        const ggml_tensor * wr = w->view_src ? w->view_src : w;
        if (wr->data == pf_K_ptr || wr->data == pf_V_ptr) {
            if (w->op != GGML_OP_SET_ROWS) { return; }
        }
    }

    const int ns = st.cur_slot;
    qsa_bulk_kv_slot & s = st.slots[ns];
    const size_t nk = pf_K_nb1 * (size_t) pf_n_kv;
    const size_t nv = pf_V_nb1 * (size_t) pf_n_kv;
    if (!qsa_bulk_ensure_capacity(st, s, nk, nv)) { return; }

    if (!st.dma_stream) {
        if (cudaStreamCreateWithFlags(&st.dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (s.fa_recorded) {
        CUDA_CHECK(cudaStreamWaitEvent(st.dma_stream, s.ev_fa_done, 0));
    }
    CUDA_CHECK(cudaMemcpyAsync(s.K_dev, pf_K_ptr, nk, cudaMemcpyHostToDevice, st.dma_stream));
    CUDA_CHECK(cudaMemcpyAsync(s.V_dev, pf_V_ptr, nv, cudaMemcpyHostToDevice, st.dma_stream));
    CUDA_CHECK(cudaEventRecord(s.ev_dma_done, st.dma_stream));

    s.pf_K_host       = pf_K_ptr;
    s.pf_V_host       = pf_V_ptr;
    s.pf_K_bytes      = nk;
    s.pf_V_bytes      = nv;
    s.pf_K_nb1        = pf_K_nb1;
    s.pf_V_nb1        = pf_V_nb1;
    s.pf_n_kv         = pf_n_kv;
    s.pf_type         = pf_type;
    s.pf_dma_inflight = true;
    s.pf_valid        = true;
    s.pf_dirty_K      = false;
    s.pf_dirty_V      = false;
    if (is_xub) { st.xub_armed_slot = ns; }
    qsa_bulk_refresh_active(st);
}

void ggml_cuda_qsa_bulk_begin_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_qsa_bulk_prefetch_l0_enabled() || !cgraph) { return; }
    qsa_bulk_kv_state & st = qsa_bulk_state(ctx.device);
    st.mirror = {};
    if (st.oom_logged || st.any_prefetch_active) { return; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }
    const ggml_tensor * nxt = nullptr;
    int nxt_i = -1;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_FLASH_ATTN_EXT) {
            if (qsa_bulk_eligible(cgraph->nodes[j])) {
                nxt = cgraph->nodes[j];
                nxt_i = j;
            }
            break;
        }
    }
    if (!nxt) { return; }
    const ggml_tensor * K = nxt->src[1];
    const ggml_tensor * V = nxt->src[2];
    if (!K->data || !V->data) { return; }
    for (int j = 0; j < nxt_i; ++j) {
        const ggml_tensor * w = cgraph->nodes[j];
        if (qsa_bulk_is_noop_node(w)) { continue; }
        const ggml_tensor * wr = w->view_src ? w->view_src : w;
        if (wr->data == K->data || wr->data == V->data) {
            if (w->op != GGML_OP_SET_ROWS) { return; }
        }
    }
    const int ns = st.cur_slot;
    qsa_bulk_kv_slot & s = st.slots[ns];
    const size_t nk = K->nb[1] * (size_t) K->ne[1];
    const size_t nv = V->nb[1] * (size_t) V->ne[1];
    if (nk == 0 || nv == 0 || !qsa_bulk_ensure_capacity(st, s, nk, nv)) { return; }
    if (!st.dma_stream) {
        if (cudaStreamCreateWithFlags(&st.dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (st.graph_done_recorded) {
        CUDA_CHECK(cudaStreamWaitEvent(st.dma_stream, st.ev_graph_done, 0));
    }
    if (s.fa_recorded) {
        CUDA_CHECK(cudaStreamWaitEvent(st.dma_stream, s.ev_fa_done, 0));
    }
    CUDA_CHECK(cudaMemcpyAsync(s.K_dev, K->data, nk, cudaMemcpyHostToDevice, st.dma_stream));
    CUDA_CHECK(cudaMemcpyAsync(s.V_dev, V->data, nv, cudaMemcpyHostToDevice, st.dma_stream));
    CUDA_CHECK(cudaEventRecord(s.ev_dma_done, st.dma_stream));
    s.pf_K_host       = K->data;
    s.pf_V_host       = V->data;
    s.pf_K_bytes      = nk;
    s.pf_V_bytes      = nv;
    s.pf_K_nb1        = K->nb[1];
    s.pf_V_nb1        = V->nb[1];
    s.pf_n_kv         = K->ne[1];
    s.pf_type         = K->type;
    s.pf_dma_inflight = true;
    s.pf_valid        = true;
    s.pf_dirty_K      = false;
    s.pf_dirty_V      = false;
    qsa_bulk_refresh_active(st);
}

void ggml_cuda_qsa_bulk_end_graph(ggml_backend_cuda_context & ctx) {
    if (!ggml_cuda_qsa_bulk_double_buf_enabled()) { return; }
    qsa_bulk_kv_state & st = qsa_bulk_state(ctx.device);
    st.mirror = {};
    st.xub_seen_any = false;
    const bool keep_xub = ggml_cuda_qsa_bulk_xub_prefetch_enabled() &&
        st.xub_armed_slot >= 0 && st.xub_armed_slot < 2;
    if (st.any_prefetch_active) {
        for (int k = 0; k < 2; ++k) {
            if (keep_xub && k == st.xub_armed_slot) { continue; }
            qsa_bulk_kv_slot & s = st.slots[k];
            if (s.pf_valid && s.pf_dma_inflight) {
                (void) cudaEventSynchronize(s.ev_dma_done);
                s.pf_dma_inflight = false;
            }
            s.pf_valid = false;
        }
        st.xub_armed_slot = -1;
        qsa_bulk_refresh_active(st);
    } else {
        st.xub_armed_slot = -1;
    }
    if (ggml_cuda_qsa_bulk_prefetch_l0_enabled()) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (!st.ev_graph_done) {
                if (cudaEventCreateWithFlags(&st.ev_graph_done, cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return;
                }
            }
            CUDA_CHECK(cudaEventRecord(st.ev_graph_done, ctx.stream()));
            st.graph_done_recorded = true;
        }
    }
}

// [TAG_PF250_QSA_FAST] Register-resident Q8_0/Q4_0 QSA bulk attention kernel (DKQ=DV=256, GQA%8==0).
static __device__ __forceinline__ float qsa_fast_q8_b0(const uint32_t u) { return (float) ((int) (u << 24) >> 24); }
static __device__ __forceinline__ float qsa_fast_q8_b1(const uint32_t u) { return (float) ((int) (u << 16) >> 24); }
static __device__ __forceinline__ float qsa_fast_q8_b2(const uint32_t u) { return (float) ((int) (u <<  8) >> 24); }
static __device__ __forceinline__ float qsa_fast_q8_b3(const uint32_t u) { return (float) ((int) (u)       >> 24); }
static __device__ __forceinline__ float qsa_fast_q4_n(const uint32_t u, const int shift) {
    uint32_t v;
    asm("bfe.u32 %0, %1, %2, 4;" : "=r"(v) : "r"(u), "r"(shift));
    return (float) v;
}

template <int IS_Q4, int V_PARTS, int MIN_BLKS>
__launch_bounds__(256, MIN_BLKS)
static __global__ void k_qsa_bulk_fast(
        const float * __restrict__ Q,
        const int32_t s02, const int32_t s03,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const int32_t row_bytes, const int32_t sk_h, const int32_t sv_h,
        const int32_t * __restrict__ rows_all,
        const half    * __restrict__ mask_all,
        const int32_t n_list,
        const int32_t gqa_groups,
        float * __restrict__ dst,
        const int32_t sd_h, const int32_t sd_t,
        const float scale) {
    constexpr int T               = 256;
    constexpr int NW              = 8;
    constexpr int TILE            = 64;
    constexpr int R_ROWS          = 2;
    constexpr int K_STEP          = (T / 8) * R_ROWS; // 64
    constexpr int V_BATCH         = 8;
    constexpr int VP_THREADS      = T / V_PARTS;
    constexpr int DPT             = 256 / VP_THREADS;
    constexpr int V_ROWS_PER_PART = TILE / V_PARTS;
    static_assert(V_PARTS == 2 || V_PARTS == 4, "bad V_PARTS");
    static_assert(DPT == 2 || DPT == 4, "bad DPT");
    static_assert(TILE == K_STEP, "bad K_STEP");
    static_assert(V_ROWS_PER_PART % V_BATCH == 0, "bad V_BATCH");

    __shared__ __align__(16) float q_s[256 * 8];
    __shared__ __align__(16) float sc_s[TILE * 8];
    __shared__ int32_t row_off_s[TILE]; // -1 if dead, else byte offset (r * row_bytes)
    __shared__ float   m_row_s[TILE];
    __shared__ float   l_cur_s[8];
    __shared__ float   red_s[NW * 4 * 8]; // max reduction buffer
    __shared__ float   sum_s[NW * 8];     // separate sum reduction buffer (no race with red_s reads)
    __shared__ float   m_cur_s[2][8];     // double-buffered running max (race-free, saves a live register)
    __shared__ float   qsum_s[IS_Q4 ? 8 * 8 : 1];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk  = lane & 7;
    const int sub  = lane >> 3;
    const int grp  = tid >> 3;

    const int gqa_grp = (gqa_groups == 1) ? 0 : (blockIdx.x % gqa_groups);
    const int kv_h    = (gqa_groups == 1) ? blockIdx.x : (blockIdx.x / gqa_groups);
    const int head0   = (kv_h * gqa_groups + gqa_grp) << 3;
    const int t       = blockIdx.y;

    // Load Q into q_s: [dim_in_blk 0..31][head_half 0..1][blk 0..7][head4 0..3].
    // Even blk rotates by +2 (Q8_0 mod 32; Q4_0 per 16-byte nibble half) so 1 __byte_perm
    // aligns K block words from 4-byte aligned uint32_t loads with zero extra FFMA.
    {
        const float * Q_t = Q + int64_t(t) * s03 + int64_t(head0) * s02;
        for (int i = tid; i < 256 * 8; i += T) {
            const int d = i >> 3;
            const int h = i & 7;
            const int b = d >> 5;
            int d_in = d & 31;
            if constexpr (IS_Q4) {
                const int j  = d_in & 15;
                const int jr = (b & 1) ? j : ((j + 2) & 15);
                d_in = (d_in & 16) | jr;
            } else {
                d_in = (b & 1) ? d_in : ((d_in + 2) & 31);
            }
            q_s[((d_in * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)] = Q_t[int64_t(h) * s02 + d] * scale;
        }
    }
    if (tid < 8) {
        l_cur_s[tid]    = 0.0f;
        m_cur_s[0][tid] = -FLT_MAX * 0.5f;
        m_cur_s[1][tid] = -FLT_MAX * 0.5f;
    }
    __syncthreads();

    if constexpr (IS_Q4) {
        if (tid < 64) {
            const int b = tid >> 3;
            const int h = tid & 7;
            float sum = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                sum += q_s[((d * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)];
            }
            qsum_s[b * 8 + h] = sum * -8.0f;
        }
        __syncthreads();
    }

    float o_reg[8 * DPT];
    #pragma unroll
    for (int i = 0; i < 8 * DPT; ++i) { o_reg[i] = 0.0f; }

    const int h_t = lane & 7;
    int m_buf     = 0;

    const int head_map = ((lane & 1) << 2) | (lane & 2) | ((lane & 4) >> 2);
    const int off_odd  = blk & 1;

    const int v_part   = tid / VP_THREADS;
    const int v_tid    = tid & (VP_THREADS - 1);
    const int v_dim0   = v_tid * DPT;

    const int32_t * const rows_t = rows_all + int64_t(t) * n_list;
    const half    * const mask_t = mask_all + int64_t(t) * n_list;

    for (int t0 = 0; t0 < n_list; t0 += TILE) {
        bool any_live = false;
        if (tid < TILE && (t0 + tid) < n_list) {
            const int r = __ldg(rows_t + t0 + tid);
            const float mv = (r >= 0) ? __half2float(__ldg(mask_t + t0 + tid)) : -INFINITY;
            const bool live = (r >= 0 && mv > -1e20f);
            row_off_s[tid] = live ? (r * row_bytes) : -1;
            m_row_s[tid]   = live ? mv : -INFINITY;
            any_live = live;
        } else if (tid < TILE) {
            row_off_s[tid] = -1;
            m_row_s[tid]   = -INFINITY;
        }
        if (__syncthreads_or(any_live) == 0) {
            continue;
        }

        // ---- KQ stage: 8 lanes/row, all K LDGs batched before first use ----
        const char * const K_hb = K + int64_t(kv_h) * sk_h + blk * (IS_Q4 ? 18 : 34) - off_odd * 2;
        const int tr0 = grp * R_ROWS;
        float s[R_ROWS][8];
        float d[R_ROWS];
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) { s[r][h] = IS_Q4 ? qsum_s[blk * 8 + h] : 0.0f; }
        }

        uint32_t w0[R_ROWS], w1[R_ROWS], w2[R_ROWS], w3[R_ROWS], w4[R_ROWS];
        uint32_t w5[R_ROWS], w6[R_ROWS], w7[R_ROWS], w8[R_ROWS];
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const int32_t roff = row_off_s[tr0 + r];
            const uint32_t * kp = (const uint32_t *) (K_hb + (roff >= 0 ? roff : 0));
            w0[r] = __ldg(kp + 0); w1[r] = __ldg(kp + 1); w2[r] = __ldg(kp + 2);
            w3[r] = __ldg(kp + 3); w4[r] = __ldg(kp + 4);
            if constexpr (!IS_Q4) {
                w5[r] = __ldg(kp + 5); w6[r] = __ldg(kp + 6);
                w7[r] = __ldg(kp + 7); w8[r] = __ldg(kp + 8);
            }
        }
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            d[r] = __half2float(__ushort_as_half((uint16_t) (w0[r] >> (off_odd * 16))));
            const uint32_t u0_even = __byte_perm(IS_Q4 ? w4[r] : w8[r], w0[r], 0x7610);
            w0[r] = off_odd ? w1[r] : u0_even;
            w1[r] = off_odd ? w2[r] : w1[r];
            w2[r] = off_odd ? w3[r] : w2[r];
            w3[r] = off_odd ? w4[r] : w3[r];
            if constexpr (!IS_Q4) {
                w4[r] = off_odd ? w5[r] : w4[r];
                w5[r] = off_odd ? w6[r] : w5[r];
                w6[r] = off_odd ? w7[r] : w6[r];
                w7[r] = off_odd ? w8[r] : w7[r];
            }
        }
        if constexpr (IS_Q4) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 * qp0 = (const float4 *) q_s + (w * 4) * 16 + blk;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float4 qa = qp0[e * 16 + 0], qb = qp0[e * 16 + 8];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                        const float a = qsa_fast_q4_n(uw, 8 * e);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                }
                const float4 * qp1 = (const float4 *) q_s + (16 + w * 4) * 16 + blk;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float4 qa = qp1[e * 16 + 0], qb = qp1[e * 16 + 8];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                        const float a = qsa_fast_q4_n(uw, 8 * e + 4);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float4 * qp_b = (const float4 *) q_s + (w * 4) * 16 + blk;
                float4 qa, qb;
                qa = qp_b[0]; qb = qp_b[8];
                #pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                        (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                    const float a = qsa_fast_q8_b0(uw);
                    s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                    s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                }
                qa = qp_b[16]; qb = qp_b[24];
                #pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                        (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                    const float a = qsa_fast_q8_b1(uw);
                    s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                    s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                }
                qa = qp_b[32]; qb = qp_b[40];
                #pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                        (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                    const float a = qsa_fast_q8_b2(uw);
                    s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                    s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                }
                qa = qp_b[48]; qb = qp_b[56];
                #pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                        (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                    const float a = qsa_fast_q8_b3(uw);
                    s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                    s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                }
            }
        }

        float m_local = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) { s[r][h] *= d[r]; }
            float a4[4], a2[2];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const bool b = lane & 1;
                a4[h] = (b ? s[r][h + 4] : s[r][h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? s[r][h] : s[r][h + 4], 1);
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const bool b = lane & 2;
                a2[h] = (b ? a4[h + 2] : a4[h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a4[h] : a4[h + 2], 2);
            }
            const bool b = lane & 4;
            float x = (b ? a2[1] : a2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a2[0] : a2[1], 4);
            const int tr = tr0 + r;
            x = (row_off_s[tr] >= 0) ? (x + m_row_s[tr]) : -INFINITY;
            m_local = fmaxf(m_local, x);
            sc_s[tr * 8 + head_map] = x;
        }
        red_s[(warp * 4 + sub) * 8 + head_map] = m_local;
        __syncthreads();

        // Fused online max + exp + warp-sum (sum_s separate from red_s -> 0 races, 1 fewer barrier!)
        float m_tile = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int i = 0; i < NW * 4; ++i) {
            m_tile = fmaxf(m_tile, red_s[i * 8 + h_t]);
        }
        const float m_old   = m_cur_s[m_buf][h_t];
        const float m_new   = fmaxf(m_old, m_tile);
        const float alpha_h = (m_new > -FLT_MAX * 0.25f && m_old > -FLT_MAX * 0.25f) ? expf(m_old - m_new) : 0.0f;
        if (tid < 8) { m_cur_s[m_buf ^ 1][tid] = m_new; }
        m_buf ^= 1;

        float su = 0.0f;
        #pragma unroll
        for (int i = tid; i < TILE * 8; i += T) {
            const float x = sc_s[i];
            const float w = (x > -1e20f) ? expf(x - m_new) : 0.0f;
            sc_s[i] = w;
            su += w;
        }
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 8);
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 16);
        if (lane < 8) {
            sum_s[warp * 8 + lane] = su;
        }
        if (tid < 8) {
            l_cur_s[tid] *= alpha_h;
        }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float a = __shfl_sync(0xFFFFFFFFu, alpha_h, h);
            #pragma unroll
            for (int e = 0; e < DPT; ++e) { o_reg[h * DPT + e] *= a; }
        }
        __syncthreads();

        if (tid < 8) {
            float ssum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) { ssum += sum_s[w * 8 + tid]; }
            l_cur_s[tid] += ssum;
        }

        // ---- VKQ stage: batched V LDGs, warp-shuffled block scale d, 0 KV_tmp SMEM ----
        //   DPT == 2: uint16_t loads (always 2-byte aligned, zero shuffle).
        //   DPT == 4: uint32_t aligned loads + __shfl_down_sync + __funnelshift_r for even v_blk.
        const int v_blk           = v_dim0 >> 5;
        const int v_odd           = v_blk & 1;
        const int v_in_blk        = v_dim0 & 31;
        const int v_d_off         = v_blk * (IS_Q4 ? 18 : 34);
        const int v_lanes_per_blk = 32 / DPT;
        const bool v_d_ldr        = (v_in_blk == 0);
        const int  v_d_src        = lane & ~(v_lanes_per_blk - 1);
        const int v_q_byte        = IS_Q4 ? (v_blk * 18 + 2 + (v_in_blk & 15)) : (v_blk * 34 + 2 + v_in_blk);
        const int v_q_sh          = IS_Q4 ? ((v_in_blk >= 16) ? 4 : 0) : 0;
        const int v_base4         = v_blk * (IS_Q4 ? 18 : 34) + (v_odd ? 2 : 0);
        const int v_l_u32         = IS_Q4 ? (lane & 3) : (lane & 7);
        const int v_q_al4         = v_base4 + v_l_u32 * 4;
        const int v_tail4         = v_base4 + (IS_Q4 ? 16 : 32);
        const bool v_need_tail    = (!v_odd) && (v_l_u32 == (IS_Q4 ? 3 : 7));
        const char * const V_h    = V + int64_t(kv_h) * sv_h;
        const char * const V_hq   = V_h + (DPT == 4 ? v_q_al4 : v_q_byte);
        const char * const V_ht   = V_h + v_tail4;
        const char * const V_hd   = V_h + v_d_off;
        (void) V_ht; (void) v_need_tail;
        const int vr0 = v_part * V_ROWS_PER_PART;
        for (int r0 = vr0; r0 < vr0 + V_ROWS_PER_PART; r0 += V_BATCH) {
            using qword_t = std::conditional_t<DPT == 4, uint32_t, uint16_t>;
            qword_t  u_v[V_BATCH];
            uint32_t u_tail[DPT == 4 ? V_BATCH : 1];
            float    d_v[V_BATCH];
            #pragma unroll
            for (int i = 0; i < V_BATCH; ++i) {
                const int32_t roff  = row_off_s[r0 + i];
                const int32_t off_b = (roff >= 0) ? roff : 0;
                u_v[i] = __ldg((const qword_t *) (V_hq + off_b));
                if constexpr (DPT == 4) {
                    u_tail[i] = v_need_tail ? __ldg((const uint32_t *) (V_ht + off_b)) : 0u;
                }
                const uint16_t dh = v_d_ldr ? __ldg((const uint16_t *) (V_hd + off_b)) : 0;
                d_v[i] = (roff >= 0) ? __half2float(__ushort_as_half(dh)) : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < V_BATCH; ++i) {
                const float  d0 = __shfl_sync(0xFFFFFFFFu, d_v[i], v_d_src);
                const float4 w0 = ((const float4 *) (sc_s + (r0 + i) * 8))[0];
                const float4 w1 = ((const float4 *) (sc_s + (r0 + i) * 8))[1];
                uint32_t us;
                if constexpr (DPT == 4) {
                    uint32_t wn = __shfl_down_sync(0xFFFFFFFFu, u_v[i], 1);
                    if (v_need_tail) { wn = u_tail[i]; }
                    us = v_odd ? u_v[i] : __funnelshift_r(u_v[i], wn, 16);
                } else {
                    us = (uint32_t) u_v[i];
                }
                float a[DPT];
                if constexpr (IS_Q4) {
                    const float nd = -8.0f * d0;
                    #pragma unroll
                    for (int e = 0; e < DPT; ++e) {
                        a[e] = fmaf(d0, qsa_fast_q4_n(us, v_q_sh + e * 8), nd);
                    }
                } else {
                    a[0] = d0 * qsa_fast_q8_b0(us);
                    a[1] = d0 * qsa_fast_q8_b1(us);
                    if constexpr (DPT == 4) {
                        a[2] = d0 * qsa_fast_q8_b2(us);
                        a[3] = d0 * qsa_fast_q8_b3(us);
                    }
                }
                #pragma unroll
                for (int e = 0; e < DPT; ++e) {
                    o_reg[0 * DPT + e] += a[e] * w0.x;
                    o_reg[1 * DPT + e] += a[e] * w0.y;
                    o_reg[2 * DPT + e] += a[e] * w0.z;
                    o_reg[3 * DPT + e] += a[e] * w0.w;
                    o_reg[4 * DPT + e] += a[e] * w1.x;
                    o_reg[5 * DPT + e] += a[e] * w1.y;
                    o_reg[6 * DPT + e] += a[e] * w1.z;
                    o_reg[7 * DPT + e] += a[e] * w1.w;
                }
            }
        }
        __syncthreads();
    }

    // One-time epilogue reduction across V_PARTS (reuses q_s -> 0 extra SMEM).
    for (int p = 1; p < V_PARTS; ++p) {
        if (v_part == p) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) {
                    q_s[h * 256 + v_dim0 + e] = o_reg[h * DPT + e];
                }
            }
        }
        __syncthreads();
        if (v_part == 0) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) {
                    o_reg[h * DPT + e] += q_s[h * 256 + v_dim0 + e];
                }
            }
        }
        __syncthreads();
    }
    if (v_part == 0) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float inv = l_cur_s[h] > 0.0f ? (1.0f / l_cur_s[h]) : 0.0f;
            float * out = dst + int64_t(t) * sd_t + int64_t(head0 + h) * sd_h + v_dim0;
            if constexpr (DPT == 4) {
                *(float4 *) out = make_float4(o_reg[h * 4 + 0] * inv, o_reg[h * 4 + 1] * inv, o_reg[h * 4 + 2] * inv, o_reg[h * 4 + 3] * inv);
            } else {
                *(float2 *) out = make_float2(o_reg[h * 2 + 0] * inv, o_reg[h * 2 + 1] * inv);
            }
        }
    }
}

// [TAG_PF250_QSA_FAST_V2] Wave-2 TILE=128, exp2f, branchless dead-row=0, L1-broadcast d, zero-spill.
static constexpr float QSA_FAST_V2_LOG2E = 1.4426950408889634f;
static __device__ __forceinline__ float qsa_fast_v2_ex2(const float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int IS_Q4, int V_PARTS, int MIN_BLKS>
__launch_bounds__(256, MIN_BLKS)
static __global__ void k_qsa_bulk_fast_v2(
        const float * __restrict__ Q,
        const int32_t s02, const int32_t s03,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const int32_t row_bytes, const int32_t sk_h, const int32_t sv_h,
        const int32_t * __restrict__ rows_all,
        const half    * __restrict__ mask_all,
        const int32_t n_list,
        const int32_t gqa_groups,
        float * __restrict__ dst,
        const int32_t sd_h, const int32_t sd_t,
        const float scale_log2e) {
    constexpr int T               = 256;
    constexpr int NW              = 8;
    constexpr int TILE            = 128;
    constexpr int R_ROWS          = 2;
    constexpr int K_STEP          = (T / 8) * R_ROWS; // 64
    constexpr int K_PASSES        = TILE / K_STEP;    // 2
    constexpr int V_BATCH         = 8;
    constexpr int VP_THREADS      = T / V_PARTS;
    constexpr int DPT             = 256 / VP_THREADS;
    constexpr int V_ROWS_PER_PART = TILE / V_PARTS;
    static_assert(V_PARTS == 2 || V_PARTS == 4, "bad V_PARTS");
    static_assert(DPT == 2 || DPT == 4, "bad DPT");
    static_assert(V_ROWS_PER_PART % V_BATCH == 0, "bad V_BATCH");

    __shared__ __align__(16) float q_s[256 * 8];
    __shared__ __align__(16) float sc_s[TILE * 8];
    __shared__ uint32_t row_off_s[TILE]; // dead rows -> 0u (masked by m_row_s = -INF -> sc_s = 0.0f)
    __shared__ float    m_row_s[TILE];
    __shared__ float    l_cur_s[8];
    __shared__ float    red_s[NW * 4 * 8];
    __shared__ float    sum_s[NW * 8];
    __shared__ float    m_cur_s[2][8];
    __shared__ float    qsum_s[IS_Q4 ? 8 * 8 : 1];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk  = lane & 7;
    const int sub  = lane >> 3;
    const int grp  = tid >> 3;

    const int gqa_grp = (gqa_groups == 1) ? 0 : (blockIdx.x % gqa_groups);
    const int kv_h    = (gqa_groups == 1) ? blockIdx.x : (blockIdx.x / gqa_groups);
    const int head0   = (kv_h * gqa_groups + gqa_grp) << 3;
    const int t       = blockIdx.y;

    {
        const float * Q_t = Q + int64_t(t) * s03 + int64_t(head0) * s02;
        for (int i = tid; i < 256 * 8; i += T) {
            const int d = i >> 3;
            const int h = i & 7;
            const int b = d >> 5;
            int d_in = d & 31;
            if constexpr (IS_Q4) {
                const int j  = d_in & 15;
                const int jr = (b & 1) ? j : ((j + 2) & 15);
                d_in = (d_in & 16) | jr;
            } else {
                d_in = (b & 1) ? d_in : ((d_in + 2) & 31);
            }
            q_s[((d_in * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)] = Q_t[int64_t(h) * s02 + d] * scale_log2e;
        }
    }
    if (tid < 8) {
        l_cur_s[tid]    = 0.0f;
        m_cur_s[0][tid] = -FLT_MAX * 0.5f;
        m_cur_s[1][tid] = -FLT_MAX * 0.5f;
    }
    __syncthreads();

    if constexpr (IS_Q4) {
        if (tid < 64) {
            const int b = tid >> 3;
            const int h = tid & 7;
            float sum = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                sum += q_s[((d * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)];
            }
            qsum_s[b * 8 + h] = sum * -8.0f;
        }
        __syncthreads();
    }

    float o_reg[8 * DPT];
    #pragma unroll
    for (int i = 0; i < 8 * DPT; ++i) { o_reg[i] = 0.0f; }

    const int head_map = ((lane & 1) << 2) | (lane & 2) | ((lane & 4) >> 2);
    const int off_odd  = blk & 1;
    const int h_t      = lane & 7;
    int m_buf          = 0;

    const int v_part = tid / VP_THREADS;
    const int v_tid  = tid & (VP_THREADS - 1);
    const int v_dim0 = v_tid * DPT;

    const int32_t * const rows_t = rows_all + int64_t(t) * n_list;
    const half    * const mask_t = mask_all + int64_t(t) * n_list;

    for (int t0 = 0; t0 < n_list; t0 += TILE) {
        bool any_live = false;
        if (tid < TILE) {
            const int idx = t0 + tid;
            if (idx < n_list) {
                const int r = __ldg(rows_t + idx);
                const float mv = (r >= 0) ? __half2float(__ldg(mask_t + idx)) : -INFINITY;
                const bool live = (r >= 0 && mv > -1e20f);
                row_off_s[tid] = live ? (uint32_t) (r * row_bytes) : 0u;
                m_row_s[tid]   = live ? (mv * QSA_FAST_V2_LOG2E) : -INFINITY;
                any_live = live;
            } else {
                row_off_s[tid] = 0u;
                m_row_s[tid]   = -INFINITY;
            }
        }
        if (__syncthreads_or(any_live) == 0) {
            continue;
        }

        // ---- KQ stage: 2 passes x R_ROWS=2 -> 128 rows per softmax/barrier ----
        const char * const K_hb = K + int64_t(kv_h) * sk_h + blk * (IS_Q4 ? 18 : 34) - off_odd * 2;
        float m_local = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int kp_i = 0; kp_i < K_PASSES; ++kp_i) {
            const int tr0 = kp_i * K_STEP + grp * R_ROWS;
            float s[R_ROWS][8];
            float d[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) { s[r][h] = IS_Q4 ? qsum_s[blk * 8 + h] : 0.0f; }
            }

            uint32_t w0[R_ROWS], w1[R_ROWS], w2[R_ROWS], w3[R_ROWS], w4[R_ROWS];
            uint32_t w5[R_ROWS], w6[R_ROWS], w7[R_ROWS], w8[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                const uint32_t * kp = (const uint32_t *) (K_hb + (size_t) row_off_s[tr0 + r]);
                w0[r] = __ldg(kp + 0); w1[r] = __ldg(kp + 1); w2[r] = __ldg(kp + 2);
                w3[r] = __ldg(kp + 3); w4[r] = __ldg(kp + 4);
                if constexpr (!IS_Q4) {
                    w5[r] = __ldg(kp + 5); w6[r] = __ldg(kp + 6);
                    w7[r] = __ldg(kp + 7); w8[r] = __ldg(kp + 8);
                }
            }
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                d[r] = __half2float(__ushort_as_half((uint16_t) (w0[r] >> (off_odd * 16))));
                const uint32_t u0_even = __byte_perm(IS_Q4 ? w4[r] : w8[r], w0[r], 0x7610);
                w0[r] = off_odd ? w1[r] : u0_even;
                w1[r] = off_odd ? w2[r] : w1[r];
                w2[r] = off_odd ? w3[r] : w2[r];
                w3[r] = off_odd ? w4[r] : w3[r];
                if constexpr (!IS_Q4) {
                    w4[r] = off_odd ? w5[r] : w4[r];
                    w5[r] = off_odd ? w6[r] : w5[r];
                    w6[r] = off_odd ? w7[r] : w6[r];
                    w7[r] = off_odd ? w8[r] : w7[r];
                }
            }
            if constexpr (IS_Q4) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 * qp0 = (const float4 *) q_s + (w * 4) * 16 + blk;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 qa = qp0[e * 16 + 0], qb = qp0[e * 16 + 8];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                            const float a = qsa_fast_q4_n(uw, 8 * e);
                            s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                            s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                        }
                    }
                    const float4 * qp1 = (const float4 *) q_s + (16 + w * 4) * 16 + blk;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 qa = qp1[e * 16 + 0], qb = qp1[e * 16 + 8];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                            const float a = qsa_fast_q4_n(uw, 8 * e + 4);
                            s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                            s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float4 * qp_b = (const float4 *) q_s + (w * 4) * 16 + blk;
                    float4 qa, qb;
                    qa = qp_b[0]; qb = qp_b[8];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                            (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                        const float a = qsa_fast_q8_b0(uw);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                    qa = qp_b[16]; qb = qp_b[24];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                            (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                        const float a = qsa_fast_q8_b1(uw);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                    qa = qp_b[32]; qb = qp_b[40];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                            (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                        const float a = qsa_fast_q8_b2(uw);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                    qa = qp_b[48]; qb = qp_b[56];
                    #pragma unroll
                    for (int r = 0; r < R_ROWS; ++r) {
                        const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : (w == 3) ? w3[r] :
                                            (w == 4) ? w4[r] : (w == 5) ? w5[r] : (w == 6) ? w6[r] : w7[r];
                        const float a = qsa_fast_q8_b3(uw);
                        s[r][0] += a * qa.x; s[r][1] += a * qa.y; s[r][2] += a * qa.z; s[r][3] += a * qa.w;
                        s[r][4] += a * qb.x; s[r][5] += a * qb.y; s[r][6] += a * qb.z; s[r][7] += a * qb.w;
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) { s[r][h] *= d[r]; }
                float a4[4], a2[2];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const bool b = lane & 1;
                    a4[h] = (b ? s[r][h + 4] : s[r][h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? s[r][h] : s[r][h + 4], 1);
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const bool b = lane & 2;
                    a2[h] = (b ? a4[h + 2] : a4[h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a4[h] : a4[h + 2], 2);
                }
                const bool b = lane & 4;
                const int tr = tr0 + r;
                const float x = ((b ? a2[1] : a2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a2[0] : a2[1], 4)) + m_row_s[tr];
                m_local = fmaxf(m_local, x);
                sc_s[tr * 8 + head_map] = x;
            }
        }
        red_s[(warp * 4 + sub) * 8 + head_map] = m_local;
        __syncthreads();

        // 4-lane tree max reduction (8 LDS + 7 FMNMX + 2 SHFL vs 32 LDS + 32 FMNMX).
        float m_tile = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_tile = fmaxf(m_tile, red_s[(i * 4 + sub) * 8 + h_t]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 8));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 16));

        const float m_old   = m_cur_s[m_buf][h_t];
        const float m_new   = fmaxf(m_old, m_tile);
        const float alpha_h = (m_new > -FLT_MAX * 0.25f && m_old > -FLT_MAX * 0.25f) ? qsa_fast_v2_ex2(m_old - m_new) : 0.0f;
        if (tid < 8) { m_cur_s[m_buf ^ 1][tid] = m_new; }
        m_buf ^= 1;

        // Fully unrolled branchless ex2.approx.ftz.f32 (ex2(-inf) == +0.0f).
        float su = 0.0f;
        constexpr int N_SC_IT = (TILE * 8) / T; // 4
        #pragma unroll
        for (int it = 0; it < N_SC_IT; ++it) {
            const int idx = tid + it * T;
            const float w = qsa_fast_v2_ex2(sc_s[idx] - m_new);
            sc_s[idx] = w;
            su += w;
        }
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 8);
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 16);
        if (lane < 8) { sum_s[warp * 8 + lane] = su; }
        if (tid < 8)  { l_cur_s[tid] *= alpha_h; }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float a = __shfl_sync(0xFFFFFFFFu, alpha_h, h);
            #pragma unroll
            for (int e = 0; e < DPT; ++e) { o_reg[h * DPT + e] *= a; }
        }
        __syncthreads();
        if (tid < 8) {
            float ssum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) { ssum += sum_s[w * 8 + tid]; }
            l_cur_s[tid] += ssum;
        }

        // ---- VKQ stage: dead rows -> 0u (0 IMNMX/SHR/ISETP/MOV), L1-broadcast d (0 SHFL), hoisted VP=4 tail ----
        const int v_blk        = v_dim0 >> 5;
        const int v_odd        = v_blk & 1;
        const int v_in_blk     = v_dim0 & 31;
        const int v_q_byte     = IS_Q4 ? (v_blk * 18 + 2 + (v_in_blk & 15)) : (v_blk * 34 + 2 + v_in_blk);
        const int v_q_sh       = IS_Q4 ? ((v_in_blk >= 16) ? 4 : 0) : 0;
        const int v_base4      = v_blk * (IS_Q4 ? 18 : 34) + (v_odd ? 2 : 0);
        const int v_l_u32      = IS_Q4 ? (lane & 3) : (lane & 7);
        const int v_q_al4      = v_base4 + v_l_u32 * 4;
        const int v_d_off      = v_blk * (IS_Q4 ? 18 : 34);
        const int v_tail_off   = (IS_Q4 ? 16 : 32) - v_l_u32 * 4;
        const bool v_need_tail = (!v_odd) && (v_l_u32 == (IS_Q4 ? 3 : 7));
        const char * const V_hq = V + int64_t(kv_h) * sv_h + (DPT == 4 ? v_q_al4 : v_q_byte);
        const char * const V_hd = V + int64_t(kv_h) * sv_h + v_d_off;
        const int vr0 = v_part * V_ROWS_PER_PART;

        for (int r0 = vr0; r0 < vr0 + V_ROWS_PER_PART; r0 += V_BATCH) {
            using qword_t = std::conditional_t<DPT == 4, uint32_t, uint16_t>;
            qword_t  u_v[V_BATCH];
            uint32_t u_tail[DPT == 4 ? V_BATCH : 1];
            uint16_t dh_v[V_BATCH];
            #pragma unroll
            for (int i = 0; i < V_BATCH; ++i) {
                const uint32_t roff = row_off_s[r0 + i];
                const char * vp = V_hq + (size_t) roff;
                u_v[i] = __ldg((const qword_t *) vp);
                if constexpr (DPT == 4) {
                    u_tail[i] = __ldg((const uint32_t *) (vp + (v_need_tail ? v_tail_off : 0)));
                }
                dh_v[i] = __ldg((const uint16_t *) (V_hd + (size_t) roff));
            }
            #pragma unroll
            for (int i = 0; i < V_BATCH; ++i) {
                const float  d0 = __half2float(__ushort_as_half(dh_v[i]));
                const float4 w0 = ((const float4 *) (sc_s + (r0 + i) * 8))[0];
                const float4 w1 = ((const float4 *) (sc_s + (r0 + i) * 8))[1];
                uint32_t us;
                if constexpr (DPT == 4) {
                    const uint32_t wn_sh = __shfl_down_sync(0xFFFFFFFFu, u_v[i], 1);
                    const uint32_t wn    = v_need_tail ? u_tail[i] : wn_sh;
                    us = v_odd ? u_v[i] : __funnelshift_r(u_v[i], wn, 16);
                } else {
                    us = (uint32_t) u_v[i];
                }
                float a[DPT];
                if constexpr (IS_Q4) {
                    const float nd = -8.0f * d0;
                    #pragma unroll
                    for (int e = 0; e < DPT; ++e) { a[e] = fmaf(d0, qsa_fast_q4_n(us, v_q_sh + e * 8), nd); }
                } else {
                    a[0] = d0 * qsa_fast_q8_b0(us);
                    a[1] = d0 * qsa_fast_q8_b1(us);
                    if constexpr (DPT == 4) {
                        a[2] = d0 * qsa_fast_q8_b2(us);
                        a[3] = d0 * qsa_fast_q8_b3(us);
                    }
                }
                #pragma unroll
                for (int e = 0; e < DPT; ++e) {
                    o_reg[0 * DPT + e] += a[e] * w0.x;
                    o_reg[1 * DPT + e] += a[e] * w0.y;
                    o_reg[2 * DPT + e] += a[e] * w0.z;
                    o_reg[3 * DPT + e] += a[e] * w0.w;
                    o_reg[4 * DPT + e] += a[e] * w1.x;
                    o_reg[5 * DPT + e] += a[e] * w1.y;
                    o_reg[6 * DPT + e] += a[e] * w1.z;
                    o_reg[7 * DPT + e] += a[e] * w1.w;
                }
            }
        }
        __syncthreads();
    }

    for (int p = 1; p < V_PARTS; ++p) {
        if (v_part == p) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) { q_s[h * 256 + v_dim0 + e] = o_reg[h * DPT + e]; }
            }
        }
        __syncthreads();
        if (v_part == 0) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) { o_reg[h * DPT + e] += q_s[h * 256 + v_dim0 + e]; }
            }
        }
        __syncthreads();
    }
    if (v_part == 0) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float inv = l_cur_s[h] > 0.0f ? (1.0f / l_cur_s[h]) : 0.0f;
            float * out = dst + int64_t(t) * sd_t + int64_t(head0 + h) * sd_h + v_dim0;
            if constexpr (DPT == 4) {
                *(float4 *) out = make_float4(o_reg[h * 4 + 0] * inv, o_reg[h * 4 + 1] * inv, o_reg[h * 4 + 2] * inv, o_reg[h * 4 + 3] * inv);
            } else {
                *(float2 *) out = make_float2(o_reg[h * 2 + 0] * inv, o_reg[h * 2 + 1] * inv);
            }
        }
    }
}

// Strictly opt-in (default OFF) CPU consecutive-token rows[] overlap logger + optional QSAR v1 dump.
static void qsa_log_rows_overlap(
        const char * path_tag, cudaStream_t stream, const ggml_tensor * dst,
        const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * rows,
        const int64_t n_kv, const int64_t n_list, const int64_t n_tok) {
    static const bool on = getenv("GGML_CUDA_QSA_OVERLAP_LOG") && atoi(getenv("GGML_CUDA_QSA_OVERLAP_LOG")) != 0;
    if (__builtin_expect(!on, 1)) { return; }
    static const int max_calls = getenv("GGML_CUDA_QSA_OVERLAP_MAX") ? atoi(getenv("GGML_CUDA_QSA_OVERLAP_MAX")) : 20;
    static const char * dump_path = getenv("GGML_CUDA_QSA_OVERLAP_DUMP");
    static const int dump_max = getenv("GGML_CUDA_QSA_OVERLAP_DUMP_MAX") ? atoi(getenv("GGML_CUDA_QSA_OVERLAP_DUMP_MAX")) : 1;
    static int call_idx = 0;
    static int dump_cnt = 0;
    if (max_calls > 0 && call_idx >= max_calls) { return; }
    if (!rows || !K || !V || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows)) { return; }
    if (n_kv <= 0 || n_kv > (int64_t) (1 << 24) || n_list <= 0 || n_tok <= 0) { return; }
    if (rows->ne[0] != n_list || rows->ne[1] != n_tok) { return; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) { return; }
    static std::vector<const void *> layer_ptrs;
    int layer_id = -1;
    for (size_t i = 0; i < layer_ptrs.size(); ++i) {
        if (layer_ptrs[i] == K->data) { layer_id = (int) i; break; }
    }
    if (layer_id < 0) { layer_id = (int) layer_ptrs.size(); layer_ptrs.push_back(K->data); }
    const size_t total = (size_t) n_list * (size_t) n_tok;
    static std::vector<int32_t> h_rows;
    h_rows.resize(total);
    if (cudaMemcpyAsync(h_rows.data(), rows->data, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) { return; }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    if (dump_path && dump_path[0] && dump_cnt < dump_max) {
        char fname[512];
        snprintf(fname, sizeof(fname), "%s.c%d.L%d.kv%lld.bin", dump_path, call_idx, layer_id, (long long) n_kv);
        FILE * fp = fopen(fname, "wb");
        if (fp) {
            const uint32_t magic = 0x52415351u, ver = 1u;
            const int32_t hdr[6] = { (int32_t) n_kv, (int32_t) n_list, (int32_t) n_tok, (int32_t) (K->nb[2] + V->nb[2]), (int32_t) layer_id, (int32_t) call_idx };
            fwrite(&magic, sizeof(magic), 1, fp); fwrite(&ver, sizeof(ver), 1, fp);
            fwrite(hdr, sizeof(hdr), 1, fp); fwrite(h_rows.data(), sizeof(int32_t), total, fp);
            fclose(fp);
            fprintf(stderr, "QSA_OVERLAP_DUMP wrote %s bytes=%zu\n", fname, 32 + total * sizeof(int32_t));
            ++dump_cnt;
        }
    }
    static std::vector<uint32_t> stamp;
    static uint32_t gen = 1u;
    if ((int64_t) stamp.size() < n_kv) { stamp.assign((size_t) n_kv, 0u); gen = 1u; }
    if (gen > UINT32_MAX - (uint32_t) n_tok - 16u) { std::fill(stamp.begin(), stamp.end(), 0u); gen = 1u; }
    const uint32_t base = gen;
    gen += (uint32_t) n_tok + 1u;
    int64_t sum_live = 0, sum_uniq = 0, sum_dup = 0, sum_runs = 0, n_sorted = 0, ub_uniq = 0;
    double sum_span = 0.0, sum_jac = 0.0;
    int64_t sum_u2 = 0, sum_u2_d = 0, n_u2 = 0, u2_cur = 0, u2_d = 0;
    int64_t sum_u4 = 0, sum_u4_d = 0, n_u4 = 0, u4_cur = 0, u4_d = 0;
    int64_t sum_u8 = 0, sum_u8_d = 0, n_u8 = 0, u8_cur = 0, u8_d = 0;
    std::vector<int32_t> pair_ovs;
    if (n_tok > 1) { pair_ovs.reserve((size_t) n_tok - 1); }
    int64_t prev_uniq = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const uint32_t mark = base + (uint32_t) t;
        const uint32_t m2 = base + (uint32_t) (t & ~1LL);
        const uint32_t m4 = base + (uint32_t) (t & ~3LL);
        const uint32_t m8 = base + (uint32_t) (t & ~7LL);
        const int32_t * row = h_rows.data() + (size_t) t * (size_t) n_list;
        int64_t live = 0, uniq = 0, dup = 0, runs = 0, ov = 0;
        int32_t min_c = INT32_MAX, max_c = -1, prev_c = -2;
        bool sorted = true;
        for (int64_t e = 0; e < n_list; ++e) {
            const int32_t c = row[e];
            if (c < 0 || c >= n_kv) { continue; }
            ++live;
            if (c < min_c) { min_c = c; }
            if (c > max_c) { max_c = c; }
            if (live > 1) { if (c < prev_c) { sorted = false; } if (c != prev_c + 1) { ++runs; } } else { runs = 1; }
            prev_c = c;
            const uint32_t p = stamp[c];
            if (p == mark) { ++dup; continue; }
            stamp[c] = mark; ++uniq;
            if (t > 0 && p == mark - 1u) { ++ov; }
            if (p < base) { ++ub_uniq; }
            if (p < m2) { ++u2_cur; }
            if (p < m4) { ++u4_cur; }
            if (p < m8) { ++u8_cur; }
        }
        sum_live += live; sum_uniq += uniq; sum_dup += dup; sum_runs += runs;
        if (sorted) { ++n_sorted; }
        if (live > 0) { sum_span += double(max_c - min_c); }
        if (t > 0) { pair_ovs.push_back((int32_t) ov); const int64_t uni = prev_uniq + uniq - ov; sum_jac += (uni > 0) ? (double(ov) / double(uni)) : 0.0; }
        prev_uniq = uniq;
        u2_d += uniq; u4_d += uniq; u8_d += uniq;
        if ((t & 1LL) == 1LL) { sum_u2 += u2_cur; sum_u2_d += u2_d; ++n_u2; u2_cur = 0; u2_d = 0; }
        if ((t & 3LL) == 3LL) { sum_u4 += u4_cur; sum_u4_d += u4_d; ++n_u4; u4_cur = 0; u4_d = 0; }
        if ((t & 7LL) == 7LL) { sum_u8 += u8_cur; sum_u8_d += u8_d; ++n_u8; u8_cur = 0; u8_d = 0; }
    }
    double pair_avg = 0.0; int32_t pair_min = 0, pair_p50 = 0, pair_max = 0;
    if (!pair_ovs.empty()) {
        for (int32_t v : pair_ovs) { pair_avg += v; }
        pair_avg /= double(pair_ovs.size());
        std::sort(pair_ovs.begin(), pair_ovs.end());
        pair_min = pair_ovs.front(); pair_p50 = pair_ovs[pair_ovs.size() / 2]; pair_max = pair_ovs.back();
    }
    const double avg_u2 = n_u2 ? double(sum_u2) / double(n_u2) : 0.0;
    const double avg_u4 = n_u4 ? double(sum_u4) / double(n_u4) : 0.0;
    const double avg_u8 = n_u8 ? double(sum_u8) / double(n_u8) : 0.0;
    const double sav2 = sum_u2_d ? 1.0 - double(sum_u2) / double(sum_u2_d) : 0.0;
    const double sav4 = sum_u4_d ? 1.0 - double(sum_u4) / double(sum_u4_d) : 0.0;
    const double sav8 = sum_u8_d ? 1.0 - double(sum_u8) / double(sum_u8_d) : 0.0;
    const double b1h = double(K->nb[2] + V->nb[2]);
    fprintf(stderr,
        "QSA_OVERLAP c=%d L=%d path=%s type=%s n_kv=%lld n_list=%lld n_tok=%lld name=%s "
        "live=%.1f uniq=%.1f dup=%lld sorted=%.1f%% span=%.0f run=%.2f "
        "pair_ov=%.1f[%d/%d/%d] jac=%.3f "
        "U2=%.1f(sav=%.1f%%,x%.2f,%.2fMiB) U4=%.1f(sav=%.1f%%,x%.2f,%.2fMiB) U8=%.1f(sav=%.1f%%,x%.2f,%.2fMiB) "
        "ub_uniq=%lld(%.1f%%)\n",
        call_idx, layer_id, path_tag, ggml_type_name(K->type),
        (long long) n_kv, (long long) n_list, (long long) n_tok, dst ? dst->name : "-",
        double(sum_live) / double(n_tok), double(sum_uniq) / double(n_tok), (long long) sum_dup,
        100.0 * double(n_sorted) / double(n_tok), sum_span / double(n_tok),
        sum_runs > 0 ? double(sum_live) / double(sum_runs) : 0.0,
        pair_avg, pair_min, pair_p50, pair_max, pair_ovs.empty() ? 0.0 : sum_jac / double(pair_ovs.size()),
        avg_u2, 100.0 * sav2, sum_u2 ? double(sum_u2_d) / double(sum_u2) : 0.0, avg_u2 * b1h / 1048576.0,
        avg_u4, 100.0 * sav4, sum_u4 ? double(sum_u4_d) / double(sum_u4) : 0.0, avg_u4 * b1h / 1048576.0,
        avg_u8, 100.0 * sav8, sum_u8 ? double(sum_u8_d) / double(sum_u8) : 0.0, avg_u8 * b1h / 1048576.0,
        (long long) ub_uniq, 100.0 * double(ub_uniq) / double(n_kv));
    ++call_idx;
}

// [TAG_PF250_QSA_FAST_V2_Q4] Magic-float LOP3, dual-slot KQ, coop 1-LDG VKQ, TILE=128/256, dead-tail skip.
static __device__ __forceinline__ float qsa_q4_lop3_magic(const uint32_t x, const uint32_t mask) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, 0x41800000, 0xea;" : "=r"(r) : "r"(x), "r"(mask));
    return __uint_as_float(r);
}

static __device__ __forceinline__ float qsa_q4_magic_hi(const uint32_t uw, const int e) {
    const uint32_t sh = (e == 0) ? (uw << 15) : (e == 1) ? (uw << 7) : (e == 2) ? (uw >> 1) : (uw >> 9);
    return qsa_q4_lop3_magic(sh, 0x00780000u);
}

static __device__ __forceinline__ float qsa_q4_vkq_magic(const uint32_t u_aln, const int e) {
    const uint32_t sh = (e == 0) ? (u_aln << 19) : (e == 1) ? (u_aln << 11) : (e == 2) ? (u_aln << 3) : (u_aln >> 5);
    return qsa_q4_lop3_magic(sh, 0x00780000u);
}

template <int V_PARTS, int MIN_BLKS, int V_BATCH, int TILE, int R_ROWS, int COOP, int DUAL, int TAIL_SKIP>
__launch_bounds__(256, MIN_BLKS)
static __global__ void k_qsa_bulk_fast_v2_q4(
        const float * __restrict__ Q,
        const int32_t s02, const int32_t s03,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const int32_t row_bytes, const int32_t sk_h, const int32_t sv_h,
        const int32_t * __restrict__ rows_all,
        const half    * __restrict__ mask_all,
        const int32_t n_list,
        const int32_t gqa_groups,
        float * __restrict__ dst,
        const int32_t sd_h, const int32_t sd_t,
        const float scale_log2e) {
    constexpr int T               = 256;
    constexpr int NW              = 8;
    constexpr int K_STEP          = (T / 8) * R_ROWS;
    constexpr int K_PASSES        = TILE / K_STEP;
    constexpr int VP_THREADS      = T / V_PARTS;
    constexpr int DPT             = 256 / VP_THREADS;
    constexpr int V_ROWS_PER_PART = TILE / V_PARTS;
    static_assert(V_PARTS == 2 || V_PARTS == 4, "bad V_PARTS");
    static_assert(DPT == 2 || DPT == 4, "bad DPT");
    static_assert(TILE == 128 || TILE == 256, "bad TILE");
    static_assert(R_ROWS == 1 || R_ROWS == 2, "bad R_ROWS");
    static_assert(TILE % K_STEP == 0, "bad K_STEP");
    static_assert(V_ROWS_PER_PART % V_BATCH == 0, "bad V_BATCH");

    __shared__ __align__(16) float q_s[256 * 8];
    __shared__ __align__(16) float sc_s[TILE * 8];
    __shared__ uint32_t row_off_s[TILE];
    __shared__ float    m_row_s[TILE];
    __shared__ float    l_cur_s[8];
    __shared__ float    red_s[NW * 4 * 8];
    __shared__ float    sum_s[NW * 8];
    __shared__ float    m_cur_s[2][8];
    __shared__ float    qsum_s[8 * 8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk  = lane & 7;
    const int sub  = lane >> 3;
    const int grp  = tid >> 3;

    const int gqa_grp = (gqa_groups == 1) ? 0 : (blockIdx.x % gqa_groups);
    const int kv_h    = (gqa_groups == 1) ? blockIdx.x : (blockIdx.x / gqa_groups);
    const int head0   = (kv_h * gqa_groups + gqa_grp) << 3;
    const int t       = blockIdx.y;

    {
        const float * Q_t = Q + int64_t(t) * s03 + int64_t(head0) * s02;
        for (int i = tid; i < 256 * 8; i += T) {
            const int d = i >> 3;
            const int h = i & 7;
            const int b = d >> 5;
            int d_in = d & 31;
            const int j  = d_in & 15;
            const int jr = (b & 1) ? j : ((j + 2) & 15);
            const bool is_lo = (d_in < 16);
            d_in = (d_in & 16) | jr;
            const float qsc = (DUAL && is_lo) ? (scale_log2e * 16.0f) : scale_log2e;
            q_s[((d_in * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)] = Q_t[int64_t(h) * s02 + d] * qsc;
        }
    }
    if (tid < 8) {
        l_cur_s[tid]    = 0.0f;
        m_cur_s[0][tid] = -FLT_MAX * 0.5f;
        m_cur_s[1][tid] = -FLT_MAX * 0.5f;
    }
    __syncthreads();

    if (tid < 64) {
        const int b = tid >> 3;
        const int h = tid & 7;
        if constexpr (DUAL) {
            float sum_lo = 0.0f, sum_hi = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) { sum_lo += q_s[((d * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)]; }
            #pragma unroll
            for (int d = 16; d < 32; ++d) { sum_hi += q_s[((d * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)]; }
            qsum_s[b * 8 + h] = fmaf(sum_lo, -16.5f, sum_hi * -24.0f);
        } else {
            float sum = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) { sum += q_s[((d * 2 + (h >> 2)) * 8 + b) * 4 + (h & 3)]; }
            qsum_s[b * 8 + h] = sum * -24.0f;
        }
    }
    __syncthreads();

    float o_reg[8 * DPT];
    #pragma unroll
    for (int i = 0; i < 8 * DPT; ++i) { o_reg[i] = 0.0f; }

    const int head_map = ((lane & 1) << 2) | (lane & 2) | ((lane & 4) >> 2);
    const int off_odd  = blk & 1;
    const int h_t      = lane & 7;
    int m_buf          = 0;

    const int v_part = tid / VP_THREADS;
    const int v_tid  = tid & (VP_THREADS - 1);
    const int v_dim0 = v_tid * DPT;

    const int32_t * const rows_t = rows_all + int64_t(t) * n_list;
    const half    * const mask_t = mask_all + int64_t(t) * n_list;

    for (int t0 = 0; t0 < n_list; t0 += TILE) {
        bool any_live = false;
        if (tid < TILE) {
            const int idx  = t0 + tid;
            const int r    = __ldg(rows_t + idx);
            const float mv = (r >= 0) ? __half2float(__ldg(mask_t + idx)) : -INFINITY;
            const bool live = (r >= 0 && mv > -1e20f);
            row_off_s[tid] = live ? (uint32_t) (r * row_bytes) : 0u;
            m_row_s[tid]   = live ? (mv * QSA_FAST_V2_LOG2E) : -INFINITY;
            any_live       = live;
        }
        if (__syncthreads_or(any_live) == 0) {
            continue;
        }
        const bool tiny_tile = TAIL_SKIP ? (__syncthreads_or(tid >= V_BATCH && any_live) == 0) : false;

        // ---- KQ stage ----
        const char * const K_hb = K + int64_t(kv_h) * sk_h + blk * 18 - off_odd * 2;
        float m_local = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int kp_i = 0; kp_i < K_PASSES; ++kp_i) {
            if (TAIL_SKIP && tiny_tile && kp_i > 0) { break; }
            const int tr0 = kp_i * K_STEP + grp * R_ROWS;
            float s[R_ROWS][8];
            float d[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) { s[r][h] = qsum_s[blk * 8 + h]; }
            }

            uint32_t w0[R_ROWS], w1[R_ROWS], w2[R_ROWS], w3[R_ROWS], w4[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                const uint32_t * kp = (const uint32_t *) (K_hb + (size_t) row_off_s[tr0 + r]);
                w0[r] = __ldg(kp + 0); w1[r] = __ldg(kp + 1); w2[r] = __ldg(kp + 2);
                w3[r] = __ldg(kp + 3); w4[r] = __ldg(kp + 4);
            }
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                d[r] = __half2float(__ushort_as_half((uint16_t) (w0[r] >> (off_odd * 16))));
                const uint32_t u0_even = __byte_perm(w4[r], w0[r], 0x7610);
                w0[r] = off_odd ? w1[r] : u0_even;
                w1[r] = off_odd ? w2[r] : w1[r];
                w2[r] = off_odd ? w3[r] : w2[r];
                w3[r] = off_odd ? w4[r] : w3[r];
            }
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 * qp0 = (const float4 *) q_s + (w * 4) * 16 + blk;
                const float4 * qp1 = (const float4 *) q_s + (16 + w * 4) * 16 + blk;
                if constexpr (DUAL) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 qla = qp0[e * 16 + 0], qlb = qp0[e * 16 + 8];
                        const float4 qha = qp1[e * 16 + 0], qhb = qp1[e * 16 + 8];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                            const uint32_t sh = (e == 0) ? (uw << 15) : (e == 1) ? (uw << 7) : (e == 2) ? (uw >> 1) : (uw >> 9);
                            const float al = qsa_q4_lop3_magic(sh, 0x00078000u);
                            const float ah = qsa_q4_lop3_magic(sh, 0x00780000u);
                            s[r][0] = fmaf(al, qla.x, s[r][0]); s[r][1] = fmaf(al, qla.y, s[r][1]);
                            s[r][2] = fmaf(al, qla.z, s[r][2]); s[r][3] = fmaf(al, qla.w, s[r][3]);
                            s[r][4] = fmaf(al, qlb.x, s[r][4]); s[r][5] = fmaf(al, qlb.y, s[r][5]);
                            s[r][6] = fmaf(al, qlb.z, s[r][6]); s[r][7] = fmaf(al, qlb.w, s[r][7]);
                            s[r][0] = fmaf(ah, qha.x, s[r][0]); s[r][1] = fmaf(ah, qha.y, s[r][1]);
                            s[r][2] = fmaf(ah, qha.z, s[r][2]); s[r][3] = fmaf(ah, qha.w, s[r][3]);
                            s[r][4] = fmaf(ah, qhb.x, s[r][4]); s[r][5] = fmaf(ah, qhb.y, s[r][5]);
                            s[r][6] = fmaf(ah, qhb.z, s[r][6]); s[r][7] = fmaf(ah, qhb.w, s[r][7]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 qa = qp0[e * 16 + 0], qb = qp0[e * 16 + 8];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                            const float a = qsa_q4_vkq_magic(uw, e);
                            s[r][0] = fmaf(a, qa.x, s[r][0]); s[r][1] = fmaf(a, qa.y, s[r][1]);
                            s[r][2] = fmaf(a, qa.z, s[r][2]); s[r][3] = fmaf(a, qa.w, s[r][3]);
                            s[r][4] = fmaf(a, qb.x, s[r][4]); s[r][5] = fmaf(a, qb.y, s[r][5]);
                            s[r][6] = fmaf(a, qb.z, s[r][6]); s[r][7] = fmaf(a, qb.w, s[r][7]);
                        }
                    }
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 qa = qp1[e * 16 + 0], qb = qp1[e * 16 + 8];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const uint32_t uw = (w == 0) ? w0[r] : (w == 1) ? w1[r] : (w == 2) ? w2[r] : w3[r];
                            const float a = qsa_q4_magic_hi(uw, e);
                            s[r][0] = fmaf(a, qa.x, s[r][0]); s[r][1] = fmaf(a, qa.y, s[r][1]);
                            s[r][2] = fmaf(a, qa.z, s[r][2]); s[r][3] = fmaf(a, qa.w, s[r][3]);
                            s[r][4] = fmaf(a, qb.x, s[r][4]); s[r][5] = fmaf(a, qb.y, s[r][5]);
                            s[r][6] = fmaf(a, qb.z, s[r][6]); s[r][7] = fmaf(a, qb.w, s[r][7]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) { s[r][h] *= d[r]; }
                float a4[4], a2[2];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const bool b = lane & 1;
                    a4[h] = (b ? s[r][h + 4] : s[r][h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? s[r][h] : s[r][h + 4], 1);
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const bool b = lane & 2;
                    a2[h] = (b ? a4[h + 2] : a4[h]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a4[h] : a4[h + 2], 2);
                }
                const bool b = lane & 4;
                const int tr = tr0 + r;
                const float x = ((b ? a2[1] : a2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b ? a2[0] : a2[1], 4)) + m_row_s[tr];
                m_local = fmaxf(m_local, x);
                sc_s[tr * 8 + head_map] = x;
            }
        }
        red_s[(warp * 4 + sub) * 8 + head_map] = m_local;
        __syncthreads();

        float m_tile = -FLT_MAX * 0.5f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_tile = fmaxf(m_tile, red_s[(i * 4 + sub) * 8 + h_t]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 8));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 16));

        const float m_old   = m_cur_s[m_buf][h_t];
        const float m_new   = fmaxf(m_old, m_tile);
        const float alpha_h = qsa_fast_v2_ex2(m_old - m_new);
        if (tid < 8) { m_cur_s[m_buf ^ 1][tid] = m_new; }
        m_buf ^= 1;

        float su = 0.0f;
        if (TAIL_SKIP && tiny_tile) {
            if (tid < V_BATCH * 8) {
                const float w = qsa_fast_v2_ex2(sc_s[tid] - m_new);
                sc_s[tid] = w;
                su = w;
            }
        } else {
            constexpr int N_SC_IT = (TILE * 8) / T;
            #pragma unroll
            for (int it = 0; it < N_SC_IT; ++it) {
                const int idx = tid + it * T;
                const float w = qsa_fast_v2_ex2(sc_s[idx] - m_new);
                sc_s[idx] = w;
                su += w;
            }
        }
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 8);
        su += __shfl_xor_sync(0xFFFFFFFFu, su, 16);
        if (lane < 8) { sum_s[warp * 8 + lane] = su; }
        if (tid < 8)  { l_cur_s[tid] *= alpha_h; }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float a = __shfl_sync(0xFFFFFFFFu, alpha_h, h);
            #pragma unroll
            for (int e = 0; e < DPT; ++e) { o_reg[h * DPT + e] *= a; }
        }
        __syncthreads();
        if (tid < 8) {
            float ssum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) { ssum += sum_s[w * 8 + tid]; }
            l_cur_s[tid] += ssum;
        }

        // ---- VKQ stage (magic-float, COOP 1-LDG/row when COOP=1) ----
        const int v_blk    = v_dim0 >> 5;
        const int v_odd    = v_blk & 1;
        const int v_in_blk = v_dim0 & 31;
        const int v_q_sh   = (v_in_blk >= 16) ? 4 : 0;
        const int vr0      = v_part * V_ROWS_PER_PART;
        const int v_d_off  = v_blk * 18;
        const int v_q_byte = v_d_off + 2 + (v_in_blk & 15);
        const int v_base4  = v_d_off + (v_odd ? 2 : 0);
        const int v_l8     = lane & 7;
        const int v_l16    = lane & 15;
        const int v_is_d   = (v_l16 >= 8);
        const int v_coop_u32_off = v_d_off - v_odd * 2 + ((v_l8 < 5) ? v_l8 : 0) * 4;
        const int v_coop_u16_off = v_d_off + (v_is_d ? 0 : (2 + v_l16 * 2));
        const int v_l_u32  = lane & 3;
        const int v_q_al4  = v_base4 + v_l_u32 * 4;
        const int v_tail_off = 16 - v_l_u32 * 4;
        const bool v_need_tail = (!v_odd) && (v_l_u32 == 3);

        const char * const V_h = V + int64_t(kv_h) * sv_h;
        const int vr_end = (TAIL_SKIP && tiny_tile) ? (vr0 + (v_part == 0 ? V_BATCH : 0)) : (vr0 + V_ROWS_PER_PART);

        for (int r0 = vr0; r0 < vr_end; r0 += V_BATCH) {
            if constexpr (COOP && DPT == 4) {
                uint32_t raw_v[V_BATCH];
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    raw_v[i] = __ldg((const uint32_t *) (V_h + v_coop_u32_off + (size_t) row_off_s[r0 + i]));
                }
                const int sub8 = lane & ~7;
                const int c4   = v_l8 & 3;
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    const uint32_t dw = __shfl_sync(0xFFFFFFFFu, raw_v[i], sub8);
                    const uint32_t wa = __shfl_sync(0xFFFFFFFFu, raw_v[i], sub8 + c4);
                    const uint32_t wb = __shfl_sync(0xFFFFFFFFu, raw_v[i], sub8 + c4 + 1);
                    const uint32_t us = v_odd ? wb : __funnelshift_r(wa, wb, 16);
                    const uint32_t u_aln = us >> v_q_sh;
                    const float d0 = __half2float(__ushort_as_half((uint16_t) (dw >> (v_odd * 16))));
                    const float nd = -24.0f * d0;
                    const float4 w0 = ((const float4 *) (sc_s + (r0 + i) * 8))[0];
                    const float4 w1 = ((const float4 *) (sc_s + (r0 + i) * 8))[1];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float ae = fmaf(d0, qsa_q4_vkq_magic(u_aln, e), nd);
                        o_reg[0 * 4 + e] = fmaf(ae, w0.x, o_reg[0 * 4 + e]);
                        o_reg[1 * 4 + e] = fmaf(ae, w0.y, o_reg[1 * 4 + e]);
                        o_reg[2 * 4 + e] = fmaf(ae, w0.z, o_reg[2 * 4 + e]);
                        o_reg[3 * 4 + e] = fmaf(ae, w0.w, o_reg[3 * 4 + e]);
                        o_reg[4 * 4 + e] = fmaf(ae, w1.x, o_reg[4 * 4 + e]);
                        o_reg[5 * 4 + e] = fmaf(ae, w1.y, o_reg[5 * 4 + e]);
                        o_reg[6 * 4 + e] = fmaf(ae, w1.z, o_reg[6 * 4 + e]);
                        o_reg[7 * 4 + e] = fmaf(ae, w1.w, o_reg[7 * 4 + e]);
                    }
                }
            } else if constexpr (COOP && DPT == 2) {
                uint16_t raw_v[V_BATCH];
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    raw_v[i] = __ldg((const uint16_t *) (V_h + v_coop_u16_off + (size_t) row_off_s[r0 + i]));
                }
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    const uint32_t rv   = (uint32_t) raw_v[i];
                    const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, rv, 8);
                    const uint32_t us   = v_is_d ? peer : rv;
                    const uint16_t dh   = (uint16_t) (v_is_d ? rv : peer);
                    const uint32_t u_aln = us >> v_q_sh;
                    const float d0 = __half2float(__ushort_as_half(dh));
                    const float nd = -24.0f * d0;
                    const float4 w0 = ((const float4 *) (sc_s + (r0 + i) * 8))[0];
                    const float4 w1 = ((const float4 *) (sc_s + (r0 + i) * 8))[1];
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float ae = fmaf(d0, qsa_q4_vkq_magic(u_aln, e), nd);
                        o_reg[0 * 2 + e] = fmaf(ae, w0.x, o_reg[0 * 2 + e]);
                        o_reg[1 * 2 + e] = fmaf(ae, w0.y, o_reg[1 * 2 + e]);
                        o_reg[2 * 2 + e] = fmaf(ae, w0.z, o_reg[2 * 2 + e]);
                        o_reg[3 * 2 + e] = fmaf(ae, w0.w, o_reg[3 * 2 + e]);
                        o_reg[4 * 2 + e] = fmaf(ae, w1.x, o_reg[4 * 2 + e]);
                        o_reg[5 * 2 + e] = fmaf(ae, w1.y, o_reg[5 * 2 + e]);
                        o_reg[6 * 2 + e] = fmaf(ae, w1.z, o_reg[6 * 2 + e]);
                        o_reg[7 * 2 + e] = fmaf(ae, w1.w, o_reg[7 * 2 + e]);
                    }
                }
            } else {
                using qword_t = std::conditional_t<DPT == 4, uint32_t, uint16_t>;
                qword_t  u_v[V_BATCH];
                uint32_t u_tail[DPT == 4 ? V_BATCH : 1];
                uint16_t dh_v[V_BATCH];
                const char * const V_hq = V_h + (DPT == 4 ? v_q_al4 : v_q_byte);
                const char * const V_hd = V_h + v_d_off;
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    const uint32_t roff = row_off_s[r0 + i];
                    const char * vp = V_hq + (size_t) roff;
                    u_v[i] = __ldg((const qword_t *) vp);
                    if constexpr (DPT == 4) {
                        u_tail[i] = __ldg((const uint32_t *) (vp + (v_need_tail ? v_tail_off : 0)));
                    }
                    dh_v[i] = __ldg((const uint16_t *) (V_hd + (size_t) roff));
                }
                #pragma unroll
                for (int i = 0; i < V_BATCH; ++i) {
                    const float  d0 = __half2float(__ushort_as_half(dh_v[i]));
                    const float  nd = -24.0f * d0;
                    const float4 w0 = ((const float4 *) (sc_s + (r0 + i) * 8))[0];
                    const float4 w1 = ((const float4 *) (sc_s + (r0 + i) * 8))[1];
                    uint32_t us;
                    if constexpr (DPT == 4) {
                        const uint32_t wn_sh = __shfl_down_sync(0xFFFFFFFFu, u_v[i], 1);
                        const uint32_t wn    = v_need_tail ? u_tail[i] : wn_sh;
                        us = v_odd ? u_v[i] : __funnelshift_r(u_v[i], wn, 16);
                    } else {
                        us = (uint32_t) u_v[i];
                    }
                    const uint32_t u_aln = us >> v_q_sh;
                    #pragma unroll
                    for (int e = 0; e < DPT; ++e) {
                        const float ae = fmaf(d0, qsa_q4_vkq_magic(u_aln, e), nd);
                        o_reg[0 * DPT + e] = fmaf(ae, w0.x, o_reg[0 * DPT + e]);
                        o_reg[1 * DPT + e] = fmaf(ae, w0.y, o_reg[1 * DPT + e]);
                        o_reg[2 * DPT + e] = fmaf(ae, w0.z, o_reg[2 * DPT + e]);
                        o_reg[3 * DPT + e] = fmaf(ae, w0.w, o_reg[3 * DPT + e]);
                        o_reg[4 * DPT + e] = fmaf(ae, w1.x, o_reg[4 * DPT + e]);
                        o_reg[5 * DPT + e] = fmaf(ae, w1.y, o_reg[5 * DPT + e]);
                        o_reg[6 * DPT + e] = fmaf(ae, w1.z, o_reg[6 * DPT + e]);
                        o_reg[7 * DPT + e] = fmaf(ae, w1.w, o_reg[7 * DPT + e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int p = 1; p < V_PARTS; ++p) {
        if (v_part == p) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) { q_s[h * 256 + v_dim0 + e] = o_reg[h * DPT + e]; }
            }
        }
        __syncthreads();
        if (v_part == 0) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int e = 0; e < DPT; ++e) { o_reg[h * DPT + e] += q_s[h * 256 + v_dim0 + e]; }
            }
        }
        __syncthreads();
    }
    if (v_part == 0) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float inv = l_cur_s[h] > 0.0f ? (1.0f / l_cur_s[h]) : 0.0f;
            float * out = dst + int64_t(t) * sd_t + int64_t(head0 + h) * sd_h + v_dim0;
            if constexpr (DPT == 4) {
                *(float4 *) out = make_float4(o_reg[h * 4 + 0] * inv, o_reg[h * 4 + 1] * inv, o_reg[h * 4 + 2] * inv, o_reg[h * 4 + 3] * inv);
            } else {
                *(float2 *) out = make_float2(o_reg[h * 2 + 0] * inv, o_reg[h * 2 + 1] * inv);
            }
        }
    }
}

// [TAG_PF250_QSA_MULTITOK] Partitioned SMEM hash-table pre-union + segregated-stream M=2/M=4 shared-KV QSA_BULK.
// Reuses qsa_fast_q8_b0..b3, qsa_fast_q4_n, QSA_FAST_V2_LOG2E, and qsa_fast_v2_ex2 verbatim.
static __device__ __forceinline__ uint32_t qsa_mt_ldu32_align2(const void * p) {
    const uintptr_t addr = (uintptr_t) p;
    if ((addr & 3u) == 0u) {
        return __ldg((const uint32_t *) p);
    }
    const uint16_t * h = (const uint16_t *) p;
    return (uint32_t) __ldg(h) | ((uint32_t) __ldg(h + 1) << 16);
}

static __device__ __forceinline__ uint32_t qsa_mt_hash(const uint32_t cell, const uint32_t mask) {
    uint32_t x = cell * 0x9E3779B1u;
    x ^= x >> 16;
    return x & mask;
}

// Packs (cell << M) | tok_mask in uint32_t (supports n_kv up to 2^(32-M) -> 268M cells for M=4).
// Overflow-safe: entries failing HT probes emit directly into only[m] (never drops rows, never hangs).
// Streams per token-group g:
//   M=2: 3 streams -> [shared(mask==3), only0, only1], stride = 3 * max_so
//   M=4: 6 streams -> [all4(0xF), part(popc 2..3), only0..3], stride = 7 * max_so (part takes 2*max_so)
template <int M, int H_SZ, int N_BUCKETS>
__launch_bounds__(256, 4)
static __global__ void k_qsa_union_m(
        const int32_t * __restrict__ rows,
        const half    * __restrict__ mask,
        const int32_t n_tok,
        const int32_t n_list,
        const int32_t max_so,
        const int32_t max_pt,
        const int32_t max_on,
        int32_t       * __restrict__ out_buf,
        uint8_t       * __restrict__ out_pm,
        int32_t       * __restrict__ out_cnt,
        const int32_t out_stride) {
    static_assert(M == 2 || M == 4, "M must be 2 or 4");
    static_assert((H_SZ & (H_SZ - 1)) == 0, "H_SZ pow2");
    static_assert((N_BUCKETS & (N_BUCKETS - 1)) == 0, "N_BUCKETS pow2");
    constexpr uint32_t EMPTY = 0xFFFFFFFFu;
    constexpr uint32_t TMASK = (1u << M) - 1u;
    constexpr int N_STR = (M == 4) ? 6 : 3;
    constexpr uint32_t H_MASK = (uint32_t) (H_SZ - 1);

    const int grp = (int) blockIdx.x;
    const int t0  = grp * M;
    const int tid = (int) threadIdx.x;

    __shared__ uint32_t ht[H_SZ];
    __shared__ int32_t  s_cnt[N_STR];

    int32_t * g_out = out_buf + int64_t(grp) * out_stride;
    int32_t * s_sh  = g_out;
    int32_t * s_pt  = (M == 4) ? (g_out + max_so) : nullptr;
    int32_t * s_on  = (M == 4) ? (g_out + max_so + max_pt) : (g_out + max_so);
    uint8_t * g_pm  = (M == 4) ? (out_pm + int64_t(grp) * max_pt) : nullptr;

    if (tid < N_STR) { s_cnt[tid] = 0; }
    __syncthreads();

    const int32_t m_valid = min(M, max(0, n_tok - t0));
    const uint16_t * mask_u16 = (const uint16_t *) mask;

    for (int b = 0; b < N_BUCKETS; ++b) {
        for (int i = tid; i < H_SZ; i += 256) { ht[i] = EMPTY; }
        __syncthreads();

        for (int m = 0; m < m_valid; ++m) {
            const int32_t t = t0 + m;
            const int32_t * row_t = rows + int64_t(t) * n_list;
            const uint16_t * m_t  = mask_u16 + int64_t(t) * n_list;
            const uint32_t bit    = 1u << m;
            for (int e = tid; e < n_list; e += 256) {
                const int32_t c = __ldg(row_t + e);
                if (c < 0 || __ldg(m_t + e) == 0xFC00u) { continue; }
                const uint32_t uc = (uint32_t) c;
                if (((uc >> 2) & (uint32_t) (N_BUCKETS - 1)) != (uint32_t) b) { continue; }

                uint32_t slot = qsa_mt_hash(uc, H_MASK);
                bool inserted = false;
                for (int p = 0; p < H_SZ; ++p) {
                    const uint32_t want = (uc << M) | bit;
                    const uint32_t prev = atomicCAS(&ht[slot], EMPTY, want);
                    if (prev == EMPTY) {
                        inserted = true;
                        break;
                    }
                    if ((prev >> M) == uc) {
                        if ((prev & bit) == 0u) { atomicOr(&ht[slot], bit); }
                        inserted = true;
                        break;
                    }
                    slot = (slot + 1u) & H_MASK;
                }
                if (!inserted) {
                    const int s_idx = (M == 4) ? (2 + m) : (1 + m);
                    const int pos = atomicAdd(&s_cnt[s_idx], 1);
                    if (pos < max_on) {
                        s_on[m * max_on + pos] = c;
                    }
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < H_SZ; i += 256) {
            const uint32_t v = ht[i];
            if (v == EMPTY) { continue; }
            const int32_t cell = (int32_t) (v >> M);
            const uint32_t pm  = v & TMASK;
            if (pm == TMASK) {
                const int pos = atomicAdd(&s_cnt[0], 1);
                if (pos < max_so) { s_sh[pos] = cell; }
            } else if constexpr (M == 4) {
                const int pop = __popc(pm);
                if (pop >= 2) {
                    const int pos = atomicAdd(&s_cnt[1], 1);
                    if (pos < max_pt) {
                        s_pt[pos] = cell;
                        g_pm[pos] = (uint8_t) pm;
                    }
                } else {
                    const int m = __ffs(pm) - 1;
                    const int pos = atomicAdd(&s_cnt[2 + m], 1);
                    if (pos < max_on) { s_on[m * max_on + pos] = cell; }
                }
            } else {
                const int m = (pm == 1u) ? 0 : 1;
                const int pos = atomicAdd(&s_cnt[1 + m], 1);
                if (pos < max_on) { s_on[m * max_on + pos] = cell; }
            }
        }
        __syncthreads();
    }

    if (tid < N_STR) {
        const int cap = (tid == 0) ? max_so : ((M == 4 && tid == 1) ? max_pt : max_on);
        out_cnt[grp * N_STR + tid] = min(s_cnt[tid], cap);
    }
}

template <int IS_Q4, int M, int TILE, int KQ_SEQ_TOK, int MODE, int SINGLE_M>
static __device__ __forceinline__ void qsa_mt_process_tile(
        const int32_t n_tile,
        const int32_t m_valid,
        const int warp, const int lane, const int blk, const int sub,
        const int q4_off, const int q4_shft,
        const char * __restrict__ K_hb, const char * __restrict__ V_hb,
        const int32_t sk_r,
        const float4 (&q_s)[M][8][2][32],
        float (&sc_s)[M][8][TILE],
        const int32_t (&rows_s)[TILE],
        const uint8_t (&pm_s)[TILE],
        const float (&qsum_s)[IS_Q4 ? M : 1][IS_Q4 ? 8 : 1][IS_Q4 ? 8 : 1],
        float (&o)[M][8],
        float (&m_run)[M],
        float (&l_run)[M]) {
    constexpr int H = 8;
    constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
    const int h_own = warp;

    // ---- KQ stage: each warp handles rows tr = warp, warp+8, ... ----
    for (int tr = warp; tr < n_tile; tr += 8) {
        const int32_t cell = rows_s[tr];
        const uint32_t rm = (MODE == 0) ? ((1u << M) - 1u) : ((MODE == 1) ? (uint32_t) pm_s[tr] : (1u << SINGLE_M));
        const char * bp = K_hb + int64_t(cell) * sk_r;
        const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));

        float w[8];
        if constexpr (IS_Q4) {
            const uint32_t u0 = qsa_mt_ldu32_align2(bp + 2 + q4_off);
            const uint32_t u1 = qsa_mt_ldu32_align2(bp + 2 + q4_off + 4);
            w[0] = qsa_fast_q4_n(u0, q4_shft +  0);
            w[1] = qsa_fast_q4_n(u0, q4_shft +  8);
            w[2] = qsa_fast_q4_n(u0, q4_shft + 16);
            w[3] = qsa_fast_q4_n(u0, q4_shft + 24);
            w[4] = qsa_fast_q4_n(u1, q4_shft +  0);
            w[5] = qsa_fast_q4_n(u1, q4_shft +  8);
            w[6] = qsa_fast_q4_n(u1, q4_shft + 16);
            w[7] = qsa_fast_q4_n(u1, q4_shft + 24);
        } else {
            const uint32_t u0 = qsa_mt_ldu32_align2(bp + 2 + sub * 8);
            const uint32_t u1 = qsa_mt_ldu32_align2(bp + 2 + sub * 8 + 4);
            w[0] = qsa_fast_q8_b0(u0);
            w[1] = qsa_fast_q8_b1(u0);
            w[2] = qsa_fast_q8_b2(u0);
            w[3] = qsa_fast_q8_b3(u0);
            w[4] = qsa_fast_q8_b0(u1);
            w[5] = qsa_fast_q8_b1(u1);
            w[6] = qsa_fast_q8_b2(u1);
            w[7] = qsa_fast_q8_b3(u1);
        }

        if constexpr (MODE == 2) {
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                const float4 q0 = q_s[SINGLE_M][h][0][lane];
                const float4 q1 = q_s[SINGLE_M][h][1][lane];
                float acc = fmaf(q0.x, w[0], fmaf(q0.y, w[1], fmaf(q0.z, w[2], fmaf(q0.w, w[3],
                            fmaf(q1.x, w[4], fmaf(q1.y, w[5], fmaf(q1.z, w[6], q1.w * w[7])))))));
                acc += __shfl_xor_sync(FULL_MASK, acc, 2);
                acc += __shfl_xor_sync(FULL_MASK, acc, 1);
                if constexpr (IS_Q4) { acc += qsum_s[SINGLE_M][h][blk]; }
                acc *= d;
                acc += __shfl_xor_sync(FULL_MASK, acc, 16);
                acc += __shfl_xor_sync(FULL_MASK, acc, 8);
                acc += __shfl_xor_sync(FULL_MASK, acc, 4);
                if (lane == 0) { sc_s[SINGLE_M][h][tr] = acc; }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (MODE == 1 && (rm & (1u << m)) == 0u) {
                    if (lane == 0) {
                        #pragma unroll
                        for (int h = 0; h < H; ++h) { sc_s[m][h][tr] = -INFINITY; }
                    }
                    continue;
                }
                #pragma unroll
                for (int h = 0; h < H; ++h) {
                    const float4 q0 = q_s[m][h][0][lane];
                    const float4 q1 = q_s[m][h][1][lane];
                    float acc;
                    if constexpr (KQ_SEQ_TOK) {
                        acc = (q0.x * w[0] + q0.y * w[1]) + (q0.z * w[2] + q0.w * w[3]);
                        acc += (q1.x * w[4] + q1.y * w[5]) + (q1.z * w[6] + q1.w * w[7]);
                    } else {
                        acc = fmaf(q0.x, w[0], fmaf(q0.y, w[1], fmaf(q0.z, w[2], fmaf(q0.w, w[3],
                              fmaf(q1.x, w[4], fmaf(q1.y, w[5], fmaf(q1.z, w[6], q1.w * w[7])))))));
                    }
                    acc += __shfl_xor_sync(FULL_MASK, acc, 2);
                    acc += __shfl_xor_sync(FULL_MASK, acc, 1);
                    if constexpr (IS_Q4) { acc += qsum_s[m][h][blk]; }
                    acc *= d;
                    acc += __shfl_xor_sync(FULL_MASK, acc, 16);
                    acc += __shfl_xor_sync(FULL_MASK, acc, 8);
                    acc += __shfl_xor_sync(FULL_MASK, acc, 4);
                    if (lane == 0) { sc_s[m][h][tr] = acc; }
                }
            }
        }
    }
    __syncthreads();

    // ---- Online softmax update (all indices into o/m_run/l_run are compile-time constants -> STACK:0!) ----
    if constexpr (MODE == 2) {
        float m_loc = -INFINITY;
        for (int tr = lane; tr < n_tile; tr += 32) {
            m_loc = fmaxf(m_loc, sc_s[SINGLE_M][h_own][tr]);
        }
        m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 16));
        m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 8));
        m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 4));
        m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 2));
        m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 1));
        if (m_loc > -INFINITY) {
            const float m_new = fmaxf(m_run[SINGLE_M], m_loc);
            const float alpha = (m_run[SINGLE_M] > -INFINITY) ? qsa_fast_v2_ex2(m_run[SINGLE_M] - m_new) : 0.0f;
            float l_loc = 0.0f;
            for (int tr = lane; tr < n_tile; tr += 32) {
                const float s = sc_s[SINGLE_M][h_own][tr];
                const float e = (s > -INFINITY) ? qsa_fast_v2_ex2(s - m_new) : 0.0f;
                sc_s[SINGLE_M][h_own][tr] = e;
                l_loc += e;
            }
            l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 16);
            l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 8);
            l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 4);
            l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 2);
            l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { o[SINGLE_M][k] *= alpha; }
            l_run[SINGLE_M] = l_run[SINGLE_M] * alpha + l_loc;
            m_run[SINGLE_M] = m_new;
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < m_valid) {
                float m_loc = -INFINITY;
                for (int tr = lane; tr < n_tile; tr += 32) {
                    m_loc = fmaxf(m_loc, sc_s[m][h_own][tr]);
                }
                m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 16));
                m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 8));
                m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 4));
                m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 2));
                m_loc = fmaxf(m_loc, __shfl_xor_sync(FULL_MASK, m_loc, 1));
                if (m_loc > -INFINITY) {
                    const float m_new = fmaxf(m_run[m], m_loc);
                    const float alpha = (m_run[m] > -INFINITY) ? qsa_fast_v2_ex2(m_run[m] - m_new) : 0.0f;
                    float l_loc = 0.0f;
                    for (int tr = lane; tr < n_tile; tr += 32) {
                        const float s = sc_s[m][h_own][tr];
                        const float e = (s > -INFINITY) ? qsa_fast_v2_ex2(s - m_new) : 0.0f;
                        sc_s[m][h_own][tr] = e;
                        l_loc += e;
                    }
                    l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 16);
                    l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 8);
                    l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 4);
                    l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 2);
                    l_loc += __shfl_xor_sync(FULL_MASK, l_loc, 1);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { o[m][k] *= alpha; }
                    l_run[m] = l_run[m] * alpha + l_loc;
                    m_run[m] = m_new;
                }
            }
        }
    }
    __syncwarp();

    // ---- VKQ stage: all 8 warps read identical V row (L1 broadcast) ----
    for (int tr = 0; tr < n_tile; ++tr) {
        const int32_t cell = rows_s[tr];
        const char * bp = V_hb + int64_t(cell) * sk_r;
        const float dv = __half2float(__ushort_as_half(__ldg((const uint16_t *) bp)));
        float v[8];
        if constexpr (IS_Q4) {
            const uint32_t u0 = qsa_mt_ldu32_align2(bp + 2 + q4_off);
            const uint32_t u1 = qsa_mt_ldu32_align2(bp + 2 + q4_off + 4);
            v[0] = (qsa_fast_q4_n(u0, q4_shft +  0) - 8.0f) * dv;
            v[1] = (qsa_fast_q4_n(u0, q4_shft +  8) - 8.0f) * dv;
            v[2] = (qsa_fast_q4_n(u0, q4_shft + 16) - 8.0f) * dv;
            v[3] = (qsa_fast_q4_n(u0, q4_shft + 24) - 8.0f) * dv;
            v[4] = (qsa_fast_q4_n(u1, q4_shft +  0) - 8.0f) * dv;
            v[5] = (qsa_fast_q4_n(u1, q4_shft +  8) - 8.0f) * dv;
            v[6] = (qsa_fast_q4_n(u1, q4_shft + 16) - 8.0f) * dv;
            v[7] = (qsa_fast_q4_n(u1, q4_shft + 24) - 8.0f) * dv;
        } else {
            const uint32_t u0 = qsa_mt_ldu32_align2(bp + 2 + sub * 8);
            const uint32_t u1 = qsa_mt_ldu32_align2(bp + 2 + sub * 8 + 4);
            v[0] = qsa_fast_q8_b0(u0) * dv;
            v[1] = qsa_fast_q8_b1(u0) * dv;
            v[2] = qsa_fast_q8_b2(u0) * dv;
            v[3] = qsa_fast_q8_b3(u0) * dv;
            v[4] = qsa_fast_q8_b0(u1) * dv;
            v[5] = qsa_fast_q8_b1(u1) * dv;
            v[6] = qsa_fast_q8_b2(u1) * dv;
            v[7] = qsa_fast_q8_b3(u1) * dv;
        }
        if constexpr (MODE == 2) {
            const float p = sc_s[SINGLE_M][h_own][tr];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { o[SINGLE_M][k] = fmaf(p, v[k], o[SINGLE_M][k]); }
        } else {
            const uint32_t rm = (MODE == 1) ? (uint32_t) pm_s[tr] : ((1u << M) - 1u);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < m_valid && (MODE == 0 || (rm & (1u << m)) != 0u)) {
                    const float p = sc_s[m][h_own][tr];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { o[m][k] = fmaf(p, v[k], o[m][k]); }
                }
            }
        }
    }
    __syncthreads();
}

template <int IS_Q4, int M, int TILE, int KQ_SEQ_TOK, int MIN_BLKS>
__launch_bounds__(256, MIN_BLKS)
static __global__ void k_qsa_bulk_mt_final(
        const float   * __restrict__ Q,
        const int32_t s02, const int32_t s03,
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const int32_t sk_r, const int32_t sk_h, const int32_t sv_h,
        const int32_t * __restrict__ u_buf,
        const uint8_t * __restrict__ u_pm,
        const int32_t * __restrict__ u_cnt,
        const int32_t max_so, const int32_t max_pt, const int32_t max_on,
        const int32_t out_stride,
        const int32_t n_tok,
        const int32_t gqa_groups,
        float         * __restrict__ dst,
        const int32_t sd1, const int32_t sd3,
        const float scale_log2e) {
    static_assert(M == 2 || M == 4, "M must be 2 or 4");
    constexpr int H = 8;
    constexpr int N_STR = (M == 4) ? 6 : 3;
    constexpr int BS = IS_Q4 ? 18 : 34;
    constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

    const int hg_idx  = (int) blockIdx.x;
    const int kv_h    = hg_idx / gqa_groups;
    const int gqa_grp = hg_idx - kv_h * gqa_groups;
    const int head0   = (gqa_grp << 3);
    const int grp     = (int) blockIdx.y;
    const int t0      = grp * M;
    const int tid     = (int) threadIdx.x;
    const int warp    = tid >> 5;   // 0..7
    const int lane    = tid & 31;   // 0..31 -> blk = lane>>2 (0..7), sub = lane&3 (0..3)
    const int blk     = lane >> 2;
    const int sub     = lane & 3;
    const int q4_off  = (sub & 1) * 8;
    const int q4_shft = (sub >> 1) * 4;

    __shared__ __align__(16) float4  q_s[M][H][2][32];
    __shared__ __align__(16) float   sc_s[M][H][TILE];
    __shared__ int32_t               rows_s[TILE];
    __shared__ uint8_t               pm_s[TILE];
    __shared__ float                 qsum_s[IS_Q4 ? M : 1][IS_Q4 ? H : 1][IS_Q4 ? 8 : 1];

    const int32_t m_valid = min(M, max(0, n_tok - t0));

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const bool valid_t = (m < m_valid);
        for (int h = warp; h < H; h += 8) {
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid_t) {
                const float * qp = Q + int64_t(t0 + m) * s03 + int64_t(head0 + h) * s02 + lane * 8;
                const float4 r0 = __ldg((const float4 *) (qp + 0));
                const float4 r1 = __ldg((const float4 *) (qp + 4));
                v0 = make_float4(r0.x * scale_log2e, r0.y * scale_log2e, r0.z * scale_log2e, r0.w * scale_log2e);
                v1 = make_float4(r1.x * scale_log2e, r1.y * scale_log2e, r1.z * scale_log2e, r1.w * scale_log2e);
            }
            q_s[m][h][0][lane] = v0;
            q_s[m][h][1][lane] = v1;
            if constexpr (IS_Q4) {
                float qs = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
                qs += __shfl_xor_sync(FULL_MASK, qs, 2);
                qs += __shfl_xor_sync(FULL_MASK, qs, 1);
                if (sub == 0) { qsum_s[m][h][blk] = -8.0f * qs; }
            }
        }
    }
    __syncthreads();

    const int h_own = warp;
    float o[M][8];
    float m_run[M];
    float l_run[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        m_run[m] = -INFINITY;
        l_run[m] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { o[m][k] = 0.0f; }
    }

    const int32_t * g_out = u_buf + int64_t(grp) * out_stride;
    const int32_t * g_cnt = u_cnt + grp * N_STR;
    const char * const K_hb = K + int64_t(kv_h) * sk_h + blk * BS;
    const char * const V_hb = V + int64_t(kv_h) * sv_h + blk * BS;

    // Stream 0: shared across all M tokens.
    const int32_t n_sh = g_cnt[0];
    for (int base = 0; base < n_sh; base += TILE) {
        const int nt = min(TILE, n_sh - base);
        if (tid < nt) { rows_s[tid] = g_out[base + tid]; }
        __syncthreads();
        qsa_mt_process_tile<IS_Q4, M, TILE, KQ_SEQ_TOK, 0, 0>(
            nt, m_valid, warp, lane, blk, sub, q4_off, q4_shft, K_hb, V_hb, sk_r,
            q_s, sc_s, rows_s, pm_s, qsum_s, o, m_run, l_run);
    }

    // Stream 1 (M==4 only): partial overlap (popc in {2,3}).
    if constexpr (M == 4) {
        const int32_t n_pt = g_cnt[1];
        const int32_t * pt_r = g_out + max_so;
        const uint8_t * pt_m = u_pm + int64_t(grp) * max_pt;
        for (int base = 0; base < n_pt; base += TILE) {
            const int nt = min(TILE, n_pt - base);
            if (tid < nt) { rows_s[tid] = pt_r[base + tid]; pm_s[tid] = pt_m[base + tid]; }
            __syncthreads();
            qsa_mt_process_tile<IS_Q4, M, TILE, KQ_SEQ_TOK, 1, 0>(
                nt, m_valid, warp, lane, blk, sub, q4_off, q4_shft, K_hb, V_hb, sk_r,
                q_s, sc_s, rows_s, pm_s, qsum_s, o, m_run, l_run);
        }
    }

    // Singleton streams with compile-time m index (guarantees 100% register-resident o/m_run/l_run, STACK:0!).
    const int32_t * on_base = (M == 4) ? (g_out + max_so + max_pt) : (g_out + max_so);
    #define QSA_MT_RUN_ONLY(M_IDX) \
        if ((M_IDX) < m_valid) { \
            const int32_t n_on = g_cnt[(M == 4 ? 2 : 1) + (M_IDX)]; \
            const int32_t * on_r = on_base + (M_IDX) * max_on; \
            for (int base = 0; base < n_on; base += TILE) { \
                const int nt = min(TILE, n_on - base); \
                if (tid < nt) { rows_s[tid] = on_r[base + tid]; } \
                __syncthreads(); \
                qsa_mt_process_tile<IS_Q4, M, TILE, KQ_SEQ_TOK, 2, (M_IDX)>( \
                    nt, m_valid, warp, lane, blk, sub, q4_off, q4_shft, K_hb, V_hb, sk_r, \
                    q_s, sc_s, rows_s, pm_s, qsum_s, o, m_run, l_run); \
            } \
        }
    QSA_MT_RUN_ONLY(0);
    QSA_MT_RUN_ONLY(1);
    if constexpr (M == 4) {
        QSA_MT_RUN_ONLY(2);
        QSA_MT_RUN_ONLY(3);
    }
    #undef QSA_MT_RUN_ONLY

    // Epilogue (unrolled -> compile-time m index -> STACK:0!).
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m < m_valid) {
            const float inv_l = (l_run[m] > 0.0f) ? (1.0f / l_run[m]) : 0.0f;
            float * op = dst + int64_t(t0 + m) * sd3 + int64_t(head0 + h_own) * sd1 + lane * 8;
            const float4 r0 = make_float4(o[m][0] * inv_l, o[m][1] * inv_l, o[m][2] * inv_l, o[m][3] * inv_l);
            const float4 r1 = make_float4(o[m][4] * inv_l, o[m][5] * inv_l, o[m][6] * inv_l, o[m][7] * inv_l);
            *((float4 *) (op + 0)) = r0;
            *((float4 *) (op + 4)) = r1;
        }
    }
}

static bool ggml_cuda_flash_attn_ext_rows_bulk_kv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_qsa_bulk_enabled() || !qsa_bulk_eligible(dst)) {
        return false;
    }
    static const bool no_split = !getenv("GGML_CUDA_QSA_BULK_NO_SPLIT") || atoi(getenv("GGML_CUDA_QSA_BULK_NO_SPLIT")) != 0;
    static const bool log_hit  = getenv("GGML_CUDA_QSA_BULK_LOG") && atoi(getenv("GGML_CUDA_QSA_BULK_LOG")) != 0;
    const bool double_buf      = ggml_cuda_qsa_bulk_double_buf_enabled();

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    const int64_t n_kv   = K->ne[1];
    const int64_t n_list = rows->ne[0];
    const size_t  nk     = K->nb[1] * (size_t) n_kv;
    const size_t  nv     = V->nb[1] * (size_t) n_kv;

    cudaStream_t main_stream = ctx.stream();
    qsa_log_rows_overlap("bulk", main_stream, dst, K, V, rows, n_kv, n_list, Q->ne[3]);
    qsa_bulk_kv_state & st   = qsa_bulk_state(ctx.device);
    int slot_idx = double_buf ? st.cur_slot : 0;

    bool hit_prefetch = false;
    bool hit_tail     = false;
    const bool xub_on = ggml_cuda_qsa_bulk_xub_prefetch_enabled();
    if (double_buf) {
        for (int k = 0; k < 2; ++k) {
            const qsa_bulk_kv_slot & c = st.slots[k];
            const bool len_ok = xub_on
                ? (c.pf_n_kv <= n_kv && c.pf_K_bytes <= nk && c.pf_V_bytes <= nv &&
                   c.K_cap >= nk && c.V_cap >= nv)
                : (c.pf_n_kv == n_kv && c.pf_K_bytes == nk && c.pf_V_bytes == nv);
            if (c.pf_valid && !c.pf_dirty_K && !c.pf_dirty_V &&
                c.pf_K_host == K->data && c.pf_V_host == V->data &&
                c.pf_K_nb1 == K->nb[1] && c.pf_V_nb1 == V->nb[1] &&
                c.pf_type == K->type && len_ok) {
                slot_idx = k;
                hit_prefetch = true;
                hit_tail = (c.pf_n_kv < n_kv);
                break;
            }
        }
    }

    qsa_bulk_kv_slot & s = st.slots[slot_idx];
    if (hit_prefetch) {
        if (s.pf_dma_inflight) {
            CUDA_CHECK(cudaStreamWaitEvent(main_stream, s.ev_dma_done, 0));
            s.pf_dma_inflight = false;
        }
        if (hit_tail) {
            const size_t tk = nk - s.pf_K_bytes;
            const size_t tv = nv - s.pf_V_bytes;
            if (tk > 0) {
                CUDA_CHECK(cudaMemcpyAsync(s.K_dev + s.pf_K_bytes, (const char *) K->data + s.pf_K_bytes, tk, cudaMemcpyHostToDevice, main_stream));
            }
            if (tv > 0) {
                CUDA_CHECK(cudaMemcpyAsync(s.V_dev + s.pf_V_bytes, (const char *) V->data + s.pf_V_bytes, tv, cudaMemcpyHostToDevice, main_stream));
            }
        }
        s.pf_valid = false;
        qsa_bulk_refresh_active(st);
    } else {
        if (!qsa_bulk_ensure_capacity(st, s, nk, nv)) {
            return false;
        }
        if (s.pf_dma_inflight) {
            CUDA_CHECK(cudaStreamWaitEvent(main_stream, s.ev_dma_done, 0));
            s.pf_dma_inflight = false;
        }
        s.pf_valid = false;
        qsa_bulk_refresh_active(st);
        CUDA_CHECK(cudaMemcpyAsync(s.K_dev, K->data, nk, cudaMemcpyHostToDevice, main_stream));
        CUDA_CHECK(cudaMemcpyAsync(s.V_dev, V->data, nv, cudaMemcpyHostToDevice, main_stream));
    }

    ggml_tensor K2 = *K, V2 = *V, dst2 = *dst;
    K2.data = s.K_dev; K2.view_src = nullptr; K2.buffer = dst->buffer;
    V2.data = s.V_dev; V2.view_src = nullptr; V2.buffer = dst->buffer;
    dst2.src[1] = &K2;
    dst2.src[2] = &V2;

    static const bool fast_v2_on   = getenv("GGML_CUDA_QSA_BULK_FAST_V2") && atoi(getenv("GGML_CUDA_QSA_BULK_FAST_V2")) != 0;
    static const int  fast_v2_vp   = (getenv("GGML_CUDA_QSA_BULK_FAST_V2_VP") && atoi(getenv("GGML_CUDA_QSA_BULK_FAST_V2_VP")) == 4) ? 4 : 2;
    static const bool fast_on      = getenv("GGML_CUDA_QSA_BULK_FAST") && atoi(getenv("GGML_CUDA_QSA_BULK_FAST")) != 0;
    static const int  fast_vp      = (getenv("GGML_CUDA_QSA_BULK_FAST_VP") && atoi(getenv("GGML_CUDA_QSA_BULK_FAST_VP")) == 4) ? 4 : 2;
    static const int64_t fast_mtok = getenv("GGML_CUDA_QSA_BULK_FAST_MIN_TOK") ? atoll(getenv("GGML_CUDA_QSA_BULK_FAST_MIN_TOK")) : 64;
    const bool fast_base_ok =
        Q->ne[3] >= fast_mtok && Q->ne[3] <= 65535 &&
        K->nb[1] == V->nb[1] &&
        n_kv * (int64_t) K->nb[1] < (1LL << 31) &&
        dst2.nb[0] == sizeof(float);
    const bool use_fast_v2 = fast_v2_on && fast_base_ok && (n_list % 128) == 0;
    const bool use_fast    = !use_fast_v2 && fast_on && fast_base_ok && (n_list % 64) == 0;

    bool used_no_split = false;
    static const int  mt_mode = getenv("GGML_CUDA_QSA_MULTITOK") ? atoi(getenv("GGML_CUDA_QSA_MULTITOK")) : 0;
    static const bool mt_log  = getenv("GGML_CUDA_QSA_MULTITOK_LOG") && atoi(getenv("GGML_CUDA_QSA_MULTITOK_LOG")) != 0;
    static bool mt_logged_once = false;
    const bool use_mt = (mt_mode == 2 || mt_mode == 4) && fast_base_ok &&
        n_kv <= (1LL << 28) && ((Q->ne[3] + mt_mode - 1) / mt_mode) <= 65535 &&
        (Q->nb[2] % 16) == 0 && (Q->nb[3] % 16) == 0 && (uintptr_t(Q->data) % 16) == 0 &&
        (dst2.nb[1] % 16) == 0 && (dst2.nb[3] % 16) == 0 && (uintptr_t(dst2.data) % 16) == 0 &&
        (n_list % 128) == 0;
    if (use_mt) {
        const int M = mt_mode;
        const int n_grp = (int) ((Q->ne[3] + M - 1) / M);
        const int32_t max_so = (int32_t) GGML_PAD(n_list, 128);
        const int32_t max_pt = (M == 4) ? (2 * max_so) : 0;
        const int32_t stride = (M == 4) ? (7 * max_so) : (3 * max_so);
        const int32_t n_str  = (M == 4) ? 6 : 3;
        ggml_cuda_pool_alloc<int32_t> u_buf(ctx.pool(), int64_t(n_grp) * stride);
        ggml_cuda_pool_alloc<uint8_t> u_pm (ctx.pool(), (M == 4) ? int64_t(n_grp) * max_pt : 1);
        ggml_cuda_pool_alloc<int32_t> u_cnt(ctx.pool(), int64_t(n_grp) * n_str);
        float scale = 1.0f;
        memcpy(&scale, (const float *) dst2.op_params + 0, sizeof(float));
        const float scale_log2e = scale * QSA_FAST_V2_LOG2E;
        const int32_t gqa_groups = (int32_t) ((Q->ne[2] / K->ne[2]) >> 3);
        const dim3 grid((unsigned) (K->ne[2] * gqa_groups), (unsigned) n_grp, 1);
        if (M == 2) {
            k_qsa_union_m<2, 2048, 4><<<n_grp, 256, 0, main_stream>>>(
                (const int32_t *) rows->data, (const half *) mask->data, (int32_t) Q->ne[3], (int32_t) n_list,
                max_so, 0, max_so, u_buf.ptr, nullptr, u_cnt.ptr, stride);
            if (K->type == GGML_TYPE_Q8_0) {
                k_qsa_bulk_mt_final<0, 2, 128, 0, 2><<<grid, 256, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / 4), int32_t(Q->nb[3] / 4),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    u_buf.ptr, nullptr, u_cnt.ptr, max_so, 0, max_so, stride,
                    (int32_t) Q->ne[3], gqa_groups, (float *) dst2.data,
                    int32_t(dst2.nb[1] / 4), int32_t(dst2.nb[3] / 4), scale_log2e);
            } else {
                k_qsa_bulk_mt_final<1, 2, 128, 1, 2><<<grid, 256, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / 4), int32_t(Q->nb[3] / 4),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    u_buf.ptr, nullptr, u_cnt.ptr, max_so, 0, max_so, stride,
                    (int32_t) Q->ne[3], gqa_groups, (float *) dst2.data,
                    int32_t(dst2.nb[1] / 4), int32_t(dst2.nb[3] / 4), scale_log2e);
            }
        } else {
            k_qsa_union_m<4, 2048, 8><<<n_grp, 256, 0, main_stream>>>(
                (const int32_t *) rows->data, (const half *) mask->data, (int32_t) Q->ne[3], (int32_t) n_list,
                max_so, max_pt, max_so, u_buf.ptr, u_pm.ptr, u_cnt.ptr, stride);
            if (K->type == GGML_TYPE_Q8_0) {
                k_qsa_bulk_mt_final<0, 4, 64, 0, 2><<<grid, 256, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / 4), int32_t(Q->nb[3] / 4),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    u_buf.ptr, u_pm.ptr, u_cnt.ptr, max_so, max_pt, max_so, stride,
                    (int32_t) Q->ne[3], gqa_groups, (float *) dst2.data,
                    int32_t(dst2.nb[1] / 4), int32_t(dst2.nb[3] / 4), scale_log2e);
            } else {
                k_qsa_bulk_mt_final<1, 4, 64, 1, 2><<<grid, 256, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / 4), int32_t(Q->nb[3] / 4),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    u_buf.ptr, u_pm.ptr, u_cnt.ptr, max_so, max_pt, max_so, stride,
                    (int32_t) Q->ne[3], gqa_groups, (float *) dst2.data,
                    int32_t(dst2.nb[1] / 4), int32_t(dst2.nb[3] / 4), scale_log2e);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        if (mt_log && !mt_logged_once) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(main_stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                mt_logged_once = true;
                std::vector<int32_t> hc(size_t(n_grp) * n_str);
                if (cudaMemcpyAsync(hc.data(), u_cnt.ptr, hc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream) == cudaSuccess &&
                    cudaStreamSynchronize(main_stream) == cudaSuccess) {
                    int64_t s0 = 0, s1 = 0, son = 0;
                    for (int g = 0; g < n_grp; ++g) {
                        s0 += hc[g * n_str + 0];
                        if (M == 4) { s1 += hc[g * n_str + 1]; for (int m = 0; m < 4; ++m) { son += hc[g * n_str + 2 + m]; } }
                        else { son += hc[g * n_str + 1] + hc[g * n_str + 2]; }
                    }
                    fprintf(stderr, "QSA_MT_LOG M=%d type=%s n_kv=%lld n_tok=%lld n_grp=%d avg_sh=%.1f avg_pt=%.1f avg_only=%.1f\n",
                        M, ggml_type_name(K->type), (long long) n_kv, (long long) Q->ne[3], n_grp,
                        double(s0) / n_grp, double(s1) / n_grp, double(son) / n_grp);
                }
            }
        }
        used_no_split = true;
    } else if (use_fast_v2) {
        float scale = 1.0f;
        memcpy(&scale, (const float *) dst2.op_params + 0, sizeof(float));
        const float scale_log2e = scale * QSA_FAST_V2_LOG2E;
        const int32_t gqa_groups = (int32_t) ((Q->ne[2] / K->ne[2]) >> 3);
        const dim3 grid((unsigned) (K->ne[2] * gqa_groups), (unsigned) Q->ne[3], 1);
        const dim3 blk(256, 1, 1);
        if (K->type == GGML_TYPE_Q8_0) {
            if (fast_v2_vp == 4) {
                k_qsa_bulk_fast_v2<0, 4, 2><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale_log2e);
            } else {
                k_qsa_bulk_fast_v2<0, 2, 3><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale_log2e);
            }
        } else {
            static const int fast_v2_q4_mode = getenv("GGML_CUDA_QSA_BULK_FAST_V2_Q4_MODE") ? atoi(getenv("GGML_CUDA_QSA_BULK_FAST_V2_Q4_MODE")) : 0;
            const int q4_m = (fast_v2_q4_mode >= 1 && fast_v2_q4_mode <= 8) ? fast_v2_q4_mode : 0;
            const bool t256_ok = ((n_list % 256) == 0);
            const int q4_eff = (q4_m == 2 || q4_m == 3) ? (t256_ok ? q4_m : 1)
                             : (q4_m == 5 || q4_m == 6) ? (t256_ok ? q4_m : 4)
                             : q4_m;
            #define LAUNCH_Q4_OPT(VP, MB, VB, TL, RR, CP, DL) \
                k_qsa_bulk_fast_v2_q4<VP, MB, VB, TL, RR, CP, DL, 1><<<grid, blk, 0, main_stream>>>( \
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)), \
                    (const char *) K2.data, (const char *) V2.data, \
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]), \
                    (const int32_t *) rows->data, (const half *) mask->data, \
                    int32_t(n_list), gqa_groups, \
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)), \
                    scale_log2e)
            switch (q4_eff) {
                case 1: LAUNCH_Q4_OPT(2, 3,  8, 128, 2, 1, 1); break;
                case 2: LAUNCH_Q4_OPT(2, 3,  8, 256, 2, 1, 1); break;
                case 3: LAUNCH_Q4_OPT(2, 4,  8, 256, 1, 1, 1); break;
                case 4: LAUNCH_Q4_OPT(4, 3,  8, 128, 1, 1, 1); break;
                case 5: LAUNCH_Q4_OPT(4, 3,  8, 256, 1, 1, 1); break;
                case 6: LAUNCH_Q4_OPT(4, 2, 16, 256, 2, 1, 1); break;
                case 7: LAUNCH_Q4_OPT(2, 3,  8, 128, 2, 0, 1); break;
                case 8: LAUNCH_Q4_OPT(4, 3,  8, 128, 1, 1, 0); break;
                default:
                    if (fast_v2_vp == 4) {
                        k_qsa_bulk_fast_v2<1, 4, 2><<<grid, blk, 0, main_stream>>>(
                            (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                            (const char *) K2.data, (const char *) V2.data,
                            int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                            (const int32_t *) rows->data, (const half *) mask->data,
                            int32_t(n_list), gqa_groups,
                            (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                            scale_log2e);
                    } else {
                        k_qsa_bulk_fast_v2<1, 2, 3><<<grid, blk, 0, main_stream>>>(
                            (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                            (const char *) K2.data, (const char *) V2.data,
                            int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                            (const int32_t *) rows->data, (const half *) mask->data,
                            int32_t(n_list), gqa_groups,
                            (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                            scale_log2e);
                    }
                    break;
            }
            #undef LAUNCH_Q4_OPT
        }
        CUDA_CHECK(cudaGetLastError());
        used_no_split = true;
    } else if (use_fast) {
        float scale = 1.0f;
        memcpy(&scale, (const float *) dst2.op_params + 0, sizeof(float));
        const int32_t gqa_groups = (int32_t) ((Q->ne[2] / K->ne[2]) >> 3);
        const dim3 grid((unsigned) (K->ne[2] * gqa_groups), (unsigned) Q->ne[3], 1);
        const dim3 blk(256, 1, 1);
        if (K->type == GGML_TYPE_Q8_0) {
            if (fast_vp == 4) {
                k_qsa_bulk_fast<0, 4, 2><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale);
            } else {
                k_qsa_bulk_fast<0, 2, 3><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale);
            }
        } else {
            if (fast_vp == 4) {
                k_qsa_bulk_fast<1, 4, 2><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale);
            } else {
                k_qsa_bulk_fast<1, 2, 4><<<grid, blk, 0, main_stream>>>(
                    (const float *) Q->data, int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
                    (const char *) K2.data, (const char *) V2.data,
                    int32_t(K2.nb[1]), int32_t(K2.nb[2]), int32_t(V2.nb[2]),
                    (const int32_t *) rows->data, (const half *) mask->data,
                    int32_t(n_list), gqa_groups,
                    (float *) dst2.data, int32_t(dst2.nb[1] / sizeof(float)), int32_t(dst2.nb[3] / sizeof(float)),
                    scale);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        used_no_split = true;
    } else {
        const int id  = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[id].cc;
        const int nsm = ggml_cuda_info().devices[id].nsm;
        constexpr int DKQ = 256, DV = 256, ncols1 = 1, ncols2 = 8, warp_size = 32;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (DKQ, DV, ncols1 * ncols2, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(DKQ, DV, ncols1 * ncols2, cc);
        fattn_kernel_t fattn_kernel = (K->type == GGML_TYPE_Q8_0)
            ? (fattn_kernel_t) flash_attn_tile<DKQ, DV, ncols1, ncols2, false, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, false, false>
            : (fattn_kernel_t) flash_attn_tile<DKQ, DV, ncols1, ncols2, false, false, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, true, false, false>;

        const int gqa_ratio    = (int) (Q->ne[2] / K->ne[2]);
        const int ntiles_x     = (int) Q->ne[1]; // == 1
        const int ntiles_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
        const int ntiles_dst   = ntiles_x * ntiles_z_gqa * (int) K->ne[2] * (int) Q->ne[3];
        const dim3 block_dim(warp_size, nwarps, 1);
        int max_blocks_per_sm = 1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y, 0));
        GGML_ASSERT(max_blocks_per_sm > 0);
        used_no_split = no_split && ntiles_dst >= 4 * nsm * max_blocks_per_sm;

        if (used_no_split) {
            // Direct parallel_blocks == 1 launch: saves 192 MiB dst_tmp + combine kernel at ub=2048.
            ggml_cuda_pool_alloc<int> KV_max(ctx.pool());
            const int64_t s31 = mask->nb[1] / sizeof(half2);
            const int64_t s33 = mask->nb[3] / sizeof(half2);
            const dim3 blocks_num_KV_max(ntiles_x, (unsigned) Q->ne[3], 1);
            const dim3 block_dim_KV_max(FATTN_KQ_STRIDE / 2, 1, 1);
            const int iter_k = (int) (n_list / FATTN_KQ_STRIDE);
            KV_max.alloc((size_t) blocks_num_KV_max.x * blocks_num_KV_max.y);
            ggml_cuda_kernel_launch_params lp_max(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, lp_max,
                (const half2 *) mask->data, KV_max.ptr, iter_k, s31, s33);
            CUDA_CHECK(cudaGetLastError());

            float scale = 1.0f;
            memcpy(&scale, (const float *) dst2.op_params + 0, sizeof(float));
            const uint32_t n_head      = (uint32_t) Q->ne[2];
            const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));
            const uint3 ne01           = init_fastdiv_values(Q->ne[1]);
            const dim3 blocks_num(ntiles_x, 1, (unsigned) (ntiles_z_gqa * K->ne[2] * Q->ne[3]));

            ggml_cuda_kernel_launch_params lp(blocks_num, block_dim, 0, main_stream);
            ggml_cuda_kernel_launch(fattn_kernel, lp,
                (const float2 *) Q->data,
                (const char *) K2.data,
                (const char *) V2.data,
                (const half *) mask->data,
                (const float *) nullptr,
                KV_max.ptr,
                (const int *) rows->data,
                (float *) dst2.data,
                (float2 *) nullptr,
                scale, 0.0f, 1.0f, 1.0f, n_head_log2, 0.0f,
                (int32_t) Q->ne[0], ne01, (int32_t) Q->ne[2], (int32_t) Q->ne[3],
                int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
                (int32_t) K2.ne[0], (int32_t) n_list, (int32_t) K2.ne[2], (int32_t) K2.ne[3],
                int32_t(K2.nb[1]), int32_t(K2.nb[2]), int64_t(0),
                int32_t(V2.nb[1]), int32_t(V2.nb[2]), int64_t(0),
                (int32_t) mask->ne[1], (int32_t) mask->ne[2], (int32_t) mask->ne[3],
                int32_t(mask->nb[1] / sizeof(half)), int64_t(mask->nb[2] / sizeof(half)), int64_t(mask->nb[3] / sizeof(half)),
                fattn_bias_indexed{nullptr, nullptr, 0, 0, 0});
            CUDA_CHECK(cudaGetLastError());
        } else {
            launch_fattn<DV, ncols1, ncols2, char, char>(
                ctx, &dst2, fattn_kernel, nwarps, 0, nbatch_fa, false, false, false, false, warp_size);
        }
    }

    if (double_buf) {
        CUDA_CHECK(cudaEventRecord(s.ev_fa_done, main_stream));
        s.fa_recorded = true;
        st.cur_slot = slot_idx ^ 1;
    }
    st.stat_fa_calls++;
    if (hit_prefetch) { st.stat_pf_hits++; }
    if (hit_tail)     { st.stat_pf_tail_hits++; }
    if (log_hit && (!st.first_logged || (ggml_cuda_qsa_bulk_dbuf_fix_enabled() && (st.stat_fa_calls % 10) == 0))) {
        st.first_logged = true;
        fprintf(stderr, "QSA_BULK active: type=%s n_kv=%lld n_list=%lld n_tok=%lld slot=%d hit_pf=%d hit_tail=%d hits=%lld/%lld tail=%lld dbuf=%d fix=%d xub=%d fast_v2=%d no_split=%d bytes=%.1f MiB\n",
            ggml_type_name(K->type), (long long) n_kv, (long long) n_list, (long long) Q->ne[3],
            slot_idx, (int) hit_prefetch, (int) hit_tail,
            (long long) st.stat_pf_hits, (long long) st.stat_fa_calls, (long long) st.stat_pf_tail_hits,
            (int) double_buf, (int) ggml_cuda_qsa_bulk_dbuf_fix_enabled(), (int) xub_on,
            (int) use_fast_v2, (int) used_no_split, (nk + nv) / 1048576.0);
    }
    return true;
}

static void ggml_cuda_flash_attn_ext_vec_host_kv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool   enabled    = !getenv("GGML_CUDA_KV_GATHER") || atoi(getenv("GGML_CUDA_KV_GATHER")) != 0;
    static const size_t max_bytes  = size_t(getenv("GGML_CUDA_KV_GATHER_MIB") ? atoi(getenv("GGML_CUDA_KV_GATHER_MIB")) : 192) << 20;

    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * rows = dst->src[5];

    const int64_t n_kv   = K->ne[1];
    const int64_t n_refs = rows ? ggml_nelements(rows) : 0;
    // a cell is one contiguous piece of all its heads
    const bool layout_ok = rows && n_kv <= int64_t(KV_GATHER_CHUNK)*KV_GATHER_CHUNK && K->ne[3] == 1 && V->ne[3] == 1 && V->ne[1] == n_kv &&
        K->nb[1] == K->nb[2]*K->ne[2] && V->nb[1] == V->nb[2]*V->ne[2] && K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0 &&
        uintptr_t(K->data) % 16 == 0 && uintptr_t(V->data) % 16 == 0 && ggml_is_contiguous(rows) && rows->type == GGML_TYPE_I32;
    if (!enabled || !layout_ok) {
        ggml_cuda_flash_attn_ext_vec(ctx, dst);
        return;
    }

    static const int check = getenv("GGML_CUDA_QSA_CHECK") ? atoi(getenv("GGML_CUDA_QSA_CHECK")) : 0;
    static int checked = 0;
    if (checked < check) { // test only, needs CUDA graphs off: first run, repeat and all-host run must agree exactly
        auto fetch = [&](std::vector<float> & v) {
            v.resize(ggml_nelements(dst));
            CUDA_CHECK(cudaMemcpyAsync(v.data(), dst->data, ggml_nbytes(dst), cudaMemcpyDeviceToHost, ctx.stream())); CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        };
        if (ggml_cuda_flash_attn_ext_qsa_direct(ctx, dst)) {
            std::vector<float> a, b, h, o;
            fetch(a); ggml_cuda_flash_attn_ext_qsa_direct(ctx, dst); fetch(b);
            ggml_cuda_flash_attn_ext_qsa_direct(ctx, dst, true); fetch(h);
            ggml_cuda_flash_attn_ext_rows_tile(ctx, dst); fetch(o);
            size_t nb = 0, nh = 0; double num = 0, den = 0;
            for (size_t i = 0; i < a.size(); ++i) { nb += memcmp(&a[i], &b[i], 4) != 0; nh += memcmp(&a[i], &h[i], 4) != 0; num += (a[i] - o[i])*(double) (a[i] - o[i]); den += o[i]*(double) o[i]; }
            fprintf(stderr, "QSACHECK %d %s tokens %d list %d repeat_diff %zu host_diff %zu relerr %.2e\n", checked++, dst->name, (int) dst->src[0]->ne[3], (int) dst->src[5]->ne[0], nb, nh, sqrt(num/den));
            return;
        }
    }
    if (ggml_cuda_flash_attn_ext_qsa_direct(ctx, dst) || ggml_cuda_flash_attn_ext_rows_bulk_kv(ctx, dst) || ggml_cuda_flash_attn_ext_rows_tile(ctx, dst)) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const int n_chunks  = (n_kv + KV_GATHER_CHUNK - 1) / KV_GATHER_CHUNK;

    ggml_cuda_pool_alloc<int32_t> flags(ctx.pool(), n_kv);
    ggml_cuda_pool_alloc<int32_t> base (ctx.pool(), KV_GATHER_CHUNK + 1);

    const int mark_blocks = std::min<int64_t>(256, (n_refs + 255)/256);
    CUDA_CHECK(cudaMemsetAsync(flags.ptr, 0, n_kv*sizeof(int32_t), stream));
    k_kv_gather_mark <<<mark_blocks, 256, 0, stream>>>((const int32_t *) rows->data, flags.ptr, (int) n_refs);
    k_kv_gather_count<<<n_chunks, KV_GATHER_CHUNK, 0, stream>>>(flags.ptr, base.ptr, (int) n_kv);
    k_kv_gather_base <<<1,        KV_GATHER_CHUNK, 0, stream>>>(base.ptr, n_chunks);
    CUDA_CHECK(cudaGetLastError());

    const size_t row_bytes = K->nb[1] + V->nb[1];
    int64_t n_rows = std::min(n_kv, n_refs);
    if (ggml_cuda_fattn_kv_gather_needs_sync(dst)) {
        int32_t total = 0;
        CUDA_CHECK(cudaMemcpyAsync(&total, base.ptr + KV_GATHER_CHUNK, sizeof(total), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        n_rows = std::max<int64_t>(total, 1);
        if (n_rows*row_bytes > max_bytes) {
            ggml_cuda_flash_attn_ext_vec(ctx, dst); // too many rows for a copy: read them in place
            return;
        }
        n_rows = GGML_PAD(n_rows, 4096); // keeps the pool from collecting many slightly different sizes
    }

    ggml_cuda_pool_alloc<int32_t> list   (ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> rows_c (ctx.pool(), n_refs);
    ggml_cuda_pool_alloc<char>    K_c    (ctx.pool(), n_rows*K->nb[1]);
    ggml_cuda_pool_alloc<char>    V_c    (ctx.pool(), n_rows*V->nb[1]);

    const int copy_blocks = 256;
    k_kv_gather_index<<<n_chunks, KV_GATHER_CHUNK, 0, stream>>>(flags.ptr, base.ptr, list.ptr, (int) n_kv);
    k_kv_gather_copy <<<copy_blocks, 256, 0, stream>>>((const char *) K->data, K_c.ptr, list.ptr, base.ptr + KV_GATHER_CHUNK, int(K->nb[1]/16), K->nb[1]);
    k_kv_gather_copy <<<copy_blocks, 256, 0, stream>>>((const char *) V->data, V_c.ptr, list.ptr, base.ptr + KV_GATHER_CHUNK, int(V->nb[1]/16), V->nb[1]);
    k_kv_gather_remap<<<mark_blocks, 256, 0, stream>>>((const int32_t *) rows->data, flags.ptr, rows_c.ptr, (int) n_refs);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor K2 = *K, V2 = *V, rows2 = *rows, dst2 = *dst;
    K2.data = K_c.ptr;       K2.view_src = nullptr;
    V2.data = V_c.ptr;       V2.view_src = nullptr;
    rows2.data = rows_c.ptr; rows2.view_src = nullptr;
    dst2.src[1] = &K2; dst2.src[2] = &V2; dst2.src[5] = &rows2;
    ggml_cuda_flash_attn_ext_vec(ctx, &dst2);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    // a short cache in host memory is read in full: copy it once instead of reading it per head and token over PCIe
    if (dst->src[5] == nullptr && dst->src[1]->ne[1] <= 32768 && dst->src[1]->ne[3] == 1 && dst->src[2]->ne[3] == 1 && ggml_cuda_fattn_kv_on_host(dst)) {
        ggml_tensor K2 = *dst->src[1], V2 = *dst->src[2], dst2 = *dst;
        const size_t nk = K2.nb[1]*K2.ne[1], nv = V2.nb[1]*V2.ne[1];
        if (K2.nb[1] == K2.nb[2]*K2.ne[2] && V2.nb[1] == V2.nb[2]*V2.ne[2]) {
            ggml_cuda_pool_alloc<char> K_c(ctx.pool(), nk), V_c(ctx.pool(), nv);
            CUDA_CHECK(cudaMemcpyAsync(K_c.ptr, K2.data, nk, cudaMemcpyHostToDevice, ctx.stream()));
            CUDA_CHECK(cudaMemcpyAsync(V_c.ptr, V2.data, nv, cudaMemcpyHostToDevice, ctx.stream()));
            K2.data = K_c.ptr; K2.view_src = nullptr; K2.buffer = dst->buffer;
            V2.data = V_c.ptr; V2.view_src = nullptr; V2.buffer = dst->buffer;
            dst2.src[1] = &K2; dst2.src[2] = &V2;
            ggml_cuda_flash_attn_ext(ctx, &dst2);
            return;
        }
    }
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            if (dst->src[5] != nullptr && ggml_cuda_fattn_kv_on_host(dst)) {
                ggml_cuda_flash_attn_ext_vec_host_kv(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_vec(ctx, dst);
            }
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
