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
void ggml_cuda_kv_cache_written(const void * data, const int32_t * idx, const int64_t n, const int step, cudaStream_t stream, const bool now) {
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
    constexpr int CH2 = 96, NW2 = 4;
    const int chunks2 = (n_list + CH2 - 1)/CH2, n_part = shared ? chunks2*(NW2/2) : 2*chunks;
    const int32_t * refs = (const int32_t *) rows->data;
    ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) n_t*2*n_part*8*256);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_t*2*n_part*8);
    ggml_cuda_pool_alloc<int32_t> miss(ctx.pool(), 1 + KV_CACHE_SLOTS);
    CUDA_CHECK(cudaMemsetAsync(miss.ptr, 0, sizeof(int32_t), stream));
    static const bool flush = getenv("GGML_CUDA_QSA_FLUSH") != nullptr; // test only: never reuse a cached row
    if (flush) { CUDA_CHECK(cudaMemsetAsync(cache->tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream)); }
    ggml_cuda_pool_alloc<int32_t> saved(ctx.pool(), KV_CACHE_SLOTS);
    if (host_only) {
        CUDA_CHECK(cudaMemcpyAsync(saved.ptr, cache->tag, KV_CACHE_SLOTS*sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(cache->tag, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
    } else {
        CUDA_CHECK(cudaMemsetAsync(cache->claim, 0xFF, KV_CACHE_SLOTS*sizeof(int32_t), stream));
        k_qsa_claim<<<(n_refs + 255)/256, 256, 0, stream>>>(refs, n_refs, cache->tag, cache->claim, miss.ptr, 0);
        k_qsa_claim<<<(n_refs + 255)/256, 256, 0, stream>>>(refs, n_refs, cache->tag, cache->claim, miss.ptr, 1);
        k_qsa_fill <<<192, 256, 0, stream>>>((const char *) K->data, (const char *) V->data, miss.ptr, cache->tag, cache->rows);
    }
    if (shared) {
        k_qsa_attn2<CH2, NW2><<<dim3(chunks2, 2, n_t), NW2*32, 0, stream>>>((const float *) Q->data, Q->nb[2]/sizeof(float), Q->nb[3]/sizeof(float), (const char *) K->data, (const char *) V->data,
        refs, (const half *) mask->data, (int) n_list, cache->tag, cache->rows, part.ptr, meta.ptr, params[0]);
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
    if (ggml_cuda_flash_attn_ext_qsa_direct(ctx, dst) || ggml_cuda_flash_attn_ext_rows_tile(ctx, dst)) {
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
