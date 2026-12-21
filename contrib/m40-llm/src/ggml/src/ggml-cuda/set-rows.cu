#include "set-rows.cuh"
#include "cpy-utils.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float> && std::is_same_v<block_type, block_q8_0>) {
        // same values as quantize_f32_q8_0_block, but the block leaves in 16-bit words: the cache may be host memory
        float x[QK8_0];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < QK8_0; ++j) {
            x[j] = src_block[j];
            amax = fmaxf(amax, fabsf(x[j]));
        }
        const float d  = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;
        uint16_t * out = (uint16_t *) dst_block;
        dst_block->d = d;
#pragma unroll
        for (int j = 0; j < QK8_0; j += 2) {
            const int8_t q0 = roundf(x[j]*id), q1 = roundf(x[j + 1]*id);
            out[1 + j/2] = (uint16_t) ((uint8_t) q0 | ((uint16_t) (uint8_t) q1 << 8));
        }
    } else if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Wave 6: warp-coalesced F32->Q8_0 SET_ROWS (GGML_CUDA_SET_ROWS_VEC, default 0).
// Preserves exact k_set_rows_quant values (same d, id, roundf), replacing 17x u16 PCIe stores per block
// with contiguous uint4 (NB=16 -> 544 B) or uint2 (NB=4 -> 136 B) warp stores.
static int ggml_cuda_set_rows_vec_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_SET_ROWS_VEC");
        return s ? atoi(s) : 0;
    }();
    return m;
}

// [TAG_PF250_QSA_DUAL_WRITE] Optional dual-write mirror into prefetched QSA_BULK device slot (mode 2).
bool ggml_cuda_qsa_bulk_consume_mirror(int device, const ggml_tensor * node, char ** dev_ptr_out, int64_t * n_kv_out); // fattn.cu

template <typename idx_t, int NB, int ROWS_PER_CTA, bool USE_U4>
static __global__ void k_set_rows_q8_0_vec(
        const float * __restrict__ src0,
        const idx_t * __restrict__ src1,
        char        * __restrict__ dst,
        const int64_t n_rows,
        const int64_t ne01, const int64_t ne02,
        const int64_t s01,  const int64_t s02,  const int64_t s03,
        const int64_t s10,  const int64_t s11,  const int64_t s12,
        const int64_t s1,   const int64_t s2,   const int64_t s3,
        const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd,
        char * __restrict__ dev_mirror = nullptr, const int64_t mirror_n_kv = 0) {
    constexpr int ROW_U16 = NB * 17; // NB=16 -> 272 u16 (544 B), NB=4 -> 68 u16 (136 B)
    constexpr int ROW_BYTES = NB * 34;
    __shared__ __align__(16) uint16_t smem[ROWS_PER_CTA][ROW_U16];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_idx = (int64_t) blockIdx.x * ROWS_PER_CTA + warp;
    if (row_idx >= n_rows) {
        return;
    }

    uint32_t tmp = (uint32_t) row_idx;
    uint2 dm = fast_div_modulo(tmp, ne01_fd);
    const int64_t i01 = dm.y; tmp = dm.x;
    dm = fast_div_modulo(tmp, ne02_fd);
    const int64_t i02 = dm.y;
    const int64_t i03 = dm.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10 * s10 + i11 * s11 + i12 * s12);

    const float * src0_row = src0 + i01 * s01 + i02 * s02 + i03 * s03;
    char * dst_row_ptr = dst + dst_row * s1 + i02 * s2 + i03 * s3;

    // 2 lanes per 32-element block_q8_0 (16 floats/lane); for NB=4 only lanes 0..7 are active.
    if (lane < NB * 2) {
        const int b = lane >> 1;
        const int half_id = lane & 1;
        const float * sp = src0_row + b * 32 + half_id * 16;
        float x[16];
        float amax = 0.0f;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 v = ((const float4 *) sp)[f];
            x[4 * f + 0] = v.x; amax = fmaxf(amax, fabsf(v.x));
            x[4 * f + 1] = v.y; amax = fmaxf(amax, fabsf(v.y));
            x[4 * f + 2] = v.z; amax = fmaxf(amax, fabsf(v.z));
            x[4 * f + 3] = v.w; amax = fmaxf(amax, fabsf(v.w));
        }
        amax = fmaxf(amax, __shfl_xor_sync((NB == 16) ? 0xffffffffu : 0x000000ffu, amax, 1));
        const float d  = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        if (half_id == 0) {
            const half dh = d;
            smem[warp][b * 17] = __half_as_ushort(dh);
        }
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const int8_t q0 = roundf(x[j] * id);
            const int8_t q1 = roundf(x[j + 1] * id);
            smem[warp][b * 17 + 1 + half_id * 8 + (j >> 1)] =
                (uint16_t) ((uint8_t) q0 | ((uint16_t) (uint8_t) q1 << 8));
        }
    }
    __syncwarp();

    if constexpr (USE_U4) {
        constexpr int N4 = ROW_BYTES / 16; // 34 for NB=16
        const uint4 * s4 = (const uint4 *) smem[warp];
        uint4 * d4 = (uint4 *) dst_row_ptr;
        if (dev_mirror && dst_row >= 0 && dst_row < mirror_n_kv) {
            uint4 * m4 = (uint4 *) (dev_mirror + dst_row * s1);
            for (int i = lane; i < N4; i += 32) {
                const uint4 v = s4[i];
                d4[i] = v;
                m4[i] = v;
            }
        } else {
            for (int i = lane; i < N4; i += 32) {
                d4[i] = s4[i];
            }
        }
    } else {
        constexpr int N2 = ROW_BYTES / 8; // 17 for NB=4, 68 for NB=16
        const uint2 * s2 = (const uint2 *) smem[warp];
        uint2 * d2 = (uint2 *) dst_row_ptr;
        for (int i = lane; i < N2; i += 32) {
            d2[i] = s2[i];
        }
    }
    GGML_UNUSED(ne01);
    GGML_UNUSED(ne02);
}

// PF_SET_ROWS_STAGE_OPT_V1: Opt-in staged hostkv SET_ROWS (GGML_CUDA_SET_ROWS_STAGE=1, default 0).
// Complements existing Wave 6 k_set_rows_q8_0_vec (ne00==512|128) with:
//   (a) k_set_rows_q8_0_stage for arbitrary ne00 % 32 == 0,
//   (b) k_set_rows_q4_0_vec for Q4_0 ne00==128|512 (exact tie-preserving vmax, uint2/uint4 PCIe stores).
static int ggml_cuda_set_rows_stage_mode() {
    static const int m = [] {
        const char * s = getenv("GGML_CUDA_SET_ROWS_STAGE");
        return s ? atoi(s) : 0;
    }();
    return m;
}

template <typename idx_t>
static __global__ void k_set_rows_q8_0_stage(
        const float * __restrict__ src0,
        const idx_t * __restrict__ src1,
        block_q8_0  * __restrict__ dst,
        const int64_t n_rows,
        const int64_t n_blocks,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1,  const int64_t s2,  const int64_t s3,
        const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int CHUNK_BLOCKS    = 32;
    __shared__ __align__(16) uint8_t sbuf[WARPS_PER_BLOCK][CHUNK_BLOCKS * (int) sizeof(block_q8_0)];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_idx = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row_idx >= n_rows) {
        return;
    }

    uint32_t tmp = (uint32_t) row_idx;
    uint2 dm = fast_div_modulo(tmp, ne01_fd);
    const int64_t i01 = dm.y; tmp = dm.x;
    dm = fast_div_modulo(tmp, ne02_fd);
    const int64_t i02 = dm.y;
    const int64_t i03 = dm.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10 * s10 + i11 * s11 + i12 * s12);

    const float * src0_row = src0 + i01 * s01 + i02 * s02 + i03 * s03;
    block_q8_0 * dst_row_ptr = dst + (dst_row * s1 + i02 * s2 + i03 * s3) / (int64_t) sizeof(block_q8_0);
    uint8_t * s_row = sbuf[warp];

    for (int64_t b0 = 0; b0 < n_blocks; b0 += CHUNK_BLOCKS) {
        const int nb = (int) ((n_blocks - b0) < CHUNK_BLOCKS ? (n_blocks - b0) : CHUNK_BLOCKS);
        for (int bi = 0; bi < nb; ++bi) {
            const float xv = src0_row[(b0 + bi) * QK8_0 + lane];
            float amax = fabsf(xv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
            }
            const float d  = amax / ((1 << 7) - 1);
            const float id = d ? 1.0f / d : 0.0f;
            const int8_t q = (int8_t) roundf(xv * id);
            if (lane == 0) {
                ((half *) (s_row + bi * (int) sizeof(block_q8_0)))[0] = __float2half(d);
            }
            s_row[bi * (int) sizeof(block_q8_0) + (int) sizeof(half) + lane] = (uint8_t) q;
        }
        __syncwarp();

        uint8_t * out_ptr = (uint8_t *) (dst_row_ptr + b0);
        const int chunk_bytes = nb * (int) sizeof(block_q8_0);
        const uintptr_t align = (uintptr_t) out_ptr | (uintptr_t) chunk_bytes;
        if ((align & 15u) == 0) {
            const int n = chunk_bytes >> 4;
            for (int u = lane; u < n; u += 32) {
                ((uint4 *) out_ptr)[u] = ((const uint4 *) s_row)[u];
            }
        } else if ((align & 7u) == 0) {
            const int n = chunk_bytes >> 3;
            for (int u = lane; u < n; u += 32) {
                ((uint2 *) out_ptr)[u] = ((const uint2 *) s_row)[u];
            }
        } else if ((align & 3u) == 0) {
            const int n = chunk_bytes >> 2;
            for (int u = lane; u < n; u += 32) {
                ((uint32_t *) out_ptr)[u] = ((const uint32_t *) s_row)[u];
            }
        } else {
            const int n = chunk_bytes >> 1;
            for (int u = lane; u < n; u += 32) {
                ((uint16_t *) out_ptr)[u] = ((const uint16_t *) s_row)[u];
            }
        }
        __syncwarp();
    }
}

// Warp-coalesced F32->Q4_0 SET_ROWS for NB=4 (ne00=128, 72 B/row -> uint2) or NB=16 (ne00=512, 288 B/row -> uint4).
// Preserves exact quantize_f32_q4_0_block tie-breaking (strict `<` favors lower index).
template <typename idx_t, int NB, int ROWS_PER_CTA, bool USE_U4>
static __global__ void k_set_rows_q4_0_vec(
        const float * __restrict__ src0,
        const idx_t * __restrict__ src1,
        char        * __restrict__ dst,
        const int64_t n_rows,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1,  const int64_t s2,  const int64_t s3,
        const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd,
        char * __restrict__ dev_mirror = nullptr, const int64_t mirror_n_kv = 0) {
    constexpr int ROW_BYTES = NB * 18; // NB=4 -> 72 B, NB=16 -> 288 B
    __shared__ __align__(16) uint8_t smem[ROWS_PER_CTA][ROW_BYTES];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_idx = (int64_t) blockIdx.x * ROWS_PER_CTA + warp;
    if (row_idx >= n_rows) {
        return;
    }

    uint32_t tmp = (uint32_t) row_idx;
    uint2 dm = fast_div_modulo(tmp, ne01_fd);
    const int64_t i01 = dm.y; tmp = dm.x;
    dm = fast_div_modulo(tmp, ne02_fd);
    const int64_t i02 = dm.y;
    const int64_t i03 = dm.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10 * s10 + i11 * s11 + i12 * s12);

    const float * src0_row = src0 + i01 * s01 + i02 * s02 + i03 * s03;
    char * dst_row_ptr = dst + dst_row * s1 + i02 * s2 + i03 * s3;

    // 2 lanes per 32-element block_q4_0: half_id=0 holds [0..15], half_id=1 holds [16..31].
    if (lane < NB * 2) {
        const int b       = lane >> 1;
        const int half_id = lane & 1;
        const float * sp  = src0_row + b * 32 + half_id * 16;
        float x[16];
        float amax = 0.0f;
        float vmax = 0.0f;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 v = reinterpret_cast<const float4 *>(sp)[f];
            x[4 * f + 0] = v.x; if (amax < fabsf(v.x)) { amax = fabsf(v.x); vmax = v.x; }
            x[4 * f + 1] = v.y; if (amax < fabsf(v.y)) { amax = fabsf(v.y); vmax = v.y; }
            x[4 * f + 2] = v.z; if (amax < fabsf(v.z)) { amax = fabsf(v.z); vmax = v.z; }
            x[4 * f + 3] = v.w; if (amax < fabsf(v.w)) { amax = fabsf(v.w); vmax = v.w; }
        }
        const unsigned mask = (NB == 16) ? 0xffffffffu : 0x000000ffu;
        const float o_amax = __shfl_xor_sync(mask, amax, 1);
        const float o_vmax = __shfl_xor_sync(mask, vmax, 1);
        const float best_vmax = (amax > o_amax) ? vmax : ((o_amax > amax) ? o_vmax : (half_id == 0 ? vmax : o_vmax));
        const float d  = best_vmax / -8;
        const float id = d ? 1.0f / d : 0.0f;
        if (half_id == 0) {
            const half dh = d;
            const uint16_t bits = __half_as_ushort(dh);
            smem[warp][b * 18 + 0] = (uint8_t) (bits & 0xffu);
            smem[warp][b * 18 + 1] = (uint8_t) (bits >> 8);
        }
        // Pack xi0 (low nibble from half_id==0) and xi1 (high nibble from half_id==1).
        uint8_t qi[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            qi[j] = (uint8_t) min(15, (int8_t) (x[j] * id + 8.5f));
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t oq = (uint8_t) __shfl_xor_sync(mask, (int) qi[j], 1);
            if (half_id == 0) {
                smem[warp][b * 18 + 2 + j] = (uint8_t) (qi[j] | (oq << 4));
            }
        }
    }
    __syncwarp();

    if constexpr (USE_U4) {
        constexpr int N4 = ROW_BYTES / 16; // 18 for NB=16
        const uint4 * s4 = reinterpret_cast<const uint4 *>(smem[warp]);
        uint4 * d4 = reinterpret_cast<uint4 *>(dst_row_ptr);
        if (dev_mirror && dst_row >= 0 && dst_row < mirror_n_kv) {
            uint4 * m4 = reinterpret_cast<uint4 *>(dev_mirror + dst_row * s1);
            for (int i = lane; i < N4; i += 32) {
                const uint4 v = s4[i];
                d4[i] = v;
                m4[i] = v;
            }
        } else {
            for (int i = lane; i < N4; i += 32) {
                d4[i] = s4[i];
            }
        }
    } else {
        constexpr int N2 = ROW_BYTES / 8; // 9 for NB=4
        const uint2 * s2 = reinterpret_cast<const uint2 *>(smem[warp]);
        uint2 * d2 = reinterpret_cast<uint2 *>(dst_row_ptr);
        for (int i = lane; i < N2; i += 32) {
            d2[i] = s2[i];
        }
    }
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        if constexpr (std::is_same_v<src_t, float>) {
            const int64_t n_rows = ne01 * ne02 * ne03;
            const bool q4_ok = ggml_cuda_set_rows_stage_mode() && n_rows > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0 &&
                (ne00 == 128 || ne00 == 512) &&
                (uintptr_t(src0_d) % 16 == 0) && (nb01 % 16 == 0) && (nb02 % 16 == 0) && (nb03 % 16 == 0);
            if (q4_ok) {
                const bool u4_ok = ((uintptr_t(dst->data) | nb1 | nb2 | nb3) % 16 == 0);
                const bool u2_ok = ((uintptr_t(dst->data) | nb1 | nb2 | nb3) % 8 == 0);
                if (u4_ok || u2_ok) {
                    const int64_t s01 = nb01 / sizeof(float), s02 = nb02 / sizeof(float), s03 = nb03 / sizeof(float);
                    const int64_t s10 = nb10 / sizeof(idx_t), s11 = nb11 / sizeof(idx_t), s12 = nb12 / sizeof(idx_t);
                    const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
                    const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
                    const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
                    const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);
                    constexpr int ROWS_PER_CTA = 4;
                    const dim3 grid((unsigned) ((n_rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA));
                    const dim3 blk(32 * ROWS_PER_CTA);
                    if (ne00 == 512 && u4_ok) {
                        char * dev_mirror = nullptr; int64_t mirror_n_kv = 0;
                        (void) ggml_cuda_qsa_bulk_consume_mirror(ctx.device, dst, &dev_mirror, &mirror_n_kv);
                        k_set_rows_q4_0_vec<idx_t, 16, ROWS_PER_CTA, true><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, s01, s02, s03, s10, s11, s12,
                            (int64_t) nb1, (int64_t) nb2, (int64_t) nb3, ne01_fd, ne02_fd, ne11_fd, ne12_fd,
                            dev_mirror, mirror_n_kv);
                    } else if (ne00 == 512) {
                        k_set_rows_q4_0_vec<idx_t, 16, ROWS_PER_CTA, false><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, s01, s02, s03, s10, s11, s12,
                            (int64_t) nb1, (int64_t) nb2, (int64_t) nb3, ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                    } else {
                        k_set_rows_q4_0_vec<idx_t, 4, ROWS_PER_CTA, false><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, s01, s02, s03, s10, s11, s12,
                            (int64_t) nb1, (int64_t) nb2, (int64_t) nb3, ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                    }
                    return;
                }
            }
        }
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        if constexpr (std::is_same_v<src_t, float>) {
            const int64_t n_rows = ne01 * ne02 * ne03;
            const bool vec_on = ggml_cuda_set_rows_vec_mode() || ggml_cuda_set_rows_stage_mode();
            const bool vec_ok = vec_on && n_rows > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0 &&
                (ne00 == 512 || ne00 == 128) &&
                (uintptr_t(src0_d) % 16 == 0) && (nb01 % 16 == 0) && (nb02 % 16 == 0) && (nb03 % 16 == 0);
            if (vec_ok) {
                const bool u4_ok = ((uintptr_t(dst->data) | nb1 | nb2 | nb3) % 16 == 0);
                const bool u2_ok = ((uintptr_t(dst->data) | nb1 | nb2 | nb3) % 8 == 0);
                if (u4_ok || u2_ok) {
                    const int64_t s01 = nb01 / sizeof(float), s02 = nb02 / sizeof(float), s03 = nb03 / sizeof(float);
                    const int64_t s10 = nb10 / sizeof(idx_t), s11 = nb11 / sizeof(idx_t), s12 = nb12 / sizeof(idx_t);
                    const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
                    const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
                    const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
                    const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);
                    constexpr int ROWS_PER_CTA = 4;
                    const dim3 grid((unsigned) ((n_rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA));
                    const dim3 blk(32 * ROWS_PER_CTA);
                    if (ne00 == 512 && u4_ok) {
                        char * dev_mirror = nullptr; int64_t mirror_n_kv = 0;
                        (void) ggml_cuda_qsa_bulk_consume_mirror(ctx.device, dst, &dev_mirror, &mirror_n_kv);
                        k_set_rows_q8_0_vec<idx_t, 16, ROWS_PER_CTA, true><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, ne01, ne02,
                            s01, s02, s03, s10, s11, s12, (int64_t) nb1, (int64_t) nb2, (int64_t) nb3,
                            ne01_fd, ne02_fd, ne11_fd, ne12_fd, dev_mirror, mirror_n_kv);
                    } else if (ne00 == 512) {
                        k_set_rows_q8_0_vec<idx_t, 16, ROWS_PER_CTA, false><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, ne01, ne02,
                            s01, s02, s03, s10, s11, s12, (int64_t) nb1, (int64_t) nb2, (int64_t) nb3,
                            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                    } else {
                        k_set_rows_q8_0_vec<idx_t, 4, ROWS_PER_CTA, false><<<grid, blk, 0, stream>>>(
                            src0_d, src1_d, (char *) dst->data, n_rows, ne01, ne02,
                            s01, s02, s03, s10, s11, s12, (int64_t) nb1, (int64_t) nb2, (int64_t) nb3,
                            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                    }
                    return;
                }
            }
            if (ggml_cuda_set_rows_stage_mode() && n_rows > 0 && ne00 > 0 && (ne00 % QK8_0) == 0 &&
                ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0 && src0->nb[0] == sizeof(float) &&
                (nb01 % sizeof(float)) == 0 && (nb02 % sizeof(float)) == 0 && (nb03 % sizeof(float)) == 0 &&
                (nb1 % sizeof(block_q8_0)) == 0 && (nb2 % sizeof(block_q8_0)) == 0 && (nb3 % sizeof(block_q8_0)) == 0) {
                constexpr int WARPS_PER_BLOCK = 4;
                const int64_t n_blocks = ne00 / QK8_0;
                const int num_blocks   = (int) ((n_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
                const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
                const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
                const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
                const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);
                k_set_rows_q8_0_stage<idx_t><<<num_blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    src0_d, src1_d, (block_q8_0 *) dst->data, n_rows, n_blocks,
                    nb01 / sizeof(float), nb02 / sizeof(float), nb03 / sizeof(float),
                    nb10 / sizeof(idx_t), nb11 / sizeof(idx_t), nb12 / sizeof(idx_t),
                    nb1, nb2, nb3, ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                return;
            }
        }
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
