#include "mx_xs.cuh"
#include "mx_xs_kernels.cuh"

#include <cstdlib>
#include <cstdint>

bool ggml_cuda_mx_shared_experts(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const int mode    = getenv("GGML_CUDA_MX_SHARED")     ? atoi(getenv("GGML_CUDA_MX_SHARED"))     : 0;
    static const int min_tok = getenv("GGML_CUDA_MX_SHARED_MIN") ? atoi(getenv("GGML_CUDA_MX_SHARED_MIN")) : 3;
    static const int bps     = getenv("GGML_CUDA_MX_SHARED_BPS") ? atoi(getenv("GGML_CUDA_MX_SHARED_BPS")) : 2;
    if (mode == 0 || ids == nullptr) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    const int64_t K      = src0->ne[0];
    const int64_t M      = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t T      = ids->ne[1];
    if (T < min_tok || T > 8 || n_used <= 0 || n_used * T > 64) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || src1->ne[2] != T ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (((uintptr_t) src1->data & 15) != 0 || (src1->nb[2] & 15) != 0) {
        return false;
    }

    const int nsm    = ggml_cuda_info().devices[dev].nsm;
    const int blocks = nsm * (bps > 0 ? bps : 2);
    const int64_t ids_s1 = ids->nb[1] / sizeof(int32_t);
    const int64_t sty    = src1->nb[2] / sizeof(float);
    const int64_t scd    = dst->nb[1]  / sizeof(float);
    const int64_t std_   = dst->nb[2]  / sizeof(float);
    cudaStream_t stream  = ctx.stream();

    // IQ4_XS gate/up: K=2048, M%2==0, broadcast src1->ne[1]==1
    if ((mode & 1) && src0->type == GGML_TYPE_IQ4_XS && K == 2048 && (M % 2) == 0 && src1->ne[1] == 1) {
        if (src0->nb[1] != 8 * sizeof(block_iq4_xs) ||
            ((uintptr_t) src0->data & 7) != 0 || (src0->nb[2] & 7) != 0) {
            return false;
        }
        const int base = (int) (M / 2);
        if (mode & 4) {
            mx_xs::launch_gate_up<8, 2, false, true>(
                blocks, (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                sty, scd, std_, (int) n_used, (int) T, ids_s1, base, stream);
        } else {
            mx_xs::launch_gate_up<8, 2, false, false>(
                blocks, (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                sty, scd, std_, (int) n_used, (int) T, ids_s1, base, stream);
        }
        return true;
    }

    // Q4_K down: K=512, M%64==0, per-slot src1->ne[1]==n_used
    if ((mode & 2) && src0->type == GGML_TYPE_Q4_K && K == 512 && (M % 64) == 0 && src1->ne[1] == n_used) {
        if (src0->nb[1] != 2 * sizeof(block_q4_K) ||
            (src1->nb[1] & 15) != 0 ||
            ((uintptr_t) src0->data & 15) != 0 || (src0->nb[2] & 15) != 0) {
            return false;
        }
        const int64_t scy = src1->nb[1] / sizeof(float);
        const int base    = (int) (M / 64);
        if (mode & 8) {
            mx_xs::k_down<4, false, false><<<dim3(blocks), 256, 0, stream>>>(
                (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                scy, sty, scd, std_, (int) n_used, (int) T, ids_s1, base);
        } else {
            mx_xs::k_down<4, false, true><<<dim3(blocks), 256, 0, stream>>>(
                (const char *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) M, (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                scy, sty, scd, std_, (int) n_used, (int) T, ids_s1, base);
        }
        return true;
    }

    return false;
#endif
}
