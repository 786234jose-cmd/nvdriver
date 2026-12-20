#include "mx_q8reg.cuh"
#include "mx_rp.cuh"
#include "mx_q8reg_kernel.cuh"

int ggml_cuda_q8reg_mode() {
    static const int mode = getenv("GGML_CUDA_Q8REG") ? atoi(getenv("GGML_CUDA_Q8REG")) : 7;
    return mode;
}

static bool q8reg_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int mode = ggml_cuda_q8reg_mode();
    const int cc   = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!mode || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_TURING || src0->type != GGML_TYPE_Q8_0 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1];
    if (!((mode & 1) && K == 4096 && M == 2048) && !((mode & 2) && K == 8192 && M == 260)) {
        return false;
    }
    return src0->ne[2] == 1 && src0->ne[3] == 1 && src0->nb[0] == sizeof(block_q8_0) && (int64_t) src0->nb[1] == K/32*34 &&
        uintptr_t(src0->data) % 8 == 0 && !ggml_cuda_rp_is_permuted(src0->data) &&
        src1->ne[0] == K && src1->ne[1] >= 1 && src1->ne[1] <= q8reg::max_cols(K) && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && uintptr_t(src1->data) % 16 == 0 &&
        dst->ne[0] == M && dst->ne[1] == src1->ne[1] && dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0;
}

bool ggml_cuda_q8reg_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!q8reg_applies(src0, src1, dst)) {
        return false;
    }
    const auto run = src0->ne[0] == 4096 ? q8reg::run<4096, false> : q8reg::run<8192, false>;
    run(ctx.stream(), (const char *) src0->data, (const float *) src1->data, src1->nb[1]/sizeof(float),
        (float *) dst->data, dst->nb[1]/sizeof(float), nullptr, 0, 0, 1.0f, src0->ne[1], src1->ne[1]);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_q8reg_mul_mat_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scaled, ggml_tensor * silu) {
    const ggml_tensor * src0 = mm->src[0], * src1 = mm->src[1];
    if (!(ggml_cuda_q8reg_mode() & 4) || src0->ne[0] != 8192 || !q8reg_applies(src0, src1, mm)) {
        return false;
    }
    q8reg::run<8192, true>(ctx.stream(), (const char *) src0->data, (const float *) src1->data, src1->nb[1]/sizeof(float),
        (float *) scaled->data, scaled->nb[1]/sizeof(float), (float *) silu->data, silu->nb[1]/sizeof(float), silu->ne[0],
        ggml_get_op_params_f32(scaled, 0), src0->ne[1], src1->ne[1]);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
