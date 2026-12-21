#pragma once
#include "common.cuh"
// Small-batch MUL_MAT (1-4 columns) on re-laid-out copies of int8-like weights for pre-Turing NVIDIA GPUs.
// The values are unchanged; 32 lanes read 32 consecutive 16-byte words and a lane owns whole rows, so there is no
// cross-lane reduction, no activation quantization and no scattered read. Returns false if it does not apply.
bool ggml_cuda_rp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// True iff ggml_cuda_rp_mul_mat is guaranteed to intercept this Q8_0 [4096,2048] MUL_MAT
// (mode bit 32, already permuted in place as kind 1, all shape/dtype/align/usage guards hold).
bool ggml_cuda_rp_will_handle_q8_4k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
// True iff this weight buffer has been permuted in place by the rp route (mode bit 32 Q8_0 ssm_out,
// mode bit 64/128 Q6_K output families, and GGML_CUDA_Q5_RP Q5_K families).
bool ggml_cuda_rp_is_permuted(const void * data);
// True iff this weight buffer was permuted in place with the specified layout kind:
//   1 = Q8_0 (4096x2048), 2 = Q6_K (2048xM), 3 = Q5_K (2048xM).
bool ggml_cuda_rp_is_permuted_kind(const void * data, int kind);
enum ggml_cuda_rp_kind_t {
    GGML_CUDA_RP_KIND_NONE       = 0,
    GGML_CUDA_RP_KIND_Q8_0_R2    = 1,
    GGML_CUDA_RP_KIND_Q6_K_R2    = 2,
    GGML_CUDA_RP_KIND_Q5_K_R2    = 3,
    GGML_CUDA_RP_KIND_Q8_0_HC_LO = 4,
};
int ggml_cuda_rp_kind(const void * data);
void ggml_cuda_dequantize_q8_0_hc_lo_to_fp32(const void * vx, float * y, const int64_t kr, const int64_t n, cudaStream_t stream);
bool ggml_cuda_hc_lo_rp_mul_mat_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scaled, ggml_tensor * silu);
bool ggml_cuda_hc_up_q6_mul_mat_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, bool write_gate);
// Design A': eager one-shot permute of in-place-target weights found in cgraph; MUST be called at
// graph-eval entry (pre-capture) so no stock-reader graph can replay against permuted bytes.
// Walks Q8_0 4096x2048 (mode bit 32), Q6_K output 2048xM (mode bit 64/128), and Q5_K 2048xM (GGML_CUDA_Q5_RP).
void ggml_cuda_rp_permute_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);
bool ggml_cuda_beta_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_router_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_bf16_rp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
