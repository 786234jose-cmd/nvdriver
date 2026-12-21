#pragma once
#include "common.cuh"
#include <vector>

// Prompt-sized MUL_MAT_ID for pre-Turing NVIDIA GPUs: all experts in one launch, quantized weights decoded in the kernel.
bool ggml_cuda_moe_gemm_supported(const ggml_tensor * dst, int cc);
// ids_host: expert of [token*n_expert_used + slot]
void ggml_cuda_moe_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const std::vector<int32_t> & ids_host);

// Opt-in zero-sync prefill MoE path (GGML_CUDA_MOE_GEMM_FAST=1, default 0).
bool ggml_cuda_moe_gemm_fast_enabled();
bool ggml_cuda_moe_gemm_fast_allow_graphs();
bool ggml_cuda_moe_gemm_fast_supported(const ggml_tensor * dst, int cc);
void ggml_cuda_moe_gemm_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// Optional fused gate + up + SwiGLU path (GGML_CUDA_MOE_GEMM_FAST=1 GGML_CUDA_MOE_FAST_GLU=1).
bool ggml_cuda_moe_gemm_fast_glu_supported(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);
void ggml_cuda_moe_gemm_fast_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
