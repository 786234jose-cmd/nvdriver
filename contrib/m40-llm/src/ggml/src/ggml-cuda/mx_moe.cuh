#pragma once
#include "common.cuh"
#include <vector>

// Prompt-sized MUL_MAT_ID for pre-Turing NVIDIA GPUs: all experts in one launch, quantized weights decoded in the kernel.
bool ggml_cuda_moe_gemm_supported(const ggml_tensor * dst, int cc);
// ids_host: expert of [token*n_expert_used + slot]
void ggml_cuda_moe_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const std::vector<int32_t> & ids_host);
