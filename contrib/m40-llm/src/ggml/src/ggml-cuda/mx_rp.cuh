#pragma once
#include "common.cuh"
// Small-batch MUL_MAT (1-4 columns) on re-laid-out copies of int8-like weights for pre-Turing NVIDIA GPUs.
// The values are unchanged; 32 lanes read 32 consecutive 16-byte words and a lane owns whole rows, so there is no
// cross-lane reduction, no activation quantization and no scattered read. Returns false if it does not apply.
bool ggml_cuda_rp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// True iff this weight buffer has been permuted in place by the rp route (mode bit 32 Q8_0 ssm_out and
// mode bit 64 Q6_K output families; registry is pointer-keyed and type-agnostic - only rp-inplace-permuted
// buffers ever register). Consulted by prefill converter selection (ggml-cuda.cu) to pick the permuted
// dequantize instantiation.
bool ggml_cuda_rp_is_permuted(const void * data);
// Design A': eager one-shot permute of in-place-target weights found in cgraph; MUST be called at
// graph-eval entry (pre-capture) so no stock-reader graph can replay against permuted bytes.
// Walks Q8_0 4096x2048 (mode bit 32) AND Q6_K output 2048x248320 (mode bit 64).
void ggml_cuda_rp_permute_pending(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);
