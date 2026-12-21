#pragma once
#include "common.cuh"
// Small-batch MUL_MAT (4096: 1-8 columns, 8192: 1-6) for the two wide Q8_0 matrices (4096 x 2048 ssm_out / attn_output, 8192 x 260
// hyper-connection down_inject) on pre-Turing NVIDIA GPUs. Reads the original block layout; the activations stay float
// and live in registers: a lane owns 16 weight columns and walks down the rows.
// GGML_CUDA_Q8REG: bit 1 = 4096 x 2048, bit 2 = 8192 x 260, bit 4 = fuse SCALE -> VIEW -> SILU into the latter. Default 7, 0 = off.
int ggml_cuda_q8reg_mode();
// Both return false if they do not apply, nothing is launched then.
bool ggml_cuda_q8reg_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// scaled = s * (mm->src[0] x mm->src[1]), silu = silu(first silu->ne[0] rows of scaled); mm itself is not written
bool ggml_cuda_q8reg_mul_mat_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scaled, ggml_tensor * silu);
