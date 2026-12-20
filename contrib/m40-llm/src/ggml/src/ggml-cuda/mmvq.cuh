#pragma once

#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// q8_1 rows of src1 that a fused kernel has already written; set only around the matmul that reads them (gdn_post.cuh)
struct ggml_cuda_ready_q8_rows { const ggml_tensor * src1; const void * rows; };
extern thread_local ggml_cuda_ready_q8_rows ggml_cuda_ready_q8;

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// the qwen4exp hc_mix tail after the hc_down product: scale -> silu of the low-rank window -> the hc_up product ->
// the gated stream mix (dsv4_hc_pre_gated), writing every node output in one launch (act only if not null).
// One token; Q4_0/Q8_0/Q4_K/Q5_K/Q6_K. false: shapes not handled, nothing launched.
bool ggml_cuda_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_type type, const void * vx, const int64_t ncols_x,
        const int64_t stride_row_x, const float * lo, float * lo_scaled, const int64_t lo_ncols, const float lo_scale,
        const float lo_bias, const int64_t act_off, float * act, float * gate, const float * xn, const int64_t xn_s1,
        float * mixed, void * q8, const int64_t n_embd, const int64_t hc, const float pre_scale);

// the same for 2 to 8 tokens (MTP verify and the MTP head), Q6_K or Q8_0 with K = 256: the weights stay in registers
bool ggml_cuda_hc_up_pre_multi(ggml_backend_cuda_context & ctx, const ggml_type type, const void * vx, const int64_t ncols_x,
        const int64_t stride_row_x, const int64_t ntok, const float * lo, const int64_t lo_s1, float * lo_scaled,
        const int64_t lo_scaled_s1, const int64_t lo_ncols, const float lo_scale, const float lo_bias, const int64_t act_off,
        float * act, const int64_t act_s1, float * gate, const int64_t gate_s1, const float * xn, const int64_t xn_s1,
        const int64_t xn_s2, float * mixed, const int64_t mixed_s1, void * q8, const int64_t q8_s1, const int64_t n_embd,
        const int64_t hc, const float pre_scale);
