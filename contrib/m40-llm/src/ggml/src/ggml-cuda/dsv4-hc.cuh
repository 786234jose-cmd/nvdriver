#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// dsv4_hc_post (no comb, post = gate_out*sigmoid(gate_in*post)) followed by rms_norm of each output row times its row of w
// (the grouped norm of the next qwen4exp hc_mix): dst = hc_post, y = rms_norm(dst) * w and, if q8 is set, the q8_1 of y
// as rows of hc*n_embd values (q8_row_blocks blocks per token). Strides in floats. No output may overlap an input.
// abl ([n_embd, n_abl], n_abl 1 or 2, x contiguous): x - abl (abl^T x) in place of x (ggml_dsv4_hc_post_abl).
// false: the shapes are not handled, nothing was launched.
bool ggml_cuda_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, const float * x, const float * residual,
        const float * post, const float * w, float * dst, float * y, void * q8, int64_t n_embd, int64_t hc,
        int64_t n_tokens, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t sd1, int64_t sd2,
        int64_t sy1, int64_t sy2, int64_t q8_row_blocks, float gate_in, float gate_out, float eps,
        const float * abl = nullptr, int64_t n_abl = 0);
