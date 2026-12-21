#pragma once

#include "common.cuh"

bool ggml_cuda_mx_shared_experts(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);
