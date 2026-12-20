#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// the GET_ROWS node whose unpacked copy the direct scan of this node makes unnecessary, or null
const ggml_tensor * ggml_cuda_idx_direct_gather(const ggml_tensor * dst);
