#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// the GET_ROWS node whose unpacked copy the direct scan of this node makes unnecessary, or null
const ggml_tensor * ggml_cuda_idx_direct_gather(const ggml_tensor * dst);

// pf250: fused lightning_indexer + online top-512 + qsa_list (GGML_CUDA_IDX_FUSED_TOPK=1, default 0)
// pf250: FUSED_TOPK_V2
bool ggml_cuda_idx_fused_topk_direct_ok(
        const ggml_tensor * idx_node,
        const ggml_tensor * top_k_node,
        const ggml_tensor * pool_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rows_node,
        const ggml_tensor * mask_node);

bool ggml_cuda_idx_fused_topk(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * idx_node,
        const ggml_tensor * top_k_node,
        const ggml_tensor * pool_node,
        const ggml_tensor * tail_node,
        ggml_tensor * rows_node,
        ggml_tensor * mask_node,
        int n_kv_cells);
