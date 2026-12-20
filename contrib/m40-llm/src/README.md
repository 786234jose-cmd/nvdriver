# v19 engine source

Every `llama.cpp` file that the v19 engine adds or changes, in the same folder layout, so the kernels can be read here.
These are whole files: to see only the changes, read [`../llama.cpp-m40-v19.patch`](../llama.cpp-m40-v19.patch).

They belong to `llama.cpp` commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` and do not build on their own. Applying the patch to
that commit gives exactly these files. Copying this folder over it does the same.

## New files, written for the M40

| File | What it does |
|---|---|
| [`mx_mmv.cuh`](ggml/src/ggml-cuda/mx_mmv.cuh) | Main matrix-vector kernels: each weight is decoded once and applied to all drafted tokens |
| [`mx_rp.cu`](ggml/src/ggml-cuda/mx_rp.cu), [`mx_rp.cuh`](ggml/src/ggml-cuda/mx_rp.cuh) | Faster small matrix products on weight copies laid out for the hardware |
| [`mx_q8reg.cu`](ggml/src/ggml-cuda/mx_q8reg.cu), [`mx_q8reg.cuh`](ggml/src/ggml-cuda/mx_q8reg.cuh), [`mx_q8reg_kernel.cuh`](ggml/src/ggml-cuda/mx_q8reg_kernel.cuh) | The two wide Q8_0 matrices, with the inputs held in registers |
| [`mx_moe.cu`](ggml/src/ggml-cuda/mx_moe.cu), [`mx_moe.cuh`](ggml/src/ggml-cuda/mx_moe.cuh) | All experts of a prompt batch in one launch |
| [`mx_tail.cuh`](ggml/src/ggml-cuda/mx_tail.cuh), [`mx_tail_match.cuh`](ggml/src/ggml-cuda/mx_tail_match.cuh) | End of an expert layer in one launch instead of 3 |
| [`mx_small.cuh`](ggml/src/ggml-cuda/mx_small.cuh) | Faster versions of small kernels (top-k, expert sum) |
| [`mx_fuse.cuh`](ggml/src/ggml-cuda/mx_fuse.cuh) | Chains of small element-wise operations fused, same rounding |
| [`gdn_pre.cuh`](ggml/src/ggml-cuda/gdn_pre.cuh), [`gdn_pre_kernel.cuh`](ggml/src/ggml-cuda/gdn_pre_kernel.cuh), [`gdn_pre_match.cuh`](ggml/src/ggml-cuda/gdn_pre_match.cuh) | Input of each recurrent (delta-net) layer in one launch instead of 12 |
| [`gdn_post.cuh`](ggml/src/ggml-cuda/gdn_post.cuh), [`gdn_post_kernel.cuh`](ggml/src/ggml-cuda/gdn_post_kernel.cuh), [`gdn_post_match.cuh`](ggml/src/ggml-cuda/gdn_post_match.cuh) | Output of each recurrent layer in one launch instead of 3 |
| [`idx_scan.cuh`](ggml/src/ggml-cuda/idx_scan.cuh) | Direct scan of the packed search index for sparse attention |
| [`qsa_list.cuh`](ggml/src/ggml-cuda/qsa_list.cuh) | Row list for sparse attention in one launch instead of about 25 |

## Changed llama.cpp files

| File | Lines added / removed | Main change |
|---|---:|---|
| [`ggml/src/ggml-cuda/fattn.cu`](ggml/src/ggml-cuda/fattn.cu) | 893 / 2 | Sparse attention that reads rows from host RAM through a small video memory cache |
| [`ggml/src/ggml-cuda/mmvq.cu`](ggml/src/ggml-cuda/mmvq.cu) | 496 / 6 | Routes matrix products to the kernels above |
| [`ggml/src/ggml-cuda/ggml-cuda.cu`](ggml/src/ggml-cuda/ggml-cuda.cu) | 380 / 24 | Dispatch, CUDA graphs on Maxwell, expert launches |
| [`ggml/src/ggml-cuda/dsv4-hc.cu`](ggml/src/ggml-cuda/dsv4-hc.cu) | 353 / 1 | Hyper-connection kernels (ported from the RTX 3090 project) |
| [`ggml/src/ggml-cuda/fusion.cu`](ggml/src/ggml-cuda/fusion.cu) | 322 / 1 | Matches the fused chains, hyper-connection fusions (ported) |
| [`src/llama-memory-hybrid-idx.cpp`](src/llama-memory-hybrid-idx.cpp) | 111 / 48 | Separate table for the pooled search keys |
| [`src/models/qwen4exp.cpp`](src/models/qwen4exp.cpp) | 91 / 9 | Qwen4 graph: sparse attention rows and the draft head |
| [`ggml/src/ggml-cuda/top-k.cu`](ggml/src/ggml-cuda/top-k.cu) | 79 / 11 | Parallel top-k with a fixed order, so text repeats exactly |
| [`src/llama-model.cpp`](src/llama-model.cpp) | 41 / 0 | Small 48k-token draft head |
| [`common/speculative.cpp`](common/speculative.cpp) | 37 / 0 | Draft measurement hooks |
| [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp) | 37 / 1 | KV cache in pinned host RAM |
| [`ggml/src/ggml-cuda/convert.cu`](ggml/src/ggml-cuda/convert.cu) | 93 / 0 |  |
| [`ggml/src/ggml-cuda/lightning-indexer.cu`](ggml/src/ggml-cuda/lightning-indexer.cu) | 36 / 0 |  |
| [`ggml/src/ggml-cuda/common.cuh`](ggml/src/ggml-cuda/common.cuh) | 31 / 1 |  |
| [`tests/test-backend-ops.cpp`](tests/test-backend-ops.cpp) | 27 / 0 |  |
| [`ggml/src/ggml-cuda/getrows.cu`](ggml/src/ggml-cuda/getrows.cu) | 25 / 0 |  |
| [`ggml/src/ggml-cuda/mmvq.cuh`](ggml/src/ggml-cuda/mmvq.cuh) | 22 / 0 |  |
| [`ggml/src/ggml-cuda/set-rows.cu`](ggml/src/ggml-cuda/set-rows.cu) | 19 / 1 |  |
| [`src/llama-memory-hybrid-idx.h`](src/llama-memory-hybrid-idx.h) | 18 / 1 |  |
| [`ggml/src/ggml-cuda/topk-moe.cu`](ggml/src/ggml-cuda/topk-moe.cu) | 11 / 0 |  |
| [`ggml/src/ggml-cuda/dsv4-hc.cuh`](ggml/src/ggml-cuda/dsv4-hc.cuh) | 10 / 0 |  |
| [`ggml/src/ggml-cuda/moe-weighted-reduction.cu`](ggml/src/ggml-cuda/moe-weighted-reduction.cu) | 9 / 0 |  |
| [`ggml/src/ggml-cuda/convert.cuh`](ggml/src/ggml-cuda/convert.cuh) | 8 / 0 |  |
| [`src/models/glm5-next.cpp`](src/models/glm5-next.cpp) | 5 / 6 |  |
| [`src/models/models.h`](src/models/models.h) | 5 / 0 |  |
| [`src/llama-model.h`](src/llama-model.h) | 4 / 0 |  |
| [`ggml/src/ggml-cuda/lightning-indexer.cuh`](ggml/src/ggml-cuda/lightning-indexer.cuh) | 3 / 0 |  |
| [`ggml/src/ggml-cuda/mmvf.cu`](ggml/src/ggml-cuda/mmvf.cu) | 3 / 0 |  |

Licences: MIT, see [`LICENSE`](LICENSE).
