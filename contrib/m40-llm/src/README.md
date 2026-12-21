# v22 (Wave 12) engine source

Every `llama.cpp` file that the v22 (Wave 12) engine adds or changes (27 added, 50 modified), in the same folder layout, so the kernels can be read here.
These are whole files: to see only the changes, read [`../llama.cpp-m40-v22.patch`](../llama.cpp-m40-v22.patch).

They belong to `llama.cpp` commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` and do not build on their own. Applying the patch to that commit gives exactly these files (`git apply --check` verified clean). Copying this folder over it does the same.

## New files, written for the M40 (`sm_52`)

| File | What it does |
|---|---|
| [`mx_mmv.cuh`](ggml/src/ggml-cuda/mx_mmv.cuh) | Main matrix-vector kernels: each weight is decoded once and applied to all drafted tokens |
| [`mx_iq4xs.cuh`](ggml/src/ggml-cuda/mx_iq4xs.cuh), [`mx_xs.cu`](ggml/src/ggml-cuda/mx_xs.cu), [`mx_xs.cuh`](ggml/src/ggml-cuda/mx_xs.cuh), [`mx_xs_kernels.cuh`](ggml/src/ggml-cuda/mx_xs_kernels.cuh) | Specialized IQ4_XS expert gate/up kernels for Maxwell (`sm_52`) |
| [`mx_q4k_dn.cuh`](ggml/src/ggml-cuda/mx_q4k_dn.cuh) | Specialized Q4_K expert down-projection kernels |
| [`mx_rp.cu`](ggml/src/ggml-cuda/mx_rp.cu), [`mx_rp.cuh`](ggml/src/ggml-cuda/mx_rp.cuh) | Faster small matrix products on repacked weight layouts |
| [`mx_q8reg.cu`](ggml/src/ggml-cuda/mx_q8reg.cu), [`mx_q8reg.cuh`](ggml/src/ggml-cuda/mx_q8reg.cuh), [`mx_q8reg_kernel.cuh`](ggml/src/ggml-cuda/mx_q8reg_kernel.cuh) | Wide Q8_0 matrices with inputs held in registers |
| [`mx_moe.cu`](ggml/src/ggml-cuda/mx_moe.cu), [`mx_moe.cuh`](ggml/src/ggml-cuda/mx_moe.cuh) | Batched MoE experts for prompt prefill |
| [`mx_tail.cuh`](ggml/src/ggml-cuda/mx_tail.cuh), [`mx_tail_match.cuh`](ggml/src/ggml-cuda/mx_tail_match.cuh) | Fused end-of-expert-layer reduction |
| [`mx_small.cuh`](ggml/src/ggml-cuda/mx_small.cuh), [`mx_fuse.cuh`](ggml/src/ggml-cuda/mx_fuse.cuh) | Faster small kernels (top-k, expert sum) and fused element-wise chains |
| [`gdn_direct_conv.cuh`](ggml/src/ggml-cuda/gdn_direct_conv.cuh) | Direct channel-major K=4 convolution + L2 norm for GDN prefill |
| [`gdn_pre.cuh`](ggml/src/ggml-cuda/gdn_pre.cuh), [`gdn_pre_kernel.cuh`](ggml/src/ggml-cuda/gdn_pre_kernel.cuh), [`gdn_pre_match.cuh`](ggml/src/ggml-cuda/gdn_pre_match.cuh) | Fused input path of each recurrent (Gated Delta Net) layer |
| [`gdn_post.cuh`](ggml/src/ggml-cuda/gdn_post.cuh), [`gdn_post_kernel.cuh`](ggml/src/ggml-cuda/gdn_post_kernel.cuh), [`gdn_post_match.cuh`](ggml/src/ggml-cuda/gdn_post_match.cuh) | Fused output path of each recurrent layer |
| [`idx_scan.cuh`](ggml/src/ggml-cuda/idx_scan.cuh), [`qsa_list.cuh`](ggml/src/ggml-cuda/qsa_list.cuh), [`xlist_kernels.cuh`](ggml/src/ggml-cuda/xlist_kernels.cuh) | Packed sparse-attention index scan and fused row-list / top-k builders |

## Modified `llama.cpp` files (50)

Core CUDA dispatch & kernels (`ggml/src/ggml-cuda/`): `fattn.cu`, `fattn-common.cuh`, `fattn-tile.cuh`, `ggml-cuda.cu`, `mmvq.cu`, `mmvq.cuh`, `mmvf.cu`, `gated_delta_net.cu`, `dsv4-hc.cu`, `dsv4-hc.cuh`, `fusion.cu`, `lightning-indexer.cu`, `lightning-indexer.cuh`, `top-k.cu`, `topk-moe.cu`, `argmax.cu`, `convert.cu`, `convert.cuh`, `cpy.cu`, `getrows.cu`, `rope.cu`, `set-rows.cu`, `unary.cu`, `moe-weighted-reduction.cu`, `common.cuh`.

Core graph/runtime/model (`ggml/src/`, `include/`, `src/`, `common/`, `tools/server/`, `tests/`): `ggml-alloc.c`, `ggml-backend.cpp`, `ggml-impl.h`, `ggml-cpu/ops.cpp`, `include/llama.h`, `llama-batch.{cpp,h}`, `llama-context.{cpp,h}`, `llama-graph.{cpp,h}`, `llama-kv-cache.cpp`, `llama-memory-hybrid-idx.{cpp,h}`, `llama-model.{cpp,h}`, `models/qwen4exp.cpp`, `models/glm5-next.cpp`, `models/models.h`, `common/{common.cpp,common.h,sampling.cpp,speculative.cpp}`, `tools/server/server-context.cpp`, `tests/test-backend-ops.cpp`.

Licences: MIT, see [`LICENSE`](LICENSE).
