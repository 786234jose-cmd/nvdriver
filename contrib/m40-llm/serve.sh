#!/bin/bash
# Start the patched v22 (Wave 12) llama-server with the verified M40 decode settings.
# usage: BIN=/path/llama-server MODEL=/path/model-00001-of-00002.gguf [MMPROJ=/path/mmproj.gguf] [DRAFTS=3] ./serve.sh
# See ENV_VERIFIED.txt for the full decode and prefill flag sets.
# On nvidia_rs, run it through tools/rmapi_namespace_launcher.py (see README.md). It also runs on NVIDIA's 580 driver.
set -euo pipefail
: "${BIN:?path to the patched llama-server}" "${MODEL:?path to the first GGUF shard}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Core v22 + Wave 12 verified decode flags (5/5 exact vs baseline; see ENV_VERIFIED.txt)
export GGML_CUDA_MX_MAXK=2048 GGML_CUDA_MX_TYPES=23 GGML_CUDA_GRAPHS_FORCE=1 GGML_CUDA_MTP_SUBSAMPLE=1
export LLAMA_ARG_CACHE_RAM="${CACHE_RAM:-16384}" LLAMA_ARG_BACKEND_SAMPLING=1
export LLAMA_KV_HOST_PINNED=1 LLAMA_IDX_TYPE_K=q4_0 LLAMA_QSA_ROWS_MIN_KV="${QSA_MIN_KV:-2560}"
export LLAMA_MTP_HEAD_IDS="${LLAMA_MTP_HEAD_IDS:-$HERE/mtp_head_48k.txt}"
export LLAMA_MTP_WIDTH_GRAPHS=0 LLAMA_MTP_DRAFT_GRAPHS=1 LLAMA_MTP_PREFILL_KV_ONLY=1 LLAMA_SCHED_NO_RESERVE_SYNC=1
export GGML_CUDA_RP=239 GGML_CUDA_RP_WIDE=1 GGML_CUDA_Q5_RP=17 GGML_CUDA_ROUTER=4 GGML_CUDA_ROUTER_CS=0
export GGML_CUDA_HC_LO_RP=6 GGML_CUDA_SET_ROWS_VEC=1 GGML_CUDA_IDX_SCAN_V2=2 GGML_CUDA_HC_FUSE_UP=1
export GGML_CUDA_BF16_RP=1 GGML_CUDA_BETA=2 GGML_CUDA_BETA_RPB=1 GGML_CUDA_Q6_FAST=1 GGML_CUDA_Q8_4K_FAST=5
export GGML_CUDA_Q4K_DN=1 GGML_CUDA_Q4K_DN_U32=1 GGML_CUDA_Q5_CHUNK=1
export GGML_CUDA_GDN_NOQ8=1 GGML_CUDA_GDN_PRE_FAST=1 GGML_CUDA_GDN_V4=9 GGML_CUDA_PLE_FUSE=1 GGML_CUDA_KPOOL_ASYNC=1
export GGML_CUDA_IQ4XS_FAST=7 GGML_CUDA_IQ4XS_M7V=0 GGML_CUDA_IQ4XS_M7_CS=0 GGML_CUDA_IQ4XS_M7_XMAD=0
export LLAMA_SPEC_MTP_DEV_H_B=1 LLAMA_SPEC_MTP_DEV_TOKEN_S2=1
export GGML_CUDA_ARGMAX_FAST=1 GGML_CUDA_TOPK_PREFILL_FAST=2 GGML_CUDA_STAGE_ASYNC_INPUTS=1
export LLAMA_MTP_DEV_EVENT_WAIT=1 LLAMA_SAMPLING_FAST_BACKEND=1 LLAMA_SPEC_SKIP_PROMPT_COPY=1 LLAMA_SPEC_LAZY_SMPL_CLONE=1
export LLAMA_QWEN4_QSA_NO_Q_CONT=1 LLAMA_QWEN4_NO_GATE_CONT=1

ARGS=(-m "$MODEL" -a qwen4-35b-a3b --host "${HOST:-127.0.0.1}" --port "${PORT:-8092}"
  -c "${CTX:-1048576}" -np 1 -ngl 99 --n-cpu-moe 0 -fa on -ctk q8_0 -ctv q8_0 --load-mode none --jinja
  -t "${THREADS:-3}" -b 2048 -ub "${UB:-512}"
  --spec-type draft-mtp --spec-draft-n-max "${DRAFTS:-3}" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch "${DRAFT_UB:-128}")
[ -n "${MMPROJ:-}" ] && ARGS+=(--mmproj "$MMPROJ")
# set LLAMA_API_KEY in the environment to require a key
exec "$BIN" "${ARGS[@]}" "$@"
