#!/bin/bash
# Start the patched llama-server with the settings used for the published M40 numbers.
# usage: BIN=/path/llama-server MODEL=/path/model-00001-of-00002.gguf [MMPROJ=/path/mmproj.gguf] [DRAFTS=2] ./serve.sh
# On nvidia_rs, run it through tools/rmapi_namespace_launcher.py (see README.md). It also runs on NVIDIA's 580 driver.
set -euo pipefail
: "${BIN:?path to the patched llama-server}" "${MODEL:?path to the first GGUF shard}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_CUDA_MX_MAXK=2048 GGML_CUDA_MX_TYPES=23 GGML_CUDA_GRAPHS_FORCE=1 GGML_CUDA_RP=79
export LLAMA_KV_HOST_PINNED=1 LLAMA_IDX_TYPE_K=q4_0 LLAMA_QSA_ROWS_MIN_KV=2560
export LLAMA_ARG_CACHE_RAM="${CACHE_RAM:-16384}" LLAMA_ARG_BACKEND_SAMPLING=1
export LLAMA_MTP_HEAD_IDS="${LLAMA_MTP_HEAD_IDS:-$HERE/mtp_head_48k.txt}"
ARGS=(-m "$MODEL" -a qwen4-35b-a3b --host "${HOST:-127.0.0.1}" --port "${PORT:-8092}"
  -c "${CTX:-1048576}" -np 1 -ngl 99 --n-cpu-moe 0 -fa on -ctk q8_0 -ctv q8_0 --load-mode none --jinja
  -t "${THREADS:-3}" -b 2048 -ub "${UB:-512}"
  --spec-type draft-mtp --spec-draft-n-max "${DRAFTS:-2}" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 128)
[ -n "${MMPROJ:-}" ] && ARGS+=(--mmproj "$MMPROJ")
# set LLAMA_API_KEY in the environment to require a key
exec "$BIN" "${ARGS[@]}" "$@"
