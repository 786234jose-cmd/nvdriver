# Qwen4-35B-A3B on a Tesla M40: engine and benchmark

A patch for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) with CUDA kernels written for Maxwell (`sm_52`), which lacks the
integer dot-product instruction (`dp4a`) the stock kernels rely on. It works on NVIDIA's 580 driver and on this repository's
`nvidia_rs` module. Speeds: [docs/m40/BENCHMARKS.md](../../docs/m40/BENCHMARKS.md).

| File | What it is |
|---|---|
| `llama.cpp-m40-v19.patch` | The v19 engine, 48 files, on top of `llama.cpp` commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` |
| [`src/`](src/README.md) | The same v19 code as readable source files, with an index of the kernels |
| `mtp_head_48k.txt` | Token ids for the small draft head |
| `serve.sh` | Starts the server with the published settings |
| `bench/m40_bench.py` | Benchmark client, Python standard library only |

## Build

Needs a CUDA toolkit that still supports `sm_52` (built here with 12.4).

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737
git apply /path/to/contrib/m40-llm/llama.cpp-m40-v19.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52
cmake --build build --target llama-server -j4
```

The patch was checked to apply cleanly and to reproduce the source of the measured v19 build file for file. The `cmake`
options match that build (Release, CUDA, `sm_52`).

## Run

Model: a `UD-IQ4_XS` GGUF of Qwen4-35B-A3B, and optionally its `mmproj` file for images. It needs a 24 GB card with ECC off
and about 11 GB of pinned host RAM for the 1M-token cache, plus up to 16 GB for saved chats (`CACHE_RAM=0` turns that off).

On NVIDIA's driver:

```bash
BIN=~/llama.cpp/build/bin/llama-server MODEL=~/models/model-00001-of-00002.gguf ./serve.sh
```

On `nvidia_rs`, loaded as in [docs/m40/README.md](../../docs/m40/README.md), from the repository root:

```bash
sudo env BIN=/path/llama-server MODEL=/path/model-00001-of-00002.gguf \
  python3 tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:01:00.0 -- \
  contrib/m40-llm/serve.sh
```

`DRAFTS=3` is faster on short prompts. On 3k-9k prompts 2 was faster in earlier versions, so 2 is the default. The card has only a
few hundred MiB left at these settings; if it runs out of memory, lower `CTX` or `UB`.

## Benchmark

```bash
python3 bench/m40_bench.py widths 2          # five texts; the number must match DRAFTS
python3 bench/m40_bench.py len 2 3000 9000   # the 2,926 and 8,652 token tests
python3 bench/m40_bench.py rep 2 3000 9000   # the 2,901 and 8,627 token tests
python3 bench/m40_bench.py prefill 4096 16384
```

It uses the same prompts as the published runs, but is a cleaned-up client: it was tested against a mock server, not on the card.
With the same model file the five text hashes should be `89533770 626cd86e 3b8af686 244a9201 afc02a49`. Another model file gives
other hashes; what matters is that yours do not change between runs.

## What makes it fast

| Change | Effect when it was added |
|---|---|
| Weights decoded once in registers and applied to every drafted token (`mx_mmv`, `mx_q8reg`) | 37.4 to 41.2 tok/s for the first version |
| All experts of a prompt batch in one launch (`mx_moe`) | Reading 153 to 365 tok/s, together with the 1M-context work |
| Small draft head: drafts come from 48k common tokens, the full model still checks every one | 48.4 to 51.5 tok/s, same text |
| Weight copies laid out for the hardware (`mx_rp`) | 42.4 to 40.9 ms per step |
| Attention reads only the rows it needs from a small video memory cache | 50.3 to 45.2 ms per step at 3k tokens |
| Chains of small operations fused into one launch (`gdn_pre`, `gdn_post`, `mx_tail`) | Input chain of each recurrent layer 60.0 to 6.7 µs |
| KV cache in pinned host RAM | Makes the 1M-token setting fit on a 24 GB card |

These were measured at different times on different prompts, so they do not add up. Weights are never re-quantized. Some kernels
round differently from stock `llama.cpp`, so its text can differ; the differences were compared with two
floating-point references and were within the spread between those references.

Each part has an environment switch, for example `GGML_CUDA_MX_DISABLE=1`, `GGML_CUDA_GDN_PRE=0`, `GGML_CUDA_Q8REG=0` and
`GGML_CUDA_QSA_DIRECT=0`.

## Licence and credits

The patch is MIT, like `llama.cpp` (Copyright (c) 2023-2026 The ggml authors). The hyper-connection kernels are ported from
[feveromo/qwen4-3090](https://github.com/feveromo/qwen4-3090) (MIT, Copyright (c) 2026 feveromo). Model weights are not included.
