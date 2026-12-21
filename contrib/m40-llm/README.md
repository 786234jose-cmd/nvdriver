# Qwen4-35B-A3B on a Tesla M40: v22 (Wave 12) engine and benchmark

A patch for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) with CUDA kernels written for Maxwell (`sm_52`), which lacks the
integer dot-product instruction (`dp4a`) the stock kernels rely on. It works on NVIDIA's 580 driver and on this repository's
`nvidia_rs` module. Full historical benchmarks: [docs/m40/BENCHMARKS.md](../../docs/m40/BENCHMARKS.md).

| File | What it is |
|---|---|
| `llama.cpp-m40-v22.patch` | Complete v22 (Wave 12) diff against `llama.cpp` commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` (77 files: 50 modified, 27 added; `git apply --check` clean) |
| `ENV_VERIFIED.txt` | Exact verified `nvidia_rs` module parameters, decode flags, prefill flags, and rejected/regressing flags |
| `src/` | Every file the patch adds or changes, readable as source ([index](src/README.md)) |
| `mtp_head_48k.txt` | 48,000-token vocabulary subset for the draft head (`LLAMA_MTP_HEAD_IDS`) |
| `serve.sh` | Starts the server with the verified Wave 12 decode settings |
| `bench/m40_bench.py` | Benchmark client, Python standard library only |

## Verified v22 (Wave 12) speeds on Tesla M40 24 GB (`nvidia_rs`)

All runs below passed output-parity / needle checks with zero GPIO 9 throttling alerts:

| Workload | Driver clocks / VID | Result | Notes |
|---|---|---|---|
| Decode (`d=3`, 48K draft head, 5-prompt mean) | `3676 MHz` MCLK, `NAPLL=3 N=44`, `hub=11`, `VID=86` (`0x56`) | **104.08 tok/s** (`31.74 ms/st`, pre-W12 base) / **103.48 tok/s** (`31.82 ms/st`, W12 `cmb_nocont`) | `5/5` bit-exact output hashes |
| Prefill `P15K` (`q8_0`, `ub=2048`, `dub=512`) | `3676 MHz` MCLK, `NAPLL=3 N=44`, `hub=11`, `VID=80` (`0x50`, stock P0) | **703.62 tok/s** (`21.35 s`) | Up from `333.6 tok/s` on stock NVIDIA 580 + earlier engine |
| Prefill `P15K` (`q4_0`, `ub=2048`, `dub=512`) | Same (`VID=80`) | **703.01 tok/s** (`21.37 s`) | Matches `q8_0` |
| Prefill `P64K` (`q8_0`, `ub=2048`, `dub=128`) | Same (`VID=80`) | **699.16 tok/s** (`88.84 s`) | Peak `746.22 tok/s @ 16.4K`; `290/290` prefetch hits; `3/3` multi-depth recall pass (`10%/50%/90%`) |
| Prefill `P128K` (`q4_0`, pre-W12 milestone) | `VID=80` | **618.12 tok/s** | `P128K` / `P250K` full W12 recall sweeps pending |

## Build

Needs a CUDA toolkit that still supports `sm_52` (built here with CUDA 12.4).

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737
git apply /path/to/contrib/m40-llm/llama.cpp-m40-v22.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52
cmake --build build --target llama-server -j4
```

## Run

Model: a `UD-IQ4_XS` GGUF of Qwen4-35B-A3B, and optionally its `mmproj` file for images. It needs a 24 GB card with ECC off
and about 11 GB of pinned host RAM for the 1M-token cache, plus up to 16 GB for saved chats (`CACHE_RAM=0` turns that off).

On NVIDIA's driver:

```bash
BIN=~/llama.cpp/build/bin/llama-server MODEL=~/models/model-00001-of-00002.gguf ./serve.sh
```

On `nvidia_rs`, loaded as in [docs/m40/README.md](../../docs/m40/README.md) (or `ENV_VERIFIED.txt`), from the repository root:

```bash
sudo env BIN=/path/llama-server MODEL=/path/model-00001-of-00002.gguf \
  python3 tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:01:00.0 -- \
  contrib/m40-llm/serve.sh
```

`DRAFTS=3` is the verified default in `serve.sh`. See `ENV_VERIFIED.txt` for the prefill-tuned flag set (`ub=2048`, `QSA_BULK` double-buffered prefetch, `GDN_WY=4`, direct conv). The card has limited VRAM headroom at 1M context; if it runs out of memory, lower `CTX` or `UB`.
