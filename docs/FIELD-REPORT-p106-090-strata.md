# Field report: P106-090 (GP106, `10de:1c09`) — Strata engine (Qwen4-35B-A3B) on `nvidia_rs`, single card works, multi-card bring-up hangs

Status: **single card — working end to end; two and three cards — hang in bring-up**.
Written 2026-12-25. Host identifiers are redacted (hostname, GPU UUIDs, user paths).

**Base:** the `#1483` Pascal stack — `tillo88/nvdriver` `gp104-1080` plus the
`p106/gp106-p0-target` delta, head `2e7cbd78` (draft `tillo88/nvdriver#5`). On upstream `master`
this card has no CUDA context (`cuCtxCreate` 999, #1593), so nothing here is a `master` result.
`origin/master` at the time of writing was `107c1110`.

## Environment

- **GPU:** 3× NVIDIA P106-090 (`10de:1c09`, GP106, CC 6.1, 5 SMs, 6 GiB), bare metal; the report
  uses `0000:04:00.0` as the single card.  AIB mining boards, no display outputs in use.
- **Host:** CachyOS, kernel `7.3.9-1-cachyos`, i5-11400, 31 GiB RAM.
- **Userspace:** stock `580.196.11` (`libcuda`, `libnvidia-ml`, `nvidia-smi`), unmodified.
- **nvdriver:** `wt/o6-fma` @ `2e7cbd78`, `kernel-open/nvidia_rs.ko`, signed PMU firmware in
  `/lib/firmware/nvidia-rs/580.178.04/` (`gp10x.fw`, `gp107-acr.fw`, `gp107-pmu.fw`,
  `gp104-runtime.fw`); loaded with `pci_target=… driver_version=580.196.11 runtime_engines=1
  gp10x_boost3=1`. Cards exposed to userspace through `tools/rmapi_namespace_launcher.py`
  (`--gpu-node/--bdf`, `--user`).
- **Workload:** Strata Terminal 0.2.40, engine `0.1.89` (`q4_lite`, CUDA 12), model
  Qwen4-35B-A3B Compact (`.strata` experts, `--native` pack, PLE Q4), context 131072,
  `--kv int8`, vision on (CPU reader), MTP on (`--spec 3 --spec-long-ctx 3072`),
  `--expert-cache auto`, port 8081, `--access local`. Clean boot, display-manager and the
  user gateway stopped for the run (as in the driver field reports).

## Setup

1. Clean boot, stock 580.196.11, 3 GPUs visible, taint 12289.
2. Stop display-manager / gateway; `rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia`;
   `insmod nvidia_rs.ko pci_target=0000:04:00.0 … runtime_engines=1 gp10x_boost3=1`;
   chmod the control/GPU/UVM nodes (`nvidia-rs-rmapi-ctl`, `nvidia-rs-rmapi-gpu0`, `nvidia-rs-uvm`).
3. Everything below runs inside the namespace launcher:
   `python3 tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:04:00.0 --user 1000:1000 -- <cmd>`.
4. `strata launch --model compact --family qwen4-35b-a3b --context 128k --kv int8 --vision on
   --tune skip --access local --port 8081 --backend nvidia --gpu-roles 0=main --no-tui --yes`
   (a first run saves the preset `Qwen4-1xP106-090-128K`).

## Result — single card (`0000:04:00.0`): the whole Strata launch works

| Check (all inside the namespace) | Result |
|---|---|
| `nvidia-smi -L` | `GPU 0: NVIDIA P106-090` (UUID redacted) — **works in the namespace** |
| `nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version,compute_cap --format=csv,noheader` | `0, NVIDIA P106-090, …, 6144 MiB, 580.196.11, 6.1` |
| CUDA bench (`--runs 1`) | context create/destroy ok; D2D **79.243 GB/s**, memset **173.807 GB/s** (one run; 156 on other runs), FMA **2.02 TFLOP/s**, `total_mib=6068` |
| Parity suite (82 keys) | 30 `true`; all digests equal to stock; `cuDeviceProp` = stock (see below); `false` only for the optional cuBLAS/cuFFT/cuRAND/cuBLASLt/NVRTC/cuSPARSE/cuSOLVER keys whose libraries are absent on the host, plus the informational `uvm_advise_prefetch_skipped` / `ipc_unsupported` keys |
| hwmon during the run | `gpc_clock_mhz 1873`, `mem_clock_mhz 4006`, `in0 1062 mV`, 38.7 W in a request → 71.7 W after two, 40 °C |
| `strata launch` | **rc=0 in 29 s**; `/v1/models`: loaded, `max_model_len 131072`, `input_modalities ["text","image"]` |
| request 1 (short English prompt) | answer correct; prompt 31 tokens at **20.5 tok/s** (1509 ms); 26 tokens at **13.6 tok/s** (1909 ms); MTP drafts accepted 15/20 |
| request 2 (short English prompt) | answer correct; prompt 29 tokens at **19.6 tok/s** (1476 ms); 26 tokens at **15.3 tok/s** (1696 ms); MTP drafts accepted 14/22 |
| teardown | `strata` stopped, `rmmod nvidia_rs` **rc=0**, stock restored, `nvidia-smi -L` shows 3 GPUs, taint 12289 |

Engine log facts for the same run:

- `strata-vision` own tower loaded on the CPU (0.7 s) — no GPU use.
- `PCIe probe: 0.8 GB/s host->device … -> pcie_frac 0.02` (the card sits at Gen1 x4 here, as on stock).
- `KV streaming: 16384 of 131072 cells in VRAM, the K/V in 1.29 GiB of pinned RAM`.
- `strata mtp: draft layer loaded (Q4S .strata), 420 MiB of VRAM`.
- `expert cache 1303 slots, 1.58 GiB of VRAM` (1 card, 6 GiB).
- **`Q4S page-locked tier: 10240 experts … 11.34 GiB of RAM` (9.4 s)** — the largest
  `cudaHostAlloc`/`cudaHostRegister` pinned-host-memory exercise we ran on `nvidia_rs`; it passed.
- `pre-filled … fill 1.696 GB / 2.20 s = 770 MB/s`; verify windows 1..12 captured with
  `upload no error, sync no error` (CUDA graphs).
- hit rates 57.8 % → 34.6 % → 58.1 %.

### Driver-level parity with stock (same card, same conditions)

| Metric | stock `580.196.11` | `nvidia_rs` `2e7cbd78` |
|---|---|---|
| D2D 256 MiB | 77.3–80.2 GB/s | 79.243 GB/s |
| FP32 FMA | 2.009–2.045 TFLOP/s | 2.02 TFLOP/s |
| memset | 155.9–157.3 GB/s | 156.1 GB/s (single 173.8 run) |
| `clock_rate` / `memory_clock_rate` / `bus_width` / `l2` | 1531000 / 4004000 / 192 / 1572864 | equal |
| `total_mem` | 6362824704 | equal |
| parity digests (fp64, multistream, graph/coop/capture, vmm, graph_mem, graph_child, uvm_managed, …) | — | equal to stock |
| GPC / MEM under load | 1873 / 4006 MHz | 1873 / 4006 MHz |

Not compared: `power1_average` aggregation and the P8-idle path stayed out of this report
(see `tillo88/nvdriver#5` notes).

### Strata numbers vs stock — not an equal-conditions A/B yet

For reference only: stock on the same host served the same model on **3 cards** at 15.5–15.9 tok/s
decode and 22–24 tok/s prefill (7824 expert slots, hit 95–99 %, fill 768 MB/s), with the desktop
running. A same-boot stock run on **1 card** while the desktop was up gave 11.1 / 9.5 tok/s
(repeats 11.4 / 12.9) but that sample was CPU-contention contaminated (a desktop process was
using ~7.6 cores), so it is not a valid baseline for the `nvidia_rs` run above, which ran with
the desktop stopped. **No driver claim is made from these Strata tok/s**; the fair A/B
(stock 1 card, desktop stopped) is still to be run.

## Multi-card: launch stalls with 2 and 3 cards

- **3 cards** (`pci_target=01,02,04`; roles helper/helper/main): namespace `nvidia-smi` query and
  telemetry work; engine start stops after its `memory guard` log line (never reaches the layer
  split). Kernel: the **CUDA index-0 card (`01:00.0`) hits PMGR `GET_STATUS` timeout `0x65`**
  (notes `0274=0x65`, `0276=0x1b00`, `026f=0x40`); the index-1 card (`02:00.0`) logs repeated
  boost3/FLL probe notes; the main card (`04:00.0`) stays clean.
- **2 cards** (`pci_target=02,04`; 02:00.0 helper = index 0, 04:00.0 main = index 1): engine
  reaches `layer split across 2 GPUs` (CUDA0 layers 0–25, CUDA1 26–39), loads the dense arenas
  on both, then stalls after `--kv-grow is off (…)` — never logs `PLE on, table …`, `GPU 0: …`
  or `session is up`; the launch command does not return. Kernel: the **index-0 card
  (`02:00.0`) hits the same PMGR `GET_STATUS` timeout `0x65`** (`0274=0x65`, `0276=0x1b00`,
  `01fb=0x1c24`, `01fc=1`, `01c9=0xa30`, `026f=0x40`); `04:00.0` emits PMU-event + FLL-probe
  notes at +86 s and +204 s after start, with one boost3 transition note (`gpc 1861 MHz`,
  `1050 mV`). On stopping: `02:00.0: runtime worker stopped with teardown error -5; link
  recovery may remain pending` and `GP107 retirement failed, reboot required before reuse or
  unload`; `rmmod nvidia_rs` fails (`in use`); a following `modprobe nvidia` raises
  `WARNING: fs/proc/generic.c:406 at proc_register` (taint becomes 12801); `nvidia-smi` is dead
  until a reboot.
- `0x65` is `NvStatus::TIMEOUT` (`src/nvidia/src/rmapi/status.rs`). In `try_init_boost3`
  (`src/nvidia/kernel/gp107_pmu.rs`) a `TIMEOUT` from `query_pmgr_power_mw` is converted to
  `Ok(None)` when the transport is still healthy (fallback: no Boost3), so the card should
  continue without boost3; why the launch then stalls — and whether the helper's failure and the
  main card's slow transition notes share one cause — is **not** resolved here.
- Pattern across the two multi-card boots: the card at **CUDA index 0 (helper)** takes the
  PMGR `0x65` hit (01:00.0 in the 3-card run, 02:00.0 in the 2-card run), while the single-card
  run on `04:00.0` completes.
- First open of several cards is slow: about 9–13 s per card serially (~32 s for 3, ~23 s for 2);
  a 30 s timeout on the first `nvidia-smi -L` in a fresh namespace expires (use ≥90 s).
- The 3-card run's `cuda-multigpu-parity-sm61` gate did not execute (binary not built in that
  worktree); no multi-GPU parity result is claimed.

## Rough edges / untested

- Multi-card bring-up (above). Single card only was verified with Strata.
- Long sessions (minutes of requests), image requests, long prompts and repeated start/stop
  were not exercised under `nvidia_rs`; all single-card results above are from one clean boot.
- `gp10x_boost3=1` is required for the P0 clock; without it the card stays at P8 (139/405 MHz).
- PCIe is Gen1 x4 on this card under both drivers, so the probe stays at 0.8 GB/s.

## Notes

Artifacts (logs, JSON, hwmon samples) are kept locally; no host-identifying content is included
above. Related upstream threads: #1593 (P106-090 CUDA on master), #2037/#1754 (pre-GSP Pascal
fault/RC recovery), #2476 (VRAM reserve), #1930 (PCIe Gen2 unlock);
stack PRs: #1483, `tillo88/nvdriver#5`.
