# Tesla M40 (`sm_52`) Test Tools

Standalone test programs and a fail-fast repeat-cycle script intended to be run **later on the tower** (with owner approval).

> **Not compiled or run on this Mac:** This Mac has no `nvcc`, no CUDA headers, and no GPU.
> - The `.cu` files were carefully reviewed and syntax-checked only against a local host stub (never committed), NOT compiled with `nvcc` for `sm_52` or executed on hardware.
> - `m40_repeat_test.sh` was checked with `bash -n` and `--dry-run` only; it has NOT been run against `nvidia_rs.ko` or the M40.
> - Use a CUDA toolkit / `nvcc` release on the tower that still supports `sm_52` (Maxwell).

## Safety Rules

- None of these tools touch `~/qwen_swap.py`, `~/serve_qwen4.sh`, `~/llama-deploy/`, model files, or memory clock offsets.
- None of these tools load or unload drivers automatically unless explicitly invoked by the owner on the tower.
- `m40_repeat_test.sh` defaults to `--dry-run` (prints the plan, performs no privileged action) and refuses to execute unless **both** `--run-on-tower` and `--owner-approved` are supplied as root on Linux with stock NVIDIA modules unloaded and no process using the card.
- All tower runs take `/tmp/m40.lock` (matching `HANDOFF.md`).

## Build (on the tower)

```bash
cd tools/m40-tests
make            # builds with nvcc -O2 -std=c++17 -arch=sm_52
```

Override compiler or arch if needed, e.g. `make NVCC=/usr/local/cuda/bin/nvcc ARCH=sm_52`.

## Programs

### 1. `cuda_memcheck` — Full Free-VRAM Pattern Check

Allocates free GPU memory in chunks (largest-first down to 1 MiB, reserving `--reserve-mib`, default `256` MiB) after reserving a small device error buffer, writes deterministic 64-bit patterns, synchronizes, verifies every word (plus trailing bytes), and prints the exact GPU virtual address, chunk, byte offset, expected value, observed value, and XOR diff for every recorded error (sorted by chunk and offset).

Patterns per pass: `all-0`, `all-1`, `checker-55`, `checker-AA`, `addr-xor`, `addr-inv`, `splitmix64`. Add `--walking` to also run all 64 walking-1 and 64 walking-0 bit patterns.

```bash
./cuda_memcheck                                   # check all free memory, 1 pass
./cuda_memcheck --passes 3 --walking --delay-ms 50
./cuda_memcheck --mib 1024 --max-errors 4096      # fixed size instead of all free
```

Exit codes: `0` = pass (0 errors), `1` = memory error(s) found, `2` = CUDA/argument error.

### 2. `cuda_bw_bench` — Read, Write, and Copy Bandwidth

Uses coalesced 128-bit (`uint4`) grid-stride kernels over a buffer larger than GM200's 3 MiB L2 cache (default `512` MiB). Read reduces into a per-block output buffer so the compiler cannot optimize loads away, and both read and copy results are verified against expected values by default.

Reports effective bandwidth in both decimal `GB/s` (`1e9` B/s) and binary `GiB/s` (`2^30` B/s):
- **read:** `N` bytes / elapsed
- **write:** `N` bytes / elapsed
- **copy:** `2 * N` bytes / elapsed

```bash
./cuda_bw_bench                                   # 512 MiB, 5 warmup, 20 iters
./cuda_bw_bench --mib 1024 --iters 50 --host      # also time pinned H2D/D2H
```

Exit codes: `0` = pass, `1` = verification mismatch, `2` = CUDA/argument error.

### 3. `cuda_launch_latency` — Empty-Kernel Launch Time

Measures three distinct metrics for `empty_kernel<<<1, 1, 0, stream>>>()`:
1. **Batch host enqueue time** (`steady_clock` over `N` back-to-back launches, before sync) + **amortized end-to-end** (same batch including final `cudaStreamSynchronize`).
2. **Batch GPU event time** (CUDA events wrapping the `N`-kernel batch).
3. **Serialized round-trip latency** (per-launch `steady_clock` across launch + `cudaStreamSynchronize`, and per-launch CUDA event elapsed time).

Reports `min`, `p50`, `mean`, `p95`, `p99`, and `max` in microseconds (`us`).

```bash
./cuda_launch_latency
./cuda_launch_latency --warmup 1000 --iters 20000 --sync-iters 5000
./cuda_launch_latency --default-stream
```

Exit codes: `0` = pass, `2` = CUDA/argument error.

### 4. `m40_repeat_test.sh` — Fail-Fast Start / Check / Unload Loop

Repeats `insmod` -> wait for devnode -> open/close check (plus optional `--check-cmd`) -> `dmesg` check -> `unbind` -> `rmmod` -> PCI check, and **stops immediately on the first anomaly**. Does **not** stop production services or touch stock `nvidia` — the owner must stop stock/production first.

```bash
# Safe preview (default, works on Mac too):
bash tools/m40-tests/m40_repeat_test.sh --dry-run

# Tower run (ONLY with owner approval, after stock 580 and model are already stopped):
sudo bash tools/m40-tests/m40_repeat_test.sh \
  --run-on-tower --owner-approved \
  --ko /home/zayzay/nvdriver-int/kernel-open/nvidia_rs.ko \
  --bdf 0000:01:00.0 \
  --cycles 5 \
  --mod-params "runtime_engines=1 maxwell_devinit=2 live_pci_irq=0"
```

Always binds only the explicit `--bdf` via `pci_target=<bdf>` (rejects `pci_target=` inside `--mod-params` so wildcards cannot slip in).

Note: `timeout` cannot interrupt a process stuck in kernel `D` state (e.g. `wait_for_completion` in `gpu_owner.c:1831`). Always run with console/Proxmox recovery available.

Also note: the CUDA binaries require working CUDA/UVM userspace support. Run them on stock 580 first as a baseline if desired, and on `nvidia_rs` only once CUDA bring-up is ready.

## Related Review

See [`../../docs/card-test1-review.md`](../../docs/card-test1-review.md) for the line-by-line review of `/Users/jose/nvdriver-dev/card_test1.sh`.
