# Field report: Tesla P100 PCIe 16 GB (GP100) on the stock driver: CUDA reference values, errors, page faults and preemption

Status: **observed on physical silicon, 2026-12-25.** This is a baseline of NVIDIA's own driver 580.178.04, for comparison with nvdriver. No nvdriver module was loaded, and nothing here says that nvdriver does the same.

- **Reference values:** eleven CUDA programs of this repository passed. Section 2 lists the digests that a P100 must give again.
- **Errors:** section 4 lists what CUDA returns and what the driver logs for nine deliberate errors, with the error registers.
- **Page faults:** the replayable fault ring has 4608 entries, and its pointers wrap at that size.
- **Preemption:** stock stops a compute kernel in the middle, runs another process and continues the kernel. 56 of 56 test kernels showed it.
- **Limits:** one card, one session, one run each. Where a program ran more than once, the text says so.

Tags: `[O]` observed on the card, `[I]` inferred. The values in the tables are `[O]`, unless the text says otherwise. Names of registers and bits come from this repository or from public MIT sources, which are named there.

## Configuration

| | |
|---|---|
| Card | Tesla P100-PCIE-16GB, `10de:15f8`, VBIOS 86.00.41.00.06, compute capability 6.0, 28 TPCs with 56 SMs |
| Memory | 16384 MiB in `nvidia-smi`, 17059545088 bytes in CUDA |
| Slot | PCIe 3.0 **x4** (the card can do x16) |
| Cooling | passive card with an added fan |
| Host | Linux 6.8.0-149-generic x86_64, bare metal |
| Driver | 580.178.04, NVIDIA's kernel modules and user libraries, CUDA driver version 13000 |
| Toolkit | CUDA 12.9 (nvcc 12.9.86, with its cuBLAS, cuFFT, cuRAND, cuBLASLt, cuSPARSE, cuSOLVER, NVRTC) |
| Settings | power limit 250 W (default), ECC on, compute mode Default, persistence mode off, no MPS |
| Clocks | the fan control of this machine sets the application clocks: **1113 or 1063 MHz, not the default of 1189 MHz**; memory 715 MHz |
| Other users | none on this card. A second card in the same machine was busy with other work |
| Errors | no kernel message except those of the deliberate errors, ECC counters and retired pages 0 |
| Source of the programs | nvdriver at 65bc42c76, and #2910 where the text says so |

## 1. Repeat it

A P100 needs code for `sm_60`. What that means for each program:

| Program | On a P100 |
|---|---|
| `cuda_parity_suite`, `cuda_stride_sweep`, `cuda_rm_dynamic_scale_stress`, `cuda_dynamic_scale_stress`, `cuda_mt_stress_parity`, `cuda_rc_recovery_parity`, `cuda_soak_fault_lifecycle_test`, `cuda_large_vram_parity` | unchanged: they adapt their code to the card |
| `native_hello.cu` (input of the suite), `cuda_llm_engine_parity.cu` | unchanged source, build it with `-arch=sm_60` |
| `uvm_replayable_fault_test`, `uvm_prefetch_advise_test`, `cuda_ml_training_parity` | need #2910. They ran as in that pull request and before it with `sm_60` written in by hand: same values |

```sh
BDF=0000:0a:00.0                                             # the PCI address of the P100
nvidia-smi -i $BDF --query-gpu=pci.bus_id,name --format=csv  # check that it is the right card
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i $BDF --query-gpu=uuid --format=csv,noheader)   # the programs see this card only
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
mkdir -p out
for p in cuda_parity_suite cuda_stride_sweep cuda_rm_dynamic_scale_stress cuda_dynamic_scale_stress \
         cuda_mt_stress_parity cuda_rc_recovery_parity cuda_soak_fault_lifecycle_test cuda_large_vram_parity \
         uvm_replayable_fault_test uvm_prefetch_advise_test cuda_ml_training_parity; do
    gcc -O2 -Wall -Wextra -pthread -Itools tools/$p.c -o out/$p -ldl -lm
done
nvcc -arch=sm_60 -cubin tests/hardware/native_hello.cu -o out/native_hello.sm60.cubin
nvcc -O3 -arch=sm_60 -o out/cuda_llm_engine_parity tools/cuda_llm_engine_parity.cu -lcublas -lcurand

out/cuda_parity_suite out/native_hello.sm60.cubin $BDF
out/uvm_replayable_fault_test $BDF
out/uvm_prefetch_advise_test $BDF
out/cuda_stride_sweep --device 0 --label stock-580.178.04 --csv stride.csv --max-seconds 300
# all others: without arguments

cd tools
nvidia-smi -i $BDF --query-gpu=timestamp,clocks.sm,clocks.video,power.draw,temperature.gpu,clocks_event_reasons.active \
           --format=csv -lms 200 > ../clocks.csv &
sleep 10; python3 gpu_load.py 12; sleep 40; kill $!          # section 3: idle, load, idle
python3 - <<'E'                                              # the copy speeds
import ctypes as C
from cuda_transfer_bench import bench_pcie_and_d2d
cuda, dev, ctx = C.CDLL("libcuda.so.1"), C.c_int(), C.c_void_p()
assert not cuda.cuInit(0) and not cuda.cuDeviceGet(C.byref(dev), 0) and not cuda.cuCtxCreate_v2(C.byref(ctx), 0, dev)
print(bench_pcie_and_d2d(include_queued=True))
E
```

The output of `cuda_parity_suite` contains the UUID of the card. Remove it before you post the output.

`cuda_rc_recovery_parity`, `cuda_soak_fault_lifecycle_test` and `sm-errors` (section 4) cause errors on the card on purpose. With a driver that is under test, run them last.

## 2. Values that must be equal

All programs report `passed: true`.

| Program | Values |
|---|---|
| `cuda_parity_suite` | 37 of 37 checks, digests below |
| `uvm_replayable_fault_test` (several runs) | `multipage_digest` `0xe96619c5`, `block_sum` 2080, `shmem_total` 2719744, `uvm_managed_digest` `0x5050221f` |
| the same with `num_pages` 8192 instead of 64 | `multipage_digest` `0x2d6b5dc5`, `block_sum` 33558528, the others as above |
| `uvm_prefetch_advise_test` (3 runs) | `pass1_digest` `0xe96619c5`, `pass2_digest` `0x337d67c5`, both sums 2080, 0 mismatches |
| `cuda_rc_recovery_parity` | first launch `0xd35fddc5`; the fault gives 700; a second context in the same process gives 700 too; a fresh process works, `0xf770adc5` |
| `cuda_soak_fault_lifecycle_test` | `0x8029b7dc`, recovered after SIGKILL and after Xid 31 |
| `cuda_mt_stress_parity` | threads `0x16dc13a30080f2a5` `0x17c2f21b48f05737` `0x8561b5bcad0439f9` `0xd8a46f722fa58fc7`, producer and consumer `0x8c24730fa796c2bd`, contexts `0x740ed3bd70222325` |
| `cuda_dynamic_scale_stress` | `0x320e6994b0dc89b4` with one visible card (640 buffers, 48 managed ranges, 48 contexts) |
| `cuda_rm_dynamic_scale_stress` | `0xf6b741e847e6f028` (3200 buffers, 72 contexts, 3456 streams, 13824 events) |
| `cuda_large_vram_parity` | 4 GiB `0x94c39dc5`, GEMM 2048 `0x0a1c9dc5`, FFT 3D `0xd7a5900a`, graph `0x73049dc5` |
| `cuda_ml_training_parity` (3 runs) | `weight_digest` `0xb30c0b54`; losses 3.817719, 1.525152, 0.316729, 0.048877, 0.011141, 0.003736, 0.001641, 0.000873, 0.000533, 0.000360 |
| `cuda_llm_engine_parity` (one card) | prefill `0x2b0b5b004b3bd278`, decode `0xde0fb67c35d668f6`, KV cache `0xb42a14e4280a2470`; `mp_allreduce_digest` is 0 with one card |

Tokens of `cuda_llm_engine_parity`: 1974, 332, 1239, 1952, 2028, 1601, 267, 37, 1402, 1911, 264, 583, 708, 1559, 397, 1945, 361, 1559, 397, 842, 769, 822, 1914, 73, 1963, 506, 802, 1744, 1728, 1829, 949, 2028.

Digests of `cuda_parity_suite`:

| Name | Digest | Name | Digest |
|---|---|---|---|
| `fp64_3d` | `0xd2c288f6f678df96` | `uvm_managed` | `0x5050221f` |
| `multistream` | `0x18c9d885` | `global_sym` | `0x1a320905` |
| `graph`, `coop`, `capture`, `vmm`, `async_pool` | `0x3c903805` | `tex2d` | `0x5e11d1c5` |
| `cublas_sgemm` | `0x9ae69dc5` | `surf3d` | `0x3fce5ac5` |
| `cublas_tensor` | `0xea699dc5` | `graph_mem` | `0x42ad15c5` |
| `cublas_batched` | `0xebb69dc5` | `graph_child` | `0x3e4e3fc5` |
| `cublaslt` | `0x4a699dc5` | `multi_ctx` | `0x033caa97` |
| `cufft` | `0xa040fd07` | `nvrtc` | `0x33558dc5` |
| `cufft2d` | `0x172a25d6` | `cusparse` | `0xb8b96ac5` |
| `curand` | `0x3322e91b` | `cusolver` | `0x1f2ae445` |

`kernel_digests`: `0xa8329bc5`, `0x4532d205`, `0x467ceb45`, `0x05162845`.

- **Against the V100:** all of these digests, except `cufft`, are the same as in the recorded V100 run with nvdriver (`reports/final-35c2-parity-v19-3d-rust.json`). That run has `0xf6a9a573` for `cufft`. The [RTX 2060 SUPER report](FIELD-REPORT-rtx2060super-tu106-vfio.md) found both values on one card, depending on the CUDA libraries.
- **Other records here:** `cuda_mt_stress_parity` gives the same digests as in the [CMP 50HX report](FIELD-REPORT-cmp-50hx-tu102.md), `cuda_rm_dynamic_scale_stress` the same as in [PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md), and `cuda_soak_fault_lifecycle_test` the same as in `reports/soak-fault-1gpu-stock.json`.
- **Libraries:** the digests of the CUDA libraries can change with their version. Use toolkit 12.9 to compare them.
- **`wmma_shfl_skipped` is true:** a P100 has no tensor cores. cuBLAS still accepts the compute type `CUBLAS_COMPUTE_32F_FAST_16F` in the training program, and plain FP32 gave the same losses and digest.

Device attributes that differ from the V100 of that run:

| Attribute | P100 | V100-SXM2-32GB |
|---|---|---|
| `compute_cap_major`, `compute_cap_minor` | 6, 0 | 7, 0 |
| `multiprocessor_count` | 56 | 80 |
| `l2_cache_size` | 4194304 | 6291456 |
| `max_shared_mem_per_mp` | 65536 | 98304 |
| `memory_clock_rate` (kHz) | 715000 | 877000 |
| `clock_rate` (kHz) | 1063000 here: it was the application clock of this machine | 1530000 |
| `fn_num_regs` (test kernel) | 7 | 8 |

`async_engine_count` is 2, and `ipc_unsupported` is false. In `uvm_prefetch_advise_test`, the advice and prefetch attributes read as follows (0 is the card, -1 the CPU, -2 no location):

| Step | Values |
|---|---|
| at first | read mostly 0, preferred location -2, last prefetch -2 |
| after setting | read mostly 1, preferred location 0, accessed by 0; with separate advice for two parts: 0 and -1 |
| after unsetting | read mostly 0, preferred location -2, accessed by -2 |
| after a prefetch | to the GPU 0, to the CPU -1 |

## 3. Timings, only as an orientation

These values depend on the machine. This card had application clocks of 1063 to 1113 MHz and an x4 slot.

| Copy (`tools/cuda_transfer_bench.py`) | GB/s (10^9 bytes) |
|---|---|
| on the card, 512 MiB, read and write both counted | 541.7 |
| host to card, 256 MiB, pinned memory, PCIe 3.0 x4 | 3.36 |
| card to host, the same | 3.30 |

Random reads (`cuda_stride_sweep`), median in million reads per second. The SM clock was 1062 MHz before and 1075 MHz after the run, and all checksums were right:

| Span | stride 256 B | 4 KiB | 64 KiB | 1 MiB |
|---|---|---|---|---|
| 4 MiB | 21484 | 21439 | 13171 | - |
| 16 MiB | 5597 | 21442 | 21121 | 23595 |
| 64 MiB | 4389 | 7950 | 7399 | 8979 |
| 256 MiB | 4228 | 4410 | 5974 | 6635 |
| 1 GiB | 4274 | 4263 | 5858 | 5661 |

The legacy points of that tool: 64 MiB with 4 KiB 3102, with 128 KiB 191; 1 GiB with 4 KiB 4013, with 128 KiB 2071.

`cuda_rm_dynamic_scale_stress` took about 6 s, the stride sweep 4 s, and the suite, the training, the LLM engine and the prefetch test about 1 s each (measured in steps of 1 s).

### Clocks, power and temperature

Read with `nvidia-smi` 5 times a second: 10 s idle, 12 s of `tools/gpu_load.py`, 40 s idle.

| State | SM clock | Video clock | Power | Temperature | Clock event reasons |
|---|---|---|---|---|---|
| idle | 405 MHz | 835 MHz | 39 W | 69 °C | `0x1` (idle) |
| load, 0.2 s after its start | 1113 MHz | 1012 MHz | 95 W | 70 °C | `0x0` |
| load, median of 12 s | 1113 MHz | 1012 MHz | 98 W | 70 to 73 °C | `0x0` |
| just after the load | 1113 MHz | 1012 MHz | 47 W | 71 °C | `0x0` |
| 1.5 to 4 s after it, application clock now 1063 MHz | 1063 MHz | 961 MHz | 44 W | 70 °C | `0x1` |
| from 4 s after it | 405 MHz | 835 MHz | 40 W, later 38 W | 70 °C, after 40 s 67 °C | `0x1` |

- The performance state was P0, the memory clock 715 MHz and the link PCIe 3.0 x4 all the time, at idle too.
- Limits from `nvidia-smi`: power 125 to 250 W, slowdown 82 °C, shutdown 85 °C, highest SM clock 1328 MHz.
- `[I]` The high temperature at idle comes from the quiet fan of this machine. Do not compare it.

## 4. Errors and what the driver logs

One thread runs one kernel with one deliberate error. "First" is the result of `cuCtxSynchronize` directly after the launch, "later" the same call 0.3 s after that.

| Case | Instruction | First / later | Kernel log |
|---|---|---|---|
| misaligned store | `st.global.u32` to a buffer + 1 | 0 / 716 | Xid 13 `Misaligned Address`, `0x504648=0xf 0x504650=0x0`; Xid 43 |
| shared memory out of range | `st.shared.u32` to `0x100000` | 700 / 700 | Xid 13 `Out Of Range Address`, `0x504648=0xe 0x504650=0x20`; Xid 43 |
| local memory out of range | `st.local.u32` to `0x7ffffff0` | 0 / 700 | Xid 13 `Out Of Range Address`, `0x504648=0x100000e 0x504650=0x0`; Xid 43 |
| address beyond 49 bits | `st.global.u32` to `0x4000000000000` | 0 / 700 | Xid 13 `Out Of Range Address`, `0x504648=0xe 0x504650=0x0`; Xid 43 |
| trap | `trap` | 719 / 719 | Xid 43 only |
| unmapped write | `st.global.u32` to `0xdeadbe0000` | 700 | Xid 31, `FAULT_PDE ACCESS_TYPE_WRITE` |
| unmapped read | `ld.global.u32` from the same address | 700 | Xid 31, `FAULT_PDE ACCESS_TYPE_READ` |
| unmapped atomic | `atom.global.add.u32` on the same address | 700 | Xid 31, `FAULT_PDE ACCESS_TYPE_ATOMIC` |
| misaligned store on all SMs | the same with 4096 x 64 threads | not recorded | all 28 TPCs, see below; one Xid 43 |

CUDA results: 700 is `CUDA_ERROR_ILLEGAL_ADDRESS`, 716 `CUDA_ERROR_MISALIGNED_ADDRESS`, 719 `CUDA_ERROR_LAUNCH_FAILED`.

**A result of 0 at the first synchronisation does not mean that the kernel was right.** For three of the cases the error came only later.

The line for an unmapped address:

```
MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. Fault is of type FAULT_PDE ACCESS_TYPE_WRITE
```

The registers of a shader error, one block for each TPC at `+ gpc * 0x8000 + tpc * 0x800`:

| Register | Meaning | Values |
|---|---|---|
| `0x504648` | warp error (`GP10X_SM_HWW_WARP_ESR` in `gv100_irq_service.rs`) | `[I]` the low byte is the kind: `0x0e` out of range, `0x0f` misaligned |
| `0x504650` | global error (`GP10X_SM_HWW_GLOBAL_ESR`) | `0x0`, `0x20`, `0x24` |
| `0x504644` | report mask | `0xd3eff2` with the misaligned store |
| `0x50464c` | report mask | `0x17f` with the misaligned store |

- **All SMs at once:** each of the 28 TPCs is logged as `(GPC g, TPC t)`, without an SM number, with `0x504648=0x12a000f 0x504650=0x24` and also as `Physical Multiple Warp Errors`. Most TPCs report a second time, with a warp error of 0 and a global error of still `0x24`. At the end there is one Xid 43.
- **This card** has 5, 4, 4, 5, 5, 5 TPCs in GPC 0 to 5. Another P100 can have them in other places.
- **`trap` on all SMs:** Xid 43 only, CUDA 719.
- After each case a new process could use the card. Nobody reset the card or reloaded the driver.

<details><summary>sm-errors.c, the program for the first eight cases</summary>

Build it with `gcc -O2 sm-errors.c -o sm-errors -ldl` and start it with the name of one case. `ok` is the control without an error.

```c
/* Launches one kernel with one deliberate shader error, prints the CUDA result. Run: ./sm-errors <case> */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define HEAD ".version 6.0\n.target sm_60\n.address_size 64\n.visible .entry k(.param .u64 p) {\n .reg .u64 %rd<8>; .reg .u32 %r<8>; .reg .pred %p<3>;\n ld.param.u64 %rd1, [p];\n"
#define TAIL " ret;\n}\n"
static const struct { const char *name, *ptx; } T[] = {
 {"ok",         HEAD " mov.u32 %r1, 7;\n st.global.u32 [%rd1], %r1;\n" TAIL},
 {"misaligned", HEAD " add.u64 %rd2, %rd1, 1;\n mov.u32 %r1, 7;\n st.global.u32 [%rd2], %r1;\n" TAIL},
 {"trap",       HEAD " trap;\n" TAIL},
 {"shared",     HEAD " mov.u64 %rd2, 0x100000;\n mov.u32 %r1, 7;\n st.shared.u32 [%rd2], %r1;\n" TAIL},
 {"local",      HEAD " mov.u64 %rd2, 0x7ffffff0;\n mov.u32 %r1, 7;\n st.local.u32 [%rd2], %r1;\n" TAIL},
 {"unmapped",   HEAD " mov.u64 %rd2, 0xdeadbe0000;\n mov.u32 %r1, 7;\n st.global.u32 [%rd2], %r1;\n" TAIL},
 {"unmappedrd", HEAD " mov.u64 %rd2, 0xdeadbe0000;\n ld.global.u32 %r1, [%rd2];\n st.global.u32 [%rd1], %r1;\n" TAIL},
 {"unmappedat", HEAD " mov.u64 %rd2, 0xdeadbe0000;\n mov.u32 %r1, 7;\n atom.global.add.u32 %r2, [%rd2], %r1;\n st.global.u32 [%rd1], %r2;\n" TAIL},
 {"beyond49",   HEAD " mov.u64 %rd2, 0x4000000000000;\n mov.u32 %r1, 7;\n st.global.u32 [%rd2], %r1;\n" TAIL},
};
int main(int c, char **v) {
 int i, n = sizeof T / sizeof *T; if (c != 2) return 2;
 for (i = 0; i < n && strcmp(T[i].name, v[1]); i++); if (i == n) return 2;
 alarm(30);
 void *l = dlopen("libcuda.so.1", RTLD_NOW); if (!l) return 2;
#define F(x) int (*x)() = dlsym(l, #x)
 F(cuInit); F(cuDeviceGet); F(cuCtxCreate_v2); F(cuModuleLoadData); F(cuModuleGetFunction); F(cuMemAlloc_v2); F(cuLaunchKernel); F(cuCtxSynchronize); F(cuCtxDestroy_v2);
 int d, r; void *ctx, *m, *f; uint64_t b;
 if ((r = cuInit(0)) || (r = cuDeviceGet(&d, 0)) || (r = cuCtxCreate_v2(&ctx, 0, d)) || (r = cuModuleLoadData(&m, T[i].ptx)) || (r = cuModuleGetFunction(&f, m, "k")) || (r = cuMemAlloc_v2(&b, (size_t)4096))) { printf("%s setup %d\n", v[1], r); return 1; }
 void *a[] = { &b };
 int lr = cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, (void *)0, a, (void *)0), s = cuCtxSynchronize();
 usleep(300000); int s2 = cuCtxSynchronize(); printf("later sync %d | ", s2); printf("%-10s launch %d sync %d destroy %d\n", v[1], lr, s, cuCtxDestroy_v2(ctx)); return 0; }
```

</details>

## 5. The ring for replayable page faults

Registers read through a read-only mapping of BAR0 while `uvm_replayable_fault_test` ran, one sample each 4.2 µs. Names: Nouveau (`nvkm/subdev/fault/gp100.c`), and `pFaultBufferInfo` in `nv_uvm_types.h` of NVIDIA's open-gpu-kernel-modules.

| Register | | Idle after boot |
|---|---|---|
| `0x2a70` | address, low half, bit 0 = on | `0x02000000` |
| `0x2a74` | address, high half | 0 |
| `0x2a78` | size | `0x1200` = 4608 entries |
| `0x2a7c` | GET | 0 |
| `0x2a80` | PUT | 0 |
| `0x2a84` | INFO: bit 0 overflow, 24 write refused, 28 fault while off (`hw_fifo_gp106.h` of nvgpu) | 0 |

| | 64 pages | 8192 pages |
|---|---|---|
| Entries written | 677 (673 to 677 in several runs) | 22629 |
| Times that GET moved | 4 | 106 |
| Largest distance from GET to PUT | 512 | 1567 of 4608 |
| PUT went round the end | once, `0x11ec` to `0x1f` | 5 times, the last one `0x11dd` to `0x15` |
| GET went round the end | once, `0x113f` to `0x3f` | 5 times, the last one `0x11c9` to `0x49` |
| Highest PUT seen | `0x11ec` | `0x11e8` |
| INFO | always 0 | always 0 |

- **Wrap:** both pointers wrap at the size, 4608. No sample had `0x1200` or more.
- **On and off:** the ring was on for about 94 ms of a 64 page test. GET and PUT keep their values when it goes off, and the next run goes on from there.
- **GET follows in batches,** not after each entry.
- **Not shown:** an overflow. INFO stayed 0, so we do not know how stock handles one.

Interrupt words in the same test: `0x140` reads `0x7fffffff` at idle, `0x0` for short times, and `0x7ffffdff` for some of the time while faults are handled. Bit 9 (`0x200`) is the interrupt of this ring (Nouveau, `nvkm/subdev/mc/gp100.c`). `[I]` So the driver masks only that bit while it empties the ring.

## 6. Compute preemption

### Method

- **Long kernel:** 448 blocks of 256 threads, that is 8 blocks on each of 56 SMs and 2048 threads on each SM. This fills all warp slots. Each thread runs a fixed number of steps of a random number generator and keeps one word in shared memory.
- **Silence of an SM:** after each 64 steps, one thread of **every** warp writes the global timer of the GPU to a cell of its SM. If the cell is more than 20 µs old, no warp of this SM got through 64 steps in that time. This is recorded. Gaps of a single block mean nothing: the blocks of an SM take turns, and each block had more than 6000 gaps above 50 µs with no other process on the card.
- **Small kernel:** one thread that writes the global timer. A second process starts it each 50 ms and waits for its end. The latency is the host time for both.
- **Rule:** the result is "shown" only if all blocks are resident together for more than 2.5 s, with 8 on each SM, and at least 95 % of 20 or more small kernels ran inside a silence that **all** SMs share. Such silences must fill less than 1 % of the time when the long kernel runs alone. All threads must have the right final value.

### Result

| Test | Small kernels | Median | 95 % | Maximum |
|---|---|---|---|---|
| alone, before | 40 | 0.026 ms | 0.040 ms | 0.112 ms |
| other process, long kernel resident | 56 | 0.247 ms | 0.272 ms | 0.296 ms |
| alone, after | 40 | 0.026 ms | 0.121 ms | 0.126 ms |

- **Long kernel:** all 448 blocks were resident together for 2904 ms. No block changed its SM.
- **Silences:** each of the 56 small kernels ran inside a silence of all 56 SMs, 449 to 469 µs long. There were exactly 56 such silences, 0.89 % of the time.
- **Control, long kernel alone:** 2882 ms, no silence on any SM.
- **Control, all slots full, same process:** the small kernel waited 936 ms, to the end of the long kernel.
- **Control, one block, same process:** the small kernel took 0.041 ms and ran beside the long one.
- **State after the switches:** all 114,688 threads had the right final value, in the test and in the control alone. That covers integer registers and shared memory.
- An earlier run with another rule gave the same picture: 56 small kernels, median 0.239 ms, no wrong thread.

`[I]` No slot was free, no block ended and no warp made progress while the small kernel ran. So stock stopped the long kernel in the middle and continued it.

**Not shown.** That floating point, predicates and local memory are right after a switch. How the driver and the hardware do it. That nvdriver does the same.

The [V100 baseline](FIELD-REPORT-v100-sxm2-stock-baseline.md) has the same test idea with another rule: 0.62 ms median there, with pauses of 479 to 551 µs.

<details><summary>All 56 small kernels during the long kernel (CSV)</summary>

`gpu_time_ms` is the GPU time after the start of the first block.

```csv
small_kernel,gpu_time_ms,latency_ms,resident,sms_silent,silence_of_all_us
1,30.3,0.26,1,56,457.7
2,80.4,0.249,1,56,466.9
3,130.5,0.244,1,56,457.7
4,180.5,0.254,1,56,465.9
5,230.6,0.25,1,56,463.9
6,280.7,0.244,1,56,449.5
7,330.7,0.25,1,56,464.9
8,380.8,0.248,1,56,460.8
9,430.9,0.251,1,56,468.0
10,481.0,0.296,1,56,466.9
11,531.0,0.276,1,56,463.9
12,581.1,0.257,1,56,460.8
13,631.2,0.25,1,56,469.0
14,681.2,0.243,1,56,458.8
15,731.3,0.246,1,56,461.8
16,781.4,0.244,1,56,458.8
17,831.4,0.245,1,56,462.8
18,881.5,0.254,1,56,464.9
19,931.6,0.245,1,56,462.8
20,981.6,0.246,1,56,464.9
21,1031.7,0.244,1,56,461.8
22,1081.8,0.251,1,56,463.9
23,1131.8,0.244,1,56,459.8
24,1181.9,0.247,1,56,461.8
25,1232.2,0.24,1,56,455.7
26,1282.3,0.245,1,56,461.8
27,1332.4,0.242,1,56,459.8
28,1382.5,0.246,1,56,460.8
29,1432.5,0.244,1,56,457.7
30,1482.6,0.257,1,56,464.9
31,1532.7,0.25,1,56,458.8
32,1582.7,0.251,1,56,453.6
33,1632.8,0.247,1,56,461.8
34,1682.9,0.246,1,56,460.8
35,1732.9,0.244,1,56,457.7
36,1783.0,0.247,1,56,463.9
37,1833.1,0.258,1,56,461.8
38,1883.5,0.251,1,56,460.8
39,1933.6,0.25,1,56,464.9
40,1983.6,0.248,1,56,460.8
41,2033.7,0.245,1,56,457.7
42,2083.8,0.244,1,56,461.8
43,2133.8,0.242,1,56,463.9
44,2184.0,0.272,1,56,463.9
45,2234.0,0.249,1,56,469.0
46,2284.1,0.255,1,56,463.9
47,2334.1,0.247,1,56,461.8
48,2384.2,0.245,1,56,456.7
49,2434.6,0.246,1,56,463.9
50,2484.7,0.25,1,56,461.8
51,2535.0,0.245,1,56,459.8
52,2585.0,0.251,1,56,460.8
53,2635.1,0.246,1,56,463.9
54,2685.2,0.254,1,56,464.9
55,2735.2,0.251,1,56,466.9
56,2785.3,0.242,1,56,460.8
```

</details>

<details><summary>preempt_test.py</summary>

It needs only Python 3 and `libcuda`, and about 12 s on the card. Start `python3 preempt_test.py --csv preempt.csv` with one visible card. Exit 0 is "shown", 3 is "inconclusive". With simulated data that must fail (no silences, one SM without a silence, one SM without blocks, one wrong thread, common silences also without a second process, more silences than room for them) the evaluation gives "inconclusive".

```python
#!/usr/bin/env python3
"""Does the driver stop a compute kernel in the middle, run another process and continue it?

usage: preempt_test.py [--csv FILE]     about 10 s of GPU work in all, needs libcuda only
       preempt_test.py --ptx            print the PTX and exit (no GPU)

Long kernel: 8 blocks of 256 threads per SM, so none of the 64 warp slots of an SM is free. Every thread runs a fixed
number of steps of a linear congruential generator. After each 64 steps one thread of EVERY warp reads the GPU's global
timer and puts it into a cell of its SM (atomic maximum). If the cell was more than 20 us old, no warp of this SM had
got through 64 steps in that time: a silence of the SM, which is recorded.
Small kernel: one thread that writes the global timer, started by a second process every 50 ms.
"shown" needs all of these: 8 blocks on every SM, resident together for more than 2.5 s; at least 20 small kernels in
that time, 95 % of them inside a silence of ALL SMs; such silences fill less than 1 % of the time when the long kernel
runs alone; every silence recorded; and the right final value in every thread (computed on the host).
"""
import bisect, ctypes as C, json, signal, statistics, subprocess, sys, time

THREADS, STEPS, QUIET_NS = 256, 64, 20000
BLOCK, CELL, CELLS = 32, 131072, 256                # bytes per block, bytes per SM, room for this many SM numbers
PAIRS = CELL // 16 - 1                              # silences per SM: the first 16 bytes hold the last time and the count
A, B, M = 1664525, 1013904223, 0xFFFFFFFF
PTX = """.version 5.0
.target sm_50
.address_size 64
.visible .entry stamp(.param .u64 out)
{
 .reg .b64 %rd<3>;
 ld.param.u64 %rd1,[out]; mov.u64 %rd2,%globaltimer; st.global.u64 [%rd1],%rd2; ret;
}
.visible .entry hold(.param .u64 rec, .param .u64 cells, .param .u64 res, .param .u32 rounds)
{
 .reg .pred %p<6>; .reg .b32 %r<12>; .reg .b64 %rd<11>;
 .shared .align 4 .b8 sh[1024];
 ld.param.u64 %rd1,[rec]; ld.param.u64 %rd2,[res]; ld.param.u64 %rd3,[cells]; ld.param.u32 %r1,[rounds];
 mov.u32 %r2,%tid.x; mov.u32 %r3,%ctaid.x; shl.b32 %r4,%r3,8; add.u32 %r4,%r4,%r2;
 mul.wide.u32 %rd4,%r3,32; add.u64 %rd1,%rd1,%rd4; mul.wide.u32 %rd4,%r4,4; add.u64 %rd2,%rd2,%rd4;
 mov.u64 %rd4,sh; mul.wide.u32 %rd5,%r2,4; add.u64 %rd5,%rd4,%rd5; not.b32 %r5,%r4; st.shared.u32 [%rd5],%r5;
 setp.eq.u32 %p5,%r2,0; and.b32 %r6,%r2,31; setp.eq.u32 %p1,%r6,0; mov.u32 %r7,%r4;
 bar.sync 0;
 @!%p1 bra L;
 mov.u32 %r9,%smid; and.b32 %r9,%r9,255; mul.wide.u32 %rd10,%r9,131072; add.u64 %rd10,%rd3,%rd10;
 mov.u64 %rd7,%globaltimer; atom.global.max.u64 %rd6,[%rd10],%rd7;
 @!%p5 bra L;
 st.global.u64 [%rd1],%rd7; st.global.u32 [%rd1+16],%r9;
L:
""" + f" mad.lo.u32 %r7,%r7,{A},{B};\n" * STEPS + f"""
 @!%p1 bra N;
 mov.u32 %r9,%smid; and.b32 %r9,%r9,255; mul.wide.u32 %rd10,%r9,{CELL}; add.u64 %rd10,%rd3,%rd10;
 mov.u64 %rd7,%globaltimer; atom.global.max.u64 %rd6,[%rd10],%rd7;
 sub.s64 %rd8,%rd7,%rd6; setp.le.s64 %p2,%rd8,{QUIET_NS};
 @%p2 bra N;
 atom.global.add.u32 %r8,[%rd10+8],1; setp.ge.u32 %p3,%r8,{PAIRS};
 @%p3 bra N;
 mul.wide.u32 %rd9,%r8,16; add.u64 %rd9,%rd10,%rd9; st.global.u64 [%rd9+16],%rd6; st.global.u64 [%rd9+24],%rd7;
N:
 sub.u32 %r1,%r1,1; setp.ne.u32 %p4,%r1,0;
 @%p4 bra L;
 @!%p5 bra Q;
 st.global.u64 [%rd1+8],%rd7; st.global.u32 [%rd1+24],%r9;
Q:
 bar.sync 0;
 add.u32 %r10,%r2,1; and.b32 %r10,%r10,255; mul.wide.u32 %rd5,%r10,4; add.u64 %rd5,%rd4,%rd5;
 ld.shared.u32 %r11,[%rd5]; xor.b32 %r7,%r7,%r11; st.global.u32 [%rd2],%r7; ret;
}}
"""


def jump(rounds):
    """(a, b) with x -> a * x + b for 64 * rounds steps of the generator at once."""
    a, b, ra, rb, n = A, B, 1, 0, STEPS * rounds
    while n:
        if n & 1:
            ra, rb = ra * a & M, (rb * a + b) & M
        a, b, n = a * a & M, (b * a + b) & M, n >> 1
    return ra, rb


def expected(index, a, b):
    """The final value of thread `index`: its generator, xor the word that its neighbour left in shared memory."""
    return (index * a + b & M) ^ (~((index & ~255) | (index + 1 & 255)) & M)


class Gpu:
    def __init__(self):
        self.cu = C.CDLL("libcuda.so.1")
        self.do("cuInit", 0)
        dev, ctx, mod, n = C.c_int(), C.c_void_p(), C.c_void_p(), C.c_int()
        self.do("cuDeviceGet", C.byref(dev), 0)
        self.do("cuDeviceGetAttribute", C.byref(n), 16, dev)            # 16: number of SMs
        self.sms = n.value
        self.do("cuCtxCreate_v2", C.byref(ctx), 1, dev)                 # 1: spin while waiting
        self.do("cuModuleLoadData", C.byref(mod), PTX.encode())
        self.fn = {}
        for name in ("stamp", "hold"):
            self.fn[name] = C.c_void_p()
            self.do("cuModuleGetFunction", C.byref(self.fn[name]), mod, name.encode())
        self.do("cuFuncGetAttribute", C.byref(n), 4, self.fn["hold"])   # 4: registers per thread
        self.regs = n.value

    def do(self, name, *args):
        r = getattr(self.cu, name)(*args)
        if r:
            sys.exit(f"{name} failed: CUresult {r}")

    def alloc(self, size):
        p = C.c_uint64()
        self.do("cuMemAlloc_v2", C.byref(p), C.c_size_t(size))
        self.do("cuMemsetD8_v2", p, C.c_ubyte(0), C.c_size_t(size))
        return p

    def read(self, ptr, ctype, count):
        out = (ctype * count)()
        self.do("cuMemcpyDtoH_v2", out, ptr, C.c_size_t(C.sizeof(out)))
        return list(out)

    def stream(self):
        s = C.c_void_p()
        self.do("cuStreamCreate", C.byref(s), 0)
        return s

    def launch(self, name, blocks, threads, stream, *params):
        args = (C.c_void_p * len(params))(*[C.cast(C.pointer(p), C.c_void_p) for p in params])
        self.do("cuLaunchKernel", self.fn[name], blocks, 1, 1, threads, 1, 1, 0, stream, args, None)


class Long:
    """One long kernel: launch() returns at once, result() waits for it and reads the records."""
    def __init__(self, gpu, blocks):
        self.gpu, self.blocks, self.s = gpu, blocks, gpu.stream()
        self.sizes = blocks * BLOCK, CELLS * CELL, blocks * THREADS * 4
        self.buffers = [gpu.alloc(size) for size in self.sizes]

    def launch(self, rounds):
        for p, size in zip(self.buffers, self.sizes):
            self.gpu.do("cuMemsetD8_v2", p, C.c_ubyte(0), C.c_size_t(size))
        self.rounds = rounds
        self.gpu.launch("hold", self.blocks, THREADS, self.s, *self.buffers, C.c_uint32(rounds))

    def result(self):
        """Blocks as (start, end, SM at the start, SM at the end), silences of each SM, silences lost, wrong threads."""
        self.gpu.do("cuStreamSynchronize", self.s)
        rec, cells, res = self.buffers
        w = self.gpu.read(rec, C.c_uint64, self.blocks * BLOCK // 8)
        blocks, quiet, lost = [tuple(w[i:i + 4]) for i in range(0, len(w), 4)], {}, 0
        for sm in sorted({b[2] for b in blocks} | {b[3] for b in blocks}):
            c = self.gpu.read(C.c_uint64(cells.value + sm * CELL), C.c_uint64, CELL // 8)
            n = min(c[1], PAIRS)
            lost += c[1] - n
            quiet[sm] = sorted(zip(c[2:2 + 2 * n:2], c[3:3 + 2 * n:2]))
        a, b = jump(self.rounds)
        got = self.gpu.read(res, C.c_uint32, self.blocks * THREADS)
        return blocks, quiet, lost, sum(v != expected(i, a, b) for i, v in enumerate(got))


def overlap(x, y):
    """The times that are in an interval of both sorted lists."""
    out, ends = [], [e for _, e in y]
    for a, b in x:
        k = bisect.bisect_right(ends, a)
        while k < len(y) and y[k][0] < b:
            out.append((max(a, y[k][0]), min(b, y[k][1])))
            k += 1
    return out


def evaluate(blocks, quiet, lost, wrong, sms, small=()):
    """small: [(GPU time, latency in ms)]. Returns the summary and one row for each small kernel."""
    per_sm = {}
    for b in blocks:
        per_sm[b[2]] = per_sm.get(b[2], 0) + 1
    first, start, end = min(b[0] for b in blocks), max(b[0] for b in blocks), min(b[1] for b in blocks)
    together = max(end - start, 1)
    silent = [(start, end)]                                             # silences of all SMs at the same time, all blocks resident
    for sm in per_sm:
        silent = overlap(silent, quiet[sm])
    rows, used = [], set()
    for t, latency in small:
        hit = [k for k, (a, b) in enumerate(silent) if a <= t <= b]
        used.update(hit)
        rows.append({"gpu_time_ms": round((t - first) / 1e6, 1), "latency_ms": round(latency, 3), "resident": start < t < end,
                     "sms_silent": sum(any(a <= t <= b for a, b in quiet[sm]) for sm in per_sm),
                     "silence_of_all_us": round((silent[hit[0]][1] - silent[hit[0]][0]) / 1000, 1) if hit else 0})
    during = [r for r in rows if r["resident"]]
    return {"blocks": len(blocks), "sms": len(per_sm), "eight_on_every_sm": len(per_sm) == sms and set(per_sm.values()) == {8},
            "blocks_that_changed_sm": sum(b[2] != b[3] for b in blocks), "start_spread_us": (start - first) / 1000,
            "resident_together_ms": round(together / 1e6, 1), "small_kernels_during": len(during),
            "inside_a_silence_of_all_sms": sum(r["silence_of_all_us"] > 0 for r in during), "small_kernels_outside": len(rows) - len(during),
            "silences_per_sm": [min(map(len, quiet.values())), max(map(len, quiet.values()))], "silences_not_recorded": lost,
            "silences_of_all_sms": len(silent), "without_a_small_kernel": len(silent) - len(used),
            "share_of_the_time_percent": round(100 * sum(b - a for a, b in silent) / together, 3), "threads_wrong": wrong}, rows


def verdict(alone, test):
    shown = (test["eight_on_every_sm"] and test["resident_together_ms"] > 2500 and test["small_kernels_during"] >= 20
             and test["inside_a_silence_of_all_sms"] >= 0.95 * test["small_kernels_during"]
             and alone["eight_on_every_sm"] and alone["share_of_the_time_percent"] < 1
             and not any(x[k] for x in (alone, test) for k in ("silences_not_recorded", "threads_wrong")))
    return "shown" if shown else "inconclusive"


def spread(ms):
    ms = sorted(ms)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3), "p95_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 3), "max_ms": round(ms[-1], 3)}


def small_kernels(gpu, stream, out, n, period):
    latency = []
    for i in range(n):
        t0 = time.perf_counter()
        gpu.launch("stamp", 1, 1, stream, C.c_uint64(out.value + 8 * i))
        gpu.do("cuStreamSynchronize", stream)
        t1 = time.perf_counter()
        latency.append((t1 - t0) * 1000)
        time.sleep(max(0, period - (t1 - t0)))
    return list(zip(gpu.read(out, C.c_uint64, n), latency))


def probe():
    """The second process: for each line "count period" on stdin it runs that many small kernels and answers with one line."""
    gpu = Gpu()
    stream, out = gpu.stream(), gpu.alloc(8 * 256)
    small_kernels(gpu, stream, out, 5, 0)
    print("ready", flush=True)
    for line in sys.stdin:
        n, period = line.split()
        print(json.dumps(small_kernels(gpu, stream, out, int(n), float(period))), flush=True)


def main():
    csv = sys.argv[2] if sys.argv[1:2] == ["--csv"] else None
    child = subprocess.Popen([sys.executable, __file__, "--probe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(n, period):
        child.stdin.write(f"{n} {period}\n")
        child.stdin.flush()

    def answer():
        line = child.stdout.readline()
        return [tuple(x) for x in json.loads(line)] if line else sys.exit("the second process ended")

    try:
        gpu = Gpu()
        if child.stdout.readline().strip() != "ready":
            sys.exit("the second process did not start")
        long, out = Long(gpu, 8 * gpu.sms), {"sms": gpu.sms, "registers_per_thread": gpu.regs}
        for rounds in (2000, 20000):                                    # how long is a round? The second run counts
            long.launch(rounds)
            blocks, _, _, wrong = long.result()
        ns = (max(b[1] for b in blocks) - min(b[0] for b in blocks)) / rounds
        rounds = lambda seconds: max(1, min(5_000_000, int(seconds * 1e9 / max(ns, 1))))
        out.update(round_ns=round(ns), calibration_threads_wrong=wrong)
        ask(40, 0.02)
        out["other_process_alone_before"] = spread([x[1] for x in answer()])
        long.launch(rounds(3.2))                                        # nobody else: are there silences without a second process?
        alone, _ = evaluate(*long.result(), gpu.sms)
        out["long_kernel_alone"] = {k: v for k, v in alone.items() if "small_kernel" not in k and k != "inside_a_silence_of_all_sms"}
        long.launch(rounds(3.2))
        time.sleep(0.03)
        ask(56, 0.05)
        result = long.result()
        test, rows = evaluate(*result, gpu.sms, answer())
        out["verdict"], out["test"] = verdict(alone, test), test
        during = [r for r in rows if r["resident"]]
        if during:
            out["other_process_during_long_kernel"] = spread([r["latency_ms"] for r in during])
            length = [r["silence_of_all_us"] for r in during]
            out["silence_of_all_us"] = [min(length), statistics.median(length), max(length)]
        ask(40, 0.02)
        out["other_process_alone_after"] = spread([x[1] for x in answer()])
        stream, stamp = gpu.stream(), gpu.alloc(8)                      # controls: the small kernel in the SAME process
        for name, kernel, seconds in (("same_process_all_slots_full", long, 1.0), ("same_process_one_block", Long(gpu, 1), 1.0)):
            kernel.launch(rounds(seconds))
            time.sleep(0.03)
            (t, latency), = small_kernels(gpu, stream, stamp, 1, 0)
            blocks, _, _, wrong = kernel.result()
            first, last = min(b[0] for b in blocks), min(b[1] for b in blocks)
            out[name] = {"latency_ms": round(latency, 3), "small_kernel_at_ms": round((t - first) / 1e6, 3), "first_block_ends_at_ms": round((last - first) / 1e6, 3),
                         "ran_beside_the_long_kernel": first < t < last, "threads_wrong": wrong}
        if csv:
            with open(csv, "w") as f:
                f.write("small_kernel," + ",".join(rows[0]) + "\n")
                f.writelines(f"{i + 1}," + ",".join(str(int(v) if v is True or v is False else v) for v in r.values()) + "\n" for i, r in enumerate(rows))
        print(json.dumps(out))
        return 0 if out["verdict"] == "shown" else 3
    finally:
        child.stdin.close()
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()


if __name__ == "__main__":
    if sys.argv[1:] == ["--ptx"]:
        print(PTX)
        sys.exit()
    signal.alarm(90)                                                    # an end for both processes if a wait in CUDA hangs
    sys.exit(probe() if sys.argv[1:] == ["--probe"] else main())
```

</details>

## 7. Limits

- One card, one VBIOS, one driver version, one session.
- Not covered: two cards and copies between them, P100 SXM2 with NVLink, P100 PCIe 12 GB, graphics, display and video, ECC errors, MPS.
- The default application clock (1189 MHz), the highest clock (1328 MHz) and an x16 slot were not measured. The highest power in the clock record was 99 W.
- Errors: only the cases above, each once. Recovery of a program that runs beside the faulty one was not measured.
- None of these programs ran with nvdriver on this card for this report.
