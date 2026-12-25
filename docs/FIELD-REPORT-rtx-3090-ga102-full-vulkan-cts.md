# Field report: GeForce RTX 3090 (GA102), full Vulkan CTS against stock

- **Date:** 2026-12-24 to 2026-12-25
- **GPU:** GeForce RTX 3090 (GA102, `10de:2204`), 24 GiB, 256 MiB BAR1
- **Setup:** bare metal. The card is in a Thunderbolt eGPU enclosure on a laptop. The laptop's own GPU drives the display.
- **OS:** Omarchy (Arch), kernel 7.3.10
- **nvdriver:** `master` `230258ee`. `nvidia_rs` and `nvidia_rs_modeset` are loaded from the build tree with `ga10x_gsp=1 runtime_engines=1 driver_version=620.85.02 uvm_sysfs_compat=1`. GSP-RM is 580.178.04 and userspace is 620.85.02. `nvidia_drm` is not loaded, and the tests run offscreen.
- **Stock baseline:** the 620.85.02 kernel modules with the same 620.85.02 userspace, on the same card, under the same kernel.
- **CTS:** Vulkan CTS 1.4.7.2, `vk-default` mustpass, run with deqp-runner 0.24.0. Settings: `--fraction 100`, fraction starts 1 to 100, 4 jobs, a 60 s timeout per test. Each test belongs to one slice and can be retried. Each of the 100 slices runs on a fresh load of the driver, and stock and nvdriver run the same slices.

Everything below was observed on physical hardware unless it says otherwise.

## Totals

| | Pass | Fail | Crash | Timeout | Flake | Warn | Skip |
|---|---:|---:|---:|---:|---:|---:|---:|
| nvdriver | 1,187,430 | 39 | 3 | 6 | 11 | 3 | 505,350 |
| stock 620.85.02 | 1,187,448 | 21 | 6 | 2 | 10 | 4 | 505,351 |

- Both rows cover 1,692,842 cases. Stock records 18 more passes in total.
- The failure counts below combine Fail, Crash and Timeout: 48 on nvdriver and 29 on stock.
- 29 cases fail on both drivers.
- No case fails on stock alone.
- The kernel taint stayed at its starting value through all 200 slice runs. There was no oops, and every unload was clean.
- The Xid 31 and Xid 109 entries in the logs come from CTS cases that fault the GPU on purpose (`postmortem.*`, `shader_abort.*`). Stock logs the same Xids for them.

## The 19 cases that fail on nvdriver only

| Count | Case | nvdriver | stock | Cause |
|---:|---|---|---|---|
| 16 | `video.encode.h264/h265.feedback2_qp_average_min_max_*` and `feedback2_qp_with_quantization_map_*` | Fail | Pass (1 Flake) | The known encode QP feedback gap (#2518). The fix depends on #2004. |
| 1 | `query_pool.statistics_query.host_query_reset.vertex_shader_invocations.secondary.64bits_triangle_list_with_adjacency_clear_depth` | Fail | Flake | Flaky on stock as well; stock retried it in this run. |
| 1 | `memory.allocation.basic.size_4KiB.reverse.count_4000` | Timeout (60.06 s) | Skip (59.5 s) | Timing edge: the case runs for almost the whole 60 s limit on both drivers. |
| 1 | `postmortem.device_fault.with_fault_base.async_query` | Fail | Pass | Timing-sensitive (see below). |

### `device_fault.with_fault_base.async_query`

The case:
1. A second thread polls `vkGetDeviceFaultReportsKHR` in a loop.
2. Meanwhile the main thread forces an MMU fault and gets `VK_ERROR_DEVICE_LOST`.
3. The case passes if the polling thread sees a report within the next three waits.

Results:

| Driver | Run | `with_fault_base.async_query` | `with_fault_waitidle.async_query` |
|---|---|---:|---:|
| nvdriver | plain | 7/10 | 10/10 |
| stock | plain | 10/10 | 10/10 |
| stock | under an `LD_PRELOAD` ioctl recorder | 1/3 | not run |

- **The fault itself:** in every run, passing or failing, the MMU fault, Xid 31 and GSP-RM's RC_TRIGGERED all arrive, and the main thread gets `VK_ERROR_DEVICE_LOST`.
- **The ioctls:** a passing run and a failing run make the same 3,463 ioctls. The polling thread makes no ioctl at all.
- **Timing of the kernel path:** a build that timestamps each step of nvdriver's RC path showed the same timeline in all 20 runs:
  1. RC_TRIGGERED arrives about 2.4 ms after MMU_FAULT_QUEUED and is handled in the interrupt-side event pass.
  2. The channel's error-context listeners are woken in stock's order and with stock's values. Stock does the same through `krcErrorSendEventNotificationsCtxDma_FWCLIENT`, which calls `notifyEvents(..., 0, 0, ..., NV_OS_WRITE_THEN_AWAKEN)` (`kernel_rc_notification.c:428`, 580.178.04).
  3. The Vulkan driver reads the event data within about 0.1 ms.

  Passing and failing runs did not differ on the kernel side.
- **Interpretation:** a userspace timing race could explain the results. The case failed in 3 of 10 plain nvdriver runs and 2 of 3 instrumented stock runs. The traces do not establish where the timing difference originates.

## The 29 cases that fail on both drivers

| Count | Group |
|---:|---|
| 5 | `draw.dynamic_rendering.complete_secondary_cmd_buff` |
| 3 | `renderpasses.dynamic_rendering.partial_secondary_cmd_buff` |
| 3 | `renderpasses.dynamic_rendering.primary_cmd_buff` |
| 3 | `ycbcr.copy.r12x4_unorm_pack16` |
| 2 | `draw.dynamic_rendering.partial_secondary_cmd_buff` |
| 2 | `ycbcr.copy.r12x4g12x4_unorm_2pack16` |
| 2 | `ycbcr.copy.r10x6_unorm_pack16` |
| 1 | `ycbcr.copy.r10x6g10x6_unorm_2pack16` |
| 5 | `shader_abort.*` (`basic_termination`, `empty_message`, `large_buffer`, `large_constant`, `max_message_size`) |
| 1 | `query_pool.statistics_query.host_query_reset` |
| 1 | `renderpasses.renderpass1.suballocation` |
| 1 | `renderpasses.renderpass2.suballocation` |

## Other checks on the same card and build

- **CUDA smoke** (`GA10X_CUDA_SMOKE_PASS`): passed at every load.
- **Cross-process CUDA IPC:** 30/30 rounds, on nvdriver and on stock. In each round the parent allocates 64 MiB, sends the memory and event handles to a freshly started child, and checks every word the child's kernel incremented.
- **External memory and synchronisation:** dEQP-VK `api.external.memory.*`, `api.external.semaphore.*`, `api.external.fence.*` and `synchronization*.cross_instance.*`. No failures, the same as stock.

## Not tested

Display (no `nvidia_drm`), suspend and resume, multi-GPU, and OpenGL CTS.

## Hygiene

This report holds no hostnames, user names, local paths, GPU UUIDs, serials, PCI bus addresses or network addresses. Per-test logs, kernel logs and ioctl recordings stayed on the test machine.
