## Benchmark

**A** · nvidia 580.196.07 NVIDIA GeForce GTX 1650 (turing, compute 7.5, 3710 MiB, 10de:1f82)  
Benchmark tool 3  
Module version 580.196.07 · Ubuntu 24.04 · kernel 6.8.0-155-generic · CUDA driver API 13000  
persistence enabled, nvidia-persistenced not running, initial GPU state initialized  
Run settings · `python3 tools/driver_bench.py run --reps 10 --llm --llm-backend cuda` · timeouts 120 s per test, 3600 s per LLM backend.

**B** · nvidia_rs 580.196.07 NVIDIA GeForce GTX 1650 (turing, compute 7.5, 3840 MiB, 10de:1f82)  
Benchmark tool 3  
Module version 0.3.2 · Ubuntu 24.04 · kernel 6.8.0-155-generic · CUDA driver API 13000  
persistence disabled, nvidia-persistenced not running, initial GPU state unknown  
Run settings · `python3 tools/driver_bench.py run --reps 10 --llm --llm-backend cuda` · timeouts 120 s per test, 3600 s per LLM backend.

A = nvidia 580.196.07 NVIDIA GeForce GTX 1650  
B = nvidia_rs 580.196.07 NVIDIA GeForce GTX 1650

**Verdicts** · 12 better / 1 worse / 27 within noise / 6 unavailable

**Largest regressions** · vram_1024_mib_alloc_us (40.111×)  
**Largest improvements** · managed_gpu_first_touch_pages_per_s (21.369×), vram_3072_mib_free_us (0.149×), vram_1024_mib_free_us (0.154×), managed_cpu_readback_us (0.226×), init_us [1] (0.296×)

Values are median (p95). Ratio is B/A. Minimum effect is 5%.

Bracketed numbers point to notes below the tables.

Unavailable includes missing, skipped, partial and non-comparable metrics.

### Startup

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| init_us [1] | 35.9 ms (p95 79.7 ms) | 10.6 ms (p95 21.8 ms) | 0.296× | better |
| init_first_context_us [1] | 146 ms (p95 211 ms) | 99.7 ms (p95 133 ms) | 0.684× | within noise |
| module_unload_us | skipped (probe user_skipped) | skipped (probe user_skipped) | — | unavailable |
| module_load_us | skipped (probe user_skipped) | skipped (probe user_skipped) | — | unavailable |

### Contexts

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| warm_context_create_us | 90.6 ms (p95 95.5 ms) | 74.2 ms (p95 87.1 ms) | 0.819× | better |
| warm_context_destroy_us | 67.4 ms (p95 70.7 ms) | 56.2 ms (p95 63.3 ms) | 0.834× | better |
| warm_context_cycle_us | 159 ms (p95 163 ms) | 133 ms (p95 149 ms) | 0.837× | better |
| context_2_create_us | 96.8 ms (p95 104 ms) | 66.8 ms (p95 76.9 ms) | 0.691× | better |
| context_3_create_us | 106 ms (p95 120 ms) | 71.3 ms (p95 96.9 ms) | 0.672× | better |
| context_after_free_us | 95.2 ms (p95 105 ms) | 72.8 ms (p95 80.8 ms, 5/10) | 0.764× | partial |

### VRAM alloc

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| vram_64_mib_alloc_us | 95.7 us (p95 112 us) | 67.8 us (p95 156 us) | 0.708× | within noise |
| vram_64_mib_first_touch_us | 1.14 ms (p95 1.23 ms) | 1.08 ms (p95 1.16 ms) | 0.953× | within noise |
| vram_64_mib_alloc_and_touch_us | 1.23 ms (p95 1.32 ms) | 1.15 ms (p95 1.27 ms) | 0.936× | within noise |
| vram_64_mib_free_us | 119 us (p95 143 us) | 95 us (p95 128 us) | 0.795× | within noise |
| vram_1024_mib_alloc_us | 209 us (p95 27 ms) | 8.39 ms (p95 9.3 ms) | 40.111× | worse |
| vram_1024_mib_first_touch_us | 14 ms (p95 14 ms) | 14 ms (p95 14.3 ms) | 1.004× | within noise |
| vram_1024_mib_alloc_and_touch_us | 14.2 ms (p95 41 ms) | 22.4 ms (p95 23.4 ms) | 1.579× | within noise |
| vram_1024_mib_free_us | 979 us (p95 1.45 ms) | 151 us (p95 189 us) | 0.154× | better |
| vram_3072_mib_alloc_us | 61.2 ms (p95 61.6 ms) | 59 ms (p95 59.1 ms) | 0.963× | within noise |
| vram_3072_mib_first_touch_us | 27.9 ms (p95 28 ms) | 27.8 ms (p95 28 ms) | 0.997× | within noise |
| vram_3072_mib_alloc_and_touch_us | 89.1 ms (p95 89.4 ms) | 86.7 ms (p95 87 ms) | 0.973× | within noise |
| vram_3072_mib_free_us | 1.65 ms (p95 1.97 ms) | 246 us (p95 284 us) | 0.149× | better |

### Contention

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| small_alloc_idle_us | 67.9 us (p95 98.5 us) | 31.4 us (p95 38.3 us) | 0.463× | better |
| small_alloc_contended_us | 7.62 ms (p95 9.64 ms) | 3.7 ms (p95 3.84 ms) | 0.486× | better |

### Transfers

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| pinned_h2d_gbps | 11 GB/s (p95 11.5 GB/s) | 10.4 GB/s (p95 11.1 GB/s) | 0.947× | within noise |
| pinned_d2h_gbps | 10.9 GB/s (p95 11.4 GB/s) | 10.4 GB/s (p95 11.7 GB/s) | 0.953× | within noise |
| pageable_h2d_gbps | 6.88 GB/s (p95 7.32 GB/s) | 6.32 GB/s (p95 7.03 GB/s) | 0.919× | within noise |
| pageable_d2h_gbps | 7.63 GB/s (p95 8.46 GB/s) | 8.17 GB/s (p95 8.73 GB/s) | 1.071× | within noise |
| d2d_gbps | 41 GB/s (p95 46.6 GB/s) | 39.1 GB/s (p95 46.8 GB/s) | 0.955× | within noise |
| host_register_us | 1.68 ms (p95 1.89 ms) | 1.55 ms (p95 2.02 ms) | 0.923× | within noise |

### Mapped/BAR1

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| mapped_host_get_pointer_us | 17.1 us (p95 20.2 us) | 17.1 us (p95 19.1 us) | 0.997× | within noise |
| mapped_host_gpu_read_gbps | 8.69 GB/s (p95 9.88 GB/s) | 8.62 GB/s (p95 9.49 GB/s) | 0.992× | within noise |
| mapped_host_gpu_write_gbps | 9 GB/s (p95 10.7 GB/s) | 8.99 GB/s (p95 11 GB/s) | 0.999× | within noise |
| bar1_cpu_read_gbps | skipped (BAR1 DMA-BUF mmap not supported by this CUDA/driver) | skipped (BAR1 DMA-BUF mmap not supported by this CUDA/driver) | — | unavailable |
| bar1_cpu_write_gbps | skipped (BAR1 DMA-BUF mmap not supported by this CUDA/driver) | skipped (BAR1 DMA-BUF mmap not supported by this CUDA/driver) | — | unavailable |

### Managed memory

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| managed_gpu_first_touch_pages_per_s | 1.19 M pages/s (p95 1.25 M pages/s) | 25.4 M pages/s (p95 38.3 M pages/s) | 21.369× | better |
| managed_cpu_readback_us | 11.3 ms (p95 13.6 ms) | 2.56 ms (p95 3.1 ms) | 0.226× | better |

### Sync/launch

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| empty_stream_event_sync_us | 3.64 us (p95 6.16 us) | 4.37 us (p95 16 us) | 1.201× | within noise |
| empty_kernel_submit_us | 9.04 us (p95 24.4 us) | 9.02 us (p95 22.1 us) | 0.997× | within noise |
| empty_kernel_launch_and_sync_us | 12.2 us (p95 28.2 us) | 12.2 us (p95 38.3 us) | 0.999× | within noise |

### Tools

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| smi_wall_us [1] | 140 ms (p95 165 ms) | 165 ms (p95 165 ms) | 1.179× | within noise |
| vulkan_wall_us [1] | 115 ms (p95 566 ms) | 114 ms (p95 767 ms) | 0.999× | within noise |

### LLM

| Metric | A | B | Ratio | Verdict |
| --- | ---: | ---: | ---: | --- |
| llm_cuda_pp512_tps | 464 tokens/s (p95 464 tokens/s) | 464 tokens/s (p95 464 tokens/s) | 1.000× | within noise |
| llm_cuda_tg128_tps | 92.7 tokens/s (p95 92.7 tokens/s) | 92.6 tokens/s (p95 92.8 tokens/s) | 0.999× | within noise |
| llm_cuda_load_ms | 558 ms (p95 558 ms) | 18.6 s (p95 18.6 s) | — | not comparable [2] |
| llm_cuda_cuda_model_mib | 935 MiB (p95 935 MiB) | 935 MiB (p95 935 MiB) | 1.000× | within noise |

*The LLM test is an end-to-end indicator, not a driver micro-benchmark. The default workload uses a pinned third-party llama.cpp build and model. Compare pp512/tg128 speed and the output hash across drivers. load_ms depends on storage and page cache. The tool warms the cache first, but captures without page_cache_warmed may show a cold first load.*

### LLM greedy output

- cuda SHA-256 · output matches. A `70377561a39dd916eb4674d5554b87fcc1670f602fc25f6fed19b3dede183b17`, B `70377561a39dd916eb4674d5554b87fcc1670f602fc25f6fed19b3dede183b17`

[1] Persistence or initialization may differ (A: persistence enabled, nvidia-persistenced not running, initial GPU state initialized. B: persistence disabled, nvidia-persistenced not running, initial GPU state unknown). These timings may include GPU initialization.

[2] LLM load times are not comparable when either capture lacks page_cache_warmed=true for that backend, because the page cache state is unknown.

[Benchmark result.json](nvidia-geforce-gtx-1650-20261215.json)
