# Combined driver benchmark results

Values are medians. Delta is nvidia_rs / stock. Bracketed numbers refer to the notes.

<table>
<thead>
<tr><th rowspan="2">Metric</th>
<th colspan="3"><a href="ada/nvidia-rtx-500-ada-generation-laptop-gpu-20261215.json">NVIDIA RTX 500 Ada Generation Laptop GPU (ada)</a></th>
<th colspan="3"><a href="pascal/nvidia-geforce-gtx-1060-3gb-20261215.json">NVIDIA GeForce GTX 1060 3GB (pascal)</a> <sup>[9]</sup></th>
<th colspan="3"><a href="turing/nvidia-geforce-gtx-1650-20261215.json">NVIDIA GeForce GTX 1650 (turing)</a></th>
</tr>
<tr><th>stock</th><th>nvidia_rs</th><th>delta</th><th>stock</th><th>nvidia_rs</th><th>delta</th><th>stock</th><th>nvidia_rs</th><th>delta</th></tr>
</thead>
<tbody>
<tr><th colspan="10">Startup</th></tr>
<tr><th>init_us</th><td>51.6 ms</td><td>8.21 ms</td><td>0.159× better <sup>[1]</sup></td><td>7.68 ms</td><td>4.77 ms</td><td>0.621× better <sup>[2]</sup></td><td>35.9 ms</td><td>10.6 ms</td><td>0.296× better <sup>[3]</sup></td></tr>
<tr><th>init_first_context_us</th><td>122 ms</td><td>81.1 ms</td><td>0.663× noise <sup>[1]</sup></td><td>53.4 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup> <sup>[2]</sup></td><td>146 ms</td><td>99.7 ms</td><td>0.684× noise <sup>[3]</sup></td></tr>
<tr><th>module_unload_us</th><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td></tr>
<tr><th>module_load_us</th><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td><td>n/a <sup>[5]</sup></td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Contexts</th></tr>
<tr><th>warm_context_create_us</th><td>64.1 ms</td><td>68.7 ms</td><td>1.072× noise</td><td>45.8 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>90.6 ms</td><td>74.2 ms</td><td>0.819× better</td></tr>
<tr><th>warm_context_destroy_us</th><td>37.8 ms</td><td>32.3 ms</td><td>0.856× noise</td><td>20.5 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>67.4 ms</td><td>56.2 ms</td><td>0.834× better</td></tr>
<tr><th>warm_context_cycle_us</th><td>104 ms</td><td>101 ms</td><td>0.973× noise</td><td>66 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>159 ms</td><td>133 ms</td><td>0.837× better</td></tr>
<tr><th>context_2_create_us</th><td>56.9 ms</td><td>54.5 ms</td><td>0.958× noise</td><td>31 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>96.8 ms</td><td>66.8 ms</td><td>0.691× better</td></tr>
<tr><th>context_3_create_us</th><td>59.8 ms</td><td>54.8 ms</td><td>0.917× noise</td><td>31 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>106 ms</td><td>71.3 ms</td><td>0.672× better</td></tr>
<tr><th>context_after_free_us</th><td>61 ms</td><td>60.1 ms</td><td>0.985× noise</td><td>37.2 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>95.2 ms</td><td>n/a <sup>[6]</sup></td><td>n/a <sup>[6]</sup></td></tr>
</tbody>
<tbody>
<tr><th colspan="10">VRAM alloc</th></tr>
<tr><th>vram_64_mib_alloc_us</th><td>1.08 ms</td><td>6.71 ms</td><td>6.223× worse</td><td>1.86 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>95.7 us</td><td>67.8 us</td><td>0.708× noise</td></tr>
<tr><th>vram_64_mib_first_touch_us</th><td>737 us</td><td>769 us</td><td>1.043× noise</td><td>561 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>1.14 ms</td><td>1.08 ms</td><td>0.953× noise</td></tr>
<tr><th>vram_64_mib_alloc_and_touch_us</th><td>1.79 ms</td><td>7.47 ms</td><td>4.170× worse</td><td>2.42 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>1.23 ms</td><td>1.15 ms</td><td>0.936× noise</td></tr>
<tr><th>vram_64_mib_free_us</th><td>101 us</td><td>54.7 us</td><td>0.539× noise</td><td>112 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>119 us</td><td>95 us</td><td>0.795× noise</td></tr>
<tr><th>vram_1024_mib_alloc_us</th><td>1.88 ms</td><td>107 ms</td><td>56.679× worse</td><td>6.3 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>209 us</td><td>8.39 ms</td><td>40.111× worse</td></tr>
<tr><th>vram_1024_mib_first_touch_us</th><td>12.4 ms</td><td>9.13 ms</td><td>0.735× better</td><td>7.46 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>14 ms</td><td>14 ms</td><td>1.004× noise</td></tr>
<tr><th>vram_1024_mib_alloc_and_touch_us</th><td>14.3 ms</td><td>116 ms</td><td>8.087× worse</td><td>14.7 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>14.2 ms</td><td>22.4 ms</td><td>1.579× noise</td></tr>
<tr><th>vram_1024_mib_free_us</th><td>1.47 ms</td><td>80.6 us</td><td>0.055× better</td><td>3.21 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>979 us</td><td>151 us</td><td>0.154× better</td></tr>
<tr><th>vram_3072_mib_alloc_us</th><td>53.7 ms</td><td>318 ms</td><td>5.914× worse</td><td>132 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>61.2 ms</td><td>59 ms</td><td>0.963× noise</td></tr>
<tr><th>vram_3072_mib_first_touch_us</th><td>26.6 ms</td><td>26.7 ms</td><td>1.004× noise</td><td>9.45 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>27.9 ms</td><td>27.8 ms</td><td>0.997× noise</td></tr>
<tr><th>vram_3072_mib_alloc_and_touch_us</th><td>80.3 ms</td><td>344 ms</td><td>4.286× worse</td><td>9.58 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>89.1 ms</td><td>86.7 ms</td><td>0.973× noise</td></tr>
<tr><th>vram_3072_mib_free_us</th><td>839 us</td><td>112 us</td><td>0.133× better</td><td>654 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>1.65 ms</td><td>246 us</td><td>0.149× better</td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Contention</th></tr>
<tr><th>small_alloc_idle_us</th><td>37.3 us</td><td>218 us</td><td>5.847× worse</td><td>59.9 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>67.9 us</td><td>31.4 us</td><td>0.463× better</td></tr>
<tr><th>small_alloc_contended_us</th><td>993 us</td><td>52.9 ms</td><td>53.331× worse</td><td>2.21 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>7.62 ms</td><td>3.7 ms</td><td>0.486× better</td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Transfers</th></tr>
<tr><th>pinned_h2d_gbps</th><td>12 GB/s</td><td>11.7 GB/s</td><td>0.981× noise</td><td>3 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>11 GB/s</td><td>10.4 GB/s</td><td>0.947× noise</td></tr>
<tr><th>pinned_d2h_gbps</th><td>12.4 GB/s</td><td>12.2 GB/s</td><td>0.983× noise</td><td>3.23 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>10.9 GB/s</td><td>10.4 GB/s</td><td>0.953× noise</td></tr>
<tr><th>pageable_h2d_gbps</th><td>10.3 GB/s</td><td>10.3 GB/s</td><td>1.002× noise</td><td>2.29 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>6.88 GB/s</td><td>6.32 GB/s</td><td>0.919× noise</td></tr>
<tr><th>pageable_d2h_gbps</th><td>10.1 GB/s</td><td>9.85 GB/s</td><td>0.979× noise</td><td>2.38 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>7.63 GB/s</td><td>8.17 GB/s</td><td>1.071× noise</td></tr>
<tr><th>d2d_gbps</th><td>48.4 GB/s</td><td>47.9 GB/s</td><td>0.990× noise</td><td>55.8 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>41 GB/s</td><td>39.1 GB/s</td><td>0.955× noise</td></tr>
<tr><th>host_register_us</th><td>645 us</td><td>495 us</td><td>0.767× noise</td><td>1.4 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>1.68 ms</td><td>1.55 ms</td><td>0.923× noise</td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Mapped/BAR1</th></tr>
<tr><th>mapped_host_get_pointer_us</th><td>6.57 us</td><td>5.92 us</td><td>0.902× noise</td><td>15 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>17.1 us</td><td>17.1 us</td><td>0.997× noise</td></tr>
<tr><th>mapped_host_gpu_read_gbps</th><td>11.9 GB/s</td><td>12.1 GB/s</td><td>1.016× noise</td><td>2.94 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>8.69 GB/s</td><td>8.62 GB/s</td><td>0.992× noise</td></tr>
<tr><th>mapped_host_gpu_write_gbps</th><td>12.1 GB/s</td><td>11.7 GB/s</td><td>0.966× noise</td><td>3.17 GB/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>9 GB/s</td><td>8.99 GB/s</td><td>0.999× noise</td></tr>
<tr><th>bar1_cpu_read_gbps</th><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td></tr>
<tr><th>bar1_cpu_write_gbps</th><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td><td>n/a <sup>[7]</sup></td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Managed memory</th></tr>
<tr><th>managed_gpu_first_touch_pages_per_s</th><td>1.89 M pages/s</td><td>12.5 M pages/s</td><td>6.624× better</td><td>602 k pages/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>1.19 M pages/s</td><td>25.4 M pages/s</td><td>21.369× better</td></tr>
<tr><th>managed_cpu_readback_us</th><td>7.28 ms</td><td>2.08 ms</td><td>0.286× better</td><td>16.6 ms</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>11.3 ms</td><td>2.56 ms</td><td>0.226× better</td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Sync/launch</th></tr>
<tr><th>empty_stream_event_sync_us</th><td>1.62 us</td><td>1.67 us</td><td>1.035× noise</td><td>3.14 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>3.64 us</td><td>4.37 us</td><td>1.201× noise</td></tr>
<tr><th>empty_kernel_submit_us</th><td>6.13 us</td><td>7.96 us</td><td>1.299× noise</td><td>7.93 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>9.04 us</td><td>9.02 us</td><td>0.997× noise</td></tr>
<tr><th>empty_kernel_launch_and_sync_us</th><td>20 us</td><td>23.1 us</td><td>1.152× noise</td><td>14.7 us</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>12.2 us</td><td>12.2 us</td><td>0.999× noise</td></tr>
</tbody>
<tbody>
<tr><th colspan="10">Tools</th></tr>
<tr><th>smi_wall_us</th><td>114 ms</td><td>164 ms</td><td>1.439× worse <sup>[1]</sup></td><td>114 ms</td><td>114 ms</td><td>1.000× noise <sup>[2]</sup></td><td>140 ms</td><td>165 ms</td><td>1.179× noise <sup>[3]</sup></td></tr>
<tr><th>vulkan_wall_us</th><td>214 ms</td><td>314 ms</td><td>1.469× noise <sup>[1]</sup></td><td>164 ms</td><td>264 ms</td><td>1.611× noise <sup>[2]</sup></td><td>115 ms</td><td>114 ms</td><td>0.999× noise <sup>[3]</sup></td></tr>
</tbody>
<tbody>
<tr><th colspan="10">LLM</th></tr>
<tr><th>llm_cuda_pp512_tps</th><td>6260 tokens/s</td><td>6220 tokens/s</td><td>0.994× noise</td><td>1800 tokens/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>464 tokens/s</td><td>464 tokens/s</td><td>1.000× noise</td></tr>
<tr><th>llm_cuda_tg128_tps</th><td>105 tokens/s</td><td>105 tokens/s</td><td>0.998× noise</td><td>89.6 tokens/s</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>92.7 tokens/s</td><td>92.6 tokens/s</td><td>0.999× noise</td></tr>
<tr><th>llm_cuda_load_ms</th><td>281 ms</td><td>394 ms</td><td>not comparable <sup>[8]</sup></td><td>633 ms</td><td>n/a <sup>[4]</sup></td><td>not comparable <sup>[8]</sup></td><td>558 ms</td><td>18.6 s</td><td>not comparable <sup>[8]</sup></td></tr>
<tr><th>llm_cuda_cuda_model_mib</th><td>935 MiB</td><td>935 MiB</td><td>1.000× noise</td><td>935 MiB</td><td>n/a <sup>[4]</sup></td><td>n/a <sup>[4]</sup></td><td>935 MiB</td><td>935 MiB</td><td>1.000× noise</td></tr>
<tr><td colspan="10"><em>The LLM test is an end-to-end indicator, not a driver micro-benchmark. The default workload uses a pinned third-party llama.cpp build and model. Compare pp512/tg128 speed and the output hash across drivers. load_ms depends on storage and page cache. The tool reads the model once first, but cannot confirm it stayed cached, so load_ms is not ranked.</em></td></tr>
</tbody>
</table>

## Notes

1. NVIDIA RTX 500 Ada Generation Laptop GPU: Persistence or initialization may differ (stock: persistence enabled, nvidia-persistenced not running, initial GPU state initialized. nvidia_rs: persistence disabled, nvidia-persistenced not running, initial GPU state unknown). These timings may include GPU initialization.
2. NVIDIA GeForce GTX 1060 3GB: Persistence or initialization may differ (stock: persistence enabled, nvidia-persistenced not running, initial GPU state initialized. nvidia_rs: persistence disabled, nvidia-persistenced not running, initial GPU state unknown). These timings may include GPU initialization.
3. NVIDIA GeForce GTX 1650: Persistence or initialization may differ (stock: persistence enabled, nvidia-persistenced not running, initial GPU state initialized. nvidia_rs: persistence disabled, nvidia-persistenced not running, initial GPU state unknown). These timings may include GPU initialization.
4. CUDA context creation failed (cuda error 999)
5. skipped: requires --module-cycle --yes as root
6. partial 5/10 samples
7. skipped: BAR1 DMA-BUF mmap not supported by this CUDA/driver
8. LLM load times are shown but not ranked. The tool reads the model once before the timed load, but the page cache state during that load is unknown.
9. NVIDIA GeForce GTX 1060 3GB: stock and nvidia_rs report different NVIDIA driver versions, so they used different userspace libraries, and the comparison does not isolate the kernel driver.
