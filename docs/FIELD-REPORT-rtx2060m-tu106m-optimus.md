# Field report: GeForce RTX 2060 Mobile (TU106M, 6 GiB, 256 MiB BAR1), bare-metal hybrid Optimus laptop, Omarchy kernel 7.3.10: GSP-RM `580.178.04`, `nvidia_rs.ko` vs stock `620.85.02` userspace

Status: **observed on physical silicon, 2026-12-24.** Results are on bare `master` `2442263b` (2026-12-24), no PRs stacked. Every result below is from the same card in the same boot session. `[O]` = observed on this hardware, `[A]` = derived from source or arithmetic, not measured.

Redacted: hostnames, user names, LAN addresses, local paths, GPU UUID, filesystem UUIDs, kernel pointers.

### GPU, PCI ID, VBIOS & VRAM
GeForce RTX 2060 Mobile (TU106M, `10de:1f15`, rev a1), 6 GiB GDDR6, VBIOS `90.06.59.00.51`, `PMC_BOOT_0 166000a1`, GSP debug fuse 1 (prod). BAR1 256 MiB. PCIe root port `8086:3ec4`, link x8. **Mobile variant in an Optimus hybrid laptop** — the internal panel hangs off the Intel UHD 630 iGPU (`i915`, `card2`/`renderD129`); the NVIDIA GPU has no display output of its own.

### Test environment
- **Bare metal** (not VFIO), laptop on AC power. Host kernel `7.3.10-6-omarchy` (Omarchy/Arch), gcc 16.2.1, rustc 1.100.0 (pinned by `rust-toolchain.toml`).
- nvdriver: bare `master` **`2442263b`** (2026-12-24), no PRs stacked.
  - `nvidia_rs.ko` built with `make modules` (Rust 1.100.0, `x86_64-unknown-none`); the build's own `tools/check_kernel_module.py` gate passed (largest stack 1016 bytes, 0 `memcpy`/`memset` calls, IBT enforced).
  - Manual load, no `install.sh`, no blacklist, no autoload: stock modules were unloaded live (`rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia`), then `insmod kernel-open/nvidia_rs.ko pci_target=0000:01:00.0 runtime_engines=1 ga10x_gsp=1 driver_version=580.178.04 uvm_sysfs_compat=1`. A btrfs snapshot was taken beforehand; the stock driver package (`linux-omarchy-nvidia-open` 620.85.02) was untouched, so a reboot returns to stock.
- GSP-RM firmware: `gsp_tu10x.bin` **580.178.04**, sha256 `369602eb3c63a398c0532052317938389a3d29e0f5660179dd15b47cda177df2`, from the nvdriver-firmware release archive (`nvdriver-firmware` repo, `linux-v580.178.04` asset), installed in the **private** namespace `/lib/firmware/nvdriver/580.178.04/gsp_tu10x.bin` (the stock `/lib/firmware/nvidia/620.85.02/` tree was left untouched). The module first probes `nvidia/580.178.04/gsp_tu10x.bin` (error -2, expected), then finds the `nvdriver/` copy.
- Userspace: stock NVIDIA **620.85.02** (`nvidia-smi`, `libcuda.so.620.85.02`, `libnvidia-encode.so.1`, `libnvcuvid.so.1`), i.e. a **newer userspace against the 580.178.04 GSP-RM** — the mismatch scenario documented in `TURING_GUIDE.md` §3.1. CUDA 12 libraries for the parity suite were staged from pip wheels (`nvidia-cublas-cu12` etc., CUDA 12.9).
- Desktop: Hyprland on the Intel iGPU (Wayland), started before and after the swap; the NVIDIA GPU is used for compute/render only (no PRIME render node — see "What fails").

### Milestones reached
- [x] Module loads and binds the GPU (`pci_target=0000:01:00.0`).
- [x] First-open bring-up completes on a card with no GSP boot since the stock driver's last use (cold for nvdriver; the card had been driven by stock 620.85.02 earlier in the same boot).
- [x] `nvidia-smi` and live telemetry (hwmon).
- [x] `cuInit(0)` / CUDA parity suite passes (37/37).
- [x] NVENC/NVDEC functional passes (H.264 + HEVC encode + decode; hashes not compared with stock).
- [x] 10/10 warm reloads via `tools/dev_reload.sh` (GSP-RM up 0x38e–0x396 = 910–918 ms each, `booter-unload result 0` each, `initstate: live`, `nvidia-smi` OK after every reload).
- [x] Vulkan probe passes on the GPU through the 195 compat nodes (4096/4096 pixels). A real game keeps the GPU busy, but its window stays black and its frames were not verified — see below.

### Bring-up (cold, 580.178.04) `[O]`
```
ga10x: PMC_BOOT_0, GFW boot, WPR2 hi, GSP debug fuse 166000a1 3ff 0 1
ga10x: VBIOS: image0, image 0xe0 at, FWSEC V2 desc, IMEM bytes f200 f200 2e328 9a00
ga10x: FWSEC built (command, cmd buffer at DMEM, IMEM, DMEM) 19 3b0 9a00 3f0
ga10x: gsp_tu10x.bin: .fwimage bytes, pages, table pages, signature bytes 1d0eea0 1d0f f 1000
ga10x: sysinfo (hypervisor, passthru, fhb vid:did, up_aspm_dis) 4 0 80863ec4 0
ga10x: fwsec-frts (halted, mbox0, mbox1, falcon) 1 0 0 110000
ga10x: fwsec-frts: result, error, WPR2 lo, hi 0 0 17fe000 17fee00
ga10x: booter-load (halted, mbox0, mbox1, falcon) 1 0 0 840000
ga10x: GSP-RM up: ms after booter-load, result 398 0 0 0
ga10x: static info: FB length, heap base, limit, BAR1 root 180000000 2340000 173d6ffff 177451000
ga10x: BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1) 6a102b1a 51de0ba1 0 0
```
- **No #1252-style `mbox0 = 0xb` halt.** This is the first bare-metal **TU106M** (mobile) result I know of; #1252 reports the halt on TU117M/TU116, and `TURING_GUIDE.md` §1 notes mobile parts "may hit" it. On this card the cold `fwsec-frts` and `booter-load` both complete (result 0), GSP-RM up 0x398 = 920 ms after booter-load.
- `sysinfo` reports `hypervisor 4` (not a VM), `fhb vid:did 8086:3ec4` (the Intel root port), consistent with a hybrid laptop.
- The module first probes the stock namespace (`nvidia/580.178.04/gsp_tu10x.bin`, -2) and falls back to the `nvdriver/` private namespace. `[O]`

### CUDA parity suite `[O]`
`tools/cuda_parity_suite.c` (unmodified) with the tracked `native_hello.sm70.cubin`, run through `tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:01:00.0`, with CUDA 12.9 pip libraries on `LD_LIBRARY_PATH`:
- **Run 1: `"passed": true`, 37/37 `*_ok` flags true**, all digest fields populated (cuBLAS SGEMM/tensor/batched, cuFFT, cuRAND, NVRTC, cuSPARSE, cuSOLVER, UVM managed, graphs, VMM, multistream, IPC, textures, surfaces).
- **Run 2: identical result**, 37/37, `"passed": true`.
- Device attributes as reported: 30 SMs, `compute_cap 7.5`, 6 GiB `total_mem` = 6016466944, `pageable_memory_access: 0`, `managed_memory: 1`, `concurrent_managed_access: 1`, `ipc_unsupported: false`.
- Without the staged CUDA 12 libraries the same suite reports `passed: false` with `cublas_ok/cufft_ok/curand_ok/cublaslt_ok/nvrtc_ok/cusparse_ok/cusolver_ok: false` and zeroed digests — the libraries are simply absent, not a driver fault. `[O]`
- `tools/ioctl_capture/cuda_basic.py` (cuInit → ctx → alloc → H2D/D2H roundtrip → free): all calls rc 0, `roundtrip_match True`. `[O]`

### NVENC/NVDEC functional pass `[O]`
`tools/cuda_nvdec_nvenc_bitstream_parity.c` (unmodified), `--pci-bdf 0000:01:00.0`, both codecs. The tool checks return codes and frame counts; it prints hashes but does not compare them against a stock-driver baseline, so these are **functional passes**, not bitstream parity:

**H.264:**
```
{"passed":true,"codec":"h264","device":"NVIDIA GeForce RTX 2060","pci_bdf":"0000:01:00.0",
 "selection":"explicit_bdf",
 "nvenc":{"open_rc":0,"preset_rc":0,"init_rc":0,"inbuf_rc":0,"bsbuf_rc":0,"err_rc":0,
          "frames":4,"bitstream_bytes":7810,"bitstream_hash":"2ac2fa856679b2ed"},
 "nvdec":{"parser_rc":0,"parse_rc":0,"eos_rc":0,"last_err":0,"seq_count":1,"dec_count":4,
          "disp_count":4,"w":256,"h":256,"yuv_bytes":393216,"yuv_hash":"9d852bb7ffbe0c43",
          "first_y":[32,32,32,33,33,34,34,35]}}
```

**HEVC:**
```
{"passed":true,"codec":"hevc","device":"NVIDIA GeForce RTX 2060","pci_bdf":"0000:01:00.0",
 "selection":"explicit_bdf",
 "nvenc":{"open_rc":0,"preset_rc":0,"init_rc":0,"inbuf_rc":0,"bsbuf_rc":0,"err_rc":0,
          "frames":4,"bitstream_bytes":16484,"bitstream_hash":"65f5c04290f33638"},
 "nvdec":{"parser_rc":0,"parse_rc":0,"eos_rc":0,"last_err":0,"seq_count":1,"dec_count":4,
          "disp_count":4,"w":256,"h":256,"yuv_bytes":393216,"yuv_hash":"5a19092fbb2ab150",
          "first_y":[32,32,32,33,33,34,34,35]}}
```

First TU106 NVENC/NVDEC result I know of (the guide lists TU117 only). Both H.264 and HEVC encode + decode pass, matching the TU117 report's coverage (`h264 + hevc`). `[O]`

### Telemetry `[O]`
- `nvidia-smi` (620.85.02) through the namespace launcher: GPU listed, 6144 MiB, P8 idle 300/405 MHz, ~2.2 W.
- **`nvidia-smi -q`** (full dump, 335 lines): the GPU is fully enumerated — product name/architecture (Turing), VBIOS `90.06.59.00.51`, GPU part `1F15-727-A1`, Inforom `G001.0000.02.04`, **GSP Firmware Version 580.178.04** (nvdriver's release, correctly reported through the 620 userspace), PCI subsystem `1332:1025`, clocks event reasons (Idle active at P8), FB memory usage (6144 MiB total, 407 MiB reserved), BAR1 usage. Five fields answer `Invalid Argument`, all in the temperature/power-query class: `GPU Current Temp`, `GPU Current Max Temp`, `Memory Max Operating Temp`, `Requested Power Limit` (×2). This matches the documented 620-userspace-vs-580-GSP-RM mismatch (`TURING_GUIDE.md` §3.1, #1581): the 620 userspace queries telemetry controls the 580 GSP-RM answers with `NOT_SUPPORTED`/`INVALID_ARGUMENT`. dmesg shows `rt nvidia-smi RM_CONTROL cmd=0x2080014b status=0x57` and `cmd=0x20801357 status=0x56` lines during the run. `[O]`
- Native Linux **hwmon** works (the `nvdriver` hwmon device): `temp1_input` 51.5 °C idle, `temp1_max` 93 °C, `gpc_clock_mhz` 300, `mem_clock_mhz` 405, `power1_average` ~2.2 W at P8. Under the Cuphead render load the GPU reached P0 with 40% utilisation and 1028 MiB resident. `[O]`

### Vulkan / gaming (the interesting part) `[O]`
- `tools/ioctl_capture/desktop_gl_vk_probe.c` `--only-vk`: `vk_result=PASS device=NVIDIA GeForce RTX 2060`, device `vendor=0x10de device=0x1f15 type=2` (discrete), 4096/4096 pixels matched. The probe runs through the namespace launcher, so the 195 compat nodes present `/dev/nvidia0` → the Rust rmapi node. `[O]`
- **GPU activity from a real game through nvdriver**: Steam + Proton (Experimental) + Cuphead (appid 268910, DXVK). `nvidia-smi` lists `Cuphead.exe` as a `C+G` process with **1027 MiB** resident and the GPU at **~40% utilisation, P0**. The DXVK state cache is written. This establishes that the Vulkan stack (DXVK → Vulkan → TU106 via nvidia_rs) is active and allocating GPU memory, but **does not verify correct frame output** — the game window stayed black (see next bullet). `[O]`
- **But the game window stays black** (audio plays, no visuals). Diagnosis `[A]`: on this Optimus laptop there is **no DRM render node for the NVIDIA GPU** — only `card2`/`renderD129` (Intel i915) exist; `nvidia_rs_modeset.ko`/`nvidia_rs_drm.ko` are not loaded (Stage 1/2 desktop not enabled, and Turing display is 25% "offline wired" in the support matrix). The rendered frames cannot be scanned out: PRIME render offload needs an NVIDIA DRM render node, which does not exist here. This is the expected Optimus behaviour without the desktop stage, not a new bug — but it is the first concrete mobile-TU106 data point for it. `[O]`+`[A]`

### What works
- Cold GSP-RM 580.178.04 bring-up on a **mobile TU106M** without the #1252 halt.
- `nvidia-smi`/NVML, hwmon, CUDA parity 37/37 (two identical runs), NVENC/NVDEC functional passes for H.264 and HEVC.
- The Vulkan probe through the 195 compat nodes. A real Proton/DXVK game reaches 40% GPU load; its frame output is not verified.
- Stock 620.85.02 userspace coexists with the 580 GSP-RM for the above (with the documented telemetry noise).
- **S3 suspend/resume** works: `systemctl suspend` → GPU to S3 → resume → full re-init (BAR1 window, GR0 context buffers, runlists GR0/CE2/NVDEC0/NVENC0, CE scrubber, RUSD buffer, `SET_POWERSTATE (battery)`), module stays `live`, `nvidia-smi` reports P0 again, no oops (tainted unchanged). First S3 result on mobile Turing I know of; the guide lists RTD3/S3 VRAM preservation as a ported subsystem but does not mark it verified on TU106M. `[O]`

### Warm reloads `[O]`
`tools/dev_reload.sh` (with `NV_RS_DEV_RELOAD_BDF=0000:01:00.0`, desktop session stopped for the run), 10 consecutive reloads:
- **10/10 PASS**, ~7.1 s each.
- Every cycle logs `booter-unload: result 0 ... 0` before the teardown and `GSP-RM up: 0x38e–0x396 = 910–918 ms, result 0` after the reload; `initstate: live` and `nvidia-smi` (P0) succeed after every one.
- The desktop session (Hyprland on the iGPU + Hermes) is restarted automatically after the run; the GPU returns to P8 idle.
- **Memory across reloads: no result.** `Slab`, `SUnreclaim`, `Percpu` and `VmallocUsed` are given for 2 additional cycles, not for the 10 reloads above. Both cycles ended with rc=1 at the pre-reload health check, before any unbind or `rmmod`, so the module was not reloaded and stayed `live`. As idle samples they are steady: `Slab` 517008 kB, `SUnreclaim` 245192 kB and `Percpu` 9984 kB in all three, `VmallocUsed` 135636, 135716 and 135700 kB. They do not show whether a reload leaks memory. `[O]`

### What fails / not tested
- **Present/scanout**: black game window — no NVIDIA DRM render node (Optimus Stage 1/2 not enabled; Turing display untested on silicon).
- **GLES/OpenGL on the NVIDIA GPU**: not tested (no render node); the GBM GLES probe against `renderD129` fails because that node is Intel, not NVIDIA.
- **AV1 encode**: not attempted (TU106 NVENC generation is H.264/HEVC).
- **620 GSP-RM on Turing**: not selectable on `master` (the #1818 GMCAPI stack is unmerged); this run uses 580.178.04 as the guide prescribes.

### Reproduction notes
- Build: `make modules` on bare `master` `2442263b` with rustc 1.100.0; the tree is unmodified (only `reports/*.json`/`*.log` outputs rewritten by the build).
- Firmware: `nvdriver-firmware` repo `linux-v580.178.04` x86_64 archive → `files/firmware/gsp_tu10x.bin` → `/lib/firmware/nvdriver/580.178.04/`.
- Load: manual `insmod` with `pci_target=0000:01:00.0 runtime_engines=1 ga10x_gsp=1 driver_version=580.178.04 uvm_sysfs_compat=1`; no `install.sh`, no blacklist, no autoload.
- Tests: `tools/rmapi_namespace_launcher.py` for `nvidia-smi` and the parity suite; `tools/ioctl_capture/cuda_basic.py`; `tools/cuda_nvdec_nvenc_bitstream_parity.c`; `tools/ioctl_capture/desktop_gl_vk_probe.c --only-vk`.
