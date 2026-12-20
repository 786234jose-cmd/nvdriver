# Tesla M40 24 GB on nvdriver: CUDA and a 35B local LLM

This branch runs stock CUDA and a patched `llama.cpp` on a Tesla M40 (GM200, Maxwell, 2015) with the open-source
`nvidia_rs` kernel module. Qwen4-35B-A3B runs entirely on the card, with the KV cache in host RAM.

- [Benchmarks](BENCHMARKS.md), with the raw result lines in [`results/`](results/)
- [What was wrong and how it was fixed](FINDINGS.md)
- [The LLM engine: patch, settings and benchmark client](../../contrib/m40-llm/README.md)

## Status

**Experimental. One card, one machine, short runs.** Every M40 feature is off by default.

| | Full clocks (recommended) | Lower clocks |
|---|---|---|
| Core / memory clock | 1113.75 / 3505 MHz (memory is a +1000 overclock) | 1012.5 / 3004 MHz |
| L2 cache clock | 864 MHz (`gm200_p0_hub=5`) | 980 MHz (`gm200_p0_hub=1`) |
| Long prompts passed | **60 of 60** (8,290 and 15,024 tokens, 37 minutes) | 15,670 tokens, single runs |
| Five-text speed, text unchanged | **76.0 tok/s** (engine v21, in testing) | 73.0 tok/s (engine v21, in testing) |
| Video memory check | 0 errors | 0 errors |
| Unload after the run | clean | clean |

### NVIDIA's own 980 MHz L2 clock also works now

With 3505 MHz memory it used to stall on long prompts and could freeze the host. The cause was one missing bit in the memory clock switch
([details](FINDINGS.md#confirmed-fixes)). With the fix and adaptive clocking, 21 of 21 long prompts passed with identical text.

To use it, change four options in the full-clock line below: `gm200_p0_hub=11 gm200_napll=2 gm200_elcg=4 gm200_ltc244=3`. Both parts
are needed: with the fix but without `gm200_napll=2`, a run still produced a wrong number.

**The 864 MHz setting stays the recommendation.** It has passed far more prompts (60), and it was slightly faster in the long-prompt
tests (25.9 against 26.5 s, and 47.3 against 48.6 s), because adaptive clocking runs the core at about 1088 MHz instead of 1114.

### What exactly was tested

- **60-prompt run (864 MHz L2):** a build from shortly before the current commits. It did not have the memory clock fix yet.
- **21-prompt runs (980 MHz L2):** 13 with the missing bit set by hand, then 8 on a build with the fix included.
- **Not yet run on the card as a whole:** the code on this branch. It also contains the five review fixes from `ca03761f`, which have passed
  offline tests only.

Not working or not verified: adaptive clocking modes 1 and 3 (`gm200_napll`), core clocks above 1114 MHz and memory above 3505 MHz (both
failed, but only tested before the memory clock fix), the software power cap (`gm200_pwr_cap`), display output, and any other M40.

Offline tests: 412 kernel unit tests, 262 C fixture checks and 3,541 core tests pass. One core test fails,
`gv100_display_rm_objects_and_ctxdma_bind_gated_by_display_fuse`. It covers the Tesla V100, so **do not use this branch for a
V100**.

## Hardware used

Tesla M40 24 GB (`10de:17fd`, VBIOS `84.00.56.00.03`), ECC off, PCIe 3.0 x16, passed through to an Ubuntu VM with
40 GB RAM and 4 older CPU cores. Kernel 7.0, NVIDIA userspace 580.196.07, CUDA 12.4. The card needs forced airflow.

## Build

```bash
make modules
python3 tools/check_kernel_module.py
sudo python3 tools/extract_gv100_firmware.py --family gm20x \
  --rm-object /path/to/580.178.04/nv-kernel.o_binary \
  --out /lib/firmware/nvidia-rs/580.178.04/gm20x.fw
```

NVIDIA's firmware is not in this repository. You extract it from your own copy of the 580.178.04 driver.

## Load

Stop everything that uses the card and unload NVIDIA's modules first. Replace the PCI address with yours.

Full clocks:

```bash
sudo insmod kernel-open/nvidia_rs.ko runtime_engines=1 maxwell_devinit=2 live_pci_irq=0 \
  pci_target=0000:01:00.0 driver_version=580.196.07 legacy_internal_vram_mb=80 force_pcie_gen=3 \
  gm200_gpio6=2 gm200_core_clock=2 gm200_gpc_khz=1113750 gm200_gpc_allow_vf_max=1 gm200_p0_hub=5 gm200_p0_vid=1 \
  gm200_memclk_mhz=3505 gm200_cg=4 gm200_elcg=1 gm200_hub2=1 gm200_ltc244=3 gm200_dbg_buf=1
```

Lower clocks, with stock memory speed: the same line with `gm200_gpc_khz=1012500 gm200_p0_hub=1 gm200_memclk_mhz=3004` and without
`gm200_gpc_allow_vf_max` and `gm200_ltc244`.

| Parameter | Why it matters |
|---|---|
| `gm200_gpio6=2` | Without it the board alarm halves the core clock under load |
| `gm200_p0_hub gm200_hub2=1` | Turns on the crossbar, L2 and system clocks; without it memory bandwidth is capped. `5` runs the L2 at 864 MHz, `1` at 980 MHz |
| `gm200_ltc244=3 gm200_dbg_buf=1` | Two memory settings copied from NVIDIA's driver, used in the 60-prompt run |
| `gm200_hang_watch_s` | Seconds without progress before a hung GPU is cut off, so it cannot take the host down (default 10, 0 is off) |
| `gm200_p0_vid=1` | NVIDIA's own full-speed voltage (1.0996 V), needed for the clocks above |
| `gm200_memclk_mhz` | 3004 is the stock memory clock, 3505 is an overclock |
| `legacy_internal_vram_mb=80` | Keeps all page tables in video memory; 48 spilled about 20 MiB to system RAM |
| `gm200_cg=4 gm200_elcg=1` | Clock gating, lowers idle power |

Then check the card before running a model:

```bash
make -C tools/m40-tests
sudo python3 tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:01:00.0 -- \
  tools/m40-tests/cuda_memcheck --passes 1
```

The launcher shows the Rust driver's device nodes under the names NVIDIA's libraries expect. To run the model, see
[`contrib/m40-llm`](../../contrib/m40-llm/README.md).

## Credits

This branch stands on other people's work:

- [nvdriver](https://github.com/nvdriver/nvdriver) by Eric Hartford and contributors
- Thomas Glanzmann (`sithglan`): GM200 bring-up and Maxwell CUDA support,
  [#1493](https://github.com/nvdriver/nvdriver/pull/1493) and [#1623](https://github.com/nvdriver/nvdriver/pull/1623)
- `Tom-Neverwinter`, who also works on the M40: PMU script encoder, memory clock tables and PLL search,
  [#1753](https://github.com/nvdriver/nvdriver/pull/1753)
- `h4rm0n1c`: the GM200 clock gating tables, [#1791](https://github.com/nvdriver/nvdriver/pull/1791)
- Maxwell coordination in [#1337](https://github.com/nvdriver/nvdriver/issues/1337); the M40 memory clock problem is
  [#859](https://github.com/nvdriver/nvdriver/issues/859) and clock gating is
  [#1750](https://github.com/nvdriver/nvdriver/issues/1750)

The M40 code and these documents were written largely by AI agents (Claude and Gemini) directed by the repository owner,
and tested on the owner's card.
