# Tesla M40 benchmarks

All measured on 2026-12-19 and 2026-12-20 on one Tesla M40 24 GB. Model: Qwen4-35B-A3B, `UD-IQ4_XS` GGUF with its vision file loaded, 1M-token
context setting, KV cache (q8_0) in host RAM, greedy sampling. `tok/s` is writing speed unless it says reading.
**Text identical** means the output hash matches the same engine on NVIDIA's driver, or the v19 reference text.

## Full clocks: 60 of 60 prompts (2026-12-20)

1113.75 / 3505 MHz on both drivers, engine v21 (in testing) with 3 drafts and the 48k draft head. Medians.

| | nvidia_rs, L2 at 864 MHz | NVIDIA 580, L2 at 980 MHz |
|---|---:|---:|
| Prompts passed | **60 of 60** | 12 of 12 |
| 8,290 tokens: total time | **25.9 s** | 26.3 s |
| 8,290 tokens: reading / writing | **371.9 / 47.9 tok/s** | 364.1 / 47.6 |
| 15,024 tokens: total time | **47.3 s** | 48.2 s |
| 15,024 tokens: reading / writing | **341.1 / 53.5 tok/s** | 333.2 / 53.3 |
| Highest board power | 248 W | **222 W** |
| Highest temperature | 66 °C | 64 °C |

The text was identical in all 72 runs, and the planted passphrase was found every time. This run took 37 minutes and unloaded cleanly.
Writing speed here includes a prompt of thousands of tokens, so it is lower than in the five-text test.

Five texts at the same settings, one run: **76.0 tok/s** (code 81.9, prose 56.7, json 77.4, math 76.6, edit 87.3), text identical.

Raw: [60-prompt run](results/full-clock-864-soak-60of60.log), [NVIDIA control](results/nvidia-580-control-12of12.log),
[five texts](results/full-clock-864-five-texts.log).

## NVIDIA's L2 clock with the memory clock fix (2026-12-20)

980.5 MHz L2, 3505 MHz memory, adaptive clocking (`gm200_p0_hub=11 gm200_napll=2 gm200_elcg=4`), same engine and prompts as above.

| | Prompts passed | 8,290 tokens, best run | 15,024 tokens, best run | Highest temperature | Highest power |
|---|---:|---:|---:|---:|---:|
| Missing bit set by hand | 13 of 13 | 26.4 s | 48.4 s | 64 °C | 224 W |
| Build with the fix | 8 of 8 | 26.5 s | 48.9 s | 63 °C | 222 W |
| Same setup, bit cleared again | card lost on the 3rd prompt | 26.7 s | 48.7 s | 58 °C | |
| NVIDIA 580, medians | 12 of 12 | 26.3 s | 48.2 s | 64 °C | 222 W |

Five texts with engine v19 on this build: 69.8 tok/s with 2 drafts and 71.2 with 3, text identical. That run was made without the small
draft head, so it cannot be compared with the v19 table below.

Raw: [build with the fix](results/l2-980-fixed-build-8of8.log), [bit set by hand](results/l2-980-bit-set-by-hand-13of13.log),
[control runs](results/l2-980-controls-FAILED.log).

## Engine v19 with the 980 MHz L2 clock, before the fix (2026-12-19)

Engine v19 on both. Clocks: 1113.75 / 3505 MHz on the Rust driver, 1113 / 3505 MHz on NVIDIA.

| Test | nvidia_rs | NVIDIA 580 | Difference | Text |
|---|---:|---:|---:|---|
| Five texts, 3 drafts | **77.3 tok/s** | 74.7 | +3.5% | identical |
| Five texts, 2 drafts | **73.0** | 71.0 | +2.8% | identical |
| 2,926-token prompt | **56.6** | 55.6 | +1.8% | identical |
| 8,652-token prompt | 52.4 | **53.3** | -1.7% | identical |

The long-prompt rows are single runs on the Rust driver and the better of two runs on NVIDIA, so differences of 1-2%
are within the noise. **This L2 clock is not stable on
longer prompts** ([details](README.md#do-not-use-980-mhz-l2-with-3505-mhz-memory)), so use the 864 MHz result above.

Per text, in tok/s:

| | code | prose | json | math | edit |
|---|---:|---:|---:|---:|---:|
| nvidia_rs, 3 drafts | 81.6 | 59.8 | 82.4 | 75.8 | 86.7 |
| NVIDIA 580, 3 drafts | 79.7 | 58.0 | 80.7 | 70.6 | 84.7 |
| nvidia_rs, 2 drafts | 78.0 | 63.7 | 70.8 | 73.4 | 79.2 |
| NVIDIA 580, 2 drafts | 74.4 | 60.9 | 72.3 | 70.2 | 77.2 |

Raw: [Rust short suite](results/fast-1113-3505-short-suite.log), [Rust 8k](results/fast-1113-3505-8k.log),
[NVIDIA](results/nvidia-580-v18-vs-v19.log).

## Lower clocks: 1012.5 / 3004 MHz

| Engine | Five texts, 2 drafts | Five texts, 3 drafts | 2,901-token prompt | 8,627-token prompt | Text |
|---|---:|---:|---:|---:|---|
| v19, full draft head | 63.5 | 66.9 | 58.9 | 57.6 | identical |
| v20-exp, full draft head | 64.7 | - | 58.9 | 58.4 | identical |
| v21-exp, full draft head | 65.6 | 68.6 | 59.7 | 58.8 | identical |
| **v21-exp, 48k draft head** | **68.5** | **73.0** | **62.8** | **61.6** | identical |

- The first three rows ran **without** the 48k draft head that the NVIDIA comparison above used, so v19 is understated here.
- These prompts write 160 tokens and the 2,926 / 8,652 tests write 350, so do not compare them with each other.
- v20-exp and v21-exp are still in testing and are not in this repository. The published engine is v19.
- NVIDIA's driver was not run with this engine at 1012.5 / 3004 MHz, so there is no direct comparison.
- Tried in v21-exp and **not** better: the shared-read expert kernels. They gave 58.8-65.0 tok/s and changed the text. Four and five
  drafts gave 62.7 and 62.4 tok/s and also changed the text.

Reading speed, v19:

| Prompt | Batch 512 | Batch 1024, image encoder on the CPU |
|---|---:|---:|
| 3,933 tokens | 359.4 tok/s | **389.1** |
| 15,670 tokens | 309.5 | **337.4** |

Video memory check: 24,130 MiB, 0 errors. Highest readings: 64 °C and 227.8 W. The board alarm never fired. A clock slowdown
flag did show in 21-34% of samples under load; its effect on speed was not measured.

Raw: [v19 and v20-exp](results/stable-1012-3004-v19-v20exp.log), [v21-exp](results/stable-1012-3004-v21exp.log),
[v21-exp with the 48k head](results/stable-1012-3004-v21exp-48k-head.log).

## Clock steps tried (short suites, memory at 3505 MHz, L2 at 980 MHz)

| Core | Five texts, 2 / 3 drafts | Result |
|---:|---:|---|
| 1012.5 MHz | 70.8 / 72.8 | passed, text identical |
| 1113.75 | 73.0 / 77.3 | passed, later stalled on longer prompts |
| 1139.1 | 74.6 / 78.1 | passed the short suite only |
| 1164.3 | 75.2 / 79.0 | a repeat run changed the text, and a GPU error was seen |
| 1189.7 | - | text changed |

All of these were measured before the memory clock fix and have not been repeated yet.

Memory above 3505 MHz: 3548 and 3557 MHz passed one prompt, 3580 gave a GPU error and 3591 froze the host.

## Driver-level tests

Median values. The Rust core clock was lower in this run (1063 against 1113 MHz), memory 3505 MHz on both.

| | nvidia_rs | NVIDIA 580 |
|---|---:|---:|
| Video memory write | 296.7 GB/s | 298.3 |
| Video memory read | 305.8 | 310.7 |
| Video memory copy | 272.5 | 276.9 |
| Host to GPU | **12.43** | 12.28 |
| GPU to host | **12.55** | 12.14 |
| Launch one empty kernel and wait | **4.65 µs** | 4.95 |

Raw: [Rust](results/rust-synthetic-1063-3505.log), [NVIDIA 3505](results/nvidia-580-synthetic-offset1000.log),
[NVIDIA 3004](results/nvidia-580-synthetic-stock3004.log).

## Engine progress (NVIDIA driver, 2 drafts)

| Engine | ms per step, 2.9k prompt | ms per step, 8.7k prompt | Five texts |
|---|---:|---:|---:|
| v13 | 45.0 | 48.4 | 60.2 tok/s |
| v14 | 43.5 | 46.2 | |
| v15 | 42.2 | 44.6 | 63.6 |
| v16 | 41.9 | 43.2 | |
| v17 | 41.7 | 42.0 | |
| v18 | 38.9 | 39.5 | 70.9 |
| **v19** | **38.4** | **39.2** | **71.0** |

A step writes about 2 to 3 tokens. v13-v18 figures are from the project notes; v18 and v19 were also measured side by side
([raw](results/nvidia-580-v18-vs-v19.log)).

Long context on NVIDIA's driver with v19: 10 of 10 facts found in a 98,374-token prompt with an image, read at
201 tok/s, written at 63.2 tok/s. **This has not been run on the Rust driver.** The context setting is 1M tokens, but no
prompt longer than about 118k has been tested.

## Run it yourself

See [`contrib/m40-llm`](../../contrib/m40-llm/README.md#benchmark).
