# Tesla M40 clock and inference experiments

This branch preserves a development snapshot. The earlier [benchmark report](BENCHMARKS.md) covers different builds. The v22 engine used below is separate from the v19 source bundled in this repository.

## What ran

One Tesla M40 24 GB, Qwen4-35B-A3B UD-IQ4_XS, v22-decode, 48K draft head, three speculative drafts, five prompts, 260 generated tokens each. The memory target was 3676 MHz, with NAPLL mode 3, N=41 and requested VID duty 0x5c. These are experimental settings on one board. A requested duty does not establish measured rail voltage or a safe operating limit.

The table gives server-reported decode rates in tokens per second. The mean gives each text equal weight. Each row represents one run.

| Engine run | Code | Prose | JSON | Math | Edit | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Wave 7 fixed depth | 97.66 | 70.31 | 96.74 | 92.50 | 105.70 | 92.58 |
| Wave 9 fixed depth | 94.77 | 66.92 | 93.46 | 89.96 | 104.33 | 89.89 |

The Wave 9 run changed four output hashes relative to the reference. Isolated kernel timings improved, but the five-text average fell. The profiled run also showed distinct fast and slow windows. The cause remains open. These runs cannot isolate the driver's contribution or establish sustained performance.

## Failure and follow-up

The last logged adaptive transition was step 19, from four drafts to three. The driver reported a GPC exception and quarantined the GPU. The width-cache allocator audit identified potential stale intermediate buffers on reuse. Reproduction and a hardware test of any fix remain outstanding. Fixed-width output divergence occurred separately with width caching disabled.

The driver source snapshot in 18cba884 matches the archived 3676 MHz driver patch by Git patch ID. The parameter help corrections and pre-quarantine exception capture came later. The latter adds diagnostic reads and host tests. It did not run in the reported benchmarks. No model weights, binaries or private machine logs are included in this update.
