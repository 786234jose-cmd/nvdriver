# Tesla M40 Adversarial Review (`cf32ce4b..61de21ed`)

Scope: the four integration commits (`3eee852c`, `d3676e17`, `b9e09822`, `61de21ed`) and the four merges (`f2081c0b`, `207cd170`, `fff9328a`, `0cce32bf`).
All tests ran offline on macOS against `nv-rs-core` and cross-compiled `x86_64-unknown-none` kernel crates; nothing ran on the tower or real M40 hardware.

## Bugs Found and Fixed

Each bug got a failing unit test first (confirmed failing in `cargo test` before applying the fix), followed by a minimal fix.

1. **`gm200_devinit::Rom::pmu_app` / `bit_entry` unchecked `u32` additions (`src/nvidia/src/gpu/gm200_devinit.rs`)**
   - Problem: `table = rd32(p.offset)` and `edata = rd32(e + 2)` come straight from ROM (e.g. `0xffff_ffff` on erased/corrupt PROM). `table + 1/2/3`, `table + hdr + idx * len`, `e + 2`, and `d + 0x08..=0x2c` panicked with integer overflow in debug builds (`cargo test`) or wrapped silently to ROM offset 0 in release kernel builds (`opt-level=2`, `panic=abort`). Entry length `len < 6` also caused `e + 2` to read past the entry header.
   - Fix: checked arithmetic (`checked_off`, `idx.checked_mul(len)`) returning `Error::OutOfBounds`, and rejected `len < 6`. Same `checked_off` applied in `bit_entry`.
   - Test: `gpu::gm200_devinit::tests::corrupt_pmu_table_and_app_pointers_near_u32_max_return_out_of_bounds` (failed before fix with overflow panic at `gm200_devinit.rs:308:39`).

2. **`gm200_devinit` scrub/devinit polls accepted PRI fault and bus-loss words (`src/nvidia/src/gpu/gm200_devinit.rs`)**
   - Problem:
     - `pmu_falcon_reset` checked `PMU + 0x10c & 0x6 == 0` (nouveau `gm200_flcn_reset_wait_mem_scrubbing`). A PRI fault word such as `0xbadf_5000` has bits 2:1 clear and falsely completed scrubbing.
     - `post` checked `PMU + 0x040 & 0x2000 != 0` (nouveau `gm200_devinit_post`). Both PCIe bus-loss `0xffff_ffff` and PRI fault `0xbadf_2000` have bit 13 set and falsely completed DEVINIT, letting `mode >= 3` proceed to reset/upload/exec `PRE_OS` on a dead/faulted bus.
   - Fix: abort immediately with `Error::Io(NvStatus(0xffff))` on `u32::MAX` and reject `bar0_poll::is_pri_fault_word(status)` from matching completion in both loops.
   - Test: `gpu::gm200_devinit::tests::pri_fault_words_never_complete_scrub_or_devinit` (failed before fix: `pmu_falcon_reset` returned `Ok(())` on `0xbadf_5000`).

3. **`maxwell_devinit::attempt` did not reject PRI fault words on `REG_POSTED` or `PCI_ROM_SHADOW_REG` (`src/nvidia/kernel/maxwell_devinit.rs`)**
   - Problem: `run()` checked `!is_pri_fault_word(value) && value & dv::POSTED_BIT != 0`, while `attempt()` only checked `posted_reg & dv::POSTED_BIT != 0`. A readback of `0xffff_ffff` or `0xbadf_3002` logged `ST_POSTED = 1` and skipped cold POST in `mode >= 2`. `PCI_ROM_SHADOW_REG` (`0x88050`, nouveau `nvkm_pci_rom_shadow`) also lacked a PRI-fault check before writing `shadow & !1` back.
   - Doc mismatch fixed at the same time: `gpu_owner.c:1965` formats `"MAXWELL-STAGE %u detail=%08x\n"` (decimal), not `0x6N` as the comment stated.
   - Fix: extracted `gm200_devinit::is_posted(value)` (shared by `run()` and `attempt()`), bailed out in `attempt()` when `posted_reg == u32::MAX`, and refused to write `0x88050` when `is_pri_fault_word(shadow)`.
   - Test: `gpu::gm200_devinit::tests::maxwell_devinit_attempt_guards_pri_faults_like_run` (tests `is_posted` directly and verifies `maxwell_devinit.rs` via `include_str!`; failed before fix).

4. **`m40_memclk_script::encode` read a PMU register before rejecting `Step::Mask` on it (`src/nvidia/src/gpu/m40_memclk_script.rs`)**
   - Problem: `Step::Mask(0x10a250, ...)` called `value_before` (invoking `read(0x10a250)`) before checking `PMU_REGISTERS` (`0x10_a000..=0x10_afff`, which includes PMU-halting `0x10a250` per `pmu_seq_script.rs:23`), returning `Error::Unread` instead of `Error::PmuRegister` when unreadable.
   - Fix: check `PMU_REGISTERS.contains(&register)` before calling `value_before`, and share `PMU_REGISTERS` as `pub(super)`.
   - Test: `gpu::m40_memclk_script::tests::masked_pmu_register_is_refused_without_reading_it` (failed before fix with `Err(Unread(0x10a250))`).

5. **`pmu_init::locate_consumed` and `decode` lacked the 64 KiB DMEM port ceiling and overflow-safe indexing (`src/nvidia/src/gpu/pmu_init.rs`)**
   - Problem: `decode()` capped queues at `dmem_bytes.min(0x10000)` (matching `pmu_dmem::open_port`), but checked `pool_end > dmem_bytes` without `.min(0x10000)`. `locate_consumed()` also accepted arbitrary `dmem_bytes`: for `dmem_bytes = u32::MAX`, `lowest + 4` overflowed/wrapped and `at + (HEADER + INIT_PAYLOAD) <= dmem_bytes` with `at += 4` wrapped forever; `frame_at` used unchecked `at + length`.
   - Fix: cap `limit = dmem_bytes.min(0x10000)` in `locate_consumed` and `decode`, and use `checked_sub` / `checked_add` in `locate_consumed` and `frame_at`.
   - Test: `gpu::pmu_init::tests::locate_consumed_and_decode_bound_dmem_and_avoid_overflow` (failed before fix: `rebuild(past_port, 0x20000)` returned `Ok`).

6. **`pmu_script_run::run` lacked raw script validation, pre-submit message-queue validation, and sequence cancellation on expiry (`src/nvidia/src/gpu/pmu_script_run.rs`)**
   - Problem:
     - `run()` sent any `&[u32]` fitting `0x700` bytes straight to the PMU via `rpc::encode_inline`. Empty, unterminated, malformed (`count == 0` or odd `op::WRITE` operand count), unbalanced-`GATE`, or `0x10a250`-writing (PMU-halting, `pmu_seq_script.rs:23`) scripts were all published.
     - An unusable `route.init.queues[2]` was only rejected by `pmu_reply::Receiver::receive` *after* `submit()` had already sent the script to the PMU.
     - Returning `Err(Error::Expired(sent))` left `sent.ticket` in `Phase::Published` instead of calling `route.sequences.cancel(sent.ticket)` (contrast `pmu_sequence.rs:242` and `pmu_fbq.rs:760`, which cancel timed-out sequences while keeping firmware-owned DMEM reserved).
   - Fix: validate `script` (after `encode_inline`, preserving `TooLarge` precedence) against headers, trailing `op::END`, even `op::WRITE` pairs (via `as_chunks::<2>`) outside `m40_memclk_script::PMU_REGISTERS`, and balanced `op::GATE` pairs; validate `route.init.queues[2]` before `submit()`; call `let _ = route.sequences.cancel(sent.ticket);` on expiry.
   - Note: `Error::Receive` deliberately keeps `Phase::Published` when `retire()` has not run so `read_reply` (which requires `Phase::Published`) remains valid for recovery.
   - Tests: `unsafe_or_malformed_scripts_are_refused_before_submit`, `invalid_message_queue_is_refused_before_submit`, `expired_run_cancels_sequence_while_keeping_memory_reserved` (all three failed before fix).

7. **`mclk_pll::search_two_stage` could loop forever on degenerate PLL limits (`src/nvidia/src/gpu/mclk_pll.rs`, from merge `0cce32bf`)**
   - Problem: wrapping loop counters (`p1 = p1.wrapping_sub(1); if p1 < a16`, `p2 = p2.wrapping_sub(1); if p2 < p2_lo`, `m1/n1/m2/n2 = wrapping_add(1)`) never terminated when `a16 == 0`, `p2_lo == 0` (with inner branch skipping division by zero), or upper bounds equaled `u32::MAX`.
   - Fix: replace those six loop updates with `checked_sub(1)` / `checked_add(1)` breaking on overflow/underflow. Zero behavior change for valid limits; all 240 Unicorn oracle vectors still pass.
   - Test: `gpu::mclk_pll::tests::degenerate_limits_terminate_instead_of_wrapping_forever` (failed before fix with 500 ms timeout).

## Checked and Found Fine

- **Default-off behavior (`maxwell_devinit=0`)**:
  - `kernel-open/nvidia/gpu_owner.c:650-653`: `static unsigned int maxwell_devinit = 0; module_param(maxwell_devinit, uint, 0444);`.
  - `src/nvidia/kernel/maxwell_devinit.rs:63-65`: `if mode == 0 { return Ok(()); }` before any read or write.
  - `3eee852c` (`m40_memclk_script`), `d3676e17` (`pmu_init`/`pmu_queue`/`pmu_dmem` additions), and `b9e09822` (`pmu_script_run`) are not called from kernel runtime paths yet.
- **Chip gating**:
  - `src/nvidia/kernel/adapter_start.rs:4360`: `if runtime && profile.id == ChipId::Gm200` (guarded by `#[cfg(not(nv_rs_edu_guest))]`). Does not fire on GM107/GM108/GM204/GM206/Pascal/GV100.
  - `src/nvidia/kernel/adapter_start.rs:4542`: GM200 ACR/FECS cold-boot path is gated on `runtime && profile.id == ChipId::Gm200`.
- **Unlock / unload on error**:
  - `src/nvidia/kernel/gpu.rs:1016-1022`: `LockedGpuRegisters::drop` releases the operation mutex before dropping `GpuRegisters`; early `Err(-5)` from `maxwell_devinit::run` occurs before `gm200_scratch`, `gm200_acr_scratch`, or `gm200_wpr1_locked` exist.
  - `src/nvidia/kernel/adapter_start.rs:4592-4625` and `4791-4821` and `4928-4957`: all GM200 error and teardown paths call `gm200_acr_unload_verified` when `gm200_wpr1_locked` is true and runtime retirement is confirmed (desktop GM200 `RemainsLockedDesktop` documented explicitly).
  - `src/nvidia/kernel/adapter_start.rs:4750`: `ApiGuard` acquired before `activate_legacy_runtime`, `park`, and `deactivate_runtime`, matching `API -> operation` lock order (`adapter_start.rs:1124`).
  - `src/nvidia/kernel/maxwell_devinit.rs:104`: `PCI_ROM_SHADOW_REG` is restored regardless of `read_prom` outcome, and a failed restore returns `Err(-5)`.
  - `src/nvidia/src/gpu/pmu_queue.rs:129-132`: `head_reg` write failure quarantines the `Publisher` (`HeadUncertain`), preventing blind republication.
- **Merge conflict resolutions (`f2081c0b`, `207cd170`, `fff9328a`, `0cce32bf`)**:
  - `f2081c0b` overlapping files (`nv_rs_kms_abi.h`, `rmapi_node.c`, `uvm_node.c`, `nvidia_rs_modeset.c`): diffing `$mb..$p1` against `$p2..f2081c0b` showed identical hunks shifted only by line offsets; `nvidia_rs_modeset.c:15962-15964` keeps `devnode_mode = nv_rs_device_file_initial_mode()`.
  - `207cd170`, `fff9328a`, `0cce32bf`: only `Makefile` and `src/nvidia/src/gpu.rs` module declarations overlapped; clean additive merges.
- **Register addresses & PMU halt register `0x10a250`**:
  - `GM200_QUEUES` (`0x10a4a0`/`0x10a4b0`) matches existing `adapter_start.rs:2547` (`CMDQ0_HEAD = 0x10_a4a0`) and `pmu_fbq.rs:61` (`MSGQ_HEAD = 0x10_a4c8`, `MSGQ_TAIL = 0x10_a4cc`).
  - No code writes `0x10a250`; it appears only in docs, `m40_memclk_script`'s reject test, and now both `m40_memclk_script` and `pmu_script_run` reject the entire `0x10_a000..=0x10_afff` block.
- **Bounded loops outside fixed code**:
  - `gm200_devinit::rom_extent` / `Rom::new`: bounded by `MAX_IMAGES = 16`, `image_at` rejects `size == 0`.
  - `pmu_seq_script::Commands::next`: rejects `count == 0` or `count > remaining` and clears `self.words`.
  - `vbios_memclk::sort_entries` (`last < n`), `deposit` (`rest &= !rest.isolate_lowest_one()` <= 32 iterations).
  - `adapter_start.rs:4858`: `nv_rs_runtime_park_wait` loop is the intentional driver runtime wait loop (exits on `0` or negative `rc`).
- **Real M40 VBIOS read-only check**:
  - `NV_RS_GM200_ROM=/Users/jose/nvdriver-dev/inputs/m40_vbios.bin cargo test --locked -p nv-rs-core --lib gm200_devinit::tests::real_rom_plan_if_available` passed: `extent=0x33400`, `image0=0xf200`, `imaged=0x20c00`, `bit=0x1e0`, `devinit` app at `0x18eec` (remapped), `preos` app at `0x155c8`, `tables=(0x46b4, 0x525)`, `scripts=(0x927e, 0x40c9)`.
- **Kernel undefined symbols (`nm -u target/mac-kernel/libnv_rs_kernel.a`)**:
  - Only `__compilerrt_abort_impl`; no `memset`, `memcpy`, `memmove`, `memcmp`, `panic`, or `__rust_alloc`.

## Measured Kernel Stack Frame Sizes

Measured with `/usr/bin/objdump -d target/mac-kernel/libnv_rs_kernel.a` (`x86_64-unknown-none`, `-C opt-level=2 -C code-model=kernel -C no-redzone=yes`, 2315 functions scanned; `__rust_probestack` is the 4096 B stack-probe helper). Every individual function is below 1024 B:

| Function | Frame |
|---|---|
| `adapter_start::bar2_bringup` (largest non-probe) | 952 B |
| `adapter_start::gm200_boot_acr_and_fecs` | 936 B |
| `adapter_start::boot_maxwell_pascal_pre_gsp_inner` | 888 B |
| `adapter_start::boot_maxwell_pascal_pre_gsp` | 520 B |
| `maxwell_devinit::attempt` | 296 B |
| `gm200_devinit::plan` | 216 B |
| `gm200_devinit::Rom::pmu_app` | 88 B |
| `gm200_devinit::rom_extent` | 56 B |
| `gm200_devinit::post` | 40 B |
| `gm200_devinit::{Rom::new, rd32_with, pmu_code, image_at, pmu_falcon_reset}` | 24 B each |

Unlinked modules (not yet called from `nv_rs_kernel`, so absent from `libnv_rs_kernel.a`) contain large caller-supplied or struct buffers that **must be heap-allocated** when wired into kernel code:
- `pmu_script_run::run`: `command: &mut [u8; 0x720]` (1824 B), `frame: &mut [u8; 255]` (255 B).
- `m40_memclk_script::MAX_WORDS`: 448 `u32` (1792 B).
- `pll_limits::PllLimits`: ~2.2 KiB (already noted in `pll_limits.rs:61`).
- `vbios_memclk::STRAP_BLOCK_BYTES`: 3584 B per strap.

## Remaining Observations / Unproven (Not Changed)

- **Live GPU behavior is unproven**: `maxwell_devinit` modes 1–3, `pmu_script_run`, `m40_memclk_script`, `pmu_init::locate_consumed`, and `GM200_QUEUES` have not run on the real M40 in this integration branch.
- **`maxwell_devinit` mode 3 (`PRE_OS`) race (guess / unproven)**: `gm200_devinit::post` starts `PRE_OS` without waiting (matching nouveau `gm200_devinit_preos`), after which `boot_maxwell_pascal_pre_gsp_inner` proceeds to `gm200_boot_acr_and_fecs`, which resets the PMU. Whether `PRE_OS` needs time to finish on a real M40 is untested.
- **`maxwell_devinit` busy-wait duration**: `gm200_devinit::post` polls `0x10a040` up to `20_000 * 100 us` (2 s) via `nv_rs_os_busy_us` (`udelay`), holding the GPU register mutex (same pattern as `devinit_bringup.rs`).
- **`maxwell_devinit` `read_prom` lacks checksum validation**: `gm200_devinit` validates ROM headers/BIT/app spans, not PCI ROM image checksums; transient read corruption inside payload bytes would not be caught before uploading to the PMU.
- **`maxwell_devinit > 3` not rejected**: values above 3 behave identically to `mode == 3`.
- **`adapter_start.rs:2591-2600` (from merge `f2081c0b`, not modified)**: after wrapping past a `mhdr[0] == 0` rewind slot to `msgq_off`, `gm200_pmu_cmd_sync` does not re-check that the second `mhdr[0]` is nonzero.
- **`m40_memclk_script::value_before`**: a `Step::Mask` after `Step::Wait` on the same register reuses the earlier `Write`/`Mask` value rather than re-reading hardware; harmless for status-only `Wait` registers, worth remembering when writing real switch scripts.
- **`m40_memclk_script::Step::Mask` semantics**: `(old & !mask) | bits` matches nouveau `nvkm_mask`; callers must ensure `bits & !mask == 0` unless intentionally setting bits outside `mask`.
- **`pmu_script_run::run` caller contract**: `expired` must eventually return `true`; if `expired` never returns `true`, the loop never ends.
- **`pmu_seq_script::rpc::encode_inline` / `Builder::write`**: untouched (oracle-pinned); direct callers bypassing `pmu_script_run::run` and `m40_memclk_script::encode` are not shielded from `0x10a250`.
- **`vbios_memclk.rs:931`**: `(&mut block[at..at + ENTRY_BYTES]).try_into().unwrap()` is safe given the preceding slice bound; left untouched (oracle-pinned).
- **Linux kernel `.ko` build**: not run here (macOS offline review; `tower_build.sh` is orchestrator-only).
