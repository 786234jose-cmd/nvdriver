# Line-by-Line Review of `card_test1.sh` (Current 71-Line Version)

Reviewed file: `/Users/jose/nvdriver-dev/card_test1.sh` (71 lines, updated 2026-12-19 08:42; read-only, not modified).  
Driver source cross-checked against `m40-integration` at `61de21ed` inside this worktree.

> **Important scope note:** `/usr/local/sbin/qwen-autostart.sh`, the tower's systemd units, display-manager config, `nvidia-persistenced` setup, memory-clock persistence mechanism, and installed coreutils/util-linux versions cannot be inspected from this Mac. Items depending on those files are marked **Unverified on tower**.

---

## What Changed Since the Earlier 50-Line Version

The 08:42 update fixed most of the highest-severity issues from the first review:
- Added `set -u` (line 6), documented exit codes `0`/`1`/`2`/`3` (line 4), and added a detached-run recommendation (`setsid nohup`, line 5).
- Moved root check (line 11) and `flock` (line 12) before opening `$L` (line 13); switched `say` to `%F %T` timestamps.
- Added `card_ok()` requiring `setpci -s $B 0.w == 10de` (line 16), checked in preflight (line 25), `put_back` (line 36), after `insmod` (line 62), and after `open` (line 64).
- Added preflight checks for required binaries (line 21), `KO`/`FW`/`AUTO` existence (line 22), `nvidia_rs` not loaded (line 23), vermagic of `$KO` and all 4 stock modules (line 24), initial `/health` (line 26), `/dev/dri/*` in `fuser` (line 27), and pre-test `nvidia-smi` snapshot (line 28).
- Added `put_back()` (lines 34-45) with `trap '' INT TERM HUP`, `modprobe` of missing stock modules, `systemctl start nvidia-persistenced`, `8>&- 9>&-` on `AUTO` (see redirection nuance below), `nvidia-smi` retry checking `"Tesla M40"`, 300 s `/health` loop calling `restart_needed` on failure, and preserved exit code `$1`.
- Added `on_signal` and `EXIT` traps (lines 46-47) and replaced the subshell pipeline `dmesg -W | while` with direct `dmesg -W` (line 50).
- Added post-wait `pgrep -x llama-server` check (line 53), `systemctl stop nvidia-persistenced` (line 54), and post-unload re-check that stock modules did not come back (line 56).
- Removed misleading `maxwell_devinit=1` from `"engines off"` (line 68), switched both attempts to `pci_target=$B` (lines 68, 70), checked `devnode` existence explicitly (line 61), and scanned new `dmesg` lines using the actual decimal format `MAXWELL-STAGE 111 ` (`kernel-open/nvidia/gpu_owner.c:1965`, line 65).

---

## Remaining Ways the 71-Line `card_test1.sh` Can Leave the Tower Degraded or Without a Working Model

1. **`put_back` does not verify `clocks.mem` (3505 MHz) or `memory.total` (lines 38-44):** Line 40 checks only `grep -q "Tesla M40"`. Line 44 logs `clocks.mem` *after* declaring recovery healthy without checking it returned to `+1000` (3505 MHz). If unloading `nvidia` and killing `Xorg` dropped the memory clock offset to stock 3004 MHz and `qwen-autostart.sh` did not re-apply it, the script exits `0`/`1` claiming recovery succeeded. Lines 38 (`systemctl start nvidia-persistenced`) and 39 (`qwen-autostart.sh`) also ignore exit codes.
2. **`unload_ours` ignores `unbind` exit status (lines 30-31):** `unbind rc $?` is logged, then `rmmod nvidia_rs` runs unconditionally even if `unbind` failed or timed out.
3. **`Xorg` kill fallthrough and unverified restart (lines 39, 54):** Line 54 kills `Xorg` abruptly without checking whether `Xorg` actually exited after 20 s or whether a display manager respawns it, and `put_back` relies entirely on `qwen-autostart.sh` (**Unverified on tower**) to restart `Xorg` if needed.
4. **Unverified `qwen_swap.py` stop (lines 52-53):** `pkill -u $U -f '^python3 -I /home/zayzay/qwen_swap.py'` ignores `pkill` rc and only verifies `llama-server` exited, not `qwen_swap.py` itself (if started with a different argv, it could respawn `llama-server` or trigger driver reloads). Auto-restart systemd units/watchdogs are not paused (**Unverified on tower**).
5. **Uninterruptible kernel `D` state (lines 30-31, 60, 63):** `timeout -k 10` cannot break a thread stuck in kernel `D` state such as `wait_for_completion(&owner->runtime_ready)` (`kernel-open/nvidia/gpu_owner.c:1831`). The script can still hang indefinitely holding `/tmp/m40.lock` with the model stopped.
6. **Left-to-right redirection in `put_back` line 39 (`>&8 2>&8 8>&- 9>&-`):** Closes fd `8` and fd `9`, but stdout (`1`) and stderr (`2`) of `qwen-autostart.sh` remain dups pointing to `$L`. Background daemons spawned by `qwen-autostart.sh` can still hold `$L` open indefinitely unless `qwen-autostart.sh` redirects their stdio.
7. **Post-unload gaps between `"engines off"` and `"engines on"` (line 69):** Line 69 does not scan `dmesg` for kernel errors emitted during `unbind`/`rmmod` and does not re-check `card_ok` before line 70's `insmod` (line 70 checks `card_ok` only after `insmod` and devnode wait).
8. **`dmesg` line-offset scan fragility (lines 59, 65):** `MARK=$(dmesg | wc -l)` breaks if the kernel ring buffer wraps during a noisy load/open. The grep pattern omits `kernel panic`, `Xid `, `PRI fault`, and `nvidia_rs.*error/fail/timeout`, and `head -3` truncates subsequent errors.

---

## Line-by-Line Review

| Line(s) | Severity | Code / Behavior | Status & Notes |
|---:|:---:|---|---|
| 1-5 | INFO | Header, exit codes `0`/`1`/`2`/`3`, detached run hint | Clear and accurate. |
| 6 | INFO | `set -u` | Good; catches unset variables. |
| 7 | LOW | `R=${FAKE_ROOT:-}; B=...; DEV=...` | `FAKE_ROOT` allows environment redirection of all paths (convenient for test harness, unexpected if inherited in prod). |
| 8-9 | INFO | Paths, `STOCK`, state flags | `FW` path matches `src/nvidia/kernel/firmware_pack.rs:11`; `DEV` matches `rmapi_node.c:12907`. |
| 11 | INFO | Root check returning `3` | Now runs before opening lock or log. |
| 12 | LOW | `exec 9>>$R/tmp/m40.lock; flock -w 60 9 \|\| ...` | Unquoted path; does not reject symlink (`[ ! -L ... ]`). |
| 13 | LOW | `exec 8>>"$L"; say(){ date '+%F %T' ... sync "$L" ... }` | Does not reject symlinked `$L`; runs after root and lock. |
| 14-15 | INFO | `refuse()` and `loaded()` helpers | Clean. |
| 16 | INFO | `card_ok()` (`-e` + `setpci -s $B 0.w == 10de`) | Fixes earlier empty-string `!= ffff` bug. (PCI vendor hex is lowercase `10de` from `setpci`.) |
| 17 | LOW | `stop_log(){ [ -n "$K" ] && kill $K 2>/dev/null; K=; }` | Does not `wait "$K"` after `kill`, leaving a brief zombie until script exits. |
| 18 | INFO | `restart_needed()` | Clears `EXIT` trap, logs `RESULT 2`, calls `stop_log`, exits `2`. |
| 21 | LOW | Required command preflight | Checks 14 tools; omits `ps`, `pgrep`, `pkill`, `tee`, `wc`, `tail`, `grep`, `head`, `sync`, `date` (standard on Ubuntu, still nice to note). |
| 22-23 | INFO | Non-empty `KO`/`FW`/`AUTO` and `nvidia_rs` not loaded | Good; also logs full `KO` hash on line 28 (still no `FW` hash). |
| 24 | LOW | Vermagic check for `$KO` and 4 stock modules | Unquoted `$m` (safe here because `$KO` has no spaces). Verifies stock `nvidia` can be reloaded before stopping production. |
| 25-26 | INFO | Initial `card_ok` and `:8090/health` check | Ensures test does not start on an already-broken card/model. |
| 27 | LOW | `fuser $R/dev/nvidia* $R/dev/dri/*` | Fixed missing-`fuser` risk (line 21) and added `/dev/dri/*`. Still omits `/dev/nvidia-caps/*`; `systemd-logind` is allowed so DRM master seats do not block the test; `ps -o comm=` exit race fails closed via `*)`. |
| 28 | INFO | Log 16-char `KO` SHA-256 + `nvidia-smi` baseline | Good baseline capture; consider storing full SHA-256 and `clocks.mem` numerically for line 44 comparison. |
| 30 | HIGH | `unload_ours()` `unbind` | Logs `unbind rc $?` but **ignores non-zero rc**, falling through to `rmmod`. `timeout -k 10` cannot break kernel `D` state. |
| 31 | INFO | `timeout -k 10 60 rmmod nvidia_rs 2>&8; ... ! loaded nvidia_rs` | Properly checks `! loaded nvidia_rs` after `rmmod`. |
| 34 | INFO | `put_back()`: masks `INT TERM HUP`, clears `EXIT` trap | Prevents mid-recovery interruption and recursive trap execution. |
| 35-36 | INFO | Unload `nvidia_rs` if loaded, then `card_ok` | Refuses to reload stock `nvidia` if `nvidia_rs` stays loaded or card left the bus. |
| 37 | INFO | `modprobe $m` for any missing stock module | Handles partial-unload stacks cleanly. |
| 38 | LOW | `systemctl start nvidia-persistenced 2>&8` | Exit code ignored; **Unverified on tower** whether `nvidia-persistenced` is managed via systemd and enables persistence mode (`-pm 1`). |
| 39 | MEDIUM | `bash "$AUTO" >&8 2>&8 8>&- 9>&-; say "autostart rc $?"` | Exit code ignored (relies on lines 40-43). Redirections evaluate left-to-right, so `1`/`2` remain duped to `$L` even after `8>&-` (spawned daemons may hold `$L` open). Contents of `qwen-autostart.sh` are **Unverified on tower**. |
| 40-41 | HIGH | `nvidia-smi` poll for `"Tesla M40"` | Only verifies device name appears — does **not** verify `memory.total` or `clocks.mem == 3505 MHz` (`+1000`). |
| 42-43 | INFO | 300 s `/health` loop calling `restart_needed` on failure | Fixes the earlier silent exit-0 bug. Still only checks HTTP 200 on `/health`, not an actual completion reply. |
| 44 | HIGH | Logs `name,driver_version,clocks.mem` | Informational only; does not warn or fail if `clocks.mem` stayed at stock 3004 MHz instead of production 3505 MHz. |
| 45 | INFO | Logs `RESULT 0` / `RESULT 1`, calls `stop_log`, exits `$1` | Properly preserves test outcome! |
| 46-47 | INFO | `on_signal` and `EXIT` traps | Good protection against `INT`/`TERM`/`HUP` and unexpected early exit after `CHANGED=1`. Note: `SIGKILL` or a kernel hang cannot be caught. |
| 50 | MEDIUM | `dmesg -W >&8 2>/dev/null 9>&- & K=$!` | No check that `dmesg -W` stayed alive (errors silenced via `2>/dev/null`), no size cap/throttle on log storms, `stop_log` skips `wait "$K"`. |
| 51 | INFO | `CHANGED=1` | Set right before stopping production. |
| 52-53 | HIGH | `pkill -u $U -f '^python3 -I /home/zayzay/qwen_swap.py'` + `pgrep -x llama-server` | Better than 50-line version because line 53 aborts if `llama-server` stays alive, but `pkill` rc is ignored and `qwen_swap.py` itself is never checked with `pgrep` (different argv misses it and risks respawn). |
| 54 | HIGH | `systemctl stop nvidia-persistenced; pkill -x Xorg; ...` | Ignores `systemctl stop` rc; 20 s `Xorg` loop exits silently even if `Xorg` is still running; no display-manager pause; relies on `qwen-autostart.sh` to restore `Xorg` if needed (**Unverified on tower**). |
| 55-56 | INFO | Unload `STOCK` modules and re-check none came back | Good defense against auto-reload races. |
| 59 | MEDIUM | `attempt()`: `MARK=$(dmesg \| wc -l)` | Ring-buffer wrap between lines 59 and 65 silently drops or misaligns the slice. |
| 60-61 | INFO | `insmod` (with `2>&8`) and explicit `devnode` existence check | Properly logs errors and fails fast if `$DEV` does not appear. |
| 62, 64 | INFO | `card_ok` after `insmod` and after `open` | Good coverage of bus drops during load or open. |
| 63 | LOW | `python3 -I -c '...' "$DEV" >&8 2>&8` | Uses `sys.argv[1]` cleanly; does not pass `9>&-` (short-lived process, minor unless it hangs in `D` state). Still vulnerable to uninterruptible `D` state in `gpu_owner.c:1831`. |
| 65 | MEDIUM | `dmesg \| tail -n +$((MARK+1)) \| grep -E '...\|MAXWELL-STAGE 111 \|Call Trace' \| head -3` | Correctly uses decimal `111` matching `gpu_owner.c:1965` (`"MAXWELL-STAGE %u detail=%08x\n"`), whereas `maxwell_devinit.rs:14` comment is stale (`0x6N`). Pattern still omits `kernel panic`, `Xid `, `PRI fault`, `nvidia_rs.*error/fail/timeout`; `head -3` hides later errors. |
| 66 | INFO | Fails if `r != 0` or `bad` non-empty | Clean. |
| 68 | INFO | `attempt "engines off" runtime_engines=0 live_pci_irq=0 pci_target=$B` | Fixed both earlier bugs: removed unused `maxwell_devinit=1` and restricted `pci_target=$B`. |
| 69 | MEDIUM | `unload_ours \|\| restart_needed ...` | Does not scan `dmesg` for errors during `unbind`/`rmmod`, and does not re-check `card_ok` before line 70's `insmod`. |
| 70 | INFO | `attempt "engines on" runtime_engines=1 maxwell_devinit=2 live_pci_irq=0 pci_target=$B` | `runtime_engines=1` with default `bringup=0` resolves to `(true, 9)` (`adapter_start.rs:5267-5276`). `pci_target=$B` is properly scoped. |
| 71 | INFO | `put_back 0 "the combined driver started the M40"` | Note `"started the M40"` means `open()`/`close()` succeeded with no matched `dmesg` line — not VRAM/CUDA/engine usability. |

---

## Driver-Source Facts Verified Locally (`m40-integration` @ `61de21ed`)

- **`MAXWELL-STAGE %u` decimal log format:** `kernel-open/nvidia/gpu_owner.c:1965` emits `dev_alert(..., "MAXWELL-STAGE %u detail=%08x\n", stage, detail)`, so stage `0x6f` prints as `MAXWELL-STAGE 111 detail=...`, matching `card_test1.sh:65`. (Stale doc comment in `src/nvidia/kernel/maxwell_devinit.rs:14` still says `0x6N`.)
- **`runtime_engines=1` with default `bringup=0` runs level 9:** `kernel-open/nvidia/gpu_owner.c:200`, `src/nvidia/kernel/adapter_start.rs:5267-5276`.
- **`pci_target=$B` restricts binding to the M40:** `kernel-open/nvidia/pci_driver.c:58-84`.
- **Firmware and devnode paths match driver:** `src/nvidia/kernel/firmware_pack.rs:11` (`nvidia-rs/580.178.04/gm20x.fw`), `kernel-open/nvidia/rmapi_node.c:12907` (`/dev/nvidia-rs-rmapi-gpu%d`).
- **Uninterruptible wait in runtime start:** `kernel-open/nvidia/gpu_owner.c:1831` uses `wait_for_completion(&owner->runtime_ready)`.

---

## Items Unverified (Tower-Only)

- Contents, error handling, exit code, and daemon stdio redirection of `/usr/local/sbin/qwen-autostart.sh`.
- Whether `qwen-autostart.sh` restores `Xorg`, persistence mode (`-pm 1`), and the production `+1000` (3505 MHz) memory clock offset after `rmmod nvidia`.
- Whether `nvidia-persistenced` is controlled by systemd and restores `-pm 1` on `systemctl start`.
- Whether any systemd unit, watchdog, display manager, or cron job respawns `qwen_swap.py`, `llama-server`, or `Xorg`.
- Exact argv of running `qwen_swap.py` (whether it matches `^python3 -I /home/zayzay/qwen_swap.py`).
- Exact `dmesg -W`, `sync <file>`, and `setpci` behavior/flags on `ubuntu-tower`.
