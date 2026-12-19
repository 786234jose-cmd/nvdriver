# Line-by-Line Review of `card_test1.sh`

Reviewed file: `/Users/jose/nvdriver-dev/card_test1.sh` (50 lines, read-only; not modified).  
Driver source cross-checked against `m40-integration` at `61de21ed` inside this worktree.

> **Important scope note:** `/usr/local/sbin/qwen-autostart.sh`, the tower's systemd units, display-manager config, `nvidia-persistenced` setup, memory-clock persistence mechanism, and installed coreutils/util-linux versions cannot be inspected from this Mac. Items depending on those files are explicitly marked **Unverified on tower**.

---

## Executive Summary: Ways `card_test1.sh` Can Leave the Tower Without a Working Model

1. **No signal `trap` (lines 1-50):** If SSH drops (`SIGHUP`), `Ctrl-C` (`SIGINT`), or `SIGTERM` arrives after lines 29-31 stop `qwen_swap.py`/`Xorg` and unload stock `nvidia`, `stock_back` never runs. The tower is left with no driver and no model server (and `/tmp/m40.lock` released while the card is unbound).
2. **Unverified recovery prerequisites before stopping production (lines 9-12, 22-24, 29-31):** Production is stopped without first checking that `/usr/local/sbin/qwen-autostart.sh` exists/is executable, that `stock` `nvidia.ko` matches `$(uname -r)` (e.g. after an unattended kernel/DKMS change), or that `nvidia-smi`, `curl`, `setpci`, `fuser`, and `dmesg` exist.
3. **Silent failure when the model does not come back (lines 22-25, 50):**
   - `bash /usr/local/sbin/qwen-autostart.sh 9>&-` ignores its exit code.
   - The 180-second `curl` health loop (line 24) exits silently if `/health` never succeeds.
   - The script then finishes with **exit code 0**, masking both model-recovery failure and test failure.
4. **Card drop-off after `unload` or during `stock_back` is not checked (lines 19-22, 43, 45):** PCI presence/`setpci` is only checked once inside `try` (line 43). If the card drops off the bus during `unload` (line 45) or `stock_back`'s `unbind`/`rmmod` (lines 19-20), `stock_back` calls `qwen-autostart.sh` anyway against a missing/dead PCI device.
5. **Memory clock offset / `Xorg` / persistence mode loss (lines 22-23, 30):** Line 30 runs `nvidia-smi -pm 0` and kills `Xorg`, and line 31 unloads stock `nvidia` (which resets GPU clocks to stock unless restored). `stock_back` never re-enables persistence mode, never restarts `Xorg` itself, and does not validate that `clocks.mem` returned to the expected 3505 MHz (`+1000`). Whether `qwen-autostart.sh` restores all three is **Unverified on tower**.
6. **Partial unload / respawning consumers (lines 12, 29-31):**
   - `pkill -u $U -f '^python3 -I /home/zayzay/qwen_swap.py'` fails silently if argv differs (e.g. `/usr/bin/python3`), and the 60 s `llama-server` loop exits silently even if `llama-server` is still running.
   - `nvidia-persistenced` is allowed on line 12 but never stopped; `Xorg` may be respawned by a display manager; systemd/watchdogs are not checked.
   - If `rmmod nvidia_drm` succeeds and `rmmod nvidia` later fails, `stock_back` is called with the stock module stack half-unloaded.
7. **Uninterruptible kernel hang (`D` state) on `open` / `unbind` / `rmmod` (lines 19-20, 33, 45):** `timeout 60` cannot interrupt a process stuck in uninterruptible sleep (`D` state), such as `wait_for_completion(&owner->runtime_ready)` in `kernel-open/nvidia/gpu_owner.c:1831`. The script can hang indefinitely holding `/tmp/m40.lock` with the model stopped.
8. **`dry open` does not actually test `maxwell_devinit=1` (line 47):** Verified in driver source! With `runtime_engines=0`, `rmapi_node.c:10407` and `13357` and `gpu_owner.c:1733` skip `nv_rs_gpu_owner_runtime_start()`, and `src/nvidia/kernel/adapter_start.rs:4360` also guards `maxwell_devinit::run` with `if runtime && profile.id == ChipId::Gm200`. Thus the "dry open" gives false confidence before proceeding directly to `runtime_engines=1 maxwell_devinit=2`.
9. **`pci_target=*` is wider than `$B` (lines 19, 45, 47-48):** Passing `'pci_target=*'` instructs `nvidia_rs` to bind *every* matching NVIDIA PCI device (`kernel-open/nvidia/pci_driver.c:58-84`), while `unload` and `stock_back` only unbind `0000:01:00.0`. Safe only while the M40 is the sole NVIDIA device; fragile if another card is added.
10. **Leaked `dmesg -W` and inherited fd 8 (lines 14, 20, 22-23, 25, 43):**
    - `kill $K` kills only the background subshell `(...)`, not necessarily its child `dmesg -W` or `while` loop; line 43 (`exit 2`) does not kill `$K` at all.
    - `sync $L` on every kernel log line can stall I/O or fill disk during a log storm.
    - Line 22 closes fd `9>&-` but leaves fd `8` (`$L`) open when running `qwen-autostart.sh`, so spawned daemons (`qwen_swap.py`, `llama-server`, `Xorg`) can inherit an open handle to `/home/zayzay/card-test1.log`.

---

## Line-by-Line Review

| Line(s) | Severity | Code / Behavior | Finding & Risk | Suggested Fix |
|---:|:---:|---|---|---|
| 1-4 | INFO | Shebang & header comments | Accurate intent note; states not run without owner OK. | Add `set -uo pipefail` (handling explicit rc checks deliberately). |
| 5 | LOW | `KO=...; B=0000:01:00.0; L=...; U=zayzay` | Hardcoded paths/BDF/user; `L` is in `/home/zayzay` written by root (likely created `root:root`). | Allow override or validate paths; check free disk space before logging. |
| 6 | MEDIUM | `exec 8>>$L; say(){ ... sync $L; ... }` | Opens `$L` *before* root check (line 7) and `flock` (line 8), so non-root or concurrent runs can fail/interleave on `$L`. `date +%T` omits date (ambiguous past midnight). Unquoted `$L`. `sync` per line hurts under log storms. | Move `exec 8>>"$L"` after root and `flock`; use ISO-8601 UTC timestamps; quote `"$L"`; throttle/cap log size. |
| 7 | LOW | `[ "$(id -u)" = 0 ] \|\| ...` | Runs after line 6 already tried opening `$L`. | Run root check before opening log or lock files. |
| 8 | MEDIUM | `exec 9>/tmp/m40.lock; flock -w 60 9 \|\| ...` | Uses `>` (truncates) instead of checking for symlink / non-regular file (partially mitigated by Linux `fs.protected_symlinks=1`). No `trap` installed after stopping production, so signals leave card down. | Guard `[ ! -L /tmp/m40.lock ]`; install `trap` once production is stopped to invoke recovery (when safe) and kill `dmesg`. |
| 9 | MEDIUM | `modinfo -F vermagic $KO ...` | Does not verify `[ -f "$KO" ]` or check if `nvidia_rs` is already loaded. Does **not** verify stock `nvidia` module matches `$(uname -r)` before unloading stock! Does not verify `qwen-autostart.sh`, `nvidia-smi`, `curl`, `setpci`, `fuser`, `dmesg`, `timeout`, `sha256sum`, `python3` exist. | Preflight all required binaries, `modinfo -F vermagic nvidia == $(uname -r)`, `[ -x /usr/local/sbin/qwen-autostart.sh ]`, and `[ ! -d /sys/module/nvidia_rs ]`. |
| 10 | INFO | `[ -s /lib/firmware/nvidia-rs/580.178.04/gm20x.fw ]` | Path matches `src/nvidia/kernel/firmware_pack.rs:11` (`nvidia-rs/580.178.04/gm20x.fw`). Only checks non-empty, not readability/hash/format. | Log `sha256sum` of `gm20x.fw` for reproducibility. |
| 11-12 | HIGH | `for p in $(fuser /dev/nvidia* 2>/dev/null); ...` | If `fuser` is missing, `2>/dev/null` hides the error and the loop vacuously passes! Glob `/dev/nvidia*` misses `/dev/nvidia-caps/*` and `/dev/dri/*` (DRM/render nodes). `nvidia-persiste*` matches truncated `nvidia-persistenced` (`TASK_COMM_LEN`=15), so it is allowed through, yet line 30 never stops it. Also does not check if `/sys/bus/pci/devices/$B` exists and has vendor `10de` before touching anything. | Require `fuser` in preflight; inspect `/dev/nvidia-caps/*` and `/dev/dri/*` too; fail if PCI device missing or vendor != `10de`. |
| 13 | INFO | `say "=== card test 1, module $(sha256sum $KO ...)"` | Good provenance logging; only captures first 12 hex chars. | Record full SHA-256 and pre-test `nvidia-smi` state (clocks, persistence mode, driver version, VRAM). |
| 14 | MEDIUM | `( dmesg -W \| while ...; do ... sync $L; done ) 8>&- 9>&- & K=$!` | Good that it closes fds 8 and 9 and uses `-W` (new messages only, assuming util-linux supports `-W`). **Bug:** `kill $K` only kills the subshell, often leaving `dmesg -W` and `while` orphaned. Calling `sync $L` per line stalls I/O on storms. Silent if `dmesg -W` fails. | Run `dmesg -W` directly (or track its PID / process group with `setsid` and kill `-PGID`, then `wait`); avoid per-line `sync` inside high-rate loops or cap output. |
| 15 | INFO | Blank line | — | — |
| 16-18 | LOW | `stock_back()` entry & `[ -d /sys/module/nvidia_rs ]` | Good guard checking whether `nvidia_rs` is loaded. | Also check if `nvidia_rs` is already in use via `fuser /dev/nvidia-rs*` before unbinding. |
| 19 | HIGH | `echo $B \| timeout 60 tee .../unbind >/dev/null` | Return code of `unbind` is **ignored**; proceeds directly to `rmmod` even if `unbind` failed or timed out. `timeout` without `--kill-after` only sends SIGTERM, and cannot interrupt kernel `D` state. Only unbinds `$B` despite `pci_target=*`. Errors discarded to `/dev/null`? Only stdout is `/dev/null`; stderr is not logged to `$L`. | Check and log `unbind` exit status and stderr; use `timeout --kill-after=10 60`; verify `[ ! -e /sys/bus/pci/drivers/nvidia_rs/$B ]`. |
| 20 | MEDIUM | `timeout 60 rmmod nvidia_rs \|\| { ... kill $K; exit 2; }` | Good that it refuses to run `qwen-autostart.sh` if `nvidia_rs` stays loaded. **Bug:** `kill $K` may leave `dmesg -W` orphaned; cannot escape kernel `D` state; stderr of `rmmod` not logged to `$L`. | Log `rmmod` stderr to `$L`; cleanly stop `dmesg -W` process group; verify `[ ! -d /sys/module/nvidia_rs ]`. |
| 21 | INFO | `fi` | — | — |
| 22 | HIGH | `bash /usr/local/sbin/qwen-autostart.sh 9>&-` | **1.** Ignores exit code. **2.** Leaves fd `8` (`$L`) inherited by any daemon spawned by `qwen-autostart.sh`. **3.** Does **not** verify PCI device is still present and vendor ID is `10de` first (card could have dropped during `unload` or `rmmod`). **4.** Contents of `qwen-autostart.sh` are **Unverified on tower** (must reload all stock modules, re-enable `-pm 1`, restore `+1000`/3505 MHz memory clock, restart `Xorg` if needed, and start `qwen_swap.py`). | Check PCI presence + `setpci` == `10de` first; pass `8>&- 9>&-`; check and log exit code of `qwen-autostart.sh`. |
| 23 | MEDIUM | `if timeout 30 nvidia-smi --query-gpu=...` | Checks only exit code, not output content (`memory.total`, `clocks.mem` == expected 3505 MHz, no `[N/A]` / error strings). If `qwen-autostart.sh` loads modules asynchronously, this check may race and falsely report failure. Leaves `dmesg -W` orphaned on `exit 2`. | Retry `nvidia-smi` briefly (e.g. up to 30 s) and validate expected VRAM and `clocks.mem` against pre-test snapshot; warn loudly if clocks dropped to stock. |
| 24 | HIGH | `for i in $(seq 1 180); do curl -sf -m 3 127.0.0.1:8090/health ...` | **If all 180 attempts fail, loop exits cleanly with NO error message and script exits 0!** Cold-load of Qwen4-35B-A3B may take >180 s or `/health` may return 200 without verifying an actual reply (Wait: depends on `qwen_swap.py`, **Unverified on tower**). | Track `up=0`/`up=1`; on failure log `RESULT: model server did NOT come back` and return/exit non-zero (`2`). |
| 25-26 | LOW | `kill $K` / `}` | Does not kill `dmesg -W` child or `wait $K`. Returns 0 even if test failed earlier. | Stop `dmesg -W` via PGID/PID and `wait`; propagate overall test & recovery status. |
| 27 | INFO | Blank line | — | — |
| 28 | INFO | `say "stopping the model and stock 580"` | Clear log marker. | Record pre-test running state (`qwen_swap.py`, `llama-server`, `Xorg`, `nvidia-persistenced`, `nvidia-smi -q` clocks/pm) before stopping anything. |
| 29 | HIGH | `pkill -u $U -f '^python3 -I /home/zayzay/qwen_swap.py'; for i in $(seq 1 60); do pgrep -x llama-server ...` | Exact anchored regex misses `/usr/bin/python3` or different flags; `pkill` rc ignored. 60 s wait loop exits silently even if `llama-server` is still running! Does not pause any systemd service/watchdog/cron that restarts `qwen_swap.py`. | Confirm both `qwen_swap.py` and `llama-server` actually exited (fail before unloading if still running). Pause/check auto-restart units (**Unverified on tower**). |
| 30 | HIGH | `nvidia-smi -pm 0 >/dev/null; pkill -x Xorg; for i in $(seq 1 20); do pgrep -x Xorg ...` | Ignores `nvidia-smi -pm 0` rc/stderr. Abruptly kills all `Xorg` processes without stopping display manager (may respawn and race with `rmmod`/`insmod`). Does not stop `nvidia-persistenced`. Silent after 20 s if `Xorg` is still running. Disabling `-pm` and killing `Xorg` can lose persistence mode and clock offset if `qwen-autostart.sh` does not restore them. | Check rc, stop `nvidia-persistenced` / display manager cleanly if needed, fail before `rmmod` if `Xorg` or any GPU user remains. |
| 31 | HIGH | `for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do ... rmmod $m \|\| { ... stock_back; exit 1; }; done` | If `nvidia_drm` unloads and `nvidia` fails to unload, `stock_back` sees a half-unloaded stack. Does not handle other holders (`nvidia_peermem`, vtconsole/fbcon). Does not verify `/sys/module/nvidia` is gone after loop (auto-reload race). Note: `stock_back` returning cleanly leads to `exit 1` (good) or `exit 2` if `stock_back` fails. | Log `fuser`/module refcounts on failure; verify all 4 modules are absent before `insmod nvidia_rs.ko`; ensure `qwen-autostart.sh` safely handles partial stacks. |
| 32 | INFO | Blank line | — | — |
| 33-38 | MEDIUM | `open_once(){ timeout 60 python3 -I - >&8 2>&8 <<'P' ...` | Hardcodes `/dev/nvidia-rs-rmapi-gpu0`; `timeout 60` cannot interrupt kernel `D` state in `wait_for_completion(&owner->runtime_ready)` (`kernel-open/nvidia/gpu_owner.c:1831`). Opens and closes immediately with no ioctl or check — does not verify VRAM sizing, engines, or CUDA. | Parameterize device node; note D-state limitation (use `timeout --kill-after=10 60`); check `dmesg` for error stages afterward. |
| 39 | INFO | Comment explaining `insmod` preserves boot-time blacklist | Accurate design choice. | Keep `insmod` (never `modprobe` or `install.sh`). |
| 40 | MEDIUM | `timeout 120 insmod $KO "$@" \|\| { ... return 1; }` | `insmod` stdout/stderr are not redirected to `$L` (lost if SSH drops). Returns 1 cleanly so caller falls through to `stock_back`. | Redirect `insmod` output to `$L` (e.g. `>&8 2>&8`); use `--kill-after=10`. |
| 41 | LOW | `for i in $(seq 1 20); do [ -e /dev/nvidia-rs-rmapi-gpu0 ] && break; sleep 0.5; done` | If devnode never appears within 10 s, does not fail explicitly before calling `open_once` (which then raises `IndexError`). | Check `[ -e ... ]` after loop and log a clear failure before returning 1. |
| 42 | MEDIUM | `open_once; r=$?; say "$n: open rc $r"` | Only checks PCI bus presence on line 43 *after* `open_once` (so if the card fell off during `insmod`, it waits 10 s and calls `open_once` first). | Check PCI presence/vendor ID both *before* and *after* `open_once`. |
| 43 | HIGH | `if [ ! -e /sys/bus/pci/devices/$B ] \|\| [ "$(setpci -s $B 0.w)" = ffff ]; then ... exit 2; fi` | **1.** `exit 2` does **not** kill `$K` (leaks `dmesg -W`). **2.** If `setpci` fails and prints empty string `""`, `"" != ffff`, so the failure is missed! **3.** Only tests `ffff` rather than expecting `10de` (misses `0000` or read error). | Check `[ "$(setpci -s "$B" 0.w 2>/dev/null)" != "10de" ]` (and `setpci` exit code); stop `$K` cleanly before exiting 2. |
| 44 | INFO | `return $r; }` | Propagates `open_once` return code. | — |
| 45 | HIGH | `unload(){ echo $B \| timeout 60 tee .../unbind >/dev/null; timeout 60 rmmod nvidia_rs; r=$?; ... }` | `unbind` exit status is **ignored**; stderr of `tee` and `rmmod` is not logged to `$L`; only unbinds `$B` even though `pci_target=*` was passed; no PCI bus check *after* `unload`! | Check and log `unbind` rc and stderr, verify unbind path gone, verify `rmmod` rc and `/sys/module/nvidia_rs` gone, and verify `setpci -s "$B" 0.w == 10de` after `unload`. |
| 46 | INFO | Blank line | — | — |
| 47 | HIGH | `if try "dry open" runtime_engines=0 maxwell_devinit=1 live_pci_irq=0 'pci_target=*' && unload; then` | **MAJOR logic bug verified in source:** with `runtime_engines=0`, `rmapi_node.c:10407` and `13357` and `gpu_owner.c:1733` skip `nv_rs_gpu_owner_runtime_start()` entirely, and `src/nvidia/kernel/adapter_start.rs:4360` requires `runtime && profile.id == ChipId::Gm200` before calling `maxwell_devinit::run`. So `maxwell_devinit=1` (PROM shadow/parse dry run) **never runs**! It only opens the stub RMAPI node and reads attach registers (`rmapi_node.c:10355-10384`). Also `'pci_target=*'` binds every NVIDIA GPU instead of `$B`, and if `unload` fails the `else` message wrongly says `"stopped after the dry open"`. | Do not treat `runtime_engines=0 maxwell_devinit=1` as having tested `maxwell_devinit`. Use `pci_target=$B`. Separate `dry open` failure from `unload` failure in logs. |
| 48 | MEDIUM | `try "real open" runtime_engines=1 maxwell_devinit=2 live_pci_irq=0 'pci_target=*' && say "RESULT: the combined driver started the M40" \|\| ...` | `runtime_engines=1` with omitted `bringup` (default `0`, `gpu_owner.c:200`) resolves to `(true, 9)` in `adapter_start.rs:5267-5276`, so level 9 runs as intended. However, `'pci_target=*'` is broader than `$B`, and `"started the M40"` is printed based solely on `open()` returning 0 — without checking `dmesg` for `MAXWELL-STAGE 0x6f` errors, PRI faults, oopses, or warnings. Also leaves `nvidia_rs` loaded until `stock_back` (fine, though check `unload` rc and PCI bus right after). | Pass `pci_target=$B`; inspect new `dmesg` lines for `0x6f`/errors/faults before reporting success; record `test_rc`. |
| 49 | LOW | `else say "RESULT: stopped after the dry open"; fi` | Misleading if `dry open` succeeded and `unload` failed. | Report which step failed (`dry open` vs `unload`). |
| 50 | HIGH | `stock_back` | Script exits with `stock_back`'s return code (which is `0` when `kill $K` succeeds, even if `dry open`, `real open`, or the 180 s `/health` loop failed!). | Return non-zero if either the test failed (e.g. `1`) or model recovery failed (e.g. `2`). |

---

## Driver-Source Facts Verified Locally (`m40-integration` @ `61de21ed`)

- **`runtime_engines=0` skips `maxwell_devinit=1`:**
  - `kernel-open/nvidia/rmapi_node.c:10407` and `13357`: only call `nv_rs_gpu_owner_runtime_start(owner)` if `nv_rs_runtime_engines()` is true.
  - `kernel-open/nvidia/gpu_owner.c:1733`: `if (!owner || !runtime_engines) return 0;`.
  - `src/nvidia/kernel/adapter_start.rs:4360`: `if runtime && profile.id == ChipId::Gm200` guards `crate::maxwell_devinit::run(...)`.
  - `kernel-open/nvidia/rmapi_node.c:10355-10384`: explains `open()` succeeds without engine init and reads attach registers only.
- **`runtime_engines=1` with omitted `bringup` runs level 9:**
  - `kernel-open/nvidia/gpu_owner.c:200`: `bringup` defaults to `0`.
  - `src/nvidia/kernel/adapter_start.rs:5267-5276`: `resolve_bringup_mode()` returns `(true, 9)` when `bringup == 0 && runtime_engines == true`.
- **`pci_target=*` matches every PCI device probed by `nvidia_rs`:**
  - `kernel-open/nvidia/pci_driver.c:58-84`: `nv_rs_pci_target_matches()` returns `true` for any BDF when `target` is `"*"`. Passing `$B` (`0000:01:00.0`) restricts binding to the M40.
- **Firmware path matches driver:**
  - `src/nvidia/kernel/firmware_pack.rs:11` requests `nvidia-rs/580.178.04/gm20x.fw`, matching line 10.
- **Device node name matches driver:**
  - `kernel-open/nvidia/rmapi_node.c:12907` creates `/dev/nvidia-rs-rmapi-gpu%d` (minor `0` for the first GPU).
- **Uninterruptible wait in runtime start:**
  - `kernel-open/nvidia/gpu_owner.c:1831` uses `wait_for_completion(&owner->runtime_ready)` (not interruptible), so `timeout 60` cannot break a hung `open()`.
- **Not checked in full:** `nv_rs_rmapi_driver_version_supported()` (`src/nvidia/kernel/rmapi_node.rs:9468`) — assumed true under default `driver_version` / `gsp_abi` parameters, not traced in this review.

---

## Items Unverified (Tower-Only)

- Contents, error handling, and exit code of `/usr/local/sbin/qwen-autostart.sh`.
- Whether `qwen-autostart.sh` restores `nvidia-persistenced` / `nvidia-smi -pm 1`, `Xorg`, and the production `+1000` (3505 MHz) memory clock offset after stock `nvidia` is unloaded and reloaded.
- Whether `qwen-autostart.sh` tolerates a half-unloaded stock module stack (`nvidia_drm` gone, `nvidia` still loaded).
- Whether any systemd unit, watchdog, display manager, or cron job respawns `qwen_swap.py`, `llama-server`, or `Xorg`.
- Exact command line of running `qwen_swap.py` (whether it matches `^python3 -I /home/zayzay/qwen_swap.py`).
- Whether `dmesg -W`, `sync <file>`, `fuser`, `setpci`, `flock`, `timeout`, and `sha256sum` on `ubuntu-tower` support the exact flags used.
- Whether `nvidia_rs_uvm_bridge` or other companion modules are needed later (not needed for the standalone `open()` test in `card_test1.sh`).
