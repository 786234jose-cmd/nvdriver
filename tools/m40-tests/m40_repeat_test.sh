#!/usr/bin/env bash
# Repeat start / check / unload test for nvidia_rs.ko on the Tesla M40 (GM200).
# Stops immediately at the first problem.
#
# SAFETY:
# - Defaults to --dry-run (prints the plan, loads NO driver, touches NO lock/log/device).
# - Refuses to actually run unless BOTH --run-on-tower AND --owner-approved are passed,
#   as root on Linux, with stock NVIDIA modules unloaded and no GPU users active.
# - NEVER touches ~/qwen_swap.py, ~/serve_qwen4.sh, ~/llama-deploy/, model files,
#   memory clock offsets, or qwen-autostart.sh.
# - Uses insmod (never modprobe/install.sh) so any boot-time blacklist stays intact.
# - Takes /tmp/m40.lock for the duration of an active run.
#
# NOTE: Written on a Mac without a GPU or Linux kernel; syntax-checked with bash -n
# and --dry-run only. NOT executed against hardware.

set -uo pipefail

MODE="dry-run"
FLAG_RUN_ON_TOWER=0
FLAG_OWNER_APPROVED=0

KO="/home/zayzay/nvdriver-int/kernel-open/nvidia_rs.ko"
BDF="0000:01:00.0"
FW="/lib/firmware/nvidia-rs/580.178.04/gm20x.fw"
DEVNODE="/dev/nvidia-rs-rmapi-gpu0"
LOCK_FILE="/tmp/m40.lock"
LOG_FILE="/home/zayzay/m40-repeat-test.log"
CYCLES=5
DELAY_S=2
WAIT_DEV_S=10
CHECK_TIMEOUT=120
MOD_PARAMS="runtime_engines=1 maxwell_devinit=2 live_pci_irq=0"
CHECK_CMD=""
# kernel-open/nvidia/gpu_owner.c emits decimal %u ("MAXWELL-STAGE %u detail=%08x"),
# so stage 0x6f prints as "MAXWELL-STAGE 111".
DMESG_FAIL_REGEX='(BUG:|Oops:|Call Trace:|kernel panic|general protection fault|unable to handle|Xid |PRI fault|MAXWELL-STAGE (111|0x6f)([^0-9a-fA-F]|$)|bringup note (50540001|4c4700a3) (0*[1-9a-fA-F])|nvidia_rs.*(\bfail(ed|ing|ure)\b|error|timeout|hang|stuck|panic|abort))'

DMESG_PID=""
DMESG_LOG=""
LOG_OPEN=0
LOCK_HELD=0
CYCLE_STARTED=0

usage() {
    cat <<'EOF'
Usage: m40_repeat_test.sh [options]

Default mode is --dry-run (safe preview; no privileged actions).
To actually run on the tower (ONLY after stopping stock driver & production server
and getting owner approval), pass BOTH --run-on-tower AND --owner-approved.

Options:
  --dry-run                  Print plan and exit 0 without touching hardware (default)
  --run-on-tower             Enable execution mode (requires --owner-approved and root)
  --owner-approved           Confirm owner explicitly approved loading nvidia_rs.ko
  --ko PATH                  Path to nvidia_rs.ko (default: /home/zayzay/nvdriver-int/kernel-open/nvidia_rs.ko)
  --bdf BDF                  PCI BDF of the M40 (default: 0000:01:00.0)
  --fw PATH                  Expected GM20x firmware file (default: /lib/firmware/nvidia-rs/580.178.04/gm20x.fw)
  --devnode PATH             Device node to open/close (default: /dev/nvidia-rs-rmapi-gpu0)
  --log PATH                 Log file path (default: /home/zayzay/m40-repeat-test.log)
  --lock PATH                Lock file path (default: /tmp/m40.lock)
  --cycles N                 Number of start/check/unload cycles (default: 5)
  --delay-s S                Seconds to sleep between cycles (default: 2)
  --wait-dev-s S             Seconds to wait for devnode after insmod (default: 10)
  --check-timeout S          Timeout in seconds for --check-cmd (default: 120)
  --mod-params "K=V ..."     Module params WITHOUT pci_target= (always forced to --bdf)
  --check-cmd "CMD"          Optional extra check command per cycle (M40_BDF/M40_DEVNODE exported)
  --dmesg-fail-regex ERE     Override POSIX ERE for failing new dmesg lines
  --help                     Show this help
EOF
}

die_arg() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

is_uint() {
    [[ "$1" =~ ^[0-9]+$ ]]
}

require_arg() {
    if (( $# < 2 )); then
        die_arg "Missing value for $1"
    fi
}

while (( $# > 0 )); do
    case "$1" in
        --dry-run) MODE="dry-run"; shift ;;
        --run-on-tower) FLAG_RUN_ON_TOWER=1; MODE="run"; shift ;;
        --owner-approved) FLAG_OWNER_APPROVED=1; shift ;;
        --ko) require_arg "$@"; KO="$2"; shift 2 ;;
        --bdf) require_arg "$@"; BDF="$2"; shift 2 ;;
        --fw) require_arg "$@"; FW="$2"; shift 2 ;;
        --devnode) require_arg "$@"; DEVNODE="$2"; shift 2 ;;
        --log) require_arg "$@"; LOG_FILE="$2"; shift 2 ;;
        --lock) require_arg "$@"; LOCK_FILE="$2"; shift 2 ;;
        --cycles) require_arg "$@"; CYCLES="$2"; shift 2 ;;
        --delay-s) require_arg "$@"; DELAY_S="$2"; shift 2 ;;
        --wait-dev-s) require_arg "$@"; WAIT_DEV_S="$2"; shift 2 ;;
        --check-timeout) require_arg "$@"; CHECK_TIMEOUT="$2"; shift 2 ;;
        --mod-params) require_arg "$@"; MOD_PARAMS="$2"; shift 2 ;;
        --check-cmd) require_arg "$@"; CHECK_CMD="$2"; shift 2 ;;
        --dmesg-fail-regex) require_arg "$@"; DMESG_FAIL_REGEX="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) die_arg "Unknown option: $1" ;;
    esac
done

# Validate inputs in both dry-run and active mode.
if [[ ! "$BDF" =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]]; then
    die_arg "Invalid PCI BDF format: $BDF"
fi
is_uint "$CYCLES" && (( CYCLES >= 1 )) || die_arg "--cycles must be a positive integer: $CYCLES"
is_uint "$DELAY_S" || die_arg "--delay-s must be a non-negative integer: $DELAY_S"
is_uint "$WAIT_DEV_S" && (( WAIT_DEV_S >= 1 )) || die_arg "--wait-dev-s must be a positive integer: $WAIT_DEV_S"
is_uint "$CHECK_TIMEOUT" && (( CHECK_TIMEOUT >= 1 )) || die_arg "--check-timeout must be a positive integer: $CHECK_TIMEOUT"

# Split module params safely without eval, and refuse explicit pci_target= so
# wildcard binding (pci_target=*) cannot slip in.
EXTRA_PARAMS=()
INSMOD_PARAMS=()
if [[ -n "$MOD_PARAMS" ]]; then
    read -r -a EXTRA_PARAMS <<< "$MOD_PARAMS"
fi
if (( ${#EXTRA_PARAMS[@]} > 0 )); then
    for tok in "${EXTRA_PARAMS[@]}"; do
        case "$tok" in
            pci_target=*)
                die_arg "Do not pass pci_target= in --mod-params; script always enforces pci_target=$BDF"
                ;;
        esac
        INSMOD_PARAMS+=("$tok")
    done
fi
INSMOD_PARAMS+=("pci_target=$BDF")

if [[ "$MODE" == "dry-run" ]]; then
    cat <<EOF
DRY RUN (no driver loaded, no lock taken, no device or log file touched)
  ko:            $KO
  bdf:           $BDF
  fw:            $FW
  devnode:       $DEVNODE
  lock_file:     $LOCK_FILE
  log_file:      $LOG_FILE
  cycles:        $CYCLES
  delay_s:       $DELAY_S
  wait_dev_s:    $WAIT_DEV_S
  check_timeout: $CHECK_TIMEOUT
  insmod_params: ${INSMOD_PARAMS[*]}
  check_cmd:     ${CHECK_CMD:-<open/close devnode only>}
  dmesg_regex:   $DMESG_FAIL_REGEX

Planned cycle (stops immediately on first anomaly):
  1. Record dmesg line offset
  2. timeout --kill-after=10 120 insmod "$KO" ${INSMOD_PARAMS[*]}
  3. Wait up to ${WAIT_DEV_S}s for "$DEVNODE" and verify PCI vendor == 10de at $BDF
  4. Open/close "$DEVNODE" via python3 -I (timeout 60s)${CHECK_CMD:+, then run --check-cmd}
  5. Scan new dmesg lines against --dmesg-fail-regex and verify PCI vendor == 10de
  6. Verify no process holds "$DEVNODE", unbind "$BDF" (timeout 60s, check rc), rmmod nvidia_rs (timeout 60s, check rc)
  7. Verify /sys/module/nvidia_rs is absent, PCI vendor == 10de, and scan new dmesg lines

To actually run on the tower (owner approval required; stop stock 580 and model first):
  sudo bash $0 --run-on-tower --owner-approved [options]
EOF
    exit 0
fi

# Active mode requires BOTH explicit flags.
if (( FLAG_RUN_ON_TOWER != 1 || FLAG_OWNER_APPROVED != 1 )); then
    die_arg "Refusing to run: both --run-on-tower and --owner-approved are required (or use --dry-run)"
fi

if [[ "$(uname -s)" != "Linux" ]]; then
    die_arg "Refusing to run: Linux is required (got $(uname -s))"
fi
if (( "$(id -u)" != 0 )); then
    die_arg "Refusing to run: must be root"
fi

# Require all external commands before acquiring lock or changing state.
for cmd in modinfo insmod rmmod flock setpci dmesg timeout sha256sum python3 sync fuser wc tail grep pgrep date; do
    command -v "$cmd" >/dev/null 2>&1 || die_arg "Missing required command: $cmd"
done

# Acquire /tmp/m40.lock safely (reject symlinks; open read-only because
# fs.protected_regular blocks root from O_WRONLY|O_CREAT on another user's file in /tmp).
if [[ -L "$LOCK_FILE" ]]; then
    die_arg "Refusing to use symlinked lock file: $LOCK_FILE"
fi
if [[ ! -e "$LOCK_FILE" ]]; then
    die_arg "Lock file does not exist: $LOCK_FILE"
fi
exec 9<"$LOCK_FILE" || die_arg "Cannot open lock file: $LOCK_FILE"
if ! flock -w 60 9; then
    die_arg "Could not acquire $LOCK_FILE within 60s (another M40 test may be running)"
fi
LOCK_HELD=1

# Open log file only after root + lock checks succeed.
if [[ -L "$LOG_FILE" ]]; then
    die_arg "Refusing to write to symlinked log file: $LOG_FILE"
fi
exec 8>>"$LOG_FILE" || die_arg "Cannot open log file: $LOG_FILE"
LOG_OPEN=1

say() {
    local ts
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if (( LOG_OPEN )); then
        printf '%s %s\n' "$ts" "$*" >&8
        sync "$LOG_FILE"
    fi
    printf '%s %s\n' "$ts" "$*"
}

stop_dmesg() {
    if [[ -n "$DMESG_PID" ]]; then
        kill "$DMESG_PID" 2>/dev/null || true
        wait "$DMESG_PID" 2>/dev/null || true
        DMESG_PID=""
    fi
}

cleanup() {
    local rc=$?
    trap '' INT TERM HUP
    stop_dmesg
    if (( CYCLE_STARTED )) && [[ -d /sys/module/nvidia_rs ]]; then
        say "NOTE: nvidia_rs is still loaded at exit (rc=$rc). Not auto-unloading after anomaly/signal; inspect logs before unloading or rebooting VM."
    fi
    if (( LOCK_HELD )); then
        exec 9>&-
        LOCK_HELD=0
    fi
    if (( LOG_OPEN )); then
        exec 8>&-
        LOG_OPEN=0
    fi
}
trap cleanup EXIT
trap 'say "STOP: interrupted by signal"; exit 130' INT TERM HUP

pci_vendor() {
    local v
    if [[ ! -e "/sys/bus/pci/devices/$BDF" ]]; then
        printf 'MISSING'
        return 1
    fi
    if ! v="$(setpci -s "$BDF" 0.w 2>/dev/null)" || [[ -z "$v" ]]; then
        printf 'SETPCI_ERROR'
        return 1
    fi
    printf '%s' "$v" | tr 'A-Z' 'a-z'
    return 0
}

check_pci_present() {
    local context="$1"
    local v
    if ! v="$(pci_vendor)" || [[ "$v" != "10de" ]]; then
        say "FAIL phase=$context reason=pci_device_bad bdf=$BDF vendor=$v"
        say "ALERT: Card may have left the bus. VM restart (and possibly host reset) may be required."
        return 2
    fi
    return 0
}

check_dmesg_since() {
    local start_line="$1"
    local phase="$2"
    local hits
    if [[ ! -f "$DMESG_LOG" ]]; then
        return 0
    fi
    hits="$(tail -n +"$((start_line + 1))" "$DMESG_LOG" | grep -E -i -- "$DMESG_FAIL_REGEX" || true)"
    if [[ -n "$hits" ]]; then
        say "FAIL phase=$phase reason=dmesg_error_match"
        printf '%s\n' "$hits" | while IFS= read -r line; do
            say "  DMESG_HIT: $line"
        done
        return 1
    fi
    return 0
}

dmesg_line_count() {
    if [[ -f "$DMESG_LOG" ]]; then
        wc -l < "$DMESG_LOG" | tr -d ' '
    else
        printf '0'
    fi
}

open_close_devnode() {
    timeout --kill-after=10 60 python3 -I - "$DEVNODE" >&8 2>&8 9>&- <<'PY'
import os, sys
path = sys.argv[1]
fd = os.open(path, os.O_RDWR)
print(f"open ok: {path}")
os.close(fd)
print(f"close ok: {path}")
PY
}

# --- Preflight (read-only checks; refuse if production/stock is active) ---
[[ -f "$KO" ]] || { say "STOP: module not found: $KO"; exit 2; }
VERMAGIC="$(modinfo -F vermagic "$KO" 2>/dev/null | cut -d' ' -f1)"
KERNEL_REL="$(uname -r)"
[[ "$VERMAGIC" == "$KERNEL_REL" ]] || { say "STOP: vermagic mismatch ($VERMAGIC != $KERNEL_REL)"; exit 2; }
[[ -s "$FW" ]] || { say "STOP: firmware missing or empty: $FW"; exit 2; }

for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia nvidia_rs; do
    if [[ -d "/sys/module/$m" ]]; then
        say "STOP: module $m is currently loaded; refusing to proceed (stop stock driver / unload nvidia_rs yourself first)"
        exit 2
    fi
done

if pgrep -x llama-server >/dev/null 2>&1; then
    say "STOP: llama-server is running; refusing to run repeat test"
    exit 2
fi
if pgrep -f 'qwen_swap\.py' >/dev/null 2>&1; then
    say "STOP: qwen_swap.py is running; refusing to run repeat test"
    exit 2
fi
busy_nodes=()
for p in /dev/nvidia* /dev/nvidia-rs* /dev/nvidia-caps/* /dev/dri/*; do
    [[ -e "$p" ]] && busy_nodes+=("$p")
done
if (( ${#busy_nodes[@]} > 0 )); then
    for pid in $(fuser "${busy_nodes[@]}" 2>/dev/null || true); do
        comm="$(ps -o comm= -p "$pid" 2>/dev/null || true)"
        case "$comm" in
            systemd-logind) ;;
            *) say "STOP: $comm ($pid) is holding a GPU device node"; exit 2 ;;
        esac
    done
fi
check_pci_present "preflight" || exit 2

KO_SHA="$(sha256sum "$KO" | cut -d' ' -f1)"
FW_SHA="$(sha256sum "$FW" | cut -d' ' -f1)"
DMESG_LOG="${LOG_FILE}.dmesg"
if [[ -L "$DMESG_LOG" ]]; then
    say "STOP: refusing symlinked dmesg log: $DMESG_LOG"
    exit 2
fi

say "=== m40_repeat_test start ==="
say "ko=$KO sha256=$KO_SHA kernel=$KERNEL_REL"
say "fw=$FW sha256=$FW_SHA"
say "bdf=$BDF devnode=$DEVNODE cycles=$CYCLES delay_s=$DELAY_S"
say "insmod_params=${INSMOD_PARAMS[*]}"
say "check_cmd=${CHECK_CMD:-<open/close devnode only>}"
say "dmesg_log=$DMESG_LOG"
say "NOTE: timeout cannot interrupt kernel D-state waits (e.g. wait_for_completion)."

# Start dmesg capture directly (no subshell pipeline) so stop_dmesg kills it cleanly.
if command -v stdbuf >/dev/null 2>&1; then
    stdbuf -oL dmesg -W >>"$DMESG_LOG" 2>&1 8>&- 9>&- &
else
    dmesg -W >>"$DMESG_LOG" 2>&1 8>&- 9>&- &
fi
DMESG_PID=$!
sleep 0.2
if ! kill -0 "$DMESG_PID" 2>/dev/null; then
    say "STOP: dmesg -W exited immediately (check util-linux support and $DMESG_LOG)"
    DMESG_PID=""
    exit 2
fi

# --- Main cycle loop ---
for (( i = 1; i <= CYCLES; i++ )); do
    CYCLE_STARTED=1
    DMESG_MARK="$(dmesg_line_count)"
    say "--- cycle $i/$CYCLES: start (insmod)"

    timeout --kill-after=10 120 insmod "$KO" "${INSMOD_PARAMS[@]}" >&8 2>&8
    rc=$?
    if (( rc != 0 )); then
        say "FAIL cycle=$i phase=insmod rc=$rc"
        check_dmesg_since "$DMESG_MARK" "cycle${i}_insmod" || true
        check_pci_present "cycle${i}_insmod" || exit 2
        exit 1
    fi

    # Wait for device node.
    node_ok=0
    for (( w = 0; w < WAIT_DEV_S * 2; w++ )); do
        if [[ -e "$DEVNODE" ]]; then
            node_ok=1
            break
        fi
        sleep 0.5
    done
    if (( node_ok != 1 )); then
        say "FAIL cycle=$i phase=wait_devnode node=$DEVNODE timeout_s=$WAIT_DEV_S"
        check_dmesg_since "$DMESG_MARK" "cycle${i}_wait_devnode" || true
        check_pci_present "cycle${i}_wait_devnode" || exit 2
        exit 1
    fi

    check_pci_present "cycle${i}_post_insmod" || exit 2

    # Basic open/close check.
    say "cycle $i/$CYCLES: check (open/close $DEVNODE)"
    open_close_devnode
    rc=$?
    if (( rc != 0 )); then
        say "FAIL cycle=$i phase=open_close rc=$rc"
        check_dmesg_since "$DMESG_MARK" "cycle${i}_open_close" || true
        check_pci_present "cycle${i}_open_close" || exit 2
        exit 1
    fi

    # Optional external check command (e.g. CUDA test once supported).
    if [[ -n "$CHECK_CMD" ]]; then
        say "cycle $i/$CYCLES: check_cmd ($CHECK_CMD)"
        M40_BDF="$BDF" M40_DEVNODE="$DEVNODE" \
            timeout --kill-after=10 "$CHECK_TIMEOUT" bash -c "$CHECK_CMD" >&8 2>&8 8>&- 9>&-
        rc=$?
        if (( rc != 0 )); then
            say "FAIL cycle=$i phase=check_cmd rc=$rc"
            check_dmesg_since "$DMESG_MARK" "cycle${i}_check_cmd" || true
            check_pci_present "cycle${i}_check_cmd" || exit 2
            exit 1
        fi
    fi

    sleep 0.2
    check_dmesg_since "$DMESG_MARK" "cycle${i}_check" || exit 1
    check_pci_present "cycle${i}_pre_unload" || exit 2

    # Verify nothing still holds the devnode before unbind/rmmod.
    if fuser "$DEVNODE" >/dev/null 2>&1; then
        say "FAIL cycle=$i phase=pre_unload reason=devnode_in_use node=$DEVNODE"
        exit 1
    fi

    # Unload: unbind target BDF (check rc!), then rmmod (check rc!).
    UNLOAD_MARK="$(dmesg_line_count)"
    say "cycle $i/$CYCLES: unload (unbind $BDF + rmmod)"
    if [[ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ]]; then
        printf '%s\n' "$BDF" | timeout --kill-after=10 60 tee "/sys/bus/pci/drivers/nvidia_rs/unbind" >/dev/null 2>&8
        rc=${PIPESTATUS[1]}
        if (( rc != 0 )); then
            say "FAIL cycle=$i phase=unbind rc=$rc"
            check_dmesg_since "$UNLOAD_MARK" "cycle${i}_unbind" || true
            check_pci_present "cycle${i}_unbind" || exit 2
            exit 1
        fi
        if [[ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ]]; then
            say "FAIL cycle=$i phase=unbind reason=sysfs_still_bound"
            exit 1
        fi
    else
        say "WARN cycle=$i phase=unbind note=not_bound_to_nvidia_rs"
    fi

    timeout --kill-after=10 60 rmmod nvidia_rs >&8 2>&8
    rc=$?
    if (( rc != 0 )); then
        say "FAIL cycle=$i phase=rmmod rc=$rc"
        check_dmesg_since "$UNLOAD_MARK" "cycle${i}_rmmod" || true
        check_pci_present "cycle${i}_rmmod" || exit 2
        exit 1
    fi
    if [[ -d /sys/module/nvidia_rs ]]; then
        say "FAIL cycle=$i phase=rmmod reason=module_still_loaded"
        exit 1
    fi

    sleep 0.2
    check_pci_present "cycle${i}_post_unload" || exit 2
    check_dmesg_since "$UNLOAD_MARK" "cycle${i}_post_unload" || exit 1

    CYCLE_STARTED=0
    say "PASS cycle $i/$CYCLES"

    if (( i < CYCLES && DELAY_S > 0 )); then
        sleep "$DELAY_S"
    fi
done

say "=== RESULT: PASS ($CYCLES/$CYCLES cycles) ==="
exit 0
