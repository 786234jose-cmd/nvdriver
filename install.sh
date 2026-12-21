#!/bin/bash
# Build, sign (when Secure Boot needs it), install and reload nvdriver
# (standalone nvidia_rs.ko + nvidia_rs_modeset.ko + nvidia_rs_drm.ko, plus
# optional UVM/modeset bridge modules).
#
# Order matters: build first, so a build failure leaves the running driver
# untouched; unload only once there is something to install; never report
# success while the old modules are still loaded.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

RUNNING_KREL=$(uname -r)
KREL=${KREL:-$RUNNING_KREL}
if [[ "$KREL" != "$RUNNING_KREL" ]]; then
  printf 'KREL=%s does not match running kernel %s. Use make modules_install with KERNEL_UNAME and INSTALL_MOD_PATH to stage for another kernel.\n' "$KREL" "$RUNNING_KREL" >&2
  exit 2
fi
SIGN_FILE=/lib/modules/$KREL/build/scripts/sign-file
MOK_PRIV=${MOK_PRIV:-/var/lib/shim-signed/mok/MOK.priv}
MOK_DER=${MOK_DER:-/var/lib/shim-signed/mok/MOK.der}
INSTALL_DIR=/lib/modules/$KREL/updates/nvdriver
STANDALONE_DESKTOP=${STANDALONE_DESKTOP:-1}
# On hosts where every NVIDIA GPU is a headless 3D controller (PCI class 0x030200,
# e.g. Tesla V100 SXM2/PCIe) with no VGA/display controller (0x030000), default
# LOAD_DESKTOP_KMS=0 unless explicitly overridden so Wayland compositors running
# on an iGPU do not bind libEGL_nvidia to a headless compute card (#994).
if [ -z "${LOAD_DESKTOP_KMS+x}" ]; then
  LOAD_DESKTOP_KMS="$STANDALONE_DESKTOP"
  if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
    nv_gpu_count=0
    nv_vga_count=0
    for d in /sys/bus/pci/devices/*; do
      [ -r "$d/vendor" ] && [ -r "$d/class" ] || continue
      if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ]; then
        cls="$(cat "$d/class" 2>/dev/null)"
        case "$cls" in
          0x0300*) nv_gpu_count=$((nv_gpu_count + 1)); nv_vga_count=$((nv_vga_count + 1)) ;;
          0x0302*) nv_gpu_count=$((nv_gpu_count + 1)) ;;
        esac
      fi
    done
    if [ "$nv_gpu_count" -gt 0 ] && [ "$nv_vga_count" -eq 0 ]; then
      LOAD_DESKTOP_KMS=0
      echo "note: detected $nv_gpu_count headless NVIDIA 3D controller(s) and no NVIDIA display controller; defaulting LOAD_DESKTOP_KMS=0 (pass LOAD_DESKTOP_KMS=1 to override)"
    fi
  fi
fi
BUILD_BRIDGES=${BUILD_BRIDGES:-1}
BIND_DEV_NODES=${BIND_DEV_NODES:-1}
# Reads `/etc/default/nvdriver-tune` using the same grammar as `nvdriver-tune` CLI and systemd
# `EnvironmentFile`: whole-line `#`/`;` comments only, optional matching quotes, last assignment wins.
# Returns 0 if the saved policy explicitly disables auto-tuning, 1 otherwise.
saved_auto_tune_disabled() {
  local file=/etc/default/nvdriver-tune
  [ -f "$file" ] || return 1
  local line key val disabled=1
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line#"${line%%[![:space:]]*}"}
    line=${line%"${line##*[![:space:]]}"}
    case "$line" in
      ''|'#'*|';'*) continue ;;
    esac
    case "$line" in
      *=*)
        key=${line%%=*}
        val=${line#*=}
        key=${key%"${key##*[![:space:]]}"}
        val=${val#"${val%%[![:space:]]*}"}
        if [ "$key" = "NVDRIVER_AUTO_TUNE" ]; then
          case "$val" in
            \"*\") val=${val#\"}; val=${val%\"} ;;
            \'*\') val=${val#\'}; val=${val%\'} ;;
          esac
          case "$val" in
            0|false|FALSE|no|NO) disabled=0 ;;
            *) disabled=1 ;;
          esac
        fi
        ;;
    esac
  done < "$file"
  return "$disabled"
}

_trim_ws() {
  local s=$1
  s=${s#"${s%%[![:space:]]*}"}
  s=${s%"${s##*[![:space:]]}"}
  printf '%s' "$s"
}

CONFIGURE_MODPROBE=${CONFIGURE_MODPROBE:-1}
CONFIGURE_UDEV=${CONFIGURE_UDEV:-1}
AUTO_TUNE_EXPLICIT=0
_auto_tune_env=$(_trim_ws "${AUTO_TUNE:-}")
_nvdriver_auto_tune_env=$(_trim_ws "${NVDRIVER_AUTO_TUNE:-}")
if [ -n "$_auto_tune_env" ]; then
  AUTO_TUNE_EXPLICIT=1
  AUTO_TUNE=$_auto_tune_env
elif [ -n "$_nvdriver_auto_tune_env" ]; then
  AUTO_TUNE_EXPLICIT=1
  case "$_nvdriver_auto_tune_env" in
    \"*\") _nvdriver_auto_tune_env=${_nvdriver_auto_tune_env#\"}; _nvdriver_auto_tune_env=${_nvdriver_auto_tune_env%\"} ;;
    \'*\') _nvdriver_auto_tune_env=${_nvdriver_auto_tune_env#\'}; _nvdriver_auto_tune_env=${_nvdriver_auto_tune_env%\'} ;;
  esac
  case "$_nvdriver_auto_tune_env" in
    0|false|FALSE|no|NO) AUTO_TUNE=0 ;;
    *) AUTO_TUNE=1 ;;
  esac
elif saved_auto_tune_disabled; then
  # Preserve an existing operator opt-out across plain reinstalls unless overridden explicitly.
  AUTO_TUNE=0
else
  AUTO_TUNE=1
fi
# Autoloading at boot and the stock blacklist come as one package, and it is opt-in.
# AUTOLOAD=0 (default) writes module options only: the stock driver keeps loading at
# boot, so a reboot after a failed bring-up comes back with a working desktop instead
# of nvidia_rs_drm with fbdev=0 (no console, no framebuffer) while the blacklist keeps
# stock out and there is no way to see why. AUTOLOAD=1 is for a machine that runs
# nvidia_rs as its only display driver: blacklist stock, point char-major-195-* at
# nvidia_rs, and autoload the modules from modules-load.d.
AUTOLOAD=${AUTOLOAD:-0}
# Keep stock NVIDIA modules loaded by default when the user opted into side-by-side mode
# (BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0) so another GPU retains its stock driver.
if [ -z "${UNLOAD_STOCK+x}" ]; then
  if [ "$BIND_DEV_NODES" = "0" ] && [ "$CONFIGURE_MODPROBE" = "0" ]; then
    UNLOAD_STOCK=0
  else
    UNLOAD_STOCK=1
  fi
fi
EXTRACT_FIRMWARE=${EXTRACT_FIRMWARE:-1}
MODPROBE_ARGS=${MODPROBE_ARGS:-"runtime_engines=1 pci_target=*"}
# Only standalone installs reserve the stock UVM sysfs name. A supplied
# uvm_sysfs_compat option in MODPROBE_ARGS can override the default.
if [ "$CONFIGURE_MODPROBE" = "1" ] && [ "$BIND_DEV_NODES" = "1" ] && [ "$UNLOAD_STOCK" = "1" ]; then
  MODPROBE_ARGS="uvm_sysfs_compat=1 $MODPROBE_ARGS"
fi
INSTALL_VOLTA_FOREVER=${INSTALL_VOLTA_FOREVER:-auto}
SKIP_VOLTA_FOREVER=${SKIP_VOLTA_FOREVER:-0}
VOLTA_FOREVER_VERSION=${VOLTA_FOREVER_VERSION:-0.1.6}
VOLTA_FOREVER_DEFAULT_VERSION=0.1.6
VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256=c71507aada55892087bce2df05621533ba9edf60cd805ac12bc0e6f55c5b52e1

sb_enabled() { mokutil --sb-state 2>/dev/null | grep -q 'SecureBoot enabled'; }
# mokutil exits non-zero when the key IS enrolled; under pipefail a plain pipeline would read as "not enrolled"
mok_enrolled() { local out; out=$(mokutil --test-key "$MOK_DER" 2>/dev/null || true); grep -q 'is already enrolled' <<<"$out"; }

has_volta_gpu() {
  local dev vendor id
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "$vendor" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x1d81|0x1db1|0x1db2|0x1db3|0x1db4|0x1db5|0x1db6|0x1db7|0x1db8|0x1dba|0x1df0|0x1df2|0x1df5|0x1df6)
        return 0
        ;;
    esac
  done
  return 1
}

install_volta_forever() {
  if [ "$SKIP_VOLTA_FOREVER" = "1" ] || [ "$INSTALL_VOLTA_FOREVER" = "0" ]; then
    return 0
  fi
  if [ "$INSTALL_VOLTA_FOREVER" = "auto" ]; then
    if ! has_volta_gpu; then
      return 0
    fi
  elif [ "$INSTALL_VOLTA_FOREVER" != "1" ]; then
    echo "WARN: unknown INSTALL_VOLTA_FOREVER=$INSTALL_VOLTA_FOREVER (expected auto, 1, or 0); skipping volta-forever." >&2
    return 0
  fi

  local vf_prefix vf_bin vf_url vf_script expected_sha got_sha
  if [ "$(id -u)" = "0" ]; then
    vf_prefix=${VF_PREFIX:-/opt/volta-forever}
    vf_bin=${VF_BIN:-/usr/local/bin}
  else
    vf_prefix=${VF_PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/volta-forever}
    vf_bin=${VF_BIN:-$HOME/.local/bin}
  fi

  if [ -x "$vf_bin/vf" ] && [ -f "$vf_prefix/volta-forever-$VOLTA_FOREVER_VERSION-linux-x86_64/VERSION" ]; then
    echo "== volta-forever =="
    echo "volta-forever v$VOLTA_FOREVER_VERSION already installed at $vf_bin/vf (set SKIP_VOLTA_FOREVER=1 to skip)."
    return 0
  fi

  echo "== volta-forever (CUDA 13 compatibility for Volta / V100) =="
  echo "Volta GPU detected; installing pinned volta-forever v$VOLTA_FOREVER_VERSION (set SKIP_VOLTA_FOREVER=1 to opt out)."
  vf_url="https://raw.githubusercontent.com/nbald/volta-forever/v${VOLTA_FOREVER_VERSION}/install.sh"
  vf_script=$(mktemp "${TMPDIR:-/tmp}/nvdriver-vf-install.XXXXXX")

  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 -o "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -q --https-only -O "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  else
    rm -f "$vf_script"
    echo "WARN: neither curl nor wget found; skipping volta-forever install." >&2
    return 0
  fi

  expected_sha=${VOLTA_FOREVER_INSTALLER_SHA256:-}
  if [ -z "$expected_sha" ] && [ "$VOLTA_FOREVER_VERSION" = "$VOLTA_FOREVER_DEFAULT_VERSION" ]; then
    expected_sha=$VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256
  fi
  if [ -n "$expected_sha" ]; then
    got_sha=$(sha256sum "$vf_script" | awk '{print $1}')
    if [ "$got_sha" != "$expected_sha" ]; then
      rm -f "$vf_script"
      echo "WARN: volta-forever installer SHA-256 mismatch (got $got_sha, expected $expected_sha); refusing to run it." >&2
      return 0
    fi
  fi

  if ! VF_VERSION="$VOLTA_FOREVER_VERSION" sh "$vf_script"; then
    echo "WARN: volta-forever install did not complete; nvdriver itself is installed and verified." >&2
  fi
  rm -f "$vf_script"
}

echo "== build =="
make modules
KO_FILES=(kernel-open/nvidia_rs.ko)
HAS_MODESET_KO=0
HAS_DRM_KO=0
for opt_ko in kernel-open/nvidia_rs_modeset.ko kernel-open/nvidia_rs_drm.ko kernel-open/nvidia_rs_peermem.ko; do
  if [ -f "$opt_ko" ]; then
    KO_FILES+=("$opt_ko")
  fi
done
if [ -f kernel-open/nvidia_rs_modeset.ko ]; then HAS_MODESET_KO=1; fi
if [ -f kernel-open/nvidia_rs_drm.ko ]; then HAS_DRM_KO=1; fi
if [ "$BUILD_BRIDGES" = "1" ]; then
  make uvm-bridge
  make modeset-bridge
  KO_FILES+=(
    kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko
    kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko
  )
fi
HAS_NVDRIVER_TUNE_BIN=0
if [ "$AUTO_TUNE" = "1" ] && [ -f src/tools/nvdriver-tune/Cargo.toml ] && command -v cargo >/dev/null 2>&1; then
  echo "== build nvdriver-tune =="
  cargo build --release --manifest-path src/tools/nvdriver-tune/Cargo.toml
  if [ -x target/release/nvdriver-tune ]; then
    HAS_NVDRIVER_TUNE_BIN=1
  fi
fi

if sb_enabled; then
  echo "== Secure Boot is enabled: signing =="
  if [ ! -r "$MOK_PRIV" ] && ! sudo test -r "$MOK_PRIV"; then
    echo "ABORT: Secure Boot is on and no MOK private key at $MOK_PRIV." >&2
    echo "       Unsigned modules will not load; the box would come up GPU-less." >&2
    echo "       Create one (e.g. 'sudo update-secureboot-policy --new-key') or set MOK_PRIV/MOK_DER." >&2
    exit 1
  fi
  if ! mok_enrolled; then
    echo "ABORT: $MOK_DER is not enrolled in the firmware; signed modules would still be rejected." >&2
    echo "       Run: sudo mokutil --import $MOK_DER ; reboot ; 'Enroll MOK' in MokManager. Then rerun." >&2
    exit 1
  fi
  for ko in "${KO_FILES[@]}"; do
    sudo "$SIGN_FILE" sha256 "$MOK_PRIV" "$MOK_DER" "$ko"
    modinfo -F signer "$ko" | grep -q . || { echo "ABORT: signing $ko failed" >&2; exit 1; }
  done
fi

if [ "$EXTRACT_FIRMWARE" = "1" ] && [ -f tools/stage_ad102_firmware.sh ]; then
  source tools/stage_ad102_firmware.sh
  stage_ad102_firmware /sys/bus/pci/devices /usr/src /lib/firmware "$MODPROBE_ARGS"
fi

# Two installs that select opposite AUTOLOAD modes must not interleave their
# policy writes: trial mode removes /etc/modules-load.d/nvdriver.conf, so a
# concurrent opt-in install could leave the stock blacklist in place with
# nothing to autoload at boot. The lock is taken before the unload phase, not
# around the configuration writes: refusing a stale lock after the display
# driver was already stopped and the module files replaced would leave the
# machine without the driver it booted with. It is released before the reload,
# so the wait never covers the current-boot driver state.
POLICY_LOCK=${NVDRIVER_POLICY_LOCK:-/run/lock/nvdriver-policy.lock}
POLICY_LOCK_HELD=0
STAGED_GM20X_SNAPSHOT=""
PUBLISHED_GM20X_PRE_UNLOAD=0
STAGED_KOS=()
release_policy_lock() {
  if [ "$POLICY_LOCK_HELD" = "1" ]; then
    POLICY_LOCK_HELD=0
    sudo rm -rf -- "$POLICY_LOCK" 2>/dev/null || true
  fi
}
cleanup_install_state() {
  if [ -n "$STAGED_GM20X_SNAPSHOT" ]; then
    sudo rm -f -- "$STAGED_GM20X_SNAPSHOT" 2>/dev/null || true
    STAGED_GM20X_SNAPSHOT=""
  fi
  if [ "${#STAGED_KOS[@]}" -gt 0 ]; then
    local entry
    for entry in "${STAGED_KOS[@]}"; do
      sudo rm -f -- "${entry%%:*}" 2>/dev/null || true
    done
    STAGED_KOS=()
  fi
  release_policy_lock
}
trap cleanup_install_state EXIT
acquire_policy_lock() {
  local tries=${NVDRIVER_POLICY_LOCK_TRIES:-60}
  # /run/lock is not guaranteed to exist (minimal images, hosts without systemd), and a
  # missing parent would turn every acquire into a full wait that ends in the ERROR path.
  # Use mkdir -p so existing parent directory permissions (e.g. /run/lock) are preserved.
  sudo mkdir -p -- "$(dirname -- "$POLICY_LOCK")" 2>/dev/null || true
  while ! sudo mkdir -- "$POLICY_LOCK" 2>/dev/null; do
    tries=$((tries - 1))
    if [ "$tries" -le 0 ]; then
      echo "ERROR: cannot create $POLICY_LOCK; another install may hold it - remove the directory once no install is running." >&2
      exit 3
    fi
    sleep 1
  done
  POLICY_LOCK_HELD=1
}
# Fail closed when kernel config cannot be read: only count .zst/.xz firmware when the
# running kernel config explicitly confirms CONFIG_FW_LOADER_COMPRESS_ZSTD / _XZ.
# Upstream Linux firmware_loader does not support .gz compression.
GM20X_FW_ZST=0
GM20X_FW_XZ=0
gm20x_detect_fw_compress() {
  local kcfg="" kcfg_file="${NVDRIVER_KCONFIG:-/boot/config-$KREL}"
  if [ -r "$kcfg_file" ]; then
    kcfg=$(<"$kcfg_file")
  elif [ -z "${NVDRIVER_KCONFIG:-}" ] && [ "$KREL" = "$(uname -r)" ] && [ -r /proc/config.gz ] && command -v gzip >/dev/null 2>&1; then
    kcfg=$(gzip -dc /proc/config.gz 2>/dev/null || true)
  fi
  if [ -n "$kcfg" ]; then
    if [[ "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS_ZSTD=y"* ]]; then
      GM20X_FW_ZST=1
    fi
    if [[ "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS_XZ=y"* || ( "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS=y"* && "$kcfg" != *"CONFIG_FW_LOADER_COMPRESS_XZ"* ) ]]; then
      GM20X_FW_XZ=1
    fi
  fi
  return 0
}

# Print the Linux request_firmware() search directories in exact precedence order.
gm20x_fw_search_dirs() {
  local fw_override=""
  if [ -r /sys/module/firmware_class/parameters/path ]; then
    fw_override=$(tr -d '\r\n' </sys/module/firmware_class/parameters/path 2>/dev/null || true)
  fi
  [ -n "$fw_override" ] && printf '%s\n' "$fw_override"
  printf '%s\n' "/lib/firmware/updates/$KREL" "/lib/firmware/updates" "/lib/firmware/$KREL" "/lib/firmware"
}

# Resolve the exact candidate Linux _request_firmware() will load for $rel:
# search ALL directories for plain "" first, then ALL directories for ".zst" (if enabled),
# then ALL directories for ".xz" (if enabled).
gm20x_find_effective_installed_fw() {
  local rel="$1" suf dir cand dirs_out pass_nonregular
  local -a dirs=() suffixes=("")
  dirs_out=$(gm20x_fw_search_dirs)
  mapfile -t dirs <<<"$dirs_out"
  [ "$GM20X_FW_ZST" = "1" ] && suffixes+=(".zst")
  [ "$GM20X_FW_XZ" = "1" ] && suffixes+=(".xz")
  for suf in "${suffixes[@]}"; do
    pass_nonregular=""
    for dir in "${dirs[@]}"; do
      [ -n "$dir" ] || continue
      cand="$dir/$rel$suf"
      pass_nonregular=""
      if [ -f "$cand" ]; then
        printf '%s\n' "$cand"
        return 0
      elif [ -e "$cand" ]; then
        pass_nonregular="$cand"
      fi
    done
    # Linux fw_get_filesystem_firmware() overwrites rc on every directory attempt;
    # only a terminal non-regular final attempt (-EINVAL) blocks compressed fallback.
    if [ -n "$pass_nonregular" ]; then
      return 1
    fi
  done
  return 1
}

# Inspect a GM20x firmware pack (plain or kernel-supported .zst/.xz) and classify it into:
#   full       = valid GM200 cold-boot pack (legacy ACR + GM200 netlist/PMU LS/ACR load)
#   legacy     = valid GM204/GM206 ACR pack only (missing GM200 cold-boot records)
#   invalid    = missing, corrupt, unsupported kernel compression header, or SHA-256 mismatch
#   unreadable = present on disk but unreadable (or .zst without zstd decompressor)
gm20x_pack_tier() {
  local path="$1" py_script
  [ -f "$path" ] || { printf 'invalid\n'; return 0; }
  py_script='
import hashlib, lzma, struct, subprocess, sys, zlib
path, mode = sys.argv[1], sys.argv[2]
try:
    raw = open(path, "rb").read() if mode == "file" else sys.stdin.buffer.read()
except OSError:
    print("unreadable")
    sys.exit(0)
if path.endswith(".xz"):
    # Linux CONFIG_FW_LOADER_COMPRESS_XZ (lib/xz) supports only CHECK_NONE (0) and CHECK_CRC32 (1).
    if len(raw) < 12 or raw[:6] != b"\xfd7zXZ\x00" or raw[6] != 0 or (raw[7] & 0x0f) not in (0, 1):
        print("invalid")
        sys.exit(0)
    try:
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
        data = dec.decompress(raw)
        if not dec.eof or dec.unused_data:
            print("invalid")
            sys.exit(0)
    except Exception:
        print("invalid")
        sys.exit(0)
elif path.endswith(".zst"):
    # Linux fw_decompress_zstd() rejects frames without a declared frame content size.
    if len(raw) < 5 or raw[:4] != b"\x28\xb5\x2f\xfd":
        print("invalid")
        sys.exit(0)
    fhd = raw[4]
    fcs_flag = (fhd >> 6) & 3
    single_seg = (fhd >> 5) & 1
    if fcs_flag == 0 and single_seg == 0:
        print("invalid")
        sys.exit(0)
    dict_id_flag = fhd & 3
    dict_id_sz = (0, 1, 2, 4)[dict_id_flag]
    fcs_off = 5 + (0 if single_seg else 1) + dict_id_sz
    fcs_sz = 1 if fcs_flag == 0 else (2, 4, 8)[fcs_flag - 1]
    if len(raw) < fcs_off + fcs_sz:
        print("invalid")
        sys.exit(0)
    if fcs_sz == 1:
        declared_fcs = raw[fcs_off]
    elif fcs_sz == 2:
        declared_fcs = struct.unpack_from("<H", raw, fcs_off)[0] + 256
    elif fcs_sz == 4:
        declared_fcs = struct.unpack_from("<I", raw, fcs_off)[0]
    else:
        declared_fcs = struct.unpack_from("<Q", raw, fcs_off)[0]
    try:
        from compression import zstd as _py_zstd
        try:
            data = _py_zstd.decompress(raw)
        except Exception:
            print("invalid")
            sys.exit(0)
    except ImportError:
        try:
            res = subprocess.run(["zstd", "-dc"], input=raw, capture_output=True)
        except FileNotFoundError:
            print("unreadable")
            sys.exit(0)
        if res.returncode != 0:
            print("invalid")
            sys.exit(0)
        data = res.stdout
    if len(data) != declared_fcs:
        print("invalid")
        sys.exit(0)
else:
    data = raw
if len(data) < 48 or not data.startswith(b"NVRSFW01"):
    print("invalid")
    sys.exit(0)
version, count = struct.unpack_from("<II", data, 8)
table_end = 48 + count * 64
if version != 1 or count == 0 or count > 4096 or table_end > len(data):
    print("invalid")
    sys.exit(0)
descs = set()
nonempty_descs = set()
first_tagged = {}
first_tagged_stored = {}
first_tagged_decoded_bytes = {}
first_tagged_stored_bytes = {}
acr_hdr_keys = {(0x1140bb8, 0x18), (0x11432b8, 0x18)}
for i in range(count):
    off = 48 + i * 64
    desc, bundle, tag, decoded, stored, flags, rec_off = struct.unpack_from("<IIIIIII", data, off)
    if rec_off < table_end or rec_off + stored > len(data):
        print("invalid")
        sys.exit(0)
    payload = data[rec_off : rec_off + stored]
    if (flags & 1) == 0:
        if decoded != stored:
            print("invalid")
            sys.exit(0)
        decoded_bytes = payload
    else:
        try:
            decoded_bytes = zlib.decompress(payload, -15)
        except zlib.error:
            print("invalid")
            sys.exit(0)
        if len(decoded_bytes) != decoded:
            print("invalid")
            sys.exit(0)
    if desc in descs:
        print("invalid")
        sys.exit(0)
    expected_sha = data[off + 32 : off + 64]
    if hashlib.sha256(payload).digest() != expected_sha:
        print("invalid")
        sys.exit(0)
    descs.add(desc)
    nonempty = decoded > 0 and stored > 0
    if nonempty:
        nonempty_descs.add(desc)
    # Match driver first-match selection by bundle/tag: a leading empty or undersized record
    # must not be masked by a later record with a different descriptor ID. Track stored
    # lengths separately for raw unload metadata that the driver reads without decompression.
    if (bundle, tag) not in first_tagged:
        first_tagged[(bundle, tag)] = decoded if nonempty else 0
        first_tagged_stored[(bundle, tag)] = stored if nonempty else 0
        if (bundle, tag) in acr_hdr_keys:
            first_tagged_decoded_bytes[(bundle, tag)] = decoded_bytes if nonempty else b""
        if (bundle, tag) == (0x1140b70, 0x3b):
            first_tagged_stored_bytes[(bundle, tag)] = payload if nonempty else b""
nonempty_tagged = {k for k, sz in first_tagged.items() if sz > 0}
legacy_acr_tagged = {
    (0x1140bb8, 0x23), (0x1140bb8, 0x18), (0x1140b70, 0x3b),
    (0x11432b8, 0x23), (0x11432b8, 0x18),
}
def valid_acr_sections(hdr_bytes, img_len):
    if not (36 <= len(hdr_bytes) <= 64) or img_len <= 0:
        return None
    os_code_off, os_code_sz, os_data_off, os_data_sz = struct.unpack_from("<4I", hdr_bytes, 0)
    app_code_off, app_code_sz = struct.unpack_from("<2I", hdr_bytes, 20)
    secs = ((os_code_off, os_code_sz), (app_code_off, app_code_sz), (os_data_off, os_data_sz))
    for sec_off, sec_sz in secs:
        if (sec_off & 3) != 0 or (sec_sz & 3) != 0 or sec_off + sec_sz > img_len:
            return None
    return secs
unload_img_len = first_tagged.get((0x1140bb8, 0x23), 0)
load_img_len = first_tagged.get((0x11432b8, 0x23), 0)
unload_secs = valid_acr_sections(first_tagged_decoded_bytes.get((0x1140bb8, 0x18), b""), unload_img_len)
load_secs = valid_acr_sections(first_tagged_decoded_bytes.get((0x11432b8, 0x18), b""), load_img_len)
acr_hdrs_ok = (unload_secs is not None) and (load_secs is not None)
loc_bytes = first_tagged_stored_bytes.get((0x1140b70, 0x3b), b"")
has_unload_loc = False
if unload_secs is not None and len(loc_bytes) >= 4:
    patch_loc = struct.unpack_from("<I", loc_bytes, 0)[0]
    patch_end = patch_loc + 16
    if patch_end <= unload_img_len and any(
        sec_off <= patch_loc and patch_end <= sec_off + sec_sz
        for sec_off, sec_sz in unload_secs
    ):
        has_unload_loc = True
sig_prod = first_tagged_stored.get((0x1140b70, 0x3d))
sig_dbg = first_tagged_stored.get((0x1140b70, 0x39))
has_unload_sig = (
    (sig_prod is not None or sig_dbg is not None)
    and (sig_prod is None or sig_prod >= 16)
    and (sig_dbg is None or sig_dbg >= 16)
)
legacy_ok = legacy_acr_tagged.issubset(nonempty_tagged) and acr_hdrs_ok and has_unload_loc and has_unload_sig
gm200_descs = {
    0x11482b8, 0x1148ac8, 0x11492f0, 0x11493f8,
    0x1149c80, 0x114a478, 0x114a568, 0x114b0d8,
}
gm200_tagged = {
    (0x1143790, 0x12), (0x1143790, 0x23),
}
full_ok = legacy_ok and gm200_descs.issubset(nonempty_descs) and gm200_tagged.issubset(nonempty_tagged)
if full_ok:
    print("full")
elif legacy_ok:
    print("legacy")
else:
    print("invalid")
'
  if [ -r "$path" ]; then
    python3 -c "$py_script" "$path" "file"
  else
    local tier="" cat_rc=0
    tier=$(sudo cat -- "$path" 2>/dev/null | python3 -c "$py_script" "$path" "stdin"; exit "${PIPESTATUS[0]}") || cat_rc=$?
    if [ "$cat_rc" -ne 0 ] || [ -z "$tier" ]; then
      printf 'unreadable\n'
    else
      printf '%s\n' "$tier"
    fi
  fi
}

is_valid_gm20x_pack() {
  [ "$(gm20x_pack_tier "$1")" = "full" ]
}

strip_modprobe_quotes() {
  local v="$1"
  if [[ "$v" == \"* ]]; then
    v="${v#\"}"
    [[ "$v" == *\" ]] && v="${v%\"}"
  elif [[ "$v" == \'* && "$v" == *\' && ${#v} -ge 2 ]]; then
    v="${v:1:${#v}-2}"
  fi
  printf '%s' "$v"
}

NV_EFF_RT_ENABLED=1
NV_EFF_BRINGUP_REQ=0
NV_EFF_PCI_TARGET="*"
parse_nvidia_rs_effective_options() {
  local tok rval bval raw_bval conf_out
  local -a tokens=() line_toks=()
  NV_EFF_RT_ENABLED=1
  NV_EFF_BRINGUP_REQ=0
  NV_EFF_PCI_TARGET="*"
  # Resolve modprobe.d options using kmod modprobe.d(5) semantics: search config
  # directories in priority order with same-basename shadowing, global lexical sort,
  # and backslash-newline line continuations (skipping nvdriver.conf when
  # CONFIGURE_MODPROBE=1 since this run will overwrite it with MODPROBE_ARGS).
  conf_out=$(python3 -c '
import os, subprocess, sys
skip_managed = (sys.argv[1] == "1")
dirs = [
    "/etc/modprobe.d",
    "/run/modprobe.d",
    "/usr/local/lib/modprobe.d",
    "/usr/lib/modprobe.d",
    "/lib/modprobe.d",
]
chosen = {}
for d in dirs:
    if not os.path.isdir(d):
        continue
    try:
        entries = os.listdir(d)
    except OSError:
        continue
    for name in entries:
        if not name.endswith(".conf") or name in chosen:
            continue
        chosen[name] = os.path.join(d, name)
for name in sorted(chosen):
    if skip_managed and name == "nvdriver.conf":
        continue
    path = chosen[name]
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw_lines = fh.readlines()
    except PermissionError:
        res = subprocess.run(["sudo", "cat", "--", path], capture_output=True)
        if res.returncode != 0:
            sys.stderr.write(f"ABORT: cannot read modprobe config {path} even via sudo.\n")
            sys.exit(2)
        raw_lines = res.stdout.decode("utf-8", errors="replace").splitlines(True)
    except OSError:
        continue
    logical = []
    buf = ""
    for line in raw_lines:
        stripped = line.rstrip("\r\n")
        if stripped.endswith("\\"):
            buf += stripped[:-1]
        else:
            logical.append(buf + stripped)
            buf = ""
    if buf:
        logical.append(buf)
    for line in logical:
        s = line.lstrip()
        if not s or s.startswith("#"):
            continue
        # Tokenize with Linux modprobe double-quote rules so quoted values such as
        # pci_target="0000:01:00.0, 0000:02:00.0" stay intact as one token.
        parts = []
        cur = []
        in_quote = False
        for ch in s:
            if ch == "#" and not in_quote:
                break
            if ch == "\"":
                in_quote = not in_quote
                cur.append(ch)
                continue
            if ch.isspace() and not in_quote:
                if cur:
                    parts.append("".join(cur))
                    cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur))
        if len(parts) >= 3 and parts[0] == "options" and parts[1].strip("\"").replace("-", "_") == "nvidia_rs":
            for tok in parts[2:]:
                print(tok)
' "$CONFIGURE_MODPROBE") || exit 1
  if [ -n "$conf_out" ]; then
    mapfile -t tokens <<<"$conf_out"
  fi
  modprobe_arg_tokens=$(python3 -c '
import sys
s = sys.argv[1].replace("\n", " ")
parts, cur, in_quote = [], [], False
for ch in s:
    if ch == "\"":
        in_quote = not in_quote
        cur.append(ch)
        continue
    if ch.isspace() and not in_quote:
        if cur:
            parts.append("".join(cur))
            cur = []
    else:
        cur.append(ch)
if cur:
    parts.append("".join(cur))
for tok in parts:
    print(tok)
' "$MODPROBE_ARGS") || exit 1
  if [ -n "$modprobe_arg_tokens" ]; then
    mapfile -t line_toks <<<"$modprobe_arg_tokens"
    tokens+=("${line_toks[@]}")
  fi
  for tok in "${tokens[@]}"; do
    [ -n "$tok" ] || continue
    tok=$(strip_modprobe_quotes "$tok")
    case "$tok" in
      runtime[-_]engines)
        NV_EFF_RT_ENABLED=1 ;;
      runtime[-_]engines=*)
        rval=$(strip_modprobe_quotes "${tok#*=}")
        case "${rval,,}" in
          0*|n*|f*|of*) NV_EFF_RT_ENABLED=0 ;;
          1*|y*|t*|on*) NV_EFF_RT_ENABLED=1 ;;
          *)
            echo "ABORT: invalid runtime_engines value '$rval' in module options (expected Linux kstrtobool: 0/1/y/n/t/f/yes/no/true/false/on/off)." >&2
            exit 1 ;;
        esac ;;
      bringup=*)
        raw_bval=$(strip_modprobe_quotes "${tok#bringup=}")
        bval="${raw_bval#+}"
        if [[ "$bval" =~ ^0[xX]([0-9a-fA-F]+)$ ]]; then
          bval="${BASH_REMATCH[1]}"
          bval="${bval#"${bval%%[!0]*}"}"
          [ -n "$bval" ] || bval="0"
          if [ "${#bval}" -gt 8 ]; then
            echo "ABORT: invalid bringup value '$raw_bval' in module options (exceeds kernel uint range 0..4294967295)." >&2
            exit 1
          fi
          NV_EFF_BRINGUP_REQ=$((16#$bval))
        elif [[ "$bval" =~ ^0([0-7]*)$ ]]; then
          bval="${BASH_REMATCH[1]}"
          bval="${bval#"${bval%%[!0]*}"}"
          [ -n "$bval" ] || bval="0"
          if [ "${#bval}" -gt 11 ]; then
            echo "ABORT: invalid bringup value '$raw_bval' in module options (exceeds kernel uint range 0..4294967295)." >&2
            exit 1
          fi
          NV_EFF_BRINGUP_REQ=$((8#$bval))
        elif [[ "$bval" =~ ^[1-9][0-9]*$ ]]; then
          if [ "${#bval}" -gt 10 ]; then
            echo "ABORT: invalid bringup value '$raw_bval' in module options (exceeds kernel uint range 0..4294967295)." >&2
            exit 1
          fi
          NV_EFF_BRINGUP_REQ=$((10#$bval))
        else
          echo "ABORT: invalid bringup value '$raw_bval' in module options (expected kernel base-0 uint: decimal, leading-zero octal, or 0x hex)." >&2
          exit 1
        fi
        if [ "$NV_EFF_BRINGUP_REQ" -lt 0 ] || [ "$NV_EFF_BRINGUP_REQ" -gt 4294967295 ]; then
          echo "ABORT: invalid bringup value '$raw_bval' in module options (exceeds kernel uint range 0..4294967295)." >&2
          exit 1
        fi ;;
      pci[-_]target=*)
        NV_EFF_PCI_TARGET=$(strip_modprobe_quotes "${tok#*=}") ;;
    esac
  done
}

# Returns 0 when this host has a GM200 GPU targeted by active runtime mode in effective
# module options (/etc/modprobe.d/*.conf + MODPROBE_ARGS).
# Matches production module defaults in gpu_owner.c / pci_driver.c / adapter_start.rs:
#   - runtime_engines defaults to 1 (true) when omitted; explicit 0/n/no/false/off disables it.
#   - bringup=N with N > 0 disables runtime mode (`resolve_bringup_mode()`).
#   - pci_target defaults to "*" when omitted; empty pci_target="" acquires NO GPUs;
#     non-wildcard pci_target is a comma-separated list of exact PCI BDFs.
gm200_runtime_target_present() {
  local dev vendor id bdf item matched
  [ "$NV_EFF_RT_ENABLED" = "1" ] && [ "$NV_EFF_BRINGUP_REQ" -eq 0 ] && [ -n "$NV_EFF_PCI_TARGET" ] || return 1
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "${vendor,,}" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x17c2|0x17c8|0x17f0|0x17f1|0x17fd) ;;
      *) continue ;;
    esac
    bdf=$(basename "$dev")
    matched=0
    if [ "$NV_EFF_PCI_TARGET" = "*" ]; then
      matched=1
    else
      local IFS=,
      for item in $NV_EFF_PCI_TARGET; do
        if [ "$item" = "$bdf" ]; then
          matched=1
          break
        fi
      done
    fi
    if [ "$matched" = "1" ]; then
      return 0
    fi
  done
  return 1
}

# Validate and publish a staged gm20x.fw snapshot into /lib/firmware so a stale/incomplete
# cached pack cannot overwrite or shadow a known-good installed pack (plain or compressed).
publish_gm20x_pack_snapshot() {
  local src_label="$1" tmp_file="$2" dst_dir="$3" dst_file="$4" staged_tier existing_cand installed_tier fw_rel
  staged_tier=$(gm20x_pack_tier "$tmp_file")
  if [ "$staged_tier" = "invalid" ] || [ "$staged_tier" = "unreadable" ]; then
    echo "WARN: skipping corrupt/empty staged $src_label; leaving any existing /lib/firmware copy intact." >&2
    sudo rm -f -- "$tmp_file" 2>/dev/null || true
    return 0
  elif [ "$staged_tier" = "legacy" ]; then
    fw_rel="${dst_file#/lib/firmware/}"
    existing_cand=$(gm20x_find_effective_installed_fw "$fw_rel" || true)
    if [ -n "$existing_cand" ]; then
      installed_tier=$(gm20x_pack_tier "$existing_cand")
      if [ "$installed_tier" = "full" ] || [ "$installed_tier" = "unreadable" ]; then
        echo "WARN: skipping legacy-only staged $src_label; preserving existing $existing_cand." >&2
        sudo rm -f -- "$tmp_file" 2>/dev/null || true
        return 0
      fi
    fi
    if [ -f "$dst_file" ] && [ "$dst_file" != "$existing_cand" ]; then
      installed_tier=$(gm20x_pack_tier "$dst_file")
      if [ "$installed_tier" = "full" ] || [ "$installed_tier" = "unreadable" ]; then
        echo "WARN: skipping legacy-only staged $src_label; preserving existing $dst_file." >&2
        sudo rm -f -- "$tmp_file" 2>/dev/null || true
        return 0
      fi
    fi
    echo "WARN: installing legacy-only $src_label (usable for GM204/GM206 ACR, missing GM200 cold-boot records)." >&2
  fi
  if ! sudo install -d -m 0755 "$dst_dir"; then
    sudo rm -f -- "$tmp_file" 2>/dev/null || true
    exit 1
  fi
  if ! sudo mv -fT -- "$tmp_file" "$dst_file"; then
    sudo rm -f -- "$tmp_file" 2>/dev/null || true
    exit 1
  fi
}

# Qualify the exact nvidia-rs/580.178.04/gm20x.fw pack (matching Linux _request_firmware()
# suffix-first, then directory-precedence search) BEFORE publishing or unloading/unbinding.
qualify_gm200_runtime_firmware() {
  gm200_runtime_target_present || return 0
  local fw_rel="nvidia-rs/580.178.04/gm20x.fw"
  local staged_tier="missing" cand="" cand_tier="missing" dir suf dirs_out pass_nonregular=""
  local -a dirs=() suffixes=()
  if [ -n "$STAGED_GM20X_SNAPSHOT" ] && [ -e "$STAGED_GM20X_SNAPSHOT" ]; then
    staged_tier=$(gm20x_pack_tier "$STAGED_GM20X_SNAPSHOT")
  fi
  dirs_out=$(gm20x_fw_search_dirs)
  mapfile -t dirs <<<"$dirs_out"
  # Pass 1: plain uncompressed filename across ALL search directories (Linux checks plain
  # in every directory before trying compressed variants in any directory). Linux overwrites
  # the lookup rc on each directory attempt, so only a non-regular FINAL candidate (-EINVAL)
  # terminates lookup before .zst/.xz fallback.
  for dir in "${dirs[@]}"; do
    [ -n "$dir" ] || continue
    cand="$dir/$fw_rel"
    pass_nonregular=""
    if [ "$dir" = "/lib/firmware" ]; then
      if [ -e "$cand" ] && [ ! -f "$cand" ]; then
        pass_nonregular="$cand"
        continue
      fi
      # If a verified full staged snapshot will be published at /lib/firmware/$fw_rel, it
      # becomes the plain file Linux loads (beating compressed variants in higher dirs).
      if [ "$staged_tier" = "full" ]; then
        return 0
      fi
      if [ -f "$cand" ]; then
        cand_tier=$(gm20x_pack_tier "$cand")
        if [ "$cand_tier" = "full" ]; then
          return 0
        fi
        echo "ABORT: GM200 GPU detected with runtime_engines=1, but no verified full GM200 firmware pack" >&2
        echo "       ($fw_rel) is available (staged=$staged_tier, installed=$cand_tier)." >&2
        echo "       Leaving the running driver untouched. Extract gm20x.fw from 580.178.04 nv-kernel.o_binary" >&2
        echo "       or pass MODPROBE_ARGS=\"runtime_engines=0 pci_target=*\" for display/probe-only mode." >&2
        exit 1
      fi
    elif [ -f "$cand" ]; then
      cand_tier=$(gm20x_pack_tier "$cand")
      if [ "$cand_tier" != "full" ]; then
        echo "ABORT: GM200 GPU detected with runtime_engines=1, and higher-precedence firmware path" >&2
        echo "       $cand shadows /lib/firmware/$fw_rel with tier=$cand_tier (need full)." >&2
        echo "       Leaving the running driver untouched. Replace or remove $cand and rerun." >&2
        exit 1
      fi
      return 0
    elif [ -e "$cand" ]; then
      pass_nonregular="$cand"
    fi
  done
  if [ -n "$pass_nonregular" ]; then
    echo "ABORT: GM200 GPU detected with runtime_engines=1, and non-regular firmware path" >&2
    echo "       $pass_nonregular terminates plain lookup before compressed firmware fallback." >&2
    echo "       Leaving the running driver untouched. Remove $pass_nonregular and rerun." >&2
    exit 1
  fi
  # Pass 2+: kernel-supported compressed suffixes (.zst, then .xz), each across all dirs.
  [ "$GM20X_FW_ZST" = "1" ] && suffixes+=(".zst")
  [ "$GM20X_FW_XZ" = "1" ] && suffixes+=(".xz")
  for suf in "${suffixes[@]}"; do
    pass_nonregular=""
    for dir in "${dirs[@]}"; do
      [ -n "$dir" ] || continue
      cand="$dir/$fw_rel$suf"
      pass_nonregular=""
      if [ -f "$cand" ]; then
        cand_tier=$(gm20x_pack_tier "$cand")
        if [ "$cand_tier" != "full" ]; then
          if [ "$dir" != "/lib/firmware" ]; then
            echo "ABORT: GM200 GPU detected with runtime_engines=1, and higher-precedence firmware path" >&2
            echo "       $cand shadows /lib/firmware/$fw_rel with tier=$cand_tier (need full)." >&2
            echo "       Leaving the running driver untouched. Replace or remove $cand and rerun." >&2
          else
            echo "ABORT: GM200 GPU detected with runtime_engines=1, but no verified full GM200 firmware pack" >&2
            echo "       ($fw_rel) is available (staged=$staged_tier, installed=$cand_tier)." >&2
            echo "       Leaving the running driver untouched. Extract gm20x.fw from 580.178.04 nv-kernel.o_binary" >&2
            echo "       or pass MODPROBE_ARGS=\"runtime_engines=0 pci_target=*\" for display/probe-only mode." >&2
          fi
          exit 1
        fi
        return 0
      elif [ -e "$cand" ]; then
        pass_nonregular="$cand"
      fi
    done
    if [ -n "$pass_nonregular" ]; then
      echo "ABORT: GM200 GPU detected with runtime_engines=1, and non-regular firmware path" >&2
      echo "       $pass_nonregular terminates $suf lookup before further firmware fallback." >&2
      echo "       Leaving the running driver untouched. Remove $pass_nonregular and rerun." >&2
      exit 1
    fi
  done
  echo "ABORT: GM200 GPU detected with runtime_engines=1, but no verified full GM200 firmware pack" >&2
  echo "       ($fw_rel) is available (staged=$staged_tier, installed=missing)." >&2
  echo "       Leaving the running driver untouched. Extract gm20x.fw from 580.178.04 nv-kernel.o_binary" >&2
  echo "       or pass MODPROBE_ARGS=\"runtime_engines=0 pci_target=*\" for display/probe-only mode." >&2
  exit 1
}

gm20x_detect_fw_compress
parse_nvidia_rs_effective_options

if [ "$CONFIGURE_MODPROBE" = "1" ] || [ "$CONFIGURE_UDEV" = "1" ] || [ "$BIND_DEV_NODES" = "1" ] ||
   [ "$AUTO_TUNE" = "1" ] || [ "$AUTO_TUNE_EXPLICIT" = "1" ] || [ "$EXTRACT_FIRMWARE" = "1" ] ||
   [ -d target/firmware/nvidia-rs ] || gm200_runtime_target_present ||
   [ -e /etc/modprobe.d/nvdriver.conf ] ||
   [ -e /etc/systemd/system/nvdriver-devnodes.service ] ||
   [ -e /etc/systemd/system/nvdriver-tune.service ] || [ -e /etc/default/nvdriver-tune ]; then
  # The binder reconcile below writes systemd state even when every configuration
  # switch is off, and firmware publication under /lib/firmware/nvidia-rs shares the
  # same single policy lock acquired before unloading the running driver so concurrent
  # installs cannot interleave tier checks or leave a second undocumented lock behind.
  acquire_policy_lock
  # Re-read effective modprobe options under the policy lock so a waiting installer
  # sees any /etc/modprobe.d/nvdriver.conf update made by the previous lock holder.
  parse_nvidia_rs_effective_options
fi

# Auto-extract packed pre-GSP firmware (GV100 / Maxwell / Pascal) from the local
# 580.178.04 nv-kernel.o_binary BEFORE unloading the running driver so GM200 pack
# qualification can fail safely without disrupting a working host.
if [ "$EXTRACT_FIRMWARE" = "1" ] && [ -f tools/extract_gv100_firmware.py ]; then
  pre_gsp_dir=target/firmware/nvidia-rs/580.178.04
  pre_gsp_families=(gv100 gm20x gp100 gp10x)
  missing_families=()
  for family in "${pre_gsp_families[@]}"; do
    if [ ! -f "$pre_gsp_dir/$family.fw" ]; then
      missing_families+=("$family")
    elif [ "$family" = "gm20x" ] && ! is_valid_gm20x_pack "$pre_gsp_dir/$family.fw"; then
      missing_families+=("$family")
    fi
  done
  if [ "${#missing_families[@]}" -eq "${#pre_gsp_families[@]}" ]; then
    missing_families=(all)
  fi
  if [ "${#missing_families[@]}" -gt 0 ]; then
    tried_cands=()
    for cand in \
      /usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary \
      /usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary \
      /usr/src/nvidia*/nvidia/nv-kernel.o_binary; do
      if [ -r "$cand" ]; then
        seen=0
        for prev in "${tried_cands[@]}"; do
          if [ "$prev" = "$cand" ]; then
            seen=1
            break
          fi
        done
        [ "$seen" = "0" ] || continue
        tried_cands+=("$cand")
        for family in "${missing_families[@]}"; do
          echo "Extracting pre-GSP firmware ($family) from $cand ..."
          python3 tools/extract_gv100_firmware.py --rm-object "$cand" --family "$family" || \
            echo "WARN: pre-GSP firmware extraction ($family) from $cand failed; continuing." >&2
        done
        still_missing=()
        for family in "${pre_gsp_families[@]}"; do
          if [ ! -f "$pre_gsp_dir/$family.fw" ]; then
            still_missing+=("$family")
          elif [ "$family" = "gm20x" ] && ! is_valid_gm20x_pack "$pre_gsp_dir/$family.fw"; then
            still_missing+=("$family")
          fi
        done
        if [ "${#still_missing[@]}" -eq 0 ]; then
          break
        fi
        missing_families=("${still_missing[@]}")
      fi
    done
  fi
fi
# Snapshot staged gm20x.fw into a root-owned temp file under /lib/firmware BEFORE qualifying,
# then publish it atomically under the policy lock BEFORE unloading the running driver so any
# destination mkdir/mv failure aborts safely without disrupting the active display driver.
if [ -f target/firmware/nvidia-rs/580.178.04/gm20x.fw ]; then
  STAGED_GM20X_SNAPSHOT="/lib/firmware/.nvdriver-gm20x.fw.tmp.$$"
  if ! sudo install -D -m 0644 target/firmware/nvidia-rs/580.178.04/gm20x.fw "$STAGED_GM20X_SNAPSHOT"; then
    exit 1
  fi
fi
qualify_gm200_runtime_firmware
if [ -n "$STAGED_GM20X_SNAPSHOT" ] && [ -f "$STAGED_GM20X_SNAPSHOT" ]; then
  tmp_file="$STAGED_GM20X_SNAPSHOT"
  STAGED_GM20X_SNAPSHOT=""
  publish_gm20x_pack_snapshot "target/firmware/nvidia-rs/580.178.04/gm20x.fw" "$tmp_file" \
    "/lib/firmware/nvidia-rs/580.178.04" "/lib/firmware/nvidia-rs/580.178.04/gm20x.fw"
  PUBLISHED_GM20X_PRE_UNLOAD=1
  # Re-verify the now-published target on GM200 hosts so any skipped/shadowed publish fails before unload.
  qualify_gm200_runtime_firmware
fi

# Stage replacement kernel modules in $INSTALL_DIR BEFORE stopping services or unloading
# the running driver so out-of-space / write failures abort safely without losing display.
sudo install -d -m 0755 "$INSTALL_DIR"
STAGED_KOS=()
for ko in "${KO_FILES[@]}"; do
  base=$(basename "$ko")
  tmp_ko="$INSTALL_DIR/.${base}.tmp.$$"
  STAGED_KOS+=("$tmp_ko:$INSTALL_DIR/$base")
  sudo install -m 0644 "$ko" "$tmp_ko"
done

echo "== unload =="
PERSISTENCED_WAS_ACTIVE=0
if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
  PERSISTENCED_WAS_ACTIVE=1
fi
sudo systemctl stop nvdriver-tune.service 2>/dev/null || true
sudo systemctl stop nvidia-persistenced 2>/dev/null || true
for f in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset; do
  if mountpoint -q "$f" 2>/dev/null; then sudo umount "$f" 2>/dev/null || true; fi
done
if [ -d /sys/bus/pci/drivers/nvidia_rs ]; then
  for dev in /sys/bus/pci/drivers/nvidia_rs/[0-9a-f][0-9a-f][0-9a-f][0-9a-f]:*; do
    [ -e "$dev" ] || continue
    echo "$(basename "$dev")" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null 2>&1 || true
  done
fi
if [ "$UNLOAD_STOCK" = "1" ]; then
  for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
    # Stock DRM/modeset modules can remain pinned by fbdev/DRM registration with no /dev/nvidia* holders (#178);
    # unload base nvidia last (#133, #177) and tolerate rmmod failure so install can proceed cleanly.
    module_list=$(lsmod)
    if grep -q "^$m " <<<"$module_list"; then
      if [ "$CONFIGURE_MODPROBE" = "1" ] && [ "$AUTOLOAD" = "1" ]; then
        sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; the modprobe blacklist will keep it out after reboot." >&2
      elif [ "$CONFIGURE_MODPROBE" = "1" ]; then
        sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; AUTOLOAD=0 writes no blacklist, so stock takes the card back on the next boot." >&2
      else
        sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; CONFIGURE_MODPROBE=0, so configure a modprobe blacklist separately to keep it out after reboot." >&2
      fi
    fi
  done
else
  echo "Keeping stock NVIDIA modules loaded (UNLOAD_STOCK=0 / side-by-side mode)."
fi
for m in nvidia_rs_drm nvidia_rs_modeset nvidia_rs_peermem nvidia_rs_modeset_bridge nvidia_rs_uvm_bridge nvidia_rs; do
  # A short-circuiting grep can give lsmod SIGPIPE under pipefail.
  module_list=$(lsmod)
  if grep -q "^$m " <<<"$module_list"; then sudo rmmod "$m"; fi
done
module_list=$(lsmod)
if grep -q '^nvidia_rs ' <<<"$module_list"; then
  echo "ABORT: nvidia_rs is still loaded (something holds /dev/nvidia*). Stop GPU users and rerun." >&2
  echo "       sudo fuser -v /dev/nvidia*" >&2
  exit 1
fi

echo "== install =="
# Install any extracted ROM/firmware packs (tools/extract_gv100_firmware.py writes
# under target/firmware) so first-open PMU/SEC2 bring-up finds them.
# Validate gm20x.fw before installing so a stale/incomplete cached pack cannot overwrite a
# known-good manually staged /lib/firmware copy when regeneration fails or has no source.
if [ -d target/firmware/nvidia-rs ]; then
  for fw in target/firmware/nvidia-rs/*/*.fw; do
    [ -e "$fw" ] || continue
    rel=${fw#target/firmware/}
    dst_dir="/lib/firmware/$(dirname "$rel")"
    dst_file="/lib/firmware/$rel"
    if [ "$rel" = "nvidia-rs/580.178.04/gm20x.fw" ] && [ "$PUBLISHED_GM20X_PRE_UNLOAD" = "1" ]; then
      continue
    fi
    sudo install -d -m 0755 "$dst_dir"
    tmp_file="${dst_file}.tmp.$$"
    if ! sudo install -m 0644 "$fw" "$tmp_file"; then
      sudo rm -f -- "$tmp_file" 2>/dev/null || true
      exit 1
    fi
    if [ "$(basename "$fw")" = "gm20x.fw" ]; then
      publish_gm20x_pack_snapshot "$fw" "$tmp_file" "$dst_dir" "$dst_file"
      continue
    fi
    if ! sudo mv -fT -- "$tmp_file" "$dst_file"; then
      sudo rm -f -- "$tmp_file" 2>/dev/null || true
      exit 1
    fi
  done
fi
# Copy GSP firmware blobs into /lib/firmware/nvidia/<ver>/ if found under /usr/src/nvidia*
# and not already installed.
for fwdir in /usr/src/nvidia*/firmware; do
  [ -d "$fwdir" ] || continue
  for gsp in "$fwdir"/gsp_*.bin; do
    [ -r "$gsp" ] || continue
    ver=$(basename "$(dirname "$fwdir")" | sed -E 's/^nvidia(-srv)?-//')
    if [ -n "$ver" ] && [ ! -f "/lib/firmware/nvidia/$ver/$(basename "$gsp")" ]; then
      sudo install -d -m 0755 "/lib/firmware/nvidia/$ver"
      sudo install -m 0644 "$gsp" "/lib/firmware/nvidia/$ver/$(basename "$gsp")"
    fi
  done
done
# Warn early when a host has non-580 stock GSP firmware (e.g. 595/620) but lacks the
# 580.178.04 / 580.196.07 GSP-RM blobs required by default ga10x_gsp=1 (#501).
if [ ! -f /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin ] && \
   [ ! -f /lib/firmware/nvidia/580.196.07/gsp_ga10x.bin ]; then
  other_gsp=$(ls /lib/firmware/nvidia/*/gsp_ga10x.bin 2>/dev/null | head -n 1 || true)
  if [ -n "$other_gsp" ]; then
    echo "WARN: /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin not found (only found $other_gsp)." >&2
    echo "      Do NOT copy a 595/620 blob into 580.178.04/; extract genuine 580.178.04 gsp_ga10x.bin" >&2
    echo "      (or gsp_tu10x.bin for Turing/GA100) from NVIDIA-Linux-x86_64-580.178.04.run." >&2
  fi
fi
# Detect NVIDIA userspace library version mismatch early to prevent black screens on reboot (#1473).
detect_nv_lib_version() {
  local base="$1" soname="$2" lib target cand ver
  # Prefer the active SONAME symlink target (e.g. libcuda.so.1 -> libcuda.so.580.178.04)
  # so coexisting versions resolve to whichever library is actually active.
  for lib in \
    "/usr/lib/x86_64-linux-gnu/$soname" \
    "/usr/lib64/$soname" \
    "/usr/lib/$soname"; do
    [ -e "$lib" ] || continue
    target=$(readlink -f "$lib" 2>/dev/null || true)
    cand=$(basename "${target:-$lib}")
    ver=${cand#*.so.}
    if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
      printf '%s\n' "$ver"
      return 0
    fi
  done
  for lib in \
    /usr/lib/x86_64-linux-gnu/"${base}".so.*.* \
    /usr/lib64/"${base}".so.*.* \
    /usr/lib/"${base}".so.*.*; do
    [ -e "$lib" ] || continue
    cand=$(basename "$lib")
    ver=${cand#*.so.}
    if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
      printf '%s\n' "$ver"
      return 0
    fi
  done
}
check_userspace_version_mismatch() {
  local cuda_ver="" glx_ver="" ver configured_ver="" major="" any_unsupported=0
  cuda_ver=$(detect_nv_lib_version libcuda libcuda.so.1 || true)
  glx_ver=$(detect_nv_lib_version libGLX_nvidia libGLX_nvidia.so.0 || true)
  if [ -z "$cuda_ver" ] && [ -z "$glx_ver" ]; then
    return 0
  fi
  if [ -n "$cuda_ver" ] && [ -n "$glx_ver" ] && [ "$cuda_ver" != "$glx_ver" ]; then
    echo "WARN: installed NVIDIA userspace libraries disagree: libcuda=$cuda_ver vs libGLX_nvidia=$glx_ver (#1473)." >&2
    echo "      Align both packages to the same supported version (580/615/620/621) before rebooting." >&2
  fi
  if [[ "$MODPROBE_ARGS" =~ driver_version=([^[:space:]]+) ]]; then
    configured_ver="${BASH_REMATCH[1]}"
  fi
  for ver in "$cuda_ver" "$glx_ver"; do
    [ -n "$ver" ] || continue
    major="${ver%%.*}"
    if [ "$major" != "580" ] && [ "$major" != "615" ] && [ "$major" != "620" ] && [ "$major" != "621" ]; then
      any_unsupported=1
      echo "WARN: installed NVIDIA userspace ($ver) is outside supported nvdriver profiles (580/615/620/621, #1473)." >&2
      echo "      Install matching 580.178.04 / 580.196.07 / 620.x userspace and pin it (e.g. apt-mark hold / pacman IgnorePkg)." >&2
    elif [ -n "$configured_ver" ] && [ "$configured_ver" != "auto" ] && [ "$configured_ver" != "$ver" ]; then
      echo "WARN: installed NVIDIA userspace ($ver) does not match configured driver_version=$configured_ver (#1473)." >&2
      echo "      A version mismatch can cause a black screen on reboot. Either pass" >&2
      echo "      MODPROBE_ARGS=\"driver_version=$ver ...\" or align/pin your NVIDIA userspace package." >&2
    fi
  done
  if [ "$any_unsupported" = "0" ]; then
    echo "Detected NVIDIA userspace libraries: libcuda=${cuda_ver:-none} libGLX_nvidia=${glx_ver:-none}"
  fi
}
check_userspace_version_mismatch
for entry in "${STAGED_KOS[@]}"; do
  sudo mv -fT -- "${entry%%:*}" "${entry#*:}"
done
STAGED_KOS=()
sudo depmod -a "$KREL"

# Module options are the same in both modes; only the file that carries them differs.
nvdriver_modprobe_options() {
  printf 'options nvidia_rs %s\n' "$MODPROBE_ARGS"
  if [ "$LOAD_DESKTOP_KMS" = "1" ] && [ "$HAS_DRM_KO" = "1" ]; then
    echo "options nvidia_rs_drm modeset=1"
  fi
}

if [ "$CONFIGURE_MODPROBE" = "1" ]; then
  echo "== configure modprobe & autoload (AUTOLOAD=$AUTOLOAD) =="
  if [ "$AUTOLOAD" = "1" ]; then
    {
      cat <<'EOF'
# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)
blacklist nouveau
blacklist nvidia
blacklist nvidia_drm
blacklist nvidia_modeset
blacklist nvidia_uvm
install nvidia /bin/false
install nvidia_drm /bin/false
install nvidia_modeset /bin/false
install nvidia_uvm /bin/false
alias char-major-195-* nvidia_rs
EOF
      nvdriver_modprobe_options
    } | sudo tee /etc/modprobe.d/nvdriver.conf >/dev/null
    {
      echo "nvidia_rs"
      if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
        if [ "$HAS_MODESET_KO" = "1" ]; then
          echo "nvidia_rs_modeset"
        fi
        if [ "$HAS_DRM_KO" = "1" ]; then
          echo "nvidia_rs_drm"
        fi
      fi
      if [ "$BUILD_BRIDGES" = "1" ]; then
        echo "nvidia_rs_uvm_bridge"
        echo "nvidia_rs_modeset_bridge"
      fi
    } | sudo tee /etc/modules-load.d/nvdriver.conf >/dev/null
    echo "note: stock nvidia is blacklisted and nvidia_rs loads at boot via /etc/modules-load.d/nvdriver.conf"
  else
    # Options only: no blacklist, no install override, no char-major-195 alias, so the
    # stock driver still loads at boot and takes the card back on a reboot. The autoload
    # entry goes first and the blacklist is dropped after it: an interrupted conversion
    # then boots with stock still blacklisted and nothing loading nvidia_rs, which leaves
    # the console to the firmware driver. The other order would drop the blacklist while
    # nvidia_rs still autoloads, so a reboot could put nvidia_rs_drm (fbdev=0) in front of
    # the stock driver trial mode is meant to bring back. Both files are read back below.
    if [ -e /etc/modules-load.d/nvdriver.conf ]; then
      sudo rm -f /etc/modules-load.d/nvdriver.conf
      echo "note: removed /etc/modules-load.d/nvdriver.conf so the next boot does not autoload nvidia_rs"
    fi
    {
      cat <<'EOF'
# Managed by nvdriver ./install.sh (AUTOLOAD=0: stock nvidia stays loadable on purpose)
EOF
      nvdriver_modprobe_options
    } | sudo tee /etc/modprobe.d/nvdriver.conf >/dev/null
    # A leftover autoload entry or a blacklist means the conversion stopped half-way, so
    # the next boot would not end the trial. Fail now and name the fix instead of leaving
    # a machine that silently ignores the fallback it was promised.
    if [ -e /etc/modules-load.d/nvdriver.conf ] ||
       grep -qE '^[[:space:]]*(blacklist[[:space:]]+nvidia|install[[:space:]]+nvidia[[:space:]])' /etc/modprobe.d/nvdriver.conf; then
      echo "ABORT: the trial configuration is only half applied (an nvdriver autoload entry or a stock nvidia blacklist is still in place). Rerun ./install.sh before rebooting." >&2
      exit 1
    fi
    echo "note: nvidia_rs loads in this run only, and stock nvidia comes back on the next boot; pass AUTOLOAD=1 to blacklist stock and autoload nvidia_rs at boot"
    echo "      this rewrites the live configuration only: if the initramfs still carries an earlier nvdriver blacklist, rebuild it before rebooting (Step 5 in docs/INSTALL.md)"
  fi
fi

if [ "$CONFIGURE_MODPROBE" != "1" ]; then
  echo "note: CONFIGURE_MODPROBE=0 leaves boot-time policy alone: nothing was written to or removed from /etc/modprobe.d or /etc/modules-load.d, so what loads or blacklists NVIDIA modules at boot is still yours to change"
fi

if [ "$CONFIGURE_UDEV" = "1" ]; then
  echo "== configure udev permissions (real bind-mounted /dev/nvidia* nodes via systemd) =="
  sudo tee /etc/udev/rules.d/70-nvdriver.rules >/dev/null <<'EOF'
# Managed by nvdriver ./install.sh (set CONFIGURE_UDEV=0 to opt out)
# Note: /dev/nvidia* symlinks are intentionally omitted because nvidia-ctk cdi generate skips
# symlinks (#158); nvdriver-devnodes.service creates real bind mounts at boot.
# /dev/char/195:* symlinks are published so NVML char-major-195 lookups succeed (#178).
KERNEL=="nvidia-rs-rmapi-ctl", MODE="0666", SYMLINK+="char/195:255"
KERNEL=="nvidia-rs-uvm", MODE="0666", SYMLINK+="char/504:0"
KERNEL=="nvidia-rs-modeset", MODE="0666", SYMLINK+="char/195:254"
KERNEL=="nvidia-rs-rmapi-gpu[0-9]*", MODE="0666", SYMLINK+="char/195:%n"
# Standalone DRM KMS/render nodes exposed by nvidia_rs_drm
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", DRIVERS=="nvidia_rs", MODE="0660"
SUBSYSTEM=="drm", KERNEL=="renderD[0-9]*", DRIVERS=="nvidia_rs", MODE="0666"
SUBSYSTEM=="drm", KERNEL=="card[0-9]*|renderD[0-9]*", DRIVERS=="nvidia_rs", TEST!="/etc/udev/rules.d/62-nvdriver-dev.rules", TEST!="/run/udev/rules.d/62-nvdriver-dev.rules", TAG+="uaccess"
EOF
  sudo udevadm control --reload-rules 2>/dev/null || true
fi

if [ "$BIND_DEV_NODES" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install boot-time /dev/nvidia* bind-mount service (Docker/CDI compatible) =="
  sudo install -m 0755 tools/bind_dev_nodes.sh /usr/local/sbin/nvdriver-bind-dev-nodes
  sudo tee /etc/systemd/system/nvdriver-devnodes.service >/dev/null <<'EOF'
[Unit]
Description=Bind-mount nvidia_rs character devices onto /dev/nvidia*
After=systemd-modules-load.service systemd-udev-trigger.service
Before=docker.service containerd.service nvidia-cdi-refresh.service nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=/bin/sh -c 'for i in $(seq 1 60); do [ -c /dev/nvidia-rs-rmapi-ctl ] && exit 0; sleep 1; done; exit 1'
ExecStart=/usr/local/sbin/nvdriver-bind-dev-nodes --bind
ExecStop=/usr/local/sbin/nvdriver-bind-dev-nodes --unbind

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload 2>/dev/null || true

  # If NVIDIA Container Toolkit's nvidia-cdi-refresh.service is present, ensure the
  # generated CDI spec includes a read-only /dev/char bind mount so NVML inside
  # containers can resolve misc-major nvidia_rs nodes (#159).
  if systemctl list-unit-files nvidia-cdi-refresh.service 2>/dev/null | grep -q nvidia-cdi-refresh; then
    if ! python3 -c 'import yaml' >/dev/null 2>&1; then
      echo "WARN: NVIDIA CDI integration requires PyYAML for python3. Install it and restart nvidia-cdi-refresh.service." >&2
    fi
    sudo install -m 0755 tools/patch_cdi.py /usr/local/sbin/nvdriver-cdi-patch
    sudo install -d -m 0755 /etc/systemd/system/nvidia-cdi-refresh.service.d
    sudo tee /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf >/dev/null <<'EOF'
[Unit]
After=nvdriver-devnodes.service
[Service]
ExecStartPost=-/usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml
EOF
    sudo systemctl daemon-reload 2>/dev/null || true
  fi
fi

# Whether the boot-time binder is armed follows one question: is nvidia_rs
# expected to load at boot? It is under AUTOLOAD=1, and it is on a host that
# manages module loading itself (CONFIGURE_MODPROBE=0), where disabling the
# binder would leave a driver that loads but no /dev/nvidia* nodes for the
# workloads that rely on them. Trial mode loads nvidia_rs for this boot only, so
# nothing would create the control node: the unit would wait 60 s, fail, and
# delay docker, containerd, CDI refresh and nvidia-persistenced that order
# themselves after it. This check runs outside the block above on purpose, so a
# rerun with BIND_DEV_NODES=0 disables a unit an earlier run installed.
if command -v systemctl >/dev/null 2>&1 && [ -e /etc/systemd/system/nvdriver-devnodes.service ]; then
  if [ "$BIND_DEV_NODES" = "1" ] && { [ "$AUTOLOAD" = "1" ] || [ "$CONFIGURE_MODPROBE" = "0" ]; }; then
    sudo systemctl enable nvdriver-devnodes.service 2>/dev/null || true
  else
    sudo systemctl disable nvdriver-devnodes.service 2>/dev/null || true
    if [ "$BIND_DEV_NODES" != "1" ]; then
      echo "note: nvdriver-devnodes.service is disabled (BIND_DEV_NODES=0: no /dev/nvidia* bind mounts at boot)"
    else
      echo "note: nvdriver-devnodes.service is installed but not enabled (AUTOLOAD=0: nvidia_rs does not autoload at boot)"
    fi
  fi
fi

if [ "$HAS_NVDRIVER_TUNE_BIN" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install automatic per-GPU calibrator & fault ratchet (nvdriver-tune.service) =="
  sudo install -m 0755 target/release/nvdriver-tune /usr/local/sbin/nvdriver-tune
  sudo tee /etc/systemd/system/nvdriver-tune.service >/dev/null <<'EOF'
[Unit]
Description=Per-GPU silicon calibrator, profile applier, and fault ratchet for nvidia_rs
ConditionPathIsDirectory=/sys/module/nvidia_rs/parameters
After=systemd-modules-load.service systemd-udev-trigger.service nvdriver-devnodes.service

[Service]
Type=simple
Nice=19
IOSchedulingClass=idle
EnvironmentFile=-/etc/default/nvdriver-tune
ExecStart=/usr/local/sbin/nvdriver-tune watch
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload 2>/dev/null || true
fi
if [ "$AUTO_TUNE_EXPLICIT" = "1" ] || [ -e /etc/systemd/system/nvdriver-tune.service ] || [ -e /etc/default/nvdriver-tune ]; then
  # Under the policy lock, refresh inherited AUTO_TUNE from the saved policy when neither
  # AUTO_TUNE nor NVDRIVER_AUTO_TUNE was explicitly supplied, so a concurrent run's decision wins.
  if [ "$AUTO_TUNE_EXPLICIT" = "0" ] && [ -f /etc/default/nvdriver-tune ]; then
    if saved_auto_tune_disabled; then
      AUTO_TUNE=0
    else
      AUTO_TUNE=1
    fi
  fi
  # Always persist an explicit opt-out (even on a first install with no unit yet) so a later
  # plain reinstall preserves the operator's choice.
  if [ "$AUTO_TUNE_EXPLICIT" = "1" ] || [ ! -f /etc/default/nvdriver-tune ]; then
    sudo mkdir -p /etc/default
    if [ "$AUTO_TUNE" = "1" ]; then
      printf 'NVDRIVER_AUTO_TUNE=1\n' | sudo tee /etc/default/nvdriver-tune >/dev/null
    else
      printf 'NVDRIVER_AUTO_TUNE=0\n' | sudo tee /etc/default/nvdriver-tune >/dev/null
    fi
  fi
  if command -v systemctl >/dev/null 2>&1 && { [ -e /etc/systemd/system/nvdriver-tune.service ] || systemctl is-active --quiet nvdriver-tune.service 2>/dev/null; }; then
    if [ "$AUTO_TUNE" = "1" ] && { [ "$AUTOLOAD" = "1" ] || [ "$CONFIGURE_MODPROBE" = "0" ]; }; then
      sudo systemctl enable nvdriver-tune.service 2>/dev/null || true
    else
      if [ "$AUTO_TUNE" != "1" ]; then
        sudo systemctl stop nvdriver-tune.service 2>/dev/null || true
        if systemctl is-active --quiet nvdriver-tune.service 2>/dev/null; then
          echo "ABORT: failed to stop running nvdriver-tune.service under AUTO_TUNE=0; stop it before continuing." >&2
          exit 1
        fi
      fi
      if [ -e /etc/systemd/system/nvdriver-tune.service ]; then
        if sudo systemctl disable nvdriver-tune.service 2>/dev/null &&
           ! systemctl is-enabled --quiet nvdriver-tune.service 2>/dev/null; then
          if [ "$AUTO_TUNE" != "1" ]; then
            echo "note: nvdriver-tune.service is stopped and disabled (AUTO_TUNE=0)"
          else
            echo "note: nvdriver-tune.service is installed but not enabled (AUTOLOAD=0: trial boot)"
          fi
        elif [ "$AUTO_TUNE" != "1" ]; then
          echo "ABORT: failed to disable existing nvdriver-tune.service under AUTO_TUNE=0; stop and remove it before continuing." >&2
          exit 1
        else
          echo "WARN: failed to disable nvdriver-tune.service; check 'systemctl is-enabled nvdriver-tune.service'." >&2
        fi
      fi
    fi
  fi
fi

release_policy_lock

echo "== reload =="
# shellcheck disable=SC2086
sudo modprobe nvidia_rs $MODPROBE_ARGS
if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
  if [ "$HAS_MODESET_KO" = "1" ]; then
    sudo modprobe nvidia_rs_modeset
  fi
  if [ "$HAS_DRM_KO" = "1" ]; then
    sudo modprobe nvidia_rs_drm modeset=1
  fi
fi
if [ "$BUILD_BRIDGES" = "1" ]; then
  sudo modprobe nvidia_rs_uvm_bridge || true
  sudo modprobe nvidia_rs_modeset_bridge || true
fi
if [ "$BIND_DEV_NODES" = "1" ]; then
  if [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; then
    # bind_dev_nodes.sh refuses to cover the stock driver's nodes; failing here under set -e would skip
    # the verify step after the host configuration above has already been written.
    if [ "$AUTOLOAD" = "1" ]; then
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now; nvdriver-devnodes.service binds them on the next boot, once the blacklist keeps stock nvidia out." >&2
    elif [ "$CONFIGURE_MODPROBE" = "0" ]; then
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now; nvdriver-devnodes.service binds them at boot once the module loading you manage yourself keeps stock nvidia out." >&2
    else
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now, and nvdriver-devnodes.service is not enabled (AUTOLOAD=0 does not autoload nvidia_rs at boot)." >&2
      echo "      Rerun with AUTOLOAD=1 to take over at boot, or with BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0 on a host that keeps stock nvidia for another GPU." >&2
    fi
  else
    sudo bash tools/bind_dev_nodes.sh --bind
  fi
fi

echo "== verify =="
loaded=$(modinfo -n nvidia_rs)
built_src=$(modinfo -F srcversion kernel-open/nvidia_rs.ko)
loaded_src=$(cat /sys/module/nvidia_rs/srcversion 2>/dev/null || true)
echo "module file: $loaded"
echo "built srcversion: $built_src, loaded: $loaded_src"
[ -n "$loaded_src" ] && [ "$built_src" = "$loaded_src" ] || {
  echo "ABORT: loaded nvidia_rs srcversion differs from freshly built module" >&2
  exit 1
}
echo "nvdriver installed and verified."
if [ "$PERSISTENCED_WAS_ACTIVE" = "1" ]; then
  sudo systemctl start nvidia-persistenced 2>/dev/null || echo "WARN: nvidia-persistenced did not restart; check 'systemctl status nvidia-persistenced'." >&2
fi
if [ -e /etc/systemd/system/nvdriver-tune.service ] && command -v systemctl >/dev/null 2>&1; then
  # Re-check the persisted operator policy under the policy lock so an earlier opted-in
  # install cannot start nvdriver-tune after a later AUTO_TUNE=0 / NVDRIVER_AUTO_TUNE=0 run,
  # and match the AUTOLOAD=1 || CONFIGURE_MODPROBE=0 enable gate so AUTOLOAD=0 trial installs
  # never start calibration right away.
  acquire_policy_lock
  if [ "$AUTO_TUNE" = "1" ] && { [ "$AUTOLOAD" = "1" ] || [ "$CONFIGURE_MODPROBE" = "0" ]; } && ! saved_auto_tune_disabled && [ -e /etc/systemd/system/nvdriver-tune.service ]; then
    sudo systemctl start nvdriver-tune.service 2>/dev/null || true
  fi
  release_policy_lock
fi

install_volta_forever
