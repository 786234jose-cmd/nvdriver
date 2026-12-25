#!/bin/bash
# Present nvdriver's device nodes under the names unmodified libcuda/NVML
# expect (/dev/nvidiactl, /dev/nvidiaN, /dev/nvidia-uvm, /dev/char/195:*), with
# readable /sys/module/{nvidia,nvidia_uvm}/initstate and a masked nvidia-modprobe.
# Idempotent; re-run after every module reload.
set -u
# Take the GPU back if the stock module grabbed it first (udev loads nvidia-drm
# and nvidia as a dependency before systemd-modules-load runs nvidia_rs).
# Targets are the module's own pci_target BDFs when it names them; '*' means
# every NVIDIA display function on the bus; an explicitly empty parameter opts out.
targets=
pt_file=/sys/module/nvidia_rs/parameters/pci_target
if [ -r "$pt_file" ]; then
  pt=$(cat "$pt_file" 2>/dev/null) || { echo "nvidia-rs: cannot read $pt_file" >&2; exit 1; }
  if [ -z "$pt" ]; then
    exit 0
  elif [ "$pt" = "*" ]; then
    for d in /sys/bus/pci/devices/*; do
      [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
      case "$(cat "$d/class" 2>/dev/null)" in 0x03*) ;; *) continue;; esac
      targets="$targets ${d##*/}"
    done
  else
    targets=$(printf '%s\n' "$pt" | tr ',[:space:]' ' ')
  fi
else
  echo "nvidia-rs: $pt_file unreadable (module not loaded?)" >&2
  exit 1
fi
takeover=
set -f
for bdf in $targets; do
  drv=$(readlink -f "/sys/bus/pci/devices/$bdf/driver" 2>/dev/null)
  [ "${drv##*/}" = nvidia_rs ] || { takeover=1; break; }
done
if [ -n "$takeover" ]; then
  umount -R /sys/module 2>/dev/null || true
  for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia_peermem nvidia; do
    modprobe -r "$m" 2>/dev/null || true
  done
  modprobe -r nvidia_rs 2>/dev/null || true
  modprobe nvidia_rs
  for bdf in $targets; do echo "$bdf" > /sys/bus/pci/drivers/nvidia_rs/bind 2>/dev/null || true; done
fi
set +f
CTL=/dev/nvidia-rs-rmapi-ctl
UVM=/dev/nvidia-rs-uvm
# The udev rule drops this marker right before restarting the service: the node
# may appear later, so an absent control node must not fail the udev job, while
# a boot or manual run must fail.
udev=
if [ -e /run/nvdriver-udev ]; then
  [ -n "$(find /run/nvdriver-udev -mmin -1 2>/dev/null)" ] && udev=1
  rm -f /run/nvdriver-udev
fi
for _ in $(seq 1 100); do [ -e "$CTL" ] && break; sleep 0.1; done
[ -e "$CTL" ] || {
  echo "nvidia-rs-rmapi-ctl absent" >&2
  [ -n "$udev" ] && exit 0
  exit 1
}
# The control node is registered before the UVM node and before the PCI driver
# probes the GPUs, and the udev rule fires on the control node: wait for the
# nodes the aliases below are made from instead of symlinking what exists yet.
want=0
set -f
for bdf in $targets; do want=$((want+1)); done
set +f
have=0
for _ in $(seq 1 150); do
  have=0
  for n in /dev/nvidia-rs-rmapi-gpu*; do [ -e "$n" ] && have=$((have+1)); done
  [ -e "$UVM" ] && [ "$have" -ge "$want" ] && break
  sleep 0.1
done
if [ ! -e "$UVM" ] || [ "$have" -lt "$want" ]; then
  echo "nvidia-rs: uvm=$([ -e "$UVM" ] && echo present || echo absent), gpu nodes $have/$want" >&2
fi

chmod 0666 "$CTL" 2>/dev/null || true
[ -e "$UVM" ] && chmod 0666 "$UVM"
ln -sfn nvidia-rs-rmapi-ctl /dev/nvidiactl
[ -e "$UVM" ] && ln -sfn nvidia-rs-uvm /dev/nvidia-uvm

rm -f /dev/nvidia[0-9]* /dev/char/195:[0-9]*
mkdir -p /dev/char
i=0
while IFS= read -r n; do
  [ -e "$n" ] || continue
  chmod 0666 "$n" 2>/dev/null || true
  ln -sfn "$(basename "$n")" "/dev/nvidia$i"
  ln -sfn "../nvidia$i" "/dev/char/195:$i"
  i=$((i+1))
done < <(printf '%s\n' /dev/nvidia-rs-rmapi-gpu* | sort -V)
ln -sfn ../nvidiactl /dev/char/195:255

# libcuda tests access(/sys/module/{nvidia,nvidia_uvm}/initstate). sysfs cannot
# mkdir, so cover /sys/module with a staged tree. A plain reference bind of the
# real sysfs (sysmodule-orig) lets every run refresh the per-entry binds, whose
# source dentry changes on every module reload.
stage=/run/nvdriver-stage/sysmodule
origroot=/run/nvdriver-stage/sysfs
mkdir -p "$origroot"
mountpoint -q "$origroot" || mount -t sysfs sysfs "$origroot"
orig="$origroot/module"
if [ ! -e /sys/module/.nvdriver-cover ]; then
  mkdir -p "$stage"
  touch "$stage/.nvdriver-cover"
  mount --rbind "$stage" /sys/module
fi
for e in "$orig"/*; do
  b=$(basename "$e")
  case "$b" in nvidia|nvidia_uvm) continue;; esac
  dest="$stage/$b"
  if [ -L "$dest" ]; then
    echo "nvidia-rs: refusing symlink mount target $dest" >&2
    continue
  fi
  while mountpoint -q "$dest"; do
    umount "$dest" || continue 2
  done
  if [ -d "$e" ]; then
    mkdir -p "$dest" || continue
  elif [ -f "$e" ]; then
    # Earlier versions created an empty directory for files such as compression.
    if [ -d "$dest" ]; then
      rmdir "$dest" || continue
    fi
    if [ ! -e "$dest" ]; then
      touch "$dest" || continue
    elif [ ! -f "$dest" ]; then
      echo "nvidia-rs: expected a regular file mount target at $dest" >&2
      continue
    fi
  else
    continue
  fi
  # A module can unload during refresh. Report the bind failure and continue.
  mount --bind "$e" "$dest" || true
done
for m in nvidia nvidia_uvm; do
  mkdir -p "$stage/$m"
  tmp="$stage/$m/.initstate.tmp.$$"
  if printf 'live\n' > "$tmp" && chmod 0444 "$tmp"; then
    mv -f "$tmp" "$stage/$m/initstate" || rm -f "$tmp"
  else
    rm -f "$tmp"
  fi
done

if [ -e /usr/bin/nvidia-modprobe ] && [ -e /etc/nvdriver/nvidia-modprobe.mask ]; then
  mountpoint -q /usr/bin/nvidia-modprobe || mount --bind /etc/nvdriver/nvidia-modprobe.mask /usr/bin/nvidia-modprobe
fi

restorecon -F /dev/nvidia-rs-rmapi-ctl /dev/nvidia-rs-uvm /dev/nvidia-rs-rmapi-gpu* \
  /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia[0-9]* /dev/char/195:* 2>/dev/null || true
