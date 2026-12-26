# Native Arch Linux module archives

From an isolated checkout on Arch Linux x86_64, install the matching `linux` and
`linux-headers` packages plus the project's normal build prerequisites, `kmod`,
and `zstd`. Run:

```sh
MAKEFLAGS=-j2 bash packaging/arch/build-release.sh v0.4.0 /path/to/output
```

The script uses the installed headers rather than the running kernel's version.
It runs the normal `make modules` audit, checks each module in the canonical
`dkms.conf` inventory against the selected kernel release, and writes a
compressed archive and SHA-256 checksum into the output directory. It refuses to
replace an existing archive. The archive records the exact Arch `linux` package
version and kernel ABI; consumers must match both.

This is a build artifact, not an installation or full AUR recipe. It contains
only the native `nvidia_rs*` modules and licensing files, not the stock-name
presence shims, firmware, proprietary userspace, modprobe/initramfs policy, or
device rules. It neither installs nor loads kernel modules.
