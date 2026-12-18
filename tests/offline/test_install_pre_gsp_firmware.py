"""Exercise installer configuration and pre-GSP firmware staging in a private namespace."""
from pathlib import Path
import hashlib
import lzma
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[2]
PACKS = ("gv100.fw", "gm20x.fw", "gp100.fw", "gp10x.fw")
FIRMWARE = Path("nvidia-rs/580.178.04")
STAGED = Path("target/firmware") / FIRMWARE
RM_OBJECT = Path("nvidia-580.178.04/nvidia/nv-kernel.o_binary")

GM20X_REQUIRED_RECORDS = [
    (0x11482b8, 0, 0),
    (0x1148ac8, 0, 0),
    (0x11492f0, 0, 0),
    (0x11493f8, 0, 0),
    (0x1149c80, 0, 0),
    (0x114a478, 0, 0),
    (0x114a568, 0, 0),
    (0x114b0d8, 0, 0),
    (0x1140001, 0x1140bb8, 0x23),
    (0x1140002, 0x1140bb8, 0x18),
    (0x1140003, 0x1140b70, 0x3b),
    (0x1140004, 0x1140b70, 0x3d),
    (0x1140005, 0x1143790, 0x12),
    (0x1140006, 0x1143790, 0x23),
    (0x1140007, 0x11432b8, 0x23),
    (0x1140008, 0x11432b8, 0x18),
]


GM20X_LEGACY_RECORDS = [
    (0x1140001, 0x1140bb8, 0x23),
    (0x1140002, 0x1140bb8, 0x18),
    (0x1140003, 0x1140b70, 0x3b),
    (0x1140004, 0x1140b70, 0x3d),
    (0x1140007, 0x11432b8, 0x23),
    (0x1140008, 0x11432b8, 0x18),
]


def build_gm20x_pack(records=GM20X_REQUIRED_RECORDS, version=1, empty_descs=(), overrides=None):
    overrides = overrides or {}
    header = b"NVRSFW01" + struct.pack("<II", version, len(records)) + (b"\0" * 32)
    table_end = 48 + len(records) * 64
    table_parts = []
    payload_parts = []
    cur_off = table_end
    for desc, bundle, tag in records:
        if desc in empty_descs:
            payload = b""
            decoded, stored, flags = 0, 0, 0
            rec_off = cur_off
        elif desc in overrides:
            payload, decoded, flags = overrides[desc]
            stored = len(payload)
            rec_off = cur_off
            cur_off += stored
            payload_parts.append(payload)
        else:
            if (bundle, tag) in ((0x1140bb8, 0x18), (0x11432b8, 0x18)):
                # Valid 36-byte ACR header: os_code=[0,16), os_data=[0,0), app_code=[0,0)
                payload = struct.pack("<9I", 0, 16, 0, 0, 0, 0, 0, 0, 0)
            elif (bundle, tag) == (0x1140b70, 0x3b):
                # Valid 4-byte signature patch location at offset 0 (fits in [0,16) os_code)
                payload = struct.pack("<I", 0)
            else:
                payload = b"NVFW" * 4
            decoded, stored, flags = len(payload), len(payload), 0
            rec_off = cur_off
            cur_off += stored
            payload_parts.append(payload)
        digest = hashlib.sha256(payload).digest()
        table_parts.append(
            struct.pack("<8I", desc, bundle, tag, decoded, stored, flags, rec_off, 0) + digest
        )
    return header + b"".join(table_parts) + b"".join(payload_parts)


def staged_pack_bytes(name):
    return build_gm20x_pack() if name == "gm20x.fw" else b"staged"
HOOKS = r"""
make() { :; }
lsmod() { :; }
mokutil() { return 1; }
mountpoint() { return 1; }
systemctl() { return 1; }
modinfo() { echo fixture; }
sudo() {
    case "$1:${!#}" in
        install:/lib/firmware/*|mv:/lib/firmware/*|rm:/lib/firmware/*|mkdir:/lib/firmware/*|cat:/lib/firmware/*) "$@" ;;
        modprobe:*)
            if [ "$2" = nvidia_rs ]; then
                shift 2
                printf '%s\n' "$@" > /work/modprobe-args
            fi ;;
        tee:/etc/modprobe.d/nvdriver.conf)
            mkdir -p /etc/modprobe.d
            printf '%s\n' "write-modprobe" >> /work/order.log
            tee /work/modprobe.conf /etc/modprobe.d/nvdriver.conf > /dev/null ;;
        tee:/etc/modules-load.d/nvdriver.conf)
            mkdir -p /etc/modules-load.d
            printf '%s\n' "write-autoload" >> /work/order.log
            tee /work/modules-load.conf /etc/modules-load.d/nvdriver.conf > /dev/null ;;
        tee:/etc/systemd/system/nvdriver-devnodes.service) mkdir -p /etc/systemd/system && cat > /etc/systemd/system/nvdriver-devnodes.service ;;
        mkdir:*|rm:*)
            printf '%s\n' "$1 ${!#}" >> /work/order.log
            "$@" ;;
        systemctl:*) printf '%s\n' "$*" >>/work/systemctl.log; return 0 ;;
        install:*|depmod:*|bash:--bind|mv:/lib/modules/*) return 0 ;;
        *) echo "unexpected sudo command: $*" >&2; return 98 ;;
    esac
}
"""


class InstallPreGspFirmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise unittest.SkipTest("requires bubblewrap")
        cls.sandbox = [
            bwrap, "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        ]
        probe = subprocess.run([*cls.sandbox, "/usr/bin/true"], capture_output=True, timeout=15)
        if probe.returncode:
            raise unittest.SkipTest("requires unprivileged user namespaces")

    def exercise(self, staged, extract="1", unit_present=False, stale_autoload=False, **settings):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "etc").mkdir()
            if unit_present:
                # A unit left behind by an earlier AUTOLOAD=1 install.
                unit = work / "etc/systemd/system/nvdriver-devnodes.service"
                unit.parent.mkdir(parents=True)
                unit.write_text("[Unit]\nDescription=earlier run\n")
            if stale_autoload:
                # The autoload entry an earlier AUTOLOAD=1 install left behind.
                entry = work / "etc/modules-load.d/nvdriver.conf"
                entry.parent.mkdir(parents=True)
                entry.write_text("nvidia_rs\n")
            shutil.copyfile(ROOT / "install.sh", work / "install.sh")
            (work / "hooks.sh").write_text(HOOKS)
            (work / "sys/module/nvidia_rs").mkdir(parents=True)
            (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
            (work / "firmware").mkdir()
            obj = work / "src" / RM_OBJECT
            obj.parent.mkdir(parents=True)
            obj.touch()
            if staged:
                (work / STAGED).mkdir(parents=True, exist_ok=True)
            for name in staged:
                (work / STAGED / name).write_bytes(staged_pack_bytes(name))
            (work / "tools").mkdir()
            # install.sh sources the AD102 boot-firmware stager (#502); it has its own test (test_stage_ad102.py) and
            # stages nothing for the pre-GSP packs checked here
            (work / "tools/stage_ad102_firmware.sh").write_text("stage_ad102_firmware() { :; }\n")
            extracted_gm20x = build_gm20x_pack() + b"extracted"
            (work / "tools/extract_gv100_firmware.py").write_text(f"""
from pathlib import Path
import sys

with Path("extract-args").open("a") as log:
    print(*sys.argv[1:], file=log)
family = sys.argv[-1]
stage = Path({str(STAGED)!r})
stage.mkdir(parents=True, exist_ok=True)
for name in {PACKS!r} if family == "all" else (f"{{family}}.fw",):
    (stage / name).write_bytes({extracted_gm20x!r} if name == "gm20x.fw" else b"extracted")
""")
            options = []
            for name, value in {"BIND_DEV_NODES": "0", "CONFIGURE_MODPROBE": "0", **settings}.items():
                if value is not None:
                    options.extend(["--setenv", name, value])
            proc = subprocess.run([
                *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                "--ro-bind", str(work / "src"), "/usr/src",
                "--bind", str(work / "etc"), "/etc",
                "--bind", str(work / "firmware"), "/usr/lib/firmware",
                "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", extract,
                "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                *options,
                "/bin/bash", "/work/install.sh",
            ], capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            log = work / "systemctl.log"
            self.last_systemctl = log.read_text().splitlines() if log.exists() else []
            self.last_policy_lock_left = (work / "policy.lock").exists()
            order = work / "order.log"
            self.last_order = order.read_text().splitlines() if order.exists() else []
            etc = work / "etc"
            self.last_etc = {str(path.relative_to(etc)): path.read_text()
                             for path in etc.rglob("*") if path.is_file()}
            args = work / "extract-args"
            installed = {pack.name: pack.read_bytes()
                         for pack in (work / "firmware" / FIRMWARE).glob("*.fw")}
            config = work / "modprobe.conf"
            autoload = work / "modules-load.conf"
            return (args.read_text().splitlines() if args.exists() else [], installed,
                    (work / "modprobe-args").read_text().splitlines(),
                    config.read_text() if config.exists() else None,
                    autoload.read_text() if autoload.exists() else None)

    def assert_extracts_missing_packs(self, staged, families):
        args, installed, _, _, _ = self.exercise(staged)
        self.assertEqual(args, [
            f"--rm-object /usr/src/{RM_OBJECT} --family {family}" for family in families
        ])
        extracted_gm20x = build_gm20x_pack() + b"extracted"
        self.assertEqual(installed, {
            name: staged_pack_bytes(name) if name in staged else (
                extracted_gm20x if name == "gm20x.fw" else b"extracted"
            )
            for name in PACKS
        })

    def test_extracts_when_any_pack_is_missing(self):
        for missing in PACKS:
            with self.subTest(missing=missing):
                self.assert_extracts_missing_packs(
                    [name for name in PACKS if name != missing], [Path(missing).stem]
                )

    def test_extracts_maxwell_and_pascal_when_only_volta_is_staged(self):
        self.assert_extracts_missing_packs(["gv100.fw"], ["gm20x", "gp100", "gp10x"])

    def test_extracts_with_no_staging_directory(self):
        self.assert_extracts_missing_packs([], ["all"])

    def test_skips_extraction_when_all_packs_are_staged(self):
        args, installed, _, _, _ = self.exercise(PACKS)
        self.assertEqual(args, [])
        self.assertEqual(installed, {name: staged_pack_bytes(name) for name in PACKS})

    def test_refreshes_stale_gm20x_pack_missing_gm200_netlist(self):
        valid_pack = build_gm20x_pack()
        uncompressed_mismatch = bytearray(valid_pack)
        # Change only the first record's decoded size from 16 -> 32 while keeping stored=16.
        struct.pack_into("<I", uncompressed_mismatch, 48 + 12, 32)
        corrupted_payload = bytearray(valid_pack)
        corrupted_payload[-1] ^= 0xff
        leading_empty_tagged = build_gm20x_pack(
            [(0x114ffff, 0x1143790, 0x12)] + GM20X_REQUIRED_RECORDS,
            empty_descs=(0x114ffff,),
        )
        cases = (
            (
                "missing_descs",
                build_gm20x_pack([r for r in GM20X_REQUIRED_RECORDS if r[0] != 0x11482b8]),
            ),
            ("bad_magic", b"NOTAPACK" + (b"\0" * 40)),
            ("unsupported_version", build_gm20x_pack(version=2)),
            ("truncated_table", b"NVRSFW01" + struct.pack("<II", 1, 99) + (b"\0" * 32)),
            (
                "missing_pmu_ls_image",
                build_gm20x_pack(
                    [r for r in GM20X_REQUIRED_RECORDS if (r[1], r[2]) != (0x1143790, 0x23)]
                ),
            ),
            (
                "missing_acr_load_image",
                build_gm20x_pack(
                    [r for r in GM20X_REQUIRED_RECORDS if (r[1], r[2]) != (0x11432b8, 0x23)]
                ),
            ),
            (
                "empty_netlist_payload",
                build_gm20x_pack(empty_descs=(0x114b0d8,)),
            ),
            (
                "duplicate_desc",
                build_gm20x_pack(GM20X_REQUIRED_RECORDS + [(0x11482b8, 0, 0)]),
            ),
            (
                "bad_payload_bounds",
                valid_pack[:-2],
            ),
            (
                "uncompressed_size_mismatch",
                bytes(uncompressed_mismatch),
            ),
            (
                "corrupted_payload_sha256",
                bytes(corrupted_payload),
            ),
            (
                "leading_empty_tagged_record",
                leading_empty_tagged,
            ),
            (
                "compressed_short_unload_loc",
                build_gm20x_pack(overrides={0x1140003: (b"X", 4, 1)}),
            ),
            (
                "short_prod_sig_with_valid_dbg_sig",
                build_gm20x_pack(
                    GM20X_REQUIRED_RECORDS + [(0x1140009, 0x1140b70, 0x39)],
                    overrides={0x1140004: (b"1234", 4, 0)},
                ),
            ),
            (
                "short_dbg_sig_with_valid_prod_sig",
                build_gm20x_pack(
                    GM20X_REQUIRED_RECORDS + [(0x1140009, 0x1140b70, 0x39)],
                    overrides={0x1140009: (b"1234", 4, 0)},
                ),
            ),
            (
                "undersized_acr_unload_hdr",
                build_gm20x_pack(overrides={0x1140002: (b"NVFW" * 4, 16, 0)}),
            ),
            (
                "undersized_acr_load_hdr",
                build_gm20x_pack(overrides={0x1140008: (b"NVFW" * 4, 16, 0)}),
            ),
            (
                "oversized_acr_load_hdr",
                build_gm20x_pack(overrides={0x1140008: (struct.pack("<17I", *([0] * 17)), 68, 0)}),
            ),
            (
                "misaligned_acr_unload_hdr",
                build_gm20x_pack(
                    # Keep os_code=[0,16) so signature patch [0,16) stays contained;
                    # misalign os_data=[1,5) within the 16-byte image to isolate alignment.
                    overrides={0x1140002: (struct.pack("<9I", 0, 16, 1, 4, 0, 0, 0, 0, 0), 36, 0)}
                ),
            ),
            (
                "oob_acr_load_hdr",
                build_gm20x_pack(
                    overrides={0x1140008: (struct.pack("<9I", 0, 64, 0, 0, 0, 0, 0, 0, 0), 36, 0)}
                ),
            ),
            (
                "oob_unload_sig_patch_loc",
                build_gm20x_pack(overrides={0x1140003: (struct.pack("<I", 16), 4, 0)}),
            ),
            (
                "corrupt_compressed_record",
                build_gm20x_pack(overrides={0x11482b8: (b"\xff\xff\xff\xff", 16, 1)}),
            ),
            (
                "compressed_decoded_size_mismatch",
                (lambda c: build_gm20x_pack(
                    overrides={0x11482b8: (c.compress(b"A" * 16) + c.flush(), 32, 1)}
                ))(zlib.compressobj(wbits=-15)),
            ),
        )
        for label, bad_gm20x in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                work = Path(td)
                (work / "etc").mkdir()
                shutil.copyfile(ROOT / "install.sh", work / "install.sh")
                (work / "hooks.sh").write_text(HOOKS)
                (work / "sys/module/nvidia_rs").mkdir(parents=True)
                (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
                (work / "firmware").mkdir()
                obj = work / "src" / RM_OBJECT
                obj.parent.mkdir(parents=True)
                obj.touch()
                (work / STAGED).mkdir(parents=True, exist_ok=True)
                for name in PACKS:
                    (work / STAGED / name).write_bytes(staged_pack_bytes(name))
                (work / STAGED / "gm20x.fw").write_bytes(bad_gm20x)
                (work / "tools").mkdir()
                refreshed_gm20x = build_gm20x_pack() + b"refreshed"
                (work / "tools/extract_gv100_firmware.py").write_text(f"""
from pathlib import Path
import sys

with Path("extract-args").open("a") as log:
    print(*sys.argv[1:], file=log)
family = sys.argv[-1]
stage = Path({str(STAGED)!r})
stage.mkdir(parents=True, exist_ok=True)
(stage / f"{{family}}.fw").write_bytes({refreshed_gm20x!r})
""")
                proc = subprocess.run([
                    *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                    "--ro-bind", str(work / "src"), "/usr/src",
                    "--bind", str(work / "etc"), "/etc",
                    "--bind", str(work / "firmware"), "/usr/lib/firmware",
                    "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                    "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                    "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                    "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", "1",
                    "--setenv", "BIND_DEV_NODES", "0", "--setenv", "CONFIGURE_MODPROBE", "0",
                    "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                    "/bin/bash", "/work/install.sh",
                ], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(
                    (work / "extract-args").read_text().splitlines(),
                    [f"--rm-object /usr/src/{RM_OBJECT} --family gm20x"],
                )
                self.assertEqual(
                    (work / "firmware" / FIRMWARE / "gm20x.fw").read_bytes(),
                    refreshed_gm20x,
                )

    def test_stale_gm20x_pack_preserves_existing_valid_installed_pack_on_failed_regen(self):
        good_installed = build_gm20x_pack() + b"known-good-manual"
        stale_cached = build_gm20x_pack(GM20X_LEGACY_RECORDS)
        for label, has_rm_obj in (("no_source", False), ("extractor_fails", True)):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                work = Path(td)
                (work / "etc").mkdir()
                shutil.copyfile(ROOT / "install.sh", work / "install.sh")
                (work / "hooks.sh").write_text(HOOKS)
                (work / "sys/module/nvidia_rs").mkdir(parents=True)
                (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
                (work / "firmware" / FIRMWARE).mkdir(parents=True)
                (work / "firmware" / FIRMWARE / "gm20x.fw").write_bytes(good_installed)
                (work / "src").mkdir()
                if has_rm_obj:
                    obj = work / "src" / RM_OBJECT
                    obj.parent.mkdir(parents=True)
                    obj.touch()
                (work / STAGED).mkdir(parents=True, exist_ok=True)
                for name in PACKS:
                    (work / STAGED / name).write_bytes(staged_pack_bytes(name))
                (work / STAGED / "gm20x.fw").write_bytes(stale_cached)
                (work / "tools").mkdir()
                (work / "tools/extract_gv100_firmware.py").write_text(
                    'from pathlib import Path\n'
                    'import sys\n'
                    'with Path("extract-args").open("a") as log:\n'
                    '    print(*sys.argv[1:], file=log)\n'
                    'sys.exit(1)\n'
                )
                proc = subprocess.run([
                    *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                    "--ro-bind", str(work / "src"), "/usr/src",
                    "--bind", str(work / "etc"), "/etc",
                    "--bind", str(work / "firmware"), "/usr/lib/firmware",
                    "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                    "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                    "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                    "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", "1",
                    "--setenv", "BIND_DEV_NODES", "0", "--setenv", "CONFIGURE_MODPROBE", "0",
                    "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                    "/bin/bash", "/work/install.sh",
                ], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                if has_rm_obj:
                    self.assertEqual(
                        (work / "extract-args").read_text().splitlines(),
                        [f"--rm-object /usr/src/{RM_OBJECT} --family gm20x"],
                    )
                else:
                    self.assertFalse((work / "extract-args").exists())
                self.assertEqual(
                    (work / "firmware" / FIRMWARE / "gm20x.fw").read_bytes(),
                    good_installed,
                )

    def test_extraction_opt_out_still_installs_staged_packs(self):
        args, installed, _, _, _ = self.exercise(["gv100.fw"], extract="0")
        self.assertEqual(args, [])
        self.assertEqual(installed, {"gv100.fw": b"staged"})

    def test_uvm_sysfs_compat_install_options(self):
        cases = (
            ("standalone defaults", None, None, {}, ["uvm_sysfs_compat=1"]),
            ("side by side", "0", "0", {}, []),
            ("without node binding", "0", "1", {}, []),
            ("without modprobe configuration", "1", "0", {}, []),
            ("keep stock loaded", "1", "1", {"UNLOAD_STOCK": "0"}, []),
            ("explicit override", "1", "1", {"MODPROBE_ARGS": "runtime_engines=1 uvm_sysfs_compat=0"},
             ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"]),
        )
        for name, bind_nodes, configure_modprobe, settings, expected in cases:
            with self.subTest(name=name):
                _, _, loaded, config, _ = self.exercise(
                    PACKS, BIND_DEV_NODES=bind_nodes, CONFIGURE_MODPROBE=configure_modprobe, **settings,
                )
                self.assertEqual([arg for arg in loaded if arg.startswith("uvm_sysfs_compat=")], expected)
                if configure_modprobe == "0":
                    self.assertIsNone(config)
                else:
                    self.assertIsNotNone(config)
                    directives = [line.split() for line in config.splitlines()]
                    saved = [words[2:] for words in directives if words[:2] == ["options", "nvidia_rs"]]
                    self.assertEqual(saved, [loaded])

    def test_autoload_is_opt_in(self):
        # Boot autoload and the stock blacklist go together: leaving them on by default
        # boots a driver that has no framebuffer yet with nothing behind it.
        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1")
        self.assertIsNotNone(config)
        self.assertNotIn("blacklist", config)
        self.assertNotIn("install nvidia", config)
        self.assertIsNone(autoload)
        # Trial mode does not autoload nvidia_rs, so the boot-time binder would wait
        # for a control node nobody creates and fail; it must stay disabled.
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1", AUTOLOAD="1")
        self.assertIn("blacklist nvidia\n", config)
        self.assertIn("install nvidia /bin/false\n", config)
        self.assertEqual(autoload.splitlines()[0], "nvidia_rs")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))

        # A rerun with BIND_DEV_NODES=0 installs nothing, but must still disable the unit
        # an earlier opt-in run enabled: at boot it would wait 60 s for a control node
        # that nothing creates and then delay the services ordered after it.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # A host that manages module loading itself (CONFIGURE_MODPROBE=0) keeps the
        # binder: nvidia_rs still loads at boot, and only the unit creates the
        # /dev/nvidia* nodes its workloads open.
        self.exercise(PACKS, CONFIGURE_MODPROBE="0", BIND_DEV_NODES="1")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # Converting a takeover to trial removes the autoload entry before it drops the
        # blacklist: an interrupted conversion then boots with stock still blocked and
        # nothing loading nvidia_rs, which keeps the console. The reverse order would
        # leave nvidia_rs_drm (fbdev=0) able to claim the display ahead of the stock
        # driver that trial mode is supposed to bring back.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", stale_autoload=True)
        self.assertNotIn("modules-load.d/nvdriver.conf", self.last_etc)
        self.assertNotIn("blacklist", self.last_etc["modprobe.d/nvdriver.conf"])
        self.assertLess(self.last_order.index("rm /etc/modules-load.d/nvdriver.conf"),
                        self.last_order.index("write-modprobe"))

        # An all-off rerun writes no configuration file, but the binder reconcile still
        # touches systemd state, so it has to take the same lock an opt-in install does:
        # otherwise its disable can land right after that install enabled the unit.
        self.exercise(PACKS, unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertIn("mkdir /work/policy.lock", self.last_order)
        self.assertFalse(self.last_policy_lock_left)

    def test_gm200_runtime_qualifies_firmware_before_unload(self):
        legacy_only = build_gm20x_pack(GM20X_LEGACY_RECORDS)
        full_pack = build_gm20x_pack()
        hooks_with_live_driver = HOOKS + r"""
lsmod() {
    [ -f /work/unloaded-nvidia ] || printf '%s\n' "nvidia 12345 0"
    [ -f /work/unloaded-nvidia_rs ] || printf '%s\n' "nvidia_rs 12345 0"
}
"""
        def run_gm200(
            staged_gm20x,
            installed_gm20x=None,
            installed_suffix="",
            installed_plain_gm20x=None,
            installed_plain_is_dir=False,
            shadow_gm20x=None,
            shadow_suffix="",
            shadow_plain_is_dir=False,
            modprobe_args=None,
            modprobe_conf=None,
            run_modprobe_conf=None,
            kconfig_text=None,
        ):
            with tempfile.TemporaryDirectory() as td:
                work = Path(td)
                (work / "etc").mkdir()
                (work / "run").mkdir()
                if modprobe_conf is not None:
                    (work / "etc/modprobe.d").mkdir(parents=True, exist_ok=True)
                    (work / "etc/modprobe.d/host.conf").write_text(modprobe_conf)
                if run_modprobe_conf is not None:
                    (work / "run/modprobe.d").mkdir(parents=True, exist_ok=True)
                    (work / "run/modprobe.d/host.conf").write_text(run_modprobe_conf)
                shutil.copyfile(ROOT / "install.sh", work / "install.sh")
                # Record any rmmod or unbind invocation so we can prove unload never ran on abort.
                custom_hooks = hooks_with_live_driver.replace(
                    'install:*|depmod:*|bash:--bind|mv:/lib/modules/*) return 0 ;;',
                    'rmmod:*) printf "%s\\n" "$*" >> /work/unload.log; touch "/work/unloaded-$2"; return 0 ;;\n'
                    '        tee:/sys/bus/pci/drivers/nvidia_rs/unbind) printf "%s\\n" "$*" >> /work/unload.log; return 0 ;;\n'
                    '        install:*|depmod:*|bash:--bind|mv:/lib/modules/*) return 0 ;;',
                )
                (work / "hooks.sh").write_text(custom_hooks)
                (work / "sys/module/nvidia_rs").mkdir(parents=True)
                (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
                gm200_dev = work / "sys/bus/pci/devices/0000:08:00.0"
                gm200_dev.mkdir(parents=True)
                (gm200_dev / "vendor").write_text("0x10de\n")
                (gm200_dev / "device").write_text("0x17c8\n")
                (gm200_dev / "class").write_text("0x030000\n")
                drv_dir = work / "sys/bus/pci/drivers/nvidia_rs"
                drv_dir.mkdir(parents=True)
                (drv_dir / "0000:08:00.0").symlink_to("../../devices/0000:08:00.0")
                (work / "firmware").mkdir()
                if installed_gm20x is not None:
                    (work / "firmware" / FIRMWARE).mkdir(parents=True, exist_ok=True)
                    (work / "firmware" / FIRMWARE / f"gm20x.fw{installed_suffix}").write_bytes(installed_gm20x)
                if installed_plain_gm20x is not None:
                    (work / "firmware" / FIRMWARE).mkdir(parents=True, exist_ok=True)
                    (work / "firmware" / FIRMWARE / "gm20x.fw").write_bytes(installed_plain_gm20x)
                if installed_plain_is_dir:
                    (work / "firmware" / FIRMWARE / "gm20x.fw").mkdir(parents=True, exist_ok=True)
                if shadow_gm20x is not None:
                    shadow_dir = work / "firmware/updates" / FIRMWARE
                    shadow_dir.mkdir(parents=True, exist_ok=True)
                    (shadow_dir / f"gm20x.fw{shadow_suffix}").write_bytes(shadow_gm20x)
                if shadow_plain_is_dir:
                    (work / "firmware/updates" / FIRMWARE / "gm20x.fw").mkdir(parents=True, exist_ok=True)
                (work / "src").mkdir()
                if staged_gm20x is not None:
                    (work / STAGED).mkdir(parents=True, exist_ok=True)
                    (work / STAGED / "gm20x.fw").write_bytes(staged_gm20x)
                env_extra = []
                if modprobe_args is not None:
                    env_extra.extend(["--setenv", "MODPROBE_ARGS", modprobe_args])
                if kconfig_text is not None:
                    (work / "kconfig").write_text(kconfig_text)
                    env_extra.extend(["--setenv", "NVDRIVER_KCONFIG", "/work/kconfig"])
                else:
                    env_extra.extend(["--setenv", "NVDRIVER_KCONFIG", "/work/no-such-kconfig"])
                proc = subprocess.run([
                    *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                    "--ro-bind", str(work / "src"), "/usr/src",
                    "--bind", str(work / "etc"), "/etc",
                    "--bind", str(work / "run"), "/run",
                    "--bind", str(work / "firmware"), "/usr/lib/firmware",
                    "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                    "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                    "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                    "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", "0",
                    "--setenv", "BIND_DEV_NODES", "0", "--setenv", "CONFIGURE_MODPROBE", "0",
                    "--setenv", "UNLOAD_STOCK", "1",
                    "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                    *env_extra,
                    "/bin/bash", "/work/install.sh",
                ], capture_output=True, text=True, timeout=15)
                unload_log = (work / "unload.log").read_text().splitlines() if (work / "unload.log").exists() else []
                systemctl_log = (work / "systemctl.log").read_text().splitlines() if (work / "systemctl.log").exists() else []
                installed_path = work / "firmware" / FIRMWARE / "gm20x.fw"
                installed_after = installed_path.read_bytes() if installed_path.is_file() else None
                comp_after = None
                if installed_suffix:
                    comp_path = work / "firmware" / FIRMWARE / f"gm20x.fw{installed_suffix}"
                    comp_after = comp_path.read_bytes() if comp_path.exists() else None
                lock_left = (work / "policy.lock").exists()
                temp_left = list((work / "firmware").glob(".nvdriver-gm20x.fw.tmp.*"))
                return proc, unload_log, systemctl_log, installed_after, comp_after, lock_left, temp_left

        # 1. Missing or legacy-only pack with runtime_engines=1 (explicit or omitted default) aborts BEFORE unloading/unbinding.
        for label, staged, margs, mconf in (
            ("missing", None, None, None),
            ("legacy_only", legacy_only, None, None),
            ("corrupt", b"bad", None, None),
            ("omitted_runtime_engines_defaults_on", None, "pci_target=*", None),
            ("explicit_bdf_match", None, "pci_target=0000:08:00.0", None),
            ("continued_modprobe_d_reenables_runtime", None, "pci_target=*", "options nvidia_rs bringup=3 \\\n bringup=0\n"),
        ):
            with self.subTest(abort_case=label):
                proc, unload_log, systemctl_log, installed_after, _, lock_left, temp_left = run_gm200(
                    staged, modprobe_args=margs, modprobe_conf=mconf
                )
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("ABORT: GM200 GPU detected with runtime_engines=1", proc.stderr)
                self.assertEqual(unload_log, [], "running driver must not be unloaded on failed qualification")
                self.assertEqual(systemctl_log, [], "services must not be stopped on failed qualification")
                self.assertIsNone(installed_after, "invalid/legacy pack must not be published")
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [], "private staging snapshot must be cleaned up on abort")

        # 1b. Invalid runtime_engines or invalid base-0 uint bringup values abort BEFORE unloading/stopping services.
        for label, margs, expected_err in (
            ("invalid_runtime_engines", "runtime_engines=maybe pci_target=*", "ABORT: invalid runtime_engines value 'maybe'"),
            ("invalid_octal_bringup_08", "bringup=08 pci_target=*", "ABORT: invalid bringup value '08'"),
            ("overflow_bringup", "bringup=4294967296 pci_target=*", "ABORT: invalid bringup value '4294967296'"),
        ):
            with self.subTest(bad_opt=label):
                proc, unload_log, systemctl_log, installed_after, _, lock_left, temp_left = run_gm200(
                    full_pack, modprobe_args=margs
                )
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn(expected_err, proc.stderr)
                self.assertEqual(unload_log, [])
                self.assertEqual(systemctl_log, [])
                self.assertIsNone(installed_after)
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [])

        # 1c. Unsupported compressed firmware (unknown kconfig, XZ CRC64, unsized Zstd frame carrying
        #     valid full_pack, or plain legacy beating higher-dir .xz) aborts BEFORE unloading.
        full_xz_crc32 = lzma.compress(full_pack, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32)
        full_xz_crc64 = lzma.compress(full_pack, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64)
        kcfg_xz_zst = "CONFIG_FW_LOADER_COMPRESS_XZ=y\nCONFIG_FW_LOADER_COMPRESS_ZSTD=y\n"
        kcfg_zst_only = "CONFIG_FW_LOADER_COMPRESS_ZSTD=y\n"
        try:
            from compression import zstd as _py_zstd
            full_zst_sized = _py_zstd.compress(full_pack)
            _zc = _py_zstd.ZstdCompressor()
            full_zst_unsized = _zc.compress(full_pack) + _zc.flush()
            has_py_zstd = True
        except ImportError:
            full_zst_sized = None
            full_zst_unsized = b"\x28\xb5\x2f\xfd\x00\x00\x01\x00\x00"
            has_py_zstd = False
        for label, kwargs in (
            ("xz_with_unknown_kconfig", dict(staged_gm20x=None, installed_gm20x=full_xz_crc32, installed_suffix=".xz")),
            ("xz_crc64_rejected", dict(staged_gm20x=None, installed_gm20x=full_xz_crc64, installed_suffix=".xz", kconfig_text=kcfg_xz_zst)),
            ("zst_without_content_size_rejected", dict(staged_gm20x=None, installed_gm20x=full_zst_unsized, installed_suffix=".zst", kconfig_text=kcfg_xz_zst)),
            ("plain_legacy_beats_updates_xz", dict(staged_gm20x=None, installed_plain_gm20x=legacy_only, shadow_gm20x=full_xz_crc32, shadow_suffix=".xz", kconfig_text=kcfg_xz_zst)),
            ("plain_dir_terminates_before_xz", dict(staged_gm20x=None, installed_plain_is_dir=True, installed_gm20x=full_xz_crc32, installed_suffix=".xz", kconfig_text=kcfg_xz_zst)),
        ):
            with self.subTest(compress_reject=label):
                proc, unload_log, systemctl_log, _, _, lock_left, temp_left = run_gm200(**kwargs)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(unload_log, [])
                self.assertEqual(systemctl_log, [])
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [])

        # 2. Higher-precedence shadowing invalid pack (plain or kernel-enabled compressed) aborts BEFORE unloading.
        for label, staged, shadow_bytes, suffix, kcfg in (
            ("plain_shadow", full_pack, legacy_only, "", None),
            ("xz_shadow_when_no_plain", None, lzma.compress(legacy_only, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32), ".xz", kcfg_xz_zst),
        ):
            with self.subTest(shadow_case=label):
                proc, unload_log, systemctl_log, installed_after, _, lock_left, temp_left = run_gm200(
                    staged, shadow_gm20x=shadow_bytes, shadow_suffix=suffix, kconfig_text=kcfg
                )
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("shadows /lib/firmware/nvidia-rs/580.178.04/gm20x.fw", proc.stderr)
                self.assertEqual(unload_log, [])
                self.assertEqual(systemctl_log, [])
                self.assertIsNone(installed_after)
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [])

        # 3. Modes that do not start GM200 runtime (CLI, /etc/modprobe.d, or /run/modprobe.d)
        #    proceed without requiring a full pack and exercise the unbind + rmmod path.
        for label, margs, mconf, rmconf in (
            ("runtime_engines_0", "runtime_engines=0 pci_target=*", None, None),
            ("runtime_engines_f", "runtime_engines=f pci_target=*", None, None),
            ("empty_pci_target", "runtime_engines=1 pci_target=", None, None),
            ("bringup_level_nonzero", "bringup=3 pci_target=*", None, None),
            ("bringup_plus_one", "bringup=+1 pci_target=*", None, None),
            ("bringup_zero_padded_hex", "bringup=0x00000000000000001 pci_target=*", None, None),
            ("bringup_zero_padded_octal", "bringup=000000000000000000001 pci_target=*", None, None),
            ("other_bdf", "runtime_engines=1 pci_target=0000:01:00.0", None, None),
            ("host_modprobe_d_bringup", "pci_target=*", "options nvidia_rs bringup=3\n", None),
            ("host_modprobe_d_continued_disables_runtime", "pci_target=*", "options nvidia_rs bringup=0 \\\n bringup=3\n", None),
            ("host_modprobe_d_rt0", "pci_target=*", "options nvidia_rs runtime_engines=0\n", None),
            ("run_modprobe_d_rt0", "pci_target=*", None, "options nvidia_rs runtime_engines=0\n"),
        ):
            with self.subTest(exempt_case=label):
                proc, unload_log, _, _, _, lock_left, temp_left = run_gm200(
                    None, modprobe_args=margs, modprobe_conf=mconf, run_modprobe_conf=rmconf
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("tee /sys/bus/pci/drivers/nvidia_rs/unbind", unload_log)
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [])

        # 4. Valid full pack (plain staged, compressed raw-DEFLATE record, installed plain, or
        #    installed .xz CRC32 with kernel support) passes qualification and survives installation.
        comp = zlib.compressobj(wbits=-15)
        deflated_16 = comp.compress(b"NVFW" * 4) + comp.flush()
        full_with_deflate = build_gm20x_pack(overrides={0x11482b8: (deflated_16, 16, 1)})
        ok_cases = [
            ("staged_full", full_pack, None, "", None, full_pack, None),
            ("staged_full_zst_only_kconfig", full_pack, None, "", kcfg_zst_only, full_pack, None),
            ("staged_full_deflate", full_with_deflate, None, "", None, full_with_deflate, None),
            ("installed_full", legacy_only, full_pack, "", None, full_pack, None),
            ("installed_full_xz_crc32_survives_and_not_shadowed", legacy_only, full_xz_crc32, ".xz", kcfg_xz_zst, None, full_xz_crc32),
        ]
        if has_py_zstd:
            ok_cases.append(
                ("installed_full_zst_sized_control", legacy_only, full_zst_sized, ".zst", kcfg_zst_only, None, full_zst_sized)
            )
        for label, staged, installed, isuf, kcfg, expect_plain, expect_comp in ok_cases:
            with self.subTest(ok_case=label):
                proc, unload_log, _, installed_after, comp_after, lock_left, temp_left = run_gm200(
                    staged, installed_gm20x=installed, installed_suffix=isuf, kconfig_text=kcfg
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("tee /sys/bus/pci/drivers/nvidia_rs/unbind", unload_log)
                self.assertEqual(installed_after, expect_plain)
                if expect_comp is not None:
                    self.assertEqual(comp_after, expect_comp)
                self.assertFalse(lock_left)
                self.assertEqual(temp_left, [])

        # 4b. A non-regular directory in updates/ is skipped within the plain pass when a
        #     valid regular plain pack exists in /lib/firmware.
        proc, unload_log, _, installed_after, _, lock_left, temp_left = run_gm200(
            None, installed_gm20x=full_pack, shadow_plain_is_dir=True
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("tee /sys/bus/pci/drivers/nvidia_rs/unbind", unload_log)
        self.assertEqual(installed_after, full_pack)
        self.assertFalse(lock_left)
        self.assertEqual(temp_left, [])

        # 4c. An earlier directory in updates/ followed by absent plain /lib/firmware falls
        #     through to a valid /lib/firmware .xz pack (Linux overwrites rc with final -ENOENT),
        #     and legacy staging must NOT publish a shadowing plain file over the full .xz pack.
        proc, unload_log, _, installed_after, comp_after, lock_left, temp_left = run_gm200(
            legacy_only,
            installed_gm20x=full_xz_crc32,
            installed_suffix=".xz",
            shadow_plain_is_dir=True,
            kconfig_text=kcfg_xz_zst,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("tee /sys/bus/pci/drivers/nvidia_rs/unbind", unload_log)
        self.assertIsNone(installed_after)
        self.assertEqual(comp_after, full_xz_crc32)
        self.assertFalse(lock_left)
        self.assertEqual(temp_left, [])


if __name__ == "__main__":
    unittest.main()
