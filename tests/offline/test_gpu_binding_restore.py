#!/usr/bin/env python3
"""Offline checks for releasing an idle GPU and restoring one without unloading a peer."""

import contextlib
import fcntl
import functools
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/vm"))

import gpu_binding
import probe_fb_stats
import run_vfio_guest


class RestoreTargetTests(unittest.TestCase):
    target = "0000:01:00.0"
    peer = "0000:02:00.0"
    extra = "0000:04:00.0"

    def run_restore(self, target_driver, peer_driver, peer_class="0x030200", module_loaded=True,
                    dma_pinned=False, pin_survives_unbind=False, bdfs=None, extra=None, fail=(),
                    rmmod_timeout=False, dirty=None, action="restore", options=(), lock_busy=0, taken_by=None,
                    in_rmmod=None):
        """dma_pinned: rmmod fails while a GPU is still bound to nvidia_rs, as when the driver
        has enabled DMA ("DMA ownership pins nvidia_rs; unbind this GPU before unloading").
        pin_survives_unbind: rmmod fails even after the unbind (retained DMA keeps the pin).
        bdfs: the GPUs named on the command line (default: only the target).
        fail: (driver, "bind" or "unbind", GPU) writes that raise OSError.
        rmmod_timeout: rmmod does not return in time and the module stays loaded.
        dirty: the GPU that a run of dual_gpu_parity.py in this boot has marked.
        lock_busy: seconds until another tool gives the lock of the host back. self.waited are the seconds that
        main() slept, self.lock_free tells if the lock is free afterwards, self.stderr is what main() said there.
        taken_by: the driver that the other tool binds to the target before it gives the lock back.
        in_rmmod: called with the directory of the marks and the arguments of subprocess.run()."""
        bdfs = bdfs or [self.target]
        self.unbinds = 0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            devices = root / "devices"
            stock = root / "drivers/nvidia"
            replacement = root / "drivers/nvidia_rs"
            module = root / "module/nvidia_rs"
            for path in (devices, stock, replacement):
                path.mkdir(parents=True)
            if dirty:
                (root / f"nv-rs-dirty-{dirty}").touch()
            if module_loaded:
                module.mkdir(parents=True)
            drivers = {"nvidia": stock, "nvidia_rs": replacement, "vfio-pci": root / "drivers/vfio-pci"}

            def add_gpu(bdf, name, device_class="0x030200"):
                driver = drivers.get(name)
                device = devices / bdf
                device.mkdir()
                (device / "vendor").write_text("0x10de\n")
                (device / "class").write_text(device_class + "\n")
                if driver is not None:
                    driver.mkdir(parents=True, exist_ok=True)
                    (device / "driver").symlink_to(driver)
                    (driver / bdf).symlink_to(device)

            if target_driver != "missing":
                add_gpu(self.target, target_driver)
            if peer_driver is not None:
                add_gpu(self.peer, peer_driver, peer_class)

            if extra is not None:
                add_gpu(self.extra, extra)

            def bind(path, bdf):
                self.assertIn(bdf, bdfs)
                if (path.parent.name, path.name, bdf) in fail:
                    raise OSError(19, "No such device")
                if path == replacement / "unbind":
                    self.unbinds += 1
                    (devices / bdf / "driver").unlink()
                    (replacement / bdf).unlink()
                    return
                self.assertEqual(path, stock / "bind")
                (devices / bdf / "driver").symlink_to(stock)

            def unload(cmd, **_kwargs):
                self.assertEqual(cmd, ["rmmod", "nvidia_rs"])
                if in_rmmod:
                    in_rmmod(root, _kwargs)
                if rmmod_timeout:
                    raise subprocess.TimeoutExpired(cmd, 120)
                if pin_survives_unbind or (dma_pinned and any(replacement.iterdir())):
                    return subprocess.CompletedProcess(
                        cmd, 1, "", "rmmod: ERROR: Module nvidia_rs is in use")
                for entry in replacement.iterdir():
                    (devices / entry.name / "driver").unlink()
                    entry.unlink()
                module.rmdir()  # a successful rmmod removes /sys/module/nvidia_rs
                return subprocess.CompletedProcess(cmd, 0, "", "")

            def lock_is_free():
                with open(root / "lock", "a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return False
                    return True

            other_tool = open(root / "lock", "a")
            self.addCleanup(other_tool.close)
            if lock_busy:
                fcntl.flock(other_tool, fcntl.LOCK_EX)
            self.waited = 0

            def sleep(seconds):
                self.waited += seconds
                if self.waited == lock_busy and taken_by:
                    if target_driver:
                        (drivers[target_driver] / self.target).unlink()
                        (devices / self.target / "driver").unlink()
                    (devices / self.target / "driver").symlink_to(drivers[taken_by])
                    (drivers[taken_by] / self.target).symlink_to(devices / self.target)
                if self.waited >= lock_busy:
                    fcntl.flock(other_tool, fcntl.LOCK_UN)

            with (mock.patch.multiple(gpu_binding, DEVICES=devices, ORIGINAL=stock, HOST_LOCK=root / "lock",
                                      REPLACEMENT=module, RUN_DIR=root, OLD_MARK_DIR=root,
                                      time=SimpleNamespace(sleep=sleep, monotonic=lambda: self.waited)),
                  mock.patch.object(gpu_binding.os, "geteuid", return_value=0),
                  mock.patch.object(gpu_binding, "blocked_nvidia_task", return_value=None),
                  mock.patch.object(gpu_binding, "smi_row", return_value={"memory_used_mib": 0}),
                  mock.patch.object(gpu_binding.subprocess, "run", side_effect=unload) as rmmod,
                  mock.patch.object(gpu_binding, "write", side_effect=bind) as write,
                  contextlib.redirect_stderr(io.StringIO()) as err,
                  contextlib.redirect_stdout(io.StringIO()) as out):
                try:
                    code = gpu_binding.main([action, *bdfs, *options])
                finally:
                    self.lock_free, self.stderr = lock_is_free(), err.getvalue()
            binds = sum(1 for call in write.call_args_list if call.args[0] == stock / "bind")
            return code, json.loads(out.getvalue()), rmmod.call_count, binds

    def test_restoring_stock_or_unbound_target_keeps_other_gpu_bound(self):
        for driver, writes in (("nvidia", 0), (None, 1)):
            with self.subTest(driver=driver):
                result, report, unloads, binds = self.run_restore(driver, "nvidia_rs")
                self.assertEqual(result, 0)
                self.assertEqual(unloads, 0)
                self.assertEqual(binds, writes)
                self.assertEqual(report["bindings_final"][self.peer], "nvidia_rs")

    def test_refuses_global_unload_when_the_target_and_peer_both_use_nvdriver(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia_rs")
        self.assertEqual(result, 1)
        self.assertIn(self.peer, report["error"])
        self.assertEqual((unloads, binds), (0, 0))

    def test_driver_bindings_include_peers_outside_display_inventory(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia_rs", "0x120000")
        self.assertEqual(result, 1)
        self.assertNotIn(self.peer, report["bindings_final"])
        self.assertIn(self.peer, report["error"])
        self.assertEqual((unloads, binds), (0, 0))

    def test_rejects_missing_or_foreign_target_before_unloading(self):
        for driver in ("missing", "vfio-pci"):
            with self.subTest(driver=driver):
                result, _, unloads, binds = self.run_restore(driver, "nvidia_rs")
                self.assertEqual(result, 1)
                self.assertEqual((unloads, binds), (0, 0))

    def test_unbound_target_can_restore_without_nvdriver_loaded(self):
        result, report, unloads, binds = self.run_restore(None, "nvidia", module_loaded=False)
        self.assertEqual(result, 0)
        self.assertEqual((unloads, binds), (0, 1))
        self.assertEqual(report["bindings_final"][self.target], "nvidia")

    def test_restoring_the_only_nvdriver_gpu_still_unloads_and_rebinds(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia")
        self.assertEqual(result, 0)
        self.assertEqual((unloads, binds), (1, 1))
        self.assertEqual(report["bindings_final"][self.target], "nvidia")

    def test_unbinds_a_dma_pinned_target_before_unloading(self):
        # [O] RTX 5060 (GB206) after CUDA work: `rmmod nvidia_rs` alone failed with "in use";
        # unbinding the GPU from nvidia_rs first let rmmod and the stock rebind succeed.
        result, report, unloads, binds = self.run_restore("nvidia_rs", None, dma_pinned=True)
        self.assertEqual(result, 0)
        self.assertEqual((self.unbinds, unloads, binds), (1, 1, 1))
        self.assertEqual(report["bindings_final"][self.target], "nvidia")

    def test_failed_unload_after_unbind_reports_the_gpu_as_unbound(self):
        # The unbind worked but the module is still pinned: the GPU is no longer with nvidia_rs.
        result, report, unloads, binds = self.run_restore("nvidia_rs", None, pin_survives_unbind=True)
        self.assertEqual(result, 1)
        self.assertEqual((self.unbinds, unloads, binds), (1, 1, 0))
        self.assertIsNone(report["bindings_final"][self.target])
        self.assertNotIn("stays with it", report["error"])
        self.assertIn("unbound", report["error"])

    def test_group_restore_unbinds_all_unloads_once_and_rebinds_each(self):
        # [O] two Tesla M10 dies under one nvidia_rs after CUDA work: restoring either alone is
        # refused because the other is still bound, so neither could be handed back.
        both = [self.target, self.peer]
        for order in (both, both[::-1]):
            with self.subTest(order=order):
                result, report, unloads, binds = self.run_restore(
                    "nvidia_rs", "nvidia_rs", dma_pinned=True, bdfs=order)
                self.assertEqual(result, 0, report["error"])
                self.assertEqual((self.unbinds, unloads, binds), (2, 1, 2))
                self.assertEqual(report["bindings_final"], {bdf: "nvidia" for bdf in both})

    def test_group_restore_accepts_gpus_already_released_or_restored(self):
        both = [self.target, self.peer]
        for peer_driver, unbinds, binds_expected in (("unbound", 1, 2), ("nvidia", 1, 1)):
            with self.subTest(peer_driver=peer_driver):
                result, report, unloads, binds = self.run_restore("nvidia_rs", peer_driver, bdfs=both)
                self.assertEqual(result, 0, report["error"])
                self.assertEqual((self.unbinds, unloads, binds), (unbinds, 1, binds_expected))

    def test_group_restore_refuses_an_absent_gpu_before_changes(self):
        third = "0000:03:00.0"
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", "nvidia_rs", bdfs=[self.target, third])
        self.assertEqual(result, 1)
        self.assertEqual((self.unbinds, unloads, binds), (0, 0, 0))

    def test_group_restore_refuses_a_peer_that_was_not_named(self):
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", "nvidia_rs", extra="nvidia_rs", bdfs=[self.target, self.peer])
        self.assertEqual(result, 1)
        self.assertIn(self.extra, report["error"])
        self.assertEqual((self.unbinds, unloads, binds), (0, 0, 0))

    def test_group_restore_continues_and_reports_after_a_failed_bind(self):
        both = [self.target, self.peer]
        for bad, good in (both, both[::-1]):
            with self.subTest(bad=bad):
                result, report, unloads, _ = self.run_restore(
                    "nvidia_rs", "nvidia_rs", bdfs=both, fail={("nvidia", "bind", bad)})
                self.assertEqual((result, unloads), (1, 1))
                self.assertIn(bad, report["error"])
                self.assertIn("No such device", report["restored_each"][bad]["error"])
                self.assertEqual(report["bindings_final"], {bad: None, good: "nvidia"})

    def test_group_restore_binds_nothing_while_a_member_stays_on_nvidia_rs(self):
        both = [self.target, self.peer]
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", "nvidia_rs", bdfs=both, fail={("nvidia_rs", "unbind", self.peer)})
        self.assertEqual((result, unloads, binds), (1, 0, 0))
        self.assertEqual(report["group_unbound"], [self.target])
        self.assertIn("still loaded", report["error"])
        self.assertEqual(report["bindings_final"], {self.target: None, self.peer: "nvidia_rs"})

    def test_group_restore_tries_a_failed_unload_once_and_binds_nothing(self):
        both = [self.target, self.peer]
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", "nvidia_rs", bdfs=both, pin_survives_unbind=True)
        self.assertEqual((result, unloads, binds), (1, 1, 0))
        self.assertIn("still loaded", report["error"])
        self.assertEqual(report["bindings_final"], {bdf: None for bdf in both})

    def test_group_restore_reports_an_unload_timeout_and_binds_nothing(self):
        both = [self.target, self.peer]
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", "nvidia_rs", bdfs=both, rmmod_timeout=True)
        self.assertEqual((result, unloads, binds), (1, 1, 0))
        self.assertIn("timed out", report["restored_each"][self.peer]["error"])
        self.assertEqual(report["restored_each"][self.peer]["restore_steps"], ["unbound from nvidia_rs"])
        self.assertIn("still loaded", report["error"])

    def test_single_restore_reports_its_steps_after_an_unload_timeout(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", None, rmmod_timeout=True)
        self.assertEqual((result, unloads, binds), (1, 1, 0))
        self.assertIn("timed out", report["error"])
        self.assertEqual(report["restore_steps"], ["unbound from nvidia_rs"])

    def test_single_restore_reports_its_steps_after_a_failed_bind(self):
        result, report, unloads, binds = self.run_restore(
            "nvidia_rs", None, fail={("nvidia", "bind", self.target)})
        self.assertEqual((result, unloads), (1, 1))
        self.assertIn("No such device", report["error"])
        self.assertEqual(report["restore_steps"][0], "unbound from nvidia_rs")
        self.assertEqual(report["bindings_final"][self.target], None)

    def test_refuses_a_gpu_that_a_parity_run_left_dirty(self):
        for action, driver, bdfs in (("restore", "nvidia_rs", None), ("restore", None, None), ("cycle", "nvidia", None),
                                     ("restore", "nvidia_rs", [self.peer, self.target])):
            with self.subTest(action=action, driver=driver, bdfs=bdfs):
                code, report, unloads, binds = self.run_restore(driver, "nvidia_rs", bdfs=bdfs, dirty=self.target,
                                                                action=action)
                self.assertEqual((code, unloads, binds, self.unbinds), (1, 0, 0, 0))
                self.assertIn(f"{self.target} had an unclean GR unload in this boot (", report["error"])
                self.assertEqual(report["bindings_final"][self.target], driver)
        # The mark of another GPU does not count.
        self.assertEqual(self.run_restore(None, "nvidia_rs", dirty=self.peer)[0], 0)

    def test_refuses_while_another_tool_holds_the_lock(self):
        for action in ("release", "cycle"):
            with self.subTest(action=action):
                code, report, unloads, binds = self.run_restore("nvidia", None, action=action, lock_busy=1)
                self.assertEqual((code, unloads, binds, self.unbinds, self.waited), (1, 0, 0, 0, 0))
                self.assertIn("is already running", report["error"])
                self.assertEqual(report["bindings_final"][self.target], "nvidia")
        # dual_gpu_parity.py restores the GPU while it holds the lock itself.
        self.assertEqual(self.run_restore("nvidia_rs", None, lock_busy=1, options=["--lock-held"])[0], 0)
        self.assertEqual(self.waited, 0)

    def test_restore_waits_for_the_lock_and_gives_up_after_ten_minutes(self):
        for bdfs in ([self.target], [self.peer, self.target]):
            with self.subTest(bdfs=bdfs):
                code, _, unloads, binds = self.run_restore("nvidia_rs", "nvidia_rs" if len(bdfs) > 1 else None,
                                                           bdfs=bdfs, lock_busy=599)
                self.assertEqual((code, unloads, binds, self.waited), (0, 1, len(bdfs), 599))
                self.assertEqual(self.stderr.count("waiting for up to 600 s"), 1)
                code, report, unloads, binds = self.run_restore(None, None, bdfs=bdfs, lock_busy=9999)
                self.assertEqual((code, unloads, binds, self.unbinds, self.waited), (1, 0, 0, 0, 600))
                again = f"sudo python3 {shlex.quote(gpu_binding.__file__)} restore {' '.join(bdfs)}"
                self.assertTrue(report["error"].endswith(f"nothing was changed. Repeat: {again}"), report["error"])
                self.assertIn(again, self.stderr)

    def test_restore_rechecks_even_when_the_first_flock_succeeds(self):
        snapshots = [{self.target: None}, {self.target: "nvidia_rs"}]
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(gpu_binding, "HOST_LOCK", Path(td) / "lock"), \
                mock.patch.object(gpu_binding, "functions", side_effect=snapshots):
            with self.assertRaisesRegex(SystemExit, "is now bound to nvidia_rs"):
                os.close(gpu_binding.lock_host([self.target]))

    def test_restore_leaves_a_gpu_that_got_a_driver_during_the_wait(self):
        for before in (None, "nvidia"):
            for bdfs in ([self.target], [self.peer, self.target]):
                with self.subTest(before=before, bdfs=bdfs):
                    code, report, unloads, binds = self.run_restore(
                        before, "nvidia_rs" if len(bdfs) > 1 else None, bdfs=bdfs, lock_busy=5, taken_by="nvidia_rs")
                    self.assertEqual((code, unloads, binds, self.unbinds, self.waited), (1, 0, 0, 0, 5))
                    self.assertTrue(report["error"].startswith(f"{self.target} is now bound to nvidia_rs: "), report["error"])
                    self.assertEqual(report["bindings_final"][self.target], "nvidia_rs")
                    self.assertTrue(self.lock_free)
        code, _, unloads, binds = self.run_restore(None, None, module_loaded=False, lock_busy=5)
        self.assertEqual((code, unloads, binds, self.waited), (0, 0, 1, 5))

    def test_lock_is_held_for_the_whole_change_and_only_so_long(self):
        busy = []

        def in_rmmod(root, _kwargs):
            with open(root / "lock") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    busy.append(True)

        self.assertEqual(self.run_restore("nvidia_rs", None, in_rmmod=in_rmmod)[0], 0)
        self.assertEqual((busy, self.lock_free), ([True], True))
        with (mock.patch.object(gpu_binding, "functions", side_effect=OSError("no inventory")),
              self.assertRaisesRegex(OSError, "no inventory")):
            self.run_restore("nvidia_rs", None)
        self.assertTrue(self.lock_free)

    def test_mark_that_appears_meanwhile_stops_the_bind(self):
        def in_rmmod(root, _kwargs):
            (root / f"nv-rs-dirty-{self.target}").touch()

        code, report, unloads, binds = self.run_restore("nvidia_rs", None, in_rmmod=in_rmmod)
        self.assertEqual((code, unloads, binds), (1, 1, 0))
        self.assertIn("had an unclean GR unload", report["error"])
        self.assertIsNone(report["bindings_final"][self.target])

    def test_ctrl_c_waits_for_rmmod(self):
        over = []

        def in_rmmod(_root, _kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            over.append(True)

        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, before)
        with self.assertRaises(KeyboardInterrupt):
            self.run_restore("nvidia_rs", None, in_rmmod=in_rmmod)
        self.assertEqual((over, self.lock_free), ([True], True))

    def test_rmmod_that_outlives_the_tool_keeps_the_lock(self):
        def in_rmmod(_root, kwargs):
            child = subprocess.Popen(["sleep", "60"], close_fds=kwargs.get("close_fds", True))
            self.addCleanup(child.wait)
            self.addCleanup(child.kill)

        self.run_restore("nvidia_rs", None, in_rmmod=in_rmmod)
        self.assertFalse(self.lock_free)

    def test_only_restore_takes_several_gpus(self):
        with (mock.patch.object(gpu_binding.os, "geteuid", return_value=0),
              contextlib.redirect_stderr(io.StringIO())):
            for argv in (["release", self.target, self.peer], ["restore", self.target, self.target]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    gpu_binding.main(argv)


class ReleaseOpenFileTests(unittest.TestCase):
    """A monitor is neither a compute process nor used memory, but the unbind waits for it."""

    target = "0000:01:00.0"
    peer = "0000:02:00.0"
    # Device numbers of their own for the nodes. "(deleted)" is the name that Linux shows for an
    # open node that was removed; the last one cannot be looked at (ELOOP).
    nodes = {"nvidia0": "/dev/zero", "nvidia1": "/dev/null", "nvidia1 (deleted)": "/dev/null",
             "nvidiactl": "/dev/urandom", "loop": "loop"}

    def run_release(self, processes, minors=None, broken_fd=False, missing=()):
        """processes: name -> the /dev files it holds open. Returns the error and the unbinds."""
        minors = {self.target: 1, self.peer: 0} if minors is None else minors
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            dev, proc = root / "dev", root / "proc"
            dev.mkdir()
            for name, device in self.nodes.items():
                if name not in missing:
                    (dev / name).symlink_to(device)
            (root / "loop").symlink_to("loop")
            for bdf, minor in minors.items():
                gpu = proc / "driver/nvidia/gpus" / bdf
                gpu.mkdir(parents=True)
                (gpu / "information").write_text(f"Model: \t fixture\nDevice Minor: \t {minor}\n")
            for pid, (name, files) in enumerate(processes.items(), 100):
                (proc / str(pid) / "fd").mkdir(parents=True)
                (proc / str(pid) / "comm").write_text(name + "\n")
                for number, file in enumerate(files, 3):
                    (proc / str(pid) / "fd" / str(number)).symlink_to(os.path.normpath(dev / file))
            if broken_fd:
                (proc / "200").mkdir()
                (proc / "200/fd").write_text("not a directory")
            before, report = {self.target: "nvidia", self.peer: "nvidia"}, {}
            with (mock.patch.object(gpu_binding, "REPLACEMENT", root / "no-module"),
                  mock.patch.object(gpu_binding, "check_no_d_state"),
                  mock.patch.object(gpu_binding, "functions",
                                    side_effect=[before, {**before, self.target: None}]),
                  mock.patch.object(gpu_binding, "smi_row", return_value={"memory_used_mib": 0}),
                  mock.patch.object(gpu_binding, "compute_processes", return_value=[]),
                  mock.patch.object(gpu_binding, "DEV", dev),
                  mock.patch.object(probe_fb_stats, "open", lambda path: open(f"{root}{path}"), create=True),
                  mock.patch.object(run_vfio_guest, "find_nvidia_dev_holders", functools.partial(
                      run_vfio_guest.find_nvidia_dev_holders, proc)),
                  mock.patch.object(gpu_binding, "write", side_effect=lambda *_: self.assertIn(
                      "released", report)) as write):
                try:
                    gpu_binding.release(self.target, report)
                    error = None
                except SystemExit as refused:
                    error = str(refused)
                    # run_hardware_first_open.py takes this as "nothing was changed".
                    self.assertNotIn("released", report)
            return error, [call.args for call in write.call_args_list]

    def test_an_idle_gpu_is_released(self):
        error, writes = self.run_release({"bash": []})
        self.assertIsNone(error)
        self.assertEqual(writes, [(gpu_binding.ORIGINAL / "unbind", self.target)])

    def test_a_process_with_the_gpu_open_is_named_and_nothing_is_unbound(self):
        # The control node is open first, as in a real client: it must not hide the GPU's own node.
        error, writes = self.run_release({"nvtop": ["nvidiactl", "nvidia0", "nvidia1"]})
        self.assertIn("nvtop (pid 100)", error)
        self.assertEqual(writes, [])

    def test_a_node_that_was_made_again_does_not_hide_its_holder(self):
        error, writes = self.run_release({"nvtop": ["nvidiactl", "nvidia1 (deleted)"]})
        self.assertIn("nvtop (pid 100)", error)
        self.assertEqual(writes, [])

    def test_a_process_on_another_gpu_or_file_does_not_matter(self):
        # "../loop" stands for a file of a dead mount outside /dev, which must not be looked at.
        error, writes = self.run_release({"trainer": ["nvidiactl", "nvidia0", "../loop"]})
        self.assertIsNone(error)
        self.assertEqual(len(writes), 1)

    def test_an_incomplete_answer_is_a_refusal(self):
        for reason, processes, arguments in (
                ("/proc/200/fd", {}, {"broken_fd": True}),
                ("/proc/100/fd/3", {"nvtop": ["loop"]}, {}),
                ("No such file", {}, {"missing": ("nvidia1",)})):
            with self.subTest(reason=reason):
                error, writes = self.run_release(processes, **arguments)
                self.assertIn("cannot tell who has", error)
                self.assertIn(reason, error)
                self.assertNotIn("--force-unbind", error)  # an option of run_vfio_guest.py, not of this tool
                self.assertEqual(writes, [])

    def test_a_gpu_whose_node_is_not_known_is_a_refusal(self):
        # Without any GPU in /proc/driver/nvidia/gpus, a single node may be that of the other GPU.
        for minors in ({self.peer: 0}, {}):
            with self.subTest(minors=minors):
                error, writes = self.run_release({}, minors=minors, missing=("nvidia1", "nvidiactl"))
                self.assertIn("does not give its Device Minor", error)
                self.assertEqual(writes, [])


if __name__ == "__main__":
    unittest.main()
