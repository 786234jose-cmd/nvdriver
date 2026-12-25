"""The UVM kernel channel's push ports (uvm_kchan.rs, one per GA10x GPU slot) and the C side's producer mutexes
(ga10x_adapter.c) are two tables of the same size: a port without a mutex takes no push, and a mutex without a port is
never taken."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rust_max_gpus():
    text = (ROOT / "src/nvidia/kernel/ga10x.rs").read_text()
    match = re.search(r"pub\(crate\) const MAX_GPUS: usize = (\d+);", text)
    if match is None:
        raise AssertionError("MAX_GPUS not found in ga10x.rs")
    return int(match.group(1))


def rust_ports_sized_by_max_gpus():
    text = (ROOT / "src/nvidia/kernel/uvm_kchan.rs").read_text()
    return "static PORTS: [Port; MAX_GPUS] = [EMPTY_PORT; MAX_GPUS];" in text


def c_mutexes():
    text = (ROOT / "kernel-open/nvidia/ga10x_adapter.c").read_text()
    table = re.search(r"static struct mutex \*const nv_rs_uvm_kchan_mutex\[\] = \{(.*?)\};", text, re.DOTALL)
    if table is None:
        raise AssertionError("nv_rs_uvm_kchan_mutex[] not found in ga10x_adapter.c")
    entries = re.findall(r"&(nv_rs_uvm_kchan_mutex\d+)", table.group(1))
    defined = re.findall(r"static DEFINE_MUTEX\((nv_rs_uvm_kchan_mutex\d+)\);", text)
    return entries, defined


class UvmKchanPorts(unittest.TestCase):
    def test_every_port_has_one_mutex(self):
        self.assertTrue(rust_ports_sized_by_max_gpus(), "PORTS is no longer sized by MAX_GPUS")
        entries, defined = c_mutexes()
        self.assertEqual(len(entries), rust_max_gpus())
        self.assertEqual(len(set(entries)), len(entries), "a mutex is listed twice")
        self.assertEqual(sorted(entries), sorted(defined), "the table lists exactly the defined mutexes")


if __name__ == "__main__":
    unittest.main()
