#!/usr/bin/env python3
"""Run the original GV100 function that gives the PMU its sample rings, _nv052316rm.

The environment is that of tools/check_gpu_pmu_ls_start_binary.py, executed unchanged up to and
including its traced V100 Load case. The class constructor has then filled the ring records
(_nv052314rm at PMU+dc8), InitLocked has made the 0x19d0-byte buffer and Load has mapped it.

Executed original code: _nv052316rm(gpu, pmu) with the descriptor functions _nv052332rm and
_nv052606rm. Fixture-supplied: the transport _nv052461rm, which records the request and answers
with a DMEM address, 0 or an error. No hardware.
"""
from pathlib import Path
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gpu_pmu_oracle_check import require, write_or_check_json, write_or_check_text  # noqa: E402

HERE = Path(__file__).resolve()
START = HERE.with_name("check_gpu_pmu_ls_start_binary.py")
_text = START.read_text()
_end = 'if "--traced" in sys.argv:'
require(_end in _text)
__file__ = str(START)
exec(compile(_text[:_text.index(_end)], str(START), "exec"), globals())  # noqa: S102
__file__ = str(HERE)

# Bind the names supplied by the traced Load slice explicitly.
loaded_env = globals()
pmu_snapshot, pmu_restore = loaded_env["pmu_snapshot"], loaded_env["pmu_restore"]
hook, cpu, call = loaded_env["hook"], loaded_env["cpu"], loaded_env["call"]
d, byte, word = loaded_env["d"], loaded_env["byte"], loaded_env["word"]
GPU, PMU, V100_PMU = loaded_env["GPU"], loaded_env["PMU"], loaded_env["V100_PMU"]
ROOT, DIGEST = loaded_env["ROOT"], loaded_env["DIGEST"]

LOADED = pmu_snapshot()
answer = {}
requests = []


@hook("_nv052461rm")
def transport(a, low):
    require(a[0] == GPU and low[3] == 0x40 and low[4] == 0, a)
    requests.append(bytes(cpu.mem_read(a[2], 0x40)))
    d(a[2] + 0x10, answer["word"])
    return answer["status"]


def send(word_, status):
    """(opened, write position of ring 0, of ring 1) after _nv052316rm."""
    pmu_restore(LOADED)
    answer.update(word=word_, status=status)
    require(call("_nv052316rm", GPU, PMU) & 0xffffffff == 0)
    return byte(PMU + 0xdd0), word(PMU + 0xde0), word(PMU + 0xdf0)


require(send(0x184c, 0) == (1, 0x184c, 0x1850))
require(send(0, 0) == (0, 0, 0))
require(send(0x184c, 0x65) == (0, 0, 0))
require(len(requests) == 3 and len(set(requests)) == 1)

CHECK_MODE = "--check" in sys.argv
write_or_check_text(ROOT / "src/nvidia/src/gpu/pmu_sample_rings_vectors.txt",
                    requests[0].hex() + "\n", check=CHECK_MODE)
write_or_check_json(ROOT / "reports/gpu-pmu-sample-rings-original.json", {
    "original_sha256": DIGEST, "chip_hal": "0x23", "rm_hal": 2,
    "function": "_nv052316rm(gpu, pmu) after the traced Load",
    "buffer_va": hex(V100_PMU["buffer_va"]),
    "request": "src/nvidia/src/gpu/pmu_sample_rings_vectors.txt",
    "failure_is_returned_to_the_caller": False,
}, check=CHECK_MODE)
print(f"request of {len(requests[0])} bytes")
