#!/usr/bin/env python3
"""Original 580.178.04 memory clock PLL search in Unicorn.

Executes, with relocations applied from the ELF and nothing patched: _nv019852rm (the two-stage
REFPLL/MPLL coefficient search), with _nv020419rm (PLL limits, read from arrays the case places at
clock object +0x810), _nv012699rm (divider) and _nv020663rm (output frequency).
Scripted: clock HAL slot 0x2b0 (source frequency by source id), _nv020570rm (fractional
extension), the loggers and the assert _nv020158rm. A case where the original divides by zero is
recorded as such.

Writes src/nvidia/src/gpu/mclk_pll_vectors.rs and reports/mclk-pll-oracle.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import struct
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _pf_rom_bit_dcb_elf import (
    DIGEST,
    ROOT,
    discover_rm_object,
    link_rom_functions,
    parse_elf64_rm_object,
    require,
    require_unicorn,
    write_or_check_json,
    write_or_check_text,
)

TEXT = 0x10000000
DATA = 0x30000000
STACK = 0x40000000
RODATA = 0x50000000
STOP = 0x60000000
GPU = DATA
CLK = DATA + 0x10000
FB = DATA + 0x20000
OUTER = DATA + 0x30000
FIRST = DATA + 0x30100
LIMITS = DATA + 0x31000
OUT = DATA + 0x32000
SOURCE_METHOD = STOP + 0x200
CFG_BYTES = 0x88
NAMES = ["_nv019852rm", "_nv020419rm", "_nv012699rm", "_nv020663rm"]
DIVIDE_BY_ZERO = 0xFFFF_FFFE
INSTRUCTION_LIMIT = 50_000_000


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify vectors and report; write nothing.")
    p.add_argument("--rm-object", default=None, help="Path to 580.178.04 nv-kernel.o_binary.")
    return p


def limits_for(rng: random.Random, first: bool) -> list[int]:
    """20 limits: VCO 0/2, PFD (input) 4/6, M 8/10, N 0xc/0xe, P 0x10/0x11, 0x12/0x13."""
    lim = [0] * 20
    vco_min = rng.choice([400_000, 800_000, 1_000_000, 1_600_000])
    lim[0], lim[2] = vco_min, vco_min * rng.choice([2, 3, 4])
    lim[4], lim[6] = rng.choice([5_000, 10_000, 27_000]), rng.choice([50_000, 100_000, 400_000])
    lim[8], lim[10] = 1, rng.choice([1, 2, 4, 8, 16])
    lim[0xC], lim[0xE] = rng.choice([1, 8, 20]), rng.choice([64, 128, 255])
    lim[0x10], lim[0x11] = 1, rng.choice([1, 2, 4, 6, 31])
    lim[0x12], lim[0x13] = rng.choice([25_000, 100_000]), rng.choice([27_000, 50_000, 0])
    if first and rng.random() < 0.15:
        lim[10] = lim[0xE] = lim[0x11] = 1
    for k in range(20):
        if rng.random() < 0.03:
            lim[k] = rng.choice([0, 1, 0xFFFF])
    # Zero bounds of the countdown loops make the original loop forever: keep them nonzero.
    lim[0x10] = max(lim[0x10], 1)
    return lim


def specs() -> list[dict]:
    rng = random.Random(0x852)
    out = []
    for n in range(120):
        a = limits_for(rng, True)
        b = limits_for(rng, False)
        target = rng.choice([405_000, 810_000, 1_502_000, 1_502_500, 1_750_000, 3_004_000,
                             rng.randrange(100_000, 2_000_000)])
        flags = rng.choice([0, 0, 2, 4, 6]) | rng.getrandbits(32) & ~0x6
        out.append({
            "first_domain": 0xE if rng.random() < 0.85 else 0xB,
            "outer_domain": 1,
            "first_source": rng.choice([0, 3, 5, 6]),
            "source_khz": rng.choice([27_000, 100_000, 405_000]),
            "target": target,
            "flags": flags & 0xFFFFFFFF,
            "mem_type": rng.choice([8, 8, 8, 7, 0xE, 3]),
            "clk_7d5": rng.randrange(2),
            "first_limits": a,
            "outer_limits": b,
            "outer_bytes": [rng.getrandbits(8) for _ in range(CFG_BYTES)],
            "first_bytes": [rng.getrandbits(8) for _ in range(CFG_BYTES)],
        })
    rng = random.Random(0x1852)
    for n in range(120):
        # Wide, reachable limits: most of these find coefficients.
        a = [0] * 20
        a[0], a[2] = 200_000, 3_200_000
        a[4], a[6] = 1_000, 400_000
        a[8], a[10] = 1, rng.choice([2, 4, 8])
        a[0xC], a[0xE] = 1, rng.choice([64, 255])
        a[0x10], a[0x11] = 1, rng.choice([2, 4, 8])
        a[0x12], a[0x13] = 27_000, 54_000
        b = list(a)
        b[0], b[2] = rng.choice([100_000, 400_000]), rng.choice([3_200_000, 6_400_000])
        b[0x10], b[0x11] = 1, rng.choice([1, 2, 4])
        if n % 10 == 0:
            a[10] = a[0xE] = a[0x11] = 1
        out.append({
            "first_domain": 0xE,
            "outer_domain": 1,
            "first_source": rng.choice([0, 5, 6]),
            "source_khz": 0 if n % 17 == 3 else rng.choice([27_000, 100_000]),
            "target": rng.choice([405_000, 810_000, 1_502_000, 1_750_000, 3_004_000,
                                  rng.randrange(150_000, 3_000_000)]),
            "flags": rng.choice([0, 2, 4, 6]),
            "mem_type": rng.choice([8, 8, 3]),
            "clk_7d5": rng.randrange(2),
            "first_limits": a,
            "outer_limits": b,
            "outer_bytes": [rng.getrandbits(8) for _ in range(CFG_BYTES)],
            "first_bytes": [rng.getrandbits(8) for _ in range(CFG_BYTES)],
        })
    return out


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    unicorn, x86 = require_unicorn()
    parsed = parse_elf64_rm_object(discover_rm_object(options.rm_object))
    syms = parsed["defined"]
    text, rodata = link_rom_functions(
        parsed, NAMES, text_base=TEXT, rodata_base=RODATA, thunk_rax_addr=STOP + 0x100,
    )
    uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    uc.mem_map(TEXT, (len(text) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(text))
    uc.mem_map(RODATA, (len(rodata) + 4095) & ~4095)
    uc.mem_write(RODATA, rodata)
    uc.mem_map(DATA, 0x100000)
    uc.mem_map(STACK, 0x10000)
    uc.mem_map(STOP, 4096)
    uc.mem_write(STOP + 0x100, b"\x90")
    uc.mem_write(SOURCE_METHOD, b"\x90")

    def address(n: str) -> int:
        return TEXT + syms[n]["st_value"]

    def w32(a: int, v: int) -> None:
        uc.mem_write(a, struct.pack("<I", v & 0xFFFFFFFF))

    def w64(a: int, v: int) -> None:
        uc.mem_write(a, struct.pack("<Q", v))

    def ret(value: int) -> None:
        rsp = uc.reg_read(x86.UC_X86_REG_RSP)
        rip = struct.unpack("<Q", uc.mem_read(rsp, 8))[0]
        uc.reg_write(x86.UC_X86_REG_RAX, value)
        uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        uc.reg_write(x86.UC_X86_REG_RIP, rip)

    quiet = (address("_nv047869rm"), address("_nv046745rm"), address("_nv047868rm"),
             address("_nv020158rm"))
    extension = address("_nv020570rm")
    current: dict = {}

    def hook(emu, pc, _size, _user):
        if pc in quiet:
            ret(0)
        elif pc == extension:
            ret(0)
        elif pc == STOP + 0x100:
            emu.reg_write(x86.UC_X86_REG_RIP, emu.reg_read(x86.UC_X86_REG_RAX))
        elif pc == SOURCE_METHOD:
            source = emu.reg_read(x86.UC_X86_REG_RDX) & 0xFFFFFFFF
            ret(current["source_khz"] + 1000 * source)

    divide = {"hit": False}

    def interrupt(emu, number, _user):
        divide["hit"] = number == 0
        emu.emu_stop()

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    uc.hook_add(unicorn.UC_HOOK_INTR, interrupt)

    rows = []
    for spec in specs():
        current.update(spec)
        uc.mem_write(DATA, bytes(0x100000))
        w64(CLK + 0x2B0, SOURCE_METHOD)
        w64(GPU + 0x1EC0, FB)
        w32(FB + 0x4384, spec["mem_type"])
        uc.mem_write(CLK + 0x7D5, bytes([spec["clk_7d5"]]))
        w32(CLK + 0x808, 0x13)
        for domain, key in ((spec["first_domain"], "first_limits"), (spec["outer_domain"], "outer_limits")):
            at = LIMITS + domain * 0x100
            uc.mem_write(at, struct.pack("<20I", *spec[key]))
            w64(CLK + 0x810 + domain * 8, at)
        outer = bytearray(spec["outer_bytes"])
        first = bytearray(spec["first_bytes"])
        struct.pack_into("<III", outer, 0, spec["outer_domain"], 0, spec["target"])
        struct.pack_into("<I", outer, 0x20, spec["flags"])
        struct.pack_into("<Q", outer, 0x80, FIRST)
        struct.pack_into("<II", first, 0, spec["first_domain"], spec["first_source"])
        uc.mem_write(OUTER, bytes(outer))
        uc.mem_write(FIRST, bytes(first))
        w32(OUT, 0xDEAD)
        sp = STACK + 0xF000
        w64(sp, STOP)
        for r, a in zip((x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX,
                         x86.UC_X86_REG_RCX), (GPU, CLK, OUTER, OUT)):
            uc.reg_write(r, a)
        uc.reg_write(x86.UC_X86_REG_RSP, sp)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        divide["hit"] = False
        uc.emu_start(address("_nv019852rm"), STOP, count=INSTRUCTION_LIMIT)
        if divide["hit"]:
            status, khz = DIVIDE_BY_ZERO, 0
        else:
            require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, "_nv019852rm did not return")
            status = uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF
            khz = struct.unpack("<I", uc.mem_read(OUT, 4))[0]
        outer_after = bytearray(uc.mem_read(OUTER, CFG_BYTES))
        first_after = bytes(uc.mem_read(FIRST, CFG_BYTES))
        struct.pack_into("<Q", outer_after, 0x80, 1)
        struct.pack_into("<Q", outer, 0x80, 1)
        rows.append({**spec, "outer": bytes(outer), "first": bytes(first), "status": status,
                     "khz": khz, "outer_after": bytes(outer_after), "first_after": first_after})

    def arr(xs) -> str:
        return "[" + ", ".join(f"{x:#x}" for x in xs) + "]"

    lines = ["// Generated by tools/generate_mclk_pll_oracle.py; do not edit."]
    lines.append("// Original _nv019852rm: configurations before and after, status (0xfffffffe: the")
    lines.append("// original divides by zero) and the frequency it returns.")
    lines.append("const SEARCH_CASES: &[SearchCase] = &[")
    for r in rows:
        lines.append(
            f"    SearchCase {{ first_source_khz: {r['source_khz']}, mem_type: {r['mem_type']:#x}, "
            f"clk_7d5: {str(bool(r['clk_7d5'])).lower()}, first_limits: {arr(r['first_limits'])}, "
            f"outer_limits: {arr(r['outer_limits'])}, outer: \"{r['outer'].hex()}\", "
            f"first: \"{r['first'].hex()}\", status: {r['status']:#x}, khz: {r['khz']}, "
            f"outer_after: \"{r['outer_after'].hex()}\", first_after: \"{r['first_after'].hex()}\" }},"
        )
    lines.append("];")
    write_or_check_text(
        ROOT / "src/nvidia/src/gpu/mclk_pll_vectors.rs",
        "\n".join(lines) + "\n",
        options.check,
        "memory clock PLL vectors",
    )
    found = sum(1 for r in rows if r["status"] == 0)
    write_or_check_json(
        ROOT / "reports/mclk-pll-oracle.json",
        {
            "artifact_sha256": DIGEST,
            "functions": NAMES,
            "scripted": ["clock HAL 0x2b0 (source kHz = case base + 1000 * source id)",
                         "_nv020570rm (returns 0)", "loggers", "_nv020158rm (assert)"],
            "search_cases": len(rows),
            "found": found,
            "divide_by_zero": sum(1 for r in rows if r["status"] == DIVIDE_BY_ZERO),
        },
        options.check,
        "memory clock PLL report",
    )
    print(len(rows), "search cases,", found, "found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
