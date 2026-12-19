#!/usr/bin/env python3
"""Original 580.178.04 GM200 memory clock switch contributors in Unicorn.

Executes, with relocations applied from the ELF and nothing patched, the framebuffer HAL functions
that GM200's `_nv005936rm` installs and `_nv020814rm` calls while it builds the memory clock switch
script: _nv045648rm (slot 0x618, with _nv045046rm at 0x748 and _nv045028rm), _nv045791rm (0x678,
with _nv045737rm at 0x778), _nv044273rm (0x738), and the address map _nv045583rm (0x6d0).
Scripted: the register read _nv053907rm (returns the case's next value; the address is recorded),
the script register write _nv056272rm (recorded), the loggers, and slot 0x630 (only logged).

Writes src/nvidia/src/gpu/memclk_switch_vectors.rs and reports/memclk-switch-oracle.json.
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
FB = DATA + 0x20000
CONFIGS = DATA + 0x40000
STATE = DATA + 0x50000
OUT = DATA + 0x60000
SCRIPT = DATA + 0x61000
SLOT_630 = STOP + 0x200
STATE_BYTES = 0x500
TARGET_AT = 0x120
TARGET_BYTES = 0x1A8
NAMES = [
    "_nv045648rm",
    "_nv045046rm",
    "_nv045028rm",
    "_nv045791rm",
    "_nv045737rm",
    "_nv044273rm",
    "_nv045583rm",
]
SLOTS = {0x6D0: "_nv045583rm", 0x748: "_nv045046rm", 0x778: "_nv045737rm"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify vectors and report; write nothing.")
    p.add_argument("--rm-object", default=None, help="Path to 580.178.04 nv-kernel.o_binary.")
    return p


def config_specs() -> list[dict]:
    """_nv045648rm cases: GPU +0x916, boot configuration kind and index, value, read values."""
    rng = random.Random(0x618)
    out = []
    for n in range(48):
        out.append({
            "gpu_916": int(n % 7 == 0),
            "kind": rng.choice([0, 0, 1, 2, 3, 4, 7, 0xFFFFFFFF]),
            "boot": rng.randrange(5),
            "value": rng.getrandbits(32),
            "reads": [rng.choice([1, 5, 0x11, 0, 2, 3, rng.getrandbits(32)]) for _ in range(2)],
        })
    return out


def lane_specs() -> list[int]:
    rng = random.Random(0x738)
    return [0, 0xFF, 0x80, 0x1234_5678, 0xFFFF_FFFF] + [rng.getrandbits(32) for _ in range(11)]


def register_specs() -> list[dict]:
    """_nv045791rm cases: register, feature mask, +0x8cc0, state bytes, read values."""
    rng = random.Random(0x678)
    out = []
    for n in range(96):
        features = rng.getrandbits(64)
        for bit in (21, 36, 39):
            if rng.random() < 0.5:
                features &= ~(1 << bit)
        state = bytearray(rng.getrandbits(8) for _ in range(STATE_BYTES))
        for at, choices in ((0x148, (0x14, 0x15, 0, 0xFFFFFFFF)), (0x14C, (0x13, 0x14, 1))):
            if rng.random() < 0.7:
                struct.pack_into("<I", state, at, rng.choice(choices))
        out.append({
            "reg": rng.choice([0x348, 0x348, 0x354, 0x354, 0x35C, 0]),
            "features": features,
            "fb_8cc0": rng.randrange(2),
            "state": bytes(state),
            "reads": [rng.getrandbits(32) for _ in range(2)],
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
    uc.mem_write(SLOT_630, b"\x90")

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

    logs = (address("_nv047869rm"), address("_nv046745rm"))
    reg_read = address("_nv053907rm")
    script_write = address("_nv056272rm")
    current: dict = {}

    def hook(emu, pc, _size, _user):
        if pc in logs:
            ret(0)
        elif pc == STOP + 0x100:
            emu.reg_write(x86.UC_X86_REG_RIP, emu.reg_read(x86.UC_X86_REG_RAX))
        elif pc == SLOT_630:
            ret(0x1000)
        elif pc == reg_read:
            addr = emu.reg_read(x86.UC_X86_REG_RCX) & 0xFFFFFFFF
            k = len(current["read"])
            value = current["values"][k] if k < len(current["values"]) else 0
            current["read"].append((addr, value))
            ret(value)
        elif pc == script_write:
            require(emu.reg_read(x86.UC_X86_REG_RDI) == SCRIPT, "script argument")
            current["writes"].append((emu.reg_read(x86.UC_X86_REG_RSI) & 0xFFFFFFFF,
                                      emu.reg_read(x86.UC_X86_REG_RDX) & 0xFFFFFFFF))
            ret(0)

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    regs = [x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX, x86.UC_X86_REG_RCX,
            x86.UC_X86_REG_R8, x86.UC_X86_REG_R9]

    def call(name: str, *args: int, values: list[int]) -> int:
        current.update(read=[], writes=[], values=values)
        sp = STACK + 0xF000
        w64(sp, STOP)
        for r, a in zip(regs, args):
            uc.reg_write(r, a)
        uc.reg_write(x86.UC_X86_REG_RSP, sp)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.emu_start(address(name), STOP, count=100000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not return")
        return uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF

    def reset() -> None:
        uc.mem_write(DATA, bytes(0x100000))
        for slot, name in SLOTS.items():
            w64(FB + slot, address(name))
        w64(FB + 0x630, SLOT_630)
        w64(FB + 0x8A78, CONFIGS)

    config_rows = []
    for spec in config_specs():
        reset()
        uc.mem_write(GPU + 0x916, bytes([spec["gpu_916"]]))
        w32(FB + 0x8A84, spec["boot"])
        w32(CONFIGS + spec["boot"] * 0x28 + 8, spec["kind"])
        w32(OUT, 0xDEAD)
        call("_nv045046rm", GPU, FB, OUT, values=spec["reads"])
        mode = struct.unpack("<I", uc.mem_read(OUT, 4))[0]
        call("_nv045648rm", GPU, FB, SCRIPT, spec["value"], values=spec["reads"])
        config_rows.append({**spec, "mode": mode, "read": current["read"],
                            "writes": current["writes"]})

    lane_rows = []
    for value in lane_specs():
        reset()
        call("_nv044273rm", GPU, FB, SCRIPT, value, values=[])
        lane_rows.append({"value": value, "writes": current["writes"]})

    register_rows = []
    for spec in register_specs():
        variants = [spec["reads"]]
        while variants:
            reads = variants.pop()
            reset()
            w64(FB + 0x4388, spec["features"])
            uc.mem_write(FB + 0x8CC0, bytes([spec["fb_8cc0"]]))
            uc.mem_write(STATE, spec["state"])
            call("_nv045791rm", GPU, FB, SCRIPT, STATE, spec["reg"], values=reads)
            after = bytes(uc.mem_read(STATE, STATE_BYTES))
            require(after[:TARGET_AT] == spec["state"][:TARGET_AT]
                    and after[TARGET_AT + TARGET_BYTES:] == spec["state"][TARGET_AT + TARGET_BYTES:],
                    "_nv045791rm changed the state object outside the first target")
            register_rows.append({**spec, "reads": reads, "read": current["read"],
                                  "writes": current["writes"],
                                  "target": after[TARGET_AT:TARGET_AT + TARGET_BYTES]})
            if current["writes"] and reads is spec["reads"]:
                # The same case with the register already at the new value: no write.
                variants.append([current["writes"][-1][1]] + reads[1:])

    def arr(xs) -> str:
        return "[" + ", ".join(f"{x:#x}" for x in xs) + "]"

    def pairs(xs) -> str:
        return "&[" + ", ".join(f"({a:#x}, {v:#x})" for a, v in xs) + "]"

    lines = ["// Generated by tools/generate_memclk_switch_oracle.py; do not edit."]
    lines.append("// Original _nv045046rm (mode) then _nv045648rm (reads, writes).")
    lines.append("const CONFIG_CASES: &[ConfigCase] = &[")
    for r in config_rows:
        lines.append(
            f"    ConfigCase {{ gpu_916: {str(bool(r['gpu_916'])).lower()}, kind: {r['kind']:#x}, "
            f"value: {r['value']:#x}, reads: &{arr(r['reads'])}, mode: {r['mode']}, "
            f"read: {pairs(r['read'])}, writes: {pairs(r['writes'])} }},"
        )
    lines.append("];")
    lines.append("// Original _nv044273rm.")
    lines.append("const LANE_CASES: &[LaneCase] = &[")
    for r in lane_rows:
        lines.append(f"    LaneCase {{ value: {r['value']:#x}, writes: {pairs(r['writes'])} }},")
    lines.append("];")
    lines.append("// Original _nv045791rm (with _nv045737rm): the first target record before and after.")
    lines.append("const REGISTER_CASES: &[RegisterCase] = &[")
    for r in register_rows:
        lines.append(
            f"    RegisterCase {{ reg: {r['reg']:#x}, features: {r['features']:#x}, "
            f"fb_8cc0: {str(bool(r['fb_8cc0'])).lower()}, reads: &{arr(r['reads'])}, "
            f"before: \"{r['state'][TARGET_AT:TARGET_AT + TARGET_BYTES].hex()}\", "
            f"after: \"{r['target'].hex()}\", read: {pairs(r['read'])}, "
            f"writes: {pairs(r['writes'])} }},"
        )
    lines.append("];")
    write_or_check_text(
        ROOT / "src/nvidia/src/gpu/memclk_switch_vectors.rs",
        "\n".join(lines) + "\n",
        options.check,
        "memory clock switch vectors",
    )
    write_or_check_json(
        ROOT / "reports/memclk-switch-oracle.json",
        {
            "artifact_sha256": DIGEST,
            "functions": NAMES,
            "gm200_fb_hal_slots": {f"{k:#x}": v for k, v in SLOTS.items()},
            "scripted": ["_nv053907rm (register read)", "_nv056272rm (script write)", "loggers",
                         "fb HAL 0x630 (logged only)"],
            "config_cases": len(config_rows),
            "lane_cases": len(lane_rows),
            "register_cases": len(register_rows),
        },
        options.check,
        "memory clock switch report",
    )
    print(len(config_rows), "config cases,", len(lane_rows), "lane cases,", len(register_rows),
          "register cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
