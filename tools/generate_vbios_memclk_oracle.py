#!/usr/bin/env python3
"""Original 580.178.04 VBIOS memory clock table readers in Unicorn.

Executes, with relocations applied from the ELF and nothing patched: _nv013082rm (header, with
_nv060038rm), _nv013080rm (entry base part) and _nv013081rm (entry strap part); the timing table
fill _nv000298rm (with _nv060042rm and GM200's framebuffer HAL slot 0x5b0, _nv045972rm, reached
through the indirect-call thunk); and the image read under them, _nv060179rm -> _nv000068rm ->
_nv000069rm / _nv000070rm.
Scripted: the object getters _nv049086rm / _nv005245rm (return the GPU object), the memset
_nv052705rm, the loggers, the allocator _nv052687rm (a zeroed buffer), the version 0x10 timing
path _nv013083rm (not executed: recorded as taken), and, for every case but the strap cases, the
strap mapping _nv000237rm (returns the case's strap and a count of 0xff). The strap cases run the
real _nv000237rm / _nv000180rm / _nv000299rm with only the hardware strap read (_nv000354rm), the
GPU's FBPA mask (+0x3a0) and the VBIOS object's +0x170 method scripted.

Images are synthetic: a fixed pseudo-random fill with a header written at the table offset.
The Rust tests rebuild each image from the same spec (`image()` in vbios_memclk_tests.rs).
"""

from __future__ import annotations

import argparse
from pathlib import Path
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
VBIOS = DATA + 0x20000
HDR = DATA + 0x30000
OUT = DATA + 0x31000
OFF = DATA + 0x32000
IMAGE = DATA + 0x100000
NAMES = [
    "_nv013082rm",
    "_nv013080rm",
    "_nv013081rm",
    "_nv060038rm",
    "_nv060179rm",
    "_nv000068rm",
    "_nv000069rm",
    "_nv000070rm",
    "_nv000298rm",
    "_nv060042rm",
    "_nv045972rm",
    "_nv000234rm",
    "_nv060165rm",
    "_nv045883rm",
    "_nv000182rm",
    "_nv045475rm",
    "_nv044293rm",
    "_nv044286rm",
    "_nv045096rm",
    "_nv045575rm",
    "_nv045583rm",
    "_nv044291rm",
    "_nv045566rm",
    "_nv044288rm",
    "_nv000180rm",
    "_nv000299rm",
    "_nv060039rm",
    "_nv060166rm",
    "_nv000237rm",
]
MODE4_METHOD = STOP + 0x280
MEMINFO = 0x200
FBCFG = 0x500
XLAT = 0x700
TARGET = DATA + 0x70000
STRAP_RECORDS = DATA + 0x78000
FBPA_METHOD = STOP + 0x200
OBJ = DATA + 0x48000
FB_ENTRIES = 0x43A0
FB = DATA + 0x40000
HEAP = DATA + 0x50000
ENTRY = DATA + 0x60000
V10 = 0x10100
NOT_RUN = 0xFFFFFFFF


def image(spec: list[int]) -> bytes:
    """Must match `image()` in vbios_memclk_tests.rs."""
    size, _ptr, _limit, _shift, table, version, hsize, base, ssize, scount, ecount = spec[:11]
    x = 0x1234_5678
    data = bytearray(size)
    for i in range(size):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        data[i] = (x >> 16) & 0xFF
    for k, v in enumerate((version, hsize, base, ssize, scount, ecount)):
        if table + k < size:
            data[table + k] = v
    return bytes(data)


def specs() -> list[list[int]]:
    """[size, pointer, limit, shift, table, version, header_size, base_size, strap_size,
    strap_count, entry_count, index, strap]"""
    out = []

    def add(version, hsize, base, ssize, scount=3, ecount=4, index=1, strap=1, size=0x400,
            table=0x40, pointer=None, limit=0xFFFF, shift=0):
        out.append([size, table if pointer is None else pointer, limit, shift, table, version, hsize,
                    base, ssize, scount, ecount, index, strap])

    # Header layouts, including sizes with no layout and unknown versions.
    for version, hsize in ((0x10, 8), (0x10, 9), (0x10, 0xB), (0x10, 0xC), (0x10, 0xD), (0x10, 0x20),
                           (0x11, 0xF), (0x11, 0x10), (0x11, 0x11), (0x11, 0x15), (0x11, 0x19),
                           (0x11, 0x1A), (0x11, 0x1B), (0x11, 0x1C), (0x11, 0x30), (0x12, 0x10),
                           (0x0F, 0x10), (0, 0)):
        add(version, hsize, 0xD if version == 0x10 else 0x11, 0xB if version == 0x10 else 0xC)
    # Base layouts.
    for base in (4, 5, 6, 9, 0xC, 0xD, 0xE, 0x20):
        add(0x10, 0xC, base, 0xB)
    for base in (0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x30):
        add(0x11, 0x1C, base, 0xC)
    # Strap layouts.
    for ssize in (7, 8, 9, 0xA, 0xB, 0xC, 0xD, 0xE, 0x20):
        add(0x10, 0xC, 0xD, ssize)
    for ssize in (7, 8, 9, 0xA, 0xB, 0xC, 0x20, 0x33, 0x34, 0x40):
        add(0x11, 0x1C, 0x14, ssize, size=0x800)
    # Indices and straps, including straps at and past the count.
    for index in (0, 2, 7):
        for strap in (0, 2, 3, 9):
            add(0x11, 0x1C, 0x15, 0x34, scount=3, index=index, strap=strap, size=0x800)
            add(0x10, 0xC, 0xE, 0xE, scount=3, index=index, strap=strap)
    add(0x10, 0xC, 0xD, 0xB, scount=0, strap=0)
    # Reads that run off the image: the header, an entry, a strap part.
    add(0x10, 8, 5, 9, size=0x44, table=0x40)
    add(0x10, 0xC, 0xD, 0xB, size=0x48, table=0x40)
    add(0x10, 0xC, 0xD, 0xB, size=0x60, table=0x40, index=3)
    add(0x11, 0x1C, 0x14, 0x34, size=0x100, table=0x40, index=0, strap=2)
    add(0x11, 0x10, 0x11, 8, size=0x52, table=0x40, index=0, strap=0)
    # Table pointer: none, at the limit, moved past it.
    add(0x10, 0xC, 0xD, 0xB, pointer=0)
    add(0x10, 0xC, 0xD, 0xB, pointer=0x40, limit=0x40, shift=0x100)
    add(0x10, 0xC, 0xD, 0xB, table=0x140, pointer=0x40, limit=0x3F, shift=0x100)
    add(0x10, 0xC, 0xD, 0xB, table=0x40, pointer=0x140, limit=0x100, shift=0xFFFFFF00)
    return out


def timing_image(spec: list[int]) -> bytes:
    """Must match `timing_image()` in vbios_memclk_tests.rs."""
    size, _ptr, _limit, _shift, table = spec[:5]
    x = 0x0BAD_5EED
    data = bytearray(size)
    for i in range(size):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        data[i] = (x >> 16) & 0xFF
    for k, v in enumerate(spec[5:11]):
        if table + k < size:
            data[table + k] = v
    return bytes(data)


def timing_specs() -> list[list[int]]:
    """[size, pointer, limit, shift, table, version, header_size, base_size, sub_size,
    sub_count, entry_count, index, type_2, extended]"""
    out = []

    def add(version=0x20, hsize=6, base=0x44, ssize=0xC, scount=2, ecount=3, index=1, type_2=0,
            extended=0, size=0x400, table=0x40, pointer=None, limit=0xFFFF, shift=0):
        out.append([size, table if pointer is None else pointer, limit, shift, table, version, hsize,
                    base, ssize, scount, ecount, index, type_2, extended])

    for version, hsize in ((0x20, 6), (0x20, 5), (0x20, 0x10), (0x10, 6), (0x21, 6), (0, 0)):
        add(version=version, hsize=hsize)
    for base in (0x20, 0x33, 0x34, 0x40, 0x41, 0x44, 0x45, 0x60):
        add(base=base)
    for ssize, scount in ((0, 0), (0xB, 0), (0xB, 1), (0xC, 1), (0x10, 4)):
        add(ssize=ssize, scount=scount)
    for index in (0, 2, 3, 9):
        for type_2 in (0, 1):
            for extended in (0, 1):
                add(index=index, type_2=type_2, extended=extended)
    add(size=0x41, table=0x40)
    add(size=0x80, table=0x40, index=1)
    add(size=0xE0, table=0x40, index=1, ssize=0x10, scount=4)
    add(pointer=0)
    add(table=0x140, pointer=0x40, limit=0x3F, shift=0x100)
    return out


def lcg_image(size: int, seed: int, patches: list[tuple[int, int]]) -> bytes:
    """Must match `lcg_image()` in vbios_memclk_tests.rs."""
    x = seed & 0xFFFFFFFF
    data = bytearray(size)
    for i in range(size):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        data[i] = (x >> 16) & 0xFF
    for off, value in patches:
        if off < size:
            data[off] = value
    return bytes(data)


MEMCLK = 0x40
TIMING = 0x500
DWORDS0 = 0x700
DWORDS1 = 0x720


def entry_specs() -> list[dict]:
    """Whole-entry cases for _nv000234rm. ctx: [memclk_ptr, timing_ptr, limit, shift, index,
    strap_arg, strap, flags (1: vbios +0x2c9, 2: +0x2d7, 4: type 2, 8: extended)]."""
    out = []
    seed = [0x51]

    def le(off: int, value: int, n: int) -> list[tuple[int, int]]:
        return [(off + k, (value >> (8 * k)) & 0xFF) for k in range(n)]

    def add(version, hsize, base, ssize, scount=2, ecount=3, index=1, strap=1, strap_arg=3,
            timing_index=1, h6=0, flags=0, size=0x800, timing=(0x20, 6, 0x44, 0xC, 2, 3),
            freq_zero=False, memclk_ptr=MEMCLK, timing_ptr=TIMING, counts=(4, 4), seeds=1):
        for _ in range(seeds):
            seed[0] += 1
            p = []
            p += [(MEMCLK + k, v) for k, v in enumerate((version, hsize, base, ssize, scount, ecount,
                                                         h6))]
            if version == 0x11:
                p += le(MEMCLK + 16, DWORDS0, 4) + [(MEMCLK + 20, counts[0])]
                p += le(MEMCLK + 21, DWORDS1, 4) + [(MEMCLK + 25, counts[1])]
            p += [(TIMING + k, v) for k, v in enumerate(timing)]
            entry = MEMCLK + hsize + index * (base + scount * ssize)
            if freq_zero:
                p += [(entry + 2, 0), (entry + 3, 0)]
            if timing_index is not None:
                p.append((entry + base + strap * ssize + (1 if version == 0x10 else 0), timing_index))
            out.append({"size": size, "seed": seed[0], "patches": p,
                        "ctx": [memclk_ptr, timing_ptr, 0xFFFF, 0, index, strap_arg, strap, flags]})

    for hsize in (8, 0xC):
        for base in (5, 9, 0xD, 0xE):
            add(0x10, hsize, base, 0xE, seeds=2)
    for ssize in (9, 0xA, 0xB, 0xC, 0xD, 0xE):
        add(0x10, 0xC, 0xE, ssize, seeds=3)
    for hsize in (0x10, 0x15, 0x1A, 0x1C):
        for base in (0x11, 0x13, 0x14):
            add(0x11, hsize, base, 0x34, seeds=2)
    for ssize in (8, 9, 0xA, 0xB, 0xC, 0x20, 0x34):
        for h6 in (0, 1, 8, 9):
            add(0x11, 0x1C, 0x14, ssize, h6=h6, seeds=2)
    for flags in range(16):
        add(0x11, 0x1C, 0x14, 0x34, flags=flags, seeds=3)
        add(0x10, 0xC, 0xE, 0xE, flags=flags)
    for timing_index in (0, 2, 3, 0xFF, None):
        add(0x11, 0x1C, 0x14, 0x34, timing_index=timing_index)
        add(0x10, 0xC, 0xE, 0xE, timing_index=timing_index)
    for timing in ((0x10, 6, 0x44, 0xC, 2, 3), (0x20, 6, 0x33, 0, 0, 3), (0x21, 6, 0x44, 0xC, 2, 3)):
        add(0x11, 0x1C, 0x14, 0x34, timing=timing)
    add(0x11, 0x1C, 0x14, 0x34, counts=(1, 1), seeds=3)
    add(0x11, 0x1C, 0x14, 0x34, freq_zero=True)
    add(0x10, 0xC, 0xE, 0xE, freq_zero=True)
    add(0x11, 0x1C, 0x14, 0x34, strap=2)
    add(0x10, 0xC, 0xE, 0xE, strap=5)
    add(0x11, 0x1C, 0x14, 0x34, index=3)
    add(0x11, 0x1C, 0x14, 0x34, index=0, strap=0)
    add(0x10, 0xC, 0xE, 0xE, index=2, strap=1)
    add(0x12, 0x1C, 0x14, 0x34)
    add(0x11, 0x1C, 0x14, 0x34, memclk_ptr=0)
    add(0x11, 0x1C, 0x14, 0x34, timing_ptr=0)
    add(0x11, 0x1C, 0x14, 0x34, size=0xB0)
    add(0x11, 0x1C, 0x14, 0x34, size=0x110)
    add(0x10, 0xC, 0xE, 0xE, size=0x80)
    add(0x11, 0x1C, 0x14, 0x34, size=0x510)
    add(0x11, 0x1C, 0x14, 0x34, size=0x710)
    return out


def fnv64(data: bytes) -> int:
    """Must match `fnv64()` in vbios_memclk_tests.rs."""
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def table_specs() -> list[dict]:
    """Whole-table cases for _nv045883rm. map: strap argument -> strap part (shorter than the
    strap count: the mapping refuses the rest)."""
    out = []
    seed = [0x900]

    def le(off: int, value: int, n: int) -> list[tuple[int, int]]:
        return [(off + k, (value >> (8 * k)) & 0xFF) for k in range(n)]

    def add(version=0x11, ecount=8, straps=1, mapping=(0,), scount=3, unused=(), timed=(),
            features=0, types=(), extended=0, flags_2c9=0, memclk_ptr=MEMCLK, seeds=1,
            hsize=None, base=None, ssize=None, size=0x800):
        hsize = hsize or (0x1C if version == 0x11 else 0xC)
        base = base or (0x14 if version == 0x11 else 0xE)
        ssize = ssize or (0x34 if version == 0x11 else 0xE)
        for _ in range(seeds):
            seed[0] += 1
            p = [(MEMCLK + k, v) for k, v in enumerate((version, hsize, base, ssize, scount, ecount,
                                                         0))]
            if version == 0x11:
                p += le(MEMCLK + 16, DWORDS0, 4) + [(MEMCLK + 20, 4)]
                p += le(MEMCLK + 21, DWORDS1, 4) + [(MEMCLK + 25, 4)]
            p += [(TIMING + k, v) for k, v in enumerate((0x20, 6, 0x44, 0xC, 2, 4))]
            stride = base + scount * ssize
            for i in range(min(ecount, 16)):
                entry = MEMCLK + hsize + i * stride
                if i in unused:
                    p += [(entry + 2, 0), (entry + 3, 0)]
                for k in range(scount):
                    at = entry + base + k * ssize + (1 if version == 0x10 else 0)
                    p.append((at, (i + k) % 4 if i in timed else 0xFF))
            out.append({"size": size, "seed": seed[0], "patches": p, "straps": straps,
                        "map": list(mapping), "features": features, "types": list(types),
                        "flags": flags_2c9 | (extended << 3), "memclk_ptr": memclk_ptr})

    add(seeds=3)
    add(ecount=16, seeds=2)
    add(ecount=16, unused=(0, 5, 6, 15), seeds=2)
    add(ecount=5, unused=(4,))
    add(ecount=3, unused=(0, 1, 2))
    add(ecount=1)
    add(ecount=0)
    add(ecount=20)
    add(straps=2, mapping=(0, 1), seeds=2)
    add(straps=3, mapping=(2, 0, 1), ecount=16, unused=(3,), seeds=2)
    add(straps=2, mapping=(0,), seeds=2)
    add(straps=2, mapping=(0, 7))
    add(straps=0)
    add(timed=(0, 2, 3), straps=2, mapping=(1, 0), types=(1, 2), extended=1, seeds=2)
    add(features=0x5A5A_0000_0000_0001)
    add(flags_2c9=1, seeds=2)
    add(version=0x10, seeds=3)
    add(version=0x10, ecount=16, unused=(2,), straps=2, mapping=(0, 1), timed=(1,), seeds=2)
    add(version=0x10, hsize=8, seeds=1)
    add(memclk_ptr=0)
    add(version=0x12)
    add(size=0x120, ecount=8)
    return out


def reg_value(seed: int, addr: int) -> int:
    """Must match `reg_value()` in vbios_memclk_tests.rs."""
    x = ((addr * 0x9E3779B1) ^ seed) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    return x


def target_specs() -> list[dict]:
    """Switch-target cases: a table from table_specs()'s builder, then fb overrides."""
    import random
    rng = random.Random(0x5EED)
    out = []
    tables = [t for t in table_specs() if t["memclk_ptr"] and t["size"] == 0x800 and t["straps"]]
    for n in range(160):
        table = tables[n % len(tables)]
        mem_type = [8, 8, 8, 0xE, 0xF, 0x10, 2, 3, 6, 7, 0xB, 10, 0xC, 0, 9][n % 15]
        dense = rng.random() < 0.7
        features = rng.getrandbits(64) if dense else rng.getrandbits(64) & rng.getrandbits(64)
        if n % 23 == 0:
            features = 0
        timing_filled = rng.random() < 0.5 and mem_type != 0xC
        out.append({
            "table": table,
            "mem_type": mem_type,
            "features": features,
            "flags": rng.choice([0, 1, 8, 0x10, 0x18, 0x101, 0x109]),
            "timing_filled": int(timing_filled),
            "fb_8cf1": rng.randrange(2),
            "boot_strap": rng.randrange(max(table["straps"], 1)),
            "requested": rng.randrange(4),
            "gpu_mask": rng.choice([0xFFFF, 0x0F0F, 0x00F0, 0, 0x8000]),
            "strap_masks": [rng.choice([0xFFFF, 0x0FF0, 0xF000, 0, 0x0002]) for _ in range(4)],
            "limits": [rng.choice([0, 1500, 3000, 3600, 0xFFFF]) for _ in range(4)],
            "khz": rng.choice([0, 999, 1000, 405000, 500000, 500001, 810000, 1502000, 3004000,
                               3505000, 0xFFFFFFFF]),
            "record": rng.randrange(2),
            "last": [rng.randrange(4) for _ in range(2)],
            "seed": rng.getrandbits(32),
        })
    return out


def strap_specs() -> list[dict]:
    """Strap mapping cases: memory info table at MEMINFO, FB configurations at FBCFG, strap
    translation at XLAT; `calls` are the strap arguments _nv000237rm is called with, in order."""
    import random
    rng = random.Random(0x57A9)
    out = []
    for n in range(160):
        hw = rng.choice([0, 1, 2, 3, 5, 9, 0x13, 0x1F, 0x100])
        p = []
        mi_count = rng.choice([1, 2, 4, 6, 8])
        mi_esize = rng.choice([4, 5, 6, 7, 0xB, 0xC, 0xD, 0xE, 0x16, 0x18, 0x16, 0x16])
        mi_hsize = rng.choice([5, 6, 4]) if n % 9 else 4
        mode = rng.choice([0, 0, 0, 0, 1, 4, 5, 0x18])
        mi_version = 0x10 if n % 13 else rng.choice([0x11, 0x0F])
        p += [(MEMINFO + k, v) for k, v in enumerate((mi_version, mi_hsize, mi_esize, mi_count, mode))]
        configs = rng.choice([1, 2, 3, 3, 4])
        for i in range(mi_count):
            at = MEMINFO + mi_hsize + i * mi_esize
            kind = rng.choice([3, 3, 3, 0, 1, 8, 0xE, 0xF, 7, 0xB])
            strap = hw if rng.random() < 0.6 else rng.randrange(0x20)
            slot = rng.randrange(configs) if rng.random() < 0.85 else rng.randrange(16)
            p += [(at, (strap & 0xF) << 4 | kind), (at + 4, (strap & 0x10) | slot | rng.randrange(8) << 5)]
        cf_count = configs * rng.choice([1, 2, 4]) if n % 11 else 0
        cf_esize = rng.choice([1, 2, 2, 3]) if n % 17 else 0
        cf_version = 0x10 if n % 19 else 0x20
        p += [(FBCFG + k, v) for k, v in enumerate((cf_version, 4, cf_esize, cf_count))]
        for i in range(cf_count):
            at = FBCFG + 4 + i * cf_esize
            p.append((at, rng.randrange(16) << 4 | (i % configs if rng.random() < 0.9 else 6)))
            if cf_esize > 1:
                p.append((at + 1, rng.randrange(8)))
        out.append({
            "size": 0x800, "seed": 0x700 + n, "patches": p, "hw": hw,
            "gpu_mask": rng.choice([0xFFFF, 0x0F0F, 0x00FF, 0x0001, 0]),
            "flags": rng.choice([0, 1, 2, 3, 2, 3, 2, 3]),  # 1: +0x2c8, 2: +0x2e7
            "meminfo": MEMINFO if n % 15 else 0,
            "configs": FBCFG if n % 14 else 0,
            "xlat": XLAT if rng.random() < 0.8 else 0,
            "xlat_max": rng.choice([0xF, 0xFF, 3, 0]),
            "mode4": rng.randrange(mi_count + 1),
            "calls": [rng.randrange(configs + 1) for _ in range(rng.choice([1, 2, 3]))],
            "parsed": mi_count,
        })
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify vectors and report; write nothing.")
    p.add_argument("--rm-object", default=None, help="Path to 580.178.04 nv-kernel.o_binary.")
    return p


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    unicorn, x86 = require_unicorn()
    parsed = parse_elf64_rm_object(discover_rm_object(options.rm_object))
    syms = parsed["defined"]
    text, rodata = link_rom_functions(
        parsed, NAMES, text_base=TEXT, rodata_base=RODATA, thunk_rax_addr=STOP + 0x100,
        thunks={"__x86_indirect_thunk_r10": STOP + 0x180},
    )
    uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    uc.mem_map(TEXT, (len(text) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(text))
    uc.mem_map(RODATA, (len(rodata) + 4095) & ~4095)
    uc.mem_write(RODATA, rodata)
    uc.mem_map(DATA, 0x400000)
    uc.mem_map(STACK, 0x10000)
    uc.mem_map(STOP, 4096)
    uc.mem_write(STOP + 0x100, b"\x90")
    uc.mem_write(FBPA_METHOD, b"\x90")
    uc.mem_write(STOP + 0x180, b"\x90")
    uc.mem_write(MODE4_METHOD, b"\x90")

    def address(n: str) -> int:
        return TEXT + syms[n]["st_value"]

    def w32(a: int, v: int) -> None:
        uc.mem_write(a, struct.pack("<I", v & 0xFFFFFFFF))

    def w64(a: int, v: int) -> None:
        uc.mem_write(a, struct.pack("<Q", v))

    def words(a: int, n: int) -> list[int]:
        return list(struct.unpack(f"<{n}I", uc.mem_read(a, 4 * n)))

    def ret(value: int) -> None:
        rsp = uc.reg_read(x86.UC_X86_REG_RSP)
        rip = struct.unpack("<Q", uc.mem_read(rsp, 8))[0]
        uc.reg_write(x86.UC_X86_REG_RAX, value)
        uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        uc.reg_write(x86.UC_X86_REG_RIP, rip)

    getters = (address("_nv049086rm"), address("_nv005245rm"))
    memset = address("_nv052705rm")
    logs = (address("_nv047869rm"), address("_nv047868rm"), address("_nv046745rm"),
            address("_nv046747rm"))
    strap_map = address("_nv000237rm")
    alloc = address("_nv052687rm")
    v10 = address("_nv013083rm")
    thunk = STOP + 0x100
    free = address("_nv052701rm")
    reg_read = address("_nv053907rm")
    hw_strap_read = address("_nv000354rm")
    copy = address("_nv052695rm")
    current = {"strap": 0, "map": None, "next": HEAP, "real_strap_map": False, "allocs": []}

    def hook(emu, pc, _size, _user):
        if pc in getters:
            ret(GPU)
        elif pc == memset:
            dst = emu.reg_read(x86.UC_X86_REG_RDI)
            value = emu.reg_read(x86.UC_X86_REG_RSI) & 255
            count = emu.reg_read(x86.UC_X86_REG_RDX) & 0xFFFFFFFF
            emu.mem_write(dst, bytes([value]) * count)
            ret(dst)
        elif pc in logs:
            ret(0)
        elif pc == alloc:
            # A bump allocator: distinct zeroed buffers, the first at HEAP.
            size = emu.reg_read(x86.UC_X86_REG_RDI) & 0xFFFFFFFF
            at = current["next"]
            current["next"] = at + max(0x1000, (size + 0xFFF) & ~0xFFF)
            current["allocs"].append((at, size))
            emu.mem_write(at, bytes(size))
            ret(at)
        elif pc == free:
            ret(0)
        elif pc == v10:
            ret(V10)
        elif pc == thunk:
            emu.reg_write(x86.UC_X86_REG_RIP, emu.reg_read(x86.UC_X86_REG_RAX))
        elif pc == STOP + 0x180:
            emu.reg_write(x86.UC_X86_REG_RIP, emu.reg_read(x86.UC_X86_REG_R10))
        elif pc == MODE4_METHOD:
            ret(current["mode4"])
        elif pc == hw_strap_read:
            ret(current["hw"])
        elif pc == copy:
            dst = emu.reg_read(x86.UC_X86_REG_RDI)
            src = emu.reg_read(x86.UC_X86_REG_RDX)
            n = emu.reg_read(x86.UC_X86_REG_RCX) & 0xFFFFFFFF
            emu.mem_write(dst, bytes(emu.mem_read(src, n)))
            ret(dst)
        elif pc == FBPA_METHOD:
            ret(current["fbpa"])
        elif pc == reg_read:
            ret(reg_value(current["reg_seed"], emu.reg_read(x86.UC_X86_REG_RCX) & 0xFFFFFFFF))
        elif pc == strap_map and not current["real_strap_map"]:
            strap, status = current["strap"], 0
            if current["map"] is not None:
                arg = emu.reg_read(x86.UC_X86_REG_RSI) & 0xFFFFFFFF
                mapping = current["map"]
                strap, status = (mapping[arg], 0) if arg < len(mapping) else (0, 0xFFFF)
            w32(emu.reg_read(x86.UC_X86_REG_RDX), strap)
            w32(emu.reg_read(x86.UC_X86_REG_RCX), 0xFF)
            ret(status)

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    regs = [x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX, x86.UC_X86_REG_RCX,
            x86.UC_X86_REG_R8, x86.UC_X86_REG_R9]

    def call(name: str, *args: int) -> int:
        sp = STACK + 0xF000
        w64(sp, STOP)
        for k, a in enumerate(args[6:]):
            w64(sp + 8 + 8 * k, a)
        for r, a in zip(regs, args):
            uc.reg_write(r, a)
        uc.reg_write(x86.UC_X86_REG_RSP, sp)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.emu_start(address(name), STOP, count=200000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not return")
        return uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF

    rows = []
    for spec in specs():
        size, pointer, limit, shift = spec[:4]
        index, strap = spec[11], spec[12]
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(IMAGE, image(spec))
        w64(GPU + 0x20C8, VBIOS)
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, size)
        w32(VBIOS + 0x3F4, pointer)
        w32(VBIOS + 0x1250, limit)
        w32(VBIOS + 0x124C, shift)
        w32(OFF, 0xDEAD)
        header_status = call("_nv013082rm", VBIOS, HDR, OFF)
        header = words(HDR, 16)
        table = struct.unpack("<I", uc.mem_read(OFF, 4))[0]
        entry_status = strap_status = NOT_RUN
        entry = [0] * 9
        part = [0] * 26
        if header_status == 0:
            uc.mem_write(OUT, bytes(0x100))
            entry_status = call("_nv013080rm", VBIOS, HDR, index, table, OUT)
            entry = words(OUT, 9)
            uc.mem_write(OUT, bytes(0x100))
            current["strap"] = strap
            strap_status = call("_nv013081rm", GPU, VBIOS, HDR, index, 0, table, OUT)
            part = words(OUT, 26)
        rows.append({
            "spec": spec, "header_status": header_status, "table": table, "header": header,
            "entry_status": entry_status, "entry": entry, "strap_status": strap_status,
            "strap": part,
        })

    timing_rows = []
    for spec in timing_specs():
        size, pointer, limit, shift = spec[:4]
        index, type_2, extended = spec[11], spec[12], spec[13]
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(STACK, bytes(0x10000))
        uc.mem_write(IMAGE, timing_image(spec))
        w64(GPU + 0x20C8, VBIOS)
        w64(GPU + 0x1EC0, FB)
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, size)
        w32(VBIOS + 0x3F0, pointer)
        w32(VBIOS + 0x1250, limit)
        w32(VBIOS + 0x124C, shift)
        w64(FB + 0x5B0, address("_nv045972rm"))
        strap = 2
        uc.mem_write(ENTRY, bytes(0xE0))
        uc.mem_write(ENTRY + 0xC0, bytes([strap]))
        uc.mem_write(FB + 0x89C5 + strap * 0x24, bytes([2 if type_2 else 1]))
        uc.mem_write(FB + 0x8CE2, bytes([extended]))
        status = call("_nv000298rm", VBIOS, GPU, index, ENTRY)
        entry = bytearray(uc.mem_read(ENTRY, 0xE0))
        pointer_field = struct.unpack_from("<Q", entry, 0xA0)[0]
        entry[0xA0:0xA8] = bytes(8)
        count = struct.unpack_from("<I", entry, 0xA8)[0]
        subs = words(HEAP, 3 * count) if pointer_field else []
        flag = uc.mem_read(FB + 0x8CD2, 1)[0]
        timing_rows.append({"spec": spec, "status": status, "entry": list(entry), "subs": subs,
                            "flag": flag})

    entry_rows = []
    for spec in entry_specs():
        memclk_ptr, timing_ptr, limit, shift, index, strap_arg, strap, flags = spec["ctx"]
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(STACK, bytes(0x10000))
        uc.mem_write(IMAGE, lcg_image(spec["size"], spec["seed"], spec["patches"]))
        w64(GPU + 0x20C8, VBIOS)
        w64(GPU + 0x1EC0, FB)
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, spec["size"])
        w32(VBIOS + 0x3F4, memclk_ptr)
        w32(VBIOS + 0x3F0, timing_ptr)
        w32(VBIOS + 0x1250, limit)
        w32(VBIOS + 0x124C, shift)
        uc.mem_write(VBIOS + 0x2C9, bytes([flags & 1]))
        uc.mem_write(VBIOS + 0x2D7, bytes([(flags >> 1) & 1]))
        w64(FB + 0x5B0, address("_nv045972rm"))
        uc.mem_write(FB + 0x89C5 + strap_arg * 0x24, bytes([2 if flags & 4 else 1]))
        uc.mem_write(FB + 0x8CE2, bytes([(flags >> 3) & 1]))
        current["strap"] = strap
        uc.mem_write(ENTRY, bytes([0xA5]) * 0xE0)
        status = call("_nv000234rm", GPU, index, strap_arg, ENTRY)
        entry = bytearray(uc.mem_read(ENTRY, 0xE0))
        if struct.unpack_from("<Q", entry, 0xA0)[0] == HEAP:
            entry[0xA0:0xA8] = bytes(8)
        entry_rows.append({**spec, "status": status, "entry": bytes(entry),
                           "flag": uc.mem_read(FB + 0x8CD2, 1)[0]})

    table_rows = []
    for spec in table_specs():
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(STACK, bytes(0x10000))
        uc.mem_write(IMAGE, lcg_image(spec["size"], spec["seed"], spec["patches"]))
        w64(GPU + 0x20C8, VBIOS)
        w64(GPU + 0x1EC0, FB)
        w64(GPU + 0x1ED0, OBJ)
        uc.mem_write(OBJ + 0x420, b"\x01")
        w32(FB + 0x8A80, spec["straps"])
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, spec["size"])
        w32(VBIOS + 0x3F4, spec["memclk_ptr"])
        w32(VBIOS + 0x3F0, TIMING)
        w32(VBIOS + 0x1250, 0xFFFF)
        uc.mem_write(VBIOS + 0x2C9, bytes([spec["flags"] & 1]))
        w64(FB + 0x5B0, address("_nv045972rm"))
        w64(FB + 0x758, address("_nv045475rm"))
        w64(FB + 0x4388, spec["features"])
        for k, t in enumerate(spec["types"]):
            uc.mem_write(FB + 0x89C5 + k * 0x24, bytes([t]))
        uc.mem_write(FB + 0x8CE2, bytes([(spec["flags"] >> 3) & 1]))
        current["map"] = spec["map"]
        status = call("_nv045883rm", GPU, FB)
        current["map"] = None
        block = bytearray(uc.mem_read(FB + FB_ENTRIES, max(spec["straps"], 1) * 0xE00))
        for at in range(0xA0, len(block), 0xE0):
            if HEAP <= struct.unpack_from("<Q", block, at)[0] < STACK:
                block[at:at + 8] = bytes(8)
        count = struct.unpack("<I", uc.mem_read(FB + 0x4394, 4))[0]
        used = [fnv64(bytes(block[(i + k * 16) * 0xE0:(i + k * 16 + 1) * 0xE0]))
                for k in range(spec["straps"]) for i in range(count)]
        table_rows.append({**spec, "status": status, "used": used, "hash": fnv64(bytes(block)),
                           "state": [struct.unpack("<I", uc.mem_read(FB + 0x8AC4, 4))[0],
                                     struct.unpack("<Q", uc.mem_read(FB + 0x4388, 8))[0],
                                     struct.unpack("<I", uc.mem_read(FB + 0x4390, 4))[0], count,
                                     uc.mem_read(FB + 0x8CD2, 1)[0]]})

    def build_table(spec: dict) -> None:
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(STACK, bytes(0x10000))
        uc.mem_write(IMAGE, lcg_image(spec["size"], spec["seed"], spec["patches"]))
        w64(GPU + 0x20C8, VBIOS)
        w64(GPU + 0x1EC0, FB)
        w64(GPU + 0x1ED0, OBJ)
        uc.mem_write(OBJ + 0x420, b"\x01")
        w32(FB + 0x8A80, spec["straps"])
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, spec["size"])
        w32(VBIOS + 0x3F4, spec["memclk_ptr"])
        w32(VBIOS + 0x3F0, TIMING)
        w32(VBIOS + 0x1250, 0xFFFF)
        uc.mem_write(VBIOS + 0x2C9, bytes([spec["flags"] & 1]))
        w64(FB + 0x5B0, address("_nv045972rm"))
        w64(FB + 0x758, address("_nv045475rm"))
        w64(FB + 0x4388, spec["features"])
        for k, t in enumerate(spec["types"]):
            uc.mem_write(FB + 0x89C5 + k * 0x24, bytes([t]))
        uc.mem_write(FB + 0x8CE2, bytes([(spec["flags"] >> 3) & 1]))
        current["map"] = spec["map"]
        call("_nv045883rm", GPU, FB)
        current["map"] = None

    target_rows = []
    for spec in target_specs():
        build_table(spec["table"])
        w64(FB + 0x5D8, address("_nv044293rm"))
        w64(FB + 0x5E0, address("_nv044291rm"))
        w64(FB + 0x5E8, address("_nv045566rm"))
        w64(FB + 0x638, address("_nv044288rm"))
        w64(FB + 0x6D0, address("_nv045583rm"))
        w64(GPU + 0x3A0, FBPA_METHOD)
        w32(FB + 0x4384, spec["mem_type"])
        w64(FB + 0x4388, spec["features"])
        w32(FB + 0x4390, spec["flags"])
        uc.mem_write(FB + 0x8CD2, bytes([spec["timing_filled"]]))
        uc.mem_write(FB + 0x8CF1, bytes([spec["fb_8cf1"]]))
        w32(FB + 0x8A84, spec["boot_strap"])
        w64(FB + 0x8A78, STRAP_RECORDS)
        for k in range(4):
            w64(STRAP_RECORDS + k * 0x28, spec["strap_masks"][k])
            uc.mem_write(FB + 0x89CC + k * 0x24, struct.pack("<H", spec["limits"][k]))
        for k, slot in enumerate(spec["last"]):
            w64(FB + 0x89A0 + 8 * k, FB + FB_ENTRIES + slot * 0xE0)
        current["fbpa"] = spec["gpu_mask"]
        current["reg_seed"] = spec["seed"]
        uc.mem_write(TARGET, bytes(0x200))
        w32(TARGET + 0x194, spec["requested"])
        first = call("_nv044293rm", GPU, FB, TARGET, spec["khz"], spec["record"])
        second = call("_nv044286rm", GPU, FB, TARGET) if first == 0 else NOT_RUN
        last = []
        for k in range(2):
            ptr = struct.unpack("<Q", uc.mem_read(FB + 0x89A0 + 8 * k, 8))[0]
            last.append(0xFFFFFFFF if ptr == 0 else ptr - (FB + FB_ENTRIES))
        target_rows.append({**spec, "first": first, "second": second, "last_after": last,
                            "target": bytes(uc.mem_read(TARGET, 0x1A8)).hex()})

    strap_rows = []
    strap_faults = 0
    for spec in strap_specs():
        uc.mem_write(DATA, bytes(0x200000))
        current["next"] = HEAP
        uc.mem_write(STACK, bytes(0x10000))
        uc.mem_write(IMAGE, lcg_image(spec["size"], spec["seed"], spec["patches"]))
        w64(GPU + 0x20C8, VBIOS)
        w64(GPU + 0x1EC0, FB)
        w64(GPU + 0x3A0, FBPA_METHOD)
        w64(VBIOS + 0x2E8, IMAGE)
        w32(VBIOS + 0x2F0, spec["size"])
        uc.mem_write(VBIOS + 0x2C8, bytes([spec["flags"] & 1]))
        uc.mem_write(VBIOS + 0x2E7, bytes([(spec["flags"] >> 1) & 1]))
        w32(VBIOS + 0x3DC, spec["meminfo"])
        w32(VBIOS + 0x3E0, spec["configs"])
        w32(VBIOS + 0x3D0, spec["xlat"])
        w32(VBIOS + 0x3CC, spec["xlat_max"])
        w32(VBIOS + 0x1250, 0xFFFF)
        w64(VBIOS + 0x170, MODE4_METHOD)
        current["allocs"] = []
        current["hw"] = spec["hw"]
        current["mode4"] = spec["mode4"]
        current["fbpa"] = spec["gpu_mask"]
        results = []
        current["real_strap_map"] = True
        try:
            for arg in spec["calls"]:
                status = call("_nv000237rm", GPU, arg, OUT, OUT + 4)
                results += [status, *struct.unpack("<2I", uc.mem_read(OUT, 8))]
        except unicorn.UcError:
            # A memory info slot >= 5 overwrites the boot index the original then writes through:
            # memory corruption in the original, not behavior to match.
            strap_faults += 1
            continue
        finally:
            current["real_strap_map"] = False
        view = bytearray(uc.mem_read(FB + 0x89B0, 0x248))
        # _nv000299rm allocates n * 0x28 (n <= 5), _nv000180rm count * 0x24: never the same size.
        parsed_ptr = next((a for a, n in current["allocs"] if n % 0x24 == 0 and n % 0x28), 0)
        configs_ptr = next((a for a, n in current["allocs"] if n % 0x28 == 0), 0)
        for at, ptr in ((0, parsed_ptr), (0xC8, configs_ptr)):
            # A memory info slot copy can overwrite these fields: keep such bytes as they are.
            if struct.unpack_from("<Q", view, at)[0] == ptr:
                struct.pack_into("<Q", view, at, 1 if ptr else 0)
        parsed = bytes(uc.mem_read(parsed_ptr, spec["parsed"] * 0x24)) if parsed_ptr else b""
        configs = []
        if configs_ptr:
            for k in range(5):
                mask, kind, valid = struct.unpack_from("<QIB", uc.mem_read(configs_ptr + k * 0x28, 13))
                configs += [mask, kind, valid]
        strap_rows.append({**spec, "results": results, "view": view.hex(), "parsed_hex": parsed.hex(),
                           "config_words": configs})

    def arr(xs: list[int]) -> str:
        return "[" + ", ".join(f"{x:#x}" for x in xs) + "]"

    lines = [
        "// Generated by tools/generate_vbios_memclk_oracle.py; do not edit.",
        "// Original _nv013082rm / _nv013080rm / _nv013081rm results on synthetic images.",
        "const CASES: &[Case] = &[",
    ]
    for r in rows:
        lines.append(
            f"    Case {{ spec: {arr(r['spec'])}, header_status: {r['header_status']:#x}, "
            f"table: {r['table']:#x}, header: {arr(r['header'])}, "
            f"entry_status: {r['entry_status']:#x}, entry: {arr(r['entry'])}, "
            f"strap_status: {r['strap_status']:#x}, strap: {arr(r['strap'])} }},"
        )
    lines.append("];")
    lines.append("// Original _nv000298rm (version 0x20, GM200 slot 0x5b0) on synthetic timing tables.")
    lines.append("const TIMING_CASES: &[TimingCase] = &[")
    for r in timing_rows:
        lines.append(
            f"    TimingCase {{ spec: {arr(r['spec'])}, status: {r['status']:#x}, flag: {r['flag']}, "
            f"entry: {arr(r['entry'])}, subs: &{arr(r['subs'])} }},"
        )
    lines.append("];")
    lines.append("// Original _nv000237rm (with _nv000180rm, _nv000299rm) on synthetic images.")
    lines.append("const STRAP_CASES: &[StrapCase] = &[")
    for r in strap_rows:
        patches = ", ".join(f"({o:#x}, {v:#x})" for o, v in r["patches"])
        lines.append(
            f"    StrapCase {{ seed: {r['seed']:#x}, patches: &[{patches}], hw: {r['hw']:#x}, "
            f"gpu_mask: {r['gpu_mask']:#x}, flags: {r['flags']}, meminfo: {r['meminfo']:#x}, "
            f"configs: {r['configs']:#x}, xlat: {r['xlat']:#x}, xlat_max: {r['xlat_max']:#x}, "
            f"mode4: {r['mode4']}, calls: &{arr(r['calls'])}, results: &{arr(r['results'])}, "
            f"view: \"{r['view']}\", parsed: \"{r['parsed_hex']}\", "
            f"config_words: &{arr(r['config_words'])} }},"
        )
    lines.append("];")
    lines.append("// Original _nv044293rm then _nv044286rm (GM200 slots 0x5d8, 0x5f0) on tables built by")
    lines.append("// _nv045883rm (TABLE_CASES[table]), with framebuffer overrides.")
    lines.append("const TARGET_CASES: &[TargetCase] = &[")
    all_tables = table_specs()
    for r in target_rows:
        t = all_tables.index(next(x for x in all_tables if x["seed"] == r["table"]["seed"]))
        lines.append(
            f"    TargetCase {{ table: {t}, mem_type: {r['mem_type']:#x}, features: {r['features']:#x}, "
            f"flags: {r['flags']:#x}, timing_filled: {r['timing_filled']}, fb_8cf1: {r['fb_8cf1']}, "
            f"boot_strap: {r['boot_strap']}, requested: {r['requested']}, gpu_mask: {r['gpu_mask']:#x}, "
            f"strap_masks: {arr(r['strap_masks'])}, limits: {arr(r['limits'])}, khz: {r['khz']:#x}, "
            f"record: {r['record']}, last: {arr(r['last'])}, seed: {r['seed']:#x}, "
            f"first: {r['first']:#x}, second: {r['second']:#x}, last_after: {arr(r['last_after'])}, "
            f"target: \"{r['target']}\" }},"
        )
    lines.append("];")
    lines.append("// Original _nv045883rm (GM200) on synthetic images: the whole entry table.")
    lines.append("const TABLE_CASES: &[TableCase] = &[")
    for r in table_rows:
        patches = ", ".join(f"({o:#x}, {v:#x})" for o, v in r["patches"])
        lines.append(
            f"    TableCase {{ size: {r['size']:#x}, seed: {r['seed']:#x}, patches: &[{patches}], "
            f"memclk_ptr: {r['memclk_ptr']:#x}, straps: {r['straps']}, map: &{arr(r['map'])}, "
            f"types: &{arr(r['types'])}, flags: {r['flags']:#x}, features: {r['features']:#x}, "
            f"status: {r['status']:#x}, state: ({r['state'][0]:#x}, {r['state'][1]:#x}, "
            f"{r['state'][2]:#x}, {r['state'][3]}, {r['state'][4]}), hash: {r['hash']:#x}, "
            f"used: &{arr(r['used'])} }},"
        )
    lines.append("];")
    lines.append("// Original _nv000234rm (GM200 framebuffer) on synthetic images: whole entries.")
    lines.append("const ENTRY_CASES: &[EntryCase] = &[")
    for r in entry_rows:
        patches = ", ".join(f"({o:#x}, {v:#x})" for o, v in r["patches"])
        lines.append(
            f"    EntryCase {{ size: {r['size']:#x}, seed: {r['seed']:#x}, patches: &[{patches}], "
            f"ctx: {arr(r['ctx'])}, status: {r['status']:#x}, flag: {r['flag']}, "
            f"entry: \"{r['entry'].hex()}\" }},"
        )
    lines.append("];")
    write_or_check_text(
        ROOT / "src/nvidia/src/gpu/vbios_memclk_vectors.rs",
        "\n".join(lines) + "\n",
        options.check,
        "VBIOS memory clock table vectors",
    )
    write_or_check_json(
        ROOT / "reports/vbios-memclk-table-oracle.json",
        {
            "artifact_sha256": DIGEST,
            "functions": NAMES,
            "scripted": ["_nv049086rm", "_nv005245rm", "_nv052705rm (memset)", "loggers",
                         "_nv000237rm (strap mapping: returns the case strap, except in the strap cases)",
                         "_nv000354rm (hardware strap)", "VBIOS +0x170 (mode 4 match)"],
            "cases": len(rows),
            "timing_cases": len(timing_rows),
            "entry_cases": len(entry_rows),
            "table_cases": len(table_rows),
            "target_cases": len(target_rows),
            "strap_cases": len(strap_rows),
            "strap_cases_dropped_original_faults": strap_faults,
        },
        options.check,
        "VBIOS memory clock table report",
    )
    print(len(rows), "memory clock table cases,", len(timing_rows), "timing cases,",
          len(entry_rows), "entry cases,", len(table_rows), "table cases,",
          len(target_rows), "target cases,", len(strap_rows), "strap cases",
          f"({strap_faults} dropped: the original faults)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
