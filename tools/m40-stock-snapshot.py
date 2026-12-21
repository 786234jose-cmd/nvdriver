#!/usr/bin/env python3
"""Read-only BAR0 register snapshot tool for Tesla M40 under stock NVIDIA 580.

PREPARED ONLY -- DO NOT RUN WITHOUT OWNER APPROVAL ON THE TOWER.

Safety design:
- Strictly read-only: opens sysfs ``resource0`` with ``os.O_RDONLY`` and maps it
  with ``mmap.PROT_READ`` only. Contains zero BAR0 write paths, no ``/dev/mem``
  fallback, and no clock/offset/service control calls.
- Defaults to ``--dry-run`` (prints the register plan and touches no device file).
- Actual hardware reads require BOTH ``--run-on-tower`` AND ``--owner-approved``.
- Validates PCI vendor/device (``10de:17fd``), bound driver (``nvidia``), device
  power state (``active`` if sysfs reports ``runtime_status``), ``PMC_BOOT_0``
  (GM200), and ``nvidia-smi`` read-only state before AND after reading.
- Aborts immediately on ``0xffffffff`` or ``0xbadx_xxxx`` (PRI fault word), or
  if driver version, P-state, graphics clock, memory clock, ``PMC_BOOT_0``, or
  ``CRYSTAL_STRAP`` changes between start and end.
- Never touches ``~/qwen_swap.py``, ``~/serve_qwen4.sh``, ``~/llama-deploy/``,
  or memory clock offsets.

Documentation: ``docs/m40-stock-snapshot.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import mmap
import os
import pathlib
import re
import stat
import struct
import subprocess
import sys
from typing import Callable, Iterable, Iterator

EXPECTED_VENDOR = 0x10DE
EXPECTED_DEVICE = 0x17FD
EXPECTED_DRIVER = "nvidia"
BAR0_BYTES = 16 << 20
MAX_FBPA_PARTS = 16
LOCK_PATH = pathlib.Path("/tmp/m40.lock")
NVIDIA_SMI_TIMEOUT_S = 30
REG_PMC_BOOT_0 = 0x000000
REG_CRYSTAL_STRAP = 0x101000
REG_PARTS = 0x022438
REG_PMASK = 0x021D38
BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")

# Each entry: (offset, name, group, source, harmless_note)
STATIC_REGISTERS: tuple[tuple[int, str, str, str, str], ...] = (
    # Identity & straps (re-read at end to confirm stability)
    (0x000000, "PMC_BOOT_0", "identity", "gm107_clock.rs:111; maxwell_clock.rs:141; gm200_clock_boost.rs:740", "Static chip ID latch; pure read."),
    (0x101000, "CRYSTAL_STRAP", "identity", "gm107_clock.rs:34; maxwell_clock.rs:18; mclk.py:58", "Power-on strap latch; pure read."),
    (0x022438, "PTOP_FBPA_COUNT", "identity", "mclk.py:226", "Hardware partition count fuse; pure read."),
    (0x021D38, "FBP_DISABLE_MASK", "identity", "mclk.py:227", "Floorsweep disable mask; pure read."),
    # Boot / load voltage PWM (read-only)
    (0x020340, "VID0_PWM_PERIOD", "voltage", "nvml_ctrl.rs:6193,6274; gm107_p0_boost.rs:18", "PWM period config reg; pure read."),
    (0x020344, "VID0_PWM_DUTY", "voltage", "nvml_ctrl.rs:6193,6274; gm107_p0_boost.rs:19", "PWM duty config reg; pure read."),
    # Core PLLs, OneSrc muxes, dividers (GPC/XBAR/SYS/NVD/LTC)
    (0x00E800, "SPPLL0_CFG", "core_clocks", "gm200_clock_boost.rs:53,745; pmu_level.rs", "PLL control/lock status; no RTC."),
    (0x00E804, "SPPLL0_COEFF", "core_clocks", "gm200_clock_boost.rs:55,749; pmu_level.rs", "PLL M/N/PL coeff latch; pure read."),
    (0x00E820, "SPPLL1_CFG", "core_clocks", "maxwell_clock.rs:21", "PLL control/lock status; no RTC."),
    (0x00E824, "SPPLL1_COEFF", "core_clocks", "maxwell_clock.rs:22", "PLL M/N/PL coeff latch; pure read."),
    (0x137100, "SEL_VCO", "core_clocks", "maxwell_clock.rs:19; gm200_clock_boost.rs:65,1155", "Clock mux select reg; pure read."),
    (0x137000, "GPCPLL_CFG", "core_clocks", "maxwell_clock.rs:66; gm200_clock_boost.rs:72", "PLL control/lock status; read-only is safe (only write+SEL_VCO wedged M40 on 2026-12-06)."),
    (0x137004, "GPCPLL_COEFF", "core_clocks", "maxwell_clock.rs:67; gm200_clock_boost.rs:75", "PLL M/N/PL coeff latch; pure read."),
    (0x13700C, "GPCPLL_CFG2", "core_clocks", "maxwell_clock.rs:69", "PLL SDM/cfg2 latch; pure read."),
    (0x137014, "GPCPLL_DVFS1", "core_clocks", "maxwell_clock.rs:70; gm200_clock_boost.rs:77", "NAPLL/SDM config latch; pure read."),
    (0x137040, "XBARPLL_CFG", "core_clocks", "maxwell_clock.rs:80", "PLL control/lock status; no RTC."),
    (0x137044, "XBARPLL_COEFF", "core_clocks", "maxwell_clock.rs:81", "PLL coeff latch; pure read."),
    (0x13704C, "XBARPLL_CFG2", "core_clocks", "maxwell_clock.rs:83", "PLL cfg2 latch; pure read."),
    (0x137050, "XBARPLL_SSD0", "core_clocks", "maxwell_clock.rs:84", "PLL SDM latch; pure read."),
    (0x1370E0, "SYSPLL_CFG", "core_clocks", "maxwell_clock.rs:94", "PLL control/lock status; no RTC."),
    (0x1370E4, "SYSPLL_COEFF", "core_clocks", "maxwell_clock.rs:95", "PLL coeff latch; pure read."),
    (0x1370EC, "SYSPLL_CFG2", "core_clocks", "maxwell_clock.rs:97", "PLL cfg2 latch; pure read."),
    (0x1370F0, "SYSPLL_SSD0", "core_clocks", "maxwell_clock.rs:98", "PLL SDM latch; pure read."),
    (0x137120, "GPC_REF_SRC", "core_clocks", "maxwell_clock.rs:64; gm200_clock_boost.rs:82", "Refclk mux select; pure read."),
    (0x137128, "XBAR_REF_SRC", "core_clocks", "maxwell_clock.rs:78", "Refclk mux select; pure read."),
    (0x13713C, "SYS_REF_SRC", "core_clocks", "maxwell_clock.rs:92", "Refclk mux select; pure read."),
    (0x137140, "GPC_REF_DIV", "core_clocks", "maxwell_clock.rs:65; gm200_clock_boost.rs:84", "Refclk LDIV latch; pure read."),
    (0x137148, "XBAR_REF_DIV", "core_clocks", "maxwell_clock.rs:79", "Refclk LDIV latch; pure read."),
    (0x13715C, "SYS_REF_DIV", "core_clocks", "maxwell_clock.rs:93", "Refclk LDIV latch; pure read."),
    (0x137160, "GPC_ALT_SRC", "core_clocks", "maxwell_clock.rs:62; gm200_clock_boost.rs:86", "OneSrc mux select; pure read."),
    (0x137164, "LTC_ALT_SRC", "core_clocks", "gm200_clock_boost.rs:88,1159", "OneSrc mux select; pure read."),
    (0x137168, "XBAR_ALT_SRC", "core_clocks", "maxwell_clock.rs:76; gm200_clock_boost.rs:90", "OneSrc mux select; pure read."),
    (0x13717C, "SYS_ALT_SRC", "core_clocks", "maxwell_clock.rs:90; gm200_clock_boost.rs:92", "OneSrc mux select; pure read."),
    (0x137180, "NVDCLK_SRC", "core_clocks", "maxwell_clock.rs:102", "OneSrc mux select; pure read."),
    (0x1371D0, "GPC_ALT_DIV", "core_clocks", "maxwell_clock.rs:63; gm200_clock_boost.rs:94", "OneSrc LDIV latch; pure read."),
    (0x1371D4, "LTC_ALT_DIV", "core_clocks", "gm200_clock_boost.rs:96; 2026-12-06 recording", "OneSrc LDIV latch; pure read."),
    (0x1371D8, "XBAR_ALT_DIV", "core_clocks", "maxwell_clock.rs:77; gm200_clock_boost.rs:98", "OneSrc LDIV latch; pure read."),
    (0x13726C, "SYS_ALT_DIV", "core_clocks", "maxwell_clock.rs:91; gm200_clock_boost.rs:100", "OneSrc LDIV latch; pure read."),
    (0x137270, "NVDCLK_LDIV", "core_clocks", "maxwell_clock.rs:103", "OneSrc LDIV latch; pure read."),
    # Memory PLLs & muxes (settles b-vbios-crosscheck open item #1)
    (0x132000, "DRAMPLL_CFG", "mclk_plls", "gm107_clock.rs:41; mclk.py:314", "MPLL control/status; no RTC."),
    (0x132004, "DRAMPLL_COEFF", "mclk_plls", "gm107_clock.rs:42; mclk.py:328,674", "MPLL M/N/P coeff latch; settles P2=1 vs P2=2."),
    (0x132020, "REFMPLL_CFG", "mclk_plls", "gm107_clock.rs:37; gm200_clock_boost.rs:144", "REFMPLL control/status; no RTC."),
    (0x132024, "REFMPLL_COEFF", "mclk_plls", "gm107_clock.rs:38; mclk.py:313,668", "REFMPLL M/N/P coeff latch; settles SDM split."),
    (0x132028, "REFMPLL_CFG2_STEP", "mclk_plls", "gm200_clock_boost.rs:146; mclk.py:320", "REFMPLL cfg2/step latch; pure read."),
    (0x13202C, "REFMPLL_MODE", "mclk_plls", "gm107_clock.rs:39; gm200_clock_boost.rs:147", "REFMPLL SDM enable/mode latch; pure read."),
    (0x132030, "REFMPLL_SSD0", "mclk_plls", "gm107_clock.rs:40; mclk.py:317", "REFMPLL SDM/fraction latch; pure read."),
    (0x132034, "REFMPLL_SSD1", "mclk_plls", "gm200_clock_boost.rs:149; mclk.py:318,669", "REFMPLL SDM/fraction latch; pure read."),
    (0x132040, "REFMPLL_CTRL_40", "mclk_plls", "stock _nv020816rm Phase A; mclk.py:402,423", "REFMPLL misc config latch; read by stock."),
    (0x137300, "DRAMCLK_ALT_SWITCH", "mclk_plls", "gm200_clock_boost.rs:133,772", "DRAM bypass switch latch; pure read."),
    (0x137310, "DRAMCLK_ALT_LDIV", "mclk_plls", "gm200_clock_boost.rs:134,773", "DRAM bypass LDIV latch; pure read."),
    (0x137320, "REFMPLL_REF_SRC", "mclk_plls", "gm107_clock.rs:36; mclk.py:316", "REFMPLL refclk mux; pure read."),
    (0x137360, "DRAMCLK_ALT_SRC", "mclk_plls", "gm200_clock_boost.rs:136,771", "DRAM alt mux; pure read."),
    (0x137380, "DRAMCLK_ALT_MODE", "mclk_plls", "gm200_clock_boost.rs:137,770", "DRAM alt mode latch; pure read."),
    (0x137390, "FBPA_PLL_STATUS", "mclk_plls", "gm200_clock_boost.rs:138,791; mclk.py:322,330", "Polled PLL ready/lock status; no RTC."),
    (0x1373EC, "FBIO_MODE_3EC", "mclk_plls", "stock _nv020816rm Phase A; mclk.py:339", "FBIO clock config latch; read by stock."),
    (0x1373F0, "DRAMCLK_BYPASS_CTRL", "mclk_plls", "gm200_clock_boost.rs:139,775; mclk.py:341", "DRAM bypass control latch; pure read."),
    (0x1373F4, "FBIO_MODE_SWITCH", "mclk_plls", "gm107_clock.rs:35; mclk.py:667; stock _nv020816rm", "MCLK source mux; pure read."),
    (0x1373F8, "FBIO_MODE_3F8", "mclk_plls", "stock _nv020816rm Phase A (m40-mclk-builder.md:144)", "FBIO clock mode latch; read by stock."),
    # GDDR5 Mode Registers MR0..MR8, MR15 (settles b-vbios-crosscheck open item #2: 0x10f348)
    (0x10F300, "FBPA_MR0", "fb_mode_regs", "mclk.py:224,914; stock _nv045782rm", "Shadowed MR0 latch; pure read."),
    (0x10F330, "FBPA_MR1", "fb_mode_regs", "mclk.py:224,914; stock _nv045782rm", "Shadowed MR1 latch; pure read."),
    (0x10F334, "FBPA_MR2", "fb_mode_regs", "mclk.py:224,914; stock _nv045782rm", "Shadowed MR2 latch; pure read."),
    (0x10F338, "FBPA_MR3", "fb_mode_regs", "mclk.py:224,914; stock _nv020816rm Phase E", "Shadowed MR3 latch; pure read."),
    (0x10F33C, "FBPA_MR4", "fb_mode_regs", "mclk.py:224,914; stock _nv020816rm Phase A", "Shadowed MR4 latch; pure read."),
    (0x10F340, "FBPA_MR5", "fb_mode_regs", "mclk.py:224,914; stock _nv045782rm", "Shadowed MR5 latch; pure read."),
    (0x10F344, "FBPA_MR6", "fb_mode_regs", "mclk.py:224,914; stock _nv045782rm", "Shadowed MR6 latch; pure read."),
    (0x10F348, "FBPA_MR7", "fb_mode_regs", "mclk.py:225,914; stock _nv020816rm Phase A", "Shadowed MR7 latch; settles bit 8 (0x100)."),
    (0x10F34C, "FBPA_MR15", "fb_mode_regs", "mclk.py:225,914", "Shadowed MR15 latch; pure read."),
    (0x10F354, "FBPA_MR8", "fb_mode_regs", "mclk.py:225,914; stock _nv045782rm", "Shadowed MR8 latch; pure read."),
    # FBPA timing & pad/config registers (read by stock _nv020816rm / _nv045806rm / mclk.py)
    (0x10F200, "FBPA_CFG0_200", "fb_timings", "stock _nv045581rm(0x200); mclk.py:369,465,616", "FBPA config latch (bit 31 only triggers on write); settles bits [29:27]."),
    (0x10F224, "FBPA_TIMING_224", "fb_timings", "stock _nv045806rm; mclk.py:549", "FBPA timing latch; pure read."),
    (0x10F248, "FBPA_TIMING_T10", "fb_timings", "stock _nv045806rm; mclk.py:479", "FBPA timing t[10]; pure read."),
    (0x10F24C, "FBPA_TIMING_24C", "fb_timings", "stock _nv045806rm; mclk.py:548", "FBPA timing latch; pure read."),
    (0x10F250, "FBPA_TIMING_250", "fb_timings", "stock _nv045806rm; mclk.py:544", "FBPA timing latch; pure read."),
    (0x10F290, "FBPA_TIMING_T0", "fb_timings", "stock _nv045806rm; mclk.py:479", "FBPA timing t[0]; pure read."),
    (0x10F294, "FBPA_TIMING_T1", "fb_timings", "stock _nv045806rm; mclk.py:479,559", "FBPA timing t[1]; pure read."),
    (0x10F298, "FBPA_TIMING_T2", "fb_timings", "stock _nv020816rm Phase A; _nv045806rm; mclk.py:479", "FBPA timing t[2]; pure read."),
    (0x10F29C, "FBPA_TIMING_T3", "fb_timings", "stock _nv045806rm; mclk.py:479", "FBPA timing t[3]; pure read."),
    (0x10F2A0, "FBPA_TIMING_T4", "fb_timings", "stock _nv045806rm; mclk.py:480", "FBPA timing t[4]; pure read."),
    (0x10F2A4, "FBPA_TIMING_T5", "fb_timings", "stock _nv045806rm; mclk.py:480", "FBPA timing t[5]; pure read."),
    (0x10F2A8, "FBPA_TIMING_T6", "fb_timings", "stock _nv045806rm; mclk.py:480", "FBPA timing t[6]; pure read."),
    (0x10F2AC, "FBPA_TIMING_T7", "fb_timings", "stock _nv045806rm; mclk.py:480", "FBPA timing t[7]; pure read."),
    (0x10F2CC, "FBPA_TIMING_T8", "fb_timings", "stock _nv045806rm; mclk.py:480", "FBPA timing t[8]; pure read."),
    (0x10F2E8, "FBPA_TIMING_T9", "fb_timings", "stock _nv045806rm; mclk.py:481", "FBPA timing t[9]; pure read."),
    (0x10FEC4, "FBPA_TIMING_EC4", "fb_timings", "stock _nv045806rm; mclk.py:550", "FBPA timing latch; pure read."),
    (0x10FEC8, "FBPA_TIMING_EC8", "fb_timings", "stock _nv045703rm; mclk.py:552", "FBPA timing latch; pure read."),
    (0x10F604, "FBPA_FBIO_604", "fb_timings", "stock _nv020816rm Phase A; _nv045806rm; mclk.py:500", "FBIO config latch; pure read."),
    (0x10F60C, "FBPA_FBIO_60C", "fb_timings", "stock _nv020816rm Phase A; mclk.py:452", "FBIO config latch; pure read."),
    (0x10F610, "FBPA_FBIO_610", "fb_timings", "stock _nv045806rm; mclk.py:501", "FBIO config latch; pure read."),
    (0x10F614, "FBPA_FBIO_614", "fb_timings", "stock _nv045806rm; mclk.py:501", "FBIO config latch; pure read."),
    (0x10F65C, "FBPA_FBIO_65C", "fb_timings", "mclk.py:439; stock _nv045822rm", "FBIO config latch; pure read."),
    (0x10F670, "FBPA_FBIO_670", "fb_timings", "stock _nv020816rm Phase A; mclk.py:438,466", "FBIO config latch; pure read."),
    (0x10F694, "FBPA_FBIO_694", "fb_timings", "stock _nv020816rm Phase A; mclk.py:450", "Byte-lane config latch; pure read."),
    (0x10F698, "FBPA_FBIO_698", "fb_timings", "mclk.py:381,443,446; RECORDED:33", "Byte-lane config latch; pure read."),
    (0x10F69C, "FBPA_FBIO_69C", "fb_timings", "mclk.py:382,444,447; RECORDED:34", "Byte-lane config latch; pure read."),
    (0x10F6B8, "FBPA_FBIO_6B8", "fb_timings", "mclk.py:440; RECORDED:61", "Byte-lane config latch; pure read."),
    (0x10F6BC, "FBPA_FBIO_6BC", "fb_timings", "mclk.py:441; RECORDED:62", "Byte-lane config latch; pure read."),
    (0x10F800, "FBPA_FBIO_800", "fb_timings", "stock _nv020816rm Phase A; mclk.py:406,426,603", "FBIO mode config latch; pure read."),
    (0x10F808, "FBPA_FBIO_808", "fb_timings", "stock _nv020816rm Phase A; _nv045806rm; mclk.py:526", "FBIO config latch; pure read."),
    (0x10F824, "FBPA_FBIO_824", "fb_timings", "stock _nv020816rm Phase A; mclk.py:401,464", "FBIO config latch; pure read."),
    (0x10F82C, "FBPA_FBIO_82C", "fb_timings", "stock _nv045806rm; mclk.py:469", "FBIO config latch; pure read."),
    (0x10F830, "FBPA_FBIO_830", "fb_timings", "stock _nv020816rm Phase A; _nv045806rm; mclk.py:407", "FBIO config latch (bit 24 only stalls on write); pure read."),
    (0x10F870, "FBPA_FBIO_870", "fb_timings", "stock _nv045806rm; mclk.py:527", "FBIO config latch; pure read."),
    (0x10F978, "FBPA_FBIO_978", "fb_timings", "stock _nv020816rm Phase A; mclk.py:384,399,581", "FBIO training config latch; pure read."),
    (0x100770, "FBHUB_CFG_770", "fb_timings", "stock _nv045806rm; mclk.py:536", "FBHUB config latch; pure read."),
    (0x100778, "FBHUB_CFG_778", "fb_timings", "stock _nv045806rm; mclk.py:543", "FBHUB config latch; pure read."),
    # P0_EXTRA: 26 regs observed on M40 under stock 580 P0 (b-vbios-crosscheck open item #3)
    (0x10F288, "P0_EXTRA_288", "p0_extra", "mclk.py:20; mclk_run.log:146; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F2C4, "P0_EXTRA_2C4", "p0_extra", "mclk.py:20; mclk_run.log:147; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F2C8, "P0_EXTRA_2C8", "p0_extra", "mclk.py:20; mclk_run.log:148; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F2E0, "P0_EXTRA_2E0", "p0_extra", "mclk.py:20; mclk_run.log:149; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F2EC, "P0_EXTRA_2EC", "p0_extra", "mclk.py:21; mclk_run.log:150; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F67C, "P0_EXTRA_67C", "p0_extra", "mclk.py:21; mclk_run.log:151", "Assumed latch; not read by mclk.py or _nv045806rm (absent from M40 580 note:3543)."),
    (0x10F6A8, "P0_EXTRA_6A8", "p0_extra", "mclk.py:21; mclk_run.log:152; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F6AC, "P0_EXTRA_6AC", "p0_extra", "mclk.py:21; mclk_run.log:153; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F6B0, "P0_EXTRA_6B0", "p0_extra", "mclk.py:22; mclk_run.log:154; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
    (0x10F6B4, "P0_EXTRA_6B4", "p0_extra", "mclk.py:22; mclk_run.log:155; M40 580 note:3543", "Assumed latch; not read by mclk.py or _nv045806rm."),
) + tuple(
    (
        0x10F6C0 + i * 4,
        f"P0_EXTRA_{0x6C0 + i * 4:03X}",
        "p0_extra",
        f"mclk.py:22; mclk_run.log:{156 + i}; M40 580 note:3543",
        "Assumed latch; not read by mclk.py or _nv045806rm.",
    )
    for i in range(16)
)

OPEN_QUESTION_REGS: set[int] = {
    0x132004,
    0x132024,
    0x132030,
    0x132034,
    0x1373F4,
    0x10F348,
    0x10F200,
    0x10F288,
    0x10F2C4,
    0x10F2C8,
    0x10F2E0,
    0x10F2EC,
    0x10F67C,
    0x10F6A8,
    0x10F6AC,
    0x10F6B0,
    0x10F6B4,
} | {0x10F6C0 + i * 4 for i in range(16)}


class SnapshotAbort(RuntimeError):
    """Raised when any pre-check, read, or post-check detects an unsafe condition."""


def is_pri_fault_word(val: int) -> bool:
    """Matches ``src/nvidia/src/gpu/bar0_poll.rs::is_pri_fault_word``."""
    return val == 0xFFFFFFFF or (val & 0xFFF00000) == 0xBAD00000


def is_gm200_boot0(val: int) -> bool:
    """True when ``PMC_BOOT_0`` encodes GM200 (arch=0x12, impl=0x0)."""
    return val != 0 and not is_pri_fault_word(val) and ((val >> 20) & 0x1FF) == 0x120


def validate_bdf(bdf: str) -> str:
    if not BDF_RE.fullmatch(bdf):
        raise SnapshotAbort(f"invalid PCI BDF {bdf!r} (expected DDDD:BB:DD.F)")
    return bdf.lower()


def validate_pci_identity(
    vendor: int,
    device: int,
    driver_name: str,
    enabled: str,
    runtime_status: str | None,
) -> None:
    if vendor != EXPECTED_VENDOR or device != EXPECTED_DEVICE:
        raise SnapshotAbort(
            f"unexpected PCI ID {vendor:04x}:{device:04x} (expected {EXPECTED_VENDOR:04x}:{EXPECTED_DEVICE:04x})"
        )
    if driver_name != EXPECTED_DRIVER:
        raise SnapshotAbort(
            f"unexpected bound driver {driver_name!r} (expected {EXPECTED_DRIVER!r})"
        )
    if enabled.strip() != "1":
        raise SnapshotAbort(f"PCI device is not enabled (enable={enabled.strip()!r})")
    if runtime_status is not None and runtime_status.strip() != "active":
        raise SnapshotAbort(
            f"PCI device runtime_status={runtime_status.strip()!r} (expected 'active'; refusing to touch suspended GPU)"
        )


def read_pci_sysfs_state(pci_dir: pathlib.Path) -> dict[str, object]:
    if not pci_dir.is_dir():
        raise SnapshotAbort(f"PCI sysfs directory missing: {pci_dir}")
    vendor = int((pci_dir / "vendor").read_text().strip(), 16)
    device = int((pci_dir / "device").read_text().strip(), 16)
    driver_link = pci_dir / "driver"
    if not driver_link.exists():
        raise SnapshotAbort(f"no driver bound at {driver_link}")
    driver_name = driver_link.resolve().name
    enabled = (pci_dir / "enable").read_text().strip()
    rt_path = pci_dir / "power" / "runtime_status"
    runtime_status = rt_path.read_text().strip() if rt_path.exists() else None
    validate_pci_identity(vendor, device, driver_name, enabled, runtime_status)
    return {
        "vendor": f"0x{vendor:04x}",
        "device": f"0x{device:04x}",
        "driver": driver_name,
        "enable": enabled,
        "runtime_status": runtime_status,
    }


def parse_nvidia_smi_csv(line: str) -> dict[str, str]:
    fields = [p.strip() for p in line.strip().split(",")]
    if len(fields) != 8:
        raise SnapshotAbort(f"unexpected nvidia-smi output ({len(fields)} fields): {line!r}")
    return {
        "pci_bus_id": fields[0],
        "driver_version": fields[1],
        "pstate": fields[2],
        "clocks_gr_mhz": fields[3],
        "clocks_mem_mhz": fields[4],
        "power_draw_w": fields[5],
        "temperature_gpu_c": fields[6],
        "memory_used_mib": fields[7],
    }


def query_nvidia_smi(bdf: str) -> dict[str, str]:
    cmd = [
        "nvidia-smi",
        "-i",
        bdf,
        "--query-gpu=pci.bus_id,driver_version,pstate,clocks.gr,clocks.mem,power.draw,temperature.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=NVIDIA_SMI_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise SnapshotAbort(f"nvidia-smi timed out after {NVIDIA_SMI_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        raise SnapshotAbort(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise SnapshotAbort(f"expected 1 nvidia-smi row for {bdf}, got {len(lines)}")
    return parse_nvidia_smi_csv(lines[0])


def compare_card_state(
    before: dict[str, str],
    after: dict[str, str],
    boot0_before: int,
    boot0_after: int,
    crystal_before: int,
    crystal_after: int,
) -> list[str]:
    mismatches: list[str] = []
    for key in ("driver_version", "pstate", "clocks_gr_mhz", "clocks_mem_mhz"):
        if before.get(key) != after.get(key):
            mismatches.append(f"{key} changed: {before.get(key)!r} -> {after.get(key)!r}")
    if boot0_before != boot0_after:
        mismatches.append(f"PMC_BOOT_0 changed: 0x{boot0_before:08x} -> 0x{boot0_after:08x}")
    if crystal_before != crystal_after:
        mismatches.append(
            f"CRYSTAL_STRAP changed: 0x{crystal_before:08x} -> 0x{crystal_after:08x}"
        )
    return mismatches


def plan_registers(
    include_p0_extra: bool = True,
    include_fbpa_status: bool = True,
) -> list[tuple[int, str, str, str, str]]:
    regs = [r for r in STATIC_REGISTERS if include_p0_extra or r[2] != "p0_extra"]
    if include_fbpa_status:
        regs.append(
            (
                0x110974,
                "FBPA_TRAIN_STATUS_BASE(+i*0x1000)",
                "fbpa_train_status",
                "stock _nv044272rm (m40-mclk-builder.md:70); mclk.py:238-240",
                "Dynamic per active partition from PARTS/PMASK; polled training nibble [3:0], no RTC.",
            )
        )
    return regs


def checked_read(read32: Callable[[int], int], offset: int, name: str) -> int:
    if offset < 0 or offset + 4 > BAR0_BYTES or (offset & 3) != 0:
        raise SnapshotAbort(f"refusing misaligned/out-of-range BAR0 offset 0x{offset:06x} ({name})")
    val = read32(offset) & 0xFFFFFFFF
    if is_pri_fault_word(val):
        raise SnapshotAbort(
            f"bus/PRI fault reading 0x{offset:06x} ({name}): 0x{val:08x}; stopping immediately"
        )
    return val


def capture_from_reader(
    read32: Callable[[int], int],
    *,
    include_p0_extra: bool = True,
    include_fbpa_status: bool = True,
) -> tuple[dict[str, dict[str, object]], int, int]:
    """Reads only allowlisted registers through ``read32``; stops immediately on fault."""
    results: dict[str, dict[str, object]] = {}

    # 1. Verify GM200 PMC_BOOT_0 before touching any other register.
    boot0 = checked_read(read32, REG_PMC_BOOT_0, "PMC_BOOT_0")
    if not is_gm200_boot0(boot0):
        raise SnapshotAbort(f"unexpected PMC_BOOT_0 0x{boot0:08x} (not GM200 0x120xxxxx)")
    crystal = checked_read(read32, REG_CRYSTAL_STRAP, "CRYSTAL_STRAP")
    parts = checked_read(read32, REG_PARTS, "PTOP_FBPA_COUNT")
    pmask = checked_read(read32, REG_PMASK, "FBP_DISABLE_MASK")

    for offset, name, group, source, note in STATIC_REGISTERS:
        if group == "p0_extra" and not include_p0_extra:
            continue
        if offset == REG_PMC_BOOT_0:
            val = boot0
        elif offset == REG_CRYSTAL_STRAP:
            val = crystal
        elif offset == REG_PARTS:
            val = parts
        elif offset == REG_PMASK:
            val = pmask
        else:
            val = checked_read(read32, offset, name)
        results[f"0x{offset:06x}"] = {
            "name": name,
            "group": group,
            "value": f"0x{val:08x}",
            "source": source,
            "harmless": note,
        }

    if include_fbpa_status:
        if not (1 <= parts <= MAX_FBPA_PARTS):
            raise SnapshotAbort(f"unexpected PTOP_FBPA_COUNT={parts} (expected 1..={MAX_FBPA_PARTS})")
        for idx in range(parts):
            if pmask & (1 << idx):
                continue
            off = 0x110974 + idx * 0x1000
            val = checked_read(read32, off, f"FBPA{idx}_TRAIN_STATUS")
            results[f"0x{off:06x}"] = {
                "name": f"FBPA{idx}_TRAIN_STATUS",
                "group": "fbpa_train_status",
                "value": f"0x{val:08x}",
                "source": "stock _nv044272rm (m40-mclk-builder.md:70); mclk.py:238-240",
                "harmless": "Active partition training status nibble [3:0]; polled in loop, no RTC.",
            }

    # Re-read identity latches at end to verify bus stayed healthy & unchanged.
    boot0_after = checked_read(read32, REG_PMC_BOOT_0, "PMC_BOOT_0_after")
    crystal_after = checked_read(read32, REG_CRYSTAL_STRAP, "CRYSTAL_STRAP_after")
    if boot0_after != boot0:
        raise SnapshotAbort(f"PMC_BOOT_0 changed during snapshot: 0x{boot0:08x} -> 0x{boot0_after:08x}")
    if crystal_after != crystal:
        raise SnapshotAbort(
            f"CRYSTAL_STRAP changed during snapshot: 0x{crystal:08x} -> 0x{crystal_after:08x}"
        )
    return results, boot0_after, crystal_after


@contextlib.contextmanager
def acquire_m40_lock(lock_path: pathlib.Path = LOCK_PATH) -> Iterator[None]:
    """Acquire non-blocking exclusive flock on ``/tmp/m40.lock`` (refuses symlinks)."""
    try:
        try:
            fd = os.open(str(lock_path), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            fd = os.open(str(lock_path), os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        raise SnapshotAbort(f"cannot open lock file {lock_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SnapshotAbort(f"lock path {lock_path} is not a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SnapshotAbort(f"lock {lock_path} is busy (another M40 operation is running)") from exc
        yield
    finally:
        os.close(fd)


def open_bar0_readonly(pci_dir: pathlib.Path) -> tuple[int, mmap.mmap]:
    res0 = pci_dir / "resource0"
    try:
        fd = os.open(str(res0), os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise SnapshotAbort(f"cannot open {res0} read-only without following symlinks: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SnapshotAbort(f"{res0} is not a regular file")
        if st.st_size < BAR0_BYTES:
            raise SnapshotAbort(
                f"{res0} size {st.st_size} < expected BAR0 aperture {BAR0_BYTES}"
            )
        mm = mmap.mmap(fd, BAR0_BYTES, mmap.MAP_SHARED, mmap.PROT_READ)
    except Exception:
        os.close(fd)
        raise
    return fd, mm


def write_snapshot_json(out_path: pathlib.Path, text: str) -> None:
    """Write snapshot JSON without following symlinks or overwriting existing files."""
    if out_path.is_symlink():
        raise SnapshotAbort(f"refusing symlink output path {out_path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    try:
        fd = os.open(str(out_path), flags, 0o644)
    except OSError as exc:
        raise SnapshotAbort(f"cannot create output file {out_path}: {exc}") from exc
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise SnapshotAbort(f"short write to {out_path}")
            sent += n
    finally:
        os.close(fd)


def snapshot_diff(snap_a: dict[str, object], snap_b: dict[str, object]) -> list[tuple[str, str, str, str, bool]]:
    regs_a = snap_a.get("registers", {})
    regs_b = snap_b.get("registers", {})
    assert isinstance(regs_a, dict) and isinstance(regs_b, dict)
    rows: list[tuple[str, str, str, str, bool]] = []
    for addr in sorted(set(regs_a) | set(regs_b)):
        ea = regs_a.get(addr) if isinstance(regs_a.get(addr), dict) else None
        eb = regs_b.get(addr) if isinstance(regs_b.get(addr), dict) else None
        va = str(ea.get("value", "MISSING")) if ea else "MISSING"
        vb = str(eb.get("value", "MISSING")) if eb else "MISSING"
        name = str((ea or eb or {}).get("name", ""))
        if va != vb:
            rows.append((addr, name, va, vb, int(addr, 16) in OPEN_QUESTION_REGS))
    return rows


def print_dry_run(args: argparse.Namespace) -> int:
    regs = plan_registers(
        include_p0_extra=not args.skip_p0_extra,
        include_fbpa_status=not args.skip_fbpa_status,
    )
    print(f"DRY RUN (default; no hardware touched)")
    print(f"Target PCI BDF: {args.pci} (must match {EXPECTED_VENDOR:04x}:{EXPECTED_DEVICE:04x}, driver={EXPECTED_DRIVER})")
    print(f"Label: {args.label}")
    print(f"Static registers: {sum(1 for r in regs if r[2] != 'fbpa_train_status')} (+ dynamic active FBPA 0x110974.. per PARTS/PMASK)")
    print("Requires BOTH --run-on-tower AND --owner-approved to open resource0 O_RDONLY / PROT_READ.")
    print("")
    for off, name, group, source, note in regs:
        print(f"0x{off:06x}  {group:17s}  {name:34s}  {source}")
        print(f"          harmless: {note}")
    return 0


def run_selftest() -> int:
    """Offline unit checks using an in-memory mock BAR0 (no hardware access)."""
    # 1. Static AST check: no write flags, write helpers, or /dev/mem in BAR0/read paths.
    import ast, tempfile
    src = pathlib.Path(__file__).read_text()
    tree = ast.parse(src)
    # `O_WRONLY` is allowed strictly inside `write_snapshot_json` (for `--out`), never elsewhere.
    bar0_forbidden = {"O_RDWR", "O_WRONLY", "PROT_WRITE", "pack_into", "pwrite"}
    out_forbidden = {"O_RDWR", "PROT_WRITE", "pack_into", "pwrite"}
    forbidden_strs = {"/dev/mem"}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "run_selftest":
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        disallow = (
            out_forbidden
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "write_snapshot_json"
            else bar0_forbidden
        )
        for node in ast.walk(stmt):
            if isinstance(node, ast.Attribute) and node.attr in disallow:
                raise AssertionError(f"forbidden write attribute found: {node.attr}")
            if isinstance(node, ast.Name) and node.id in disallow:
                raise AssertionError(f"forbidden write name found: {node.id}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for s in forbidden_strs:
                    if s in node.value:
                        raise AssertionError(f"forbidden string literal found: {s}")

    # 2. PCI validation rejects wrong vendor, device, driver, disabled, or suspended.
    validate_pci_identity(0x10DE, 0x17FD, "nvidia", "1", "active")
    for bad in (
        (0x10DE, 0x1B38, "nvidia", "1", "active"),
        (0x1002, 0x17FD, "nvidia", "1", "active"),
        (0x10DE, 0x17FD, "nouveau", "1", "active"),
        (0x10DE, 0x17FD, "nvidia", "0", "active"),
        (0x10DE, 0x17FD, "nvidia", "1", "suspended"),
    ):
        try:
            validate_pci_identity(*bad)
        except SnapshotAbort:
            pass
        else:
            raise AssertionError(f"validate_pci_identity unexpectedly accepted {bad}")

    # 3. Mock healthy read at 405 MHz and 3004 MHz + diff check.
    def make_mock(vals: dict[int, int]) -> Callable[[int], int]:
        def rd(off: int) -> int:
            return vals.get(off, 0x12340000 | (off & 0xFFFF))
        return rd

    base = {
        REG_PMC_BOOT_0: 0x120000A1,
        REG_CRYSTAL_STRAP: 0x00000000,
        REG_PARTS: 6,
        REG_PMASK: 0,
        0x132004: 0x00001001,
        0x132024: 0x00021D01,
        0x132030: 0x10000003,
        0x132034: 0x0B341000,
        0x1373F4: 0x00000111,
        0x10F348: 0x00700188,
        0x10F200: 0x03CF9800,
    }
    snap405_regs, b0_405, cr_405 = capture_from_reader(make_mock(base))
    assert b0_405 == 0x120000A1 and cr_405 == 0
    assert "0x110974" in snap405_regs and "0x115974" in snap405_regs and "0x116974" not in snap405_regs

    # Skip fused-off partition 2 (bit 2).
    masked = dict(base)
    masked[REG_PMASK] = 1 << 2
    masked_regs, _, _ = capture_from_reader(make_mock(masked))
    assert "0x112974" not in masked_regs and "0x113974" in masked_regs

    # 4. Fault words & wrong PMC_BOOT_0 abort immediately without reading later regs.
    for bad_val in (0xFFFFFFFF, 0xBAD00100, 0xBADF1200):
        seen: list[int] = []
        def fault_rd(off: int, bv: int = bad_val) -> int:
            seen.append(off)
            return bv if off == 0x137000 else base.get(off, 0)
        try:
            capture_from_reader(fault_rd)
        except SnapshotAbort:
            assert 0x137004 not in seen, "must stop immediately on PRI/bus fault"
        else:
            raise AssertionError(f"fault word {bad_val:#x} did not abort")

    seen_boot: list[int] = []
    def non_gm200_rd(off: int) -> int:
        seen_boot.append(off)
        return 0x130000A1  # GP100, not GM200
    try:
        capture_from_reader(non_gm200_rd)
    except SnapshotAbort:
        assert seen_boot == [REG_PMC_BOOT_0], "must refuse non-GM200 before reading other regs"
    else:
        raise AssertionError("non-GM200 BOOT0 did not abort")

    # 5. Bad PARTS count aborts.
    for bad_parts in (0, 17):
        bp = dict(base)
        bp[REG_PARTS] = bad_parts
        try:
            capture_from_reader(make_mock(bp))
        except SnapshotAbort:
            pass
        else:
            raise AssertionError(f"PARTS={bad_parts} did not abort")

    # 6. Post-check catches drift in clock/pstate/driver/boot0/crystal.
    smi_ok = parse_nvidia_smi_csv("0000:01:00.0, 580.196.07, P0, 1113, 3004, 42.1, 39, 7")
    smi_drift = parse_nvidia_smi_csv("0000:01:00.0, 580.196.07, P8, 405, 405, 25.0, 35, 7")
    assert compare_card_state(smi_ok, smi_ok, 0x120000A1, 0x120000A1, 0, 0) == []
    assert len(compare_card_state(smi_ok, smi_drift, 0x120000A1, 0x120000A1, 0, 0)) == 3
    assert len(compare_card_state(smi_ok, smi_ok, 0x120000A1, 0x120000A2, 0, 1)) == 2

    # 7. Diff reports open-question registers cleanly.
    p0 = dict(base)
    p0[0x132024] = 0x00072701
    p0[0x10F348] = 0x00700000
    snap3004_regs, _, _ = capture_from_reader(make_mock(p0))
    rows = snapshot_diff({"registers": snap405_regs}, {"registers": snap3004_regs})
    assert [(r[0], r[4]) for r in rows] == [("0x10f348", True), ("0x132024", True)]

    # 8. Lock, resource0 O_NOFOLLOW/size, --out symlink/excl, and nvidia-smi timeout checks.
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        lock_file = tdir / "m40.lock"
        with acquire_m40_lock(lock_file):
            try:
                with acquire_m40_lock(lock_file):
                    pass
            except SnapshotAbort:
                pass
            else:
                raise AssertionError("contented lock did not abort")
        real_target = tdir / "real"
        real_target.write_text("x")
        sym_lock = tdir / "sym.lock"
        sym_lock.symlink_to(real_target)
        try:
            with acquire_m40_lock(sym_lock):
                pass
        except SnapshotAbort:
            pass
        else:
            raise AssertionError("symlink lock did not abort")

        sym_res = tdir / "resource0"
        sym_res.symlink_to(real_target)
        try:
            open_bar0_readonly(tdir)
        except SnapshotAbort:
            pass
        else:
            raise AssertionError("symlink resource0 did not abort")

        small_dir = tdir / "small"
        small_dir.mkdir()
        (small_dir / "resource0").write_bytes(b"\x00" * 64)
        try:
            open_bar0_readonly(small_dir)
        except SnapshotAbort:
            pass
        else:
            raise AssertionError("undersized resource0 did not abort")

        out_ok = tdir / "snap.json"
        write_snapshot_json(out_ok, "{}\n")
        for bad_out in (out_ok, sym_lock):
            try:
                write_snapshot_json(bad_out, "{}\n")
            except SnapshotAbort:
                pass
            else:
                raise AssertionError(f"write_snapshot_json unexpectedly allowed {bad_out}")

    orig_run = subprocess.run
    def timeout_run(*_a: object, **_kw: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["nvidia-smi"], timeout=NVIDIA_SMI_TIMEOUT_S)
    subprocess.run = timeout_run  # type: ignore[assignment]
    try:
        query_nvidia_smi("0000:01:00.0")
    except SnapshotAbort as exc:
        assert "timed out" in str(exc)
    else:
        raise AssertionError("nvidia-smi timeout did not abort")
    finally:
        subprocess.run = orig_run

    print("selftest: ok (AST read-only + identity + fault + drift + lock/symlink/size/timeout + diff)")
    return 0


def run_diff(path_a: str, path_b: str) -> int:
    snap_a = json.loads(pathlib.Path(path_a).read_text())
    snap_b = json.loads(pathlib.Path(path_b).read_text())
    rows = snapshot_diff(snap_a, snap_b)
    print(f"Diff: {path_a} vs {path_b} ({len(rows)} differing registers)")
    for addr, name, va, vb, is_open in rows:
        tag = " [OPEN-Q]" if is_open else ""
        print(f"{addr}  {name:24s}  {va} -> {vb}{tag}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read-only Tesla M40 BAR0 register snapshot (defaults to --dry-run).",
        epilog="Never touches ~/qwen_swap.py, ~/serve_qwen4.sh, ~/llama-deploy/, or memory offsets.",
    )
    p.add_argument("--pci", default="0000:01:00.0", help="PCI BDF (default: 0000:01:00.0)")
    p.add_argument("--label", default="unspecified", help="Snapshot label, e.g. 405 or 3004")
    p.add_argument("--out", help="Write JSON snapshot output to this path (only on --run-on-tower --owner-approved)")
    p.add_argument("--dry-run", action="store_true", help="Print planned reads only (default behavior)")
    p.add_argument("--run-on-tower", action="store_true", help="Request live BAR0 read (also requires --owner-approved)")
    p.add_argument("--owner-approved", action="store_true", help="Confirm owner approved this read-only run")
    p.add_argument("--skip-p0-extra", action="store_true", help="Skip the 26 P0_EXTRA registers")
    p.add_argument("--skip-fbpa-status", action="store_true", help="Skip active FBPA 0x110974.. status reads")
    p.add_argument("--selftest", action="store_true", help="Run offline mock self-tests (no hardware access)")
    p.add_argument("--diff", nargs=2, metavar=("SNAP_A", "SNAP_B"), help="Offline JSON diff between two snapshots")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        args.pci = validate_bdf(args.pci)
        if args.selftest:
            return run_selftest()
        if args.diff:
            return run_diff(args.diff[0], args.diff[1])

        live_requested = args.run_on_tower or args.owner_approved
        if not live_requested or args.dry_run:
            if args.run_on_tower or args.owner_approved:
                if args.dry_run:
                    print("REFUSED: --dry-run cannot be combined with live flags", file=sys.stderr)
                    return 2
            return print_dry_run(args)

        if not (args.run_on_tower and args.owner_approved):
            print(
                "REFUSED: live read-only snapshot requires BOTH --run-on-tower AND --owner-approved.",
                file=sys.stderr,
            )
            return 2

        pci_dir = pathlib.Path("/sys/bus/pci/devices") / args.pci
        with acquire_m40_lock():
            pci_before = read_pci_sysfs_state(pci_dir)
            smi_before = query_nvidia_smi(args.pci)

            fd, mm = open_bar0_readonly(pci_dir)
            try:
                def read32(off: int) -> int:
                    return struct.unpack_from("<I", mm, off)[0]

                regs, boot0_after, crystal_after = capture_from_reader(
                    read32,
                    include_p0_extra=not args.skip_p0_extra,
                    include_fbpa_status=not args.skip_fbpa_status,
                )
            finally:
                mm.close()
                os.close(fd)

            pci_after = read_pci_sysfs_state(pci_dir)
            smi_after = query_nvidia_smi(args.pci)
        if pci_before != pci_after:
            raise SnapshotAbort(f"PCI sysfs state changed: {pci_before} -> {pci_after}")
        boot0_before = int(str(regs[f"0x{REG_PMC_BOOT_0:06x}"]["value"]), 16)
        crystal_before = int(str(regs[f"0x{REG_CRYSTAL_STRAP:06x}"]["value"]), 16)
        mismatches = compare_card_state(
            smi_before, smi_after, boot0_before, boot0_after, crystal_before, crystal_after
        )
        if mismatches:
            raise SnapshotAbort("card state changed during snapshot: " + "; ".join(mismatches))

        payload = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "label": args.label,
            "pci_bdf": args.pci,
            "pci_before": pci_before,
            "pci_after": pci_after,
            "nvidia_smi_before": smi_before,
            "nvidia_smi_after": smi_after,
            "register_count": len(regs),
            "registers": regs,
        }
        text = json.dumps(payload, indent=2) + "\n"
        if args.out:
            out_path = pathlib.Path(args.out)
            write_snapshot_json(out_path, text)
            print(f"Wrote {len(regs)} registers to {out_path}")
        else:
            sys.stdout.write(text)
        return 0
    except SnapshotAbort as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
