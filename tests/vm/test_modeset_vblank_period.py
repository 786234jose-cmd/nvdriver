"""Check the standalone modeset's hrtimer vblank period with public DRM timings."""

import ctypes
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <stdint.h>
#include <stddef.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct nv_rs_kms_head_state { struct { u32 htotal, vtotal, pixel_clock_khz, flags; } mode; };
#define READ_ONCE(v) (v)
#define DRM_MODE_FLAG_INTERLACE (1U << 4)
#define DRM_MODE_FLAG_DBLSCAN (1U << 5)
#define NSEC_PER_SEC 1000000000ULL
#define div64_u64(n, d) ((n) / (d))
#define clamp_t(t, v, lo, hi) ((t)(v) < (t)(lo) ? (t)(lo) : ((t)(v) > (t)(hi) ? (t)(hi) : (t)(v)))
"""
WRAPPER = """
u64 run(u32 htotal, u32 vtotal, u32 clock, u32 flags) {
    struct nv_rs_kms_head_state hs = {{htotal, vtotal, clock, flags}};
    return kms_vblank_period_ns(&hs);
}
"""


class VblankPeriodTests(unittest.TestCase):
    def test_cta_fields_and_hrtimer_period_ns(self):
        source = SOURCE.read_text()
        start = source.index("static u64 kms_vblank_period_ns(")
        end = source.index("\n}", start) + 2
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "period.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", lib], input=MOCK + source[start:end] + WRAPPER,
                           text=True, check=True)
            run = ctypes.CDLL(str(lib)).run
            run.argtypes = [ctypes.c_uint32] * 4
            run.restype = ctypes.c_uint64
            # CTA VIC 32, 33, 16, 5, 63, 1, plus double-scan, sub-ms clamp, and slow clamp.
            modes = [(2750, 1125, 74250, 0, 24), (2640, 1125, 74250, 0, 25),
                     (2200, 1125, 148500, 0, 60), (2200, 1125, 74250, 16, 60),
                     (2200, 1125, 297000, 0, 120), (800, 525, 25175, 0, Fraction(25175, 420)),
                     (2200, 1125, 148500, 32, 30), (1000, 1000, 1200000, 0, 1200),
                     (4000, 2000, 40000, 0, 5)]
            for h, v, clock, flags, refresh in modes:
                with self.subTest(refresh=refresh, flags=flags):
                    expected = int(Fraction(1_000_000_000, 1) / refresh + Fraction(1, 2))
                    expected = max(1_000_000, min(100_000_000, expected))
                    self.assertEqual(run(h, v, clock, flags), expected)
            for missing in [(0, 1125, 148500), (2200, 0, 148500), (2200, 1125, 0)]:
                self.assertEqual(run(*missing, 0), 16_666_667)
