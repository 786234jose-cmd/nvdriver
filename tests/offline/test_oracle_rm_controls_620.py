"""Offline tests for tools/oracle_rm_controls_620.py (no external stock trees required)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import oracle_rm_controls_620 as oracle


def _write_fake_tree(root: Path, version: str, nvoc_body: str, route_flag: str = "0x00010000") -> None:
    (root / "version.mk").write_text(f"NVIDIA_VERSION = {version}\n", encoding="utf-8")
    ctrl_h = root / "src/nvidia/inc/kernel/rmapi/control.h"
    ctrl_h.parent.mkdir(parents=True, exist_ok=True)
    ctrl_h.write_text(
        f"#define RMCTRL_FLAGS_ROUTE_TO_PHYSICAL ({route_flag})\n"
        "#define RMCTRL_FLAGS_PRIVILEGED 0x000000004\n"
        "#define RMCTRL_FLAGS_NON_PRIVILEGED 0x000000008\n"
        "#define RMCTRL_FLAGS_INTERNAL 0x000000080\n",
        encoding="utf-8",
    )
    gen = root / "src/nvidia/generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "g_subdevice_nvoc.c").write_text(nvoc_body, encoding="utf-8")


class OracleRmControls620Test(unittest.TestCase):
    def test_parse_nvoc_exports_and_route_flag(self):
        body = """
#include "g_subdevice_nvoc.h"
static const struct NVOC_EXPORTED_METHOD_DEF entries[] = {
    {
        /*pFunc=*/ (void (*)(void)) 0,
        /*flags=*/ 0x10518u,
        /*accessRight=*/ 0x0u,
        /*methodId=*/ 0x2080183cu,
        /*paramSize=*/ sizeof(NV2080_CTRL_BUS_GET_PCI_INFO_V2_PARAMS),
        /*pClassInfo=*/ 0,
    },
    {
        /*pFunc=*/ (void (*)(void)) 0,
        /*flags=*/ 0x8u,
        /*accessRight=*/ 0x0u,
        /*methodId=*/ 0x20800100u,
        /*paramSize=*/ 0 /* Singleton parameter list */,
        /*pClassInfo=*/ 0,
    },
    {
        /*pFunc=*/ (void (*)(void)) 0,
        /*flags=*/ 0x1d0u,
        /*accessRight=*/ 0x0u,
        /*methodId=*/ 0x20800a01u,
        /*paramSize=*/ 0,
        /*pClassInfo=*/ 0,
    },
    {
        /*pFunc=*/ (void (*)(void)) 0,
        /*flags=*/ 0x40u,
        /*accessRight=*/ 0x0u,
        /*methodId=*/ 0x20801112u,
        /*paramSize=*/ 0,
        /*pClassInfo=*/ 0,
    },
};
"""
        with tempfile.TemporaryDirectory() as d:
            tree = Path(d)
            _write_fake_tree(tree, "620.73.04", body)
            self.assertEqual(oracle.read_release_version(tree), "620.73.04")
            exports, headers = oracle.parse_nvoc_exports(tree)
            self.assertEqual(headers, {"g_subdevice_nvoc.h"})
            self.assertEqual(sorted(exports), [0x20800100, 0x20800A01, 0x20801112, 0x2080183C])
            self.assertEqual(exports[0x2080183C]["param_type"], "NV2080_CTRL_BUS_GET_PCI_INFO_V2_PARAMS")
            self.assertTrue(exports[0x2080183C]["route_to_physical"])
            self.assertIsNone(exports[0x20800100]["param_type"])
            self.assertEqual(exports[0x20800100]["fixed_size"], 0)
            self.assertFalse(exports[0x20800100]["route_to_physical"])
            # INTERNAL (0x80) and kernel-only (none of 0x4, 0x8, 0x80) are refused outside RM; NON_PRIVILEGED is not
            self.assertTrue(exports[0x20800A01]["refused_outside_rm"])
            self.assertTrue(exports[0x20801112]["refused_outside_rm"])
            self.assertFalse(exports[0x20800100]["refused_outside_rm"])
            self.assertFalse(exports[0x2080183C]["refused_outside_rm"])

    def test_diff_classifies_size_same_size_layout_and_nv0000_changes(self):
        m580 = {
            0x00000104: {"param_type": "CHIPSET", "size": 152, "layout_sha256": "aaaa", "route_to_physical": False},
            0x20800110: {"param_type": "NAME", "size": 132, "layout_sha256": "bbbb", "route_to_physical": True},
            0x2080182B: {"param_type": "C2C", "size": 28, "layout_sha256": "cccc", "route_to_physical": True},
            0x20800001: {"param_type": "OLD", "size": 8, "layout_sha256": "dddd", "route_to_physical": False},
        }
        m620 = {
            0x00000104: {"param_type": "CHIPSET", "size": 156, "layout_sha256": "aaa2", "route_to_physical": False},
            0x20800110: {"param_type": "NAME", "size": 68, "layout_sha256": "bbb2", "route_to_physical": True},
            0x2080182B: {"param_type": "C2C", "size": 28, "layout_sha256": "ccc2", "route_to_physical": True},
            0x2080183C: {"param_type": "PCIV2", "size": 28, "layout_sha256": "eeee", "route_to_physical": False},
        }
        diff = oracle.diff_exports(m580, m620)
        self.assertEqual(diff["counts"]["size_changed"], 2)
        self.assertEqual(diff["counts"]["same_size_layout_changed"], 1)
        self.assertEqual(diff["counts"]["added_in_620"], 1)
        self.assertEqual(diff["counts"]["removed_in_620"], 1)
        self.assertEqual(diff["nv0000_changed"], ["0x00000104"])
        self.assertEqual(diff["same_size_layout_changed"], ["0x2080182b"])

        rec1 = oracle.build_record("580.178.04", "620.73.04", diff)
        rec2 = oracle.build_record("580.178.04", "620.73.04", diff)
        self.assertEqual(rec1["sha256"], rec2["sha256"])
        self.assertEqual(len(rec1["sha256"]), 64)

    def test_check_rust_pins_detects_mismatches_and_accepts_matches(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            server = p / "server.rs"
            server.write_text(
                "pub const fn r620_resized_control(cmd: u32) -> Option<u32> {\n"
                "    match cmd {\n"
                "        0x2080_0110 => Some(68),\n"
                "        0x2080_852e => Some(1_432),\n"
                "        _ => None,\n"
                "    }\n"
                "}\n"
                "pub const fn r620_refused_resized_control(cmd: u32) -> Option<u32> {\n"
                "    match cmd {\n"
                "        0x2080_0a01 => Some(32),\n"
                "        0x2080_270d => Some(12),\n"
                "        _ => None,\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            table = p / "control_table.rs"
            table.write_text(
                "m(0x4b01b3, 0x20800110, 0x2010a, 0, 132, 1),\n"
                "m(0x4b01b4, 0x20800110, 0x2010a, 0, 132, 1),\n"
                "m(0x4b01b3, 0x2080270d, 0x2, 0, 20, 2),\n",
                encoding="utf-8",
            )
            translate = p / "r620_translate.rs"
            translate.write_text(
                "\n".join(
                    [
                        "pub const SIZE_580_DISP_GET_ACTIVE: usize = 16;",
                        "pub const SIZE_620_DISP_GET_ACTIVE: usize = 20;",
                        "pub const SIZE_580_GPU_GET_INFO_V2: usize = 564;",
                        "pub const SIZE_620_GPU_GET_INFO_V2: usize = 588;",
                        "pub const SIZE_580_GPU_GET_NAME: usize = 132;",
                        "pub const SIZE_620_GPU_GET_NAME: usize = 68;",
                        "pub const SIZE_580_GPU_ECC_STATUS: usize = 1_464;",
                        "pub const SIZE_620_GPU_ECC_STATUS: usize = 1_824;",
                        "pub const SIZE_580_SKYLINE_INFO: usize = 220;",
                        "pub const SIZE_620_SKYLINE_INFO: usize = 688;",
                        "pub const SIZE_580_GLOBAL_SM_ORDER: usize = 9_240;",
                        "pub const SIZE_620_GLOBAL_SM_ORDER: usize = 10_264;",
                        "pub const SIZE_580_GR_INFO_V2: usize = 488;",
                        "pub const SIZE_580_NVLINK_STATUS: usize = 13_344;",
                        "pub const SIZE_620_NVLINK_STATUS: usize = 27_704;",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            m580 = {
                0x0073_010C: {"param_type": "T", "size": 16, "layout_sha256": "a", "route_to_physical": False},
                0x2080_0102: {"param_type": "T", "size": 564, "layout_sha256": "a", "route_to_physical": False},
                0x2080_0110: {"param_type": "T", "size": 132, "layout_sha256": "a", "route_to_physical": True},
                0x2080_012F: {"param_type": "T", "size": 1464, "layout_sha256": "a", "route_to_physical": True},
                0x2080_019F: {"param_type": "T", "size": 220, "layout_sha256": "a", "route_to_physical": False},
                0x2080_121B: {"param_type": "T", "size": 9240, "layout_sha256": "a", "route_to_physical": False},
                0x2080_1228: {"param_type": "T", "size": 488, "layout_sha256": "a", "route_to_physical": True},
                0x2080_270D: {"param_type": "GC6", "size": 12, "layout_sha256": "a", "route_to_physical": False,
                              "refused_outside_rm": True},
                0x2080_3002: {"param_type": "T", "size": 13344, "layout_sha256": "a", "route_to_physical": True},
                0x2080_0A01: {"param_type": "D", "size": 36, "layout_sha256": "a", "route_to_physical": True,
                              "refused_outside_rm": True},
                0x2080_0A02: {"param_type": "E", "size": 16, "layout_sha256": "a", "route_to_physical": True,
                              "refused_outside_rm": True},
            }
            m620 = {
                0x0073_010C: {"param_type": "T", "size": 20, "layout_sha256": "b", "route_to_physical": False},
                0x2080_0102: {"param_type": "T", "size": 588, "layout_sha256": "b", "route_to_physical": False},
                0x2080_0110: {"param_type": "T", "size": 68, "layout_sha256": "b", "route_to_physical": True},
                0x2080_012F: {"param_type": "T", "size": 1824, "layout_sha256": "b", "route_to_physical": True},
                0x2080_019F: {"param_type": "T", "size": 688, "layout_sha256": "b", "route_to_physical": False},
                0x2080_121B: {"param_type": "T", "size": 10264, "layout_sha256": "b", "route_to_physical": False},
                0x2080_3002: {"param_type": "T", "size": 27704, "layout_sha256": "b", "route_to_physical": True},
                0x2080_270D: {"param_type": "GC6", "size": 12, "layout_sha256": "b", "route_to_physical": False,
                              "refused_outside_rm": True},
                0x2080_0A01: {"param_type": "D", "size": 32, "layout_sha256": "b", "route_to_physical": True,
                              "refused_outside_rm": True},
                0x2080_0A02: {"param_type": "E", "size": 16, "layout_sha256": "b", "route_to_physical": True,
                              "refused_outside_rm": True},
            }
            errors, stats = oracle.check_rust_pins(m580, m620, server, table, translate)
            self.assertEqual(errors, [])
            # 0x2080_0a01 by its size change, 0x2080_270d by the closed 580 size (20) against 620's 12
            self.assertEqual(stats["r620_refused_checked"], 2)
            self.assertEqual(stats["r620_resized_checked"], 1)
            self.assertEqual(stats["r620_resized_non_nvoc"], 1)
            self.assertEqual(stats["translate_consts_checked"], 15)
            self.assertEqual(stats["control_table_580_checked"], 2)

            # Corrupt a size and ensure check_rust_pins reports it.
            m620[0x2080_0110]["size"] = 72
            m580[0x2080_270D]["size"] = 16
            errors, _ = oracle.check_rust_pins(m580, m620, server, table, translate)
            self.assertEqual(len(errors), 3)
            self.assertTrue(any("r620_resized_control 0x20800110" in e for e in errors))
            self.assertTrue(any("SIZE_620_GPU_GET_NAME" in e for e in errors))
            self.assertTrue(any("control_table.rs 0x2080270d" in e for e in errors))

            # Conflicting duplicate rows in control_table.rs must fail even when one row matches.
            m620[0x2080_0110]["size"] = 68
            m580[0x2080_270D]["size"] = 12
            table.write_text(
                "m(0x4b01b3, 0x20800110, 0x2010a, 0, 132, 1),\n"
                "m(0x4b01b4, 0x20800110, 0x2010a, 0, 140, 1),\n"
                "m(0x4b01b3, 0x2080270d, 0x2, 0, 20, 2),\n"
                "m(0x4b01b4, 0x2080270d, 0x2, 0, 24, 2),\n",
                encoding="utf-8",
            )
            errors, _ = oracle.check_rust_pins(m580, m620, server, table, translate)
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("control_table.rs 0x20800110" in e for e in errors))
            self.assertTrue(any("control_table.rs 0x2080270d" in e for e in errors))

    def test_check_rust_pins_requires_every_refused_resized_control(self):
        """A control refused outside RM in both releases whose size changed must be in
        `r620_refused_resized_control` with its 620 size; a user-runnable or unchanged one must not."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            server = p / "server.rs"
            table = p / "control_table.rs"
            translate = p / "r620_translate.rs"
            table.write_text("m(0x4b01b3, 0x20800a01, 0x80, 0, 36, 1),\n", encoding="utf-8")
            translate.write_text("", encoding="utf-8")

            def run(refused_body: str, m580: dict, m620: dict) -> list[str]:
                server.write_text(
                    "pub const fn r620_resized_control(cmd: u32) -> Option<u32> {\n    match cmd {\n"
                    "        _ => None,\n    }\n}\n"
                    "pub const fn r620_refused_resized_control(cmd: u32) -> Option<u32> {\n    match cmd {\n"
                    f"{refused_body}        _ => None,\n    }}\n}}\n",
                    encoding="utf-8",
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    errors, _ = oracle.check_rust_pins(m580, m620, server, table, translate)
                return [e for e in errors if "r620_refused_resized_control" in e]

            def rec(size: int, refused: bool) -> dict:
                return {"param_type": "D", "size": size, "layout_sha256": "a", "route_to_physical": True,
                        "refused_outside_rm": refused}

            # The 0x20800a01 miss: INTERNAL in both releases, 36 -> 32, and not listed.
            errors = run("", {0x2080_0A01: rec(36, True)}, {0x2080_0A01: rec(32, True)})
            self.assertEqual(len(errors), 1)
            self.assertIn("0x20800a01", errors[0])
            self.assertIn("stock620=32", errors[0])
            # Listed with the 580 size instead of the 620 one.
            errors = run("        0x2080_0a01 => Some(36),\n", {0x2080_0A01: rec(36, True)}, {0x2080_0A01: rec(32, True)})
            self.assertEqual(len(errors), 1)
            # Listed but user-runnable in 620: its 620 size would reach a 580 handler.
            errors = run("        0x2080_0a01 => Some(32),\n", {0x2080_0A01: rec(36, True)}, {0x2080_0A01: rec(32, False)})
            self.assertEqual(len(errors), 1)
            self.assertIn("not a control refused outside RM", errors[0])
            # A documented exclusion is neither required nor allowed.
            ac6 = 0x2080_0AC6
            self.assertIn(ac6, oracle.REFUSED_RESIZED_EXCLUDED)
            self.assertEqual(run("", {ac6: rec(4104, True)}, {ac6: rec(4112, True)}), [])
            # Listed but exported by neither tree.
            errors = run("        0x2080_0a01 => Some(32),\n", {}, {})
            self.assertEqual(len(errors), 1)
            self.assertIn("not exported by stock 620", errors[0])

    def test_parses_live_repo_rust_tables(self):
        resized = oracle.parse_rust_r620_resized_controls(oracle.SERVER_RS)
        self.assertGreaterEqual(len(resized), 10)
        self.assertEqual(resized[0x2080_0110], 68)
        refused = oracle.parse_rust_r620_resized_controls(oracle.SERVER_RS, "r620_refused_resized_control")
        self.assertEqual(refused[0x2080_0A01], 32)
        self.assertNotIn(0x2080_0AC6, refused)
        ct = oracle.parse_rust_control_table_sizes(oracle.CONTROL_TABLE_RS)
        self.assertIn(132, ct[0x2080_0110])
        tr = oracle.parse_rust_r620_translate_sizes(oracle.R620_TRANSLATE_RS)
        self.assertEqual(tr["SIZE_580_GPU_GET_NAME"], 132)
        self.assertEqual(tr["SIZE_620_GPU_GET_NAME"], 68)

    def test_skip_if_missing_exits_zero(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = oracle.main(["--root580", "/nonexistent/580", "--root620", "/nonexistent/620", "--skip-if-missing"])
        self.assertEqual(rc, 0)
        self.assertIn("SKIP:", buf.getvalue())

    def test_record_json_roundtrip(self):
        diff = oracle.diff_exports({}, {})
        rec = oracle.build_record("580.178.04", "620.73.04", diff)
        parsed = json.loads(json.dumps(rec))
        self.assertEqual(parsed["release_580"], "580.178.04")
        self.assertEqual(parsed["release_620"], "620.73.04")


if __name__ == "__main__":
    unittest.main()
