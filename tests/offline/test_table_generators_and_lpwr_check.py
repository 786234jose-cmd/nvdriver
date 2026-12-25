#!/usr/bin/env python3
"""Offline tests for generate_rmapi_tables, generate_pf_board_ids,
generate_engine_discovery_tables, gpu_generate_legacy_hal_data,
gpu_check_lpwr108, and gpu_error_policy_table.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TableGeneratorsAndLpwrCheckTest(unittest.TestCase):
    def test_all_six_scripts_are_import_safe(self):
        for rel in (
            "tools/generate_rmapi_tables.py",
            "tools/generate_pf_board_ids.py",
            "tools/generate_engine_discovery_tables.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
        ):
            mod = _load(Path(rel).stem, rel)
            self.assertTrue(callable(mod.main))

    def test_generate_rmapi_tables_check_fails_under_O_and_rejects_bad_cli(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                mod.main(["--bogus"])
            self.assertEqual(ctx.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            dossier = t / "dossier.json"
            dossier.write_text(
                json.dumps({
                    "class_defs": [{"name": "Obj", "classId": 0x1, "ancestors": []}],
                    "methods": [[0x101, "_nv000001rm", 0, 0, 4, "Obj", "m"]],
                }),
                encoding="utf-8",
            )
            target = t / "control_table.rs"
            target.write_text("// stale\n", encoding="utf-8")
            with mock.patch.object(mod, "DOSSIER", dossier), mock.patch.object(mod, "TARGET", target):
                with self.assertRaisesRegex(SystemExit, "stale"):
                    mod.main(["--check"])
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main([])
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main(["--check"])

    def test_rmapi_supplement_preserves_existing_memory_controls(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        data = json.loads(mod.DOSSIER.read_text(encoding="utf-8"))
        text, count, _ = mod.render_table(data, mod.SUPPLEMENTAL_METHODS)
        self.assertEqual(text, mod.TARGET.read_text(encoding="utf-8"))
        self.assertGreaterEqual(count, len(data["methods"]))
        self.assertIn("m(0x4789f2, 0x410110, 0x10208, 0, 16, 43653)", text)
        self.assertIn("m(0x4789f2, 0x410118, 0x8, 0, 8, 43651)", text)

    def test_rmapi_supplement_deduplicates_identical_and_rejects_conflicting_rows(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        row = (1, 0x101, 8, 0, 4, 1)
        data = {
            "class_defs": [{"name": "Obj", "classId": 1, "ancestors": []}],
            "methods": [[0x101, "_nv000001rm", 8, 0, 4, "Obj", "m"]],
        }
        self.assertEqual(mod.render_table(data, (row,)), mod.render_table(data))
        with self.assertRaisesRegex(ValueError, "conflicting supplemental"):
            mod.render_table(data, ((1, 0x101, 8, 0, 8, 1),))

    def test_find_rm_object_and_sha256_mismatch_under_O(self):
        for rel in (
            "tools/generate_pf_board_ids.py",
            "tools/generate_engine_discovery_tables.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
        ):
            mod = _load(Path(rel).stem, rel)
            with tempfile.TemporaryDirectory() as tmp:
                fake = Path(tmp) / "nv-kernel.o_binary"
                fake.write_bytes(b"corrupt")
                with mock.patch.dict(os.environ, {"NV_RS_RM_OBJECT": str(fake)}, clear=True):
                    self.assertEqual(mod.find_rm_object(), fake)
                    with self.assertRaisesRegex(SystemExit, "sha256 mismatch"):
                        mod.main(["--check"])

    def test_generate_pf_board_ids_portable_rustfmt_resolution(self):
        mod = _load("generate_pf_board_ids", "tools/generate_pf_board_ids.py")
        with mock.patch.dict(os.environ, {"RUSTFMT": "/custom/rustfmt"}, clear=True):
            self.assertEqual(mod.find_rustfmt(), "/custom/rustfmt")
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "bin/rustfmt"
            fake.parent.mkdir(parents=True)
            fake.write_text("", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"CARGO_HOME": tmp}, clear=True),
                mock.patch.object(shutil, "which", return_value=None),
            ):
                self.assertEqual(mod.find_rustfmt(), str(fake))

    def test_eight_scripts_share_elf64_reader_helpers(self):
        import struct
        import sys

        with mock.patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            import _elf64_reader as reader

        for rel in (
            "tools/generate_engine_discovery_tables.py",
            "tools/generate_pf_board_ids.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_generate_gv100.py",
            "tools/gpu_generate_clock_object_metadata.py",
            "tools/gpu_generate_register_policy_oracle.py",
        ):
            mod = _load(Path(rel).stem, rel)
            with self.subTest(script=rel):
                self.assertIs(mod.parse_elf64, reader.parse_elf64_sections)
                if rel in (
                    "tools/gpu_generate_clock_object_metadata.py",
                    "tools/gpu_generate_register_policy_oracle.py",
                ):
                    with tempfile.TemporaryDirectory() as tmp:
                        t = Path(tmp)
                        fallback = t / "nvidia/nv-kernel.o_binary"
                        fallback.parent.mkdir(parents=True)
                        fallback.write_bytes(b"ok")
                        with mock.patch.dict(
                            os.environ,
                            {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                            clear=True,
                        ):
                            with self.assertRaisesRegex(SystemExit, "NV_RS_RM_OBJECT not found"):
                                mod.find_rm_object()
                elif rel == "tools/gpu_generate_gv100.py":
                    with tempfile.TemporaryDirectory() as tmp:
                        t = Path(tmp)
                        fallback = t / "nvidia/nv-kernel.o_binary"
                        fallback.parent.mkdir(parents=True)
                        fallback.write_bytes(b"ok")
                        with mock.patch.dict(
                            os.environ,
                            {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                            clear=True,
                        ):
                            self.assertEqual(mod.find_rm_object(), fallback)
                        home_obj = t / "extracted/kernel/nvidia/nv-kernel.o_binary"
                        home_obj.parent.mkdir(parents=True)
                        home_obj.write_bytes(b"home")
                        with (
                            mock.patch.dict(os.environ, {}, clear=True),
                            mock.patch.object(mod, "DEFAULT_ANALYSIS_ROOT", t),
                        ):
                            self.assertEqual(mod.find_rm_object(), home_obj)
                else:
                    self.assertIs(mod.find_rm_object, reader.find_rm_object)

        # strict_env=False falls through a missing NV_RS_RM_OBJECT to NV_RS_KERNEL_SRC,
        # and explicit beats strict_env=True when the explicit file exists.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fallback = t / "nvidia/nv-kernel.o_binary"
            fallback.parent.mkdir(parents=True)
            fallback.write_bytes(b"ok")
            with mock.patch.dict(
                os.environ,
                {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                clear=True,
            ):
                self.assertEqual(reader.find_rm_object(), fallback)
                self.assertEqual(reader.find_rm_object(explicit=fallback, strict_env=True), fallback)
                with self.assertRaisesRegex(SystemExit, "NV_RS_RM_OBJECT not found"):
                    reader.find_rm_object(strict_env=True)

        # Extended section header count (e_shnum=0) and shstrndx (SHN_XINDEX=0xFFFF).
        shstr = b"\x00.shstrtab\x00"
        sh_off = 64 + len(shstr)
        ehdr = bytearray(64)
        ehdr[0:16] = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 1, 62, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, 0, 0xFFFF)
        sh0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 2, 1, 0, 0, 0)
        sh1 = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(shstr), 0, 0, 1, 0)
        elf_bytes = bytes(ehdr) + shstr + sh0 + sh1
        sections, by_name = reader.parse_elf64_sections(elf_bytes)
        self.assertEqual(len(sections), 2)
        self.assertEqual(by_name, {"": 0, ".shstrtab": 1})
        parsed = reader.Elf64Relocatable(elf_bytes)
        self.assertEqual(parsed.section_index(".shstrtab"), 1)
        self.assertEqual(parsed.section_data(".shstrtab"), shstr)

        # Truncated section header table is rejected cleanly.
        with self.assertRaisesRegex(SystemExit, "exceeds file size"):
            reader.parse_elf64_sections(bytes(ehdr) + shstr + sh0)


if __name__ == "__main__":
    unittest.main()
