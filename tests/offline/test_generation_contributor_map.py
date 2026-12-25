#!/usr/bin/env python3
import contextlib
import importlib.util
import io
from pathlib import Path, PureWindowsPath
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("generation_guide", ROOT / "tools/generate_generation_guide.py")
GUIDE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUIDE)


# Keep discovery fixture-only: generation-docs and validate_all perform the
# real checkout freshness check separately.
class ContributorMap(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for _, _, paths, _, guide in GUIDE.DOMAINS:
            for name in (*paths, guide):
                if name in GUIDE.PENDING_SOURCES:
                    continue
                self.make(name.replace("*", ""))
        self.make("AGENTS.md")
        self.output = self.root / GUIDE.OUTPUT

    def make(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        return path

    def check(self):
        with contextlib.redirect_stderr(io.StringIO()):
            return GUIDE.main(["--check"], root=self.root)

    def generate(self):
        self.assertEqual(GUIDE.main([], root=self.root), 0)
        return self.output.read_bytes()

    def test_content_edits_do_not_stale_map(self):
        self.assertEqual(self.check(), 1)
        initial = self.generate()
        source = self.root / GUIDE.DOMAINS[0][2][0]
        source.write_bytes(b"changed")
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.generate(), initial)

    def test_markdown_is_platform_independent(self):
        initial = self.generate()
        # Emulate Windows path formatting without requiring a Windows filesystem.
        with patch.object(GUIDE, "Path", PureWindowsPath):
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.generate(), initial)

    def test_missing_source_and_guide(self):
        self.generate()
        source = self.root / GUIDE.DOMAINS[0][2][0]
        source.unlink()
        self.assertEqual(self.check(), 1)
        self.make(GUIDE.DOMAINS[0][2][0])
        (self.root / GUIDE.DOMAINS[0][-1]).unlink()
        self.assertEqual(self.check(), 1)

    def test_module_family_moves_and_additions(self):
        initial = self.generate()
        source = self.root / "src/nvidia/src/gpu/engine_set.rs"
        moved = source.with_name("engine_set_scheduler.rs")
        source.rename(moved)
        self.make("src/nvidia/src/gpu/engine_set_new.rs")
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.generate(), initial)
        moved.unlink()
        (moved.parent / "engine_set_new.rs").unlink()
        self.make("src/nvidia/src/gpu/engine_set_tests.rs")
        self.assertEqual(self.check(), 1)

    def test_unmapped_namespace_member_and_overlap(self):
        self.generate()
        source = self.make("src/nvidia/src/gpu/new_component_manifest.rs")
        with self.assertRaisesRegex(ValueError, "unmapped source"):
            GUIDE.render(self.root)
        self.assertEqual(self.check(), 1)
        source.unlink()
        domain = GUIDE.DOMAINS[0]
        overlapping = (*domain[:2], (*domain[2], "src/nvidia/src/gpu/chip_arch.rs"), *domain[3:])
        with patch.object(GUIDE, "DOMAINS", (overlapping, *GUIDE.DOMAINS[1:])):
            with self.assertRaisesRegex(ValueError, "duplicate source"):
                GUIDE.render(self.root)
            self.assertEqual(self.check(), 1)
        duplicate = (*domain[:2], (*domain[2], domain[2][0]), *domain[3:])
        with patch.object(GUIDE, "DOMAINS", (duplicate, *GUIDE.DOMAINS[1:])):
            with self.assertRaisesRegex(ValueError, "duplicate selector"):
                GUIDE.render(self.root)
            self.assertEqual(self.check(), 1)

    def test_pending_source_arrival_needs_no_refresh(self):
        initial = self.generate()
        for name in GUIDE.PENDING_SOURCES:
            self.make(name.replace("*", "reviewed_" if "*startup" in name else ""))
            self.assertEqual(self.check(), 0)
        self.assertEqual(self.generate(), initial)

    def test_manual_edits_rejected(self):
        self.generate()
        self.output.write_bytes(self.output.read_bytes() + b"manual edit")
        self.assertEqual(self.check(), 1)

    def test_markdown_links_match_declared_targets(self):
        generated = self.generate().decode("utf-8")
        self.assertIn("[`src/nvidia/src/hardware.rs`](../src/nvidia/src/hardware.rs)", generated)
        self.assertIn("[`src/nvidia/src/gpu/chip_arch*.rs`](../src/nvidia/src/gpu)", generated)
        self.assertIn("[`tools/verify_generation_readiness.py`](../tools)", generated)


if __name__ == "__main__":
    unittest.main()
