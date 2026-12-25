"""Check VRAM runner failures without probing a GPU or building the helper."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import vram_overcommit as runner  # noqa: E402


class VramOvercommit(unittest.TestCase):
    gpu = "GPU-12345678-9abc-4def-8123-456789abcdef"

    def test_environment_pins_one_gpu(self):
        listing = f"GPU 0: Example (UUID: {self.gpu})\n"
        for invalid in ("", listing * 2, listing + "  MIG 1g.5gb\n", listing.replace(self.gpu, "GPU-bad")):
            with self.subTest(invalid=invalid), patch.object(runner, "output", return_value=invalid):
                with self.assertRaises(SystemExit):
                    runner.environment()
        replies = [listing, "Example, 580, 8000, 0, 0, 8000, 4, 16", "BAR1 Memory Usage\nTotal : 256 MiB"]
        with patch.object(runner, "output", side_effect=replies) as smi, patch.object(Path, "read_text", return_value="580"):
            self.assertEqual(runner.environment()["uuid"], self.gpu)
            for call in smi.call_args_list[1:]:
                self.assertEqual(call.args[1:3], ("-i", self.gpu))

    def test_helpers_get_the_same_uuid(self):
        with patch.object(subprocess, "Popen") as start, patch.object(runner.Program, "line", return_value={}):
            for api in ("cuda", "vk", "gl"):
                runner.Program("helper", api, 1, None, self.gpu)
                cmd = start.call_args.args[0]
                self.assertEqual(cmd[cmd.index("-u") + 1], "123456789abc4def8123456789abcdef")

    def test_bad_hold_fails_before_probing(self):
        for size in ("-1", "0", "1", "1073741825"):
            argv = ["runner", "--beside", "true", "--only", "beside", "--hold", size]
            with self.subTest(size=size), patch.object(sys, "argv", argv), patch.object(runner, "environment") as env:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)
                env.assert_not_called()

    def test_scratch_only_skips_companion_and_keeps_refusal(self):
        with patch.object(runner, "Program") as program, patch.object(subprocess, "run") as run:
            helper = program.return_value
            helper.result = {"held_mib": 0, "refused": 2}
            helper.finish.return_value = {**helper.result, "exit": 0}
            result = runner.together("helper", ["cuda"], 2, "exit 7", gpu=self.gpu)
            run.assert_not_called()
            self.assertIn("no test chunks", result["error"])
            self.assertEqual(result["programs"][0]["refused"], 2)

    def test_failed_check_keeps_both_results(self):
        with patch.object(runner, "Program") as program, patch.object(subprocess, "run") as run:
            helper = program.return_value
            helper.result = {"held_mib": 2}
            helper.check.side_effect = RuntimeError("helper exited")
            helper.process.poll.return_value = None
            run.return_value.returncode = 7
            result = runner.together("helper", ["cuda"], 2, "exit 7", gpu=self.gpu)
            self.assertEqual(result["beside"], {"command": "exit 7", "exit": 7})
            self.assertEqual(result["programs"], [{"held_mib": 2}])
            self.assertEqual(result["error"], "helper exited")
            helper.stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
