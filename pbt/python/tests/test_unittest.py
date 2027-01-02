from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

_TESTS_DIR = Path(__file__).resolve().parent
_PBT_SRC = _TESTS_DIR.parent / "src"
_REPO_ROOT = _TESTS_DIR.parents[2]
if str(_PBT_SRC) not in sys.path:
    sys.path.insert(0, str(_PBT_SRC))

from tear_pbt import (
    assume,
    check,
    collect,
    cover,
    example,
    gen,
    given,
    property as prop_dec,
    settings,
    target,
)


class TestUnittestIntegration(unittest.TestCase):
    @given(gen.int(-100, 100), gen.int(-100, 100))
    @example(0, 0)
    @settings(seed=11, max_runs=40, failure_dir="none")
    def test_given_method(self, a: int, b: int) -> None:
        self.assertEqual(a + b, b + a)

    @prop_dec(gen.string(min_len=0, max_len=12, charset="alphanumeric"))
    @cover("non-empty", 30)
    @settings(seed=12, max_runs=60, failure_dir="none")
    def test_property_decorator_method(self, s: str) -> None:
        collect("non-empty" if s else "empty")
        target(len(s), "len")
        self.assertEqual(s.encode("utf-8").decode("utf-8"), s)

    def test_imperative_check_inside_testcase(self) -> None:
        report = check(
            gen.int(0, 50),
            lambda x: self.assertGreaterEqual(x, 0),
            seed=13,
            max_runs=30,
            failure_dir="none",
        )
        self.assertEqual(report.status, "passed")
        self.assertEqual(report.runs, 30)


class TestUnittestSubprocessReplay(unittest.TestCase):
    def _run_unittest(
        self, args: list[str], cwd: Path, extra_env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONPATH": str(_PBT_SRC)}
        for k in (
            "PBT_PROFILE",
            "PBT_REPLAY",
            "PBT_SEED",
            "PBT_FAILURE_DIR",
            "PBT_STATS",
            "PBT_MAX_RUNS",
            "PBT_MAX_VALUE_CHARS",
            "PYTEST_CURRENT_TEST",
            "PLANT_BUG",
        ):
            env.pop(k, None)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-m", "unittest", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
        )

    def test_unittest_failure_is_fail_not_error_and_replay_command_works(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-") as tmp:
            tmp_path = Path(tmp)
            test_file = tmp_path / "test_ut_sample.py"
            test_file.write_text(
                "import os\n"
                "import unittest\n"
                "from tear_pbt import gen, given, settings\n"
                "\n"
                "class TestSample(unittest.TestCase):\n"
                "    @given(gen.int(0, 1000))\n"
                "    @settings(seed=7, max_runs=50)\n"
                "    def test_ok(self, x: int) -> None:\n"
                "        self.assertGreaterEqual(x, 0)\n"
                "\n"
                "    @given(gen.int(0, 1000))\n"
                "    @settings(seed=7, max_runs=100)\n"
                "    def test_planted(self, x: int) -> None:\n"
                "        if os.environ.get('PLANT_BUG') == '1':\n"
                "            self.assertLess(x, 42)\n"
                "        else:\n"
                "            self.assertGreaterEqual(x, 0)\n",
                encoding="utf-8",
            )

            # 1. Fixed passes
            ok = self._run_unittest(
                ["test_ut_sample"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": str(tmp_path / ".tear-failures")},
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn("Ran 2 tests", ok.stderr)

            # 2. Planted bug fails as FAIL (not ERROR) and prints pasteable unittest command
            fail_run = self._run_unittest(
                ["test_ut_sample"],
                cwd=tmp_path,
                extra_env={
                    "PLANT_BUG": "1",
                    "PBT_FAILURE_DIR": str(tmp_path / ".tear-failures"),
                },
            )
            self.assertNotEqual(fail_run.returncode, 0)
            combined = fail_run.stdout + fail_run.stderr
            self.assertIn("FAIL: test_planted", combined)
            self.assertNotIn("ERROR: test_planted", combined)
            self.assertIn("    42", combined)

            m = re.search(
                r"Replay natively:\s+PBT_REPLAY=(\S+)\s+python3\s+-m\s+unittest\s+(.+)",
                combined,
            )
            self.assertIsNotNone(m, f"missing Replay natively line in:\n{combined}")
            assert m is not None
            token = m.group(1)
            ut_args = shlex.split(m.group(2).strip())

            # 3. Pasting the printed command replays ONLY the single failing test
            replay_run = self._run_unittest(
                ut_args,
                cwd=tmp_path,
                extra_env={
                    "PLANT_BUG": "1",
                    "PBT_REPLAY": token,
                    "PBT_FAILURE_DIR": "none",
                },
            )
            self.assertNotEqual(replay_run.returncode, 0)
            self.assertIn("Ran 1 test", replay_run.stderr)
            self.assertIn("FAIL: test_planted", replay_run.stderr)

    def test_example_pbt_python_unittest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ex-ut-") as tmp:
            ok = self._run_unittest(
                ["discover", "-s", "examples/pbt-python", "-p", "test_rle_unittest.py"],
                cwd=_REPO_ROOT,
                extra_env={"PBT_FAILURE_DIR": tmp},
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            buggy = self._run_unittest(
                ["discover", "-s", "examples/pbt-python", "-p", "test_rle_unittest.py"],
                cwd=_REPO_ROOT,
                extra_env={"PLANT_BUG": "1", "PBT_FAILURE_DIR": tmp},
            )
            self.assertNotEqual(buggy.returncode, 0)
            self.assertIn("FAIL: test_roundtrip", buggy.stderr)
            self.assertIn("'aaaaaaaaaa'", buggy.stderr)

    def test_unittest_skip_test_skips_without_shrinking_or_saving(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-skip-") as tmp:
            tmp_path = Path(tmp)
            failure_dir = tmp_path / ".tear-failures"
            test_file = tmp_path / "test_ut_skip.py"
            test_file.write_text(
                "import unittest\n"
                "from tear_pbt import check, gen, given, settings\n"
                "\n"
                "given_calls = 0\n"
                "check_calls = 0\n"
                "\n"
                "class TestSkipCase(unittest.TestCase):\n"
                "    @given(gen.int(0, 1000))\n"
                "    @settings(seed=7, max_runs=50)\n"
                "    def test_given_skip(self, x: int) -> None:\n"
                "        global given_calls\n"
                "        given_calls += 1\n"
                "        self.skipTest('not applicable in this env')\n"
                "\n"
                "    def test_check_skip(self) -> None:\n"
                "        def body(x: int) -> None:\n"
                "            global check_calls\n"
                "            check_calls += 1\n"
                "            self.skipTest('check skipped')\n"
                "        check(gen.int(0, 1000), body, seed=7, max_runs=50)\n"
                "\n"
                "    def test_z_no_shrinking_calls(self) -> None:\n"
                "        self.assertEqual(given_calls, 1)\n"
                "        self.assertEqual(check_calls, 1)\n",
                encoding="utf-8",
            )

            res = self._run_unittest(
                ["test_ut_skip", "-v"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
            )
            combined = res.stdout + res.stderr
            self.assertEqual(res.returncode, 0, combined)
            self.assertIn("OK (skipped=2)", combined)
            self.assertNotIn("FAIL:", combined)
            self.assertNotIn("ERROR:", combined)
            self.assertFalse(failure_dir.exists() and list(failure_dir.glob("*.jsonl")))


if __name__ == "__main__":
    unittest.main()
