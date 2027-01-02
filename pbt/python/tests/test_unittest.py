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

    def test_unittest_subtest_failure_shrinks_and_keeps_saved_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-subtest-") as tmp:
            tmp_path = Path(tmp)
            failure_dir = tmp_path / ".tear-failures"
            test_file = tmp_path / "test_subtest_case.py"
            test_file.write_text(
                "import os\n"
                "import unittest\n"
                "from contextlib import nullcontext\n"
                "from tear_pbt import check, gen\n"
                "\n"
                "class TestCodec(unittest.TestCase):\n"
                "    def test_encode(self) -> None:\n"
                "        def prop(x: int) -> None:\n"
                "            group = self.subTest(x=x) if os.getenv('GROUP') else nullcontext()\n"
                "            with group:\n"
                "                self.assertNotEqual(x, 42)\n"
                "        report = check(gen.int(0, 100), prop, max_runs=1)\n"
                "        print('tear verdict:', report.status)\n",
                encoding="utf-8",
            )

            # 1. Seed 49 draws 42 and saves the failure.
            r1 = self._run_unittest(
                ["test_subtest_case"],
                cwd=tmp_path,
                extra_env={"PBT_SEED": "49", "PBT_FAILURE_DIR": str(failure_dir)},
            )
            self.assertNotEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            saved_files = list(failure_dir.glob("*.jsonl"))
            self.assertEqual(len(saved_files), 1)

            # 2. GROUP=1 wraps assertion in self.subTest; must FAIL via tear_pbt and keep saved file!
            r2 = self._run_unittest(
                ["test_subtest_case"],
                cwd=tmp_path,
                extra_env={"GROUP": "1", "PBT_SEED": "1", "PBT_FAILURE_DIR": str(failure_dir)},
            )
            combined2 = r2.stdout + r2.stderr
            self.assertNotEqual(r2.returncode, 0, combined2)
            self.assertNotIn("tear verdict: passed", combined2)
            self.assertIn("PropertyFailureError", combined2)
            self.assertTrue(saved_files[0].exists(), "subTest failure deleted saved failure!")

            # 3. Third run with GROUP=1 and seed 1 must still replay and fail!
            r3 = self._run_unittest(
                ["test_subtest_case"],
                cwd=tmp_path,
                extra_env={"GROUP": "1", "PBT_SEED": "1", "PBT_FAILURE_DIR": str(failure_dir)},
            )
            self.assertNotEqual(r3.returncode, 0, r3.stdout + r3.stderr)
            self.assertIn("PropertyFailureError", r3.stdout + r3.stderr)

    def test_unittest_discover_and_direct_script_replay_commands(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-discover-") as tmp:
            tmp_path = Path(tmp)
            tests_dir = tmp_path / "tests"
            tests_dir.mkdir()
            (tests_dir / "rates.py").write_text("RATE = 2\n", encoding="utf-8")
            (tests_dir / "test_order.py").write_text(
                "import unittest\n"
                "import rates\n"
                "from tear_pbt import gen, given, settings\n"
                "\n"
                "class TestOrder(unittest.TestCase):\n"
                "    @given(gen.int(0, 100))\n"
                "    @settings(seed=1, max_runs=5)\n"
                "    def test_price(self, x: int) -> None:\n"
                "        self.assertEqual(rates.RATE, 3)\n"
                "\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n",
                encoding="utf-8",
            )

            # 1. `python3 -m unittest discover -s tests`
            disc = self._run_unittest(
                ["discover", "-s", "tests", "-p", "test_order.py"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": "none"},
            )
            combined_disc = disc.stdout + disc.stderr
            self.assertNotEqual(disc.returncode, 0, combined_disc)
            m_disc = re.search(
                r"Replay natively:\s+PBT_REPLAY=(\S+)\s+python3\s+-m\s+unittest\s+(.+)",
                combined_disc,
            )
            self.assertIsNotNone(m_disc, f"missing replay line in:\n{combined_disc}")
            assert m_disc is not None
            tok_disc = m_disc.group(1)
            args_disc = shlex.split(m_disc.group(2).strip())

            replay_disc = self._run_unittest(
                args_disc,
                cwd=tmp_path,
                extra_env={"PBT_REPLAY": tok_disc, "PBT_FAILURE_DIR": "none"},
            )
            out_replay_disc = replay_disc.stdout + replay_disc.stderr
            self.assertNotEqual(replay_disc.returncode, 0, out_replay_disc)
            self.assertIn("PropertyFailureError", out_replay_disc)
            self.assertNotIn("UsageError", out_replay_disc)
            self.assertNotIn("ModuleNotFoundError", out_replay_disc)
            self.assertIn("Ran 1 test", out_replay_disc)

            # 2. Direct script execution: `python3 tests/test_order.py`
            env_direct = {
                **os.environ,
                "PYTHONPATH": str(_PBT_SRC),
                "PBT_FAILURE_DIR": "none",
            }
            for k in ("PBT_REPLAY", "PBT_SEED", "PYTEST_CURRENT_TEST"):
                env_direct.pop(k, None)
            direct = subprocess.run(
                [sys.executable, "tests/test_order.py"],
                cwd=str(tmp_path),
                env=env_direct,
                capture_output=True,
                text=True,
            )
            combined_direct = direct.stdout + direct.stderr
            self.assertNotEqual(direct.returncode, 0, combined_direct)
            m_direct = re.search(
                r"Replay natively:\s+PBT_REPLAY=(\S+)\s+python3\s+(.+)",
                combined_direct,
            )
            self.assertIsNotNone(m_direct, f"missing replay line in:\n{combined_direct}")
            assert m_direct is not None
            tok_direct = m_direct.group(1)
            direct_args = shlex.split(m_direct.group(2).strip())
            self.assertNotEqual(direct_args[0], "-m", combined_direct)

            replay_direct = subprocess.run(
                [sys.executable, *direct_args],
                cwd=str(tmp_path),
                env={**env_direct, "PBT_REPLAY": tok_direct},
                capture_output=True,
                text=True,
            )
            out_replay_direct = replay_direct.stdout + replay_direct.stderr
            self.assertNotEqual(replay_direct.returncode, 0, out_replay_direct)
            self.assertIn("PropertyFailureError", out_replay_direct)
            self.assertNotIn("UsageError", out_replay_direct)
            self.assertIn("Ran 1 test", out_replay_direct)


if __name__ == "__main__":
    unittest.main()
