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

    def test_unittest_subtest_skip_does_not_suppress_later_subtests(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-subskip-") as tmp:
            tmp_path = Path(tmp)
            failure_dir = tmp_path / ".tear-failures"
            (tmp_path / "test_subskip.py").write_text(
                "import unittest\n"
                "from tear_pbt import PropertyFailureError, check, gen, given, settings\n"
                "\n"
                "class Groups(unittest.TestCase):\n"
                "    def both_fail(self, x: int) -> None:\n"
                "        for label in ('optional', 'required'):\n"
                "            with self.subTest(part=label):\n"
                "                if label == 'optional':\n"
                "                    self.skipTest('not installed')\n"
                "                self.assertEqual(x, -1)\n"
                "\n"
                "    @given(gen.int(0, 10))\n"
                "    @settings(max_runs=1, seed=1)\n"
                "    def test_decorated_fail(self, x: int) -> None:\n"
                "        self.both_fail(x)\n"
                "\n"
                "    def test_imperative_fail(self) -> None:\n"
                "        check(gen.int(0, 10), self.both_fail, seed=1, max_runs=1)\n"
                "\n"
                "    @given(gen.int(0, 10))\n"
                "    @settings(max_runs=5, seed=1)\n"
                "    def test_skip_then_pass(self, x: int) -> None:\n"
                "        with self.subTest(part='optional'):\n"
                "            self.skipTest('optional missing')\n"
                "        with self.subTest(part='required'):\n"
                "            self.assertGreaterEqual(x, 0)\n"
                "\n"
                "    @given(gen.int(0, 100))\n"
                "    @settings(max_runs=1, seed=49)\n"
                "    def test_nested_fail(self, x: int) -> None:\n"
                "        with self.subTest(section='outer'):\n"
                "            with self.subTest(n=x):\n"
                "                self.assertNotEqual(x, 42)\n"
                "\n"
                "    def test_restore_subtests(self) -> None:\n"
                "        def prop(x: int) -> None:\n"
                "            with self.subTest(n=x):\n"
                "                self.assertNotEqual(x, 42)\n"
                "        self.assertTrue(self._outcome.result_supports_subtests)\n"
                "        with self.assertRaises(PropertyFailureError):\n"
                "            check(gen.int(0, 100), prop, seed=49, max_runs=1, failure_dir='none')\n"
                "        self.assertTrue(self._outcome.result_supports_subtests)\n"
                "        ran_after = False\n"
                "        with self.subTest(outside=True):\n"
                "            self.skipTest('outside skip')\n"
                "        ran_after = True\n"
                "        self.assertTrue(ran_after)\n",
                encoding="utf-8",
            )

            # 1. Skipped subtest followed by failing subtest MUST FAIL (decorated & imperative), shrink to 0, and save!
            for method in ("test_decorated_fail", "test_imperative_fail"):
                fdir = failure_dir / method
                res = self._run_unittest(
                    [f"test_subskip.Groups.{method}"],
                    cwd=tmp_path,
                    extra_env={"PBT_FAILURE_DIR": str(fdir)},
                )
                combined = res.stdout + res.stderr
                self.assertNotEqual(res.returncode, 0, combined)
                self.assertIn("FAILED (failures=1)", combined)
                self.assertIn("PropertyFailureError", combined)
                self.assertIn("    0", combined)
                self.assertEqual(len(list(fdir.glob("*.jsonl"))), 1, combined)

            # 2. Skipped subtest followed by passing subtest MUST PASS with 0 saved rows!
            fdir_pass = failure_dir / "pass"
            res_pass = self._run_unittest(
                ["test_subskip.Groups.test_skip_then_pass"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": str(fdir_pass)},
            )
            self.assertEqual(res_pass.returncode, 0, res_pass.stdout + res_pass.stderr)
            self.assertIn("OK", res_pass.stderr)
            self.assertFalse(fdir_pass.exists() and list(fdir_pass.glob("*.jsonl")))

            # 3. Nested subtest failing MUST FAIL & shrink to 42 and save!
            fdir_nested = failure_dir / "nested"
            res_nested = self._run_unittest(
                ["test_subskip.Groups.test_nested_fail"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": str(fdir_nested)},
            )
            combined_nested = res_nested.stdout + res_nested.stderr
            self.assertNotEqual(res_nested.returncode, 0, combined_nested)
            self.assertIn("FAILED (failures=1)", combined_nested)
            self.assertIn("    42", combined_nested)
            self.assertEqual(len(list(fdir_nested.glob("*.jsonl"))), 1)

            # 4. Restores subTest support after imperative check!
            res_restore = self._run_unittest(
                ["test_subskip.Groups.test_restore_subtests"],
                cwd=tmp_path,
                extra_env={"PBT_FAILURE_DIR": "none"},
            )
            self.assertEqual(res_restore.returncode, 0, res_restore.stdout + res_restore.stderr)

            # 5. Simulated pytest-9-style result object (has addSubTest and addSkip raising SkipTest):
            #    subTest skip isolation must still catch the second subtest's failure.
            class _Pytest9LikeResult(unittest.TestResult):
                def addSkip(self, test: unittest.TestCase, reason: str) -> None:
                    raise unittest.SkipTest(reason)

            class _Case(unittest.TestCase):
                @given(gen.int(0, 10))
                @settings(max_runs=1, seed=1, failure_dir="none")
                def test_case(self, x: int) -> None:
                    with self.subTest(part="opt"):
                        self.skipTest("opt")
                    with self.subTest(part="req"):
                        self.assertEqual(x, -1)

            res_p9 = _Pytest9LikeResult()
            _Case("test_case").run(res_p9)
            self.assertEqual(len(res_p9.failures), 1, res_p9.errors)
            self.assertEqual(len(res_p9.skipped), 0)
            self.assertIn("PropertyFailureError", res_p9.failures[0][1])

    def test_unittest_replay_command_variations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tear-pbt-ut-cmds-") as tmp:
            tmp_path = Path(tmp)
            uni = (
                "import os, unittest\n"
                "from tear_pbt import given, gen\n"
                "class TestOrder(unittest.TestCase):\n"
                "    @given(gen.int(0, 100))\n"
                "    def test_price(self, x: int) -> None:\n"
                "        if not os.getenv('PRICE_CORRECT'):\n"
                "            self.assertNotEqual(x, 42)\n"
            )
            base_env = {"PBT_FAILURE_DIR": "none", "PBT_SEED": "49", "PBT_MAX_RUNS": "1"}

            def _extract_replay(output: str) -> tuple[str, list[str]]:
                m = re.search(r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(.+)", output)
                self.assertIsNotNone(m, f"missing Replay natively line in:\n{output}")
                assert m is not None
                cmd = shlex.split(m.group(2).strip())
                self.assertEqual(cmd[0], "python3", cmd)
                return m.group(1), cmd[1:]

            def _run_py(py_args: list[str], extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
                env = {**os.environ, "PYTHONPATH": str(_PBT_SRC)}
                for k in ("PBT_REPLAY", "PBT_SEED", "PBT_FAILURE_DIR", "PBT_MAX_RUNS", "PYTEST_CURRENT_TEST", "PRICE_CORRECT"):
                    env.pop(k, None)
                env.update(extra_env)
                return subprocess.run(
                    [sys.executable, *py_args],
                    cwd=str(tmp_path),
                    env=env,
                    capture_output=True,
                    text=True,
                )

            # 1. Overlapping method names (`test_price` vs `test_price_extra`) under discover -s .
            (tmp_path / "test_sums.py").write_text(
                uni
                + "    @given(gen.int(0, 100))\n"
                + "    def test_price_extra(self, x: int) -> None:\n"
                + "        pass\n",
                encoding="utf-8",
            )
            r_ov = self._run_unittest(["discover", "-s", ".", "-p", "test_sums.py"], cwd=tmp_path, extra_env=base_env)
            tok_ov, args_ov = _extract_replay(r_ov.stdout + r_ov.stderr)
            self.assertEqual(args_ov, ["-m", "unittest", "test_sums.TestOrder.test_price"])
            rep_ov = _run_py(args_ov, {**base_env, "PBT_REPLAY": tok_ov})
            self.assertNotEqual(rep_ov.returncode, 0, rep_ov.stdout + rep_ov.stderr)
            self.assertIn("Ran 1 test", rep_ov.stderr)
            self.assertNotIn("UsageError", rep_ov.stdout + rep_ov.stderr)
            rep_ov_fixed = _run_py(args_ov, {**base_env, "PBT_REPLAY": tok_ov, "PRICE_CORRECT": "1"})
            self.assertEqual(rep_ov_fixed.returncode, 0, rep_ov_fixed.stdout + rep_ov_fixed.stderr)
            self.assertIn("Ran 1 test", rep_ov_fixed.stderr)

            # 2. Importable package: default discover, explicit -s/-t, AND positional discover
            pkg = tmp_path / "tests"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "test_orders.py").write_text(uni, encoding="utf-8")
            for mode in (
                ["discover", "-p", "test_orders.py"],
                ["discover", "-s", "tests", "-t", ".", "-p", "test_orders.py"],
                ["discover", "tests", "test_orders.py", "."],
            ):
                r_pkg = self._run_unittest(mode, cwd=tmp_path, extra_env=base_env)
                tok_pkg, args_pkg = _extract_replay(r_pkg.stdout + r_pkg.stderr)
                self.assertEqual(
                    args_pkg, ["-m", "unittest", "tests.test_orders.TestOrder.test_price"], mode
                )
                rep_pkg = _run_py(args_pkg, {**base_env, "PBT_REPLAY": tok_pkg})
                out_pkg = rep_pkg.stdout + rep_pkg.stderr
                self.assertNotEqual(rep_pkg.returncode, 0, out_pkg)
                self.assertIn("Ran 1 test", out_pkg)
                self.assertNotIn("UsageError", out_pkg)

            # 3. Module-as-main (`python3 -m tests.test_orders`) with relative import
            (pkg / "helper.py").write_text("PRICE = 42\n", encoding="utf-8")
            (pkg / "test_orders.py").write_text(
                "from .helper import PRICE\n"
                + uni.replace("42", "PRICE")
                + "\nif __name__ == '__main__':\n    unittest.main()\n",
                encoding="utf-8",
            )
            r_mod = _run_py(["-m", "tests.test_orders"], base_env)
            tok_mod, args_mod = _extract_replay(r_mod.stdout + r_mod.stderr)
            self.assertEqual(args_mod, ["-m", "tests.test_orders", "TestOrder.test_price"])
            rep_mod = _run_py(args_mod, {**base_env, "PBT_REPLAY": tok_mod})
            out_mod = rep_mod.stdout + rep_mod.stderr
            self.assertNotEqual(rep_mod.returncode, 0, out_mod)
            self.assertIn("Ran 1 test", out_mod)
            self.assertNotIn("ImportError", out_mod)
            self.assertNotIn("UsageError", out_mod)

            # 4. Non-package discover with sibling import AND overlapping method names
            nonpkg = tmp_path / "nonpkg"
            nonpkg.mkdir()
            (nonpkg / "rates.py").write_text("RATE = 42\n", encoding="utf-8")
            (nonpkg / "test_rates.py").write_text(
                "import os, unittest\n"
                "import rates\n"
                "from tear_pbt import given, gen\n"
                "class TestRate(unittest.TestCase):\n"
                "    @given(gen.int(0, 100))\n"
                "    def test_price(self, x: int) -> None:\n"
                "        if not os.getenv('PRICE_CORRECT'):\n"
                "            self.assertNotEqual(x, rates.RATE)\n"
                "    @given(gen.int(0, 100))\n"
                "    def test_price_extra(self, x: int) -> None:\n"
                "        pass\n",
                encoding="utf-8",
            )
            for mode in (
                ["discover", "-s", "nonpkg", "-p", "test_rates.py"],
                ["discover", "nonpkg", "test_rates.py"],
            ):
                r_np = self._run_unittest(mode, cwd=tmp_path, extra_env=base_env)
                tok_np, args_np = _extract_replay(r_np.stdout + r_np.stderr)
                rep_np = _run_py(args_np, {**base_env, "PBT_REPLAY": tok_np})
                out_np = rep_np.stdout + rep_np.stderr
                self.assertNotEqual(rep_np.returncode, 0, out_np)
                self.assertIn("Ran 1 test", out_np)
                self.assertNotIn("UsageError", out_np)
                rep_np_fixed = _run_py(args_np, {**base_env, "PBT_REPLAY": tok_np, "PRICE_CORRECT": "1"})
                self.assertEqual(rep_np_fixed.returncode, 0, rep_np_fixed.stdout + rep_np_fixed.stderr)
                self.assertIn("Ran 1 test", rep_np_fixed.stderr)

            # 5. @settings(env=...) on unittest.TestCase still preserves unittest identity and replay command!
            (tmp_path / "test_ut_env.py").write_text(
                "import unittest\n"
                "from tear_pbt import gen, given, settings\n"
                "class TestUtEnv(unittest.TestCase):\n"
                "    @given(gen.int(0, 100))\n"
                "    @settings(env={'PBT_SEED': '49', 'PBT_MAX_RUNS': '1', 'PBT_FAILURE_DIR': 'none'})\n"
                "    def test_env_id(self, x: int) -> None:\n"
                "        self.assertNotEqual(x, 42)\n",
                encoding="utf-8",
            )
            r_ut_env = self._run_unittest(["test_ut_env"], cwd=tmp_path, extra_env={})
            out_ut_env = r_ut_env.stdout + r_ut_env.stderr
            self.assertNotEqual(r_ut_env.returncode, 0, out_ut_env)
            tok_ue, args_ue = _extract_replay(out_ut_env)
            self.assertEqual(args_ue, ["-m", "unittest", "test_ut_env.TestUtEnv.test_env_id"])


if __name__ == "__main__":
    unittest.main()
