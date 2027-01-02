from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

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
    xfail_example,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PBT_SRC = REPO_ROOT / "pbt" / "python" / "src"


@given(gen.int(-100, 100), gen.int(-100, 100))
@example(0, 0)
@settings(seed=1, max_runs=50, failure_dir="none")
def test_given_positional_commutativity(a: int, b: int) -> None:
    assert a + b == b + a


@example(x=0, y=5)
@given(x=gen.int(0, 10), y=gen.int(0, 10))
@settings(seed=2, max_runs=40, failure_dir="none")
def test_given_keyword_args_and_reverse_decorator_order(x: int, y: int) -> None:
    assert 0 <= x <= 10 and 0 <= y <= 10


@prop_dec(gen.string(min_len=0, max_len=16, charset="ascii_printable"))
@cover("non-empty", 30)
@settings(seed=3, max_runs=80, failure_dir="none")
def test_property_decorator_with_cover_and_fixture(tmp_path: Path, s: str) -> None:
    collect("non-empty" if s else "empty")
    target(len(s), "len")
    p = tmp_path / "sample.txt"
    p.write_text(s, encoding="utf-8")
    assert p.read_text(encoding="utf-8") == s


@given(gen.int(0, 10))
@xfail_example(99)
@settings(seed=4, max_runs=20, failure_dir="none")
def test_xfail_example_passes_when_expected_fails(x: int) -> None:
    assert x <= 10


class TestPytestClassIntegration:
    @given(gen.list(gen.int(-50, 50), max_len=10))
    @settings(seed=5, max_runs=30, failure_dir="none")
    def test_reverse_twice_is_identity(self, xs: list[int]) -> None:
        assert list(reversed(list(reversed(xs)))) == xs

    def test_imperative_check_inside_pytest(self) -> None:
        report = check(
            gen.int(1, 20),
            lambda n: assume(n % 2 == 0) or None,
            seed=6,
            max_runs=20,
            failure_dir="none",
        )
        assert report.status == "passed"
        assert report.runs == 20


def _run_pytest_subprocess(
    args: list[str], cwd: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": str(PBT_SRC),
    }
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
        [sys.executable, "-m", "pytest", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def test_pytest_subprocess_replay_command_and_warnings(tmp_path: Path) -> None:
    test_file = tmp_path / "test_sample_suite.py"
    test_file.write_text(
        "import os\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@given(gen.int(0, 1000))\n"
        "@settings(seed=7, max_runs=100)\n"
        "def test_first_passes(x: int) -> None:\n"
        "    assert x >= 0\n"
        "\n"
        "@given(gen.int(0, 1000))\n"
        "@settings(seed=7, max_runs=100)\n"
        "def test_second_planted(x: int) -> None:\n"
        "    if os.environ.get('PLANT_BUG') == '1':\n"
        "        assert x < 42, 'planted threshold'\n"
        "    else:\n"
        "        assert x >= 0\n",
        encoding="utf-8",
    )

    # 1. Passing run exits 0 with strict PytestReturnNotNoneWarning as error
    ok = _run_pytest_subprocess(
        ["-W", "error::pytest.PytestReturnNotNoneWarning", str(test_file.name)],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(tmp_path / ".tear-failures")},
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "2 passed" in ok.stdout

    # 2. Planted bug fails, shrinks to 42, saves to .tear-failures/, prints pasteable replay command
    fail_run = _run_pytest_subprocess(
        [str(test_file.name)],
        cwd=tmp_path,
        extra_env={
            "PLANT_BUG": "1",
            "PBT_FAILURE_DIR": str(tmp_path / ".tear-failures"),
        },
    )
    assert fail_run.returncode != 0
    combined = fail_run.stdout + fail_run.stderr
    assert "Minimal counterexample:" in combined
    assert "\n    42\n" in combined or "    42" in combined
    assert list((tmp_path / ".tear-failures").glob("*.jsonl"))

    m = re.search(r"Replay natively:\s+(PBT_REPLAY=(\S+)\s+pytest\s+(.+))", combined)
    assert m is not None, f"missing Replay natively line in:\n{combined}"
    token = m.group(2)
    pytest_target = shlex.split(m.group(3).strip())
    assert token.startswith("tpbt2_")

    # 3. Running the exact printed replay command replays ONLY that single test
    replay_run = _run_pytest_subprocess(
        pytest_target,
        cwd=tmp_path,
        extra_env={
            "PLANT_BUG": "1",
            "PBT_REPLAY": token,
            "PBT_FAILURE_DIR": "none",
        },
    )
    assert replay_run.returncode != 0
    assert "collected 1 item" in replay_run.stdout
    assert "1 failed" in replay_run.stdout
    assert "test_first_passes" not in replay_run.stdout

    # 4. Running the whole file with PBT_REPLAY fails with mismatch / one-property guard
    whole_replay = _run_pytest_subprocess(
        [str(test_file.name)],
        cwd=tmp_path,
        extra_env={
            "PLANT_BUG": "1",
            "PBT_REPLAY": token,
            "PBT_FAILURE_DIR": "none",
        },
    )
    assert whole_replay.returncode != 0
    assert "this token belongs to" in (whole_replay.stdout + whole_replay.stderr)


def test_example_pbt_python_pytest(tmp_path: Path) -> None:
    example_test = REPO_ROOT / "examples" / "pbt-python" / "test_rle.py"
    ok = _run_pytest_subprocess(
        [str(example_test)],
        cwd=REPO_ROOT,
        extra_env={"PBT_FAILURE_DIR": str(tmp_path / ".tear-failures")},
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    buggy = _run_pytest_subprocess(
        [str(example_test)],
        cwd=REPO_ROOT,
        extra_env={
            "PLANT_BUG": "1",
            "PBT_FAILURE_DIR": str(tmp_path / ".tear-failures"),
        },
    )
    assert buggy.returncode != 0
    out = buggy.stdout + buggy.stderr
    assert "'aaaaaaaaaa'" in out
    assert "42" in out


def test_unittest_skip_test_skips_in_pytest(tmp_path: Path) -> None:
    failure_dir = tmp_path / ".tear-failures"
    test_file = tmp_path / "test_skip_in_pytest.py"
    test_file.write_text(
        "import unittest\n"
        "from tear_pbt import check, gen, given, settings\n"
        "\n"
        "class TestSkipInPytest(unittest.TestCase):\n"
        "    @given(gen.int(0, 1000))\n"
        "    @settings(seed=7, max_runs=50)\n"
        "    def test_given_skip(self, x: int) -> None:\n"
        "        self.skipTest('skipped via @given')\n"
        "\n"
        "    def test_check_skip(self) -> None:\n"
        "        def body(x: int) -> None:\n"
        "            self.skipTest('skipped via check')\n"
        "        check(gen.int(0, 1000), body, seed=7, max_runs=50)\n",
        encoding="utf-8",
    )
    res = _run_pytest_subprocess(
        [str(test_file.name), "-v"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
    )
    combined = res.stdout + res.stderr
    assert res.returncode == 0, combined
    assert "2 skipped" in combined
    assert "FAILED" not in combined
    assert "Verdict: Defect" not in combined
    assert not (failure_dir.exists() and list(failure_dir.glob("*.jsonl")))


def test_pytest_hides_internal_library_frames(tmp_path: Path) -> None:
    test_file = tmp_path / "test_tb_visibility.py"
    test_file.write_text(
        "from tear_pbt import check, gen, given, settings\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=7, max_runs=50, failure_dir='none')\n"
        "def test_decorated_fail(x: int) -> None:\n"
        "    assert x < 10, 'threshold hit'\n"
        "\n"
        "def test_imperative_fail() -> None:\n"
        "    def body(x: int) -> None:\n"
        "        assert x < 10, 'imperative hit'\n"
        "    check(gen.int(0, 100), body, seed=7, max_runs=50, failure_dir='none')\n",
        encoding="utf-8",
    )
    res = _run_pytest_subprocess(
        [str(test_file.name)],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": "none"},
    )
    combined = res.stdout + res.stderr
    assert res.returncode != 0
    assert "tear_pbt/runner.py" not in combined
    assert "def wrapper(" not in combined
    assert "def _finish(" not in combined
    assert "_PropertyDriver" not in combined
    assert "def test_decorated_fail" in combined
    assert "assert x < 10, 'threshold hit'" in combined
    assert "def test_imperative_fail" in combined
    assert "assert x < 10, 'imperative hit'" in combined
    assert "Minimal counterexample:" in combined
    assert "Replay natively:" in combined


def test_pytest_unrunnable_async_and_generator_fail_with_usage_error(tmp_path: Path) -> None:
    failure_dir = tmp_path / ".tear-failures"
    test_file = tmp_path / "test_unrunnable_in_pytest.py"
    test_file.write_text(
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@given(gen.int(0, 10))\n"
        "@settings(seed=1, max_runs=5)\n"
        "async def test_async_not_silent(x: int) -> None:\n"
        "    assert False\n"
        "\n"
        "@given(gen.int(0, 10))\n"
        "@settings(seed=1, max_runs=5)\n"
        "def test_generator_not_silent(x: int):\n"
        "    yield x\n"
        "    assert False\n"
        "\n"
        "@given(gen.int(0, 10))\n"
        "@settings(seed=1, max_runs=5)\n"
        "async def test_async_gen_not_silent(x: int):\n"
        "    yield x\n"
        "    assert False\n",
        encoding="utf-8",
    )
    res = _run_pytest_subprocess(
        ["-W", "error::RuntimeWarning", str(test_file.name), "-v"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
    )
    combined = res.stdout + res.stderr
    assert res.returncode != 0
    assert "3 failed" in combined
    assert "PASSED" not in combined
    assert "UsageError" in combined
    assert "RuntimeWarning" not in combined
    assert not (failure_dir.exists() and list(failure_dir.glob("*.jsonl")))
