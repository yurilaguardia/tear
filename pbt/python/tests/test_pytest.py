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

    m = re.search(
        r"Replay natively:\s+(PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+))",
        combined,
    )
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


def test_pytest_skip_or_xfail_during_shrinking_preserves_failure(tmp_path: Path) -> None:
    failure_dir = tmp_path / ".tear-failures"
    test_file = tmp_path / "test_shrink_skip.py"
    test_file.write_text(
        "import unittest\n"
        "import pytest\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@pytest.mark.parametrize('abort', [pytest.skip, pytest.xfail, unittest.SkipTest])\n"
        "@settings(seed=1, max_runs=1)\n"
        "@given(gen.int(0, 100))\n"
        "def test_shrinking(abort, x: int) -> None:\n"
        "    if x == 0:\n"
        "        raise abort('unsupported case')\n"
        "    assert x == 0, 'bug'\n",
        encoding="utf-8",
    )
    res = _run_pytest_subprocess(
        ["-rsx", str(test_file.name)],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
    )
    combined = res.stdout + res.stderr
    assert res.returncode != 0, combined
    assert "3 failed" in combined, combined
    assert "skipped" not in combined.lower(), combined
    assert "xfailed" not in combined.lower(), combined
    assert len(list(failure_dir.glob("*.jsonl"))) == 3


def test_pytest_param_id_with_parentheses_preserves_identity_and_replay(tmp_path: Path) -> None:
    failure_dir = tmp_path / ".tear-failures"
    test_file = tmp_path / "test_paren_param.py"
    test_file.write_text(
        "import pytest\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@pytest.mark.parametrize('mode', ['large (default)', 'large (preview)'])\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=1, max_runs=5)\n"
        "def test_format(mode: str, x: int) -> None:\n"
        "    assert mode != 'large (preview)'\n",
        encoding="utf-8",
    )
    res = _run_pytest_subprocess(
        ["test_paren_param.py::test_format[large (preview)]"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
    )
    combined = res.stdout + res.stderr
    assert res.returncode != 0, combined

    m = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        combined,
    )
    assert m is not None, f"missing Replay natively line in:\n{combined}"
    token = m.group(1)
    target_args = shlex.split(m.group(2).strip())
    assert any("large (preview)" in a for a in target_args), target_args

    # Printed replay command reproduces the failure on the exact single case.
    replay_ok = _run_pytest_subprocess(
        target_args,
        cwd=tmp_path,
        extra_env={"PBT_REPLAY": token, "PBT_FAILURE_DIR": "none"},
    )
    assert replay_ok.returncode != 0, replay_ok.stdout + replay_ok.stderr
    assert "collected 1 item" in replay_ok.stdout
    assert "1 failed" in replay_ok.stdout

    # Replaying that token against the sibling param must fail with identity mismatch!
    sibling = _run_pytest_subprocess(
        ["test_paren_param.py::test_format[large (default)]"],
        cwd=tmp_path,
        extra_env={"PBT_REPLAY": token, "PBT_FAILURE_DIR": "none"},
    )
    assert sibling.returncode != 0, sibling.stdout + sibling.stderr
    assert "this token belongs to" in (sibling.stdout + sibling.stderr)


def test_pytest_fail_and_raises_shrink_save_and_respect_xfail_example(tmp_path: Path) -> None:
    failure_dir = tmp_path / ".tear-failures"
    test_file = tmp_path / "test_pytest_outcomes.py"
    test_file.write_text(
        "import pytest\n"
        "from tear_pbt import gen, given, settings, xfail_example\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@xfail_example(999)\n"
        "@settings(seed=1, max_runs=5)\n"
        "def test_expected_failure(x: int) -> None:\n"
        "    if x == 999:\n"
        "        pytest.fail('known bug')\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=7, max_runs=50)\n"
        "def test_fail_call(x: int) -> None:\n"
        "    if x >= 10:\n"
        "        pytest.fail('bug')\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=7, max_runs=50)\n"
        "def test_raises_failure(x: int) -> None:\n"
        "    if x >= 10:\n"
        "        with pytest.raises(IndexError):\n"
        "            pass\n",
        encoding="utf-8",
    )
    res_xfail = _run_pytest_subprocess(
        ["test_pytest_outcomes.py::test_expected_failure"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
    )
    assert res_xfail.returncode == 0, res_xfail.stdout + res_xfail.stderr
    assert "1 passed" in res_xfail.stdout

    for name in ("test_fail_call", "test_raises_failure"):
        res = _run_pytest_subprocess(
            [f"test_pytest_outcomes.py::{name}"],
            cwd=tmp_path,
            extra_env={"PBT_FAILURE_DIR": str(failure_dir)},
        )
        combined = res.stdout + res.stderr
        assert res.returncode != 0, combined
        assert "PropertyFailureError" in combined, combined
        assert "Minimal counterexample:" in combined, combined
        assert "\n    10\n" in combined or "    10" in combined, combined
        assert "Replay natively:" in combined, combined
        assert (failure_dir / f"{name}.jsonl").is_file()


def test_pytest_replay_command_from_subdir_and_module_invocation(tmp_path: Path) -> None:
    import shutil

    # 1. Running pytest from a subdirectory below pytest.ini must print a cwd-relative replay path.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_sub.py").write_text(
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=1, max_runs=5)\n"
        "def test_simple(x: int) -> None:\n"
        "    assert False, 'boom'\n",
        encoding="utf-8",
    )

    res_sub = _run_pytest_subprocess(
        ["test_sub.py::test_simple"],
        cwd=tests_dir,
        extra_env={"PBT_FAILURE_DIR": "none"},
    )
    combined_sub = res_sub.stdout + res_sub.stderr
    assert res_sub.returncode != 0, combined_sub
    m_sub = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        combined_sub,
    )
    assert m_sub is not None, combined_sub
    tok_sub = m_sub.group(1)
    target_sub = shlex.split(m_sub.group(2).strip())
    assert target_sub == ["test_sub.py::test_simple"], target_sub

    replay_sub = _run_pytest_subprocess(
        target_sub,
        cwd=tests_dir,
        extra_env={"PBT_REPLAY": tok_sub, "PBT_FAILURE_DIR": "none"},
    )
    assert replay_sub.returncode != 0, replay_sub.stdout + replay_sub.stderr
    assert "collected 1 item" in replay_sub.stdout
    assert "1 failed" in replay_sub.stdout

    # 2. Running via `python -m pytest` with a local cwd module must print `python3 -m pytest ...`.
    (tmp_path / "app_local_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests_dir / "test_local_mod.py").write_text(
        "import app_local_mod\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "@settings(seed=1, max_runs=5)\n"
        "def test_uses_mod(x: int) -> None:\n"
        "    assert app_local_mod.VALUE == 2\n",
        encoding="utf-8",
    )
    res_mod = _run_pytest_subprocess(
        ["tests/test_local_mod.py::test_uses_mod"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": "none"},
    )
    combined_mod = res_mod.stdout + res_mod.stderr
    assert res_mod.returncode != 0, combined_mod
    m_mod = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(python3\s+-m\s+pytest)\s+(.+)",
        combined_mod,
    )
    assert m_mod is not None, f"expected `python3 -m pytest` in:\n{combined_mod}"
    tok_mod = m_mod.group(1)
    target_mod = shlex.split(m_mod.group(3).strip())

    replay_mod = _run_pytest_subprocess(
        target_mod,
        cwd=tmp_path,
        extra_env={"PBT_REPLAY": tok_mod, "PBT_FAILURE_DIR": "none"},
    )
    assert replay_mod.returncode != 0, replay_mod.stdout + replay_mod.stderr
    assert "ModuleNotFoundError" not in (replay_mod.stdout + replay_mod.stderr)
    assert "1 failed" in replay_mod.stdout

    # 3. Direct `pytest` binary invocation still prints bare `pytest ...`.
    pytest_bin = shutil.which("pytest")
    if pytest_bin is not None:
        env = {
            **os.environ,
            "PYTHONPATH": str(PBT_SRC),
            "PBT_FAILURE_DIR": "none",
        }
        env.pop("PYTEST_CURRENT_TEST", None)
        res_bin = subprocess.run(
            [pytest_bin, "test_sub.py::test_simple"],
            cwd=str(tests_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        out_bin = res_bin.stdout + res_bin.stderr
        assert "Replay natively:" in out_bin, out_bin
        assert re.search(r"Replay natively:\s+PBT_REPLAY=\S+\s+pytest\s+test_sub\.py::test_simple", out_bin), out_bin


def test_pytest_settings_env_preserves_identity_and_isolation(tmp_path: Path) -> None:
    import json

    # 1. @settings(env=dict(os.environ)) across two files keeps pytest node ID, testFile, and replay command.
    db = tmp_path / "db"
    for item in ("a", "b"):
        (tmp_path / f"test_{item}.py").write_text(
            "import os\n"
            "from tear_pbt import given, gen, settings\n"
            "\n"
            "@settings(env=dict(os.environ))\n"
            "@given(gen.int(0, 100))\n"
            "def test_price(x: int) -> None:\n"
            f"    assert {'x != 42' if item == 'a' else 'x <= 100'}\n",
            encoding="utf-8",
        )

    res_a = _run_pytest_subprocess(
        ["-q", "test_a.py"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(db), "PBT_SEED": "49", "PBT_MAX_RUNS": "1"},
    )
    out_a = res_a.stdout + res_a.stderr
    assert res_a.returncode != 0, out_a
    m_a = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(\S+)",
        out_a,
    )
    assert m_a is not None, f"expected pytest replay command, got:\n{out_a}"
    tok_a, target_a = m_a.group(1), m_a.group(2)
    assert target_a == "test_a.py::test_price", target_a

    # Saved row carries testFile == "test_a.py".
    saved_rows = [
        json.loads(ln)
        for f in db.glob("*.jsonl")
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [(r["testId"], r.get("testFile")) for r in saved_rows] == [("test_price", "test_a.py")]

    # Token for test_a.py is rejected when replayed against test_b.py.
    res_wrong = _run_pytest_subprocess(
        ["-q", "test_b.py"],
        cwd=tmp_path,
        extra_env={"PBT_REPLAY": tok_a, "PBT_FAILURE_DIR": "none"},
    )
    assert res_wrong.returncode != 0
    assert "this token belongs to" in (res_wrong.stdout + res_wrong.stderr)

    # Passing test_b.py on seed 1 must NOT prune test_a.py's saved failure; test_a.py still replays 42!
    res_b = _run_pytest_subprocess(
        ["-q", "test_b.py"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(db), "PBT_SEED": "1", "PBT_MAX_RUNS": "1"},
    )
    assert res_b.returncode == 0, res_b.stdout + res_b.stderr
    assert len(list(db.glob("*.jsonl"))) == 1

    res_a2 = _run_pytest_subprocess(
        ["-q", "test_a.py"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(db), "PBT_SEED": "1", "PBT_MAX_RUNS": "1"},
    )
    assert res_a2.returncode != 0, res_a2.stdout + res_a2.stderr
    assert "    42" in (res_a2.stdout + res_a2.stderr)

    # 2. @settings(env=os.environ) with parametrize keeps parameter IDs distinct!
    modes_db = tmp_path / "modes_db"
    (tmp_path / "test_modes.py").write_text(
        "import os\n"
        "import pytest\n"
        "from tear_pbt import given, gen, settings\n"
        "\n"
        "@pytest.mark.parametrize('mode', ('broken', 'working'))\n"
        "@settings(env=os.environ)\n"
        "@given(gen.int(0, 100))\n"
        "def test_price(mode: str, x: int) -> None:\n"
        "    assert not (mode == 'broken' and x == 42)\n",
        encoding="utf-8",
    )
    r_m1 = _run_pytest_subprocess(
        ["-q", "test_modes.py"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(modes_db), "PBT_SEED": "49", "PBT_MAX_RUNS": "1"},
    )
    assert r_m1.returncode != 0, r_m1.stdout + r_m1.stderr
    assert "1 failed, 1 passed" in r_m1.stdout
    mode_rows = [
        json.loads(ln)
        for f in modes_db.glob("*.jsonl")
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [(r["testId"], r.get("testFile")) for r in mode_rows] == [
        ("test_price[broken]", "test_modes.py")
    ]
    # Seed 1 must still replay broken at 42!
    r_m2 = _run_pytest_subprocess(
        ["-q", "test_modes.py"],
        cwd=tmp_path,
        extra_env={"PBT_FAILURE_DIR": str(modes_db), "PBT_SEED": "1", "PBT_MAX_RUNS": "1"},
    )
    assert r_m2.returncode != 0, r_m2.stdout + r_m2.stderr
    assert "1 failed, 1 passed" in r_m2.stdout

    # 3. Partial override dict @settings(env={"PBT_SEED": "49", "PBT_MAX_RUNS": "1"}) STILL keeps pytest identity!
    partial_db = tmp_path / "partial_db"
    (tmp_path / "test_partial.py").write_text(
        "import pytest\n"
        "from tear_pbt import given, gen, settings\n"
        "\n"
        "@pytest.mark.parametrize('mode', ('broken', 'working'))\n"
        "@settings(env={'PBT_SEED': '49', 'PBT_MAX_RUNS': '1'}, failure_dir="
        + repr(str(partial_db))
        + ")\n"
        "@given(gen.int(0, 100))\n"
        "def test_partial_env(mode: str, x: int) -> None:\n"
        "    assert not (mode == 'broken' and x == 42)\n",
        encoding="utf-8",
    )
    r_p = _run_pytest_subprocess(["-q", "test_partial.py"], cwd=tmp_path)
    out_p = r_p.stdout + r_p.stderr
    assert r_p.returncode != 0, out_p
    assert "1 failed, 1 passed" in r_p.stdout
    assert re.search(
        r"Replay natively:\s+PBT_REPLAY=\S+\s+(?:python3\s+-m\s+)?pytest\s+'?test_partial\.py::test_partial_env\[broken\]'?",
        out_p,
    ), out_p
    partial_rows = [
        json.loads(ln)
        for f in partial_db.glob("*.jsonl")
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [(r["testId"], r.get("testFile")) for r in partial_rows] == [
        ("test_partial_env[broken]", "test_partial.py")
    ]


def test_pytest_inherited_method_from_subdir_and_xdist_module_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tear_pbt.runner import _pytest_runner_prefix

    # 1. Inherited test method defined in helpers.py, collected from specs/test_inherited.py while cwd is specs/.
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "helpers.py").write_text(
        "from tear_pbt import given, gen, settings\n"
        "class Common:\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=49, max_runs=1)\n"
        "    def test_price(self, x: int) -> None:\n"
        "        assert x != 42\n",
        encoding="utf-8",
    )
    (specs / "test_inherited.py").write_text(
        "from helpers import Common\n"
        "class TestLocal(Common):\n"
        "    pass\n",
        encoding="utf-8",
    )
    res_inh = _run_pytest_subprocess(
        ["-q", "test_inherited.py"],
        cwd=specs,
        extra_env={"PBT_FAILURE_DIR": "none"},
    )
    out_inh = res_inh.stdout + res_inh.stderr
    assert res_inh.returncode != 0, out_inh
    m_inh = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        out_inh,
    )
    assert m_inh is not None, out_inh
    tok_inh = m_inh.group(1)
    target_inh = shlex.split(m_inh.group(2).strip())
    assert target_inh == ["test_inherited.py::TestLocal::test_price"], target_inh

    replay_inh = _run_pytest_subprocess(
        target_inh,
        cwd=specs,
        extra_env={"PBT_REPLAY": tok_inh, "PBT_FAILURE_DIR": "none"},
    )
    assert replay_inh.returncode != 0, replay_inh.stdout + replay_inh.stderr
    assert "collected 1 item" in replay_inh.stdout
    assert "1 failed" in replay_inh.stdout

    # 2. xdist worker launched by `python3 -m pytest -n ...` has PYTEST_XDIST_WORKER set,
    #    sys.argv=['-c'], no __main__.__spec__, and cwd on sys.path -> must print `python3 -m pytest`.
    class _FakeMain:
        __spec__ = None

    monkeypatch.setitem(sys.modules, "__main__", _FakeMain())
    monkeypatch.setattr(sys, "argv", ["-c"])
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(sys, "path", [str(specs), str(tmp_path), "/usr/lib/python"])
    assert _pytest_runner_prefix() == "python3 -m pytest"

    monkeypatch.setattr(sys, "path", ["", str(specs)])
    assert _pytest_runner_prefix() == "python3 -m pytest"

    # Without cwd on sys.path in xdist worker (bare `pytest -n ...`), keeps bare `pytest`.
    monkeypatch.setattr(sys, "path", [str(specs), "/usr/lib/python"])
    assert _pytest_runner_prefix() == "pytest"


@pytest.mark.parametrize(
    "env_expr",
    [
        '{"PBT_MAX_RUNS": "1", "PBT_SEED": "49"}',
        "{}",
        "dict(os.environ)",
    ],
)
def test_pytest_settings_env_honors_shell_replay(tmp_path: Path, env_expr: str) -> None:
    import shutil

    trace = tmp_path / "visits.txt"
    # 1. Single-visit shrink replay under @settings(env=...)
    (tmp_path / "test_shrink.py").write_text(
        "import os\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        f"@settings(env={env_expr}, seed=49, max_runs=1, failure_dir='none')\n"
        "@given(gen.int(0, 100))\n"
        "def test_price(x: int) -> None:\n"
        "    with open(os.environ['TRACE_PATH'], 'a', encoding='utf-8') as f:\n"
        "        f.write(f'{x}\\n')\n"
        "    assert x < 1\n",
        encoding="utf-8",
    )
    r1 = _run_pytest_subprocess(
        ["-q", "test_shrink.py"],
        cwd=tmp_path,
        extra_env={"TRACE_PATH": str(trace)},
    )
    out1 = r1.stdout + r1.stderr
    assert r1.returncode != 0, out1
    m1 = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        out1,
    )
    assert m1 is not None, out1
    tok1 = m1.group(1)
    target1 = shlex.split(m1.group(2).strip())

    trace.unlink(missing_ok=True)
    r_rep = _run_pytest_subprocess(
        target1,
        cwd=tmp_path,
        extra_env={"TRACE_PATH": str(trace), "PBT_REPLAY": tok1, "PBT_SEED": "1"},
    )
    assert r_rep.returncode != 0, r_rep.stdout + r_rep.stderr
    assert trace.read_text(encoding="utf-8").splitlines() == ["1"]

    # 2. Saved witness replayed on a clean checkout without .tear-failures
    orig = tmp_path / "orig"
    orig.mkdir()
    witness_env_expr = env_expr.replace(', "PBT_SEED": "49"', "")
    (orig / "test_clean.py").write_text(
        "import os\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        f"@settings(env={witness_env_expr}, "
        "seed=int(os.getenv('INITIAL_SEED', '1')), max_runs=1, failure_dir='.tear-failures')\n"
        "@given(gen.int(0, 100))\n"
        "def test_witness(x: int) -> None:\n"
        "    with open(os.environ['TRACE_PATH'], 'a', encoding='utf-8') as f:\n"
        "        f.write(f'{x}\\n')\n"
        "    assert x != 42\n",
        encoding="utf-8",
    )
    clean = tmp_path / "clean"
    shutil.copytree(orig, clean)

    trace.unlink(missing_ok=True)
    r_save = _run_pytest_subprocess(
        ["-q", "test_clean.py"],
        cwd=orig,
        extra_env={"TRACE_PATH": str(trace), "INITIAL_SEED": "49", "PBT_FAILURE_DIR": ".tear-failures"},
    )
    assert r_save.returncode != 0, r_save.stdout + r_save.stderr

    trace.unlink(missing_ok=True)
    r_db = _run_pytest_subprocess(
        ["-q", "test_clean.py"],
        cwd=orig,
        extra_env={"TRACE_PATH": str(trace), "PBT_FAILURE_DIR": ".tear-failures"},
    )
    out_db = r_db.stdout + r_db.stderr
    assert r_db.returncode != 0, out_db
    m_db = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        out_db,
    )
    assert m_db is not None, out_db
    tok_db = m_db.group(1)
    target_db = shlex.split(m_db.group(2).strip())

    trace.unlink(missing_ok=True)
    r_clean = _run_pytest_subprocess(
        target_db,
        cwd=clean,
        extra_env={"TRACE_PATH": str(trace), "PBT_REPLAY": tok_db, "PBT_FAILURE_DIR": ".tear-failures"},
    )
    assert r_clean.returncode != 0, r_clean.stdout + r_clean.stderr
    assert trace.read_text(encoding="utf-8").splitlines() == ["42"]


def test_imperative_check_env_remains_isolated_from_ambient_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tear_pbt import Atom, PlainTape, encode_token

    monkeypatch.setenv("PBT_REPLAY", "not-a-valid-token")
    seen: list[int] = []
    report = check(
        gen.int(0, 10),
        lambda x: seen.append(x),
        seed=1,
        max_runs=3,
        failure_dir="none",
        env={},
    )
    assert report.status == "passed"
    assert len(seen) == 3

    # Decorated @settings(env={"PBT_REPLAY": ...}) keeps its explicit token over ambient PBT_REPLAY.
    tok = encode_token(1, PlainTape([Atom(7, 11, 0)]))
    dec_seen: list[int] = []

    @given(gen.int(0, 10))
    @settings(env={"PBT_REPLAY": tok}, failure_dir="none")
    def dec_prop(x: int) -> None:
        dec_seen.append(x)

    dec_prop()
    assert dec_seen == [7]


def test_pytest_subtest_pytest_skip_precedence(tmp_path: Path) -> None:
    import unittest

    class _Pytest9LikeResult(unittest.TestResult):
        def addSkip(self, test: unittest.TestCase, reason: str) -> None:
            self.skipped.append((test, reason))
            raise unittest.SkipTest(reason)

        def addError(self, test: unittest.TestCase, err: object) -> None:
            if isinstance(err, tuple) and len(err) >= 2 and isinstance(err[1], pytest.skip.Exception):
                self.skipped.append((test, str(err[1])))
                return
            super().addError(test, err)  # type: ignore[arg-type]

    db_dir = tmp_path / "db"

    class _MixedCases(unittest.TestCase):
        @given(gen.int(0, 100))
        @settings(max_runs=1, seed=49, failure_dir=str(db_dir))
        def test_pytest_skip_then_fail(self, x: int) -> None:
            with self.subTest(kind="optional"):
                pytest.skip("optional backend missing")
            with self.subTest(kind="required"):
                self.assertLess(x, 0)

        @given(gen.int(0, 100))
        @settings(max_runs=1, seed=49, failure_dir=str(db_dir))
        def test_pytest_skip_only(self, x: int) -> None:
            with self.subTest(kind="only"):
                pytest.skip("temporarily off")

    res_fail = _Pytest9LikeResult()
    _MixedCases("test_pytest_skip_then_fail").run(res_fail)
    assert len(res_fail.failures) == 1, (res_fail.failures, res_fail.errors, res_fail.skipped)
    assert len(res_fail.skipped) == 0
    assert "PropertyFailureError" in res_fail.failures[0][1]
    assert "    0" in res_fail.failures[0][1]
    assert len(list(db_dir.glob("*.jsonl"))) == 1

    res_only = _Pytest9LikeResult()
    _MixedCases("test_pytest_skip_only").run(res_only)
    assert len(res_only.failures) == 0
    assert len(res_only.errors) == 0
    assert len(res_only.skipped) == 1


def test_pytest_replay_command_with_chdir_fixture_and_nearer_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from tear_pbt.runner import _pytest_runner_prefix

    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    trace = tmp_path / "visits.txt"

    # 1. Fixture calling monkeypatch.chdir(tmp_path) when running from tests/ under root pytest.ini
    (tests_dir / "test_paths.py").write_text(
        "import os\n"
        "import pytest\n"
        "from tear_pbt import gen, given\n"
        "\n"
        "@pytest.fixture\n"
        "def workspace(tmp_path, monkeypatch):\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    return tmp_path\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "def test_files(workspace, x: int) -> None:\n"
        "    with open(os.environ['TRACE_PATH'], 'a', encoding='utf-8') as f:\n"
        "        f.write(f'{x}\\n')\n"
        "    assert x != 42\n",
        encoding="utf-8",
    )

    launchers: list[tuple[list[str], str]] = [([sys.executable, "-m", "pytest"], "python3 -m pytest")]
    pytest_bin = shutil.which("pytest")
    if pytest_bin is not None:
        launchers.append(([pytest_bin], "pytest"))

    for argv_prefix, expected_prefix in launchers:
        env = {
            **os.environ,
            "PYTHONPATH": str(PBT_SRC),
            "TRACE_PATH": str(trace),
            "PBT_FAILURE_DIR": "none",
            "PBT_SEED": "49",
            "PBT_MAX_RUNS": "1",
        }
        for k in ("PBT_REPLAY", "PYTEST_CURRENT_TEST"):
            env.pop(k, None)
        trace.unlink(missing_ok=True)
        res = subprocess.run(
            [*argv_prefix, "-q", "test_paths.py"],
            cwd=str(tests_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        out = res.stdout + res.stderr
        assert res.returncode != 0, out
        m = re.search(
            rf"Replay natively:\s+PBT_REPLAY=(\S+)\s+{re.escape(expected_prefix)}\s+(.+)",
            out,
        )
        assert m is not None, f"expected {expected_prefix!r} replay in:\n{out}"
        tok = m.group(1)
        target = shlex.split(m.group(2).strip())
        assert target == ["test_paths.py::test_files"], target

        trace.unlink(missing_ok=True)
        rep = subprocess.run(
            [*argv_prefix, "-q", *target],
            cwd=str(tests_dir),
            env={**env, "PBT_REPLAY": tok, "PBT_SEED": "1"},
            capture_output=True,
            text=True,
        )
        assert rep.returncode != 0, rep.stdout + rep.stderr
        assert trace.read_text(encoding="utf-8").splitlines() == ["42"]

    # 2. Nearer same-named file: tests/test_item.py vs service/tests/test_item.py
    service_tests = tmp_path / "service" / "tests"
    service_tests.mkdir(parents=True)
    (tests_dir / "test_item.py").write_text(
        "import os\n"
        "from tear_pbt import gen, given\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "def test_item(x: int) -> None:\n"
        "    with open(os.environ['TRACE_PATH'], 'a', encoding='utf-8') as f:\n"
        "        f.write(f'root:{x}\\n')\n"
        "    assert x != 42\n",
        encoding="utf-8",
    )
    (service_tests / "test_item.py").write_text(
        "import os\n"
        "from tear_pbt import gen, given\n"
        "\n"
        "@given(gen.int(0, 100))\n"
        "def test_item(x: int) -> None:\n"
        "    with open(os.environ['TRACE_PATH'], 'a', encoding='utf-8') as f:\n"
        "        f.write(f'service:{x}\\n')\n"
        "    assert x >= 0\n",
        encoding="utf-8",
    )

    trace.unlink(missing_ok=True)
    res_rel = _run_pytest_subprocess(
        ["-q", "../tests/test_item.py"],
        cwd=tmp_path / "service",
        extra_env={"TRACE_PATH": str(trace), "PBT_FAILURE_DIR": "none", "PBT_SEED": "49", "PBT_MAX_RUNS": "1"},
    )
    out_rel = res_rel.stdout + res_rel.stderr
    assert res_rel.returncode != 0, out_rel
    m_rel = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        out_rel,
    )
    assert m_rel is not None, out_rel
    tok_rel = m_rel.group(1)
    target_rel = shlex.split(m_rel.group(2).strip())

    trace.unlink(missing_ok=True)
    rep_rel = _run_pytest_subprocess(
        ["-q", *target_rel],
        cwd=tmp_path / "service",
        extra_env={"TRACE_PATH": str(trace), "PBT_FAILURE_DIR": "none", "PBT_REPLAY": tok_rel, "PBT_SEED": "1"},
    )
    out_rep_rel = rep_rel.stdout + rep_rel.stderr
    assert rep_rel.returncode != 0, out_rep_rel
    assert "this token belongs to" not in out_rep_rel
    assert trace.read_text(encoding="utf-8").splitlines() == ["root:42"]

    # 3. xdist worker prefix uses invocation base_dir even if fixture chdir'd elsewhere
    class _FakeMain:
        __spec__ = None

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setitem(sys.modules, "__main__", _FakeMain())
    monkeypatch.setattr(sys, "argv", ["-c"])
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(sys, "path", [str(tests_dir), "/usr/lib/python"])
    assert _pytest_runner_prefix(base_dir=str(tests_dir)) == "python3 -m pytest"


def _pytest_supports_subtests() -> bool:
    import importlib.util

    major = int(pytest.__version__.split(".", 1)[0])
    if major >= 9:
        return True
    return importlib.util.find_spec("pytest_subtests") is not None


def test_pytest_subtest_three_outcome_spec_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import unittest

    # Part A: Direct TestCase + pytest-9-like TestResult covering all 8 rows
    # (always executes, including under bare pytest 8 without pytest-subtests).
    class _Pytest9LikeResult(unittest.TestResult):
        def addSkip(self, test: unittest.TestCase, reason: str) -> None:
            self.skipped.append((test, reason))

        def addError(self, test: unittest.TestCase, err: object) -> None:
            if isinstance(err, tuple) and len(err) >= 2 and isinstance(err[1], pytest.skip.Exception):
                self.skipped.append((test, str(err[1])))
                return
            super().addError(test, err)  # type: ignore[arg-type]

    direct_db = tmp_path / "direct_db"
    direct_trace: list[str] = []
    state = {"off": False, "fix": False}

    class _DirectSpecCases(unittest.TestCase):
        @given(gen.int(0, 100))
        @settings(seed=1, max_runs=2, failure_dir=str(direct_db / "r1_in_before"))
        def test_r1_in_before(self, x: int) -> None:
            with self.subTest(kind="req"):
                self.assertLess(x, 0)
            with self.subTest(kind="opt"):
                pytest.skip("opt unavailable")

        @given(gen.int(0, 100))
        @settings(seed=1, max_runs=2, failure_dir=str(direct_db / "r1_out_after"))
        def test_r1_out_after(self, x: int) -> None:
            with self.subTest(kind="opt"):
                pytest.skip("opt unavailable")
            self.assertLess(x, 0)

        @given(gen.int(0, 100))
        @settings(seed=1, max_runs=2, failure_dir=str(direct_db / "r2_direct"))
        def test_r2_direct(self, x: int) -> None:
            direct_trace.append(f"direct:{x}")
            if not state["fix"]:
                self.assertNotEqual(x, 100)
            with self.subTest(backend="optional"):
                self.skipTest("backend unavailable")

        @given(gen.int(0, 100))
        @settings(seed=1, max_runs=2, failure_dir=str(direct_db / "r2_named"))
        def test_r2_named(self, x: int) -> None:
            with self.subTest(backend="required"):
                direct_trace.append(f"named:{x}")
                if not state["fix"]:
                    self.assertNotEqual(x, 100)
            with self.subTest(backend="optional"):
                self.skipTest("backend unavailable")

        @given(gen.int(0, 100))
        @settings(seed=1, max_runs=2, failure_dir=str(direct_db / "r3_cond"))
        def test_r3_cond(self, x: int) -> None:
            with self.subTest(kind="large"):
                if x < 99:
                    self.skipTest("out of scope")
                direct_trace.append(f"cond:{x}")
                if not state["fix"]:
                    self.assertNotEqual(x, 100)

        @given(gen.int(0, 100))
        @settings(max_runs=1, failure_dir=str(direct_db / "r456"))
        def test_r456_backends(self, x: int) -> None:
            for backend in ("local", "remote"):
                with self.subTest(backend=backend):
                    if backend == "remote" and state["off"]:
                        self.skipTest("remote unavailable")
                    direct_trace.append(f"{backend}:{x}")
                    if not state["fix"]:
                        self.assertFalse(backend == "remote" and x == 42)

        @given(gen.int(0, 100))
        @settings(max_runs=2, failure_dir=str(direct_db / "r7"))
        def test_r7_only(self, x: int) -> None:
            with self.subTest(kind="only"):
                if state["off"]:
                    pytest.skip("only skipped")
                self.assertNotEqual(x, 42)

        @given(gen.int(0, 100))
        @settings(max_runs=2, failure_dir=str(direct_db / "r8"))
        def test_r8_no_skips(self, x: int) -> None:
            with self.subTest(kind="all"):
                if not state["fix"]:
                    self.assertNotEqual(x, 42)

    def _run_direct(method: str, env_overrides: dict[str, str] | None = None) -> _Pytest9LikeResult:
        with monkeypatch.context() as mp:
            for k in ("PBT_SEED", "PBT_REPLAY", "PBT_MAX_RUNS", "PBT_FAILURE_DIR", "PYTEST_CURRENT_TEST"):
                mp.delenv(k, raising=False)
            for k, v in (env_overrides or {}).items():
                mp.setenv(k, v)
            res = _Pytest9LikeResult()
            _DirectSpecCases(method).run(res)
            return res

    # Row 1 (direct)
    for m in ("test_r1_in_before", "test_r1_out_after"):
        r = _run_direct(m)
        assert len(r.failures) == 1 and len(r.skipped) == 0, (m, r.failures, r.errors, r.skipped)
        assert "    0" in r.failures[0][1]
        assert len(list((direct_db / m.replace("test_", "")).glob("*.jsonl"))) == 1

    # Row 2 (direct & named)
    direct_trace.clear()
    r = _run_direct("test_r2_direct")
    assert len(r.failures) == 1, (r.failures, r.errors, r.skipped)
    assert "    100" in r.failures[0][1]
    assert "direct:100" in direct_trace

    direct_trace.clear()
    r = _run_direct("test_r2_named")
    assert len(r.failures) == 1, (r.failures, r.errors, r.skipped)
    assert "    100" in r.failures[0][1]

    # Row 3 (conditional)
    direct_trace.clear()
    r = _run_direct("test_r3_cond")
    assert len(r.failures) == 1, (r.failures, r.errors, r.skipped)
    assert "    100" in r.failures[0][1]
    state["fix"] = True
    direct_trace.clear()
    r = _run_direct("test_r3_cond")
    assert len(r.failures) == 0 and len(r.errors) == 0 and len(r.skipped) == 0, (r.failures, r.errors, r.skipped)
    assert "cond:100" in direct_trace
    state["fix"] = False

    # Rows 4, 5, 6 (backends)
    r4_1 = _run_direct("test_r456_backends", {"PBT_SEED": "49"})
    assert len(r4_1.failures) == 1, (r4_1.failures, r4_1.errors)
    m_tok = re.search(r"PBT_REPLAY=(\S+)", r4_1.failures[0][1])
    assert m_tok is not None, r4_1.failures[0][1]
    tok4 = m_tok.group(1)
    assert len(list((direct_db / "r456").glob("*.jsonl"))) == 1

    state["off"] = True
    r4_2 = _run_direct("test_r456_backends", {"PBT_SEED": "1"})
    assert len(r4_2.failures) == 0 and len(r4_2.errors) == 0 and len(r4_2.skipped) == 0, (
        r4_2.failures,
        r4_2.errors,
        r4_2.skipped,
    )
    assert len(list((direct_db / "r456").glob("*.jsonl"))) == 1, "Row 4 deleted saved failure!"

    # Row 5 (explicit replay with skipped group -> UsageError, NOT a pass)
    r5 = _run_direct("test_r456_backends", {"PBT_REPLAY": tok4})
    assert len(r5.errors) == 1 and len(r5.failures) == 0 and len(r5.skipped) == 0, (
        r5.failures,
        r5.errors,
        r5.skipped,
    )
    assert "UsageError" in r5.errors[0][1] and "incomplete" in r5.errors[0][1].lower()

    # Row 4 re-enabled still catches 42
    state["off"] = False
    r4_3 = _run_direct("test_r456_backends", {"PBT_SEED": "1"})
    assert len(r4_3.failures) == 1 and "    42" in r4_3.failures[0][1]

    # Row 6 (fixed with nothing skipped -> prunes saved failure)
    state["fix"] = True
    r6 = _run_direct("test_r456_backends", {"PBT_SEED": "1"})
    assert len(r6.failures) == 0 and len(r6.errors) == 0 and len(r6.skipped) == 0
    assert len(list((direct_db / "r456").glob("*.jsonl"))) == 0, "Row 6 did not prune saved failure!"
    state["fix"] = False

    # Row 7 (all skipped on every input -> reported skipped and saved failure preserved)
    r7_1 = _run_direct("test_r7_only", {"PBT_SEED": "49", "PBT_MAX_RUNS": "1"})
    assert len(r7_1.failures) == 1 and len(list((direct_db / "r7").glob("*.jsonl"))) == 1
    state["off"] = True
    r7_2 = _run_direct("test_r7_only", {"PBT_SEED": "1"})
    assert len(r7_2.failures) == 0 and len(r7_2.errors) == 0 and len(r7_2.skipped) == 1
    assert len(list((direct_db / "r7").glob("*.jsonl"))) == 1, "Row 7 deleted saved failure!"
    state["off"] = False

    # Row 8 (no skips -> fail/save then fixed/prune)
    r8_1 = _run_direct("test_r8_no_skips", {"PBT_SEED": "49", "PBT_MAX_RUNS": "1"})
    assert len(r8_1.failures) == 1 and len(list((direct_db / "r8").glob("*.jsonl"))) == 1
    state["fix"] = True
    r8_2 = _run_direct("test_r8_no_skips", {"PBT_SEED": "1"})
    assert len(r8_2.failures) == 0 and len(r8_2.errors) == 0 and len(r8_2.skipped) == 0
    assert len(list((direct_db / "r8").glob("*.jsonl"))) == 0
    state["fix"] = False

    # Part B: Full pytest subprocesses for all 8 rows when pytest supports subTest isolation
    # (pytest >= 9 natively, or pytest 8 + pytest-subtests).
    if not _pytest_supports_subtests():
        return

    sub_dir = tmp_path / "subproc"
    sub_dir.mkdir()
    (sub_dir / "test_spec_subtests.py").write_text(
        "import os\n"
        "import unittest\n"
        "import pytest\n"
        "from tear_pbt import gen, given, settings\n"
        "\n"
        "def record(label: str, x: int) -> None:\n"
        "    path = os.getenv('TRACE')\n"
        "    if path:\n"
        "        with open(path, 'a', encoding='utf-8') as f:\n"
        "            f.write(f'{label}:{x}\\n')\n"
        "\n"
        "class SpecCases(unittest.TestCase):\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r1_inside_before_skip(self, x: int) -> None:\n"
        "        with self.subTest(kind='req'):\n"
        "            self.assertLess(x, 0)\n"
        "        with self.subTest(kind='opt'):\n"
        "            self.skipTest('opt')\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r1_inside_after_skip(self, x: int) -> None:\n"
        "        with self.subTest(kind='opt'):\n"
        "            pytest.skip('opt')\n"
        "        with self.subTest(kind='req'):\n"
        "            self.assertLess(x, 0)\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r1_outside_before_skip(self, x: int) -> None:\n"
        "        self.assertLess(x, 0)\n"
        "        with self.subTest(kind='opt'):\n"
        "            self.skipTest('opt')\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r1_outside_after_skip(self, x: int) -> None:\n"
        "        with self.subTest(kind='opt'):\n"
        "            self.skipTest('opt')\n"
        "        self.assertLess(x, 0)\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r2_direct(self, x: int) -> None:\n"
        "        record('direct', x)\n"
        "        if not os.getenv('FIX'):\n"
        "            self.assertNotEqual(x, 100)\n"
        "        with self.subTest(backend='optional'):\n"
        "            self.skipTest('backend unavailable')\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r2_named(self, x: int) -> None:\n"
        "        with self.subTest(backend='required'):\n"
        "            record('named', x)\n"
        "            if not os.getenv('FIX'):\n"
        "                self.assertNotEqual(x, 100)\n"
        "        with self.subTest(backend='optional'):\n"
        "            self.skipTest('backend unavailable')\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(seed=1, max_runs=2)\n"
        "    def test_r3_conditional(self, x: int) -> None:\n"
        "        with self.subTest(kind='large'):\n"
        "            if x < 99:\n"
        "                self.skipTest('out of scope')\n"
        "            record('cond', x)\n"
        "            if not os.getenv('FIX'):\n"
        "                self.assertNotEqual(x, 100)\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(max_runs=1)\n"
        "    def test_r456_backends(self, x: int) -> None:\n"
        "        for backend in ('local', 'remote'):\n"
        "            with self.subTest(backend=backend):\n"
        "                if backend == 'remote' and os.getenv('OFF'):\n"
        "                    self.skipTest('remote unavailable')\n"
        "                record(backend, x)\n"
        "                if not os.getenv('FIX'):\n"
        "                    self.assertFalse(backend == 'remote' and x == 42)\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(max_runs=2)\n"
        "    def test_r7_only(self, x: int) -> None:\n"
        "        with self.subTest(kind='only'):\n"
        "            if os.getenv('OFF'):\n"
        "                self.skipTest('temporarily unavailable')\n"
        "            record('only', x)\n"
        "            self.assertNotEqual(x, 42)\n"
        "\n"
        "    @given(gen.int(0, 100))\n"
        "    @settings(max_runs=2)\n"
        "    def test_r8_no_skips(self, x: int) -> None:\n"
        "        with self.subTest(kind='all'):\n"
        "            record('all', x)\n"
        "            if not os.getenv('FIX'):\n"
        "                self.assertNotEqual(x, 42)\n",
        encoding="utf-8",
    )

    def _run_py(method: str, fdir: Path, **extra: str) -> tuple[subprocess.CompletedProcess[str], str, list[str]]:
        fdir.mkdir(parents=True, exist_ok=True)
        trace = fdir / "trace.txt"
        trace.write_text("", encoding="utf-8")
        proc = _run_pytest_subprocess(
            ["-q", f"test_spec_subtests.py::SpecCases::{method}"],
            cwd=sub_dir,
            extra_env={"PBT_FAILURE_DIR": str(fdir), "TRACE": str(trace), **extra},
        )
        return proc, proc.stdout + proc.stderr, trace.read_text(encoding="utf-8").splitlines()

    # Row 1
    for m in (
        "test_r1_inside_before_skip",
        "test_r1_inside_after_skip",
        "test_r1_outside_before_skip",
        "test_r1_outside_after_skip",
    ):
        fdir = sub_dir / f"db_{m}"
        proc, out, _ = _run_py(m, fdir)
        assert proc.returncode != 0, f"{m}:\n{out}"
        assert "1 failed" in out, out
        assert "    0" in out, out
        assert len(list(fdir.glob("*.jsonl"))) == 1, out

    # Row 2
    fdir = sub_dir / "db_r2_direct"
    proc, out, tr = _run_py("test_r2_direct", fdir)
    assert proc.returncode != 0, out
    assert "1 failed" in out and "    100" in out, out
    assert "direct:100" in tr
    assert len(list(fdir.glob("*.jsonl"))) == 1

    fdir = sub_dir / "db_r2_direct_ok"
    proc, out, tr = _run_py("test_r2_direct", fdir, FIX="1")
    assert proc.returncode == 0, out
    assert len(tr) == 2 and "1 skipped" in out

    fdir = sub_dir / "db_r2_named"
    proc, out, _ = _run_py("test_r2_named", fdir)
    assert proc.returncode != 0 and "1 failed" in out and "    100" in out, out
    assert len(list(fdir.glob("*.jsonl"))) == 1

    fdir = sub_dir / "db_r2_named_ok"
    proc, out, tr = _run_py("test_r2_named", fdir, FIX="1")
    assert proc.returncode == 0 and "1 passed" in out and len(tr) == 2, out

    # Row 3
    fdir = sub_dir / "db_r3"
    proc, out, _ = _run_py("test_r3_conditional", fdir)
    assert proc.returncode != 0 and "1 failed" in out and "    100" in out, out
    assert len(list(fdir.glob("*.jsonl"))) == 1

    fdir = sub_dir / "db_r3_ok"
    proc, out, tr = _run_py("test_r3_conditional", fdir, FIX="1")
    assert proc.returncode == 0 and "1 passed" in out and "cond:100" in tr, out

    # Rows 4, 5, 6
    fdir456 = sub_dir / "db_r456"
    p1, out1, _ = _run_py("test_r456_backends", fdir456, PBT_SEED="49")
    assert p1.returncode != 0 and "    42" in out1, out1
    assert len(list(fdir456.glob("*.jsonl"))) == 1
    m_rep = re.search(
        r"Replay natively:\s+PBT_REPLAY=(\S+)\s+(?:python3\s+-m\s+)?pytest\s+(.+)",
        out1,
    )
    assert m_rep is not None, out1
    tok = m_rep.group(1)
    rep_target = shlex.split(m_rep.group(2).strip())

    p2, out2, tr2 = _run_py("test_r456_backends", fdir456, PBT_SEED="1", OFF="1")
    assert p2.returncode == 0 and "1 passed" in out2, out2
    assert "local:42" in tr2
    assert len(list(fdir456.glob("*.jsonl"))) == 1, f"Row 4 deleted saved failure!\n{out2}"

    # Row 5: explicit replay with skipped group must fail as incomplete, not pass
    rep_inc = _run_pytest_subprocess(
        ["-q", *rep_target],
        cwd=sub_dir,
        extra_env={"PBT_REPLAY": tok, "PBT_FAILURE_DIR": str(fdir456), "OFF": "1"},
    )
    out_inc = rep_inc.stdout + rep_inc.stderr
    assert rep_inc.returncode != 0, f"Row 5 explicit replay should not pass:\n{out_inc}"
    assert "UsageError" in out_inc and "incomplete" in out_inc.lower(), out_inc
    assert len(list(fdir456.glob("*.jsonl"))) == 1

    # Row 4 re-enabled still catches 42
    p3, out3, _ = _run_py("test_r456_backends", fdir456, PBT_SEED="1")
    assert p3.returncode != 0 and "    42" in out3, out3

    # Row 6: fixed with nothing skipped prunes saved failure
    p6, out6, _ = _run_py("test_r456_backends", fdir456, PBT_SEED="1", FIX="1")
    assert p6.returncode == 0 and "1 passed" in out6, out6
    assert len(list(fdir456.glob("*.jsonl"))) == 0, f"Row 6 did not prune!\n{out6}"

    # Row 7: all skipped on every input -> 1 skipped, saved failure preserved
    fdir7 = sub_dir / "db_r7"
    p7_1, out7_1, _ = _run_py("test_r7_only", fdir7, PBT_SEED="49", PBT_MAX_RUNS="1")
    assert p7_1.returncode != 0 and len(list(fdir7.glob("*.jsonl"))) == 1, out7_1

    p7_2, out7_2, tr7 = _run_py("test_r7_only", fdir7, PBT_SEED="1", OFF="1")
    assert p7_2.returncode == 0 and "1 skipped" in out7_2 and tr7 == [], out7_2
    assert len(list(fdir7.glob("*.jsonl"))) == 1, f"Row 7 deleted saved failure!\n{out7_2}"

    p7_3, out7_3, _ = _run_py("test_r7_only", fdir7, PBT_SEED="1", PBT_MAX_RUNS="1")
    assert p7_3.returncode != 0 and "    42" in out7_3, out7_3

    # Row 8: no skips at all
    fdir8 = sub_dir / "db_r8"
    p8_1, out8_1, _ = _run_py("test_r8_no_skips", fdir8, PBT_SEED="49", PBT_MAX_RUNS="1")
    assert p8_1.returncode != 0 and "    42" in out8_1 and len(list(fdir8.glob("*.jsonl"))) == 1, out8_1

    p8_2, out8_2, tr8 = _run_py("test_r8_no_skips", fdir8, PBT_SEED="1", FIX="1")
    assert p8_2.returncode == 0 and "1 passed" in out8_2 and len(tr8) == 3, out8_2
    assert len(list(fdir8.glob("*.jsonl"))) == 0


def test_pytest_returning_group_keeps_confirmed_failure_in_both_orders(tmp_path: Path) -> None:
    """When a skipped subTest returns and confirms a failure, an unchecked simpler sibling must not replace it."""
    if not _pytest_supports_subtests():
        pytest.skip("requires pytest 9+ or pytest-subtests plugin")

    import json
    from tear_pbt._core import token_decode

    (tmp_path / "test_returning.py").write_text(
        "import os, unittest\n"
        "from tear_pbt import gen, given\n"
        "\n"
        "class TestReturning(unittest.TestCase):\n"
        "    @given(gen.int(0, 100))\n"
        "    def test_price(self, quantity: int) -> None:\n"
        "        local_bug = int(os.environ['LOCAL_BUG'])\n"
        "        remote_bug = int(os.environ['REMOTE_BUG'])\n"
        "        for shop, bug in (('local', local_bug), ('remote', remote_bug)):\n"
        "            with self.subTest(shop=shop):\n"
        "                if shop == 'remote' and os.environ.get('OFF') == '1':\n"
        "                    self.skipTest('remote offline')\n"
        "                if os.environ.get(f'FIX_{shop.upper()}') != '1':\n"
        "                    self.assertNotEqual(quantity, bug)\n",
        encoding="utf-8",
    )

    def _saved_values(fdir: Path) -> list[int]:
        vals: list[int] = []
        for path in sorted(fdir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                vals.append(token_decode(row["token"]).tape.atoms[0].value)
        return sorted(vals)

    for remote, local, s1, s2 in ((42, 98, "49", "1"), (98, 42, "1", "49")):
        fdir = tmp_path / f"db_{remote}_{local}"
        base = {
            "PBT_FAILURE_DIR": str(fdir),
            "PBT_MAX_RUNS": "1",
            "REMOTE_BUG": str(remote),
            "LOCAL_BUG": str(local),
        }

        r1 = _run_pytest_subprocess(
            ["-q", "test_returning.py::TestReturning::test_price"],
            cwd=tmp_path,
            extra_env={**base, "PBT_SEED": s1},
        )
        assert r1.returncode != 0, r1.stdout + r1.stderr
        assert _saved_values(fdir) == [remote]

        r2 = _run_pytest_subprocess(
            ["-q", "test_returning.py::TestReturning::test_price"],
            cwd=tmp_path,
            extra_env={**base, "PBT_SEED": s2, "OFF": "1"},
        )
        assert r2.returncode != 0, r2.stdout + r2.stderr
        assert _saved_values(fdir) == sorted([remote, local])

        r3 = _run_pytest_subprocess(
            ["-q", "test_returning.py::TestReturning::test_price"],
            cwd=tmp_path,
            extra_env={**base, "PBT_SEED": s2, "FIX_LOCAL": "1"},
        )
        assert r3.returncode != 0, r3.stdout + r3.stderr
        assert _saved_values(fdir) == [remote], (
            f"order ({remote}, {local}): confirmed {remote} was replaced by {_saved_values(fdir)}"
        )

        r4 = _run_pytest_subprocess(
            ["-q", "test_returning.py::TestReturning::test_price"],
            cwd=tmp_path,
            extra_env={**base, "PBT_SEED": s2, "FIX_LOCAL": "1"},
        )
        assert r4.returncode != 0, (
            f"order ({remote}, {local}): unchanged rerun passed instead of failing at {remote}:\n"
            f"{r4.stdout + r4.stderr}"
        )
        assert _saved_values(fdir) == [remote]

        r5 = _run_pytest_subprocess(
            ["-q", "test_returning.py::TestReturning::test_price"],
            cwd=tmp_path,
            extra_env={**base, "PBT_SEED": s2, "FIX_LOCAL": "1", "FIX_REMOTE": "1"},
        )
        assert r5.returncode == 0, r5.stdout + r5.stderr
        assert _saved_values(fdir) == []

