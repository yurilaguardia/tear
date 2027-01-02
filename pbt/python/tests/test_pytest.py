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
