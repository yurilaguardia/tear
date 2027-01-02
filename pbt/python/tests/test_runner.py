from __future__ import annotations

import functools
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import pytest

from tear_pbt import (
    Atom,
    DEFAULT_MAX_VALUE_CHARS,
    FailureDbEntry,
    FailureFile,
    FailureOrigin,
    Gen,
    HealthCheckError,
    PlainTape,
    Property,
    PropertyError,
    PropertyFailureError,
    RunReport,
    Span,
    SpanKind,
    TokenDecodeError,
    UsageError,
    assume,
    check,
    collect,
    decode_token,
    encode_token,
    fail,
    format_env_command,
    format_failure_report,
    format_value,
    gen,
    get_profile_config,
    given,
    parse_max_runs_env,
    parse_max_value_chars,
    parse_seed_string,
    property as prop,
    regenerate,
    register_profile,
    resolve_failure_dir,
    resolve_run_config,
    sanitize_test_id,
    settings,
    target,
    truncate_value_text,
)
from tear_pbt.report import FailureReportDetails, format_failure_report_for_platform
from tear_pbt.runner import reset_replay_claims
from tear_pbt.settings import PropertyOptions

ENV_NONE = {"PBT_FAILURE_DIR": "none"}
REPO_ROOT = Path(__file__).resolve().parents[3]


def _caught(fn):
    try:
        fn()
    except BaseException as exc:
        return exc
    raise AssertionError("expected call to raise")


def _busy_wait_ms(ms: float) -> None:
    until = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < until:
        pass


class TestSettings:
    def test_parse_seed_string(self):
        assert parse_seed_string("0") == 0
        assert parse_seed_string(" 42 ") == 42
        assert parse_seed_string("0x2a") == 42
        assert parse_seed_string("0XFF") == 255
        assert parse_seed_string(str((1 << 64) - 1)) == (1 << 64) - 1

        for bad in ("", "  ", "+42", "-1", "1_000", "abc", str(1 << 64), "0x" + "f" * 17):
            with pytest.raises(ValueError, match="PBT_SEED"):
                parse_seed_string(bad)

    def test_parse_max_runs_env(self):
        assert parse_max_runs_env(None) is None
        assert parse_max_runs_env("   ") is None
        assert parse_max_runs_env(" 250 ") == 250
        for bad in ("0", "-5", "1.5", "1e2", "abc", str(1 << 32)):
            with pytest.raises(ValueError, match="PBT_MAX_RUNS"):
                parse_max_runs_env(bad)

    def test_parse_max_value_chars(self):
        assert parse_max_value_chars(None) is None
        assert parse_max_value_chars("  ") is None
        assert parse_max_value_chars("0") == 0
        assert parse_max_value_chars(" 500 ") == 500
        for bad in ("-1", "1e3", "abc", "1.5"):
            with pytest.raises(ValueError, match="PBT_MAX_VALUE_CHARS"):
                parse_max_value_chars(bad)

    def test_profiles_and_precedence(self):
        pr = get_profile_config("pr")
        assert pr.max_runs == 100
        assert pr.target_steps == 50
        assert pr.max_shrink_trials == 1000
        assert pr.max_shrink_stalls == 200
        assert pr.slow_case_ms == 2000
        assert pr.total_generation_timeout_ms == 30000

        nightly = get_profile_config("nightly")
        assert nightly.max_runs == 1000
        assert nightly.total_generation_timeout_ms is None

        custom = register_profile("py-test-custom", max_runs=37, slow_case_ms=None)
        assert get_profile_config("py-test-custom") == custom

        with pytest.raises(ValueError, match="Unknown PBT profile"):
            get_profile_config("definitely-not-a-profile")

        # Precedence: PBT_MAX_RUNS > PBT_PROFILE > code max_runs > profile default
        cfg_env_max = resolve_run_config(
            PropertyOptions(
                max_runs=10,
                profile="pr",
                env={"PBT_PROFILE": "nightly", "PBT_MAX_RUNS": "17"},
            )
        )
        assert cfg_env_max.max_runs == 17
        assert cfg_env_max.profile_name == "nightly"

        cfg_env_prof = resolve_run_config(
            PropertyOptions(max_runs=10, env={"PBT_PROFILE": "nightly"})
        )
        assert cfg_env_prof.max_runs == 1000

        cfg_code = resolve_run_config(PropertyOptions(max_runs=12, env={}))
        assert cfg_code.max_runs == 12

        # PBT_STATS trimming & case-insensitivity
        assert resolve_run_config(PropertyOptions(env={"PBT_STATS": " 1 "})).show_stats is True
        assert resolve_run_config(PropertyOptions(env={"PBT_STATS": " TRUE "})).show_stats is True
        assert resolve_run_config(PropertyOptions(env={"PBT_STATS": "0"})).show_stats is False

    def test_replay_profile_rules(self):
        with pytest.raises(ValueError, match="requires PBT_REPLAY"):
            resolve_run_config(PropertyOptions(profile="replay", env={}))

        # Under PBT_REPLAY, invalid PBT_SEED, PBT_MAX_RUNS, and PBT_PROFILE are ignored
        cfg = resolve_run_config(
            PropertyOptions(
                env={
                    "PBT_REPLAY": "tpbt2_dummy",
                    "PBT_SEED": "not-a-seed",
                    "PBT_MAX_RUNS": "0",
                    "PBT_PROFILE": "does-not-exist",
                }
            )
        )
        assert cfg.profile_name == "replay"
        assert cfg.max_runs == 1
        assert cfg.target_steps == 0
        assert cfg.max_shrink_trials == 0
        assert cfg.seed == 0

    def test_numeric_and_health_check_validation(self):
        p = prop(gen.int(0, 9), lambda _x: None)
        with pytest.raises(ValueError, match="max_runs"):
            p.check(seed=1, max_runs=-1, env=ENV_NONE)
        with pytest.raises(ValueError, match="max_shrink_trials"):
            p.check(seed=1, max_shrink_trials=1 << 32, env=ENV_NONE)
        with pytest.raises(ValueError, match="slow_case_ms"):
            p.check(seed=1, slow_case_ms=-5, env=ENV_NONE)
        with pytest.raises(ValueError, match="max_value_chars"):
            p.check(seed=1, max_value_chars=-1, env=ENV_NONE)
        with pytest.raises(ValueError, match="Unknown health check"):
            p.check(seed=1, suppress_health_checks=("NotACheck",), env=ENV_NONE)
        for code in ("FlakyFailure", "UnexpectedPass", "InsufficientCoverage"):
            with pytest.raises(ValueError, match=f"HealthCheck '{code}' cannot be suppressed"):
                p.check(seed=1, suppress_health_checks=(code,), env=ENV_NONE)


class TestFailureDb:
    def test_resolve_failure_dir(self, tmp_path: Path):
        assert resolve_failure_dir("none", "") is None
        assert resolve_failure_dir(str(tmp_path), " NONE ") is None
        assert resolve_failure_dir(str(tmp_path), "   ") == tmp_path.resolve()
        assert resolve_failure_dir("none", str(tmp_path)) == tmp_path.resolve()

    def test_sanitize_and_unicode_utf8_order(self, tmp_path: Path):
        assert sanitize_test_id("simple-name") == "simple-name.jsonl"
        non_ascii_stem = sanitize_test_id("🎉")
        assert non_ascii_stem.startswith("test-") and non_ascii_stem.endswith(".jsonl")

        file = FailureFile("unicode-order", tmp_path)
        origin = FailureOrigin("default", "assertion", "assertionFailed")
        tok = encode_token(1, PlainTape([Atom(1, 10, 0)]))
        entries = [
            FailureDbEntry("\U00010000", origin, tok, False, ""),
            FailureDbEntry("\ue000", origin, tok, False, ""),
            FailureDbEntry("\u00e9", origin, tok, False, ""),
            FailureDbEntry("e\u0301", origin, tok, False, ""),
        ]
        assert file.save(entries) == str(file.path)
        loaded = file.load()
        assert loaded is not None
        assert [e.test_id for e in loaded] == ["e\u0301", "\u00e9", "\ue000", "\U00010000"]

    def test_resilient_load_and_unwritable_dir(self, tmp_path: Path, capsys):
        file = FailureFile("resilient", tmp_path)
        origin = FailureOrigin("default", "assertion", "assertionFailed")
        tok = encode_token(1, PlainTape([Atom(5, 100, 0)]))
        valid = FailureDbEntry("resilient", origin, tok, False, "2026-01-01T00:00:00Z")
        file.path.write_text(
            "\n".join(
                [
                    "<<<<<<< HEAD",
                    json.dumps(
                        {
                            "v": 1,
                            "testId": "resilient",
                            "origin": {
                                "property": "default",
                                "operator": "assertion",
                                "verdict": "assertionFailed",
                            },
                            "token": tok,
                            "flaky": False,
                            "recordedAt": "2026-01-01T00:00:00Z",
                        }
                    ),
                    '{"v":1,"testId":"trunc',
                    "null",
                    ">>>>>>> other",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert file.load() == [valid]
        assert file.save([]) == str(file.path)
        assert not file.path.exists()

        # Unwritable directory warns but does not swallow the property failure
        blocked = tmp_path / "blocked"
        blocked.write_text("", encoding="utf-8")
        err = _caught(
            lambda: check(
                gen.int(0, 100),
                lambda x: (_ for _ in ()).throw(AssertionError("too big")) if x >= 10 else None,
                test_id="resilient",
                seed=3,
                failure_dir=str(blocked / "failures"),
                env={},
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert err.minimal_args == (10,)
        assert "could not save failures" in capsys.readouterr().err

    def test_persistence_save_replay_and_prune_lifecycle(self, tmp_path: Path):
        bug_active = True

        def body(x: int) -> None:
            if bug_active:
                assert x < 42, "planted threshold bug"

        # 1. Failing run saves to .tear-failures/
        err = _caught(
            lambda: check(
                gen.int(0, 1000),
                body,
                test_id="lifecycle-test",
                seed=7,
                max_runs=100,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert err.minimal_args == (42,)
        saved_file = tmp_path / sanitize_test_id("lifecycle-test")
        assert saved_file.exists()
        assert err.details.saved_path == str(saved_file)
        assert f"Saved to: {saved_file}" in str(err)

        # 2. Next run with a different seed hits the saved failure immediately in Phase 2 (runs == 0)
        err2 = _caught(
            lambda: check(
                gen.int(0, 1000),
                body,
                test_id="lifecycle-test",
                seed=99999,
                max_runs=5,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err2, PropertyFailureError)
        assert err2.report is not None
        assert err2.report.runs == 0
        assert err2.minimal_args == (42,)

        # 3. Fixing the bug prunes the saved entry and deletes the empty .jsonl file
        bug_active = False
        report = check(
            gen.int(0, 1000),
            body,
            test_id="lifecycle-test",
            seed=99999,
            max_runs=20,
            failure_dir=str(tmp_path),
            env={},
        )
        assert report.status == "passed"
        assert report.runs == 20
        assert not saved_file.exists()

    def test_scoped_failures_isolated_by_file_and_preserve_foreign_rows(self, tmp_path: Path):
        # Same test_id in two different files must not replay or delete each other's failures.
        def prop_a(x: int) -> None:
            assert x != 42, "a bug"

        def prop_b(x: int) -> None:
            assert x != 999, "b passes"

        err_a = _caught(
            lambda: check(
                gen.int(0, 100),
                prop_a,
                test_id="test_roundtrip",
                test_file="test_a.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err_a, PropertyFailureError)
        assert err_a.minimal_args == (42,)

        # File B with the same test_id passes on seed 1 (draws 98) and must NOT see 42 or delete A's row.
        seen_b: list[int] = []

        def prop_b_record(x: int) -> None:
            seen_b.append(x)
            prop_b(x)

        rep_b = check(
            gen.int(0, 100),
            prop_b_record,
            test_id="test_roundtrip",
            test_file="test_b.py",
            seed=1,
            max_runs=1,
            failure_dir=str(tmp_path),
            env={},
        )
        assert rep_b.status == "passed"
        assert 42 not in seen_b

        # File A with seed 1 must still fail immediately in Phase 2 on its saved 42!
        err_a2 = _caught(
            lambda: check(
                gen.int(0, 100),
                prop_a,
                test_id="test_roundtrip",
                test_file="test_a.py",
                seed=1,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err_a2, PropertyFailureError)
        assert err_a2.minimal_args == (42,)
        assert err_a2.report is not None and err_a2.report.runs == 0

        # Legacy row without testFile whose token carries identity.file='legacy_a.py'
        # must not be replayed or removed by legacy_b.py.
        err_leg = _caught(
            lambda: check(
                gen.int(0, 100),
                prop_a,
                test_id="legacy_case",
                test_file="legacy_a.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err_leg, PropertyFailureError)
        legacy_path = tmp_path / sanitize_test_id("legacy_case")
        legacy_row = json.loads(legacy_path.read_text(encoding="utf-8").strip())
        legacy_row.pop("testFile", None)
        legacy_line = json.dumps(legacy_row, separators=(",", ":"))
        legacy_path.write_text(legacy_line + "\n", encoding="utf-8")

        rep_leg_b = check(
            gen.int(0, 100),
            prop_b,
            test_id="legacy_case",
            test_file="legacy_b.py",
            seed=1,
            max_runs=1,
            failure_dir=str(tmp_path),
            env={},
        )
        assert rep_leg_b.status == "passed"
        assert legacy_path.read_text(encoding="utf-8").strip() == legacy_line

        # Foreign row sharing the sanitized filename keeps its testFile/describePath/extra fields verbatim.
        shared_path = tmp_path / sanitize_test_id("parse_date")
        foreign_line = (
            '{"v":1,"testId":"parse::date","origin":{"property":"default","operator":"assertion",'
            '"verdict":"assertionFailed"},"token":"'
            + str(err_a.token)
            + '","flaky":false,"recordedAt":"2026-01-01T00:00:00Z",'
            '"testFile":"a.ts","describePath":"suite","extraField":123}'
        )
        shared_path.write_text(foreign_line + "\n", encoding="utf-8")

        err_py = _caught(
            lambda: check(
                gen.int(0, 100),
                prop_a,
                test_id="parse_date",
                test_file="b.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err_py, PropertyFailureError)
        raw_lines = shared_path.read_text(encoding="utf-8").splitlines()
        assert foreign_line in raw_lines
        py_rows = [json.loads(ln) for ln in raw_lines if json.loads(ln)["testId"] == "parse_date"]
        assert len(py_rows) == 1
        assert py_rows[0]["testFile"] == "b.py"

    def test_concurrent_workers_preserve_all_saved_failures(self, tmp_path: Path):
        n_workers = 6
        per_worker = 5
        total = n_workers * per_worker
        worker_code = (
            "import sys\n"
            "from tear_pbt import check, gen, PropertyFailureError\n"
            "fdir, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])\n"
            "for i in range(start, start + count):\n"
            "    tid = 'test_parse[' + ('+' * i) + ']'\n"
            "    try:\n"
            "        check(gen.int(0, 100), lambda x: (_ for _ in ()).throw(AssertionError('42')) if x == 42 else None, "
            "test_id=tid, test_file='test_parallel.py', seed=49, max_runs=1, failure_dir=fdir, env={})\n"
            "    except PropertyFailureError:\n"
            "        pass\n"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "pbt" / "python" / "src")}
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, str(tmp_path), str(w * per_worker + 1), str(per_worker)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for w in range(n_workers)
        ]
        for p in procs:
            out, err = p.communicate(timeout=30)
            assert p.returncode == 0, out + err

        saved_file = tmp_path / sanitize_test_id("test_parse[+]")
        assert saved_file.exists()
        rows = [json.loads(ln) for ln in saved_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == total, f"expected {total} distinct saved failures, got {len(rows)}"
        assert len({r["testId"] for r in rows}) == total

    def test_jsonl_preserves_u2028_and_skips_invalid_utf8_row(self, tmp_path: Path):
        def never_42(x: int) -> None:
            if x == 42:
                fail("bug", property="a\u2028b")

        err1 = _caught(
            lambda: check(
                gen.int(0, 100),
                never_42,
                test_id="u2028_test",
                test_file="store.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err1, PropertyFailureError)
        assert err1.minimal_args == (42,)

        # Seed 1 draws 98; Phase 2 must reload the U+2028 row and fail on 42 (runs == 0).
        err2 = _caught(
            lambda: check(
                gen.int(0, 100),
                never_42,
                test_id="u2028_test",
                test_file="store.py",
                seed=1,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err2, PropertyFailureError)
        assert err2.minimal_args == (42,)
        assert err2.report is not None and err2.report.runs == 0

        # Appending an invalid UTF-8 line must not block reading the valid row.
        saved_file = tmp_path / sanitize_test_id("u2028_test")
        with saved_file.open("ab") as fh:
            fh.write(b"\xc3\n")

        err3 = _caught(
            lambda: check(
                gen.int(0, 100),
                never_42,
                test_id="u2028_test",
                test_file="store.py",
                seed=1,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err3, PropertyFailureError)
        assert err3.minimal_args == (42,)
        assert err3.report is not None and err3.report.runs == 0

    def test_failure_db_lock_protocol_matches_typescript_and_recovers_stale_lock(
        self, tmp_path: Path, capsys
    ):
        import hashlib
        import re
        import socket
        import threading

        # 1. Holding a lock creates an atomic `.lock` directory with `<host[:16]>-<pid>-<16hex>` marker.
        ff = FailureFile("lock_proto", tmp_path)
        assert ff.path is not None
        lock_dir = Path(f"{ff.path}.lock")
        observed: dict[str, object] = {}

        def _inspect(rows):
            observed["is_dir"] = lock_dir.is_dir()
            observed["names"] = os.listdir(lock_dir) if lock_dir.is_dir() else []
            return rows

        ff.update(_inspect)
        assert observed["is_dir"] is True, f"expected lock directory at {lock_dir}, got {observed}"
        host_prefix = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]
        names = observed["names"]
        assert isinstance(names, list) and len(names) == 1
        assert re.match(rf"^{host_prefix}-{os.getpid()}-[0-9a-f]{{16}}$", names[0]), names
        assert not lock_dir.exists()

        # 2. Stale lock directory left by a crashed TypeScript/Python process on this host is reaped.
        #    Spawn and join a short-lived child to guarantee a dead PID on this host.
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait(timeout=10)
        dead_pid = dead.pid
        stale_lock = Path(f"{tmp_path / sanitize_test_id('stale_owner')}.lock")
        stale_lock.mkdir()
        (stale_lock / f"{host_prefix}-{dead_pid}-0123456789abcdef").write_text("", encoding="utf-8")

        err = _caught(
            lambda: check(
                gen.int(0, 100),
                lambda x: (_ for _ in ()).throw(AssertionError("42")) if x == 42 else None,
                test_id="stale_owner",
                test_file="stale.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert err.details.saved_path is not None
        assert "could not save failures" not in capsys.readouterr().err
        assert not stale_lock.exists()
        assert (tmp_path / sanitize_test_id("stale_owner")).is_file()

        # 3. Live owner lock directory causes Python to wait until released, then save cleanly.
        live_lock = Path(f"{tmp_path / sanitize_test_id('live_owner')}.lock")
        live_lock.mkdir()
        live_marker = live_lock / f"{host_prefix}-{os.getpid()}-fedcba9876543210"
        live_marker.write_text("", encoding="utf-8")

        def _release_soon() -> None:
            time.sleep(0.12)
            live_marker.unlink(missing_ok=True)
            try:
                live_lock.rmdir()
            except OSError:
                pass

        releaser = threading.Thread(target=_release_soon)
        releaser.start()
        t0 = time.monotonic()
        err_live = _caught(
            lambda: check(
                gen.int(0, 100),
                lambda x: (_ for _ in ()).throw(AssertionError("42")) if x == 42 else None,
                test_id="live_owner",
                test_file="live.py",
                seed=49,
                max_runs=1,
                failure_dir=str(tmp_path),
                env={},
            )
        )
        elapsed = time.monotonic() - t0
        releaser.join(timeout=5)
        assert isinstance(err_live, PropertyFailureError)
        assert err_live.details.saved_path is not None
        assert elapsed >= 0.08
        assert "could not save failures" not in capsys.readouterr().err

        # 4. Real cross-language crash recovery with TypeScript when bun is available.
        if shutil.which("bun") is not None:
            cross_dir = tmp_path / "cross_lang_lock"
            cross_dir.mkdir()
            ts_crash = (
                'import { FailureFile } from "./pbt/typescript/src/engine/failure-db.ts";\n'
                'new FailureFile("parse::date", process.env.PBT_FAILURE_DIR!).update(() => { process.exit(12); });\n'
            )
            env_cross = {**os.environ, "PBT_FAILURE_DIR": str(cross_dir), "PYTHONPATH": str(REPO_ROOT / "pbt" / "python" / "src")}
            p_ts = subprocess.run(["bun", "-e", ts_crash], cwd=str(REPO_ROOT), env=env_cross, capture_output=True, text=True)
            assert p_ts.returncode == 12
            # Python must reap the crashed TS lock and save its own row!
            err_after_ts = _caught(
                lambda: check(
                    gen.int(0, 100),
                    lambda x: (_ for _ in ()).throw(AssertionError("42")) if x == 42 else None,
                    test_id="parse_date",
                    test_file="b.py",
                    seed=49,
                    max_runs=1,
                    failure_dir=str(cross_dir),
                    env={},
                )
            )
            assert isinstance(err_after_ts, PropertyFailureError)
            assert err_after_ts.details.saved_path is not None
            assert "could not save failures" not in capsys.readouterr().err

            # Now Python crashes mid-update; TypeScript must reap Python's lock and save!
            py_crash = (
                "import os\n"
                "from tear_pbt.failure_db import FailureFile\n"
                "FailureFile('parse_date', os.environ['PBT_FAILURE_DIR']).update(lambda _rows: os._exit(11))\n"
            )
            p_py = subprocess.run([sys.executable, "-c", py_crash], cwd=str(REPO_ROOT), env=env_cross, capture_output=True, text=True)
            assert p_py.returncode == 11
            ts_save = (
                'import { gen, property } from "./pbt/typescript/src/index.ts";\n'
                'try {\n'
                '  property(gen.int({ min: 0, max: 100 }), (x) => { if (x === 42) throw new Error("bug"); })\n'
                '    .check({ testId: "parse::date", testFile: "a.ts", seed: 49n, maxRuns: 1 });\n'
                '} catch (e) {}\n'
            )
            p_ts2 = subprocess.run(["bun", "-e", ts_save], cwd=str(REPO_ROOT), env=env_cross, capture_output=True, text=True)
            assert p_ts2.returncode == 0, p_ts2.stdout + p_ts2.stderr
            assert "could not save failures" not in p_ts2.stderr
            saved_rows = [
                json.loads(ln)
                for ln in (cross_dir / sanitize_test_id("parse_date")).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert {r["testId"] for r in saved_rows} == {"parse_date", "parse::date"}


class TestReports:
    def test_format_value_full_depth_and_cycles(self):
        deep = {"a": [{"b": [{"c": [{"d": [["leaf"]]}]}]}]}
        formatted = format_value(deep)
        assert formatted == "{'a': [{'b': [{'c': [{'d': [['leaf']]}]}]}]}"
        assert "[Object]" not in formatted

        cyclic: dict[str, object] = {"name": "n"}
        cyclic["self"] = cyclic
        assert format_value(cyclic) == "{'name': 'n', 'self': [Circular]}"

        shared = {"x": 1}
        assert format_value([shared, shared]) == "[{'x': 1}, {'x': 1}]"
        assert format_value(-0.0) == "-0.0"
        assert format_value(float("nan")) == "nan"
        assert format_value(float("inf")) == "inf"
        assert format_value(float("-inf")) == "-inf"

    def test_truncate_value_text_and_max_value_chars_env(self):
        assert truncate_value_text("abcdef", 4) == "abcd… (2 more characters)"
        assert truncate_value_text("abcde", 4) == "abcd… (1 more character)"
        assert truncate_value_text("abcd", 4) == "abcd"
        assert truncate_value_text("abcdef", 0) == "abcdef"
        assert truncate_value_text("😀😀😀", 2) == "😀😀… (1 more character)"
        assert DEFAULT_MAX_VALUE_CHARS == 10_000

        long_str = "a" * 30
        err = _caught(
            lambda: check(
                gen.constant(long_str),
                lambda _s: (_ for _ in ()).throw(AssertionError("boom")),
                seed=1,
                max_runs=1,
                failure_dir="none",
                env={"PBT_MAX_VALUE_CHARS": "5"},
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert "'aaaa… (27 more characters)" in str(err)

    def test_platform_replay_commands_and_no_vm_line(self):
        details = FailureReportDetails(
            test_name="test_it",
            property_id="default",
            property_title="test_it",
            verdict_label="AssertionFailed",
            seed=42,
            token="tpbt2_abc-123",
            test_command="pytest tests/test_demo.py::test_it",
        )
        posix = format_failure_report_for_platform(details, "linux")
        win = format_failure_report_for_platform(details, "win32")
        assert "  Replay natively:  PBT_REPLAY=tpbt2_abc-123 pytest tests/test_demo.py::test_it" in posix
        assert "  Replay natively:  $env:PBT_REPLAY='tpbt2_abc-123'; pytest tests/test_demo.py::test_it" in win
        assert "Replay in VM" not in posix

        no_tok = FailureReportDetails(
            test_name="test_it",
            property_id="default",
            property_title="test_it",
            verdict_label="FilterTooMuch",
            seed=42,
            token=None,
            test_command="pytest tests/test_demo.py::test_it",
        )
        assert "  Replay seed:      PBT_SEED=42 pytest tests/test_demo.py::test_it" in format_failure_report_for_platform(
            no_tok, "linux"
        )
        assert format_env_command("PBT_SEED", "42", "pytest", "win32") == "$env:PBT_SEED='42'; pytest"


class TestRunnerBehavior:
    def test_planted_bug_shrinks_and_fixed_passes(self):
        def buggy(x: int) -> None:
            assert x < 42, "threshold exceeded"

        err = _caught(
            lambda: check(gen.int(0, 1000), buggy, seed=7, max_runs=100, env=ENV_NONE)
        )
        assert isinstance(err, PropertyFailureError)
        assert isinstance(err, PropertyError)
        assert isinstance(err, AssertionError)
        assert err.minimal_args == (42,)
        assert err.token is not None and err.token.startswith("tpbt2_")
        assert err.report is not None
        assert err.report.status == "failed"
        assert err.report.failure is not None
        assert err.report.failure.verdict == "AssertionFailed"
        assert err.report.failure.counterexample == "42"
        assert err.report.failure.token == err.token
        assert regenerate(gen.int(0, 1000), err.token) == 42

        report = check(gen.int(0, 1000), lambda x: None, seed=7, max_runs=50, env=ENV_NONE)
        assert isinstance(report, RunReport)
        assert report.status == "passed"
        assert report.runs == 50
        assert report.failure is None

    def test_examples_and_xfail_example(self):
        def body(x: int) -> None:
            assert x != 777, "bad example"

        err = _caught(
            lambda: Property([gen.int(0, 10)], body)
            .example(777)
            .check(seed=1, max_runs=10, env=ENV_NONE)
        )
        assert isinstance(err, PropertyFailureError)
        assert "Explicit example #1 failed" in str(err)
        assert err.minimal_args == (777,)

        # xfail_example that fails passes Phase 1
        ok = (
            Property([gen.int(0, 10)], body)
            .xfail_example(777)
            .check(seed=1, max_runs=10, env=ENV_NONE)
        )
        assert ok.status == "passed"

        # xfail_example that unexpectedly passes raises HealthCheckError("UnexpectedPass")
        err_up = _caught(
            lambda: Property([gen.int(0, 10)], body)
            .xfail_example(5)
            .check(seed=1, max_runs=10, env=ENV_NONE)
        )
        assert isinstance(err_up, HealthCheckError)
        assert err_up.code == "UnexpectedPass"
        assert "Explicit xfail_example #1 passed unexpectedly" in str(err_up)

    def test_assume_collect_target_and_cover(self):
        def body(x: int) -> None:
            assume(x != 5)
            collect("even" if x % 2 == 0 else "odd")
            target(x, "value")
            assert x >= 0

        report = (
            Property([gen.int(0, 10)], body)
            .cover("even", 20)
            .cover("odd", 20)
            .check(seed=1, max_runs=100, env=ENV_NONE)
        )
        assert report.status == "passed"
        assert report.rejected > 0
        assert any(t.label == "value" and t.score == 10.0 for t in report.targets)
        assert {c.label: c.status for c in report.coverage} == {"even": "met", "odd": "met"}
        assert report.never_hit == ()

        # Planted coverage shortfall fails with InsufficientCoverage
        err_short = _caught(
            lambda: Property([gen.int(0, 99)], lambda x: collect("rare" if x == 0 else "common"))
            .cover("rare", 50)
            .check(seed=1, max_runs=50, env=ENV_NONE)
        )
        assert isinstance(err_short, HealthCheckError)
        assert err_short.code == "InsufficientCoverage"
        assert err_short.report is not None
        assert err_short.report.failure is not None
        assert err_short.report.failure.verdict == "InsufficientCoverage"

        # Never-hit label fails with InsufficientCoverage and appears in never_hit
        err_never = _caught(
            lambda: Property([gen.int(0, 10)], lambda _x: None)
            .cover("ghost", 0)
            .check(seed=1, max_runs=10, env=ENV_NONE)
        )
        assert isinstance(err_never, HealthCheckError)
        assert err_never.code == "InsufficientCoverage"
        assert err_never.report is not None
        assert err_never.report.never_hit == ("ghost",)

        # Non-finite target score is an immediate UsageError
        for bad_score in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(UsageError, match="finite"):
                check(
                    gen.constant(1),
                    lambda _x, s=bad_score: target(s),
                    seed=1,
                    max_runs=1,
                    env=ENV_NONE,
                )

    def test_health_checks_and_suppression(self):
        # FilterTooMuch
        err_ftm = _caught(
            lambda: check(
                gen.int(0, 10),
                lambda _x: assume(False),
                seed=1,
                max_runs=100,
                env=ENV_NONE,
            )
        )
        assert isinstance(err_ftm, HealthCheckError)
        assert err_ftm.code == "FilterTooMuch"

        # DataTooLarge reports master seed
        def draw_huge(src):
            for _ in range(70_000):
                src.draw_atom(2)
            return 0

        err_dtl = _caught(
            lambda: check(Gen(draw_huge), lambda _x: None, seed=5, env=ENV_NONE)
        )
        assert isinstance(err_dtl, HealthCheckError)
        assert err_dtl.code == "DataTooLarge"
        assert err_dtl.details.seed == 5

        # TooSlow on slow trials (including rejected ones)
        calls = 0

        def slow_body(_x: int) -> None:
            nonlocal calls
            calls += 1
            if calls <= 3:
                _busy_wait_ms(20)
                assume(False)

        err_slow = _caught(
            lambda: check(
                gen.int(0, 9), slow_body, seed=1, slow_case_ms=5, env=ENV_NONE
            )
        )
        assert isinstance(err_slow, HealthCheckError)
        assert err_slow.code == "TooSlow"

        # Suppressing TooSlow allows the run to pass
        calls = 0
        ok = check(
            gen.int(0, 9),
            slow_body,
            seed=1,
            max_runs=5,
            slow_case_ms=5,
            suppress_health_checks=("TooSlow",),
            env=ENV_NONE,
        )
        assert ok.status == "passed"

        # FlakyFailure (fails once, passes on confirmation replay)
        flaky_seen = False

        def flaky_body(_x: int) -> None:
            nonlocal flaky_seen
            if not flaky_seen:
                flaky_seen = True
                raise AssertionError("transient flake")

        err_flaky = _caught(
            lambda: check(gen.int(0, 100), flaky_body, seed=1, env=ENV_NONE)
        )
        assert isinstance(err_flaky, HealthCheckError)
        assert err_flaky.code == "FlakyFailure"
        assert err_flaky.token is not None

    def test_secondary_bug_harvesting_and_defect_verdict(self):
        def multi_bug(x: int) -> None:
            if x >= 500:
                raise AssertionError("too big")
            if x <= 3:
                _ = 1 // 0

        err = _caught(
            lambda: check(gen.int(0, 1000), multi_bug, seed=5, max_runs=100, env=ENV_NONE)
        )
        assert isinstance(err, PropertyFailureError)
        assert err.minimal_args == (500,)
        assert err.origin.verdict == "assertionFailed"
        assert len(err.details.secondary_failures) == 1
        sec = err.details.secondary_failures[0]
        assert sec.origin.verdict == "defect"
        assert sec.minimal_args == (0,)
        assert "Other failures discovered while shrinking:" in str(err)

    def test_argument_mutation_and_generator_exception_during_shrink(self):
        def mutating(xs: list[int]) -> None:
            while xs:
                if xs.pop() > 500:
                    raise AssertionError("real bug")

        err = _caught(
            lambda: check(
                gen.list(gen.int(0, 1000).edges(False), min_len=1),
                mutating,
                seed=7,
                env=ENV_NONE,
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert err.minimal_args == ([501],)

        def non_zero_map(n: int) -> int:
            if n == 0:
                raise ValueError("0 not allowed")
            return n

        err_gen = _caught(
            lambda: check(
                gen.int(0, 1000).edges(False).map(non_zero_map),
                lambda x: (_ for _ in ()).throw(AssertionError("real bug")) if x > 500 else None,
                seed=7,
                env=ENV_NONE,
            )
        )
        assert isinstance(err_gen, PropertyFailureError)
        assert err_gen.minimal_args == (501,)

    def test_replay_identity_one_property_guard_and_tpbt1(self, capsys):
        reset_replay_claims()
        err1 = _caught(
            lambda: check(
                gen.int(0, 1000),
                lambda x: (_ for _ in ()).throw(AssertionError("too big")) if x >= 500 else None,
                name="first-prop",
                test_file="tests/demo.py",
                seed=1,
                env=ENV_NONE,
            )
        )
        assert isinstance(err1, PropertyFailureError)
        tok = err1.token
        assert tok is not None and tok.startswith("tpbt2_")

        # Replaying against a different property fails with ReplayMismatch (naming owner)
        reset_replay_claims()
        err_mismatch = _caught(
            lambda: check(
                gen.int(0, 1000),
                lambda x: None,
                name="second-prop",
                test_file="tests/demo.py",
                env={**ENV_NONE, "PBT_REPLAY": tok},
            )
        )
        assert isinstance(err_mismatch, UsageError)
        assert "this token belongs to 'first-prop'" in str(err_mismatch)

        # Replaying against the same property succeeds twice, then a second property hits the guard
        reset_replay_claims()
        idless = encode_token(3, PlainTape([Atom(0, 2, 0)], [Span(SpanKind.ARG, 0, 1)]))
        r1 = check(
            gen.bool(),
            lambda _b: None,
            name="scope-first",
            env={**ENV_NONE, "PBT_REPLAY": idless},
        )
        assert r1.runs == 1
        r2 = check(
            gen.bool(),
            lambda _b: None,
            name="scope-first",
            env={**ENV_NONE, "PBT_REPLAY": idless},
        )
        assert r2.runs == 1

        err_guard = _caught(
            lambda: check(
                gen.bool(),
                lambda _b: None,
                name="scope-second",
                env={**ENV_NONE, "PBT_REPLAY": idless},
            )
        )
        assert isinstance(err_guard, UsageError)
        assert "replay one property at a time; use -t/--filter" in str(err_guard)

        # Invalid token raises TokenDecodeError
        reset_replay_claims()
        with pytest.raises(TokenDecodeError):
            check(
                gen.bool(),
                lambda _b: None,
                name="bad-tok",
                env={**ENV_NONE, "PBT_REPLAY": "tpbt2_not-valid-base64!"},
            )

        # v1 (tpbt1_) token still decodes and replays with a warning
        reset_replay_claims()
        vectors = json.loads(
            (REPO_ROOT / "pbt" / "spec" / "fixtures" / "tokens" / "vectors.json").read_text(
                encoding="utf-8"
            )
        )["cases"]
        v1_case = next(c for c in vectors if c["id"] == "token_v1_compat_001")
        v1_tok = v1_case["token"]
        dec = decode_token(v1_tok)
        assert dec.version == 1
        seen: list[tuple[int, bool, int]] = []
        r_v1 = check(
            gen.int(0, 0),
            gen.bool(),
            gen.int64(),
            lambda a, b, c: seen.append((a, b, c)),
            name="v1-replay-test",
            env={**ENV_NONE, "PBT_REPLAY": v1_tok},
        )
        assert r_v1.runs == 1
        assert seen == [(0, True, (1 << 63) - 1)]
        assert "no property identity" in capsys.readouterr().err.lower()

    def test_cross_language_token_replay_with_typescript(self):
        if shutil.which("bun") is None:
            pytest.skip("bun not installed")

        reset_replay_claims()
        # 1. Python finds and shrinks bug to 42, producing a tpbt2_ token
        err_py = _caught(
            lambda: check(
                gen.int(0, 1000),
                lambda x: (_ for _ in ()).throw(AssertionError("ge 42")) if x >= 42 else None,
                test_id="cross-lang-threshold",
                seed=7,
                max_runs=100,
                env=ENV_NONE,
            )
        )
        assert isinstance(err_py, PropertyFailureError)
        assert err_py.minimal_args == (42,)
        py_token = err_py.token
        assert py_token is not None and py_token.startswith("tpbt2_")

        # 2. Replay Python's token in Python
        reset_replay_claims()
        err_py_replay = _caught(
            lambda: check(
                gen.int(0, 1000),
                lambda x: (_ for _ in ()).throw(AssertionError("ge 42")) if x >= 42 else None,
                test_id="cross-lang-threshold",
                env={**ENV_NONE, "PBT_REPLAY": py_token},
            )
        )
        assert isinstance(err_py_replay, PropertyFailureError)
        assert err_py_replay.minimal_args == (42,)

        # 3. Replay Python's token in TypeScript (@anomaly/tear/pbt), AND have TypeScript
        #    run the same property with the same seed and emit its own token!
        ts_script = (
            'import { gen, property, regenerate, PropertyFailureError } from "./pbt/typescript/src/index.ts";\n'
            'const pyTok = process.env.PY_TOKEN!;\n'
            'const g = gen.int({ min: 0, max: 1000 });\n'
            'const regen = regenerate(g, pyTok);\n'
            'let replayVal = null;\n'
            'try {\n'
            '  property(g, (x) => { if (x >= 42) throw new Error("ge 42"); }).check({\n'
            '    testId: "cross-lang-threshold",\n'
            '    failureDir: "none",\n'
            '    env: { PBT_REPLAY: pyTok },\n'
            '  });\n'
            '} catch (e) {\n'
            '  if (!(e instanceof PropertyFailureError)) throw e;\n'
            '  replayVal = e.minimalArgs[0];\n'
            '}\n'
            'let tsTok = null;\n'
            'let tsMin = null;\n'
            'try {\n'
            '  property(g, (x) => { if (x >= 42) throw new Error("ge 42"); }).check({\n'
            '    testId: "cross-lang-threshold",\n'
            '    seed: 7n,\n'
            '    maxRuns: 100,\n'
            '    failureDir: "none",\n'
            '    env: {},\n'
            '  });\n'
            '} catch (e) {\n'
            '  if (!(e instanceof PropertyFailureError)) throw e;\n'
            '  tsTok = e.token;\n'
            '  tsMin = e.minimalArgs[0];\n'
            '}\n'
            'console.log(JSON.stringify({ regen, replayVal, tsTok, tsMin }));\n'
        )
        proc = subprocess.run(
            ["bun", "-e", ts_script],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PY_TOKEN": py_token},
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["regen"] == 42
        assert data["replayVal"] == 42
        assert data["tsMin"] == 42
        assert data["tsTok"] == py_token

        # 4. Replay TypeScript's token back in Python
        reset_replay_claims()
        err_back = _caught(
            lambda: check(
                gen.int(0, 1000),
                lambda x: (_ for _ in ()).throw(AssertionError("ge 42")) if x >= 42 else None,
                test_id="cross-lang-threshold",
                env={**ENV_NONE, "PBT_REPLAY": data["tsTok"]},
            )
        )
        assert isinstance(err_back, PropertyFailureError)
        assert err_back.minimal_args == (42,)


class TestUnrunnableProperties:
    def test_rejects_async_and_generator_functions(self, tmp_path: Path):
        async def async_fn(x: int) -> None:
            assert False

        def gen_fn(x: int):
            yield x
            assert False

        async def async_gen_fn(x: int):
            yield x
            assert False

        class AsyncCallable:
            async def __call__(self, x: int) -> None:
                assert False

        partial_async = functools.partial(async_fn)

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")

            for fn in (async_fn, gen_fn, async_gen_fn, AsyncCallable(), partial_async):
                with pytest.raises(UsageError):
                    check(gen.int(0, 100), fn, seed=1, max_runs=10, failure_dir=str(tmp_path), env={})

                with pytest.raises(UsageError):
                    Property([gen.int(0, 100)], fn).check(
                        seed=1, max_runs=10, failure_dir=str(tmp_path), env={}
                    )

            for dec in (given, prop):
                @dec(gen.int(0, 100))
                @settings(seed=1, max_runs=10, failure_dir=str(tmp_path), env={})
                async def dec_async(x: int) -> None:
                    assert False

                @dec(gen.int(0, 100))
                @settings(seed=1, max_runs=10, failure_dir=str(tmp_path), env={})
                def dec_gen(x: int):
                    yield x
                    assert False

                @dec(gen.int(0, 100))
                @settings(seed=1, max_runs=10, failure_dir=str(tmp_path), env={})
                async def dec_async_gen(x: int):
                    yield x
                    assert False

                for wrapped in (dec_async, dec_gen, dec_async_gen):
                    with pytest.raises(UsageError):
                        wrapped()

            gc.collect()

        runtime_warnings = [w for w in caught_warnings if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == [], [str(w.message) for w in runtime_warnings]
        assert list(tmp_path.glob("*.jsonl")) == []

    def test_rejects_plain_callables_returning_unrunnable_objects(self, tmp_path: Path):
        async def make_coro(x: int) -> None:
            assert False

        async def make_async_gen(x: int):
            yield x

        class CustomAwaitable:
            def __await__(self):
                return iter(())

        factories = [
            lambda x: make_coro(x),
            lambda x: CustomAwaitable(),
            lambda x: (i for i in range(x + 1)),
            lambda x: make_async_gen(x),
        ]

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")

            for factory in factories:
                calls = 0

                def plain_check(x: int):
                    nonlocal calls
                    calls += 1
                    return factory(x)

                with pytest.raises(UsageError):
                    check(
                        gen.int(0, 100),
                        plain_check,
                        seed=1,
                        max_runs=10,
                        failure_dir=str(tmp_path),
                        env={},
                    )
                assert calls == 1

                dec_calls = 0

                @given(gen.int(0, 100))
                @settings(seed=1, max_runs=10, failure_dir=str(tmp_path), env={})
                def plain_decorated(x: int):
                    nonlocal dec_calls
                    dec_calls += 1
                    return factory(x)

                with pytest.raises(UsageError):
                    plain_decorated()
                assert dec_calls == 1

            gc.collect()

        runtime_warnings = [w for w in caught_warnings if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == [], [str(w.message) for w in runtime_warnings]
        assert list(tmp_path.glob("*.jsonl")) == []


class TestRegressionEdgeCases:
    def test_options_object_merges_explicit_kwargs(self):
        def property_fn(x: int) -> None:
            assert x != 42, "bug"

        g = gen.int(0, 100)
        err = _caught(
            lambda: check(
                g,
                property_fn,
                test_id="options-merge-test",
                test_file="options.py",
                seed=49,
                max_runs=1,
                failure_dir="none",
                env={},
            )
        )
        assert isinstance(err, PropertyFailureError)
        assert err.minimal_args == (42,)
        token = err.token
        assert token is not None

        opts = PropertyOptions(
            test_id="options-merge-test",
            test_file="options.py",
            seed=1,
            max_runs=1,
            failure_dir="none",
            env={},
        )
        err_replay = _caught(
            lambda: check(g, property_fn, options=opts, replay=token)
        )
        assert isinstance(err_replay, PropertyFailureError)
        assert err_replay.minimal_args == (42,)

        # Also verify Property.with_options and @settings merge kwargs on top of options.
        p = prop(g, property_fn).with_options(opts, replay=token)
        err_with_opts = _caught(lambda: p.check())
        assert isinstance(err_with_opts, PropertyFailureError)
        assert err_with_opts.minimal_args == (42,)

        @given(g)
        @settings(opts, replay=token)
        def decorated_prop(x: int) -> None:
            property_fn(x)

        err_dec = _caught(lambda: decorated_prop())
        assert isinstance(err_dec, PropertyFailureError)
        assert err_dec.minimal_args == (42,)

    def test_lone_surrogate_in_exception_message_preserves_failure(self):
        def parse(data: bytes) -> None:
            raise ValueError(data.decode("ascii", "surrogateescape"))

        err = _caught(
            lambda: check(gen.constant(b"\xff"), parse, seed=1, failure_dir="none", env={})
        )
        assert isinstance(err, PropertyFailureError)
        assert err.token is not None and err.token.startswith("tpbt2_")
        assert "\\udcff" in str(err)

    def test_examples_do_not_shadow_installed_tear_pbt(self, tmp_path: Path):
        fake_site = tmp_path / "site"
        fake_pkg = fake_site / "tear_pbt"
        fake_pkg.mkdir(parents=True)
        (fake_pkg / "__init__.py").write_text(
            "MARKER = 'installed-wheel'\n"
            "class _Gen:\n"
            "    def __getattr__(self, name):\n"
            "        def _fn(*a, **kw):\n"
            "            return self\n"
            "        return _fn\n"
            "    def map(self, fn):\n"
            "        return self\n"
            "gen = _Gen()\n"
            "def given(*a, **kw):\n"
            "    return lambda fn: fn\n"
            "def settings(*a, **kw):\n"
            "    return lambda fn: fn\n"
            "def example(*a, **kw):\n"
            "    return lambda fn: fn\n"
            "def cover(*a, **kw):\n"
            "    return lambda fn: fn\n"
            "def collect(*a, **kw):\n"
            "    pass\n"
            "def target(*a, **kw):\n"
            "    pass\n",
            encoding="utf-8",
        )
        for script_name in ("test_rle.py", "test_rle_unittest.py"):
            script_path = REPO_ROOT / "examples" / "pbt-python" / script_name
            probe = (
                "import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('ex_mod', {str(script_path)!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "import tear_pbt\n"
                "print(getattr(tear_pbt, 'MARKER', 'source-tree'))\n"
            )
            env = {**os.environ, "PYTHONPATH": str(fake_site)}
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert proc.stdout.strip() == "installed-wheel", (
                f"{script_name} shadowed installed tear_pbt: {proc.stdout!r}"
            )
