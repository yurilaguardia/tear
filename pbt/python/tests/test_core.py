from __future__ import annotations

from array import array
import math
import os
from pathlib import Path
import threading
import pytest

from tear_pbt._core import (
    ABI_VERSION,
    MASK64,
    TAG_RUN_INDEX,
    TOKEN_PREFIX,
    TOKEN_PREFIX_V1,
    ArchiveProposalCandidate,
    Atom,
    CoreError,
    CoreLib,
    ExploreTrial,
    FailureOrigin,
    IdentityInput,
    NeedDone,
    NeedLoadFailures,
    NeedPrint,
    NeedSaveFailures,
    NeedTimestamp,
    NeedTrial,
    NeedWarn,
    OutcomeFailed,
    OutcomePassed,
    PlainTape,
    PrngStream,
    ProfileConfig,
    PropertyRun,
    Reader,
    ReplayTrial,
    ReplyDone,
    ReplyFailures,
    ReplySaved,
    ReplyTimestamp,
    ReplyTrial,
    RunConfig,
    ShrinkDone,
    ShrinkSession,
    Span,
    SpanKind,
    TargetArchive,
    TokenDecodeError,
    TrialReport,
    Writer,
    derive_subseed,
    get_core,
    load_core,
    mix64,
    prng_fill,
    prng_skip,
    rank_of,
    reencode_token,
    replay_clamp,
    sanitize_test_id,
    shrink_with_core,
    token_decode,
    token_encode,
    value_of_rank,
)


def test_abi_version_and_bad_loader(tmp_path: Path) -> None:
    core = get_core()
    assert core.raw.tear_pbt_abi_version() == ABI_VERSION

    with pytest.raises(CoreError, match="speaks ABI"):
        load_core(core.path, expected_abi=ABI_VERSION + 1)

    with pytest.raises(CoreError, match="failed to load"):
        load_core(tmp_path / "does_not_exist.dylib")

    class FakeCDLL:
        def __getattr__(self, name: str):
            def fn(*_args: object) -> int:
                return 1 if name == "tear_pbt_abi_version" else 0

            return fn

    with pytest.raises(CoreError, match="speaks ABI 1"):
        CoreLib(FakeCDLL())  # type: ignore[arg-type]


def test_fresh_thread_has_empty_last_message() -> None:
    core = get_core()
    seen: list[str] = []

    def worker() -> None:
        seen.append(core.last_message())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen == [""]


def test_codec_round_trip_and_truncation() -> None:
    origin = FailureOrigin("prop", "assert", "AssertionFailed")
    spans = [Span(SpanKind.ARG, 0, 2), Span(SpanKind.ELEM, 1, 2)]
    w = Writer()
    w.u8(255).bool(True).bool(False).u32(0x1234_5678).u64(MASK64).f64(-3.5)
    w.str("hello-λ").raw(b"\x00\x01\xff").opt_str(None).opt_str("file.py")
    w.opt_u64(None).opt_u64(42).origin(origin).spans(spans)

    r = Reader(w.bytes())
    assert r.u8() == 255
    assert r.bool() is True
    assert r.bool() is False
    assert r.u32() == 0x1234_5678
    assert r.u64() == MASK64
    assert r.f64() == -3.5
    assert r.str() == "hello-λ"
    assert r.raw_bytes() == b"\x00\x01\xff"
    assert r.opt_str() is None
    assert r.opt_str() == "file.py"
    assert r.bool() is False
    assert r.bool() is True
    assert r.u64() == 42
    assert r.origin() == origin
    assert r.spans() == spans

    with pytest.raises(CoreError, match="ends too soon"):
        r.u8()

    with pytest.raises(CoreError, match="invalid flag"):
        Reader(b"\x02").bool()

    with pytest.raises(CoreError):
        Writer().u64(-1)
    with pytest.raises(CoreError):
        Writer().u64(True)  # type: ignore[arg-type]
    with pytest.raises(CoreError):
        Writer().u32(1 << 32)


def test_prng_fill_skip_subseed_and_stream() -> None:
    words, next_state = prng_fill(0, 1200)
    assert len(words) == 1200
    assert next_state == prng_skip(0, 1200)

    stream = PrngStream(0)
    drawn = tuple(stream.next_u64() for _ in range(1200))
    assert drawn == words
    assert stream.state == next_state

    prefilled = PrngStream(0, words=words[:8], next_state=prng_skip(0, 8))
    assert tuple(prefilled.next_u64() for _ in range(20)) == words[:20]
    assert prefilled.state == prng_skip(0, 20)

    s1 = derive_subseed(42, 0, TAG_RUN_INDEX)
    s2 = derive_subseed(42, 1, TAG_RUN_INDEX)
    assert s1 != s2
    assert mix64(0) == words[0]

    rng = PrngStream(12345)
    before = rng.state
    assert rng.below(1) == 0
    assert rng.state == before
    assert rng.chance(0.0) is False
    assert rng.chance(1.0) is True
    assert rng.state == before

    with pytest.raises(CoreError, match="NaN"):
        rng.chance(math.nan)

    for _ in range(20):
        v = rng.below(17)
        assert 0 <= v < 17

    assert rng.weighted_index([0, 5, 0]) == 1
    with pytest.raises(CoreError):
        rng.weighted_index([])
    with pytest.raises(CoreError):
        rng.weighted_index([0, 0])
    with pytest.raises(CoreError):
        rng.weighted_index([-1, 2])


def test_rank_and_replay_clamp() -> None:
    assert rank_of(0, 10, 0) == 0
    assert rank_of(5, 10, 5) == 0
    for r in range(10):
        val = value_of_rank(r, 10, 4)
        assert rank_of(val, 10, 4) == r

    assert replay_clamp(9, 10, 0, 5, 0) == 4
    assert replay_clamp(5, 10, 5, 20, 7) == 7

    with pytest.raises(CoreError):
        rank_of(10, 10, 0)
    with pytest.raises(CoreError):
        value_of_rank(10, 10, 0)
    with pytest.raises(CoreError):
        replay_clamp(10, 10, 0, 5, 0)


def test_tokens_identity_errors_and_sanitize() -> None:
    tape = PlainTape(
        atoms=[Atom(17, 62, 0), Atom(0, 2, 0)],
        spans=[Span(SpanKind.ARG, 0, 2)],
    )
    tok = token_encode(42, tape)
    assert tok.startswith(TOKEN_PREFIX)
    dec = token_decode(tok)
    assert dec.version == 2
    assert dec.seed == 42
    assert dec.identity is None
    assert dec.tape == tape
    assert reencode_token(dec) == tok

    ident = IdentityInput(name="first int property", file="pbt/typescript/test/props.test.ts")
    tok_id = token_encode(
        9,
        PlainTape(atoms=[Atom(1, 2, 0)], spans=[Span(SpanKind.ARG, 0, 1)]),
        identity=ident,
    )
    assert tok_id.startswith(TOKEN_PREFIX)
    dec_id = token_decode(tok_id)
    assert dec_id.version == 2
    assert dec_id.seed == 9
    assert dec_id.identity is not None
    assert dec_id.identity.id == "6ac5a2fc0702f0695f6c327816994cb7"
    assert dec_id.identity.name == "first int property"
    assert dec_id.identity.file == "pbt/typescript/test/props.test.ts"
    assert reencode_token(dec_id) == tok_id

    v1 = "tpbt1_VFBCVAEAAAAAAAAAAAMBB2UAAQAAAe88-3Y"
    dec_v1 = token_decode(v1)
    assert dec_v1.version == 1
    assert dec_v1.seed == 3
    assert dec_v1.identity is None
    assert dec_v1.tape.atoms[0] == Atom(7, 101, 0)
    assert reencode_token(dec_v1) == v1

    tok_words = token_encode(9, array("Q", [3, 101, 0]), spans=[])
    assert token_decode(tok_words).tape.atoms == [Atom(3, 101, 0)]

    with pytest.raises(CoreError, match="identity.name"):
        token_encode(1, tape, identity=IdentityInput(name=""))

    with pytest.raises(TokenDecodeError, match="prefix"):
        token_decode("not_a_token")
    with pytest.raises(TokenDecodeError, match="probably truncated"):
        token_decode(tok[:-4])
    with pytest.raises(TokenDecodeError):
        token_decode(TOKEN_PREFIX_V1 + "AAAA")

    with pytest.raises(CoreError, match="invalid atom"):
        token_encode(42, [70, 62, 0], spans=[])
    assert token_decode(token_encode(42, tape)).seed == 42

    assert sanitize_test_id("SQL prefix: bound / check!") == "SQL_prefix_bound_check"
    assert sanitize_test_id("🎉") != sanitize_test_id("🚀")


def _make_config(
    *,
    seed: int = 7,
    max_runs: int = 20,
    max_shrink_trials: int = 200,
    replay: str | None = None,
    suppressed: tuple[str, ...] = (),
    coverage: tuple[tuple[str, float], ...] = (),
) -> RunConfig:
    return RunConfig(
        test_id="core-test",
        test_file="tests/test_core.py",
        profile=ProfileConfig(
            name="pr",
            max_runs=max_runs,
            target_steps=0,
            max_shrink_trials=max_shrink_trials,
            max_shrink_stalls=50,
            slow_case_ms=None,
            total_generation_timeout_ms=None,
        ),
        seed=seed,
        replay=replay,
        suppressed=suppressed,
        coverage=coverage,
    )


def test_property_run_passes_and_shrinks_planted_bug() -> None:
    cfg = _make_config(seed=11, max_runs=10)
    trials = 0
    with PropertyRun(cfg) as run:
        while True:
            need = run.next()
            if isinstance(need, NeedDone):
                assert need.result.failure is None
                assert need.result.runs == 10
                assert need.result.seed == 11
                break
            if isinstance(need, NeedLoadFailures):
                run.report(ReplyFailures(None))
            elif isinstance(need, NeedTrial):
                trials += 1
                run.report(ReplyTrial(TrialReport(outcome=OutcomePassed())))
            else:
                raise AssertionError(f"unexpected need: {need}")
    assert trials == 10

    origin = FailureOrigin("prop", "assert", "AssertionFailed")
    values: list[int] = []
    saved_entries = []

    def drive_planted(run_cfg: RunConfig, *, enable_db: bool = True):
        with PropertyRun(run_cfg) as run:
            while True:
                need = run.next()
                if isinstance(need, NeedDone):
                    return need.result
                if isinstance(need, NeedLoadFailures):
                    run.report_failures([] if enable_db else None)
                elif isinstance(need, NeedTimestamp):
                    run.report_timestamp("2027-01-01T00:00:00Z")
                elif isinstance(need, NeedSaveFailures):
                    saved_entries.extend(need.entries)
                    run.report_saved(".tear-failures/core-test.jsonl")
                elif isinstance(need, (NeedWarn, NeedPrint)):
                    run.report(ReplyDone())
                elif isinstance(need, NeedTrial):
                    case = need.case
                    if isinstance(case, ExploreTrial):
                        rng = PrngStream(case.seed, case.words, case.next_state)
                        v = rng.below(100)
                    elif isinstance(case, ReplayTrial):
                        if len(case.atoms) >= 3:
                            v = case.atoms[0]
                        elif case.fallback is not None:
                            v = PrngStream(case.fallback).below(100)
                        else:
                            v = 0
                    else:
                        raise AssertionError(f"unexpected case: {case}")
                    words = (v, 100, 0)
                    if v >= 10:
                        handle = len(values)
                        values.append(v)
                        outcome = OutcomeFailed(origin=origin, message=f"{v} >= 10", value=handle)
                    else:
                        outcome = OutcomePassed()
                    run.report_trial(TrialReport(outcome=outcome, words=words, spans=()))
                else:
                    raise AssertionError(f"unexpected need: {need}")

    res = drive_planted(_make_config(seed=99, max_runs=50))
    assert res.failure is not None
    assert res.failure.kind == "property"
    assert res.failure.value is not None
    assert values[res.failure.value] == 10
    assert res.failure.token is not None
    assert res.failure.token.startswith(TOKEN_PREFIX)
    assert res.failure.saved_to == ".tear-failures/core-test.jsonl"
    assert len(saved_entries) == 1

    replayed = drive_planted(_make_config(seed=1, max_runs=50, replay=res.failure.token))
    assert replayed.failure is not None
    assert replayed.failure.value is not None
    assert values[replayed.failure.value] == 10

    no_db = drive_planted(_make_config(seed=99, max_runs=50), enable_db=False)
    assert no_db.failure is not None
    assert no_db.failure.saved_to is None


def test_health_check_suppression_and_error_guards() -> None:
    for ok in ("FilterTooMuch", "DataTooLarge", "TooSlow"):
        with PropertyRun(_make_config(suppressed=(ok,))) as run:
            assert isinstance(run.next(), NeedLoadFailures)

    for bad in ("FlakyFailure", "UnexpectedPass", "InsufficientCoverage"):
        with pytest.raises(CoreError, match=f"HealthCheck::{bad} cannot be suppressed"):
            PropertyRun(_make_config(suppressed=(bad,)))

    with pytest.raises(CoreError, match="unknown health check"):
        PropertyRun(_make_config(suppressed=("NotAHealthCheck",)))

    with pytest.raises(CoreError, match="coverage"):
        PropertyRun(_make_config(coverage=(("hit", 101.0),)))

    run = PropertyRun(_make_config(max_runs=2))
    try:
        with pytest.raises(CoreError, match="no need is waiting"):
            run.report_done()
        assert isinstance(run.next(), NeedLoadFailures)
        with pytest.raises(CoreError, match="answer the last need"):
            run.next()
        run.report_failures(None)
    finally:
        run.close()

    with pytest.raises(CoreError, match="no object"):
        run.next()


def test_stale_handle_and_cross_thread_run() -> None:
    first = PropertyRun(_make_config(max_runs=2))
    first_handle = first._handle
    first.close()

    second = PropertyRun(_make_config(max_runs=2))
    assert second._handle != first_handle
    get_core().raw.tear_pbt_run_free(first_handle)

    assert isinstance(second.next(), NeedLoadFailures)
    second.report_failures(None)

    finished_runs: list[int] = []

    def worker() -> None:
        while True:
            need = second.next()
            if isinstance(need, NeedDone):
                finished_runs.append(need.result.runs)
                return
            assert isinstance(need, NeedTrial)
            second.report_trial(TrialReport(outcome=OutcomePassed()))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert finished_runs == [2]


def test_shrink_session_and_target_archive() -> None:
    origin_a = FailureOrigin("prop", "opA", "AssertionFailed")
    origin_b = FailureOrigin("prop", "opB", "AssertionFailed")
    initial = PlainTape(atoms=[Atom(80, 100, 0)], spans=[])

    def eval_cand(atoms: tuple[int, ...]):
        v = atoms[0] if len(atoms) >= 3 else 0
        words = (v, 100, 0)
        if v >= 17:
            return origin_a, words, (), v
        if 5 <= v <= 10:
            return origin_b, words, (), v
        return None, words, (), v

    outcome = shrink_with_core(initial, 80, origin_a, 200, eval_cand)
    assert outcome.best_value == 17
    assert outcome.best_tape.atoms == [Atom(17, 100, 0)]
    if outcome.secondary:
        sec_origin, sec_val, _ = outcome.secondary[0]
        assert sec_origin == origin_b
        assert sec_val == 5

    with ShrinkSession(initial, [], origin_a, 0, 10) as session:
        step = session.next()
        assert not isinstance(step, ShrinkDone)
        assert isinstance(step, tuple)

    with TargetArchive() as archive:
        assert archive.is_empty
        assert archive.propose(42, 0) is None
        changed = archive.merge((5, 100, 0), (), 1, {"score": 5.0})
        assert changed == ["score"]
        assert not archive.is_empty
        changed2 = archive.merge((3, 100, 0), (), 2, {"score": 3.0})
        assert changed2 == []
        changed3 = archive.merge((50, 100, 0), (), 3, {"score": 50.0})
        assert changed3 == ["score"]

        best = archive.best()
        assert len(best) == 1
        assert best[0].label == "score"
        assert best[0].score == 50.0

        prop = archive.propose(42, 0)
        assert isinstance(prop, ArchiveProposalCandidate)
        assert prop.label == "score"
        assert len(prop.atoms) % 3 == 0


def test_relative_dot_slash_core_lib_override_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from tear_pbt._core.lib import _find_library

    core_path = get_core().path
    assert core_path is not None
    local_copy = tmp_path / core_path.name
    shutil.copy2(core_path, local_copy)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEAR_PBT_CORE_LIB", f"./{local_copy.name}")

    found = _find_library()
    assert found.is_absolute()
    assert found == local_copy.resolve() or found == Path(str(local_copy))

    loaded = load_core()
    assert loaded.raw.tear_pbt_abi_version() == ABI_VERSION

    loaded_direct = load_core(f"./{local_copy.name}")
    assert loaded_direct.path is not None and loaded_direct.path.is_absolute()
    assert loaded_direct.raw.tear_pbt_abi_version() == ABI_VERSION


def test_core_lib_override_resolves_symlink_before_parent_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from tear_pbt._core.lib import _find_library

    core_path = get_core().path
    assert core_path is not None
    # Put an invalid file at cwd root and the real library inside current/.
    (tmp_path / core_path.name).write_bytes(b"not a valid native library")
    current_dir = tmp_path / "current"
    (current_dir / "bin").mkdir(parents=True)
    real_lib = current_dir / core_path.name
    shutil.copy2(core_path, real_lib)
    (tmp_path / "alias").symlink_to(Path("current") / "bin")

    monkeypatch.chdir(tmp_path)
    rel_via_link = f"./alias/../{core_path.name}"
    monkeypatch.setenv("TEAR_PBT_CORE_LIB", rel_via_link)

    found = _find_library()
    assert found == real_lib.resolve()

    loaded = load_core()
    assert loaded.path == real_lib.resolve()
    assert loaded.raw.tear_pbt_abi_version() == ABI_VERSION

    loaded_direct = load_core(rel_via_link)
    assert loaded_direct.path == real_lib.resolve()
    assert loaded_direct.raw.tear_pbt_abi_version() == ABI_VERSION

    # Nonexistent intermediate dir or dangling symlink + '..' must NOT collapse onto cwd's file.
    monkeypatch.setenv("TEAR_PBT_CORE_LIB", f"./missing_dir/../{core_path.name}")
    with pytest.raises(CoreError, match="missing file"):
        _find_library()
    with pytest.raises(CoreError, match="failed to load"):
        load_core(f"./missing_dir/../{core_path.name}")

    (tmp_path / "dangling").symlink_to(Path("no_such_target"))
    monkeypatch.setenv("TEAR_PBT_CORE_LIB", f"./dangling/../{core_path.name}")
    with pytest.raises(CoreError, match="missing file"):
        _find_library()


def test_pep517_backend_refuses_source_wheel_build(tmp_path: Path) -> None:
    import importlib.util
    import tomllib

    pbt_dir = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((pbt_dir / "pyproject.toml").read_text(encoding="utf-8"))
    build_sys = pyproject.get("build-system", {})
    assert build_sys.get("build-backend") == "_pep517"
    assert build_sys.get("backend-path") == ["."]

    backend_file = pbt_dir / "_pep517.py"
    assert backend_file.is_file()
    spec = importlib.util.spec_from_file_location("_tear_pbt_pep517", backend_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(RuntimeError) as exc_info:
        mod.build_wheel(str(tmp_path))
    msg = str(exc_info.value)
    assert "build_macos_arm64.py" in msg
    assert "build_linux_x86_64.py" in msg


def test_pep517_backend_refuses_source_sdist_and_keeps_editable(tmp_path: Path) -> None:
    import importlib.util

    pbt_dir = Path(__file__).resolve().parents[1]
    backend_file = pbt_dir / "_pep517.py"
    spec = importlib.util.spec_from_file_location("_tear_pbt_pep517_sdist", backend_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.get_requires_for_build_sdist() == []
    with pytest.raises(RuntimeError) as exc_info:
        mod.build_sdist(str(tmp_path))
    msg = str(exc_info.value)
    assert "build_macos_arm64.py" in msg
    assert "build_linux_x86_64.py" in msg

    with pytest.raises(RuntimeError):
        mod.prepare_metadata_for_build_wheel(str(tmp_path))

    # Editable hooks remain delegated to setuptools.
    assert callable(mod.build_editable)
    assert callable(mod.prepare_metadata_for_build_editable)
    assert callable(mod.get_requires_for_build_editable)


def test_gitignore_ignores_linux_and_windows_native_libs(tmp_path: Path) -> None:
    from fnmatch import fnmatchcase
    import shutil
    import subprocess

    pbt_dir = Path(__file__).resolve().parents[1]
    gitignore = pbt_dir / ".gitignore"
    assert gitignore.is_file()
    rules = [
        line.strip()
        for line in gitignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for rel in (
        "src/tear_pbt/_core/libtear_pbt_ffi.so",
        "src/tear_pbt/_core/tear_pbt_ffi.dll",
    ):
        assert any(
            not rule.startswith("!") and fnmatchcase(rel, rule) for rule in rules
        ), f"expected {rel} to match a rule in {gitignore}"
    assert not any(
        not rule.startswith("!") and fnmatchcase("src/tear_pbt/_core/libtear_pbt_ffi.dylib", rule)
        for rule in rules
    )

    if shutil.which("git") is not None:
        repo = tmp_path / "repo"
        (repo / "pbt" / "python").mkdir(parents=True)
        shutil.copy2(gitignore, repo / "pbt" / "python" / ".gitignore")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        global_excludes = tmp_path / "global_excludes"
        global_excludes.write_text("*.dylib\n", encoding="utf-8")
        global_cfg = tmp_path / "global_gitconfig"
        global_cfg.write_text(f"[core]\n\texcludesFile = {global_excludes}\n", encoding="utf-8")
        git_env = {**os.environ, "GIT_CONFIG_GLOBAL": str(global_cfg)}
        for rel in (
            "pbt/python/src/tear_pbt/_core/libtear_pbt_ffi.so",
            "pbt/python/src/tear_pbt/_core/tear_pbt_ffi.dll",
        ):
            proc = subprocess.run(
                ["git", "-c", "core.excludesFile=/dev/null", "-C", str(repo), "check-ignore", rel],
                capture_output=True,
                text=True,
                env=git_env,
                check=False,
            )
            assert proc.returncode == 0, f"expected {rel} to be gitignored: {proc.stderr}"
        dylib_proc = subprocess.run(
            [
                "git",
                "-c",
                "core.excludesFile=/dev/null",
                "-C",
                str(repo),
                "check-ignore",
                "pbt/python/src/tear_pbt/_core/libtear_pbt_ffi.dylib",
            ],
            capture_output=True,
            text=True,
            env=git_env,
            check=False,
        )
        assert dylib_proc.returncode == 1, "macOS .dylib must not be gitignored"
