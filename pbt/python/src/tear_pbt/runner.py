from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import inspect
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, NoReturn
import unittest

from ._core import (
    CoreError,
    ExampleTrial,
    ExploreTrial,
    FailureDbEntry,
    FailureOrigin,
    NeedDone,
    NeedLoadFailures,
    NeedPrint,
    NeedSaveFailures,
    NeedTimestamp,
    NeedTrial,
    NeedWarn,
    OutcomeFailed,
    OutcomeFiltered,
    OutcomePassed,
    OutcomeRejected,
    OutcomeTooLarge,
    OutcomeUsage,
    PrngStream,
    ProfileConfig,
    PropertyRun,
    ReplayTrial,
    RunConfig,
    RunResult,
    TokenDecodeError,
    TrialReport,
    token_decode,
)
from .failure_db import FailureFile, ScopedFailureFile, resolve_failure_dir
from .gen import Gen, draw_all_args
from .report import (
    FailureReportDetails,
    HealthCheckError,
    PropertyError,
    PropertyFailureError,
    RunReport,
    SecondaryFailureSummary,
    TaggedPropertyFailure,
    UsageError,
    failure_summary,
    format_env_command,
    shell_quote,
)
from .settings import (
    PropertyOptions,
    ResolvedRunConfig,
    UNSET,
    _UnsetType,
    merge_options,
    normalize_identity_file,
    resolve_run_config,
    validate_coverage,
)
from .source import ChoiceSource, DataTooLarge, FilterRejected, same_choices

_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_@%+=:,./-]+$")

_replay_lock = threading.Lock()
_replay_claims: dict[str, tuple[str, str]] = {}


def claim_replay_token(token: str, test_id: str, test_file: str | None) -> None:
    __tracebackhide__ = True
    key = f"{test_id}\0{test_file or ''}"
    with _replay_lock:
        existing = _replay_claims.get(token)
        if existing is None:
            _replay_claims[token] = (key, test_id)
            return
        if existing[0] != key:
            raise UsageError(
                "PBT_REPLAY: replay one property at a time; use -t/--filter: "
                f"this token already replayed '{existing[1]}', and this run tried '{test_id}'"
            )


def reset_replay_claims() -> None:
    with _replay_lock:
        _replay_claims.clear()


class TrialContext:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.targets: list[tuple[str, float]] = []

    def assume(self, condition: bool) -> None:
        __tracebackhide__ = True
        if not condition:
            raise FilterRejected("Rejected by assume(False)")

    def target(self, score: int | float, label: str = "default") -> None:
        __tracebackhide__ = True
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise UsageError(
                f"target() score must be a finite number, got {score!r}"
            )
        normalized = 0.0 if score == 0 else float(score)
        self.targets.append((label, normalized))

    def collect(self, tag: str, category: str = "events") -> None:
        __tracebackhide__ = True
        self.events.append((category, tag))

    def fail(
        self,
        message: str,
        *,
        property: str | None = None,
        operator: str | None = None,
        verdict: str | None = None,
        origin: FailureOrigin | Mapping[str, str] | None = None,
    ) -> NoReturn:
        __tracebackhide__ = True
        origin_dict: dict[str, str] = {}
        if isinstance(origin, FailureOrigin):
            origin_dict = {
                "property": origin.property,
                "operator": origin.operator,
                "verdict": origin.verdict,
            }
        elif isinstance(origin, Mapping):
            for k in ("property", "operator", "verdict"):
                if k in origin and origin[k] is not None:
                    origin_dict[k] = str(origin[k])
        if property is not None:
            origin_dict["property"] = property
        if operator is not None:
            origin_dict["operator"] = operator
        if verdict is not None:
            origin_dict["verdict"] = verdict
        raise TaggedPropertyFailure(message, origin_dict)


_AMBIENT_CONTEXT: ContextVar[TrialContext | None] = ContextVar(
    "tear_pbt_trial_context", default=None
)


def _require_ambient_context(fn_name: str) -> TrialContext:
    __tracebackhide__ = True
    cx = _AMBIENT_CONTEXT.get()
    if cx is None:
        raise UsageError(
            f"{fn_name}() was called outside of an active tear_pbt property execution context"
        )
    return cx


def assume(condition: bool) -> None:
    __tracebackhide__ = True
    _require_ambient_context("assume").assume(condition)


def target(score: int | float, label: str = "default") -> None:
    __tracebackhide__ = True
    _require_ambient_context("target").target(score, label)


def collect(tag: str, category: str = "events") -> None:
    __tracebackhide__ = True
    _require_ambient_context("collect").collect(tag, category)


def fail(
    message: str,
    *,
    property: str | None = None,
    operator: str | None = None,
    verdict: str | None = None,
    origin: FailureOrigin | Mapping[str, str] | None = None,
) -> NoReturn:
    __tracebackhide__ = True
    _require_ambient_context("fail").fail(
        message,
        property=property,
        operator=operator,
        verdict=verdict,
        origin=origin,
    )


def _validate_property_callable(fn: Callable[..., Any]) -> None:
    __tracebackhide__ = True
    target_fn: Any = fn
    while isinstance(target_fn, functools.partial):
        target_fn = target_fn.func
    if inspect.iscoroutinefunction(target_fn):
        raise UsageError(
            "async def property functions are not supported; tear_pbt runs properties synchronously"
        )
    if inspect.isasyncgenfunction(target_fn):
        raise UsageError(
            "async generator property functions are not supported; tear_pbt runs properties synchronously"
        )
    if inspect.isgeneratorfunction(target_fn):
        raise UsageError(
            "generator property functions (containing yield) are not supported; tear_pbt does not iterate generators"
        )
    if not inspect.isroutine(target_fn) and not isinstance(target_fn, type):
        call = getattr(target_fn, "__call__", None)
        if call is not None:
            if inspect.iscoroutinefunction(call):
                raise UsageError(
                    "async callable properties are not supported; tear_pbt runs properties synchronously"
                )
            if inspect.isasyncgenfunction(call):
                raise UsageError(
                    "async generator callable properties are not supported; tear_pbt runs properties synchronously"
                )
            if inspect.isgeneratorfunction(call):
                raise UsageError(
                    "generator callable properties are not supported; tear_pbt does not iterate generators"
                )


def _reject_unrunnable_return(result: Any) -> None:
    __tracebackhide__ = True
    if result is None:
        return
    if inspect.iscoroutine(result):
        try:
            result.close()
        except Exception:
            pass
        raise UsageError(
            "property returned a coroutine, which tear_pbt cannot await; run async code synchronously inside the property"
        )
    if inspect.isgenerator(result):
        try:
            result.close()
        except Exception:
            pass
        raise UsageError(
            "property returned a generator, which tear_pbt does not iterate"
        )
    if inspect.isasyncgen(result):
        raise UsageError(
            "property returned an async generator, which tear_pbt cannot iterate or await"
        )
    if inspect.isawaitable(result):
        raise UsageError(
            f"property returned an awaitable ({type(result).__name__}), which tear_pbt cannot await; run async code synchronously inside the property"
        )


def _pytest_outcome_types() -> tuple[type[BaseException] | None, tuple[type[BaseException], ...]]:
    """Resolve pytest outcome base classes lazily without importing pytest eagerly."""
    mod = sys.modules.get("_pytest.outcomes")
    if mod is None:
        return None, (unittest.SkipTest,)
    failed_cls = getattr(mod, "Failed", None)
    skip_types: list[type[BaseException]] = [unittest.SkipTest]
    for name in ("Skipped", "XFailed"):
        cls = getattr(mod, name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            skip_types.append(cls)
    failed = (
        failed_cls
        if isinstance(failed_cls, type) and issubclass(failed_cls, BaseException)
        else None
    )
    return failed, tuple(skip_types)


def extract_failure_origin(
    exc: BaseException, default_property_id: str
) -> FailureOrigin:
    if isinstance(exc, TaggedPropertyFailure) and exc.failure_origin is not None:
        raw = exc.failure_origin
        if isinstance(raw, FailureOrigin):
            return raw
        return FailureOrigin(
            property=str(raw.get("property") or default_property_id),
            operator=str(raw.get("operator") or "assertion"),
            verdict=str(raw.get("verdict") or "assertionFailed"),
        )
    pytest_failed, _ = _pytest_outcome_types()
    if isinstance(exc, AssertionError) or (
        pytest_failed is not None and isinstance(exc, pytest_failed)
    ):
        return FailureOrigin(
            property=default_property_id,
            operator="assertion",
            verdict="assertionFailed",
        )
    return FailureOrigin(
        property=default_property_id,
        operator="defect",
        verdict="defect",
    )


def _error_message(exc: BaseException) -> str:
    try:
        text = str(exc)
    except Exception:
        return "[unprintable]"
    if text:
        return text
    return type(exc).__name__


def _quote_cmd_arg(value: str) -> str:
    if _SAFE_ARG_RE.match(value):
        return value
    return shell_quote(value)


def _replay_command_path(file_path: str, base: str | None = None) -> str:
    cwd = os.getcwd() if base is None else base
    for target, root in (
        (file_path, cwd),
        (os.path.realpath(file_path), os.path.realpath(cwd)),
    ):
        try:
            rel = os.path.relpath(target, root).replace("\\", "/")
        except ValueError:
            rel = ""
        if rel and not rel.startswith("..") and not os.path.isabs(rel):
            return rel
    return file_path.replace("\\", "/")


def _module_importable_from_cwd(mod_name: str, src_file: str) -> bool:
    parts = mod_name.split(".")
    if not parts or not all(p.isidentifier() for p in parts):
        return False
    cwd = Path.cwd().resolve()
    target = Path(src_file).resolve()
    for depth in range(1, len(parts)):
        if not cwd.joinpath(*parts[:depth]).is_dir():
            return False
    mod_file = cwd.joinpath(*parts[:-1], f"{parts[-1]}.py")
    if mod_file.is_file() and mod_file.resolve() == target:
        return True
    pkg_init = cwd.joinpath(*parts, "__init__.py")
    return pkg_init.is_file() and pkg_init.resolve() == target


def _unittest_command(tc: unittest.TestCase, test_file: str | None) -> str:
    cls_name = type(tc).__qualname__
    method_name = getattr(tc, "_testMethodName", "")
    mod_name = type(tc).__module__
    k_expr = f"{cls_name}.{method_name}"

    if mod_name == "__main__":
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        spec_name = getattr(spec, "name", None)
        if spec_name:
            return f"python3 -m {_quote_cmd_arg(spec_name)} {_quote_cmd_arg(k_expr)}"
        script = test_file or (sys.argv[0] if sys.argv else "")
        if script:
            return f"python3 {_quote_cmd_arg(_replay_command_path(script))} {_quote_cmd_arg(k_expr)}"
        return f"python3 -m unittest {_quote_cmd_arg(tc.id())}"

    if test_file is None or _module_importable_from_cwd(mod_name, test_file):
        return f"python3 -m unittest {_quote_cmd_arg(tc.id())}"

    path = Path(os.path.abspath(test_file))
    mod_parts = mod_name.split(".")
    trimmed = path.parent if path.name == "__init__.py" else path
    start_path = (
        trimmed.parents[len(mod_parts) - 1]
        if len(trimmed.parts) > len(mod_parts)
        else path.parent
    )
    start_dir = _replay_command_path(str(start_path)) or "."
    # Leading '*' disables unittest's trailing '*' wildcard so sibling prefixes are not matched.
    return (
        f"python3 -m unittest discover -s {_quote_cmd_arg(start_dir)}"
        f" -p {_quote_cmd_arg(path.name)} -k {_quote_cmd_arg(f'*{tc.id()}')}"
    )


def _find_unittest_case(
    self_arg: Any = None,
    fn: Callable[..., Any] | None = None,
    *,
    require_outcome: bool = False,
) -> unittest.TestCase | None:
    def _matches(obj: Any) -> bool:
        if not isinstance(obj, unittest.TestCase):
            return False
        if require_outcome and getattr(obj, "_outcome", None) is None:
            return False
        return True

    if _matches(self_arg):
        return self_arg
    if fn is not None:
        bound_self = getattr(fn, "__self__", None)
        if _matches(bound_self):
            return bound_self
        closure = getattr(fn, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if _matches(val):
                    return val
    frame = inspect.currentframe()
    try:
        depth = 0
        while frame is not None and depth < 32:
            candidate = frame.f_locals.get("self")
            if _matches(candidate):
                return candidate
            frame = frame.f_back
            depth += 1
    finally:
        del frame
    return None


def _source_file_of(fn: Callable[..., Any]) -> str | None:
    try:
        path = inspect.getsourcefile(fn)
    except (TypeError, OSError):
        path = None
    if path is None:
        code = getattr(fn, "__code__", None)
        if code is not None and code.co_filename and not code.co_filename.startswith("<"):
            path = code.co_filename
    return path


def _strip_pytest_phase(current_test: str) -> str:
    text = current_test.strip()
    for suffix in (" (call)", " (setup)", " (teardown)"):
        if text.endswith(suffix):
            return text[: -len(suffix)].strip()
    return text


def _find_pytest_item(expected_nodeid: str) -> tuple[str, str] | None:
    frame = inspect.currentframe()
    try:
        depth = 0
        while frame is not None and depth < 48:
            f_locals = frame.f_locals
            for key in ("pyfuncitem", "item", "self"):
                obj = f_locals.get(key)
                if obj is None or getattr(obj, "nodeid", None) != expected_nodeid:
                    continue
                path = getattr(obj, "path", None)
                inv = getattr(getattr(obj, "config", None), "invocation_params", None)
                inv_dir = getattr(inv, "dir", None)
                if path is not None and inv_dir is not None:
                    return str(path), str(inv_dir)
            frame = frame.f_back
            depth += 1
    finally:
        del frame
    return None


def _pytest_runner_prefix(base_dir: str | None = None) -> str:
    main_mod = sys.modules.get("__main__")
    spec = getattr(main_mod, "__spec__", None)
    spec_name = getattr(spec, "name", None)
    if spec_name in ("pytest.__main__", "pytest"):
        return "python3 -m pytest"
    argv0 = (sys.argv[0] if sys.argv else "").replace("\\", "/")
    if (
        argv0.endswith("/pytest/__main__.py")
        or argv0.endswith("/pytest.py")
        or argv0 == "pytest/__main__.py"
    ):
        return "python3 -m pytest"
    if os.environ.get("PYTEST_XDIST_WORKER"):
        cwd_raw = os.getcwd() if base_dir is None else base_dir
        cwd_real = os.path.realpath(cwd_raw)
        for entry in sys.path:
            if not isinstance(entry, str):
                continue
            if entry in ("", ".") or entry == cwd_raw or os.path.realpath(entry) == cwd_real:
                return "python3 -m pytest"
    return "pytest"


def _pytest_command_file(
    file_part: str, item_info: tuple[str, str] | None = None
) -> str:
    if item_info is not None:
        return _replay_command_path(item_info[0], base=item_info[1])
    norm_part = file_part.replace("\\", "/")
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        candidate = base / norm_part
        if candidate.is_file():
            return _replay_command_path(str(candidate))
    return norm_part


def _detect_runner_defaults(
    fn: Callable[..., Any],
    self_arg: Any = None,
    *,
    env: Mapping[str, str | None] | None = None,
    from_decorator: bool = False,
) -> PropertyOptions:
    if env is None:
        pytest_current = os.environ.get("PYTEST_CURRENT_TEST")
    elif "PYTEST_CURRENT_TEST" in env:
        pytest_current = env.get("PYTEST_CURRENT_TEST")
    elif from_decorator:
        pytest_current = os.environ.get("PYTEST_CURRENT_TEST")
    else:
        pytest_current = None

    if pytest_current:
        nodeid = _strip_pytest_phase(pytest_current)
        item_info = _find_pytest_item(nodeid)
        prefix = _pytest_runner_prefix(item_info[1] if item_info is not None else None)
        if "::" in nodeid:
            file_part, rest = nodeid.split("::", 1)
            cmd_file = _pytest_command_file(file_part, item_info)
            cmd_nodeid = f"{cmd_file}::{rest}"
            return PropertyOptions(
                name=rest,
                test_id=rest,
                test_file=file_part,
                title=rest,
                test_command=f"{prefix} {_quote_cmd_arg(cmd_nodeid)}",
            )
        return PropertyOptions(
            name=nodeid,
            test_id=nodeid,
            title=nodeid,
            test_command=f"{prefix} {_quote_cmd_arg(nodeid)}",
        )

    detect_tc = (
        isinstance(self_arg, unittest.TestCase)
        or isinstance(getattr(fn, "__self__", None), unittest.TestCase)
        or env is None
        or from_decorator
    )
    tc = _find_unittest_case(self_arg, fn) if detect_tc else None
    if tc is not None:
        tc_id = tc.id()
        src_file = _source_file_of(type(tc)) or _source_file_of(fn)
        return PropertyOptions(
            name=tc_id,
            test_id=tc_id,
            test_file=src_file,
            title=tc_id,
            test_command=_unittest_command(tc, src_file),
        )

    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
    if not qual or "<lambda>" in qual:
        qual = None
    src_file = _source_file_of(fn)
    cmd = "pytest"
    if src_file is not None:
        rel = normalize_identity_file(src_file)
        cmd = f"python3 {_quote_cmd_arg(rel)}"
    return PropertyOptions(
        name=qual,
        test_id=qual,
        test_file=None,
        title=qual,
        test_command=cmd,
    )


@dataclass(frozen=True)
class PinnedExample:
    args: tuple[Any, ...]
    xfail: bool


@dataclass(frozen=True)
class _PropertySpec:
    gens: tuple[Gen[Any], ...]
    fn: Callable[..., Any]
    examples: tuple[PinnedExample, ...]
    base_options: PropertyOptions


def _copy_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    try:
        return copy.deepcopy(args)
    except Exception:
        return args


class _TrialSubtestResult(unittest.TestResult):
    """Trial-local TestResult isolating unittest subTest outcomes per PBT trial."""

    def __init__(self, skip_types: tuple[type[BaseException], ...]) -> None:
        super().__init__()
        self._skip_types = skip_types
        self.failure: BaseException | None = None
        self.skip: BaseException | None = None
        self.passed = 0
        self.skipped_count = 0
        self.rejected = False

    def addSubTest(self, test: Any, subtest: Any, err: Any) -> None:
        if err is None:
            self.passed += 1
            return
        exc = err[1]
        if isinstance(exc, self._skip_types):
            self.skipped_count += 1
            if self.skip is None:
                self.skip = exc
        elif isinstance(exc, FilterRejected):
            self.rejected = True
        elif self.failure is None:
            self.failure = exc

    def addSkip(self, test: Any, reason: str) -> None:
        self.skipped_count += 1
        if self.skip is None:
            self.skip = unittest.SkipTest(reason)


class _PropertyDriver:
    def __init__(
        self,
        spec: _PropertySpec,
        cfg: ResolvedRunConfig,
        coverage: list[tuple[str, float]],
        unittest_case: unittest.TestCase | None = None,
    ) -> None:
        self._spec = spec
        self._cfg = cfg
        raw_file = FailureFile(
            cfg.test_id, resolve_failure_dir(cfg.failure_dir, cfg.env_failure_dir)
        )
        self._file = ScopedFailureFile(raw_file, cfg.test_id, cfg.test_file)
        self._unittest_case = unittest_case
        self._kept: list[tuple[tuple[Any, ...], ChoiceSource | None, BaseException]] = []
        self._usage_error: BaseException | None = None
        self._drawn_failures = 0
        self._phase2_queue: list[FailureDbEntry] = []
        self._phase2_loaded = False
        self._retained_phase2: list[FailureDbEntry] = []
        self._had_complete_trial = False
        self._had_subtest_pass = False
        self._first_subtest_skip: BaseException | None = None
        self._t0 = time.perf_counter()
        core_profile = ProfileConfig(
            name=cfg.profile_name,
            max_runs=cfg.max_runs,
            target_steps=cfg.target_steps,
            max_shrink_trials=cfg.max_shrink_trials,
            max_shrink_stalls=cfg.max_shrink_stalls,
            slow_case_ms=cfg.slow_case_ms,
            total_generation_timeout_ms=cfg.total_generation_timeout_ms,
        )
        self._core_cfg = RunConfig(
            test_id=cfg.test_id,
            profile=core_profile,
            seed=cfg.seed,
            test_file=cfg.test_file,
            replay=cfg.replay_token,
            examples=tuple(ex.xfail for ex in spec.examples),
            coverage=tuple(coverage),
            suppressed=tuple(cfg.suppressed_checks),
            show_stats=cfg.show_stats,
        )

    def run(self) -> RunReport:
        __tracebackhide__ = True
        with PropertyRun(self._core_cfg) as run:
            while True:
                need = run.next()
                if isinstance(need, NeedDone):
                    return self._finish(need.result)
                if isinstance(need, NeedTrial):
                    self._handle_trial(run, need.case)
                elif isinstance(need, NeedLoadFailures):
                    entries = self._file.load()
                    if not self._phase2_loaded:
                        self._phase2_loaded = True
                        if entries:
                            for entry in entries:
                                if entry.test_id != self._cfg.test_id:
                                    continue
                                try:
                                    token_decode(entry.token)
                                except (TokenDecodeError, CoreError, ValueError):
                                    continue
                                self._phase2_queue.append(entry)
                    run.report_failures(entries)
                elif isinstance(need, NeedSaveFailures):
                    entries_to_save = list(need.entries)
                    retained_tokens: set[tuple[str, str]] = set()
                    if self._retained_phase2:
                        present = {(e.test_id, e.token) for e in entries_to_save}
                        for retained in self._retained_phase2:
                            key = (retained.test_id, retained.token)
                            retained_tokens.add(key)
                            if key not in present:
                                entries_to_save.append(retained)
                                present.add(key)
                    run.report_saved(
                        self._file.save(entries_to_save, retained_tokens=retained_tokens)
                    )
                elif isinstance(need, NeedTimestamp):
                    iso = (
                        datetime.now(timezone.utc)
                        .isoformat(timespec="milliseconds")
                        .replace("+00:00", "Z")
                    )
                    run.report_timestamp(iso)
                elif isinstance(need, NeedWarn):
                    sys.stderr.write(need.text.rstrip("\n") + "\n")
                    run.report_done()
                elif isinstance(need, NeedPrint):
                    sys.stdout.write(need.text.rstrip("\n") + "\n")
                    run.report_done()
                else:
                    raise RuntimeError(f"Unexpected core need: {need!r}")

    def _elapsed_ms(self) -> int:
        return max(0, int((time.perf_counter() - self._t0) * 1000))

    def _handle_trial(self, run: PropertyRun, case: Any) -> None:
        __tracebackhide__ = True
        started_ms = self._elapsed_ms()
        src: ChoiceSource | None = None
        pytest_failed, skip_types = _pytest_outcome_types()
        is_post_failure_replay = self._drawn_failures > 0 and isinstance(case, ReplayTrial)
        phase2_entry: FailureDbEntry | None = None
        if (
            self._cfg.replay_token is None
            and self._phase2_queue
            and isinstance(case, ReplayTrial)
            and case.fallback is None
            and self._drawn_failures == 0
        ):
            phase2_entry = self._phase2_queue.pop(0)
        if isinstance(case, ExampleTrial):
            args = self._spec.examples[case.index].args
            call_args = _copy_args(args)
        else:
            if isinstance(case, ExploreTrial):
                src = ChoiceSource.for_exploration(
                    PrngStream(case.seed, case.words, case.next_state),
                    bias_enabled=True,
                )
            elif isinstance(case, ReplayTrial):
                fb = None if case.fallback is None else PrngStream(case.fallback)
                src = ChoiceSource.for_replay(case.atoms, fallback=fb)
            else:
                raise RuntimeError(f"Unexpected trial case: {case!r}")
            try:
                args = draw_all_args(self._spec.gens, src)
            except FilterRejected:
                self._report_trial(run, src, None, OutcomeFiltered(), started_ms)
                return
            except DataTooLarge:
                self._report_trial(run, src, None, OutcomeTooLarge(), started_ms)
                return
            except skip_types:
                if is_post_failure_replay:
                    self._report_trial(run, src, None, OutcomeFiltered(), started_ms)
                    return
                raise
            except Exception as exc:
                if self._drawn_failures > 1:
                    self._report_trial(run, src, None, OutcomeFiltered(), started_ms)
                    return
                if isinstance(case, ExploreTrial) or case.fallback is not None:
                    cmd = format_env_command(
                        "PBT_SEED", str(self._cfg.seed), self._cfg.test_command
                    )
                    raise RuntimeError(
                        f"Generator raised: {_error_message(exc)}\n  Replay seed:      {cmd}"
                    ) from exc
                raise
            call_args = args

        cx = TrialContext()
        token = _AMBIENT_CONTEXT.set(cx)
        outcome_obj = (
            getattr(self._unittest_case, "_outcome", None)
            if self._unittest_case is not None
            else None
        )
        subtest_res: _TrialSubtestResult | None = None
        prev_result = prev_success = prev_expecting = None
        has_expecting = False
        if (
            outcome_obj is not None
            and getattr(outcome_obj, "result_supports_subtests", False)
            and getattr(outcome_obj, "result", None) is not None
        ):
            prev_result = outcome_obj.result
            prev_success = outcome_obj.success
            has_expecting = hasattr(outcome_obj, "expecting_failure")
            if has_expecting:
                prev_expecting = outcome_obj.expecting_failure
                outcome_obj.expecting_failure = False
            subtest_res = _TrialSubtestResult(skip_types)
            outcome_obj.result = subtest_res

        fail_types: tuple[type[BaseException], ...] = (
            (Exception, pytest_failed) if pytest_failed is not None else (Exception,)
        )
        caught: BaseException | None = None
        try:
            result = self._spec.fn(*call_args)
            _reject_unrunnable_return(result)
        except BaseException as exc:
            caught = exc
        finally:
            if subtest_res is not None and outcome_obj is not None:
                outcome_obj.result = prev_result
                outcome_obj.success = prev_success
                if has_expecting:
                    outcome_obj.expecting_failure = prev_expecting
            _AMBIENT_CONTEXT.reset(token)

        sub_fail = subtest_res.failure if subtest_res is not None else None
        usage_exc = (
            caught
            if isinstance(caught, UsageError)
            else (sub_fail if isinstance(sub_fail, UsageError) else None)
        )
        direct_fail = (
            caught
            if caught is not None
            and isinstance(caught, fail_types)
            and not isinstance(caught, (FilterRejected, *skip_types))
            else None
        )
        fail_exc = sub_fail if sub_fail is not None else direct_fail
        direct_skip = (
            caught
            if caught is not None and isinstance(caught, skip_types)
            else None
        )

        if usage_exc is not None:
            self._usage_error = usage_exc
            outcome: Any = OutcomeUsage(_error_message(usage_exc))
        elif caught is not None and not isinstance(
            caught, (*fail_types, *skip_types, FilterRejected)
        ):
            raise caught
        elif fail_exc is not None:
            if src is not None:
                self._drawn_failures += 1
            handle = len(self._kept)
            self._kept.append((args, src, fail_exc))
            outcome = OutcomeFailed(
                origin=extract_failure_origin(fail_exc, self._cfg.property_id),
                message=_error_message(fail_exc),
                value=handle,
            )
        elif isinstance(caught, FilterRejected) or (
            caught is None and subtest_res is not None and subtest_res.rejected
        ):
            outcome = OutcomeRejected()
        elif direct_skip is not None:
            if is_post_failure_replay:
                outcome = OutcomeRejected()
            else:
                raise direct_skip
        elif subtest_res is not None and subtest_res.skipped_count > 0:
            if self._first_subtest_skip is None:
                self._first_subtest_skip = subtest_res.skip
            if subtest_res.passed > 0:
                self._had_subtest_pass = True
            if self._cfg.replay_token is not None:
                reason = (
                    _error_message(subtest_res.skip)
                    if subtest_res.skip is not None
                    else "subTest skipped"
                )
                msg = (
                    f"incomplete replay: a subTest group was skipped ({reason}); "
                    "cannot verify replay passed"
                )
                self._usage_error = UsageError(msg)
                outcome = OutcomeUsage(msg)
            elif is_post_failure_replay:
                outcome = OutcomeRejected()
            else:
                if phase2_entry is not None:
                    self._retained_phase2.append(phase2_entry)
                outcome = OutcomePassed()
        else:
            self._had_complete_trial = True
            outcome = OutcomePassed()

        self._report_trial(run, src, cx, outcome, started_ms)

    def _report_trial(
        self,
        run: PropertyRun,
        src: ChoiceSource | None,
        cx: TrialContext | None,
        outcome: Any,
        started_ms: int,
    ) -> None:
        __tracebackhide__ = True
        send_tape = src is not None and not (
            src.is_exploring
            and isinstance(outcome, OutcomePassed)
            and (cx is None or not cx.targets)
        )
        run.report_trial(
            TrialReport(
                outcome=outcome,
                words=src.words() if send_tape else (),
                spans=src.spans() if send_tape else (),
                labels=src.labels if src is not None else (),
                events=cx.events if cx is not None else (),
                targets=cx.targets if cx is not None else (),
                started_ms=started_ms,
                ended_ms=self._elapsed_ms(),
            )
        )

    def _given_args(
        self, entry: tuple[tuple[Any, ...], ChoiceSource | None, BaseException]
    ) -> tuple[Any, ...]:
        args, src, _ = entry
        if src is None:
            return args
        try:
            orig_words = src.words()
            again = ChoiceSource.for_replay(orig_words)
            redrawn = draw_all_args(self._spec.gens, again)
            return redrawn if same_choices(orig_words, again.words()) else args
        except Exception:
            return args

    def _finish(self, result: RunResult) -> RunReport:
        __tracebackhide__ = True
        coverage = tuple(result.coverage)
        never_hit = tuple(c.label for c in coverage if c.runs == 0)
        report = RunReport(
            status="passed",
            seed=result.seed,
            runs=result.runs,
            rejected=result.rejected,
            statistics=tuple(result.statistics),
            targets=tuple(result.targets),
            coverage=coverage,
            never_hit=never_hit,
            failure=None,
        )
        if result.failure is None:
            if (
                not self._had_complete_trial
                and not self._had_subtest_pass
                and self._first_subtest_skip is not None
            ):
                raise self._first_subtest_skip
            return report

        f = result.failure
        if f.kind == "usage":
            if f.label == "InvalidReplayToken":
                raise TokenDecodeError(f.message)
            if self._usage_error is not None:
                raise self._usage_error
            raise UsageError(f.message)

        cfg = self._cfg
        kept = None if f.value is None else self._kept[f.value]
        example_args = (
            None if f.example is None else self._spec.examples[f.example].args
        )
        minimal_args = (
            example_args if kept is None else self._given_args(kept)
        )
        stats_table = (
            f.stats_table.rstrip("\n") if f.stats_table is not None else None
        )

        if f.kind == "health":
            message = (
                f"Explicit xfail_example #{f.example + 1} passed unexpectedly"
                if f.label == "UnexpectedPass" and f.example is not None
                else f.message
            )
            details = FailureReportDetails(
                test_name=cfg.test_name,
                property_id=f.origin.property if f.origin is not None else cfg.property_id,
                property_title=cfg.property_title,
                verdict_label=f.label,
                seed=f.seed,
                test_command=cfg.test_command,
                minimal_args=minimal_args,
                failure_cause_message=message,
                saved_path=f.saved_to,
                token=f.token,
                statistics_table=stats_table,
                max_value_chars=cfg.max_value_chars,
            )
            err: PropertyError = HealthCheckError(f.label, details)
        else:
            shrunk = f.example is None and cfg.replay_token is None
            cause_msg = (
                f"Explicit example #{f.example + 1} failed: {f.message}"
                if f.example is not None
                else f.message
            )
            secondary = tuple(
                SecondaryFailureSummary(
                    origin=sec.origin,
                    minimal_args=self._given_args(self._kept[sec.value]),
                    token=sec.token,
                    error_message=sec.message,
                )
                for sec in f.secondary
            )
            details = FailureReportDetails(
                test_name=cfg.test_name,
                property_id=f.origin.property if f.origin is not None else cfg.property_id,
                property_title=cfg.property_title,
                verdict_label=f.label,
                seed=f.seed,
                test_command=cfg.test_command,
                initial_atoms=f.initial_atoms if shrunk else None,
                minimal_atoms=f.minimal_atoms if shrunk else None,
                shrink_trials=f.shrink_trials if shrunk else None,
                shrink_elapsed_sec=(f.shrink_elapsed_ms / 1000.0) if shrunk else None,
                minimal_args=minimal_args,
                failure_cause_message=cause_msg,
                secondary_failures=secondary,
                saved_path=f.saved_to,
                token=f.token,
                statistics_table=stats_table,
                max_value_chars=cfg.max_value_chars,
            )
            origin = f.origin or FailureOrigin(
                property=cfg.property_id,
                operator="assertion",
                verdict="assertionFailed",
            )
            err = PropertyFailureError(origin, details)

        err.report = RunReport(
            status="failed",
            seed=report.seed,
            runs=report.runs,
            rejected=report.rejected,
            statistics=report.statistics,
            targets=report.targets,
            coverage=report.coverage,
            never_hit=report.never_hit,
            failure=failure_summary(err),
        )
        cause = None if kept is None else kept[2]
        if cause is not None:
            raise err from cause
        raise err


def _build_options(**kwargs: Any) -> PropertyOptions:
    slow_case_ms = kwargs.pop("slow_case_ms", UNSET)
    suppress = kwargs.pop("suppress_health_checks", None)
    if suppress is not None:
        suppress = tuple(suppress)
    cover_raw = kwargs.pop("cover", None)
    cover = None if cover_raw is None else dict(cover_raw)
    return PropertyOptions(
        slow_case_ms=slow_case_ms,
        suppress_health_checks=suppress,
        cover=cover,
        **kwargs,
    )


def _resolve_call_options(
    options: PropertyOptions | None, kwargs: dict[str, Any]
) -> PropertyOptions:
    if options is None:
        return _build_options(**kwargs)
    if not kwargs:
        return options
    return merge_options(options, _build_options(**kwargs))


class Property:
    def __init__(
        self,
        gens: Sequence[Gen[Any]],
        fn: Callable[..., Any],
        *,
        examples: Sequence[PinnedExample] = (),
        options: PropertyOptions | None = None,
    ) -> None:
        if not gens:
            raise TypeError("Property requires at least one Gen instance")
        for i, g in enumerate(gens):
            if not isinstance(g, Gen):
                raise TypeError(f"Generator argument {i} must be a Gen instance, got {type(g).__name__}")
        if not callable(fn):
            raise TypeError("Property callback must be callable")
        self._gens = tuple(gens)
        self._fn = fn
        self._examples = tuple(examples)
        self._options = options if options is not None else PropertyOptions()

    def example(self, *values: Any) -> Property:
        if len(values) != len(self._gens):
            raise TypeError(
                f"Property.example expects {len(self._gens)} argument(s) matching its generators, got {len(values)}"
            )
        return Property(
            self._gens,
            self._fn,
            examples=self._examples + (PinnedExample(args=tuple(values), xfail=False),),
            options=self._options,
        )

    def xfail_example(self, *values: Any) -> Property:
        if len(values) != len(self._gens):
            raise TypeError(
                f"Property.xfail_example expects {len(self._gens)} argument(s) matching its generators, got {len(values)}"
            )
        return Property(
            self._gens,
            self._fn,
            examples=self._examples + (PinnedExample(args=tuple(values), xfail=True),),
            options=self._options,
        )

    def cover(self, label: str, min_percent: int | float) -> Property:
        new_cover = dict(self._options.cover or {})
        new_cover[label] = float(min_percent)
        validate_coverage(new_cover)
        return Property(
            self._gens,
            self._fn,
            examples=self._examples,
            options=merge_options(self._options, PropertyOptions(cover=new_cover)),
        )

    def with_options(self, options: PropertyOptions | None = None, **kwargs: Any) -> Property:
        override = _resolve_call_options(options, kwargs)
        if override.cover is not None:
            validate_coverage(override.cover)
        return Property(
            self._gens,
            self._fn,
            examples=self._examples,
            options=merge_options(self._options, override),
        )

    def check(
        self,
        options: PropertyOptions | None = None,
        *,
        _runner_defaults: PropertyOptions | None = None,
        _unittest_case: unittest.TestCase | None = None,
        **kwargs: Any,
    ) -> RunReport:
        __tracebackhide__ = True
        _validate_property_callable(self._fn)
        call_opts = _resolve_call_options(options, kwargs)
        user_opts = merge_options(self._options, call_opts)
        defaults = (
            _runner_defaults
            if _runner_defaults is not None
            else _detect_runner_defaults(
                self._fn,
                env=user_opts.env,
                from_decorator=False,
            )
        )
        # If the user explicitly supplied name without test_id, don't let a runner default test_id win.
        if user_opts.name is not None and user_opts.test_id is None:
            user_opts = merge_options(user_opts, PropertyOptions(test_id=user_opts.name))
        merged = merge_options(defaults, user_opts)
        cfg = resolve_run_config(merged)
        if cfg.replay_token is not None and cfg.replay_from_env:
            claim_replay_token(cfg.replay_token, cfg.test_id, cfg.test_file)
        coverage = validate_coverage(merged.cover)
        active_tc = (
            _unittest_case
            if _unittest_case is not None
            else _find_unittest_case(fn=self._fn, require_outcome=True)
        )
        spec = _PropertySpec(
            gens=self._gens,
            fn=self._fn,
            examples=self._examples,
            base_options=merged,
        )
        return _PropertyDriver(spec, cfg, coverage, unittest_case=active_tc).run()

    run = check


_META_ATTR = "_tear_pbt_meta"


@dataclass
class _DecoratorMeta:
    examples: list[tuple[tuple[Any, ...], dict[str, Any], bool]]
    covers: list[tuple[str, float]]
    options: PropertyOptions


def _get_or_create_meta(fn: Any) -> _DecoratorMeta:
    meta = getattr(fn, _META_ATTR, None)
    if meta is None:
        meta = _DecoratorMeta(examples=[], covers=[], options=PropertyOptions())
        setattr(fn, _META_ATTR, meta)
    return meta


def example(*args: Any, **kwargs: Any) -> Callable[[Any], Any]:
    def decorator(fn: Any) -> Any:
        meta = _get_or_create_meta(fn)
        meta.examples.insert(0, (args, kwargs, False))
        return fn

    return decorator


def xfail_example(*args: Any, **kwargs: Any) -> Callable[[Any], Any]:
    def decorator(fn: Any) -> Any:
        meta = _get_or_create_meta(fn)
        meta.examples.insert(0, (args, kwargs, True))
        return fn

    return decorator


def cover(label: str, min_percent: int | float) -> Callable[[Any], Any]:
    validate_coverage([(label, min_percent)])

    def decorator(fn: Any) -> Any:
        meta = _get_or_create_meta(fn)
        meta.covers.insert(0, (label, float(min_percent)))
        return fn

    return decorator


def settings(options: PropertyOptions | None = None, **kwargs: Any) -> Callable[[Any], Any]:
    opts = _resolve_call_options(options, kwargs)
    if opts.cover is not None:
        validate_coverage(opts.cover)

    def decorator(fn: Any) -> Any:
        meta = _get_or_create_meta(fn)
        meta.options = merge_options(meta.options, opts)
        return fn

    return decorator


def _make_decorated_test(
    fn: Callable[..., Any],
    pos_gens: tuple[Gen[Any], ...],
    kw_gens: dict[str, Gen[Any]],
    decorator_options: PropertyOptions,
) -> Callable[..., None]:
    if not pos_gens and not kw_gens:
        raise TypeError("property/given decorator requires at least one Gen instance")
    for i, g in enumerate(pos_gens):
        if not isinstance(g, Gen):
            raise TypeError(f"Generator argument {i} must be a Gen instance, got {type(g).__name__}")
    for name, g in kw_gens.items():
        if not isinstance(g, Gen):
            raise TypeError(f"Generator keyword '{name}' must be a Gen instance, got {type(g).__name__}")

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    kw_names = tuple(kw_gens.keys())
    all_gens = pos_gens + tuple(kw_gens[k] for k in kw_names)

    remaining: list[inspect.Parameter] = [
        p for p in params if p.name not in kw_gens
    ]
    pos_bound_params: tuple[inspect.Parameter, ...] = ()
    if pos_gens:
        if len(remaining) < len(pos_gens):
            raise TypeError(
                f"Function {fn.__name__!r} does not accept {len(pos_gens)} positional generated argument(s)"
            )
        split_at = len(remaining) - len(pos_gens)
        pos_bound_params = tuple(remaining[split_at:])
        remaining = remaining[:split_at]

    new_sig = sig.replace(parameters=remaining)
    all_pos_accept_kw = all(
        p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for p in pos_bound_params
    )
    pos_param_names = tuple(p.name for p in pos_bound_params)

    def _build_pinned(meta: _DecoratorMeta) -> list[PinnedExample]:
        __tracebackhide__ = True
        pinned: list[PinnedExample] = []
        for ex_args, ex_kwargs, is_xfail in meta.examples:
            if kw_names:
                ordered_kw = tuple(ex_kwargs[k] for k in kw_names)
                if len(ex_args) != len(pos_gens) or set(ex_kwargs.keys()) != set(kw_names):
                    raise TypeError(
                        f"example() for {fn.__name__!r} must match generators "
                        f"({len(pos_gens)} positional, keywords {list(kw_names)})"
                    )
                pinned.append(PinnedExample(args=ex_args + ordered_kw, xfail=is_xfail))
            else:
                if ex_kwargs or len(ex_args) != len(pos_gens):
                    raise TypeError(
                        f"example() for {fn.__name__!r} expects {len(pos_gens)} positional argument(s)"
                    )
                pinned.append(PinnedExample(args=ex_args, xfail=is_xfail))
        return pinned

    @functools.wraps(fn)
    def wrapper(*outer_args: Any, **outer_kwargs: Any) -> None:
        __tracebackhide__ = True
        _validate_property_callable(fn)
        meta = _get_or_create_meta(wrapper)
        merged_opts = merge_options(decorator_options, meta.options)
        if meta.covers:
            cover_map = dict(merged_opts.cover or {})
            for lbl, pct in meta.covers:
                cover_map[lbl] = pct
            merged_opts = merge_options(merged_opts, PropertyOptions(cover=cover_map))
        if merged_opts.env is not None:
            ambient_replay = (os.environ.get("PBT_REPLAY") or "").strip()
            existing_replay = (merged_opts.env.get("PBT_REPLAY") or "").strip()
            if ambient_replay and not existing_replay:
                merged_opts = merge_options(
                    merged_opts,
                    PropertyOptions(env={**merged_opts.env, "PBT_REPLAY": ambient_replay}),
                )

        pinned = _build_pinned(meta)
        self_arg = outer_args[0] if outer_args else None
        runner_defaults = _detect_runner_defaults(
            fn,
            self_arg=self_arg,
            env=merged_opts.env,
            from_decorator=True,
        )

        n_pos = len(pos_gens)

        def invoke(*drawn: Any) -> Any:
            __tracebackhide__ = True
            drawn_pos = drawn[:n_pos]
            drawn_kw = dict(zip(kw_names, drawn[n_pos:]))
            if all_pos_accept_kw:
                merged_kw = {
                    **outer_kwargs,
                    **dict(zip(pos_param_names, drawn_pos)),
                    **drawn_kw,
                }
                return fn(*outer_args, **merged_kw)
            merged_kw = {**outer_kwargs, **drawn_kw}
            return fn(*outer_args, *drawn_pos, **merged_kw)

        prop = Property(
            all_gens,
            invoke,
            examples=pinned,
            options=merged_opts,
        )
        active_tc = (
            self_arg
            if isinstance(self_arg, unittest.TestCase)
            and getattr(self_arg, "_outcome", None) is not None
            else None
        )
        wrapper.last_report = prop.check(
            _runner_defaults=runner_defaults,
            _unittest_case=active_tc,
        )

    inner_meta = getattr(fn, _META_ATTR, None)
    if inner_meta is not None:
        copied = _DecoratorMeta(
            examples=list(inner_meta.examples),
            covers=list(inner_meta.covers),
            options=inner_meta.options,
        )
        setattr(wrapper, _META_ATTR, copied)

    wrapper.__signature__ = new_sig  # type: ignore[attr-defined]
    wrapper.last_report = None  # type: ignore[attr-defined]
    return wrapper


def given(*gens: Gen[Any], **kw_gens: Gen[Any]) -> Callable[[Callable[..., Any]], Callable[..., None]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., None]:
        return _make_decorated_test(fn, gens, kw_gens, PropertyOptions())

    return decorator


def property(*args: Any, **kw_gens: Gen[Any]) -> Any:
    if not kw_gens and len(args) >= 2 and callable(args[-1]) and not isinstance(args[-1], Gen):
        return Property(args[:-1], args[-1])
    return given(*args, **kw_gens)


def check(*args: Any, **kwargs: Any) -> RunReport:
    __tracebackhide__ = True
    if not args:
        raise TypeError("check() requires a Property or at least one Gen and a callback")
    if isinstance(args[0], Property):
        if len(args) != 1:
            raise TypeError("check(prop, **options) takes a single positional Property argument")
        return args[0].check(**kwargs)
    if len(args) < 2 or not callable(args[-1]) or isinstance(args[-1], Gen):
        raise TypeError("check(*gens, fn, **options) requires at least one Gen and a callback")
    prop = Property(args[:-1], args[-1])
    return prop.check(**kwargs)
