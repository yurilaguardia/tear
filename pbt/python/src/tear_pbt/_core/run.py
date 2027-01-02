from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .codec import Reader, Writer, sanitize_utf8
from .lib import CoreLib, get_core
from .types import (
    HEALTH_CHECKS,
    CoreError,
    CoreFailure,
    CoverageEntry,
    ExampleTrial,
    ExploreTrial,
    FailureDbEntry,
    Need,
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
    ReplayTrial,
    Reply,
    ReplyDone,
    ReplyFailures,
    ReplySaved,
    ReplyTimestamp,
    ReplyTrial,
    RunConfig,
    RunResult,
    SecondaryFailure,
    StatisticsEntry,
    TargetBest,
    TrialReport,
    assert_u32,
    assert_u64,
)

_HEALTH_CHECK_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(HEALTH_CHECKS)}
_FAILURE_KINDS: tuple[Literal["property", "health", "usage"], ...] = ("property", "health", "usage")


def _read_entries(r: Reader) -> list[FailureDbEntry]:
    n = r.count()
    out: list[FailureDbEntry] = []
    for _ in range(n):
        out.append(
            FailureDbEntry(
                test_id=r.str(),
                origin=r.origin(),
                token=r.str(),
                flaky=r.bool(),
                recorded_at=r.str(),
            )
        )
    return out


def _read_result(r: Reader) -> RunResult:
    seed = r.u64()
    runs = r.count()
    rejected = r.count()
    statistics = [
        StatisticsEntry(category=r.str(), tag=r.str(), runs=r.count(), hits=r.count())
        for _ in range(r.count())
    ]
    targets = [TargetBest(label=r.str(), score=r.f64()) for _ in range(r.count())]
    coverage = [
        CoverageEntry(
            label=r.str(),
            min_percent=r.f64(),
            runs=r.count(),
            percent=r.f64(),
            status=r.str(),
        )
        for _ in range(r.count())
    ]
    failure: CoreFailure | None = None
    if r.bool():
        kind_raw = r.u8()
        if kind_raw >= len(_FAILURE_KINDS):
            raise CoreError(f"unknown failure kind {kind_raw}")
        kind = _FAILURE_KINDS[kind_raw]
        example = r.opt_u32()
        label = r.str()
        message = r.str()
        fseed = r.u64()
        origin = r.origin() if r.bool() else None
        value = r.opt_u32()
        initial_atoms = r.count()
        minimal_atoms = r.count()
        shrink_trials = r.count()
        shrink_elapsed_ms = r.u64()
        token = r.opt_str()
        secondary = [
            SecondaryFailure(
                origin=r.origin(),
                message=r.str(),
                value=r.u32(),
                token=r.str(),
            )
            for _ in range(r.count())
        ]
        saved_to = r.opt_str()
        stats_table = r.opt_str()
        failure = CoreFailure(
            kind=kind,
            example=example,
            label=label,
            message=message,
            seed=fseed,
            origin=origin,
            value=value,
            initial_atoms=initial_atoms,
            minimal_atoms=minimal_atoms,
            shrink_trials=shrink_trials,
            shrink_elapsed_ms=shrink_elapsed_ms,
            token=token,
            secondary=secondary,
            saved_to=saved_to,
            stats_table=stats_table,
        )
    return RunResult(
        seed=seed,
        runs=runs,
        rejected=rejected,
        statistics=statistics,
        targets=targets,
        coverage=coverage,
        failure=failure,
    )


class PropertyRun:
    __slots__ = ("_core", "_handle")

    def __init__(self, config: RunConfig, *, _core: CoreLib | None = None) -> None:
        self._handle: int = 0
        self._core: CoreLib = get_core() if _core is None else _core

        p = config.profile
        assert_u32(p.max_runs, "profile.max_runs")
        assert_u32(p.target_steps, "profile.target_steps")
        assert_u32(p.max_shrink_trials, "profile.max_shrink_trials")
        assert_u32(p.max_shrink_stalls, "profile.max_shrink_stalls")
        assert_u64(config.seed, "config.seed")

        w = Writer()
        w.str(sanitize_utf8(config.test_id))
        w.opt_str(None if config.test_file is None else sanitize_utf8(config.test_file))
        w.str(sanitize_utf8(p.name))
        w.u32(p.max_runs)
        w.u32(p.target_steps)
        w.u32(p.max_shrink_trials)
        w.u32(p.max_shrink_stalls)
        w.opt_u64(None if p.slow_case_ms is None else max(0, int(p.slow_case_ms)))
        w.opt_u64(
            None
            if p.total_generation_timeout_ms is None
            else max(0, int(p.total_generation_timeout_ms))
        )
        w.u64(config.seed)
        w.opt_str(config.replay)
        w.count(len(config.examples))
        for xfail in config.examples:
            w.bool(bool(xfail))
        w.count(len(config.coverage))
        for label, pct in config.coverage:
            w.str(label)
            w.f64(pct)

        suppressed_codes: list[int] = []
        for code in config.suppressed:
            if code not in _HEALTH_CHECK_INDEX:
                raise CoreError(f"unknown health check {code!r}")
            suppressed_codes.append(_HEALTH_CHECK_INDEX[code])
        w.count(len(suppressed_codes))
        for idx in suppressed_codes:
            w.u8(idx)
        w.bool(bool(config.show_stats))

        msg = w.buffer()
        self._core.send(msg)
        self._handle = self._core.check_handle(self._core.raw.tear_pbt_run_new(len(msg)))

    def __enter__(self) -> PropertyRun:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if self._handle != 0:
            self._core.raw.tear_pbt_run_free(self._handle)
            self._handle = 0

    def next(self) -> Need:
        tag = self._core.check(self._core.raw.tear_pbt_run_next(self._handle))
        words, r = self._core.receive()
        if tag == 0:
            self.close()
            return NeedDone(result=_read_result(r))
        if tag == 1:
            kind = r.u8()
            if kind == 0:
                return NeedTrial(case=ExampleTrial(index=r.count()))
            if kind == 1:
                seed = r.u64()
                next_state = r.u64()
                return NeedTrial(case=ExploreTrial(seed=seed, words=words, next_state=next_state))
            if kind == 2:
                has_fallback = r.bool()
                state = r.u64()
                return NeedTrial(case=ReplayTrial(atoms=words, fallback=state if has_fallback else None))
            raise CoreError(f"unknown trial kind {kind}")
        if tag == 2:
            return NeedLoadFailures()
        if tag == 3:
            return NeedSaveFailures(entries=_read_entries(r))
        if tag == 4:
            return NeedTimestamp()
        if tag == 5:
            return NeedWarn(text=r.str())
        if tag == 6:
            return NeedPrint(text=r.str())
        raise CoreError(f"unknown need tag {tag}")

    def report(self, reply: Reply) -> None:
        if isinstance(reply, ReplyTrial):
            self.report_trial(reply.trial)
        elif isinstance(reply, ReplyFailures):
            self.report_failures(reply.entries)
        elif isinstance(reply, ReplySaved):
            self.report_saved(reply.path)
        elif isinstance(reply, ReplyTimestamp):
            self.report_timestamp(reply.iso)
        elif isinstance(reply, ReplyDone):
            self.report_done()
        else:
            raise CoreError(f"unexpected reply type: {type(reply).__name__}")

    def report_trial(self, trial: TrialReport) -> None:
        w = Writer()
        outcome = trial.outcome
        if isinstance(outcome, OutcomePassed):
            w.u8(0)
        elif isinstance(outcome, OutcomeRejected):
            w.u8(1)
        elif isinstance(outcome, OutcomeUsage):
            w.u8(2).str(sanitize_utf8(outcome.message))
        elif isinstance(outcome, OutcomeFailed):
            w.u8(3)
            w.str(sanitize_utf8(outcome.origin.property))
            w.str(sanitize_utf8(outcome.origin.operator))
            w.str(sanitize_utf8(outcome.origin.verdict))
            w.str(sanitize_utf8(outcome.message)).u32(outcome.value)
        elif isinstance(outcome, OutcomeFiltered):
            w.u8(4)
        elif isinstance(outcome, OutcomeTooLarge):
            w.u8(5)
        else:
            raise CoreError(f"unexpected outcome type: {type(outcome).__name__}")

        w.spans(trial.spans)
        w.count(len(trial.labels))
        for label in trial.labels:
            w.str(sanitize_utf8(label))
        w.count(len(trial.events))
        for category, tag in trial.events:
            w.str(sanitize_utf8(category)).str(sanitize_utf8(tag))
        w.count(len(trial.targets))
        for label, score in trial.targets:
            w.str(sanitize_utf8(label)).f64(score)
        w.u64(max(0, int(trial.started_ms)))
        w.u64(max(0, int(trial.ended_ms)))

        msg = w.buffer()
        word_count = self._core.send(msg, trial.words)
        self._core.check(self._core.raw.tear_pbt_run_report(self._handle, word_count, len(msg)))

    def report_failures(self, entries: Sequence[FailureDbEntry] | None) -> None:
        w = Writer()
        if entries is None:
            w.bool(False)
        else:
            w.bool(True)
            w.count(len(entries))
            for e in entries:
                w.str(e.test_id).origin(e.origin).str(e.token).bool(bool(e.flaky)).str(e.recorded_at)
        self._report_msg(w)

    def report_saved(self, path: str | None) -> None:
        self._report_msg(Writer().opt_str(None if path is None else sanitize_utf8(path)))

    def report_timestamp(self, iso: str) -> None:
        self._report_msg(Writer().str(iso))

    def report_done(self) -> None:
        self._report_msg(Writer())

    def _report_msg(self, w: Writer) -> None:
        msg = w.buffer()
        self._core.send(msg)
        self._core.check(self._core.raw.tear_pbt_run_report(self._handle, 0, len(msg)))
