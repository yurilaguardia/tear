from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from .codec import Writer
from .lib import CoreLib, get_core
from .types import FailureOrigin, PlainTape, Span, assert_u32, assert_u64

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ShrinkSecondary:
    origin: FailureOrigin
    value: int
    tape: PlainTape


@dataclass(frozen=True, slots=True)
class ShrinkDone:
    best_tape: PlainTape
    best_value: int
    trials: int
    secondary: list[ShrinkSecondary]


@dataclass(frozen=True, slots=True)
class ShrinkOutcome(Generic[T]):
    best_tape: PlainTape
    best_value: T
    trials: int
    secondary: list[tuple[FailureOrigin, T, PlainTape]]


class ShrinkSession:
    __slots__ = ("_core", "_handle")

    def __init__(
        self,
        tape: PlainTape | Sequence[int],
        spans: Sequence[Span],
        origin: FailureOrigin,
        value_handle: int,
        max_trials: int,
        max_stalls: int = 200,
        *,
        _core: CoreLib | None = None,
    ) -> None:
        self._handle: int = 0
        self._core: CoreLib = get_core() if _core is None else _core
        assert_u32(value_handle, "value_handle")
        assert_u32(max_trials, "max_trials")
        assert_u32(max_stalls, "max_stalls")

        if isinstance(tape, PlainTape):
            words = tape.words()
            span_list = tape.spans if len(spans) == 0 else spans
        else:
            words = tape
            span_list = spans

        w = Writer()
        w.spans(span_list)
        w.origin(origin)
        w.u32(value_handle)
        w.count(max_trials)
        w.count(max_stalls)

        msg = w.buffer()
        word_count = self._core.send(msg, words)
        self._handle = self._core.check_handle(self._core.raw.tear_pbt_shrink_new(word_count, len(msg)))

    def __enter__(self) -> ShrinkSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if self._handle != 0:
            self._core.raw.tear_pbt_shrink_free(self._handle)
            self._handle = 0

    def next(self) -> tuple[int, ...] | ShrinkDone:
        tag = self._core.check(self._core.raw.tear_pbt_shrink_next(self._handle))
        words, r = self._core.receive()
        if tag == 1:
            return words
        self.close()
        best_tape = r.inline_tape()
        best_value = r.u32()
        trials = r.count()
        secondary = [
            ShrinkSecondary(origin=r.origin(), value=r.u32(), tape=r.inline_tape())
            for _ in range(r.count())
        ]
        return ShrinkDone(
            best_tape=best_tape,
            best_value=best_value,
            trials=trials,
            secondary=secondary,
        )

    def report(
        self,
        words: Sequence[int],
        spans: Sequence[Span],
        failed: tuple[FailureOrigin, int] | None = None,
    ) -> None:
        w = Writer()
        w.spans(spans)
        if failed is None:
            w.bool(False)
        else:
            origin, value_handle = failed
            w.bool(True).origin(origin).u32(value_handle)
        msg = w.buffer()
        word_count = self._core.send(msg, words)
        self._core.check(self._core.raw.tear_pbt_shrink_report(self._handle, word_count, len(msg)))


def shrink_with_core(
    tape: PlainTape,
    value: T,
    origin: FailureOrigin,
    max_trials: int,
    evaluate: Callable[[tuple[int, ...]], tuple[FailureOrigin | None, Sequence[int], Sequence[Span], T]],
    max_stalls: int = 200,
) -> ShrinkOutcome[T]:
    values: list[T] = [value]
    with ShrinkSession(tape, tape.spans, origin, 0, max_trials, max_stalls) as session:
        while True:
            step = session.next()
            if isinstance(step, ShrinkDone):
                return ShrinkOutcome(
                    best_tape=step.best_tape,
                    best_value=values[step.best_value],
                    trials=step.trials,
                    secondary=[(s.origin, values[s.value], s.tape) for s in step.secondary],
                )
            cand_origin, eff_words, eff_spans, cand_value = evaluate(step)
            if cand_origin is not None:
                handle = len(values)
                values.append(cand_value)
                session.report(eff_words, eff_spans, (cand_origin, handle))
            else:
                session.report(eff_words, eff_spans, None)


@dataclass(frozen=True, slots=True)
class ArchiveProposalSkipped:
    label: str


@dataclass(frozen=True, slots=True)
class ArchiveProposalCandidate:
    label: str
    atoms: tuple[int, ...]
    fallback_state: int
    mut_seed: int


ArchiveProposal = ArchiveProposalSkipped | ArchiveProposalCandidate | None


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    label: str
    score: float
    tape: PlainTape


class TargetArchive:
    __slots__ = ("_core", "_handle")

    def __init__(self, *, _core: CoreLib | None = None) -> None:
        self._handle: int = 0
        self._core: CoreLib = get_core() if _core is None else _core
        self._handle = self._core.check_handle(self._core.raw.tear_pbt_archive_new())

    def __enter__(self) -> TargetArchive:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if self._handle != 0:
            self._core.raw.tear_pbt_archive_free(self._handle)
            self._handle = 0

    def merge(
        self,
        words: Sequence[int],
        spans: Sequence[Span],
        seed: int,
        scores: Mapping[str, float],
    ) -> list[str]:
        assert_u64(seed, "seed")
        w = Writer()
        w.spans(spans)
        w.u64(seed)
        w.count(len(scores))
        for label, score in scores.items():
            w.str(label).f64(score)
        msg = w.buffer()
        word_count = self._core.send(msg, words)
        self._core.check(self._core.raw.tear_pbt_archive_merge(self._handle, word_count, len(msg)))
        r = self._core.receive()[1]
        return [r.str() for _ in range(r.count())]

    def propose(self, master_seed: int, step: int) -> ArchiveProposal:
        assert_u64(master_seed, "master_seed")
        assert_u32(step, "step")
        tag = self._core.check(self._core.raw.tear_pbt_archive_propose(self._handle, master_seed, step))
        if tag == 0:
            return None
        words, r = self._core.receive()
        label = r.str()
        if tag == 1:
            return ArchiveProposalSkipped(label=label)
        fallback_state = r.u64()
        mut_seed = r.u64()
        return ArchiveProposalCandidate(
            label=label,
            atoms=words,
            fallback_state=fallback_state,
            mut_seed=mut_seed,
        )

    def best(self) -> list[ArchiveEntry]:
        self._core.check(self._core.raw.tear_pbt_archive_best(self._handle))
        r = self._core.receive()[1]
        return [
            ArchiveEntry(label=r.str(), score=r.f64(), tape=r.inline_tape())
            for _ in range(r.count())
        ]

    @property
    def is_empty(self) -> bool:
        return len(self.best()) == 0
