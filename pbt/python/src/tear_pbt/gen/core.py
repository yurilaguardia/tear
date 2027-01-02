from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar

from tear_pbt.source import ChoiceSource, FilterRejected, SpanKind

T = TypeVar("T")
U = TypeVar("U")

DrawFn = Callable[[ChoiceSource], T]


class Gen(Generic[T]):
    __slots__ = ("_draw",)

    def __init__(self, draw: DrawFn[T]) -> None:
        self._draw = draw

    def draw(self, source: ChoiceSource) -> T:
        return self._draw(source)

    def draw_arg(self, source: ChoiceSource) -> T:
        sp = source.begin_span(SpanKind.ARG)
        try:
            return self._draw(source)
        finally:
            source.end_span(sp)

    def map(self, fn: Callable[[T], U]) -> Gen[U]:
        draw_self = self._draw
        return Gen(lambda source: fn(draw_self(source)))

    def filter(self, predicate: Callable[[T], bool], max_tries: int = 16) -> Gen[T]:
        if isinstance(max_tries, bool) or not isinstance(max_tries, int) or max_tries < 1:
            raise ValueError(f"filter max_tries must be a positive integer, got {max_tries!r}")
        draw_self = self._draw

        def _draw(source: ChoiceSource) -> T:
            for _ in range(max_tries):
                mark = len(source.labels)
                sp = source.begin_span(SpanKind.ALT)
                try:
                    value = draw_self(source)
                finally:
                    source.end_span(sp)
                if predicate(value):
                    return value
                del source.labels[mark:]
            raise FilterRejected(f"filter predicate rejected all {max_tries} attempts")

        return Gen(_draw)

    def edges(self, enabled: bool) -> Gen[T]:
        draw_self = self._draw
        flag = bool(enabled)

        def _draw(source: ChoiceSource) -> T:
            prev = source.bias_enabled
            source.bias_enabled = flag and source.is_exploring
            try:
                return draw_self(source)
            finally:
                source.bias_enabled = prev

        return Gen(_draw)

    def label(self, name: str) -> Gen[T]:
        draw_self = self._draw

        def _draw(source: ChoiceSource) -> T:
            value = draw_self(source)
            source.labels.append(name)
            return value

        return Gen(_draw)

    def flat_map(self, fn: Callable[[T], Gen[U]]) -> Gen[U]:
        draw_self = self._draw

        def _draw(source: ChoiceSource) -> U:
            sp = source.begin_span(SpanKind.ALT)
            try:
                head = draw_self(source)
                next_gen = fn(head)
                return next_gen.draw(source)
            finally:
                source.end_span(sp)

        return Gen(_draw)

    def bind(self, fn: Callable[[T], Gen[U]]) -> Gen[U]:
        return self.flat_map(fn)


def draw_all_args(gens: Sequence[Gen[Any]], source: ChoiceSource) -> tuple[Any, ...]:
    out: list[Any] = []
    for g in gens:
        sp = source.begin_span(SpanKind.ARG)
        try:
            out.append(g.draw(source))
        finally:
            source.end_span(sp)
    return tuple(out)
