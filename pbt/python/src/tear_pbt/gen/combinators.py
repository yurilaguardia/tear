from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from tear_pbt.gen.core import Gen
from tear_pbt.gen.primitives import _copy_shared, constant
from tear_pbt.source import MASK64, ChoiceSource, SpanKind

T = TypeVar("T")
U = TypeVar("U")
N = TypeVar("N")

DEFAULT_RECURSIVE_MAX_DEPTH = 5


def tuple_(*items: Any) -> Gen[tuple[Any, ...]]:
    if len(items) == 1 and not isinstance(items[0], Gen) and isinstance(items[0], Sequence):
        gens = tuple(items[0])
    else:
        gens = tuple(items)
    for g in gens:
        if not isinstance(g, Gen):
            raise TypeError(f"tuple expects Gen arguments, got {type(g).__name__}")

    def _draw(src: ChoiceSource) -> tuple[Any, ...]:
        sp = src.begin_span(SpanKind.CUSTOM)
        try:
            return tuple(g.draw(src) for g in gens)
        finally:
            src.end_span(sp)

    return Gen(_draw)


def record(
    fields: Mapping[str, Gen[Any]] | Sequence[tuple[str, Gen[Any]]],
) -> Gen[dict[str, Any]]:
    if isinstance(fields, Mapping):
        entries = tuple(fields.items())
    else:
        entries = tuple(fields)
    for name, field_gen in entries:
        if not isinstance(name, str):
            raise TypeError(f"record field name must be str, got {type(name).__name__}")
        if not isinstance(field_gen, Gen):
            raise TypeError(f"record field {name!r} must be a Gen, got {type(field_gen).__name__}")

    def _draw(src: ChoiceSource) -> dict[str, Any]:
        sp = src.begin_span(SpanKind.CUSTOM)
        try:
            out: dict[str, Any] = {}
            for key, field_gen in entries:
                out[key] = field_gen.draw(src)
            return out
        finally:
            src.end_span(sp)

    return Gen(_draw)


def one_of(*branches: Any) -> Gen[Any]:
    if len(branches) == 1 and not isinstance(branches[0], Gen) and isinstance(branches[0], Sequence):
        opts = tuple(branches[0])
    else:
        opts = tuple(branches)
    if not opts:
        raise ValueError("one_of requires at least one branch")
    for b in opts:
        if not isinstance(b, Gen):
            raise TypeError(f"one_of expects Gen branches, got {type(b).__name__}")
    n = len(opts)

    def _draw(src: ChoiceSource) -> Any:
        sp = src.begin_span(SpanKind.ALT)
        try:
            idx = src.draw_atom(n, 0)
            return opts[idx].draw(src)
        finally:
            src.end_span(sp)

    return Gen(_draw)


def constant_from(*values: T) -> Gen[T]:
    if not values:
        raise ValueError("constant_from requires at least one value")
    items = tuple(values)
    n = len(items)

    def _draw(src: ChoiceSource) -> T:
        sp = src.begin_span(SpanKind.ALT)
        try:
            idx = src.draw_atom(n, 0)
            return _copy_shared(items[idx])
        finally:
            src.end_span(sp)

    return Gen(_draw)


def draw_frequency(
    src: ChoiceSource,
    weights: Sequence[int],
    gens: Sequence[Gen[T]],
) -> T:
    sp = src.begin_span(SpanKind.ALT)
    try:
        n = len(gens)
        if src.is_exploring:
            assert src.rng is not None
            idx = src.rng.weighted_index(weights)
            src.record_explored_atom(idx, n, 0)
        else:
            idx = src.draw_atom(n, 0)
        return gens[idx].draw(src)
    finally:
        src.end_span(sp)


def frequency(*branches: Any) -> Gen[Any]:
    if (
        len(branches) == 1
        and isinstance(branches[0], Sequence)
        and not (
            len(branches[0]) == 2
            and isinstance(branches[0][0], int)
            and not isinstance(branches[0][0], bool)
            and isinstance(branches[0][1], Gen)
        )
    ):
        raw = tuple(branches[0])
    else:
        raw = tuple(branches)
    if not raw:
        raise ValueError("frequency requires at least one weighted branch")
    weights: list[int] = []
    gens: list[Gen[Any]] = []
    total = 0
    for entry in raw:
        if not isinstance(entry, Sequence) or len(entry) != 2:
            raise TypeError(f"frequency branch must be a (weight, Gen) pair, got {entry!r}")
        w, g = entry[0], entry[1]
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError(f"frequency weight must be an integer >= 1, got {w!r}")
        if not isinstance(g, Gen):
            raise TypeError(f"frequency branch generator must be a Gen, got {type(g).__name__}")
        total += w
        weights.append(w)
        gens.append(g)
    if total > MASK64:
        raise ValueError(f"frequency total weight exceeds 2^64 - 1: {total}")
    w_tuple = tuple(weights)
    g_tuple = tuple(gens)
    return Gen(lambda src: draw_frequency(src, w_tuple, g_tuple))


def weighted(*branches: Any) -> Gen[Any]:
    return frequency(*branches)


def optional(inner: Gen[T], *, nil: N = None) -> Gen[T | N]:  # type: ignore[assignment]
    return frequency(((1, constant(nil)), (4, inner)))


def nullable(inner: Gen[T], *, nil: N = None) -> Gen[T | N]:  # type: ignore[assignment]
    return optional(inner, nil=nil)


def option(inner: Gen[T], *, nil: N = None) -> Gen[T | N]:  # type: ignore[assignment]
    return optional(inner, nil=nil)


def recursive(
    base: Gen[T],
    extend: Callable[[Gen[T]], Gen[T]],
    max_depth: int = DEFAULT_RECURSIVE_MAX_DEPTH,
) -> Gen[T]:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError(f"recursive max_depth must be an integer >= 0, got {max_depth!r}")

    def _at_depth(depth: int) -> Gen[T]:
        if depth >= max_depth:
            return base

        def _draw(src: ChoiceSource) -> T:
            next_self = Gen(lambda s2: _at_depth(depth + 1).draw(s2))
            extended = extend(next_self)
            return draw_frequency(src, (3, 1), (base, extended))

        return Gen(_draw)

    return _at_depth(0)


def edges(g: Gen[T], enabled: bool) -> Gen[T]:
    return g.edges(enabled)


def label(name: str, g: Gen[T]) -> Gen[T]:
    return g.label(name)


def lazy(factory: Callable[[], Gen[T]]) -> Gen[T]:
    return Gen(lambda src: factory().draw(src))


def map_(g: Gen[T], fn: Callable[[T], U]) -> Gen[U]:
    return g.map(fn)


def filter_(g: Gen[T], predicate: Callable[[T], bool], max_tries: int = 16) -> Gen[T]:
    return g.filter(predicate, max_tries)


def flat_map(g: Gen[T], fn: Callable[[T], Gen[U]]) -> Gen[U]:
    return g.flat_map(fn)
