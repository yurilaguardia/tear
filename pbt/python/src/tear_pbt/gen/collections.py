from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

from tear_pbt.gen.core import Gen
from tear_pbt.gen.floats import float64_to_bits
from tear_pbt.source import ChoiceSource, FilterRejected, SpanKind

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")

_NAN_KEY = object()


def _python_container_key(val: Any) -> Hashable:
    """Deduplication key matching Python set/dict equality while canonicalizing NaN."""
    if isinstance(val, float) and math.isnan(val):
        return _NAN_KEY
    if type(val) is tuple:
        return tuple(_python_container_key(x) for x in val)
    if type(val) is frozenset:
        return frozenset(_python_container_key(x) for x in val)
    hash(val)
    return val


def resolve_bounds(
    min_len: int = 0,
    max_len: int | None = None,
    default_max: int = 32,
) -> tuple[int, int]:
    if isinstance(min_len, bool) or not isinstance(min_len, int) or min_len < 0:
        raise ValueError(f"Invalid collection min_len: {min_len!r}")
    if max_len is None:
        resolved_max = max(default_max, min_len)
    else:
        if isinstance(max_len, bool) or not isinstance(max_len, int):
            raise ValueError(f"Invalid collection max_len: {max_len!r}")
        resolved_max = max_len
    if min_len > resolved_max:
        raise ValueError(f"Invalid collection length bounds [{min_len}, {resolved_max}]")
    return min_len, resolved_max


def canonical_value_key(val: Any) -> Hashable:
    if val is None:
        return ("none",)
    t = type(val)
    if t is bool:
        return ("bool", val)
    if t is int:
        return ("int", val)
    if t is float:
        if math.isnan(val):
            return ("float", "NaN")
        if val == 0.0:
            return ("float", 0)
        return ("float", float64_to_bits(val))
    if t is str:
        return ("str", val)
    if t is bytes:
        return ("bytes", val)
    if t is bytearray:
        return ("bytes", bytes(val))
    if t is tuple:
        return ("tuple", tuple(canonical_value_key(x) for x in val))
    if t is list:
        return ("list", tuple(canonical_value_key(x) for x in val))
    if t is set or t is frozenset:
        return ("set", frozenset(canonical_value_key(x) for x in val))
    if t is dict:
        return (
            "dict",
            frozenset((canonical_value_key(k), canonical_value_key(v)) for k, v in val.items()),
        )
    try:
        hash(val)
        return ("obj", t, val)
    except TypeError:
        return ("ref", id(val))


def draw_collection_elements(
    src: ChoiceSource,
    min_len: int,
    max_len: int,
    draw_elem: Callable[[ChoiceSource], T],
    unique_key: Callable[[T], Hashable] | None = None,
) -> list[T]:
    if (
        isinstance(min_len, bool)
        or isinstance(max_len, bool)
        or not isinstance(min_len, int)
        or not isinstance(max_len, int)
        or min_len < 0
        or min_len > max_len
    ):
        raise ValueError(f"Invalid collection bounds [{min_len}, {max_len}]")

    col_span = src.begin_span(SpanKind.COLLECTION)
    try:
        p_cont = 0.0
        force_extra_one = False
        cap_len = max_len
        if src.is_exploring and min_len < max_len:
            assert src.rng is not None
            if src.bias_enabled:
                mode = src.rng.below(16)
                if mode == 0:
                    p_cont = 0.0
                elif mode == 1:
                    force_extra_one = True
                elif mode == 2:
                    p_cont = 0.95
                    cap_len = min(max_len, min_len + 64)
                else:
                    avg = min(8, max_len - min_len)
                    p_cont = float(avg) / float(avg + 1)
            else:
                avg = min(8, max_len - min_len)
                p_cont = float(avg) / float(avg + 1)

        items: list[T] = []
        seen: set[Hashable] | None = set() if unique_key is not None else None
        dup_streak = 0

        while len(items) < max_len:
            label_mark = len(src.labels)
            if len(items) < min_len:
                elem_span = src.begin_span(SpanKind.ELEM)
                try:
                    src.draw_atom(1, 0)
                    val = draw_elem(src)
                finally:
                    src.end_span(elem_span)
            elif src.is_exploring:
                assert src.rng is not None
                if force_extra_one:
                    cont = 1 if len(items) == min_len else 0
                elif len(items) >= cap_len:
                    cont = 0
                else:
                    cont = 1 if src.rng.chance(p_cont) else 0
                if cont == 0:
                    src.record_explored_atom(0, 2, 0)
                    break
                elem_span = src.begin_span(SpanKind.ELEM)
                try:
                    src.record_explored_atom(1, 2, 0)
                    val = draw_elem(src)
                finally:
                    src.end_span(elem_span)
            else:
                elem_start_atom = src.atom_count
                elem_span_idx = src.span_count
                cont = src.draw_atom(2, 0)
                if cont == 0:
                    break
                elem_handle = src.insert_open_span_at(elem_span_idx, SpanKind.ELEM, elem_start_atom)
                try:
                    val = draw_elem(src)
                finally:
                    src.end_span(elem_handle)

            if unique_key is not None and seen is not None:
                k = unique_key(val)
                if k in seen:
                    del src.labels[label_mark:]
                    dup_streak += 1
                    if dup_streak >= 16:
                        if len(items) < min_len:
                            raise FilterRejected("set/map uniqueness retries exhausted")
                        break
                    continue
                seen.add(k)
                dup_streak = 0
            items.append(val)

        return items
    finally:
        src.end_span(col_span)


def list_(elem: Gen[T], min_len: int = 0, max_len: int | None = None) -> Gen[list[T]]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=32)
    return Gen(lambda src: draw_collection_elements(src, lo, hi, elem.draw))


def array(elem: Gen[T], min_len: int = 0, max_len: int | None = None) -> Gen[list[T]]:
    return list_(elem, min_len, max_len)


def set_(elem: Gen[T], min_len: int = 0, max_len: int | None = None) -> Gen[set[T]]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=32)

    def _draw(src: ChoiceSource) -> set[T]:
        items = draw_collection_elements(src, lo, hi, elem.draw, _python_container_key)
        return set(items)

    return Gen(_draw)


def unique_list(
    elem: Gen[T],
    min_len: int = 0,
    max_len: int | None = None,
    *,
    by: Callable[[T], Any] | None = None,
) -> Gen[list[T]]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=32)
    key_fn = (lambda v: canonical_value_key(by(v))) if by is not None else canonical_value_key
    return Gen(lambda src: draw_collection_elements(src, lo, hi, elem.draw, key_fn))


def dict_(
    key_gen: Gen[K],
    val_gen: Gen[V],
    min_len: int = 0,
    max_len: int | None = None,
) -> Gen[dict[K, V]]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=32)

    def _draw_pair(src: ChoiceSource) -> tuple[K, V]:
        k = key_gen.draw(src)
        v = val_gen.draw(src)
        return (k, v)

    def _draw(src: ChoiceSource) -> dict[K, V]:
        pairs = draw_collection_elements(
            src,
            lo,
            hi,
            _draw_pair,
            lambda kv: _python_container_key(kv[0]),
        )
        return dict(pairs)

    return Gen(_draw)
