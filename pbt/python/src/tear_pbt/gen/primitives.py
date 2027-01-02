from __future__ import annotations

import collections
import math
from collections.abc import Sequence
from typing import Any, TypeVar

from tear_pbt.gen.core import Gen
from tear_pbt.source import MASK64, ChoiceSource, SpanKind

T = TypeVar("T")

I8_MIN = -(1 << 7)
I8_MAX = (1 << 7) - 1
I16_MIN = -(1 << 15)
I16_MAX = (1 << 15) - 1
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
I128_MIN = -(1 << 127)
I128_MAX = (1 << 127) - 1

U8_MAX = (1 << 8) - 1
U16_MAX = (1 << 16) - 1
U32_MAX = (1 << 32) - 1
U64_MAX = MASK64
U128_MAX = (1 << 128) - 1

INT_EDGE_CONSTANTS: tuple[int, ...] = (
    1,
    -1,
    127,
    -128,
    255,
    32767,
    -32768,
    65535,
    2_147_483_647,
    -2_147_483_648,
    4_294_967_295,
)

WIDE_I128_EDGES: tuple[int, ...] = (
    I64_MAX,
    I64_MIN,
    U64_MAX,
    1 << 96,
    -(1 << 96),
    I128_MAX,
    I128_MIN,
)

WIDE_I128_ALL_EDGES: tuple[int, ...] = INT_EDGE_CONSTANTS + WIDE_I128_EDGES

WIDE_U128_EDGES: tuple[int, ...] = (
    1,
    127,
    255,
    32_767,
    65_535,
    U64_MAX,
    1 << 127,
    U128_MAX,
)


def _check_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _copy_shared(value: Any, memo: dict[int, Any] | None = None) -> Any:
    t = type(value)
    if t in (type(None), bool, int, float, str, bytes, frozenset):
        return value
    if t is list:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_list: list[Any] = []
        memo[obj_id] = out_list
        out_list.extend(_copy_shared(x, memo) for x in value)
        return out_list
    if t is dict:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_dict: dict[Any, Any] = {}
        memo[obj_id] = out_dict
        for k, v in value.items():
            out_dict[_copy_shared(k, memo)] = _copy_shared(v, memo)
        return out_dict
    if t is set:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_set: set[Any] = set()
        memo[obj_id] = out_set
        for x in value:
            out_set.add(_copy_shared(x, memo))
        return out_set
    if t is bytearray:
        return bytearray(value)
    if t is collections.deque:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_deque: collections.deque[Any] = collections.deque(maxlen=value.maxlen)
        memo[obj_id] = out_deque
        out_deque.extend(_copy_shared(x, memo) for x in value)
        return out_deque
    if t is collections.Counter:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_counter: collections.Counter[Any] = collections.Counter()
        memo[obj_id] = out_counter
        for k, v in value.items():
            out_counter[_copy_shared(k, memo)] = _copy_shared(v, memo)
        return out_counter
    if t is collections.OrderedDict:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_od: collections.OrderedDict[Any, Any] = collections.OrderedDict()
        memo[obj_id] = out_od
        for k, v in value.items():
            out_od[_copy_shared(k, memo)] = _copy_shared(v, memo)
        return out_od
    if t is collections.defaultdict:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_dd: collections.defaultdict[Any, Any] = collections.defaultdict(value.default_factory)
        memo[obj_id] = out_dd
        for k, v in value.items():
            out_dd[_copy_shared(k, memo)] = _copy_shared(v, memo)
        return out_dd
    if t is collections.UserDict:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_ud: collections.UserDict[Any, Any] = collections.UserDict()
        memo[obj_id] = out_ud
        for k, v in value.data.items():
            out_ud.data[_copy_shared(k, memo)] = _copy_shared(v, memo)
        return out_ud
    if t is collections.UserList:
        if memo is None:
            memo = {}
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        out_ul: collections.UserList[Any] = collections.UserList()
        memo[obj_id] = out_ul
        out_ul.data.extend(_copy_shared(x, memo) for x in value.data)
        return out_ul
    if t is tuple:
        if memo is None:
            memo = {}
        copied = tuple(_copy_shared(x, memo) for x in value)
        if all(a is b for a, b in zip(value, copied, strict=True)):
            return value
        return copied
    return value


def constant(value: T) -> Gen[T]:
    return Gen(lambda _src: _copy_shared(value))


def draw_bool(src: ChoiceSource, p: float = 0.5) -> bool:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or math.isnan(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"bool probability p must be in [0, 1], got {p!r}")
    if p <= 0.0:
        src.draw_atom(1, 0)
        return False
    if p >= 1.0:
        src.draw_atom(1, 0)
        return True
    if p == 0.5 or not src.is_exploring:
        return src.draw_atom(2, 0) == 1
    assert src.rng is not None
    b = 1 if src.rng.chance(float(p)) else 0
    src.record_explored_atom(b, 2, 0)
    return b == 1


def bool_(p: float = 0.5) -> Gen[bool]:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or math.isnan(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"bool probability p must be in [0, 1], got {p!r}")
    prob = float(p)
    return Gen(lambda src: draw_bool(src, prob))


def _resolve_origin(min_val: int, max_val: int, origin: int | None) -> int:
    if origin is None:
        if min_val > 0:
            return min_val
        if max_val < 0:
            return max_val
        return 0
    _check_int(origin, "origin")
    if origin < min_val or origin > max_val:
        raise ValueError(f"origin ({origin}) outside [{min_val}, {max_val}]")
    return origin


def _build_int_edges(
    min_val: int,
    max_val: int,
    origin: int,
    edge_constants: Sequence[int],
) -> list[int]:
    edges: list[int] = []
    seen: set[int] = set()
    for c in (origin, min_val, max_val, origin + 1, origin - 1, *edge_constants):
        if min_val <= c <= max_val and c not in seen:
            seen.add(c)
            edges.append(c)
    return edges


def draw_int_range(
    src: ChoiceSource,
    min_val: int,
    max_val: int,
    origin: int | None = None,
    edge_constants: Sequence[int] = INT_EDGE_CONSTANTS,
) -> int:
    _check_int(min_val, "min")
    _check_int(max_val, "max")
    if min_val > max_val:
        raise ValueError(f"min ({min_val}) > max ({max_val})")
    span = max_val - min_val
    if span > MASK64:
        raise ValueError(f"Integer span exceeds 2^64 - 1: {span}")
    orig = _resolve_origin(min_val, max_val, origin)
    width = 0 if span == MASK64 else span + 1
    shrink_toward = orig - min_val
    if width == 1:
        src.draw_atom(1, 0)
        return min_val
    if src.is_exploring and src.bias_enabled:
        assert src.rng is not None
        if src.rng.below(8) == 0:
            edges = _build_int_edges(min_val, max_val, orig, edge_constants)
            chosen = edges[src.rng.below(len(edges))]
            src.record_explored_atom(chosen - min_val, width, shrink_toward)
            return chosen
    offset = src.draw_atom(width, shrink_toward)
    return min_val + offset


def _wide_hi_width(hi_max: int) -> int:
    return 0 if hi_max == MASK64 else hi_max + 1


def _wide_lo_width(hi_max: int, lo_max: int, hi: int) -> int:
    if hi < hi_max:
        return 0
    return (lo_max + 1) & MASK64


def _wide_lo_target(hi: int, hi_z: int, lo_z: int) -> int:
    if hi < hi_z:
        return MASK64
    if hi == hi_z:
        return lo_z
    return 0


def _draw_wide_offset(
    src: ChoiceSource,
    min_val: int,
    max_val: int,
    orig: int,
    edge_constants: Sequence[int],
) -> int:
    span = max_val - min_val
    z = orig - min_val
    hi_max = span >> 64
    lo_max = span & MASK64
    hi_z = z >> 64
    lo_z = z & MASK64
    hi_width = _wide_hi_width(hi_max)

    sp = src.begin_span(SpanKind.CUSTOM)
    try:
        if src.is_exploring and src.bias_enabled:
            assert src.rng is not None
            if src.rng.below(8) == 0:
                edges = _build_int_edges(min_val, max_val, orig, edge_constants)
                chosen = edges[src.rng.below(len(edges))]
                offset = chosen - min_val
                hi = offset >> 64
                lo = offset & MASK64
                src.record_explored_atom(hi, hi_width, hi_z)
                src.record_explored_atom(
                    lo,
                    _wide_lo_width(hi_max, lo_max, hi),
                    _wide_lo_target(hi, hi_z, lo_z),
                )
                return offset
        if src.is_exploring:
            assert src.rng is not None
            while True:
                hi = src.rng.below(hi_width)
                lo = src.rng.next_u64()
                if hi < hi_max or lo <= lo_max:
                    break
            src.record_explored_atom(hi, hi_width, hi_z)
            src.record_explored_atom(
                lo,
                _wide_lo_width(hi_max, lo_max, hi),
                _wide_lo_target(hi, hi_z, lo_z),
            )
            return (hi << 64) | lo
        hi = src.draw_atom(hi_width, hi_z)
        lo = src.draw_atom(
            _wide_lo_width(hi_max, lo_max, hi),
            _wide_lo_target(hi, hi_z, lo_z),
        )
        return (hi << 64) | lo
    finally:
        src.end_span(sp)


def draw_int128_range(
    src: ChoiceSource,
    min_val: int,
    max_val: int,
    origin: int | None = None,
) -> int:
    _check_int(min_val, "min")
    _check_int(max_val, "max")
    if min_val < I128_MIN or max_val > I128_MAX or min_val > max_val:
        raise ValueError(f"int128 bounds must satisfy -2^127 <= min <= max <= 2^127 - 1, got [{min_val}, {max_val}]")
    span = max_val - min_val
    if span <= MASK64:
        return draw_int_range(src, min_val, max_val, origin, INT_EDGE_CONSTANTS)
    orig = _resolve_origin(min_val, max_val, origin)
    offset = _draw_wide_offset(src, min_val, max_val, orig, WIDE_I128_ALL_EDGES)
    return min_val + offset


def draw_uint128_range(
    src: ChoiceSource,
    min_val: int,
    max_val: int,
    origin: int | None = None,
) -> int:
    _check_int(min_val, "min")
    _check_int(max_val, "max")
    if min_val < 0 or max_val > U128_MAX or min_val > max_val:
        raise ValueError(f"uint128 bounds must satisfy 0 <= min <= max <= 2^128 - 1, got [{min_val}, {max_val}]")
    span = max_val - min_val
    if span <= MASK64:
        return draw_int_range(src, min_val, max_val, origin, WIDE_U128_EDGES)
    orig = _resolve_origin(min_val, max_val, origin)
    offset = _draw_wide_offset(src, min_val, max_val, orig, WIDE_U128_EDGES)
    return min_val + offset


def _bounded_int_gen(
    min_val: int,
    max_val: int,
    domain_min: int,
    domain_max: int,
    name: str,
    origin: int | None,
) -> Gen[int]:
    _check_int(min_val, "min")
    _check_int(max_val, "max")
    if min_val < domain_min or max_val > domain_max or min_val > max_val:
        raise ValueError(
            f"gen.{name} bounds must satisfy {domain_min} <= min <= max <= {domain_max}, "
            f"got [{min_val}, {max_val}]"
        )
    orig = _resolve_origin(min_val, max_val, origin)
    return Gen(lambda src: draw_int_range(src, min_val, max_val, orig))


def int_(min: int = I64_MIN, max: int = I64_MAX, *, origin: int | None = None) -> Gen[int]:
    _check_int(min, "min")
    _check_int(max, "max")
    if min > max:
        raise ValueError(f"gen.int min ({min}) > max ({max})")
    span = max - min
    if span > U128_MAX:
        raise ValueError(f"gen.int span exceeds 2^128 - 1: {span}")
    orig = _resolve_origin(min, max, origin)
    if span <= MASK64:
        return Gen(lambda src: draw_int_range(src, min, max, orig))
    return Gen(lambda src: min + _draw_wide_offset(src, min, max, orig, WIDE_I128_ALL_EDGES))


def int8(min: int = I8_MIN, max: int = I8_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, I8_MIN, I8_MAX, "int8", origin)


def int16(min: int = I16_MIN, max: int = I16_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, I16_MIN, I16_MAX, "int16", origin)


def int32(min: int = I32_MIN, max: int = I32_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, I32_MIN, I32_MAX, "int32", origin)


def int64(min: int = I64_MIN, max: int = I64_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, I64_MIN, I64_MAX, "int64", origin)


def int128(min: int = I128_MIN, max: int = I128_MAX, *, origin: int | None = None) -> Gen[int]:
    _check_int(min, "min")
    _check_int(max, "max")
    if min < I128_MIN or max > I128_MAX or min > max:
        raise ValueError(f"gen.int128 bounds must satisfy -2^127 <= min <= max <= 2^127 - 1, got [{min}, {max}]")
    orig = _resolve_origin(min, max, origin)
    return Gen(lambda src: draw_int128_range(src, min, max, orig))


def uint8(min: int = 0, max: int = U8_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, 0, U8_MAX, "uint8", origin)


def uint16(min: int = 0, max: int = U16_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, 0, U16_MAX, "uint16", origin)


def uint32(min: int = 0, max: int = U32_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, 0, U32_MAX, "uint32", origin)


def uint64(min: int = 0, max: int = U64_MAX, *, origin: int | None = None) -> Gen[int]:
    return _bounded_int_gen(min, max, 0, U64_MAX, "uint64", origin)


def uint128(min: int = 0, max: int = U128_MAX, *, origin: int | None = None) -> Gen[int]:
    _check_int(min, "min")
    _check_int(max, "max")
    if min < 0 or max > U128_MAX or min > max:
        raise ValueError(f"gen.uint128 bounds must satisfy 0 <= min <= max <= 2^128 - 1, got [{min}, {max}]")
    orig = _resolve_origin(min, max, origin)
    return Gen(lambda src: draw_uint128_range(src, min, max, orig))


def _signed_non_zero(pos_gen: Gen[int], neg_gen: Gen[int]) -> Gen[int]:
    def _draw(src: ChoiceSource) -> int:
        sp = src.begin_span(SpanKind.ALT)
        try:
            idx = src.draw_atom(2, 0)
            return pos_gen.draw(src) if idx == 0 else neg_gen.draw(src)
        finally:
            src.end_span(sp)

    return Gen(_draw)


def non_zero_u8() -> Gen[int]:
    return uint8(1, U8_MAX)


def non_zero_u16() -> Gen[int]:
    return uint16(1, U16_MAX)


def non_zero_u32() -> Gen[int]:
    return uint32(1, U32_MAX)


def non_zero_u64() -> Gen[int]:
    return uint64(1, U64_MAX)


def non_zero_u128() -> Gen[int]:
    return uint128(1, U128_MAX)


def non_zero_i8() -> Gen[int]:
    return _signed_non_zero(int8(1, I8_MAX), int8(I8_MIN, -1))


def non_zero_i16() -> Gen[int]:
    return _signed_non_zero(int16(1, I16_MAX), int16(I16_MIN, -1))


def non_zero_i32() -> Gen[int]:
    return _signed_non_zero(int32(1, I32_MAX), int32(I32_MIN, -1))


def non_zero_i64() -> Gen[int]:
    return _signed_non_zero(int64(1, I64_MAX), int64(I64_MIN, -1))


def non_zero_i128() -> Gen[int]:
    return _signed_non_zero(int128(1, I128_MAX), int128(I128_MIN, -1))
