from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable

from tear_pbt.gen.core import Gen
from tear_pbt.source import MASK64, ChoiceSource, SpanKind

DBL_MAX = 1.7976931348623157e308
MIN_SUBNORMAL_F64 = 5e-324
MIN_NORMAL_F64 = 2.2250738585072014e-308
CANONICAL_NAN64_BITS = 0x7FF8_0000_0000_0000

CANONICAL_NAN32_BITS = 0x7FC0_0000
MIN_SUBNORMAL_F32 = struct.unpack(">f", struct.pack(">I", 0x0000_0001))[0]
MIN_NORMAL_F32 = struct.unpack(">f", struct.pack(">I", 0x0080_0000))[0]
FLT_MAX = struct.unpack(">f", struct.pack(">I", 0x7F7F_FFFF))[0]

_PACK_F64 = struct.Struct(">d").pack
_UNPACK_F64 = struct.Struct(">d").unpack
_PACK_U64 = struct.Struct(">Q").pack
_UNPACK_U64 = struct.Struct(">Q").unpack
_PACK_F32 = struct.Struct(">f").pack
_UNPACK_F32 = struct.Struct(">f").unpack
_PACK_U32 = struct.Struct(">I").pack
_UNPACK_U32 = struct.Struct(">I").unpack


def float64_to_bits(x: float) -> int:
    if math.isnan(x):
        return CANONICAL_NAN64_BITS
    return _UNPACK_U64(_PACK_F64(x))[0]


def bits_to_float64(bits: int) -> float:
    return _UNPACK_F64(_PACK_U64(bits & MASK64))[0]


def float32_to_bits(x: float) -> int:
    if math.isnan(x):
        return CANONICAL_NAN32_BITS
    return _UNPACK_U32(_PACK_F32(x))[0]


def bits_to_float32(bits: int) -> float:
    return _UNPACK_F32(_PACK_U32(bits & 0xFFFF_FFFF))[0]


def _round_to_f32(x: float, label: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"float32 {label} must be finite, got {x!r}")
    try:
        rounded = _UNPACK_F32(_PACK_F32(float(x)))[0]
    except OverflowError as exc:
        raise ValueError(f"float32 {label} overflows binary32: {x!r}") from exc
    if not math.isfinite(rounded):
        raise ValueError(f"float32 {label} overflows binary32: {x!r}")
    return rounded


@dataclass(frozen=True, slots=True)
class _FloatFormat:
    name: str
    mant_bits: int
    exp_bias: int
    sign_shift: int
    mant_mask: int
    abs_mask: int
    canonical_nan_bits: int
    min_subnormal: float
    min_normal: float
    max_finite: float
    to_bits: Callable[[float], int]
    from_bits: Callable[[int], float]


_FMT_F64 = _FloatFormat(
    name="float64",
    mant_bits=52,
    exp_bias=1023,
    sign_shift=63,
    mant_mask=(1 << 52) - 1,
    abs_mask=(1 << 63) - 1,
    canonical_nan_bits=CANONICAL_NAN64_BITS,
    min_subnormal=MIN_SUBNORMAL_F64,
    min_normal=MIN_NORMAL_F64,
    max_finite=DBL_MAX,
    to_bits=float64_to_bits,
    from_bits=bits_to_float64,
)

_FMT_F32 = _FloatFormat(
    name="float32",
    mant_bits=23,
    exp_bias=127,
    sign_shift=31,
    mant_mask=(1 << 23) - 1,
    abs_mask=(1 << 31) - 1,
    canonical_nan_bits=CANONICAL_NAN32_BITS,
    min_subnormal=MIN_SUBNORMAL_F32,
    min_normal=MIN_NORMAL_F32,
    max_finite=FLT_MAX,
    to_bits=float32_to_bits,
    from_bits=bits_to_float32,
)


@dataclass(frozen=True, slots=True)
class ExpBucket:
    is_zero: bool
    e: int
    mant_lo: int
    mant_hi: int


class ExpBuckets:
    __slots__ = (
        "_fmt",
        "_pos_lo",
        "_bits_hi",
        "_zero",
        "_subnormal",
        "_normal_lo",
        "_normal_hi",
        "_normal_len",
        "length",
    )

    def __init__(self, fmt: _FloatFormat, mag_lo: float, mag_hi: float) -> None:
        self._fmt = fmt
        bits_lo = fmt.to_bits(0.0 if mag_lo == 0.0 else mag_lo)
        bits_hi = fmt.to_bits(0.0 if mag_hi == 0.0 else mag_hi)
        self._pos_lo = bits_lo if bits_lo > 1 else 1
        self._bits_hi = bits_hi
        self._zero = bits_lo == 0
        e_min = self._pos_lo >> fmt.mant_bits
        self._normal_lo = e_min if e_min > 1 else 1
        self._normal_hi = bits_hi >> fmt.mant_bits
        has_positive = bits_hi > 0
        self._normal_len = (
            self._normal_hi - self._normal_lo + 1
            if has_positive and self._normal_hi >= self._normal_lo
            else 0
        )
        self._subnormal = has_positive and e_min == 0
        self.length = (1 if self._zero else 0) + self._normal_len + (1 if self._subnormal else 0)

    def _is_normal(self, e: int) -> bool:
        return self._normal_len > 0 and self._normal_lo <= e <= self._normal_hi

    def _closer_than(self, d: int) -> int:
        if self._normal_len == 0 or d == 0:
            return 0
        bias = self._fmt.exp_bias
        lo = max(self._normal_lo, max(0, bias - (d - 1)))
        hi = min(self._normal_hi, bias + (d - 1))
        return hi - lo + 1 if hi >= lo else 0

    def _normal_at(self, k: int) -> int:
        bias = self._fmt.exp_bias
        max_d = max(abs(self._normal_lo - bias), abs(self._normal_hi - bias))
        d = 0
        past = max_d + 1
        while past - d > 1:
            mid = d + (past - d) // 2
            if self._closer_than(mid) <= k:
                d = mid
            else:
                past = mid
        above = bias + d
        if self._is_normal(above) and k == self._closer_than(d):
            return above
        return bias - d

    def get(self, idx: int) -> ExpBucket:
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Bucket {idx} out of range [0, {self.length})")
        if self._zero and idx == 0:
            return ExpBucket(is_zero=True, e=0, mant_lo=0, mant_hi=0)
        k = idx - (1 if self._zero else 0)
        e = self._normal_at(k) if k < self._normal_len else 0
        fmt = self._fmt
        m_lo = 1 if e == 0 else 0
        m_hi = fmt.mant_mask
        if e == (self._pos_lo >> fmt.mant_bits):
            lo_m = self._pos_lo & fmt.mant_mask
            if lo_m > m_lo:
                m_lo = lo_m
        if e == (self._bits_hi >> fmt.mant_bits):
            hi_m = self._bits_hi & fmt.mant_mask
            if hi_m < m_hi:
                m_hi = hi_m
        return ExpBucket(is_zero=False, e=e, mant_lo=m_lo, mant_hi=m_hi)

    def index_of(self, e: int) -> int:
        if e == 0:
            return self.length - 1
        bias = self._fmt.exp_bias
        d = abs(e - bias)
        mirror_first = e < bias and self._is_normal(bias + d)
        return (1 if self._zero else 0) + self._closer_than(d) + (1 if mirror_first else 0)


def _record_finite_float_atoms(
    src: ChoiceSource,
    fmt: _FloatFormat,
    val: float,
    min_val: float,
    max_val: float,
    classes_len: int,
) -> None:
    src.record_explored_atom(0, classes_len, 0)
    bits = fmt.to_bits(val)
    sign = (bits >> fmt.sign_shift) & 1
    if min_val < 0.0 and max_val >= 0.0:
        src.record_explored_atom(sign, 2, 0)
    else:
        src.record_explored_atom(0, 1, 0)
    if sign == 0:
        mag_lo = 0.0 if min_val < 0.0 else min_val
        mag_hi = max_val
    else:
        neg_max = -max_val
        mag_lo = fmt.min_subnormal if fmt.min_subnormal > neg_max else neg_max
        mag_hi = -min_val
    buckets = ExpBuckets(fmt, mag_lo, mag_hi)
    abs_bits = bits & fmt.abs_mask
    if abs_bits == 0:
        src.record_explored_atom(0, buckets.length, 0)
        src.record_explored_atom(0, 1, 0)
        return
    e = abs_bits >> fmt.mant_bits
    mant = abs_bits & fmt.mant_mask
    b_idx = buckets.index_of(e)
    b = buckets.get(b_idx)
    src.record_explored_atom(b_idx, buckets.length, 0)
    m_width = b.mant_hi - b.mant_lo + 1
    src.record_explored_atom(mant - b.mant_lo, m_width, 0)


def _draw_float(
    src: ChoiceSource,
    fmt: _FloatFormat,
    min_val: float,
    max_val: float,
    allow_nan: bool,
    allow_infinity: bool,
    allow_neg_zero: bool,
) -> float:
    sp = src.begin_span(SpanKind.CUSTOM)
    try:
        classes: list[str] = ["finite"]
        if allow_neg_zero and min_val <= 0.0 <= max_val:
            classes.append("neg_zero")
        if allow_infinity:
            classes.append("+inf")
            classes.append("-inf")
        if allow_nan:
            classes.append("nan")
        classes_len = len(classes)

        if src.is_exploring and src.bias_enabled:
            assert src.rng is not None
            if src.rng.below(8) == 0:
                candidates: list[tuple[str, float]] = []
                seen_bits: set[int] = set()
                finite_raw = (
                    0.0,
                    1.0,
                    -1.0,
                    0.5,
                    -0.5,
                    min_val,
                    max_val,
                    fmt.min_subnormal,
                    -fmt.min_subnormal,
                    fmt.min_normal,
                    -fmt.min_normal,
                    fmt.max_finite,
                    -fmt.max_finite,
                )
                for fv in finite_raw:
                    if min_val <= fv <= max_val:
                        norm = 0.0 if fv == 0.0 else fv
                        fb = fmt.to_bits(norm)
                        if fb not in seen_bits:
                            seen_bits.add(fb)
                            candidates.append(("finite", norm))
                for ck in classes[1:]:
                    if ck == "neg_zero":
                        candidates.append(("neg_zero", -0.0))
                    elif ck == "+inf":
                        candidates.append(("+inf", math.inf))
                    elif ck == "-inf":
                        candidates.append(("-inf", -math.inf))
                    else:
                        candidates.append(("nan", fmt.from_bits(fmt.canonical_nan_bits)))

                ckind, cval = candidates[src.rng.below(len(candidates))]
                if ckind != "finite":
                    c_idx = classes.index(ckind)
                    src.record_explored_atom(c_idx, classes_len, 0)
                    return cval
                _record_finite_float_atoms(src, fmt, cval, min_val, max_val, classes_len)
                return cval

        if src.is_exploring:
            assert src.rng is not None
            if classes_len > 1 and src.rng.below(16) == 0:
                class_idx = 1 + src.rng.below(classes_len - 1)
            else:
                class_idx = 0
            src.record_explored_atom(class_idx, classes_len, 0)
        else:
            class_idx = src.draw_atom(classes_len, 0)

        ck = classes[class_idx]
        if ck == "neg_zero":
            return -0.0
        if ck == "+inf":
            return math.inf
        if ck == "-inf":
            return -math.inf
        if ck == "nan":
            return fmt.from_bits(fmt.canonical_nan_bits)

        if min_val < 0.0 and max_val >= 0.0:
            sign = src.draw_atom(2, 0)
        elif min_val >= 0.0:
            src.draw_atom(1, 0)
            sign = 0
        else:
            src.draw_atom(1, 0)
            sign = 1

        if sign == 0:
            mag_lo = 0.0 if min_val < 0.0 else min_val
            mag_hi = max_val
        else:
            neg_max = -max_val
            mag_lo = fmt.min_subnormal if fmt.min_subnormal > neg_max else neg_max
            mag_hi = -min_val

        buckets = ExpBuckets(fmt, mag_lo, mag_hi)
        b = buckets.get(src.draw_atom(buckets.length, 0))
        if b.is_zero:
            src.draw_atom(1, 0)
            return 0.0
        m_width = b.mant_hi - b.mant_lo + 1
        mc = src.draw_atom(m_width, 0)
        mant = b.mant_lo + mc
        bits = (sign << fmt.sign_shift) | (b.e << fmt.mant_bits) | mant
        return fmt.from_bits(bits)
    finally:
        src.end_span(sp)


def draw_float64(
    src: ChoiceSource,
    min: float = -DBL_MAX,
    max: float = DBL_MAX,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_neg_zero: bool = True,
) -> float:
    if (
        isinstance(min, bool)
        or isinstance(max, bool)
        or not isinstance(min, (int, float))
        or not isinstance(max, (int, float))
    ):
        raise TypeError("float64 bounds must be real numbers")
    min_f = float(min)
    max_f = float(max)
    if not math.isfinite(min_f) or not math.isfinite(max_f) or min_f > max_f:
        raise ValueError("float64 finite bounds must satisfy -DBL_MAX <= min <= max <= DBL_MAX")
    return _draw_float(src, _FMT_F64, min_f, max_f, allow_nan, allow_infinity, allow_neg_zero)


def draw_float32(
    src: ChoiceSource,
    min: float = -FLT_MAX,
    max: float = FLT_MAX,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_neg_zero: bool = True,
) -> float:
    min_f = _round_to_f32(min, "min")
    max_f = _round_to_f32(max, "max")
    if min_f > max_f:
        raise ValueError("float32 finite bounds must satisfy -FLT_MAX <= min <= max <= FLT_MAX")
    return _draw_float(src, _FMT_F32, min_f, max_f, allow_nan, allow_infinity, allow_neg_zero)


def float64(
    min: float = -DBL_MAX,
    max: float = DBL_MAX,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_neg_zero: bool = True,
    allow_subnormal: bool = True,
) -> Gen[float]:
    if (
        isinstance(min, bool)
        or isinstance(max, bool)
        or not isinstance(min, (int, float))
        or not isinstance(max, (int, float))
    ):
        raise TypeError("float64 bounds must be real numbers")
    min_f = float(min)
    max_f = float(max)
    if not math.isfinite(min_f) or not math.isfinite(max_f) or min_f > max_f:
        raise ValueError("float64 finite bounds must satisfy -DBL_MAX <= min <= max <= DBL_MAX")
    g = Gen(
        lambda src: _draw_float(
            src,
            _FMT_F64,
            min_f,
            max_f,
            bool(allow_nan),
            bool(allow_infinity),
            bool(allow_neg_zero),
        )
    )
    if not allow_subnormal:
        return g.filter(lambda x: x == 0.0 or not math.isfinite(x) or abs(x) >= MIN_NORMAL_F64)
    return g


def float32(
    min: float = -FLT_MAX,
    max: float = FLT_MAX,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_neg_zero: bool = True,
    allow_subnormal: bool = True,
) -> Gen[float]:
    min_f = _round_to_f32(min, "min")
    max_f = _round_to_f32(max, "max")
    if min_f > max_f:
        raise ValueError("float32 finite bounds must satisfy -FLT_MAX <= min <= max <= FLT_MAX")
    g = Gen(
        lambda src: _draw_float(
            src,
            _FMT_F32,
            min_f,
            max_f,
            bool(allow_nan),
            bool(allow_infinity),
            bool(allow_neg_zero),
        )
    )
    if not allow_subnormal:
        return g.filter(lambda x: x == 0.0 or not math.isfinite(x) or abs(x) >= MIN_NORMAL_F32)
    return g
